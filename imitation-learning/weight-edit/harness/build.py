"""Build the editor's starting material once: exact and rounded weights, the weight dump, and a report with the checks.

    python3 harness/build.py            # writes harness/build/{original.npz, base_rounded.npz, weights_dump.txt, build_report.json}

Checks in the report, on every human frame of human-bc/data/replay.npz (58,823 real inputs; equal to the real input
wrapper's output, human-bc/README.md:45):
  forward_match   numpy forward pass against SB3 predict(deterministic=True) on the frozen clone
  rounding        how much the rounded weights (the dump) change the scored action
  dump            characters, lines, a token estimate, the scale of each tensor, and that the text reads back exactly
"""
from __future__ import annotations
import argparse

import numpy as np

import common, dump, net

# MIT Exp 4 sent 577,774 characters as 355,201 input tokens (SOURCE_NOTES.md section 3.2, 3.8), same number format.
EXP4_CHARS_PER_TOKEN = 577_774 / 355_201


def sb3_actions(x_raw: np.ndarray):
    """(clipped action, mean before clipping) from the frozen clone through SB3 itself."""
    import torch
    from evaluate import _load_model, load_obs_norm
    model = _load_model(common.FROZEN); vn = load_obs_norm(common.FROZEN)
    obs = vn.normalize_obs(x_raw)
    a, _ = model.predict(obs, deterministic=True)
    with torch.no_grad():
        mean = model.policy.get_distribution(torch.as_tensor(obs)).distribution.mean.numpy()
    return a, mean


def stats(d: np.ndarray) -> dict:
    d = np.abs(d)
    return {"max": float(d.max()), "mean": float(d.mean()), "p99": float(np.quantile(d, 0.99)),
            "max_steer": float(d[:, 0].max()), "max_pedal": float(d[:, 1].max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(common.BUILD))
    ap.add_argument("--replay", type=common.pathlib.Path, default=common.HUMAN_BC / "data" / "replay.npz")
    a = ap.parse_args()
    out = common.pathlib.Path(a.out); common.refuse_frozen(out)
    hashes = common.check_frozen()
    p = net.load_original(); norm = net.load_norm()
    base, exps = dump.rounded(p)
    text = dump.render(p)
    back = dump.parse(text)
    same = all(np.array_equal(back[n], base[n]) for n in net.NAMES)
    if not same: raise SystemExit("the dump does not read back to the rounded weights")
    x = np.load(a.replay)["x"]
    a_sb3, m_sb3 = sb3_actions(x)
    xs = net.rescale(x, norm)
    m_np = net.forward(p, xs); a_np = np.clip(m_np, -1, 1)
    m_rd = net.forward(base, xs); a_rd = np.clip(m_rd, -1, 1)
    net.save_npz(out / "original.npz", p); net.save_npz(out / "base_rounded.npz", base)
    (out / "weights_dump.txt").write_text(text)
    rel = {n: float(np.abs(base[n] - p[n]).max() / max(float(np.abs(p[n]).max()), 1e-30)) for n in net.NAMES}
    rep = {
        "frozen_sha256": hashes, "n_weights": net.N_WEIGHTS, "frames": int(len(x)), "frames_from": str(a.replay),
        "forward_match": {"clipped_action_vs_sb3_predict": stats(a_np - a_sb3), "mean_vs_sb3_distribution_mean": stats(m_np - m_sb3)},
        "rounding": {"clipped_action_change": stats(a_rd - a_np), "mean_change": stats(m_rd - m_np),
                     "frames_with_any_change_above_0.01": int(np.sum(np.abs(a_rd - a_np).max(axis=1) > 0.01)),
                     "largest_weight_error_over_tensor_max": rel},
        "dump": {"characters": len(text), "lines": text.count("\n") + 1, "tokens_estimate": int(round(len(text) / EXP4_CHARS_PER_TOKEN)),
                 "tokens_estimate_rule": f"characters / {EXP4_CHARS_PER_TOKEN:.4f}, the ratio of MIT Exp 4's weight message; not counted with our model's tokenizer",
                 "scale_exponent": exps, "reads_back_exactly": same},
        "digest": {"original": net.digest(p), "base_rounded": net.digest(base)},
        "changed_by_rounding": net.count_changed(p, base)["changed"],
    }
    common.write_json(out / "build_report.json", rep)
    print(f"forward match max {rep['forward_match']['clipped_action_vs_sb3_predict']['max']:.2e} over {len(x)} frames; "
          f"dump {len(text):,} characters, about {rep['dump']['tokens_estimate']:,} tokens; rounding changes the action by at most "
          f"{rep['rounding']['clipped_action_change']['max']:.4f} (mean {rep['rounding']['clipped_action_change']['mean']:.5f}); wrote {out}")


if __name__ == "__main__":
    main()
