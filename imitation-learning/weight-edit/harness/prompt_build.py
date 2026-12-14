"""Fill the two editor prompts (prompts/one_shot.txt, prompts/budgeted.txt) from fixed harness files. No judgment.

Pieces:
  LAYOUT   harness/INPUT_LAYOUT.md as it is (the page the editor is given)
  RESULT   the rounded clone on the 32 practice laps from the start line (build/baseline_practice.json)
  LAP      one recorded practice lap, picked by a fixed rule: the first of those 32 laps, in seed order, that ended in a
           crash with a dry hairpin. It is driven once with the rounded clone and cached in build/prompt_lap.json.
  DUMP     build/weights_dump.txt (one_shot only)
  BANNED   the rule check's banned names (rule_check.banned_text(), budgeted only)
Only practice seeds 80000-80999 appear. The final-score laps are never named.

    python3 harness/prompt_build.py --arm one_shot --out <file>          # writes the filled prompt and prints its size
"""
from __future__ import annotations
import argparse, json, pathlib, re

import common

PROMPTS = common.HARNESS / "prompts"
LAP_FILE = common.HARNESS / "reference" / "prompt_lap.json"
LAP_ROWS_BEFORE, LAP_ROWS_AFTER, LAP_SWITCH_M = 25, 5, 100.0     # every 25th decision up to 100 m, then every 5th


def _f(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def baseline() -> dict:
    return json.loads((common.HARNESS / "reference" / "baseline_practice.json").read_text())


def result_text(b=None) -> str:
    b = b or baseline()
    ends = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(b["ends"].items()))
    n = b["laps"]
    return (f"Result over {n} practice laps, each from rest on the start line, with the network's output used directly: finished "
            f"{b['finished']} ({100.0 * b['finished'] / n:.1f} %); how the laps ended: {ends}; reached the hairpin (178 m) {b['reached_hairpin']}; "
            f"passed the hairpin (240 m) {b['passed_hairpin']}; mean furthest point {b['mean_distance_m']:.1f} m; median forward speed "
            f"{_f(b['v100_median'])} m/s at 100 m ({b['v100_n']} laps) and {_f(b['v170_dry_median'])} m/s at 170 m on laps with a dry hairpin "
            f"({b['v170_dry_n']} laps).")


def pick_lap(b=None) -> dict:
    b = b or baseline()
    laps = sorted(b["laps_detail"], key=lambda r: r["seed"])
    for r in laps:
        if r["kind"] == "line" and not r["finished"] and r["end_reason"] in ("barrier", "off_track") and not r["wet_hairpin"]:
            common.check_in([r["seed"]], common.PRACTICE, "prompt lap")
            return r
    raise SystemExit("no practice lap fits the rule")


def recorded_lap(refresh: bool = False) -> dict:
    """Drive the picked lap once with the rounded clone and cache its trace. Checked against the build digest."""
    import net
    build = json.loads((common.BUILD / "build_report.json").read_text())
    digest = build["digest"]["base_rounded"]
    if LAP_FILE.is_file() and not refresh:
        d = json.loads(LAP_FILE.read_text())
        if d.get("base_digest") == digest: return d
    import drive
    rec0 = pick_lap()
    base = net.load_npz(common.BUILD / "base_rounded.npz")
    if net.digest(base) != digest: raise SystemExit("base_rounded.npz does not match the build report")
    res = drive.drive({"original": str(net.model_folder(base))}, [(rec0["seed"], "line")], workers=1)
    rec, tr = res["original"][0]
    if (rec["end_reason"], rec["decisions"]) != (rec0["end_reason"], rec0["decisions"]): raise SystemExit("the lap did not repeat the baseline")
    rows = []
    for i in range(len(tr["t"])):
        x = tr["inputs"][i]
        rows.append({"t": int(tr["t"][i]), "pos_m": float(tr["pos_m"][i]), "e_y": float(tr["e_y"][i]), "heading_error": float(tr["heading_error"][i]),
                     "vx": float(tr["vx"][i]), "vy": float(tr["vy"][i]), "yaw_rate": float(tr["yaw_rate"][i]), "steer": float(tr["steer"][i]),
                     "pedal": float(tr["pedal"][i]), "ahead_m": float(min(x[93], x[94]) * 80.0)})
    d = {"seed": rec["seed"], "base_digest": digest, "record": {k: rec[k] for k in ("end_reason", "distance_m", "decisions", "sim_steps", "wet_s_range",
                                                                                  "wet_hairpin", "tarmac_mu", "wet_mu", "v_at")}, "rows": rows}
    common.write_json(LAP_FILE, d)
    return d


def lap_text(d=None) -> str:
    d = d or recorded_lap()
    r = d["record"]
    lo, hi = r["wet_s_range"]
    keep = [i for i, row in enumerate(d["rows"]) if (row["pos_m"] < LAP_SWITCH_M and row["t"] % LAP_ROWS_BEFORE == 0)
            or (row["pos_m"] >= LAP_SWITCH_M and row["t"] % LAP_ROWS_AFTER == 0)]
    if keep[-1] != len(d["rows"]) - 1: keep.append(len(d["rows"]) - 1)
    head = (f"A RECORDED LAP. One of those laps (practice seed {d['seed']}): tarmac grip {r['tarmac_mu']:.2f}, wet patch from {lo:.0f} m to {hi:.0f} m "
            f"(the hairpin is dry), cones placed at random. It ended at the {r['end_reason'].replace('_', ' ')} at {r['distance_m']:.1f} m after "
            f"{r['decisions']} decisions. Shown: every {LAP_ROWS_BEFORE}th decision before {LAP_SWITCH_M:.0f} m, then every {LAP_ROWS_AFTER}th, and the last one. "
            "decision | time s | position along the lap m | sideways offset from the road middle m (left positive) | heading error rad (nose angle to "
            "the road direction, left positive) | forward speed m/s | sideways speed m/s | yaw rate rad/s | steer applied | pedal applied | "
            "lidar straight ahead m (the shorter of beams 63 and 64)")
    lines = [head]
    for i in keep:
        w = d["rows"][i]
        lines.append(f"  {w['t']:4d} | {w['t'] * 0.04:5.2f} | {w['pos_m']:6.1f} | {w['e_y']:+6.2f} | {w['heading_error']:+6.3f} | {w['vx']:5.1f} | "
                     f"{w['vy']:+5.2f} | {w['yaw_rate']:+6.3f} | {w['steer']:+5.2f} | {w['pedal']:+5.2f} | {w['ahead_m']:5.1f}")
    return "\n".join(lines)


def fill(template: str, values: dict) -> str:
    out = template
    for k, v in values.items(): out = out.replace(f"<<{k}>>", str(v))
    left = re.findall(r"<<[A-Z_]+>>", out)
    if left: raise ValueError(f"unfilled markers {left}")
    return out


def check_clean(text: str) -> None:
    """The final-score laps must never reach the editor: no seed from those ranges and no word for them."""
    for lo, hi in (common.PICKING, common.HELDOUT):
        for m in re.finditer(r"\b\d{5}\b", text):
            if lo <= int(m.group()) <= hi: raise ValueError(f"a final-score seed appears in the prompt: {m.group()}")
    for w in ("held-out", "held out", "heldout", "picking lap", "picking set"):
        if w in text.lower(): raise ValueError(f"the prompt names the final-score laps: {w!r}")


def build(arm: str, budget: int = 0, python_cap: int = 120, seconds: int = 300, outcap: int = 10000, handoff: int = 40, turn_cap: int = 300) -> str:
    layout = (common.HARNESS / "INPUT_LAYOUT.md").read_text().strip()
    vals = {"LAYOUT": layout, "RESULT": result_text(), "LAP": lap_text()}
    if arm == "one_shot":
        vals["DUMP"] = (common.BUILD / "weights_dump.txt").read_text().strip()
        text = fill((PROMPTS / "one_shot.txt").read_text(), vals)
    elif arm == "budgeted":
        import rule_check
        vals.update(BUDGET=budget, PYCAP=python_cap, SECONDS=seconds, OUTCAP=f"{outcap:,}", HANDOFF=handoff, TURNCAP=turn_cap,
                    BANNED=rule_check.banned_text())
        text = fill((PROMPTS / "budgeted.txt").read_text(), vals)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    check_clean(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=("one_shot", "budgeted")); ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = build(a.arm, a.budget)
    pathlib.Path(a.out).write_text(t)
    print(json.dumps({"chars": len(t), "utf8_bytes": len(t.encode()), "lines": t.count("\n") + 1}))


if __name__ == "__main__":
    main()
