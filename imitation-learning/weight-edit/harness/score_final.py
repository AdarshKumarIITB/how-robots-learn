"""Final score of one weights file on the picking laps and the held-out laps. The editor never sees either.

    python3 harness/score_final.py --weights <w.npz> --out <score.json> [--sets picking,heldout] [--workers 8] [--check-clone]

The scorer is the one behind human-bc/results/pick_table.md, unchanged: the same three drives of the same laps,
  score    RL-Agent-V1/tools/score_model.py score()  (evaluate.py loop; ends, finished, adjusted time)
  trace    human-bc/tools_trace_laps.py run_chunk     (speed at 100, 120, 150, 170, 178 m)
  forward  human-bc/tools_forward_count.py run_chunk  (the state at the first moment at or past 178 m)
and the row is computed with the formulas of human-bc/tools_pick.py:52-69, after its check that the tools agree on every
lap (tools_pick.py:53-55). The weights go into a model folder (net.model_folder) that holds the frozen clone with only
the driving tensors replaced. Sets: picking = 30000-30099, heldout = 90000-90199; no other seeds are accepted.
--check-clone compares the result lap by lap and row by row with the clone's own files in human-bc/results/.
The output may not go into a folder the editor can read.
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common, net

SETS = {"picking": common.PICKING, "heldout": common.HELDOUT}
ROW_KEYS = ("reach_178_plain", "reach_178_forwards", "reach_178_strict", "median_forward_speed_at_178", "backwards_at_178", "pass_240",
            "finished", "mean_progress", "median_progress", "v170_median_dry", "n_v170_dry", "ends", "sim_steps_100_laps")


def _chunks(seeds, workers):
    return [seeds[i::workers] for i in range(workers) if seeds[i::workers]]


def drive_three(folder: pathlib.Path, seeds, workers: int) -> dict:
    import score_model, tools_trace_laps, tools_forward_count
    s = score_model.score(folder, seeds, workers)
    out = {"score": s}
    for name, mod in (("trace", tools_trace_laps), ("forward", tools_forward_count)):
        with ProcessPoolExecutor(len(_chunks(seeds, workers)), mp_context=mp.get_context("spawn")) as ex:
            out[name] = sorted((r for part in ex.map(mod.run_chunk, [(str(folder), c) for c in _chunks(seeds, workers)]) for r in part), key=lambda r: r["seed"])
    return out


def med(v): return float(np.median(v)) if len(v) else None   # tools_pick.py:22


def row(d: dict) -> dict:
    """tools_pick.py:52-69, the picking-lap part, for one car."""
    s, t, fw = d["score"], d["trace"], d["forward"]
    eps = {e["seed"]: e for e in s["episodes"]}
    for src in (t, fw):
        bad = [e["seed"] for e in src if e["end_reason"] != eps[e["seed"]]["end_reason"] or abs(e["progress_m"] - eps[e["seed"]]["progress_m"]) > 1e-6 or e["finished"] != eps[e["seed"]]["finished"]]
        if bad: raise SystemExit(f"tools disagree on laps {bad}")
    crossings = [e["at_178"] for e in fw if e["at_178"]]
    v170 = [e["v_at"]["170"] for e in t if "170" in e["v_at"] and not e["wet_hairpin"]]
    return {"reach_178_plain": sum(e["top_m"] >= 178.0 for e in fw), "reach_178_forwards": sum(c["forwards"] for c in crossings),
            "reach_178_strict": sum(c["forwards_strict"] for c in crossings), "median_forward_speed_at_178": med([c["vx"] for c in crossings]),
            "backwards_at_178": [e["seed"] for e in fw if e["at_178"] and not e["at_178"]["forwards"]], "pass_240": sum(e["top_m"] >= 240 for e in fw),
            "finished": s["n_finished"], "mean_progress": float(np.mean([e["top_m"] for e in fw])), "median_progress": med([e["top_m"] for e in fw]),
            "v170_median_dry": med(v170), "n_v170_dry": len(v170), "ends": s["ends"], "sim_steps_100_laps": int(sum(e["sim_steps"] for e in fw)),
            "n_laps": len(fw), "mean_adjusted": s["mean_adjusted"], "n_goal": s.get("n_goal")}


def table(r: dict, seeds: str) -> list:
    """The lines of tools_pick.py:87-97 for one car column."""
    words = lambda dd: ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(dd.items())) or "none"
    f1 = lambda v: "-" if v is None else f"{v:.1f}"
    return [f"| **{r['n_laps']} laps, seeds {seeds}** | |", f"| Reached 178 m, plain count | {r['reach_178_plain']} |",
            f"| Reached 178 m driving forwards (needs at least 90) | **{r['reach_178_forwards']}** |",
            f"| Same, stricter: at least 3 m/s, nose within 45 degrees (reported only) | {r['reach_178_strict']} |",
            f"| Median forward speed at 178 m, m/s | {f1(r['median_forward_speed_at_178'])} |",
            f"| Median forward speed at 170 m, dry hairpin, m/s | {f1(r['v170_median_dry'])} (n {r['n_v170_dry']}) |",
            f"| Passed 240 m | {r['pass_240']} |", f"| Finished | {r['finished']} |",
            f"| Mean, median furthest point, m | {r['mean_progress']:.0f}, {r['median_progress']:.0f} |", f"| How laps ended | {words(r['ends'])} |",
            f"| Simulator steps, one {r['n_laps']}-lap drive | {r['sim_steps_100_laps']:,} |"]


def check_clone(res: dict) -> dict:
    """Lap by lap and row by row against the clone's own picking files (human-bc/results/*_cut_1s_mask.json, pick_summary.json)."""
    R = common.HUMAN_BC / "results"
    d = res["sets"]["picking"]["laps"]
    old = {"score": json.loads((R / "score_cut_1s_mask.json").read_text())["episodes"], "trace": json.loads((R / "trace_cut_1s_mask.json").read_text()),
           "forward": json.loads((R / "forward_cut_1s_mask.json").read_text())}
    new = {"score": d["score"]["episodes"], "trace": d["trace"], "forward": d["forward"]}
    laps = {k: {"laps": len(new[k]), "equal": sum(a == b for a, b in zip(old[k], new[k])), "same_count": len(old[k]) == len(new[k])} for k in old}
    want = json.loads((R / "pick_summary.json").read_text())["cars"]["cut_1s_mask"]
    got = res["sets"]["picking"]["row"]
    diff = {k: {"pick_summary": want[k], "now": got[k]} for k in ROW_KEYS if want[k] != got[k]}
    pick_md = (R / "pick_table.md").read_text().splitlines()
    md = {}
    for line in res["sets"]["picking"]["table_md"][1:]:
        label, val = line.strip("|").split("|")[0].strip(), line.strip("|").split("|")[1].strip()
        old_line = next((l for l in pick_md if l.startswith(f"| {label} |")), None)
        md[label] = {"pick_table": None if old_line is None else old_line.strip("|").split("|")[2].strip(), "now": val}
    md_diff = {k: v for k, v in md.items() if v["pick_table"] is not None and v["pick_table"] != v["now"]}
    return {"laps": laps, "all_laps_equal": all(v["equal"] == v["laps"] and v["same_count"] for v in laps.values()),
            "row_differences": diff, "row_equal": not diff, "table_lines_compared": sum(v["pick_table"] is not None for v in md.values()), "table_differences": md_diff}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="picking,heldout"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check-clone", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    if common.inside_workspace(out.parent if out.parent.exists() else out.parent.parent): raise SystemExit("refused: the output is in a folder the editor can read")
    common.refuse_frozen(out)
    sets = [s.strip() for s in a.sets.split(",") if s.strip()]
    bad = [s for s in sets if s not in SETS]
    if bad or not sets: raise SystemExit(f"refused: sets must be among {list(SETS)}")
    p = net.load_npz(a.weights)
    base = net.load_npz(common.BUILD / "base_rounded.npz")
    folder = net.model_folder(p)
    res = {"weights": str(pathlib.Path(a.weights).resolve()), "digest": net.digest(p), "changed_vs_base_rounded": net.count_changed(base, p)["changed"],
           "model_folder": str(folder), "sets": {}}
    for name in sets:
        lo, hi = SETS[name]
        d = drive_three(folder, list(range(lo, hi + 1)), a.workers)
        r = row(d)
        steps = {"score": None, "trace": int(sum(e["sim_steps"] for e in d["trace"])), "forward": int(sum(e["sim_steps"] for e in d["forward"]))}
        steps["score"] = steps["forward"]   # the score tool does not record steps; its loop is the same and the tools agree on every lap
        steps["total"] = steps["score"] + steps["trace"] + steps["forward"]
        res["sets"][name] = {"seeds": f"{lo}-{hi}", "row": r, "table_md": table(r, f"{lo}-{hi}"), "sim_steps": steps,
                             "laps": {"score": {k: v for k, v in d["score"].items()}, "trace": d["trace"], "forward": d["forward"]}}
        print("\n".join(res["sets"][name]["table_md"]))
    if a.check_clone:
        if "picking" not in sets: raise SystemExit("--check-clone needs the picking set")
        res["clone_reproduction"] = check_clone(res)
        c = res["clone_reproduction"]
        print(f"clone check: all laps equal {c['all_laps_equal']}, row equal {c['row_equal']}, table lines compared {c['table_lines_compared']}, differences {len(c['table_differences'])}")
    common.write_json(out, res)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
