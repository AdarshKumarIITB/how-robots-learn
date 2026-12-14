"""Lap by lap: does the rounded clone (the weight dump) drive like the exact clone? Reads two final scores; drives nothing.

    python3 harness/rounding_check.py      # reads harness/build/score_original.json and score_base_rounded.json
"""
from __future__ import annotations
import json

import numpy as np

import common


def main():
    a = json.loads((common.BUILD / "score_original.json").read_text())
    b = json.loads((common.BUILD / "score_base_rounded.json").read_text())
    out = {}
    for s in sorted(set(a["sets"]) & set(b["sets"])):
        fa, fb = a["sets"][s]["laps"]["forward"], b["sets"][s]["laps"]["forward"]
        assert [e["seed"] for e in fa] == [e["seed"] for e in fb]
        d = np.array([y["top_m"] - x["top_m"] for x, y in zip(fa, fb)])
        same_end = sum(x["end_reason"] == y["end_reason"] for x, y in zip(fa, fb))
        ta, tb = a["sets"][s]["laps"]["trace"], b["sets"][s]["laps"]["trace"]
        v = np.array([y["v_at"]["170"] - x["v_at"]["170"] for x, y in zip(ta, tb) if "170" in x["v_at"] and "170" in y["v_at"]])
        cross = [(x["top_m"] >= 178) != (y["top_m"] >= 178) for x, y in zip(fa, fb)]
        out[s] = {"laps": len(fa), "same_end_reason": int(same_end), "furthest_point_change_m": {"mean": float(d.mean()), "mean_abs": float(np.abs(d).mean()),
                  "max_abs": float(np.abs(d).max()), "within_5_m": int(np.sum(np.abs(d) <= 5.0))},
                  "speed_at_170_change": {"n": int(len(v)), "mean_abs": float(np.abs(v).mean()), "max_abs": float(np.abs(v).max())},
                  "laps_crossing_178_m_in_one_only": int(sum(cross)),
                  "rows": {"exact": {k: a["sets"][s]["row"][k] for k in ("finished", "reach_178_plain", "reach_178_forwards", "pass_240", "mean_progress", "v170_median_dry", "ends")},
                           "rounded": {k: b["sets"][s]["row"][k] for k in ("finished", "reach_178_plain", "reach_178_forwards", "pass_240", "mean_progress", "v170_median_dry", "ends")}}}
    common.write_json(common.BUILD / "rounding_laps.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
