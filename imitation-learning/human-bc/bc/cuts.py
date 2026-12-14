"""Which frames train the car. Every cut is a named rule, and every count is kept.

Run classes (positions from the re-drive; hairpin 178-240 m, CRITIQUE.md section 7):
  lap            finished
  passed         got past 240 m and did not crash or finish
  late_crash     crashed past 240 m
  hairpin_crash  crashed between 178 and 240 m
  early_crash    crashed before 178 m
  other          quit or step limit before 240 m
"""
from __future__ import annotations
import json
from typing import Dict, List, Tuple

import numpy as np

import bc

HAIRPIN_M, PASS_M = 178.0, 240.0
HAIRPIN_CUT_FROM_M = 110.0     # speeds of passers and crashers first part here (CRITIQUE.md section 1)
OTHER_CRASH_CUT_S = 6.0        # CRITIQUE.md section 1: crash runs first brake 2.9-8.5 s before the end
PLAN_CUT_S = 1.0               # PLAN.md:96
STOPPED_MPS = 1.0              # CRITIQUE.md section 11
DT = 0.02
APPROACH = (120.0, 178.0)      # CRITIQUE.md section 1
CRASH_ENDS = ("barrier", "off_track")


def load(stem=None) -> Tuple[Dict[str, np.ndarray], List[dict], dict]:
    stem = str(bc.DATA / "replay") if stem is None else str(stem)
    z = np.load(stem + ".npz")
    rep = json.loads(open(stem + "_report.json").read())
    return {k: z[k] for k in z.files}, rep["recordings"], rep["summary"]


def run_class(r: dict) -> str:
    end, top = (r["end_reason"] or r["recorded_end"]), r["max_prog"]
    if end == "lap": return "lap"
    if end in CRASH_ENDS:
        return "late_crash" if top >= PASS_M else "hairpin_crash" if top >= HAIRPIN_M else "early_crash"
    return "passed" if top >= PASS_M else "other"


def classes(recs: List[dict]) -> Dict[int, str]:
    return {r["rec"]: run_class(r) for r in recs}


def _crash_cut(f, recs: List[dict], rule: str) -> np.ndarray:
    """True where a frame is removed. rule: 'new' (CRITIQUE.md section 1), 'plan' (1 s), or 'none'."""
    out = np.zeros(f["rec"].shape, dtype=bool)
    if rule == "none": return out
    by = {r["rec"]: r for r in recs}
    for ri in np.unique(f["rec"]):
        m = f["rec"] == ri
        r = by[int(ri)]; cls = run_class(r)
        if not cls.endswith("_crash"): continue
        i, prog = f["i"][m], f["prog"][m]
        end_step = r["steps_driven"]
        if rule == "plan":
            cut = i >= end_step - int(round(PLAN_CUT_S / DT))
        elif rule == "new" and cls == "hairpin_crash":
            first = int(np.argmax(prog >= HAIRPIN_CUT_FROM_M)) if (prog >= HAIRPIN_CUT_FROM_M).any() else len(i)
            cut = np.arange(len(i)) >= first
        elif rule == "new":
            cut = i >= end_step - int(round(OTHER_CRASH_CUT_S / DT))
        else:
            raise ValueError(rule)
        out[np.flatnonzero(m)[cut]] = True
    return out


def masks(f, recs: List[dict]) -> Dict[str, np.ndarray]:
    """Each cut on its own, over every built frame. (Waiting frames are never built: see bc/replay.py.)"""
    return {"reverse": f["reverse"].astype(bool),
            # below 1 m/s with no throttle, as CRITIQUE.md section 11; this takes in rolling backwards in drive gear
            "stopped_no_throttle": (f["vx"] < STOPPED_MPS) & (f["y"][:, 1] <= 0.0) & ~f["reverse"].astype(bool),
            "crash_new": _crash_cut(f, recs, "new"), "crash_plan": _crash_cut(f, recs, "plan")}


def keep(f, recs: List[dict], crash: str) -> np.ndarray:
    m = masks(f, recs)
    return ~(m["reverse"] | m["stopped_no_throttle"] | _crash_cut(f, recs, crash))


def counts(f, recs: List[dict]) -> dict:
    """Frames removed by each cut: alone, and in order (nothing is counted twice in the order column)."""
    m = masks(f, recs)
    waiting_steps = sum(r["anchor"] if r["anchor"] is not None else r["steps"] for r in recs)
    n = int(f["rec"].size)
    left = np.ones(n, dtype=bool); seq = {}
    for name in ("reverse", "stopped_no_throttle"):
        seq[name] = int((left & m[name]).sum()); left &= ~m[name]
    before_crash = left.copy()
    out = {"waiting_steps_never_built": int(waiting_steps), "waiting_decisions_never_built": int(waiting_steps // 2),
           "recordings_without_a_pedal_press": sum(r["anchor"] is None for r in recs),
           "frames_built": n, "alone": {k: int(v.sum()) for k, v in m.items()},
           "in_order": seq, "left_before_crash_cut": int(before_crash.sum())}
    for rule in ("new", "plan"):
        cut = before_crash & m[f"crash_{rule}"]
        out[f"crash_{rule}_removes"] = int(cut.sum()); out[f"kept_with_crash_{rule}"] = int((before_crash & ~cut).sum())
    return out


def approach_share(f, recs: List[dict]) -> dict:
    """Share of approach frames (120-178 m) from crash runs: with no crash cut, the 1 s cut, and the new cut."""
    cl = classes(recs); by = np.array([cl[int(r)] for r in f["rec"]])
    in_app = (f["prog"] >= APPROACH[0]) & (f["prog"] < APPROACH[1])
    out = {}
    for rule in ("none", "plan", "new"):
        k = keep(f, recs, rule) & in_app
        total = int(k.sum()); crash = int((k & np.char.endswith(by, "_crash")).sum()); hp = int((k & (by == "hairpin_crash")).sum())
        out[rule] = {"frames": total, "from_any_crash_run": crash, "from_hairpin_crash_runs": hp,
                     "any_crash_share": crash / max(total, 1), "hairpin_crash_share": hp / max(total, 1),
                     "by_class": {c: int((k & (by == c)).sum()) for c in sorted(set(by))}}
    return out


def heldout_recordings(recs: List[dict], share: float = 0.2, seed: int = 0) -> List[int]:
    """Whole recordings, a share of each class, so finished laps and runs past the hairpin are in the held-out set.
    Every class with at least 2 recordings gives at least 1."""
    rng = np.random.default_rng([seed, 0x48C])
    held: List[int] = []
    groups: Dict[str, List[int]] = {}
    for r in recs:
        if r["n_frames"]: groups.setdefault(run_class(r), []).append(r["rec"])
    for c in sorted(groups):
        g = sorted(groups[c]); n = len(g)
        take = max(1, int(round(share * n))) if n >= 2 else 0
        held += [int(v) for v in rng.choice(g, size=take, replace=False)]
    return sorted(held)
