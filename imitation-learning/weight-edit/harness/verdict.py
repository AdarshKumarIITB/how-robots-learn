"""Pass or fail, read from a locked pass-rule file and a final score. No judgment: every criterion must hold.

    python3 harness/verdict.py lock  --rule harness/PASS_RULE.json
    python3 harness/verdict.py judge --rule harness/PASS_RULE.json --score <score.json> [--run <run>] --out <verdict.json>

lock   checks the rule file against the schema below and refuses while any field is empty ("FILL", null, "" or an empty list).
       It then writes <rule>.lock with the file's sha256 and makes the rule file read-only.
judge  refuses unless the rule passes the same check and still matches its lock. It reads the score JSON (score_final.py)
       and, when the rule asks for a valid run, the run's ledger. It prints PASS or FAIL and writes the details.

Schema. Every key is required:
  name, written_by, written_on, why     non-empty text
  require_valid_run                     true or false; true needs --run, and fails a run whose ledger says invalid
  criteria                              a non-empty list of {"metric": one of METRICS, "op": one of OPS, "value": a number}
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, stat, sys

import common

SETS = ("picking", "heldout")
ROW_METRICS = ("finished", "reach_178_plain", "reach_178_forwards", "reach_178_strict", "pass_240", "mean_progress", "median_progress",
               "v170_median_dry", "median_forward_speed_at_178", "n_laps")
DERIVED = ("crashes", "stalls")       # from the row's ends: barrier + off_track, and stall
METRICS = tuple(f"{s}.{m}" for s in SETS for m in ROW_METRICS + DERIVED) + ("submission.changed_vs_base_rounded",)
OPS = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, "<": lambda a, b: a < b, "==": lambda a, b: a == b}
TEXT_KEYS = ("name", "written_by", "written_on", "why")
EMPTY = ("FILL", "", None)


def schema_errors(rule) -> list:
    errs = []
    if not isinstance(rule, dict): return ["the rule must be a JSON object"]
    for k in TEXT_KEYS:
        v = rule.get(k)
        if v in EMPTY or not isinstance(v, str) or not v.strip() or "FILL" in v: errs.append(f"{k} is empty")
    if not isinstance(rule.get("require_valid_run"), bool): errs.append("require_valid_run must be true or false")
    crit = rule.get("criteria")
    if not isinstance(crit, list) or not crit: errs.append("criteria is empty")
    else:
        for i, c in enumerate(crit):
            if not isinstance(c, dict): errs.append(f"criterion {i} is not an object"); continue
            if c.get("metric") not in METRICS: errs.append(f"criterion {i}: metric {c.get('metric')!r} is empty or unknown")
            if c.get("op") not in OPS: errs.append(f"criterion {i}: op {c.get('op')!r} is empty or unknown")
            v = c.get("value")
            if isinstance(v, bool) or not isinstance(v, (int, float)): errs.append(f"criterion {i}: value is empty or not a number")
    extra = sorted(k for k in rule if not k.startswith("_") and k not in TEXT_KEYS + ("require_valid_run", "criteria"))
    if extra: errs.append(f"unknown keys {extra}")
    return errs


def metric(score: dict, name: str):
    if name == "submission.changed_vs_base_rounded": return score["changed_vs_base_rounded"]
    s, m = name.split(".", 1)
    if s not in score["sets"]: raise SystemExit(f"refused: the score has no {s} set")
    row = score["sets"][s]["row"]
    if m == "crashes": return int(row["ends"].get("barrier", 0) + row["ends"].get("off_track", 0))
    if m == "stalls": return int(row["ends"].get("stall", 0))
    return row[m]


def _lock_path(rule_path: pathlib.Path) -> pathlib.Path:
    return rule_path.with_name(rule_path.name + ".lock")


def lock(rule_path: pathlib.Path) -> dict:
    rule = json.loads(rule_path.read_text())
    errs = schema_errors(rule)
    if errs: raise SystemExit("refused: the pass rule is not filled in:\n  " + "\n  ".join(errs))
    lp = _lock_path(rule_path)
    if lp.exists(): raise SystemExit(f"refused: {lp} exists; a rule is locked once")
    h = hashlib.sha256(rule_path.read_bytes()).hexdigest()
    import ledger
    common.write_json(lp, {"sha256": h, "locked_at": ledger.now(), "rule": str(rule_path)})
    os.chmod(rule_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return {"locked": True, "sha256": h}


def judge(rule_path: pathlib.Path, score_path: pathlib.Path, run=None) -> dict:
    rule = json.loads(rule_path.read_text())
    errs = schema_errors(rule)
    if errs: raise SystemExit("refused: the pass rule is not filled in:\n  " + "\n  ".join(errs))
    lp = _lock_path(rule_path)
    if not lp.is_file(): raise SystemExit("refused: the pass rule is not locked (run: verdict.py lock)")
    h = hashlib.sha256(rule_path.read_bytes()).hexdigest()
    if json.loads(lp.read_text())["sha256"] != h: raise SystemExit("refused: the pass rule changed after it was locked")
    score = json.loads(score_path.read_text())
    results = []
    for c in rule["criteria"]:
        v = metric(score, c["metric"])
        ok = v is not None and OPS[c["op"]](v, c["value"])
        results.append({**c, "actual": v, "holds": bool(ok)})
    valid = None
    if rule["require_valid_run"]:
        if run is None: raise SystemExit("refused: this rule needs --run to check the run's validity")
        import ledger
        st = ledger.read(run)
        valid = not st["invalid"]
        if st["passes_used"] > st["budget"]: valid = False
    passed = all(r["holds"] for r in results) and (valid is not False)
    return {"verdict": "PASS" if passed else "FAIL", "criteria": results, "run_valid": valid, "rule": str(rule_path), "rule_sha256": h,
            "score": str(score_path), "score_digest": score.get("digest")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("lock"); a1.add_argument("--rule", required=True)
    a2 = sub.add_parser("judge"); a2.add_argument("--rule", required=True); a2.add_argument("--score", required=True)
    a2.add_argument("--run"); a2.add_argument("--out", required=True)
    a = ap.parse_args()
    rule_path = pathlib.Path(a.rule).resolve()
    if a.cmd == "lock":
        print(json.dumps(lock(rule_path))); return
    out = pathlib.Path(a.out).resolve()
    if common.inside_workspace(out.parent): raise SystemExit("refused: the output is in a folder the editor can read")
    res = judge(rule_path, pathlib.Path(a.score).resolve(), a.run)
    common.write_json(out, res)
    print(res["verdict"])
    sys.exit(0 if res["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
