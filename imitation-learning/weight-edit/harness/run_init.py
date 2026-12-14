"""Make one run folder with its fixed limits. The limits cannot be changed afterwards by any harness command.

    python3 harness/run_init.py --run harness/runs/<name> --budget 10

Writes <run>/ledger.json (outside the editor's view) and <run>/work/, the only folder the editor may read and write:
  work/original.npz       the rounded clone, exactly as in the weight dump (a copy; the harness never reads it back)
  work/weights_dump.txt   the weight dump
  work/INPUT_LAYOUT.md    what every input and output means
  work/pass_NNN/          written by drive_pass.py, one folder per pass
"""
from __future__ import annotations
import argparse, json, pathlib, shutil

import common, ledger, net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--budget", type=int, required=True, help="number of test-drive passes allowed (0 or more)")
    a = ap.parse_args()
    run = pathlib.Path(a.run).resolve()
    common.refuse_frozen(run)
    if a.budget < 0: raise SystemExit("budget must be 0 or more")
    if run.exists(): raise SystemExit(f"{run} exists; a run folder is made once")
    build = json.loads((common.BUILD / "build_report.json").read_text())
    base = net.load_npz(common.BUILD / "base_rounded.npz")
    if net.digest(base) != build["digest"]["base_rounded"]: raise SystemExit("base_rounded.npz does not match the build report")
    work = run / "work"; work.mkdir(parents=True)
    (work / common.WORKSPACE_MARK).write_text("the editor may read and write this folder\n")
    shutil.copyfile(common.BUILD / "base_rounded.npz", work / "original.npz")
    shutil.copyfile(common.BUILD / "weights_dump.txt", work / "weights_dump.txt")
    shutil.copyfile(common.HARNESS / "INPUT_LAYOUT.md", work / "INPUT_LAYOUT.md")
    state = {"created": ledger.now(), "budget": int(a.budget), "passes_used": 0, "practice_seeds": list(common.PRACTICE),
             "max_laps_per_pass": common.MAX_LAPS_PER_PASS, "base_digest": build["digest"]["base_rounded"], "work": str(work),
             "passes": [], "refused": [], "failed": [], "rule_checks": [], "invalid": False, "invalid_reasons": [], "sim_steps_total": 0}
    common.write_json(ledger.path(run), state)
    print(json.dumps({"run": str(run), "budget": a.budget, "work": str(work)}))


if __name__ == "__main__":
    main()
