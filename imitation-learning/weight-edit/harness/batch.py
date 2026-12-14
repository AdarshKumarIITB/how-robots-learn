"""Run a list of weight-edit runs one at a time, in the background, with the Mac kept awake. No judgment.

    python3 harness/batch.py start --name B --plan one_shot:2,budgeted10:2,budgeted25:2,budgeted50:2 [--editor claude] [--final-score full]
    python3 harness/batch.py start --name B --spec my_batch.json
    python3 harness/batch.py run   --batch harness/runs/B          # the worker that start launches (foreground)
    python3 harness/batch.py table --batch harness/runs/B          # rewrite the batch table from the run folders

start writes harness/runs/B/batch.json (or copies --spec), then launches the worker detached as
`caffeinate -i -s <python> batch.py run --batch <dir>`, logging to <dir>/batch.log, and prints its process id.
The worker takes a lock (one worker per batch), then for each run in order: skips it if its run_summary.json says
finished; logs `pmset -g batt` to <dir>/power.log and the run's own power.log; runs turns.py for it; and rewrites
<dir>/table.md and table.json. It stops at the first run that does not finish (start it again to resume).
A spec is {"name": B, "runs": [{"name": ..., "arm": "one_shot"|"budgeted", "budget": N, "editor": ..., ...}, ...],
"editor": "claude", "final_score": "full", "workers": 8}. Run settings not given take turns.py's defaults.
"""
from __future__ import annotations
import argparse, datetime, fcntl, json, pathlib, subprocess, sys, time

import common

PY = sys.executable
RUN_KEYS = ("python_cap", "turn_cap", "handoff", "block_seconds", "output_cap", "editor_retries", "retry_wait")


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def plan(text: str) -> list:
    """'one_shot:2,budgeted10:2' -> run entries, numbered r1, r2, ..."""
    out = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        what, n = part.split(":")
        for i in range(1, int(n) + 1):
            if what == "one_shot": out.append({"name": f"one_shot_r{i}", "arm": "one_shot"})
            elif what.startswith("budgeted"):
                b = int(what[len("budgeted"):])
                out.append({"name": f"budgeted{b}_r{i}", "arm": "budgeted", "budget": b})
            else: raise SystemExit(f"unknown plan item {part!r}")
    return out


def power() -> str:
    try:
        return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"pmset failed: {e}"


def run_args(spec: dict, r: dict, run_dir: pathlib.Path) -> list:
    args = [PY, str(common.HARNESS / "turns.py"), "--run", str(run_dir), "--arm", r["arm"]]
    if r["arm"] == "budgeted": args += ["--budget", str(r["budget"])]
    args += ["--editor", r.get("editor", spec.get("editor", "claude")), "--final-score", r.get("final_score", spec.get("final_score", "full")),
             "--workers", str(r.get("workers", spec.get("workers", 8)))]
    for k in RUN_KEYS:
        v = r.get(k, spec.get(k))
        if v is not None: args += [f"--{k.replace('_', '-')}", str(v)]
    return args


def finished(run_dir: pathlib.Path) -> bool:
    p = run_dir / "run_summary.json"
    return p.is_file() and json.loads(p.read_text()).get("status") == "finished"


def table(bdir: pathlib.Path) -> list:
    spec = json.loads((bdir / "batch.json").read_text())
    rows = []
    for r in spec["runs"]:
        d = bdir / "runs" / r["name"]
        s = json.loads((d / "run_summary.json").read_text()) if (d / "run_summary.json").is_file() else {}
        pw = (d / "power.log").read_text().strip().splitlines() if (d / "power.log").is_file() else []
        batt = next((ln.split("\t")[-1].split(";")[0].strip() for ln in reversed(pw) if "InternalBattery" in ln), "")
        src = next((ln.split("'")[1] for ln in reversed(pw) if "Now drawing from" in ln), "")
        sc = s.get("score") or {}
        rows.append({"run": r["name"], "arm": r["arm"], "budget": r.get("budget", 0), "status": s.get("status", "not started"), "end": s.get("end"),
                     "valid": s.get("valid"), "finished_picking": (sc.get("picking") or {}).get("finished"), "finished_heldout": (sc.get("heldout") or {}).get("finished"),
                     "pass_240_heldout": (sc.get("heldout") or {}).get("pass_240"), "passes_used": s.get("passes_used"), "python_runs": s.get("python_runs"),
                     "turns": s.get("turns"), "sim_steps": (s.get("sim_steps") or {}).get("total"), "input_tokens": (s.get("tokens") or {}).get("total_input"),
                     "output_tokens": (s.get("tokens") or {}).get("output_tokens"), "power_at_start": f"{src} {batt}".strip()})
    cols = list(rows[0]) if rows else []
    md = ["| " + " | ".join(c.replace("_", " ") for c in cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if v is None else str(v) for v in row.values()) + " |" for row in rows]
    common.write_json(bdir / "table.json", {"batch": spec["name"], "written": now(), "rows": rows})
    (bdir / "table.md").write_text(f"# Batch {spec['name']}\n\nWritten {now()} from the run folders by harness/batch.py.\n\n" + "\n".join(md) + "\n")
    return rows


def work(bdir: pathlib.Path) -> int:
    spec = json.loads((bdir / "batch.json").read_text())
    log = lambda text: print(f"{now()} {text}", flush=True)
    with open(bdir / ".lock", "w") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("another worker holds this batch; stopping"); return 4
        log(f"batch {spec['name']}: {len(spec['runs'])} runs")
        for r in spec["runs"]:
            d = bdir / "runs" / r["name"]
            if finished(d):
                log(f"{r['name']}: finished before, skipped"); continue
            d.mkdir(parents=True, exist_ok=True) if (d / "runner_config.json").is_file() else d.parent.mkdir(parents=True, exist_ok=True)
            pw = power()
            for f in (bdir / "power.log", d.parent / f"{r['name']}.power.log"):
                with open(f, "a") as out: out.write(f"{now()} {r['name']}\n{pw}\n")
            args = run_args(spec, r, d)
            log(f"{r['name']}: start: {' '.join(args)}")
            t0 = time.time()
            with open(d.parent / f"{r['name']}.log", "a") as out:
                p = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, cwd=str(common.WEIGHT_EDIT))
            if d.is_dir() and (d.parent / f"{r['name']}.power.log").is_file():
                with open(d / "power.log", "a") as out: out.write((d.parent / f"{r['name']}.power.log").read_text())
                (d.parent / f"{r['name']}.power.log").unlink()
            log(f"{r['name']}: exit {p.returncode} after {time.time() - t0:.0f} s")
            table(bdir)
            if p.returncode != 0 or not finished(d):
                log(f"{r['name']}: did not finish; the batch stops here (start it again to resume)"); return 3
        table(bdir)
        log("batch done")
    return 0


def start(bdir: pathlib.Path) -> dict:
    log = open(bdir / "batch.log", "a")
    p = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-s", PY, str(pathlib.Path(__file__).resolve()), "run", "--batch", str(bdir)],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(common.WEIGHT_EDIT), start_new_session=True)
    (bdir / "worker.pid").write_text(f"{p.pid}\n")
    return {"batch": str(bdir), "pid": p.pid, "log": str(bdir / "batch.log")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("--name", required=True); s.add_argument("--plan"); s.add_argument("--spec")
    s.add_argument("--root", default=str(common.RUNS)); s.add_argument("--editor", default="claude"); s.add_argument("--final-score", default="full")
    s.add_argument("--workers", type=int, default=8)
    for k in ("run", "table"):
        x = sub.add_parser(k); x.add_argument("--batch", required=True)
    a = ap.parse_args()
    if a.cmd == "start":
        bdir = pathlib.Path(a.root).resolve() / a.name
        if (bdir / "batch.json").is_file():
            if a.plan or a.spec: raise SystemExit(f"refused: {bdir}/batch.json exists; start it again without --plan or --spec to resume")
        else:
            if bool(a.plan) == bool(a.spec): raise SystemExit("give --plan or --spec")
            spec = json.loads(pathlib.Path(a.spec).read_text()) if a.spec else {"runs": plan(a.plan), "editor": a.editor, "final_score": a.final_score, "workers": a.workers}
            spec["name"] = a.name
            names = [r["name"] for r in spec["runs"]]
            if len(set(names)) != len(names): raise SystemExit("run names repeat")
            bdir.mkdir(parents=True, exist_ok=True)
            common.write_json(bdir / "batch.json", spec)
        print(json.dumps(start(bdir)))
    elif a.cmd == "run":
        sys.exit(work(pathlib.Path(a.batch).resolve()))
    else:
        for r in table(pathlib.Path(a.batch).resolve()): print(json.dumps(r))


if __name__ == "__main__":
    main()
