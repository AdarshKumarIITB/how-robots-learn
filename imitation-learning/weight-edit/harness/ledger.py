"""The run ledger: one JSON file per run, outside the editor's folder, read and written under a file lock.

It holds the fixed limits (pass budget, practice seeds, laps per pass), every pass, every refused or failed request,
every rule check, and whether the run is invalid. Only harness commands write it.
"""
from __future__ import annotations
import contextlib, datetime, fcntl, json, pathlib

import common


def path(run) -> pathlib.Path:
    return pathlib.Path(run) / "ledger.json"


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


@contextlib.contextmanager
def locked(run):
    p = path(run)
    if not p.is_file(): raise SystemExit(f"no run ledger at {p}; make the run with run_init.py first")
    with open(p.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        state = json.loads(p.read_text())
        try:
            yield state
        finally:
            common.write_json(p, state)
            fcntl.flock(lk, fcntl.LOCK_UN)


def read(run) -> dict:
    return json.loads(path(run).read_text())
