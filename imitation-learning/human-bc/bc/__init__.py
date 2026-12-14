"""Behaviour cloning of the human driver on the lidar car. Only this folder is written; everything else is imported as it is.

Importing this package puts imitation-learning/distill-dagger on sys.path and imports its `dd` package, which puts
RL-Agent-V1/src and the game code on sys.path (imitation-learning/distill-dagger/dd/__init__.py).
"""
from __future__ import annotations
import pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent          # .../imitation-learning/human-bc/bc
ROOT = HERE.parent                                      # .../imitation-learning/human-bc
APEX = ROOT.parents[1]                                  # .../apex
DISTILL = APEX / "imitation-learning" / "distill-dagger"
DEMOS = APEX / "data" / "demonstrations"
DATA, RUNS, RESULTS = ROOT / "data", ROOT / "runs", ROOT / "results"

if str(DISTILL) not in sys.path:
    sys.path.insert(0, str(DISTILL))
import dd  # noqa: E402,F401
