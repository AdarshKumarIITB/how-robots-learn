"""Teacher-student distillation and DAgger for Apex. Plan: ../PLAN.md.

Importing this package puts RL-Agent-V1/src first on sys.path and imports its `paths` module, which puts RL-Agent-V1
(so `game` is RL-Agent-V1/game, the same code as apex/game) on sys.path and blocks the old `rl` package
(RL-Agent-V1/src/paths.py:37-44). Nothing in RL-Agent-V1 or RL-PPO-Privileged-inputs is modified; their modules are
imported as they are: envs, obs_valid, obs_compact, restart, evaluate, evalset, train, gamma.
"""
from __future__ import annotations
import pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent          # .../imitation-learning/distill-dagger/dd
ROOT = HERE.parent                                       # .../imitation-learning/distill-dagger
APEX = ROOT.parents[1]                                   # .../apex
RLV1 = APEX / "RL-Agent-V1"
RLV1_SRC = RLV1 / "src"
RLV1_TOOLS = RLV1 / "tools"
TEACHER_DIR = APEX / "RL-PPO-Privileged-inputs" / "best"  # model.zip, vecnormalize.pkl, config.json (best/README.md)
RUNS = ROOT / "runs"

if str(RLV1_SRC) not in sys.path:
    sys.path.insert(0, str(RLV1_SRC))
if str(RLV1_TOOLS) not in sys.path:
    sys.path.append(str(RLV1_TOOLS))   # tools/score_model.py (imported by dd.dagger for the scoring of every round)
import paths  # noqa: E402,F401  (RL-Agent-V1/src/paths.py: game on sys.path, `rl` blocked)
