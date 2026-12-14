"""Paths shared by training, evaluation and playback."""
from __future__ import annotations
import pathlib, sys

SRC = pathlib.Path(__file__).resolve().parent
RL2 = SRC.parent
APEX = RL2.parent  # shared simulator lives at the repository root
OLD_RL = APEX / "rl"          # only used to REFUSE paths; nothing is ever read from it

RUNS = RL2 / "runs"
CONFIGS = RL2 / "configs"


def setup_path() -> None:
    """Put APEX (for game/, classical_control/) and SRC (training modules) on sys.path."""
    for p in (str(APEX), str(SRC)):
        if p not in sys.path:
            sys.path.insert(0, p)
    common_source = str(APEX / "RL-Agent-V1" / "src")
    if common_source not in sys.path:
        sys.path.append(common_source)


def check_inside_rl2(path) -> pathlib.Path:
    """Return the resolved path; raise ValueError if it lies inside the old APEX/rl tree."""
    p = pathlib.Path(path).resolve()
    if p == OLD_RL or OLD_RL in p.parents:
        raise ValueError(f"refusing path inside the old rl/ tree: {p}")
    return p


setup_path()
