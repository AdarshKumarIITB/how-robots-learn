"""Watch the edited human clone, the original clone, or the RL lidar car."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parents[1] / "RL-Agent-V1" / "tools" / "watch.py"
CLONE = HERE.parent / "human-bc" / "frozen" / "cut_1s_mask"
MODELS = {"edited": CLONE / "edited.zip", "clone": CLONE}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--car", choices=("edited", "clone", "rl"), default="edited")
    parser.add_argument("--laps", type=int, default=0, help="zero continues until you close the window")
    parser.add_argument("--seed", type=int, help="seed for the first lap")
    parser.add_argument("--headless", action="store_true", help="drive without drawing the game window")
    args = parser.parse_args()

    car = ["--car", "lidar"] if args.car == "rl" else ["--model", str(MODELS[args.car])]
    command = [sys.executable, str(VIEWER), *car, "--laps", str(args.laps)]
    if args.seed is not None:
        command.extend(("--seed", str(args.seed)))
    if args.headless:
        command.append("--headless")
    try:
        raise SystemExit(subprocess.call(command))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
