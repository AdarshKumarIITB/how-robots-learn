"""Score the published checkpoints on the lap sets used in the whitepaper."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PRIVILEGED = "RL-PPO-Privileged-inputs"
V1 = "RL-Agent-V1"
IMITATION = "imitation-learning"
TEACHER = f"{IMITATION}/distill-dagger/models"
CLONE = f"{IMITATION}/human-bc/frozen/cut_1s_mask"
EDIT = f"{CLONE}/edited.zip"
LIDAR = f"{V1}/models/lidar"
PICTURE = f"{V1}/models/picture"

# Model directory, first seed, last seed, published finishes, mean adjusted
# seconds (rounded to one decimal; zero finishers have no mean).
SUITES = {
    "rl-exam": (
        (f"{PRIVILEGED}/best", 50000, 50999, 956, 43.2),
        (LIDAR, 50000, 50999, 987, 44.1),
        (PICTURE, 50000, 50999, 959, 43.0),
    ),
    "teacher-dev": (
        (LIDAR, 10000, 10099, 99, 44.5),
        (f"{TEACHER}/lidar", 10000, 10099, 95, 44.3),
        (f"{TEACHER}/picture", 10000, 10099, 99, None),
    ),
    "edit-picking": (
        (CLONE, 30000, 30099, 0, None),
        (EDIT, 30000, 30099, 100, 71.1),
    ),
    "edit-confirm": (
        (CLONE, 95000, 95999, 0, None),
        (EDIT, 95000, 95999, 997, 71.1),
        (LIDAR, 95000, 95999, 988, 44.0),
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITES), help="default: run every suite")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=1, help="laps per model; 0 runs the full published set")
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0:
        parser.error("--workers must be positive and --limit must be nonnegative")

    environment = os.environ.copy()
    environment.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    suites = {args.suite: SUITES[args.suite]} if args.suite else SUITES
    mismatches = 0
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "score.json"
        for name, records in suites.items():
            print(f"\n{name}", flush=True)
            for model, start, end, expected_finishes, expected_time in records:
                last = min(end, start + args.limit - 1) if args.limit else end
                package = PRIVILEGED if model.startswith(PRIVILEGED + "/") else V1
                print(f"{model} · seeds {start}–{last}", flush=True)
                subprocess.run(
                    [sys.executable, str(ROOT / package / "tools/score_model.py"),
                     "--model", model, "--seeds", f"{start}-{last}", "--workers", str(args.workers),
                     "--out", str(output)],
                    check=True, cwd=ROOT, env=environment,
                )
                if last != end:
                    continue
                score = json.loads(output.read_text())
                mean = score["mean_adjusted"]
                if score["n_finished"] != expected_finishes or (
                    expected_time is not None and (mean is None or round(mean, 1) != expected_time)
                ):
                    print(f"Published result: {expected_finishes}/{end - start + 1}, {expected_time} s")
                    mismatches += 1
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
