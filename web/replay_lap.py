"""Replay a downloaded Apex browser lap with native Python."""

import argparse
import json
import math
from pathlib import Path
import sys

from build import ROOT, code_version, sources


def replay(lap, game_dir, sensors):
    sys.path.insert(0, str(game_dir.resolve().parent))
    from apex_browser import SCHEMA_VERSION, SETTINGS, lap_result, make_environment
    from game.dynamics.bicycle_model import VehicleCommand

    if lap["schema_version"] != SCHEMA_VERSION or lap["settings"] != SETTINGS:
        raise ValueError("Unsupported lap format or simulation settings.")
    if lap["game_version"] != code_version(sources(game_dir)):
        raise ValueError("The game code differs from the version that recorded this lap.")
    env = make_environment(sensors=sensors)
    env.reset(seed=lap["seed"])
    if env.seed_val != lap["world_seed"]:
        raise ValueError("The reset did not reproduce the original world seed.")

    info = None
    reason = "restart"
    commands = lap["commands"]
    for index, fields in enumerate(commands, 1):
        _, terminated, truncated, info = env.step(VehicleCommand(*fields))
        if terminated or truncated:
            if index != len(commands):
                raise ValueError(f"Replay ended at step {index}, before the last recorded command.")
            reason = env.last_transition["termination_reason"]

    if info is None:
        raise ValueError("Lap has no commands.")
    result = lap_result(env, info, reason)
    differences = [abs(x - y) for x, y in zip(env.model.get_state_array(), lap["final_state"], strict=True)]
    print(json.dumps({
        "seed": lap["seed"],
        "steps": len(commands),
        **result,
        "max_final_state_difference": float(max(differences)),
    }, indent=2))
    for name, actual in result.items():
        expected = lap["result"][name]
        matches = math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8) if isinstance(actual, float) else actual == expected
        if not matches:
            raise ValueError(f"{name} differs from the recording ({actual} vs {expected}).")
    if not all(diff <= 1e-8 for diff in differences):
        raise ValueError("The final vehicle state differs from the recording.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lap", type=Path)
    parser.add_argument("--game-dir", type=Path, default=ROOT / "game")
    parser.add_argument("--sensors", action="store_true", help="Compute lidar and bird's-eye observations during replay.")
    args = parser.parse_args()
    try:
        replay(json.loads(args.lap.read_text()), args.game_dir, args.sensors)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Replay failed: {error}\n")


if __name__ == "__main__":
    main()
