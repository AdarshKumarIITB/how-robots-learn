"""Recheck the saved fixed-road lap with three serial, strict-clean replays.

Run from the repository root: python3 -m classical_control.proof
"""

from __future__ import annotations

import hashlib

import numpy as np

from classical_control.fixed_road import ACTIONS_PATH, DT, SEED, FrozenRoadEnv


def replay(actions: np.ndarray) -> dict:
    """Drive the fixed world from saved commands without feedback control."""
    env = FrozenRoadEnv(max_steps=max(2500, len(actions) + 1), dt=DT)
    observation, info = env.reset(seed=SEED)
    telemetry: list[np.ndarray] = []
    cone_hits = off_track = steps = 0
    lethal = lap = False
    try:
        for action in actions:
            steps += 1
            telemetry.append(np.asarray(observation["telemetry"], dtype=np.float32).copy())
            observation, terminated, truncated, info = env.step(action)
            cone_hits = int(info.get("cone_hits", cone_hits))
            off_track += int(bool(info.get("off_track", False)))
            lethal |= bool(info.get("collision_lethal", False))
            lap = bool(info.get("lap_completed", False))
            if lap or terminated or truncated:
                break
    finally:
        env.close()
    action_hash = hashlib.sha256(actions[:steps].tobytes()).hexdigest()
    telemetry_hash = hashlib.sha256(np.stack(telemetry).tobytes()).hexdigest()
    return {
        "steps": steps,
        "seconds": float(info["timing"]["adjusted_time"]),
        "penalty_seconds": float(info["timing"]["penalty_time"]),
        "lap": lap,
        "cones": cone_hits,
        "off_track": off_track,
        "lethal": lethal,
        "strict_clean": lap and cone_hits == 0 and off_track == 0 and not lethal,
        "action_hash": action_hash,
        "telemetry_hash": telemetry_hash,
    }


def main() -> int:
    actions = np.asarray(np.load(ACTIONS_PATH), dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 2:
        raise SystemExit("actions must have shape (steps, 2)")
    results = [replay(actions) for _ in range(3)]
    for index, result in enumerate(results, 1):
        print(
            f"{index}: strict_clean={result['strict_clean']} lap={result['lap']} "
            f"cones={result['cones']} off_track={result['off_track']} "
            f"lethal={result['lethal']} adjusted={result['seconds']:.2f}s "
            f"penalty=+{result['penalty_seconds']:.2f}s "
            f"action={result['action_hash'][:8]} telemetry={result['telemetry_hash'][:8]}"
        )
    stable = len({(r["action_hash"], r["telemetry_hash"]) for r in results}) == 1
    passed = all(r["strict_clean"] for r in results) and stable
    print(f"verdict: {'PASS' if passed else 'FAIL'} ({len(results)} runs, hash_stable={stable})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
