"""Lap seeds of the data episodes (PLAN.md, Decision 5).

episode seed = BASE + ROUND_STRIDE * round + WORKER_STRIDE * worker + episode, with 10 workers and up to 10,000 episodes
per worker per round. The world of a lap is a deterministic function of the reset seed (game/env/racecar_env.py:173-177) and
so is the random-restart draw (restart.py:33, 147-148), so every data episode can be replayed from its seed.

Rounds 0-8 are the DAgger run (0 = stage 0). The plain-cloning control uses rounds 10-18 (10 = its stage 0), so the two
runs never share a lap. The control's student-driven probe blocks (PLAN.md section 7, "Drift": scored, never trained on)
use rounds 20-28. Scored sets never appear: picking 30000-30099, dev 10000-10099, final 20000-20199
(RL-Agent-V1/src/evalset.py:7-11); check_seeds() asserts it with evalset.assert_no_overlap (evalset.py:15-18).
Seeds from round 9 on exceed 1,000,000, the range tools/watch.py draws its unscored viewing laps from (watch.py:11-12);
those laps are never scored, so the overlap does not matter.
"""
from __future__ import annotations
from typing import Iterable, List

import dd  # noqa: F401
from evalset import DEV_SEEDS, FINAL_SEEDS, SEL_SEEDS, assert_no_overlap

BASE = 100_000
ROUND_STRIDE = 100_000
WORKER_STRIDE = 10_000
MAX_WORKERS = ROUND_STRIDE // WORKER_STRIDE   # 10
MAX_EPISODES = WORKER_STRIDE                  # 10,000 per worker per round
CONTROL_OFFSET = 10                           # control round i uses round index 10 + i
PROBE_OFFSET = 20                             # the control's student-driven probe after round i uses round index 20 + i


def episode_seed(round_i: int, worker: int, episode: int) -> int:
    if not (0 <= worker < MAX_WORKERS):
        raise ValueError(f"worker must be in [0, {MAX_WORKERS}), got {worker}")
    if not (0 <= episode < MAX_EPISODES):
        raise ValueError(f"episode must be in [0, {MAX_EPISODES}), got {episode}")
    if round_i < 0:
        raise ValueError(f"round must be >= 0, got {round_i}")
    return BASE + ROUND_STRIDE * int(round_i) + WORKER_STRIDE * int(worker) + int(episode)


def control_round(i: int) -> int:
    return CONTROL_OFFSET + int(i)


def probe_round(i: int) -> int:
    return PROBE_OFFSET + int(i)


def round_seeds(round_i: int, workers: int, episodes_per_worker: int) -> List[int]:
    return [episode_seed(round_i, w, e) for w in range(workers) for e in range(episodes_per_worker)]


def check_seeds(seeds: Iterable[int]) -> List[int]:
    """The seeds as a list; raises if any repeats or touches a scored set."""
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("data seeds repeat")
    assert_no_overlap(seeds)                                      # picking, dev and final (evalset.py:12, 15-18)
    bad = sorted(set(seeds) & (set(FINAL_SEEDS) | set(DEV_SEEDS) | set(SEL_SEEDS)))
    if bad:
        raise ValueError(f"data seeds touch a scored set: {bad[:5]}")
    return seeds
