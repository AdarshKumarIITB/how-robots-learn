"""The env chain of the RL students, rebuilt with a tee so one rollout gives both views.

RL-Agent-V1/src/envs.py:158-177 builds: RacecarGymEnv(sensors on) -> [RandomRestartWrapper] -> reward -> FailureTerminalWrapper
-> PrevSteerWrapper -> ActionRepeatWrapper(k) -> ValidObsWrapper -> Monitor. This module builds the same chain without
Monitor (it only records episode statistics) and with a Tee between ActionRepeat and ValidObsWrapper. The Tee keeps the
dict observation that ValidObsWrapper (the student's view) and CompactObsWrapper (the teacher's 45 numbers,
RL-Agent-V1/src/obs_compact.py:193-214) both read: telemetry, lidar_ranges, lidar_categories, bev, gear
(game/env/racecar_env.py:564-570), prev_steer (prev_steer.py:25-28) and stall (reward_a.py:46-53).
tests/test_dd_s2_chain.py checks that this chain and envs._make_one give identical observations.
"""
from __future__ import annotations
from typing import Optional, Tuple

import gymnasium as gym

import dd  # noqa: F401  (sys.path)
import envs
from game.env.racecar_env import RacecarGymEnv
from obs_valid import V1_SETS, ValidObsWrapper
from restart import RandomRestartWrapper

K = 2              # action repeat of every RL car and the teacher (best/config.json:24; configs/v1_lidar_s2.yaml)
MAX_STEPS = 4000   # simulator steps per episode, as envs._make_one (envs.py:160-162)
REWARD = "C"       # the teacher's reward (best/config.json:6); its stall clock equals reward A's (reward_c.py:22-23)


class Tee(gym.Wrapper):
    """Keeps the last dict observation handed to the wrapper above it (`last`)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.last = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.last = obs
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.last = obs
        return obs, r, term, trunc, info


def make_chain(set_name: str, k: int = K, reward: str = REWARD, restart_p_line: Optional[float] = None,
               offtrack_terminal: bool = True, max_steps: int = MAX_STEPS, seed: int = 0) -> Tuple[gym.Env, Tee]:
    """(env, tee). env returns the student's view (set_name in obs_valid.V1_SETS); tee.last is the dict both views read.
    restart_p_line None = every episode starts on the line (envs.py:163-166); a number puts RandomRestartWrapper innermost
    with p_focus 0 and p_wet_bend 0. The env is reset once with `seed`, as envs._make_one does (envs.py:180)."""
    if set_name not in V1_SETS:
        raise ValueError(f"unknown valid set {set_name!r}; known {V1_SETS}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be int>=1, got {k!r}")
    make_reward = envs._reward_factory(reward)  # envs.py:138-147: REWARDS[name] or "C@<seconds>"
    env = RacecarGymEnv(max_steps=int(max_steps), sensors=True)
    if restart_p_line is not None:
        env = RandomRestartWrapper(env, p_line=float(restart_p_line))  # innermost (restart.py:3, 126-127)
    env = make_reward(env)
    env = envs.FailureTerminalWrapper(env, terminal=bool(offtrack_terminal))
    env = envs.PrevSteerWrapper(env)
    env = envs.ActionRepeatWrapper(env, k)
    tee = Tee(env)
    env = ValidObsWrapper(tee, set_name, k)
    env.reset(seed=seed)
    return env, tee
