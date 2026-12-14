"""Vectorised env factory (task 0.12).

make_vec uses SubprocVecEnv (one process per worker, start_method="spawn", the macOS
default) unless subproc=False. Callers must run it under an `if __name__ == "__main__":`
guard. Each worker pins torch to 1 thread so 8 workers + the learner do not oversubscribe.

Wrapper order: RacecarGymEnv -> [RandomRestart] -> reward (by name, REWARDS) -> FailureTerminalWrapper -> PrevSteer
-> ActionRepeat(k) -> ObsSelect -> Monitor. Every step's info carries "termination_reason" and,
when the reward provides it, "reward_terms" summed over the k repeated sub-steps.
Plan v3 (rl2/orchestra/PLAN_v3.md, 2026-10-26), all additive:
  set "compact": the 45-number state of rl2/src/obs_compact.py takes the ObsSelect slot, and the game is built with
      sensors=False (no lidar, no picture; nothing in this chain reads them, and ObsSelectWrapper's wet_ahead is not used).
  sets "v1_hand", "v1_lidar", "v1_picture", "v1_hand2" (RL Agent V1, src/obs_valid.py V1_SETS; v1_hand2 added 2026-10-28,
      the hand-built car with the corrected cone block of src/perceive_v2.py): ValidObsWrapper takes the same slot as
      CompactObsWrapper; the game keeps its sensors (the default) because these sets read the lidar and the picture.
      Everything else in the chain is as for "compact".
  rewards "B1" to "B5": reward B stages 1 to 5 (rl2/src/reward_b.py).
  restart_p_focus: share of the random-point starts drawn in the hard zones (rl2/src/restart.py), default 0.
  restart_p_wet_bend: share of focused starts whose wet patch is moved onto a hard bend (rl2/src/restart.py), default 0.
  restart_p_line: None (default) = every episode starts on the line, as before. A number puts RandomRestartWrapper
      (rl2/src/restart.py) on the raw game, innermost, so a share 1 - p_line of episodes start at a random point.
      Training only: evaluation (rl2/src/evaluate.py) never passes it.
"""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import paths  # noqa: F401  (sets sys.path, blocks the old rl package)
from game.env.racecar_env import RacecarGymEnv
from obs import select, REALISTIC_DIM, ORACLE_DIM, ORACLE_PLUS_DIM
from evalset import assert_no_overlap
from prev_steer import PrevSteerWrapper
from wet import wet_ahead
from obs_x import X_SETS, XObsWrapper  # extra input sets (inputs lead, 2026-10-21): rl2/src/obs_x.py
from obs_compact import CompactObsWrapper  # plan v3 compact privileged state, 45 numbers
from obs_valid import V1_SETS, ValidObsWrapper  # RL Agent V1: the three valid input sets (src/obs_valid.py)

_DIMS = {"realistic": REALISTIC_DIM, "oracle": ORACLE_DIM, "oracle_plus": ORACLE_PLUS_DIM}
COMPACT_SETS = ("compact",)  # sets that read no lidar and no picture: the game runs with sensors=False

class ActionRepeatWrapper(gym.Wrapper):
    def __init__(self, env, k: int):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1: raise ValueError(f"k must be int>=1, got {k!r}")
        super().__init__(env); self.k = k
    def step(self, action):
        total, obs, term, trunc, info = 0.0, None, False, False, {}
        terms = {}
        for _ in range(self.k):
            obs, r, term, trunc, info = self.env.step(action); total += float(r)
            for name, value in info.get("reward_terms", {}).items():
                terms[name] = terms.get(name, 0.0) + float(value)
            if term or trunc: break
        if terms: info["reward_terms"] = terms
        return obs, total, term, trunc, info

class FailureTerminalWrapper(gym.Wrapper):
    """The env flags the off-track exit as truncated (game/env/racecar_env.py:484-487), so SB3
    bootstraps V(s) there as if driving continued (on_policy_algorithm.py TimeLimit.truncated).
    It is a failure: re-flag it terminated (terminal=False keeps the legacy flags). Only the step
    limit stays truncated. Always copies the env's termination_reason into info."""
    def __init__(self, env, terminal: bool = True):
        super().__init__(env); self.terminal = bool(terminal)
    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        reason = info.get("termination_reason") or self.env.unwrapped.last_transition.get("termination_reason", "")
        info["termination_reason"] = reason
        if self.terminal and reason == "off_track":
            term, trunc = True, False
        return obs, r, term, trunc, info

class ObsSelectWrapper(gym.Wrapper):
    def __init__(self, env, set_name: str):
        if set_name not in _DIMS: raise ValueError(f"unknown set_name {set_name!r}")
        super().__init__(env); self.set_name = set_name
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(_DIMS[set_name],), dtype=np.float32)
    def _convert(self, obs):
        o = dict(obs)
        if "bev" in o: o["wet"] = wet_ahead(o["bev"])
        surface = self.env.unwrapped.surface_field
        o["grip"] = np.array([surface.tarmac_mu, surface.wet_mu], dtype=np.float32)
        if "prev_steer" in o: o["prev_steer"] = float(np.asarray(o["prev_steer"], dtype=np.float32).ravel()[0])
        return select(o, self.set_name)
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options); return self._convert(obs), info
    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action); return self._convert(obs), r, term, trunc, info

def _reward_v0(env):
    from reward import RewardWrapper
    return RewardWrapper(env)

def _reward_a(env):
    from reward_a import RewardA
    return RewardA(env)

def _reward_a2(env):
    from reward_a2 import RewardA2
    return RewardA2(env)

def _reward_b1(env):
    from reward_b import RewardB
    return RewardB(env, stage=1)

def _reward_b2(env):
    from reward_b import RewardB
    return RewardB(env, stage=2)

def _reward_b3(env):
    from reward_b import RewardB
    return RewardB(env, stage=3)

def _reward_b4(env):
    from reward_b import RewardB
    return RewardB(env, stage=4)

def _reward_b5(env):
    from reward_b import RewardB
    return RewardB(env, stage=5)

def _reward_c(env):
    from reward_c import RewardC
    return RewardC(env)

REWARDS = {"v0": _reward_v0,  # -delta(adjusted_time) + 0.05*delta(progress) - 100 if unfinished (rl2/src/reward.py)
           "A": _reward_a,    # progress in seconds, crash/stall -31.9, lap +8.98 (rl2/src/reward_a.py)
           "A2": _reward_a2,  # A + back-dated stall cost 44.6 + heading-alignment potential (rl2/src/reward_a2.py)
           "B1": _reward_b1,  # plan v3 stage 1: progress at 50 s pace, crash -5, stall -6.98 (rl2/src/reward_b.py)
           "B2": _reward_b2,  # plan v3 stage 2: B1 + 1 s cost per second, crash -15, stall -20.95 (rl2/src/reward_b.py)
           "B3": _reward_b3,  # stage 3: B2 with crash -50, stall -69.8 (rl2/src/reward_b.py)
           "B4": _reward_b4,  # stage 4: progress - fines only, crash -40, stall -55.9 (rl2/src/reward_b.py)
           "B5": _reward_b5,  # stage 5: progress - fines, lap +9, crash -100, stall -139.7 (rl2/orchestra/REWARD_REVIEW.md)
           "C": _reward_c}  # seconds against the car's own pace (20.5 m/s), time cost 1/s, crash -100 (rl2/src/reward_c.py)
# Also accepted by _make_one: "C@<seconds>", reward C at that car's own lap time (analysis/reward_finetune/REVIEW.md).

def _reward_factory(reward):
    """REWARDS[reward]; or, for a name "C@<seconds>", reward C priced at that lap time (one pace per car, RL Agent V1 fine-tune;
    analysis/reward_finetune/REVIEW.md). A placeholder such as "C@FILL_T_PACE" fails here, before anything is built."""
    if reward in REWARDS: return REWARDS[reward]
    if isinstance(reward, str) and reward.startswith("C@"):
        t_pace = float(reward[2:])
        from reward_c import RewardC
        if not 30.0 <= t_pace <= 80.0: raise ValueError(f"reward {reward!r}: lap time must be between 30 and 80 s")
        return lambda env, _t=t_pace: RewardC(env, t_pace=_t)
    raise ValueError(f"unknown reward {reward!r}; known {sorted(REWARDS)} or 'C@<lap seconds>'")

def _check_p_line(restart_p_line):
    if restart_p_line is None: return None
    if isinstance(restart_p_line, bool) or not isinstance(restart_p_line, (int, float)) or not 0.0 <= float(restart_p_line) <= 1.0:
        raise ValueError(f"restart_p_line must be None or a number in [0, 1], got {restart_p_line!r}")
    return float(restart_p_line)

def _make_one(set_name, k, seed_i, reward="v0", offtrack_terminal=True, restart_p_line=None, restart_p_focus=0.0, restart_p_wet_bend=0.0):
    make_reward = _reward_factory(reward)  # unknown names (and unfilled placeholders) fail here
    p_line = _check_p_line(restart_p_line)
    def _init():
        if set_name in COMPACT_SETS:
            env = RacecarGymEnv(max_steps=4000, sensors=False)
        else:
            env = RacecarGymEnv(max_steps=4000, sensors=True)  # the default; the v1_* sets read the lidar and the picture
        if p_line is not None:
            from restart import RandomRestartWrapper
            env = RandomRestartWrapper(env, p_line=p_line, p_focus=float(restart_p_focus),
                                       p_wet_bend=float(restart_p_wet_bend))  # innermost: every outer wrapper sees the placed car
        env = make_reward(env)
        env = FailureTerminalWrapper(env, terminal=offtrack_terminal)
        env = PrevSteerWrapper(env)
        env = ActionRepeatWrapper(env, k)
        if set_name in COMPACT_SETS:
            env = CompactObsWrapper(env)
        elif set_name in V1_SETS:
            env = ValidObsWrapper(env, set_name, k)
        else:
            env = XObsWrapper(env, set_name, k) if set_name in X_SETS else ObsSelectWrapper(env, set_name)
        env = Monitor(env)
        # Store base seed; VecEnv.reset(seed) offsets per-env, and direct
        # env.reset(seed=seed_i) in tests uses the explicit seed.
        env.reset(seed=seed_i)
        return env
    return _init

def _worker(env_fn):
    """Runs inside the SubprocVecEnv child: 1 torch thread, then build the env."""
    def _init():
        import torch
        torch.set_num_threads(1)
        return env_fn()
    return _init

def make_vec(n: int, set_name: str, k: int, seed: int, subproc: bool = True, reward: str = "v0", offtrack_terminal: bool = True,
             restart_p_line=None, restart_p_focus=0.0, restart_p_wet_bend=0.0):
    if isinstance(n, bool) or not isinstance(n, int) or n < 1: raise ValueError(f"n must be int>=1, got {n!r}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1: raise ValueError(f"k must be int>=1, got {k!r}")
    if set_name not in _DIMS and set_name not in X_SETS and set_name not in COMPACT_SETS and set_name not in V1_SETS: raise ValueError(f"unknown set_name {set_name!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0: raise ValueError(f"seed must be int>=0, got {seed!r}")
    _check_p_line(restart_p_line)
    assert_no_overlap(range(seed, seed + n))  # expanded worker seeds seed..seed+n-1 vs DEV/FINAL
    fns = [_make_one(set_name, k, seed + i, reward, offtrack_terminal, restart_p_line, restart_p_focus,
                     restart_p_wet_bend) for i in range(n)]
    vec = SubprocVecEnv([_worker(f) for f in fns], start_method="spawn") if subproc else DummyVecEnv(fns)
    vec.seed(seed)  # SB3: worker i seeded seed+i on next reset
    return vec
