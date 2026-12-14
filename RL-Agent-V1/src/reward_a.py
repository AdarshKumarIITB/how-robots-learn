"""Reward A, "progress in seconds".

Units are seconds of lap time, priced at the expert's pace: V_REF = L / 40.9 s = 20.64 m/s
(classical_control/saved_lap_actions.npy laps in 40.9 s). Per env step (dt = 0.02 s):

    r = progress/V_REF - delta(penalty_time) + terminal
    progress = clip(delta(cumulative_progress), -1 m, +1 m); forward metres count only on track
               (|e_y| <= 4.8 m), backward metres always count, so cutting through grass never pays
    penalty_time = the game's own fines: 3 s per cone, 1 s per off-track second (game/env/timing.py:11-15)
    terminal = -CRASH on barrier, off-track exit or stall;  +FINISH on lap completion

Stall: net progress over the last 3 s below 3 m (0.5 x 2 m/s x 3 s) ends the episode as a failure, so
parking is never safe. It uses a window of net progress, so jitter cannot reset it.
Constants come from the training discount gamma(k=2, H=9) = 0.99556 per 0.04 s (rl2/src/gamma.py):
  HORIZON = 0.04 / -ln(0.99556) = 8.98 s, the discounted worth of driving on at reference pace.
  CRASH  = 40.9 - HORIZON = 31.9: a crash costs one whole expert lap; the lost future progress
           (HORIZON) is already felt through discounting, CRASH supplies the rest.
  FINISH = HORIZON = 8.98: the value a driver would have had by continuing, so the lap line is no cliff.
No per-second time cost: it made parking beat slow driving under reward v0.
Sets info["termination_reason"] = "stall" on a stall; the env's own reasons pass through otherwise.
Adds obs["stall"] = [window fill (0..1), net metres over the window / STALL_MIN_M (clipped 0..2)]. Without it
the stall is invisible: a 2026-10-21 smoke run (57k steps) learned to brake, because moving states happen
late in an episode, just before the unseen 3 s stall, so the critic rated moving below parking.
"""
from __future__ import annotations
import collections, math
import gymnasium as gym
import numpy as np
from gymnasium import spaces

T_EXPERT = 40.9
HORIZON = 0.04 / -math.log(1.0 - 2 * 0.02 / 9)
CRASH = T_EXPERT - HORIZON
FINISH = HORIZON
STALL_S, STALL_MIN_M = 3.0, 3.0
STEP_CLIP_M = 1.0  # 50 m/s x 0.02 s; guards against Frenet projection jumps


class RewardA(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        base = env.unwrapped
        self.v_ref = base.track.total_length / T_EXPERT
        self.off_limit = base.track.half_width + base.track.kerb_width
        self.window = int(round(STALL_S / base.dt))
        self.observation_space = spaces.Dict({**env.observation_space.spaces,
                                              "stall": spaces.Box(0.0, 2.0, shape=(2,), dtype=np.float32)})

    def _stall_obs(self, obs):
        out = dict(obs)
        fill = (len(self._history) - 1) / self.window
        made = (self._history[-1] - self._history[0]) / STALL_MIN_M
        out["stall"] = np.array([fill, min(max(made, 0.0), 2.0)], dtype=np.float32)
        return out

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped
        self._progress = float(base.cumulative_progress)
        self._penalty = 0.0
        self._history = collections.deque([self._progress], maxlen=self.window + 1)
        return self._stall_obs(obs), info

    def step(self, action):
        obs, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        progress = float(base.cumulative_progress)
        dp = min(max(progress - self._progress, -STEP_CLIP_M), STEP_CLIP_M)
        self._progress = progress
        if dp > 0 and abs(info["e_y"]) > self.off_limit:
            dp = 0.0
        penalty = float(info["timing"]["penalty_time"])
        d_penalty, self._penalty = penalty - self._penalty, penalty
        self._history.append(progress)

        reason = base.last_transition.get("termination_reason", "")
        stalled = len(self._history) > self.window and self._history[-1] - self._history[0] < STALL_MIN_M
        if not (terminated or truncated) and stalled:
            reason, terminated = "stall", True
        terminal = -CRASH if reason in ("barrier", "off_track", "stall") else FINISH if reason == "lap" else 0.0

        info["termination_reason"] = reason
        info["cumulative_progress"] = progress
        info["reward_terms"] = {"progress": dp / self.v_ref, "penalty": -d_penalty, "terminal": terminal}
        return self._stall_obs(obs), dp / self.v_ref - d_penalty + terminal, bool(terminated), bool(truncated), info
