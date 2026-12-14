"""Wrapper appending previous steering action to a Dict observation."""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class PrevSteerWrapper(gym.Wrapper):
    """Add ``prev_steer`` (float32[1]) = steering (action[0]) of prior step.

    0.0 after reset; after ``step(a_t)`` the returned observation carries
    ``a_t[0]``, so the observation consumed at step t+1 equals action t.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError("PrevSteerWrapper requires a Dict observation_space")
        self.observation_space = spaces.Dict({
            **env.observation_space.spaces,
            "prev_steer": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
        })
        self._prev_steer = np.float32(0.0)

    def _augment(self, obs):
        out = dict(obs)
        out["prev_steer"] = np.array([self._prev_steer], dtype=np.float32)
        return out

    def reset(self, *, seed=None, options=None):
        self._prev_steer = np.float32(0.0)
        obs, info = self.env.reset(seed=seed, options=options)
        return self._augment(obs), info

    def step(self, action):
        steer = np.asarray(action, dtype=np.float32)[0]
        if not np.isfinite(steer):
            raise ValueError(f"non-finite steering action: {steer}")
        self._prev_steer = np.float32(np.clip(steer, -1.0, 1.0))
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs), reward, terminated, truncated, info
