"""Extra input sets for the inputs & architecture experiments (inputs lead, 2026-10-21). Plan: rl2/orchestra/EXPERIMENT_PLAN.md.

Additive: the names below are NEW; realistic / oracle / oracle_plus keep their meaning (rl2/src/obs.py).
Reward A ends the episode on a 3 s stall and without a clock that rule is invisible (rl2/src/reward_a.py:21-23). Its
obs["stall"] is built from cumulative_progress (track-projected distance) which is PRIVILEGED. So:
  VALID sets carry an ODOMETER clock instead: obs["odo"] = [window fill (0..1), metres driven over the last 3 s /
  3 m (clipped 0..2)], metres = sum of v_x * dt * k over the agent steps in the window (v_x is "approximated",
  wheel odometry). Same format as the stall clock; it differs only when the car drives off the track direction.
  PRIVILEGED sets carry the true stall clock.

Realism classes follow docs/recorded_inputs.md:
  VALID = reconstructable / approximated only: telemetry v_x..beta, lidar ranges, BEV channels 0,1,2,3,6 (all
      "approximated" in docs/recorded_inputs.md section 2, incl. ch2 centreline), wet bands from BEV ch6, previous
      steering, odometer clock.
  PRIVILEGED = e_y, heading error, kappa previews, lidar categories, grip values, true stall clock.

Sets (vector layout in order; dims in SET_DIMS):
  x_rl        V  telem9 | lidar128 | wet16 | prev1 | odo2                          = 156   (realistic + stall)
  x_rl_path   V  x_rl | path preview 32 (BEV ch2 centreline offset + valid flag for 16 bands ahead)  = 188
  x_path      V  telem9 | path32 | wet16 | prev1 | odo2   (no lidar: preview-only ablation, realistic) = 60
  x_rl_s4     V  x_rl stacked over the last 4 agent steps (oldest first)        = 624
  x_kappa     P  telem16 | wet16 | prev1 | stall2 (curvature/e_y preview, no lidar)          = 35
  x_priv      P  telem16 | lidar128 | wet16 | prev1 | stall2 (oracle_plus without categories and grip) = 163
  x_bev       V  Dict: vec = telem9 | wet16 | prev1 | odo2 (28); bev = BEV ch [0,1,2,3,6] max-pooled to 5x48x48
  x_bev_rl    V  Dict: vec = x_rl (156); bev as x_bev
The BEV tensors are max-pooled 2x2 (thin boundary/centreline lines survive) and are in [0, 1].
"""
from __future__ import annotations

import collections
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy import ndimage

from obs import NUM_LIDAR, REALISTIC_TELEMETRY, _arr, _telemetry
from game.sensors.telemetry import FEATURE_NAMES

BEV_CHANNELS = (0, 1, 2, 3, 6)  # drivable, boundaries, centreline, obstacles, wet mask (all "approximated")
BEV_SHAPE = (len(BEV_CHANNELS), 48, 48)
PATH_BANDS = 16  # 5 m bands ahead, rows [75-5k, 80-5k) as in rl2/src/wet.py
STACK = 4
CAR_ROW, CAR_COL = 80, 48  # game/sensors/bev.py:26-27

SET_DIMS = {"x_rl": 156, "x_rl_path": 188, "x_path": 60, "x_rl_s4": 4 * 156, "x_kappa": 35, "x_priv": 163}
DICT_SETS = {"x_bev": 28, "x_bev_rl": 156}  # name -> vec dim
X_SETS = tuple(SET_DIMS) + tuple(DICT_SETS)
REALISM = {"x_rl": "VALID", "x_rl_path": "VALID", "x_path": "VALID", "x_rl_s4": "VALID", "x_kappa": "PRIVILEGED",
           "x_priv": "PRIVILEGED", "x_bev": "VALID", "x_bev_rl": "VALID"}
ODO_S, ODO_MIN_M, DT = 3.0, 3.0, 0.02  # same window/threshold as reward A (rl2/src/reward_a.py:35), env dt
# Index of the 128 lidar ranges inside the (per-frame) vector, for extractors that treat lidar as a 1D signal.
LIDAR_START = {"x_rl": 9, "x_rl_path": 9, "x_priv": 16, "x_bev_rl": 9}


def bev_small(bev: np.ndarray) -> np.ndarray:
    """(8,96,96) -> (5,48,48) float32: channels BEV_CHANNELS, 2x2 max-pool."""
    b = np.asarray(bev, dtype=np.float32)
    if b.shape != (8, 96, 96):
        raise ValueError(f"bev shape must be (8, 96, 96), got {b.shape}")
    sub = b[list(BEV_CHANNELS)]
    return sub.reshape(len(BEV_CHANNELS), 48, 2, 48, 2).max(axis=(2, 4))


def path_preview(bev: np.ndarray) -> np.ndarray:
    """float32[32]: for 16 bands of 5 m ahead, the centreline's lateral offset (cols - 48) / 48 and a valid flag.

    Uses only BEV channel 2 (centreline, "approximated") and only the connected centreline piece nearest the car, so
    other parts of the track visible in the grid are ignored. Bands without centreline pixels repeat the last
    offset (0 before the first) with flag 0.
    """
    b = np.asarray(bev)
    if b.shape != (8, 96, 96):
        raise ValueError(f"bev shape must be (8, 96, 96), got {b.shape}")
    line = b[2] > 0.5
    out = np.zeros(2 * PATH_BANDS, dtype=np.float32)
    if not line.any():
        return out
    labels, n = ndimage.label(line, structure=np.ones((3, 3), dtype=bool))
    rows, cols = np.nonzero(line)
    nearest = np.argmin((rows - CAR_ROW) ** 2 + (cols - CAR_COL) ** 2)
    own = labels == labels[rows[nearest], cols[nearest]]
    last = 0.0
    for k in range(PATH_BANDS):
        band = own[CAR_ROW - 5 * (k + 1):CAR_ROW - 5 * k]
        c = np.nonzero(band)[1]
        if c.size:
            last = float(c.mean() - CAR_COL) / CAR_COL
            out[PATH_BANDS + k] = 1.0
        out[k] = last
    return out


def _wet(obs):
    return _arr(obs, "wet", 16) if "wet" in obs else np.zeros(16, dtype=np.float32)


def _tail(obs, clock="odo"):
    """wet | prev_steer | clock; clock "odo" (VALID odometer) or "stall" (PRIVILEGED track-progress clock)."""
    stall = _arr(obs, clock, 2) if clock in obs else np.zeros(2, dtype=np.float32)
    prev = np.array([obs.get("prev_steer", 0.0)], dtype=np.float32)
    return [_wet(obs), prev, stall]


def _rl(obs):
    return [_telemetry(obs, REALISTIC_TELEMETRY), _arr(obs, "lidar_ranges", NUM_LIDAR)] + _tail(obs)


def frame(obs: Mapping[str, Any], set_name: str):
    """One frame of `set_name` (no stacking): float32 vector, or dict {vec, bev} for DICT_SETS."""
    if set_name in ("x_rl", "x_rl_s4"):
        parts = _rl(obs)
    elif set_name == "x_rl_path":
        parts = _rl(obs) + [path_preview(obs["bev"])]
    elif set_name == "x_path":
        parts = [_telemetry(obs, REALISTIC_TELEMETRY), path_preview(obs["bev"])] + _tail(obs)
    elif set_name == "x_kappa":
        parts = [_telemetry(obs, list(FEATURE_NAMES))] + _tail(obs, "stall")
    elif set_name == "x_priv":
        parts = [_telemetry(obs, list(FEATURE_NAMES)), _arr(obs, "lidar_ranges", NUM_LIDAR)] + _tail(obs, "stall")
    elif set_name == "x_bev":
        vec = np.concatenate([_telemetry(obs, REALISTIC_TELEMETRY)] + _tail(obs)).astype(np.float32)
        return {"vec": vec, "bev": bev_small(obs["bev"])}
    elif set_name == "x_bev_rl":
        return {"vec": np.concatenate(_rl(obs)).astype(np.float32), "bev": bev_small(obs["bev"])}
    else:
        raise ValueError(f"unknown x set {set_name!r}")
    return np.concatenate(parts).astype(np.float32, copy=True)


def observation_space(set_name: str) -> spaces.Space:
    if set_name in SET_DIMS:
        return spaces.Box(-np.inf, np.inf, shape=(SET_DIMS[set_name],), dtype=np.float32)
    if set_name in DICT_SETS:
        return spaces.Dict({"vec": spaces.Box(-np.inf, np.inf, shape=(DICT_SETS[set_name],), dtype=np.float32),
                            "bev": spaces.Box(0.0, 1.0, shape=BEV_SHAPE, dtype=np.float32)})
    raise ValueError(f"unknown x set {set_name!r}")


class XObsWrapper(gym.Wrapper):
    """Counterpart of envs.ObsSelectWrapper for X_SETS (same wet/grip/prev_steer preparation), plus frame stacking."""

    def __init__(self, env, set_name: str, k: int = 1):
        if set_name not in X_SETS:
            raise ValueError(f"unknown x set {set_name!r}")
        super().__init__(env)
        self.set_name = set_name
        self.observation_space = observation_space(set_name)
        self._stack = collections.deque(maxlen=STACK) if set_name.endswith("_s4") else None
        self.k = int(k)
        self._odo_window = max(1, int(round(ODO_S / (DT * self.k))))  # agent steps in 3 s
        self._odo = collections.deque(maxlen=self._odo_window)

    def _odo_obs(self, telem, reset):
        if reset:
            self._odo.clear()
        else:
            self._odo.append(float(telem[0]) * DT * self.k)  # v_x (FEATURE_NAMES[0]) x agent-step duration
        fill = len(self._odo) / self._odo_window
        made = sum(self._odo) / ODO_MIN_M
        return np.array([fill, min(max(made, 0.0), 2.0)], dtype=np.float32)

    def _convert(self, obs, reset=False):
        from wet import wet_ahead
        o = dict(obs)
        if "bev" in o:
            o["wet"] = wet_ahead(o["bev"])
        if "prev_steer" in o:
            o["prev_steer"] = float(np.asarray(o["prev_steer"], dtype=np.float32).ravel()[0])
        o["odo"] = self._odo_obs(np.asarray(o["telemetry"], dtype=np.float32).ravel(), reset)
        f = frame(o, self.set_name)
        if self._stack is None:
            return f
        if reset or not self._stack:
            self._stack.clear()
            self._stack.extend([f] * STACK)
        else:
            self._stack.append(f)
        return np.concatenate(list(self._stack)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._convert(obs, reset=True), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._convert(obs), r, term, trunc, info
