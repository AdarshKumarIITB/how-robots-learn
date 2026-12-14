"""The three input sets of RL Agent V1 (DESIGN.md sections 3 and 4): what a real car could have, and nothing else.

Set names: v1_hand, v1_lidar, v1_picture, v1_hand2. All share one car block, then add their own sensor part.

  car block (30), in this order
    car (9)       forward speed, sideways speed, yaw rate, steering angle, forward acceleration, sideways acceleration,
                  previous pedal, previous steer, sideslip angle (the same 9 as the privileged car, same order;
                  telemetry is picked BY NAME; previous steer comes from obs["prev_steer"])
    history (18)  those 9 numbers one agent step ago, then two agent steps ago (at reset both are copies of the current frame)
    odometer (3)  window fill (0..1), metres driven over the last 3 s / 3 m (clipped 0..2), exactly as
                  obs_x.XObsWrapper._odo_obs; lap share = metres driven since reset / 844.16 (clipped 0..1)
                  (metres = sum of forward speed x 0.02 s x k per agent step)
  v1_hand     car block | perceive() 36 = road (4), road ahead (17), cones (12), wet (3)        = CAR_BLOCK_DIM + 36
  v1_lidar    car block | 128 lidar ranges (distance / 80 m) | 16 wet bands (wet.wet_ahead)   = CAR_BLOCK_DIM + 144
  v1_picture  Dict: vec = car block; bev = picture channels 0, 1, 3, 6, 2x2 max-pooled to (4, 48, 48), in [0, 1]
  v1_hand2    as v1_hand, but the 36 numbers come from src/perceive_v2.py: the same road, road ahead and wet numbers,
              and a corrected cone block (only cones on the car's own road, side measured from the road middle / 4,
              nearest along the road first). Added 2026-10-28; v1_hand itself is unchanged.

What this module reads from the game's observation: the telemetry entries named above, the lidar ranges, picture channels
0, 1, 3, 6 (and 7, which only the hand-built function may use as a gate), and obs["prev_steer"]. It reads nothing else.
tests/test_obs_valid.py checks that this file never names the entries a real car cannot have.

DESIGN.md calls the car block 31 numbers; its own parts (9 + 18 + 3) add up to 30. The block is built from those parts and
every size below is derived from them, so the totals are 66 (hand, hand2), 174 (lidar), vec 30 (picture).
"""
from __future__ import annotations

import collections
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game.sensors.telemetry import FEATURE_NAMES
from obs import NUM_LIDAR
from obs_x import DT, ODO_MIN_M, ODO_S
from wet import wet_ahead

V1_SETS = ("v1_hand", "v1_lidar", "v1_picture", "v1_hand2")
HAND_SETS = {"v1_hand": "perceive", "v1_hand2": "perceive_v2"}   # set -> module whose perceive() makes the 36 numbers
LAP_M = 844.16                      # the lap length in metres (lap share divisor)
PERCEIVE_DIM = 36                   # road 4 + road ahead 17 + cones 12 + wet 3 (src/perceive.py)
WET_BANDS = 16
BEV_CHANNELS = (0, 1, 3, 6)         # drivable road, edges, cones, wet look
BEV_GATE_CHANNEL = 7                # in-map mask: handed to the hand-built function only, as a gate
BEV_SHAPE = (len(BEV_CHANNELS), 48, 48)

_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}
_CAR_TELEM = np.array([_IDX[n] for n in ("v_x", "v_y", "omega", "delta", "a_x", "a_y", "applied_u_long")])
_BETA = _IDX["beta"]
_VX = _IDX["v_x"]

CAR_DIM, HISTORY_DIM, ODO_DIM = 9, 18, 3
CAR_BLOCK_DIM = CAR_DIM + HISTORY_DIM + ODO_DIM
SET_DIMS = {"v1_hand": CAR_BLOCK_DIM + PERCEIVE_DIM, "v1_lidar": CAR_BLOCK_DIM + NUM_LIDAR + WET_BANDS,
            "v1_hand2": CAR_BLOCK_DIM + PERCEIVE_DIM}
DICT_SETS = {"v1_picture": CAR_BLOCK_DIM}   # name -> vec size
# Where the 128 lidar ranges sit inside the v1_lidar vector (the lidar_cnn extractor needs it).
LIDAR_START = {"v1_lidar": CAR_BLOCK_DIM}

# ---- names, for the page: one plain label per number -------------------------------------------------------------
CAR_NAMES = ("forward speed", "sideways speed", "yaw rate", "steering angle", "forward acceleration",
             "sideways acceleration", "previous pedal", "previous steer", "sideslip angle")
HISTORY_NAMES = tuple(f"{n}, {ago} step{'s' if ago > 1 else ''} ago" for ago in (1, 2) for n in CAR_NAMES)
ODO_NAMES = ("odometer window fill", "odometer metres in the last 3 s", "lap share driven")
CAR_BLOCK_NAMES = CAR_NAMES + HISTORY_NAMES + ODO_NAMES
PERCEIVE_NAMES = (
    # road (4)
    "sideways position on the road", "heading to the road", "gap to the left edge", "gap to the right edge",
    # road ahead (17): 16 bands of 5 m, then the reach
    *(f"road middle {5 * k} to {5 * k + 5} m ahead" for k in range(16)), "road reach",
    # cones (12): the 4 nearest, each 3 numbers
    *(f"cone {i} {part}" for i in range(1, 5) for part in ("distance ahead", "side offset", "present")),
    # wet (3)
    "distance to wet start", "distance to wet end", "in wet patch")
# v1_hand2 (src/perceive_v2.py): only the cone side changes meaning (from the road middle, not from the car)
PERCEIVE_NAMES_V2 = tuple(n.replace("side offset", "side from the road middle") for n in PERCEIVE_NAMES)
LIDAR_NAMES = tuple(f"lidar beam {i + 1} at {a:+.1f} degrees" for i, a in enumerate(np.linspace(-135.0, 135.0, NUM_LIDAR)))
WET_BAND_NAMES = tuple(f"wet share {5 * k} to {5 * k + 5} m ahead" for k in range(WET_BANDS))
BEV_NAMES = ("drivable road", "road edges", "cones", "wet look")   # picture channels, in BEV_CHANNELS order

NAMES = {"v1_hand": CAR_BLOCK_NAMES + PERCEIVE_NAMES,
         "v1_hand2": CAR_BLOCK_NAMES + PERCEIVE_NAMES_V2,
         "v1_lidar": CAR_BLOCK_NAMES + LIDAR_NAMES + WET_BAND_NAMES,
         "v1_picture": CAR_BLOCK_NAMES}        # names of "vec"; the picture channels are BEV_NAMES

_CAR_SLICES = {"car": slice(0, 9), "history": slice(9, 27), "odometer": slice(27, 30)}
SLICES = {
    "v1_hand": {**_CAR_SLICES, "road": slice(30, 34), "road ahead": slice(34, 51), "cones": slice(51, 63),
                "wet": slice(63, 66)},
    "v1_lidar": {**_CAR_SLICES, "lidar": slice(30, 158), "wet": slice(158, 174)},
    "v1_picture": dict(_CAR_SLICES),           # slices of "vec"
}
SLICES["v1_hand2"] = dict(SLICES["v1_hand"])
for _s, _n in SET_DIMS.items():
    assert len(NAMES[_s]) == _n and max(sl.stop for sl in SLICES[_s].values()) == _n, _s
assert len(CAR_BLOCK_NAMES) == CAR_BLOCK_DIM == len(NAMES["v1_picture"]) == SLICES["v1_picture"]["odometer"].stop
assert len(set(CAR_BLOCK_NAMES)) == CAR_BLOCK_DIM and LIDAR_START["v1_lidar"] == SLICES["v1_lidar"]["lidar"].start


def observation_space(set_name: str) -> spaces.Space:
    if set_name in SET_DIMS:
        return spaces.Box(-np.inf, np.inf, shape=(SET_DIMS[set_name],), dtype=np.float32)
    if set_name in DICT_SETS:
        return spaces.Dict({"vec": spaces.Box(-np.inf, np.inf, shape=(DICT_SETS[set_name],), dtype=np.float32),
                            "bev": spaces.Box(0.0, 1.0, shape=BEV_SHAPE, dtype=np.float32)})
    raise ValueError(f"unknown valid set {set_name!r}; known {V1_SETS}")


def car_numbers(telemetry, prev_steer) -> np.ndarray:
    """float32[9]: the car numbers in the privileged order. telemetry: the 16-entry telemetry vector."""
    telem = np.asarray(telemetry, dtype=np.float32).ravel()
    if telem.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"telemetry must have {len(FEATURE_NAMES)} elements, got {telem.shape}")
    out = np.empty(CAR_DIM, dtype=np.float32)
    out[0:7] = telem[_CAR_TELEM]
    out[7] = 0.0 if prev_steer is None else float(np.asarray(prev_steer, dtype=np.float32).ravel()[0])
    out[8] = telem[_BETA]
    return out


def bev_pooled(bev) -> np.ndarray:
    """(8,96,96) -> (4,48,48) float32 in [0,1]: channels BEV_CHANNELS, 2x2 max-pool (max keeps 1-cell cones alive)."""
    b = np.asarray(bev, dtype=np.float32)
    if b.shape != (8, 96, 96):
        raise ValueError(f"bev shape must be (8, 96, 96), got {b.shape}")
    pooled = b[list(BEV_CHANNELS)].reshape(len(BEV_CHANNELS), 48, 2, 48, 2).max(axis=(2, 4))
    return np.clip(pooled, 0.0, 1.0)


def _bev_for_hand_built(bev) -> np.ndarray:
    """A copy of the picture holding only the channels the hand-built function may read (0, 1, 3, 6, and the gate 7)."""
    b = np.asarray(bev, dtype=np.float32)
    if b.shape != (8, 96, 96):
        raise ValueError(f"bev shape must be (8, 96, 96), got {b.shape}")
    keep = list(BEV_CHANNELS) + [BEV_GATE_CHANNEL]
    out = np.zeros_like(b)
    out[keep] = b[keep]
    return out


class ValidObsWrapper(gym.Wrapper):
    """Sits where CompactObsWrapper sits (after ActionRepeat, before Monitor). Keeps the two-step history and the
    odometer, resets both on reset, and builds the vector (v1_hand, v1_lidar) or the dict (v1_picture).
    It never touches env.unwrapped: everything comes from the observation it is handed."""

    def __init__(self, env: gym.Env, set_name: str, k: int = 1):
        if set_name not in V1_SETS:
            raise ValueError(f"unknown valid set {set_name!r}; known {V1_SETS}")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be int>=1, got {k!r}")
        super().__init__(env)
        self.set_name, self.k = set_name, k
        self.observation_space = observation_space(set_name)
        self._perceive = None
        if set_name == "v1_hand":
            from perceive import perceive   # lazy: only the hand-built car needs src/perceive.py
            self._perceive = perceive
        elif set_name == "v1_hand2":
            from perceive_v2 import perceive   # lazy: the second hand-built car (corrected cone block)
            self._perceive = perceive
        self._window = max(1, int(round(ODO_S / (DT * k))))   # agent steps in 3 s, as obs_x.XObsWrapper
        self._odo = collections.deque(maxlen=self._window)
        self._metres = 0.0
        self._frames = None   # (car now, car 1 step ago, car 2 steps ago)

    def _block(self, obs: Mapping[str, Any], reset: bool) -> np.ndarray:
        telem = np.asarray(obs["telemetry"], dtype=np.float32).ravel()
        car = car_numbers(telem, obs.get("prev_steer"))
        step_m = float(telem[_VX]) * DT * self.k          # forward speed x agent-step duration
        if reset or self._frames is None:
            self._odo.clear()
            self._metres = 0.0
            self._frames = (car, car, car)
        else:
            self._odo.append(step_m)
            self._metres += step_m
            self._frames = (car, self._frames[0], self._frames[1])
        fill = len(self._odo) / self._window
        made = sum(self._odo) / ODO_MIN_M
        odo = np.array([fill, min(max(made, 0.0), 2.0), min(max(self._metres / LAP_M, 0.0), 1.0)], dtype=np.float32)
        return np.concatenate([*self._frames, odo]).astype(np.float32)

    def _convert(self, obs: Mapping[str, Any], reset: bool = False):
        block = self._block(obs, reset)
        if self.set_name == "v1_picture":
            return {"vec": block, "bev": bev_pooled(obs["bev"])}
        if self.set_name in HAND_SETS:
            seen = np.asarray(self._perceive(_bev_for_hand_built(obs["bev"])), dtype=np.float32).ravel()
            if seen.shape != (PERCEIVE_DIM,):
                raise ValueError(f"perceive() must return {PERCEIVE_DIM} numbers, got {seen.shape}")
            return np.concatenate([block, seen]).astype(np.float32)
        lidar = np.asarray(obs["lidar_ranges"], dtype=np.float32).ravel()
        if lidar.shape != (NUM_LIDAR,):
            raise ValueError(f"lidar_ranges must have {NUM_LIDAR} elements, got {lidar.shape}")
        return np.concatenate([block, lidar, wet_ahead(obs["bev"])]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._convert(obs, reset=True), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._convert(obs), r, term, trunc, info
