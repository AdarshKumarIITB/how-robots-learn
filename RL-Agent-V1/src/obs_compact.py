"""Compact privileged observation: 45 numbers (plan v3, section 3a; build task 2).
Proposed set name "compact"; not yet wired into rl2/src/envs.py (a later integration task does that).

Replaces the 548-number oracle_plus set with a short list of the things a driver needs. Layout, in this order:

  car (9)     v_x, v_y, omega, delta, a_x, a_y, applied_u_long, prev_steer, beta   (telemetry by name; prev_steer
              from obs["prev_steer"], added by rl2/src/prev_steer.py)
  track (4)   e_y, sin_epsi, cos_epsi (telemetry by name), lap fraction = cumulative_progress / L clipped to [0, 1]
  road (12)   centreline curvature at s + 0, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120 m (wraps at the lap end), x 20
  cones (12)  the 4 nearest cones still standing with distance ahead d = (s_cone - s) mod L under 100 m, nearest
              first, each (d / 100, e_y_cone / 4, 1); empty slots are (1, 0, 0)
  wet (6)     distance ahead to wet start and to wet end, each clipped to [0, 150] m and divided by 150; in-wet flag
              (same test as game/env/surface.py:74); wet grip; tarmac grip; grip under the car now (surface query)
  stall (2)   obs["stall"] from rl2/src/reward_a.py (zeros when absent)

Ground truth comes from the base env (env.unwrapped): track, surface_field, obstacle_manager, _latest_frenet,
cumulative_progress. obs and the base env must be at the same step (true inside the wrapper, which sits after
ActionRepeat, so both are the last sub-step). Cone (s, e_y) come from projecting each cone once per reset; whether a
cone is knocked over is read live every step. No lidar or bird's-eye picture is read here.
"""
from __future__ import annotations

import weakref
from typing import Any, Mapping, NamedTuple, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game.sensors.telemetry import FEATURE_NAMES

COMPACT_DIM = 45
CURV_AHEAD_M = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 120.0)
CURV_SCALE = 20.0
N_CONES = 4
CONE_RANGE_M = 100.0
CONE_EY_SCALE = 4.0
WET_RANGE_M = 150.0

# Where each group sits in the 45-number vector.
SLICES = {"car": slice(0, 9), "track": slice(9, 13), "road": slice(13, 25), "cones": slice(25, 37),
          "wet": slice(37, 43), "stall": slice(43, 45)}

_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}
_CAR_A = np.array([_IDX[n] for n in ("v_x", "v_y", "omega", "delta", "a_x", "a_y", "applied_u_long")])
_BETA = _IDX["beta"]
_TRACK = np.array([_IDX[n] for n in ("e_y", "sin_epsi", "cos_epsi")])
_AHEAD = np.asarray(CURV_AHEAD_M, dtype=np.float64)
_CONE_PAD = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), N_CONES)

COMPACT_NAMES = (
    # car (9)
    "forward speed", "sideways speed", "yaw rate", "steering angle", "forward acceleration",
    "sideways acceleration", "previous pedal", "previous steer", "sideslip angle",
    # track (4)
    "distance from centreline", "heading error (sine)", "heading error (cosine)", "share of lap done",
    # road ahead (12)
    *(f"road curvature {int(d)} m ahead" for d in CURV_AHEAD_M),
    # cones ahead (12)
    *(f"cone {i} {part}" for i in range(1, N_CONES + 1)
      for part in ("distance ahead", "side offset", "present")),
    # wet patch (6)
    "distance to wet start", "distance to wet end", "in wet patch", "wet grip", "tarmac grip", "grip under car",
    # stall clock (2)
    "stall clock fill", "stall clock progress",
)
assert len(COMPACT_NAMES) == COMPACT_DIM and len(set(COMPACT_NAMES)) == COMPACT_DIM


class _Curvature:
    """Centreline curvature from the track's own splines (game/env/track.py:227-228), same formula as the telemetry
    preview (game/sensors/telemetry.py:74-78). Evaluates the spline pieces directly: about 10x faster than four
    CubicSpline calls, equal up to float rounding."""

    def __init__(self, track) -> None:
        cx, cy = track._cs_x, track._cs_y
        if not np.array_equal(cx.x, cy.x):
            raise ValueError("track splines must share breakpoints")
        self.bp = np.ascontiguousarray(cx.x, dtype=np.float64)
        self.c = np.stack([cx.c, cy.c]).astype(np.float64)  # (2 axes, 4 powers, pieces)
        self.last = self.c.shape[2] - 1
        self.length = float(track.total_length)

    def at(self, s: np.ndarray) -> np.ndarray:
        s = np.mod(s, self.length)
        i = np.searchsorted(self.bp, s, side="right") - 1
        np.clip(i, 0, self.last, out=i)
        t = s - self.bp[i]
        c = self.c[:, :, i]
        d1 = (3.0 * c[:, 0] * t + 2.0 * c[:, 1]) * t + c[:, 2]
        d2 = 6.0 * c[:, 0] * t + 2.0 * c[:, 1]
        dx, dy = d1
        ddx, ddy = d2
        return (dx * ddy - dy * ddx) / (dx * dx + dy * dy) ** 1.5


_CURV_CACHE: "weakref.WeakKeyDictionary[Any, _Curvature]" = weakref.WeakKeyDictionary()


def _curvature_for(track) -> _Curvature:
    cur = _CURV_CACHE.get(track)
    if cur is None:
        cur = _CURV_CACHE[track] = _Curvature(track)
    return cur


class ConeTable(NamedTuple):
    """Cones of one episode: the obstacle list it was built from (and its length then), the cone objects, and
    their track (s, e_y)."""
    source: list
    n_source: int
    cones: Tuple[Any, ...]
    s: np.ndarray
    e_y: np.ndarray


def _stale(cones: Optional[ConeTable], base_env) -> bool:
    """True when the table is missing or the obstacle list was replaced or grew/shrank since it was built."""
    current = base_env.obstacle_manager.obstacles
    return cones is None or cones.source is not current or cones.n_source != len(current)


def cone_table(base_env) -> ConeTable:
    """Project every cone onto the track once. Call after each reset (cones are re-drawn every reset)."""
    track = base_env.track
    source = base_env.obstacle_manager.obstacles
    cones = tuple(o for o in source if o.category == "cone")
    s = np.empty(len(cones), dtype=np.float64)
    ey = np.empty(len(cones), dtype=np.float64)
    for j, o in enumerate(cones):
        p = track.project(float(o.pos[0]), float(o.pos[1]))
        s[j], ey[j] = p.s, p.e_y
    return ConeTable(source, len(source), cones, s, ey)


def compact_frame(obs: Mapping[str, Any], base_env, cones: Optional[ConeTable] = None) -> np.ndarray:
    """The 45-number float32 vector for one step. obs: the dict the wrapper receives (telemetry, prev_steer, stall);
    base_env: env.unwrapped at the same step; cones: cone_table(base_env) from this episode (built here if None or
    if the obstacle list was replaced or changed length)."""
    if _stale(cones, base_env):
        cones = cone_table(base_env)
    telem = np.asarray(obs["telemetry"], dtype=np.float32).ravel()
    if telem.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"obs['telemetry'] must have {len(FEATURE_NAMES)} elements, got {telem.shape}")
    track = base_env.track
    length = float(track.total_length)
    frenet = base_env._latest_frenet
    s, e_y = float(frenet.s), float(frenet.e_y)
    out = np.empty(COMPACT_DIM, dtype=np.float32)

    # car (9)
    out[0:7] = telem[_CAR_A]
    prev = obs.get("prev_steer")
    out[7] = 0.0 if prev is None else float(np.asarray(prev, dtype=np.float32).ravel()[0])
    out[8] = telem[_BETA]
    # track (4)
    out[9:12] = telem[_TRACK]
    out[12] = min(max(float(base_env.cumulative_progress) / length, 0.0), 1.0)
    # road ahead (12)
    out[13:25] = _curvature_for(track).at(s + _AHEAD) * CURV_SCALE
    # cones ahead (12)
    out[25:37] = _CONE_PAD
    n = len(cones.cones)
    if n:
        standing = ~np.fromiter((o.is_dislodged for o in cones.cones), dtype=bool, count=n)
        d = np.mod(cones.s - s, length)
        idx = np.flatnonzero(standing & (d < CONE_RANGE_M))
        if idx.size:
            idx = idx[np.argsort(d[idx], kind="stable")[:N_CONES]]
            k = idx.size
            block = out[25:25 + 3 * k].reshape(k, 3)
            block[:, 0] = d[idx] / CONE_RANGE_M
            block[:, 1] = cones.e_y[idx] / CONE_EY_SCALE
            block[:, 2] = 1.0
    # wet patch (6)
    surface = base_env.surface_field
    w0, w1 = float(surface.wet_s_range[0]), float(surface.wet_s_range[1])
    out[37] = min((w0 - s) % length, WET_RANGE_M) / WET_RANGE_M
    out[38] = min((w1 - s) % length, WET_RANGE_M) / WET_RANGE_M
    out[39] = 1.0 if w0 <= s <= w1 else 0.0  # same test as SurfaceField.query (game/env/surface.py:74)
    out[40] = surface.wet_mu
    out[41] = surface.tarmac_mu
    out[42] = surface.query(s, e_y).mu
    # stall clock (2)
    stall = obs.get("stall")
    if stall is None:
        out[43:45] = 0.0
    else:
        out[43:45] = np.asarray(stall, dtype=np.float32).ravel()[:2]
    return out


class CompactObsWrapper(gym.Wrapper):
    """Sits where envs.ObsSelectWrapper sits (after ActionRepeat, before Monitor); turns the dict obs into the
    45-number compact vector. Rebuilds the cone table on every reset."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(COMPACT_DIM,), dtype=np.float32)
        self._base = env.unwrapped
        self._cones: Optional[ConeTable] = None

    def _convert(self, obs, reset: bool = False) -> np.ndarray:
        if reset or _stale(self._cones, self._base):
            self._cones = cone_table(self._base)
        return compact_frame(obs, self._base, self._cones)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._convert(obs, reset=True), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._convert(obs), r, term, trunc, info
