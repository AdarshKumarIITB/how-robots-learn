"""Observation selection: realistic (154) / oracle (528) / oracle_plus (548) float32 vectors. Task 0.05.

oracle_plus = oracle + wet-ahead bands (16) + grip [tarmac_mu, wet_mu] (2) + stall clock (2). Wet and grip are
randomised every reset (game/env/surface.py:60,65) and invisible in plain oracle; obs['grip'] is filled by
envs.ObsSelectWrapper; obs['stall'] by reward_a.RewardA (zeros under rewards without a stall rule).
Extra sets named x_* (inputs/architecture experiments, 2026-10-21) live in rl2/src/obs_x.py.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from game.sensors.telemetry import FEATURE_NAMES

_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}
REALISTIC_TELEMETRY = FEATURE_NAMES[:9]  # v_x .. beta
NUM_LIDAR = 128
NUM_CATEGORIES = 3  # 0=no-hit, 1=boundary, 2=cone (game/sensors/lidar.py:91,133,214)
REALISTIC_DIM = 9 + NUM_LIDAR + 16 + 1  # 154
ORACLE_DIM = 16 + NUM_LIDAR + NUM_CATEGORIES * NUM_LIDAR  # 528
ORACLE_PLUS_DIM = ORACLE_DIM + 16 + 2 + 2  # 548


def _arr(obs: Mapping[str, Any], key: str, n: int) -> np.ndarray:
    if key not in obs:
        raise ValueError(f"missing obs key {key!r}")
    a = np.asarray(obs[key], dtype=np.float32).ravel()
    if a.shape != (n,):
        raise ValueError(f"obs[{key!r}] must have {n} elements, got {a.shape}")
    return a


def _telemetry(obs: Mapping[str, Any], names: list[str]) -> np.ndarray:
    telem = _arr(obs, "telemetry", len(FEATURE_NAMES))
    return telem[[_IDX[n] for n in names]]  # picked BY NAME


def select(obs: Mapping[str, Any], set_name: str) -> np.ndarray:
    """Return float32 vector for `set_name` in {'realistic','oracle','oracle_plus'}; obs['gear'] is never used."""
    if set_name == "realistic":
        wet = _arr(obs, "wet", 16) if "wet" in obs else np.zeros(16, dtype=np.float32)
        prev = np.array([obs.get("prev_steer", 0.0)], dtype=np.float32)
        parts = [_telemetry(obs, REALISTIC_TELEMETRY), _arr(obs, "lidar_ranges", NUM_LIDAR), wet, prev]
    elif set_name in ("oracle", "oracle_plus"):
        cats = np.asarray(obs["lidar_categories"]).ravel() if "lidar_categories" in obs else None
        if cats is None or cats.shape != (NUM_LIDAR,):
            raise ValueError("obs['lidar_categories'] must have 128 elements")
        if not np.isin(cats, [0, 1, 2]).all():
            raise ValueError("lidar_categories values must be in {0,1,2}")
        one_hot = np.zeros((NUM_LIDAR, NUM_CATEGORIES), dtype=np.float32)
        one_hot[np.arange(NUM_LIDAR), cats.astype(int)] = 1.0
        parts = [_telemetry(obs, list(FEATURE_NAMES)), _arr(obs, "lidar_ranges", NUM_LIDAR), one_hot.ravel()]
        if set_name == "oracle_plus":
            stall = _arr(obs, "stall", 2) if "stall" in obs else np.zeros(2, dtype=np.float32)
            parts += [_arr(obs, "wet", 16), _arr(obs, "grip", 2), stall]
    else:
        from obs_x import X_SETS, frame  # extra sets (x_*, rl2/src/obs_x.py); one frame, no stacking
        if set_name in X_SETS:
            return frame(obs, set_name)
        raise ValueError(f"unknown set_name {set_name!r}")
    return np.concatenate(parts).astype(np.float32, copy=True)
