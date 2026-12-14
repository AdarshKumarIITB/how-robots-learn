"""Re-drive a human recording at 50 Hz with its recorded commands and build the lidar car's 174 inputs at 25 Hz by hand.

Same method as analysis/a2_replay_check.py:88-100 (CRITIQUE.md section 6), with two choices that make the frames match what
the car meets when it drives itself:

1. The clock starts at the first forward pedal press. Everything before it is waiting. The history and the odometer start
   there as they do on a real reset (RL-Agent-V1/src/obs_valid.py:173-176). Without this, the odometer window would already
   be full when the car sets off, which never happens in a scored lap.
2. The "previous steer" input is the previous decision's target (the mean of its two commands), clipped. A car that drives
   holds one action for both steps, so that is the value it reads (RL-Agent-V1/src/prev_steer.py, src/envs.py:48-52).
   analysis/a2_replay_check.py:98 keeps the first command of the pair instead; on these recordings the two differ by at most 0.08.

RecordingEnv lets the real wrapper code read the same states, so the hand-built vectors can be compared with it.
"""
from __future__ import annotations
import collections, glob, importlib.util, pathlib, sys
from typing import Dict, List, Optional

import gymnasium as gym
import numpy as np

import bc
from game.dynamics.bicycle_model import VehicleCommand
from game.env.racecar_env import RacecarGymEnv
import obs_valid as ov
from envs import ActionRepeatWrapper
from prev_steer import PrevSteerWrapper
from wet import wet_ahead

from game.data.recorder import TrajectoryRecorder as TR

K = 2                     # simulator steps per decision
WINDOW = 75               # decisions in 3 s (obs_valid.py:164)
GEAR_NAMES = {code: name for name, code in TR.GEAR_CODES.items()}
PEDAL_ON = 1e-3           # the game's own "active input" threshold (game/env/racecar_env.py is_active)


def recordings(directory=bc.DEMOS) -> List[str]:
    return [m[:-len("_meta.json")] for m in sorted(glob.glob(str(directory / "*_meta.json")))]


class HandBuilt:
    """The 174 numbers, written out by hand: no call to the wrapper class, only its two small helpers."""

    def __init__(self):
        self.frames = None
        self.odo = collections.deque(maxlen=WINDOW)
        self.metres = 0.0

    def build(self, obs: Dict[str, np.ndarray], prev_steer: float) -> np.ndarray:
        tele = np.asarray(obs["telemetry"], dtype=np.float32).ravel()
        car = ov.car_numbers(tele, np.array([prev_steer], dtype=np.float32))
        step_m = float(tele[0]) * 0.02 * K
        if self.frames is None:
            self.frames = (car, car, car)
        else:
            self.odo.append(step_m)
            self.metres += step_m
            self.frames = (car, self.frames[0], self.frames[1])
        odometer = np.array([len(self.odo) / WINDOW, min(max(sum(self.odo) / 3.0, 0.0), 2.0),
                             min(max(self.metres / ov.LAP_M, 0.0), 1.0)], dtype=np.float32)
        lidar = np.asarray(obs["lidar_ranges"], dtype=np.float32).ravel()
        return np.concatenate([*self.frames, odometer, lidar, wet_ahead(obs["bev"])]).astype(np.float32)


def first_pedal(commands: np.ndarray) -> Optional[int]:
    """Index of the first step with the forward pedal pressed in drive gear; None if the driver never did."""
    press = (commands[:, 1] > PEDAL_ON) & (commands[:, -1].astype(int) == TR.GEAR_CODES["D"])
    return int(np.argmax(press)) if press.any() else None


class RecordingEnv(gym.Env):
    """One recording as a Gym env. reset() rebuilds the world and drives the waiting steps. Each step() drives the next
    recorded command; the action passed in is ignored by the game, and only the wrappers above read it."""

    def __init__(self, base: str, sensors: bool = True):
        self.data, self.meta = TR.load(base + ".npz")
        snap = self.meta["metadata"]["initial_snapshot"]
        self.snap = snap
        self.game = RacecarGymEnv(dt=float(snap["dt"]), max_steps=int(snap["max_steps"]),
                                  max_off_track_steps=int(snap["max_off_track_steps"]), sensors=sensors)
        self.observation_space, self.action_space = self.game.observation_space, self.game.action_space
        self.commands = self.data["commands"]
        self.anchor = first_pedal(self.commands)
        self.i, self.obs, self.done = 0, None, False
        self.max_state_err, self.end_reason = 0.0, ""

    def _drive(self):
        row = self.commands[self.i]
        cmd = VehicleCommand(steering=float(row[0]), throttle=float(row[1]), brake=float(row[2]), gear=GEAR_NAMES[int(row[-1])])
        obs, term, trunc, info = self.game.step(cmd)
        err = np.abs(np.asarray(self.game.model.get_state_array(), dtype=np.float64) - self.data["post_states"][self.i].astype(np.float64))
        self.max_state_err = max(self.max_state_err, float(err.max()))
        self.end_reason = self.game.last_transition.get("termination_reason", "") or self.end_reason
        self.i += 1
        self.obs = obs
        self.done = bool(term or trunc) or self.i >= len(self.commands)
        return obs, term, trunc, info

    def reset(self, *, seed=None, options=None):
        self.obs = self.game.restore_replay_snapshot(self.snap)
        self.i, self.done = 0, False
        stop = self.anchor if self.anchor is not None else len(self.commands)
        while self.i < stop and not self.done:
            self._drive()
        return self.obs, {}

    def step(self, action):
        obs, term, trunc, info = self._drive()
        # A recording can stop by the driver's key, with no end flag and with half a decision left. Flag it so that the action
        # repeat above does not ask for a command that does not exist.
        return obs, 0.0, bool(term), bool(trunc) or self.done, info

    def close(self):
        self.game.close()


def wrapper_chain(env: gym.Env) -> gym.Env:
    """The real wrappers, in training order (RL-Agent-V1/src/envs.py:_make_one) with no reward layer between them."""
    return ov.ValidObsWrapper(ActionRepeatWrapper(PrevSteerWrapper(env), K), "v1_lidar", K)


def decision_target(actions: np.ndarray, i: int) -> np.ndarray:
    """Mean of the commands in the decision that starts at step i, as [steer, pedal]. A run may end after the first one."""
    return actions[i:i + K].astype(np.float64).mean(axis=0).astype(np.float32)


def redrive(base: str, check_wrapper: bool = True) -> Dict:
    """Re-drive one recording. Returns its frames plus the checks: the state error, and the gap to the real wrapper."""
    env = RecordingEnv(base)
    chain = wrapper_chain(env) if check_wrapper else None
    wrapped = chain.reset()[0] if check_wrapper else env.reset()[0]
    actions, n = env.data["actions"], len(env.commands)
    gear = env.commands[:, -1].astype(int)
    meta = env.meta
    sc = env.snap["surface_config"]
    out = {k: [] for k in ("x", "y", "i", "reverse", "vx", "prog", "s", "off_track")}
    hand = HandBuilt()
    prev = 0.0
    wrap_gap, compared = 0.0, 0
    while env.anchor is not None and not env.done:
        i = env.i
        x = hand.build(env.obs, prev)
        y = decision_target(actions, i)
        out["x"].append(x); out["y"].append(y); out["i"].append(i)
        out["reverse"].append(bool((gear[i:i + K] != TR.GEAR_CODES["D"]).any()))
        out["vx"].append(float(np.asarray(env.obs["telemetry"]).ravel()[0]))
        out["prog"].append(float(env.game.cumulative_progress)); out["s"].append(float(env.game.s_prev))
        out["off_track"].append(float(env.game.off_track_steps))
        if check_wrapper:
            wrap_gap = max(wrap_gap, float(np.abs(x - wrapped).max())); compared += 1
            wrapped = chain.step(y)[0]
        else:
            for _ in range(K):
                if env.done: break
                env._drive()
        prev = float(np.clip(y[0], -1.0, 1.0))
    progress = np.asarray(out["prog"], dtype=np.float64)
    res = {
        "name": pathlib.Path(base).name, "steps": n, "anchor": env.anchor, "steps_driven": env.i,
        "max_state_err": env.max_state_err, "end_reason": env.end_reason,
        "recorded_end": str(env.data["termination_reasons"][-1]),
        "from_schema": str((meta.get("migrated") or {}).get("from_schema", "native")),
        "final_prog": float(env.game.cumulative_progress), "max_prog": float(max(progress.max(), env.game.cumulative_progress)) if progress.size else float(env.game.cumulative_progress),
        "wet_s_range": [float(v) for v in sc["wet_s_range"]],
        "wrap_gap": wrap_gap, "wrap_compared": compared,
        "moved_before_anchor": float(np.abs(env.data["telemetry"][: env.anchor, 0]).max()) if env.anchor else 0.0,
        "frames": out,
    }
    env.close()
    return res
