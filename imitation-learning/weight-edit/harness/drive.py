"""Drive saved cars on practice laps and record every decision. Used by drive_pass.py; the final scorer does not use it.

Two kinds of start, one world per seed (the game draws grip, wet patch and cones from the reset seed, racecar_env.py:173-177):
  line      the scorer's own chain, RL-Agent-V1/src/envs.py:155 with the clone's input set, action repeat and reward
            (frozen/cut_1s_mask/config.json: v1_lidar, k 2, reward C), on the start line at rest, as evaluate.py:93-95.
  approach  the same chain with the pick step's random-restart draw (RL-Agent-V1/src/restart.py, used by
            human-bc/tools_practice_starts.py:27-31), but every start is placed at 100-160 m, before the hairpin:
            sideways offset within 2.5 m, heading within 0.15 rad, speed up to restart.py's corner limit (restart.py:107-113).
Every run goes on until it ends by itself (lap, crash, stall, off track, or the game's 80 s limit), as the pick step did.
The car drives its mean action, as in scoring. Actions come from SB3 predict on a model folder built from the weights file;
the numpy forward pass gives the mean before clipping, and each lap records the largest gap between the two.
With activations=True the same numpy pass also returns the hidden layers of every decision (ACTIVATIONS), so they are the
layers of the network that drove (the gap check above covers them).
"""
from __future__ import annotations
import math, multiprocessing as mp, pathlib
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

import common, net

SET_NAME, K, REWARD = "v1_lidar", 2, "C"      # frozen/cut_1s_mask/config.json
APPROACH_S = (100.0, 160.0)                   # m along the lap; the hairpin starts at 176.5 m (geometry.py)
MARKS = (100.0, 170.0)                        # speed marks, as bc/ft.py:30
PASS_M = 240.0                                # past the hairpin (human-bc/bc/cuts.py:21)
HAIRPIN_M = 178.0                             # reached the hairpin (human-bc/bc/pick.py:6)
KINDS = ("line", "approach")
TRACE_FIELDS = ("lap", "t", "pos_m", "progress_m", "e_y", "heading_error", "vx", "vy", "yaw_rate", "steer", "pedal", "steer_mean", "pedal_mean")
# trace name, layer in net.forward(hidden=True), stored type: the lidar layer has no upper bound, the tanh layers lie in -1..1
ACTIVATIONS = (("h_lidar", "lidar", np.float32), ("h_fc1", "fc1", np.float16), ("h_fc2", "fc2", np.float16))
ACT_FIELDS = tuple(f for f, _, _ in ACTIVATIONS) + ("h_out",)          # h_out: the 2 outputs before clipping


def _approach_wrapper():
    from restart import RandomRestartWrapper

    class ApproachRestart(RandomRestartWrapper):
        """restart.py's draw with every start a focused start inside APPROACH_S. No focused time limit: the game's own ends rule."""
        def __init__(self, env):
            super().__init__(env, p_line=0.0, p_focus=1.0, focus_max_s=1e6, p_wet_bend=0.0)

        def _focus_s(self, game):
            return float(self._rng.uniform(*APPROACH_S))
    return ApproachRestart


def chain(seed: int, kind: str):
    """The env for one run, already reset once by its factory, as envs._make_one does (envs.py:180)."""
    from envs import _make_one
    if kind == "line":
        return _make_one(SET_NAME, K, int(seed), reward=REWARD)()
    if kind != "approach": raise ValueError(f"unknown start kind {kind!r}")
    from game.env.racecar_env import RacecarGymEnv
    from stable_baselines3.common.monitor import Monitor
    from envs import ActionRepeatWrapper, FailureTerminalWrapper, _reward_factory
    from prev_steer import PrevSteerWrapper
    from obs_valid import ValidObsWrapper
    env = RacecarGymEnv(max_steps=4000, sensors=True)          # envs.py:162
    env = _approach_wrapper()(env)                              # envs.py:163-166, innermost
    env = _reward_factory(REWARD)(env)                          # envs.py:167
    env = FailureTerminalWrapper(env, terminal=True)            # envs.py:168
    env = PrevSteerWrapper(env)                                 # envs.py:169
    env = ActionRepeatWrapper(env, K)                           # envs.py:170
    env = ValidObsWrapper(env, SET_NAME, K)                     # envs.py:173-174
    env = Monitor(env)                                          # envs.py:177
    env.reset(seed=int(seed))                                   # envs.py:180
    return env


def run_one(model, vn, p, seed: int, kind: str, activations: bool = False) -> Tuple[Dict, Dict[str, np.ndarray]]:
    env = chain(seed, kind)
    obs, info = env.reset(seed=int(seed))
    base = env.unwrapped
    start = dict(info.get("restart") or {"at_line": True, "s": 0.0, "ey": 0.0, "epsi": 0.0, "v": 0.0})
    s0 = 0.0 if start["at_line"] else float(start["s"])
    lo, hi = (float(v) for v in base.surface_field.wet_s_range)
    rec = {"seed": int(seed), "kind": kind, "start": {k: start[k] for k in ("at_line", "s", "ey", "epsi", "v") if k in start},
           "wet_s_range": [lo, hi], "wet_hairpin": bool(lo < 235 and hi > 175), "tarmac_mu": float(base.surface_field.tarmac_mu),
           "wet_mu": float(base.surface_field.wet_mu), "v_at": {}}
    rows, xs, top, info, gap = [], [], 0.0, {}, 0.0
    acts = {f: [] for f, _, _ in ACTIVATIONS}
    for t in range(4000):
        x = vn.normalize_obs(obs)
        action, _ = model.predict(x, deterministic=True)
        if activations:
            mean, layers = net.forward(p, x, hidden=True); mean = mean[0]
            for f, layer, _ in ACTIVATIONS: acts[f].append(layers[layer][0])
        else:
            mean = net.forward(p, x)[0]
        gap = max(gap, float(np.abs(np.clip(mean, -1, 1) - action).max()))
        before = float(base.cumulative_progress); pos = s0 + before
        for m in MARKS:   # only marks the run crosses: a start past a mark records nothing there
            if s0 < m <= pos and str(int(m)) not in rec["v_at"]: rec["v_at"][str(int(m))] = float(obs[0])
        st, fr = base.model.get_state(), base._latest_frenet
        rows.append((t, pos, before, fr.e_y, fr.e_psi, st.v_x, st.v_y, st.omega, action[0], action[1], mean[0], mean[1]))
        xs.append(np.asarray(obs, np.float32))
        obs, _r, te, tr, info = env.step(action)
        top = max(top, float(base.cumulative_progress))
        if te or tr: break
    rec.update(end_reason=info.get("termination_reason", ""), finished=bool(info.get("lap_completed", False)), distance_m=top,
               furthest_pos_m=s0 + top, reached_hairpin=bool(s0 + top >= HAIRPIN_M), passed_hairpin=bool(s0 + top >= PASS_M),
               decisions=len(rows), sim_steps=int(base.step_count), forward_check_max_gap=gap)
    env.close()
    arr = np.asarray(rows, np.float64)
    trace = {f: arr[:, i - 1].astype(np.float32) for i, f in enumerate(TRACE_FIELDS) if i > 0}
    trace["t"] = arr[:, 0].astype(np.int32)
    trace["inputs"] = np.stack(xs).astype(np.float32)
    if activations:
        for f, _, dtype in ACTIVATIONS: trace[f] = np.stack(acts[f]).astype(dtype)
        trace["h_out"] = np.stack([trace["steer_mean"], trace["pedal_mean"]], axis=1)
    return rec, trace


_W = {}


def _worker_init():
    import torch
    torch.set_num_threads(1)


def _task(args):
    car, folder, seed, kind, activations = args
    if car not in _W:
        from evaluate import _load_model, load_obs_norm
        _W[car] = (_load_model(folder), load_obs_norm(folder), net.load_npz(pathlib.Path(folder) / "weights.npz"))
    model, vn, p = _W[car]
    rec, trace = run_one(model, vn, p, seed, kind, activations)
    rec["car"] = car
    return rec, trace


def drive(cars: Dict[str, str], runs: List[Tuple[int, str]], workers: int = 4, activations: bool = False):
    """cars: name -> model folder (net.model_folder). runs: (seed, kind). Every car drives every run. Returns {car: [(rec, trace)]}.
    activations: also record the hidden layers of every decision (ACT_FIELDS in each trace)."""
    tasks = [(car, str(f), int(s), k, bool(activations)) for car, f in cars.items() for s, k in runs]
    workers = max(1, min(workers, len(tasks)))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        res = list(ex.map(_task, tasks, chunksize=max(1, len(tasks) // (4 * workers))))
    out = {car: [] for car in cars}
    for rec, trace in res: out[rec["car"]].append((rec, trace))
    return out


# ---- summary ----------------------------------------------------------------------------------------------------
def _med(v): return float(np.median(v)) if len(v) else None


def block(recs: List[Dict]) -> Dict:
    ends: Dict[str, int] = {}
    for r in recs: ends[r["end_reason"] or "none"] = ends.get(r["end_reason"] or "none", 0) + 1
    v100 = [r["v_at"]["100"] for r in recs if "100" in r["v_at"]]
    v170 = [r["v_at"]["170"] for r in recs if "170" in r["v_at"] and not r["wet_hairpin"]]
    return {"laps": len(recs), "finished": sum(r["finished"] for r in recs), "crashes": sum(r["end_reason"] in ("barrier", "off_track") for r in recs),
            "stalls": ends.get("stall", 0), "ends": dict(sorted(ends.items())), "reached_hairpin": sum(r["reached_hairpin"] for r in recs),
            "passed_hairpin": sum(r["passed_hairpin"] for r in recs),
            "mean_distance_m": float(np.mean([r["distance_m"] for r in recs])) if recs else None,
            "v100_median": _med(v100), "v100_n": len(v100), "v170_dry_median": _med(v170), "v170_dry_n": len(v170),
            "sim_steps": int(sum(r["sim_steps"] for r in recs))}


def _paired(a: List[float], b: List[float]) -> Dict:
    d = np.asarray(b, np.float64) - np.asarray(a, np.float64)
    if len(d) == 0: return {"n": 0, "mean_diff": None, "se": None}
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None}


def paired(orig: List[Dict], edit: List[Dict]) -> Dict:
    """Edited minus original, run by run on the same seed and start. Speeds over runs where both cars reached the mark."""
    key = lambda r: (r["kind"], r["seed"])
    o = {key(r): r for r in orig}; e = {key(r): r for r in edit}
    ks = sorted(set(o) & set(e))
    out = {m: _paired([float(f(o[k])) for k in ks], [float(f(e[k])) for k in ks]) for m, f in (
        ("finished", lambda r: r["finished"]), ("crash", lambda r: r["end_reason"] in ("barrier", "off_track")),
        ("stall", lambda r: r["end_reason"] == "stall"), ("passed_hairpin", lambda r: r["passed_hairpin"]), ("distance_m", lambda r: r["distance_m"]))}
    for mark in ("100", "170"):
        both = [k for k in ks if mark in o[k]["v_at"] and mark in e[k]["v_at"]]
        out[f"v{mark}"] = _paired([o[k]["v_at"][mark] for k in both], [e[k]["v_at"][mark] for k in both])
    return out
