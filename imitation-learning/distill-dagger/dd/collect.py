"""Collect one block of labelled driving with worker processes (PLAN.md, Decision 5).

Every worker builds its own chain (dd.chain.make_chain, sensors on, reward C, 30 % line starts), loads the teacher and,
for a DAgger round, the student of the previous round. It drives whole episodes with explicit lap seeds
(dd.seeds.episode_seed) until its share of the block's steps is reached, and returns arrays. At every step it stores the
student's view, the teacher's raw mean and value for that state, the action that was sent, who chose it, and the
analysis columns (dd.storage). Mixing is per step: with probability beta the teacher's clipped mean is sent, else the
student's clipped mean (evaluate.py:103 drives the same way). In stage 0 (beta 1) the teacher's mean gets Gaussian noise
of std noise_std in every second episode (noise_share 0.5: odd episode indices); the label is always the clean mean.

    python3 -m dd.collect --set v1_lidar --round 0 --steps 300000 --beta 1 --noise-std 0.10 --noise-share 0.5 \
        --out runs/<id>/data/round_0.npz --workers 10
    python3 -m dd.collect --set v1_lidar --round 3 --steps 150000 --beta 0 --student runs/<id>/rounds/round_2 --out ...

Run it as a module or a script file: the workers are spawned (RL-Agent-V1/src/envs.py:3-4) and import this file again.
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, pathlib, time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np

import dd
from dd import seeds as dseeds
from dd import storage as st
from dd.chain import K, MAX_STEPS, REWARD, make_chain
from dd.student import Student, is_dict_set
from dd.teacher import Teacher
from obs_compact import SLICES as COMPACT_SLICES

P_LINE = 0.3                 # the RL recipe (configs/v1_lidar_s2.yaml:16; best/config.json:7)
_MIX_SALT = 0x0DA6_6E52      # keeps the mixing/noise stream apart from the game's and the restart wrapper's streams
_IDX_SPEED = 0               # compact[0] = forward speed (obs_compact.py:51-53)
_IDX_IN_WET = COMPACT_SLICES["wet"].start + 2   # 39: in-wet flag (obs_compact.py:180)
_IDX_GRIP = COMPACT_SLICES["wet"].start + 5     # 42: grip under the car (obs_compact.py:183)

_W: Dict[str, Any] = {}      # per-process state, filled by _init_worker


def _init_worker(set_name: str, reward: str, p_line: Optional[float], max_steps: int, teacher_dir: str,
                 student_dir: Optional[str]) -> None:
    import torch
    torch.set_num_threads(1)
    env, tee = make_chain(set_name, k=K, reward=reward, restart_p_line=p_line, max_steps=max_steps, seed=0)
    _W.update(set_name=set_name, env=env, tee=tee, base=env.unwrapped, teacher=Teacher(pathlib.Path(teacher_dir)),
              student=None if student_dir is None else Student(pathlib.Path(student_dir)))


def _episode(worker: int, round_i: int, episode: int, beta: float, noise_std: float, noisy: bool) -> Dict[str, Any]:
    env, tee, base, teacher, student = _W["env"], _W["tee"], _W["base"], _W["teacher"], _W["student"]
    dict_set = is_dict_set(_W["set_name"])
    seed = dseeds.episode_seed(round_i, worker, episode)
    rng = np.random.default_rng([_MIX_SALT, seed])
    obs, info = env.reset(seed=seed)
    at_line = bool(info.get("restart", {}).get("at_line", True))   # restart.py:171-183; no wrapper = on the line
    tarmac_mu, wet_mu = float(base.surface_field.tarmac_mu), float(base.surface_field.wet_mu)
    compact = teacher.compact(tee.last, base, reset=True)
    views: List[Any] = []; mus = []; vals = []; execs = []; drove = []; ana = []; compacts = []
    t = 0
    while True:
        mu, v = teacher.label(teacher.normalize(compact))
        compacts.append(np.asarray(compact, np.float32).copy())   # the teacher's 45 inputs: privileged, for the drift log only
        teacher_turn = beta >= 1.0 or (beta > 0.0 and rng.random() < beta)
        if teacher_turn:
            a = teacher.executed(mu, noise_std if noisy else 0.0, rng)
            who = st.DROVE["teacher_noise"] if noisy else st.DROVE["teacher"]
        else:
            if student is None:
                raise RuntimeError("beta < 1 needs a student folder")
            a = student.act(obs); who = st.DROVE["student"]
        views.append({"vec": obs["vec"].copy(), "bev": obs["bev"]} if dict_set else np.asarray(obs, np.float32).copy())
        mus.append(mu); vals.append(v); execs.append(a); drove.append(who)
        fr = base._latest_frenet   # the game's current track position (obs_compact.py:147-148 reads the same)
        ana.append([seed, episode, t, at_line, float(fr.s), float(fr.e_y), float(compact[_IDX_SPEED]),
                    float(compact[_IDX_GRIP]), float(compact[_IDX_IN_WET]), 0.0, tarmac_mu, wet_mu])
        obs, _r, term, trunc, info = env.step(a)
        compact = teacher.compact(tee.last, base)
        t += 1
        if term or trunc:
            reason = info.get("termination_reason") or ("focus_time_limit" if info.get("focus_time_limit") else "")
            break
    analysis = np.asarray(ana, dtype=np.float32)
    analysis[:, st.A["end_reason"]] = st.END_REASON.get(reason, 0)
    out: Dict[str, Any] = {"mu": np.asarray(mus, np.float32), "value": np.asarray(vals, np.float32),
                           "executed": np.asarray(execs, np.float32), "drove": np.asarray(drove, np.int8),
                           "analysis": analysis, "compact": np.stack(compacts).astype(np.float32),
                           "reason": reason, "steps": t}
    if dict_set:
        out["vec"] = np.stack([x["vec"] for x in views]).astype(np.float32)
        out["bev"] = st.pack_bev(np.stack([x["bev"] for x in views]))
    else:
        out["obs"] = np.stack(views).astype(np.float32)
    return out


def _run_worker(args) -> Dict[str, Any]:
    worker, round_i, first_episode, quota, beta, noise_std, noise_share = args
    parts: List[Dict[str, Any]] = []; steps = 0; e = first_episode; t0 = time.time()
    while steps < quota:
        if noise_share >= 1.0: noisy = noise_std > 0.0
        elif noise_share <= 0.0: noisy = False
        elif abs(noise_share - 0.5) < 1e-9: noisy = noise_std > 0.0 and (e % 2 == 1)      # exactly every second episode
        else: noisy = noise_std > 0.0 and np.random.default_rng([_MIX_SALT, 1, worker, e]).random() < noise_share
        parts.append(_episode(worker, round_i, e, beta, noise_std, noisy))
        steps += parts[-1]["steps"]; e += 1
    keys = [k for k in parts[0] if k not in ("reason", "steps")]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["ends"] = [p["reason"] for p in parts]
    out["episodes"] = len(parts); out["seconds"] = time.time() - t0; out["worker"] = worker
    return out


def collect_block(out_path: pathlib.Path, set_name: str, round_i: int, total_steps: int, beta: float,
                  student_dir: Optional[pathlib.Path] = None, noise_std: float = 0.0, noise_share: float = 0.0,
                  workers: int = 10, p_line: Optional[float] = P_LINE, reward: str = REWARD, max_steps: int = MAX_STEPS,
                  teacher_dir: pathlib.Path = dd.TEACHER_DIR, first_episode: int = 0, extra_meta: Optional[dict] = None) -> dict:
    """Collect about total_steps agent steps (whole episodes, so a little more) into out_path. Returns the summary."""
    if not 0.0 <= beta <= 1.0: raise ValueError(f"beta must be in [0, 1], got {beta}")
    if beta < 1.0 and student_dir is None: raise ValueError("beta < 1 needs a student folder")
    if not 1 <= workers <= dseeds.MAX_WORKERS: raise ValueError(f"workers must be in [1, {dseeds.MAX_WORKERS}]")
    if total_steps < 1: raise ValueError("total_steps must be >= 1")
    quota = int(np.ceil(total_steps / workers))
    t0 = time.time()
    init = (set_name, reward, p_line, int(max_steps), str(teacher_dir), None if student_dir is None else str(student_dir))
    jobs = [(w, int(round_i), int(first_episode), quota, float(beta), float(noise_std), float(noise_share)) for w in range(workers)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=init) as ex:
        results = list(ex.map(_run_worker, jobs))
    results.sort(key=lambda r: r["worker"])
    keys = [k for k in results[0] if k not in ("ends", "episodes", "seconds", "worker")]
    arrays = {k: np.concatenate([r[k] for r in results]) for k in keys}
    ends: Dict[str, int] = {}
    for r in results:
        for reason in r["ends"]: ends[reason or "none"] = ends.get(reason or "none", 0) + 1
    n = int(arrays["mu"].shape[0]); drove = arrays["drove"]
    teacher = Teacher(pathlib.Path(teacher_dir))
    seeds_used = sorted(set(int(s) for s in arrays["analysis"][:, st.A["seed"]]))
    dseeds.check_seeds(seeds_used)
    wall = time.time() - t0
    summary = {"set_name": set_name, "round": int(round_i), "beta": float(beta), "noise_std": float(noise_std),
               "noise_share": float(noise_share), "workers": int(workers), "quota_per_worker": quota,
               "requested_steps": int(total_steps), "steps": n, "episodes": int(sum(r["episodes"] for r in results)),
               "ends": ends, "drove_share": {name: float(np.mean(drove == code)) for name, code in st.DROVE.items()},
               "student": None if student_dir is None else str(student_dir), "p_line": p_line, "reward": reward,
               "max_steps": int(max_steps), "first_episode": int(first_episode), "seeds": [seeds_used[0], seeds_used[-1]],
               "n_seeds": len(seeds_used), "wall_s": round(wall, 1), "steps_per_s": round(n / max(wall, 1e-9), 1),
               "worker_s": [round(r["seconds"], 1) for r in results], "teacher": teacher.metadata(),
               "analysis_names": list(st.ANALYSIS_NAMES), "collected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               **(extra_meta or {})}
    st.save_block(pathlib.Path(out_path), arrays, summary)
    return summary


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=("v1_lidar", "v1_picture"))
    ap.add_argument("--round", type=int, required=True); ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--beta", type=float, required=True); ap.add_argument("--student", default=None)
    ap.add_argument("--noise-std", type=float, default=0.0); ap.add_argument("--noise-share", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--p-line", type=float, default=P_LINE)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    s = collect_block(pathlib.Path(a.out), a.set, a.round, a.steps, a.beta, None if a.student is None else pathlib.Path(a.student),
                      a.noise_std, a.noise_share, a.workers, a.p_line, max_steps=a.max_steps)
    print(json.dumps({k: v for k, v in s.items() if k != "teacher"}, indent=1)); return s


if __name__ == "__main__":
    main()
