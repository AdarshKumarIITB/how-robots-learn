"""First stage of the fine-tune: the fixed recipe, the start folders, lap scoring and the rules, as plain functions.

The numbers come from PLAN_v2.md section 3.3 and section 4. Nothing here starts a training.
"""
from __future__ import annotations
import hashlib, json, math, multiprocessing as mp, os, pathlib, shutil, statistics
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional

import bc

FROZEN = bc.ROOT / "frozen" / "cut_1s_mask"
FT = bc.ROOT / "finetune"
TRAIN_PY = bc.APEX / "RL-Agent-V1" / "src" / "train.py"

SPREADS = (0.10, 0.20, 0.37)     # PLAN_v2.md:148
SPREAD_MARGIN_M = 62.0           # PLAN_v2.md:148
DEFAULT_SPREAD = 0.10            # PLAN_v2.md:161
TARGET_LAPS = 90                 # PLAN_v2.md:165
EVERY = 250_000                  # PLAN_v2.md:164
CAP = 2_000_000                  # PLAN_v2.md:165
PROGRESS_DROP_M = 62.0           # PLAN_v2.md:164
STALL_LIMIT = 20                 # PLAN_v2.md:164
CRAWL_V100 = 14.0                # PLAN_v2.md:164
PICKING = (30000, 30099)
ROLLOUT = 10_240                 # 10 cars x 1,024, PLAN_v2.md:146
WARMUP = 30_720                  # 3 rollouts, PLAN_v2.md:134
EV_BAR = 0.5                     # PLAN_v2.md:151, :163
FRESH_SPREAD = 0.37              # PLAN_v2.md:165. exp(-1) = 0.3679 is the from-scratch default, log_std_init -1.0
MARKS = (100.0, 170.0)
ACTOR = ("features_extractor.", "pi_features_extractor.", "mlp_extractor.policy_net.", "action_net.")
CRITIC = ("vf_features_extractor.", "mlp_extractor.value_net.", "value_net.")


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def check_frozen() -> Dict[str, str]:
    """Check the start car against its hash list. Stops on any difference."""
    out = {}
    for line in (FROZEN / "MANIFEST.sha256").read_text().splitlines():
        h, name = line.split()
        if sha256(FROZEN / name) != h: raise SystemExit(f"{FROZEN / name} does not match its hash")
        out[name] = h
    return out


def recipe(arm: str, seed: int, start, run_dir, rate: float = 3e-4, warmup: int = WARMUP, spread: Optional[float] = None) -> Dict:
    """One training's config. Same for both arms apart from arm, seed, start and starting spread.
    Values: PLAN_v2.md section 3.3; the rest as the from-scratch run, RL-Agent-V1/frozen/v1_lidar_s2_16000000/config.json."""
    return {"stage": "human_bc_finetune_stage1", "arm": arm, "algo": "PPO", "net_arch": [256, 256], "features_extractor": "lidar_cnn", "update_device": "mps",
            "set_name": "v1_lidar", "reward": "B1", "restart_p_line": 0.3, "offtrack_terminal": True, "n_envs": 10, "n_steps": 1024, "batch_size": 1024, "n_epochs": 5,
            "learning_rate": rate, "lr_final_frac": 0.91, "target_kl": 0.03, "ent_coef": 0.0, "log_std_init": round(math.log(spread), 6) if spread else -1.0,
            "std_floor_start": 0.1, "std_floor_end": 0.1, "use_sde": False, "norm_reward": False, "norm_obs": True, "k": 2, "H": 9, "seed": int(seed),
            "total_timesteps": CAP, "checkpoint_every_steps": EVERY, "guard_stop_on": [], "kill_rules": False,
            "init_model": str(start), "decouple_critic": True, "critic_warmup_steps": int(warmup), "run_dir": str(run_dir)}


# ---- start folders ------------------------------------------------------------------------------------------------
def _shell(seed: int, spread: float):
    """A wholly untrained network and input statistics, with separate driving and critic layers, as train.py:456-468 builds it."""
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from dd import student as S
    from gamma import gamma as gamma_fn
    vec = VecNormalize(DummyVecEnv([lambda: S.SpacesEnv("v1_lidar")]), norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=gamma_fn(S.K, S.H))
    kw = {**S.policy_kwargs("v1_lidar"), "share_features_extractor": False, "log_std_init": float(np.log(spread))}
    return PPO("MlpPolicy", vec, n_steps=64, batch_size=64, policy_kwargs=kw, device="cpu", seed=int(seed), verbose=0), vec


def _finish_folder(folder: pathlib.Path, meta: Dict) -> None:
    (folder / "config.json").write_text(json.dumps({"algo": "PPO", "set_name": "v1_lidar", "k": 2, "H": 9, "reward": "B1", "norm_obs": True, **meta}, indent=1) + "\n")
    names = ("model.zip", "vecnormalize.pkl", "config.json")
    (folder / "MANIFEST.sha256").write_text("".join(f"{sha256(folder / n)}  {n}\n" for n in names))
    for n in (*names, "MANIFEST.sha256"): os.chmod(folder / n, 0o444)
    os.chmod(folder, 0o555)


def build_clone_start(folder: pathlib.Path, seed: int, spread: float) -> pathlib.Path:
    """The clone's driving part, byte for byte, with an untrained critic of this seed and the chosen spread.
    train.py:274 would copy the clone's trained convolution layers into the critic. A critic extractor that differs is left alone
    (train.py:272), so giving the critic its own untrained layers here keeps it wholly untrained, with no edit to train.py."""
    import torch
    from stable_baselines3.common.save_util import load_from_zip_file
    hashes = check_frozen()
    _, params, _ = load_from_zip_file(str(FROZEN / "model.zip"), device="cpu", load_data=False)
    donor = params["policy"]
    model, vec = _shell(seed, spread)
    state = model.policy.state_dict()
    for k in state:
        if k.startswith(ACTOR): state[k] = donor[k].clone()
    model.policy.load_state_dict(state)
    folder = pathlib.Path(folder); folder.mkdir(parents=True)
    model.save(str(folder / "model"))
    shutil.copyfile(FROZEN / "vecnormalize.pkl", folder / "vecnormalize.pkl")
    _finish_folder(folder, {"start_of": "clone", "seed": int(seed), "spread": float(spread), "driving_part_from": str(FROZEN), "frozen_sha256": hashes})
    return folder


def build_fresh_start(folder: pathlib.Path, seed: int) -> pathlib.Path:
    """An untrained network with fresh input statistics, spread 0.37. train.py:259 only takes separate layers with a start file."""
    model, vec = _shell(seed, math.exp(-1.0))
    folder = pathlib.Path(folder); folder.mkdir(parents=True)
    vec.save(str(folder / "vecnormalize.pkl"))
    model.save(str(folder / "model"))
    _finish_folder(folder, {"start_of": "from scratch", "seed": int(seed), "spread": math.exp(-1.0)})
    return folder


# ---- lap scoring --------------------------------------------------------------------------------------------------
def check_seeds(text: str) -> List[int]:
    lo, hi = (int(v) for v in text.split("-"))
    if not (PICKING[0] <= lo <= hi <= PICKING[1]): raise ValueError(f"only the picking laps, {PICKING[0]}-{PICKING[1]}; got {text}")
    return list(range(lo, hi + 1))


def _one_thread():
    import torch
    torch.set_num_threads(1)


def _chunk(args):
    """The loop of RL-Agent-V1/src/evaluate.py:96-112 and tools_trace_laps.py:27-40. Start line at rest, frozen inputs, same reward layer.
    With a spread the action is drawn as in training (SB3 samples, then clips to the action limits), each lap with its own noise seed."""
    model_path, seeds, set_name, k, reward, spread, noise_base = args
    import torch
    import bc as _bc  # noqa: F401
    from envs import _make_one
    from evaluate import _load_model, load_obs_norm
    model = _load_model(model_path); norm = load_obs_norm(model_path)
    if spread is not None:
        with torch.no_grad(): model.policy.log_std.fill_(math.log(spread))
    out = []
    for seed in seeds:
        if spread is not None: torch.manual_seed(int(noise_base) + int(seed))
        env = _make_one(set_name, k, seed, reward=reward)()
        obs, _ = env.reset(seed=seed); base = env.unwrapped
        lo, hi = base.surface_field.wet_s_range
        rec = {"seed": seed, "wet_hairpin": bool(lo < 235 and hi > 175), "v_at": {}}
        decisions, top, info, terminal, adjusted, raw = 0, 0.0, {}, 0.0, 0.0, 0.0
        cones = 0
        for _ in range(4000):
            action, _ = model.predict(norm.normalize_obs(obs), deterministic=spread is None)
            before = float(base.cumulative_progress)
            for m in MARKS:
                if before >= m and str(int(m)) not in rec["v_at"]: rec["v_at"][str(int(m))] = float(obs[0])
            obs, _r, te, tr, info = env.step(action)
            decisions += 1; top = max(top, float(base.cumulative_progress))
            timing = info.get("timing") or {}
            if timing: adjusted = float(timing.get("adjusted_time", adjusted)); raw = float(timing.get("raw_time", raw))
            cones = int(info.get("cone_hits", cones))
            terminal = float(info.get("reward_terms", {}).get("terminal", 0.0))
            if te or tr: break
        rec.update(top_m=top, progress_m=float(base.cumulative_progress), end_reason=info.get("termination_reason", ""), finished=bool(info.get("lap_completed", False)),
                   adjusted=adjusted, raw=raw, cones=cones, terminal=terminal, decisions=decisions, sim_steps=int(base.step_count))
        env.close()
        out.append(rec)
    return out


def drive(model_path, seeds: List[int], set_name="v1_lidar", k=2, reward="B1", spread: Optional[float] = None, noise_base: int = 0, workers: int = 4) -> List[Dict]:
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    with ProcessPoolExecutor(len(chunks), mp_context=mp.get_context("spawn"), initializer=_one_thread) as ex:
        res = [r for part in ex.map(_chunk, [(str(model_path), c, set_name, k, reward, spread, noise_base) for c in chunks]) for r in part]
    return sorted(res, key=lambda r: r["seed"])


def summary(laps: List[Dict]) -> Dict:
    """One row of the tracking table. Mean progress is the furthest point of each lap, as in results/pick_table.md:11.
    Speed at 170 m is on dry-hairpin laps only, as results/pick_table.md:8. Each speed is over the laps that reached the mark."""
    v100 = [e["v_at"]["100"] for e in laps if "100" in e["v_at"]]
    v170 = [e["v_at"]["170"] for e in laps if "170" in e["v_at"] and not e["wet_hairpin"]]
    fin = [e for e in laps if e["finished"]]
    ends: Dict[str, int] = {}
    for e in laps: ends[e["end_reason"] or "?"] = ends.get(e["end_reason"] or "?", 0) + 1
    return {"n": len(laps), "finished": len(fin), "mean_progress": sum(e["top_m"] for e in laps) / len(laps), "stalls": ends.get("stall", 0), "ends": ends,
            "v100_median": statistics.median(v100) if v100 else None, "v100_n": len(v100), "v170_median": statistics.median(v170) if v170 else None, "v170_n": len(v170),
            "mean_adjusted": sum(e["adjusted"] for e in fin) / len(fin) if fin else None, "sim_steps": sum(e["sim_steps"] for e in laps)}


def choose_spread(no_noise: float, by_spread: Dict[float, float], margin: float = SPREAD_MARGIN_M) -> float:
    """PLAN_v2.md:148, :161. The largest spread whose mean progress is within 62 m of no noise. If none is: keep 0.10."""
    ok = [s for s in SPREADS if abs(by_spread[s] - no_noise) <= margin]
    return max(ok) if ok else DEFAULT_SPREAD


# ---- the rules ----------------------------------------------------------------------------------------------------
def decisions_to_target(rows: List[Dict], target: int = TARGET_LAPS, every: int = EVERY) -> Optional[int]:
    """The decision count of the second of the first two neighbouring checkpoints with at least `target` laps finished. None if not yet."""
    for a, b in zip(rows, rows[1:]):
        if b["step"] - a["step"] == every and a["finished"] >= target and b["finished"] >= target: return b["step"]
    return None


def stop_rule(rows: List[Dict], start_progress: float, every: int = EVERY, drop: float = PROGRESS_DROP_M, stall_limit: int = STALL_LIMIT, crawl: float = CRAWL_V100) -> Optional[Dict]:
    """PLAN_v2.md:164, read at the newest checkpoint of a clone run. The crawl rule needs one checkpoint, the other two need two in a row."""
    if not rows: return None
    now = rows[-1]
    if now["v100_median"] is not None and now["v100_median"] < crawl:
        return {"rule": "crawl", "step": now["step"], "value": now["v100_median"]}
    if len(rows) < 2 or now["step"] - rows[-2]["step"] != every: return None
    before = rows[-2]
    if before["mean_progress"] < start_progress - drop and now["mean_progress"] < start_progress - drop:
        return {"rule": "progress", "step": now["step"], "value": now["mean_progress"]}
    if before["stalls"] >= stall_limit and now["stalls"] >= stall_limit:
        return {"rule": "stall", "step": now["step"], "value": now["stalls"]}
    return None


def verdict(clone: List[Optional[int]], fresh: List[Optional[int]], cap: int = CAP) -> Dict:
    """PLAN_v2.md:165. A run not there by the cap counts as the cap. Pass only if the slowest clone run is ahead of the fastest from-scratch run."""
    c = [cap if v is None else v for v in clone]
    f = [cap if v is None else v for v in fresh]
    return {"clone": c, "from_scratch": f, "slowest_clone": max(c), "fastest_from_scratch": min(f), "passed": max(c) < min(f)}


def best_checkpoint(rows: List[Dict]) -> Dict:
    """Most finished, then lower mean adjusted time, then later (RL-Agent-V1/src/select_ckpt.py pick_best)."""
    return min(rows, key=lambda r: (-r["finished"], r["mean_adjusted"] if r["mean_adjusted"] is not None else float("inf"), -r["step"]))
