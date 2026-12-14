"""Model evaluation (task 0.21)."""
from __future__ import annotations
import argparse, json, pathlib, sys

import paths  # noqa: E402,F401

def _load_model(model_path):
    from stable_baselines3 import PPO, SAC
    p = pathlib.Path(model_path)
    model_dir = p if p.is_dir() else p.parent
    algo = "ppo"
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception as exc:
            raise ValueError(f"malformed config.json: {cfg_path}") from exc
        if not isinstance(cfg, dict):
            raise ValueError(f"config.json must be a JSON object: {cfg_path}")
        raw_algo = cfg.get("algo", "PPO")
        if not isinstance(raw_algo, str):
            raise ValueError(f"config algo must be a string: {raw_algo!r}")
        algo = raw_algo.strip().lower()
        if algo not in ("ppo", "sac"):
            raise ValueError(f"unknown algo in config.json: {raw_algo!r}")
    cls = SAC if algo == "sac" else PPO
    target = p
    if p.is_dir():
        for cand in (p / "model.zip", p / "model"):
            if cand.is_file() or pathlib.Path(str(cand) + ".zip").is_file():
                target = cand; break
    return cls.load(str(target))

def _run_config(model_path):
    """config.json of the run owning model_path (run dir, model.zip, or checkpoints/ckpt_*.zip); {} if absent."""
    p = pathlib.Path(model_path)
    run_dir = p if p.is_dir() else (p.parent.parent if p.parent.name == "checkpoints" else p.parent)
    cfg_path = run_dir / "config.json"
    return json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}

def load_obs_norm(model_path):
    """Frozen VecNormalize stats saved by train.py for this model.

    run dir or model.zip -> vecnormalize.pkl beside it; checkpoints/ckpt_<n>_steps.zip ->
    checkpoints/ckpt_vecnormalize_<n>_steps.pkl. Missing stats return None only when the
    run's config.json says norm_obs is false; otherwise raise (never score on raw inputs).
    """
    import pickle
    p = pathlib.Path(model_path)
    stem = p.name[:-4] if p.name.endswith(".zip") else p.name
    if not p.is_dir() and stem.startswith("ckpt_") and stem.endswith("_steps"):
        path = p.parent / f"ckpt_vecnormalize_{stem[len('ckpt_'):]}.pkl"
        run_dir = p.parent.parent
    else:
        run_dir = p if p.is_dir() else p.parent
        path = run_dir / "vecnormalize.pkl"
    if not path.is_file():
        cfg_path = run_dir / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        if cfg.get("norm_obs", True) and cfg_path.is_file():
            raise FileNotFoundError(f"observation-normalisation stats missing: {path}")
        return None
    vn = pickle.loads(path.read_bytes())
    vn.training = False  # never update running stats during evaluation
    return vn

def evaluate(model_path=None, seeds=(10000,), set_name="realistic", k=2, max_steps=4000, out_path=None, model=None, obs_norm=None, extra=False):
    """extra=True adds progress_m, end_reason, mean_speed, brake_frac, throttle_frac (not part of the scored schema).
    The env uses the run's own reward wrapper (config.json "reward", default v0): some rewards add inputs
    (reward A's stall clock), and a policy must be scored on the inputs it was trained with."""
    if seeds is None:
        raise ValueError("seeds must be non-empty")
    try:
        seeds = list(seeds)
    except TypeError as exc:
        raise ValueError("seeds must be non-empty") from exc
    if not seeds:
        raise ValueError("seeds must be non-empty")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be positive int")
    if model is None:
        if model_path is None: raise ValueError("model_path or model required")
        model = _load_model(model_path)
        if obs_norm is None:
            obs_norm = load_obs_norm(model_path)
    import numpy as np
    from envs import _make_one
    reward = _run_config(model_path).get("reward", "v0") if model_path is not None else "v0"
    records = []
    for seed in seeds:
        seed = int(seed)
        env = _make_one(set_name, k, seed, reward=reward)()
        try:
            obs, reset_info = env.reset(seed=seed)
            base = env.unwrapped
            dt = float(getattr(base, "dt", 0.02))
            tarmac_mu = float(reset_info.get("environment", {}).get("tarmac_mu", getattr(getattr(base, "surface_field", None), "tarmac_mu", 0.0)))
            wet_mu = float(getattr(getattr(base, "surface_field", None), "wet_mu", 0.0))
            finished, cones, offtrack_s, adjusted, raw = False, 0, 0.0, 0.0, 0.0
            progress, reason, speeds, pedals = 0.0, "", [], []
            for _ in range(max_steps):
                action, _ = model.predict(obs if obs_norm is None else obs_norm.normalize_obs(obs), deterministic=True)
                obs, _r, terminated, truncated, info = env.step(action)
                timing = info.get("timing") or {}
                if timing:
                    adjusted = float(timing.get("adjusted_time", adjusted)); raw = float(timing.get("raw_time", raw))
                cones = int(info.get("cone_hits", cones))
                if info.get("off_track"): offtrack_s += k * dt
                finished = bool(info.get("lap_completed", False))
                progress = float(getattr(base, "cumulative_progress", progress)); reason = info.get("termination_reason", reason)
                speeds.append(float(info.get("speed", 0.0))); pedals.append(float(np.clip(np.asarray(action).ravel()[1], -1, 1)))
                if terminated or truncated: break
            records.append({"seed": seed, "finished": bool(finished), "adjusted": float(adjusted),
                            "raw": float(raw), "cones": int(cones), "offtrack_s": float(offtrack_s),
                            "tarmac_mu": float(tarmac_mu), "wet_mu": float(wet_mu)})
            if extra:
                pedals_a = np.asarray(pedals)
                records[-1].update({"progress_m": progress, "end_reason": reason,
                                    "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
                                    "brake_frac": float(np.mean(pedals_a < -0.05)) if pedals else 0.0,
                                    "throttle_frac": float(np.mean(pedals_a > 0.05)) if pedals else 0.0})
        finally:
            env.close()
    if out_path is not None:
        out = pathlib.Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(records, indent=2) + "\n")
    return records

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--seeds", default="10000,10001")
    ap.add_argument("--set-name", default="realistic"); ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=4000); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    seeds = [int(s) for s in str(a.seeds).split(",") if s.strip()]
    recs = evaluate(a.model, seeds, set_name=a.set_name, k=a.k, max_steps=a.max_steps, out_path=a.out)
    print(json.dumps(recs, indent=2)); return recs

if __name__ == "__main__":
    main()
