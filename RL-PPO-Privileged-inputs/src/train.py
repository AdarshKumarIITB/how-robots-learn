"""SB3 training entry (task 0.17).

PPO defaults (override per config key): n_steps 1024 per env, batch_size 512, n_epochs 10,
gae_lambda 0.95, learning_rate 3e-4, net_arch 2x256 separate actor/critic
(RL-claude-v1/rl_plan.html section 3). Observations are normalised with VecNormalize
(norm_reward off); its stats are saved to vecnormalize.pkl beside model.zip.
progress.csv gains rollout/ep_progress_mean (metres) and rollout/ep_finish_rate over the
last 100 episodes. Optional budget_minutes stops training on wall-clock. done.json marks a
completed run (read by watchdog/status). Run as a script only: SubprocVecEnv spawns workers.
Config keys added 2026-10-21: reward (name in envs.REWARDS, default "v0"), offtrack_terminal
(default true: off-track exit is a terminal failure, not a bootstrapped truncation), log_std_init
(PPO initial log action std, default 0.0), guard_min_steps / guard_patience / guard_stop_on
(rl2/src/guardrails.py BehaviorCallback: behavior.jsonl, alerts.jsonl, behavior/* columns).
Config keys added 2026-10-21 by the inputs lead (all optional; absent = the exact previous behaviour):
features_extractor (name in rl2/src/extractors.py EXTRACTORS) + features_extractor_kwargs; device (SB3 device,
default "auto"); torch_threads (learner torch threads); update_device (PPO only: rollouts on CPU, gradient
updates on this device, rl2/src/split_ppo.py). Dict-observation sets (rl2/src/obs_x.py DICT_SETS) use
MultiInputPolicy and normalise only the "vec" key.
Config keys added 2026-10-26 for plan v3 (rl2/orchestra/PLAN_v3.md; optional, absent = the exact previous behaviour):
restart_p_line (passed to envs.make_vec: random restarts, a share p_line of episodes start on the line; training only);
restart_p_focus (passed to envs.make_vec: share of random starts placed in the hard zones, cut after 15 s; training only);
restart_p_wet_bend (passed to envs.make_vec: share of focused starts with the wet patch moved onto a hard bend; training only);
init_model (a run folder or a checkpoint zip: after the model is built, its policy weights are loaded from that zip and
its observation-normalisation stats from the matching vecnormalize pickle, which keep updating; the learning-rate schedule,
the optimiser and the step counter start fresh; a path that does not exist stops the run before anything is built).
With the restart wrapper, progress.csv also gets rollout/ep_line_start_frac and rollout/ep_finish_rate_line.
"""
from __future__ import annotations
import collections, json, pathlib, sys, time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import paths  # noqa: E402  (sets sys.path, blocks the old rl package)

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize
from envs import make_vec
from gamma import gamma as gamma_fn
from guardrails import BehaviorCallback

_ALGOS = {"PPO": PPO, "SAC": SAC}

class HeartbeatCallback(BaseCallback):
    def __init__(self, path, interval: float = 1.0):
        super().__init__(); self.path = pathlib.Path(path); self.interval = interval; self._last = 0.0; self._start = None
    def _loss(self):
        try:
            values = self.model.logger.name_to_value
            for key in ("train/loss", "loss", "train/policy_gradient_loss"):
                v = values.get(key)
                if v is not None and np.isfinite(float(v)): return float(v)
        except Exception:
            pass
        return None
    def _write(self):
        now = time.monotonic()
        if self._start is None: self._start, self._started_epoch = now, time.time()
        elapsed = max(now - self._start, 1e-9)
        step = int(getattr(self, "num_timesteps", 0) or 0)
        payload = {"ts": float(time.time()), "started": float(self._started_epoch), "step": step,
                   "steps_per_s": float(step / elapsed) if step else 0.0,
                   "loss": self._loss()}
        self.path.write_text(json.dumps(payload) + "\n"); self._last = now
    def _on_training_start(self): self._start, self._started_epoch = time.monotonic(), time.time(); self._write()
    def _on_step(self) -> bool:
        if time.monotonic() - self._last >= self.interval: self._write()
        return True

class NaNCallback(BaseCallback):
    def _on_step(self) -> bool:
        for key in ("rewards", "new_obs", "actions"):
            v = self.locals.get(key)
            vals = list(v.values()) if isinstance(v, dict) else [v]  # dict observations (obs_x.DICT_SETS)
            if v is not None and not all(np.all(np.isfinite(np.asarray(x, dtype=np.float64))) for x in vals):
                raise FloatingPointError(f"non-finite {key} at step {self.num_timesteps}")
        return True

class TimeCheckpointCallback(CheckpointCallback):
    """CheckpointCallback triggered by wall-clock (1800s) instead of step count."""
    def __init__(self, save_path, interval_s: float = 1800.0):
        super().__init__(save_freq=10**18, save_path=str(save_path), name_prefix="ckpt")
        self.interval_s = interval_s; self._last = time.monotonic()
    def _on_step(self) -> bool:
        if time.monotonic() - self._last >= self.interval_s:
            self._last = time.monotonic()
            self.model.save(self._checkpoint_path(extension="zip"))
            venv = self.model.get_vec_normalize_env()
            if venv is not None: venv.save(self._checkpoint_path("vecnormalize_", extension="pkl"))
        return True

class StepCheckpointCallback(CheckpointCallback):
    """C4: checkpoint every `every_steps` training steps (key checkpoint_every_steps) instead of every N seconds.
    Same file names as the wall-clock one: ckpt_<num_timesteps>_steps.zip and ckpt_vecnormalize_<num_timesteps>_steps.pkl."""
    def __init__(self, save_path, every_steps: int):
        super().__init__(save_freq=10**18, save_path=str(save_path), name_prefix="ckpt")
        self.every_steps = int(every_steps); self._last_step = 0
    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_step >= self.every_steps:
            self._last_step = self.num_timesteps
            self.model.save(self._checkpoint_path(extension="zip"))
            venv = self.model.get_vec_normalize_env()
            if venv is not None: venv.save(self._checkpoint_path("vecnormalize_", extension="pkl"))
        return True

def _std_floor_at(t, start, end, steps) -> float:
    """C2: floor value at training step t: linear start -> end over `steps`, then flat at end."""
    if steps is None or steps <= 0: return float(end)
    return float(start + (end - start) * min(1.0, max(0.0, t / steps)))

class StdClampCallback(BaseCallback):
    """C2: clamp the policy's action std (the log_std parameter PPO samples with) into [floor_t, ceiling].
    Runs at training start and at every rollout start, i.e. right after each update (SB3 on_policy_algorithm.py collect_rollouts),
    and overwrites the pending train/std log with the clamped value, so logged std == the std used for the next rollout.
    Adam may undershoot the floor by about 5% inside one update; the next rollout start corrects it."""
    def __init__(self, floor_start=None, floor_end=None, floor_steps=None, ceiling=None):
        super().__init__()
        if floor_start is None and ceiling is None: raise ValueError("StdClampCallback needs std_floor_start or std_ceiling")
        self.floor_start = None if floor_start is None else float(floor_start)
        self.floor_end = self.floor_start if floor_end is None else float(floor_end)
        self.floor_steps = None if floor_steps is None else float(floor_steps)
        self.ceiling = None if ceiling is None else float(ceiling)
    def floor_now(self):
        if self.floor_start is None: return None
        return _std_floor_at(self.num_timesteps, self.floor_start, self.floor_end, self.floor_steps)
    def clamp(self):
        import math, torch
        lo = self.floor_now()
        with torch.no_grad():
            self.model.policy.log_std.data.clamp_(min=None if lo is None else math.log(lo),
                                                  max=None if self.ceiling is None else math.log(self.ceiling))
        std = float(torch.exp(self.model.policy.log_std).mean().item())
        self.logger.record("train/std", std)
        if lo is not None: self.logger.record("policy/std_floor", lo)
        return std
    def _on_training_start(self) -> None: self.clamp()
    def _on_rollout_start(self) -> None: self.clamp()
    def _on_step(self) -> bool: return True

class ProgressCallback(BaseCallback):
    """Per-episode cumulative progress (m) and finish flag from the final info of each episode.
    With random restarts (info["restart_at_line"], rl2/src/restart.py) also the share of episodes that started on the line
    and the finish rate of those episodes, over the same window."""
    def __init__(self, window: int = 100):
        super().__init__(); self.progress = collections.deque(maxlen=window); self.finished = collections.deque(maxlen=window)
        self.at_line = collections.deque(maxlen=window)  # (started on the line, finished) per episode, restart runs only
    def _on_step(self) -> bool:
        for done, info in zip(self.locals.get("dones", ()), self.locals.get("infos", ())):
            if done and "cumulative_progress" in info:
                self.progress.append(float(info["cumulative_progress"]))
                self.finished.append(float(bool(info.get("lap_completed", False))))
                if "restart_at_line" in info:
                    self.at_line.append((bool(info["restart_at_line"]), bool(info.get("lap_completed", False))))
        return True
    def _on_rollout_end(self) -> None:
        if self.progress:
            self.logger.record("rollout/ep_progress_mean", float(np.mean(self.progress)))
            self.logger.record("rollout/ep_finish_rate", float(np.mean(self.finished)))
        if self.at_line:
            line = [fin for at, fin in self.at_line if at]
            self.logger.record("rollout/ep_line_start_frac", len(line) / len(self.at_line))
            if line: self.logger.record("rollout/ep_finish_rate_line", float(np.mean(line)))

class TimeBudgetCallback(BaseCallback):
    """Stop learn() once budget_s of wall-clock has elapsed (plan config key budget_minutes)."""
    def __init__(self, budget_s: float):
        super().__init__(); self.budget_s = budget_s; self._t0 = None
    def _on_training_start(self): self._t0 = time.monotonic()
    def _on_step(self) -> bool:
        return time.monotonic() - self._t0 < self.budget_s

def _load(config):
    if isinstance(config, (str, pathlib.Path)):
        p = pathlib.Path(config)
        return json.loads(p.read_text()) if p.suffix == ".json" else __import__("yaml").safe_load(p.read_text())
    if isinstance(config, dict): return dict(config)
    raise ValueError(f"config must be dict or path, got {type(config).__name__}")

def _extractor_kwargs(cfg, set_name) -> dict:
    """policy_kwargs entries for config key features_extractor (rl2/src/extractors.py)."""
    from extractors import EXTRACTORS
    name = str(cfg["features_extractor"])
    if name not in EXTRACTORS: raise ValueError(f"unknown features_extractor {name!r}; known {sorted(EXTRACTORS)}")
    fkw = dict(cfg.get("features_extractor_kwargs") or {})
    if name == "lidar_cnn":
        from obs_x import LIDAR_START, STACK
        if set_name in LIDAR_START: fkw.setdefault("lidar_start", LIDAR_START[set_name])
        elif set_name.endswith("_s4") and set_name[:-3] in LIDAR_START:
            fkw.setdefault("lidar_start", LIDAR_START[set_name[:-3]]); fkw.setdefault("frames", STACK)
        elif set_name in ("realistic", "oracle", "oracle_plus"): fkw.setdefault("lidar_start", 9 if set_name == "realistic" else 16)
        else: raise ValueError(f"lidar_cnn: set {set_name!r} has no lidar")
    if name == "bev_ae" and not fkw.get("pretrained"): raise ValueError("bev_ae needs features_extractor_kwargs.pretrained")
    return {"features_extractor_class": EXTRACTORS[name], "features_extractor_kwargs": fkw}

def _init_model_files(cfg):
    """(model zip, vecnormalize pickle or None) for config key init_model, or None when the key is absent.
    A run folder gives model.zip + vecnormalize.pkl; checkpoints/ckpt_<n>_steps.zip gives ckpt_vecnormalize_<n>_steps.pkl
    beside it; any other zip gives vecnormalize.pkl beside it. A relative path is taken from the method directory.
    Raises FileNotFoundError naming the missing file (the pickle is required unless norm_obs is false)."""
    value = cfg.get("init_model")
    if value is None: return None
    p = pathlib.Path(str(value)).expanduser()
    if not p.is_absolute(): p = paths.RL2 / p
    if not p.exists():
        raise FileNotFoundError(f"init_model: {p} does not exist. Set init_model to the best stage-1 run folder or checkpoint zip.")
    if p.is_dir():
        zip_path, pkl = p / "model.zip", p / "vecnormalize.pkl"
    else:
        stem = p.name[:-4] if p.name.endswith(".zip") else p.name
        zip_path = p
        pkl = (p.parent / f"ckpt_vecnormalize_{stem[len('ckpt_'):]}.pkl" if stem.startswith("ckpt_") and stem.endswith("_steps")
               else p.parent / "vecnormalize.pkl")
    if not zip_path.is_file(): raise FileNotFoundError(f"init_model: model file {zip_path} does not exist")
    if not bool(cfg.get("norm_obs", True)): return zip_path, None
    if not pkl.is_file(): raise FileNotFoundError(f"init_model: observation-normalisation stats {pkl} do not exist")
    return zip_path, pkl

def _apply_init_model(model, vec, files) -> None:
    """Load the policy weights (not the optimiser, not the step counter, not the schedule) and copy the obs-normalisation
    stats into the live VecNormalize, which stays in training mode so the stats keep updating."""
    import copy, pickle
    from stable_baselines3.common.save_util import load_from_zip_file
    zip_path, pkl = files
    _, params, _ = load_from_zip_file(str(zip_path), device=model.device, load_data=False)
    model.policy.load_state_dict(params["policy"])  # strict: the network must have the same shape
    if pkl is not None:
        src = pickle.loads(pathlib.Path(pkl).read_bytes())
        old, new = src.obs_rms, vec.obs_rms
        if not isinstance(new, dict) and getattr(old, "mean", np.zeros(0)).shape != new.mean.shape:
            raise ValueError(f"init_model: stats in {pkl} have shape {old.mean.shape}, this run's inputs {new.mean.shape}")
        vec.obs_rms = copy.deepcopy(old)
        vec.training = True

def _make_callbacks(cfg, run_dir, k, heartbeat, total) -> list:
    """Callback list of a run. Optional parts are added only when their config key is set (absent = old behaviour)."""
    callbacks = [heartbeat, NaNCallback(), ProgressCallback(),
                 BehaviorCallback(run_dir, dt_agent=0.02 * k, min_steps=int(cfg.get("guard_min_steps", 100_000)),
                                  patience=int(cfg.get("guard_patience", 3)), stop_on=tuple(cfg.get("guard_stop_on", ())))]
    if cfg.get("std_floor_start") is not None or cfg.get("std_ceiling") is not None:
        if cfg.get("use_sde"): raise ValueError("std_floor/std_ceiling need a Gaussian policy: use_sde must be false")
        callbacks.append(StdClampCallback(cfg.get("std_floor_start"), cfg.get("std_floor_end"),
                                          cfg.get("std_floor_steps", total), cfg.get("std_ceiling")))
    if cfg.get("checkpoint_every_steps") is not None:
        callbacks.append(StepCheckpointCallback(run_dir / "checkpoints", int(cfg["checkpoint_every_steps"])))
    else:
        callbacks.append(TimeCheckpointCallback(run_dir / "checkpoints", float(cfg.get("checkpoint_interval_s", 1800.0))))
    if cfg.get("budget_minutes") is not None:
        callbacks.append(TimeBudgetCallback(float(cfg["budget_minutes"]) * 60.0))
    return callbacks

def train(config) -> pathlib.Path:
    cfg = _load(config)
    algo_name = str(cfg.get("algo", "PPO")).upper()
    if algo_name not in _ALGOS: raise ValueError(f"unknown algo {cfg.get('algo')!r}")
    total = cfg.get("total_timesteps")
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0: raise ValueError("total_timesteps must be positive int")
    n_envs, k, seed = int(cfg.get("n_envs", 1)), int(cfg.get("k", 1)), int(cfg.get("seed", 0))
    cfg["seed"] = seed  # config.json records the resolved training seed (report.json "seed" reads it)
    H = int(cfg.get("H", cfg.get("horizon", 4000)))
    set_name = cfg.get("set_name", "realistic")
    init_files = _init_model_files(cfg)  # a missing init_model path stops the run here, before anything is built
    run_dir = paths.check_inside_rl2(cfg.get("run_dir", cfg.get("out_dir", paths.RUNS / f"{algo_name.lower()}-{int(time.time())}")))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    discount = gamma_fn(k, H)  # validates k/H
    if cfg.get("torch_threads") is not None:
        import torch; torch.set_num_threads(int(cfg["torch_threads"]))
    raw_vec = make_vec(n_envs, set_name, k, seed, reward=str(cfg.get("reward", "v0")),
                       offtrack_terminal=bool(cfg.get("offtrack_terminal", True)),
                       **({"restart_p_line": float(cfg["restart_p_line"])} if cfg.get("restart_p_line") is not None else {}),
                       **({"restart_p_focus": float(cfg["restart_p_focus"])} if cfg.get("restart_p_focus") else {}),
                       **({"restart_p_wet_bend": float(cfg["restart_p_wet_bend"])} if cfg.get("restart_p_wet_bend") else {}))
    from gymnasium import spaces as _spaces
    is_dict = isinstance(raw_vec.observation_space, _spaces.Dict)
    vec = VecNormalize(raw_vec, norm_obs=bool(cfg.get("norm_obs", True)),
                       norm_reward=bool(cfg.get("norm_reward", False)), clip_obs=10.0, gamma=discount, **({"norm_obs_keys": ["vec"]} if is_dict else {}))
    t0 = time.monotonic()
    try:
        net = [int(x) for x in cfg.get("net_arch", [256, 256])]
        kwargs = {"gamma": discount, "seed": seed, "verbose": 0,
                  "learning_rate": float(cfg.get("learning_rate", 3e-4))}
        if algo_name == "PPO":
            kwargs.update(n_steps=int(cfg.get("n_steps", 1024)), batch_size=int(cfg.get("batch_size", 512)),
                          n_epochs=int(cfg.get("n_epochs", 10)), gae_lambda=float(cfg.get("gae_lambda", 0.95)),
                          ent_coef=float(cfg.get("ent_coef", 0.0)),
                          **({"target_kl": float(cfg["target_kl"])} if cfg.get("target_kl") is not None else {}),  # C3
                          use_sde=bool(cfg.get("use_sde", False)), sde_sample_freq=int(cfg.get("sde_sample_freq", -1)),
                          policy_kwargs={"net_arch": {"pi": net, "vf": net},
                                         "log_std_init": float(cfg.get("log_std_init", 0.0))})
            for _key in ("squash_output", "use_expln"):  # gSDE-only, additive: absent from cfg -> SB3 defaults (False)
                if cfg.get(_key) is not None: kwargs["policy_kwargs"][_key] = bool(cfg[_key])
        else:
            kwargs.update(learning_starts=int(cfg.get("learning_starts", 0)), policy_kwargs={"net_arch": net})
        if cfg.get("lr_final_frac") is not None:  # additive: linear lr anneal lr0 -> lr0*frac over total_timesteps (absent -> constant)
            _lr0, _fr = float(kwargs["learning_rate"]), float(cfg["lr_final_frac"])
            kwargs["learning_rate"] = lambda progress_remaining, _a=_lr0, _f=_fr: _a * (_f + (1.0 - _f) * progress_remaining)
        if cfg.get("features_extractor"):
            kwargs["policy_kwargs"] = {**kwargs.get("policy_kwargs", {}), **_extractor_kwargs(cfg, set_name)}
        if cfg.get("device") is not None:
            kwargs["device"] = str(cfg["device"])
        policy_name = "MultiInputPolicy" if is_dict else "MlpPolicy"
        if cfg.get("update_device") and algo_name == "PPO":  # act on CPU, learn on e.g. MPS (rl2/src/split_ppo.py)
            from split_ppo import SplitDevicePPO
            kwargs.pop("device", None)
            model = SplitDevicePPO(policy_name, vec, update_device=str(cfg["update_device"]), **kwargs)
        else:
            model = _ALGOS[algo_name](policy_name, vec, **kwargs)
        for _m in model.policy.modules():  # pretrained extractors: undo SB3's orthogonal re-init (rl2/src/extractors.py)
            if hasattr(_m, "load_pretrained"): _m.load_pretrained()
        if init_files is not None:  # stage 2 starts from a stage-1 checkpoint (plan v3 section 3c)
            _apply_init_model(model, vec, init_files)
            (run_dir / "init_model.json").write_text(json.dumps({"model": str(init_files[0]),
                                                                "vecnormalize": None if init_files[1] is None else str(init_files[1])}) + "\n")
        model.set_logger(configure(str(run_dir), ["stdout", "csv"]))
        heartbeat = HeartbeatCallback(run_dir / "heartbeat.json")
        callbacks = _make_callbacks(cfg, run_dir, k, heartbeat, total)
        model.learn(total_timesteps=total, callback=callbacks)
        vec.save(str(run_dir / "vecnormalize.pkl"))  # stats first: a model.zip never exists without them
        model.save(str(run_dir / "model"))
        # Final heartbeat so freshness reflects completed training.
        heartbeat._write()
        wall = time.monotonic() - t0
        (run_dir / "done.json").write_text(json.dumps({
            "finished_at": float(time.time()), "step": int(model.num_timesteps), "wall_s": float(wall),
            "steps_per_s": float(model.num_timesteps / max(wall, 1e-9))}) + "\n")
    finally:
        vec.close()
    return run_dir

if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser()
    _parser.add_argument("--config", required=True)
    _parser.add_argument("--run-dir", default=None)
    _args = _parser.parse_args()
    _cfg = _load(_args.config)
    if _args.run_dir is not None:
        _cfg["run_dir"] = _args.run_dir
    _run_dir = train(_cfg)
    print(_run_dir)
