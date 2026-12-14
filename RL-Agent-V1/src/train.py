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
RL Agent V1 (2026-10-27): set_name v1_hand / v1_lidar / v1_picture (src/obs_valid.py). v1_lidar with features_extractor
lidar_cnn gets lidar_start = the car block size and frames = 1; v1_picture is a Dict set and takes the MultiInputPolicy path.
Config keys added 2026-10-26 for plan v3 (rl2/orchestra/PLAN_v3.md; optional, absent = the exact previous behaviour):
restart_p_line (passed to envs.make_vec: random restarts, a share p_line of episodes start on the line; training only);
restart_p_focus (passed to envs.make_vec: share of random starts placed in the hard zones, cut after 15 s; training only);
restart_p_wet_bend (passed to envs.make_vec: share of focused starts with the wet patch moved onto a hard bend; training only);
init_model (a run folder or a checkpoint zip: after the model is built, its policy weights are loaded from that zip and
its observation-normalisation stats from the matching vecnormalize pickle, which keep updating; the learning-rate schedule,
the optimiser and the step counter start fresh; a path that does not exist stops the run before anything is built).
With the restart wrapper, progress.csv also gets rollout/ep_line_start_frac and rollout/ep_finish_rate_line.
Resume (2026-10-28, additive: absent = the exact previous behaviour). `--resume` on the command line, or config key resume: true, continues the
run in its own folder (run_dir) as if it had never stopped, for example after the wall-clock budget stop: the newest saved state (model.zip with
vecnormalize.pkl, or the newest checkpoints/ckpt_<N>_steps.zip with its stats, whichever has more steps) is loaded with the right class (PPO, or
SplitDevicePPO with update_device), so weights, optimiser state and num_timesteps come back; the observation stats come back and keep updating;
learn() gets the REMAINING steps with reset_num_timesteps=False, so SB3's progress_remaining (and the linear learning-rate anneal over
total_timesteps) continues exactly where it was; the learning-rate function is rebuilt from the config (not unpickled). Checkpoints, heartbeat,
behavior.jsonl and the std floor use the true global step. There is NO wall-clock budget in a resumed run. The old progress.csv is never opened for
writing: this resume logs to progress_resume<n>.csv. done.json of the stopped run is moved to done_budget_stop.json (done_budget_stop_<n>.json
from the second resume). Both the training seed and the environment seed are offset by 1000 * n so the cars do not replay the tracks of step 0.
Every resume is recorded in config.json under "resumes" and in resume_notes.json; the state it started from is copied to resume_points/.
Decoupled critic (2026-10-28, additive: both keys absent = the exact previous behaviour; checked by _decouple_settings before anything is
built). decouple_critic: true (PPO with init_model only) builds the policy with share_features_extractor=False, so the driving part (actor)
and the value part (critic) each have their own features extractor. Both are loaded from the checkpoint's one shared extractor
(_decoupled_state), so the loaded model acts and values exactly as the checkpoint; after that, the critic's re-fit to a new reward no
longer moves what the actor sees (analysis/reward_finetune/REVIEW.md section 3e). For a network whose extractor has no weights (MlpPolicy,
FlattenExtractor) it changes nothing. critic_warmup_steps: N (needs decouple_critic) makes every update whose rollout ends at or before
step N train the critic only (CriticWarmupCallback); then normal PPO on everything. init_model.json records both keys.
"""
from __future__ import annotations
import collections, json, pathlib, re, shutil, sys, time, zipfile
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import paths  # noqa: E402  (sets sys.path, blocks the old rl package)

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import Logger, configure, make_output_format
from stable_baselines3.common.vec_env import VecNormalize
from envs import make_vec
from gamma import gamma as gamma_fn
from guardrails import BehaviorCallback

_ALGOS = {"PPO": PPO, "SAC": SAC}

class HeartbeatCallback(BaseCallback):
    def __init__(self, path, interval: float = 1.0):
        super().__init__(); self.path = pathlib.Path(path); self.interval = interval; self._last = 0.0; self._start = None; self._step0 = 0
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
                   "steps_per_s": float((step - self._step0) / elapsed) if step > self._step0 else 0.0,  # this process only (a resume starts at step0)
                   "loss": self._loss()}
        self.path.write_text(json.dumps(payload) + "\n"); self._last = now
    def _on_training_start(self): self._start, self._started_epoch = time.monotonic(), time.time(); self._step0 = int(self.model.num_timesteps); self._write()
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
    def __init__(self, save_path, every_steps: int, start_step: int = 0):
        super().__init__(save_freq=10**18, save_path=str(save_path), name_prefix="ckpt")
        # start_step: the global step a resumed run starts at; the next save is at the next multiple of every_steps (names continue)
        self.every_steps = int(every_steps); self._last_step = (int(start_step) // self.every_steps) * self.every_steps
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

class CriticWarmupCallback(BaseCallback):
    """critic_warmup_steps N (with decouple_critic): an update whose rollout ends at or before global step N trains the critic only
    (vf_features_extractor, mlp_extractor.value_net, value_net). The actor's parameters (pi_features_extractor, mlp_extractor.policy_net,
    action_net, log_std) get requires_grad off for that update: no gradient reaches them and Adam skips them (a parameter without a
    gradient is not stepped). Their own requires_grad flags come back afterwards (a frozen bev_ae encoder stays frozen).
    progress.csv: train/critic_only is 1 for a critic-only update and 0 after, on the row that holds that update's train/* values."""
    def __init__(self, steps: int):
        super().__init__(); self.steps = int(steps); self._saved = None; self._last = None
    def _actor_params(self) -> list:
        import torch
        pol = self.model.policy
        if pol.share_features_extractor: raise RuntimeError("critic warm-up needs decouple_critic (share_features_extractor=False)")
        params = [p for m in (pol.pi_features_extractor, pol.mlp_extractor.policy_net, pol.action_net) for p in m.parameters()]
        if isinstance(getattr(pol, "log_std", None), torch.nn.Parameter): params.append(pol.log_std)
        return params
    def _on_rollout_start(self) -> None:  # after the previous update, before its row is written (SB3 on_policy_algorithm.py learn)
        if self._last is not None: self.logger.record("train/critic_only", self._last)
    def _on_rollout_end(self) -> None:    # right before the update of this rollout
        warm = self.num_timesteps <= self.steps
        if warm and self._saved is None:
            self._saved = [(p, p.requires_grad) for p in self._actor_params()]
            for p, _ in self._saved: p.requires_grad_(False)
            print(f"critic warm-up: updates up to step {self.steps} train the critic only (now at step {self.num_timesteps})", flush=True)
        elif not warm and self._saved is not None:
            for p, flag in self._saved: p.requires_grad_(flag)
            self._saved = None
            print(f"critic warm-up over at step {self.num_timesteps}: actor and critic train from this update on", flush=True)
        self._last = int(warm)
    def _on_step(self) -> bool: return True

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
        from obs_valid import LIDAR_START as V1_LIDAR_START  # RL Agent V1: the 128 beams sit after the car block
        if set_name in V1_LIDAR_START:
            fkw.setdefault("lidar_start", V1_LIDAR_START[set_name]); fkw.setdefault("frames", 1)
        elif set_name in LIDAR_START: fkw.setdefault("lidar_start", LIDAR_START[set_name])
        elif set_name.endswith("_s4") and set_name[:-3] in LIDAR_START:
            fkw.setdefault("lidar_start", LIDAR_START[set_name[:-3]]); fkw.setdefault("frames", STACK)
        elif set_name in ("realistic", "oracle", "oracle_plus"): fkw.setdefault("lidar_start", 9 if set_name == "realistic" else 16)
        else: raise ValueError(f"lidar_cnn: set {set_name!r} has no lidar")
    if name == "bev_ae" and not fkw.get("pretrained"): raise ValueError("bev_ae needs features_extractor_kwargs.pretrained")
    return {"features_extractor_class": EXTRACTORS[name], "features_extractor_kwargs": fkw}

def _decouple_settings(cfg, algo_name: str = "PPO") -> tuple:
    """(decouple_critic, critic_warmup_steps) of a config, checked: (False, 0) when both keys are absent (the old behaviour).
    Raises ValueError: decouple_critic must be a bool and needs PPO and init_model; critic_warmup_steps must be an int >= 0 and needs
    decouple_critic (with one shared extractor a critic-only update would still move what the actor sees)."""
    dc, wu = cfg.get("decouple_critic"), cfg.get("critic_warmup_steps")
    if dc is not None and not isinstance(dc, bool): raise ValueError(f"decouple_critic must be true or false, got {dc!r}")
    if wu is not None and (isinstance(wu, bool) or not isinstance(wu, int) or wu < 0):
        raise ValueError(f"critic_warmup_steps must be an int >= 0, got {wu!r}")
    dc, wu = bool(dc), int(wu or 0)
    if dc and algo_name != "PPO": raise ValueError(f"decouple_critic works for PPO only, algo is {algo_name}")
    if dc and cfg.get("init_model") is None:
        raise ValueError("decouple_critic is a fine-tune option: it needs init_model (both extractors start from the checkpoint's one)")
    if wu and not dc: raise ValueError("critic_warmup_steps needs decouple_critic: true")
    return dc, wu

def _decoupled_state(state: dict) -> dict:
    """Checkpoint policy weights for a policy with share_features_extractor=False. In SB3's state dict a shared extractor appears
    three times with the same tensors (features_extractor.*, pi_features_extractor.*, vf_features_extractor.*); the actor's extractor
    is features_extractor = pi_features_extractor, the critic's is vf_features_extractor. Both get the checkpoint's features_extractor.*.
    A checkpoint whose critic already has its own extractor (vf_features_extractor.* differs) is returned as it is."""
    import torch
    fe = {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith("features_extractor.")}
    vf = {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith("vf_features_extractor.")}
    if vf and not (set(vf) == set(fe) and all(torch.equal(vf[k], fe[k]) for k in fe)): return state
    out = dict(state)
    for k, v in fe.items(): out[f"pi_features_extractor.{k}"] = out[f"vf_features_extractor.{k}"] = v
    return out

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

def _apply_init_model(model, vec, files, decouple: bool = False) -> None:
    """Load the policy weights (not the optimiser, not the step counter, not the schedule) and copy the obs-normalisation
    stats into the live VecNormalize, which stays in training mode so the stats keep updating. decouple (config decouple_critic, the
    policy built with share_features_extractor=False): the critic's extractor also gets the checkpoint's shared extractor weights,
    then every loaded tensor is checked equal and the two extractors checked not to share storage."""
    import copy, pickle
    from stable_baselines3.common.save_util import load_from_zip_file
    zip_path, pkl = files
    _, params, _ = load_from_zip_file(str(zip_path), device=model.device, load_data=False)
    if not decouple:
        model.policy.load_state_dict(params["policy"])  # strict: the network must have the same shape
    else:  # decouple_critic: the actor's and the critic's extractor both start from the checkpoint's shared one
        import torch
        state = _decoupled_state(params["policy"])
        model.policy.load_state_dict(state)  # strict
        mine = model.policy.state_dict()
        bad = [k for k, v in state.items() if not torch.equal(mine[k], v.to(mine[k].device))]
        if bad: raise RuntimeError(f"init_model with decouple_critic: weights differ after loading: {bad[:5]}")
        pi, vf = model.policy.pi_features_extractor, model.policy.vf_features_extractor
        if pi is vf or any(a.data_ptr() == b.data_ptr() for a, b in zip(pi.parameters(), vf.parameters())):
            raise RuntimeError("init_model with decouple_critic: the actor and the critic still share extractor weights")
    if pkl is not None:
        src = pickle.loads(pathlib.Path(pkl).read_bytes())
        old, new = src.obs_rms, vec.obs_rms
        if not isinstance(new, dict) and getattr(old, "mean", np.zeros(0)).shape != new.mean.shape:
            raise ValueError(f"init_model: stats in {pkl} have shape {old.mean.shape}, this run's inputs {new.mean.shape}")
        vec.obs_rms = copy.deepcopy(old)
        vec.training = True

def _linear_lr(lr0: float, frac: float):
    """Learning rate as a function of SB3's progress_remaining (1 at the start of training, 0 at total_timesteps): lr0 -> lr0 * frac, linear."""
    return lambda progress_remaining, _a=lr0, _f=frac: _a * (_f + (1.0 - _f) * progress_remaining)

def _zip_steps(zip_path) -> int:
    """num_timesteps stored inside an SB3 model zip (its 'data' member is plain JSON)."""
    with zipfile.ZipFile(zip_path) as z: return int(json.loads(z.read("data"))["num_timesteps"])

def _resume_files(run_dir):
    """(model zip, vecnormalize pickle, steps) of the newest saved state in a run folder: model.zip + vecnormalize.pkl, or a
    checkpoints/ckpt_<N>_steps.zip + ckpt_vecnormalize_<N>_steps.pkl pair. The one with the most steps wins (a tie goes to model.zip);
    a zip that cannot be read (a save cut short) is skipped. Raises FileNotFoundError when there is none."""
    found, run_dir = [], pathlib.Path(run_dir)
    pairs = [(run_dir / "model.zip", run_dir / "vecnormalize.pkl", 1)]
    for z in (run_dir / "checkpoints").glob("ckpt_*_steps.zip"):
        n = re.findall(r"(\d+)_steps", z.name)[0]
        pairs.append((z, z.parent / f"ckpt_vecnormalize_{n}_steps.pkl", 0))
    for z, pkl, rank in pairs:
        if z.is_file() and pkl.is_file():
            try: found.append((_zip_steps(z), rank, z, pkl))
            except (zipfile.BadZipFile, KeyError, ValueError): continue
    if not found: raise FileNotFoundError(f"resume: no model.zip + vecnormalize.pkl and no checkpoint pair in {run_dir}")
    steps, _, z, pkl = max(found, key=lambda f: (f[0], f[1]))
    return z, pkl, steps

def _resume_index(run_dir) -> int:
    """1 for the first resume of a run folder, 2 for the next, ... (one progress_resume<n>.csv per resume)."""
    return 1 + len(list(pathlib.Path(run_dir).glob("progress_resume*.csv")))

def _load_resumed(cfg, vec, zip_path, lr, seed):
    """The model of a saved zip (weights, optimiser state, num_timesteps) on the live env `vec`, with the right class.
    The learning-rate function comes from the config (custom_objects), the saved lambda is not unpickled. `seed` replaces the saved seed."""
    custom = {"learning_rate": lr, "lr_schedule": lr}  # _setup_model wraps it again in FloatSchedule (base_class.py _setup_lr_schedule)
    if cfg.get("update_device"):
        import torch
        from split_ppo import SplitDevicePPO
        model = SplitDevicePPO.load(str(zip_path), env=vec, device="cpu", custom_objects=custom, seed=seed)
        model.update_device = torch.device(str(cfg["update_device"]))  # not saved (split_ppo.py _excluded_save_params)
        return model
    return PPO.load(str(zip_path), env=vec, device=str(cfg.get("device", "auto")), custom_objects=custom, seed=seed)

def _record_resume(run_dir, entry) -> None:
    """Append one resume record to config.json ("resumes"; every other key is left as it was) and to resume_notes.json."""
    cj, nj = run_dir / "config.json", run_dir / "resume_notes.json"
    old = json.loads(cj.read_text()) if cj.is_file() else {}
    old.setdefault("resumes", []).append(entry)
    notes = json.loads(nj.read_text()) if nj.is_file() else []
    for path, value in ((cj, old), (nj, notes + [entry])):  # replaced in one step: the tracker and the page read config.json while this runs
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(value, indent=2, default=str) + "\n"); tmp.replace(path)

def _make_callbacks(cfg, run_dir, k, heartbeat, total, resume_from_step=None) -> list:
    """Callback list of a run. Optional parts are added only when their config key is set (absent = old behaviour).
    resume_from_step (a resumed run, the global step it starts at): checkpoints continue from the next multiple, no wall-clock budget,
    the behaviour alarm keeps its best progress so far."""
    callbacks = [heartbeat, NaNCallback(), ProgressCallback(),
                 BehaviorCallback(run_dir, dt_agent=0.02 * k, min_steps=int(cfg.get("guard_min_steps", 100_000)),
                                  patience=int(cfg.get("guard_patience", 3)), stop_on=tuple(cfg.get("guard_stop_on", ())))]
    if resume_from_step is not None:  # BehaviorCallback.best_progress (PROGRESS_REGRESSION alarm) is not saved in the model: read it back
        try:
            rows = [json.loads(line) for line in (run_dir / "behavior.jsonl").read_text().splitlines() if line.strip()]
            callbacks[-1].best_progress = max([float(r["episode/progress_mean"]) for r in rows if "episode/progress_mean" in r] + [0.0])
        except (OSError, ValueError): pass
    if cfg.get("std_floor_start") is not None or cfg.get("std_ceiling") is not None:
        if cfg.get("use_sde"): raise ValueError("std_floor/std_ceiling need a Gaussian policy: use_sde must be false")
        callbacks.append(StdClampCallback(cfg.get("std_floor_start"), cfg.get("std_floor_end"),
                                          cfg.get("std_floor_steps", total), cfg.get("std_ceiling")))
    if cfg.get("checkpoint_every_steps") is not None:
        callbacks.append(StepCheckpointCallback(run_dir / "checkpoints", int(cfg["checkpoint_every_steps"]), start_step=resume_from_step or 0))
    else:
        callbacks.append(TimeCheckpointCallback(run_dir / "checkpoints", float(cfg.get("checkpoint_interval_s", 1800.0))))
    if cfg.get("budget_minutes") is not None and resume_from_step is None:  # a resumed run has no wall-clock limit
        callbacks.append(TimeBudgetCallback(float(cfg["budget_minutes"]) * 60.0))
    if cfg.get("critic_warmup_steps"):  # needs decouple_critic (checked in train by _decouple_settings)
        callbacks.append(CriticWarmupCallback(int(cfg["critic_warmup_steps"])))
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
    resume = bool(cfg.get("resume"))  # continue this run folder from its newest saved state (see the module docstring)
    decouple, warmup = _decouple_settings(cfg, algo_name)  # (False, 0) when the keys are absent; a bad value stops here, before anything is built
    init_files = None if resume else _init_model_files(cfg)  # a missing init_model path stops the run here, before anything is built
    run_dir = paths.check_inside_rl2(cfg.get("run_dir", cfg.get("out_dir", paths.RUNS / f"{algo_name.lower()}-{int(time.time())}")))
    env_seed = seed
    if resume:  # everything that can fail on the saved state fails here, before anything is built or written
        if algo_name != "PPO": raise ValueError("resume works for PPO only (SAC's replay buffer is not saved)")
        if not run_dir.is_dir(): raise FileNotFoundError(f"resume: run folder {run_dir} does not exist")
        r_zip, r_pkl, r_steps = _resume_files(run_dir)
        if r_steps >= total: raise ValueError(f"resume: {r_zip} is already at {r_steps} steps, total_timesteps is {total}")
        r_n = _resume_index(run_dir)
        env_seed = seed + 1000 * r_n  # new tracks: neither the env seeds nor the training seed of step 0 are replayed
    run_dir.mkdir(parents=True, exist_ok=True)
    if not resume: (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    discount = gamma_fn(k, H)  # validates k/H
    if cfg.get("torch_threads") is not None:
        import torch; torch.set_num_threads(int(cfg["torch_threads"]))
    raw_vec = make_vec(n_envs, set_name, k, env_seed, reward=str(cfg.get("reward", "v0")),
                       offtrack_terminal=bool(cfg.get("offtrack_terminal", True)),
                       **({"restart_p_line": float(cfg["restart_p_line"])} if cfg.get("restart_p_line") is not None else {}),
                       **({"restart_p_focus": float(cfg["restart_p_focus"])} if cfg.get("restart_p_focus") else {}),
                       **({"restart_p_wet_bend": float(cfg["restart_p_wet_bend"])} if cfg.get("restart_p_wet_bend") else {}))
    from gymnasium import spaces as _spaces
    is_dict = isinstance(raw_vec.observation_space, _spaces.Dict)
    if resume:  # the saved stats (obs mean/var/count, clip, gamma) come back; training stays on, so they keep updating
        vec = VecNormalize.load(str(r_pkl), raw_vec); vec.training = True
    else:
        vec = VecNormalize(raw_vec, norm_obs=bool(cfg.get("norm_obs", True)),
                           norm_reward=bool(cfg.get("norm_reward", False)), clip_obs=10.0, gamma=discount, **({"norm_obs_keys": ["vec"]} if is_dict else {}))
    t0 = time.monotonic()
    try:
        net = [int(x) for x in cfg.get("net_arch", [256, 256])]
        kwargs = {"gamma": discount, "seed": env_seed, "verbose": 0,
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
            kwargs["learning_rate"] = _linear_lr(_lr0, _fr)
        if cfg.get("features_extractor"):
            kwargs["policy_kwargs"] = {**kwargs.get("policy_kwargs", {}), **_extractor_kwargs(cfg, set_name)}
        if decouple:  # the critic gets its own copy of the features extractor (saved in the zip's policy_kwargs, so PPO.load rebuilds it)
            kwargs["policy_kwargs"]["share_features_extractor"] = False
        if cfg.get("device") is not None:
            kwargs["device"] = str(cfg["device"])
        policy_name = "MultiInputPolicy" if is_dict else "MlpPolicy"
        if resume:  # weights, optimiser state, num_timesteps come back from the zip; nothing is built fresh
            model = _load_resumed(cfg, vec, r_zip, kwargs["learning_rate"], env_seed)
            if int(model.num_timesteps) != r_steps: raise RuntimeError(f"resume: loaded num_timesteps {model.num_timesteps}, expected {r_steps}")
        elif cfg.get("update_device") and algo_name == "PPO":  # act on CPU, learn on e.g. MPS (rl2/src/split_ppo.py)
            from split_ppo import SplitDevicePPO
            kwargs.pop("device", None)
            model = SplitDevicePPO(policy_name, vec, update_device=str(cfg["update_device"]), **kwargs)
        else:
            model = _ALGOS[algo_name](policy_name, vec, **kwargs)
        for _m in ([] if resume else model.policy.modules()):  # pretrained extractors: undo SB3's orthogonal re-init (rl2/src/extractors.py)
            if hasattr(_m, "load_pretrained"): _m.load_pretrained()
        if init_files is not None:  # stage 2 starts from a stage-1 checkpoint (plan v3 section 3c)
            _apply_init_model(model, vec, init_files, decouple=decouple)
            (run_dir / "init_model.json").write_text(json.dumps({"model": str(init_files[0]),
                                                                "vecnormalize": None if init_files[1] is None else str(init_files[1]),
                                                                **({"decouple_critic": True, "critic_warmup_steps": warmup} if decouple else {})}) + "\n")
            if decouple:
                n_fe = sum(p.numel() for p in model.policy.vf_features_extractor.parameters())
                print(f"decouple_critic: actor and critic extractors both loaded from the checkpoint's shared extractor ({n_fe} weights each)"
                      if n_fe else "decouple_critic: this network's extractor has no weights; nothing to decouple, training is the same as without it",
                      flush=True)
        if resume:  # never open progress.csv for writing (SB3's csv logger truncates it): this resume logs to progress_resume<n>.csv
            import datetime
            (run_dir / "resume_points").mkdir(exist_ok=True)
            shutil.copy2(r_zip, run_dir / "resume_points" / f"resume{r_n}_start_{r_steps}.zip")
            shutil.copy2(r_pkl, run_dir / "resume_points" / f"resume{r_n}_start_{r_steps}_vecnormalize.pkl")
            done = run_dir / "done.json"
            if done.is_file(): done.replace(run_dir / ("done_budget_stop.json" if r_n == 1 else f"done_budget_stop_{r_n}.json"))
            old_cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").is_file() else {}
            diffs = {key: [old_cfg.get(key), cfg.get(key)] for key in sorted((set(old_cfg) | set(cfg)) - {"budget_minutes", "run_dir", "out_dir", "resume", "resumes"})
                     if old_cfg.get(key) != cfg.get(key)}
            _record_resume(run_dir, {"n": r_n, "at": datetime.datetime.now().isoformat(timespec="seconds"), "from_model": str(r_zip), "from_vecnormalize": str(r_pkl),
                                     "from_steps": r_steps, "remaining_steps": total - r_steps, "total_timesteps": total, "seed": seed, "env_seed": env_seed,
                                     "training_seed": env_seed, "budget_minutes": None, "update_device": cfg.get("update_device"), "config_diffs": diffs})
            print(f"RESUME {r_n}: {r_zip} at step {r_steps}, {total - r_steps} steps to go (total {total}), env/training seed {env_seed}, "
                  f"progress_resume{r_n}.csv, no wall-clock budget" + (f", WARNING config differs from config.json: {diffs}" if diffs else ""), flush=True)
            model.set_logger(Logger(str(run_dir), [make_output_format("stdout", str(run_dir)), make_output_format("csv", str(run_dir), f"_resume{r_n}")]))
        else:
            model.set_logger(configure(str(run_dir), ["stdout", "csv"]))
        heartbeat = HeartbeatCallback(run_dir / "heartbeat.json")
        callbacks = _make_callbacks(cfg, run_dir, k, heartbeat, total, resume_from_step=r_steps if resume else None)
        # Resume: learn() gets the steps still to go; with reset_num_timesteps=False SB3 adds num_timesteps back (base_class.py _setup_learn:
        # total_timesteps += self.num_timesteps), so _total_timesteps is again total and progress_remaining (the lr anneal) continues.
        model.learn(total_timesteps=(total - r_steps) if resume else total, callback=callbacks, reset_num_timesteps=not resume)
        vec.save(str(run_dir / "vecnormalize.pkl"))  # stats first: a model.zip never exists without them
        model.save(str(run_dir / "model"))
        # Final heartbeat so freshness reflects completed training.
        heartbeat._write()
        wall = time.monotonic() - t0
        (run_dir / "done.json").write_text(json.dumps({
            "finished_at": float(time.time()), "step": int(model.num_timesteps), "wall_s": float(wall),
            "steps_per_s": float((int(model.num_timesteps) - (r_steps if resume else 0)) / max(wall, 1e-9)),
            **({"resume": r_n, "start_step": r_steps} if resume else {})}) + "\n")
    finally:
        vec.close()
    return run_dir

if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser()
    _parser.add_argument("--config", required=True)
    _parser.add_argument("--run-dir", default=None)
    _parser.add_argument("--resume", action="store_true", help="continue the run in --run-dir from its newest saved state, no wall-clock budget")
    _args = _parser.parse_args()
    _cfg = _load(_args.config)
    if _args.run_dir is not None:
        _cfg["run_dir"] = _args.run_dir
    if _args.resume:
        if _cfg.get("run_dir") is None: _parser.error("--resume needs --run-dir (or run_dir in the config)")
        _cfg["resume"] = True
    _run_dir = train(_cfg)
    print(_run_dir)
