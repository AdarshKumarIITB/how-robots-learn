"""Student policies in the exact SB3 layout of the RL runs, saved as PPO-loadable round folders.

A student is a stable_baselines3 PPO object whose policy is the one RL-Agent-V1/src/train.py builds for the set
(train.py:447-471): MlpPolicy or MultiInputPolicy, net_arch pi [256, 256] and vf [256, 256], and the features extractor of
train._extractor_kwargs (train.py:230-247: LidarCNN with lidar_start = the car block for v1_lidar; BevCNN "small" for
v1_picture). The PPO object only lends its policy and its save format; its rollout buffer (n_steps 64) is never used.

A round folder holds model.zip, vecnormalize.pkl and config.json, the files train.py's init_model (train.py:288-289,
308-310, 321-327), tools/score_model.py (score_model.py:38-48), src/evaluate.py (evaluate.py:8-33, 42-66), src/replay.py and
tools/watch.py read. Saving order as train.py:516-517: the stats first, then the model.
"""
from __future__ import annotations
import json, pathlib, time
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import dd  # noqa: F401
import obs_valid as ov
from evaluate import _load_model, load_obs_norm
from gamma import gamma as gamma_fn
from train import _extractor_kwargs

NET_ARCH = [256, 256]
K, H = 2, 9
# The RL run's config keys that the scoring and training tools read (configs/v1_lidar_s2.yaml, configs/v1_picture_s3.yaml;
# evaluate.py:21-26 algo, :89 reward, :61 norm_obs; score_model.py:40-41 set_name and k; train.py _extractor_kwargs).
_RL_CONFIG = {
    "v1_lidar": {"features_extractor": "lidar_cnn"},
    "v1_picture": {"features_extractor": "bev_cnn", "features_extractor_kwargs": {"size": "small"}, "update_device": "mps"},
}
STUDENT_SETS = tuple(_RL_CONFIG)


def rl_config(set_name: str) -> Dict[str, Any]:
    if set_name not in _RL_CONFIG:
        raise ValueError(f"no student config for {set_name!r}; known {STUDENT_SETS}")
    return {"algo": "PPO", "net_arch": list(NET_ARCH), **_RL_CONFIG[set_name], "set_name": set_name, "reward": "C",
            "restart_p_line": 0.3, "offtrack_terminal": True, "n_envs": 10, "n_steps": 1024, "batch_size": 1024,
            "n_epochs": 5, "learning_rate": 3.0e-4, "lr_final_frac": 0.1, "target_kl": 0.03, "ent_coef": 0.0,
            "log_std_init": -1.0, "std_floor_start": 0.10, "std_floor_end": 0.10, "use_sde": False,
            "norm_reward": False, "norm_obs": True, "k": K, "H": H}


class SpacesEnv(gym.Env):
    """An env with the student's spaces and nothing else. PPO needs the spaces to build its policy; it is never stepped."""

    def __init__(self, set_name: str):
        self.observation_space = ov.observation_space(set_name)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)   # racecar_env.py:106-111

    def _zeros(self):
        sp = self.observation_space
        if isinstance(sp, spaces.Dict):
            return {k: np.zeros(s.shape, dtype=s.dtype) for k, s in sp.spaces.items()}
        return np.zeros(sp.shape, dtype=sp.dtype)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._zeros(), {}

    def step(self, action):
        raise RuntimeError("SpacesEnv is never stepped")


def is_dict_set(set_name: str) -> bool:
    return set_name in ov.DICT_SETS


def policy_kwargs(set_name: str) -> Dict[str, Any]:
    cfg = rl_config(set_name)
    return {"net_arch": {"pi": list(NET_ARCH), "vf": list(NET_ARCH)}, "log_std_init": float(cfg["log_std_init"]),
            **_extractor_kwargs(cfg, set_name)}


def build_shell(set_name: str, seed: int = 0, log_std: Optional[np.ndarray] = None) -> Tuple[PPO, VecNormalize]:
    """(model, vec): a fresh PPO whose policy has the RL layout, and the VecNormalize that goes beside it
    (norm_obs, clip 10, and for the dict set only the "vec" key, as train.py:443-444)."""
    vec = VecNormalize(DummyVecEnv([lambda: SpacesEnv(set_name)]), norm_obs=True, norm_reward=False, clip_obs=10.0,
                       gamma=gamma_fn(K, H), **({"norm_obs_keys": ["vec"]} if is_dict_set(set_name) else {}))
    model = PPO("MultiInputPolicy" if is_dict_set(set_name) else "MlpPolicy", vec, n_steps=64, batch_size=64,
                policy_kwargs=policy_kwargs(set_name), device="cpu", seed=int(seed), verbose=0)
    if log_std is not None:
        with torch.no_grad():
            model.policy.log_std.copy_(torch.as_tensor(np.asarray(log_std, dtype=np.float32)))
    return model, vec


def set_obs_stats(vec: VecNormalize, mean: np.ndarray, var: np.ndarray, count: float) -> None:
    """Write frozen input statistics into the VecNormalize (the student's normalisation, PLAN.md Decision 1)."""
    rms = vec.obs_rms["vec"] if isinstance(vec.obs_rms, dict) else vec.obs_rms
    mean = np.asarray(mean, dtype=np.float64); var = np.asarray(var, dtype=np.float64)
    if mean.shape != rms.mean.shape or var.shape != rms.var.shape:
        raise ValueError(f"stats shape {mean.shape} does not match the inputs {rms.mean.shape}")
    rms.mean[...] = mean; rms.var[...] = var; rms.count = float(count)


def save_round(model: PPO, vec: VecNormalize, folder: pathlib.Path, distill: dict) -> pathlib.Path:
    """model.zip, vecnormalize.pkl, config.json into folder. `distill` is recorded under config["distill"]."""
    folder = pathlib.Path(folder); folder.mkdir(parents=True, exist_ok=True)
    set_name = distill["set_name"]
    vec.save(str(folder / "vecnormalize.pkl"))   # stats first, then the model (train.py:516-517)
    model.save(str(folder / "model"))
    cfg = {**rl_config(set_name), "seed": int(distill.get("seed", 0)), "distill": distill,
           "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (folder / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    return folder


class Student:
    """A round folder loaded the way the scoring tools load it (evaluate.py:8-33, 42-66, 103)."""

    def __init__(self, folder: pathlib.Path):
        self.folder = pathlib.Path(folder)
        self.model = _load_model(self.folder)
        self.obs_norm = load_obs_norm(self.folder)     # training=False (evaluate.py:65)
        self.cfg = json.loads((self.folder / "config.json").read_text())
        self.set_name = self.cfg["set_name"]

    def normalize(self, obs):
        return obs if self.obs_norm is None else self.obs_norm.normalize_obs(obs)

    def act(self, obs) -> np.ndarray:
        """The clipped mean action, exactly as evaluate.py:103 drives it."""
        a, _ = self.model.predict(self.normalize(obs), deterministic=True)
        return np.asarray(a, dtype=np.float32).reshape(2)

    @torch.no_grad()
    def mean(self, obs_norm_batch) -> np.ndarray:
        """Raw (unclipped) means float32[N, 2] for a batch of normalised observations (array or dict of arrays)."""
        t, _ = self.model.policy.obs_to_tensor(obs_norm_batch)
        return self.model.policy.get_distribution(t).distribution.mean.cpu().numpy().astype(np.float32)
