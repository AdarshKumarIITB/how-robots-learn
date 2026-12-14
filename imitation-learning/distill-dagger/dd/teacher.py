"""The privileged teacher: load it through the shipped files and label any state of the student chain.

Files: RL-PPO-Privileged-inputs/best/{model.zip, vecnormalize.pkl, config.json} (best/README.md). The policy is PPO with a
45-number input (obs_compact.py), separate Tanh MLPs 2x256 for actor and critic, a state-independent log_std
(stable_baselines3/common/policies.py:596-599; distributions.py:150-153).

Labelling a state (PLAN.md section 4):
  1. the 45 numbers: obs_compact.compact_frame(dict, env.unwrapped, cone_table) (obs_compact.py:136-190), the cone table
     rebuilt after every reset (obs_compact.py:203-210);
  2. the teacher's own frozen normalisation: VecNormalize.normalize_obs = clip((x - mean) / sqrt(var + 1e-8), +-10)
     (vec_normalize.py:214-221, 232-247), training=False as evaluate.py:65;
  3. raw mean = policy.get_distribution(x).distribution.mean (policies.py:743-752; distributions.py:165-167, 187-188);
     value = policy.predict_values(x). predict(deterministic=True) is the same mean clipped to [-1, 1] (policies.py:372-379).
"""
from __future__ import annotations
import hashlib, json, pathlib, pickle
from typing import Any, Mapping, Optional, Tuple

import numpy as np
import torch
from stable_baselines3 import PPO

import dd
from obs_compact import COMPACT_DIM, ConeTable, compact_frame, cone_table

ACTION_LOW, ACTION_HIGH = -1.0, 1.0   # game/env/racecar_env.py:106-111


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stale(cones: Optional[ConeTable], base_env) -> bool:
    """obs_compact._stale (obs_compact.py:117-120): the table is missing or the obstacle list was replaced or resized."""
    current = base_env.obstacle_manager.obstacles
    return cones is None or cones.source is not current or cones.n_source != len(current)


class Teacher:
    def __init__(self, folder: pathlib.Path = dd.TEACHER_DIR, device: str = "cpu"):
        self.folder = pathlib.Path(folder)
        self.model = PPO.load(str(self.folder / "model.zip"), device=device)
        self.vn = pickle.loads((self.folder / "vecnormalize.pkl").read_bytes())
        self.vn.training = False      # never update the stats (evaluate.py:65)
        self.vn.norm_reward = False
        self.cfg = json.loads((self.folder / "config.json").read_text())
        if self.cfg.get("set_name") != "compact":
            raise ValueError(f"the teacher must use the compact set, got {self.cfg.get('set_name')!r}")
        if int(self.cfg.get("k", 1)) != 2:
            raise ValueError(f"the teacher's action repeat is {self.cfg.get('k')!r}, the chain uses 2")
        self.log_std = self.model.policy.log_std.detach().cpu().numpy().astype(np.float32).copy()
        self.std = np.exp(self.log_std)
        self.sha256 = {n: _sha256(self.folder / n) for n in ("model.zip", "vecnormalize.pkl", "config.json")}
        self._cones: Optional[ConeTable] = None

    # ---- the 45 numbers ----------------------------------------------------------------------------------------
    def compact(self, obs_dict: Mapping[str, Any], base_env, reset: bool = False) -> np.ndarray:
        """float32[45] for the dict the tee holds, at the same step as base_env (obs_compact.py:16-19)."""
        if reset or _stale(self._cones, base_env):
            self._cones = cone_table(base_env)
        return compact_frame(obs_dict, base_env, self._cones)

    # ---- normalisation and the policy -------------------------------------------------------------------------
    def normalize(self, compact: np.ndarray) -> np.ndarray:
        """The teacher's frozen stats applied to one state (45,) or a batch (N, 45)."""
        x = np.asarray(compact, dtype=np.float32)
        if x.shape[-1] != COMPACT_DIM:
            raise ValueError(f"expected {COMPACT_DIM} numbers, got shape {x.shape}")
        return self.vn.normalize_obs(x)

    @torch.no_grad()
    def label(self, x_norm: np.ndarray) -> Tuple[np.ndarray, float]:
        """(raw mean action float32[2], value float) for one normalised state."""
        t = torch.as_tensor(np.asarray(x_norm, dtype=np.float32)[None], device=self.model.device)
        mu = self.model.policy.get_distribution(t).distribution.mean[0].cpu().numpy().astype(np.float32)
        v = float(self.model.policy.predict_values(t)[0, 0].item())
        return mu, v

    @torch.no_grad()
    def label_batch(self, x_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(raw means float32[N, 2], values float32[N]) for a batch of normalised states."""
        t = torch.as_tensor(np.asarray(x_norm, dtype=np.float32), device=self.model.device)
        mu = self.model.policy.get_distribution(t).distribution.mean.cpu().numpy().astype(np.float32)
        v = self.model.policy.predict_values(t)[:, 0].cpu().numpy().astype(np.float32)
        return mu, v

    def label_state(self, obs_dict, base_env, reset: bool = False) -> Tuple[np.ndarray, float, np.ndarray]:
        """(raw mean, value, the 45 numbers) for the state the tee holds."""
        c = self.compact(obs_dict, base_env, reset=reset)
        mu, v = self.label(self.normalize(c))
        return mu, v, c

    def act(self, compact: np.ndarray) -> np.ndarray:
        """The action the scoring tools would send: predict(deterministic=True) on the normalised state (evaluate.py:103),
        clipped to [-1, 1] inside predict (policies.py:372-379)."""
        a, _ = self.model.predict(self.normalize(compact), deterministic=True)
        return np.asarray(a, dtype=np.float32).reshape(2)

    @staticmethod
    def executed(mu: np.ndarray, noise_std: float = 0.0, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """The clipped action to send for a raw mean: clip(mu + N(0, noise_std)) as PPO samples then clips
        (on_policy_algorithm.py collect_rollouts). noise_std 0 gives the deterministic mean clipped."""
        a = np.asarray(mu, dtype=np.float64).reshape(2)
        if noise_std > 0.0:
            if rng is None:
                raise ValueError("noise needs a random generator")
            a = a + rng.normal(0.0, float(noise_std), size=2)
        return np.clip(a, ACTION_LOW, ACTION_HIGH).astype(np.float32)

    def metadata(self) -> dict:
        return {"folder": str(self.folder), "sha256": dict(self.sha256), "log_std": self.log_std.tolist(),
                "std": self.std.tolist(), "clip_obs": float(self.vn.clip_obs), "epsilon": float(self.vn.epsilon),
                "obs_count": float(self.vn.obs_rms.count), "config": self.cfg}
