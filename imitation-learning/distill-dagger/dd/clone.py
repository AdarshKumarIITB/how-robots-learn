"""Behaviour cloning of the teacher's mean action onto the student policy (PLAN.md Decision 4) and its error logs.

Loss: mean squared error between the student's raw mean, policy.get_distribution(x).distribution.mean
(stable_baselines3/common/policies.py get_distribution; distributions.py DiagGaussianDistribution), and the teacher's raw
mean clipped to +-TARGET_CLIP, averaged over both action dimensions. Adam, batch 1024, gradient norm clipped at 0.5 (PPO's
default max_grad_norm). Stage 0: learning rate 3e-4, up to 30 epochs, early stop on the held-out error with patience 5,
best weights kept. Rounds: 1e-4, 10 epochs, warm start from the previous round. The critic and log_std are not trained
(approved decision 6: pure imitation; log_std holds the teacher's values).

Inputs are normalised with frozen statistics (mean, var, count) computed once from the stage-0 block with VecNormalize's
formula clip((x - mean) / sqrt(var + 1e-8), +-10) (vec_normalize.py _normalize_obs). The same numbers go into every
round folder's vecnormalize.pkl (dd.student.set_obs_stats); smoke test S8 checks that round trip. For v1_picture only
"vec" is normalised; the picture stays in {0, 1} (train.py:444) and is kept packed (dd.storage) until a batch is built.

What the trainer reads of a block: obs (or vec + bev), mu, drove. The privileged arrays (analysis, compact) can only be
read through Block.privileged(); Block.reads counts every read and smoke test S5 asserts zero privileged reads after fit().
Episode boundaries (for the held-out split of whole episodes) come from the student's own odometer fill, which is 0 only
on the reset frame (obs_valid.py:174-182), so the split needs no privileged column.
"""
from __future__ import annotations
import copy, pathlib, time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import dd  # noqa: F401
import obs_valid as ov
from dd import storage as st
from dd.student import is_dict_set

TARGET_CLIP = 1.5                    # +-(1 + 5 sigma) with sigma 0.10 (PLAN.md section 5)
LR_STAGE0, LR_ROUND = 3.0e-4, 1.0e-4
BATCH = 1024                         # the RL batch size (configs/v1_lidar_s2.yaml:20)
GRAD_CLIP = 0.5                      # PPO's default max_grad_norm
EPOCHS_STAGE0, PATIENCE_STAGE0, EPOCHS_ROUND = 30, 5, 10
HELDOUT_SHARE = 0.05                 # of the episodes of every block, whole episodes
EPS, CLIP_OBS = 1e-8, 10.0           # VecNormalize epsilon and clip_obs (train.py:444; vec_normalize.py)
_SPLIT_SALT = 0x5EED_5B11
ODO_FILL = ov.SLICES["v1_lidar"]["odometer"].start          # 27: odometer window fill, 0 only at reset
PREV_PEDAL, PREV_STEER = 6, 7        # car block indices (obs_valid.py CAR_NAMES); action order is [steer, pedal]
_SKIP = ("mlp_extractor.value_net", "value_net", "vf_features_extractor", "log_std")


class Block:
    """One loaded block (dd.storage). get() serves the trainer's arrays and refuses the privileged ones."""

    def __init__(self, path: pathlib.Path, heldout_share: float = HELDOUT_SHARE):
        self.path = pathlib.Path(path)
        self._arrays, self.meta = st.load_block(self.path)
        self.set_name = str(self.meta["set_name"]); self.dict_set = is_dict_set(self.set_name)
        self.round = int(self.meta["round"]); self.beta = float(self.meta["beta"])
        self.n = int(self._arrays["mu"].shape[0])
        self.reads: Dict[str, int] = {k: 0 for k in self._arrays}
        vec = self._arrays["vec" if self.dict_set else "obs"]
        starts = np.flatnonzero(vec[:, ODO_FILL] == 0.0)
        if starts.size == 0 or starts[0] != 0:
            raise ValueError(f"{self.path}: the first frame is not a reset frame (odometer fill {vec[0, ODO_FILL]})")
        if int(self.meta.get("episodes", starts.size)) != starts.size:
            raise ValueError(f"{self.path}: {starts.size} reset frames but meta says {self.meta.get('episodes')} episodes")
        self.n_episodes = int(starts.size)
        self.episode = np.repeat(np.arange(self.n_episodes), np.diff(np.append(starts, self.n)))
        rng = np.random.default_rng([_SPLIT_SALT, self.round])
        n_held = max(1, int(round(heldout_share * self.n_episodes))) if self.n_episodes > 1 else 0
        held = rng.choice(self.n_episodes, size=n_held, replace=False)
        self.heldout = np.isin(self.episode, held)
        self.heldout_episodes = sorted(int(e) for e in held)

    def get(self, name: str) -> np.ndarray:
        if name in st.PRIVILEGED:
            raise KeyError(f"{name!r} is privileged: not an input to the student (use privileged() in the report code)")
        self.reads[name] += 1
        return self._arrays[name]

    def privileged(self, name: str) -> np.ndarray:
        if name not in st.PRIVILEGED:
            raise KeyError(f"{name!r} is not a privileged array")
        self.reads[name] += 1
        return self._arrays[name]

    @property
    def privileged_reads(self) -> int:
        return sum(self.reads.get(k, 0) for k in st.PRIVILEGED)

    @property
    def view_name(self) -> str:
        return "vec" if self.dict_set else "obs"


# ---- input statistics ---------------------------------------------------------------------------------------------
def input_stats(block: Block) -> Dict[str, Any]:
    """mean, var (float64, per input number of the student's vector) and count, from one block's student view."""
    x = block.get(block.view_name).astype(np.float64)
    return {"mean": x.mean(axis=0), "var": x.var(axis=0), "count": float(x.shape[0]), "source": str(block.path),
            "set_name": block.set_name}


def save_stats(path: pathlib.Path, stats: Dict[str, Any]) -> pathlib.Path:
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=stats["mean"], var=stats["var"], count=np.float64(stats["count"]),
             source=np.array(str(stats.get("source", ""))), set_name=np.array(str(stats.get("set_name", ""))))
    return path


def load_stats(path: pathlib.Path) -> Dict[str, Any]:
    with np.load(pathlib.Path(path), allow_pickle=False) as z:
        return {"mean": z["mean"].astype(np.float64), "var": z["var"].astype(np.float64), "count": float(z["count"]),
                "source": str(z["source"]), "set_name": str(z["set_name"])}


def normalise(x: np.ndarray, stats: Dict[str, Any]) -> np.ndarray:
    """VecNormalize._normalize_obs with frozen stats: clip((x - mean) / sqrt(var + eps), +-10), then float32."""
    x = np.asarray(x, dtype=np.float32)
    return np.clip((x - stats["mean"]) / np.sqrt(stats["var"] + EPS), -CLIP_OBS, CLIP_OBS).astype(np.float32)


# ---- the aggregate as tensors -------------------------------------------------------------------------------------
class Dataset:
    """Several blocks, normalised, as CPU tensors (the picture stays packed; a batch unpacks it)."""

    def __init__(self, blocks: Sequence[Block], stats: Dict[str, Any]):
        if not blocks:
            raise ValueError("no blocks")
        self.dict_set = blocks[0].dict_set
        if any(b.dict_set != self.dict_set or b.set_name != blocks[0].set_name for b in blocks):
            raise ValueError("blocks of different sets")
        self.set_name = blocks[0].set_name
        raw = [b.get(b.view_name) for b in blocks]
        self.copier = np.concatenate([np.stack([r[:, PREV_STEER], r[:, PREV_PEDAL]], axis=1) for r in raw]).astype(np.float32)
        self.x = torch.from_numpy(np.concatenate([normalise(r, stats) for r in raw]))
        self.bev = torch.from_numpy(np.concatenate([b.get("bev") for b in blocks])) if self.dict_set else None
        mu = np.concatenate([b.get("mu") for b in blocks]).astype(np.float32)
        self.beyond_clip = (np.abs(mu) > 1.0).mean(axis=0).astype(float)        # share of raw targets beyond +-1, per dim
        self.y = torch.from_numpy(np.clip(mu, -TARGET_CLIP, TARGET_CLIP).astype(np.float32))
        self.drove = np.concatenate([b.get("drove") for b in blocks]).astype(np.int8)
        self.heldout = np.concatenate([b.heldout for b in blocks])
        self.block = np.concatenate([np.full(b.n, i, dtype=np.int32) for i, b in enumerate(blocks)])
        self.n = int(self.y.shape[0])
        if not (self.x.shape[0] == self.n == self.drove.shape[0] == self.heldout.shape[0]):
            raise ValueError("array lengths differ")

    def inputs(self, idx: np.ndarray, device) -> Any:
        i = torch.as_tensor(idx, dtype=torch.long)
        x = self.x[i].to(device)
        if not self.dict_set:
            return x
        bev = torch.from_numpy(st.unpack_bev(self.bev[i].numpy())).to(device)
        return {"vec": x, "bev": bev}

    def batch(self, idx: np.ndarray, device):
        return self.inputs(idx, device), self.y[torch.as_tensor(idx, dtype=torch.long)].to(device)


# ---- the student's mean ------------------------------------------------------------------------------------------
def policy_mean(policy, x) -> torch.Tensor:
    """Raw (unclipped) mean action of the SB3 policy for a batch tensor (or dict of tensors) on the policy's device."""
    return policy.get_distribution(x).distribution.mean


def actor_params(policy) -> List[torch.nn.Parameter]:
    """The parameters the imitation loss trains: the (shared) features extractor, mlp_extractor.policy_net, action_net."""
    return [p for n, p in policy.named_parameters() if not n.startswith(_SKIP)]


@torch.no_grad()
def predict_means(policy, data: Dataset, idx: np.ndarray, device="cpu", batch: int = 4096) -> np.ndarray:
    """float32[len(idx), 2] raw means of `policy` on the rows idx of `data`."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    dev = torch.device(device)
    was = next(policy.parameters()).device
    policy.to(dev); policy.set_training_mode(False)
    out = []
    for i in range(0, idx.size, batch):
        out.append(policy_mean(policy, data.inputs(idx[i:i + batch], dev)).float().cpu().numpy())
    policy.to(was)
    return np.concatenate(out).astype(np.float32)


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, np.float64); target = np.asarray(target, np.float64)
    return float(np.mean((pred - target) ** 2)) if pred.size else float("nan")


# ---- training ----------------------------------------------------------------------------------------------------
def fit(model, data: Dataset, lr: float, epochs: int, patience: Optional[int] = None, device="cpu", batch: int = BATCH,
        seed: int = 0, log=print, tag: str = "") -> Dict[str, Any]:
    """Train model.policy's actor on data's training rows. Returns the history and the first/last/best errors."""
    dev = torch.device(device)
    policy = model.policy
    policy.to(dev); policy.set_training_mode(True)
    policy.log_std.requires_grad_(False)
    params = actor_params(policy)
    opt = torch.optim.Adam(params, lr=float(lr))
    train_idx = np.flatnonzero(~data.heldout); held_idx = np.flatnonzero(data.heldout)
    if train_idx.size == 0:
        raise ValueError("no training rows")
    rng = np.random.default_rng([seed, 0x7A11])
    history: List[Dict[str, float]] = []
    best_err, best_state, best_epoch, bad = float("inf"), None, -1, 0
    t0 = time.time()
    for ep in range(int(epochs)):
        te = time.time()
        perm = rng.permutation(train_idx)
        total = torch.zeros((), device=dev); n_b = 0
        for i in range(0, perm.size, batch):
            x, y = data.batch(perm[i:i + batch], dev)
            loss = F.mse_loss(policy_mean(policy, x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            opt.step()
            total += loss.detach(); n_b += 1
        train_mse = float(total.item() / max(n_b, 1))
        held = mse(predict_means(policy, data, held_idx, dev), data.y[torch.as_tensor(held_idx)].numpy()) if held_idx.size else float("nan")
        policy.set_training_mode(True)
        history.append({"epoch": ep, "train_mse": train_mse, "heldout_mse": held, "seconds": round(time.time() - te, 1)})
        if log:
            log(f"{tag}epoch {ep:2d}: train mse {train_mse:.5f}  held-out mse {held:.5f}  ({history[-1]['seconds']} s)")
        if held_idx.size and held < best_err:
            best_err, best_epoch, bad = held, ep, 0
            if patience is not None:
                best_state = copy.deepcopy({k: v.detach().cpu().clone() for k, v in policy.state_dict().items()})
        elif held_idx.size:
            bad += 1
        if patience is not None and held_idx.size and bad >= int(patience):
            if log: log(f"{tag}early stop: no held-out improvement for {patience} epochs (best epoch {best_epoch})")
            break
    if patience is not None and best_state is not None:
        policy.load_state_dict(best_state)
    policy.to("cpu"); policy.set_training_mode(False)
    return {"history": history, "epochs": len(history), "best_epoch": best_epoch, "lr": float(lr), "batch": int(batch),
            "train_mse_first": history[0]["train_mse"], "train_mse_last": history[-1]["train_mse"],
            "heldout_mse_best": best_err if np.isfinite(best_err) else float("nan"), "device": str(dev),
            "n_train": int(train_idx.size), "n_heldout": int(held_idx.size), "seconds": round(time.time() - t0, 1)}


# ---- errors on the held-out rows ----------------------------------------------------------------------------------
def heldout_errors(policy, data: Dataset, device="cpu") -> Dict[str, Any]:
    """Held-out error of the policy and of the copier (predict the teacher's mean with the previous executed action),
    on all held-out rows, on the teacher-driven rows (drove 0 or 1) and on the student-driven rows (drove 2): the
    on-policy label gap. Also returns the held-out indices and predictions for the grip-bucket split (dd.report)."""
    held_idx = np.flatnonzero(data.heldout)
    pred = predict_means(policy, data, held_idx, device)
    y = data.y[torch.as_tensor(held_idx)].numpy(); cop = data.copier[held_idx]; stu = data.drove[held_idx] == st.DROVE["student"]
    out = {"heldout_n": int(held_idx.size), "heldout_teacher_n": int((~stu).sum()), "heldout_student_n": int(stu.sum()),
           "heldout_mse": mse(pred, y), "heldout_teacher_mse": mse(pred[~stu], y[~stu]), "heldout_student_mse": mse(pred[stu], y[stu]),
           "copier_heldout_mse": mse(cop, y), "copier_heldout_teacher_mse": mse(cop[~stu], y[~stu]),
           "copier_heldout_student_mse": mse(cop[stu], y[stu]),
           "heldout_mse_steer": mse(pred[:, 0], y[:, 0]), "heldout_mse_pedal": mse(pred[:, 1], y[:, 1])}
    return {**out, "_idx": held_idx, "_pred": pred, "_y": y}
