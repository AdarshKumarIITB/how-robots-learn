"""The human frames as the arrays dd.clone.fit() reads, with optional masking of the lap-share input.

fit() and predict_means() read data.heldout, data.y, data.batch(idx, device) and data.inputs(idx, device)
(imitation-learning/distill-dagger/dd/clone.py:143-152, 167-179, 197-217). This class gives it those and nothing else.
"""
from __future__ import annotations
from typing import Dict, List

import numpy as np
import torch

import bc
from bc import cuts
from dd import clone
import obs_valid as ov

LAP_SHARE = ov.SLICES["v1_lidar"]["odometer"].stop - 1   # 29 (obs_valid.py:67: odometer fill, metres, lap share)
PREV_STEER, PREV_PEDAL = 7, 6
MASK_SHARE = 0.5     # a first guess, not derived and not tuned: half of the training frames
SAVED_COUNT = 1e8    # PLAN.md section 4.3


class HumanFrames:
    def __init__(self, x: np.ndarray, y: np.ndarray, heldout: np.ndarray, stats: Dict, mask_lap_share: bool = False, seed: int = 0):
        self.raw = np.asarray(x, np.float32)
        self.x = torch.from_numpy(clone.normalise(self.raw, stats))
        self.y = torch.from_numpy(np.asarray(y, np.float32))
        self.heldout = np.asarray(heldout, bool)
        self.n = int(self.y.shape[0])
        self.stats, self.dict_set = stats, False
        self.mask = bool(mask_lap_share)
        self.rng = np.random.default_rng([seed, 0xA5C])
        self.copier = np.stack([self.raw[:, PREV_STEER], self.raw[:, PREV_PEDAL]], axis=1)

    def inputs(self, idx, device):
        """Never masked: the held-out error and every scored number read true inputs."""
        return self.x[torch.as_tensor(idx, dtype=torch.long)].to(device)

    def batch(self, idx, device):
        """Only fit()'s training loop calls this. With masking, half of the frames read a lap share drawn uniformly between 0
        and the true value. Those are the readings a start away from the line produces: there the input counts metres since
        the start, which is at most the true position (obs_valid.py:178-183, CRITIQUE.md section 4)."""
        idx = np.asarray(idx, dtype=np.int64)
        x = self.x[torch.as_tensor(idx, dtype=torch.long)]
        if self.mask:
            x = x.clone()
            hit = self.rng.random(idx.size) < MASK_SHARE
            fake = self.rng.random(idx.size) * self.raw[idx, LAP_SHARE]
            mean, var = self.stats["mean"][LAP_SHARE], self.stats["var"][LAP_SHARE]
            norm = np.clip((fake - mean) / np.sqrt(var + clone.EPS), -clone.CLIP_OBS, clone.CLIP_OBS).astype(np.float32)
            x[np.flatnonzero(hit), LAP_SHARE] = torch.from_numpy(norm[hit])
        return x.to(device), self.y[torch.as_tensor(idx, dtype=torch.long)].to(device)


def stats_from(x: np.ndarray) -> Dict:
    x = x.astype(np.float64)
    return {"mean": x.mean(axis=0), "var": x.var(axis=0), "count": float(x.shape[0])}


def make(f, recs: List[dict], crash: str, held: List[int], mask_lap_share: bool = False, seed: int = 0):
    k = cuts.keep(f, recs, crash)
    is_held = np.isin(f["rec"], held)
    stats = stats_from(f["x"][k & ~is_held])
    return HumanFrames(f["x"][k], f["y"][k], is_held[k], stats, mask_lap_share, seed), stats


def common_heldout(f, recs: List[dict], held: List[int], stats: Dict) -> HumanFrames:
    """The new cut's held-out frames, read with this car's own input statistics. Same frames for every car."""
    k = cuts.keep(f, recs, "new") & np.isin(f["rec"], held)
    return HumanFrames(f["x"][k], f["y"][k], np.ones(int(k.sum()), bool), stats)


def errors(policy, common: HumanFrames) -> Dict:
    idx = np.arange(common.n)
    pred = clone.predict_means(policy, common, idx)
    y = common.y.numpy()
    r2 = lambda a, b: float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())
    return {"common_heldout_frames": int(common.n), "common_mse": clone.mse(pred, y), "common_mse_steer": clone.mse(pred[:, 0], y[:, 0]),
            "common_mse_pedal": clone.mse(pred[:, 1], y[:, 1]), "copier_mse": clone.mse(common.copier, y),
            "copier_mse_steer": clone.mse(common.copier[:, 0], y[:, 0]), "copier_mse_pedal": clone.mse(common.copier[:, 1], y[:, 1]),
            "r2_steer": r2(y[:, 0], pred[:, 0]), "r2_pedal": r2(y[:, 1], pred[:, 1])}
