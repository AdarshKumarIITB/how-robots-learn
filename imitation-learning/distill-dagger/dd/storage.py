"""Storage of one block (stage 0 or one DAgger round) of labelled driving: one uncompressed .npz per block.

Arrays (N steps):
  obs        float32 (N, D)        the student's view, for the vector sets (v1_lidar: D = 174)
  vec, bev   float32 (N, 30), uint8 (N, 1152)   for v1_picture: the car block, and the 4x48x48 picture packed to bits
             (exact: the pooled picture holds only 0 and 1, obs_valid.py:124-130; PLAN.md F7)
  mu         float32 (N, 2)        the teacher's raw mean action (the label)
  value      float32 (N,)          the teacher's value estimate (reward C units, reward_c.py:4-20)
  executed   float32 (N, 2)        the clipped action sent to the game
  drove      int8    (N,)          0 teacher, 1 teacher with noise, 2 student
  analysis   float32 (N, 12)       privileged columns for plots and tables only (ANALYSIS_NAMES); never an input
  compact    float32 (N, 45)       the teacher's 45 inputs at that step (obs_compact.py), privileged; only the drift log
                                   of PLAN.md section 7 reads it (mean |z| under the teacher's stats). Added in stage B.
  meta       one JSON string       who, what, when: set name, round, beta, noise, seeds, the teacher's hashes, counts
The trainer reads obs / vec+bev, mu and drove only (dd/clone.py Block: reads of the PRIVILEGED arrays are counted and
smoke test S5 asserts the count is 0 after training). Episode boundaries come from the student's own odometer fill
(obs_valid.py:174-182: 0 only on the reset frame), not from the analysis columns.
"""
from __future__ import annotations
import json, pathlib
from typing import Dict, List, Tuple

import numpy as np

ANALYSIS_NAMES = ("seed", "episode", "step", "restart_at_line", "s", "e_y", "speed", "grip", "in_wet", "end_reason",
                  "tarmac_mu", "wet_mu")
A = {n: i for i, n in enumerate(ANALYSIS_NAMES)}
END_REASON = {"": 0, "lap": 1, "off_track": 2, "barrier": 3, "stall": 4, "step_limit": 5, "focus_time_limit": 6}
END_WORD = {v: (k or "none") for k, v in END_REASON.items()}
DROVE = {"teacher": 0, "teacher_noise": 1, "student": 2}
PRIVILEGED = ("analysis", "compact")          # never an input to the student; the trainer never reads them
BEV_SHAPE = (4, 48, 48)
BEV_PACKED = int(np.prod(BEV_SHAPE)) // 8   # 1152 bytes


def pack_bev(bev: np.ndarray) -> np.ndarray:
    """(N, 4, 48, 48) in {0, 1} -> uint8 (N, 1152). Raises if any value is not 0 or 1."""
    b = np.asarray(bev)
    if b.shape[1:] != BEV_SHAPE:
        raise ValueError(f"bev must be (N, 4, 48, 48), got {b.shape}")
    if not np.all((b == 0) | (b == 1)):
        raise ValueError("the pooled picture must hold only 0 and 1")
    return np.packbits(b.reshape(b.shape[0], -1).astype(np.uint8), axis=1)


def unpack_bev(packed: np.ndarray) -> np.ndarray:
    """uint8 (N, 1152) -> float32 (N, 4, 48, 48) in {0, 1}."""
    p = np.asarray(packed, dtype=np.uint8)
    if p.ndim != 2 or p.shape[1] != BEV_PACKED:
        raise ValueError(f"packed bev must be (N, {BEV_PACKED}), got {p.shape}")
    return np.unpackbits(p, axis=1).reshape(p.shape[0], *BEV_SHAPE).astype(np.float32)


def save_block(path: pathlib.Path, arrays: Dict[str, np.ndarray], meta: dict) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = {k: int(v.shape[0]) for k, v in arrays.items()}
    if len(set(n.values())) != 1:
        raise ValueError(f"arrays differ in length: {n}")
    tmp = path.with_name(path.name + ".tmp.npz")          # written whole, then renamed: a stopped run never leaves a half block
    with tmp.open("wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)
    return path


def load_block(path: pathlib.Path) -> Tuple[Dict[str, np.ndarray], dict]:
    with np.load(pathlib.Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    return arrays, meta


def episode_slices(analysis: np.ndarray) -> List[Tuple[int, int]]:
    """[(start, stop)] of the episodes in a block, from the (seed, episode) columns."""
    if analysis.shape[0] == 0:
        return []
    key = analysis[:, A["seed"]].astype(np.int64) * 100_000 + analysis[:, A["episode"]].astype(np.int64)
    cuts = np.flatnonzero(np.diff(key) != 0) + 1
    starts = np.concatenate([[0], cuts]); stops = np.concatenate([cuts, [analysis.shape[0]]])
    return [(int(a), int(b)) for a, b in zip(starts, stops)]
