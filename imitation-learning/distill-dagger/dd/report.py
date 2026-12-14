"""The logs of PLAN.md section 7, one row per round: fit errors, the on-policy label gap and the copier baseline, drift,
grip buckets, and the score of the round folder on the picking laps. This is the only code that reads the privileged
arrays of a block (Block.privileged: analysis, compact); the trainer (dd.clone) never does.

Scoring goes through RL-Agent-V1/tools/score_model.py score() (score_model.py:38-48): mean action, start line at rest,
the round folder's frozen normalisation, the run's reward from config.json, several worker processes. Its records carry
evaluate.py's extra columns (progress_m, end_reason; select_ckpt._eval_chunk uses extra=True), which give the mean
progress of an untrained network that finishes nothing.
"""
from __future__ import annotations
import csv, json, pathlib, time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import dd
from dd import storage as st
from dd.clone import Block, Dataset, mse, predict_means
from dd.student import Student
from dd.teacher import Teacher
from obs_compact import COMPACT_DIM
import score_model  # RL-Agent-V1/tools/score_model.py (dd puts tools/ on sys.path)

TRACK_LEN = 844.1638980012087          # replay.py:26 (ReferenceTrack().total_length)
S_BINS = 20
TARMAC_EDGES = (0.90, 0.95, 1.00, 1.05)                   # surface.py:60 draws tarmac grip in [0.90, 1.05]
WET_EDGES = (0.22, 0.22 + 0.13 / 3, 0.22 + 2 * 0.13 / 3, 0.35)   # surface.py:65 draws wet grip in [0.22, 0.35]
PICKING_LABEL, DEV_LABEL = "picking100", "dev100"

# rounds.csv: the columns of RL-Agent-V1/runs_table.csv (tools/track.py:21-22) first, then the round, beta, samples and the
# errors of PLAN.md section 7.
FIELDS = ["time", "run", "reward", "start", "seed", "checkpoint", "steps", "test", "finished", "laps", "mean_adjusted",
          "worst_finisher", "mean_raw", "mean_cones", "off_track", "barrier", "stall",
          "set_name", "mode", "round", "beta", "mean_progress_m", "n_goal",
          "samples_total", "samples_round", "episodes_round", "share_teacher", "share_teacher_noise", "share_student",
          "ends_lap", "ends_off_track", "ends_barrier", "ends_stall", "ends_step_limit",
          "epochs", "best_epoch", "train_mse_first", "train_mse_last",
          "heldout_mse", "heldout_teacher_mse", "heldout_student_mse", "copier_heldout_teacher_mse", "copier_heldout_student_mse",
          "gap_driver", "copier_driver", "gap_n", "gap_source", "drift", "drift_n",
          "gap_probe", "copier_probe", "probe_n", "drift_probe",
          "beyond_clip_steer", "beyond_clip_pedal",
          "heldout_mse_tarmac_lo", "heldout_mse_tarmac_mid", "heldout_mse_tarmac_hi",
          "heldout_mse_wet_lo", "heldout_mse_wet_mid", "heldout_mse_wet_hi",
          "collect_s", "train_s", "score_s"]


# ---- grip buckets (held-out rows, analysis columns) ---------------------------------------------------------------
def grip_buckets(blocks: Sequence[Block], data: Dataset, held: Dict[str, Any]) -> Dict[str, Any]:
    """Held-out MSE split by the lap's tarmac grip (3 bins) and wet grip (3 bins), read from the analysis columns."""
    idx, pred, y = held["_idx"], held["_pred"], held["_y"]
    tarmac = np.concatenate([b.privileged("analysis")[:, st.A["tarmac_mu"]] for b in blocks])[idx]
    wet = np.concatenate([b.privileged("analysis")[:, st.A["wet_mu"]] for b in blocks])[idx]
    out: Dict[str, Any] = {}
    for name, values, edges in (("tarmac", tarmac, TARMAC_EDGES), ("wet", wet, WET_EDGES)):
        for label, lo, hi in zip(("lo", "mid", "hi"), edges[:-1], edges[1:]):
            m = (values >= lo - 1e-9) & ((values < hi) if label != "hi" else (values <= hi + 1e-9))
            out[f"heldout_mse_{name}_{label}"] = mse(pred[m], y[m])
            out[f"heldout_n_{name}_{label}"] = int(m.sum())
    return out


# ---- the on-policy label gap of the policy that drove ------------------------------------------------------------
def driver_gap(block: Block, stats: Dict[str, Any], driver: Optional[Student], device="cpu") -> Dict[str, Any]:
    """On the student-driven rows of `block`: MSE of the driver's raw mean against the (clipped) label, and the copier's
    MSE on the same rows. The driver is the round folder that drove the block (None in stage 0 and the control's
    teacher blocks: no student rows, the gap is undefined)."""
    stu = np.flatnonzero(block.get("drove") == st.DROVE["student"])
    if stu.size == 0 or driver is None:
        return {"gap_driver": float("nan"), "copier_driver": float("nan"), "gap_n": 0, "gap_source": ""}
    data = Dataset([block], stats)
    own = driver.obs_norm.obs_rms["vec"] if isinstance(driver.obs_norm.obs_rms, dict) else driver.obs_norm.obs_rms
    if not (np.allclose(own.mean, stats["mean"]) and np.allclose(own.var, stats["var"])):
        raise ValueError(f"{driver.folder}: its normalisation stats differ from the run's frozen stats")
    pred = predict_means(driver.model.policy, data, stu, device)
    y = data.y[stu].numpy()
    return {"gap_driver": mse(pred, y), "copier_driver": mse(data.copier[stu], y), "gap_n": int(stu.size),
            "gap_source": block.path.name, "gap_driver_steer": mse(pred[:, 0], y[:, 0]), "gap_driver_pedal": mse(pred[:, 1], y[:, 1])}


# ---- drift: how far the student's states are from what the teacher saw --------------------------------------------
def drift(block: Block, teacher: Teacher, student_only: bool = True) -> Dict[str, Any]:
    """Mean |z| over the 45 teacher inputs under the teacher's own frozen stats (teacher.normalize), one number and a
    curve against lap position s, on the student-driven rows of the block (all rows when student_only is False)."""
    compact = block.privileged("compact"); analysis = block.privileged("analysis")
    rows = np.flatnonzero(block.get("drove") == st.DROVE["student"]) if student_only else np.arange(block.n)
    if rows.size == 0:
        return {"drift": float("nan"), "drift_n": 0, "by_s": []}
    if compact.shape[1] != COMPACT_DIM:
        raise ValueError(f"compact has {compact.shape[1]} columns, expected {COMPACT_DIM}")
    z = np.abs(teacher.normalize(compact[rows]))               # (n, 45), clipped at +-10 like the teacher's input
    per_row = z.mean(axis=1)
    s = np.mod(analysis[rows, st.A["s"]], TRACK_LEN)
    edges = np.linspace(0.0, TRACK_LEN, S_BINS + 1)
    which = np.clip(np.digitize(s, edges) - 1, 0, S_BINS - 1)
    by_s = [{"s_lo": round(float(edges[i]), 1), "s_hi": round(float(edges[i + 1]), 1), "n": int((which == i).sum()),
             "drift": float(per_row[which == i].mean()) if (which == i).any() else None} for i in range(S_BINS)]
    return {"drift": float(per_row.mean()), "drift_n": int(rows.size), "drift_per_input": z.mean(axis=0).round(4).tolist(),
            "by_s": by_s}


# ---- scoring a round folder ---------------------------------------------------------------------------------------
def seeds_label(seeds: Sequence[int]) -> str:
    seeds = [int(s) for s in seeds]
    if seeds == list(score_model.SEL_SEEDS): return PICKING_LABEL
    if seeds == list(score_model.DEV_SEEDS): return DEV_LABEL
    return f"seeds{seeds[0]}-{seeds[-1]}"


def _score_worker_init() -> None:
    """select_ckpt._one_thread (select_ckpt.py:69-72) without the hard os.nice(5): a driver already at the nice
    ceiling (20 on macOS) cannot go further and the pool would break with PermissionError."""
    import os
    import torch
    torch.set_num_threads(1)
    try:
        os.nice(5)
    except (PermissionError, OSError):
        pass


def score(model: pathlib.Path, seeds: Sequence[int], workers: int = 3) -> Dict[str, Any]:
    """tools/score_model.py score() (score_model.py:38-48), line for line, with the tolerant worker initialiser above:
    the same select_ckpt._eval_chunk (evaluate.evaluate with extra=True), the same summarize, the same result keys."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from evaluate import _run_config
    from select_ckpt import _eval_chunk, check_seeds, summarize
    seeds = check_seeds([int(s) for s in seeds], allow_dev=True)          # raises ValueError for seeds 20000-20199
    cfg = _run_config(model)
    set_name, k = cfg.get("set_name", "realistic"), int(cfg.get("k", 1))
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    with ProcessPoolExecutor(len(chunks), mp_context=mp.get_context("spawn"), initializer=_score_worker_init) as ex:
        by_seed = {r["seed"]: r for part in ex.map(_eval_chunk, [(str(model), c, set_name, k) for c in chunks]) for r in part}
    records = [by_seed[s] for s in seeds]
    done = [r["adjusted"] for r in records if r["finished"]]
    return {"model": str(model), "seeds": f"{seeds[0]}-{seeds[-1]}", **summarize(records),
            "worst_finisher": max(done) if done else None, "episodes": records}


def score_folder(folder: pathlib.Path, seeds: Sequence[int], workers: int = 3, out: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """score() on the folder; the JSON goes to <folder>/<label>_scores.json (cached: an existing file is returned
    without driving)."""
    folder = pathlib.Path(folder).resolve(); seeds = [int(s) for s in seeds]
    label = seeds_label(seeds)
    out = pathlib.Path(out) if out else folder / f"{label}_scores.json"
    if out.is_file():
        res = json.loads(out.read_text())
        if res.get("seeds") == f"{seeds[0]}-{seeds[-1]}" and res.get("n") == len(seeds):
            return res
    t0 = time.time()
    res = score(folder, seeds, workers=int(workers))
    res["label"] = label; res["seconds"] = round(time.time() - t0, 1); res["scored_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def score_columns(res: Dict[str, Any]) -> Dict[str, Any]:
    """The track.py columns (tools/track.py:25-36) plus the mean progress of every lap."""
    eps = res["episodes"]; fin = [e for e in eps if e["finished"]]; ends = res.get("ends", {})
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else ""
    return {"finished": res["n_finished"], "laps": res["n"], "mean_adjusted": mean([e["adjusted"] for e in fin]),
            "worst_finisher": round(max(e["adjusted"] for e in fin), 3) if fin else "", "mean_raw": mean([e["raw"] for e in fin]),
            "mean_cones": mean([e["cones"] for e in fin]), "off_track": ends.get("off_track", 0), "barrier": ends.get("barrier", 0),
            "stall": ends.get("stall", 0), "mean_progress_m": mean([float(e.get("progress_m", 0.0)) for e in eps]),
            "n_goal": res.get("n_goal", ""), "test": res.get("label", seeds_label([int(x) for x in res["seeds"].split("-")]))}


# ---- the table ----------------------------------------------------------------------------------------------------
def table_rows(table: pathlib.Path) -> List[Dict[str, str]]:
    table = pathlib.Path(table)
    if not table.is_file(): return []
    with table.open(newline="") as fh:
        return list(csv.DictReader(fh))


def has_row(table: pathlib.Path, run: str, checkpoint: str, test: str) -> bool:
    return any(r.get("run") == run and r.get("checkpoint") == checkpoint and r.get("test") == test for r in table_rows(table))


def append_row(table: pathlib.Path, row: Dict[str, Any]) -> Dict[str, Any]:
    """One row into the table (header written once). Unknown keys are dropped, missing ones left blank; floats rounded."""
    table = pathlib.Path(table); table.parent.mkdir(parents=True, exist_ok=True)
    clean = {}
    for k in FIELDS:
        v = row.get(k, "")
        if isinstance(v, float):
            v = "" if not np.isfinite(v) else round(v, 6)
        clean[k] = v
    new = not table.is_file()
    with table.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(clean)
    return clean


def block_columns(meta: Dict[str, Any]) -> Dict[str, Any]:
    ends = meta.get("ends", {}); share = meta.get("drove_share", {})
    return {"samples_round": int(meta["steps"]), "episodes_round": int(meta["episodes"]),
            "share_teacher": share.get("teacher", ""), "share_teacher_noise": share.get("teacher_noise", ""),
            "share_student": share.get("student", ""), "ends_lap": ends.get("lap", 0), "ends_off_track": ends.get("off_track", 0),
            "ends_barrier": ends.get("barrier", 0), "ends_stall": ends.get("stall", 0), "ends_step_limit": ends.get("step_limit", 0),
            "collect_s": meta.get("wall_s", "")}
