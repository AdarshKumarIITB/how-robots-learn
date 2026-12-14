"""Does a round folder load everywhere the RL tools load a run? (PLAN.md smoke test S6; run on every mini run.)

  1. PPO.load through evaluate._load_model, and the frozen stats through evaluate.load_obs_norm (evaluate.py:8-33, 42-66).
  2. tools/score_model.py score() on a few picking laps (score_model.py:38-48).
  3. src/replay.py replay() on one picking lap (replay.py:273-302); its JSON goes beside the folder, never into RL-Agent-V1.
  4. src/train.py as a subprocess with a fine-tune config whose init_model is the round folder, n_envs 2, one rollout of
     2 x 1024 steps and one PPO update at learning rate 0 (train.py:300-327 loads the weights strictly and the stats;
     Adam with lr 0 leaves every weight exactly as it was, so the model train.py saves must equal the clone: that is the
     "weights carried over" check). The run folder is a temporary directory, never RL-Agent-V1/runs.
     The round folder's own config.json (dd.student.rl_config) gives the fine-tune config its keys.
"""
from __future__ import annotations
import json, os, pathlib, subprocess, sys, tempfile, time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

import dd
from dd import storage as st
from dd.clone import Block, Dataset, load_stats, predict_means
from dd.student import Student
from evaluate import _load_model, load_obs_norm
from stable_baselines3.common.save_util import load_from_zip_file
import replay as replay_mod

TRAIN_PY = dd.RLV1_SRC / "train.py"
FT_STEPS, FT_ENVS = 2048, 2


def finetune_config(folder: pathlib.Path, run_dir: pathlib.Path, total: int = FT_STEPS, n_envs: int = FT_ENVS, lr: float = 0.0,
                    seed: int = 0) -> Dict[str, Any]:
    """A train.py config that fine-tunes the round folder: its own RL keys, init_model = the folder, tiny budget."""
    cfg = json.loads((pathlib.Path(folder) / "config.json").read_text())
    keep = ("algo", "net_arch", "features_extractor", "features_extractor_kwargs", "set_name", "reward", "restart_p_line",
            "offtrack_terminal", "log_std_init", "std_floor_start", "std_floor_end", "use_sde", "norm_reward", "norm_obs", "k", "H")
    out = {k: cfg[k] for k in keep if k in cfg}
    out.update({"n_envs": int(n_envs), "n_steps": int(total // n_envs), "batch_size": int(total // n_envs), "n_epochs": 1,
                "learning_rate": float(lr), "target_kl": 0.03, "ent_coef": 0.0, "seed": int(seed), "total_timesteps": int(total),
                "checkpoint_every_steps": 10 ** 9, "guard_stop_on": [], "device": "cpu", "torch_threads": 1,
                "init_model": str(pathlib.Path(folder).resolve()), "run_dir": str(pathlib.Path(run_dir).resolve())})
    return out


def check_loads(folder: pathlib.Path, score_seeds: Sequence[int] = (30000, 30001), replay_seed: int = 30000, score_workers: int = 2,
                stored: Optional[Dict[str, Any]] = None, work_dir: Optional[pathlib.Path] = None, train: bool = True, log=print,
                nice: int = 10) -> Dict[str, Any]:
    """Run the four loads on `folder`. `stored` = {"block": path, "stats": path} gives 100 stored states on which the
    train.py-built model's means must equal the clone's (otherwise the weights of the two zips are compared directly).
    Returns a dict with one entry per check: {"ok": bool, ...numbers}."""
    folder = pathlib.Path(folder).resolve()
    work = pathlib.Path(work_dir) if work_dir else pathlib.Path(tempfile.mkdtemp(prefix="dd_check_"))
    work.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {"folder": str(folder), "work_dir": str(work)}

    # 1. PPO.load + stats
    t0 = time.time()
    model = _load_model(folder); vn = load_obs_norm(folder)
    n_params = sum(p.numel() for p in model.policy.parameters())
    out["ppo_load"] = {"ok": vn is not None and vn.training is False and n_params > 0, "params": int(n_params),
                       "policy": type(model.policy).__name__, "seconds": round(time.time() - t0, 1)}
    if log: log(f"check 1 PPO.load: {out['ppo_load']}")

    # 2. score_model on a few laps
    from dd.report import score_folder, score_columns
    t0 = time.time()
    res = score_folder(folder, list(score_seeds), workers=score_workers, out=work / "score_check.json")
    out["score_model"] = {"ok": res["n"] == len(score_seeds), **{k: res[k] for k in ("n", "n_finished", "ends")},
                          "seconds": round(time.time() - t0, 1)}
    if log: log(f"check 2 score_model: {out['score_model']}")

    # 3. replay on one lap
    t0 = time.time()
    rep = replay_mod.replay(str(folder), [int(replay_seed)], fail_only=False, out_path=str(work / "replay_check.json"),
                            seeds_tag=f"seed{replay_seed}", progress=None)
    out["replay"] = {"ok": len(rep["records"]) == 1 and pathlib.Path(rep["json"]).is_file(), "outcome": rep["records"][0]["outcome"],
                     "progress_m": rep["records"][0]["progress_m"], "seconds": round(time.time() - t0, 1)}
    if log: log(f"check 3 replay: {out['replay']}")

    # 4. train.py fine-tune from the folder, lr 0, then compare
    if train:
        t0 = time.time()
        run_dir = work / "ft_run"
        cfg = finetune_config(folder, run_dir)
        cfg_path = work / "ft_config.json"; cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        cmd = ["nice", "-n", str(int(nice)), sys.executable, str(TRAIN_PY), "--config", str(cfg_path), "--run-dir", str(run_dir)]
        proc = subprocess.run(cmd, cwd=str(dd.RLV1), capture_output=True, text=True, timeout=1800)
        (work / "train_stdout.txt").write_text(proc.stdout); (work / "train_stderr.txt").write_text(proc.stderr)
        ok = proc.returncode == 0 and (run_dir / "model.zip").is_file() and (run_dir / "done.json").is_file()
        res4: Dict[str, Any] = {"ok": ok, "returncode": proc.returncode, "seconds": round(time.time() - t0, 1), "run_dir": str(run_dir)}
        if ok:
            _, p_clone, _ = load_from_zip_file(str(folder / "model.zip"), device="cpu", load_data=False)
            _, p_ft, _ = load_from_zip_file(str(run_dir / "model.zip"), device="cpu", load_data=False)
            a, b = p_clone["policy"], p_ft["policy"]
            diff = {k: float((a[k].float() - b[k].float()).abs().max()) for k in a if k in b}
            res4["weights_max_abs_diff"] = max(diff.values()) if diff else float("nan")
            res4["weights_equal"] = bool(set(a) == set(b) and all(v == 0.0 for v in diff.values()))
            res4["init_model_json"] = json.loads((run_dir / "init_model.json").read_text()) if (run_dir / "init_model.json").is_file() else None
            if stored is not None:
                block = Block(pathlib.Path(stored["block"])); stats = load_stats(pathlib.Path(stored["stats"]))
                data = Dataset([block], stats)
                idx = np.arange(min(100, data.n))
                clone = Student(folder)
                ft = _load_model(run_dir)
                m_clone = predict_means(clone.model.policy, data, idx)
                m_ft = predict_means(ft.policy, data, idx)
                res4["means_max_abs_diff"] = float(np.abs(m_clone - m_ft).max())
                res4["means_equal"] = bool(np.array_equal(m_clone, m_ft))
                res4["n_states"] = int(idx.size)
            res4["ok"] = bool(res4["weights_equal"] and res4.get("means_equal", True))
        else:
            res4["stderr_tail"] = proc.stderr[-2000:]
        out["train_py"] = res4
        if log: log(f"check 4 train.py: { {k: v for k, v in res4.items() if k != 'init_model_json'} }")
    out["ok"] = all(out[k]["ok"] for k in ("ppo_load", "score_model", "replay") + (("train_py",) if train else ()))
    (work / "loads_check.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out
