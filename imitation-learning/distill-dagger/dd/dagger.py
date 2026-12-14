"""The DAgger loop and the plain-cloning control (PLAN.md sections 6, 7 and 11): resumable, one table row per round.

    python3 -m dd.dagger --set v1_lidar   --mode dagger  --run lidar_dagger
    python3 -m dd.dagger --set v1_lidar   --mode control --run lidar_control
    python3 -m dd.dagger --set v1_picture --mode dagger  --run picture_dagger
    python3 -m dd.dagger --set v1_picture --mode control --run picture_control
    python3 -m dd.dagger --mini --set v1_lidar --mode dagger --run mini_lidar_dagger      (the small verification preset)

Defaults are the approved sizes: stage 0 of 300k steps (teacher driving, noise 0.10 in every second episode), then 8
rounds of 150k steps with per-step mixing beta 0.5, 0.25, then 0 (dagger) or 1 (control: more teacher blocks, same noise
rule). Every round trains on all data so far, warm-started from the previous round (dd.clone), is saved as a
PPO-loadable folder (dd.student.save_round), scored on the picking laps (dd.report.score_folder, the scoring path of
tools/score_model.py) and written as one row of the table (default rounds.csv in this folder; the mini preset writes
verification.csv). After every round, in both modes, a short student-driven probe (beta 0, --probe-steps, default 20k,
never trained on) measures that round's student on its own states: the on-policy label gap, the copier baseline and the
drift of PLAN.md section 7, defined the same way for DAgger and the control. The DAgger rows also carry the plan's
block-based numbers (the previous round's student on this round's student-driven steps).

Layout of runs/<run>/: run.json (settings, teacher hashes), data/round_<i>.npz and data/probe_<i>.npz, stats.npz (the
frozen input statistics from stage 0), rounds/untrained/ (the same network before training, scored once),
rounds/round_<i>/{model.zip, vecnormalize.pkl, config.json, train.json, round.json, <test>_scores.json}, and after the
last round the best round copied to the run folder root (model.zip, vecnormalize.pkl, config.json, best.json), so the
run folder scores like an RL run. Every step is skipped when its output already exists, so re-running the same command
resumes the run. Seeds: dd.seeds (round i -> 100000 + 100000 i + ...; control rounds 10 + i; probes 20 + i); the final
laps are refused.
"""
from __future__ import annotations
import argparse, json, pathlib, shutil, sys, time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from stable_baselines3.common.save_util import load_from_zip_file

import dd
from dd import clone, report
from dd import seeds as dseeds
from dd import storage as st
from dd.collect import P_LINE, collect_block
from dd.student import Student, build_shell, save_round, set_obs_stats
from dd.teacher import Teacher
import score_model

BETAS = {0: 1.0, 1: 0.5, 2: 0.25}            # then 0 (PLAN.md Decision 5); the control uses 1 everywhere
NOISE_STD, NOISE_SHARE = 0.10, 0.5           # DART noise, stage 0 and the control's teacher blocks (decision 8)
STAGE0_STEPS, ROUND_STEPS, ROUNDS, PROBE_STEPS = 300_000, 150_000, 8, 20_000
STOP_PATIENCE, STOP_AT = 2, 93               # stop rule (PLAN.md section 7)
MINI = {"stage0_steps": 20_000, "round_steps": 10_000, "rounds": 2, "probe_steps": 2_000, "score_seeds": "30000-30004",
        "score_workers": 2, "table": "verification.csv", "heldout_share": 0.2}
_NO_GAP = {"gap_driver": float("nan"), "copier_driver": float("nan"), "gap_n": 0, "gap_source": ""}
_NO_DRIFT = {"drift": float("nan"), "drift_n": 0, "by_s": []}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def beta_for(i: int, mode: str) -> float:
    return 1.0 if mode == "control" else BETAS.get(int(i), 0.0)


def _load_policy_weights(model, folder: pathlib.Path) -> None:
    """Warm start: the previous round's policy weights, loaded strictly as train.py's init_model does (train.py:308-310)."""
    _, params, _ = load_from_zip_file(str(pathlib.Path(folder) / "model.zip"), device="cpu", load_data=False)
    model.policy.load_state_dict(params["policy"])


def _json(path: pathlib.Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text())


def _nan_to_blank(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: ("" if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}


def run(a: argparse.Namespace) -> Dict[str, Any]:
    if a.set not in ("v1_lidar", "v1_picture"): raise ValueError(f"unknown student set {a.set!r}")
    if a.mode not in ("dagger", "control"): raise ValueError(f"mode must be dagger or control, got {a.mode!r}")
    run_dir = a.output_dir or dd.RUNS / a.run; data_dir = run_dir / "data"; rounds_dir = run_dir / "rounds"
    data_dir.mkdir(parents=True, exist_ok=True); rounds_dir.mkdir(parents=True, exist_ok=True)
    table = pathlib.Path(a.table) if pathlib.Path(a.table).is_absolute() else dd.ROOT / a.table
    _label, score_seeds = score_model.parse_seeds(a.score_seeds)
    score_seeds = [int(s) for s in score_seeds]
    label = report.seeds_label(score_seeds)
    device = a.device or ("mps" if a.set == "v1_picture" and torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(int(a.torch_threads))
    teacher = Teacher()
    hs = float(a.heldout_share)
    cfg_path = run_dir / "run.json"       # not config.json: the best round's config.json is copied to the run root at the end
    if not cfg_path.is_file():
        _json(cfg_path, {"run": a.run, "set_name": a.set, "mode": a.mode, "stage0_steps": a.stage0_steps, "round_steps": a.round_steps,
                         "rounds": a.rounds, "betas": {i: beta_for(i, a.mode) for i in range(a.rounds + 1)}, "noise_std": NOISE_STD,
                         "noise_share": NOISE_SHARE, "restart_p_line": P_LINE, "probe_steps": a.probe_steps,
                         "workers": a.workers, "score_seeds": a.score_seeds, "score_workers": a.score_workers, "device": device,
                         "target_clip": clone.TARGET_CLIP, "lr_stage0": clone.LR_STAGE0, "lr_round": clone.LR_ROUND, "batch": clone.BATCH,
                         "epochs_stage0": clone.EPOCHS_STAGE0, "patience_stage0": clone.PATIENCE_STAGE0, "epochs_round": clone.EPOCHS_ROUND,
                         "heldout_share": hs, "seed": a.seed, "stop_rule": bool(a.stop_rule), "mini": bool(a.mini),
                         "seeds": {"base": dseeds.BASE, "round_stride": dseeds.ROUND_STRIDE, "worker_stride": dseeds.WORKER_STRIDE,
                                   "control_offset": dseeds.CONTROL_OFFSET, "probe_offset": dseeds.PROBE_OFFSET},
                         "teacher": teacher.metadata(), "table": str(table), "command": " ".join(sys.argv),
                         "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    cfg = _read(cfg_path)
    log(f"run {a.run}: set {a.set}, mode {a.mode}, device {device}, table {table}, scoring {label} with {a.score_workers} workers")
    stats_path = run_dir / "stats.npz"
    summary: Dict[str, Any] = {"run": a.run, "rounds": []}
    best_finished, since_best = -1, 0

    for i in range(0, int(a.rounds) + 1):
        tag = f"[{a.run} round {i}] "
        beta = beta_for(i, a.mode)
        seed_round = i if a.mode == "dagger" else dseeds.control_round(i)
        block_path = data_dir / f"round_{i}.npz"
        prev = rounds_dir / f"round_{i - 1}" if i > 0 else None
        folder = rounds_dir / f"round_{i}"
        ck = f"round_{i}"

        # 1. collect this round's block
        if not block_path.is_file():
            steps = int(a.stage0_steps if i == 0 else a.round_steps)
            noisy = (i == 0) or a.mode == "control"
            log(f"{tag}collecting {steps} steps, beta {beta}, noise {'on' if noisy else 'off'}, {a.workers} workers")
            s = collect_block(block_path, a.set, seed_round, steps, beta, student_dir=prev if beta < 1.0 else None,
                              noise_std=NOISE_STD if noisy else 0.0, noise_share=NOISE_SHARE if noisy else 0.0, workers=int(a.workers),
                              extra_meta={"run": a.run, "mode": a.mode, "loop_round": i})
            log(f"{tag}collected {s['steps']} steps in {s['episodes']} episodes, {s['steps_per_s']} steps/s, ends {s['ends']}, "
                f"drove {s['drove_share']}")
        blocks = [clone.Block(data_dir / f"round_{j}.npz", heldout_share=hs) for j in range(i + 1)]

        # 2. stage 0 only: the frozen input statistics and the untrained network
        if i == 0:
            if not stats_path.is_file():
                clone.save_stats(stats_path, clone.input_stats(blocks[0]))
                log(f"{tag}input statistics from {blocks[0].n} stage-0 states -> {stats_path.name}")
            stats = clone.load_stats(stats_path)
            untrained = rounds_dir / "untrained"
            if not (untrained / "model.zip").is_file():
                model0, vec0 = build_shell(a.set, seed=int(a.seed), log_std=teacher.log_std)
                set_obs_stats(vec0, stats["mean"], stats["var"], stats["count"])
                save_round(model0, vec0, untrained, {"set_name": a.set, "run": a.run, "mode": a.mode, "round": "untrained", "seed": a.seed,
                                                     "stats": str(stats_path), "teacher_sha256": teacher.sha256, "trained": False})
            if a.score_untrained:
                res_u = report.score_folder(untrained, score_seeds, workers=int(a.score_workers))
                log(f"{tag}untrained network on {label}: {res_u['n_finished']}/{res_u['n']} finished, mean progress "
                    f"{report.score_columns(res_u)['mean_progress_m']} m, ends {res_u['ends']}")
                if not report.has_row(table, a.run, "untrained", label):
                    report.append_row(table, {"time": time.strftime("%Y-%m-%d %H:%M"), "run": a.run, "reward": "C", "start": "scratch",
                                              "seed": a.seed, "checkpoint": "untrained", "steps": 0, "set_name": a.set, "mode": a.mode,
                                              "round": "", "beta": "", "samples_total": 0, "score_s": res_u.get("seconds", ""),
                                              **report.score_columns(res_u)})
        stats = clone.load_stats(stats_path)

        # 3. train on everything so far
        train_json = folder / "train.json"
        if not (folder / "model.zip").is_file() or not train_json.is_file():
            model, vec = build_shell(a.set, seed=int(a.seed), log_std=teacher.log_std)
            set_obs_stats(vec, stats["mean"], stats["var"], stats["count"])
            if prev is not None:
                _load_policy_weights(model, prev)
            data = clone.Dataset(blocks, stats)
            n_total = data.n
            log(f"{tag}training on {n_total} samples ({sum(b.n for b in blocks[-1:])} new), held-out {int(data.heldout.sum())}, "
                f"{'from scratch' if prev is None else 'warm start from ' + prev.name}, device {device}")
            fitres = clone.fit(model, data, lr=clone.LR_STAGE0 if i == 0 else clone.LR_ROUND,
                               epochs=clone.EPOCHS_STAGE0 if i == 0 else clone.EPOCHS_ROUND,
                               patience=clone.PATIENCE_STAGE0 if i == 0 else None, device=device, seed=int(a.seed) + i, log=log, tag=tag)
            if any(b.privileged_reads for b in blocks):
                raise RuntimeError("the trainer read a privileged array")
            held = clone.heldout_errors(model.policy, data, device)
            grip = report.grip_buckets(blocks, data, held)
            distill = {"set_name": a.set, "run": a.run, "mode": a.mode, "round": i, "beta": beta, "seed": a.seed, "samples_total": n_total,
                       "samples_round": blocks[-1].n, "blocks": [b.path.name for b in blocks], "stats": str(stats_path),
                       "warm_start": None if prev is None else str(prev), "teacher_sha256": teacher.sha256, "trained": True,
                       "target_clip": clone.TARGET_CLIP, "lr": fitres["lr"], "epochs": fitres["epochs"], "critic": "not trained (pure imitation)"}
            save_round(model, vec, folder, distill)
            if prev is not None:   # tools/track.py's "start" column reads init_model
                c = _read(folder / "config.json"); c["init_model"] = str(prev); _json(folder / "config.json", c)
            _json(train_json, {**fitres, **{k: v for k, v in held.items() if not k.startswith("_")}, **grip,
                               "beyond_clip_steer": float(data.beyond_clip[0]), "beyond_clip_pedal": float(data.beyond_clip[1]),
                               "samples_total": n_total, "samples_round": blocks[-1].n, "heldout_episodes": [b.heldout_episodes for b in blocks],
                               "privileged_reads": [b.privileged_reads for b in blocks]})
            log(f"{tag}trained: {fitres['epochs']} epochs, train mse {fitres['train_mse_first']:.5f} -> {fitres['train_mse_last']:.5f}, "
                f"held-out {held['heldout_mse']:.5f} (teacher rows {held['heldout_teacher_mse']:.5f}, student rows {held['heldout_student_mse']:.5f}; "
                f"copier {held['copier_heldout_teacher_mse']:.5f} / {held['copier_heldout_student_mse']:.5f}), {fitres['seconds']} s")
            del data, model, vec
        tr = _read(train_json)

        # 4. the on-policy label gap and the drift: (a) the plan's block-based numbers for DAgger (the policy that drove this
        #    round's student steps, i.e. the previous round's student); (b) the probe: this round's student on its own states
        round_json = folder / "round.json"
        if not round_json.is_file():
            if a.mode == "dagger":
                gap = report.driver_gap(blocks[i], stats, Student(prev) if prev is not None else None, device)
                dr = report.drift(blocks[i], teacher, student_only=True)
                gap["gap_source"] = f"{blocks[i].path.name} driven by {prev.name if prev else 'teacher'}"
            else:
                gap, dr = dict(_NO_GAP, gap_source="teacher-driven block: no student rows"), dict(_NO_DRIFT)
            out = {**gap, **dr, "block_meta": {k: blocks[i].meta.get(k) for k in ("steps", "episodes", "ends", "drove_share", "wall_s",
                                                                                   "steps_per_s", "seeds", "n_seeds")}}
            if int(a.probe_steps) > 0:
                probe_path = data_dir / f"probe_{i}.npz"
                if not probe_path.is_file():
                    log(f"{tag}collecting the {a.probe_steps}-step student-driven probe (beta 0, measured, never trained on)")
                    collect_block(probe_path, a.set, dseeds.probe_round(i), int(a.probe_steps), 0.0, student_dir=folder, workers=int(a.workers),
                                  extra_meta={"run": a.run, "mode": a.mode, "loop_round": i, "probe": True})
                pb = clone.Block(probe_path)
                pg = report.driver_gap(pb, stats, Student(folder), device)
                pdr = report.drift(pb, teacher, student_only=True)
                out.update({"gap_probe": pg["gap_driver"], "copier_probe": pg["copier_driver"], "probe_n": pg["gap_n"],
                            "probe_source": f"{probe_path.name} driven by {folder.name}", "drift_probe": pdr["drift"], "drift_probe_n": pdr["drift_n"],
                            "probe_by_s": pdr["by_s"], "probe_meta": {k: pb.meta.get(k) for k in ("steps", "episodes", "ends", "drove_share", "wall_s")}})
                log(f"{tag}probe: this round's student on its own {pg['gap_n']} states: label gap {pg['gap_driver']:.5f} "
                    f"(copier {pg['copier_driver']:.5f}), drift {pdr['drift']:.4f}, ends {pb.meta.get('ends')}")
            _json(round_json, out)
            log(f"{tag}block: label gap of the driver on this round's student steps: {gap['gap_driver']:.5f} (copier {gap['copier_driver']:.5f}, "
                f"n {gap['gap_n']}, {gap['gap_source']}); drift {dr['drift']:.4f} over {dr['drift_n']} states")
        rj = _read(round_json)

        # 5. score the round folder
        res = report.score_folder(folder, score_seeds, workers=int(a.score_workers))
        sc = report.score_columns(res)
        log(f"{tag}{label}: {sc['finished']}/{sc['laps']} finished, mean adjusted {sc['mean_adjusted']} s, worst {sc['worst_finisher']}, "
            f"mean progress {sc['mean_progress_m']} m, ends {res['ends']} ({res.get('seconds', '?')} s)")

        # 6. the table row
        if not report.has_row(table, a.run, ck, label):
            row = {"time": time.strftime("%Y-%m-%d %H:%M"), "run": a.run, "reward": "C", "start": "scratch" if prev is None else prev.name,
                   "seed": a.seed, "checkpoint": ck, "steps": tr["samples_total"], "set_name": a.set, "mode": a.mode, "round": i, "beta": beta,
                   **sc, "samples_total": tr["samples_total"], **report.block_columns(blocks[i].meta),
                   **{k: tr.get(k, "") for k in ("epochs", "best_epoch", "train_mse_first", "train_mse_last", "heldout_mse", "heldout_teacher_mse",
                                                  "heldout_student_mse", "copier_heldout_teacher_mse", "copier_heldout_student_mse",
                                                  "beyond_clip_steer", "beyond_clip_pedal", "heldout_mse_tarmac_lo", "heldout_mse_tarmac_mid",
                                                  "heldout_mse_tarmac_hi", "heldout_mse_wet_lo", "heldout_mse_wet_mid", "heldout_mse_wet_hi")},
                   "train_s": tr.get("seconds", ""), **{k: rj.get(k, "") for k in ("gap_driver", "copier_driver", "gap_n", "gap_source", "drift", "drift_n",
                                                                                   "gap_probe", "copier_probe", "probe_n", "drift_probe")},
                   "score_s": res.get("seconds", "")}
            report.append_row(table, _nan_to_blank(row))
            log(f"{tag}row written to {table.name}")
        summary["rounds"].append({"round": i, "beta": beta, "samples_total": tr["samples_total"], "train_mse_first": tr["train_mse_first"],
                                  "train_mse_last": tr["train_mse_last"], "heldout_mse": tr["heldout_mse"], "gap_driver": rj.get("gap_driver"),
                                  "copier_driver": rj.get("copier_driver"), "drift": rj.get("drift"), "gap_probe": rj.get("gap_probe"),
                                  "copier_probe": rj.get("copier_probe"), "drift_probe": rj.get("drift_probe"), "finished": sc["finished"],
                                  "laps": sc["laps"], "mean_adjusted": sc["mean_adjusted"], "mean_progress_m": sc["mean_progress_m"], "folder": str(folder)})
        del blocks

        # 7. the stop rule (DAgger on the full picking set only)
        if a.mode == "dagger" and a.stop_rule and label == report.PICKING_LABEL:
            if sc["finished"] > best_finished: best_finished, since_best = sc["finished"], 0
            else: since_best += 1
            if sc["finished"] >= STOP_AT:
                log(f"{tag}stop rule: {sc['finished']}/100 reaches the RL lidar result ({STOP_AT}); stopping"); break
            if since_best >= STOP_PATIENCE:
                log(f"{tag}stop rule: finished laps not improved for {STOP_PATIENCE} rounds (best {best_finished}); stopping"); break

    # 8. the best round, copied to the run folder root; optional dev scoring
    rows = [r for r in summary["rounds"]]
    best = min(rows, key=lambda r: (-int(r["finished"]), float(r["mean_adjusted"]) if r["mean_adjusted"] != "" else float("inf"), -int(r["round"])))
    bf = pathlib.Path(best["folder"])
    for name in ("vecnormalize.pkl", "model.zip", "config.json"):
        shutil.copy2(bf / name, run_dir / name)
    _json(run_dir / "best.json", {"round": best["round"], "folder": str(bf), "finished": best["finished"], "laps": best["laps"],
                                  "mean_adjusted": best["mean_adjusted"], "test": label, "picked_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    log(f"best round by (finished, mean adjusted): round {best['round']} ({best['finished']}/{best['laps']}, {best['mean_adjusted']} s) -> {run_dir}")
    summary["best"] = best
    if a.dev_best:
        res_d = report.score_folder(bf, list(score_model.DEV_SEEDS), workers=int(a.score_workers))
        sc_d = report.score_columns(res_d)
        log(f"best round {best['round']} on {report.DEV_LABEL}: {sc_d['finished']}/{sc_d['laps']}, mean adjusted {sc_d['mean_adjusted']} s")
        if not report.has_row(table, a.run, f"round_{best['round']}", report.DEV_LABEL):
            report.append_row(table, {"time": time.strftime("%Y-%m-%d %H:%M"), "run": a.run, "reward": "C", "seed": a.seed,
                                      "checkpoint": f"round_{best['round']}", "steps": best["samples_total"], "set_name": a.set, "mode": a.mode,
                                      "round": best["round"], "samples_total": best["samples_total"], **sc_d, "score_s": res_d.get("seconds", "")})
        summary["dev"] = sc_d
    _json(run_dir / "summary.json", summary)

    # 9. the mini preset: the load checks and the pass/fail list
    if a.mini:
        summary["verify"] = verify_mini(a, run_dir, summary, stats_path, table, label)
        _json(run_dir / "summary.json", summary)
    return summary


def verify_mini(a, run_dir: pathlib.Path, summary: Dict[str, Any], stats_path: pathlib.Path, table: pathlib.Path, label: str) -> Dict[str, Any]:
    """The checks of the verification brief, on the finished mini run. Written to runs/<run>/verify.json."""
    from dd.checks import check_loads
    rounds = summary["rounds"]; last = rounds[-1]
    untrained = next((r for r in report.table_rows(table) if r["run"] == a.run and r["checkpoint"] == "untrained" and r["test"] == label), None)
    loss_drops = all(r["train_mse_last"] < r["train_mse_first"] for r in rounds)
    fin = lambda v: v is not None and np.isfinite(v)
    gaps = [(r["round"], r["gap_probe"]) for r in rounds if fin(r.get("gap_probe"))]        # each round's student on its own states
    gap_values = [g for _, g in gaps]
    gap_shrinks = len(gap_values) >= 2 and gap_values[-1] < gap_values[0]
    block_gaps = [(r["round"], r["gap_driver"]) for r in rounds if fin(r.get("gap_driver"))]   # the plan's block-based numbers (DAgger)
    cop = [_read(pathlib.Path(r["folder"]) / "round.json") for r in rounds]
    tr = [_read(pathlib.Path(r["folder"]) / "train.json") for r in rounds]
    copier_filled = (all(fin(t["copier_heldout_teacher_mse"]) for t in tr) and all(fin(c.get("copier_probe")) for c in cop)
                     and (a.mode == "control" or all(fin(c["copier_driver"]) for c in cop[1:])))
    grip_keys = ("heldout_mse_tarmac_lo", "heldout_mse_tarmac_mid", "heldout_mse_tarmac_hi", "heldout_mse_wet_lo", "heldout_mse_wet_mid", "heldout_mse_wet_hi")
    last_n = {k: tr[-1][k.replace("mse", "n")] for k in grip_keys}
    grip_filled = all(fin(tr[-1][k]) for k in grip_keys if last_n[k] > 0) and sum(n > 0 for n in last_n.values()) >= 4   # the aggregate's held-out laps
    log(f"[{a.run} verify] load checks on {last['folder']}")
    loads = check_loads(pathlib.Path(last["folder"]), score_seeds=(30000, 30001), replay_seed=30000, score_workers=2,
                        stored={"block": str(run_dir / "data" / "round_0.npz"), "stats": str(stats_path)}, work_dir=run_dir / "loads_check", log=log)
    u_fin = int(untrained["finished"]) if untrained else None
    u_prog = float(untrained["mean_progress_m"]) if untrained and untrained["mean_progress_m"] != "" else None
    s_fin, s_prog = int(last["finished"]), float(last["mean_progress_m"])
    better = (u_fin is not None) and (s_fin > u_fin or (s_fin == u_fin and u_prog is not None and s_prog > 2.0 * max(u_prog, 1.0)))
    out = {"loss_drops": {"ok": bool(loss_drops), "per_round": [(r["round"], r["train_mse_first"], r["train_mse_last"]) for r in rounds]},
           "gap_shrinks": {"ok": bool(gap_shrinks), "probe_gap_per_round": gaps, "block_gap_per_round": block_gaps,
                           "rule": "the probe gap of the last round is below the probe gap of round 0"},
           "copier_filled": {"ok": bool(copier_filled), "copier_probe": [c.get("copier_probe") for c in cop], "copier_driver": [c["copier_driver"] for c in cop]},
           "grip_filled": {"ok": bool(grip_filled), "last_round": {k: tr[-1][k] for k in grip_keys}, "last_round_n": last_n},
           "loads": {"ok": bool(loads["ok"]), **{k: loads[k]["ok"] for k in ("ppo_load", "score_model", "replay", "train_py") if k in loads}},
           "better_than_untrained": {"ok": bool(better), "untrained": {"finished": u_fin, "mean_progress_m": u_prog},
                                     "student": {"finished": s_fin, "mean_progress_m": s_prog, "round": last["round"]}, "test": label}}
    out["all_ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    _json(run_dir / "verify.json", out)
    log(f"[{a.run} verify] " + ", ".join(f"{k}: {'pass' if v['ok'] else 'FAIL'}" for k, v in out.items() if isinstance(v, dict)))
    return out


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=("v1_lidar", "v1_picture"))
    ap.add_argument("--mode", required=True, choices=("dagger", "control"))
    ap.add_argument("--output-dir", type=pathlib.Path, help="override the folder for generated data and models")
    ap.add_argument("--run", required=True, help="run id: folder runs/<run>")
    ap.add_argument("--stage0-steps", type=int, default=STAGE0_STEPS); ap.add_argument("--round-steps", type=int, default=ROUND_STEPS)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--probe-steps", type=int, default=PROBE_STEPS, help="student-driven probe per round in both modes; 0 = none")
    ap.add_argument("--heldout-share", type=float, default=clone.HELDOUT_SHARE, help="share of each block's episodes held out")
    ap.add_argument("--workers", type=int, default=10, help="collection worker processes (1-10)")
    ap.add_argument("--score-seeds", default="picking", help="picking | dev | a-b | n,n,n (default picking = 30000-30099)")
    ap.add_argument("--score-workers", type=int, default=3)
    ap.add_argument("--table", default="runs/rounds.csv", help="CSV path, relative to this folder")
    ap.add_argument("--device", default=None, help="training device: cpu | mps (default: mps for the picture, else cpu)")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-stop-rule", dest="stop_rule", action="store_false", help="run all rounds even if the picking score stalls")
    ap.add_argument("--no-score-untrained", dest="score_untrained", action="store_false")
    ap.add_argument("--dev-best", action="store_true", help="after the last round, score the best round on the 100 dev laps")
    ap.add_argument("--mini", action="store_true", help=f"verification preset: {MINI}")
    a = ap.parse_args(argv)
    if a.mini:
        given = {x.split("=")[0].lstrip("-").replace("-", "_") for x in (argv if argv is not None else sys.argv[1:]) if x.startswith("--")}
        for k, v in MINI.items():
            if k not in given: setattr(a, k, v)
        a.stop_rule = False
        if "workers" not in given: a.workers = 5
    if not 1 <= a.workers <= dseeds.MAX_WORKERS: raise ValueError(f"--workers must be in [1, {dseeds.MAX_WORKERS}]")
    return run(a)


if __name__ == "__main__":
    main()
