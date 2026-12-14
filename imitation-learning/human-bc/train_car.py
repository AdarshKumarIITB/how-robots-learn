"""Train one car from the human frames and save it in the format the scoring tool reads.

    python3 train_car.py --name cut_new --crash-cut new
    python3 train_car.py --name cut_1s --crash-cut plan
    python3 train_car.py --name cut_new_mask --crash-cut new --mask-lap-share

Recipe as imitation-learning/distill-dagger/dd/clone.py, using its fit(): squared error on the mean action, Adam 3e-4, batch
1024, grad clip 0.5, up to 30 passes, early stop patience 5. Input statistics come from the training frames and stay frozen.
"""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import torch
import bc
from bc import cuts, data as bd
from dd import clone
from dd.student import Student, build_shell, save_round, set_obs_stats

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--crash-cut", choices=("new", "plan"), required=True)
ap.add_argument("--mask-lap-share", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=clone.EPOCHS_STAGE0)
ap.add_argument("--replay-stem", default=None)
ap.add_argument("--runs", default=str(bc.RUNS))
a = ap.parse_args()

f, recs, _ = cuts.load(a.replay_stem)
held = cuts.heldout_recordings(recs)
data, stats = bd.make(f, recs, a.crash_cut, held, mask_lap_share=a.mask_lap_share, seed=a.seed)
print(f"frames: training {int((~data.heldout).sum())}, held out {int(data.heldout.sum())} from {len(held)} recordings", flush=True)

model, vec = build_shell("v1_lidar", seed=a.seed, log_std=np.full(2, np.log(0.10)))
result = clone.fit(model, data, lr=clone.LR_STAGE0, epochs=a.epochs, patience=clone.PATIENCE_STAGE0, seed=a.seed, tag=f"{a.name} ")

# the common test: every car is measured on the same frames, the new cut's held-out frames
common = bd.common_heldout(f, recs, held, stats)
errs = bd.errors(model.policy, common)
set_obs_stats(vec, stats["mean"], stats["var"], bd.SAVED_COUNT)
folder = pathlib.Path(a.runs) / a.name / "round_000"
distill = {"set_name": "v1_lidar", "seed": a.seed, "source": "human recordings", "crash_cut": a.crash_cut, "mask_lap_share": bool(a.mask_lap_share),
           "mask_share": bd.MASK_SHARE if a.mask_lap_share else 0.0, "heldout_recordings": held, "n_train": result["n_train"], "n_heldout": result["n_heldout"],
           "real_frame_count": int((~data.heldout).sum()), "saved_count_note": "the saved observation count is synthetic; playback uses the mean and variance"}
save_round(model, vec, folder, distill)

# round trip: the saved folder must give what the trained network gives
st = Student(folder)
raw = f["x"][:2000]
ours = clone.policy_mean(model.policy, torch.from_numpy(clone.normalise(raw, stats))).detach().numpy()
theirs = st.mean(st.normalize(raw))
gap = float(np.abs(ours - theirs).max())
assert gap < 1e-5, gap

sample_passes = sum(result["n_train"] for _ in result["history"])
out = {"name": a.name, "crash_cut": a.crash_cut, "mask_lap_share": bool(a.mask_lap_share), "seed": a.seed,
       "n_train": result["n_train"], "n_heldout": result["n_heldout"], "passes": result["epochs"], "best_pass": result["best_epoch"],
       "sample_passes": sample_passes, "heldout_mse_own_cut": result["heldout_mse_best"], "round_trip_gap": gap, **errs,
       "history": result["history"], "heldout_recordings": held, "folder": str(folder)}
(folder.parent / "training_summary.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k not in ("history", "heldout_recordings")}, indent=1))
