"""Re-drive every recording, save the 25 Hz frames, and record the two proofs for each recording.


The real wrapper code runs beside the hand-built code on every decision of every recording: no extra simulator steps.
"""
import argparse, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import bc
from bc import replay as rp

ap = argparse.ArgumentParser()
ap.add_argument("--recordings", type=pathlib.Path, default=bc.DEMOS, help="folder of compact recording pairs")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out-stem", default=str(bc.DATA / "replay"))
a = ap.parse_args()

cols = {k: [] for k in ("x", "y", "i", "reverse", "vx", "prog", "s", "off_track", "rec")}
report = []
t0 = time.time(); steps = 0
for ri, base in enumerate(rp.recordings(a.recordings)[: a.limit]):
    r = rp.redrive(base)
    fr = r.pop("frames")
    r["rec"] = ri; r["n_frames"] = len(fr["i"]); report.append(r)
    steps += r["steps_driven"]
    if r["n_frames"]:
        for k, v in fr.items(): cols[k].append(np.asarray(v))
        cols["rec"].append(np.full(r["n_frames"], ri))
    print(f"{ri:3d} steps {r['steps']:5d} anchor {r['anchor']} frames {r['n_frames']:5d} end {r['end_reason'] or r['recorded_end'] or '-':10s} "
          f"prog {r['max_prog']:6.1f} state err {r['max_state_err']:.1e} wrapper gap {r['wrap_gap']:.1e}", flush=True)
if not cols["x"]:
    ap.error("no driving frames found in the selected recordings")
arr = {k: np.concatenate(v) for k, v in cols.items()}
stem = pathlib.Path(a.out_stem); stem.parent.mkdir(parents=True, exist_ok=True)
np.savez(str(stem) + ".npz", **arr)
summary = {"recordings": len(report), "simulator_steps_with_sensors": steps, "frames": int(arr["x"].shape[0]),
           "max_state_err": max(r["max_state_err"] for r in report), "max_wrapper_gap": max(r["wrap_gap"] for r in report),
           "decisions_compared": sum(r["wrap_compared"] for r in report),
           "end_mismatches": [r["name"] for r in report if r["recorded_end"] != r["end_reason"] and r["recorded_end"]]}
pathlib.Path(str(stem) + "_report.json").write_text(json.dumps({"summary": summary, "recordings": report}, indent=1) + "\n")
print(json.dumps(summary, indent=1)); print("seconds (not a cost figure)", round(time.time() - t0))
