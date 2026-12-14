"""One test-drive pass: the original (rounded) clone and an edited weights file drive the same practice runs side by side.

    python3 harness/drive_pass.py --run <run> --weights <edited.npz> --request <request.json> [--workers 8]

request.json: {"line": <seeds>, "approach": <seeds>, "activations": true}, seeds a list or "a-b"; any key may be left out.
  line      start line at rest, a full lap, as in scoring
  approach  a practice start placed 100-160 m along the lap, before the hairpin (drive.py)
  activations  true: the traces also hold the hidden layers of every decision (h_lidar, h_fc1, h_fc2, h_out); same cost
Rules, all in code: seeds only from the practice range 80000-80999; 1 to 64 runs per pass in all; no seed twice within a
kind; at most the run's budget of passes (ledger.json). A refused or failed request is logged and not counted.

Writes <run>/work/pass_NNN/: summary.json (short), laps.json (every run of both cars), traces_original.npz and
traces_edited.npz (every decision), README.txt (what the fields mean). Prints the summary and the passes left.
Each pass is counted in simulator steps (both cars), in the summary and the ledger.
"""
from __future__ import annotations
import argparse, json, os, pathlib, shutil, sys, traceback

import numpy as np

import common, drive, ledger, net

README = """Files of one test-drive pass. Both cars drove the same runs: same seed, same world, same start.
"original" is the clone exactly as in weights_dump.txt; "edited" is the weights file you submitted.

summary.json   counts for each car and the paired differences (edited minus original, run by run, with standard errors).
laps.json      one entry per run: seed, kind (line or approach), start, the world's wet patch and grip, and for each car:
               end_reason (barrier, off_track, stall, lap, step_limit), finished, distance_m (furthest point reached,
               measured from the start), furthest_pos_m (the same point measured along the lap), reached_hairpin (178 m),
               passed_hairpin (240 m), v_at (forward speed in m/s when the car first reached 100 m and 170 m along the lap),
               decisions, sim_steps.
traces_<car>.npz  one row per decision of every run, in laps.json order:
               lap (index into laps.json), t (decision number from 0), pos_m (position along the lap, m), progress_m (m from
               the start), e_y (sideways offset from the road middle, m, left positive), heading_error (rad, nose angle to the
               road direction, left positive), vx and vy (forward and sideways speed, m/s), yaw_rate (rad/s), steer and pedal
               (the action applied, -1..1), steer_mean and pedal_mean (the network's output before clipping),
               inputs (the 174 raw inputs before rescaling, see INPUT_LAYOUT.md).
               Per run: lap_seed, lap_kind, lap_first_row (first row of that run).
               Only if the request said "activations": true, also per decision, the layers of INPUT_LAYOUT.md "The network":
               h_lidar (128, float32): z, the lidar summary layer after its relu; h_fc1 and h_fc2 (256 each, float16):
               h1 and h2, the two tanh layers; h_out (2, float32): the 2 outputs before clipping (the same numbers as
               steer_mean and pedal_mean; there is no tanh on the outputs). Cast float16 to float32 before arithmetic.
A decision lasts 0.04 s (the action is held for 2 simulator steps of 0.02 s).
"""


def _seeds(req, key):
    v = req.get(key, [])
    if v in (None, "", []): return []
    return common.check_in(common.parse_seeds(v), common.PRACTICE, f"{key}")


def check_request(req) -> list:
    if not isinstance(req, dict): raise ValueError("the request must be a JSON object")
    unknown = sorted(set(req) - set(drive.KINDS) - {"activations"})
    if unknown: raise ValueError(f"unknown request keys {unknown}; use {list(drive.KINDS) + ['activations']}")
    if "activations" in req and not isinstance(req["activations"], bool): raise ValueError("activations must be true or false")
    runs = [(s, k) for k in drive.KINDS for s in _seeds(req, k)]
    if not runs: raise ValueError("no runs asked for")
    if len(runs) > common.MAX_LAPS_PER_PASS: raise ValueError(f"{len(runs)} runs asked for; at most {common.MAX_LAPS_PER_PASS} per pass")
    return runs


def traces_file(path, items):
    cols = {f: [] for f in drive.TRACE_FIELDS}; cols["inputs"] = []
    for f in drive.ACT_FIELDS:
        if items and f in items[0][1]: cols[f] = []
    seeds, kinds, first, row = [], [], [], 0
    for i, (rec, tr) in enumerate(items):
        n = len(tr["t"])
        cols["lap"].append(np.full(n, i, np.int32))
        for f in drive.TRACE_FIELDS[1:]: cols[f].append(tr[f])
        for f in ("inputs", *drive.ACT_FIELDS):
            if f in cols: cols[f].append(tr[f])
        seeds.append(rec["seed"]); kinds.append(rec["kind"]); first.append(row); row += n
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in cols.items()}, lap_seed=np.asarray(seeds, np.int64),
                        lap_kind=np.asarray(kinds, "<U8"), lap_first_row=np.asarray(first, np.int64))


def run_pass(run: pathlib.Path, weights: pathlib.Path, req, workers: int) -> dict:
    with ledger.locked(run) as st:
        def refuse(why):
            st["refused"].append({"at": ledger.now(), "weights": str(weights), "request": req, "reason": why})
            return {"refused": True, "reason": why, "counted": False, "passes_left": st["budget"] - st["passes_used"]}
        if st["passes_used"] >= st["budget"]: return refuse(f"no passes left (budget {st['budget']})")
        try:
            runs = check_request(req)
            edited = net.load_npz(weights)
        except Exception as e:
            return refuse(str(e))
        base_npz = common.BUILD / "base_rounded.npz"
        base = net.load_npz(base_npz)
        if net.digest(base) != st["base_digest"]: return refuse("the harness's original weights do not match the run ledger")
        k = st["passes_used"] + 1
        out = pathlib.Path(st["work"]) / f"pass_{k:03d}"
        try:
            cars = {"original": net.model_folder(base), "edited": net.model_folder(edited)}
            acts = bool(req.get("activations", False))
            res = drive.drive(cars, runs, workers, activations=acts)
            for car in res: res[car].sort(key=lambda it: (drive.KINDS.index(it[0]["kind"]), it[0]["seed"]))
            orig = [r for r, _ in res["original"]]; edit = [r for r, _ in res["edited"]]
            steps = {"original": int(sum(r["sim_steps"] for r in orig)), "edited": int(sum(r["sim_steps"] for r in edit))}
            steps["total"] = steps["original"] + steps["edited"]
            summary = {"pass": k, "budget": st["budget"], "passes_left": st["budget"] - k,
                       "runs": {kind: sum(1 for _, kk in runs if kk == kind) for kind in drive.KINDS},
                       "original": {"all": drive.block(orig), **{kind: drive.block([r for r in orig if r["kind"] == kind]) for kind in drive.KINDS}},
                       "edited": {"all": drive.block(edit), **{kind: drive.block([r for r in edit if r["kind"] == kind]) for kind in drive.KINDS}},
                       "paired_edited_minus_original": drive.paired(orig, edit),
                       "sim_steps": steps, "activations": acts, "edited_digest": net.digest(edited),
                       "changed_weights": net.count_changed(base, edited)["changed"],
                       "forward_check_max_gap": max(r["forward_check_max_gap"] for r in orig + edit),
                       "files": f"pass_{k:03d}/ (summary.json, laps.json, traces_original.npz, traces_edited.npz, README.txt)"}
            tmp = run / f".pass_{k:03d}.tmp"           # outside work/ until complete
            shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
            laps = [{"lap": i, "seed": o["seed"], "kind": o["kind"], "start": o["start"], "wet_s_range": o["wet_s_range"], "wet_hairpin": o["wet_hairpin"],
                     "tarmac_mu": o["tarmac_mu"], "wet_mu": o["wet_mu"],
                     **{car: {f: r[f] for f in ("end_reason", "finished", "distance_m", "furthest_pos_m", "reached_hairpin", "passed_hairpin", "v_at", "decisions", "sim_steps")}
                        for car, r in (("original", o), ("edited", e))}}
                    for i, (o, e) in enumerate(zip(orig, edit))]
            for o, e in zip(orig, edit):
                if (o["seed"], o["kind"], o["start"]) != (e["seed"], e["kind"], e["start"]): raise RuntimeError("the two cars did not get the same starts")
            common.write_json(tmp / "laps.json", laps)
            for car in res: traces_file(tmp / f"traces_{car}.npz", res[car])
            (tmp / "README.txt").write_text(README)
            common.write_json(tmp / "summary.json", summary)
            if os.path.lexists(out): out.rename(out.with_name(f"{out.name}.moved_{ledger.now().replace(':', '')}"))   # a folder the editor made
            tmp.replace(out)
        except Exception as e:
            st["failed"].append({"at": ledger.now(), "weights": str(weights), "request": req, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
            return {"refused": False, "failed": True, "error": f"{type(e).__name__}: {e}", "counted": False, "passes_left": st["budget"] - st["passes_used"]}
        st["passes_used"] = k
        st["sim_steps_total"] += steps["total"]
        st["passes"].append({"pass": k, "at": ledger.now(), "weights": str(weights), "edited_digest": summary["edited_digest"], "request": req,
                             "runs": len(runs), "sim_steps": steps, "summary": str(out / "summary.json")})
        return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--request", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run = pathlib.Path(a.run).resolve()
    try:
        req = json.loads(pathlib.Path(a.request).read_text())
    except Exception as e:
        req = {"unreadable": str(e)}
    res = run_pass(run, pathlib.Path(a.weights).resolve(), req, a.workers)
    print(json.dumps(res, indent=1))
    print(f"Passes left: {res['passes_left']}.")
    sys.exit(0 if not (res.get("refused") or res.get("failed")) else 2)


if __name__ == "__main__":
    main()
