"""C6: evaluate checkpoints of a run on the SEL seeds, pick the best, evaluate only that one on DEV.

    python3 src/select_ckpt.py --run-dir runs/<id> --seeds sel30            # table for every checkpoint (+ final model)
    python3 src/select_ckpt.py --run-dir runs/<id> --seeds sel100 --pick --dev   # + choose best, then DEV-100 once

Seeds: sel30 = SEL_SEEDS[:30] (cheap screen), sel100 = SEL_SEEDS (30000-30099). DEV seeds are refused unless --dev is
given; FINAL seeds (20000-20199) are always refused. Pick rule (PLAN section 4): most finished laps; ties: lower mean
adjusted time of the finishers; ties: later checkpoint. Candidates: checkpoints/ckpt_<N>_steps.zip (with its
ckpt_vecnormalize_<N>_steps.pkl) and, when present, the final model.zip. Per-checkpoint results are cached in
<run>/sel/<label>_n<count>.json so a re-run only evaluates what is new.
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, pathlib, re, sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import paths  # noqa: E402
from evalset import DEV_SEEDS, FINAL_SEEDS, SEL_SEEDS  # noqa: E402

GOAL_S = 50.0   # "goal" lap: finished and adjusted time below this


def seed_block(name: str) -> tuple:
    if name == "sel30": return SEL_SEEDS[:30]
    if name == "sel100": return SEL_SEEDS
    if name == "dev100": return DEV_SEEDS
    raise ValueError(f"unknown seed block {name!r} (sel30 | sel100 | dev100)")


def check_seeds(seeds, allow_dev: bool = False) -> list[int]:
    """Refuse FINAL always and DEV unless allow_dev."""
    seeds = [int(s) for s in seeds]
    if not seeds: raise ValueError("no seeds")
    if set(seeds) & set(FINAL_SEEDS): raise ValueError("FINAL seeds (20000-20199) are never used by this tool")
    if set(seeds) & set(DEV_SEEDS) and not allow_dev: raise ValueError("DEV seeds refused: pass --dev to evaluate on DEV")
    return seeds


def candidates(run_dir) -> list[dict]:
    """[{label, steps, model, vecnorm}] sorted by steps; the final model.zip (if any) comes last."""
    run_dir = pathlib.Path(run_dir); out = []
    for p in (run_dir / "checkpoints").glob("ckpt_*_steps.zip"):
        n = int(re.findall(r"(\d+)_steps", p.name)[0])
        pkl = p.parent / f"ckpt_vecnormalize_{n}_steps.pkl"
        if pkl.is_file(): out.append({"label": f"ckpt_{n}", "steps": n, "model": p, "vecnorm": pkl})
    out.sort(key=lambda c: c["steps"])
    if (run_dir / "model.zip").is_file() and (run_dir / "vecnormalize.pkl").is_file():
        cfg = json.loads((run_dir / "config.json").read_text())
        steps = None
        done = run_dir / "done.json"
        if done.is_file(): steps = json.loads(done.read_text()).get("step")
        out.append({"label": "final", "steps": int(steps or (out[-1]["steps"] if out else 0)) + 0,
                    "model": run_dir / "model.zip", "vecnorm": run_dir / "vecnormalize.pkl"})
    return out


def _stage(run_dir: pathlib.Path, cand: dict) -> pathlib.Path:
    """Temp run-dir layout evaluate.py expects: model.zip + vecnormalize.pkl + config.json (symlinks)."""
    d = run_dir / "sel" / f"stage_{cand['label']}"
    d.mkdir(parents=True, exist_ok=True)
    for name, target in (("model.zip", cand["model"]), ("vecnormalize.pkl", cand["vecnorm"]), ("config.json", run_dir / "config.json")):
        link = d / name
        if link.is_symlink() or link.exists(): link.unlink()
        link.symlink_to(pathlib.Path(target).resolve())
    return d


def _one_thread():
    import torch
    torch.set_num_threads(1)


def _eval_chunk(args):
    stage, seeds, set_name, k = args
    from evaluate import evaluate
    return evaluate(model_path=stage, seeds=seeds, set_name=set_name, k=k, max_steps=4000, extra=True)


def summarize(records: list[dict]) -> dict:
    fin = [r for r in records if r["finished"]]
    ends: dict = {}
    for r in records: ends[r.get("end_reason") or "?"] = ends.get(r.get("end_reason") or "?", 0) + 1
    adj = [r["adjusted"] for r in fin]
    return {"n": len(records), "n_finished": len(fin), "n_goal": sum(a < GOAL_S for a in adj),
            "mean_adjusted": (sum(adj) / len(adj)) if adj else None, "min_adjusted": min(adj) if adj else None,
            "ends": ends}


def evaluate_candidate(run_dir, cand: dict, seeds, workers: int = 3, evaluator=None) -> dict:
    """Result for one candidate on `seeds` (cached). `evaluator(stage, seeds, set_name, k)` is injectable for tests."""
    run_dir = pathlib.Path(run_dir); seeds = [int(s) for s in seeds]
    cache = run_dir / "sel" / f"{cand['label']}_n{len(seeds)}_{seeds[0]}.json"
    if cache.is_file():
        res = json.loads(cache.read_text())
        # "final" is model.zip, which a resumed run (src/train.py --resume) overwrites at its true end: a cached score
        # of another step count belongs to the model at the budget stop and is stale, so score it again.
        if cand["label"] != "final" or res.get("steps") == cand["steps"]:
            return res
    cfg = json.loads((run_dir / "config.json").read_text())
    set_name, k = cfg.get("set_name", "realistic"), int(cfg.get("k", 1))
    stage = _stage(run_dir, cand)
    if evaluator is not None:
        records = evaluator(stage, seeds, set_name, k)
    else:
        chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
        with ProcessPoolExecutor(len(chunks), mp_context=mp.get_context("spawn"), initializer=_one_thread) as ex:
            by_seed = {r["seed"]: r for part in ex.map(_eval_chunk, [(str(stage), c, set_name, k) for c in chunks]) for r in part}
        records = [by_seed[s] for s in seeds]
    res = {"label": cand["label"], "steps": cand["steps"], "seeds": f"{seeds[0]}-{seeds[-1]}", **summarize(records), "episodes": records}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res, indent=1) + "\n")
    return res


def pick_best(results: list[dict]) -> dict:
    """Most finished laps; ties: lower mean adjusted of finishers; ties: later checkpoint (higher steps)."""
    return min(results, key=lambda r: (-r["n_finished"], r["mean_adjusted"] if r["mean_adjusted"] is not None else float("inf"), -r["steps"]))


def table(results: list[dict]) -> str:
    lines = [f"{'ckpt':>12} {'steps':>9} {'laps':>5} {'goal':>5} {'mean_adj':>9} {'min_adj':>8}  ends"]
    for r in results:
        f = lambda v: "-" if v is None else f"{v:.1f}"
        lines.append(f"{r['label']:>12} {r['steps']:>9} {r['n_finished']:>3}/{r['n']:<3}{r['n_goal']:>4} {f(r['mean_adjusted']):>9} {f(r['min_adjusted']):>8}  {r['ends']}")
    return "\n".join(lines)


def run(run_dir, seeds_name="sel30", workers=3, pick=False, dev=False, evaluator=None) -> dict:
    run_dir = paths.check_inside_rl2(run_dir)
    seeds = check_seeds(seed_block(seeds_name), allow_dev=dev)
    results = [evaluate_candidate(run_dir, c, seeds, workers, evaluator) for c in candidates(run_dir)]
    out = {"seeds": seeds_name, "results": [{k: v for k, v in r.items() if k != "episodes"} for r in results]}
    print(table(results))
    if pick and results:
        best = pick_best(results)
        out["selected"] = best["label"]
        print(f"selected: {best['label']} ({best['n_finished']}/{best['n']} laps on {seeds_name})")
        if dev:
            cand = next(c for c in candidates(run_dir) if c["label"] == best["label"])
            d = evaluate_candidate(run_dir, cand, check_seeds(DEV_SEEDS, allow_dev=True), workers, evaluator)
            out["dev"] = {k: v for k, v in d.items() if k != "episodes"}
            print("DEV-100 of the selected checkpoint (once):\n" + table([d]))
    (run_dir / "sel").mkdir(exist_ok=True)
    (run_dir / "sel" / f"selection_{seeds_name}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seeds", default="sel30", choices=["sel30", "sel100", "dev100"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pick", action="store_true", help="choose the best candidate")
    ap.add_argument("--dev", action="store_true", help="allow DEV seeds; with --pick, evaluate the selected candidate on DEV-100")
    a = ap.parse_args()
    run(a.run_dir, a.seeds, a.workers, a.pick, a.dev)
