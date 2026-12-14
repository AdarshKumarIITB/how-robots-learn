"""Score a model on a block of track seeds and write a JSON like best/picking100_scores.json.

The car is driven as in every scored test (src/evaluate.py): mean action (no practice noise), start line at rest, the
frozen input normalisation of the model. Several worker processes share the laps.

    python3 tools/score_model.py --model best --seeds picking     # 100 laps, seeds 30000-30099
    python3 tools/score_model.py --model best --seeds dev         # 100 laps, seeds 10000-10099
    python3 tools/score_model.py --model runs/<id>/checkpoints/ckpt_1000000_steps.zip --seeds 40000-40199

--model is a folder with model.zip, vecnormalize.pkl and config.json, or a checkpoint zip of a run. --seeds is picking,
dev, a range (40000-40199) or a comma list. The final seeds 20000-20199 were used once and are refused.
The JSON goes to scores/<model>_<block>_scores.json (change it with --out); the shipped best/*_scores.json are not touched.
Run it as a script file: the worker processes are spawned and import this file again.
"""
from __future__ import annotations
import argparse, json, multiprocessing as mp, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

from evalset import DEV_SEEDS, SEL_SEEDS  # noqa: E402
from evaluate import _run_config  # noqa: E402
from select_ckpt import _eval_chunk, _one_thread, check_seeds, summarize  # noqa: E402


def parse_seeds(text: str) -> tuple[str, list[int]]:
    """(block name, seeds) for picking | dev | a-b | n,n,n."""
    if text == "picking": return "picking100", list(SEL_SEEDS)
    if text == "dev": return "dev100", list(DEV_SEEDS)
    if "-" in text:
        a, b = (int(x) for x in text.split("-")); seeds = list(range(a, b + 1))
    else:
        seeds = [int(x) for x in text.split(",")]
    return f"seeds{seeds[0]}-{seeds[-1]}", seeds


def score(model: pathlib.Path, seeds: list[int], workers: int = 3) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    seeds = check_seeds(seeds, allow_dev=True)            # raises ValueError for seeds 20000-20199
    cfg = _run_config(model)                              # config.json of the run: input set, action repeat
    set_name, k = cfg.get("set_name", "realistic"), int(cfg.get("k", 1))
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    with ProcessPoolExecutor(len(chunks), mp_context=mp.get_context("spawn"), initializer=_one_thread) as ex:
        by_seed = {r["seed"]: r for part in ex.map(_eval_chunk, [(str(model), c, set_name, k) for c in chunks]) for r in part}
    records = [by_seed[s] for s in seeds]
    done = [r["adjusted"] for r in records if r["finished"]]
    return {"model": str(model), "seeds": f"{seeds[0]}-{seeds[-1]}", **summarize(records),
            "worst_finisher": max(done) if done else None, "episodes": records}


def main(root: pathlib.Path) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder or checkpoints/ckpt_<N>_steps.zip")
    ap.add_argument("--seeds", default="picking", help="picking | dev | a-b | n,n,n (default picking)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=None, help="JSON path (default scores/<model>_<block>_scores.json)")
    a = ap.parse_args()
    block, seeds = parse_seeds(a.seeds)
    model = pathlib.Path(a.model).resolve()
    try:
        res = score(model, seeds, a.workers)
    except ValueError as e:       # final seeds, empty block
        sys.exit(f"refused: {e}")
    out = pathlib.Path(a.out) if a.out else root / "scores" / f"{model.name.removesuffix('.zip')}_{block}_scores.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    w = res["worst_finisher"]
    print(f"{res['n_finished']}/{res['n']} finished, mean adjusted "
          f"{'-' if res['mean_adjusted'] is None else format(res['mean_adjusted'], '.2f')} s, "
          f"worst finisher {'-' if w is None else format(w, '.2f')} s, ends {res['ends']}\nwrote {out}")

