"""Watch a trained car drive, lap after lap, on freshly drawn tracks (new cones, wet patch and grip every lap).

The car is driven exactly as in the scored tests: mean action (no practice noise), start line at rest, the frozen
input normalisation of the model, the same wrappers as training (rl2/src/envs.py _make_one), but the game window is on.
The game window runs in real time (50 frames per second). Each lap's result is printed in the terminal. Close the window or press Ctrl-C to stop.

    python3 tools/watch.py                       # the kept best model, best/ (dev 99/100, 43.5 s)
    python3 tools/watch.py --model runs/<id>/checkpoints/ckpt_2000000_steps.zip
    python3 tools/watch.py --laps 5 --seed 123   # 5 laps, tracks from seed 123 on (default: random seeds)

Track seeds are drawn from 1,000,000 up, away from the scored blocks (dev 10000-10099, final 20000-20199, picking
30000-30099), so every lap is a track the car has never been scored on.
"""
from __future__ import annotations
import argparse, json, pathlib, random, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import paths  # noqa: E402,F401
import numpy as np  # noqa: E402
import pygame  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402
from game.env.racecar_env import RacecarGymEnv  # noqa: E402
import envs  # noqa: E402

BEST = ROOT / "best"  # kept 2026-10-27: picking 98/100, dev 99/100, final 193/200, mean 43.5 s (best/README.md)


def model_files(arg: str):
    p = pathlib.Path(arg)
    if not p.is_absolute():
        p = p.resolve() if p.exists() else ROOT / p
    if p.is_dir():
        return p / "model.zip", p / "vecnormalize.pkl", p
    n = p.name[len("ckpt_"):-len("_steps.zip")]
    return p, p.parent / f"ckpt_vecnormalize_{n}_steps.pkl", p.parent.parent


def make_env(cfg: dict, render_mode="human"):
    def _init():
        env = RacecarGymEnv(max_steps=4000, render_mode=render_mode)
        env = envs.REWARDS[cfg.get("reward", "v0")](env)
        env = envs.FailureTerminalWrapper(env, terminal=bool(cfg.get("offtrack_terminal", True)))
        env = envs.PrevSteerWrapper(env)
        env = envs.ActionRepeatWrapper(env, int(cfg.get("k", 2)))
        env = envs.CompactObsWrapper(env)
        return Monitor(env)
    return _init


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(BEST), help="run folder or checkpoints/ckpt_<N>_steps.zip")
    ap.add_argument("--laps", type=int, default=0, help="number of laps (0 = until you close the window)")
    ap.add_argument("--seed", type=int, default=None, help="first track seed (default: random)")
    ap.add_argument("--headless", action="store_true", help="drive without drawing the game window")
    a = ap.parse_args()
    if a.laps < 0:
        ap.error("--laps must be zero or positive")

    import torch
    torch.set_num_threads(1)

    zip_path, pkl, run = model_files(a.model)
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("set_name") != "compact":
        sys.exit(f"this viewer supports the compact input set only; {run.name} uses {cfg.get('set_name')}")
    vec = DummyVecEnv([make_env(cfg, None if a.headless else "human")])
    vec = VecNormalize.load(str(pkl), vec); vec.training = False; vec.norm_reward = False
    model = PPO.load(str(zip_path), device="cpu")
    game = vec.venv.envs[0].unwrapped

    seed = a.seed if a.seed is not None else random.randint(1_000_000, 9_999_999)
    print(f"model: {zip_path.resolve()}", flush=True)
    lap, finished, times = 0, 0, []
    try:
        while a.laps == 0 or lap < a.laps:
            vec.seed(seed); obs = vec.reset()
            sf = game.surface_field
            cones = sum(o.category == "cone" for o in game.obstacle_manager.obstacles)
            print(f"\nlap {lap + 1}: track seed {seed}, {cones} cones, wet patch {sf.wet_s_range[0]:.0f}-{sf.wet_s_range[1]:.0f} m "
                  f"(grip {sf.wet_mu:.2f}), tarmac grip {sf.tarmac_mu:.2f}", flush=True)
            t0 = time.time()
            while True:
                if not a.headless:
                    for ev in pygame.event.get():
                        if ev.type == pygame.QUIT:
                            raise KeyboardInterrupt
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, info = vec.step(action)
                if done[0]:
                    i = info[0]; reason = i.get("termination_reason") or "time limit"
                    tm = i.get("timing") or {}
                    if reason == "lap":
                        finished += 1; times.append(float(tm.get("adjusted_time", float("nan"))))
                        print(f"  FINISHED  raw {tm.get('raw_time', float('nan')):.2f} s, cones hit {i.get('cone_hits', '?')}, "
                              f"adjusted {tm.get('adjusted_time', float('nan')):.2f} s", flush=True)
                    else:
                        print(f"  FAILED: {reason} at {i.get('cumulative_progress', 0):.0f} m", flush=True)
                    break
            lap += 1; seed += 1
            print(f"  so far: {finished}/{lap} finished" + (f", mean adjusted {np.mean(times):.2f} s" if times else ""), flush=True)
            if not a.headless:
                time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        vec.close()
        print(f"\nstopped: {finished}/{lap} laps finished" + (f", mean adjusted {np.mean(times):.2f} s" if times else ""), flush=True)


if __name__ == "__main__":
    main()
