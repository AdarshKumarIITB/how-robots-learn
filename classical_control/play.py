"""Show the verified fixed-road classical-control lap.

Usage: python3 -m classical_control.play
"""
import time
import numpy as np
import pygame

from classical_control.fixed_road import ACTIONS_PATH, DT, SEED, FrozenRoadEnv


def main() -> None:
    actions = np.load(ACTIONS_PATH).astype(np.float32)
    assert actions.ndim == 2 and actions.shape[1] == 2, actions.shape
    n = actions.shape[0]
    print(f"loaded {ACTIONS_PATH}: shape={actions.shape} seed={SEED} dt={DT}", flush=True)

    # This fixed world exists only for the classical-control demonstration.
    env = FrozenRoadEnv(render_mode="human", max_steps=n + 10, dt=DT)
    env.reset(seed=SEED)

    t0 = time.time()
    for i in range(n):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                print(f"quit at step {i}/{n} adjusted={env.timing.adjusted_time:.2f}s", flush=True)
                env.close()
                return
        _, terminated, truncated, _ = env.step(actions[i])
        # env.step auto-renders in human mode (clock.tick(50) inside renderer)
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(
                f"step {i + 1}/{n} adjusted={env.timing.adjusted_time:.2f}s "
                f"done={terminated or truncated}",
                flush=True,
            )
        if terminated or truncated:
            print(f"episode ended at step {i + 1}/{n} adjusted={env.timing.adjusted_time:.2f}s", flush=True)
            break
    actual_steps = i + 1
    print(f"replay done: {actual_steps} steps, adjusted={env.timing.adjusted_time:.2f}s, wall={time.time() - t0:.1f}s", flush=True)

    # Hold window briefly so the final frame is visible.
    t_end = time.time()
    while time.time() - t_end < 3.0:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                return
        env.render()
    env.close()


if __name__ == "__main__":
    main()
