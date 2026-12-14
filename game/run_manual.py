"""Drive the racecar yourself in a Pygame window.

W/S throttle and brake, A/D steer (arrow keys work too), R starts a new race, closing the
window quits. Every race is recorded automatically.

Usage:
    python3 -m game.run_manual
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Optional

from game.data.recorder import TrajectoryRecorder, capture_context, capture_driver
from game.env.racecar_env import RacecarGymEnv
from game.env.timing import CircuitTimingSystem
from game.ui.keyboard_ctrl import KeyboardController


def print_banner() -> None:
    """Print welcome banner and control guide."""
    banner = """
================================================================================
                    PROJECT APEX - HIGH-FIDELITY RACING SIMULATOR
================================================================================
 Track: Dynamic cones and grip | Simulation Rate: 50 Hz
 Recording: Automatic | LiDAR: ALWAYS ON | BEV Inset: ALWAYS ON

 Interactive Controls:
    [W] / [UP]     : Throttle / Forward Drive
    [S] / [DOWN]   : Brake (Hold when stopped to Reverse)
    [A] / [LEFT]   : Steer Left
    [D] / [RIGHT]  : Steer Right
    [R]            : Reset at the start on a new dynamic track
    [Window close] : Exit Simulator
================================================================================
"""
    print(banner)


def print_episode_summary(
    episode_num: int,
    progress: float,
    total_len: float,
    max_speed_kmh: float,
    max_lat_accel_g: float,
    max_beta_deg: float,
    off_track_count: int,
    collision: bool,
    collision_type: Optional[str],
    cone_hits: int,
    lap_completed: bool,
    penalty_points: float,
    penalty_time: float,
    adjusted_time: float,
    cone_points: float,
    off_track_points: float,
) -> None:
    """Print formatted telemetry summary for an episode."""
    if lap_completed:
        status_str = "LAP COMPLETED"
    elif collision and collision_type == "barrier":
        status_str = "CRASH (BARRIER)"
    elif collision:
        status_str = f"COLLISION ({collision_type.upper()})"
    else:
        status_str = "FINISHED"

    adj_fmt = CircuitTimingSystem.format_time(adjusted_time)

    print("\n" + "-" * 60)
    print(f" EPISODE {episode_num} SUMMARY: [{status_str}]")
    print("-" * 60)
    print(f" Track Progress       : {progress:.1f} / {total_len:.1f} m ({(progress/total_len)*100:.1f}%)")
    print(f" Top Speed            : {max_speed_kmh:.1f} km/h ({max_speed_kmh/3.6:.1f} m/s)")
    print(f" Peak Lateral Accel   : {max_lat_accel_g:.2f} g")
    print(f" Max Sideslip Angle   : {max_beta_deg:.2f}°")
    print(f" Off-Track Steps      : {off_track_count} ({(off_track_count*0.02):.2f} s)")
    print(f" Cone Hits            : {cone_hits}")
    if collision:
        col_desc = "Outer Barrier (Lethal)" if collision_type == "barrier" else f"{collision_type} (Non-lethal)"
        print(f" Collision Type       : {col_desc}")
    print("-" * 60)
    print(" RACE TIMING & SCORING:")
    print(f" Penalty Points       : {penalty_points:.1f} pts (Cones: {cone_points:.1f} pts | Off-Track: {off_track_points:.1f} pts)")
    print(f" Time Penalty Added   : +{penalty_time:.2f} s")
    print(f" Final Adjusted Time  : {adj_fmt} ({adjusted_time:.2f} s)")
    print("-" * 60 + "\n")


def print_track_conditions(env: RacecarGymEnv, episode: int) -> None:
    """Print procedural dynamic track conditions to terminal."""
    s_start, s_end = env.surface_field.wet_s_range
    tarmac_mu = env.surface_field.tarmac_mu
    wet_mu = env.surface_field.wet_mu
    n_cones = len(env.obstacle_manager.obstacles)
    print(
        f">> [DYNAMIC TRACK] Episode {episode} Conditions:\n"
        f"   * Tarmac Grip    : mu = {tarmac_mu:.3f}\n"
        f"   * Wet Patch Zone : s = [{s_start:.1f}m - {s_end:.1f}m] (length {s_end - s_start:.1f}m, mu = {wet_mu:.3f})\n"
        f"   * Procedural Cones: {n_cones} cones with guaranteed passing corridors\n"
    )


def start_episode_recording(recorder: TrajectoryRecorder, env: RacecarGymEnv,
                            episode: int) -> str:
    """Begin an automatic recording for the newly sampled world."""
    name = f"manual_demo_ep{episode}_{time.time_ns()}"
    recorder.start(
        session_name=name,
        metadata={
            "track": "dynamic",
            "seed": env.seed_val,
            "episode": episode,
            "mode": "manual",
            "initial_snapshot": env.get_replay_snapshot(),
            "initial_context": capture_context(env),
        },
    )
    print(f">> [REC] Demonstration recording started: {name}\n")
    return name


def main() -> None:
    """Main interactive manual driving entrypoint."""
    parser = argparse.ArgumentParser(description="Project Apex Manual Racecar Driving")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Maximum simulation steps before timeout (default: 10000 = 200s)",
    )
    parser.add_argument(
        "--record-dir",
        type=str,
        default="data/demonstrations",
        help="Output directory for recorded demonstrations (default: data/demonstrations)",
    )
    args = parser.parse_args()

    print_banner()

    # The playable environment samples a new dynamic world on every reset.
    env = RacecarGymEnv(
        render_mode="human",
        max_steps=args.max_steps,
        dt=0.02,
    )


    # Initialize demonstration recorder
    recorder = TrajectoryRecorder(dt=env.dt, output_dir=args.record_dir)

    # Episode tracking statistics
    episode_count = 1

    # Initial reset
    obs, info = env.reset()
    observation_ready_ns = time.monotonic_ns()
    print_track_conditions(env, episode_count)

    controller = KeyboardController()
    max_speed_kmh = 0.0
    max_lat_accel_g = 0.0
    max_beta_deg = 0.0
    off_track_steps_total = 0
    cone_hits_total = 0

    start_episode_recording(recorder, env, episode_count)

    print(">> Simulation running at 50 Hz. Focus the Pygame window to drive!\n")

    running = True

    try:
        while running:
            # 1. Process keyboard and window events.
            input_poll_ns = time.monotonic_ns()
            controller.handle_events()

            if controller.quit_requested:
                print(">> Quit requested by user.")
                break

            if controller.reset_requested:
                if recorder.is_recording:
                    recorder.stop()
                episode_count += 1
                controller.reset()
                obs, info = env.reset()
                observation_ready_ns = time.monotonic_ns()
                print_track_conditions(env, episode_count)
                max_speed_kmh = max_lat_accel_g = max_beta_deg = 0.0
                off_track_steps_total = cone_hits_total = 0
                session_name = start_episode_recording(recorder, env, episode_count)
                print(f">> Race reset on a new dynamic track: {session_name}")
                continue

            # 2. Get explicit vehicle command preserving intent across physics boundary
            cmd = controller.get_command(
                dt=env.dt,
                v_x=env.model.state.v_x,
                v_y=env.model.state.v_y,
                omega=env.model.state.omega,
            )
            command_ready_ns = time.monotonic_ns()
            action = cmd.to_action()
            raw_keys = controller.get_raw_keys()

            # Set HUD state before env.step() triggers the human render.
            env._renderer.set_recording_state(recorder.is_recording, recorder.step_count)
            env._renderer.set_keys_pressed(raw_keys)

            # 3. Step Gymnasium environment with explicit command
            obs_before = obs
            driver = capture_driver(controller, env) if recorder.is_recording else None
            step_begin_ns = time.monotonic_ns()
            obs, terminated, truncated, info = env.step(cmd)
            step_end_ns = time.monotonic_ns()

            # Record demonstration step if active
            if recorder.is_recording:
                telem = env.model.latest_telemetry
                recorder.record_step(
                    keys=raw_keys,
                    action=action,
                    state=env.model.state,
                    frenet=env._latest_frenet,
                    telemetry=obs["telemetry"],
                    a_x=telem.a_x,
                    a_y=telem.a_y,
                    alpha_f=telem.alpha_f,
                    alpha_r=telem.alpha_r,
                    step_idx=env.step_count,
                    sim_time=env.step_count * env.dt,
                    command=cmd,
                    pre_state=env.last_transition["pre_state"],
                    post_state=env.last_transition["post_state"],
                    terminated=terminated,
                    truncated=truncated,
                    termination_reason=env.last_transition["termination_reason"],
                    integration_surface=env.last_transition["integration_surface"],
                    current_surface=env.last_transition["current_surface"],
                    collision_event=env.last_transition["collision"],
                    observation_before=obs_before,
                    observation_after=obs,
                    full={
                        "info": info, "driver": driver,
                        "timestamps": {
                            "observation_ready_ns": observation_ready_ns,
                            "input_poll_ns": input_poll_ns,
                            "command_ready_ns": command_ready_ns,
                            "step_begin_ns": step_begin_ns,
                            "step_end_ns": step_end_ns,
                            "wall_utc_ns": time.time_ns(),
                        },
                    },
                )

            observation_ready_ns = step_end_ns

            # 4. Track statistics
            speed_kmh = float(info["speed"]) * 3.6
            max_speed_kmh = max(max_speed_kmh, speed_kmh)
            lat_g = abs(env.model.latest_telemetry.a_y) / 9.81
            max_lat_accel_g = max(max_lat_accel_g, lat_g)
            beta_deg = abs(math.degrees(float(info["beta"])))
            max_beta_deg = max(max_beta_deg, beta_deg)
            cone_hits_total = int(info.get("cone_hits", 0))
            if info["off_track"]:
                off_track_steps_total += 1

            # 5. Check termination (collision, lap complete, timeout)
            if terminated or truncated:
                if recorder.is_recording:
                    npz_p, _ = recorder.stop()
                    print(f">> [REC] Demonstration saved on completion: {npz_p} ({recorder.step_count} steps)")

                timing = info["timing"]
                pen_points = float(timing["penalty_points"])
                pen_time = float(timing["penalty_time"])
                adj_time = float(timing["adjusted_time"])
                cone_pts = float(timing["cone_points"])
                off_pts = float(timing["off_track_points"])

                print_episode_summary(
                    episode_num=episode_count,
                    progress=env.cumulative_progress,
                    total_len=env.track.total_length,
                    max_speed_kmh=max_speed_kmh,
                    max_lat_accel_g=max_lat_accel_g,
                    max_beta_deg=max_beta_deg,
                    off_track_count=off_track_steps_total,
                    collision=info["collision"],
                    collision_type=info["collision_type"],
                    cone_hits=cone_hits_total,
                    lap_completed=info["lap_completed"],
                    penalty_points=pen_points,
                    penalty_time=pen_time,
                    adjusted_time=adj_time,
                    cone_points=cone_pts,
                    off_track_points=off_pts,
                )

                # Reset for next run
                episode_count += 1
                controller.reset()
                obs, info = env.reset()
                observation_ready_ns = time.monotonic_ns()
                print_track_conditions(env, episode_count)
                max_speed_kmh = 0.0
                max_lat_accel_g = 0.0
                max_beta_deg = 0.0
                off_track_steps_total = 0
                cone_hits_total = 0

                start_episode_recording(recorder, env, episode_count)

            # Human-mode renderer owns the single 50 Hz wall-clock limiter.

    except KeyboardInterrupt:
        print("\n>> Interrupted by user.")

    finally:
        try:
            if recorder.is_recording:
                npz_p, _ = recorder.stop()
                print(f">> [REC] Demonstration saved on exit: {npz_p} ({recorder.step_count} steps)")
        finally:
            env.close()
        print(">> Done.")


if __name__ == "__main__":
    main()
