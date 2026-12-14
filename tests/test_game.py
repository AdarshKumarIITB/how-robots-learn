"""Focused checks for the playable game and its fixed-road exhibit."""

import json
import sys
import numpy as np
import pygame

import game.run_manual as manual
from classical_control.fixed_road import ACTIONS_PATH, SEED, FrozenRoadEnv
from classical_control.proof import replay
from game.data.recorder import TrajectoryRecorder
from game.dynamics.bicycle_model import VehicleCommand
from game.env.obstacles import generate_dynamic_cones
from game.env.racecar_env import RacecarGymEnv
from game.env.surface import SurfaceField
from game.env.track import ReferenceTrack
from game.env.timing import CircuitTimingSystem
from game.ui.keyboard_ctrl import KeyboardController


def test_each_game_reset_has_a_dynamic_world() -> None:
    env = RacecarGymEnv()
    try:
        _, first = env.reset(seed=11)
        cones = [tuple(obstacle.pos) for obstacle in env.obstacle_manager.obstacles]
        _, second = env.reset(seed=12)
        next_cones = [tuple(obstacle.pos) for obstacle in env.obstacle_manager.obstacles]
        assert first["environment"]["dynamic"]
        assert second["environment"]["dynamic"]
        assert cones != next_cones
        assert first["environment"]["wet_s_range"] != second["environment"]["wet_s_range"]
        assert 0.90 <= first["environment"]["tarmac_mu"] <= 1.05
        assert 0.90 <= second["environment"]["tarmac_mu"] <= 1.05
    finally:
        env.close()


def test_dynamic_cones_leave_a_drivable_corridor() -> None:
    track = ReferenceTrack()
    for seed in range(20):
        cones = generate_dynamic_cones(track, np.random.RandomState(seed))
        assert 9 <= len(cones) <= 13
        positions = [track.project(*cone.pos).s for cone in cones]
        assert all(55.0 < s < 810.0 for s in positions)
        assert all(b - a >= 14.0 for a, b in zip(positions, positions[1:]))
        assert all(abs(track.project(*cone.pos).e_y) <= 2.2 + 1e-3 for cone in cones)


def test_track_coordinates_and_wet_surface() -> None:
    track = ReferenceTrack()
    for s in (100.0, 300.0, 600.0):
        x, y, psi = track.to_cartesian(s, 1.2)
        projected = track.project(x, y, psi)
        assert abs(projected.s - s) < 0.1
        assert abs(projected.e_y - 1.2) < 0.1
    surface = SurfaceField(track)
    dry = surface.query(100.0, 0.0)
    wet = surface.query(450.0, 0.0)
    assert wet.mu < dry.mu


def test_game_observations_include_live_sensors() -> None:
    env = RacecarGymEnv()
    try:
        initial, _ = env.reset(seed=31)
        following, _, _, _ = env.step(VehicleCommand(throttle=1.0))
        for observation in (initial, following):
            assert observation["bev"].shape == (8, 96, 96)
            assert observation["lidar_ranges"].shape == (128,)
            assert observation["telemetry"].shape == (16,)
            assert np.isfinite(observation["telemetry"]).all()
    finally:
        env.close()


def test_four_driving_keys_and_r_event_handling(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    try:
        controller = KeyboardController()
        for key in (pygame.K_w, pygame.K_r):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
        controller.handle_events()
        assert controller.get_raw_keys() == {"w": True, "s": False, "a": False, "d": False}
        assert controller.reset_requested
        assert not controller.quit_requested
        controller.handle_events()
        assert not controller.reset_requested
        controller.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        controller.process_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_w))
        assert controller.get_raw_keys()["w"]
        controller.process_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        assert not any(controller.get_raw_keys().values())
    finally:
        pygame.quit()


def test_s_reverses_only_from_a_stop() -> None:
    controller = KeyboardController()
    controller.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s))
    command = controller.get_command(v_x=0.0)
    assert command.gear == "R" and command.throttle > 0.0
    controller.reset()
    controller.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s))
    command = controller.get_command(v_x=5.0)
    assert command.gear == "D" and command.brake > 0.0


def test_braking_overrides_drive_and_slows_the_car() -> None:
    command = VehicleCommand(throttle=1.0, brake=1.0)
    assert command.throttle == 0.0 and command.brake == 1.0
    env = RacecarGymEnv()
    try:
        env.reset(seed=23)
        for _ in range(80):
            env.step(VehicleCommand(throttle=1.0))
        speed_before = env.model.state.speed
        for _ in range(60):
            env.step(VehicleCommand(brake=1.0))
        assert speed_before > 0.0
        assert 0.0 <= env.model.state.speed < speed_before
    finally:
        env.close()


def test_r_resets_the_playable_race_and_starts_a_new_archive(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    class AutoController(KeyboardController):
        def __init__(self):
            super().__init__()
            self.ticks = 0

        def handle_events(self):
            super().handle_events()
            self.ticks += 1
            if self.ticks == 2:
                self.reset_requested = True
            if self.ticks == 4:
                self.quit_requested = True

    monkeypatch.setattr(manual, "KeyboardController", AutoController)
    monkeypatch.setattr(sys, "argv", ["run_manual", "--record-dir", str(tmp_path), "--max-steps", "10"])
    manual.main()
    metadata = [json.loads(path.read_text()) for path in sorted(tmp_path.glob("*_meta.json"))]
    assert len(metadata) == 2
    assert all(item["step_count"] > 0 for item in metadata)
    assert all(item["metadata"]["initial_snapshot"]["scenario"] == "dynamic" for item in metadata)
    assert metadata[0]["metadata"]["seed"] != metadata[1]["metadata"]["seed"]
    for archive in tmp_path.glob("*.npz"):
        data, saved = TrajectoryRecorder.load(archive)
        assert saved["schema_version"] == 4
        assert data["keys_pressed"].shape[1] == 4
        assert data["commands"].shape[1] == 4
        assert TrajectoryRecorder.replay(archive)["exact"]


def test_classical_control_exhibit_still_completes_strict_clean_lap() -> None:
    actions = np.asarray(np.load(ACTIONS_PATH), dtype=np.float32)
    result = replay(actions)
    assert result["strict_clean"]
    assert np.isclose(result["seconds"], 40.92)
    assert result["action_hash"].startswith("c4225181")
    assert result["telemetry_hash"].startswith("9a727b16")


def test_adjusted_time_includes_cones_and_fixed_road_off_track() -> None:
    timing = CircuitTimingSystem()
    state = timing.step(
        dt=0.02, is_off_track=False, cone_hits=1,
        cumulative_progress=0.0, total_length=100.0, is_active_input=True,
    )
    assert np.isclose(state.penalty_time, 3.0)
    assert np.isclose(state.adjusted_time, state.raw_time + 3.0)

    env = FrozenRoadEnv()
    try:
        env.reset(seed=SEED, options={"ey": 6.0})
        _, _, _, info = env.step(VehicleCommand(throttle=0.1))
        assert info["off_track"]
        assert np.isclose(info["timing"]["penalty_time"], 0.02)
        assert np.isclose(
            info["timing"]["adjusted_time"],
            info["timing"]["raw_time"] + info["timing"]["penalty_time"],
        )
    finally:
        env.close()
