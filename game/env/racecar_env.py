"""Gymnasium environment for the Apex racecar: dynamic bicycle model, sensors, cones and lap timing.

Observation: telemetry (16,), lidar ranges and categories (128,), bev (8, 96, 96), gear.
Action: [steering, longitudinal demand] in [-1, 1]; 50 Hz control with 500 Hz RK4 physics substeps.
"""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from game.dynamics.bicycle_model import (
    DynamicBicycleModel,
    VehicleCommand,
    VehicleState,
)
from game.dynamics.parameters import VehicleParameters
from game.env.obstacles import CollisionResult, Obstacle, ObstacleManager
from game.env.surface import SurfaceField, SurfaceProperties
from game.env.timing import CircuitTimingSystem
from game.env.track import FrenetPose, ReferenceTrack
from game.sensors.bev import BEVSensor
from game.sensors.lidar import LidarScan, LidarSensor
from game.sensors.telemetry import TelemetrySensor


class RacecarGymEnv(gym.Env):
    """High-fidelity Gymnasium environment for the Project Apex racecar."""

    metadata = {
        "render_modes": ["human"],
        "render_fps": 50,
    }

    def __init__(
        self,
        track: Optional[ReferenceTrack] = None,
        params: Optional[VehicleParameters] = None,
        render_mode: Optional[str] = None,
        max_steps: int = 2500,
        dt: float = 0.02,
        max_off_track_steps: int = 150,
        sensors: bool = True,
    ) -> None:
        """Construct the racecar Gymnasium simulation environment.

        Args:
            track: ReferenceTrack circuit geometry. If None, default circuit is used.
            params: Vehicle and tire dynamics parameters. If None, default is used.
            render_mode: 'human' or None.
            max_steps: Maximum episode steps before truncation (default 2500 = 50 s at 50 Hz).
            dt: Macro simulation and control step time in seconds (default 0.02 s = 50 Hz).
            max_off_track_steps: Consecutive off-track steps triggering truncation (default 150 = 3.0 s).
            sensors: If False, skip the lidar and the bird's-eye picture; the observation then holds
                fixed read-only zero arrays of the same shapes and dtypes (default True).
            Every reset randomizes surface grip, wet-patch location, and cones.
        """
        super().__init__()

        # Validate render_mode
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode: {render_mode}. Must be one of {self.metadata['render_modes']}"
            )
        self.render_mode = render_mode

        # Time step and physics substeps (50 Hz macro loop, 500 Hz micro loop)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.max_off_track_steps = int(max_off_track_steps)
        self.sensors = bool(sensors)

        # Vehicle parameters and simulation components
        self.params = params if params is not None else VehicleParameters()
        self.track = track if track is not None else ReferenceTrack()
        self.surface_field = SurfaceField(self.track)

        self.scenario_name = "dynamic"
        self.seed_val = 0
        self.obstacle_manager = ObstacleManager(self.track)

        # Dynamic vehicle model with 500 Hz internal RK4 integration
        self.model = DynamicBicycleModel(params=self.params)

        # Sensors
        self.telemetry_sensor = TelemetrySensor(self.track)
        self.lidar_sensor = LidarSensor(self.track)
        self.bev_sensor = BEVSensor(self.track, self.surface_field)

        # Fixed zero sensor outputs used when sensors are off (read-only so no caller can alter them).
        self._zero_lidar_ranges = np.zeros(128, dtype=np.float32)
        self._zero_lidar_categories = np.zeros(128, dtype=np.int32)
        self._zero_bev = np.zeros((8, 96, 96), dtype=np.float32)
        for _zero in (self._zero_lidar_ranges, self._zero_lidar_categories, self._zero_bev):
            _zero.setflags(write=False)

        # Circuit Timing and Points Penalty System
        self.timing = CircuitTimingSystem()

        # Observation and Action spaces
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Dict({
            "telemetry": spaces.Box(
                low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32
            ),
            "lidar_ranges": spaces.Box(
                low=0.0, high=1.0, shape=(128,), dtype=np.float32
            ),
            "lidar_categories": spaces.Box(
                low=0, high=3, shape=(128,), dtype=np.int32
            ),
            "bev": spaces.Box(
                low=-np.inf, high=np.inf, shape=(8, 96, 96), dtype=np.float32
            ),
            "gear": spaces.Discrete(2),
        })

        # Internal episode state variables
        self.step_count: int = 0
        self.s_prev: float = 0.0
        self.ey_prev: float = 0.0
        self.cumulative_progress: float = 0.0
        self.prev_action: np.ndarray = np.zeros(2, dtype=np.float32)
        self.off_track_steps: int = 0
        self.lap_completed: bool = False
        self.cone_hits: int = 0

        # Latest cache for sensor rendering
        self._latest_lidar: Optional[LidarScan] = None
        self._latest_bev: Optional[np.ndarray] = None
        self._latest_collision: Optional[CollisionResult] = None
        self._latest_surface: Optional[SurfaceProperties] = None
        self._latest_frenet: Optional[FrenetPose] = None
        self.last_transition: Dict[str, Any] = {}

        # Lazy-loaded Pygame renderer
        self._renderer: Optional[Any] = None

    def _configure_world(self, rng: np.random.RandomState) -> None:
        """Sample a fresh playable world for every episode."""
        self.surface_field.randomize(rng)
        if self.sensors:  # the picture's world map is only needed when the picture is drawn
            self.bev_sensor.update_surface_field(self.surface_field)
        self.obstacle_manager.load_dynamic_cones(rng=rng)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment to start a new episode.

        Args:
            seed: Optional integer seed for reproducible random generation.
            options: Optional dict, options={'ey': float} sets the starting lateral
                offset from the centerline in meters (default 0.0).

        Returns:
            Tuple of (initial_observation, info_dictionary).
        """
        super().reset(seed=seed)
        opts = options or {}
        sub_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.seed_val = sub_seed
        self._configure_world(np.random.RandomState(sub_seed))

        # Initial vehicle pose: start line at s=0, at rest
        ey_init = float(opts.get("ey", 0.0))
        return self.place(0.0, ey_init)

    def place(
        self,
        s: float,
        ey: float = 0.0,
        epsi: float = 0.0,
        v: float = 0.0,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Put the car at a chosen point of the current world and start a fresh episode there.

        The world is not redrawn: cones, wet patch and grip stay as they are (a cone already
        knocked over stays knocked over). Every per-episode tracker is reset, so progress and
        the lap count start from this point.

        Args:
            s: Arc length along the centerline (m), wrapped to the lap.
            ey: Lateral offset from the centerline (m), positive to the left.
            epsi: Heading relative to the centerline direction (rad).
            v: Forward speed v_x (m/s), must be >= 0.

        Returns:
            Tuple of (observation, info_dictionary), the same as reset().
        """
        s, ey, epsi, v = float(s), float(ey), float(epsi), float(v)
        if not all(math.isfinite(value) for value in (s, ey, epsi, v)) or v < 0.0:
            raise ValueError(f"place needs finite s, ey, epsi and v >= 0, got {(s, ey, epsi, v)}")

        x, y, psi = self.track.to_cartesian(s, ey, epsi)
        self.model.reset(x=x, y=y, psi=psi, v_x=v)

        state = self.model.get_state()
        telemetry = self.model.latest_telemetry
        frenet_pose = self.track.project(state.x, state.y, state.psi, s_guess=s)
        surf_props = self.surface_field.query(frenet_pose.s, frenet_pose.e_y)

        # Initial telemetry frame
        self.telemetry_sensor.reset(
            state=state,
            telemetry=telemetry,
        )

        # Reset episode trackers
        self.step_count = 0
        self.s_prev = frenet_pose.s
        self.ey_prev = frenet_pose.e_y
        self.cumulative_progress = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.off_track_steps = 0
        self.lap_completed = False
        self.cone_hits = 0
        self.last_transition = {}
        self.timing.reset()

        # Run sensors for initial observation
        lidar_ranges, lidar_categories, bev = self._sense(state)
        telem_vec = self.telemetry_sensor.get_current()

        self._latest_collision = CollisionResult(collided=False)
        self._latest_surface = surf_props
        self._latest_frenet = frenet_pose

        obs = {
            "telemetry": telem_vec,
            "lidar_ranges": lidar_ranges,
            "lidar_categories": lidar_categories,
            "bev": bev,
            "gear": np.int64(0),
        }

        info = {
            "environment": {
                "dynamic": self.scenario_name == "dynamic",
                "tarmac_mu": float(self.surface_field.tarmac_mu),
                "wet_s_range": self.surface_field.wet_s_range,
            },
        }

        if self.render_mode == "human":
            self.render()

        return obs, info

    def _sense(self, state: VehicleState) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run lidar and the bird's-eye picture (or return the fixed zeros when sensors are off).

        Returns:
            Tuple of (lidar_ranges float32 (128,), lidar_categories int32 (128,), bev float32 (8, 96, 96)).
        """
        if not self.sensors:
            self._latest_lidar = None
            self._latest_bev = None
            return self._zero_lidar_ranges, self._zero_lidar_categories, self._zero_bev
        lidar_scan = self.lidar_sensor.step(state, self.obstacle_manager)
        bev_tensor = self.bev_sensor.step(state, self.obstacle_manager)
        self._latest_lidar = lidar_scan
        self._latest_bev = bev_tensor
        return (
            lidar_scan.normalized_ranges.astype(np.float32),
            lidar_scan.hit_categories.astype(np.int32),
            bev_tensor.astype(np.float32),
        )

    def _apply_cone_impulse(
        self,
        state: VehicleState,
        collision: CollisionResult,
    ) -> Dict[str, Any]:
        """Apply a passive rigid-body impulse for one fresh cone contact."""
        obstacle = collision.hit_obstacle

        contact = np.asarray(collision.details["contact_point"], dtype=np.float64)
        normal = np.asarray(collision.details["contact_normal"], dtype=np.float64)
        normal_norm = float(np.linalg.norm(normal))
        normal /= normal_norm

        c, s = math.cos(state.psi), math.sin(state.psi)
        vehicle_velocity = np.array(
            [c * state.v_x - s * state.v_y, s * state.v_x + c * state.v_y],
            dtype=np.float64,
        )
        lever = contact - np.array([state.x, state.y], dtype=np.float64)
        contact_velocity = vehicle_velocity + state.omega * np.array([-lever[1], lever[0]])
        obstacle_velocity = np.asarray(obstacle.vel, dtype=np.float64)
        relative_normal_speed = float(np.dot(contact_velocity - obstacle_velocity, normal))

        cone_mass = 2.0
        restitution = 0.10
        lever_cross_normal = float(lever[0] * normal[1] - lever[1] * normal[0])
        denominator = (
            1.0 / self.params.mass
            + lever_cross_normal * lever_cross_normal / self.params.Iz
            + 1.0 / cone_mass
        )
        impulse = 0.0
        if relative_normal_speed < 0.0:
            impulse = -(1.0 + restitution) * relative_normal_speed / denominator
            vehicle_velocity += (impulse / self.params.mass) * normal
            state.omega += impulse * lever_cross_normal / self.params.Iz
            state.v_x = c * vehicle_velocity[0] + s * vehicle_velocity[1]
            state.v_y = -s * vehicle_velocity[0] + c * vehicle_velocity[1]
            obstacle_velocity -= (impulse / cone_mass) * normal

        obstacle.is_dislodged = True
        obstacle.knock_vel = (float(obstacle_velocity[0]), float(obstacle_velocity[1]))
        if np.linalg.norm(obstacle_velocity) > 1e-12:
            obstacle.knock_angle = math.atan2(obstacle_velocity[1], obstacle_velocity[0])
        return {"applied": impulse > 0.0, "impulse": float(impulse)}

    def get_replay_snapshot(self) -> Dict[str, Any]:
        """Return compact deterministic state needed to reconstruct observations."""
        surface = self.surface_field
        return {
            "dt": self.dt,
            "max_steps": self.max_steps,
            "max_off_track_steps": self.max_off_track_steps,
            "scenario": self.scenario_name,
            "vehicle_parameters": asdict(self.params),
            "track": {
                "waypoints": self.track._waypoints.tolist(),
                "width": self.track.width,
                "kerb_width": self.track.kerb_width,
                "nominal_barrier_dist": self.track.nominal_barrier_dist,
                "total_length": self.track.total_length,
            },
            "vehicle_state": self.model.get_state_array().tolist(),
            "gear": self.model.gear,
            "episode": {
                "step_count": self.step_count,
                "s_prev": self.s_prev,
                "ey_prev": self.ey_prev,
                "cumulative_progress": self.cumulative_progress,
                "prev_action": self.prev_action.tolist(),
                "off_track_steps": self.off_track_steps,
                "cone_hits": self.cone_hits,
                "lap_completed": self.lap_completed,
            },
            "surface_config": {
                "wet_s_range": list(surface.wet_s_range),
                "sand_s_range": list(surface.sand_s_range),
                "tarmac_mu": surface.tarmac_mu,
                "wet_mu": surface.wet_mu,
                "kerb_mu": surface.kerb_mu,
                "grass_mu": surface.grass_mu,
                "sand_mu": surface.sand_mu,
                "kerb_drag": surface.kerb_drag,
                "offtrack_drag": surface.offtrack_drag,
                "kerb_width": surface.kerb_width,
            },
            "obstacles": [asdict(obstacle) for obstacle in self.obstacle_manager.obstacles],
        }

    def restore_replay_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Restore a recorder snapshot and regenerate its current observation."""
        if not math.isclose(float(snapshot["dt"]), self.dt, abs_tol=1e-12):
            raise ValueError("Snapshot dt does not match environment dt")
        if not math.isclose(float(snapshot["track"]["total_length"]), self.track.total_length, abs_tol=1e-9):
            raise ValueError("Reconstructed track does not match snapshot geometry")
        self.model.set_state(snapshot["vehicle_state"])
        self.model.gear = str(snapshot["gear"])

        surface_config = snapshot["surface_config"]
        for name, value in surface_config.items():
            if name in {"wet_s_range", "sand_s_range"}:
                value = tuple(value)
            setattr(self.surface_field, name, value)
        if self.sensors:
            self.bev_sensor.update_surface_field(self.surface_field)

        self.obstacle_manager.obstacles = [
            Obstacle(**{k: v for k, v in item.items() if k in Obstacle.__dataclass_fields__})
            for item in snapshot["obstacles"]
        ]
        episode = snapshot["episode"]
        self.step_count = int(episode["step_count"])
        self.s_prev = float(episode["s_prev"])
        self.ey_prev = float(episode["ey_prev"])
        self.cumulative_progress = float(episode["cumulative_progress"])
        self.prev_action = np.asarray(episode["prev_action"], dtype=np.float32)
        self.off_track_steps = int(episode["off_track_steps"])
        self.cone_hits = int(episode["cone_hits"])
        self.lap_completed = bool(episode["lap_completed"])

        state = self.model.get_state()
        self.telemetry_sensor.reset(
            state=state,
            telemetry=self.model.latest_telemetry,
        )

        frenet = self.track.project(state.x, state.y, state.psi, s_guess=self.s_prev)
        surface = self.surface_field.query(frenet.s, frenet.e_y)
        lidar_ranges, lidar_categories, bev = self._sense(state)
        self._latest_frenet = frenet
        self._latest_surface = surface
        return {
            "telemetry": self.telemetry_sensor.get_current(),
            "lidar_ranges": lidar_ranges,
            "lidar_categories": lidar_categories,
            "bev": bev,
            "gear": np.int64({"D": 0, "R": 1}[self.model.gear]),
        }

    def step(
        self,
        action: Union[Sequence[float], np.ndarray, VehicleCommand],
    ) -> Tuple[Dict[str, np.ndarray], bool, bool, Dict[str, Any]]:
        """Advance simulation by one macro step (dt = 0.02s).

        Executes 10 internal RK4 physics substeps at 500 Hz.

        Args:
            action: VehicleCommand or 2-element action [delta_cmd, u_long] in [-1, 1].

        Returns:
            Tuple of (obs, terminated, truncated, info).
        """
        if isinstance(action, VehicleCommand):
            cmd = action
            act = cmd.to_action()
        else:
            raw_action = np.asarray(action, dtype=np.float64)
            if raw_action.shape != (2,) or not np.isfinite(raw_action).all():
                raise ValueError(f"action must be a finite 2-vector, got {action}")
            act = np.clip(raw_action, -1.0, 1.0).astype(np.float32)
            cmd = VehicleCommand.from_gym_action(act, self.model.gear)

        # 1. Capture the causal pre-state and surface used for integration.
        pre_state = self.model.get_state()
        integration_surface = self.surface_field.query(self.s_prev, self.ey_prev)

        # 2. Step dynamic bicycle model with 10 RK4 substeps (dt_sub = 0.002 s = 500 Hz)
        next_state, telemetry = self.model.step(
            cmd,
            dt=self.dt,
            mu=integration_surface.mu,
            extra_drag=integration_surface.extra_drag,
        )

        # 3. Step dynamic obstacles
        self.obstacle_manager.step(self.dt)

        # 4. Fast Frenet projection with warm-start
        frenet_pose = self.track.project(
            next_state.x, next_state.y, next_state.psi, s_guess=self.s_prev
        )

        # 5. Collision detection (obstacles and outer runoff barriers)
        collision_res = self.obstacle_manager.check_collision(
            next_state, self.params, frenet_pose=frenet_pose
        )
        is_collision = collision_res.collided
        is_barrier_collision = collision_res.collided and collision_res.is_lethal

        impulse_event: Dict[str, Any] = {"applied": False, "impulse": 0.0}
        if collision_res.collided and not collision_res.is_lethal:
            obstacle = collision_res.hit_obstacle
            if obstacle is not None and not obstacle.is_dislodged:
                impulse_event = self._apply_cone_impulse(next_state, collision_res)
                self.model.set_state(next_state)
                self.cone_hits += 1

        # Collision impulses are discontinuities. Refresh continuous force
        # telemetry at the authoritative post-impact state and retain the
        # impulse separately in info/recording.
        if impulse_event["applied"]:
            telemetry = self.model.evaluate_telemetry(
                cmd,
                mu=integration_surface.mu,
                extra_drag=integration_surface.extra_drag,
            )
            next_state = self.model.get_state()

        # 6. Compute curvilinear track progress ds, handling periodic wrapping
        total_len = self.track.total_length
        ds = frenet_pose.s - self.s_prev
        if ds < -0.5 * total_len:
            ds += total_len
        elif ds > 0.5 * total_len:
            ds -= total_len

        self.cumulative_progress += ds
        self.s_prev = frenet_pose.s
        self.ey_prev = frenet_pose.e_y

        current_surface = self.surface_field.query(frenet_pose.s, frenet_pose.e_y)

        # 7. Off-track check
        half_w = self.track.half_width
        is_off_track = abs(frenet_pose.e_y) > (half_w + self.track.kerb_width)
        if is_off_track:
            self.off_track_steps += 1
        else:
            self.off_track_steps = 0

        # Circuit Lap Timing and Points Penalty System
        is_active = bool(
            abs(cmd.throttle) > 1e-3
            or abs(cmd.brake) > 1e-3
            or abs(cmd.steering) > 1e-3
            or next_state.speed > 0.1
        )
        timing_state = self.timing.step(
            dt=self.dt,
            is_off_track=is_off_track,
            cone_hits=self.cone_hits,
            cumulative_progress=self.cumulative_progress,
            total_length=total_len,
            is_active_input=is_active,
        )

        # 9. Determine termination & truncation
        # terminated: lethal barrier collision or full lap completed (cumulative progress >= S_max)
        lap_completed = bool(self.cumulative_progress >= total_len)
        self.lap_completed = lap_completed
        terminated = bool(is_barrier_collision or lap_completed)

        # truncated: step limit reached or severe off-track timeout
        self.step_count += 1
        severe_off_track = (self.off_track_steps >= self.max_off_track_steps) or (
            abs(frenet_pose.e_y) > 25.0
        )
        truncated = bool((self.step_count >= self.max_steps) or severe_off_track)

        # 10. Update sensors and construct observation dict
        delta_dot = (next_state.delta - pre_state.delta) / self.dt
        telem_vec = self.telemetry_sensor.step(
            next_state,
            telemetry=telemetry,
            delta_dot=delta_dot,
            prev_u_long=float(act[1]),
            frenet_pose=frenet_pose,
        )

        lidar_ranges, lidar_categories, bev = self._sense(next_state)

        # Store action for next step difference calculation
        self.prev_action = act.copy()

        # Cache latest states for renderer
        self._latest_collision = collision_res
        self._latest_surface = current_surface
        self._latest_frenet = frenet_pose

        obs = {
            "telemetry": telem_vec,
            "lidar_ranges": lidar_ranges,
            "lidar_categories": lidar_categories,
            "bev": bev,
            "gear": np.int64({"D": 0, "R": 1}[cmd.gear]),
        }

        info = {
            "step": self.step_count,
            "e_y": frenet_pose.e_y,
            "speed": next_state.speed,
            "beta": next_state.beta,
            "cone_hits": self.cone_hits,
            "collision": is_collision,
            "collision_lethal": is_barrier_collision,
            "collision_type": collision_res.obstacle_type,
            "off_track": is_off_track,
            "lap_completed": lap_completed,
            "timing": {
                "raw_time": timing_state.raw_time,
                "penalty_points": timing_state.total_points,
                "cone_points": timing_state.cone_points,
                "off_track_points": timing_state.off_track_points,
                "penalty_time": timing_state.penalty_time,
                "adjusted_time": timing_state.adjusted_time,
            },
        }

        self.last_transition = {
            "pre_state": pre_state.to_numpy(),
            "post_state": next_state.to_numpy(),
            "integration_surface": {
                "type": integration_surface.surface_type.value,
                "mu": integration_surface.mu,
                "extra_drag": integration_surface.extra_drag,
            },
            "current_surface": {
                "type": current_surface.surface_type.value,
                "mu": current_surface.mu,
                "extra_drag": current_surface.extra_drag,
            },
            "collision": {
                "collided": is_collision,
                "lethal": is_barrier_collision,
                "type": collision_res.obstacle_type,
                "id": collision_res.obstacle_id,
                "impulse": impulse_event,
            },
            "termination_reason": (
                "barrier" if is_barrier_collision else
                "lap" if lap_completed else
                "step_limit" if self.step_count >= self.max_steps else
                "off_track" if severe_off_track else ""
            ),
        }

        if self.render_mode == "human":
            self.render()

        return obs, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """Draw the current frame when render_mode is 'human'."""
        if self.render_mode is None:
            return None

        # Lazy initialize renderer to prevent Pygame window popup in headless tests
        if self._renderer is None:
            from game.ui.renderer import RacecarRenderer

            self._renderer = RacecarRenderer(
                track=self.track,
            )

        return self._renderer.render(self)

    def close(self) -> None:
        """Cleanly close Pygame renderer resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
