"""Connect the original Apex environment to the browser's Canvas 2D view."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from game.dynamics.bicycle_model import VehicleCommand
from game.env.racecar_env import RacecarGymEnv
from game.env.surface import SurfaceType

SCHEMA_VERSION = 1
SETTINGS = {"dt": 0.02, "max_steps": 10000, "max_off_track_steps": 150}


def make_environment(*, sensors=False):
    return RacecarGymEnv(render_mode=None, sensors=sensors, **SETTINGS)


def lap_result(env, info, reason):
    timing = info["timing"]
    return {
        "finished": reason == "lap",
        "reason": reason,
        "adjusted_time": timing["adjusted_time"],
        "raw_time": timing["raw_time"],
        "cones_hit": info["cone_hits"],
        "off_track_seconds": timing["off_track_points"] / env.timing.config.points_per_off_track_second,
    }


def track_geometry(env):
    track = env.track
    distance = np.linspace(0.0, track.total_length, 1500, endpoint=False)
    center = np.column_stack((track._cs_x(distance), track._cs_y(distance)))
    dx, dy = track._cs_x(distance, 1), track._cs_y(distance, 1)
    length = np.hypot(dx, dy)
    normal = np.column_stack((-dy / length, dx / length))
    edge = normal * track.half_width
    kerb = normal * (track.half_width + track.kerb_width)

    sand_start, sand_end = env.surface_field.sand_s_range
    in_sand = (distance >= sand_start) & (distance <= sand_end)
    def offset_right(offset):
        return center[in_sand] - normal[in_sand] * offset

    dx2, dy2 = track._cs_x(distance, 2), track._cs_y(distance, 2)
    curvature = (dx * dy2 - dy * dx2) / length**3
    sand_width = np.minimum(track.nominal_barrier_dist, 0.75 / np.maximum(-curvature[in_sand], 1e-4))
    sand_inner = offset_right(track.half_width + track.kerb_width)
    sand_outer = offset_right(sand_width[:, None])
    return {
        "center": center.tolist(),
        "left": (center + edge).tolist(),
        "right": (center - edge).tolist(),
        "kerb_left": (center + kerb).tolist(),
        "kerb_right": (center - kerb).tolist(),
        "sample_interval": track.total_length / len(distance),
        "barriers": [track._barrier_left_poly.tolist(), track._barrier_right_poly.tolist()],
        "sand": np.vstack((sand_inner, sand_outer[::-1])).tolist(),
        "car_size": [env.params.length, env.params.width],
        "axles": [env.params.lf, env.params.lr],
    }


def scripted_command(env):
    """Follow the centerline at a modest speed for automated play checks."""
    car = env.model.state
    point = env.track.get_point(env.s_prev + 5.0 + 0.4 * car.speed)
    dx, dy = point.x - car.x, point.y - car.y
    lateral = -math.sin(car.psi) * dx + math.cos(car.psi) * dy
    steer = math.atan2(2 * 2.60 * lateral, dx * dx + dy * dy) / 0.4189
    demand = (11.0 - car.v_x) * 0.4
    return VehicleCommand(
        steering=max(-1.0, min(1.0, steer)),
        throttle=max(0.0, min(1.0, demand)),
        brake=max(0.0, min(1.0, -demand)),
        gear="D",
    )


class BrowserGame:
    def __init__(self):
        from game.ui.keyboard_ctrl import KeyboardController

        self.env = make_environment()
        self.controller = KeyboardController()
        self.version = Path(__file__).with_name("apex-version.txt").read_text().strip()
        self.reason = ""
        self.info = None

    def track(self):
        return json.dumps(track_geometry(self.env))

    def reset(self, seed):
        self.env.reset(seed=seed)
        self.controller.reset()
        self.seed = seed
        self.commands = []
        self.info = None
        self.reason = ""
        return json.dumps(self.env.surface_field.wet_s_range)

    def step(self, key_mask, autodrive):
        state = self.env.model.state
        if autodrive:
            command = scripted_command(self.env)
        else:
            for bit, key in enumerate("wsad"):
                self.controller.keys_down[key] = bool(key_mask & (1 << bit))
            command = self.controller.get_command(self.env.dt, state.v_x, state.v_y, state.omega)
        self.commands.append([command.steering, command.throttle, command.brake, command.gear])
        _, terminated, truncated, self.info = self.env.step(command)
        if terminated or truncated:
            self.reason = self.env.last_transition["termination_reason"]
        return bool(self.reason)

    def frame(self):
        state = self.env.model.state
        surface_type = self.env._latest_surface.surface_type
        off_track = surface_type in (SurfaceType.GRASS, SurfaceType.SAND)
        surface = "off-track" if off_track else "wet" if surface_type == SurfaceType.WET_PATCH else "dry"
        progress = self.env.cumulative_progress / self.env.track.total_length
        return json.dumps({
            "car": [state.x, state.y, state.psi, state.delta],
            "gear": self.env.model.gear,
            "speed_kmh": state.speed * 3.6,
            "adjusted_time": self.env.timing.adjusted_time,
            "penalty_time": self.env.timing.penalty_time,
            "cones_hit": self.env.cone_hits,
            "progress": max(0.0, min(1.0, progress)),
            "surface": surface,
            "off_track": off_track,
            "off_track_seconds": self.env.timing.off_track_points / self.env.timing.config.points_per_off_track_second,
            "cones": [
                [*cone.pos, cone.radius, cone.is_dislodged, cone.knock_angle]
                for cone in self.env.obstacle_manager.obstacles
            ],
        })

    def record(self):
        # R saves a started attempt, while a reset before driving leaves the previous record available.
        if not self.reason and not self.env.timing.has_started:
            return ""
        return json.dumps({
            "schema_version": SCHEMA_VERSION,
            "game_version": self.version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seed": self.seed,
            "world_seed": self.env.seed_val,
            "settings": SETTINGS,
            "commands": self.commands,
            "result": lap_result(self.env, self.info, self.reason or "restart"),
            "final_state": self.env.model.get_state_array().tolist(),
        }, separators=(",", ":"))
