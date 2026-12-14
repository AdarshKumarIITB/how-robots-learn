"""2D Pygame renderer for Project Apex.

Draws the track (tarmac, kerbs, sand, wet patch, barriers), the cones and the car,
seen by a camera that follows the car. On top of that it draws the LiDAR rays, a
bird's-eye (BEV) inset, a telemetry card with key boxes, a G-meter, the lap timer
ribbon with penalty popups, and a REC badge while a race is being recorded.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pygame

from game.dynamics.bicycle_model import VehicleState
from game.env.obstacles import ObstacleManager
from game.env.surface import SurfaceType
from game.env.timing import CircuitTimingSystem
from game.env.track import ReferenceTrack
from game.sensors.lidar import LidarScan


# Color Palette Definitions (RGB)
COLOR_GRASS = (34, 82, 44)
COLOR_TARMAC = (38, 42, 48)
COLOR_CENTERLINE = (235, 235, 235)
COLOR_KERB_RED = (220, 38, 38)
COLOR_KERB_WHITE = (245, 245, 245)
COLOR_SAND = (218, 185, 107)
COLOR_WET_PATCH = (28, 65, 125)
COLOR_BARRIER_POST = (210, 30, 30)
COLOR_BARRIER_LINE = (240, 240, 240)
COLOR_CONE_BASE = (28, 28, 30)
COLOR_CONE_ORANGE = (255, 90, 0)
COLOR_CONE_REFLECTIVE = (245, 245, 250)
COLOR_CONE_COLLAR = (190, 60, 0)
COLOR_CONE_APEX = (130, 35, 0)
COLOR_CONE_SKID = (35, 38, 42, 160)
COLOR_LIDAR_RAY = (0, 220, 255)
COLOR_LIDAR_HIT_BARRIER = (0, 240, 255)
COLOR_LIDAR_HIT_CONE = (255, 140, 0)
COLOR_HUD_BG = (20, 24, 30, 210)
COLOR_HUD_BORDER = (60, 70, 85)
COLOR_TEXT_WHITE = (240, 245, 250)
COLOR_TEXT_GOLD = (255, 210, 60)
COLOR_TEXT_GREEN = (60, 230, 110)
COLOR_TEXT_RED = (255, 75, 75)
COLOR_TEXT_GRAY = (160, 170, 180)


class FrameClock:
    """Shows every frame on its deadline, so 1 s of game time takes 1 s on the wall clock.

    Frame k after a (re)start is shown at start + k * dt. Each wait sleeps until shortly before the
    deadline, then checks time.perf_counter for the last moment, so sleep errors never add up.
    Same tick(fps) call as pygame.time.Clock, which sleeps in whole milliseconds and ran ~1 ms long a frame.
    """

    def __init__(self, spin_s: float = 0.002, max_late_frames: float = 3.0) -> None:
        self.spin_s = spin_s  # end of each wait spent checking the clock (time.sleep wakes up to ~1 ms late)
        self.max_late_frames = max_late_frames  # later than this: start again from now, do not rush to catch up
        self._deadline: float | None = None
        self._last_tick = time.perf_counter()

    def restart(self) -> None:
        """Show the next frame at once and count the frames after it from there (new lap, long pause)."""
        self._deadline = None

    def tick(self, fps: float) -> int:
        """Wait for this frame's deadline (fps = 1 / game step); return milliseconds since the last tick."""
        dt = 1.0 / fps
        now = time.perf_counter()
        if self._deadline is None or now - self._deadline > self.max_late_frames * dt:
            self._deadline = now
        else:
            if self._deadline - now > self.spin_s:
                time.sleep(self._deadline - now - self.spin_s)
            while time.perf_counter() < self._deadline:
                pass
        self._deadline += dt
        now = time.perf_counter()
        elapsed_ms = int(round(1000.0 * (now - self._last_tick)))
        self._last_tick = now
        return elapsed_ms


class RacecarRenderer:
    """High-performance 2D Pygame circuit and vehicle renderer."""

    def __init__(self, track: ReferenceTrack) -> None:
        """Open the window."""
        self.track = track
        self.screen_width = 1280
        self.screen_height = 720

        # Camera state
        self.scale_follow = 12.0  # pixels per meter
        self.cam_x: float = 0.0
        self.cam_y: float = 0.0
        self.cam_lerp: float = 0.15
        self._first_frame: bool = True

        # Penalty popups above timer: (text, spawn_tick_ms). +3s per cone,
        # +1s per full second of accumulated off-track penalty.
        self._penalty_popups: List[Tuple[str, int]] = []
        self._prev_cone_points: float = 0.0
        self._prev_offtrack_penalty_sec: float = 0.0

        # Keystroke and demonstration recording indicator states
        self.is_recording: bool = False
        self.recording_step_count: int = 0
        self.keys_pressed: Dict[str, bool] = {
            "w": False,
            "s": False,
            "a": False,
            "d": False,
        }

        # Precompute static circuit polygons
        self._precompute_circuit_geometry()

        # Static world picture, drawn once per wet patch (see _build_world_surface)
        self._world_surf: pygame.Surface | None = None
        self._world_origin: Tuple[float, float] = (0.0, 0.0)

        # Initialize Pygame display or offscreen surface
        self._init_pygame()

    def _init_pygame(self) -> None:
        """Initialize Pygame display subsystem."""
        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        self.surface = pygame.display.set_mode(
            (self.screen_width, self.screen_height),
            pygame.DOUBLEBUF | pygame.HWSURFACE,
        )
        pygame.display.set_caption("Project Apex - Racecar Simulator")

        # Frame pacing on the game step; self.clock may be swapped for a no-wait clock (tick(fps) -> int)
        self._frame_clock = FrameClock()
        self.clock = self._frame_clock

        # Fonts
        self.font_large = pygame.font.Font(None, 34)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)
        self.font_tiny = pygame.font.Font(None, 14)

    def _precompute_circuit_geometry(self) -> None:
        """Precompute fine track coordinates and polygons for rendering."""
        # 1. Sample centerline finely
        n_samples = 1500
        s_vals = np.linspace(0.0, self.track.total_length, n_samples, endpoint=False)
        xs = self.track._cs_x(s_vals)
        ys = self.track._cs_y(s_vals)
        dx = self.track._cs_x(s_vals, 1)
        dy = self.track._cs_y(s_vals, 1)
        t_mag = np.hypot(dx, dy)
        nx = -dy / t_mag
        ny = dx / t_mag

        self._s_vals = s_vals
        self._centerline = np.column_stack([xs, ys])

        # Track boundaries: tarmac edges at half_width = 4.0 m
        hw = self.track.half_width
        kw = self.track.kerb_width
        self._tarmac_left = np.column_stack([xs + hw * nx, ys + hw * ny])
        self._tarmac_right = np.column_stack([xs - hw * nx, ys - hw * ny])

        # Curb boundaries: kerb edge at 4.8 m
        self._kerb_left = np.column_stack([xs + (hw + kw) * nx, ys + (hw + kw) * ny])
        self._kerb_right = np.column_stack([xs - (hw + kw) * nx, ys - (hw + kw) * ny])

        # Curvature for curbs
        ddx = self.track._cs_x(s_vals, 2)
        ddy = self.track._cs_y(s_vals, 2)
        kappa = (dx * ddy - dy * ddx) / (t_mag**3)

        # 2. Outer barrier fences
        w_bar_nom = self.track.nominal_barrier_dist
        w_bar_right = np.where(
            kappa < 0.0,
            np.minimum(w_bar_nom, 0.75 / np.maximum(-kappa, 1e-4)),
            w_bar_nom,
        )
        # Use clean, non-self-intersecting polylines from the track
        self._barrier_left = self.track._barrier_left_poly
        self._barrier_right = self.track._barrier_right_poly

        # 3. Hairpin sand trap runoff: s in [140.0, 235.0] on right side
        is_sand = (s_vals >= 140.0) & (s_vals <= 235.0)
        sand_track_right = self._kerb_right[is_sand]
        sand_barrier_right = np.column_stack([xs[is_sand] - w_bar_right[is_sand] * nx[is_sand], ys[is_sand] - w_bar_right[is_sand] * ny[is_sand]])
        # Polygon formed by inner edge followed by reversed outer barrier edge
        self._sand_polygon = np.vstack([sand_track_right, sand_barrier_right[::-1]])

        # 4. Wet patch zone (initialized to default [430.0, 510.0])
        self._current_wet_s_range = (430.0, 510.0)
        self._recompute_wet_polygon(self._current_wet_s_range)

    def _recompute_wet_polygon(self, wet_s_range: Tuple[float, float]) -> None:
        """Recompute wet patch polygon dynamically from surface field range."""
        s_start, s_end = wet_s_range
        s_vals = self._s_vals
        if s_start <= s_end:
            is_wet = (s_vals >= s_start) & (s_vals <= s_end)
        else:
            is_wet = (s_vals >= s_start) | (s_vals <= s_end)
        wet_left = self._kerb_left[is_wet]
        wet_right = self._kerb_right[is_wet]
        if len(wet_left) > 0 and len(wet_right) > 0:
            self._wet_polygon = np.vstack([wet_left, wet_right[::-1]])
        else:
            self._wet_polygon = np.zeros((0, 2), dtype=np.float64)
        self._current_wet_s_range = wet_s_range

    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Transform world coordinates (x, y) to screen pixels (sx, sy).

        Note: positive world Y is Up, so screen Y decreases as world Y increases.
        """
        sx = int(self.screen_width / 2.0 + (x - self.cam_x) * self.scale_follow)
        sy = int(self.screen_height / 2.0 - (y - self.cam_y) * self.scale_follow)
        return sx, sy

    def world_to_screen_batch(self, pts: np.ndarray) -> np.ndarray:
        """Vectorized transformation of (N, 2) world coordinates to screen pixels."""
        sx = self.screen_width / 2.0 + (pts[:, 0] - self.cam_x) * self.scale_follow
        sy = self.screen_height / 2.0 - (pts[:, 1] - self.cam_y) * self.scale_follow
        return np.column_stack([sx, sy]).astype(np.int32)

    def set_recording_state(self, is_recording: bool, step_count: int = 0) -> None:
        """Update demonstration recording indicator status and current step count."""
        self.is_recording = bool(is_recording)
        self.recording_step_count = int(step_count)

    def set_keys_pressed(self, keys: Dict[str, bool]) -> None:
        """Update live keystroke indicator states."""
        self.keys_pressed = dict(keys)

    def update_camera(self, car_x: float, car_y: float) -> None:
        """Update camera center coordinates with smooth interpolation."""
        dist = math.hypot(car_x - self.cam_x, car_y - self.cam_y)
        if self._first_frame or dist > 20.0:
            self.cam_x = float(car_x)
            self.cam_y = float(car_y)
            self._first_frame = False
        else:
            self.cam_x += self.cam_lerp * (car_x - self.cam_x)
            self.cam_y += self.cam_lerp * (car_y - self.cam_y)

    def render(self, env: Any) -> None:
        """Draw one complete frame of the race (env is a RacecarGymEnv) and show it."""
        car_state = env.model.state
        self.update_camera(car_state.x, car_state.y)

        # 1-6. Static world (grass, sand, barriers, tarmac, kerbs, wet patch, centerline):
        # drawn once per wet patch, then only the camera's window is copied each frame
        if self._world_surf is None or self._current_wet_s_range != env.surface_field.wet_s_range:
            self._recompute_wet_polygon(env.surface_field.wet_s_range)
            self._build_world_surface()
        self._blit_world()

        # 7. Draw Obstacles (cones, dynamic vehicles)
        self._draw_obstacles(env.obstacle_manager)

        # 8. Draw Vehicle Chassis and Wheels
        self._draw_vehicle(car_state, env.params)

        # 9. Draw LiDAR Ray Overlay
        if env._latest_lidar is not None:
            self._draw_lidar(car_state, env._latest_lidar)

        # 10. Draw Mini BEV Inset
        if env._latest_bev is not None:
            self._draw_bev_inset(env._latest_bev)

        # 11. Draw HUD Dashboard
        self._draw_hud(env)

        # 12. Show the frame on time: wait until one game step after the previous frame, then flip
        if env.step_count == 0:  # new lap (reset): count the frames from this one
            self._frame_clock.restart()
        self.clock.tick(1.0 / env.dt)
        pygame.display.flip()

    def _build_world_surface(self) -> None:
        """Draw the static world once onto a large surface at the camera scale.

        The same draw calls, in the same order, that every frame used to make (grass, sand,
        barriers, tarmac and kerbs, wet patch, centerline), with the camera pointed so that
        world_to_screen gives pixels on this surface. About 4.6k x 2.3k px (~42 MB) at 12 px/m.
        """
        s = self.scale_follow
        if self._world_surf is None:
            pts = np.vstack([self._barrier_left, self._barrier_right, self._sand_polygon,
                             self._kerb_left, self._kerb_right])
            margin = 2.0  # m, room for the barrier line width
            x_min, y_min = pts.min(axis=0) - margin
            x_max, y_max = pts.max(axis=0) + margin
            size = (int(math.ceil((x_max - x_min) * s)), int(math.ceil((y_max - y_min) * s)))
            self._world_surf = pygame.Surface(size).convert(self.surface)
            self._world_origin = (float(x_min), float(y_max))  # world (x, y) of the top-left pixel

        screen, cam = self.surface, (self.cam_x, self.cam_y)
        self.surface = self._world_surf
        self.cam_x = self._world_origin[0] + self.screen_width / (2.0 * s)
        self.cam_y = self._world_origin[1] - self.screen_height / (2.0 * s)
        try:
            self.surface.fill(COLOR_GRASS)
            self._draw_sand_trap()
            self._draw_barriers()
            self._draw_tarmac_and_curbs()
            self._draw_wet_patch()
            self._draw_centerline()
        finally:
            self.surface = screen
            self.cam_x, self.cam_y = cam

    def _blit_world(self) -> None:
        """Copy the camera's window of the static world onto the screen."""
        s = self.scale_follow
        x0, y0 = self._world_origin
        dest = (
            round(self.screen_width / 2.0 - (self.cam_x - x0) * s),
            round(self.screen_height / 2.0 + (self.cam_y - y0) * s),
        )
        # Grass beyond the edges of the world surface
        if not self._world_surf.get_rect(topleft=dest).contains(self.surface.get_rect()):
            self.surface.fill(COLOR_GRASS)
        self.surface.blit(self._world_surf, dest)

    def _draw_sand_trap(self) -> None:
        """Render golden sand trap runoff outside hairpin turn."""
        if len(self._sand_polygon) < 3:
            return
        pts_screen = self.world_to_screen_batch(self._sand_polygon)
        pygame.draw.polygon(self.surface, COLOR_SAND, pts_screen)

    def _draw_barriers(self) -> None:
        """Render red/white striped outer barrier perimeter fences."""
        line_w = max(2, int(self.scale_follow * 0.35))

        for barrier_pts in [self._barrier_left, self._barrier_right]:
            pts_screen = self.world_to_screen_batch(barrier_pts)
            # Red barrier baseline
            pygame.draw.lines(self.surface, COLOR_BARRIER_POST, True, pts_screen, line_w + 2)
            # White guardrail top
            pygame.draw.lines(self.surface, COLOR_BARRIER_LINE, True, pts_screen, max(1, line_w - 1))

    def _draw_tarmac_and_curbs(self) -> None:
        """Render dark asphalt track surface and alternating curbs."""
        n = len(self._s_vals)

        # 1. Curbs: draw curb quads on both sides
        # Alternating red and white curb pattern every ~1.5 meters along track
        stripe_len = 1.5
        for i in range(0, n - 1, 2):
            s_mid = self._s_vals[i]
            is_red = int(s_mid / stripe_len) % 2 == 0
            curb_color = COLOR_KERB_RED if is_red else COLOR_KERB_WHITE

            # Left curb quad (tarmac left to kerb left)
            ql = [
                self._tarmac_left[i],
                self._tarmac_left[i + 1],
                self._kerb_left[i + 1],
                self._kerb_left[i],
            ]
            pygame.draw.polygon(self.surface, curb_color, self.world_to_screen_batch(np.array(ql)))

            # Right curb quad (tarmac right to kerb right)
            qr = [
                self._tarmac_right[i],
                self._tarmac_right[i + 1],
                self._kerb_right[i + 1],
                self._kerb_right[i],
            ]
            pygame.draw.polygon(self.surface, curb_color, self.world_to_screen_batch(np.array(qr)))

        # 2. Tarmac: fill contiguous quads between left and right tarmac edges
        for i in range(0, n - 1):
            quad = [
                self._tarmac_left[i],
                self._tarmac_left[i + 1],
                self._tarmac_right[i + 1],
                self._tarmac_right[i],
            ]
            pygame.draw.polygon(
                self.surface, COLOR_TARMAC, self.world_to_screen_batch(np.array(quad))
            )

    def _draw_wet_patch(self) -> None:
        """Render dark reflective blue wet/oil patch zone."""
        if len(self._wet_polygon) < 3:
            return
        pts_screen = self.world_to_screen_batch(self._wet_polygon)
        # Translucent for reflective look
        self._blit_alpha_polygon((*COLOR_WET_PATCH, 190), pts_screen)

    def _blit_alpha_polygon(self, color: Tuple[int, int, int, int], pts_screen: np.ndarray) -> None:
        """Blend a translucent polygon via an alpha surface the size of its bounding box."""
        x0, y0 = pts_screen.min(axis=0)
        x1, y1 = pts_screen.max(axis=0)
        alpha_surf = pygame.Surface((x1 - x0 + 1, y1 - y0 + 1), pygame.SRCALPHA)
        pygame.draw.polygon(alpha_surf, color, pts_screen - (x0, y0))
        self.surface.blit(alpha_surf, (x0, y0))

    def _draw_centerline(self) -> None:
        """Render white dashed track centerline and start/finish line."""
        n = len(self._centerline)
        dash_len = 3.0
        gap_len = 3.0
        cycle = dash_len + gap_len

        # Dashed centerline
        for i in range(0, n - 1, 3):
            s_val = self._s_vals[i]
            if (s_val % cycle) < dash_len:
                p1 = self.world_to_screen(self._centerline[i, 0], self._centerline[i, 1])
                p2 = self.world_to_screen(self._centerline[i + 1, 0], self._centerline[i + 1, 1])
                pygame.draw.line(self.surface, COLOR_CENTERLINE, p1, p2, 2)

        # Start / Finish Line at s = 0 (Checkered pattern)
        pt_l = self.world_to_screen(self._tarmac_left[0, 0], self._tarmac_left[0, 1])
        pt_r = self.world_to_screen(self._tarmac_right[0, 0], self._tarmac_right[0, 1])
        pygame.draw.line(self.surface, (255, 255, 255), pt_l, pt_r, 4)

    def _draw_obstacles(self, obstacle_manager: ObstacleManager) -> None:
        """Render authentic traffic cones with base plates, reflective rings, and dislodged dynamics."""
        scale = self.scale_follow

        for obs in obstacle_manager.obstacles:
            sx, sy = self.world_to_screen(obs.pos[0], obs.pos[1])

            # Off-screen cull
            if (
                sx < -100
                or sx > self.screen_width + 100
                or sy < -100
                or sy > self.screen_height + 100
            ):
                continue

            if obs.is_dislodged:
                # 5. Cone is dislodged: Render cone tilted/flattened on its side with skidding mark
                knock_ang = obs.knock_angle
                cos_k = math.cos(knock_ang)
                sin_k = math.sin(knock_ang)

                # Draw skidding streak on tarmac behind cone (alpha surface just around the streak)
                skid_len = 1.2
                skid_sx, skid_sy = self.world_to_screen(
                    obs.pos[0] - cos_k * skid_len, obs.pos[1] - sin_k * skid_len
                )
                skid_w = max(2, int(scale * 0.18))
                x0, y0 = min(skid_sx, sx) - skid_w, min(skid_sy, sy) - skid_w
                skid_surf = pygame.Surface(
                    (abs(sx - skid_sx) + 2 * skid_w + 1, abs(sy - skid_sy) + 2 * skid_w + 1), pygame.SRCALPHA
                )
                pygame.draw.line(
                    skid_surf,
                    COLOR_CONE_SKID,
                    (skid_sx - x0, skid_sy - y0),
                    (sx - x0, sy - y0),
                    skid_w,
                )
                self.surface.blit(skid_surf, (x0, y0))

                # Flattened / knocked cone silhouette lying along knock_ang
                hl_c = max(4.0, 0.35 * scale)
                bw_c = max(3.0, 0.19 * scale)
                tw_c = max(1.5, 0.05 * scale)

                # Local oriented along knock axis: screen Y is inverted relative to world Y
                cos_s = math.cos(-knock_ang)
                sin_s = math.sin(-knock_ang)
                R_s = np.array([[cos_s, -sin_s], [sin_s, cos_s]], dtype=np.float64)

                cone_pts_local = np.array([
                    [-hl_c, bw_c],
                    [-hl_c, -bw_c],
                    [hl_c * 0.7, -tw_c],
                    [hl_c * 0.9, 0.0],
                    [hl_c * 0.7, tw_c],
                ], dtype=np.float64)
                cone_screen_pts = (cone_pts_local @ R_s.T) + np.array([sx, sy], dtype=np.float64)

                # Dislodged base plate (tilted edge)
                base_line_pts = np.array([
                    [-hl_c * 1.05, bw_c * 1.15],
                    [-hl_c * 1.05, -bw_c * 1.15],
                ])
                base_screen = (base_line_pts @ R_s.T) + np.array([sx, sy], dtype=np.float64)
                pygame.draw.line(
                    self.surface,
                    COLOR_CONE_BASE,
                    (int(base_screen[0, 0]), int(base_screen[0, 1])),
                    (int(base_screen[1, 0]), int(base_screen[1, 1])),
                    max(3, int(scale * 0.12)),
                )

                # Vibrant orange body
                pygame.draw.polygon(self.surface, COLOR_CONE_ORANGE, cone_screen_pts.astype(np.int32))

                # Dual reflective bands across body
                for frac, band_w in [(0.28, 0.16), (0.62, 0.14)]:
                    band_x = -hl_c + frac * (2.0 * hl_c)
                    band_half_w = bw_c * (1.0 - 0.7 * frac)
                    b_local = np.array([
                        [band_x - band_w * hl_c, band_half_w],
                        [band_x - band_w * hl_c, -band_half_w],
                        [band_x + band_w * hl_c, -band_half_w * 0.88],
                        [band_x + band_w * hl_c, band_half_w * 0.88],
                    ])
                    b_screen = (b_local @ R_s.T) + np.array([sx, sy], dtype=np.float64)
                    pygame.draw.polygon(self.surface, COLOR_CONE_REFLECTIVE, b_screen.astype(np.int32))

                pygame.draw.polygon(self.surface, (180, 50, 0), cone_screen_pts.astype(np.int32), 1)

            else:
                # Upright traffic cone viewed from top
                # 1. Base plate: Dark charcoal/black square (0.38m x 0.38m)
                base_hw = max(3.0, 0.19 * scale)
                base_pts = np.array([
                    [sx - base_hw, sy - base_hw],
                    [sx + base_hw, sy - base_hw],
                    [sx + base_hw, sy + base_hw],
                    [sx - base_hw, sy + base_hw],
                ], dtype=np.int32)
                pygame.draw.polygon(self.surface, COLOR_CONE_BASE, base_pts)
                pygame.draw.polygon(self.surface, (55, 55, 60), base_pts, 1)

                # 2. Body: Vibrant fluorescent safety orange circular body
                body_r = max(3, int(obs.radius * scale))
                pygame.draw.circle(self.surface, COLOR_CONE_ORANGE, (sx, sy), body_r)

                # 3. Dual reflective white/silver concentric rings
                r_outer_ring = max(2, int(body_r * 0.72))
                r_inner_ring = max(1, int(body_r * 0.44))
                ring_w = max(1, int(scale * 0.05))
                pygame.draw.circle(self.surface, COLOR_CONE_REFLECTIVE, (sx, sy), r_outer_ring, width=ring_w)
                if r_inner_ring > 1:
                    pygame.draw.circle(self.surface, COLOR_CONE_REFLECTIVE, (sx, sy), r_inner_ring, width=ring_w)

                # 4. Inner collar / depth ring and apex tip hole
                r_collar = max(1, int(body_r * 0.28))
                pygame.draw.circle(self.surface, COLOR_CONE_COLLAR, (sx, sy), r_collar)
                if body_r >= 5:
                    r_tip = max(1, int(body_r * 0.12))
                    pygame.draw.circle(self.surface, COLOR_CONE_APEX, (sx, sy), r_tip)

    def _draw_vehicle(self, state: VehicleState, params: Any) -> None:
        """Render exposed-aero open-wheel racecar chassis with turned front wheels and steering indicators."""
        scale = self.scale_follow
        x, y, psi, delta = state.x, state.y, state.psi, state.delta

        cos_p = math.cos(psi)
        sin_p = math.sin(psi)
        R = np.array([[cos_p, -sin_p], [sin_p, cos_p]], dtype=np.float64)

        lf, lr = params.lf, params.lr
        hw = params.width / 2.0
        hl = params.length / 2.0
        track_w = params.width * 0.98

        # 1. Front Suspension Wishbones (connecting monocoque to wheel hubs)
        hub_fl = np.array([lf, track_w / 2.0])
        hub_fr = np.array([lf, -track_w / 2.0])
        hub_rl = np.array([-lr, track_w / 2.0])
        hub_rr = np.array([-lr, -track_w / 2.0])

        susp_color = (65, 70, 80)
        susp_w = max(1, int(scale * 0.06))
        for hub_pt, sign in [(hub_fl, 1.0), (hub_fr, -1.0)]:
            p_hub_w = (hub_pt @ R.T) + np.array([x, y])
            p_arm1_w = (np.array([lf + 0.22, sign * 0.28]) @ R.T) + np.array([x, y])
            p_arm2_w = (np.array([lf - 0.22, sign * 0.30]) @ R.T) + np.array([x, y])
            s_hub = self.world_to_screen(p_hub_w[0], p_hub_w[1])
            s_arm1 = self.world_to_screen(p_arm1_w[0], p_arm1_w[1])
            s_arm2 = self.world_to_screen(p_arm2_w[0], p_arm2_w[1])
            pygame.draw.line(self.surface, susp_color, s_arm1, s_hub, susp_w)
            pygame.draw.line(self.surface, susp_color, s_arm2, s_hub, susp_w)

        # 2. Sleek Aerodynamic Chassis Body with Deep Front Wheel Cutouts
        # Front wheels are at y = +/- 0.90m, monocoque front waist is narrow (0.28m)
        chassis_local = np.array([
            [lf + 0.85, 0.0],              # Sharp nose tip
            [lf + 0.65, 0.22],             # Nose cone left
            [lf + 0.30, 0.28],             # Monocoque bulkhead (wheel cutout begins)
            [lf - 0.35, 0.30],             # Monocoque waist (deep open wheel cutout)
            [lf - 0.50, hw * 0.78],        # Sidepod intake left
            [-lr + 0.35, hw * 0.78],       # Sidepod max width left
            [-lr - 0.25, hw * 0.50],       # Rear waist left
            [-lr - 0.65, hw * 0.35],       # Diffuser left
            [-lr - 0.65, -hw * 0.35],      # Diffuser right
            [-lr - 0.25, -hw * 0.50],      # Rear waist right
            [-lr + 0.35, -hw * 0.78],      # Sidepod max width right
            [lf - 0.50, -hw * 0.78],       # Sidepod intake right
            [lf - 0.35, -0.30],            # Monocoque waist (deep open wheel cutout)
            [lf + 0.30, -0.28],            # Monocoque bulkhead (wheel cutout begins)
            [lf + 0.65, -0.22],            # Nose cone right
        ], dtype=np.float64)

        chassis_world = (chassis_local @ R.T) + np.array([x, y])
        chassis_screen = self.world_to_screen_batch(chassis_world)

        # Front wing (wide aerodynamic splitter)
        f_wing_local = np.array([
            [lf + 0.85, hw * 0.95],
            [lf + 0.68, hw * 0.95],
            [lf + 0.68, -hw * 0.95],
            [lf + 0.85, -hw * 0.95],
        ], dtype=np.float64)
        f_wing_world = (f_wing_local @ R.T) + np.array([x, y])
        pygame.draw.polygon(self.surface, (28, 30, 36), self.world_to_screen_batch(f_wing_world))
        pygame.draw.polygon(self.surface, (230, 42, 42), self.world_to_screen_batch(f_wing_world), 1)

        # Rear wing (dual-plane rear aerofoil)
        r_wing_local = np.array([
            [-lr - 0.55, hw * 1.02],
            [-lr - 0.78, hw * 1.02],
            [-lr - 0.78, -hw * 1.02],
            [-lr - 0.55, -hw * 1.02],
        ], dtype=np.float64)
        r_wing_world = (r_wing_local @ R.T) + np.array([x, y])
        pygame.draw.polygon(self.surface, (20, 22, 28), self.world_to_screen_batch(r_wing_world))
        pygame.draw.polygon(self.surface, (240, 240, 245), self.world_to_screen_batch(r_wing_world), 1)

        # Main livery: Apex Red body
        pygame.draw.polygon(self.surface, (225, 36, 36), chassis_screen)
        pygame.draw.polygon(self.surface, (255, 255, 255), chassis_screen, max(1, int(scale * 0.05)))

        # White Racing Stripe along vehicle centerline
        stripe_local = np.array([
            [lf + 0.80, 0.07],
            [-lr - 0.55, 0.07],
            [-lr - 0.55, -0.07],
            [lf + 0.80, -0.07],
        ], dtype=np.float64)
        stripe_world = (stripe_local @ R.T) + np.array([x, y])
        pygame.draw.polygon(self.surface, (250, 250, 255), self.world_to_screen_batch(stripe_world))

        # Cockpit canopy / windshield
        cockpit_local = np.array([
            [lf - 0.05, 0.21],
            [-lr + 0.55, 0.21],
            [-lr + 0.55, -0.21],
            [lf - 0.05, -0.21],
        ], dtype=np.float64)
        cockpit_world = (cockpit_local @ R.T) + np.array([x, y])
        pygame.draw.polygon(self.surface, (18, 24, 34), self.world_to_screen_batch(cockpit_world))
        # Canopy highlight
        canopy_hi_local = np.array([
            [lf - 0.02, 0.17],
            [-lr + 0.50, 0.17],
            [-lr + 0.50, 0.05],
            [lf - 0.02, 0.05],
        ], dtype=np.float64)
        canopy_hi_world = (canopy_hi_local @ R.T) + np.array([x, y])
        pygame.draw.polygon(self.surface, (45, 65, 90), self.world_to_screen_batch(canopy_hi_world))

        # 3. Four Wheels: Front (0.70m x 0.32m), Rear (0.70m x 0.34m)
        wheel_configs = [
            ("FL", hub_fl, delta, 0.70, 0.32, 1.0),
            ("FR", hub_fr, delta, 0.70, 0.32, -1.0),
            ("RL", hub_rl, 0.0, 0.70, 0.34, 1.0),
            ("RR", hub_rr, 0.0, 0.70, 0.34, -1.0),
        ]

        for name, rel_pos, steer, w_len, w_wid, side_sign in wheel_configs:
            w_psi = psi + steer
            cos_w = math.cos(w_psi)
            sin_w = math.sin(w_psi)
            R_w = np.array([[cos_w, -sin_w], [sin_w, cos_w]], dtype=np.float64)

            # Center of wheel in world coordinates
            hub_world = (rel_pos @ R.T) + np.array([x, y])

            # Black Tire Polygon (20, 20, 20)
            tire_local = np.array([
                [w_len / 2.0, w_wid / 2.0],
                [-w_len / 2.0, w_wid / 2.0],
                [-w_len / 2.0, -w_wid / 2.0],
                [w_len / 2.0, -w_wid / 2.0],
            ], dtype=np.float64)
            tire_world = (tire_local @ R_w.T) + hub_world
            tire_screen = self.world_to_screen_batch(tire_world)
            pygame.draw.polygon(self.surface, (20, 20, 20), tire_screen)
            pygame.draw.polygon(self.surface, (45, 48, 55), tire_screen, 1)

            # Bright Silver / Alloy Rim (215, 220, 230)
            rim_l = w_len * 0.52
            rim_w = w_wid * 0.46
            rim_local = np.array([
                [rim_l / 2.0, rim_w / 2.0],
                [-rim_l / 2.0, rim_w / 2.0],
                [-rim_l / 2.0, -rim_w / 2.0],
                [rim_l / 2.0, -rim_w / 2.0],
            ], dtype=np.float64)
            rim_world = (rim_local @ R_w.T) + hub_world
            rim_screen = self.world_to_screen_batch(rim_world)
            pygame.draw.polygon(self.surface, (215, 220, 230), rim_screen)
            pygame.draw.polygon(self.surface, (160, 165, 175), rim_screen, 1)

            # Bright Red Brake Caliper (255, 40, 40)
            cal_l = w_len * 0.22
            cal_w = w_wid * 0.22
            cal_offset_y = -side_sign * (w_wid / 2.0 - cal_w / 2.0 - 0.02)
            caliper_local = np.array([
                [cal_l / 2.0, cal_offset_y + cal_w / 2.0],
                [-cal_l / 2.0, cal_offset_y + cal_w / 2.0],
                [-cal_l / 2.0, cal_offset_y - cal_w / 2.0],
                [cal_l / 2.0, cal_offset_y - cal_w / 2.0],
            ], dtype=np.float64)
            caliper_world = (caliper_local @ R_w.T) + hub_world
            caliper_screen = self.world_to_screen_batch(caliper_world)
            pygame.draw.polygon(self.surface, (255, 40, 40), caliper_screen)

            # Center Hub Lug
            hub_sx, hub_sy = self.world_to_screen(hub_world[0], hub_world[1])
            pygame.draw.circle(self.surface, (40, 42, 48), (hub_sx, hub_sy), max(1, int(scale * 0.04)))

            # 4. Bright Yellow Direction Guide Arrows at Front Hubs
            if name in ("FL", "FR"):
                arrow_len = 0.95
                tip_world = hub_world + arrow_len * np.array([cos_w, sin_w])
                barb_len = 0.26
                barb_ang = 0.40  # rad (~23 deg)
                b1_world = tip_world - barb_len * np.array([math.cos(w_psi - barb_ang), math.sin(w_psi - barb_ang)])
                b2_world = tip_world - barb_len * np.array([math.cos(w_psi + barb_ang), math.sin(w_psi + barb_ang)])

                hs = (hub_sx, hub_sy)
                ts = self.world_to_screen(tip_world[0], tip_world[1])
                b1s = self.world_to_screen(b1_world[0], b1_world[1])
                b2s = self.world_to_screen(b2_world[0], b2_world[1])

                pygame.draw.line(self.surface, (255, 225, 0), hs, ts, max(2, int(scale * 0.07)))
                pygame.draw.polygon(self.surface, (255, 235, 0), [ts, b1s, b2s])

        # Headlight beams
        beam_l = 15.0
        cone_w = 4.0
        x_cg = (lf - lr) / 2.0
        beam_poly_local = np.array([
            [x_cg + hl, 0.0],
            [x_cg + hl + beam_l, cone_w],
            [x_cg + hl + beam_l, -cone_w],
        ])
        beam_world = (beam_poly_local @ R.T) + np.array([x, y])
        self._blit_alpha_polygon((255, 255, 200, 30), self.world_to_screen_batch(beam_world))

    def _draw_lidar(self, state: VehicleState, scan: LidarScan) -> None:
        """Render LiDAR rays and semantic hit points."""
        car_sx, car_sy = self.world_to_screen(state.x, state.y)

        hit_pts_screen = self.world_to_screen_batch(scan.hit_points)
        num_rays = len(scan.ranges)

        # Alpha overlay for transparent ray beams: just the box around the drawn rays, inside the screen
        ray_ends = hit_pts_screen[0:num_rays:2][scan.valid_hits[0:num_rays:2]]
        box_pts = np.vstack([ray_ends, [[car_sx, car_sy]]])
        x0, y0 = np.maximum(box_pts.min(axis=0), 0)
        x1, y1 = np.minimum(box_pts.max(axis=0), (self.screen_width - 1, self.screen_height - 1))
        lidar_surf = pygame.Surface((max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)), pygame.SRCALPHA)

        # Draw every 2nd ray for visual clarity and high FPS
        for i in range(0, num_rays, 2):
            if scan.valid_hits[i]:
                hx, hy = hit_pts_screen[i]
                pygame.draw.line(lidar_surf, (*COLOR_LIDAR_RAY, 50), (car_sx - x0, car_sy - y0), (hx - x0, hy - y0), 1)

        self.surface.blit(lidar_surf, (x0, y0))

        # Draw semantic hit point dots
        for i in range(num_rays):
            if not scan.valid_hits[i]:
                continue
            color, rad = (COLOR_LIDAR_HIT_CONE, 3) if scan.hit_categories[i] == 2 else (COLOR_LIDAR_HIT_BARRIER, 2)
            hx, hy = hit_pts_screen[i]
            pygame.draw.circle(self.surface, color, (hx, hy), rad)

    def _draw_bev_inset(self, bev_tensor: np.ndarray) -> None:
        """Render composite 8x96x96 BEV perception tensor in bottom-right corner."""
        inset_size = 192  # 2x scaled from 96x96
        padding = 16
        ix = self.screen_width - inset_size - padding
        iy = self.screen_height - inset_size - padding

        # Composite BEV channels (Channels: 0=drivable, 1=boundary, 2=centerline, 3=obstacles, 6=wet patch)
        # Height=96 (rows, longitudinal, row 0 = 80m ahead), Width=96 (cols, lateral, col 48 = car)
        drivable = bev_tensor[0]
        boundary = bev_tensor[1]
        centerline = bev_tensor[2]
        obstacles = bev_tensor[3]
        wet_patch = bev_tensor[6]

        # Construct RGB visualizer image (96, 96, 3)
        bev_rgb = np.zeros((96, 96, 3), dtype=np.uint8)
        # Background: grass green
        bev_rgb[:, :] = [30, 60, 35]
        # Drivable tarmac
        drivable_mask = drivable > 0.5
        bev_rgb[drivable_mask] = [45, 48, 55]
        # Wet patch (channel 6 mask on drivable)
        wet_mask = drivable_mask & (wet_patch > 0.5)
        bev_rgb[wet_mask] = [35, 80, 150]
        # Centerline (bright white)
        bev_rgb[centerline > 0.5] = [240, 240, 240]
        # Boundaries & outer barriers (cyan / red)
        bev_rgb[boundary > 0.5] = [230, 70, 70]
        # Obstacles (yellow / orange)
        bev_rgb[obstacles > 0.5] = [255, 160, 20]
        # Ego Car marker at row 80, col 48 (green)
        bev_rgb[78:83, 46:51] = [50, 255, 100]

        # Transpose for pygame surface: pygame takes (W, H) so transpose (cols, rows)
        bev_surf_small = pygame.surfarray.make_surface(np.transpose(bev_rgb, (1, 0, 2)))
        bev_surf_scaled = pygame.transform.scale(bev_surf_small, (inset_size, inset_size))

        # Draw panel background and border
        panel_rect = pygame.Rect(ix - 4, iy - 22, inset_size + 8, inset_size + 26)
        pygame.draw.rect(self.surface, (15, 18, 22), panel_rect, border_radius=6)
        pygame.draw.rect(self.surface, (60, 75, 95), panel_rect, width=1, border_radius=6)

        # Header label
        title = self.font_tiny.render("BEV PERCEPTION [8x96x96]", True, COLOR_TEXT_GOLD)
        self.surface.blit(title, (ix, iy - 18))

        # Blit BEV tensor
        self.surface.blit(bev_surf_scaled, (ix, iy))

    _POPUP_DURATION_MS = 1200

    def _update_and_draw_penalty_popups(self, env: Any, rx: int, ry: int, rw: int) -> None:
        """Spawn red +3/+1 popups on new penalties; float/fade above timer."""
        cfg = env.timing.config
        cone_sec = env.timing.cone_points * cfg.time_per_point
        offtrack_sec = env.timing.off_track_points * cfg.time_per_point
        # Reset (new episode): counters drop back to ~0.
        if cone_sec < self._prev_cone_points or offtrack_sec < self._prev_offtrack_penalty_sec:
            self._penalty_popups.clear()
            self._prev_cone_points = 0.0
            self._prev_offtrack_penalty_sec = 0.0
        now = pygame.time.get_ticks()
        per_cone = cfg.points_per_cone * cfg.time_per_point
        if per_cone > 0:
            gained = int(cone_sec // per_cone) - int(self._prev_cone_points // per_cone)
            for _ in range(max(0, gained)):
                self._penalty_popups.append((f"+{per_cone:.0f}", now))
        gained_sec = int(offtrack_sec) - int(self._prev_offtrack_penalty_sec)
        for _ in range(max(0, gained_sec)):
            self._penalty_popups.append(("+1", now))
        self._prev_cone_points = cone_sec
        self._prev_offtrack_penalty_sec = offtrack_sec
        self._penalty_popups = [(t, s) for t, s in self._penalty_popups if now - s < self._POPUP_DURATION_MS]
        for idx, (text, spawned) in enumerate(self._penalty_popups):
            age = (now - spawned) / self._POPUP_DURATION_MS
            alpha = 255 if age < 0.6 else int(255 * (1.0 - age) / 0.4)
            surf = self.font_medium.render(text, True, COLOR_TEXT_RED)
            surf.set_alpha(alpha)
            x = rx + rw // 2 - surf.get_width() // 2 + idx * 44 - (len(self._penalty_popups) - 1) * 22
            y = max(0, ry - surf.get_height() // 2 - int(age * 8))
            self.surface.blit(surf, (x, y))

    def _draw_timing_ribbon(self, env: Any) -> None:
        """Render high-contrast top-center timing ribbon HUD element (Option A).

        Pill-shaped floating ribbon at y=16 (width=380, height=36, radius=18):
        - Standstill: stopwatch at 00:00.00, [READY] slate badge, and 'PRESS [W] TO START' prompt.
        - Active lap: adjusted time, penalty badge, and track progress.
        - Lap finished: adjusted finish time and accumulated penalty points.
        """
        rw, rh = 380, 36
        rx = (self.screen_width - rw) // 2
        ry = 16

        has_started = env.timing.has_started
        adj_time_sec = env.timing.adjusted_time
        pen_pts = env.timing.total_points
        pen_time = env.timing.penalty_time
        lap_completed = env.timing.lap_completed or env.lap_completed

        adj_time_str = CircuitTimingSystem.format_time(adj_time_sec)

        total_len = env.track.total_length
        frenet = env._latest_frenet
        s_curr = frenet.s if frenet is not None else 0.0
        pct = (s_curr / total_len) * 100.0 if total_len > 0 else 0.0

        # Draw pill container
        ribbon_surf = pygame.Surface((rw, rh), pygame.SRCALPHA)
        bg_col = (20, 24, 30, 215)
        border_col = COLOR_TEXT_GOLD if lap_completed else COLOR_HUD_BORDER
        border_w = 2 if lap_completed else 1

        pygame.draw.rect(ribbon_surf, bg_col, (0, 0, rw, rh), border_radius=18)
        pygame.draw.rect(ribbon_surf, border_col, (0, 0, rw, rh), width=border_w, border_radius=18)
        self.surface.blit(ribbon_surf, (rx, ry))

        def _draw_stopwatch_icon(cx: int, cy: int, color: Tuple[int, int, int] = (240, 245, 250)) -> None:
            r = 6
            pygame.draw.circle(self.surface, color, (cx, cy), r, width=1)
            pygame.draw.line(self.surface, color, (cx, cy - r), (cx, cy - r - 2), 1)
            pygame.draw.line(self.surface, color, (cx, cy), (cx + 2, cy - 2), 1)

        def _draw_checkered_flag(cx: int, cy: int) -> None:
            pygame.draw.line(self.surface, (200, 200, 200), (cx, cy - 1), (cx, cy + 10), 1)
            sq_w, sq_h = 4, 4
            pygame.draw.rect(self.surface, (240, 240, 240), (cx + 1, cy - 1, sq_w, sq_h))
            pygame.draw.rect(self.surface, (20, 20, 20), (cx + 1 + sq_w, cy - 1, sq_w, sq_h))
            pygame.draw.rect(self.surface, (20, 20, 20), (cx + 1, cy - 1 + sq_h, sq_w, sq_h))
            pygame.draw.rect(self.surface, (240, 240, 240), (cx + 1 + sq_w, cy - 1 + sq_h, sq_w, sq_h))
            pygame.draw.rect(self.surface, (140, 140, 140), (cx + 1, cy - 1, sq_w * 2, sq_h * 2), width=1)

        def _draw_badge(txt: pygame.Surface, bg: Tuple[int, ...], border: Tuple[int, ...]) -> None:
            """Small rounded label centered in the ribbon."""
            bw, bh = txt.get_width() + 14, 18
            bx = rx + (rw - bw) // 2
            by = ry + (rh - bh) // 2
            badge_surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
            pygame.draw.rect(badge_surf, bg, (0, 0, bw, bh), border_radius=4)
            pygame.draw.rect(badge_surf, border, (0, 0, bw, bh), width=1, border_radius=4)
            self.surface.blit(badge_surf, (bx, by))
            self.surface.blit(txt, (bx + (bw - txt.get_width()) // 2, by + (bh - txt.get_height()) // 2))

        if lap_completed:
            # Lap completed: Gold finish banner
            flag_w = 12
            part1 = self.font_small.render(f"FINISH: {adj_time_str}", True, COLOR_TEXT_GOLD)
            separator = self.font_small.render(" | ", True, COLOR_HUD_BORDER)
            pen_col = COLOR_TEXT_RED if pen_pts > 0 else COLOR_TEXT_GREEN
            pen_badge_str = f"+{pen_time:.2f}s ({int(pen_pts)} pts)" if pen_pts > 0 else "CLEAN (0 pts)"
            part3 = self.font_small.render(pen_badge_str, True, pen_col)

            total_w = flag_w + 6 + part1.get_width() + separator.get_width() + part3.get_width()
            cur_x = rx + (rw - total_w) // 2
            _draw_checkered_flag(cur_x, ry + 13)
            cur_x += flag_w + 6
            for part in (part1, separator, part3):
                self.surface.blit(part, (cur_x, ry + (rh - part.get_height()) // 2))
                cur_x += part.get_width()

        elif not has_started:
            # Standstill before driver input
            _draw_stopwatch_icon(rx + 24, ry + rh // 2)
            time_text = self.font_medium.render("00:00.00", True, COLOR_TEXT_WHITE)
            self.surface.blit(time_text, (rx + 36, ry + (rh - time_text.get_height()) // 2))

            # Center badge: [READY] in slate
            _draw_badge(self.font_tiny.render("READY", True, (190, 205, 220)), (45, 55, 70), (75, 90, 110))

            # Right: PRESS [W] TO START in amber text
            prompt_text = self.font_small.render("PRESS [W] TO START", True, (255, 180, 30))
            self.surface.blit(prompt_text, (rx + rw - 16 - prompt_text.get_width(), ry + (rh - prompt_text.get_height()) // 2))

        else:
            # Active driving
            _draw_stopwatch_icon(rx + 24, ry + rh // 2)
            time_text = self.font_medium.render(f"{adj_time_str}", True, COLOR_TEXT_WHITE)
            self.surface.blit(time_text, (rx + 36, ry + (rh - time_text.get_height()) // 2))

            # Center badge
            if pen_pts == 0:
                badge_txt = self.font_tiny.render("CLEAN LAP", True, (255, 255, 255))
                badge_bg = (0, 180, 120)
                badge_border = (0, 220, 150)
            else:
                badge_txt = self.font_tiny.render(f"+{pen_time:.2f}s ({int(pen_pts)} pts)", True, (255, 255, 255))
                badge_bg = (195, 35, 35)
                badge_border = (255, 80, 80)
            _draw_badge(badge_txt, badge_bg, badge_border)

            prog_txt = self.font_small.render(f"Track: {pct:.1f}%", True, (160, 175, 195))
            self.surface.blit(prog_txt, (rx + rw - 16 - prog_txt.get_width(), ry + (rh - prog_txt.get_height()) // 2))
        self._update_and_draw_penalty_popups(env, rx, ry, rw)

    def _draw_hud(self, env: Any) -> None:
        """Render HUD telemetry dashboard, G-meter, slip angle, and progress gauges."""
        state = env.model.state
        telem = env.model.latest_telemetry
        frenet = env._latest_frenet
        surf = env._latest_surface
        speed_mps = state.speed
        speed_kmh = speed_mps * 3.6

        # Draw Option A Top-Center Timing Ribbon
        self._draw_timing_ribbon(env)

        # ------------------------------------------------------------------
        # Top-Left Telemetry Card (Streamlined Option A: 260 x 215)
        # ------------------------------------------------------------------
        card_w, card_h = 260, 215
        card_surf = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        pygame.draw.rect(card_surf, COLOR_HUD_BG, (0, 0, card_w, card_h), border_radius=8)
        pygame.draw.rect(card_surf, COLOR_HUD_BORDER, (0, 0, card_w, card_h), width=1, border_radius=8)
        self.surface.blit(card_surf, (16, 16))

        # Title
        title_text = self.font_medium.render("APEX TELEMETRY", True, COLOR_TEXT_GOLD)
        self.surface.blit(title_text, (28, 24))

        # Speed Readout
        speed_val_text = self.font_large.render(f"{speed_kmh:5.1f} km/h", True, COLOR_TEXT_WHITE)
        speed_mps_text = self.font_small.render(f"({speed_mps:.1f} m/s)", True, COLOR_TEXT_GRAY)
        cmd_latest = env.model.latest_command
        gear_str = "R" if env.model.gear == "R" or state.v_x < -0.05 else "D"
        gear_color = COLOR_TEXT_RED if gear_str == "R" else COLOR_TEXT_GREEN
        gear_text = self.font_large.render(f"[{gear_str}]", True, gear_color)
        self.surface.blit(speed_val_text, (28, 48))
        self.surface.blit(gear_text, (215, 48))
        self.surface.blit(speed_mps_text, (150, 56))

        # Track Progress & Cross-track error
        total_len = env.track.total_length
        s_curr = frenet.s if frenet is not None else 0.0
        ey_curr = frenet.e_y if frenet is not None else 0.0
        epsi_deg = math.degrees(frenet.e_psi) if frenet is not None else 0.0
        pct = (s_curr / total_len) * 100.0 if total_len > 0 else 0.0

        prog_text = self.font_small.render(f"Track: {s_curr:5.1f} / {total_len:.1f} m ({pct:.1f}%)", True, COLOR_TEXT_WHITE)
        err_text = self.font_small.render(f"e_y: {ey_curr:+5.2f} m | e_psi: {epsi_deg:+5.1f}°", True, COLOR_TEXT_WHITE)
        self.surface.blit(prog_text, (28, 74))
        self.surface.blit(err_text, (28, 90))

        # Steer dial & Sideslip (compact)
        steer_deg = math.degrees(state.delta)
        steer_text = self.font_small.render(f"Steer: {steer_deg:+5.1f}°", True, COLOR_TEXT_GOLD)
        self.surface.blit(steer_text, (28, 108))

        # Compact circular steering dial
        dial_cx, dial_cy, dial_r = 118, 114, 8
        pygame.draw.circle(self.surface, (30, 35, 45), (dial_cx, dial_cy), dial_r)
        pygame.draw.circle(self.surface, (80, 95, 115), (dial_cx, dial_cy), dial_r, 1)
        pygame.draw.line(self.surface, (140, 150, 165), (dial_cx, dial_cy - dial_r), (dial_cx, dial_cy - dial_r + 3), 1)

        ptr_angle = -math.pi / 2.0 - state.delta
        nx = dial_cx + int((dial_r - 2) * math.cos(ptr_angle))
        ny = dial_cy + int((dial_r - 2) * math.sin(ptr_angle))
        pygame.draw.line(self.surface, (255, 225, 0), (dial_cx, dial_cy), (nx, ny), 2)
        pygame.draw.circle(self.surface, (255, 240, 100), (dial_cx, dial_cy), 2)

        # Sideslip
        beta_deg = math.degrees(state.beta)
        slip_color = COLOR_TEXT_RED if abs(beta_deg) > 6.0 else COLOR_TEXT_WHITE
        slip_text = self.font_small.render(f"Sideslip: {beta_deg:+5.1f}°", True, slip_color)
        self.surface.blit(slip_text, (136, 108))

        # Mini control bars: Throttle, Brake, Steer
        act = env.prev_action
        steer_norm = float(act[0])
        u_long = float(act[1])
        if cmd_latest is not None:
            throttle_val = cmd_latest.throttle
            brake_val = cmd_latest.brake
        else:
            throttle_val = max(0.0, u_long)
            brake_val = max(0.0, -u_long)

        bx, by, bh = 28, 128, 8
        # Throttle bar
        pygame.draw.rect(self.surface, (50, 50, 50), (bx, by, 65, bh))
        pygame.draw.rect(self.surface, COLOR_TEXT_GREEN, (bx, by, int(65 * throttle_val), bh))
        th_lbl = self.font_tiny.render(f"THR {int(throttle_val*100)}%", True, COLOR_TEXT_GREEN)
        self.surface.blit(th_lbl, (bx, by + 10))

        # Brake bar
        bx_brk = bx + 75
        pygame.draw.rect(self.surface, (50, 50, 50), (bx_brk, by, 65, bh))
        pygame.draw.rect(self.surface, COLOR_TEXT_RED, (bx_brk, by, int(65 * brake_val), bh))
        brk_lbl = self.font_tiny.render(f"BRK {int(brake_val*100)}%", True, COLOR_TEXT_RED)
        self.surface.blit(brk_lbl, (bx_brk, by + 10))

        # Steer bar
        bx_str = bx + 150
        pygame.draw.rect(self.surface, (50, 50, 50), (bx_str, by, 70, bh))
        str_w = int(35 * steer_norm)
        if str_w >= 0:
            pygame.draw.rect(self.surface, COLOR_LIDAR_RAY, (bx_str + 35, by, str_w, bh))
        else:
            pygame.draw.rect(self.surface, COLOR_LIDAR_RAY, (bx_str + 35 + str_w, by, -str_w, bh))
        str_lbl = self.font_tiny.render(f"STR {steer_norm:+0.2f}", True, COLOR_LIDAR_RAY)
        self.surface.blit(str_lbl, (bx_str, by + 10))

        # Surface status badge
        surf_type = surf.surface_type if surf is not None else SurfaceType.TARMAC
        surf_mu = surf.mu if surf is not None else 1.0
        badge_color, badge_text = self._get_surface_badge(surf_type, surf_mu)
        badge_rendered = self.font_small.render(badge_text, True, (255, 255, 255))
        badge_w, badge_h = badge_rendered.get_width() + 16, 20
        badge_x, badge_y = 28, 154
        pygame.draw.rect(self.surface, badge_color, (badge_x, badge_y, badge_w, badge_h), border_radius=4)
        self.surface.blit(badge_rendered, (badge_x + 8, badge_y + 3))

        # Keystroke indicator boxes: [W] [A] [S] [D]
        keys_lbl = self.font_tiny.render("KEYS", True, COLOR_TEXT_GRAY)
        self.surface.blit(keys_lbl, (28, 185))

        keys_pressed = self.keys_pressed
        keys_spec = [
            ("W", keys_pressed.get("w", False), 28),
            ("A", keys_pressed.get("a", False), 28),
            ("S", keys_pressed.get("s", False), 28),
            ("D", keys_pressed.get("d", False), 28),
        ]
        kx = 68
        ky = 180
        box_h = 22
        for label, is_active, box_w in keys_spec:
            box_rect = pygame.Rect(kx, ky, box_w, box_h)
            if is_active:
                bg_col = (0, 190, 140)
                border_col = (60, 255, 210)
                text_col = (10, 30, 20)
            else:
                bg_col = (30, 35, 42)
                border_col = (65, 75, 90)
                text_col = (130, 140, 155)

            pygame.draw.rect(self.surface, bg_col, box_rect, border_radius=4)
            pygame.draw.rect(self.surface, border_col, box_rect, width=1, border_radius=4)
            txt_surf = self.font_tiny.render(label, True, text_col)
            tx = kx + (box_w - txt_surf.get_width()) // 2
            ty = ky + (box_h - txt_surf.get_height()) // 2
            self.surface.blit(txt_surf, (tx, ty))
            kx += box_w + 5

        # ------------------------------------------------------------------
        # Top-Right G-Meter Diagram (Circular friction circle)
        # ------------------------------------------------------------------
        g_panel_w, g_panel_h = 130, 130
        gx = self.screen_width - g_panel_w - 16
        gy = 16
        g_surf = pygame.Surface((g_panel_w, g_panel_h), pygame.SRCALPHA)
        pygame.draw.rect(g_surf, COLOR_HUD_BG, (0, 0, g_panel_w, g_panel_h), border_radius=8)
        pygame.draw.rect(g_surf, COLOR_HUD_BORDER, (0, 0, g_panel_w, g_panel_h), width=1, border_radius=8)
        self.surface.blit(g_surf, (gx, gy))

        # G-circle center
        cx, cy = gx + g_panel_w // 2, gy + g_panel_h // 2 + 6
        r_1g = 36
        pygame.draw.circle(self.surface, (70, 75, 85), (cx, cy), r_1g, 1)
        pygame.draw.circle(self.surface, (90, 100, 115), (cx, cy), int(r_1g * 1.5), 1)
        pygame.draw.line(self.surface, (60, 65, 75), (cx - 48, cy), (cx + 48, cy), 1)
        pygame.draw.line(self.surface, (60, 65, 75), (cx, cy - 48), (cx, cy + 48), 1)

        # Acceleration point (ax forward, ay left)
        # 1g = 9.81 m/s^2
        ax_g = telem.a_x / 9.81
        ay_g = telem.a_y / 9.81
        dot_x = int(cx - ay_g * r_1g)
        dot_y = int(cy - ax_g * r_1g)
        pygame.draw.circle(self.surface, COLOR_TEXT_RED, (dot_x, dot_y), 4)

        g_title = self.font_tiny.render(f"G-METER ({math.hypot(ax_g, ay_g):.2f}g)", True, COLOR_TEXT_GOLD)
        self.surface.blit(g_title, (gx + 12, gy + 8))

        # ------------------------------------------------------------------
        # Demonstration Recording Status Badge: ● REC [0412 steps]
        # ------------------------------------------------------------------
        if self.is_recording:
            # Pulsing color animation between crimson and blazing neon red
            ticks = pygame.time.get_ticks()
            pulse_val = 0.5 + 0.5 * math.sin(ticks * 0.008)
            r_val = int(185 + 70 * pulse_val)
            pulse_bg = (r_val, 20, 28, 230)
            pulse_border = (255, int(90 + 110 * pulse_val), int(90 + 110 * pulse_val))

            rec_badge_str = f"● REC [{self.recording_step_count:04d} steps]"
            rec_rendered = self.font_medium.render(rec_badge_str, True, (255, 255, 255))
            rb_w = rec_rendered.get_width() + 24
            rb_h = 32
            rb_x = (self.screen_width - rb_w) // 2
            rb_y = 58

            rec_surf = pygame.Surface((rb_w, rb_h), pygame.SRCALPHA)
            pygame.draw.rect(rec_surf, pulse_bg, (0, 0, rb_w, rb_h), border_radius=6)
            pygame.draw.rect(rec_surf, pulse_border, (0, 0, rb_w, rb_h), width=2, border_radius=6)
            self.surface.blit(rec_surf, (rb_x, rb_y))
            self.surface.blit(rec_rendered, (rb_x + 12, rb_y + (rb_h - rec_rendered.get_height()) // 2))

        # Bottom help text
        help_txt = self.font_tiny.render("[W/S] Throttle/Brake  [A/D] Steer  [R] Restart  Close window to quit", True, COLOR_TEXT_GRAY)
        self.surface.blit(help_txt, (16, self.screen_height - 24))

    def _get_surface_badge(self, surface_type: SurfaceType, mu: float) -> Tuple[Tuple[int, int, int], str]:
        """Return badge background color and label for current surface."""
        if surface_type == SurfaceType.TARMAC:
            return (40, 140, 60), f"TARMAC  mu={mu:.2f}"
        elif surface_type == SurfaceType.WET_PATCH:
            return (30, 90, 180), f"WET PATCH  mu={mu:.2f}"
        elif surface_type == SurfaceType.KERB:
            return (180, 140, 30), f"KERB  mu={mu:.2f}"
        elif surface_type == SurfaceType.SAND:
            return (190, 60, 30), f"SAND TRAP  mu={mu:.2f} (SLOWDOWN)"
        else:
            return (160, 80, 30), f"GRASS  mu={mu:.2f} (SLOWDOWN)"

    def close(self) -> None:
        """Cleanly close Pygame display resources."""
        if pygame.display.get_init():
            pygame.display.quit()
        if pygame.font.get_init():
            pygame.font.quit()
        pygame.quit()
