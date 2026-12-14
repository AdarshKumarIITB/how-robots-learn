"""Ego-centric bird's-eye-view grid: (8, 96, 96) float32, 1 m cells, heading up.

The car sits at row 80, col 48 (80 m ahead, 16 m behind, 48 m to each side).
Channels: 0 drivable, 1 boundaries/barriers, 2 centerline, 3 obstacle occupancy,
4 and 5 obstacle velocity (longitudinal, lateral), 6 wet-patch mask (1 on the wet patch), 7 in-map mask.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.ndimage import binary_dilation

from game.dynamics.bicycle_model import VehicleState
from game.env.obstacles import ObstacleManager
from game.env.surface import SurfaceField
from game.env.track import ReferenceTrack


GRID_HEIGHT = 96
GRID_WIDTH = 96
RESOLUTION_M = 1.0  # meters per cell
FORWARD_RANGE_M = 80.0
CG_ROW = 80  # grid cell holding the vehicle CG
CG_COL = 48


class BEVSensor:
    """Ego-centric BEV rasterizer."""

    def __init__(self, track: ReferenceTrack, surface_field: SurfaceField) -> None:
        self.track = track
        self.surface_field = surface_field

        # Longitudinal and lateral distances in ego frame (meters)
        # Heading is along positive Y (Up, decreasing row index)
        row_grid, col_grid = np.indices((GRID_HEIGHT, GRID_WIDTH), dtype=np.float32)
        self._d_long = (float(CG_ROW) - row_grid) * RESOLUTION_M
        self._d_lat = (col_grid - float(CG_COL)) * RESOLUTION_M

        # Precompute world maps for static elements (drivable, boundary, centerline, wet patch)
        self._precompute_world_maps()

    def update_surface_field(self, surface_field: SurfaceField) -> None:
        """Update active surface field and refresh precomputed world maps."""
        self.surface_field = surface_field
        self._precompute_world_maps()

    def _precompute_world_maps(self) -> None:
        """Precompute high-resolution global maps for static track elements."""
        res_world = 0.5  # 0.5 m resolution for fine world rasterization
        self._res_world = res_world
        self._inv_res = 1.0 / res_world

        geometry = np.vstack([self.track._barrier_left_poly, self.track._barrier_right_poly,
                              self.track._left_poly, self.track._right_poly])
        margin = FORWARD_RANGE_M + 5.0
        self._x_min = math.floor((float(geometry[:, 0].min()) - margin) / res_world) * res_world
        self._x_max = math.ceil((float(geometry[:, 0].max()) + margin) / res_world) * res_world
        self._y_min = math.floor((float(geometry[:, 1].min()) - margin) / res_world) * res_world
        self._y_max = math.ceil((float(geometry[:, 1].max()) + margin) / res_world) * res_world
        sf = self.surface_field
        half_width = self.track.half_width
        kerb_edge = half_width + sf.kerb_width

        W_px = int((self._x_max - self._x_min) / res_world)
        H_px = int((self._y_max - self._y_min) / res_world)
        self._W_px = W_px
        self._H_px = H_px

        drivable_map = np.zeros((H_px, W_px), dtype=np.float32)
        wet_mask = np.zeros((H_px, W_px), dtype=np.float32)
        boundary_raw = np.zeros((H_px, W_px), dtype=bool)
        centerline_raw = np.zeros((H_px, W_px), dtype=bool)

        # Finely sample track centerline
        s_eval = np.linspace(0.0, self.track.total_length, 8000, endpoint=False)
        xs = self.track._cs_x(s_eval)
        ys = self.track._cs_y(s_eval)
        dx = self.track._cs_x(s_eval, 1)
        dy = self.track._cs_y(s_eval, 1)
        t_mag = np.hypot(dx, dy)
        nx = -dy / t_mag
        ny = dx / t_mag

        # Centerline on world map (using exact rounding)
        cw_center = np.clip(np.round((xs - self._x_min) * self._inv_res).astype(int), 0, W_px - 1)
        rw_center = np.clip(np.round((ys - self._y_min) * self._inv_res).astype(int), 0, H_px - 1)
        centerline_raw[rw_center, cw_center] = True

        def in_zone(bounds: Tuple[float, float]) -> np.ndarray:
            start, end = bounds
            return ((s_eval >= start) & (s_eval <= end)) if start <= end else ((s_eval >= start) | (s_eval <= end))

        # 1. Curbs: w in [4.0, 4.8] and [-4.8, -4.0]
        kerb_samples = max(2, int(sf.kerb_width / (res_world * .5)) + 1)
        w_kerb_l = np.linspace(half_width, kerb_edge, kerb_samples)
        w_kerb_r = -w_kerb_l
        for wk in [w_kerb_l, w_kerb_r]:
            xk = xs[:, None] + wk[None, :] * nx[:, None]
            yk = ys[:, None] + wk[None, :] * ny[:, None]
            ck = np.clip(np.round((xk - self._x_min) * self._inv_res).astype(int), 0, W_px - 1)
            rk = np.clip(np.round((yk - self._y_min) * self._inv_res).astype(int), 0, H_px - 1)
            drivable_map[rk, ck] = 1.0

        # 2. Tarmac: w in [-4.0, 4.0]
        w_tarmac = np.linspace(-half_width, half_width, max(2, int(2 * half_width / (res_world * .5)) + 1))
        xt = xs[:, None] + w_tarmac[None, :] * nx[:, None]
        yt = ys[:, None] + w_tarmac[None, :] * ny[:, None]
        ct = np.clip(np.round((xt - self._x_min) * self._inv_res).astype(int), 0, W_px - 1)
        rt = np.clip(np.round((yt - self._y_min) * self._inv_res).astype(int), 0, H_px - 1)
        drivable_map[rt, ct] = 1.0

        # Wet patch on tarmac: 1.0 where s is in the wet range
        is_wet = in_zone(sf.wet_s_range)
        wet_mask[rt[is_wet], ct[is_wet]] = 1.0

        # 3. Boundary lines and outer barrier polylines
        polylines = [
            self.track._left_poly,
            self.track._right_poly,
            self.track._barrier_left_poly,
            self.track._barrier_right_poly,
        ]
        for poly in polylines:
            dp = poly[1:] - poly[:-1]
            lens = np.hypot(dp[:, 0], dp[:, 1])
            n_steps = int(np.ceil(np.max(lens) / 0.20)) + 1
            alphas = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)[:, None]
            pts = poly[:-1][None, :, :] + alphas[:, :, None] * dp[None, :, :]
            c_p = np.clip(np.round((pts[..., 0] - self._x_min) * self._inv_res).astype(int), 0, W_px - 1)
            r_p = np.clip(np.round((pts[..., 1] - self._y_min) * self._inv_res).astype(int), 0, H_px - 1)
            boundary_raw[r_p, c_p] = True

        # Dilate boundary lines and centerline with symmetric 3x3 structure (~1.0m width on 0.5m grid)
        # to ensure zero aliasing gaps when sampled on the 1.0m ego grid at any angle
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        boundary_dilated = binary_dilation(boundary_raw, structure=struct).astype(np.float32)
        centerline_dilated = binary_dilation(centerline_raw, structure=struct).astype(np.float32)

        self._world_drivable = drivable_map
        self._world_wet = wet_mask
        self._world_boundary = boundary_dilated
        self._world_centerline = centerline_dilated

    def step(self, vehicle_state: VehicleState, obstacles: ObstacleManager) -> np.ndarray:
        """Render the (8, 96, 96) float32 BEV tensor for the current vehicle state."""
        car_x = float(vehicle_state.x)
        car_y = float(vehicle_state.y)
        car_psi = float(vehicle_state.psi)

        cos_p = math.cos(car_psi)
        sin_p = math.sin(car_psi)
        H, W = GRID_HEIGHT, GRID_WIDTH
        res = RESOLUTION_M

        bev = np.zeros((8, H, W), dtype=np.float32)

        # ------------------------------------------------------------------
        # Channel 0: Drivable surface mask
        # Channel 1: Track boundaries and outer barriers occupancy
        # Channel 2: Centerline & waypoints raster
        # Channel 6: Wet-patch mask (1 on the wet patch, 0 elsewhere)
        # ------------------------------------------------------------------
        # Map ego coordinates (d_long, d_lat) to world coordinates (X, Y)
        X_world = car_x + self._d_long * cos_p + self._d_lat * sin_p
        Y_world = car_y + self._d_long * sin_p - self._d_lat * cos_p
        in_map = ((X_world >= self._x_min) & (X_world < self._x_max - self._res_world)
                  & (Y_world >= self._y_min) & (Y_world < self._y_max - self._res_world))

        c_w = np.clip(
            ((X_world - self._x_min) * self._inv_res + 0.5).astype(np.int32),
            0,
            self._W_px - 1,
        )
        r_w = np.clip(
            ((Y_world - self._y_min) * self._inv_res + 0.5).astype(np.int32),
            0,
            self._H_px - 1,
        )

        bev[0] = self._world_drivable[r_w, c_w]
        bev[1] = self._world_boundary[r_w, c_w]
        bev[2] = self._world_centerline[r_w, c_w]
        bev[6] = self._world_wet[r_w, c_w]

        # ------------------------------------------------------------------
        # Channels 3/4/5: Obstacle occupancy + ego-frame velocity on footprints
        # ------------------------------------------------------------------
        for obs in obstacles.obstacles:
            dx = obs.pos[0] - car_x
            dy = obs.pos[1] - car_y
            if dx * dx + dy * dy > (FORWARD_RANGE_M + 5.0) ** 2:
                continue

            # Obstacle velocity in ego frame (static obstacles paint zeros).
            vel = obs.knock_vel if obs.is_dislodged else obs.vel
            v_long = float(vel[0]) * cos_p + float(vel[1]) * sin_p
            v_lat = float(vel[0]) * sin_p - float(vel[1]) * cos_p

            # Cones
            d_long = dx * cos_p + dy * sin_p
            d_lat = dx * sin_p - dy * cos_p
            r_c = float(CG_ROW) - d_long / res
            c_c = float(CG_COL) + d_lat / res

            r_radius = obs.radius / res
            r_min = max(0, int(math.floor(r_c - r_radius - .5)))
            r_max = min(H - 1, int(math.ceil(r_c + r_radius + .5)))
            c_min = max(0, int(math.floor(c_c - r_radius - .5)))
            c_max = min(W - 1, int(math.ceil(c_c + r_radius + .5)))

            if r_min <= r_max and c_min <= c_max:
                rr_box, cc_box = np.ogrid[r_min : r_max + 1, c_min : c_max + 1]
                # Circle/cell-square intersection, rather than point samples.
                dr = np.maximum(np.abs(rr_box - r_c) - .5, 0.0)
                dc = np.maximum(np.abs(cc_box - c_c) - .5, 0.0)
                mask = dr * dr + dc * dc <= r_radius**2
                bev[3, r_min : r_max + 1, c_min : c_max + 1][mask] = 1.0
                bev[4, r_min : r_max + 1, c_min : c_max + 1][mask] = v_long
                bev[5, r_min : r_max + 1, c_min : c_max + 1][mask] = v_lat

        # Channel 7: finite-range visibility mask gates channels 0-6.
        bev[7] = in_map.astype(np.float32)
        bev[:7] *= bev[7]
        return bev
