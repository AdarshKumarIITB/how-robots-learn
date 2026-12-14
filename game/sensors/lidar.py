"""2D planar LiDAR: 128 rays over 270 degrees, vectorized ray casting against track edges, barriers and cone circles.

Hit categories: 0 free space, 1 boundary/barrier, 2 cone.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from game.dynamics.bicycle_model import VehicleState
from game.env.obstacles import ObstacleManager
from game.env.track import ReferenceTrack


NUM_RAYS = 128
FOV_DEG = 270.0
MAX_RANGE_M = 80.0
BEAM_RADIUS_M = 0.05  # finite beam thickness so cones cannot fall between rays


@dataclass
class LidarScan:
    """One scan: ranges (m), ranges / max range, hit mask, hit category per ray, and world hit points."""

    ranges: np.ndarray
    normalized_ranges: np.ndarray
    valid_hits: np.ndarray
    hit_categories: np.ndarray
    hit_points: np.ndarray


def _rdp_simplify(pts: np.ndarray, epsilon: float = 0.03) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification (epsilon = max perpendicular deviation, m)."""
    if len(pts) <= 2:
        return pts
    d = pts[-1] - pts[0]
    norm = math.hypot(d[0], d[1])
    if norm < 1e-8:
        dist = np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])
    else:
        # Perpendicular distance = |(x2 - x1)(y1 - y0) - (x1 - x0)(y2 - y1)| / norm
        dist = np.abs(d[0] * (pts[0, 1] - pts[:, 1]) - (pts[0, 0] - pts[:, 0]) * d[1]) / norm
    idx = int(np.argmax(dist))
    if dist[idx] > epsilon:
        left = _rdp_simplify(pts[: idx + 1], epsilon)
        right = _rdp_simplify(pts[idx:], epsilon)
        return np.vstack([left[:-1], right])
    else:
        return np.vstack([pts[0], pts[-1]])


class LidarSensor:
    """Vectorized 2D LiDAR simulator."""

    def __init__(self, track: ReferenceTrack) -> None:
        self.track = track

        # Fixed ray angles in vehicle body frame: -135 to +135 degrees
        half_fov = math.radians(FOV_DEG) / 2.0
        self.ray_angles = np.linspace(-half_fov, half_fov, NUM_RAYS, dtype=np.float32)
        self._cos_angles = np.cos(self.ray_angles)
        self._sin_angles = np.sin(self.ray_angles)
        self._ray_dirs_body = np.column_stack([self._cos_angles, self._sin_angles])

        # Precompute and simplify static track boundary and outer barrier segments
        self._precompute_static_segments()

    def _precompute_static_segments(self) -> None:
        """Precompute and simplify static boundary and barrier segments for fast raycasting."""
        # Simplify polylines with 8 cm tolerance (comparable to beam radius 0.05m)
        p_left = _rdp_simplify(self.track._left_poly, epsilon=0.08)
        p_right = _rdp_simplify(self.track._right_poly, epsilon=0.08)

        b_left_raw, b_right_raw = self.track.get_barrier_segments()
        # Convert barrier segments to polylines
        b_left_poly = np.vstack([b_left_raw[:, 0], b_left_raw[-1, 1]])
        b_right_poly = np.vstack([b_right_raw[:, 0], b_right_raw[-1, 1]])
        p_b_left = _rdp_simplify(b_left_poly, epsilon=0.08)
        p_b_right = _rdp_simplify(b_right_poly, epsilon=0.08)

        segs_l = np.stack([p_left[:-1], p_left[1:]], axis=1)
        segs_r = np.stack([p_right[:-1], p_right[1:]], axis=1)
        segs_bl = np.stack([p_b_left[:-1], p_b_left[1:]], axis=1)
        segs_br = np.stack([p_b_right[:-1], p_b_right[1:]], axis=1)

        self._static_segs = np.vstack([segs_l, segs_r, segs_bl, segs_br]).astype(np.float32)
        self._static_cats = np.ones(len(self._static_segs), dtype=np.int32)  # Category 1

        # Precompute static segment AABBs for O(1) candidate pruning
        self._static_seg_min = np.minimum(self._static_segs[:, 0], self._static_segs[:, 1])
        self._static_seg_max = np.maximum(self._static_segs[:, 0], self._static_segs[:, 1])

    def step(self, vehicle_state: VehicleState, obstacles: ObstacleManager) -> LidarScan:
        """Scan from the current vehicle pose against the static map and the obstacle manager's cones."""
        x = vehicle_state.x
        y = vehicle_state.y
        psi = vehicle_state.psi

        max_range = MAX_RANGE_M
        beam_radius = BEAM_RADIUS_M
        num_rays = NUM_RAYS

        # 1. Spatial AABB candidate pruning for static boundary segments
        in_box = (
            (self._static_seg_max[:, 0] >= x - max_range)
            & (self._static_seg_min[:, 0] <= x + max_range)
            & (self._static_seg_max[:, 1] >= y - max_range)
            & (self._static_seg_min[:, 1] <= y + max_range)
        )
        all_segs = self._static_segs[in_box]
        all_cats = self._static_cats[in_box]

        # 2. Extract obstacle geometry (circle tangency)
        circle_centers: list[Tuple[float, float]] = []
        circle_radii: list[float] = []
        circle_cats: list[int] = []

        for obs in obstacles.obstacles:
            dx = obs.pos[0] - x
            dy = obs.pos[1] - y
            dist_sq = dx * dx + dy * dy
            # Quick bounding radius check
            if dist_sq > (max_range + 5.0) ** 2:
                continue

            # Cones are modeled with circle tangency + beam radius (semantic category 2)
            circle_centers.append(obs.pos)
            circle_radii.append(obs.radius + beam_radius)
            circle_cats.append(2)

        # 3. Vectorized ray-segment intersection
        # Transform segments to vehicle body frame: origin at (0, 0), heading along +X
        cos_p = math.cos(psi)
        sin_p = math.sin(psi)
        R_rot = np.array([[cos_p, sin_p], [-sin_p, cos_p]], dtype=np.float32)

        A_world = all_segs[:, 0]
        B_world = all_segs[:, 1]
        car_pos_f32 = np.array([x, y], dtype=np.float32)
        A_body = (A_world - car_pos_f32) @ R_rot.T  # (M, 2)
        B_body = (B_world - car_pos_f32) @ R_rot.T  # (M, 2)
        V_body = B_body - A_body                        # (M, 2)

        # Ray directions in body frame: (N, 2)
        D_x = self._ray_dirs_body[:, 0:1]  # (N, 1)
        D_y = self._ray_dirs_body[:, 1:2]  # (N, 1)

        # 2D cross product: W = D_x * V_y - D_y * V_x (N, M)
        W = D_x * V_body[None, :, 1] - D_y * V_body[None, :, 0]
        W_safe = np.where(np.abs(W) < 1e-6, np.inf, W)

        # Distance along ray t: t * W = A_x * V_y - A_y * V_x (M,)
        num_t = A_body[:, 0] * V_body[:, 1] - A_body[:, 1] * V_body[:, 0]
        t = num_t[None, :] / W_safe  # (N, M)

        # Fraction along segment u: u * W = D_y * A_x - D_x * A_y (N, M)
        num_u = D_y * A_body[None, :, 0] - D_x * A_body[None, :, 1]
        u = num_u / W_safe  # (N, M)

        # Valid intersection condition
        valid_mask = (u >= 0.0) & (u <= 1.0) & (t > 1e-4) & (t <= max_range)
        t_valid = np.where(valid_mask, t, np.inf)

        # Find closest segment hit per ray
        if len(all_segs):
            best_idx = np.argmin(t_valid, axis=1)
            best_t = t_valid[np.arange(num_rays), best_idx]
            best_cat = np.where(best_t <= max_range, all_cats[best_idx], 0)
        else:
            # An empty map region may still contain circle obstacles below.
            best_t = np.full(num_rays, np.inf, dtype=np.float32)
            best_cat = np.zeros(num_rays, dtype=np.int32)

        # 4. Ray-circle tangency intersection (for cones / circles)
        if len(circle_centers) > 0:
            circ_pts = np.array(circle_centers, dtype=np.float32)
            circ_body = (circ_pts - car_pos_f32) @ R_rot.T  # (K, 2)
            c_x = circ_body[:, 0]  # (K,)
            c_y = circ_body[:, 1]  # (K,)
            circ_r_sq = np.array(circle_radii, dtype=np.float32) ** 2  # (K,)
            circ_dist_sq = c_x**2 + c_y**2  # (K,)

            # For each circle, test against all rays: (N, K)
            # Projection along ray: t_proj = D_x * c_x + D_y * c_y
            t_proj = D_x * c_x[None, :] + D_y * c_y[None, :]  # (N, K)
            # Perpendicular distance squared: d_perp^2 = dist_sq - t_proj^2
            d_perp_sq = circ_dist_sq[None, :] - t_proj**2

            # Valid hit when d_perp_sq <= R_eff^2 and circle is in front of ray
            hit_circ = (d_perp_sq <= circ_r_sq[None, :]) & (
                t_proj + np.sqrt(np.maximum(0.0, circ_r_sq[None, :] - d_perp_sq)) > 0.0
            )
            half_chord = np.sqrt(np.maximum(0.0, circ_r_sq[None, :] - d_perp_sq))
            t_circ = np.maximum(0.0, t_proj - half_chord)
            t_circ_valid = np.where(hit_circ & (t_circ <= max_range), t_circ, np.inf)

            best_circ_idx = np.argmin(t_circ_valid, axis=1)
            best_circ_t = t_circ_valid[np.arange(num_rays), best_circ_idx]
            circ_cats_arr = np.array(circle_cats, dtype=np.int32)

            # Update rays where circle hit is closer than segment hit
            circle_closer = best_circ_t < best_t
            best_t = np.where(circle_closer, best_circ_t, best_t)
            best_cat = np.where(circle_closer, circ_cats_arr[best_circ_idx], best_cat)

        # 5. Build output LidarScan
        valid_hits = best_t <= max_range
        ranges = np.where(valid_hits, best_t, max_range).astype(np.float32)
        normalized_ranges = (ranges / max_range).astype(np.float32)
        hit_categories = np.where(valid_hits, best_cat, 0).astype(np.int32)

        # World coordinates of hit points
        world_angles = psi + self.ray_angles
        hit_points = np.column_stack(
            [x + ranges * np.cos(world_angles), y + ranges * np.sin(world_angles)]
        ).astype(np.float32)

        return LidarScan(
            ranges=ranges,
            normalized_ranges=normalized_ranges,
            valid_hits=valid_hits,
            hit_categories=hit_categories,
            hit_points=hit_points,
        )
