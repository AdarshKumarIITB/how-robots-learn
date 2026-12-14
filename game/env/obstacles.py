"""Cones, the outer barrier fence, and exact vehicle collision checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from game.dynamics.parameters import VehicleParameters
from game.dynamics.bicycle_model import VehicleState
from game.env.track import FrenetPose, ReferenceTrack


@dataclass
class Obstacle:
    """A static circular cone that slides away once dislodged by the car."""

    pos: Tuple[float, float] = (0.0, 0.0)
    vel: Tuple[float, float] = (0.0, 0.0)
    radius: float = 0.25
    category: str = "cone"
    obstacle_id: str = ""
    is_dislodged: bool = False
    knock_vel: Tuple[float, float] = (0.0, 0.0)
    knock_angle: float = 0.0

    def step(self, dt: float) -> None:
        """Slide a dislodged cone forward by dt with friction damping."""
        if self.is_dislodged:
            # Advance cone position by knock_vel * dt
            self.pos = (
                self.pos[0] + self.knock_vel[0] * dt,
                self.pos[1] + self.knock_vel[1] * dt,
            )
            # Apply friction damping: knock_vel *= max(0.0, 1.0 - 5.0 * dt)
            damp = max(0.0, 1.0 - 5.0 * dt)
            self.knock_vel = (self.knock_vel[0] * damp, self.knock_vel[1] * damp)
            if math.hypot(self.knock_vel[0], self.knock_vel[1]) < 1e-3:
                self.knock_vel = (0.0, 0.0)


def _segments_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> bool:
    """Check if 2D line segment p1-p2 intersects segment p3-p4."""
    def _ccw(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    return (_ccw(p1, p3, p4) != _ccw(p2, p3, p4)) and (_ccw(p1, p2, p3) != _ccw(p1, p2, p4))


def _point_in_convex_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    """Check if 2D point lies inside convex CCW polygon."""
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        cross = (p2[0] - p1[0]) * (pt[1] - p1[1]) - (p2[1] - p1[1]) * (pt[0] - p1[0])
        if cross < -1e-9:
            return False
    return True


class OuterBarrier:
    """Outer boundary fence around entire circuit runoff preventing escape."""

    def __init__(self, track: ReferenceTrack) -> None:
        """Initialize outer barrier from reference track geometry."""
        self.track = track
        self.left_segments, self.right_segments = track.get_barrier_segments()

        # Precompute axis-aligned bounding boxes (AABBs) for O(1) segment pruning
        all_segs = np.vstack([self.left_segments, self.right_segments])  # (2*N, 2, 2)
        self.segments = all_segs
        self.seg_min = np.minimum(all_segs[:, 0, :], all_segs[:, 1, :])  # (2*N, 2)
        self.seg_max = np.maximum(all_segs[:, 0, :], all_segs[:, 1, :])  # (2*N, 2)

    def check_collision(self, vehicle_corners: np.ndarray) -> bool:
        """Check if vehicle bounding box intersects any outer barrier segment.

        Args:
            vehicle_corners: (4, 2) array of vehicle corners in world coordinates.

        Returns:
            True if vehicle intersects or crosses an outer barrier segment.
        """
        v_min = np.min(vehicle_corners, axis=0)
        v_max = np.max(vehicle_corners, axis=0)

        # 1. AABB candidate filter
        overlap = ~(
            (self.seg_max[:, 0] < v_min[0])
            | (self.seg_min[:, 0] > v_max[0])
            | (self.seg_max[:, 1] < v_min[1])
            | (self.seg_min[:, 1] > v_max[1])
        )

        candidate_indices = np.nonzero(overlap)[0]
        if len(candidate_indices) == 0:
            return False

        # 2. Exact segment-box intersection test on candidate segments
        for idx in candidate_indices:
            p1 = self.segments[idx, 0]
            p2 = self.segments[idx, 1]

            # Check segment against each of the 4 vehicle edges
            for i in range(4):
                c1 = vehicle_corners[i]
                c2 = vehicle_corners[(i + 1) % 4]
                if _segments_intersect(p1, p2, c1, c2):
                    return True

            # Check if barrier endpoint lies inside vehicle box
            if _point_in_convex_polygon(p1, vehicle_corners) or _point_in_convex_polygon(
                p2, vehicle_corners
            ):
                return True

        return False


@dataclass
class CollisionResult:
    """Detailed result of a collision check."""

    collided: bool = False
    is_lethal: bool = False
    obstacle_type: Optional[str] = None  # 'cone' or 'barrier'
    obstacle_id: Optional[str] = None
    hit_obstacle: Optional[Obstacle] = None
    details: Dict[str, Any] = field(default_factory=dict)


def generate_dynamic_cones(track: ReferenceTrack, rng: np.random.RandomState) -> List[Obstacle]:
    """Randomly place 9-13 cones in four track sectors, always leaving a passable gap.

    Cones are at least 14 m apart along the track, with lateral offsets 1.0-2.2 m
    alternating left and right (track half-width 4.0 m).
    """
    n_cones = int(rng.randint(9, 14))

    sectors = [
        (170.0, 235.0),  # Hairpin sector (65m)
        (280.0, 360.0),  # Chicane sector (80m)
        (460.0, 560.0),  # Back-straight sector (100m)
        (620.0, 720.0),  # Sweeping curve sector (100m)
    ]

    counts = [2, 3, 3, 1]
    extra = n_cones - 9
    if extra > 0:
        chosen = rng.choice(4, size=extra, replace=False)
        for idx in chosen:
            counts[idx] += 1

    d_min = 14.2  # Guarantees |Delta s| >= 14.0 m with floating-point cushion
    all_s: List[float] = []
    for (s_min, s_max), n in zip(sectors, counts):
        if n == 1:
            all_s.append(float(rng.uniform(s_min, s_max)))
        else:
            free_span = (s_max - s_min) - (n - 1) * d_min
            u = np.sort(rng.uniform(0.0, free_span, size=n))
            for i in range(n):
                all_s.append(float(s_min + u[i] + i * d_min))

    all_s.sort()

    start_sign = 1.0 if rng.uniform() < 0.5 else -1.0
    obstacles: List[Obstacle] = []
    for i, s in enumerate(all_s):
        sign = start_sign if (i % 2 == 0) else -start_sign
        ey_mag = float(rng.uniform(1.0, 2.2))
        ey = sign * ey_mag
        x, y, _ = track.to_cartesian(s, ey)
        obstacles.append(
            Obstacle(
                pos=(x, y),
                radius=0.25,
                category="cone",
                obstacle_id=f"cone_dyn_{i}",
            )
        )

    return obstacles


class ObstacleManager:
    """Holds the cones and checks the vehicle against them and the barrier."""

    def __init__(self, track: ReferenceTrack) -> None:
        self.track = track
        self.outer_barrier = OuterBarrier(self.track)
        self.obstacles: List[Obstacle] = []

    def load_dynamic_cones(self, rng: np.random.RandomState) -> None:
        """Replace the cones with a freshly generated random layout."""
        self.obstacles = generate_dynamic_cones(self.track, rng)

    def step(self, dt: float) -> None:
        """Advance dislodged cones by dt."""
        for obs in self.obstacles:
            obs.step(dt)

    @staticmethod
    def get_vehicle_corners(
        state: VehicleState, params: VehicleParameters
    ) -> np.ndarray:
        """Compute 4 corners of vehicle oriented bounding box (OBB) in world frame.

        Corner order: [FL, RL, RR, FR] counter-clockwise.
        Accounts for CG offset relative to the geometric center of the body.
        """
        # Center of bounding box relative to CG
        x_offset = (params.lf - params.lr) / 2.0
        hl = params.length / 2.0
        hw = params.width / 2.0

        # Local body corners: [FL, RL, RR, FR]
        local = np.array([
            [x_offset + hl, hw],
            [x_offset - hl, hw],
            [x_offset - hl, -hw],
            [x_offset + hl, -hw],
        ], dtype=np.float64)

        cos_p = math.cos(state.psi)
        sin_p = math.sin(state.psi)
        R = np.array([[cos_p, -sin_p], [sin_p, cos_p]], dtype=np.float64)
        return (local @ R.T) + np.array([state.x, state.y], dtype=np.float64)

    def check_collision(
        self,
        vehicle_state: VehicleState,
        vehicle_params: VehicleParameters,
        frenet_pose: FrenetPose,
    ) -> CollisionResult:
        """Check the vehicle against the outer barrier (lethal) and cones (non-lethal).

        Args:
            vehicle_state: Current vehicle state (x, y, psi, ...).
            vehicle_params: Vehicle physical geometry (length, width, lf, lr).
            frenet_pose: The vehicle's FrenetPose on the track.

        Returns:
            CollisionResult detailing whether a collision occurred, lethality, and obstacle hit.
        """
        v_corners = self.get_vehicle_corners(vehicle_state, vehicle_params)

        # 1. Exact barrier fence plus conservative containment. This is always
        # evaluated; configurable barrier distances make a fixed e_y gate unsafe.
        if self.outer_barrier.check_collision(v_corners):
            return CollisionResult(
                collided=True,
                is_lethal=True,
                obstacle_type="barrier",
                obstacle_id="outer_barrier",
            )

        w_bar_left, w_bar_right = self.track.get_barrier_distance(frenet_pose.s)
        half_diagonal = 0.5 * math.hypot(vehicle_params.length, vehicle_params.width)
        if frenet_pose.e_y > w_bar_left + half_diagonal or frenet_pose.e_y < -w_bar_right - half_diagonal:
            return CollisionResult(
                collided=True,
                is_lethal=True,
                obstacle_type="barrier",
                obstacle_id="outer_barrier_envelope",
            )

        # 2. Check collisions with active obstacles
        x_offset = (vehicle_params.lf - vehicle_params.lr) / 2.0
        hl = vehicle_params.length / 2.0
        hw = vehicle_params.width / 2.0
        cos_p = math.cos(vehicle_state.psi)
        sin_p = math.sin(vehicle_state.psi)

        cone_collision: Optional[CollisionResult] = None
        max_penetration = -1.0

        for obs in self.obstacles:
            if obs.category == "cone" and obs.is_dislodged:
                continue
            # Transform circle center into vehicle local body frame
            dx = obs.pos[0] - vehicle_state.x
            dy = obs.pos[1] - vehicle_state.y
            bx = cos_p * dx + sin_p * dy - x_offset
            by = -sin_p * dx + cos_p * dy

            # Find closest point on vehicle bounding box
            cx = min(max(bx, -hl), hl)
            cy = min(max(by, -hw), hw)

            dist_sq = (bx - cx) ** 2 + (by - cy) ** 2
            if dist_sq <= obs.radius**2:
                dist = math.sqrt(dist_sq)
                pen = obs.radius - dist
                if pen > max_penetration:
                    closest_body = np.array([cx + x_offset, cy], dtype=np.float64)
                    rotation = np.array([[cos_p, -sin_p], [sin_p, cos_p]], dtype=np.float64)
                    contact_world = rotation @ closest_body + np.array(
                        [vehicle_state.x, vehicle_state.y], dtype=np.float64
                    )
                    normal = contact_world - np.asarray(obs.pos, dtype=np.float64)
                    norm = float(np.linalg.norm(normal))
                    if norm <= 1e-9:
                        normal = np.array(
                            [vehicle_state.x - obs.pos[0], vehicle_state.y - obs.pos[1]],
                            dtype=np.float64,
                        )
                        norm = float(np.linalg.norm(normal))
                    if norm <= 1e-9:
                        normal = np.array([-cos_p, -sin_p], dtype=np.float64)
                    else:
                        normal /= norm
                    max_penetration = pen
                    cone_collision = CollisionResult(
                        collided=True,
                        is_lethal=False,
                        obstacle_type=obs.category,
                        obstacle_id=obs.obstacle_id,
                        hit_obstacle=obs,
                        details={
                            "contact_point": contact_world.tolist(),
                            "contact_normal": normal.tolist(),
                        },
                    )

        if cone_collision is not None:
            return cone_collision

        return CollisionResult()
