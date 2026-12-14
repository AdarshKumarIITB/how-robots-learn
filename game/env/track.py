"""Closed-loop reference racing circuit: arc-length cubic splines and Frenet projection.

Coordinates: s is arc length along the centerline, e_y is lateral offset (positive = left).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import KDTree
from shapely.geometry import Polygon
from shapely.validation import make_valid


def wrap_angle(theta: float) -> float:
    """Wrap angle to [-pi, pi).

    Args:
        theta: Angle in radians.

    Returns:
        Angle wrapped to [-pi, pi).
    """
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class TrackPoint:
    """Centerline evaluation at a specific arc length s.

    Attributes:
        x: Global inertial X coordinate (m).
        y: Global inertial Y coordinate (m).
        psi: Track heading angle (rad), CCW from global X-axis.
        kappa: Signed track curvature (1/m). Positive = left turn, negative = right turn.
        normal: 2D unit normal vector pointing left [n_x, n_y] = [-t_y, t_x].
    """

    x: float
    y: float
    psi: float
    kappa: float
    normal: np.ndarray


@dataclass(frozen=True)
class FrenetPose:
    """Vehicle pose represented in Frenet curvilinear track coordinates.

    Attributes:
        s: Longitudinal arc length along centerline (m), s in [0, S_max).
        e_y: Signed lateral deviation from centerline (m). Positive = left, negative = right.
        e_psi: Heading error relative to track heading (rad), in [-pi, pi).
        psi_track: Nominal track heading angle at projected s (rad).
        kappa: Track curvature at projected s (1/m).
    """

    s: float
    e_y: float
    e_psi: float
    psi_track: float
    kappa: float


class ReferenceTrack:
    """Parametric closed-loop reference racing circuit.

    Implements Section 3.2 reference track with smooth C^2 cubic spline interpolation
    parameterized directly by arc length s in [0, S_max].
    """

    def __init__(
        self,
        waypoints: Optional[np.ndarray] = None,
        width: float = 8.0,
        kerb_width: float = 0.8,
        nominal_barrier_dist: float = 18.0,
    ) -> None:
        """Construct the reference racing circuit.

        Args:
            waypoints: Optional (N, 2) array of centerline control points. If None,
                the canonical Section 3.2 Apex circuit geometry is used.
            width: Nominal track total width (m). Default = 8.0 m (half-width 4.0 m).
            kerb_width: Additional curb width outside track boundary (m). Default = 0.8 m.
            nominal_barrier_dist: Distance from centerline to outer runoff barrier (m).
        """
        self.width = float(width)
        self.half_width = self.width / 2.0
        self.kerb_width = float(kerb_width)
        self.nominal_barrier_dist = float(nominal_barrier_dist)
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (self.width, self.kerb_width, self.nominal_barrier_dist)
        ):
            raise ValueError("Track width, kerb width and barrier distance must be finite and positive")

        if waypoints is None:
            self._waypoints = self._create_default_waypoints()
        else:
            self._waypoints = np.asarray(waypoints, dtype=np.float64)
        if self._waypoints.ndim != 2 or self._waypoints.shape[1] != 2 or len(self._waypoints) < 4:
            raise ValueError("waypoints must have shape (N, 2) with N >= 4")
        if not np.isfinite(self._waypoints).all():
            raise ValueError("waypoints must be finite")

        # Build arc-length parameterized closed periodic splines
        self._fit_arc_length_splines(self._waypoints, 2500)

        # Build KD-Tree for fast nearest-point queries
        self._build_kdtree(2500)

        # Precompute track boundaries and segments for raycasting / collision
        self._precompute_boundaries(n_samples=1500)

    @staticmethod
    def _create_default_waypoints() -> np.ndarray:
        """Generate the default reference circuit waypoints fulfilling Section 3.2.

        Circuit Sections:
        1. Long acceleration straight: x from 0 to 175 m, y = 0 m (~175 m).
        2. Low-speed hairpin (radius ~18 m): center (175, 18), sweeps 180 degrees to (160, 36).
        3. Intermediate acceleration straight: y = 36 m, x from 160 to 135 m.
        4. High-speed chicane: smooth S-bend from x = 120 to x = 60 m.
        5. Sweeping curve: large radius arc sweeping around to (-150, 0).
        6. Return curves and final straight line-up back to (0, 0).
        """
        # 1. Main straight (acceleration and braking)
        straight = [
            [0.0, 0.0],
            [30.0, 0.0],
            [60.0, 0.0],
            [100.0, 0.0],
            [140.0, 0.0],
            [175.0, 0.0],
        ]

        # 2. Hairpin turn (radius R = 18 m, sweeping -pi/2 to pi/2)
        angles = np.linspace(-np.pi / 2.0, np.pi / 2.0, 9)[1:]
        hairpin = [
            [175.0 + 18.0 * float(np.cos(a)), 18.0 + 18.0 * float(np.sin(a))]
            for a in angles
        ]

        # 3. Intermediate straight
        inter = [
            [155.0, 36.0],
            [135.0, 36.0],
        ]

        # 4. High-speed chicane (gentle lateral shift)
        chicane = [
            [120.0, 37.0],
            [105.0, 43.0],
            [90.0, 43.0],
            [75.0, 37.0],
            [60.0, 36.0],
        ]

        # 5. Sweeping curve
        sweep = [
            [40.0, 42.0],
            [15.0, 58.0],
            [-15.0, 78.0],
            [-50.0, 90.0],
            [-85.0, 88.0],
            [-120.0, 70.0],
            [-145.0, 40.0],
            [-150.0, 5.0],
            [-140.0, -30.0],
            [-115.0, -55.0],
            [-80.0, -60.0],
            [-55.0, -45.0],
            [-42.0, -25.0],
            [-40.0, -15.0],
            [-36.0, -5.0],
            [-26.0, 0.0],
            [-15.0, 0.0],
        ]

        return np.vstack([straight, hairpin, inter, chicane, sweep])

    def _fit_arc_length_splines(self, pts: np.ndarray, n_points: int) -> None:
        """Fit closed periodic cubic splines parameterized strictly by true arc length s."""
        # Ensure closed waypoint loop
        if not np.allclose(pts[0], pts[-1]):
            pts_closed = np.vstack([pts, pts[0]])
        else:
            pts_closed = pts.copy()

        # Initial parameterization by cumulative chord length
        diffs = np.diff(pts_closed, axis=0)
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_chord = np.concatenate([[0.0], np.cumsum(dists)])

        # Initial periodic splines x(u), y(u)
        cs_x_u = CubicSpline(cum_chord, pts_closed[:, 0], bc_type="periodic")
        cs_y_u = CubicSpline(cum_chord, pts_closed[:, 1], bc_type="periodic")

        # Finely integrate arc length s(u) = \int_0^u \sqrt{x'(t)^2 + y'(t)^2} dt
        u_fine = np.linspace(0.0, cum_chord[-1], 10000)
        dx_du = cs_x_u(u_fine, 1)
        dy_du = cs_y_u(u_fine, 1)
        speeds = np.hypot(dx_du, dy_du)
        arc_lengths = np.concatenate(
            [[0.0], np.cumsum(0.5 * (speeds[:-1] + speeds[1:]) * np.diff(u_fine))]
        )
        self.total_length = float(arc_lengths[-1])

        # Equidistant arc length knots s in [0, S_max]
        s_grid = np.linspace(0.0, self.total_length, n_points)
        # Invert arc_lengths -> u_grid
        u_grid = np.interp(s_grid, arc_lengths, u_fine)
        u_grid[-1] = cum_chord[-1]  # Exact periodic closure

        x_grid = cs_x_u(u_grid)
        y_grid = cs_y_u(u_grid)
        # Force exact end-point match for periodic spline
        x_grid[-1] = x_grid[0]
        y_grid[-1] = y_grid[0]

        # Final periodic cubic splines parameterized strictly by arc length s
        self._cs_x = CubicSpline(s_grid, x_grid, bc_type="periodic")
        self._cs_y = CubicSpline(s_grid, y_grid, bc_type="periodic")

    def _build_kdtree(self, n_samples: int) -> None:
        """Sample centerline knots and construct KDTree for O(log N) nearest-point lookup."""
        self._kd_s = np.linspace(0.0, self.total_length, n_samples, endpoint=False)
        kd_x = self._cs_x(self._kd_s)
        kd_y = self._cs_y(self._kd_s)
        self._kdtree = KDTree(np.column_stack([kd_x, kd_y]))

    def _precompute_boundaries(self, n_samples: int) -> None:
        """Precompute track boundary polylines and barrier segments."""
        s_eval = np.linspace(0.0, self.total_length, n_samples, endpoint=False)
        xs = self._cs_x(s_eval)
        ys = self._cs_y(s_eval)
        dx = self._cs_x(s_eval, 1)
        dy = self._cs_y(s_eval, 1)
        ddx = self._cs_x(s_eval, 2)
        ddy = self._cs_y(s_eval, 2)

        tangent_mag = np.hypot(dx, dy)
        tx = dx / tangent_mag
        ty = dy / tangent_mag
        nx = -ty
        ny = tx
        kappa = (dx * ddy - dy * ddx) / (tangent_mag**3)

        w_left = self.half_width
        w_right = self.half_width

        # Boundary polylines (closed by appending first point)
        xl = np.append(xs + w_left * nx, xs[0] + w_left * nx[0])
        yl = np.append(ys + w_left * ny, ys[0] + w_left * ny[0])
        xr = np.append(xs - w_right * nx, xs[0] - w_right * nx[0])
        yr = np.append(ys - w_right * ny, ys[0] - w_right * ny[0])

        self._left_poly = np.column_stack([xl, yl])
        self._right_poly = np.column_stack([xr, yr])

        # Adaptive outer barrier offset: clamp inside turn radius to avoid self-intersections
        # On inside of curve (kappa > 0 for left, kappa < 0 for right), clamp barrier clearance
        w_bar_nom = self.nominal_barrier_dist
        w_bar_left = np.where(
            kappa > 0.0,
            np.minimum(w_bar_nom, 0.75 / np.maximum(kappa, 1e-4)),
            w_bar_nom,
        )
        w_bar_right = np.where(
            kappa < 0.0,
            np.minimum(w_bar_nom, 0.75 / np.maximum(-kappa, 1e-4)),
            w_bar_nom,
        )

        x_bl = np.append(xs + w_bar_left * nx, xs[0] + w_bar_left[0] * nx[0])
        y_bl = np.append(ys + w_bar_left * ny, ys[0] + w_bar_left[0] * ny[0])
        x_br = np.append(xs - w_bar_right * nx, xs[0] - w_bar_right[0] * nx[0])
        y_br = np.append(ys - w_bar_right * ny, ys[0] - w_bar_right[0] * ny[0])

        def _clean_closed_polyline(pts: np.ndarray) -> np.ndarray:
            try:
                geom = make_valid(Polygon(pts))
                if geom.geom_type == "MultiPolygon":
                    geom = max(geom.geoms, key=lambda p: p.area)
                if geom.geom_type == "Polygon" and not geom.is_empty:
                    coords = np.array(geom.exterior.coords)
                    if not np.allclose(coords[0], coords[-1]):
                        coords = np.vstack([coords, coords[0]])
                    return coords
            except Exception:
                pass
            return pts

        self._barrier_left_poly = _clean_closed_polyline(np.column_stack([x_bl, y_bl]))
        self._barrier_right_poly = _clean_closed_polyline(np.column_stack([x_br, y_br]))
        self._barrier_left_segments = np.stack(
            [self._barrier_left_poly[:-1], self._barrier_left_poly[1:]], axis=1
        )
        self._barrier_right_segments = np.stack(
            [self._barrier_right_poly[:-1], self._barrier_right_poly[1:]], axis=1
        )

    def get_point(self, s: float) -> TrackPoint:
        """Evaluate centerline geometry at arc length s.

        Args:
            s: Curvilinear arc length (m). Wrapped modulo S_max.

        Returns:
            TrackPoint containing position, normal, heading, curvature.
        """
        s_wrapped = s % self.total_length
        x = float(self._cs_x(s_wrapped))
        y = float(self._cs_y(s_wrapped))
        dx = float(self._cs_x(s_wrapped, 1))
        dy = float(self._cs_y(s_wrapped, 1))
        ddx = float(self._cs_x(s_wrapped, 2))
        ddy = float(self._cs_y(s_wrapped, 2))

        t_mag = math.hypot(dx, dy)
        tx = dx / t_mag
        ty = dy / t_mag
        # Left-handed normal: (-ty, tx)
        nx = -ty
        ny = tx

        psi = math.atan2(dy, dx)
        kappa = (dx * ddy - dy * ddx) / (t_mag**3)

        return TrackPoint(
            x=x,
            y=y,
            psi=psi,
            kappa=kappa,
            normal=np.array([nx, ny], dtype=np.float64),
        )

    def project(
        self,
        x: float,
        y: float,
        psi: float = 0.0,
        s_guess: Optional[float] = None,
    ) -> FrenetPose:
        """Perform fast, robust Frenet projection (x, y) -> (s, e_y, e_psi).

        Combines KD-Tree coarse lookup (or warm-start guess) with Newton-Raphson
        refinement to solve exact orthogonal projection:
            min_s 0.5 * ||r(s) - (x, y)||^2

        Args:
            x: Global X position (m).
            y: Global Y position (m).
            psi: Vehicle heading angle (rad).
            s_guess: Optional initial guess for arc length s (e.g. from previous step).

        Returns:
            FrenetPose containing (s, e_y, e_psi, psi_track, kappa).
        """
        x = float(x)
        y = float(y)
        psi = float(psi)

        if not all(math.isfinite(v) for v in (x, y, psi)):
            raise ValueError("Projection pose must be finite")

        # 1. Initial coarse estimate
        coarse_distance, coarse_idx = self._kdtree.query([x, y])
        if s_guess is not None and math.isfinite(s_guess):
            s_curr = float(s_guess) % self.total_length
            max_iter = 3
        else:
            s_curr = float(self._kd_s[coarse_idx])
            max_iter = 6

        # 2. Local Newton-Raphson orthogonal projection refinement
        # Objective: f(s) = 0.5 * [(x(s)-x)^2 + (y(s)-y)^2]
        # f'(s) = (x(s)-x) x'(s) + (y(s)-y) y'(s) = 0
        # f''(s) = x'^2 + y'^2 + (x(s)-x) x'' + (y(s)-y) y''
        for _ in range(max_iter):
            s_eval = s_curr % self.total_length
            rx = float(self._cs_x(s_eval))
            ry = float(self._cs_y(s_eval))
            vx = float(self._cs_x(s_eval, 1))
            vy = float(self._cs_y(s_eval, 1))
            ax = float(self._cs_x(s_eval, 2))
            ay = float(self._cs_y(s_eval, 2))

            dx = rx - x
            dy = ry - y

            f_prime = dx * vx + dy * vy
            f_double_prime = vx * vx + vy * vy + dx * ax + dy * ay

            if abs(f_double_prime) < 1e-8:
                break
            step = f_prime / f_double_prime
            s_curr -= step
            if abs(step) < 1e-6:
                break

        # A Newton stationary point may be the wrong branch or a maximum.
        # Compare against a global coarse candidate and check residual/curvature.
        s_eval = s_curr % self.total_length
        rx, ry = float(self._cs_x(s_eval)), float(self._cs_y(s_eval))
        vx, vy = float(self._cs_x(s_eval, 1)), float(self._cs_y(s_eval, 1))
        ax, ay = float(self._cs_x(s_eval, 2)), float(self._cs_y(s_eval, 2))
        residual = (rx - x) * vx + (ry - y) * vy
        curvature = vx * vx + vy * vy + (rx - x) * ax + (ry - y) * ay
        distance = math.hypot(rx - x, ry - y)
        if abs(residual) > 1e-5 or curvature <= 0.0 or coarse_distance + 1e-7 < distance:
            _, indices = self._kdtree.query([x, y], k=min(4, len(self._kd_s)))
            candidates = [(float(coarse_distance)**2, float(self._kd_s[coarse_idx]))]
            for idx in np.atleast_1d(indices):
                candidate = float(self._kd_s[idx])
                for _ in range(12):
                    q = candidate % self.total_length
                    rx, ry = float(self._cs_x(q)), float(self._cs_y(q))
                    vx, vy = float(self._cs_x(q, 1)), float(self._cs_y(q, 1))
                    ax, ay = float(self._cs_x(q, 2)), float(self._cs_y(q, 2))
                    first = (rx - x) * vx + (ry - y) * vy
                    second = vx * vx + vy * vy + (rx - x) * ax + (ry - y) * ay
                    if second <= 1e-9:
                        break
                    correction = float(np.clip(first / second, -5.0, 5.0))
                    candidate -= correction
                    if abs(correction) < 1e-8:
                        break
                q = candidate % self.total_length
                dist_sq = (float(self._cs_x(q)) - x)**2 + (float(self._cs_y(q)) - y)**2
                candidates.append((dist_sq, q))
            s_curr = min(candidates)[1]

        s_proj = s_curr % self.total_length
        rx = float(self._cs_x(s_proj))
        ry = float(self._cs_y(s_proj))
        vx = float(self._cs_x(s_proj, 1))
        vy = float(self._cs_y(s_proj, 1))
        ax = float(self._cs_x(s_proj, 2))
        ay = float(self._cs_y(s_proj, 2))

        t_mag = math.hypot(vx, vy)
        tx = vx / t_mag
        ty = vy / t_mag
        nx = -ty
        ny = tx

        # Signed lateral error: + left, - right
        dx = x - rx
        dy = y - ry
        e_y = dx * nx + dy * ny

        psi_track = math.atan2(vy, vx)
        e_psi = wrap_angle(psi - psi_track)
        kappa = (vx * ay - vy * ax) / (t_mag**3)

        return FrenetPose(
            s=s_proj,
            e_y=e_y,
            e_psi=e_psi,
            psi_track=psi_track,
            kappa=kappa,
        )

    def to_cartesian(
        self,
        s: float,
        e_y: float,
        e_psi: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Inverse transformation from Frenet coordinates (s, e_y, e_psi) to Cartesian (x, y, psi).

        Args:
            s: Curvilinear arc length along centerline (m).
            e_y: Signed lateral deviation (m).
            e_psi: Relative heading error (rad).

        Returns:
            Tuple (x, y, psi) in world inertial coordinates.
        """
        pt = self.get_point(s)
        x = pt.x + e_y * float(pt.normal[0])
        y = pt.y + e_y * float(pt.normal[1])
        psi = wrap_angle(pt.psi + e_psi)
        return x, y, psi

    def get_barrier_segments(self) -> Tuple[np.ndarray, np.ndarray]:
        """Export outer runoff barrier line segments.

        Returns:
            Tuple (left_barrier_segments, right_barrier_segments), each of shape (N, 2, 2).
        """
        return self._barrier_left_segments, self._barrier_right_segments

    def get_barrier_distance(self, s: float) -> Tuple[float, float]:
        """Return distance from centerline to outer barriers (w_barrier_left, w_barrier_right) at s.

        Args:
            s: Arc length (m).

        Returns:
            Tuple (w_barrier_left, w_barrier_right) in meters.
        """
        pt = self.get_point(s)
        kappa = pt.kappa
        w_bar_nom = self.nominal_barrier_dist
        w_left = (
            min(w_bar_nom, 0.75 / max(kappa, 1e-4)) if kappa > 0.0 else w_bar_nom
        )
        w_right = (
            min(w_bar_nom, 0.75 / max(-kappa, 1e-4)) if kappa < 0.0 else w_bar_nom
        )
        return float(w_left), float(w_right)
