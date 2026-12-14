"""Telemetry sensor: the 16-element float32 observation (vehicle motion, track errors, curvature preview).

Feature order is given by FEATURE_NAMES; get_current() returns the latest frame.
"""

from __future__ import annotations

import math

import numpy as np

from game.dynamics.bicycle_model import VehicleState, VehicleTelemetry
from game.env.track import FrenetPose, ReferenceTrack


FEATURE_NAMES = [
    "v_x",
    "v_y",
    "omega",
    "a_x",
    "a_y",
    "delta",
    "delta_dot",
    "applied_u_long",
    "beta",
    "e_y",
    "sin_epsi",
    "cos_epsi",
    "kappa_5m",
    "kappa_15m",
    "kappa_30m",
    "kappa_60m",
]


PREVIEW_DISTANCES_M = (5.0, 15.0, 30.0, 60.0)  # centerline lookahead distances (m)


class TelemetrySensor:
    """Computes the 16-element telemetry feature vector and keeps the latest frame."""

    def __init__(self, track: ReferenceTrack) -> None:
        self.track = track
        self._current = np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    def compute_features(
        self,
        state: VehicleState,
        telemetry: VehicleTelemetry,
        delta_dot: float,
        prev_u_long: float,
        frenet_pose: FrenetPose,
    ) -> np.ndarray:
        """Return the (16,) float32 feature vector for the given vehicle and track state."""
        v_x = float(state.v_x)
        v_y = float(state.v_y)
        omega = float(state.omega)
        delta = float(state.delta)
        ax_val = float(telemetry.a_x)
        ay_val = float(telemetry.a_y)
        ddot_val = float(delta_dot)
        applied_u_long = float(prev_u_long)
        beta = float(state.beta)

        e_y = float(frenet_pose.e_y)
        e_psi = float(frenet_pose.e_psi)
        sin_epsi = math.sin(e_psi)
        cos_epsi = math.cos(e_psi)

        # Preview curvature at the lookahead distances.
        s_eval = (
            frenet_pose.s + np.asarray(PREVIEW_DISTANCES_M, dtype=np.float64)
        ) % self.track.total_length
        dx = self.track._cs_x(s_eval, 1)
        dy = self.track._cs_y(s_eval, 1)
        ddx = self.track._cs_x(s_eval, 2)
        ddy = self.track._cs_y(s_eval, 2)
        curvatures = (dx * ddy - dy * ddx) / ((dx * dx + dy * dy) ** 1.5)

        features = np.array(
            [
                v_x,
                v_y,
                omega,
                ax_val,
                ay_val,
                delta,
                ddot_val,
                applied_u_long,
                beta,
                e_y,
                sin_epsi,
                cos_epsi,
                float(curvatures[0]),
                float(curvatures[1]),
                float(curvatures[2]),
                float(curvatures[3]),
            ],
            dtype=np.float32,
        )

        return features

    def reset(
        self,
        state: VehicleState,
        telemetry: VehicleTelemetry,
    ) -> np.ndarray:
        """Compute the initial frame (zero steering rate and demand) and store it."""
        s0 = float(self.track.project(state.x, state.y, state.psi).s)
        frenet = self.track.project(state.x, state.y, state.psi, s_guess=s0)
        self._current = self.compute_features(
            state=state, telemetry=telemetry, delta_dot=0.0,
            prev_u_long=0.0, frenet_pose=frenet,
        )
        return self._current.copy()

    def step(
        self,
        state: VehicleState,
        telemetry: VehicleTelemetry,
        delta_dot: float,
        prev_u_long: float,
        frenet_pose: FrenetPose,
    ) -> np.ndarray:
        """Compute and store the frame for the new vehicle state."""
        self._current = self.compute_features(
            state=state,
            telemetry=telemetry,
            delta_dot=delta_dot,
            prev_u_long=prev_u_long,
            frenet_pose=frenet_pose,
        )
        return self._current.copy()

    def get_current(self) -> np.ndarray:
        """Return the most recent (16,) float32 frame."""
        return self._current.copy()
