"""Planar dynamic bicycle model: Pacejka lateral tires, friction-circle force limit, steering lag and weight transfer.

Integrated with RK4 over 2 ms substeps; surface friction (mu) and extra drag are injected each step.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from game.dynamics.parameters import VehicleParameters


def _clip(val: float, low: float, high: float) -> float:
    """Fast branch-based scalar clamp."""
    if val < low:
        return low
    if val > high:
        return high
    return val


_COMMAND_EPS = 1e-12
_SIDESLIP_SPEED_EPS = 1e-9
_BRAKE_REGULARIZATION_SPEED = 0.05
_STATIC_CONTACT_SPEED = 1e-5
SUBSTEP_SECONDS = 0.002


def sideslip_angle(v_x: float, v_y: float) -> float:
    """Return heading-relative sideslip using the package-wide rest threshold."""
    return math.atan2(v_y, v_x) if math.hypot(v_x, v_y) > _SIDESLIP_SPEED_EPS else 0.0


@dataclass
class VehicleState:
    """State of the dynamic bicycle vehicle model.

    State vector: [x, y, psi, v_x, v_y, omega, delta]
    """

    x: float = 0.0      # Global X coordinate in inertial frame (m)
    y: float = 0.0      # Global Y coordinate in inertial frame (m)
    psi: float = 0.0    # Vehicle yaw heading angle (rad), CCW from global X-axis
    v_x: float = 0.0    # Longitudinal velocity in vehicle body frame (m/s)
    v_y: float = 0.0    # Lateral velocity in vehicle body frame (m/s)
    omega: float = 0.0  # Yaw rate d(psi)/dt (rad/s), positive counter-clockwise
    delta: float = 0.0  # Road wheel steering angle (rad), positive counter-clockwise (left)

    def to_numpy(self) -> np.ndarray:
        """Convert state to a 7-element float64 NumPy array."""
        return np.array(
            [self.x, self.y, self.psi, self.v_x, self.v_y, self.omega, self.delta],
            dtype=np.float64,
        )

    @classmethod
    def from_numpy(cls, arr: Union[np.ndarray, Sequence[float]]) -> VehicleState:
        """Create a VehicleState instance from an array-like sequence of 7 elements."""
        return cls(
            x=float(arr[0]),
            y=float(arr[1]),
            psi=float(arr[2]),
            v_x=float(arr[3]),
            v_y=float(arr[4]),
            omega=float(arr[5]),
            delta=float(arr[6]),
        )

    def copy(self) -> VehicleState:
        """Return a deep copy of the vehicle state."""
        return VehicleState(
            x=self.x,
            y=self.y,
            psi=self.psi,
            v_x=self.v_x,
            v_y=self.v_y,
            omega=self.omega,
            delta=self.delta,
        )

    @property
    def speed(self) -> float:
        """Total speed magnitude in body/inertial plane (m/s)."""
        return math.hypot(self.v_x, self.v_y)

    @property
    def beta(self) -> float:
        """Vehicle body sideslip angle at center of gravity (rad)."""
        return sideslip_angle(self.v_x, self.v_y)


@dataclass
class VehicleCommand:
    """Explicit vehicle control command preserving propulsion, brake, and gear intent."""

    steering: float = 0.0          # Normalized steering angle [-1.0, 1.0] (left > 0, right < 0)
    throttle: float = 0.0          # Propulsion demand [0.0, 1.0]
    brake: float = 0.0             # Service brake demand [0.0, 1.0] opposing motion towards zero
    gear: str = "D"                # Transmission gear: "D" (Drive) or "R" (Reverse)

    def __post_init__(self) -> None:
        if self.gear not in ("D", "R"):
            raise ValueError(f"gear must be D or R; got {self.gear!r}")

        self.steering = float(_clip(float(self.steering), -1.0, 1.0))
        self.throttle = float(_clip(float(self.throttle), 0.0, 1.0))
        self.brake = float(_clip(float(self.brake), 0.0, 1.0))

        # One canonical arbitration rule is shared by direct model calls,
        # recording and all adapters. Braking always overrides propulsion.
        if self.brake > _COMMAND_EPS:
            self.throttle = 0.0
        if self.throttle <= _COMMAND_EPS:
            self.throttle = 0.0
        if self.brake <= _COMMAND_EPS:
            self.brake = 0.0

    @property
    def in_reverse(self) -> bool:
        return self.gear == "R"

    def to_action(self) -> np.ndarray:
        """Return the lossy two-number Gym adapter ``[steer, u_long]`` (gear is not representable)."""
        if self.in_reverse:
            # In reverse gear: throttle commands negative demand (-1.0 to 0.0), brake commands positive demand (0.0 to 1.0)
            u_long = self.brake - self.throttle
        else:
            # In drive gear: throttle is positive, service brake is negative.
            u_long = self.throttle - self.brake
        return np.array([self.steering, float(_clip(u_long, -1.0, 1.0))], dtype=np.float32)

    def to_dict(self) -> Dict[str, Union[float, str, bool]]:
        """Serialize every operative command field without losing actuator intent."""
        return {
            "steering": self.steering,
            "throttle": self.throttle,
            "brake": self.brake,
            "gear": self.gear,
            "in_reverse": self.in_reverse,
        }

    @classmethod
    def from_gym_action(
        cls,
        action: Union[Sequence[float], np.ndarray],
        gear: str,
    ) -> VehicleCommand:
        """Adapt a Gym action [steer, u_long] into a VehicleCommand for the given gear."""
        steer = float(action[0])
        u_long = float(_clip(float(action[1]), -1.0, 1.0))
        if gear == "R":
            return cls(steering=steer, throttle=max(0.0, -u_long), brake=max(0.0, u_long), gear="R")
        return cls(steering=steer, throttle=max(0.0, u_long), brake=max(0.0, -u_long), gear="D")


@dataclass
class VehicleTelemetry:
    """Instantaneous tire slip angles and body accelerations from the physics step."""

    alpha_f: float = 0.0          # Front tire slip angle (rad)
    alpha_r: float = 0.0          # Rear tire slip angle (rad)
    a_x: float = 0.0              # Body longitudinal acceleration (m/s^2)
    a_y: float = 0.0              # Body lateral acceleration (m/s^2)


class DynamicBicycleModel:
    """Non-linear planar dynamic single-track vehicle simulator.

    Coordinates & Frames:
    - Global Inertial Frame: X pointing east, Y pointing north, Z pointing up.
    - Vehicle Body Frame: Origin at vehicle CG; x points forward along vehicle centerline,
      y points to the left, z points upward (ISO 8855 standard).
    - Heading angle psi: angle between global X and body x, positive counter-clockwise.
    - Steering angle delta: angle between front road wheel and body x, positive CCW (left turn).

    Equations of Motion in Rotating Body Frame:
        dot(x)   = v_x * cos(psi) - v_y * sin(psi)
        dot(y)   = v_x * sin(psi) + v_y * cos(psi)
        dot(psi) = omega
        dot(v_x) = F_x_total / mass + v_y * omega
        dot(v_y) = F_y_total / mass - v_x * omega
        dot(omega) = M_z / Iz
        dot(delta) = clip((delta_target - delta) / tau, -steer_rate_max, steer_rate_max)
    """

    def __init__(self, params: VehicleParameters) -> None:
        self.params: VehicleParameters = params

        # Static axle normal loads for baseline / reference
        self.static_load_front: float = self.params.static_normal_front
        self.static_load_rear: float = self.params.static_normal_rear

        self.state: VehicleState = VehicleState()
        self.latest_telemetry: VehicleTelemetry = VehicleTelemetry()
        self.gear: str = "D"
        self.latest_command: Optional[VehicleCommand] = None

    def reset(
        self,
        x: float = 0.0,
        y: float = 0.0,
        psi: float = 0.0,
        v_x: float = 0.0,
        v_y: float = 0.0,
        omega: float = 0.0,
        delta: float = 0.0,
    ) -> None:
        """Reset vehicle state to specified initial conditions."""
        self.state = VehicleState(
            x=float(x),
            y=float(y),
            psi=float(self._wrap_angle(psi)),
            v_x=float(v_x),
            v_y=float(v_y),
            omega=float(omega),
            delta=float(_clip(delta, -self.params.max_steer, self.params.max_steer)),
        )
        self.latest_telemetry = VehicleTelemetry()
        self.gear = "D"
        self.latest_command = None

    def get_state(self) -> VehicleState:
        """Get a copy of the current vehicle state."""
        return self.state.copy()

    def get_state_array(self) -> np.ndarray:
        """Get the current vehicle state as a 7-element NumPy array."""
        return self.state.to_numpy()

    def set_state(self, state: Union[VehicleState, np.ndarray, Sequence[float]]) -> None:
        """Set the current vehicle state from an object or array."""
        if isinstance(state, VehicleState):
            self.state = state.copy()
        else:
            self.state = VehicleState.from_numpy(state)
        # Enforce physical constraints on set state
        self.state.psi = self._wrap_angle(self.state.psi)
        self.state.delta = float(
            _clip(self.state.delta, -self.params.max_steer, self.params.max_steer)
        )

    def step(
        self,
        cmd: VehicleCommand,
        dt: float,
        mu: float,
        extra_drag: float,
    ) -> Tuple[VehicleState, VehicleTelemetry]:
        """Advance the vehicle by dt seconds on a surface with friction mu and extra rolling drag."""
        self.latest_command = cmd
        self.gear = cmd.gear

        # Convert steering command to radians
        target_steer = float(
            _clip(cmd.steering, -1.0, 1.0) * self.params.max_steer
        )

        mu = float(mu)
        extra_drag = float(extra_drag)
        dt = float(dt)

        # Substep configuration
        num_substeps = max(1, int(math.ceil(dt / SUBSTEP_SECONDS)))
        h = dt / num_substeps

        s = self.state
        x, y, psi, v_x, v_y, omega, delta = s.x, s.y, s.psi, s.v_x, s.v_y, s.omega, s.delta

        # Runge-Kutta 4th Order (RK4) over internal substeps
        for _ in range(num_substeps):
            x, y, psi, v_x, v_y, omega, delta = self._rk4_substep_scalars(
                x, y, psi, v_x, v_y, omega, delta,
                target_steer=target_steer,
                mu=mu,
                extra_drag=extra_drag,
                h=h,
                cmd=cmd,
            )

        # Wrap psi and clamp delta
        psi = self._wrap_angle(psi)
        delta = _clip(delta, -self.params.max_steer, self.params.max_steer)

        self.state = VehicleState(x=x, y=y, psi=psi, v_x=v_x, v_y=v_y, omega=omega, delta=delta)

        # Compute telemetry at final state
        _, telemetry = self._eval_derivatives(
            x, y, psi, v_x, v_y, omega, delta,
            target_steer=target_steer,
            mu=mu,
            extra_drag=extra_drag,
            compute_telemetry=True,
            cmd=cmd,
        )
        self.latest_telemetry = telemetry

        return self.get_state(), self.latest_telemetry

    def evaluate_telemetry(
        self,
        cmd: VehicleCommand,
        mu: float,
        extra_drag: float,
    ) -> VehicleTelemetry:
        """Evaluate continuous tire telemetry at the authoritative current state.

        This is used after discontinuous collision impulses so observations and
        rendering describe the post-impact state. The impulse itself remains a
        separate event and is not misreported as tire acceleration.
        """
        target = cmd.steering * self.params.max_steer
        _, telemetry = self._eval_derivatives(
            *self.state.to_numpy(),
            target_steer=float(target),
            mu=float(mu),
            extra_drag=float(extra_drag),
            compute_telemetry=True,
            cmd=cmd,
        )
        self.latest_telemetry = telemetry
        return telemetry

    def _rk4_substep_scalars(
        self,
        x: float,
        y: float,
        psi: float,
        v_x: float,
        v_y: float,
        omega: float,
        delta: float,
        target_steer: float,
        mu: float,
        extra_drag: float,
        h: float,
        cmd: VehicleCommand,
    ) -> Tuple[float, float, float, float, float, float, float]:
        """Fast scalar-based Runge-Kutta 4th order substep."""
        max_steer = self.params.max_steer
        h_half = 0.5 * h
        v_x_start = v_x
        x_start, y_start, psi_start = x, y, psi

        is_braking = cmd.brake > 0.0

        # k1
        k1, _ = self._eval_derivatives(
            x, y, psi, v_x, v_y, omega, delta,
            target_steer, mu, extra_drag, False,
            cmd=cmd,
        )

        # k2
        d2 = _clip(delta + h_half * k1[6], -max_steer, max_steer)
        k2, _ = self._eval_derivatives(
            x + h_half * k1[0],
            y + h_half * k1[1],
            psi + h_half * k1[2],
            v_x + h_half * k1[3],
            v_y + h_half * k1[4],
            omega + h_half * k1[5],
            d2,
            target_steer, mu, extra_drag, False,
            cmd=cmd,
        )

        # k3
        d3 = _clip(delta + h_half * k2[6], -max_steer, max_steer)
        k3, _ = self._eval_derivatives(
            x + h_half * k2[0],
            y + h_half * k2[1],
            psi + h_half * k2[2],
            v_x + h_half * k2[3],
            v_y + h_half * k2[4],
            omega + h_half * k2[5],
            d3,
            target_steer, mu, extra_drag, False,
            cmd=cmd,
        )

        # k4
        d4 = _clip(delta + h * k3[6], -max_steer, max_steer)
        k4, _ = self._eval_derivatives(
            x + h * k3[0],
            y + h * k3[1],
            psi + h * k3[2],
            v_x + h * k3[3],
            v_y + h * k3[4],
            omega + h * k3[5],
            d4,
            target_steer, mu, extra_drag, False,
            cmd=cmd,
        )

        # RK4 final update
        h6 = h / 6.0
        x_next = x + h6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        y_next = y + h6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        psi_next = psi + h6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        vx_next = v_x + h6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        vy_next = v_y + h6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
        omega_next = omega + h6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
        delta_next = _clip(delta + h6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6]), -max_steer, max_steer)

        # Standstill / Stopping Event Handling:
        # 1. Active braking stopping event:
        stopped_in_substep = False
        vx_unprojected = vx_next
        nearly_straight = abs(v_y) < 1e-4 and abs(omega) < 1e-4
        # Smooth braking is passive through contact zero and needs no velocity
        # projection. Direction-changing propulsion retains an explicit event.
        if nearly_straight and not is_braking and cmd.gear != "R" and v_x_start < -1e-6 and vx_next >= 0.0:
            vx_next = 0.0
            stopped_in_substep = True
        # 2. Reverse propulsion bringing forward-moving vehicle to standstill:
        elif nearly_straight and not is_braking and cmd.gear == "R" and v_x_start > 1e-6 and vx_next <= 0.0:
            vx_next = 0.0
            stopped_in_substep = True
        # 3. Coasting / Zero propulsion stopping event:
        elif nearly_straight and not is_braking and cmd.throttle == 0.0:
            if (v_x_start >= 0.0 and vx_next <= 0.0) or (v_x_start <= 0.0 and vx_next >= 0.0) or abs(vx_next) < 1e-4:
                vx_next = 0.0
                stopped_in_substep = True

        if stopped_in_substep and abs(v_x_start) > 0.0:
            # Locate the longitudinal zero crossing inside this <=2 ms step.
            # Acceleration is effectively constant over this very short event;
            # use its root for the signed travel, while retaining the RK4 lateral
            # and yaw evolution over the full substep.
            denominator = abs(v_x_start) + abs(vx_unprojected)
            fraction = _clip(abs(v_x_start) / denominator if denominator > 0.0 else 0.0, 0.0, 1.0)
            event_longitudinal_travel = 0.5 * v_x_start * h * fraction
            dx = x_next - x_start
            dy = y_next - y_start
            c0, s0 = math.cos(psi_start), math.sin(psi_start)
            lateral_travel = -dx * s0 + dy * c0
            x_next = x_start + event_longitudinal_travel * c0 - lateral_travel * s0
            y_next = y_start + event_longitudinal_travel * s0 + lateral_travel * c0

        # Static hold is allowed only when both axle contacts have truly stopped.
        c_next, s_next = math.cos(delta_next), math.sin(delta_next)
        front_vy_next = vy_next + self.params.lf * omega_next
        front_u_next = vx_next * c_next + front_vy_next * s_next
        front_v_next = -vx_next * s_next + front_vy_next * c_next
        rear_u_next = vx_next
        rear_v_next = vy_next - self.params.lr * omega_next
        max_contact_speed = max(
            math.hypot(front_u_next, front_v_next),
            math.hypot(rear_u_next, rear_v_next),
        )
        if max_contact_speed <= _STATIC_CONTACT_SPEED and cmd.throttle == 0.0:
            vx_next = 0.0
            vy_next = 0.0
            omega_next = 0.0

        return x_next, y_next, psi_next, vx_next, vy_next, omega_next, delta_next

    def _eval_derivatives(
        self,
        x: float,
        y: float,
        psi: float,
        v_x: float,
        v_y: float,
        omega: float,
        delta: float,
        target_steer: float,
        mu: float,
        extra_drag: float,
        compute_telemetry: bool,
        cmd: VehicleCommand,
    ) -> Tuple[Tuple[float, float, float, float, float, float, float], Optional[VehicleTelemetry]]:
        """Evaluate state derivatives (dot_x, dot_y, dot_psi, dot_vx, dot_vy, dot_omega, dot_delta)."""
        p = self.params

        # 1. Steering Actuator Dynamics
        delta_error = target_steer - delta
        dot_delta = _clip(delta_error / p.steer_tau, -p.max_steer_rate, p.max_steer_rate)

        # Prevent rate pushing beyond physical steering stops
        if delta >= p.max_steer and dot_delta > 0.0:
            dot_delta = 0.0
        elif delta <= -p.max_steer and dot_delta < 0.0:
            dot_delta = 0.0

        cos_d = math.cos(delta)
        sin_d = math.sin(delta)
        v_yf = v_y + p.lf * omega
        v_yr = v_y - p.lr * omega
        u_f = v_x * cos_d + v_yf * sin_d
        v_f = -v_x * sin_d + v_yf * cos_d
        u_r = v_x
        v_r = v_yr

        # 2. Longitudinal actuator demand. VehicleCommand has already applied
        # brake-over-throttle arbitration, including for direct model calls.
        brake_demand = cmd.brake
        if brake_demand > 0.0:
            total_magnitude = brake_demand * p.mass * p.max_decel
            F_xf_raw = (
                -total_magnitude
                * p.brake_bias_front
                * math.tanh(u_f / _BRAKE_REGULARIZATION_SPEED)
            )
            F_xr_raw = (
                -total_magnitude
                * (1.0 - p.brake_bias_front)
                * math.tanh(u_r / _BRAKE_REGULARIZATION_SPEED)
            )
        elif cmd.throttle == 0.0:
            F_xf_raw = 0.0
            F_xr_raw = 0.0
        elif cmd.gear == "R":
            headroom = max(0.0, 1.0 + v_x / 6.0) if v_x < 0.0 else 1.0
            total_raw = -cmd.throttle * p.mass * (0.6 * p.max_accel) * headroom
            F_xf_raw = total_raw * p.drive_bias_front
            F_xr_raw = total_raw * (1.0 - p.drive_bias_front)
        else:
            total_raw = cmd.throttle * p.mass * p.max_accel
            F_xf_raw = total_raw * p.drive_bias_front
            F_xr_raw = total_raw * (1.0 - p.drive_bias_front)

        # 3. Passive body-longitudinal resistance.
        F_aero = p.c_drag * v_x * abs(v_x)
        roll_dir = math.tanh(v_x / 0.1)
        F_rolling = (p.c_rolling + extra_drag) * p.mass * p.g * roll_dir
        F_resist = F_aero + F_rolling

        # 4. Wheel-frame tire demand.
        # v_blend_max regularizes the slip denominator at low speed, keeping the
        # passive contact law inside RK4's stability region.
        alpha_f = math.atan2(-v_f, math.hypot(u_f, p.v_blend_max))
        alpha_r = math.atan2(-v_r, math.hypot(u_r, p.v_blend_max))

        phi_f = p.B_front * alpha_f - p.E_front * (
            p.B_front * alpha_f - math.atan(p.B_front * alpha_f)
        )
        phi_r = p.B_rear * alpha_r - p.E_rear * (
            p.B_rear * alpha_r - math.atan(p.B_rear * alpha_r)
        )
        shape_f = math.sin(p.C_front * math.atan(phi_f))
        shape_r = math.sin(p.C_rear * math.atan(phi_r))

        def resolve_forces(F_zf_value: float, F_zr_value: float) -> Tuple[float, float, float]:
            """Resolve both axles inside one physical mu*Fz friction budget."""
            capacity_f = mu * F_zf_value
            capacity_r = mu * F_zr_value
            F_xf_value = F_xf_raw
            F_xr_value = F_xr_raw
            raw_yf = p.D_front * capacity_f * shape_f
            raw_yr = p.D_rear * capacity_r * shape_r

            if cmd.throttle > 0.0:
                lateral_reserve = min(0.85 * capacity_r, abs(raw_yr))
                tcs_limit = math.sqrt(max(0.0, capacity_r * capacity_r - lateral_reserve * lateral_reserve))
                beta = math.atan2(v_y, max(abs(v_x), 0.1))
                slide_s = _clip((abs(beta) - 0.035) / 0.12, 0.0, 1.0)
                slide_smooth = 3.0 * slide_s**2 - 2.0 * slide_s**3
                tcs_limit *= 1.0 - 0.60 * slide_smooth
                contact_long_speed = max(abs(u_f), abs(u_r))
                speed_s = _clip((contact_long_speed - 0.30) / 0.40, 0.0, 1.0)
                speed_gate = 3.0 * speed_s**2 - 2.0 * speed_s**3
                effective_limit = capacity_r - speed_gate * (capacity_r - tcs_limit)
                if capacity_r > 1e-12:
                    F_xr_value *= effective_limit / capacity_r
                else:
                    F_xr_value = 0.0

            def combined_limit(x_force: float, y_force: float, capacity: float) -> Tuple[float, float]:
                """Smoothly scale the requested vector into one axle friction circle."""
                magnitude = math.hypot(x_force, y_force)
                if magnitude <= 1e-12 or capacity <= 1e-12:
                    return (0.0, 0.0) if capacity <= 1e-12 else (x_force, y_force)
                ratio = magnitude / capacity
                # High-order smooth norm keeps the transition differentiable
                # while matching a hard friction circle to within about 1%.
                scale = (1.0 + ratio**64) ** (-1.0 / 64.0)
                return x_force * scale, y_force * scale

            F_xf_value, F_yf_value = combined_limit(F_xf_value, raw_yf, capacity_f)
            F_xr_value, F_yr_value = combined_limit(F_xr_value, raw_yr, capacity_r)
            F_xf_body_value = F_xf_value * cos_d - F_yf_value * sin_d
            F_yf_body_value = F_xf_value * sin_d + F_yf_value * cos_d
            total_x_value = F_xf_body_value + F_xr_value - F_resist
            return F_yf_body_value, F_yr_value, total_x_value

        # 5. Quasistatic load transfer solved against realized body force.
        total_Fz = p.mass * p.g
        min_front = 0.20 * self.static_load_front
        max_front = total_Fz - 0.20 * self.static_load_rear
        F_zf = self.static_load_front
        for _ in range(8):
            F_zr = total_Fz - F_zf
            realized_ax = resolve_forces(F_zf, F_zr)[2] / p.mass
            unguarded = self.static_load_front - p.mass * realized_ax * p.h_cg / p.wheelbase
            target = _clip(unguarded, min_front, max_front)
            F_zf = target
        F_zr = total_Fz - F_zf

        F_yf_body, F_yr, F_total_x = resolve_forces(F_zf, F_zr)
        F_total_y = F_yf_body + F_yr
        M_z = p.lf * F_yf_body - p.lr * F_yr

        # 6. Force-derived dynamics at every speed. Contact-speed regularization
        # avoids a singular slip denominator without adding unbounded correction
        # accelerations or forces outside the tire budget.
        dot_vx = (F_total_x / p.mass) + v_y * omega
        dot_vy = (F_total_y / p.mass) - v_x * omega
        dot_omega = M_z / p.Iz

        # 7. Global Kinematics
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        dot_x = v_x * cos_psi - v_y * sin_psi
        dot_y = v_x * sin_psi + v_y * cos_psi
        dot_psi = omega

        derivatives = (dot_x, dot_y, dot_psi, dot_vx, dot_vy, dot_omega, dot_delta)

        telemetry: Optional[VehicleTelemetry] = None
        if compute_telemetry:
            a_x_body = dot_vx - v_y * omega
            a_y_body = dot_vy + v_x * omega

            telemetry = VehicleTelemetry(
                alpha_f=float(alpha_f),
                alpha_r=float(alpha_r),
                a_x=float(a_x_body),
                a_y=float(a_y_body),
            )

        return derivatives, telemetry

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Wrap angle to [-pi, pi)."""
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
