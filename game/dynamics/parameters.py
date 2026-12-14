"""Vehicle and tire parameters for the Apex dynamic single-track model (SI units)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleParameters:
    """Physical parameters of the racecar; every field is documented by its comment."""

    # Vehicle geometry
    wheelbase: float = 2.60  # axle to axle (m), equals lf + lr
    lf: float = 1.25  # CG to front axle (m)
    lr: float = 1.35  # CG to rear axle (m)
    mass: float = 1150.0  # (kg)
    Iz: float = 1450.0  # yaw inertia about CG (kg m^2)
    width: float = 1.85  # (m)
    length: float = 4.20  # (m)

    # Actuator limits
    max_steer: float = 0.4189  # max road wheel angle (rad)
    max_steer_rate: float = 3.20  # (rad/s)
    max_accel: float = 8.50  # (m/s^2)
    max_decel: float = 11.50  # (m/s^2)

    # Tire parameters (Pacejka Magic Formula; B stiffness, C shape, D peak, E curvature)
    B_front: float = 10.0
    C_front: float = 1.30
    D_front: float = 1.00
    E_front: float = -1.00

    B_rear: float = 10.0
    C_rear: float = 1.30
    D_rear: float = 1.00
    E_rear: float = -1.00

    # Resistances
    c_drag: float = 0.45  # aerodynamic drag factor 0.5 * rho * Cd * A (kg/m)
    c_rolling: float = 0.015  # rolling resistance coefficient

    # Physical constants and low-speed bounds
    g: float = 9.81  # (m/s^2)
    h_cg: float = 0.35  # CG height (m)
    v_blend_min: float = 0.20  # low-speed contact threshold (m/s)
    v_blend_max: float = 2.00  # tire slip regularization speed (m/s)

    # Drive and brake distribution
    drive_bias_front: float = 0.0  # fraction of drive force on front axle (0 = RWD)
    brake_bias_front: float = 0.60  # fraction of braking force on front axle
    steer_tau: float = 0.02  # steering actuator lag time constant (s)

    @property
    def static_normal_front(self) -> float:
        """Static normal force on the front axle (N)."""
        return self.mass * self.g * (self.lr / self.wheelbase)

    @property
    def static_normal_rear(self) -> float:
        """Static normal force on the rear axle (N)."""
        return self.mass * self.g * (self.lf / self.wheelbase)
