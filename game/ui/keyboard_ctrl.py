"""Four-key human driving with R to start a fresh race.

W/S control forward drive, braking, and reverse at a stop. A/D steer. Arrow
keys are equivalent. Closing the window quits; no other key controls the game.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pygame

from game.dynamics.bicycle_model import VehicleCommand


_DRIVING_KEYS = {
    "w": (pygame.K_w, pygame.K_UP),
    "s": (pygame.K_s, pygame.K_DOWN),
    "a": (pygame.K_a, pygame.K_LEFT),
    "d": (pygame.K_d, pygame.K_RIGHT),
}


class KeyboardController:
    """Turn four held driving keys into a smooth vehicle command."""

    def __init__(self) -> None:
        self.steer_rate = 4.0
        self.throttle_rate = 5.0
        self.brake_rate = 7.0
        self.steer_return_rate = 16.0
        self.wheelbase = 2.60
        self.max_steer = 0.4189
        self.lat_accel_cap = 10.79
        self.v_trans = math.sqrt(
            self.wheelbase * self.lat_accel_cap / math.tan(self.max_steer)
        )
        self.last_events: list[dict] = []
        self.reset()

    def handle_events(self) -> None:
        """Process window and keyboard events once per frame."""
        self.last_events = []
        self.reset_requested = False
        if not pygame.get_init():
            return
        for event in pygame.event.get():
            self.last_events.append({"type": event.type, "attributes": dict(event.dict)})
            self.process_event(event)

    def process_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.quit_requested = True
            return
        if event.type == pygame.WINDOWFOCUSLOST:
            self._held.clear()
            self.keys_down = {name: False for name in _DRIVING_KEYS}
            return
        if event.type not in (pygame.KEYDOWN, pygame.KEYUP):
            return
        pressed = event.type == pygame.KEYDOWN
        if event.key == pygame.K_r:
            if pressed:
                self.reset_requested = True
            return
        for name, aliases in _DRIVING_KEYS.items():
            if event.key in aliases:
                if pressed:
                    self._held.add(event.key)
                else:
                    self._held.discard(event.key)
                self.keys_down[name] = any(key in self._held for key in aliases)
                return

    def get_command(
        self,
        dt: float = 0.02,
        v_x: float = 0.0,
        v_y: float = 0.0,
        omega: float = 0.0,
    ) -> VehicleCommand:
        """Apply rate limits and return steering, propulsion, brake, and gear."""
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be positive and finite")
        left, right = self.keys_down["a"], self.keys_down["d"]
        forward, backward = self.keys_down["w"], self.keys_down["s"]
        target_steer = float(left and not right) - float(right and not left)
        if target_steer:
            speed = abs(float(v_x))
            if speed > self.v_trans:
                delta_limit = math.atan(
                    self.lat_accel_cap * self.wheelbase / (speed * speed)
                )
                target_steer *= delta_limit / self.max_steer
        steer_rate = self.steer_return_rate if target_steer == 0.0 else self.steer_rate
        self.steer_cmd += float(np.clip(
            target_steer - self.steer_cmd, -steer_rate * dt, steer_rate * dt
        ))
        self.steer_cmd = float(np.clip(self.steer_cmd, -1.0, 1.0))

        speed = math.hypot(float(v_x), float(v_y))
        if speed < 0.2 and abs(float(omega)) < 0.2:
            if backward and not forward:
                self.in_reverse = True
            elif forward and not backward:
                self.in_reverse = False
        elif v_x > 0.2:
            self.in_reverse = False

        if self.in_reverse:
            target_propulsion = float(backward and not forward)
            target_brake = float(forward)
        else:
            target_propulsion = float(forward and not backward)
            target_brake = float(backward)
        self.throttle_cmd += float(np.clip(
            target_propulsion - self.throttle_cmd,
            -self.throttle_rate * dt, self.throttle_rate * dt,
        ))
        self.brake_cmd += float(np.clip(
            target_brake - self.brake_cmd,
            -self.brake_rate * dt, self.brake_rate * dt,
        ))
        self.throttle_cmd = float(np.clip(self.throttle_cmd, 0.0, 1.0))
        self.brake_cmd = float(np.clip(self.brake_cmd, 0.0, 1.0))
        if target_brake:
            self.throttle_cmd = 0.0
        return VehicleCommand(
            steering=self.steer_cmd,
            throttle=self.throttle_cmd,
            brake=self.brake_cmd,
            gear="R" if self.in_reverse else "D",
        )

    def get_raw_keys(self) -> Dict[str, bool]:
        return self.keys_down.copy()

    def reset(self) -> None:
        """Clear held keys and command history for a fresh race."""
        self.steer_cmd = 0.0
        self.throttle_cmd = 0.0
        self.brake_cmd = 0.0
        self.in_reverse = False
        self.reset_requested = False
        self.quit_requested = False
        self._held: set[int] = set()
        self.keys_down = {name: False for name in _DRIVING_KEYS}
