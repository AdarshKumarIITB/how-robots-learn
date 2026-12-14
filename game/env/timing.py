"""Lap timer: raw time plus penalty points (30 per cone hit, 10 per off-track second, 0.10 s per point)."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class TimingConfig:
    """Configuration parameters for circuit lap timing and penalties."""

    points_per_cone: float = 30.0
    points_per_off_track_second: float = 10.0
    time_per_point: float = 0.10  # 30 pts = +3.00s


@dataclass
class TimingState:
    """Live or finalized timing state snapshot."""

    raw_time: float = 0.0
    cone_points: float = 0.0
    off_track_points: float = 0.0
    total_points: float = 0.0
    penalty_time: float = 0.0
    adjusted_time: float = 0.0
    lap_completed: bool = False


class CircuitTimingSystem:
    """Manages lap timing, track boundary violations, cone penalties, and adjusted time."""

    def __init__(self) -> None:
        self._config: TimingConfig = TimingConfig()
        self.reset()

    def reset(self) -> None:
        """Reset timing system to initial zeroed state."""
        self._raw_time: float = 0.0
        self._off_track_steps: int = 0
        self._lap_completed: bool = False
        self._has_started: bool = False
        self._state: TimingState = TimingState()

    def step(
        self,
        dt: float,
        is_off_track: bool,
        cone_hits: int,
        cumulative_progress: float,
        total_length: float,
        is_active_input: bool,
    ) -> TimingState:
        """Advance timing simulation by one step.

        If timing has not started, checks if driving input or forward progress is active.
        If lap not completed: advances time, updates cone hits, updates off_track_steps.
        When cumulative_progress >= total_length: marks lap_completed = True and freezes the state.

        Args:
            dt: Macro simulation step delta time in seconds.
            is_off_track: True if vehicle is currently off-track.
            cone_hits: Cumulative count of cones hit.
            cumulative_progress: Curvilinear progress traversed along track in meters.
            total_length: Total circuit length in meters.
            is_active_input: True if vehicle controls or motion have been initiated.

        Returns:
            Updated TimingState snapshot.
        """
        if not self._has_started:
            onset = is_active_input or (abs(cumulative_progress) > 0.05)
            if onset:
                self._has_started = True
            else:
                return self._state

        if not self._lap_completed:
            self._raw_time += dt
            if is_off_track:
                self._off_track_steps += 1

            cone_points = cone_hits * self._config.points_per_cone
            off_track_points = (self._off_track_steps * dt) * self._config.points_per_off_track_second
            total_points = cone_points + off_track_points
            penalty_time = total_points * self._config.time_per_point
            adjusted_time = self._raw_time + penalty_time

            if cumulative_progress >= total_length:
                self._lap_completed = True

            self._state = TimingState(
                raw_time=self._raw_time,
                cone_points=cone_points,
                off_track_points=off_track_points,
                total_points=total_points,
                penalty_time=penalty_time,
                adjusted_time=adjusted_time,
                lap_completed=self._lap_completed,
            )

        return self._state

    @property
    def has_started(self) -> bool:
        """True if lap timing has commenced via driver input or forward motion."""
        return self._has_started

    @property
    def config(self) -> TimingConfig:
        """Timing configuration parameters."""
        return self._config

    @property
    def cone_points(self) -> float:
        """Accumulated penalty points from cone collisions."""
        return self._state.cone_points

    @property
    def off_track_points(self) -> float:
        """Accumulated penalty points from off-track driving."""
        return self._state.off_track_points

    @property
    def total_points(self) -> float:
        """Total penalty points accumulated."""
        return self._state.total_points

    @property
    def penalty_time(self) -> float:
        """Total added time penalty in seconds."""
        return self._state.penalty_time

    @property
    def adjusted_time(self) -> float:
        """Current or final adjusted circuit time in seconds (raw_time + penalty_time)."""
        return self._state.adjusted_time

    @property
    def lap_completed(self) -> bool:
        """True if lap completion line has been crossed."""
        return self._state.lap_completed

    @staticmethod
    def format_time(seconds: float) -> str:
        """Format elapsed time in seconds to standard MM:SS.ss format.

        Example: 84.50 -> "01:24.50"

        Args:
            seconds: Time duration in seconds.

        Returns:
            Formatted time string MM:SS.ss (e.g. 01:24.50).
        """
        if not math.isfinite(seconds):
            return "--:--.--"
        sign = "-" if seconds < 0 else ""
        abs_sec = abs(seconds)
        total_centis = int(round(abs_sec * 100.0))
        minutes = total_centis // 6000
        rem_centis = total_centis % 6000
        sec = rem_centis // 100
        hundredths = rem_centis % 100
        return f"{sign}{minutes:02d}:{sec:02d}.{hundredths:02d}"
