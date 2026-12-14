"""Random restarts (plan v3, section 3b): most episodes start at a random point of the lap, the rest at the start line at rest.

Use it directly on the raw game (the innermost wrapper), so every outer wrapper sees the placed car in its own reset.
At each reset the game first draws its world (cones, wet patch, grip). Then, with probability 1 - p_line, the car is
moved to a random point on that same world:
    s     uniform over the lap [0, L)
    e_y   uniform in +-2.5 m
    e_psi uniform in +-0.15 rad
    v     uniform in [0, v_lim], v_lim = min(30, sqrt(0.8 * mu * g / max |curvature| over the next 30 m))
where mu is the lowest grip over the same next 30 m (wet grip if any of it is in the wet patch, else tarmac grip), so a
car placed just before the wet patch is not too fast for it. A draw whose car box touches a standing cone (same box and
circle test as the game, game/env/obstacles.py check_collision) is drawn again, up to MAX_TRIES draws in all; if every
one touches a cone, the car stays on the start line at rest. With probability p_line the car stays on the start line at
rest, exactly the test condition. The episode then ends as usual: a full lap of progress from the start point, a barrier
hit, an off-track exit or the step limit.

Focused practice (p_focus, added 2026-10-27): of the random-point starts, a share p_focus is drawn inside one of four hard
zones instead of over the whole lap, each zone equally likely: the hairpin and its approach (s 140-235 m), the wet patch
from 40 m before it to 50 m after it, the tight return curves (s 720-800 m), and the 35 m before a random cone. These are
where the stage-1 and later models failed (26 failures on picking and dev laps, 2026-10-27: 12 at the hairpin, 7 just after
the wet patch, 5 in the return curves). A focused episode is cut after focus_max_s seconds as a time limit (truncated, so
the learner bootstraps the value there; it is not a failure), so each update sees many more hard cases. Speed, offset and
heading are drawn as for any random start. p_focus = 0 (the default) gives exactly the old behaviour.

Wet bends (p_wet_bend, added 2026-10-27, default 0): in a focused episode, with probability p_wet_bend the wet patch itself
is moved (same length and grip as drawn) so that it covers one of the three hard bends (hairpin 175-235 m, chicane exit
330-390 m, return curves 700-800 m), and the car starts 40-80 m before the patch, so it must brake for wet grip in a bend.
Replays of the 4M targeted-practice checkpoint showed the car entering a wet chicane exit at 16-19 m/s with light throttle
and sliding off; the natural draw puts the patch on one of these three bends in about 45 % of laps (about 18 % for the
hairpin alone; analysis/reward_finetune/REVIEW.md). After the move the picture's wet map is redrawn, so cars that read
the picture (the RL Agent V1 cars) see the patch where it now is.

The draw is deterministic per reset seed (redraws use the same stream). A reset without a seed continues the same random
stream. Every step's info carries "restart_at_line" (True when the episode started on the line), so training can log it.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np

import paths  # noqa: F401  (sets sys.path, blocks the old rl package)

G = 9.81                 # m/s^2
EY_MAX = 2.5             # m, half range of the lateral offset draw
EPSI_MAX = 0.15          # rad, half range of the heading error draw
V_CAP = 30.0             # m/s, cap on the start speed
LOOKAHEAD_M = 30.0       # m of road ahead used for the corner limit
LOOKAHEAD_STEP_M = 0.5   # m between curvature samples over the look-ahead
LAT_FRACTION = 0.8       # share of the grip the corner limit allows
HAIRPIN_ZONE = (140.0, 235.0)   # m, hairpin and its approach
RETURN_ZONE = (720.0, 800.0)    # m, tight return curves
WET_BEFORE, WET_AFTER = 40.0, 50.0  # m before / after the wet patch
CONE_BEFORE, CONE_GAP = 35.0, 5.0   # m: start between 35 m and 5 m before a cone
WET_BENDS = ((175.0, 235.0), (330.0, 390.0), (700.0, 800.0))  # m, hard bends a moved wet patch must cover
WET_LEAD = (40.0, 80.0)  # m, start this far before a moved wet patch
MAX_TRIES = 10           # draws per reset before falling back to the start line (a draw touching a cone is redrawn)
_STREAM_SALT = 0x5E5A_57A7  # keeps this stream apart from the game's own world draw for the same seed


def max_curvature_ahead(track, s: float, lookahead: float = LOOKAHEAD_M, step: float = LOOKAHEAD_STEP_M) -> float:
    """Largest |curvature| (1/m) of the centerline over [s, s + lookahead], computed from the track splines
    with the same formula as the game's telemetry sensor."""
    offsets = np.arange(0.0, lookahead + 0.5 * step, step, dtype=np.float64)
    s_eval = (float(s) + offsets) % track.total_length
    dx = track._cs_x(s_eval, 1)
    dy = track._cs_y(s_eval, 1)
    ddx = track._cs_x(s_eval, 2)
    ddy = track._cs_y(s_eval, 2)
    curvatures = (dx * ddy - dy * ddx) / ((dx * dx + dy * dy) ** 1.5)
    return float(np.max(np.abs(curvatures)))


def grip_at(surface_field, s: float) -> float:
    """Grip on the road at arc length s: wet grip inside the wet patch, else tarmac grip."""
    lo, hi = surface_field.wet_s_range
    return float(surface_field.wet_mu if lo <= float(s) <= hi else surface_field.tarmac_mu)


def min_grip_ahead(surface_field, s: float, total_length: float, lookahead: float = LOOKAHEAD_M) -> float:
    """Lowest road grip over [s, s + lookahead] (wraps at the lap end): wet grip if that stretch reaches the wet patch."""
    lo, hi = (float(x) for x in surface_field.wet_s_range)
    s = float(s) % float(total_length)
    reaches = lo <= s <= hi or (lo - s) % float(total_length) <= lookahead
    return float(min(surface_field.wet_mu, surface_field.tarmac_mu) if reaches else surface_field.tarmac_mu)


def touches_cone(game, x: float, y: float, psi: float) -> bool:
    """True when the car box at pose (x, y, psi) touches a standing cone. Same geometry as the game's own check
    (game/env/obstacles.py ObstacleManager.check_collision: box centred (lf - lr) / 2 ahead of the centre of mass,
    closest point on the box within the cone radius)."""
    p = game.params
    x_off, hl, hw = (p.lf - p.lr) / 2.0, p.length / 2.0, p.width / 2.0
    c, s_ = math.cos(psi), math.sin(psi)
    for o in game.obstacle_manager.obstacles:
        if o.category == "cone" and o.is_dislodged:
            continue
        dx, dy = o.pos[0] - x, o.pos[1] - y
        bx = c * dx + s_ * dy - x_off
        by = -s_ * dx + c * dy
        cx, cy = min(max(bx, -hl), hl), min(max(by, -hw), hw)
        if (bx - cx) ** 2 + (by - cy) ** 2 <= o.radius ** 2:
            return True
    return False


def speed_limit(game, s: float) -> float:
    """Start speed limit (m/s) at arc length s on the game's current world: corner limit with the lowest grip ahead."""
    kappa = max_curvature_ahead(game.track, s)
    mu = min_grip_ahead(game.surface_field, s, game.track.total_length)
    if kappa <= 1e-9:
        return V_CAP
    return float(min(V_CAP, math.sqrt(LAT_FRACTION * mu * G / kappa)))


class RandomRestartWrapper(gym.Wrapper):
    """Start each episode at a random point of the lap with probability 1 - p_line, else on the start line at rest.

    Must wrap the raw game directly. reset() adds info["restart"] with the start used:
    {"at_line", "s", "ey", "epsi", "v", "v_lim", "redraws"} (redraws = draws thrown away because the car touched a cone).
    step() adds info["restart_at_line"].
    """

    def __init__(self, env: gym.Env, p_line: float = 0.3, p_focus: float = 0.0, focus_max_s: float = 15.0,
                 p_wet_bend: float = 0.0):
        if isinstance(env, gym.Wrapper) or not hasattr(env, "place"):
            raise TypeError("RandomRestartWrapper must wrap the raw game directly (innermost wrapper)")
        if not 0.0 <= float(p_line) <= 1.0:
            raise ValueError(f"p_line must be in [0, 1], got {p_line}")
        super().__init__(env)
        if not 0.0 <= float(p_focus) <= 1.0:
            raise ValueError(f"p_focus must be in [0, 1], got {p_focus}")
        self.p_line = float(p_line)
        self.p_focus = float(p_focus)
        if not 0.0 <= float(p_wet_bend) <= 1.0:
            raise ValueError(f"p_wet_bend must be in [0, 1], got {p_wet_bend}")
        self.p_wet_bend = float(p_wet_bend)
        self.focus_max_steps = int(round(float(focus_max_s) / env.unwrapped.dt))
        self._focus_left = None  # steps left in a focused episode, None otherwise
        self._rng = np.random.default_rng()
        self._at_line = True

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._rng = np.random.default_rng([_STREAM_SALT, int(seed)])
        game = self.env.unwrapped

        restart = None
        redraws = 0
        self._focus_left = None
        if self._rng.random() >= self.p_line:
            focus = self.p_focus > 0.0 and self._rng.random() < self.p_focus
            wet_bend = focus and self.p_wet_bend > 0.0 and self._rng.random() < self.p_wet_bend
            if wet_bend:
                self._move_wet_to_bend(game)
            for _ in range(MAX_TRIES):
                if wet_bend:
                    s = (float(game.surface_field.wet_s_range[0]) - float(self._rng.uniform(*WET_LEAD))) % game.track.total_length
                else:
                    s = self._focus_s(game) if focus else float(self._rng.uniform(0.0, game.track.total_length))
                ey = float(self._rng.uniform(-EY_MAX, EY_MAX))
                epsi = float(self._rng.uniform(-EPSI_MAX, EPSI_MAX))
                v_lim = speed_limit(game, s)
                v = float(self._rng.uniform(0.0, v_lim))
                if touches_cone(game, *game.track.to_cartesian(s, ey, epsi)):
                    redraws += 1
                    continue
                obs, info = game.place(s, ey=ey, epsi=epsi, v=v)
                restart = {"at_line": False, "s": s, "ey": ey, "epsi": epsi, "v": v, "v_lim": v_lim, "redraws": redraws,
                           "focus": focus, "wet_bend": wet_bend}
                if focus:
                    self._focus_left = self.focus_max_steps
                break
        if restart is None:  # drawn for the line, or every draw touched a cone: the car stays where reset put it
            restart = {"at_line": True, "s": 0.0, "ey": float(game.ey_prev), "epsi": 0.0, "v": 0.0,
                       "v_lim": speed_limit(game, 0.0), "redraws": redraws, "focus": False, "wet_bend": False}

        self._at_line = restart["at_line"]
        info = dict(info)
        info["restart"] = restart
        return obs, info

    def _move_wet_to_bend(self, game) -> None:
        """Move the drawn wet patch (keeping its length and grip) so it covers a point of a random hard bend."""
        sf = game.surface_field
        length = float(sf.wet_s_range[1]) - float(sf.wet_s_range[0])
        lo, hi = WET_BENDS[int(self._rng.integers(len(WET_BENDS)))]
        point = float(self._rng.uniform(lo, hi))
        start = point - float(self._rng.uniform(0.0, length))
        sf.wet_s_range = (start, start + length)
        if getattr(game, "sensors", False):  # the picture's wet map is drawn once per reset (game/sensors/bev.py:43-49, :116-118):
            game.bev_sensor.update_surface_field(sf)  # redraw it, or cars that read the picture see the old patch

    def _focus_s(self, game) -> float:
        """Arc length of a focused start: one of the four hard zones, each equally likely."""
        L = float(game.track.total_length)
        zone = int(self._rng.integers(4))
        if zone == 0:
            lo, hi = HAIRPIN_ZONE
        elif zone == 1:
            w_lo, w_hi = (float(x) for x in game.surface_field.wet_s_range)
            lo, hi = w_lo - WET_BEFORE, w_hi + WET_AFTER
        elif zone == 2:
            lo, hi = RETURN_ZONE
        else:
            cones = [o for o in game.obstacle_manager.obstacles if o.category == "cone"]
            if not cones:
                return float(self._rng.uniform(0.0, L))
            c = float(game.track.project(*cones[int(self._rng.integers(len(cones)))].pos).s)
            lo, hi = c - CONE_BEFORE, c - CONE_GAP
        return float(self._rng.uniform(lo, hi)) % L

    def step(self, action):
        obs, terminated, truncated, info = self.env.step(action)  # the raw game returns 4 values (no reward)
        info["restart_at_line"] = self._at_line
        if self._focus_left is not None:
            self._focus_left -= 1
            if self._focus_left <= 0 and not terminated:
                truncated = True  # time limit of a focused episode: bootstrapped, not a failure
                info["focus_time_limit"] = True
        return obs, terminated, truncated, info
