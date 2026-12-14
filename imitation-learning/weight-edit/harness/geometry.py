"""Lap geometry from the game's own track splines, with the same curvature formula as the telemetry sensor
(RL-Agent-V1/game/sensors/telemetry.py:71-78). Used to write INPUT_LAYOUT.md, so its numbers come from code.

    python3 harness/geometry.py        # prints JSON
"""
from __future__ import annotations
import json
import numpy as np

import common  # noqa: F401  (paths)

BEND_KAPPA = 0.02        # 1/m: a "bend" here is where the road turns tighter than a 50 m radius (a reading rule, not a game rule)


def curvature(track, s):
    s = np.asarray(s, np.float64) % track.total_length
    dx, dy = track._cs_x(s, 1), track._cs_y(s, 1)
    ddx, ddy = track._cs_x(s, 2), track._cs_y(s, 2)
    return (dx * ddy - dy * ddx) / ((dx * dx + dy * dy) ** 1.5)


def facts():
    from game.env.track import ReferenceTrack
    t = ReferenceTrack()
    s = np.arange(0.0, t.total_length, 0.25)
    k = curvature(t, s)
    tight = np.abs(k) > BEND_KAPPA
    bends, i = [], 0
    while i < len(s):
        if tight[i]:
            j = i
            while j + 1 < len(s) and tight[j + 1]: j += 1
            seg = slice(i, j + 1)
            turn = float(np.sum(k[seg]) * 0.25)
            m = i + int(np.argmax(np.abs(k[seg])))
            bends.append({"from_m": float(s[i]), "to_m": float(s[j]), "turn_deg": round(float(np.degrees(turn)), 1),
                          "side": "left" if turn > 0 else "right", "tightest_radius_m": round(float(1.0 / abs(k[m])), 1), "tightest_at_m": float(s[m])})
            i = j + 1
        else:
            i += 1
    hp = next(b for b in bends if 150.0 <= b["from_m"] <= 200.0)
    r_max = lambda lo, hi: round(float(1.0 / np.abs(k[(s >= lo) & (s < hi)]).max()), 1)
    return {"lap_length_m": float(t.total_length), "road_half_width_m": float(t.half_width), "kerb_width_m": float(t.kerb_width),
            "barrier_distance_m": float(t.nominal_barrier_dist), "bend_rule": f"|curvature| > {BEND_KAPPA} per m",
            "hairpin": hp, "tightest_radius_0_to_150_m": r_max(0.0, 150.0), "tightest_radius_150_m_to_hairpin": r_max(150.0, hp["from_m"]), "bends": bends}


if __name__ == "__main__":
    print(json.dumps(facts(), indent=1))
