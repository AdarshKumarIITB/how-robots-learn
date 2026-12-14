"""The rules for choosing the car that goes into the fine-tune, as plain functions. All were fixed before the new car was scored."""
from __future__ import annotations
import math
from typing import Dict, List

HAIRPIN_M = 178.0
QUALIFY_LAPS = 90        # laps of 100 reaching 178 m driving forwards
START_BAR = 50           # PLAN_v2.md:162, a guess
TIE_RUNS = 5             # within this many runs, the car with the hidden lap share wins
FIVE_S_STEPS = 250       # 5 s at 0.02 s per simulator step
FAILS = ("barrier", "off_track", "stall")


def forwards(vx: float, heading_error: float) -> bool:
    """Driving forwards: positive forward speed, and the nose within 90 degrees of the road's direction."""
    return vx > 0.0 and abs(heading_error) < math.pi / 2


def forwards_strict(vx: float, heading_error: float) -> bool:
    """Reported only, to show how much the count hangs on the line drawn: at least 3 m/s, and the nose within 45 degrees."""
    return vx >= 3.0 and abs(heading_error) < math.pi / 4


def lasted_5s(sim_steps: int, end_reason: str) -> bool:
    """A run fails the test only if a crash or stall ended it within 5 s. An end at exactly 5.00 s counts as a fail."""
    return not (end_reason in FAILS and sim_steps <= FIVE_S_STEPS)


def choose(cars: List[Dict]) -> Dict:
    """cars: two of {"name", "forward_178", "lasted_5s", "hidden_lap_share"}. Returns the chosen name (or None) and why."""
    qualified = [c for c in cars if c["forward_178"] >= QUALIFY_LAPS]
    if not qualified:
        return {"chosen": None, "why": "neither car qualifies", "qualified": [], "meets_start_bar": None}
    if len(qualified) == 1:
        car, why = qualified[0], "only this car qualifies"
    else:
        a, b = qualified
        gap = abs(a["lasted_5s"] - b["lasted_5s"])
        if gap <= TIE_RUNS:
            hidden = [c for c in qualified if c["hidden_lap_share"]]
            if len(hidden) != 1: raise ValueError("the tie rule needs exactly one car with the hidden lap share")
            car, why = hidden[0], f"both qualify, {gap} runs apart, within {TIE_RUNS}: the car with the hidden lap share"
        else:
            car = max(qualified, key=lambda c: c["lasted_5s"])
            why = f"both qualify, {gap} runs apart, more than {TIE_RUNS}: the car with more runs lasting 5 s"
    return {"chosen": car["name"], "why": why, "qualified": [c["name"] for c in qualified], "meets_start_bar": car["lasted_5s"] >= START_BAR}
