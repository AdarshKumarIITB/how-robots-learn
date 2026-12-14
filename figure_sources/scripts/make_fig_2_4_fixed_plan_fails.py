"""Figure 2.4: the same commands, on the same lap, crash when the grip changes by 1%.

The saved lap commands (classical_control/saved_lap_actions.npy, one [steering, pedal]
pair per 0.02 s step) are played back in order, with no feedback, on the one lap they
were written for (FrozenRoadEnv at its fixed seed), three times:
  1. with the dry grip they were written for (1.0): a clean lap;
  2. with 1% less dry grip (0.99);
  3. with 1% more dry grip (1.01).
Nothing else changes: same road, cones, wet patch and wet grip. The figure draws the
three paths on one map, with an X where a run hit the barrier.

As a check on the page text only (not drawn), it also plays the commands on 100 new
random laps (RacecarGymEnv, seeds 0-99) and prints how many it finished.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_2_4_fixed_plan_fails.py
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path
import make_fig_3_rl_style as st

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from classical_control.fixed_road import ACTIONS_PATH, DT, SEED, FrozenRoadEnv  # noqa: E402
from game.env.racecar_env import RacecarGymEnv  # noqa: E402
from game.env.track import ReferenceTrack  # noqa: E402

OUT = st.output_dir() / "fig-2-4-fixed-plan-fails.svg"

MAX_STEPS = 3000
GRIPS = {"plan": 1.0, "less": 0.99, "more": 1.01}

# Page style (whitepaper.html body font and palette).
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
INK, MUTED = "#1f2937", "#6b7280"
BLUE, ORANGE = "#1d4ed8", "#c2410c"
ROAD, ROAD_EDGE = "#e5e7eb", "#9ca3af"


# --------------------------------------------------------------------------- replays

class GripChangedRoadEnv(FrozenRoadEnv):
    """The known lap with only the dry grip changed."""

    dry_grip = 1.0

    def _configure_world(self, rng: np.random.RandomState) -> None:
        super()._configure_world(rng)
        self.surface_field.tarmac_mu = self.dry_grip


def replay(env: RacecarGymEnv, seed: int, actions: np.ndarray) -> dict:
    """Play the saved commands in order, open loop, and record where the car went."""
    env.reset(seed=seed)
    path = [(env.model.state.x, env.model.state.y)]
    reason, info, off_road = "commands ran out", {}, False
    try:
        for action in actions:
            _, terminated, truncated, info = env.step(action)
            path.append((env.model.state.x, env.model.state.y))
            off_road |= bool(info["off_track"])
            if terminated or truncated:
                reason = env.last_transition["termination_reason"]
                break
    finally:
        env.close()
    return {
        "grip": float(env.surface_field.tarmac_mu),
        "reason": reason,  # "lap", "barrier" (hit the barrier) or "off_track" (3 s off)
        "end_s": float(env.s_prev),
        "seconds": float(info["timing"]["adjusted_time"]),
        "cone_hits": int(env.cone_hits),
        "clean": reason == "lap" and env.cone_hits == 0 and not off_road,
        "path": np.asarray(path),
    }


def collect() -> dict:
    actions = np.asarray(np.load(ACTIONS_PATH), dtype=np.float32)
    print(f"commands: {len(actions)} steps of {DT} s")
    runs = {}
    for name, grip in GRIPS.items():
        env = GripChangedRoadEnv(max_steps=MAX_STEPS, dt=DT, sensors=False)
        env.dry_grip = grip
        run = replay(env, SEED, actions)
        runs[name] = run
        print(f"known lap, dry grip {run['grip']:.2f}: {run['reason']}, clean={run['clean']}, "
              f"ended at s={run['end_s']:.1f} m after {(len(run['path']) - 1) * DT:.2f} s, "
              f"lap time {run['seconds']:.2f} s, cones hit {run['cone_hits']}")
    if not runs["plan"]["clean"]:
        raise SystemExit("the commands no longer drive a clean lap on their own lap")
    for name in ("less", "more"):
        if runs[name]["reason"] != "barrier":
            raise SystemExit(f"the {name}-grip run did not hit the barrier; relabel the figure")
    return runs


def check_new_laps(actions_path: Path = ACTIONS_PATH) -> None:
    """Page-text check only: the commands on 100 new random laps."""
    actions = np.asarray(np.load(actions_path), dtype=np.float32)
    runs = [replay(RacecarGymEnv(sensors=False, max_steps=MAX_STEPS), seed, actions)
            for seed in range(100)]
    reasons = collections.Counter(r["reason"] for r in runs)
    print(f"new laps finished: {reasons['lap']} of {len(runs)}; how they ended: {dict(reasons)}")


# --------------------------------------------------------------------------- drawing

def fmt(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


class MapFrame:
    """World metres to SVG pixels: x to the right, y up (flipped for SVG)."""

    def __init__(self, track: ReferenceTrack, window: tuple, left: float, top: float, k: float) -> None:
        self.track, self.k, self.left, self.top = track, k, left, top
        self.x0, self.x1, self.y0, self.y1 = window

    def px(self, x: float, y: float) -> tuple[float, float]:
        return self.left + (x - self.x0) * self.k, self.top + (self.y1 - y) * self.k

    def frenet(self, s: float, e_y: float) -> tuple[float, float]:
        x, y, _ = self.track.to_cartesian(s, e_y)
        return self.px(x, y)

    def edge(self, e_y: float) -> list:
        return [self.frenet(v, e_y) for v in np.arange(0.0, self.track.total_length, 1.0)]


def poly(points: list, close: bool = False) -> str:
    d = "M" + " L".join(f"{fmt(x)},{fmt(y)}" for x, y in points)
    return d + (" Z" if close else "")


def line(frame: MapFrame, path: np.ndarray, colour: str) -> str:
    pts = [frame.px(x, y) for x, y in path[::2]] + [frame.px(*path[-1])]
    return (f'<path d="{poly(pts)}" fill="none" stroke="{colour}" stroke-width="2.5" '
            f'stroke-linejoin="round" stroke-linecap="round"/>')


def cross(cx: float, cy: float, r: float = 7.0) -> list[str]:
    d = (f"M{fmt(cx - r)},{fmt(cy - r)} L{fmt(cx + r)},{fmt(cy + r)} "
         f"M{fmt(cx - r)},{fmt(cy + r)} L{fmt(cx + r)},{fmt(cy - r)}")
    return [f'<path d="{d}" stroke="#ffffff" stroke-width="8" stroke-linecap="round"/>',
            f'<path d="{d}" stroke="{ORANGE}" stroke-width="4" stroke-linecap="round"/>']


def text(x: float, y: float, s: str, size: int = 16, fill: str = INK,
         weight: int = 400, anchor: str = "start") -> str:
    w = f' font-weight="{weight}"' if weight != 400 else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}" fill="{fill}"{w}{a}>{s}</text>'


def label(x: float, y: float, lead: str, rest: str, anchor: str = "start") -> str:
    """A bold lead and a plain rest, on one line."""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return (f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="16" fill="{INK}"{a}>'
            f'<tspan font-weight="600">{lead}</tspan>{rest}</text>')


def write_svg(runs: dict, out: Path = OUT) -> None:
    track = ReferenceTrack()
    plan, less, more = runs["plan"], runs["less"], runs["more"]

    # Map window: the road plus both crash points, with a little room.
    hw = track.half_width
    road = np.array([track.to_cartesian(s, e)[:2] for s in np.arange(0.0, track.total_length, 1.0)
                     for e in (-hw, hw)])
    ends = np.array([less["path"][-1], more["path"][-1]])
    lo = np.minimum(road.min(0), ends.min(0)) - 3.0
    hi = np.maximum(road.max(0), ends.max(0)) + 3.0
    window = (lo[0], hi[0], lo[1], hi[1])

    width, margin, map_top = 760, 4, 60
    k = (width - 2 * margin) / (hi[0] - lo[0])
    frame = MapFrame(track, window, margin, map_top, k)
    height = round(map_top + (hi[1] - lo[1]) * k + 4)

    ring = f"{poly(frame.edge(hw), True)} {poly(frame.edge(-hw), True)}"
    a, b = frame.frenet(0.0, -hw - 1.0), frame.frenet(0.0, hw + 1.0)
    sx, sy = frame.frenet(0.0, hw + 1.0)
    less_x, less_y = frame.px(*less["path"][-1])
    more_x, more_y = frame.px(*more["path"][-1])
    loop_x, loop_y = frame.frenet(760.0, -hw - 1.0)

    body = [
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        text(margin, 24, "The same commands, on the same lap", 18, INK, 700),
        # road and start line
        f'<path d="{ring}" fill="{ROAD}" fill-rule="evenodd"/>',
        f'<path d="{ring}" fill="none" stroke="{ROAD_EDGE}" stroke-width="1"/>',
        f'<line x1="{fmt(a[0])}" y1="{fmt(a[1])}" x2="{fmt(b[0])}" y2="{fmt(b[1])}" '
        f'stroke="{INK}" stroke-width="2"/>',
        text(sx, sy - 10, "Start", 14, MUTED, 400, "middle"),
        f'<path d="M{fmt(sx + 26)},{fmt(sy - 15)} h24 m-6,-5 l6,5 l-6,5" fill="none" '
        f'stroke="{MUTED}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>',
        # the two crashed runs under the clean one, so each shows where it left the plan
        line(frame, less["path"], ORANGE),
        line(frame, more["path"], ORANGE),
        line(frame, plan["path"], BLUE),
        *cross(less_x, less_y),
        *cross(more_x, more_y),
        label(less_x - 30, less_y - 28, "1% less grip:", " crashes"),
        label(more_x + 2, more_y + 34, "1% more grip:", " crashes", "end"),
        label(loop_x + 14, loop_y + 4, "Grip as planned:", " clean lap"),
    ]

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONT}" role="img" '
        f'aria-label="One map of the lap the commands were written for, with three runs of '
        f'the same commands. With the grip they were planned for, the car drives a clean lap. '
        f'With 1% less grip, it crashes into the barrier about two-thirds of the way round. '
        f'With 1% more grip, it misses the hairpin and crashes into the barrier.">\n'
        + "\n".join(body) + "\n</svg>\n"
    )
    out.write_text(svg, encoding="utf-8")
    print(f"wrote {out} ({len(svg) // 1024} KB, {width}x{height})")


def main() -> None:
    runs = collect()
    check_new_laps()
    write_svg(runs)


if __name__ == "__main__":
    main()
