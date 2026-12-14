"""Figure 3 (imitation learning) 02: errors snowball.

A schematic, not data from the game. A top-down road that runs straight and then bends. The
teacher's line runs down the middle, inside a pale blue band: the only places the student has
examples from. The student starts on the teacher's line and makes a small mistake. That takes it
out of the band, somewhere the teacher never drove. With no examples there, its next mistake is
bigger, and it leaves the road before the bend. Thin orange rungs mark the gap between the two
lines at even steps, so the reader sees the gap grow.

Run (from any folder):
  python3 whitepaper/scripts/make_fig_3_il_02_errors_snowball.py
"""

from __future__ import annotations

import math
from pathlib import Path
import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-3-il-02-errors-snowball.svg"

# Page style (STYLE.md for the imitation-learning figures).
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
INK, MUTED = "#1f2937", "#6b7280"
BLUE, BLUE_BAND = "#1d4ed8", "#dbeafe"
ORANGE = "#c2410c"
ROAD, ROAD_EDGE = "#e5e7eb", "#9ca3af"

WIDTH, HEIGHT = 760, 232

# Road centre line (pixels, y down): a straight from off the left edge, then a left bend.
ROAD_Y = 92.0               # height of the straight
BEND_X = 615.0              # where the bend starts
RADIUS = 170.0
TURN = math.radians(62.0)   # the bend turns up the page by this much
ROAD_W = 60.0               # road width (STYLE: about 50-60)
BAND_W = 24.0               # the band where the teacher's examples are (a little wider than
                            # STYLE's 18-22, so it shows on the grey road)
BAND_EDGE = 0.35            # opacity of the thin blue edge round the band

# The student's drift below the teacher's line on the straight. It grows like a snowball:
# gap = SCALE * (exp((x - SLIP_X) / GROW) - 1), from 0 at the small mistake to CRASH_GAP.
SLIP_X = 150.0              # moment 1: a small mistake
CRASH_X = 565.0             # where the student stops, off the road
CRASH_GAP = 56.0            # its distance below the teacher's line there
GROW = 150.0
SCALE = CRASH_GAP / (math.exp((CRASH_X - SLIP_X) / GROW) - 1.0)
OUT_GAP = BAND_W / 2 + 3.0      # here the student's line has just left the band
BIG_GAP = 26.0                  # moment 3: a bigger mistake, still just on the road
STEP = 60.0                     # the gap is marked every STEP pixels


def gap_at(x: float) -> float:
    """The student's distance below the teacher's line."""
    return 0.0 if x <= SLIP_X else SCALE * (math.exp((x - SLIP_X) / GROW) - 1.0)


def x_at_gap(g: float) -> float:
    return SLIP_X + GROW * math.log(g / SCALE + 1.0)


OUT_X = x_at_gap(OUT_GAP)   # moment 2: somewhere the teacher never drove
BIG_X = x_at_gap(BIG_GAP)   # moment 3


def fmt(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- shapes

def road_path() -> str:
    """Centre line: straight, then an arc turning up, then straight off the canvas."""
    cx, cy = BEND_X, ROAD_Y - RADIUS
    ex, ey = cx + RADIUS * math.sin(TURN), cy + RADIUS * math.cos(TURN)
    fx, fy = ex + 200 * math.cos(TURN), ey - 200 * math.sin(TURN)
    return (f"M-30,{fmt(ROAD_Y)} L{fmt(BEND_X)},{fmt(ROAD_Y)} "
            f"A{fmt(RADIUS)},{fmt(RADIUS)} 0 0 0 {fmt(ex)},{fmt(ey)} L{fmt(fx)},{fmt(fy)}")


def on_bend(angle_deg: float) -> tuple[float, float, float]:
    """A point on the bend's centre line, and the heading there in degrees."""
    a = math.radians(angle_deg)
    return BEND_X + RADIUS * math.sin(a), ROAD_Y - RADIUS + RADIUS * math.cos(a), -angle_deg


def student_path() -> str:
    xs = [-30.0] + [SLIP_X + 4.0 * i for i in range(int((CRASH_X - SLIP_X) / 4.0) + 1)]
    xs.append(CRASH_X)
    return "M" + " L".join(f"{fmt(x)},{fmt(ROAD_Y + gap_at(x))}" for x in sorted(set(xs)))


def rung(x: float) -> str:
    """The gap between the two lines at x."""
    return (f'<line x1="{fmt(x)}" y1="{fmt(ROAD_Y)}" x2="{fmt(x)}" y2="{fmt(ROAD_Y + gap_at(x))}" '
            f'stroke="{ORANGE}" stroke-width="2" opacity="0.7"/>')


def dot(x: float) -> str:
    return (f'<circle cx="{fmt(x)}" cy="{fmt(ROAD_Y + gap_at(x))}" r="4.5" fill="{ORANGE}" '
            f'stroke="#ffffff" stroke-width="1.5"/>')


def cross(cx: float, cy: float, r: float = 9.0) -> str:
    d = (f"M{fmt(cx - r)},{fmt(cy - r)} L{fmt(cx + r)},{fmt(cy + r)} "
         f"M{fmt(cx - r)},{fmt(cy + r)} L{fmt(cx + r)},{fmt(cy - r)}")
    return f'<path d="{d}" stroke="{ORANGE}" stroke-width="3" stroke-linecap="round"/>'


def text(x: float, y: float, s: str, size: int = 16, fill: str = INK,
         weight: int = 400, anchor: str = "start") -> str:
    w = f' font-weight="{weight}"' if weight != 400 else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}" fill="{fill}"{w}{a}>{s}</text>'


def numbered(x: float, y: float, n: int, words: str, anchor: str = "start") -> str:
    """A label led by its moment number in bold orange."""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return (f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="16" fill="{INK}"{a}>'
            f'<tspan fill="{ORANGE}" font-weight="700">{n}</tspan> {words}</text>')


def leader(x1: float, y1: float, x2: float, y2: float) -> str:
    return (f'<line x1="{fmt(x1)}" y1="{fmt(y1)}" x2="{fmt(x2)}" y2="{fmt(y2)}" '
            f'stroke="{MUTED}" stroke-width="1.2"/>')


def car(kind: str, x: float, y: float, deg: float = 0.0) -> str:
    rot = f" rotate({fmt(deg)})" if deg else ""
    return f'<use href="#car-{kind}" transform="translate({fmt(x)},{fmt(y)}){rot}"/>'


CARS = (
    '<defs>\n'
    f'  <g id="car-teacher"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{BLUE}"/>'
    '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>\n'
    f'  <g id="car-student"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{ORANGE}"/>'
    '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>\n'
    '</defs>'
)


# --------------------------------------------------------------------------- figure

def write_svg(out: Path = OUT) -> None:
    road = road_path()
    below = ROAD_Y + ROAD_W / 2 + 1.5           # the road's lower edge on the straight
    above = ROAD_Y - ROAD_W / 2 - 1.5
    crash_y = ROAD_Y + gap_at(CRASH_X)
    tx, ty, th = on_bend(34.0)
    rungs = [SLIP_X + STEP * i for i in range(1, int((CRASH_X - SLIP_X) / STEP) + 1)]
    band_x = 260.0

    body = [
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        CARS,
        # the road, then the band where the teacher's examples are
        f'<path d="{road}" fill="none" stroke="{ROAD_EDGE}" stroke-width="{fmt(ROAD_W + 3)}"/>',
        f'<path d="{road}" fill="none" stroke="{ROAD}" stroke-width="{fmt(ROAD_W)}"/>',
        f'<path d="{road}" fill="none" stroke="{BLUE}" stroke-width="{fmt(BAND_W + 2)}" '
        f'opacity="{BAND_EDGE}"/>',
        f'<path d="{road}" fill="none" stroke="{BLUE_BAND}" stroke-width="{fmt(BAND_W)}"/>',
        # the gap at even steps, then the student's line under the teacher's
        *[rung(x) for x in rungs],
        f'<path d="{student_path()}" fill="none" stroke="{ORANGE}" stroke-width="2.5" '
        f'stroke-linejoin="round" stroke-linecap="round"/>',
        f'<path d="{road}" fill="none" stroke="{BLUE}" stroke-width="2.5" stroke-linejoin="round"/>',
        dot(SLIP_X), dot(OUT_X), dot(BIG_X),
        cross(CRASH_X, crash_y),
        car("student", 52, ROAD_Y),
        car("teacher", tx, ty, th),
        # labels above the road
        text(52, above - 12, "Student", 16, ORANGE, 700, "middle"),
        leader(band_x, ROAD_Y - BAND_W / 2 - 1, band_x, above - 26),
        text(band_x - 20, above - 34, "Where the teacher drove: examples here", 16, BLUE, 600),
        text(tx - 26, ty - 24, "Teacher", 16, BLUE, 700, "end"),
        # the moments, below the road
        leader(SLIP_X, ROAD_Y + 6, SLIP_X, below + 20),
        numbered(SLIP_X - 8, below + 38, 1, "A small mistake"),
        leader(OUT_X, ROAD_Y + OUT_GAP + 6, OUT_X, below + 52),
        numbered(OUT_X + 8, below + 70, 2, "Where the teacher never drove:", "end"),
        text(OUT_X + 8, below + 91, "no examples here", 16, INK, 400, "end"),
        leader(BIG_X, ROAD_Y + BIG_GAP + 6, BIG_X, below + 52),
        numbered(BIG_X - 8, below + 70, 3, "So a bigger mistake"),
        text(CRASH_X + 18, crash_y + 6, "Off the road", 16, ORANGE, 700),
    ]

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="{FONT}" role="img" '
        f'aria-label="A road seen from above, straight and then bending. The teacher drives down '
        f'the middle, inside a pale blue band: the only places the student has examples from. '
        f'The student starts on the teacher\'s line. One: it makes a small mistake. Two: that '
        f'takes it out of the band, where the teacher never drove and there are no examples. '
        f'Three: there it makes a bigger mistake. The gap between the two lines grows at every '
        f'step, until the student leaves the road and crashes.">\n'
        + "\n".join(body) + "\n</svg>\n"
    )
    out.write_text(svg, encoding="utf-8")
    print(f"wrote {out} ({len(svg) // 1024} KB, {WIDTH}x{HEIGHT})")
    print("gap at each step (px): " + ", ".join(f"{gap_at(x):.1f}" for x in rungs))
    print(f"moments at x = {SLIP_X:.0f}, {OUT_X:.0f}, {BIG_X:.0f}; crash at x = {CRASH_X:.0f}")


if __name__ == "__main__":
    write_svg()
