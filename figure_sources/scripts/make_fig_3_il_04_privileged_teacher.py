"""Figure 3-IL-04: a teacher that already drives well, and a student that copies it.

The one takeaway: the teacher is a car that already drives well because it learned by practice in the simulator, and
it can be asked what to do at any moment. The student copies that answer using only real sensors. Facts a real car
can't sense are an optional extra that makes the teacher easier to train; they are not what makes the method work.

The same moment drawn twice, side by side: a car before a left bend with a wet patch.
  Teacher (left, blue)    "Drives well already. Learned by practice in the simulator." The facts only the simulator
                          knows (grip under the car, grip on the wet patch, how far away the bend is) are drawn as
                          dashed pills with dashed leader lines, under a note "Optional extras: facts a real car
                          can't sense". It stays in the simulator.
  Student (right, orange) only what real sensors give: lidar lines to the road edges and its own speed.
  Between them            the teacher's answer for this moment, which the student copies, at every moment.

Why "optional" and nothing more: in my game the teacher really was the perfect-information car
(imitation-learning/distill-dagger/README.md:3). No lidar or picture teacher was ever run, so the figure never says
or implies that one was; it only marks the extra facts as optional.

What the labels stand for in the game (checked in code):
  - The teacher's inputs include grip under the car, wet grip, dry grip, distance to the wet patch and the road's
    bends up to 120 m ahead, and no lidar: RL-PPO-Privileged-inputs/src/obs_compact.py:9,12,19,33,63,160,181-183.
  - The teacher learned by practice (PPO): imitation-learning/distill-dagger/dd/teacher.py:3-4.
  - Grip is 0.90-1.05 on dry road and 0.22-0.35 on the wet patch, so 1.0 and 0.3 are typical: game/env/surface.py:60,65.
  - The lidar student gets its own speed (car block), 128 lidar distances and 16 wet-look bands ahead, no grip numbers:
    RL-Agent-V1/src/obs_valid.py:14. So the figure never says the student can't see the wet patch.
The scene itself is a toy (not to scale), in the shared style of the imitation-learning figures.

Standard library only. Run from anywhere:
  python3 whitepaper/scripts/make_fig_3_il_04_privileged_teacher.py
Writes whitepaper/graphics/fig-3-il-04-privileged-teacher.svg (760 wide).
"""

from __future__ import annotations

import math
from pathlib import Path
import make_fig_3_rl_style as st
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parents[2]
OUT = st.output_dir() / "fig-3-il-04-privileged-teacher.svg"

# ---------------------------------------------------------------------------
# Style (shared imitation-learning set)
# ---------------------------------------------------------------------------
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
TEXT, MUTED = "#1f2937", "#6b7280"
BLUE, BLUE_CARD = "#1d4ed8", "#eff6ff"
ORANGE = "#c2410c"
ROAD, ROAD_EDGE = "#e5e7eb", "#9ca3af"
PANEL = "#f9fafb"
WET = "#93c5fd"          # the wet patch, as in section 2

# ---------------------------------------------------------------------------
# Layout (SVG units = css px at 760 wide)
# ---------------------------------------------------------------------------
W = 760
PW, PH = 272, 226                 # each scene panel
XL, XR = 8, W - 8 - PW            # left (teacher) and right (student) panel x
Y_HEAD, Y_SUB = 24, 47            # heading and the first of its two lines underneath
LINE = 20                         # line spacing for two-line text
YP = Y_SUB + LINE + 15            # panel top
Y_FOOT = YP + PH + 30             # line under each panel
H = Y_FOOT + 22

# ---------------------------------------------------------------------------
# The scene, in panel coordinates (0..PW, 0..PH): a straight, then a left bend
# ---------------------------------------------------------------------------
ROAD_W = 50                       # road width (edge stroke is ROAD_W + 3)
ROAD_Y = 150                      # the first straight's centre line
TOP_Y = ROAD_Y - 108             # the road's exit straight, after the S
CAR_X = 34                        # car centre on the first straight
# Same S as the set's sample road: straight, a left bend, a right bend, straight out (two cubics).
BENDS = [
    [(112, ROAD_Y), (168, ROAD_Y), (182, ROAD_Y - 22), (202, ROAD_Y - 56)],
    [(202, ROAD_Y - 56), (222, ROAD_Y - 90), (238, TOP_Y), (282, TOP_Y)],
]
TAG_Y = ROAD_Y + ROAD_W / 2 + 28  # the row of tags under the road
WET_S = (142, 202)                # the wet patch, as arc length along the centre line (px): on the left bend
BEND_PILL_X = 90                  # centre of the teacher's "left bend" tag (kept clear of the panel's left edge)


def f2(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def centre_line() -> list[tuple[float, float]]:
    """Centre line sampled densely: in from the left, the S, then out of the panel to the right."""
    pts = [(float(x), float(ROAD_Y)) for x in range(-10, BENDS[0][0][0])]
    for (x0, y0), (x1, y1), (x2, y2), (x3, y3) in BENDS:
        n = 160
        for i in range(n + 1):
            t = i / n
            a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3
            pts.append((a * x0 + b * x1 + c * x2 + d * x3, a * y0 + b * y1 + c * y2 + d * y3))
    pts += [(x, float(TOP_Y)) for x in range(BENDS[-1][-1][0] + 1, PW + 12)]
    return pts


def arc_lengths(pts):
    s = [0.0]
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        s.append(s[-1] + math.hypot(bx - ax, by - ay))
    return s


def offset(pts, d: float):
    """Offset the line by d to the left of travel (screen up for a car driving right)."""
    out = []
    for i, (x, y) in enumerate(pts):
        ax, ay = pts[max(i - 1, 0)]
        bx, by = pts[min(i + 1, len(pts) - 1)]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy) or 1.0
        out.append((x + d * dy / L, y - d * dx / L))
    return out


def polyline_d(pts) -> str:
    return "M" + " L".join(f"{f2(x)},{f2(y)}" for x, y in pts)


CENTRE = centre_line()
S = arc_lengths(CENTRE)


def point_at(s_target: float):
    for i in range(1, len(S)):
        if S[i] >= s_target:
            return CENTRE[i]
    return CENTRE[-1]


def ray_hit(ox, oy, ang, edges, max_r=400.0):
    """Nearest hit of a ray from (ox, oy) at angle ang (radians, screen) with any edge polyline."""
    dx, dy = math.cos(ang), math.sin(ang)
    best = max_r
    for poly in edges:
        for (ax, ay), (bx, by) in zip(poly, poly[1:]):
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = ((ax - ox) * ey - (ay - oy) * ex) / den
            u = ((ax - ox) * dy - (ay - oy) * dx) / den
            if 0 <= u <= 1 and 1e-6 < t < best:
                best = t
    return ox + best * dx, oy + best * dy


# ---------------------------------------------------------------------------
# SVG pieces
# ---------------------------------------------------------------------------
def text(x, y, s, size=15, fill=TEXT, weight=None, anchor=None) -> str:
    extra = (f' font-weight="{weight}"' if weight else "") + (f' text-anchor="{anchor}"' if anchor else "")
    return f'<text x="{f2(x)}" y="{f2(y)}" font-size="{size}" fill="{fill}"{extra}>{escape(s)}</text>'


def text_w(s: str, size=15, bold=True) -> float:
    """Rough width of a label, for sizing its pill (system-ui, semibold)."""
    return len(s) * size * (0.56 if bold else 0.52)


DASH = ' stroke-dasharray="5 3"'   # dashed = an optional extra fact


def pill(cx, cy, label, colour, dashed=False) -> str:
    w = text_w(label) + 16
    return (f'<rect x="{f2(cx - w / 2)}" y="{f2(cy - 13)}" width="{f2(w)}" height="26" rx="13" '
            f'fill="#ffffff" stroke="{colour}" stroke-width="1.5"{DASH if dashed else ""}/>'
            + text(cx, cy + 5.5, label, 15, colour, 600, "middle"))


def road(clip_id: str) -> list[str]:
    d = polyline_d(CENTRE)
    i0 = next(i for i, s in enumerate(S) if s >= WET_S[0])
    i1 = next(i for i, s in enumerate(S) if s >= WET_S[1])
    return [
        f'<path d="{d}" fill="none" stroke="{ROAD_EDGE}" stroke-width="{ROAD_W + 3}" stroke-linejoin="round"/>',
        f'<path d="{d}" fill="none" stroke="{ROAD}" stroke-width="{ROAD_W}" stroke-linejoin="round"/>',
        f'<path d="{polyline_d(CENTRE[i0:i1 + 1])}" fill="none" stroke="{WET}" stroke-width="{ROAD_W}" '
        f'stroke-linejoin="round"/>',
    ]


def car(kind: str) -> str:
    return f'<use href="#car-{kind}" transform="translate({CAR_X},{ROAD_Y})"/>'


def teacher_scene() -> list[str]:
    """The extra facts are all dashed (pills, leader lines, bracket): optional, not what makes the method work."""
    out = road("t")
    out.append(car("teacher"))
    # Grip under the car: a tag below the road, pointing up at the car.
    out.append(f'<line x1="{CAR_X}" y1="{ROAD_Y + 9}" x2="{CAR_X}" y2="{ROAD_Y + ROAD_W / 2 + 14}" '
               f'stroke="{BLUE}" stroke-width="1.5"{DASH}/>')
    out.append(pill(CAR_X + 36, TAG_Y, "dry, grip 1.0", BLUE, dashed=True))
    # Grip on the wet patch: a tag in the same row, with a line up to the patch.
    wx, wy = point_at((WET_S[0] + WET_S[1]) / 2)
    px = PW - 66
    out.append(f'<line x1="{f2(wx)}" y1="{f2(wy)}" x2="{f2(px)}" y2="{f2(TAG_Y - 13)}" stroke="{BLUE}" '
               f'stroke-width="1.5"{DASH}/>')
    out.append(f'<circle cx="{f2(wx)}" cy="{f2(wy)}" r="3" fill="{BLUE}"/>')
    out.append(pill(px, TAG_Y, "wet, grip 0.3", BLUE, dashed=True))
    # How far away the bend is: a bracket above the road, from the car's nose to where the bend begins,
    # with its tag in a dashed pill above it.
    yb = ROAD_Y - ROAD_W / 2 - 12
    x0, x1 = CAR_X + 15, BENDS[0][0][0]
    out.append(f'<path d="M{x0},{f2(yb + 6)} V{f2(yb)} H{x1} V{f2(yb + 6)}" fill="none" stroke="{BLUE}" '
               f'stroke-width="1.5"{DASH}/>')
    out.append(pill(BEND_PILL_X, yb - 19, "left bend in 60 m", BLUE, dashed=True))
    # What the dashed tags are, in a quiet note at the top (mirrors the student's note).
    out.append(text(14, 26, "Optional extras:", 15, MUTED, 600))
    out.append(text(14, 46, "facts a real car can't sense", 15, MUTED))
    return out


def student_scene() -> list[str]:
    out = road("s")
    hw = ROAD_W / 2 + 1.5
    edges = [offset(CENTRE, hw), offset(CENTRE, -hw)]
    ox, oy = CAR_X + 6, ROAD_Y
    beams, dots = [], []
    for k in range(-9, 10):
        ang = math.radians(10 * k)
        hx, hy = ray_hit(ox, oy, ang, edges)
        beams.append(f"M{f2(ox)},{f2(oy)} L{f2(hx)},{f2(hy)}")
        dots.append(f'<circle cx="{f2(hx)}" cy="{f2(hy)}" r="2.4"/>')
    out.append(f'<path d="{" ".join(beams)}" fill="none" stroke="{ORANGE}" stroke-opacity="0.55" stroke-width="1.2"/>')
    out.append(f'<g fill="{ORANGE}">' + "".join(dots) + "</g>")
    out.append(car("student"))
    # Its own speed: a tag below the road, pointing up at the car.
    out.append(f'<line x1="{CAR_X}" y1="{ROAD_Y + 9}" x2="{CAR_X}" y2="{ROAD_Y + ROAD_W / 2 + 14}" '
               f'stroke="{ORANGE}" stroke-width="1.5"/>')
    out.append(pill(CAR_X + 38, TAG_Y, "speed 60 km/h", ORANGE))
    # Name the beams, above the road.
    yb = ROAD_Y - ROAD_W / 2 - 12
    out.append(text((CAR_X + 15 + BENDS[0][0][0]) / 2, yb - 9, "lidar distances", 15, ORANGE, 600, "middle"))
    # What it does not get, in a quiet note at the top.
    out.append(text(14, 26, "No grip numbers,", 15, MUTED))
    out.append(text(14, 46, "no map of bends ahead", 15, MUTED))
    return out


def panel(x0: int, cid: str, body: list[str]) -> list[str]:
    return [
        f'<clipPath id="clip-{cid}"><rect x="0" y="0" width="{PW}" height="{PH}" rx="12"/></clipPath>',
        f'<g transform="translate({x0},{YP})">',
        f'<rect x="0" y="0" width="{PW}" height="{PH}" rx="12" fill="{PANEL}"/>',
        f'<g clip-path="url(#clip-{cid})">', *body, "</g>",
        f'<rect x="0.75" y="0.75" width="{PW - 1.5}" height="{PH - 1.5}" rx="12" fill="none" stroke="#d1d5db" '
        f'stroke-width="1.5"/>',
        "</g>",
    ]


def answer_card() -> list[str]:
    cw, ch = 150, 156
    cx = W / 2
    cy = YP + PH / 2 - 6
    x0, y0 = cx - cw / 2, cy - ch / 2
    ay = cy
    out = [
        # the arrow from teacher to student, under the card
        f'<line x1="{XL + PW + 6}" y1="{f2(ay)}" x2="{XR - 14}" y2="{f2(ay)}" stroke="{BLUE}" stroke-width="3"/>',
        f'<polygon points="{XR - 4},{f2(ay)} {XR - 16},{f2(ay - 7)} {XR - 16},{f2(ay + 7)}" fill="{BLUE}"/>',
        f'<rect x="{f2(x0)}" y="{f2(y0)}" width="{cw}" height="{ch}" rx="10" fill="{BLUE_CARD}" stroke="{BLUE}" '
        f'stroke-width="1.5"/>',
        text(cx, y0 + 26, "Teacher's answer", 15, BLUE, 600, "middle"),
        f'<g transform="translate({f2(cx)},{f2(y0 + 70)}) rotate(-25)">'
        f'<circle r="22" fill="none" stroke="{BLUE}" stroke-width="5"/>'
        f'<line x1="-22" y1="0" x2="22" y2="0" stroke="{BLUE}" stroke-width="4"/>'
        f'<line x1="0" y1="0" x2="0" y2="22" stroke="{BLUE}" stroke-width="4"/></g>',
        text(cx, y0 + 120, "Brake,", 15, BLUE, 700, "middle"),
        text(cx, y0 + 140, "steer left a little", 15, BLUE, 700, "middle"),
        text(cx, y0 + ch + 24, "at every moment", 15, BLUE, 600, "middle"),
    ]
    return out


def heads() -> list[str]:
    return [
        text(XL, Y_HEAD, "Teacher", 18, BLUE, 700),
        text(XL, Y_SUB, "Drives well already.", 15, TEXT),
        text(XL, Y_SUB + LINE, "Learned by practice in the simulator.", 15, TEXT),
        text(XR, Y_HEAD, "Student", 18, ORANGE, 700),
        text(XR, Y_SUB, "Real sensors.", 15, TEXT),
        text(XR, Y_SUB + LINE, "Copies the teacher.", 15, TEXT),
    ]


def feet() -> list[str]:
    # A small screen for the simulator; the student's car for the real car.
    sx, sy = XL, Y_FOOT - 15
    screen = (f'<rect x="{sx}" y="{sy}" width="24" height="16" rx="2.5" fill="none" stroke="{MUTED}" stroke-width="1.8"/>'
              f'<line x1="{sx + 12}" y1="{sy + 16}" x2="{sx + 12}" y2="{sy + 21}" stroke="{MUTED}" stroke-width="1.8"/>'
              f'<line x1="{sx + 6}" y1="{sy + 21}" x2="{sx + 18}" y2="{sy + 21}" stroke="{MUTED}" stroke-width="1.8"/>')
    return [
        screen,
        text(XL + 34, Y_FOOT, "Stays in the simulator", 15, TEXT),
        f'<use href="#car-student" transform="translate({XR + 15},{Y_FOOT - 5})"/>',
        text(XR + 40, Y_FOOT, "Can go to a real car", 15, TEXT),
    ]


def svg() -> str:
    aria = ("The same moment shown twice: a car about to reach a left bend with a wet patch. "
            "Left, the teacher, a car that already drives well because it learned by practice in the simulator. "
            "Dashed tags on its road are optional extras, facts a real car can't sense: dry, grip 1.0, under the "
            "car; wet, grip 0.3, on the wet patch; and a left bend in 60 m. The teacher stays in the simulator. "
            "Right, the student, with real sensors: lidar distances to the road edges and its own speed, 60 km/h. "
            "It gets no grip numbers and no map of bends ahead. A blue arrow carries the teacher's answer, brake "
            "and steer left a little, to the student at every moment, and the student copies it. The student can "
            "go to a real car.")
    defs = (
        "<defs>"
        f'<g id="car-teacher"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{BLUE}"/>'
        '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>'
        f'<g id="car-student"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{ORANGE}"/>'
        '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>'
        "</defs>"
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{FONT}" role="img" aria-label="{escape(aria, {chr(34): "&quot;"})}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        defs,
        *heads(),
        *panel(XL, "teacher", teacher_scene()),
        *panel(XR, "student", student_scene()),
        *answer_card(),
        *feet(),
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    OUT.write_text(svg(), encoding="utf-8")
    print(f"wrote {OUT} ({W} x {H})")
