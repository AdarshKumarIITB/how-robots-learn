"""Figure 3-IL-01: one good drive becomes a stack of flashcards.

A schematic, not game data. The teacher drives a road with a bend once. Three moments
of that drive (straight, bend ahead, in the bend) each become a flashcard: the front is
what the car saw (a first-person view of the road ahead), the back is what the teacher
did (the steering wheel and one pedal or steering word). A last column shows the
student meeting a new moment and giving its own answer.

Run from the apex folder (standard library only):
  python3 whitepaper/scripts/make_fig_3_il_01_flashcards.py
"""

from __future__ import annotations

import math
from pathlib import Path
import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-3-il-01-flashcards.svg"

# Page style (shared imitation-learning figure system).
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
INK, MUTED = "#1f2937", "#6b7280"
BLUE, BLUE_BAND, BLUE_CARD = "#1d4ed8", "#dbeafe", "#eff6ff"
ORANGE, ORANGE_CARD = "#c2410c", "#fff7ed"
ROAD, ROAD_EDGE = "#e5e7eb", "#9ca3af"
CARD_EDGE, PANEL = "#d1d5db", "#f9fafb"

W, H = 760, 416

# Layout.
LABEL_X = 20                      # left column with the row labels
COL_X0, COL_X1 = 112, 560         # three teacher columns
COL_W = (COL_X1 - COL_X0) / 3
COL_CX = [COL_X0 + COL_W * (i + 0.5) for i in range(3)]
STU_X0, STU_X1 = 598, 748         # student panel
STU_CX = (STU_X0 + STU_X1) / 2
CARD_W, CARD_H = 136, 90
ROAD_Y = 130                      # straight part of the road
ROAD_W = 52
MOMENT_Y = 186                    # "1 Straight" labels
FRONT_Y = 202                     # top of the front cards
BACK_Y = FRONT_Y + CARD_H + 14    # top of the back cards

# Road centre: a straight, then a left bend (up the page, as the car drives right).
P0, P1, P2, P3 = (COL_X0, ROAD_Y), (400, ROAD_Y), (482, ROAD_Y), (548, 34)
BEND = (P1, P2, (P2[0] + 52, P2[1] - 8), P3)
# After the bend the road runs on, straight, off the top of the picture.
_K = (P3[1] + 4) / (BEND[2][1] - P3[1])
P4 = (P3[0] + (P3[0] - BEND[2][0]) * _K, -4)
ROAD_D = (f"M{P0[0]:.0f},{P0[1]} L{P1[0]},{P1[1]} "
          f"C{P2[0]},{P2[1]} {BEND[2][0]},{BEND[2][1]} {P3[0]},{P3[1]} L{P4[0]:.1f},{P4[1]}")
# The student's short piece of road: a gentle left bend inside its panel.
STU_ROAD = ((STU_X0, 140), (STU_X0 + 50, 140), (STU_X1 - 60, 136), (STU_X1, 114))
STU_ROAD_D = "M{},{} C{},{} {},{} {},{}".format(*[v for pt in STU_ROAD for v in pt])


def bezier(pts, t):
    """Point and unit tangent of a cubic Bezier at t."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
    u = 1 - t
    x = u**3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t**3 * x3
    y = u**3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t**3 * y3
    dx = 3 * u * u * (x1 - x0) + 6 * u * t * (x2 - x1) + 3 * t * t * (x3 - x2)
    dy = 3 * u * u * (y1 - y0) + 6 * u * t * (y2 - y1) + 3 * t * t * (y3 - y2)
    n = math.hypot(dx, dy)
    return x, y, dx / n, dy / n


def point_at_x(x_target):
    """Where the bend crosses a given x (bisection on t), with the car's heading."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if bezier(BEND, mid)[0] < x_target:
            lo = mid
        else:
            hi = mid
    x, y, tx, ty = bezier(BEND, lo)
    return x, y, math.degrees(math.atan2(ty, tx))


def text(x, y, s, size=15, fill=INK, weight=None, anchor="start"):
    w = f' font-weight="{weight}"' if weight else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}"{w}{a}>{s}</text>'


# First-person views of the road ahead, in card coordinates (0..CARD_W, 0..CARD_H).
# Each view is a simple flat road seen from the driver's seat in true perspective:
# the car sits at the origin looking straight ahead, the road is a list of straights
# and left arcs (lengths in the same units as the road width).
HORIZON = 30                      # horizon line in the card
FOCAL, EYE = 60.0, 30.0           # lens and eye height
HALF_ROAD = 26.0                  # half the road width, as on the map
NEAR = FOCAL * EYE / (CARD_H + 8 - HORIZON)   # nearest depth drawn (just below the card)
VIEWS = {
    "straight": [("straight", 6000)],
    "bend_ahead": [("straight", 64), ("arc", 60, 90), ("straight", 6000)],
    "in_bend": [("arc", 140, 70), ("straight", 6000)],
    "gentle_left": [("arc", 600, 40), ("straight", 6000)],
}


def road_centre(pieces):
    """Centre line samples (x right, z ahead, heading; heading > 0 is turned left)."""
    x = z = psi = 0.0
    pts = [(x, z, psi)]
    for kind, *args in pieces:
        if kind == "straight":
            length, n = args[0], 240
            dx, dz = -math.sin(psi), math.cos(psi)
            for i in range(1, n + 1):
                s = length * (i / n) ** 3             # dense near the car, sparse far away
                pts.append((x + dx * s, z + dz * s, psi))
            x, z = pts[-1][0], pts[-1][1]
        else:                                         # left arc: radius, angle in degrees
            radius, angle = args
            cx, cz = x - radius * math.cos(psi), z - radius * math.sin(psi)
            n = max(8, int(radius * math.radians(angle)))
            for i in range(1, n + 1):
                p = psi + math.radians(angle) * i / n
                pts.append((cx + radius * math.cos(p), cz + radius * math.sin(p), p))
            x, z, psi = pts[-1]
    return pts


def project(x, z):
    return CARD_W / 2 + FOCAL * x / z, HORIZON + FOCAL * EYE / z


def view_paths(pieces):
    """Road outline and dashed centre line for one first-person view."""
    centre = road_centre(pieces)
    left = [(x - HALF_ROAD * math.cos(p), z - HALF_ROAD * math.sin(p)) for x, z, p in centre]
    right = [(x + HALF_ROAD * math.cos(p), z + HALF_ROAD * math.sin(p)) for x, z, p in centre]

    def screen(points):
        return [project(x, z) for x, z in points if z >= NEAR]

    outline = screen(left) + screen(right)[::-1]
    road = "M" + " L".join(f"{u:.1f},{v:.1f}" for u, v in outline) + " Z"
    mid = screen([(x, z) for x, z, _ in centre])
    line = "M" + " L".join(f"{u:.1f},{v:.1f}" for u, v in mid)
    return road, line


def front_card(x, y, view, car_colour, clip_id):
    road, centre = view_paths(VIEWS[view])
    return "\n".join([
        f'<g transform="translate({x:.1f},{y:.1f})">',
        f'  <rect width="{CARD_W}" height="{CARD_H}" rx="10" fill="#ffffff"/>',
        f'  <g clip-path="url(#{clip_id})">',
        f'    <line x1="0" y1="{HORIZON}" x2="{CARD_W}" y2="{HORIZON}" stroke="{CARD_EDGE}" stroke-width="1.5"/>',
        f'    <path d="{road}" fill="{ROAD}" stroke="{ROAD_EDGE}" stroke-width="1.5" stroke-linejoin="round"/>',
        f'    <path d="{centre}" fill="none" stroke="{ROAD_EDGE}" stroke-width="1.5" stroke-dasharray="5 4"/>',
        # The car's own bonnet at the bottom: we look from the driver's seat.
        f'    <ellipse cx="{CARD_W / 2}" cy="{CARD_H + 3}" rx="34" ry="12" fill="{car_colour}"/>',
        '  </g>',
        f'  <rect width="{CARD_W}" height="{CARD_H}" rx="10" fill="none" stroke="{CARD_EDGE}" stroke-width="1.5"/>',
        '</g>',
    ])


def wheel(cx, cy, angle, colour, r=18):
    return "\n".join([
        f'<g transform="translate({cx:.1f},{cy:.1f}) rotate({angle})">',
        f'  <circle r="{r}" fill="none" stroke="{colour}" stroke-width="4.5"/>',
        f'  <line x1="{-r}" y1="0" x2="{r}" y2="0" stroke="{colour}" stroke-width="4"/>',
        f'  <line x1="0" y1="0" x2="0" y2="{r}" stroke="{colour}" stroke-width="4"/>',
        '</g>',
    ])


def back_card(x, y, angle, label, colour, fill):
    return "\n".join([
        f'<g transform="translate({x:.1f},{y:.1f})">',
        f'  <rect width="{CARD_W}" height="{CARD_H}" rx="10" fill="{fill}" stroke="{colour}" stroke-width="1.5"/>',
        wheel(CARD_W / 2, 36, angle, colour),
        "  " + text(CARD_W / 2, 79, label, size=16, fill=colour, weight=700, anchor="middle"),
        '</g>',
    ])


def badge(cx, cy, n, colour):
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="{colour}"/>'
            + text(cx, cy + 5.2, str(n), size=15, fill="#ffffff", weight=700, anchor="middle"))


def build() -> str:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{FONT}" role="img" aria-label="One good drive becomes a stack of flashcards. '
        'The teacher drives a road with a bend once, well. Three moments become three flashcards. '
        'Moment 1, on the straight: the front shows a straight road, the back shows the wheel straight and full speed. '
        'Moment 2, bend ahead: the front shows the bend coming, the back shows the wheel straight and brake. '
        'Moment 3, in the bend: the front shows the road curving left, the back shows the wheel turned and steer left. '
        'Then the student meets a new moment, a gentle left bend, and answers a little left.">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<defs>',
        f'  <clipPath id="card"><rect width="{CARD_W}" height="{CARD_H}" rx="10"/></clipPath>',
        '  <g id="car-teacher"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="#1d4ed8"/>'
        '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>',
        '  <g id="car-student"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="#c2410c"/>'
        '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>',
        f'  <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>',
        '</defs>',
    ]

    # Student panel behind its column.
    out.append(f'<rect x="{STU_X0}" y="14" width="{STU_X1 - STU_X0}" height="{H - 28}" rx="12" fill="{PANEL}"/>')

    # Road, where the teacher's examples are, and the teacher's line.
    out += [
        f'<path d="{ROAD_D}" fill="none" stroke="{ROAD_EDGE}" stroke-width="{ROAD_W + 3}"/>',
        f'<path d="{ROAD_D}" fill="none" stroke="{ROAD}" stroke-width="{ROAD_W}"/>',
        f'<path d="{ROAD_D}" fill="none" stroke="{BLUE_BAND}" stroke-width="20"/>',
        f'<path d="{ROAD_D}" fill="none" stroke="{BLUE}" stroke-width="2.5" stroke-linejoin="round"/>',
    ]

    # The teacher's car at three moments.
    x3, y3, a3 = point_at_x(COL_CX[2])
    cars = [(COL_CX[0], ROAD_Y, 0), (COL_CX[1], ROAD_Y, 0), (x3, y3, a3)]
    for x, y, a in cars:
        out.append(f'<use href="#car-teacher" transform="translate({x:.1f},{y:.1f}) rotate({a:.1f})"/>')

    # Row labels on the left.
    out += [
        text(LABEL_X, ROAD_Y - 8, "Teacher", size=18, fill=BLUE, weight=700),
        text(LABEL_X, ROAD_Y + 13, "one good", size=15, fill=MUTED),
        text(LABEL_X, ROAD_Y + 32, "drive", size=15, fill=MUTED),
        text(LABEL_X, FRONT_Y + 30, "Front", size=18, weight=700),
        text(LABEL_X, FRONT_Y + 51, "what the", size=15, fill=MUTED),
        text(LABEL_X, FRONT_Y + 70, "car saw", size=15, fill=MUTED),
        text(LABEL_X, BACK_Y + 30, "Back", size=18, weight=700),
        text(LABEL_X, BACK_Y + 51, "what the", size=15, fill=MUTED),
        text(LABEL_X, BACK_Y + 70, "teacher did", size=15, fill=MUTED),
    ]

    # Three moments, each a flashcard straight below it.
    moments = [
        ("Straight", "straight", 0, "Full speed"),
        ("Bend ahead", "bend_ahead", 0, "Brake"),
        ("In the bend", "in_bend", -40, "Steer left"),
    ]
    for i, (name, view, angle, answer) in enumerate(moments):
        cx = COL_CX[i]
        tw = len(name) * 7.6                      # rough width of a 15 px label
        bx = cx - (tw + 26) / 2 + 11
        out.append(badge(bx, MOMENT_Y - 5, i + 1, BLUE))
        out.append(text(bx + 17, MOMENT_Y, name, size=15, fill=INK))
        out.append(front_card(cx - CARD_W / 2, FRONT_Y, view, BLUE, "card"))
        out.append(back_card(cx - CARD_W / 2, BACK_Y, angle, answer, BLUE, BLUE_CARD))

    # Student: learns from the cards, then meets a moment it never saw (a gentle left
    # bend on a short piece of road) and gives its own answer.
    sx, sy, tx, ty = bezier(STU_ROAD, 0.42)
    sa = math.degrees(math.atan2(ty, tx))
    mid_y = BACK_Y - 7
    out.append(f'<line x1="{COL_X1 + 4}" y1="{mid_y}" x2="{STU_X0 - 6}" y2="{mid_y}" '
               f'stroke="{MUTED}" stroke-width="2" marker-end="url(#arrow)"/>')
    out += [
        text(STU_CX, 40, "Student", size=18, fill=ORANGE, weight=700, anchor="middle"),
        text(STU_CX, 61, "learns the cards,", size=15, fill=MUTED, anchor="middle"),
        text(STU_CX, 80, "then answers", size=15, fill=MUTED, anchor="middle"),
        f'<path d="{STU_ROAD_D}" fill="none" stroke="{ROAD_EDGE}" stroke-width="{ROAD_W + 3}"/>',
        f'<path d="{STU_ROAD_D}" fill="none" stroke="{ROAD}" stroke-width="{ROAD_W}"/>',
        f'<use href="#car-student" transform="translate({sx:.1f},{sy:.1f}) rotate({sa:.1f})"/>',
        text(STU_CX, MOMENT_Y, "A new moment", size=15, fill=INK, anchor="middle"),
        front_card(STU_CX - CARD_W / 2, FRONT_Y, "gentle_left", ORANGE, "card"),
        back_card(STU_CX - CARD_W / 2, BACK_Y, -14, "A little left", ORANGE, ORANGE_CARD),
    ]

    out.append('</svg>')
    return "\n".join(out) + "\n"


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
