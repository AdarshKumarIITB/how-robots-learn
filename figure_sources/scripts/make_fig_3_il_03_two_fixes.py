"""Figure 3, imitation learning 03: two fixes for snowballing errors.

A schematic, not data. Two panels show the same road with a bend.
  Fix 1, show recoveries: the teacher drives with hands that shake a little on purpose, so
  the line wobbles and the pale blue band (where the teacher's examples are) gets wider.
  Each card keeps the clean answer ("steer back to the middle").
  Fix 2, correct the student (DAgger): the student drives and drifts wide in the bend. The
  teacher says what it should have done ("steer left now"). Those moments join the pile,
  so the pale blue band grows along the student's drift; then retrain and repeat.

Run (from any folder; standard library only):
  python3 whitepaper/scripts/make_fig_3_il_03_two_fixes.py
"""

from __future__ import annotations

import math
from pathlib import Path
import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-3-il-03-two-fixes.svg"

# Shared style for the imitation-learning figures.
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
INK, MUTED = "#1f2937", "#6b7280"
BLUE, BAND, CARD_BLUE = "#1d4ed8", "#dbeafe", "#eff6ff"
ORANGE = "#c2410c"
ROAD, ROAD_EDGE = "#e5e7eb", "#9ca3af"
CARD_EDGE, PANEL = "#d1d5db", "#f9fafb"

WIDTH, HEIGHT = 760, 424
PANEL_W, PANEL_H, PANEL_TOP = 370, 416, 4
PANEL_X = (4, 386)
ROAD_W = 56

# Road centre line in panel coordinates: a straight, a bend to the left, a straight.
ROAD_SEGMENTS = [
    ((-12, 262), (70, 262)),
    ((70, 262), (150, 262), (172, 226), (192, 192)),
    ((192, 192), (212, 158), (236, 130), (300, 130)),
    ((300, 130), (384, 130)),
]


def fmt(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- geometry

def _cubic(p0, p1, p2, p3, t):
    u = 1 - t
    return tuple(u ** 3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t ** 3 * d
                 for a, b, c, d in zip(p0, p1, p2, p3))


class Centre:
    """The road's centre line, sampled finely, so we can walk along it by distance."""

    def __init__(self, segments):
        pts = []
        for seg in segments:
            n = 400 if len(seg) == 4 else 100
            for i in range(n + 1):
                t = i / n
                p = _cubic(*seg, t) if len(seg) == 4 else (
                    seg[0][0] + (seg[1][0] - seg[0][0]) * t, seg[0][1] + (seg[1][1] - seg[0][1]) * t)
                if not pts or math.dist(p, pts[-1]) > 1e-6:
                    pts.append(p)
        self.pts = pts
        self.s = [0.0]
        for a, b in zip(pts, pts[1:]):
            self.s.append(self.s[-1] + math.dist(a, b))
        self.length = self.s[-1]

    def at(self, s: float):
        """Point and unit direction of travel at distance s along the centre line."""
        s = min(max(s, 0.0), self.length)
        lo, hi = 0, len(self.s) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.s[mid] <= s:
                lo = mid
            else:
                hi = mid
        (x0, y0), (x1, y1) = self.pts[lo], self.pts[hi]
        seg = self.s[hi] - self.s[lo]
        f = (s - self.s[lo]) / seg if seg else 0.0
        dx, dy = (x1 - x0) / seg, (y1 - y0) / seg
        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, dx, dy

    def offset(self, s: float, e: float):
        """A point e px to the driver's left of the centre line (negative e = to the right)."""
        x, y, dx, dy = self.at(s)
        return x + e * dy, y - e * dx

    def line(self, s0: float, s1: float, e_of_s, step: float = 2.0):
        n = max(2, int((s1 - s0) / step))
        return [self.offset(s0 + (s1 - s0) * i / n, e_of_s(s0 + (s1 - s0) * i / n)) for i in range(n + 1)]


def road_d() -> str:
    first = ROAD_SEGMENTS[0][0]
    parts = [f"M{fmt(first[0])},{fmt(first[1])}"]
    for seg in ROAD_SEGMENTS:
        if len(seg) == 2:
            parts.append(f"L{fmt(seg[1][0])},{fmt(seg[1][1])}")
        else:
            parts.append("C" + " ".join(f"{fmt(x)},{fmt(y)}" for x, y in seg[1:]))
    return " ".join(parts)


def poly_d(points) -> str:
    return "M" + " L".join(f"{fmt(x)},{fmt(y)}" for x, y in points)


def heading_deg(points, i: int) -> float:
    (x0, y0), (x1, y1) = points[max(i - 3, 0)], points[min(i + 3, len(points) - 1)]
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


# --------------------------------------------------------------------------- drawing bits

def text(x, y, s, size=15, fill=INK, weight=400, anchor="start") -> str:
    w = f' font-weight="{weight}"' if weight != 400 else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}" fill="{fill}"{w}{a}>{s}</text>'


def stroke_path(d, colour, width, cap="round") -> str:
    return (f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{fmt(width)}" '
            f'stroke-linejoin="round" stroke-linecap="{cap}"/>')


def arrow(x1, y1, x2, y2, colour=BLUE, width=2.5, head=8.0) -> str:
    ang = math.atan2(y2 - y1, x2 - x1)
    bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
    lx, ly = bx + head * 0.55 * math.sin(ang), by - head * 0.55 * math.cos(ang)
    rx, ry = bx - head * 0.55 * math.sin(ang), by + head * 0.55 * math.cos(ang)
    return (stroke_path(f"M{fmt(x1)},{fmt(y1)} L{fmt(bx)},{fmt(by)}", colour, width)
            + f'<path d="M{fmt(x2)},{fmt(y2)} L{fmt(lx)},{fmt(ly)} L{fmt(rx)},{fmt(ry)} Z" '
            f'fill="{colour}" stroke="{colour}" stroke-width="1" stroke-linejoin="round"/>')


def leader(x1, y1, x2, y2, colour=BLUE) -> str:
    """A thin pointer line from a label to the thing it names, with a dot at the thing."""
    return (stroke_path(f"M{fmt(x1)},{fmt(y1)} L{fmt(x2)},{fmt(y2)}", colour, 1.5)
            + f'<circle cx="{fmt(x2)}" cy="{fmt(y2)}" r="3" fill="{colour}"/>')


def wheel(cx, cy, r, colour=BLUE) -> str:
    return (f'<g transform="translate({fmt(cx)},{fmt(cy)})">'
            f'<circle r="{fmt(r)}" fill="none" stroke="{colour}" stroke-width="3.5"/>'
            f'<line x1="{fmt(-r)}" y1="0" x2="{fmt(r)}" y2="0" stroke="{colour}" stroke-width="3"/>'
            f'<line x1="0" y1="0" x2="0" y2="{fmt(r)}" stroke="{colour}" stroke-width="3"/></g>')


def bubble(x, y, w, h, tail_x, tip, lines, r=10) -> str:
    """Teacher's speech bubble: white, blue border, blue text, small tail from the top edge."""
    tx, ty = tip
    b = y + h
    d = (f"M{fmt(x + r)},{fmt(y)} H{fmt(tail_x - 7)} L{fmt(tx)},{fmt(ty)} L{fmt(tail_x + 7)},{fmt(y)} "
         f"H{fmt(x + w - r)} A{r},{r} 0 0 1 {fmt(x + w)},{fmt(y + r)} "
         f"V{fmt(b - r)} A{r},{r} 0 0 1 {fmt(x + w - r)},{fmt(b)} H{fmt(x + r)} "
         f"A{r},{r} 0 0 1 {fmt(x)},{fmt(b - r)} V{fmt(y + r)} A{r},{r} 0 0 1 {fmt(x + r)},{fmt(y)} Z")
    out = [f'<path d="{d}" fill="#ffffff" stroke="{BLUE}" stroke-width="1.5" stroke-linejoin="round"/>']
    for i, ln in enumerate(lines):
        out.append(text(x + w / 2, y + 23 + i * 20, ln, 16, BLUE, 600, "middle"))
    return "".join(out)


def car(kind: str, x, y, deg) -> str:
    return f'<use href="#car-{kind}" transform="translate({fmt(x)},{fmt(y)}) rotate({fmt(deg)})"/>'


def road() -> list[str]:
    d = road_d()
    return [f'<path d="{d}" fill="none" stroke="{ROAD_EDGE}" stroke-width="{ROAD_W + 3}"/>',
            f'<path d="{d}" fill="none" stroke="{ROAD}" stroke-width="{ROAD_W}"/>']


def panel_frame(heading: str, sub: list[str], tag: str | None = None) -> tuple[list[str], list[str]]:
    """Background, heading and sub lines of one panel. Returns (under, over) lists."""
    under = [f'<rect x="0" y="0" width="{PANEL_W}" height="{PANEL_H}" rx="12" fill="{PANEL}"/>']
    over = [f'<rect x="0.75" y="0.75" width="{PANEL_W - 1.5}" height="{PANEL_H - 1.5}" rx="12" '
            f'fill="none" stroke="{CARD_EDGE}" stroke-width="1.5"/>',
            text(18, 32, heading, 18, INK, 700)]
    if tag:
        tw = 70
        over.append(f'<rect x="{PANEL_W - 18 - tw}" y="14" width="{tw}" height="25" rx="12.5" '
                    f'fill="#ffffff" stroke="{CARD_EDGE}" stroke-width="1.5"/>')
        over.append(text(PANEL_W - 18 - tw / 2, 32, tag, 15, MUTED, 600, "middle"))
    for k, ln in enumerate(sub):
        over.append(text(18, 58 + 20 * k, ln, 15, MUTED))
    return under, over


# --------------------------------------------------------------------------- panels

def panel_recoveries(c: Centre) -> list[str]:
    under, over = panel_frame("Fix 1: show recoveries",
                              ["The teacher drives. Its hands shake a", "little on purpose, so the car drifts."])
    amp, wave, s_right = 10.0, 112.0, 60.0  # s_right: the first wobble to the right of the line

    def wobble(s: float) -> float:
        return -amp * math.sin(2 * math.pi * (s - s_right) / wave + math.pi / 2)

    teacher = c.line(0, c.length, wobble)
    body = road()
    body.append(stroke_path(road_d(), BAND, 42, "butt"))
    body.append(stroke_path(poly_d(teacher), BLUE, 2.5))

    # The car, on the wobbly line after the bend.
    s_car = 330.0
    i_car = round(s_car / c.length * (len(teacher) - 1))
    body.append(car("teacher", *teacher[i_car], heading_deg(teacher, i_car)))

    # "Steer back" at one wobble to the right (tag below the road) and one to the left (above).
    tags = []
    for s_peak, (lx, ly) in ((s_right, (54, 320)), (s_right + wave / 2, (96, 212))):
        px, py = c.offset(s_peak, wobble(s_peak))
        tags.append(leader(px, ly - 16 if ly > py else ly + 6, px, py))
        tags.append(text(lx, ly, "Steer back", 16, BLUE, 600, "middle"))

    # The wider band, named.
    bx, by = c.offset(205.0, -20.0)
    tags.append(leader(244, 246, bx + 1, by + 1))
    tags.append(text(250, 252, "Wider band", 16, BLUE, 600))
    tags.append(text(250, 272, "of examples", 16, BLUE, 600))

    # Each card keeps the clean answer.
    card_y = 342
    bottom = [text(18, card_y + 26, "Each card keeps", 15, INK),
              text(18, card_y + 46, "the clean answer:", 15, INK),
              f'<rect x="166" y="{card_y}" width="186" height="60" rx="10" fill="{CARD_BLUE}" '
              f'stroke="{BLUE}" stroke-width="1.5"/>',
              wheel(196, card_y + 30, 15),
              text(222, card_y + 26, "Steer back", 16, BLUE, 600),
              text(222, card_y + 46, "to the middle", 16, BLUE, 600)]
    return under + ['<g clip-path="url(#clip-0)">'] + body + ['</g>'] + tags + bottom + over


def panel_dagger(c: Centre) -> list[str]:
    under, over = panel_frame("Fix 2: correct the student",
                              ["The student drives. The teacher says", "what it should have done."], "DAgger")
    s0, s1, drift = 100.0, 250.0, 18.0
    s_car = 322.0

    def drift_e(s: float) -> float:
        if s <= s0:
            return 0.0
        t = min(1.0, (s - s0) / (s1 - s0))
        return -drift * t * t * (3 - 2 * t)

    student = c.line(0, s_car, drift_e)
    body = road()
    body.append(stroke_path(road_d(), BAND, 20, "butt"))
    # The teacher's answers at the student's moments become new examples: the band grows along the drift.
    body.append(stroke_path(poly_d(c.line(s0 - 10, s_car + 14, drift_e)), BAND, 20))
    body.append(stroke_path(poly_d(student), ORANGE, 2.5))

    # What the student should have done, at a few moments: blue arrows back toward the middle.
    for s in (175.0, 235.0):
        x1, y1 = c.offset(s, drift_e(s))
        x2, y2 = c.offset(s + 30, drift_e(s) * 0.1)
        body.append(arrow(x1, y1, x2, y2))
    cx, cy = student[-1]
    body.append(car("student", cx, cy, heading_deg(student, len(student) - 1)))

    tags = [bubble(232, 186, 124, 34, 280, (cx + 3, cy + 11), ["Steer left now"])]
    # Name the new examples.
    nx, ny = c.offset(205.0, drift_e(205.0) - 9)
    tags.append(leader(244, 254, nx + 1, ny + 1))
    tags.append(text(250, 262, "New examples", 16, BLUE, 600))
    tags.append(text(250, 282, "where it went", 16, BLUE, 600))

    # The loop: add to the pile, retrain, drive again, repeat.
    y = 362
    # A small pile of answer cards, then the steps.
    pile = [f'<rect x="{18 + 3 * k}" y="{y - 18 + 3 * k}" width="24" height="17" rx="3" fill="{CARD_BLUE}" '
            f'stroke="{BLUE}" stroke-width="1.3"/>' for k in range(3)]
    bottom = pile + [
              text(54, y, "Add to the pile", 15, INK, 600),
              arrow(166, y - 5, 182, y - 5, MUTED, 1.8, 7),
              text(188, y, "Retrain", 15, INK, 600),
              arrow(246, y - 5, 262, y - 5, MUTED, 1.8, 7),
              text(268, y, "Drive again", 15, INK, 600),
              stroke_path(f"M310,{y + 9} C310,{y + 34} 292,{y + 36} 266,{y + 36} H60 "
                          f"C36,{y + 36} 30,{y + 30} 30,{y + 18}", MUTED, 1.8),
              f'<path d="M30,{y + 11} L25,{y + 19} L35,{y + 19} Z" fill="{MUTED}"/>',
              text(166, y + 31, "repeat", 15, MUTED, 400, "middle")]
    return under + ['<g clip-path="url(#clip-1)">'] + body + ['</g>'] + tags + bottom + over


# --------------------------------------------------------------------------- page

def build() -> str:
    c = Centre(ROAD_SEGMENTS)
    defs = ['<defs>',
            f'<g id="car-teacher"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{BLUE}"/>'
            '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>',
            f'<g id="car-student"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{ORANGE}"/>'
            '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>']
    for i in range(2):
        defs.append(f'<clipPath id="clip-{i}"><rect x="0" y="0" width="{PANEL_W}" height="{PANEL_H}" rx="12"/></clipPath>')
    defs.append('</defs>')

    body = [f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>', *defs]
    for x, panel in zip(PANEL_X, (panel_recoveries(c), panel_dagger(c))):
        body.append(f'<g transform="translate({x},{PANEL_TOP})">')
        body += panel
        body.append('</g>')

    aria = ("Two fixes that give the student examples of getting back on the road, shown on the same "
            "road with a bend. Fix 1, show recoveries: the teacher drives with hands that shake a "
            "little on purpose, so the blue line wobbles and the pale blue band of examples is wider; "
            "each card keeps the clean answer, steer back to the middle. Fix 2, correct the student, "
            "called DAgger: the orange student drives and drifts wide in the bend; the teacher says "
            "steer left now; those moments become new examples where the student went; add them to "
            "the pile, retrain, drive again, and repeat.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="{FONT}" role="img" aria-label="{aria}">\n'
            + "\n".join(body) + "\n</svg>\n")


def main() -> None:
    svg = build()
    OUT.write_text(svg, encoding="utf-8")
    print(f"wrote {OUT} ({len(svg) // 1024} KB, {WIDTH}x{HEIGHT})")


if __name__ == "__main__":
    main()
