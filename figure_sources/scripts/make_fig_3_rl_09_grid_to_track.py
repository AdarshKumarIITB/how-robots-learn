"""Figure 3-RL-09: every part of the toy has a twin in my racing game.

Five rows. Each row shows one part of the toy (left, drawn with the shared section 3 style)
and its twin in the racing game (right, in the look of section 2), with an arrow between:
  the grid                -> the track
  a table                 -> a neural network (the one part that has to grow: tinted row)
  the cliff               -> leaving the road
  the short route         -> the fast line
  the mouse sits          -> the car parks
The mapping was approved by the author. No game results or game numbers are shown.

Row 5 carries one line for both sides, centred under the arrow: "a wrong reward makes staying
still the best choice" (the same words as the page text). Its arrow sits level with the two
titles so the line can pass under it. In the toy this is the second rule set, where sitting
until the time-out beats trying (make_fig_3_rl_toy.py, reward_design_example).

Row 4 states the answer, not a choice. Left: the short route alone, solid blue as in
fig-3-rl-02, "right above the cliff" (the trained route: 7 steps, 93 points). Right: its
twin, one fast line into a bend, "brake late, near the edge": it runs near the outer edge,
brakes at the short bar just before it turns, passes close to the inner corner and heads
back out near the outer edge. The long route, any braking-early line and any risky-or-safe
wording are left out on purpose.

Sources
  Toy icons, grid, runs, arrows: make_fig_3_rl_style.py (imported, not changed).
  Toy numbers (the three squares of the table): make_fig_3_rl_toy.py, values(LATE) and
    LATE's move chances on the short route's row, squares (2, 1), (2, 2), (2, 3).
  The short route (row 4): make_fig_3_rl_toy.py, route_walk("edge") for its squares and
    PLAIN_ROUTE_NAMES["edge"] for its name.
  Track outline: game/env/track.py ReferenceTrack (read only), drawn as in figure 2.2.
  Car shape: the plain top view used in figure 2.1 (make_fig_2_1_how_my_car_senses.py,
    car_svg: 4.2 m x 1.85 m, nose taper 0.9 m), here as an icon.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_09_grid_to_track.py
Writes whitepaper/graphics/fig-3-rl-09-grid-to-track.svg and two PNG checks in SCRATCH.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402
from game.env.track import ReferenceTrack  # noqa: E402

OUT = st.output_dir() / "fig-3-rl-09-grid-to-track.svg"
SCRATCH = st.output_dir()

# Section 2 road colours (make_fig_2_2_every_lap_is_new.py, make_fig_2_4_fixed_plan_fails.py).
ROAD, ROAD_EDGE = "#e5e7eb", "#9ca3af"

# ---- layout -------------------------------------------------------------------------------
W = st.WIDTH
HEAD_Y = 24                 # baseline of the two column heads
TOP = 44                    # top of the first row
PITCH = 88                  # row pitch
ICON_W, ICON_H = 156, 72    # icon box
TOY_X = 16                  # left icon box
GAME_X = W - 16 - ICON_W    # right icon box
MID = W / 2                 # the arrow between the twins
WORD_GAP = 22               # words start this far from the arrow's centre
H = TOP + 5 * PITCH - 16

TABLE_SQUARES = ((2, 1), (2, 2), (2, 3))   # the short route (row 2), where the trained mouse goes


def f(v: float) -> str:
    return st.fmt(v)


def poly(points, close: bool = False) -> str:
    return "M" + " L".join(f"{f(x)},{f(y)}" for x, y in points) + (" Z" if close else "")


# ---- toy icons (shared style only) ----------------------------------------------------------

def toy_grid(x0: float, y0: float) -> str:
    """The whole grid with mouse, cheese and cliff, scaled to the icon box."""
    h = ICON_H + 12                 # the first row has room for a slightly larger grid
    k = h / st.GRID_H
    w = st.GRID_W * k
    g = st.Grid(0, 0)
    inner = g.draw(cliff_label=None) + g.mouse(st.START)
    left = x0 + (ICON_W - w) / 2
    return f'<g transform="translate({f(left)},{f(y0 - 8)}) scale({k:.4f})">{inner}</g>'


def toy_table(x0: float, y0: float) -> str:
    """Three squares of the short route's row (row 2), each with its arrows and its number (LATE)."""
    values = toy.values(toy.LATE)
    w = st.CELL * len(TABLE_SQUARES)
    left = x0 + (ICON_W - w) / 2
    top = y0 + (ICON_H - st.CELL) / 2
    r0, c0 = TABLE_SQUARES[0]
    g = st.Grid(left - c0 * st.CELL, top - r0 * st.CELL)  # so the squares land in the box
    clip = f'<clipPath id="table-clip"><rect x="{f(left)}" y="{f(top)}" width="{f(w)}" height="{st.CELL}"/></clipPath>'
    out = [clip, f'<g clip-path="url(#table-clip)">{g.draw(cliff_label=None)}</g>',
           f'<rect x="{f(left)}" y="{f(top)}" width="{f(w)}" height="{st.CELL}" fill="none" '
           f'stroke="{st.EDGE}" stroke-width="1.5"/>']
    for cell in TABLE_SQUARES:
        cx, cy = g.centre(cell)
        out.append(st.policy_arrows(cx, cy - 6, toy.LATE[cell], reach=17))
        out.append(st.text(cx, cy + 22, st.num(values[cell]), st.SIZE_SMALL, st.TEXT, 600, "middle"))
    return "".join(out)


def toy_cliff(x0: float, y0: float) -> str:
    """A run that steps off the edge into the cliff."""
    band_h = 26
    by = y0 + ICON_H - band_h
    out = [st.cliff(x0 + 34, by, ICON_W - 34, band_h, None)]
    y_run = by - 18
    out.append(st.run_path([(x0 + 10, y_run), (x0 + 80, y_run), (x0 + 80, by + 13)], end="fall"))
    return "".join(out)


def toy_short_route(x0: float, y0: float) -> str:
    """The short route alone (solid blue, as in fig-3-rl-02), right above the cliff.

    Drawn from the toy's own run, route_walk("edge"): the bottom two rows of the grid in
    squares of ICON_W / COLS px, the cliff squares as the band, the run through the centres."""
    run = toy.route_walk("edge")
    assert run.outcome == "cheese" and not set(run.cells) & set(st.CLIFF), run
    s = ICON_W / st.COLS
    rows = sorted({r for r, _ in run.cells})              # rows 2 and 3
    top = y0 + ICON_H / 2 - (s / 2 + len(rows) * s) / 2  # centre the run and band in the box
    r0 = rows[0]

    def px(cell):
        r, c = cell
        return x0 + (c + 0.5) * s, top + (r - r0 + 0.5) * s

    cols = sorted(c for _, c in st.CLIFF)
    band_y = top + (st.CLIFF[0][0] - r0) * s
    out = [st.cliff(x0 + cols[0] * s, band_y, len(cols) * s, s, None)]
    pts = [px(cell) for cell in run.cells]
    out.append(st.run_path(pts, end="arrow"))
    return "".join(out)


def toy_sits(x0: float, y0: float) -> str:
    """The mouse, staying put until the clock runs out."""
    cy = y0 + ICON_H / 2
    return st.mouse(x0 + 48, cy + 4) + st.timeout_marker(x0 + 104, cy - 2, 22)


# ---- game icons (section 2 look) ------------------------------------------------------------

def car(cx: float, cy: float, length: float = 34) -> str:
    """Top view of the car, pointing right (figure 2.1's shape: 4.2 m x 1.85 m, nose 0.9 m)."""
    k = length / 4.2
    hl, hw, nose = 2.1 * k, 0.925 * k, 0.9 * k
    pts = [(cx + hl, cy), (cx + hl - nose, cy + hw), (cx - hl, cy + hw), (cx - hl, cy - hw),
           (cx + hl - nose, cy - hw)]
    return (f'<polygon points="{" ".join(f"{f(a)},{f(b)}" for a, b in pts)}" fill="{st.TEXT}" '
            f'stroke="{st.WHITE}" stroke-width="1.5" stroke-linejoin="round" paint-order="stroke"/>')


def road_strip(x: float, y: float, w: float, h: float) -> str:
    return (f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" fill="{ROAD}"/>'
            f'<path d="M{f(x)},{f(y)} H{f(x + w)} M{f(x)},{f(y + h)} H{f(x + w)}" '
            f'stroke="{ROAD_EDGE}" stroke-width="1.2"/>')


def game_track(x0: float, y0: float) -> str:
    """The whole track (game/env/track.py), fitted to the icon box, with the start line."""
    track = ReferenceTrack()
    total, hw = track.total_length, 5.0  # drawn 10 m wide, as figure 2.2's small maps
    n = 720
    edges = {d: [track.to_cartesian(total * i / n, d)[:2] for i in range(n)] for d in (hw, -hw)}
    pts = edges[hw] + edges[-hw]
    xmin, xmax = min(p[0] for p in pts), max(p[0] for p in pts)
    ymin, ymax = min(p[1] for p in pts), max(p[1] for p in pts)
    k = min(ICON_W / (xmax - xmin), ICON_H / (ymax - ymin))
    left = x0 + (ICON_W - (xmax - xmin) * k) / 2
    top = y0 + (ICON_H - (ymax - ymin) * k) / 2

    def px(p):
        return left + (p[0] - xmin) * k, top + (ymax - p[1]) * k

    ring = poly([px(p) for p in edges[hw]], True) + " " + poly([px(p) for p in edges[-hw]], True)
    a = px(track.to_cartesian(0.0, hw + 2.5)[:2])
    b = px(track.to_cartesian(0.0, -hw - 2.5)[:2])
    return (f'<path d="{ring}" fill="{ROAD}" fill-rule="evenodd" stroke="{ROAD_EDGE}" stroke-width="0.8"/>'
            f'<line x1="{f(a[0])}" y1="{f(a[1])}" x2="{f(b[0])}" y2="{f(b[1])}" stroke="{st.TEXT}" stroke-width="2"/>')


def game_network(x0: float, y0: float) -> str:
    """A small neural network: what the car senses goes in, steering and pedal come out."""
    layers = [4, 5, 2]
    xs = [x0 + 12, x0 + 62, x0 + 112]
    cy = y0 + ICON_H / 2
    gap = [15, 13, 24]
    nodes = [[(x, cy + (i - (m - 1) / 2) * g) for i in range(m)] for x, m, g in zip(xs, layers, gap)]
    out = []
    for la, lb in zip(nodes, nodes[1:]):
        for p in la:
            for q in lb:
                out.append(f'<line x1="{f(p[0])}" y1="{f(p[1])}" x2="{f(q[0])}" y2="{f(q[1])}" '
                           f'stroke="{st.EDGE}" stroke-width="0.9"/>')
    for li, layer in enumerate(nodes):
        fill = st.ACCENT if li == 2 else st.WHITE
        for x, y in layer:
            out.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="5.5" fill="{fill}" stroke="{st.ACCENT}" stroke-width="1.6"/>')
    (sx, sy), (px_, py) = nodes[2]
    out.append(st.text(sx + 10, sy + 4.5, "steer", st.SIZE_SMALL, st.TEXT))
    out.append(st.text(px_ + 10, py + 4.5, "pedal", st.SIZE_SMALL, st.TEXT))
    return "".join(out)


def game_off_road(x0: float, y0: float) -> str:
    """A run that drifts over the road edge: the twin of the fall."""
    rh = 26
    ry = y0 + ICON_H - rh - 22
    out = [road_strip(x0, ry, ICON_W, rh)]
    yc = ry + rh / 2
    pts = [(x0 + 10, yc)]
    for i in range(1, 21):  # a smooth drift off the lower edge
        t = i / 20
        pts.append((x0 + 10 + 80 * t, yc + 28 * t ** 2.2))
    out.append(st.run_path(pts, end="fall"))
    return "".join(out)


FAST_LINE = {                      # the fast line's shape, px inside the icon box (tuned by eye)
    "edge_gap": 7.0,               # how far the line runs inside the outer edge, in and out
    "apex_gap": 6.0,               # how far it passes from the inner corner
    "brake": 8.0,                  # the brake mark: this far before the line starts to turn
    "end": 8.0,                    # the line's arrow stops this far above the box's bottom
}


def game_fast_line(x0: float, y0: float) -> str:
    """Into a right-hand bend on the fast line: it runs near the outer edge, brakes late (the
    short bar, just before it turns), passes close to the inner corner and heads back out
    near the outer edge. One line only: the twin of the short route."""
    hw = 14.0                      # half the road width, px
    r = 26.0                       # bend radius of the centre line, px
    x_in = x0 + 2                  # road start (left)
    y_s = y0 + 2 + hw              # centre line of the straight
    bx = x0 + ICON_W - hw - 2 - r  # where the bend starts
    y_out = y0 + ICON_H + 4        # where the road leaves the box downwards
    n_bend = 40

    # centre line as (x, y, part): part 0 straight, 0..1 through the bend, 1 exit
    c = [(x_in + (bx - x_in) * i / 30, y_s, 0.0) for i in range(31)]
    for i in range(1, n_bend + 1):
        a = -math.pi / 2 + (math.pi / 2) * i / n_bend
        c.append((bx + r * math.cos(a), y_s + r + r * math.sin(a), i / n_bend))
    c += [(bx + r, y_s + r + (y_out - y_s - r) * i / 8, 1.0) for i in range(1, 9)]

    def shift(points, d):
        """Move each point d px sideways; d > 0 is the outside of the bend."""
        out = []
        for i, (x, y, _) in enumerate(points):
            xa, ya, _ = points[max(i - 1, 0)]
            xb, yb, _ = points[min(i + 1, len(points) - 1)]
            tx, ty = xb - xa, yb - ya
            n = math.hypot(tx, ty) or 1.0
            out.append((x + d * ty / n, y - d * tx / n))
        return out

    outer, inner = shift(c, hw), shift(c, -hw)
    out = [f'<path d="{poly(outer + inner[::-1], True)}" fill="{ROAD}"/>',
           f'<path d="{poly(outer)}" fill="none" stroke="{ROAD_EDGE}" stroke-width="1.2"/>',
           f'<path d="{poly(inner)}" fill="none" stroke="{ROAD_EDGE}" stroke-width="1.2"/>']

    # The line: straight near the outer edge, then one wide arc that touches the line
    # edge_gap inside the outer edge on the way in and out and passes apex_gap from the
    # inner corner (the arc's radius R follows from those two gaps).
    p = FAST_LINE
    k_out = r + hw - p["edge_gap"]                  # outer line, from the bend's centre
    k_in = r - hw + p["apex_gap"]                   # closest pass, from the bend's centre
    R = (k_out * math.sqrt(2) - k_in) / (math.sqrt(2) - 1)
    y_line = y_s + r - k_out                        # near the outer (top) edge
    acx, acy = bx + k_out - R, y_line + R           # the arc's centre
    turn = acx                                      # where the line starts to turn
    y_end = y0 + ICON_H - p["end"]
    th_end = math.acos((acy - y_end) / R)
    arc = [(acx + R * math.sin(th_end * i / 40), acy - R * math.cos(th_end * i / 40)) for i in range(41)]
    out.append(st.run_path([(x_in + 2, y_line)] + arc, end="arrow", start_dot=False))

    bx_brake, half = turn - p["brake"], 6.0
    out.append(f'<line x1="{f(bx_brake)}" y1="{f(y_line - half - 1)}" x2="{f(bx_brake)}" '
               f'y2="{f(y_line + half + 1)}" stroke="{st.WHITE}" stroke-width="7.5" stroke-linecap="round"/>'
               f'<line x1="{f(bx_brake)}" y1="{f(y_line - half)}" x2="{f(bx_brake)}" '
               f'y2="{f(y_line + half)}" stroke="{st.ACCENT}" stroke-width="4" stroke-linecap="round"/>')
    return "".join(out)


def game_parked(x0: float, y0: float) -> str:
    """The car, stopped on the road until the clock runs out."""
    cy = y0 + ICON_H / 2
    rh = 30
    return (road_strip(x0, cy - rh / 2 + 4, ICON_W, rh) + car(x0 + 48, cy + 4)
            + st.timeout_marker(x0 + 104, cy - 2, 22))


# ---- words ---------------------------------------------------------------------------------

ROWS_SPEC = [
    # (toy icon, toy title, toy gloss lines, game icon, game title, game gloss lines)
    (toy_grid, "The grid", [], game_track, "The track", []),
    (toy_table, "A table", ["an arrow and a number", "for each square"],
     game_network, "A neural network", ["what it senses goes in,", "steering and pedal come out"]),
    (toy_cliff, "The cliff", [], game_off_road, "Leaving the road", []),
    (toy_short_route, toy.PLAIN_ROUTE_NAMES["edge"].capitalize(), ["right above the cliff"],
     game_fast_line, "The fast line", ["brake late, near the edge"]),
    (toy_sits, "The mouse sits", [], game_parked, "The car parks", []),
]
SHARED_LINE = {4: "a wrong reward makes staying still the best choice"}  # row: one line for both sides


def words(x: float, cy: float, title: str, gloss: list, anchor: str, colour: str) -> list:
    lines = [(title, st.SIZE_KEY, colour, 600)] + [(g, st.SIZE_SMALL, st.MUTED, 400) for g in gloss]
    heights = [20] + [17] * len(gloss)
    y = cy - sum(heights) / 2 + 14
    out = []
    for (s, size, col, wt), h in zip(lines, heights):
        out.append(st.text(x, y, s, size, col, wt, anchor))
        y += h
    return out


def build() -> str:
    body = [st.text(TOY_X, HEAD_Y, "The toy", st.SIZE_PANEL, st.TEXT, 600),
            st.text(W - 16, HEAD_Y, "My racing game", st.SIZE_PANEL, st.TEXT, 600, "end")]
    for i, (ticon, ttitle, tgloss, gicon, gtitle, ggloss) in enumerate(ROWS_SPEC):
        top = TOP + i * PITCH
        cy = top + ICON_H / 2
        if i == 1:  # the one part that has to grow
            body.append(f'<rect x="6" y="{f(top - 7)}" width="{W - 12}" height="{ICON_H + 14}" rx="10" '
                        f'fill="{st.ACCENT_PALE}"/>')
        elif i > 0:
            body.append(f'<line x1="16" y1="{f(top - 8)}" x2="{W - 16}" y2="{f(top - 8)}" '
                        f'stroke="{st.DIVIDER}" stroke-width="1"/>')
        body.append(ticon(TOY_X, top))
        body.append(gicon(GAME_X, top))
        colour = st.ACCENT if i == 1 else st.TEXT
        ay = cy
        if i in SHARED_LINE:  # titles, then one line centred under the arrow for both sides
            ty = cy - 4.5                   # the same baselines as a title with one gloss line
            body.append(st.text(MID - WORD_GAP, ty, ttitle, st.SIZE_KEY, st.TEXT, 600, "end"))
            body.append(st.text(MID + WORD_GAP, ty, gtitle, st.SIZE_KEY, colour, 600, "start"))
            body.append(st.text(MID, ty + 20, SHARED_LINE[i], st.SIZE_SMALL, st.MUTED, 400, "middle"))
            ay = ty - 5.5                   # level with the titles' middle
        else:
            body += words(MID - WORD_GAP, cy, ttitle, tgloss, "end", st.TEXT)
            body += words(MID + WORD_GAP, cy, gtitle, ggloss, "start", colour)
        body.append(f'<path d="M{f(MID - 9)},{f(ay)} H{f(MID + 9)} m-5,-5 l5,5 l-5,5" fill="none" '
                    f'stroke="{st.MUTED}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>')
    return st.document(
        W, H, "Toy to racing game",
        "Five pairs. Left, a part of the mouse-and-cliff toy; right, its twin in my racing game. "
        "The grid becomes the track. The table, with an arrow and a number for each square, "
        "becomes a neural network: what the car senses goes in, steering and pedal come out. "
        "The cliff becomes leaving the road. The short route, right above the cliff, becomes "
        "the fast line: brake late, near the edge. The mouse sits and the car parks, each next "
        "to a clock: a wrong reward makes staying still the best choice.",
        body)


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    print(f"wrote {OUT} ({W}x{H}) and PNGs in {SCRATCH}")


if __name__ == "__main__":
    main()
