"""Figure 3 RL 02: the two routes, and the total points of one whole run (episode and return).

One grid with the paper's two routes from the mouse to the cheese. The short route runs right
above the cliff (up 1, right 5, down 1); the long route runs one row higher (up 2, right 5,
down 2). Same look as figure 09: short = solid blue, long = dashed grey. On the right, each
route's points as a strip of chips: one "-1" chip per move, then a yellow "+100" chip for the
cheese, then the total. The long route's strip sits above the short route's, as its line does
on the grid. A quiet note says the totals hold if every move goes as planned. Two lines name
the terms: one run = episode, all the points in one run = return.

Every number and both route names come from the shared toy script (route_walk, route_moves,
ROUTES, PLAIN_ROUTE_NAMES, MAIN_RULES); nothing is typed.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_02_two_routes.py
Writes whitepaper/graphics/fig-3-rl-02-two-routes.svg and two check renders (760 px and
380 px wide) in the scratch folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-02-two-routes.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()

# The two runs and the rules they are scored by. "edge" is the paper's short route,
# "middle" its long route.
RULES = toy.MAIN_RULES
SHORT, LONG = toy.route_walk("edge"), toy.route_walk("middle")
NAMES = {key: toy.PLAIN_ROUTE_NAMES[key].removeprefix("the ") for key in ("edge", "middle")}
for key, run in (("edge", SHORT), ("middle", LONG)):
    assert run.moves == toy.route_moves(toy.ROUTES[key])       # every move goes as planned
    assert run.outcome == "cheese"
    assert run.points == run.steps * RULES.step + RULES.cheese  # the chips add up to the total

# Layout (px).
GX, GY = 24, 18                      # grid top-left corner
RX = 360                             # left edge of the right-hand column
CHIP_W, CHIP_H, CHIP_GAP = 24, 26, 3
CHIP_SIZE = 14                       # chip text (above SIZE_SMALL, for the phone)
CHEESE_W = 52
SAMPLE_W = 30                        # the short piece of route line before each name
PATH_SHIFT = 8                       # px each route moves sideways where the two share a column
CHEESE_TRIM = 14                     # as Grid.path(end="cheese"): the arrow stops above the cheese

# The strips end at the same x, so the "+100" chips and the totals line up in columns and the
# longer route's extra "-1" chips stick out on the left.
MAX_STEPS = max(SHORT.steps, LONG.steps)
CHEESE_X = RX + MAX_STEPS * (CHIP_W + CHIP_GAP) + 3
TOTAL_X = CHEESE_X + CHEESE_W + 12


def chip(x, cy, w, s, fill, stroke, ink):
    """One small rounded chip with a number in it, centred on cy."""
    return (f'<rect x="{st.fmt(x)}" y="{st.fmt(cy - CHIP_H / 2)}" width="{st.fmt(w)}" '
            f'height="{CHIP_H}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.25"/>'
            + st.text(x + w / 2, cy + 0.35 * CHIP_SIZE, s, CHIP_SIZE, ink, 600, "middle"))


def tally(run, name, top, path_style):
    """Route name over a strip of chips: -1 per move, +100 for the cheese, then the total.

    top is the name's baseline; returns the markup and the chips' centre line.
    """
    out = []
    # Name line: a short sample of the route's line, then the name and its move count.
    out.append(st.run_path([(RX, top - 5), (RX + SAMPLE_W, top - 5)], start_dot=False,
                           **path_style))
    nx = RX + SAMPLE_W + 10
    out.append(st.text(nx, top, name, st.SIZE_KEY + 1, st.TEXT, 600))
    out.append(st.text(nx + st.text_width(name, st.SIZE_KEY + 1, 600) + 10, top,
                       f"{run.steps} moves", st.SIZE_SMALL, st.MUTED))
    # Chips: one per move, then the cheese; the total in the shared column.
    cy = top + 12 + CHIP_H / 2
    x = CHEESE_X - 3 - run.steps * (CHIP_W + CHIP_GAP)
    for _ in range(run.steps):
        out.append(chip(x, cy, CHIP_W, st.num(RULES.step), st.HIGHLIGHT_TINT, st.HIGHLIGHT,
                        st.HIGHLIGHT))
        x += CHIP_W + CHIP_GAP
    out.append(chip(CHEESE_X, cy, CHEESE_W, st.num(RULES.cheese, plus=True), st.CHEESE_YELLOW,
                    st.CHEESE_EDGE, st.TEXT))
    out.append(st.text(TOTAL_X, cy + 0.35 * st.SIZE_BIG, f"= {st.num(run.points)}", st.SIZE_BIG,
                       st.TEXT, 700))
    return out, cy


def nested(cells, side):
    """Px points of a run, nudged sideways in the first and last columns.

    side=+1 moves the run inward (right in column 0, left in the last column), side=-1
    outward. The inner (short) and outer (long) routes then never cross, and their two
    arrowheads land side by side on the cheese.
    """
    pts = []
    for cell in cells:
        cx, cy = g.centre(cell)
        if cell[1] == 0:
            cx += side * PATH_SHIFT
        elif cell[1] == st.COLS - 1:
            cx -= side * PATH_SHIFT
        pts.append((cx, cy))
    return pts


def term(y, plain, word):
    """'plain words = term', the term in the accent colour (as in figure 01)."""
    s = (f'{plain} = <tspan fill="{st.ACCENT}" font-weight="700">{word}</tspan>')
    return st.text(RX, y, s, st.SIZE_KEY + 1, st.TEXT, 600, escape=False)


g = st.Grid(GX, GY)
body = [g.draw()]
body.append(st.run_path(nested(LONG.cells, -1), end="cheese", trim=CHEESE_TRIM, **st.ALT_ROUTE))
body.append(st.run_path(nested(SHORT.cells, +1), end="cheese", trim=CHEESE_TRIM))
body.append(g.mouse(st.START))       # last, so the start dots do not cover it

# Right column: long route on top (its line is higher on the grid), then the short route.
long_marks, _ = tally(LONG, NAMES["middle"], GY + 14, st.ALT_ROUTE)
short_marks, short_cy = tally(SHORT, NAMES["edge"], GY + 86, {})
body += long_marks + short_marks

# A quiet note under the strips, then the two terms.
note_y = short_cy + CHIP_H / 2 + 22
body.append(st.text(RX, note_y, "if every move goes as planned", st.SIZE_SMALL, st.MUTED))
body.append(term(note_y + 40, "one run", "episode"))
body.append(term(note_y + 66, "all the points in one run", "return"))
HEIGHT = note_y + 66 + 18

title = "Two routes, two returns"
desc = (f"One grid with two routes from the mouse to the cheese. The {NAMES['edge']} runs right "
        f"above the cliff: {SHORT.steps} moves at {st.num(RULES.step)} each, then "
        f"{st.num(RULES.cheese, plus=True)} for the cheese, {st.num(SHORT.points)} points in all. "
        f"The {NAMES['middle']} runs one row higher: {LONG.steps} moves, {st.num(LONG.points)} "
        f"points. These totals hold if every move goes as planned. One run is an episode; all "
        f"the points in one run are its return.")

OUT.write_text(st.document(st.WIDTH, HEIGHT, title, desc, body))
SCRATCH.mkdir(parents=True, exist_ok=True)
print(f"wrote {OUT} ({st.WIDTH} x {st.fmt(HEIGHT)})")
