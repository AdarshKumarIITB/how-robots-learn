"""Figure 3 RL 01: the mouse and the cliff, the rules of the toy.

The reader's first look at the toy, with the rules at a glance: how the mouse moves (one
square up, down, left or right), what each move pays, and what ends a run.

On the grid: the mouse on its start square and the two moves it can make from there (the
other two bump a wall): up one square, an ordinary move, and right onto a cliff square,
a fall (X). Beside the grid: a small key of one move (a cross of five squares, an arrow
to each neighbour) and the points. Each part is named once in the "plain thing = term"
style, small and muted, so the rules come first.

Every number comes from the shared toy script (make_fig_3_rl_toy.py):
  the points       MAIN_RULES.step, .cheese, .fall, .max_steps
  the two moves    step(START, move, MAIN_RULES) for each move in MOVES; the moves that
                   leave the start square: up to (2, 0) for MAIN_RULES.step, and right
                   onto the cliff square (3, 1), a fall for MAIN_RULES.fall
  the grid         ROWS, COLS, START, CHEESE, CLIFF (checked against the style module,
                   which draws the grid)

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_01_mouse_and_cliff.py
Writes whitepaper/graphics/fig-3-rl-01-mouse-and-cliff.svg and two PNG checks (760 and 380 px
wide) in the scratch folder SCRATCH.
"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-01-mouse-and-cliff.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()

RULES = toy.MAIN_RULES
GX, GY = 146, 44               # grid's top-left corner (16 px gutter left of the labels)
LEFT_X = GX - 14               # right edge of the term labels left of the grid
RX = GX + st.GRID_W + 26       # left edge of the rules column
KEY_CELL = 30                  # square size in the small key of one move
TERM_SIZE = st.SIZE_SMALL      # term labels: small and muted, so the rules come first

# the style module draws the grid; it must be the toy's grid
assert (st.ROWS, st.COLS, st.START, st.CHEESE_AT, st.CLIFF) == \
    (toy.ROWS, toy.COLS, toy.START, toy.CHEESE, toy.CLIFF), "style grid differs from the toy"


def start_moves():
    """The moves that leave the start square, replayed with the toy's step():
    [(move, next square, points, outcome)]. The others bump a wall and stay put."""
    out = []
    for move in toy.MOVES:
        nxt, pts, outcome = toy.step(toy.START, move, RULES)
        if nxt != toy.START:
            out.append((move, nxt, pts, outcome))
    plain = [m for m in out if m[3] is None]
    falls = [m for m in out if m[3] == "fall"]
    assert len(plain) == 1 and plain[0][2] == RULES.step, "expected one ordinary move from the start"
    assert len(falls) == 1 and falls[0][1] in toy.CLIFF and falls[0][2] == RULES.fall, \
        "expected one move from the start onto a cliff square"
    return plain[0], falls[0]


def term(x, y, plain, rl, anchor="start"):
    """'plain = rl', small: the plain words muted, the RL word in accent blue."""
    markup = f'{escape(plain)} = <tspan fill="{st.ACCENT}" font-weight="600">{escape(rl)}</tspan>'
    return st.text(x, y, markup, TERM_SIZE, st.MUTED, 400, anchor, escape=False)


def leader(x1, y1, x2, y2):
    """Thin muted line from a label to a point, with a dot at the point (as st.label does)."""
    return (f'<line x1="{st.fmt(x1)}" y1="{st.fmt(y1)}" x2="{st.fmt(x2)}" y2="{st.fmt(y2)}" '
            f'stroke="{st.MUTED}" stroke-width="1"/>'
            f'<circle cx="{st.fmt(x2)}" cy="{st.fmt(y2)}" r="2" fill="{st.MUTED}"/>')


def move_key(kx, ky, cell=KEY_CELL):
    """One move: a cross of five squares, a small mouse in the middle and an arrow to each
    of its four neighbours. (kx, ky) is the middle square's centre."""
    out = []
    for dr, dc in [(0, 0)] + [toy.DELTA[m] for m in toy.MOVES]:
        x, y = kx + dc * cell - cell / 2, ky + dr * cell - cell / 2
        out.append(f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="{cell}" height="{cell}" '
                   f'fill="{st.WHITE}" stroke="{st.EDGE}" stroke-width="1"/>')
    for m in toy.MOVES:
        dr, dc = toy.DELTA[m]
        out.append(st.run_path([(kx, ky), (kx + dc * cell, ky + dr * cell)], width=2.5,
                               start_dot=False, end="arrow"))
    out.append(st.mouse(kx, ky, size=26))
    return "".join(out)


def build():
    (up_move, up_to, _, _), (fall_move, fall_to, _, _) = start_moves()
    g = st.Grid(GX, GY)
    body = [g.draw()]

    # its world = environment: a bracket over the whole grid
    by = GY - 12
    body.append(f'<path d="M{GX},{by + 6} V{by} H{GX + st.GRID_W} V{by + 6}" fill="none" '
                f'stroke="{st.EDGE}" stroke-width="1"/>')
    body.append(term(GX + st.GRID_W / 2, by - 8, "its world", "environment", "middle"))

    # its square = state: outline the start square
    sx, sy, sw, sh = g.rect(toy.START)
    body.append(f'<rect x="{sx + 2}" y="{sy + 2}" width="{sw - 4}" height="{sh - 4}" rx="4" '
                f'fill="none" stroke="{st.ACCENT}" stroke-width="2"/>')

    # the two moves from the start: up one square, and right onto a cliff square (a fall).
    # Lines start under the mouse, so the mouse is drawn after them.
    mx, my = g.centre(toy.START)
    body.append(st.run_path([(mx, my), g.centre(up_to)], start_dot=False, end="arrow"))
    body.append(st.run_path([(mx, my), g.centre(fall_to)], start_dot=False, end="fall"))
    body.append(g.mouse(toy.START))

    # move onto a cliff square = fall: under the grid, a leader up to the X
    fx, fy = g.centre(fall_to)
    ly = GY + st.GRID_H + 24
    body.append(st.text(GX, ly, "move onto a cliff square = fall", st.SIZE_KEY, st.HIGHLIGHT, 600))
    body.append(f'<line x1="{st.fmt(fx)}" y1="{st.fmt(ly - 14)}" x2="{st.fmt(fx)}" '
                f'y2="{st.fmt(fy + 10)}" stroke="{st.HIGHLIGHT}" stroke-width="1"/>')

    # terms left of the grid: its square = state, the mouse = agent
    y_state = sy + 4
    body.append(term(LEFT_X, y_state, "its square", "state", "end"))
    body.append(leader(LEFT_X + 3, y_state - 4, sx + 3, sy + 8))
    y_mouse = my + 18
    body.append(term(LEFT_X, y_mouse, "the mouse", "agent", "end"))
    body.append(leader(LEFT_X + 3, y_mouse - 4, mx - 16, my + 6))

    # the rules column. 1) a move = action: the key of one move
    body.append(term(RX, GY + 9, "a move", "action"))
    kx, ky = RX + 1.5 * KEY_CELL, GY + 24 + 1.5 * KEY_CELL
    body.append(move_key(kx, ky))
    tx = RX + 3 * KEY_CELL + 16
    body.append(st.text(tx, ky - 4, "one square", st.SIZE_PANEL, st.TEXT, 600))
    body.append(st.text(tx, ky + 16, "up, down, left or right", st.SIZE_KEY, st.TEXT))

    # 2) points = reward; the cheese line sits level with the cheese
    _, cy = g.centre(toy.CHEESE)
    gap = 26
    lines = [(st.num(RULES.step), "each move", st.TEXT),
             (st.num(RULES.cheese, plus=True), "cheese, run ends", st.TEXT),
             (st.num(RULES.fall), "fall, run ends", st.HIGHLIGHT)]
    y0 = cy + 5 - gap
    body.append(term(RX, y0 - 28, "points", "reward"))
    num_x = RX + 44
    for k, (n, words, colour) in enumerate(lines):
        y = y0 + k * gap
        body.append(st.text(num_x, y, n, st.SIZE_PANEL, colour, 700, "end"))
        body.append(st.text(num_x + 10, y, words, st.SIZE_KEY, colour))
    y_end = y0 + len(lines) * gap + 4
    body.append(st.text(RX, y_end, f"A run also ends after {RULES.max_steps} moves.",
                        st.SIZE_KEY, st.MUTED))

    height = max(ly, y_end) + 14
    svg = st.document(st.WIDTH, height, "The mouse, the cheese and the cliff",
                      alt_text(up_move, fall_move), body)
    return svg, (up_move, up_to), (fall_move, fall_to)


def spoken(v):
    """A signed number in words, for the alt text: 'minus 1', 'plus 100'."""
    return f"{'minus' if v < 0 else 'plus'} {abs(v):g}"


def alt_text(up_move, fall_move):
    return (f"A grid of {toy.ROWS} rows and {toy.COLS} columns, the mouse's world (the "
            f"environment). The mouse (the agent) sits on the bottom-left square (its state). "
            f"The cheese is bottom-right and the {len(toy.CLIFF)} squares between them are the "
            f"cliff. Two arrows show the moves the mouse can make from the start: one square "
            f"{up_move}, or one square {fall_move} onto a cliff square, which is a fall. A small "
            f"key shows that a move (an action) goes one square up, down, left or right. "
            f"Points are the reward: {spoken(RULES.step)} for each move, "
            f"{spoken(RULES.cheese)} for the cheese, {spoken(RULES.fall)} for a fall. The cheese "
            f"or a fall ends the run, and a run also ends after {RULES.max_steps} moves.")


def main():
    svg, up, fall = build()
    OUT.write_text(svg)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    print(f"moves from the start: {up[0]} to {up[1]} ({st.num(RULES.step)}), "
          f"{fall[0]} to {fall[1]} (fall, {st.num(RULES.fall)})")
    print(f"alt text: {alt_text(up[0], fall[0])}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
