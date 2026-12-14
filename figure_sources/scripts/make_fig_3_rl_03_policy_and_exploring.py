"""Figure 3 RL-03: the policy, and exploring vs sticking to what works.

Two grids side by side. Left, "Early": the EARLY policy, every move 25% in every square
(four equal arrows), and the share of runs that fall. Right, "After practice": the LATE
policy, which takes the short route (up 1, right 5 right above the cliff, down 1) with 1
random move in 100: one thick arrow per square (99.25%); the other three moves (0.25% each)
are below the style's ARROW_MIN_P, so they are not drawn and the key says "almost no random
moves". The squares of the short route are tinted, with a matching swatch in the key. Under
it, the share of runs that reach the cheese. Every number comes from make_fig_3_rl_toy.py.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_03_policy_and_exploring.py [scratch_dir]
Writes whitepaper/graphics/fig-3-rl-03-policy-and-exploring.svg and, in scratch_dir,
fig.png (760 px) and fig-380.png (phone check).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-03-policy-and-exploring.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()

# ---------------------------------------------------------------- numbers (all from the toy)
EX = toy.exploring_example()
TR = toy.trained_example()
EARLY_FALL = EX["EARLY"]["stats"]["fall"]        # 0.9403 of 10,000 runs, seed 0
LATE_CHEESE = EX["LATE"]["stats"]["cheese"]      # 0.9875 of 10,000 runs, seed 0
EARLY_EACH = toy.EARLY[toy.START]["up"]          # 0.25
LATE_THICK, LATE_THIN = TR["late_preferred"], TR["late_other"]   # 0.9925, 0.0025
SHORT = toy.PLAIN_ROUTE_NAMES["edge"]            # "the short route" ("edge" is the toy's key)
assert all(abs(p - EARLY_EACH) < 1e-12 for c in toy.SQUARES for p in toy.EARLY[c].values())
assert all(abs(max(toy.LATE[c].values()) - LATE_THICK) < 1e-12 and
           abs(min(toy.LATE[c].values()) - LATE_THIN) < 1e-12 for c in toy.SQUARES)
# "almost no random moves": the three other arrows are too thin to be drawn.
assert LATE_THIN < st.ARROW_MIN_P <= LATE_THICK
# The sampled and the exact cheese share print the same.
assert toy.percent(LATE_CHEESE) == toy.percent(TR["late_cheese"])


def _thick_route():
    """Follow the thick arrow from the start until the run ends: the moves it makes."""
    cell, moves = toy.START, []
    while cell in toy.LATE and len(moves) < 20:
        move = max(toy.LATE[cell], key=toy.LATE[cell].get)
        moves.append(move)
        cell, _, end = toy.step(cell, move)
        if end:
            assert end == "cheese", end
            break
    return tuple(moves)


# The thick arrows trace the short route: up 1, right 5 right above the cliff, down 1.
assert _thick_route() == toy.route_moves(toy.ROUTES["edge"])
# The squares that route passes through (start, then the row right above the cliff) are
# tinted in the right panel; the cheese keeps its own icon.
ROUTE_CELLS = (toy.START,) + toy.SHORT_ROUTE_SQUARES
assert toy.walk(_thick_route()).cells[:-1] == ROUTE_CELLS
ROUTE_TINT = st.ACCENT_TINT
SWATCH = 14

# ---------------------------------------------------------------- layout
GAP = 48
LEFT_X = (st.WIDTH - 2 * st.GRID_W - GAP) / 2    # 44
RIGHT_X = LEFT_X + st.GRID_W + GAP               # 404
Y_PANEL = 26
Y_IDEA = 48
GRID_Y = 64
Y_KEY = GRID_Y + st.GRID_H + 24
Y_RESULT = Y_KEY + 38
HEIGHT = Y_RESULT + 20


def panel(x, title, idea, policy, key, big, rest, colour, route=()):
    """One grid with its policy arrows, a key line and the result. route: cells to tint,
    with a matching swatch at the start of the key line."""
    g = st.Grid(x, GRID_Y)
    out = [st.text(x, Y_PANEL, title, st.SIZE_PANEL, weight=600),
           st.text(x, Y_IDEA, idea, st.SIZE_KEY, escape=False),
           g.draw(fills={cell: ROUTE_TINT for cell in route})]
    out += [g.arrows(cell, policy[cell]) for cell in toy.SQUARES]
    key_x = x
    if route:
        out.append(f'<rect x="{x}" y="{Y_KEY - 12}" width="{SWATCH}" height="{SWATCH}" '
                   f'rx="2" fill="{ROUTE_TINT}" stroke="{st.GRID_LINE}"/>')
        key_x = x + SWATCH + 7
    out.append(st.text(key_x, Y_KEY, key, st.SIZE_KEY, colour=st.MUTED))
    w = st.text_width(big, st.SIZE_BIG, 700)
    out.append(st.text(x, Y_RESULT, big, st.SIZE_BIG, colour=colour, weight=700))
    out.append(st.text(x + w + 6, Y_RESULT, rest, st.SIZE_KEY, colour=colour, weight=600))
    return out


def main():
    body = []
    body += panel(LEFT_X, "Early",
                  'trying new moves (<tspan font-weight="600">exploring</tspan>)',
                  toy.EARLY, f"each arrow {toy.percent(EARLY_EACH)}",
                  toy.percent(EARLY_FALL), "of runs fall", st.HIGHLIGHT)
    body += panel(RIGHT_X, "After practice",
                  'sticking to what works (<tspan font-weight="600">exploiting</tspan>)',
                  toy.LATE, f"{SHORT}, almost no random moves",
                  toy.percent(LATE_CHEESE), "of runs reach the cheese", st.ACCENT,
                  route=ROUTE_CELLS)
    desc = (f"Two copies of the mouse, cheese and cliff grid, with the mouse's policy drawn as "
            f"arrows in every square; a thicker arrow is a more likely move. Early, every arrow "
            f"is {toy.percent(EARLY_EACH)}, so the mouse tries every move and "
            f"{toy.percent(EARLY_FALL)} of runs fall. After practice, each square shows one thick "
            f"arrow ({toy.percent(LATE_THICK)}) and almost no random moves; the thick arrows go "
            f"up one square from the start, right along the row right above the cliff, and "
            f"down into the cheese. Those squares, {SHORT}, are shaded light blue. "
            f"{toy.percent(LATE_CHEESE)} of runs reach the cheese.")
    OUT.write_text(st.document(st.WIDTH, HEIGHT, "The policy, early and after practice",
                               desc, body))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    print(OUT)


if __name__ == "__main__":
    main()
