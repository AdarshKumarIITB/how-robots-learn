"""Figure 3-RL-04: value, the critic's guess, as a heat map on the mouse-and-cliff grid.

One takeaway: each number is the points the mouse expects to collect from that square, guessed by
the critic: the closer to the cheese, the more it expects.

What it shows: the MID value map (the mouse halfway through practice: it already prefers the short
route and still picks a random move 1 time in 5), rounded to whole numbers, on the fixed 0 to 100
heat scale shared by every RL figure. Two labels only: on the left, led to the start square's
number, what each number is and that the critic guesses it; on the right, the column by the cheese
(outlined in light blue), "Near the cheese: expects a lot".
Left out on purpose: arrows, advantage, any claim about one row against another (the rows are close
for MID), and any mark on (2, 2), which the next figure uses.

Every number comes from the shared toy script (make_fig_3_rl_toy.py): values(MID). None is typed
here. The script asserts the picture's claims before it draws:
  - the column by the cheese holds the three highest values;
  - in every row the value rises at each square closer to the cheese (left to right);
  - the start square is the lowest of all.

Standard library plus the shared toy (numpy). Run from anywhere:
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_04_value_map.py [scratch_dir]
Writes whitepaper/graphics/fig-3-rl-04-value-map.svg (760 wide) and, into scratch_dir, the PNG
checks fig.png (760 px) and fig-380.png (phone width).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-04-value-map.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()

VMIN, VMAX = 0, 100                       # the fixed heat scale shared by every RL figure
CHEESE_COL = [(r, 5) for r in range(3)]   # the column by the cheese

GX, GY = 244, 26                          # grid top-left; room on the left for the label
PAD = 26                                  # white space below the grid


def value_map(g: st.Grid, policy=toy.MID, with_mouse: bool = True) -> str:
    """The plain value map on grid g: heat fills and whole numbers on the 0-100 scale.

    The start square keeps its number at the top and a smaller mouse below it, so both show.
    Draw anything that should sit under the mouse before this, or pass with_mouse=False and add
    start_mouse(g) last.
    """
    vals = toy.values(policy)
    start_v = vals[st.START]
    rest = {cell: v for cell, v in vals.items() if cell != st.START}
    out = [g.draw(values=rest, vmin=VMIN, vmax=VMAX,
                  fills={st.START: st.value_fill(start_v, VMIN, VMAX)}),
           g.number(st.START, st.num(start_v), st.value_ink(start_v, VMIN, VMAX), dy=-11)]
    if with_mouse:
        out.append(start_mouse(g))
    return "\n".join(out)


def start_mouse(g: st.Grid) -> str:
    """A smaller mouse in the lower half of the start square, under its number."""
    cx, cy = g.centre(st.START)
    return st.mouse(cx, cy + 11, 34)


def check(vals: dict) -> None:
    """The picture's claims, from the toy's numbers (as shown: rounded to whole numbers)."""
    shown = {k: round(v) for k, v in vals.items()}
    top3 = sorted(vals, key=vals.get, reverse=True)[:3]
    assert set(top3) == set(CHEESE_COL), f"highest three squares are {top3}"
    for r in range(3):
        row = [shown[(r, c)] for c in range(st.COLS)]
        assert all(a < b for a, b in zip(row, row[1:])), f"row {r} does not rise toward the cheese: {row}"
    assert min(vals, key=vals.get) == st.START, "the start square is not the lowest"


def figure() -> str:
    vals = toy.values(toy.MID)
    check(vals)
    g = st.Grid(GX, GY)
    body: list[str] = []

    body.append(value_map(g, with_mouse=False))

    # What the numbers are, and who makes them: a label left of the grid, led to the start's number.
    sx, sy = g.rect(st.START)[:2]
    ly = sy + st.CELL / 2 - 11            # middle height of the start's number (dy=-11 in value_map)
    rx = GX - 16                          # right edge of the label block
    body.append(st.text(rx, ly - 14, "Each number = the points", st.SIZE_KEY, st.TEXT, 600, "end"))
    body.append(st.text(rx, ly + 5, "the mouse expects from here", st.SIZE_KEY, st.TEXT, 600, "end"))
    body.append(st.text(rx, ly + 24, f'guessed by <tspan font-weight="600" fill="{st.TEXT}">the critic</tspan>',
                        st.SIZE_SMALL, st.MUTED, 400, "end", escape=False))
    body.append(f'<line x1="{st.fmt(rx + 5)}" y1="{st.fmt(ly)}" x2="{st.fmt(sx + 9)}" y2="{st.fmt(ly)}" '
                f'stroke="{st.MUTED}" stroke-width="1"/>'
                f'<circle cx="{st.fmt(sx + 9)}" cy="{st.fmt(ly)}" r="2" fill="{st.MUTED}"/>')

    # The column by the cheese: outline and label on the right.
    cx0, cy0, _, _ = g.rect(CHEESE_COL[0])
    body.append(f'<rect x="{st.fmt(cx0 + 2.5)}" y="{st.fmt(cy0 + 2.5)}" width="{st.fmt(st.CELL - 5)}" '
                f'height="{st.fmt(3 * st.CELL - 5)}" rx="5" fill="none" stroke="{st.ACCENT_TINT}" stroke-width="3"/>')
    my = cy0 + 1.5 * st.CELL
    tx = GX + st.GRID_W + 14
    body.append(st.text(tx, my - 3, "Near the cheese", st.SIZE_KEY, st.ACCENT, 600))
    body.append(st.text(tx, my + 16, "expects a lot", st.SIZE_SMALL, st.TEXT))

    body.append(start_mouse(g))  # last, so nothing covers it

    shown = toy.value_grid({k: round(v) for k, v in vals.items()})
    rows = "; ".join(" ".join("cliff" if v is None and (r, c) in st.CLIFF else
                              "cheese" if v is None else st.num(v)
                              for c, v in enumerate(row)) for r, row in enumerate(shown))
    desc = ("Value map of the mouse-and-cliff grid, halfway through practice. Each square shows the "
            "points the mouse expects to collect from there, as guessed by the critic, shaded from "
            f"light (0) to dark blue (100). Rows from the top: {rows}. The numbers grow toward the "
            "cheese; the column next to it is highest and outlined. The mouse sits at the start, the "
            f"lowest square, worth {st.num(vals[st.START])}.")
    return st.document(st.WIDTH, GY + st.GRID_H + PAD, "Value map", desc, body)


def main() -> None:
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRATCH
    OUT.write_text(figure(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
