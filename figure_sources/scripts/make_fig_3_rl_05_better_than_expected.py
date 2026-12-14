"""Figure 3 RL 05: better than expected (the advantage), beside the dopamine idea.

The halfway mouse (MID) sits on (2, 2), on the short route right above the cliff, where it
expects 62 points. One move right, along the short route, costs 1 and lands on (2, 3), where it
expects 73. So the move went 10 points better than expected: -1 + 73 - 62 = +10. That gap is the
advantage, a signal like the dopamine burst in section 1. For contrast, a move down is a fall:
-100 - 62 = -162, worse than expected, like the dip.

Every number comes from make_fig_3_rl_toy.py (values(MID), advantage_example()). The map uses
the fixed 0 to 100 heat scale, so its colours match the value map in the figure before.
The dopamine traces are a schematic, drawn like fig-1-4-better-than-expected.svg, not data.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_05_better_than_expected.py
Writes whitepaper/graphics/fig-3-rl-05-better-than-expected.svg and two check renders
(760 px and 380 px wide) in the scratch folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-05-better-than-expected.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()

HEIGHT = 264
HEAT_MIN, HEAT_MAX = 0, 100          # fixed scale shared by every heat map
FADE = 0.55                          # share of white mixed into every heat colour (a backdrop)
MOUSE_DX, MOUSE_DY = -2, 10          # mouse and both moves sit in the lower half of the cell
NUM_DY = -6                          # the two big numbers sit in the upper half (baseline)
FALL_DEPTH = 16                      # the fall's X, this far below the cliff's top edge


def numbers() -> dict:
    """The plain numbers of the figure, from the toy script, with the claims checked."""
    ex = toy.advantage_example()
    here, there = ex["square"], ex["lands_on"]
    down_to = ex["lands_on_by_move"]["down"]
    _, fall_points, outcome = toy.step(here, "down")
    out = {
        "values": toy.values(toy.MID), "here": here, "there": there, "down_to": down_to,
        "v_here": ex["value_here"], "v_there": ex["value_there"], "step": ex["step_points"],
        "adv_move": ex["advantage"], "fall": fall_points, "adv_down": ex["all_advantages"]["down"],
    }
    # the example is the move right along the short route; down from there is a fall
    assert ex["move"] == "right" and here in toy.SHORT_ROUTE_SQUARES and there in toy.SHORT_ROUTE_SQUARES
    assert there == (here[0], here[1] + 1) and outcome == "fall" and down_to in toy.CLIFF
    # the shown sums must add up in their rounded form, and match the toy's advantages
    assert round(out["step"]) + round(out["v_there"]) - round(out["v_here"]) == round(out["adv_move"])
    assert round(out["fall"]) - round(out["v_here"]) == round(out["adv_down"])
    assert abs(out["fall"] - out["v_here"] - out["adv_down"]) < 1e-9
    return out


def faded(colour: str) -> str:
    """The heat colour mixed with white, so the map sits behind the sum."""
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * FADE):02x}" for c in rgb)


def sum_line(x: float, y: float, terms: list, result: str, colour: str, notes: dict,
             gaps: list) -> list:
    """A worked sum: terms in TEXT at SIZE_BIG, the result bigger in colour, notes under terms.
    gaps[i] is the space after term i (wider where two long notes sit side by side)."""
    out, centres = [], []
    for t, gap in zip(terms, gaps):
        w = st.text_width(t, st.SIZE_BIG, 700)
        out.append(st.text(x, y, t, st.SIZE_BIG, st.TEXT, 700))
        centres.append(x + w / 2)
        x += w + gap
    w = st.text_width(result, 30, 700)
    out.append(st.text(x, y + 1, result, 30, colour, 700))
    centres.append(x + w / 2)
    for i, note in notes.items():
        out.append(st.text(centres[i], y + 21, note, st.SIZE_SMALL, st.MUTED, 400, "middle"))
    return out


def trace(x0: float, x1: float, base: float, at: float, height: float, colour: str) -> str:
    """A flat line with one bump at x = at (up if height > 0, a dip if height < 0), as in fig 1-4."""
    w = 10 if height > 0 else 19
    peak = base - height
    if height > 0:
        bump = (f"C{at + 4},{base} {at + 5},{peak} {at + 8},{peak} "
                f"C{at + 11},{peak} {at + 13},{base} {at + 2 * w},{base}")
    else:
        bump = (f"C{at + 8},{base} {at + 8},{peak} {at + 18},{peak} "
                f"C{at + 28},{peak} {at + 30},{base} {at + 2 * w},{base}")
    return ('<g fill="none" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="M{x0},{base} H{at} M{at + 2 * w},{base} H{x1}" stroke="{st.TEXT}"/>'
            f'<path d="M{at},{base} {bump}" stroke="{colour}"/></g>')


def build() -> str:
    n = numbers()
    here, there = n["here"], n["there"]
    g = st.Grid(16, 44)
    body = [st.text(16, 28, "Points the mouse expects", st.SIZE_PANEL, st.TEXT, 600)]

    # the MID value map on the fixed scale, faded to a backdrop; the two squares of the sum
    # are outlined and get big dark numbers, the rest keep small numbers as context
    fills = {c: faded(st.value_fill(v, HEAT_MIN, HEAT_MAX)) for c, v in n["values"].items()}
    body.append(g.draw(fills=fills))
    for c, v in n["values"].items():
        if c in (here, there):
            x, y, w, h = g.rect(c)
            body.append(f'<rect x="{x + 1}" y="{y + 1}" width="{w - 2}" height="{h - 2}" fill="none" '
                        f'stroke="{st.TEXT}" stroke-width="2"/>')
            cx, cy = g.centre(c)
            body.append(st.text(cx, cy + NUM_DY, st.num(v), 19, st.TEXT, 700, "middle"))
        else:
            body.append(g.number(c, st.num(v), st.TEXT, st.SIZE_SMALL, 400))

    # the move right (solid) and, for contrast, the move down into the cliff (dashed); both
    # start under the mouse in the lower half of the cell, so they stay clear of the numbers
    cx, cy = g.centre(here)
    mx, my = cx + MOUSE_DX, cy + MOUSE_DY
    edge = g.rect(n["down_to"])[1]
    body.append(st.run_path([(mx, my), (mx, edge + FALL_DEPTH)], end="fall", **st.ALT_ROUTE))
    body.append(st.run_path([(mx, my), (g.centre(there)[0] + 8, my)], width=3.5, end="arrow"))
    body.append(st.mouse(mx, my, 36, "right"))

    # the two worked sums: the move right level with the top of the map, the fall with the bottom
    sx = 348
    rows = [(72, "Move right", "better than expected", st.ACCENT,
             [st.num(n["step"]), "+", st.num(n["v_there"]), "\u2212", st.num(n["v_here"]), "="],
             st.num(n["adv_move"], plus=True), {0: "move", 2: "expects now", 4: "expected", 6: "advantage"},
             [15] * 6),
            (178, "Move down", "worse than expected", st.HIGHLIGHT,
             [st.num(n["fall"]), "\u2212", st.num(n["v_here"]), "="],
             st.num(n["adv_down"]), {0: "fall", 2: "expected", 4: "advantage"}, [15] * 4)]
    for y, move, verdict, colour, terms, result, notes, gaps in rows:
        w = st.text_width(move + " ", st.SIZE_KEY, 600)
        body.append(st.text(sx, y, move, st.SIZE_KEY, st.TEXT, 600))
        body.append(st.text(sx + w + 4, y, verdict, st.SIZE_KEY, colour, 600))
        body += sum_line(sx, y + 38, terms, result, colour, notes, gaps)

    # schematic dopamine traces, drawn like figure 1-4, level with the two sums
    tx0, tx1 = 650, 748
    body.append(f'<line x1="640" y1="44" x2="640" y2="{44 + st.GRID_H}" stroke="{st.DIVIDER}"/>')
    body.append(st.text(tx1, 28, "Like dopamine", st.SIZE_PANEL, st.TEXT, 600, "end"))
    body.append(st.pill(tx0 + 9, 60, "schematic"))
    body.append(trace(tx0, tx1, 128, 688, 40, st.ACCENT))
    body.append(st.text(710, 102, "burst", st.SIZE_SMALL, st.ACCENT))
    body.append(trace(tx0, tx1, 204, 680, -22, st.HIGHLIGHT))
    body.append(st.text(698, 246, "dip", st.SIZE_SMALL, st.HIGHLIGHT, 400, "middle"))

    desc = (f"The value map from the figure before, faded, with two squares outlined. The mouse is on "
            f"the short route, right above the cliff, where it expects {st.num(n['v_here'])} points. "
            f"A move right, along the short route, costs {st.num(-n['step'])} point and lands where it "
            f"expects {st.num(n['v_there'])}: "
            f"{st.num(n['step'])} + {st.num(n['v_there'])} − {st.num(n['v_here'])} = "
            f"{st.num(n['adv_move'], plus=True)}, better than expected. A move down is a fall: "
            f"{st.num(n['fall'])} − {st.num(n['v_here'])} = {st.num(n['adv_down'])}, worse than "
            f"expected. Beside them, a schematic dopamine trace: a burst for better than expected, "
            f"a dip for worse.")
    return st.document(st.WIDTH, HEIGHT, "Better than expected", desc, body)


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    print(f"wrote {OUT}\nrenders in {SCRATCH}")


if __name__ == "__main__":
    main()
