"""Figure 3-RL-08: the mouse that sits (reward design).

The mouse learns whatever I pay for. Pay for the wrong thing, and staying still looks best.
Same mouse, 60% sure of reaching the cheese, a fall is -200, a run ends after 50 moves.
Two cases side by side with the same layout:
  Moves are free:          try -20 on average, stay still 0 every time
                           -> staying still looks best.
  Each move costs 1 point: try -26 on average, stay still -50 every time
                           -> trying looks best.
The only change between the two is the cost of a move (orange). In each case the
choice the mouse makes is the blue box; the other is grey. Wording kept plain on the
user's request (comment #30, 2026-12-14): "staying still looks best", as for the car.

Every number comes from make_fig_3_rl_toy.py: reward_design_example(), the two rule sets
REWARD_DESIGN_RULES (moves free) and STEP_COST_RULES (each move -1), and walk() along the
short route (7 moves). Draws with make_fig_3_rl_style.py.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_08_mouse_that_sits.py
Writes whitepaper/graphics/fig-3-rl-08-mouse-that-sits.svg and two check renders
(760 px and 380 px wide) into the scratch folder.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-08-mouse-that-sits.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()

# ---------------------------------------------------------------- numbers (all from the toy)
RD = toy.reward_design_example()
FREE, COST = toy.REWARD_DESIGN_RULES, toy.STEP_COST_RULES
P = RD["p_cheese"]
ROUTE = toy.route_moves(toy.ROUTES["edge"])           # the short route the mouse would try
RUN_FREE, RUN_COST = toy.walk(ROUTE, rules=FREE), toy.walk(ROUTE, rules=COST)

assert FREE._replace(step=COST.step) == COST, "only the move cost may differ between the cases"
assert RUN_FREE.outcome == RUN_COST.outcome == "cheese" and RUN_FREE.steps == RUN_COST.steps
assert RUN_COST.points == RD["step_cost_success_points"]
assert RD["second_sit"] == FREE.step * FREE.max_steps and RD["step_cost_sit"] == COST.step * COST.max_steps
assert abs(RD["second_try"] - (P * RUN_FREE.points + (1 - P) * FREE.fall)) < 1e-9
assert abs(RD["step_cost_try"] - (P * RUN_COST.points + (1 - P) * RD["step_cost_fall_mean"])) < 1e-9
# the takeaway the figure states; fails loudly if the toy changes
assert (st.num(RD["second_try"]), st.num(RD["second_sit"])) == ("−20", "0")
assert (st.num(RD["step_cost_try"]), st.num(RD["step_cost_sit"])) == ("−26", "−50")
assert RD["second_sit"] > RD["second_try"] and RD["step_cost_try"] > RD["step_cost_sit"]

PCT_WIN, PCT_FALL = toy.percent(P), toy.percent(1 - P)
N_MOVES = RUN_COST.steps                                # 7 moves to the cheese
MINUS = "−"

CASES = [
    dict(title="Moves are free", tag=None, step=FREE.step, max_steps=FREE.max_steps,
         win=RUN_FREE.points, win_note=None,
         fall=FREE.fall, fall_note=None,
         tried=RD["second_try"], sat=RD["second_sit"]),
    dict(title=f"Each move costs {st.num(-COST.step)} point", tag="the only change",
         step=COST.step, max_steps=COST.max_steps,
         win=RUN_COST.points, win_note=f"{st.num(COST.cheese)} {MINUS} {N_MOVES} moves",
         fall=RD["step_cost_fall_mean"], fall_note="with the moves before it",
         tried=RD["step_cost_try"], sat=RD["step_cost_sit"]),
]

# ---------------------------------------------------------------- layout
H = 346
M, GAP = 24, 28                                         # side margin, gap between the cases
PW = (st.WIDTH - 2 * M - GAP) / 2                       # each case's width (342)
TITLE_Y = 66                                            # case titles' baseline
TRY_Y, TRY_H = 80, 118
SIT_Y, SIT_H = TRY_Y + TRY_H + 12, 88
VERDICT_Y = SIT_Y + SIT_H + 32
HEAD = 36                                               # box head baseline, below the box top
ROW1, ROW2 = 72, 104                                    # row baselines, below the box top
BIG = 30                                                # the big result numbers


def tspan(s, colour=None, weight=None):
    attrs = (f' fill="{colour}"' if colour else "") + (f' font-weight="{weight}"' if weight else "")
    return f"<tspan{attrs}>{escape(s)}</tspan>"


def choice_box(x, y, h, name, what, result_label, result, picked):
    """A rounded box: name and what it means on the left, the result big on the right.
    The choice the mouse makes is blue; the other is grey."""
    tone, ink = ("accent", st.ACCENT) if picked else ("neutral", st.TEXT)
    right = x + PW - 16
    big = st.num(result)
    return [st.box(x, y, PW, h, tone),
            st.text(x + 16, y + HEAD, name, 17, ink, 700),
            st.text(x + 16 + st.text_width(name, 17, 700) + 8, y + HEAD, what, st.SIZE_SMALL, st.MUTED),
            st.text(right, y + HEAD, big, BIG, ink, 700, "end"),
            st.text(right - st.text_width(big, BIG, 700) - 10, y + HEAD, result_label,
                    st.SIZE_SMALL, st.MUTED, 400, "end")]


def case_panel(x, c):
    """One case: title, Try box, Sit box, verdict."""
    out = []
    picks_sit = c["sat"] > c["tried"]
    changed = c["step"] != 0

    # title (the move cost is the one change, so it is orange in the second case)
    out.append(st.text(x, TITLE_Y, c["title"], 18, st.HIGHLIGHT if changed else st.TEXT, 700))
    if c["tag"]:
        out.append(st.pill(x + st.text_width(c["title"], 18, 700) + 22, TITLE_Y - 2, c["tag"]))

    # Try: the two ways it can end, then the average
    out += choice_box(x, TRY_Y, TRY_H, "Try", "for the cheese", "on average", c["tried"], not picks_sit)
    rows = [(ROW1, st.cheese(x + 29, TRY_Y + ROW1 - 5, 26), PCT_WIN, c["win"], st.ACCENT, c["win_note"]),
            (ROW2, st.fall_marker(x + 29, TRY_Y + ROW2 - 5, 14), PCT_FALL, c["fall"], st.HIGHLIGHT,
             c["fall_note"])]
    for dy, icon, pct, pts, colour, note in rows:
        y = TRY_Y + dy
        out.append(icon)
        out.append(st.text(x + 50, y, pct, st.SIZE_KEY, st.TEXT, 600))
        val = st.num(pts, plus=True)
        if pts != round(pts):                           # a rounded average: say so
            val = "about " + val
        out.append(st.text(x + 90, y, val, st.SIZE_KEY, colour, 700))
        if note:
            nx = x + 90 + st.text_width(val, st.SIZE_KEY, 700) + 8
            out.append(st.text(nx, y, note, st.SIZE_SMALL, st.MUTED))

    # Stay still: the same cost every time
    out += choice_box(x, SIT_Y, SIT_H, "Stay still", "", "every time", c["sat"], picks_sit)
    y = SIT_Y + ROW1
    out.append(st.timeout_marker(x + 29, y - 5, 16))
    cost = tspan(st.num(c["step"]), st.HIGHLIGHT if changed else st.TEXT, 700)
    moves = f"{c['max_steps']} moves \u00d7 {st.num(c['step'])}"
    out.append(st.text(x + 50, y, f"{c['max_steps']} moves \u00d7 {cost}",
                       st.SIZE_KEY, st.TEXT, 600, escape=False))
    out.append(st.text(x + 50 + st.text_width(moves, st.SIZE_KEY, 600) + 8, y,
                       "until time runs out", st.SIZE_SMALL, st.MUTED))

    # verdict
    word = "Staying still looks best." if picks_sit else "Trying looks best."
    won, lost = (c["sat"], c["tried"]) if picks_sit else (c["tried"], c["sat"])
    out.append(st.text(x, VERDICT_Y, word, 20, st.ACCENT, 700))
    out.append(st.text(x + st.text_width(word, 20, 700) + 8, VERDICT_Y,
                       f"{st.num(won)} beats {st.num(lost)}", st.SIZE_PANEL, st.MUTED, 600))
    return out


body = []

# the shared setup, once, above both cases
setup = (f"A mouse {PCT_WIN} sure of reaching the cheese. A fall is {st.num(FREE.fall)}. "
         f"A run ends after {FREE.max_steps} moves.")
body.append(st.mouse(M + 16, 22, 32))
body.append(st.text(M + 42, 27, setup, st.SIZE_KEY, st.TEXT))

for i, case in enumerate(CASES):
    body += case_panel(M + i * (PW + GAP), case)

TITLE = "The mouse that sits"
c1, c2 = CASES
DESC = (f"A mouse {PCT_WIN} sure of reaching the cheese; a fall is {st.num(FREE.fall)}; a run ends "
        f"after {FREE.max_steps} moves. Moves are free: trying scores {st.num(c1['tried'])} on average "
        f"({PCT_WIN} {st.num(c1['win'], plus=True)}, {PCT_FALL} {st.num(c1['fall'])}) and staying still "
        f"until time runs out scores {st.num(c1['sat'])}, so staying still looks best. Each move costs "
        f"{st.num(-COST.step)} point: trying scores {st.num(c2['tried'])} on average ({PCT_WIN} "
        f"{st.num(c2['win'], plus=True)} after {N_MOVES} moves, {PCT_FALL} about {st.num(c2['fall'])} "
        f"with the moves before the fall) and staying still scores {c2['max_steps']} moves times "
        f"{st.num(c2['step'])} = {st.num(c2['sat'])}, so trying looks best.")


def main() -> None:
    OUT.write_text(st.document(st.WIDTH, H, TITLE, DESC, body), encoding="utf-8")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    print(OUT)


if __name__ == "__main__":
    main()
