"""Figure 3-RL-06: one learning step. One surprise feeds two updates at the same time.

Left: the grid, the short route's squares tinted as in figure 03 (no route line: figure 02
draws the long route as a grey dashed line, and the long route is not in this figure). The
mouse sits on square (2, 2), right above the cliff, and makes one move right to (2, 3), the
only line drawn. Middle: that move did +10 better than expected (-1 + 73 - 62, as in figure
05). Right: the same +10 goes, by two arrows, to both parts at once (card titles use the
page's words):
  The arrows choose (actor): right goes from 85% to 88%, each other move 5% to 4%.
  The numbers judge (critic): 62 + a tenth of 10 = 63, a tenth of the way toward
  what happened (-1 + 73 = 72).

Every number comes from make_fig_3_rl_toy.py, by import:
  advantage_example()      the square, the move, where it lands, -1, 73, 62 and the +10
  learning_step_example()  probabilities before, and after one step at the largest step size
                           inside the 20% cap (new_probabilities_at_cap); the critic's step
                           size (0.1), its guess before (62), after (63) and target (72)
  route_walk("edge")       the short route's squares; PLAIN_ROUTE_NAMES its name

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_06_learning_step.py
Writes whitepaper/graphics/fig-3-rl-06-learning-step.svg and PNG checks (760 and 380 px
wide) in the scratch folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-06-learning-step.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()

VMIN, VMAX = 0, 100              # fixed heat scale shared by every RL figure
TENTH = {0.1: "a tenth"}         # the critic's step size, in words
ROUTE_TINT = st.ACCENT_TINT      # the short route's squares, as in figure 03

# ---------------------------------------------------------------- numbers
AX = toy.advantage_example()
EX = toy.learning_step_example()
SQ, MOVE, LANDS = AX["square"], AX["move"], AX["lands_on"]   # (2, 2), "right", (2, 3)
STEP_PTS, V_THERE = AX["step_points"], AX["value_there"]     # -1, 73.13
ADV = EX["advantage"]                                        # +10.30
STEP_SIZE = EX["largest_step_size_inside_cap"]               # 0.1251
BEFORE = EX["old_probabilities"]                             # right 85%, others 5%
AFTER = EX["new_probabilities_at_cap"]                       # right 88%, others 4%
V_OLD, V_NEW, V_TARGET = EX["critic_old"], EX["critic_new"], EX["critic_target"]
CRITIC_STEP = EX["critic_step_size"]                         # 0.1
OTHERS = [m for m in toy.MOVES if m != MOVE]
ROUTE = toy.route_walk("edge").cells                         # the short route
ROUTE_NAME = toy.PLAIN_ROUTE_NAMES["edge"]                   # "the short route"
V_MID = toy.values(toy.MID)                                  # the value map of figures 04 and 05

# the story: the square is on the short route, right above the cliff; the move runs along it
assert SQ == toy.EXAMPLE_SQUARE and MOVE == toy.EXAMPLE_MOVE == "right"
assert SQ[0] == toy.ROUTES["edge"] and (SQ[0] + 1, SQ[1]) in toy.CLIFF
assert SQ in ROUTE and LANDS in ROUTE and LANDS == (SQ[0], SQ[1] + 1)
# the actor: one step at the largest step size inside the 20% cap
assert round(STEP_SIZE, 4) == 0.1251, STEP_SIZE
assert AFTER == toy.softmax_step(BEFORE, MOVE, ADV, STEP_SIZE)
assert all(abs(r - 1) <= toy.CAP + 1e-9 for r in toy.cap_ratios(BEFORE, AFTER).values())
assert round(100 * BEFORE[MOVE]) == 85 and round(100 * AFTER[MOVE]) == 88
assert len({round(AFTER[m], 12) for m in OTHERS}) == 1 and len({round(BEFORE[m], 12) for m in OTHERS}) == 1
assert round(100 * BEFORE[OTHERS[0]]) == 5 and round(100 * AFTER[OTHERS[0]]) == 4
# the critic, and the surprise that feeds both
assert round(V_OLD) == 62 and round(V_NEW) == 63 and round(V_TARGET) == 72 and round(ADV) == 10
assert abs(EX["critic_surprise"] - ADV) < 1e-12 and abs(AX["advantage"] - ADV) < 1e-12
assert CRITIC_STEP in TENTH
# every sum shown adds up in its rounded form
assert STEP_PTS + round(V_THERE) - round(V_OLD) == round(ADV)            # -1 + 73 - 62 = +10
assert STEP_PTS + round(V_THERE) == round(V_TARGET)                      # -1 + 73 = 72
assert round(V_OLD) + round(CRITIC_STEP * round(ADV)) == round(V_NEW)    # 62 + 1 = 63
assert round(V_MID[SQ]) == round(V_OLD) and round(V_MID[LANDS]) == round(V_THERE)

# ---------------------------------------------------------------- layout
HEIGHT = 346
CARD_X, CARD_W, CARD_H = 500, st.WIDTH - 16 - 500, 154
ACTOR_Y, CRITIC_Y = 12, 180                    # card tops
MID_Y = (ACTOR_Y + CRITIC_Y + CARD_H) / 2      # vertical centre of the figure's right part
BOX_X, BOX_W, BOX_H = 352, 118, 124
GX, GY = 16, MID_Y - st.GRID_H / 2 + 12        # grid top-left
ZOOM = 1.25                                    # close-up scale of one square
SIDE = st.CELL * ZOOM
PIC_DY = 44                                    # card top to close-up top
PIC_L, PIC_R = CARD_X + 64, CARD_X + 184       # close-up centres (before, after)


def ring(x, y, w, h, width=2.5):
    """The dark outline that marks square (2, 2), as in figure 05."""
    i = width / 2
    return (f'<rect x="{st.fmt(x + i)}" y="{st.fmt(y + i)}" width="{st.fmt(w - width)}" '
            f'height="{st.fmt(h - width)}" fill="none" stroke="{st.TEXT}" stroke-width="{width}"/>')


def change_arrow(cy):
    """Grey 'becomes' arrow between the before and after pictures in a card."""
    x0, x1 = PIC_L + SIDE / 2 + 8, PIC_R - SIDE / 2 - 8
    return st.run_path([(x0, cy), (x1, cy)], colour=st.MUTED, width=2.5, start_dot=False, end="arrow")


def actor_closeup(cx, cy, probs):
    """Square (2, 2) up close: the style's policy arrows, scaled as one piece."""
    h = SIDE / 2
    return "\n".join([
        f'<rect x="{st.fmt(cx - h)}" y="{st.fmt(cy - h)}" width="{st.fmt(SIDE)}" '
        f'height="{st.fmt(SIDE)}" fill="{st.WHITE}"/>',
        f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)}) scale({ZOOM})">'
        + st.policy_arrows(0, 0, probs) + "</g>",
        ring(cx - h, cy - h, SIDE, SIDE),
        st.text(cx, cy + h + 20, f"{MOVE} {toy.percent(probs[MOVE])}", st.SIZE_KEY, st.ACCENT, 700, "middle"),
        st.text(cx, cy + h + 37, f"others {toy.percent(probs[OTHERS[0]])} each",
                st.SIZE_SMALL, st.MUTED, 400, "middle"),
    ])


def critic_tile(cx, cy, v):
    """Square (2, 2) of the value map up close, on the fixed heat scale."""
    h = SIDE / 2
    return "\n".join([
        f'<rect x="{st.fmt(cx - h)}" y="{st.fmt(cy - h)}" width="{st.fmt(SIDE)}" '
        f'height="{st.fmt(SIDE)}" fill="{st.value_fill(v, VMIN, VMAX)}"/>',
        ring(cx - h, cy - h, SIDE, SIDE),
        st.text(cx, cy + 0.35 * st.SIZE_BIG, st.num(v), st.SIZE_BIG, st.value_ink(v, VMIN, VMAX), 700, "middle"),
    ])


def card(y, plain, term):
    """A card titled in the page's words: 'The arrows choose (actor)', the term in the accent."""
    title = f'{plain} (<tspan fill="{st.ACCENT}" font-weight="700">{term}</tspan>)'
    return [st.box(CARD_X, y, CARD_W, CARD_H, "plain"),
            st.text(CARD_X + 14, y + 26, title, st.SIZE_PANEL, st.TEXT, 600, escape=False)]


def the_move():
    """The grid: the short route's squares tinted (as in figures 03 and 07), the mouse on (2, 2)
    above the cliff, and its one move right. No route line: figure 02 draws the long route as a
    grey dashed line, and the one move should be the only line here."""
    g = st.Grid(GX, GY)
    (cx, cy), (tx, _) = g.centre(SQ), g.centre(LANDS)
    return [
        st.text(GX, GY - 14, f"One move along {ROUTE_NAME}", st.SIZE_PANEL, st.TEXT, 600),
        g.draw(fills={c: ROUTE_TINT for c in ROUTE}),
        ring(*g.rect(SQ)),
        st.mouse(cx - 7, cy, 36, "right"),
        st.run_path([(cx + 13, cy), (tx + 4, cy)], width=4, start_dot=False, end="arrow"),
    ]


def surprise_box():
    """One box, one number: the surprise that feeds both learners."""
    x, cx, y = BOX_X, BOX_X + BOX_W / 2, MID_Y - BOX_H / 2
    sum_shown = f"{st.num(STEP_PTS)} + {st.num(V_THERE)} − {st.num(V_OLD)}"   # as in figure 05
    return [
        st.box(x, y, BOX_W, BOX_H, "accent"),
        st.text(cx, y + 26, sum_shown, st.SIZE_SMALL, st.MUTED, 400, "middle"),
        st.text(cx, y + 70, st.num(ADV, plus=True), 34, st.ACCENT, 700, "middle"),
        st.text(cx, y + 94, "better than", st.SIZE_SMALL, st.ACCENT, 600, "middle"),
        st.text(cx, y + 110, "expected", st.SIZE_SMALL, st.ACCENT, 600, "middle"),
    ]


def fork():
    """Two arrows out of the one box: to the actor and to the critic."""
    x0, xs, x1 = BOX_X + BOX_W, BOX_X + BOX_W + 12, CARD_X - 1
    out = []
    for y in (ACTOR_Y + PIC_DY + SIDE / 2, CRITIC_Y + PIC_DY + SIDE / 2):
        out.append(st.run_path([(x0, MID_Y), (xs, MID_Y), (xs, y), (x1, y)],
                               width=3, start_dot=False, end="arrow"))
    gx1 = GX + st.GRID_W
    out.append(st.run_path([(gx1 + 6, MID_Y), (BOX_X - 4, MID_Y)], colour=st.MUTED, width=2.5,
                           start_dot=False, end="arrow"))
    return out


def actor_card():
    cy = ACTOR_Y + PIC_DY + SIDE / 2
    return card(ACTOR_Y, "The arrows choose", "actor") + [
        actor_closeup(PIC_L, cy, BEFORE), actor_closeup(PIC_R, cy, AFTER), change_arrow(cy)]


def critic_card():
    cy = CRITIC_Y + PIC_DY + SIDE / 2
    cx = CARD_X + CARD_W / 2
    tenth = TENTH[CRITIC_STEP]
    line = (f'{st.num(V_OLD)} + {tenth} of <tspan fill="{st.ACCENT}" font-weight="700">'
            f'{st.num(ADV)}</tspan> = {st.num(V_NEW)}')
    return card(CRITIC_Y, "The numbers judge", "critic") + [
        critic_tile(PIC_L, cy, V_OLD), critic_tile(PIC_R, cy, V_NEW), change_arrow(cy),
        st.text(cx, cy + SIDE / 2 + 22, line, st.SIZE_KEY, st.TEXT, 600, "middle", escape=False),
        st.text(cx, cy + SIDE / 2 + 39, f"toward what happened ({st.num(V_TARGET)})",
                st.SIZE_SMALL, st.MUTED, 400, "middle"),
    ]


def build() -> str:
    body = the_move() + fork() + surprise_box() + actor_card() + critic_card()
    adv, here, there = st.num(ADV, plus=True), st.num(V_OLD), st.num(V_THERE)
    p0, p1 = toy.percent(BEFORE[MOVE]), toy.percent(AFTER[MOVE])
    o0, o1 = toy.percent(BEFORE[OTHERS[0]]), toy.percent(AFTER[OTHERS[0]])
    title = "One surprise, two updates"
    desc = (f"The mouse makes one move {MOVE} along {ROUTE_NAME}, just above the cliff, and does "
            f"{st.num(ADV)} points better than expected ({st.num(STEP_PTS)} + {there} − {here}). "
            f"That same {adv} updates both parts at once: the arrows (actor) make {MOVE} more "
            f"likely, {p0} to {p1} (each other move {o0} to {o1}), and the numbers (critic) raise "
            f"the square's guess from {here} to {st.num(V_NEW)}, {TENTH[CRITIC_STEP]} of the way "
            f"toward what happened ({st.num(V_TARGET)}).")
    return st.document(st.WIDTH, HEIGHT, title, desc, body)


def main() -> None:
    OUT.write_text(build())
    SCRATCH.mkdir(parents=True, exist_ok=True)
    print(OUT)


if __name__ == "__main__":
    main()
