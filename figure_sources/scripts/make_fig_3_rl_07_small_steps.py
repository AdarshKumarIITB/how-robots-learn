"""Figure 3-RL-07: why the mouse takes small steps.

The takeaway: the mouse learns from its own next runs. One big step toward a few lucky runs
makes its next runs mostly falls, so its next lesson comes from falls and it has to climb back.
PPO's small step barely changes the next runs, and those fresh runs push the bad move back down.

Read left to right as one round of learning: practise, update the arrows, practise again.
  Left: halfway through practice (1 random move in 5). A few lucky runs turned back once at the
    ringed square, right above the cliff, and still scored 91, better than the 40 expected; one
    such run is drawn. The round's 100 runs, one dot each: 74 cheese, 26 falls. At the bottom,
    a note: it learns from its own runs, so a bad update also changes its next runs, and with
    them its next lesson.
  A fork to two cards, one per way of updating the arrows at that square (close-ups as in
  figure 06, with the cliff's edge under them):
    One big step toward the lucky runs: "turn back" 5% -> 85% (x17 in one round). Its next 100
      runs: 25 cheese, 71 falls, 4 out of time. It walks back and forth above the cliff; few
      runs reach the cheese to show it the way, so it has to climb back (on big problems it
      may never).
    Small steps (PPO): the objective gives no extra credit for making this move more than
      20% more likely. The small update shown takes it from 5% to 6%. The rounded outcomes per
      100 runs are 74 cheese, 26 falls. Turning back has an advantage of about -11.
  A fresh critic (2026-12-14) found a "fixed set of examples" contrast confusing, so the note
  states only the own-runs point.

Why this picture (research, 2026-12-14): the Hugging Face course and Jonathan Hui draw a hiker
on a ridge whose big step goes "off the cliff"; Spinning Up and Achiam's lecture slides speak of
"performance collapse". A cliff in the learning landscape would be a second cliff next to the
toy's real one, so the figure stays in the toy: here the big step literally sends the mouse over
its own cliff. The reason that is special to practice (CMU 10-703 slides: "Bad policy -> data
collected under bad policy ... in Supervised Learning, data does not depend on neural network
weights") is drawn as the loop practise -> update -> practise again.

Every number comes from make_fig_3_rl_toy.py, by import:
  big_jump_example()   MID and BIG_JUMP from the start with the time-out (cheese, fall and
                       time-out shares), turn back 5% / 85%, the x17, the cap's 6%, lucky run (91)
  values(MID)          the average from the start (40)
  with_time_out()      the runs after one capped round: MID with (2, 2) = up 5%, right 84%,
                       down 5%, left 6% (falls 0.2618 against MID's 0.2608)
  advantages()         turning back at (2, 2) after the capped round: -11
  CAP                  PPO's 20% (x1.2 at most)
The shares are exact (with the 50-step time-out), shown as whole runs out of 100.
Honesty: in this tiny toy, even after the big jump the next runs still say "right" at that
square is far better than expected (advantages(BIG_JUMP, (2, 2))), so the toy mouse would climb
back over later rounds. The figure says "it has to climb back", never that it cannot.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_07_small_steps.py [scratch_dir]
Writes graphics/fig-3-rl-07-small-steps.svg and, in scratch_dir, PNG checks at 760 and 380 px.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fig_3_rl_style as st  # noqa: E402
import make_fig_3_rl_toy as toy  # noqa: E402

NAME = "fig-3-rl-07-small-steps.svg"
OUT = st.output_dir() / NAME
SCRATCH = st.output_dir()
TIME_OUT_GREY = st.EDGE          # dots for runs that ran out of time

# ---------------------------------------------------------------- numbers
JUMP = toy.big_jump_example()
SQ, TURN, ON = JUMP["square"], toy.BIG_JUMP_MOVE, toy.EXAMPLE_MOVE     # (2, 2), left, right
MID, BIG = JUMP["MID"], JUMP["BIG_JUMP"]
P_MID, P_JUMP, P_CAP = JUMP["turn_back_mid"], JUMP["turn_back_jump"], JUMP["turn_back_cap_high"]
LUCKY = JUMP["lucky_run"]
AVERAGE = toy.values(toy.MID)[toy.START]                    # 40: MID's average from the start
ROUTE = toy.route_walk("edge").cells                        # the short route
RANDOM_RATE = toy.POLICY_SETTINGS["MID"][1]                 # 1 move in 5


def capped_policy():
    """MID after one round with PPO toward the lucky runs: turn back 5% -> 6% (the cap),
    the 1 point taken from the route move (right 85% -> 84%); up and down stay 5%."""
    pol = {s: dict(p) for s, p in toy.MID.items()}
    old = toy.MID[SQ]
    new = dict(old)
    new[TURN] = P_CAP
    new[ON] = old[ON] - (P_CAP - old[TURN])
    pol[SQ] = new
    return pol


CAPPED = capped_policy()
AFTER_CAP = toy.with_time_out(CAPPED)
ADV_AFTER_CAP = toy.advantages(CAPPED, SQ)[TURN]            # -11: worse than expected


def hundred(shares: dict) -> dict:
    """Shares of 100 runs as whole runs that add up to 100 (largest remainder)."""
    raw = {k: 100 * v for k, v in shares.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:100 - sum(out.values())]:
        out[k] += 1
    return out


def outcome_runs(res: dict) -> dict:
    return hundred({k: res[k] for k in ("cheese", "time-out", "fall")})


RUNS_MID, RUNS_BIG, RUNS_CAP = outcome_runs(MID), outcome_runs(BIG), outcome_runs(AFTER_CAP)

# the story and the numbers it shows, checked
assert SQ == toy.EXAMPLE_SQUARE and (SQ[0] + 1, SQ[1]) in toy.CLIFF and SQ in ROUTE
assert TURN == "left" and ON == "right"
assert round(1 / RANDOM_RATE) == 5
assert RUNS_MID == {"cheese": 74, "time-out": 0, "fall": 26}
assert RUNS_BIG == {"cheese": 25, "time-out": 4, "fall": 71}
assert RUNS_CAP == {"cheese": 74, "time-out": 0, "fall": 26}
assert abs(AFTER_CAP["fall"] - 0.2618) < 5e-4 and abs(MID["fall"] - 0.2608) < 5e-4
assert round(100 * P_MID) == 5 and round(100 * P_JUMP) == 85 and round(100 * P_CAP) == 6
assert round(JUMP["jump_ratio"]) == 17 and abs(P_CAP / P_MID - (1 + toy.CAP)) < 1e-9
assert abs(sum(CAPPED[SQ].values()) - 1) < 1e-12
assert all(1 - toy.CAP - 1e-9 <= r <= 1 + toy.CAP + 1e-9
           for r in toy.cap_ratios(toy.MID[SQ], CAPPED[SQ]).values())        # inside the cap
assert [round(100 * CAPPED[SQ][m]) for m in toy.MOVES] == [5, 84, 5, 6]
assert round(ADV_AFTER_CAP) == -11 and round(toy.advantages(toy.MID, SQ)[TURN]) == -11
assert LUCKY.outcome == "cheese" and LUCKY.points == 91 and round(AVERAGE) == 40
assert LUCKY.moves.count(TURN) == 1 and LUCKY.cells[LUCKY.moves.index(TURN)] == SQ
# honesty: the toy mouse could climb back; the figure never says it cannot
assert toy.advantages(toy.BIG_JUMP, SQ)[ON] > 100

# ---------------------------------------------------------------- the figure's words
# Card A: one big step. Card B: small steps (PPO). Each card: title, muted lines, the
# pictures row, two lines under the close-ups, then its lines of text.
A_TITLE, B_TITLE = "One big step toward the lucky runs", "Small steps (PPO)"
A_SUB = []
B_SUB = ["No extra credit for making this move more",
         f"than {round(100 * toy.CAP)}% more likely."]
A_STEP = f"×{round(JUMP['jump_ratio'])} in one round"
B_STEP = f"×{1 + toy.CAP:.1f} here"
A_LINES = ["It walks back and forth above the cliff. Few runs now",
           "reach the cheese to show it the way, so it has to climb",
           "back (on big problems it may never)."]
B_LINES = ["These runs show turning back is worse than expected",
           f"({st.num(ADV_AFTER_CAP)}), so the next small step pushes it back down."]
NOTE = ['<tspan font-weight="700">It learns from its own runs.</tspan> So a bad',
        "update also changes its next runs, and with",
        "them its next lesson."]

# ---------------------------------------------------------------- layout
HEAD_Y, SUB_Y = 22, 41           # column headers and the left one's muted line
GX, GY = 16, 56                  # grid top-left
CARD_X = 344
CARD_W = st.WIDTH - 16 - CARD_X
PAD = 14                         # card padding
GAP = 12                         # between the two cards
GLYPH_L, GLYPH_R = CARD_X + 54, CARD_X + 140      # close-up centres (before, after)
DOTS_X = CARD_X + 202                              # left edge of a card's 100 dots
DOT_PITCH, DOT_R = 9, 3.5
WAFFLE = 10 * DOT_PITCH
LEAD = 18                                          # line spacing of small text
CONNECT = 3                                        # width of the grey flow arrows


def row_centre(y, n_sub):
    """Centre of a card's pictures row (close-ups and dots)."""
    return y + 40 + LEAD * n_sub + 45


def card_height(n_sub, n_lines):
    return row_centre(0, n_sub) + 100 + LEAD * (n_lines - 1) + 16


CARD_A = GY
CARD_B = CARD_A + card_height(len(A_SUB), len(A_LINES)) + GAP
HEIGHT = CARD_B + card_height(len(B_SUB), len(B_LINES)) + 8


def ring(x, y, w, h, width=2.5):
    """The dark outline that marks square (2, 2), as in figures 05 and 06."""
    i = width / 2
    return (f'<rect x="{st.fmt(x + i)}" y="{st.fmt(y + i)}" width="{st.fmt(w - width)}" '
            f'height="{st.fmt(h - width)}" fill="none" stroke="{st.TEXT}" stroke-width="{width}"/>')


def dots(x, y, runs: dict) -> str:
    """100 runs as a 10 x 10 block of dots: cheese (blue) on top, falls (orange) at the bottom."""
    colours = ([st.ACCENT] * runs["cheese"] + [TIME_OUT_GREY] * runs["time-out"]
               + [st.HIGHLIGHT] * runs["fall"])
    out = []
    for i, c in enumerate(colours):
        r, k = divmod(i, 10)
        out.append(f'<circle cx="{st.fmt(x + (k + 0.5) * DOT_PITCH)}" '
                   f'cy="{st.fmt(y + (r + 0.5) * DOT_PITCH)}" r="{DOT_R}" fill="{c}"/>')
    return "<g>" + "".join(out) + "</g>"


def counts(x, y, runs: dict, note: str | None = None) -> list:
    """The falls as a big number; the cheese, any runs out of time and a note under it."""
    n = str(runs["fall"])
    out = [st.text(x, y, n, st.SIZE_BIG, st.HIGHLIGHT, 700),
           st.text(x + st.text_width(n, st.SIZE_BIG, 700) + 5, y, "fall", st.SIZE_KEY, st.HIGHLIGHT, 600),
           st.text(x, y + 21, f'{runs["cheese"]} cheese', st.SIZE_SMALL, st.ACCENT, 600)]
    extra = ([f'{runs["time-out"]} out of time'] if runs["time-out"] else []) + ([note] if note else [])
    out += [st.text(x, y + 38 + i * 17, line, st.SIZE_SMALL, st.MUTED) for i, line in enumerate(extra)]
    return out


def lucky_path(g: st.Grid) -> str:
    """The lucky run: up, right along the short route, one hairpin back at the ringed square, a
    second hairpin, then on to the cheese. Three lanes in row 2, rounded turns."""
    (x0, y0), (x2, y2), (x5, _) = (g.centre(c) for c in (toy.START, SQ, (2, 5)))
    xb = g.centre((2, 1))[0] - 4
    gap = 12
    r = gap / 2
    hi, mid, lo = y2 - gap, y2, y2 + gap
    xt = x2 + 10                                             # where it turns back
    d = (f"M{st.fmt(x0)},{st.fmt(y0)} V{st.fmt(hi + r)} "
         f"A{r},{r} 0 0 1 {st.fmt(x0 + r)},{st.fmt(hi)} H{st.fmt(xt)} "
         f"A{r},{r} 0 0 1 {st.fmt(xt)},{st.fmt(mid)} H{st.fmt(xb)} "
         f"A{r},{r} 0 0 0 {st.fmt(xb)},{st.fmt(lo)} H{st.fmt(x5 - r)} "
         f"A{r},{r} 0 0 1 {st.fmt(x5)},{st.fmt(lo + r)}")
    line = (f'<g fill="none" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{d}" stroke="{st.WHITE}" stroke-width="6"/>'
            f'<path d="{d}" stroke="{st.ACCENT}" stroke-width="3"/></g>')
    _, cy = g.centre(toy.CHEESE)
    return line + st.run_path([(x5, lo + r), (x5, cy)], width=3, start_dot=False, end="cheese", trim=14)


def practise_now() -> list:
    """Left column: halfway through practice, the lucky run, the batch of 100 runs."""
    g = st.Grid(GX, GY)
    out = [st.text(GX, HEAD_Y, "Practise", st.SIZE_PANEL, st.TEXT, 600),
           st.text(GX, SUB_Y, f"halfway through, 1 move in {round(1 / RANDOM_RATE)} still random",
                   st.SIZE_SMALL, st.MUTED),
           g.draw(), ring(*g.rect(SQ)), lucky_path(g), g.mouse(toy.START)]
    # the lucky runs' note, in the empty top rows, with a leader to the ringed square
    tx, ty = GX + 12, GY + 30
    out += [st.text(tx, ty, "A few lucky runs turned back here once", st.SIZE_SMALL, st.TEXT, 600),
            st.text(tx, ty + LEAD, f"and still scored {LUCKY.points}, better than the "
                    f"{round(AVERAGE)} expected", st.SIZE_SMALL, st.TEXT)]
    cx, cy = g.centre(SQ)
    out.append(f'<line x1="{st.fmt(cx)}" y1="{st.fmt(ty + 26)}" x2="{st.fmt(cx)}" '
               f'y2="{st.fmt(cy - st.CELL / 2)}" stroke="{st.MUTED}" stroke-width="1"/>')
    # this round's 100 runs
    wy, wx = GY + st.GRID_H + 24, GX + 56
    out += [dots(wx, wy, RUNS_MID),
            st.text(wx + WAFFLE + 16, wy + 14, "per 100 runs,", st.SIZE_SMALL, st.MUTED),
            st.text(wx + WAFFLE + 16, wy + 31, "rounded", st.SIZE_SMALL, st.MUTED)]
    out += counts(wx + WAFFLE + 16, wy + 64, RUNS_MID)
    return out


def own_runs_note() -> list:
    """Bottom left: the reason a big step hurts more in practice."""
    h = LEAD * (len(NOTE) - 1) + 2 * 22
    y0 = HEIGHT - 8 - h
    out = [st.box(GX, y0, st.GRID_W, h, "neutral")]
    out += [st.text(GX + PAD, y0 + 27 + i * LEAD, line, st.SIZE_SMALL, st.TEXT, escape=False)
            for i, line in enumerate(NOTE)]
    return out


def closeup(cx, cy, probs, colour=st.ACCENT) -> str:
    """Square (2, 2) up close, with the cliff's edge below it."""
    h = st.CELL / 2
    arrows = st.policy_arrows(cx, cy, probs)
    if colour != st.ACCENT:
        arrows = arrows.replace(f'"{st.ACCENT}"', f'"{colour}"')
    return "".join([
        f'<rect x="{st.fmt(cx - h)}" y="{st.fmt(cy - h)}" width="{st.CELL}" height="{st.CELL}" '
        f'fill="{st.WHITE}"/>',
        st.cliff(cx - h, cy + h, st.CELL, 10, None),
        arrows, ring(cx - h, cy - h, st.CELL, st.CELL)])


def becomes(x0, x1, y):
    return st.run_path([(x0, y), (x1, y)], colour=st.MUTED, width=CONNECT, start_dot=False, end="arrow")


def card(y, title, sub, after, colour, step_note, runs, lines, note=None) -> list:
    cy = row_centre(y, len(sub))
    h = st.CELL / 2
    before = toy.MID[SQ]
    out = [st.box(CARD_X, y, CARD_W, card_height(len(sub), len(lines)), "plain"),
           st.text(CARD_X + PAD, y + 26, title, st.SIZE_PANEL, colour, 700)]
    out += [st.text(CARD_X + PAD, y + 46 + i * LEAD, line, st.SIZE_SMALL, st.MUTED)
            for i, line in enumerate(sub)]
    out += [closeup(GLYPH_L, cy, before), closeup(GLYPH_R, cy, after, colour),
            becomes(GLYPH_L + h + 8, GLYPH_R - h - 8, cy),
            becomes(GLYPH_R + h + 10, DOTS_X - 12, cy)]
    ly = cy + 54
    out += [st.text(GLYPH_L, ly, f"turn back {toy.percent(before[TURN])}", st.SIZE_SMALL, st.TEXT, 600, "middle"),
            st.text(GLYPH_R, ly, toy.percent(after[TURN]), st.SIZE_KEY, colour, 700, "middle"),
            st.text(GLYPH_R, ly + LEAD, step_note, st.SIZE_SMALL, colour, 600, "middle")]
    out += [dots(DOTS_X, cy - WAFFLE / 2, runs)]
    out += counts(DOTS_X + WAFFLE + 12, cy - 12, runs, note)
    out += [st.text(CARD_X + PAD, cy + 100 + i * LEAD, line, st.SIZE_SMALL, st.TEXT, escape=False)
            for i, line in enumerate(lines)]
    return out


def headers() -> list:
    return [st.text(CARD_X + PAD, HEAD_Y, "Update the arrows", st.SIZE_PANEL, st.TEXT, 600),
            st.text(DOTS_X, HEAD_Y, "Practise again", st.SIZE_PANEL, st.TEXT, 600)]


def fork() -> list:
    """From the ringed square's row to both cards: the two ways to update."""
    g = st.Grid(GX, GY)
    _, cy = g.centre(SQ)
    x0, xs = GX + st.GRID_W + 1, CARD_X - 8
    return [st.run_path([(x0, cy), (xs, cy), (xs, y), (CARD_X - 1, y)], colour=st.MUTED,
                        width=CONNECT, start_dot=False, end="arrow")
            for y in (row_centre(CARD_A, len(A_SUB)), row_centre(CARD_B, len(B_SUB)))]


def build() -> str:
    body = practise_now() + own_runs_note() + headers() + fork()
    body += card(CARD_A, A_TITLE, A_SUB, toy.BIG_JUMP[SQ], st.HIGHLIGHT, A_STEP, RUNS_BIG, A_LINES)
    body += card(CARD_B, B_TITLE, B_SUB, CAPPED[SQ], st.ACCENT, B_STEP, RUNS_CAP, B_LINES,
                 note="about the same")
    title = "Why the mouse takes small steps"
    desc = (f"The mouse practises, updates its arrows and practises again. With 1 random move "
            f"in {round(1 / RANDOM_RATE)}, about {RUNS_MID['cheese']} in 100 reach the cheese and "
            f"{RUNS_MID['fall']} fall. A lucky run scores {LUCKY.points} against the {round(AVERAGE)} "
            f"expected from the start. The big update makes turning back {toy.percent(P_JUMP)} "
            f"likely, up from {toy.percent(P_MID)}. About {RUNS_BIG['fall']} in 100 fall, "
            f"{RUNS_BIG['cheese']} reach the cheese and {RUNS_BIG['time-out']} run out of time. "
            f"PPO gives no extra credit for making this move more than {round(100 * toy.CAP)}% more likely. "
            f"The small update takes it to {toy.percent(P_CAP)}. About {RUNS_CAP['fall']} in 100 "
            f"still fall. Turning back is {round(abs(ADV_AFTER_CAP))} points worse than expected.")
    return st.document(st.WIDTH, HEIGHT, title, desc, body)


def main() -> None:
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRATCH
    OUT.write_text(build(), encoding="utf-8")
    scratch.mkdir(parents=True, exist_ok=True)
    print(OUT)


if __name__ == "__main__":
    main()
