"""Figure 5-practice-01: why not practise everything? The practice world.

One takeaway: in my game the practice world was the real world, so what the car learned held.
A real robot practises in a simulator, which is only a stand-in for the world, and it learns the
simulator's mistakes too.

Shape, read top to bottom:
  1. A two-by-two grid. Columns: where it practises, where it has to work.
     Row "My game" (blue): one box across both columns, "The game" = "The same game".
     Row "A real robot": two boxes, "A simulator, a stand-in for the world" and "The real world",
     with a "not equal" sign between them. Below the boxes, six categories show what is hard
     to simulate well.
  2. The proof, under a divider: OpenAI's robot hand turning a block (2018), turns in a row
     per trial, median: 50 in the simulator, 13 on the real hand.
Cut on purpose (the text can carry them): the usual fix (practise in many randomly varied
simulators), my game's random cones, wet patch and grip, and the hand's run with no variation.

Sources (research notes: whitepaper/research/section-5-beyond-the-game/
01-simulators-and-the-sim-to-real-gap.md, "the notes" below):
  - 50 and 13: OpenAI et al., "Learning Dexterous In-Hand Manipulation", 2018,
    https://arxiv.org/abs/1808.00177, Table 3, row "Block (state)": simulation median 50
    (mean 43.4, 100 trials), physical robot median 13 (mean 18.8, 10 trials). Each trial ends
    when the block is dropped, 50 rotations are reached or a timeout hits, hence "no test went
    past 50". The text under the table: "manipulating a block in simulation achieves a median of 50
    successes while the median on the physical setup is 13". All policies in Table 3 were trained
    with all randomizations on, so 13 is already after the usual fix (Table 4: with no
    randomizations the real-hand median was 0). Also in the notes, section C.
  - Categories and examples: the notes, "What is hard to simulate (broader list)".
  - My game: the car practised and was tested in the same game (the brief for this figure).
    No game numbers are drawn.

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_5_practice_01_simulator_gap.py [png_dir]
Writes whitepaper/graphics/fig-5-practice-01-simulator-gap.svg (760 wide). With png_dir it also
renders fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-5-practice-01-simulator-gap.svg"

# ---------------------------------------------------------------------------
# Numbers (sources in the docstring)
# ---------------------------------------------------------------------------
SIM_TURNS, REAL_TURNS, TEST_CAP = 50, 13, 50   # arXiv 1808.00177, Table 3, "Block (state)"

SIMULATION_CHALLENGES = (
    ("Contact and grip", "a slippery glass"),
    ("Robot body and motors", "joints that lag"),
    ("Sensors and lighting", "glare on a pan"),
    ("Bending and flow", "cloth and liquids"),
    ("Variety of situations", "a box with a new shape"),
    ("How people respond", "stepping aside"),
)

# ---------------------------------------------------------------------------
# Look (page palette)
# ---------------------------------------------------------------------------
TEXT, MUTED, ACCENT, HIGHLIGHT = st.TEXT, st.MUTED, st.ACCENT, st.HIGHLIGHT
DIVIDER, WHITE = st.DIVIDER, st.WHITE

# ---------------------------------------------------------------------------
# Layout (SVG units = css px at 760 wide)
# ---------------------------------------------------------------------------
W = st.WIDTH
LX = 16                               # row labels
C1, C1W = 176, 248                    # column 1: where it practises
C2, C2W = 500, 244                    # column 2: where it has to work
MID = (C1 + C1W + C2) / 2             # centre of the space between the columns
PAD = 18                              # inner padding of the boxes

Y_HEAD = 22                           # column headings
R1, RH = 40, 92                       # row 1 (my game) top; both rows' height
R2 = R1 + RH + 22                     # row 2 (a real robot) top
Y_HARD = R2 + RH + 32                 # "Hard to simulate well" heading
CHALLENGE_COL = 192                   # three columns aligned below both boxes
CHALLENGE_ROW = 46
Y_CHALLENGE = Y_HARD + 27
Y_RULE = Y_CHALLENGE + CHALLENGE_ROW + 44  # divider above the proof
Y_PROOF = Y_RULE + 36                 # proof heading
BAR_H, BAR_GAP = 26, 14
Y_BAR1 = Y_PROOF + 42                 # top of the first bar
Y_BAR2 = Y_BAR1 + BAR_H + BAR_GAP
BAR_X = C1                            # bars start under column 1
BAR_PX = 10.4                         # px per turn
Y_NOTE = Y_BAR2 + BAR_H + 26
H = Y_NOTE + 14


# ---------------------------------------------------------------------------
# Icons (small, line style)
# ---------------------------------------------------------------------------
def car(cx: float, cy: float) -> str:
    """The paper's car icon (as in the imitation figures), in blue."""
    return (f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)})">'
            f'<rect x="-15" y="-8" width="30" height="16" rx="5" fill="{ACCENT}"/>'
            f'<rect x="2" y="-6" width="6" height="12" rx="2" fill="{WHITE}" opacity="0.85"/></g>')


def robot_arm(cx: float, cy: float, colour: str = TEXT) -> str:
    """A small robot arm (base, two links, open gripper), about 32 x 30 px, centred on (cx, cy)."""
    s = f'stroke="{colour}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="none"'
    g = f'stroke="{colour}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" fill="none"'
    return (f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)})">'
            f'<path d="M -15 15 L -15 12 Q -15 9 -12 9 L -2 9 Q 1 9 1 12 L 1 15 Z" fill="{colour}"/>'
            f'<path d="M -7 9 L -9 -6 L 6 -11" {s}/>'
            f'<circle cx="-9" cy="-6" r="3.2" fill="{colour}"/>'
            f'<circle cx="6" cy="-11" r="2.6" fill="{colour}"/>'
            f'<path d="M 6 -11 L 11 -15 L 16 -13 M 6 -11 L 12 -7 L 16 -9" {g}/></g>')


def screen(x: float, y: float, colour: str = MUTED) -> str:
    """The simulator's screen, as in the imitation figures; (x, y) = top left, 24 x 21 px."""
    return (f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="24" height="16" rx="2.5" fill="none" '
            f'stroke="{colour}" stroke-width="1.8"/>'
            f'<line x1="{st.fmt(x + 12)}" y1="{st.fmt(y + 16)}" x2="{st.fmt(x + 12)}" y2="{st.fmt(y + 21)}" '
            f'stroke="{colour}" stroke-width="1.8"/>'
            f'<line x1="{st.fmt(x + 6)}" y1="{st.fmt(y + 21)}" x2="{st.fmt(x + 18)}" y2="{st.fmt(y + 21)}" '
            f'stroke="{colour}" stroke-width="1.8"/>')


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def heads() -> list[str]:
    return [st.text(C1 + C1W / 2, Y_HEAD, "Where it practises", 15, MUTED, 600, "middle"),
            st.text(C2 + C2W / 2, Y_HEAD, "Where it has to work", 15, MUTED, 600, "middle")]


def row_game() -> list[str]:
    """One box across both columns: practice and test happen in the same world."""
    cy = R1 + 36
    out = [st.text(LX, R1 + RH / 2 + 6, "My game", 17, ACCENT, 600),
           st.box(C1, R1, C2 + C2W - C1, RH, "accent")]
    for x0, w, words in ((C1, C1W, "The game"), (C2, C2W, "The same game")):
        tw = st.text_width(words, 16, 600)
        left = x0 + w / 2 - (tw + 40) / 2
        out += [car(left + 15, cy - 5), st.text(left + 40, cy, words, 16, ACCENT, 600)]
    out.append(st.text(MID, cy + 4, "=", 32, ACCENT, 600, "middle"))
    out.append(st.text(C1 + (C2 + C2W - C1) / 2, R1 + RH - 20,
                       "One world, so what the car learned held.", 15, TEXT, 400, "middle"))
    return out


def row_robot() -> list[str]:
    """Two boxes for the simulator and the real world, with a not-equal sign."""
    tx2 = C2 + PAD + 42
    out = [st.text(LX, R2 + RH / 2 + 6, "A real robot", 17, TEXT, 600),
           st.box(C1, R2, C1W, RH, "neutral"),
           screen(C1 + PAD, R2 + 19),
           st.text(C1 + PAD + 38, R2 + 34, "A simulator", 16, TEXT, 600),
           st.text(C1 + PAD + 38, R2 + 56, "a stand-in for the world,", 15, MUTED),
           st.text(C1 + PAD + 38, R2 + 76, "built by people", 15, MUTED),
           st.text(MID, R2 + RH / 2 + 11, "\u2260", 34, HIGHLIGHT, 600, "middle"),
           st.box(C2, R2, C2W, RH, "plain"),
           robot_arm(C2 + PAD + 16, R2 + 30),
           st.text(tx2, R2 + 34, "The real world", 16, TEXT, 600),
           st.text(tx2, R2 + 56, "where the simulator's", 15, MUTED),
           st.text(tx2, R2 + 76, "mistakes show up", 15, MUTED)]
    return out


def challenge_grid() -> list[str]:
    out = [st.text(C1, Y_HARD, "Hard to simulate well", 15, HIGHLIGHT, 600)]
    for i, (label, example) in enumerate(SIMULATION_CHALLENGES):
        row, col = divmod(i, 3)
        x = C1 + col * CHALLENGE_COL
        y = Y_CHALLENGE + row * CHALLENGE_ROW
        out += [st.text(x, y, label, 15, TEXT, 600), st.text(x, y + 18, f"({example})", 13, MUTED)]
    return out


def proof() -> list[str]:
    out = [f'<line x1="{LX}" y1="{Y_RULE}" x2="{W - LX}" y2="{Y_RULE}" stroke="{DIVIDER}" stroke-width="1.5"/>',
           st.text(LX, Y_PROOF, "The robot learns the simulator's mistakes too", 17, TEXT, 600),
           st.text(LX, Y_PROOF + 22, "OpenAI's robot hand (2018): successful block turns in a row per trial (median)", 14, MUTED)]
    rows = ((Y_BAR1, "In the simulator", SIM_TURNS, MUTED),
            (Y_BAR2, "On the real hand", REAL_TURNS, HIGHLIGHT))
    for y, words, n, colour in rows:
        cy = y + BAR_H / 2
        out.append(st.text(BAR_X - 14, cy + 5, words, 15, TEXT, 400, "end"))
        out.append(f'<rect x="{BAR_X}" y="{y}" width="{st.fmt(n * BAR_PX)}" height="{BAR_H}" rx="3" fill="{colour}"/>')
        out.append(st.text(BAR_X + n * BAR_PX + 10, cy + 8, str(n), 22, TEXT, 700))
    out.append(st.text(BAR_X, Y_NOTE, f"A trial ended at a drop, a timeout or {TEST_CAP} turns. Trained only in simulation.",
                       13, MUTED))
    return out


def svg() -> str:
    categories = [f"{label.lower()} ({example})" for label, example in SIMULATION_CHALLENGES]
    category_list = ", ".join(categories[:-1]) + ", and " + categories[-1]
    desc = ("Two rows compare where a learner practises with where it has to work. My game: one box spans both "
            "columns, the game equals the same game; one world, so what the car learned held. A real robot: a "
            "simulator, a stand-in for the world built by people, is not equal to the real world, where the "
            f"simulator's mistakes show up. The list of things that are hard to simulate covers {category_list}. Below: the "
            "robot learns the simulator's mistakes too. OpenAI's robot hand (2018), trained only in the simulator, turned a block a "
            "median of 50 times in a row per trial in the simulator and 13 times on the real hand. "
            "A trial ended at a drop, a timeout or 50 turns.")
    body = heads() + row_game() + row_robot() + challenge_grid() + proof()
    return st.document(W, H, "Why not practise everything? The practice world", desc, body)


def main() -> None:
    OUT.write_text(svg(), encoding="utf-8")
    print(f"wrote {OUT} ({W} x {H})")


if __name__ == "__main__":
    main()
