"""Figure 5-fit-01: other robot tasks, which way of learning fits which task (rule of thumb, Dec 2026).

One takeaway: two questions sort most robot tasks.
  1. Can the robot practise cheaply and safely, with a clear score (in a simulator, or for real)?
  2. Can a person easily show how it is done?
Yes or no on each gives a two-by-two:
  practise yes, show yes -> mix both (the section lists three ways to mix; copy first, then
                            practise is one of them, and it is the one that failed in my game)
  practise no,  show yes -> copying leads
  practise yes, show no  -> practice leads
  practise no,  show no  -> still open
It doubles as a tool: a leader asks the two questions about their own task and reads off the square.

Look: the same quiet grid as figure 1.3 (grey boxes, white rows inside, line icons). The practice
question and its answer are blue, the copying question and its answer orange, as in the rest of the
paper; "Mix both" is neutral ink. Each small grey line gives the reason the task sits in its square.
My game sits in the top-left square as the reader's anchor, in a blue-tinted row. It belongs there by
the two questions; in my game the mix that worked was practice first, then copying (the practised
car taught a lidar student, 95 of 100 new laps), and copying my own driving first failed.

Sources (research notes: whitepaper/research/section-5-beyond-the-game/05-which-method-fits-which-task.md):
  - Walking and balance by practice in simulation (fast physics and balance suit practice, notes
    plain takeaway 1): ANYmal, Miki et al., Science Robotics, Jan 2022,
    https://arxiv.org/abs/2201.08117; small humanoid soccer, Haarnoja et al., Science Robotics, Apr 2024,
    https://arxiv.org/abs/2304.13653.
  - Drone racing, beat human champions (2023): Swift, Kaufmann et al., Nature, 30 Aug 2023,
    https://pmc.ncbi.nlm.nih.gov/articles/10468397 (won most of its races against each of three champions,
    on one track; the figure says no more than "beat human champions"). "Only a few people fly
    this fast": its rivals were three world-class champion pilots.
  - Folding laundry by copying people who drive the robot by remote control: ALOHA,
    https://arxiv.org/abs/2304.13705; Mobile ALOHA, https://arxiv.org/abs/2401.02117. Cloth is soft,
    so it is hard to simulate, and a good fold is hard to score without a person (pi*0.6 still needed
    people to score; laundry was its weakest task, https://arxiv.org/abs/2511.14759).
  - A surgery step, copied from people, in a lab (2025): language-guided imitation did a gallbladder
    step on 8 unseen gallbladders outside the body, no human help. Kim et al., Science Robotics,
    9 Jul 2025, https://arxiv.org/abs/2505.10251. Not on live patients.
  - Making espresso, copied then practised on the real robot (2025): pi*0.6, Physical Intelligence,
    Nov 2025, https://arxiv.org/abs/2511.14759.
  - Self-driving cars, human driving data plus simulation (checked on the web, 2026-12-14):
    Tesla: "We process an enormous amount of data on how real human drivers acted ... and then we train
    a computer's neural network to mimic that" (Tesla's Dhaval Shroff, in Isaacson's Musk biography,
    CNBC excerpt, 9 Sep 2023, https://www.cnbc.com/2023/09/09/ai-for-cars-walter-isaacson-biography-of-elon-musk-excerpt.html).
    Waymo: its scaling study trained on "safety driver demonstrations" (https://arxiv.org/abs/2506.08228,
    Jun 2025), and its Driver is trained with reinforcement learning in its Simulator
    (https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving, Dec 2025).
    So "human driving data, plus simulation" under "Mix both" is right in spirit. No company is named
    on the figure.
  - Still open, long and varied housework: pi0.5 learned from about 400 hours in about 100 homes and
    is still "far from perfect" in new homes (https://arxiv.org/abs/2504.16054); the notes found no
    solid source that any method has solved it. So: too varied to show or practise enough.
  - One robot uses both (footer): the notes' plain takeaway 3, e.g. Figure Helix 02 balance layer by
    practice in simulation, https://figure.ai/news/helix-02.
  - My game: 2 controls, the game is its own simulator with a score (lap time + 3 s per cone hit
    + 1 s per second off track); I finished 9 of 103 real tries:
    imitation-learning/human-bc/results/human_numbers.json:107-113 ("real_attempts": n 103, laps 9).
The only number on the figure is that 9 of 103 (and the years 2023 and 2025).

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_5_fit_01_which_method_fits_where.py [png_dir]
Writes whitepaper/graphics/fig-5-fit-01-which-method-fits-where.svg (760 wide). With png_dir it also
renders fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-5-fit-01-which-method-fits-where.svg"

# ---------------------------------------------------------------------------- facts
MY_LAPS, MY_TRIES = 9, 103     # human_numbers.json:107-113

# ---------------------------------------------------------------------------- style
INK, BLUE, ORANGE, MUTED = st.TEXT, st.ACCENT, st.HIGHLIGHT, st.MUTED
G50, G100, G200, G300, G400 = "#f9fafb", "#f3f4f6", "#e5e7eb", "#d1d5db", "#9ca3af"
BLUE_PALE, BLUE_TINT, ORANGE_PALE = "#eff6ff", "#dbeafe", "#fff7ed"
WHITE = "#ffffff"

W = 760
AXIS_X = 25                    # baseline of the turned question down the left side
LAB_X = 33                     # left edge of the row answers (Yes / No)
BX = (70, 415)                 # box left edges (practise: yes, no)
BW = 333                       # box width
ROW_GAP = 12
HEAD_TOP = 86                  # top of the first row of boxes
PAD = 10                       # inner rows: gap to the box edge
RH, RH3 = 54, 70               # inner row heights (two lines, three lines)
ROW_SEP = 8
F = st.fmt


def t(x, y, s, size=15, colour=INK, weight=400, anchor="start"):
    return st.text(x, y, s, size, colour, weight, anchor)


def spans(x, y, parts, size=18, weight=700, anchor="start"):
    """One line of text in several colours: parts = [(text, colour), ...]."""
    inner = "".join(f'<tspan fill="{c}">{escape(s)}</tspan>' for s, c in parts)
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{F(x)}" y="{F(y)}" font-size="{size}" font-weight="{weight}"{a}>{inner}</text>'


# ---------------------------------------------------------------------------- icons (40 x 40)
def icon(x, y, body, colour=INK):
    return (f'<g transform="translate({F(x)},{F(y)})" fill="none" stroke="{colour}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">{body}</g>')


def walker():
    """A four-legged walking robot, side view (knees bend back, as on most robot dogs)."""
    return (f'<path d="M14,23 L10,30 L14,37 M32,23 L28,30 L32,37" stroke="{G400}"/>'
            f'<rect x="5" y="13" width="28" height="11" rx="4" fill="{G100}"/>'
            f'<rect x="30" y="8" width="8.5" height="8" rx="2.5" fill="{G100}"/>'
            f'<path d="M10,24 L6,30.5 L10,37 M28,24 L24,30.5 L28,37"/>'
            f'<path d="M3,38.5 H38" stroke="{G300}"/>')


def drone():
    """A four-rotor drone seen from above."""
    rot = "".join(f'<circle cx="{cx}" cy="{cy}" r="6.5" fill="{WHITE}"/>'
                  for cx, cy in ((8, 9), (32, 9), (8, 31), (32, 31)))
    return (f'<path d="M8,9 L32,31 M32,9 L8,31"/>{rot}'
            f'<rect x="14" y="14" width="12" height="12" rx="3.5" fill="{G100}"/>')


def shirt():
    """A T-shirt with a dashed fold line."""
    return (f'<path d="M14,6 L4,11.5 L7.5,19.5 L11.5,17.5 V35 H28.5 V17.5 L32.5,19.5 L36,11.5 L26,6 '
            f'Q20,11.5 14,6 Z" fill="{G100}"/>'
            f'<path d="M20,15 V33" stroke="{G400}" stroke-dasharray="2.5 3"/>')


def scalpel():
    """A scalpel (surgery)."""
    return (f'<g transform="rotate(-40 20 20)">'
            f'<rect x="3" y="17" width="19" height="6" rx="2.5" fill="{G100}"/>'
            f'<path d="M22,18 H29 Q37,18 38,22.5 Q31,24.5 22,23 Z" fill="{WHITE}"/></g>')


def cup():
    """An espresso cup on a saucer, with steam."""
    return (f'<path d="M16,3 q-2,3 0,5 t0,5 M23,3 q-2,3 0,5 t0,5" stroke="{G400}"/>'
            f'<path d="M29,19 Q35,19 35,23 Q35,27 29,27"/>'
            f'<path d="M9,16 H30 V24 Q30,33 19.5,33 Q9,33 9,24 Z" fill="{G100}"/>'
            f'<path d="M4,36 H35"/>')


def car():
    """A car, side view, with a sensor on the roof."""
    return (f'<rect x="18" y="5" width="7" height="4" rx="1.5" fill="{INK}" stroke="none"/>'
            f'<path d="M21.5,9 V11"/>'
            f'<path d="M3,28 V22 Q3,19 7,18.5 L12,17.5 L16,12 Q17,11 19,11 H27 Q29,11 30,13 L33,18 '
            f'Q37,19 37,22 V28 Z" fill="{G100}"/>'
            f'<circle cx="11" cy="29" r="4.5" fill="{WHITE}"/><circle cx="29" cy="29" r="4.5" fill="{WHITE}"/>')


def house():
    """A house."""
    return (f'<path d="M9,18 V36 H31 V18" fill="{G100}"/>'
            f'<path d="M4,20 L20,6 L36,20"/>'
            f'<rect x="16.5" y="26" width="7" height="10" rx="1" fill="{WHITE}"/>')


def race_car():
    """My game: a bend of road with my car on it (blue), seen from above."""
    road = "M7,40 C7,18 18,7 40,7"
    wheels = "".join(f'<rect x="{x}" y="{y}" width="3" height="5" rx="1" fill="{INK}" stroke="none"/>'
                     for x, y in ((-6.5, -7), (3.5, -7), (-6.5, 3.5), (3.5, 3.5)))
    return (f'<path d="{road}" stroke="#bfdbfe" stroke-width="15"/>'
            f'<path d="{road}" stroke="{WHITE}" stroke-width="1.5" stroke-dasharray="3 4"/>'
            f'<g transform="translate(15.3,15.3) rotate(45) scale(1.3)">{wheels}'
            f'<path d="M0,-11 L3,-6 V8.5 Q3,10 1.5,10 H-1.5 Q-3,10 -3,8.5 V-6 Z" fill="{BLUE}" stroke="none"/>'
            f'<rect x="-5.5" y="-10.5" width="11" height="2" rx="1" fill="{BLUE}" stroke="none"/></g>')


def humanoid(x, y):
    """Small humanoid, 28 px tall: legs blue (practice), arms orange (copying)."""
    return (f'<g transform="translate({F(x)},{F(y)})" fill="none" stroke-width="2.4" stroke-linecap="round" '
            f'stroke-linejoin="round">'
            f'<path d="M8.5,19 L6.5,28 M12.5,19 L14.5,28" stroke="{BLUE}"/>'
            f'<path d="M6,10 L2,18.5 M15,10 L19,18.5" stroke="{ORANGE}"/>'
            f'<rect x="6" y="8.5" width="9" height="11" rx="2.5" fill="{WHITE}" stroke="{INK}" stroke-width="2"/>'
            f'<circle cx="10.5" cy="4" r="3.3" fill="{WHITE}" stroke="{INK}" stroke-width="2"/></g>')


# ---------------------------------------------------------------------------- pieces
def inner_row(x, y, w, ico, name, lines, tone="plain"):
    """A white row inside a box: icon, a bold name, then one or two muted lines."""
    h = RH if len(lines) == 1 else RH3
    fill, stroke, name_col, ico_col = {
        "plain": (WHITE, G200, INK, INK),
        "game": (BLUE_PALE, BLUE, BLUE, BLUE),
    }[tone]
    out = [f'<rect x="{F(x)}" y="{F(y)}" width="{F(w)}" height="{h}" rx="10" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="{1.5 if tone == "game" else 1}"/>',
           icon(x + 8, y + (h - 40) / 2, ico, ico_col)]
    tx = x + 58
    out.append(t(tx, y + 23, name, 15, name_col, 600))
    for i, line in enumerate(lines):
        out.append(t(tx, y + 42 + 17 * i, line, 13, MUTED))
    return "\n".join(out), h


def square(x, y, w, h, heading, rows, open_=False):
    """One square of the grid: heading, then its rows."""
    stroke = f'stroke="{G300}" stroke-width="1"' + (' stroke-dasharray="6 5"' if open_ else "")
    out = [f'<rect x="{F(x)}" y="{F(y)}" width="{F(w)}" height="{F(h)}" rx="12" '
           f'fill="{G100 if open_ else G50}" {stroke}/>',
           spans(x + 16, y + 31, heading)]
    ry = y + 46
    for r in rows:
        svg, rh = inner_row(x + PAD, ry, w - 2 * PAD, *r)
        out.append(svg)
        ry += rh + ROW_SEP
    return "\n".join(out)


def rows_height(rows):
    return 46 + sum(RH if len(r[2]) == 1 else RH3 for r in rows) + ROW_SEP * (len(rows) - 1) + 12


# ---------------------------------------------------------------------------- content
BOTH = ([("Mix both", INK)],
        [(race_car(), "My racing game", ["practise and test in the same game;",
                                         f"I showed it, badly: {MY_LAPS} of {MY_TRIES} tries finished"],
          "game"),
         (cup(), "Making espresso", ["copied, then practised for real (2025)"]),
         (car(), "Self-driving cars", ["human driving data, plus simulation"])])
COPY = ([("Copying leads", ORANGE)],
        [(shirt(), "Folding laundry", ["cloth is hard to simulate or score"]),
         (scalpel(), "A surgery step", ["unsafe to practise on patients;",
                                         "copied from people, in a lab (2025)"])])
PRACTICE = ([("Practice leads", BLUE)],
            [(walker(), "Walking and balance", ["simulates well; balance is hard to show"]),
             (drone(), "Drone racing", ["only a few people fly this fast;",
                                        "it beat human champions (2023)"])])
OPEN = ([("Still open", MUTED)],
        [(house(), "Long, varied housework", ["too varied to show or practise enough"])])


def build() -> str:
    h1 = max(rows_height(BOTH[1]), rows_height(COPY[1]))
    h2 = max(rows_height(PRACTICE[1]), rows_height(OPEN[1]))
    y1, y2 = HEAD_TOP, HEAD_TOP + h1 + ROW_GAP
    grid_bottom = y2 + h2
    foot = grid_bottom + 34
    H = foot + 14
    cx = [b + BW / 2 for b in BX]
    mid = (BX[0] + BX[1] + BW) / 2

    p = []
    # question 1 (columns): practice, blue
    p.append(t(mid, 26, "Can the robot practise cheaply and safely, with a clear score?", 16, BLUE, 600, "middle"))
    p.append(t(mid, 46, "in a simulator, or for real", 13, MUTED, 400, "middle"))
    for c, s in zip(cx, ("Yes", "No")):
        p.append(t(c, 74, s, 16, BLUE, 600, "middle"))
    # question 2 (rows): showing, orange, turned to run up the left side
    gy = (y1 + grid_bottom) / 2
    p.append(f'<text x="{AXIS_X}" y="{F(gy)}" font-size="15" font-weight="600" fill="{ORANGE}" '
             f'text-anchor="middle" transform="rotate(-90 {AXIS_X} {F(gy)})">'
             f'Can a person easily show how it is done?</text>')
    p.append(t(LAB_X, y1 + h1 / 2 + 6, "Yes", 16, ORANGE, 600))
    p.append(t(LAB_X, y2 + h2 / 2 + 6, "No", 16, ORANGE, 600))

    p.append(square(BX[0], y1, BW, h1, *BOTH))
    p.append(square(BX[1], y1, BW, h1, *COPY))
    p.append(square(BX[0], y2, BW, h2, *PRACTICE))
    p.append(square(BX[1], y2, BW, h2, *OPEN, open_=True))

    # footer: one robot, both ways; and the date stamp
    p.append(humanoid(BX[0], foot - 21))
    p.append(spans(BX[0] + 28, foot, [("One robot can use both: ", MUTED), ("legs by practice", BLUE),
                                      (", ", MUTED), ("hands by copying", ORANGE)], 13, 400))
    pill_text = "Rule of thumb, as of Dec 2026"
    pw = st.text_width(pill_text, 13) * 1.06 + 22
    px = BX[1] + BW - pw
    p.append(f'<rect x="{F(px)}" y="{F(foot - 15)}" width="{F(pw)}" height="22" rx="11" fill="none" '
             f'stroke="{G400}" stroke-width="1.25"/>')
    p.append(t(px + pw / 2, foot, pill_text, 13, MUTED, 400, "middle"))

    title = "Which way of learning fits which robot task"
    desc = ("A two-by-two grid, marked as a rule of thumb as of December 2026. Two questions sort robot tasks. "
            "Across the top: can the robot practise cheaply and safely, with a clear score, in a simulator "
            "or for real? Up the side: can a person easily show how it is done? "
            "Yes to both: mix both ways. My racing game sits here: the car practises and is tested in the same game, "
            f"and I showed it, badly, finishing {MY_LAPS} of {MY_TRIES} tries. A robot making espresso was "
            "copied from people and then practised for real (2025). Self-driving cars use human driving data "
            "plus simulation. "
            "Practice no, show yes: copying leads, as with folding laundry, where cloth is hard to simulate or "
            "score, and a surgery step, which is unsafe to practise on patients and was copied from people "
            "in a lab (2025). "
            "Practice yes, show no: practice leads, as with walking and balance, which simulates well while "
            "balance is hard to show, and drone racing, where only a few people fly that fast and a drone "
            "beat human champions (2023). "
            "No to both: still open, as with long, varied housework, too varied to show or practise enough. "
            "A note at the bottom: one robot can use both, legs by practice and hands by copying.")
    return st.document(W, H, title, desc, p)


def main() -> None:
    svg = build()
    OUT.write_text(svg, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
