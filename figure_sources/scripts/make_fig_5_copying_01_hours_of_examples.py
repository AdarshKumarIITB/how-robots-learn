"""Figure 5-copying-01: why copying needs data factories, in hours of examples.

One takeaway: my car copied from 8.5 hours of a machine teacher's driving on one road. Real robots
that copy are trained on hundreds to hundreds of thousands of hours of examples, because every new
room, object and light is a new situation.

Shape: horizontal bars on a log scale of hours (each gridline is 10 times the one before, labelled
1 h, 10 h, ... 100,000 h; the bars start at 0.1 h = 6 min). Two groups, smallest first: my game
(one road) and real robots. Colour is the kind of data: blue = my game, orange = people operate
a real robot, green = people wear a hand device, no robot (validated with the dataviz palette
checker: all pairs pass, worst colour-blind distance 9.2). Each row's grey second line and the
legend say the kind in words too, so colour is never the only cue. The GEN-0 value sits inside
its bar in white (5.5:1 contrast) because there is no room past its end.

Every number and its source:
  My game (25 decisions a second, imitation-learning/human-bc/README.md:45 "inputs were built at
  25 Hz"):
  - My own driving: 54,088 moments from 122 drives = 2,163.5 s = about 36 minutes.
    imitation-learning/human-bc/README.md:55 (1 s cut, "leaving 54,088"); 122 drives at :45.
  - The machine teacher: 768,492 moments = 30,739.7 s = about 8.5 hours.
    imitation-learning/distill-dagger/rounds.csv:12 (samples_total 768492) and :18 (round_3 tested).
  Real robots, as of Dec 2026, hours as each source reports them. Notes file (NOTES):
  whitepaper/research/section-5-beyond-the-game/03-why-copying-needs-data-factories.md
  - DROID (Mar 2024): 350 hours, 564 scenes, real robot arms driven by people; peer-reviewed (RSS).
    NOTES:18.
  - AgiBot World (Mar 2025): "a total duration of 2976.4 hours, covering 217 specific tasks"
    (Sec III); "100 real robots"; "two teleoperation systems: VR headset control and whole-body
    motion capture control". https://arxiv.org/abs/2503.06669 ; NOTES:19.
  - pi0 (Oct 2024): "pre-training on over 10,000 hours of robot data" (intro); "7 different robot
    configurations and 68 tasks" (conclusion); data collected by "robot operators"
    (acknowledgements). Company paper. https://arxiv.org/abs/2410.24164 ; NOTES:21.
  - GEN-0 (Nov 2025): "over 270,000 hours of real-world diverse manipulation data", company blog,
    no paper: https://generalistai.com/blog/nov-04-2025-GEN-0 ; NOTES:24. Kind of data from the
    company's later post https://generalistai.com/blog/gen-1 : "for GEN-0 and GEN-1 the base
    foundation model is trained without any robot data—it instead uses data from low-cost wearable
    devices on humans". The GEN-0 post itself does not say how the data was collected.
Not drawn (on purpose): Goldberg's "100,000 years" for big text-and-image models (a second
message, an order-of-magnitude estimate that predates GEN-0); GEN-1, RDT2, EgoScale and other sets.

Standard library only (uses the shared helpers in make_fig_3_rl_style.py).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_5_copying_01_hours_of_examples.py [png_dir]
Writes whitepaper/graphics/fig-5-copying-01-hours-of-examples.svg (760 wide). With png_dir it also
renders fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-5-copying-01-hours-of-examples.svg"

# ---------------------------------------------------------------------------
# Numbers (sources in the docstring)
# ---------------------------------------------------------------------------
DECISIONS_PER_S = 25                                   # human-bc/README.md:45
MY_MOMENTS, MY_DRIVES = 54_088, 122                     # human-bc/README.md:55, :45
TEACHER_MOMENTS = 768_492                               # distill-dagger/rounds.csv:12
MY_HOURS = MY_MOMENTS / DECISIONS_PER_S / 3600          # 0.601 h
TEACHER_HOURS = TEACHER_MOMENTS / DECISIONS_PER_S / 3600  # 8.539 h
assert round(MY_HOURS * 60) == 36 and round(TEACHER_HOURS, 1) == 8.5

GAME, ROBOT, WORN = "game", "robot", "worn"
KIND_COLOUR = {GAME: st.ACCENT, ROBOT: st.HIGHLIGHT, WORN: "#047857"}
KIND_LEGEND = {GAME: "my game",
               ROBOT: "people operate a real robot",
               WORN: "people wear a hand device, no robot"}

# (name, grey second line, hours, end label, kind)
GROUPS = [
    ("My game", "one road", [
        ("My own driving", f"{MY_DRIVES} drives", MY_HOURS, "36 min", GAME),
        ("The machine teacher", "a car that learned by practice", TEACHER_HOURS, "8.5 h", GAME),
    ]),
    ("Real robots", "every new room, object and light is a new situation", [
        ("DROID (2024)", "robot arms in 564 scenes", 350, "350 h", ROBOT),
        ("AgiBot World (2025)", "100 robots, 217 tasks", 2_976, "2,976 h", ROBOT),
        ("π0 (2024)", "Physical Intelligence, 7 robot set-ups", 10_000, "10,000+ h", ROBOT),
        ("GEN-0 (2025)", "Generalist, company claim", 270_000, "270,000 h", WORN),
    ]),
]

# ---------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------
TEXT, MUTED, WHITE, GRID = st.TEXT, st.MUTED, st.WHITE, st.DIVIDER
W = st.WIDTH
LEFT, RIGHT = 16, 744
TITLE_SIZE, NAME_SIZE, NOTE_SIZE, VALUE_SIZE, GROUP_SIZE = 18, 15, 13, 15, 16

X0 = 262                     # bar baseline (0.1 h)
LOG_MIN = -1                 # 0.1 h
DECADE = 74                  # px per factor of 10
TICKS = [1, 10, 100, 1_000, 10_000, 100_000]
BAR_H = 22
ROW_H = 46
GROUP_GAP = 14               # extra space above the second group header


def x_of(hours: float) -> float:
    return X0 + (math.log10(hours) - LOG_MIN) * DECADE


def bar(x0: float, x1: float, y: float, h: float, colour: str, r: float = 4) -> str:
    """Bar square at the baseline, 4 px rounded at the data end."""
    f = st.fmt
    return (f'<path d="M{f(x0)},{f(y)} H{f(x1 - r)} Q{f(x1)},{f(y)} {f(x1)},{f(y + r)} '
            f'V{f(y + h - r)} Q{f(x1)},{f(y + h)} {f(x1 - r)},{f(y + h)} H{f(x0)} Z" fill="{colour}"/>')


def swatch(x: float, y: float, colour: str) -> str:
    return f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="12" height="12" rx="3" fill="{colour}"/>'


def halo_text(x, y, s, size, colour, weight=400) -> str:
    """Text with a white outline so it reads over gridlines."""
    t = st.text(x, y, s, size, colour, weight)
    return t.replace("<text ", f'<text stroke="{WHITE}" stroke-width="5" stroke-linejoin="round" '
                               f'paint-order="stroke" ', 1)


def build() -> str:
    body = []
    title = "Hours of examples to copy from"
    body.append(st.text(LEFT, 28, title, TITLE_SIZE, TEXT, 700))

    # Legend: kind of data
    lx, ly = LEFT, 50
    for kind in (GAME, ROBOT, WORN):
        body.append(swatch(lx, ly, KIND_COLOUR[kind]))
        body.append(st.text(lx + 18, ly + 11, KIND_LEGEND[kind], NOTE_SIZE, TEXT))
        lx += 18 + st.text_width(KIND_LEGEND[kind], NOTE_SIZE) + 22

    # Tick labels on top, like a ruler
    tick_y = 98
    for t in TICKS:
        body.append(st.text(x_of(t), tick_y, f"{t:,} h", NOTE_SIZE, MUTED, anchor="middle"))

    plot_top = tick_y + 8
    y = plot_top
    rows, headers, spans = [], [], []
    for i, (gname, gnote, items) in enumerate(GROUPS):
        y += 26 + (GROUP_GAP if i else 0)
        headers.append((y, gname, gnote))
        y += 8
        top = y
        for item in items:
            rows.append((y, *item))
            y += ROW_H
        spans.append((top, y + 2))      # gridlines and baseline run under each group only,
    plot_bottom = y + 2                 # so both headings sit in clear space

    # Gridlines first (behind everything), then the baseline, one segment per group
    for (y_top, y_bot) in spans:
        for t in TICKS:
            x = x_of(t)
            body.append(f'<line x1="{st.fmt(x)}" y1="{st.fmt(y_top)}" x2="{st.fmt(x)}" y2="{st.fmt(y_bot)}" '
                        f'stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<line x1="{X0}" y1="{st.fmt(y_top)}" x2="{X0}" y2="{st.fmt(y_bot)}" '
                    f'stroke="{st.EDGE}" stroke-width="1"/>')

    for (hy, gname, gnote) in headers:
        head = gname + ":"
        w = st.text_width(head, GROUP_SIZE, 700)
        body.append(halo_text(LEFT, hy, head, GROUP_SIZE, TEXT, 700))
        body.append(halo_text(LEFT + w + 14, hy, gnote, GROUP_SIZE, MUTED))

    for (ry, name, note, hours, value, kind) in rows:
        body.append(st.text(LEFT, ry + 17, name, NAME_SIZE, TEXT, 600))
        body.append(st.text(LEFT, ry + 35, note, NOTE_SIZE, MUTED))
        by = ry + 10
        x1 = x_of(hours)
        assert x1 <= RIGHT, (name, x1)
        body.append(bar(X0, x1, by, BAR_H, KIND_COLOUR[kind]))
        vy = by + BAR_H / 2 + 5.5
        if x1 + 8 + st.text_width(value, VALUE_SIZE, 700) <= RIGHT:
            body.append(st.text(x1 + 8, vy, value, VALUE_SIZE, TEXT, 700))
        else:   # no room past the end: white label inside the bar end (white on #047857 is 5.5:1)
            body.append(st.text(x1 - 10, vy, value, VALUE_SIZE, WHITE, 700, anchor="end"))

    foot_y = plot_bottom + 24
    body.append(st.text(LEFT, foot_y, "Each gridline is 10 times the one before. Bars start at 6 minutes. "
                        "Robot data as reported, as of Dec 2026.", NOTE_SIZE, MUTED))
    H = foot_y + 14

    desc = ("Horizontal bar chart of hours of examples used to train a copying robot, on a scale where each "
            "gridline is 10 times the one before (1 hour to 100,000 hours). My game, on one road: my own "
            f"driving, {MY_DRIVES} drives, about 36 minutes; the machine teacher my car copied, about 8.5 hours. "
            "Real robots, where every new room, object and light is a new situation: DROID (2024), robot arms "
            "in 564 scenes, 350 hours; AgiBot World (2025), 100 robots and 217 tasks, 2,976 hours; "
            "pi-zero from Physical Intelligence (2024), 7 robot set-ups, over 10,000 hours; GEN-0 from Generalist "
            "(2025), 270,000 hours, a company claim, collected by people wearing a hand device with no robot. "
            "In the first three robot sets, people operate real robots. Bars start at 6 minutes. "
            "Robot data as reported, as of Dec 2026.")
    return st.document(W, H, title, desc, body)


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
