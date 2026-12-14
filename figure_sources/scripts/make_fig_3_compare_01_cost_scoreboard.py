"""Figure 3-compare-01: practice or copying, what each cost for the lidar car.

The grey practice bars compare with the orange bars for the copying student's own costs.
Each column has a shared scale and left edge. Both cars drove the same 100 dev laps.

Every number, checked in the repo (paths from the repo root; DATA.md is
imitation-learning/distill-dagger/report/DATA.md):
  - Practice, lidar car: 99 of 100 new laps, DATA.md:656 (dev100, 99/100).
  - Practice: 17,000,000 driving steps and 84,684,800 training passes, DATA.md:820.
  - Copying, lidar student alone: 95 of 100 new laps on the same dev100 laps,
    imitation-learning/distill-dagger/rounds.csv:18 (test dev100, finished 95, laps 100).
  - Student alone: 768,492 driving steps and 26,189,520 training passes, DATA.md:815.

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_compare_01_cost_scoreboard.py [png_dir]
Writes whitepaper/graphics/fig-3-compare-01-cost-scoreboard.svg (760 wide). With png_dir it also
renders fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-3-compare-01-cost-scoreboard.svg"

# ---------------------------------------------------------------------------
# Numbers (sources in the docstring)
# ---------------------------------------------------------------------------
PRACTICE_LAPS, COPY_LAPS, LAPS_OF = 99, 95, 100            # DATA.md:656; rounds.csv:18
PRACTICE_STEPS, PRACTICE_PASSES = 17_000_000, 84_684_800   # DATA.md:820
STUDENT_STEPS, STUDENT_PASSES = 768_492, 26_189_520        # DATA.md:815

# ---------------------------------------------------------------------------
# Look (page palette; student orange as in the imitation figures)
# ---------------------------------------------------------------------------
TEXT, MUTED, WHITE = st.TEXT, st.MUTED, st.WHITE
STUDENT = st.HIGHLIGHT
PRACTICE = st.MUTED
DIVIDER = st.DIVIDER

W, H = st.WIDTH, 188
NAME_SIZE, SUB_SIZE, HEAD_SIZE, KEY_SIZE, TOTAL_SIZE = 19, 14, 18, 16, 20

LEFT = 16                   # left page margin
CAR_X = LEFT + 15           # car icon centre
NAME_X = LEFT + 40          # row name text
PANEL_X = (298, 528)        # left edge of the bars in each column
BAR_MAX = 200               # px of the longest bar in each column
BAR_H = 34
HEAD_Y = 30                 # column heading baseline
ROW_Y = (52, 124)           # top of the bar in each row


def mil(v: float) -> str:
    """Whole millions, as on the page."""
    return f"{round(v / 1e6)}M"


def car(cx: float, cy: float, colour: str) -> str:
    """Top-down car, nose to the right (the imitation figures' car motif)."""
    return (f'<g transform="translate({cx},{cy})"><rect x="-15" y="-8" width="30" height="16" rx="5" '
            f'fill="{colour}"/><rect x="2" y="-6" width="6" height="12" rx="2" fill="{WHITE}" '
            f'opacity="0.85"/></g>')


def rect(x: float, y: float, w: float, h: float, fill: str) -> str:
    return f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="{st.fmt(w)}" height="{st.fmt(h)}" fill="{fill}"/>'


def bar_group(x0: float, practice: int, student: int, student_label: str) -> list[str]:
    """Draw the practice and student costs on the same scale within a column."""
    student_width = BAR_MAX * student / practice
    practice_y, student_y = ROW_Y
    return [
        rect(x0, practice_y, BAR_MAX, BAR_H, PRACTICE),
        st.text(x0 + BAR_MAX - 10, practice_y + BAR_H / 2 + 7, mil(practice), TOTAL_SIZE, WHITE, 700, "end"),
        rect(x0, student_y, student_width, BAR_H, STUDENT),
        st.text(x0 + student_width + 8, student_y + BAR_H / 2 + 7, student_label, TOTAL_SIZE, TEXT, 700),
    ]


def build() -> str:
    body = []
    # Column headings
    body.append(st.text(PANEL_X[0], HEAD_Y, "Driving steps", HEAD_SIZE, TEXT, 700))
    body.append(st.text(PANEL_X[1], HEAD_Y, "Training passes", HEAD_SIZE, TEXT, 700))

    # Row names, cars and laps finished
    rows = ((ROW_Y[0], "Reinforcement learning", "practice", PRACTICE, PRACTICE_LAPS),
            (ROW_Y[1], "Imitation learning", "copying", STUDENT, COPY_LAPS))
    for y, name, sub, colour, laps in rows:
        body.append(car(CAR_X, y + 4, colour))
        body.append(st.text(NAME_X, y + 10, name, NAME_SIZE, TEXT, 700))
        body.append(st.text(NAME_X, y + 28, sub, SUB_SIZE, MUTED))
        body.append(st.text(NAME_X, y + 46,
                            f'<tspan font-weight="700" fill="{TEXT}">{laps}</tspan> of {LAPS_OF} new laps',
                            KEY_SIZE, MUTED, escape=False))

    # Divider between the rows
    mid = (ROW_Y[0] + BAR_H + ROW_Y[1]) / 2
    body.append(f'<line x1="{LEFT}" y1="{st.fmt(mid)}" x2="{W - LEFT}" y2="{st.fmt(mid)}" '
                f'stroke="{DIVIDER}" stroke-width="1"/>')

    # Bars, each column on its own shared scale (longest bar = BAR_MAX px)
    body += bar_group(PANEL_X[0], PRACTICE_STEPS, STUDENT_STEPS, "under 1M")
    body += bar_group(PANEL_X[1], PRACTICE_PASSES, STUDENT_PASSES, mil(STUDENT_PASSES))

    title = "Reinforcement learning and imitation learning costs"
    def words(v: float) -> str:
        return f"{round(v / 1e6)} million"

    desc = (f"With reinforcement learning (practice), my lidar car finished {PRACTICE_LAPS} of {LAPS_OF} new laps. "
            f"It used {words(PRACTICE_STEPS)} driving steps and {words(PRACTICE_PASSES)} training passes. "
            f"With imitation learning (copying), the student finished {COPY_LAPS} of the same {LAPS_OF} laps. "
            f"It used under 1 million driving steps and {words(STUDENT_PASSES)} training passes.")
    return st.document(W, H, title, desc, body)


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
