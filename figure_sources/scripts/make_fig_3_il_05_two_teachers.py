"""Figure 3-IL-05: two teachers in my game, side by side.

One takeaway: a lidar student, learning by copying, finished 0 of 100 new laps with me as the
teacher and 95 of 100 with the machine teacher. The teacher and its examples made the difference.

Two columns, in the order things happened, read left to right: "Me as teacher" on the left (neutral
muted ink; I recorded my own drives first and saw they were not good enough), then "Machine teacher"
on the right (blue; the car I already had from practice). Three rows of what differed, then the result
band, where the student's laps are orange in both columns.

The machine teacher's subtitle puts practice first ("My car that learned by practice") and perfect
information second, in brackets: what made it a good teacher was that it learned by practice in the
simulator. Its practice: PPO from scratch, 20M steps, then a 1M-step fine-tune, on the compact
45-number privileged state (RL-PPO-Privileged-inputs/best/README.md:7-10). It is the only car that
ever taught a student here; the figure names no other teacher.

Every number comes from the checked facts file
Recorded results (paths are relative to the repository root):
  - Machine teacher 99 of 100 new laps: game-facts.md:8-9 (RL-PPO-Privileged-inputs/best/README.md:16).
  - Lidar student of the machine teacher 95 of 100, 768,492 moments: game-facts.md:13,15
    (imitation-learning/distill-dagger/rounds.csv:18).
  - Shaky hands in every second drive, 49 % of the moments: game-facts.md:31,34
    (imitation-learning/distill-dagger/dd/dagger.py:45; distill-dagger/report/DATA.md:761).
  - Me: 9 of 103 real tries finished: game-facts.md:52-55 (imitation-learning/human-bc/results/human_numbers.json:3-9,107-113).
  - My 54,088 moments: game-facts.md:58 (imitation-learning/human-bc/README.md:55).
  - Driving time, steps / 25 a second: about 8.5 hours vs about 36 minutes: game-facts.md:79-81.
  - No shaky hands in my data: game-facts.md:82 (imitation-learning/human-bc/README.md:45).
  - Near the hairpin, 65 % of my moments came from drives that crashed there, 87 % from drives that crashed
    somewhere, so "most": game-facts.md:85 (imitation-learning/human-bc/README.md:62-63).
  - The lidar copy of me: 0 of 100: game-facts.md:63-64 (imitation-learning/human-bc/results/score_cut_1s_mask.json:5).
Both students use the lidar car's 174 inputs and the same network shell (imitation-learning/human-bc/
train_car.py:17,34 builds it with dd.student.build_shell("v1_lidar"); imitation-learning/distill-dagger/
README.md:3-4; distill-dagger/rounds.csv:18 set_name v1_lidar). Even so, the figure has no headline and
makes no "same student" claim.
The two students were scored on different sets of 100 new laps, so the figure never says "the same laps".
Left out on purpose: the teacher's own 21.0 million practice steps (game-facts.md:17), so nothing here calls
the machine column cheap; DAgger, the picture student, practice, lap times and speeds.

Standard library only. Run from anywhere:
  python3 whitepaper/scripts/make_fig_3_il_05_two_teachers.py
Writes whitepaper/graphics/fig-3-il-05-two-teachers.svg (760 wide).
"""

from __future__ import annotations

import math
from pathlib import Path
import make_fig_3_rl_style as st
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parents[2]
OUT = st.output_dir() / "fig-3-il-05-two-teachers.svg"

# ---------------------------------------------------------------------------
# Numbers (see the docstring for where each one comes from)
# ---------------------------------------------------------------------------
TEACHER_LAPS, TEACHER_OF = 99, 100          # machine teacher, new laps
ME_LAPS, ME_TRIES = 9, 103                  # me, real tries
STUDENT_M, STUDENT_ME, STUDENT_OF = 95, 0, 100
MOMENTS_M, MOMENTS_ME = 768_492, 54_088     # examples to copy (one moment = one decision, 25 a second)
HOURS_M = MOMENTS_M / 25 / 3600             # 8.54
MINUTES_ME = MOMENTS_ME / 25 / 60           # 36.1

# ---------------------------------------------------------------------------
# Style (shared imitation-learning set)
# ---------------------------------------------------------------------------
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
TEXT, MUTED = "#1f2937", "#6b7280"
BLUE = "#1d4ed8"
ORANGE, ORANGE_BAND = "#c2410c", "#fff7ed"
ROAD, ROAD_EDGE = "#e5e7eb", "#9ca3af"
RULE = "#e5e7eb"
EMPTY = "#d1d5db"            # a dot for a lap or try that did not finish
ME = MUTED                   # "me as teacher": neutral muted ink

# ---------------------------------------------------------------------------
# Layout (SVG units = css px at 760 wide)
# ---------------------------------------------------------------------------
W = 760
MID = W / 2
LX, RX = 22, 392             # left and right column x (392 keeps the widest right label 16 px in)
ME_X, MX = LX, RX            # me on the left (first in time), the machine teacher on the right
CW = 340                     # column width
PITCH, R = 11, 4.3           # dot grid: 20 dots a row
COLS = 20
GRID_W = (COLS - 1) * PITCH + 2 * R

Y_HEAD, Y_SUB, Y_NOTE = 24, 45, 63   # heading, subtitle, the machine teacher's bracketed note
Y_RULE1 = 78                 # row 1: how well the teacher drove
Y_RULE2 = 188                # row 2: examples to copy
Y_RULE3 = 296                # row 3: shaky hands
Y_BAND = 366                 # the result band
BAND_H = 106
H = Y_BAND + BAND_H + 6


def t(x, y, s, size=15, fill=TEXT, weight=400, anchor="start"):
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}"{w} fill="{fill}"{a}>{escape(s)}</text>'


def row_label(y_rule, s):
    """A thin rule across both columns, with the row's name centred under it."""
    return (f'<line x1="8" y1="{y_rule}" x2="{W - 8}" y2="{y_rule}" stroke="{RULE}" stroke-width="1"/>'
            + t(MID, y_rule + 22, s, 15, MUTED, anchor="middle"))


def dots(x0, y0, n_total, n_done, colour, pitch=PITCH, r=R):
    """n_total dots, 20 to a row, the first n_done filled in colour, the rest pale grey."""
    out = []
    for i in range(n_total):
        cx = x0 + r + (i % COLS) * pitch
        cy = y0 + r + (i // COLS) * pitch
        out.append(f'<circle cx="{cx:g}" cy="{cy:g}" r="{r}" fill="{colour if i < n_done else EMPTY}"/>')
    return "".join(out)


def count(x, y_big, big, small, under, colour, big_size):
    """A big count with "of N" beside it and a short muted line under it."""
    return (f'<text x="{x}" y="{y_big}" fill="{colour}">'
            f'<tspan font-size="{big_size}" font-weight="700">{big}</tspan>'
            f'<tspan font-size="17" font-weight="600" dx="5">{escape(small)}</tspan></text>'
            + t(x, y_big + 22, under, 15, MUTED))


def mini_road(x0, yc, length, shaky, colour):
    """A short straight road, top-down, with the driven line: wobbly (shaky hands) or smooth."""
    road = (f'<path d="M{x0} {yc}H{x0 + length}" stroke="{ROAD_EDGE}" stroke-width="27" fill="none"/>'
            f'<path d="M{x0} {yc}H{x0 + length}" stroke="{ROAD}" stroke-width="24" fill="none"/>')
    if shaky:
        pts = [(x0 + 4 + i, yc + 5 * math.sin(2 * math.pi * i / 30)) for i in range(0, length - 7)]
        d = "M" + " L".join(f"{px:.1f} {py:.1f}" for px, py in pts)
    else:
        d = f"M{x0 + 4} {yc}H{x0 + length - 4}"
    return road + (f'<path d="{d}" stroke="{colour}" stroke-width="2.5" fill="none" '
                   f'stroke-linecap="round" stroke-linejoin="round"/>')


def person(cx, cy, colour):
    """A small head-and-shoulders icon for me, about the height of the car icon."""
    return (f'<circle cx="{cx}" cy="{cy - 6}" r="5.5" fill="{colour}"/>'
            f'<path d="M{cx - 9} {cy + 10}C{cx - 9} {cy + 2} {cx - 5} {cy + 1} {cx} {cy + 1}'
            f'C{cx + 5} {cy + 1} {cx + 9} {cy + 2} {cx + 9} {cy + 10}Z" fill="{colour}"/>')


def svg():
    p = []
    # Column headings: me on the left, the machine teacher on the right
    p.append(person(ME_X + 13, Y_HEAD - 6, ME))
    p.append(t(ME_X + 40, Y_HEAD, "Me as teacher", 18, TEXT, 700))
    p.append(t(ME_X + 40, Y_SUB, "I drove the game myself", 15, MUTED))
    p.append(f'<use href="#car-teacher" transform="translate({MX + 15},{Y_HEAD - 6})"/>')
    p.append(t(MX + 40, Y_HEAD, "Machine teacher", 18, BLUE, 700))
    p.append(t(MX + 40, Y_SUB, "My car that learned by practice", 15, MUTED))
    p.append(t(MX + 40, Y_NOTE, "(it also had perfect information)", 13, MUTED))

    # Row 1: how well the teacher drove (dot grids)
    p.append(row_label(Y_RULE1, "How well the teacher drove"))
    gy = Y_RULE1 + 35
    nx = GRID_W + 16
    p.append(dots(ME_X, gy, ME_TRIES, ME_LAPS, ME))
    p.append(count(ME_X + nx, gy + 27, ME_LAPS, f"of {ME_TRIES}", "tries finished", TEXT, 26))
    p.append(dots(MX, gy, TEACHER_OF, TEACHER_LAPS, BLUE))
    p.append(count(MX + nx, gy + 27, TEACHER_LAPS, f"of {TEACHER_OF}", "checking laps finished", BLUE, 26))

    # Row 2: examples to copy (bars to one scale: the machine teacher's 768,492 fills the bar width)
    p.append(row_label(Y_RULE2, "Examples to copy"))
    by, bh = Y_RULE2 + 35, 18
    full = CW - 20
    w_me = full * MOMENTS_ME / MOMENTS_M
    p.append(f'<rect x="{ME_X}" y="{by}" width="{w_me:.1f}" height="{bh}" rx="3" fill="{ME}"/>')
    p.append(f'<rect x="{MX}" y="{by}" width="{full:.1f}" height="{bh}" rx="3" fill="{BLUE}"/>')
    ty = by + bh + 22
    p.append(f'<text x="{ME_X}" y="{ty}" font-size="15" fill="{MUTED}">'
             f'<tspan font-size="16" font-weight="700" fill="{TEXT}">{MOMENTS_ME:,} moments</tspan>'
             f', about {MINUTES_ME:.0f} minutes of driving</text>')
    p.append(t(ME_X, ty + 22, "Most hairpin examples came from crashed drives", 15, MUTED))
    p.append(f'<text x="{MX}" y="{ty}" font-size="15" fill="{MUTED}">'
             f'<tspan font-size="16" font-weight="700" fill="{BLUE}">{MOMENTS_M:,} moments</tspan>'
             f', about {HOURS_M:.1f} hours of driving</text>')

    # Row 3: shaky hands on purpose, to show recoveries
    p.append(row_label(Y_RULE3, "Shaky hands on purpose, to show recoveries"))
    ry = Y_RULE3 + 45
    p.append(mini_road(ME_X, ry, 92, False, ME))
    p.append(t(ME_X + 108, ry + 6, "None", 16, TEXT, 700))
    p.append(mini_road(MX, ry, 92, True, BLUE))
    p.append(t(MX + 108, ry + 6, "In half the drives", 16, BLUE, 700))

    # Result band: the student, orange in both columns
    p.append(f'<rect x="6" y="{Y_BAND}" width="{W - 12}" height="{BAND_H}" rx="12" fill="{ORANGE_BAND}"/>')
    p.append(f'<use href="#car-student" transform="translate({LX + 15},{Y_BAND + 24})"/>')
    p.append(t(LX + 40, Y_BAND + 30, "The student finished", 18, ORANGE, 700))
    sy = Y_BAND + 45
    p.append(dots(ME_X, sy, STUDENT_OF, STUDENT_ME, ORANGE))
    p.append(count(ME_X + nx, sy + 30, STUDENT_ME, f"of {STUDENT_OF}", "picking laps", ORANGE, 36))
    p.append(dots(MX, sy, STUDENT_OF, STUDENT_M, ORANGE))
    p.append(count(MX + nx, sy + 30, STUDENT_M, f"of {STUDENT_OF}", "checking laps", ORANGE, 36))

    label = (
        "Two teachers side by side. On the left, me as the teacher: "
        "I drove the game myself. On the right, the machine teacher: my car that learned by practice "
        "(it also had perfect information). I finished 9 of my 103 tries; the machine teacher finished "
        "99 of 100 checking laps. I gave 54,088 moments to copy, about 36 minutes of driving, and most of my "
        "hairpin examples came from drives that crashed. The machine teacher gave 768,492 moments, "
        "about 8.5 hours of driving. My drives had no shaky hands on purpose; the machine teacher drove "
        "with them in half its drives, to show recoveries. A lidar student, copying each teacher, finished 0 of 100 "
        "picking laps with me and 95 of a different 100 checking laps with the machine teacher."
    )
    defs = (
        '<defs>'
        f'<g id="car-teacher"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{BLUE}"/>'
        '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>'
        f'<g id="car-student"><rect x="-15" y="-8" width="30" height="16" rx="5" fill="{ORANGE}"/>'
        '<rect x="2" y="-6" width="6" height="12" rx="2" fill="#ffffff" opacity="0.85"/></g>'
        '</defs>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'role="img" aria-label="{escape(label, {chr(34): "&quot;"})}" font-family="{FONT}">'
        f'{defs}<rect width="{W}" height="{H}" fill="#ffffff"/>'
        + "".join(p) + "</svg>\n"
    )


if __name__ == "__main__":
    OUT.write_text(svg(), encoding="utf-8")
    print(f"wrote {OUT} ({W} x {H})")
