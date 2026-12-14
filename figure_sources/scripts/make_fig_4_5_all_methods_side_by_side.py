"""Figure 4-5: all the ways my car learned, side by side (the lidar car).

Practice and the machine-taught student share the 100 dev laps (seeds 10000-10099)
of Section 3's scoreboard. The copy of my driving and the edited copy share the
100 picking laps (seeds 30000-30099). The student's cost includes the teacher's
recorded examples and starts with a trained teacher. The edited copy's cost
starts with the orange bar for the original copy.

Every number is a named constant below, with its source (paths from the repo root,
the repository root; the original source summary was
imitation-learning/distill-dagger/report/DATA.md; R is
imitation-learning/weight-edit/harness/runs/wse1/runs/budgeted10_r1). The full practice run and copying a
machine teacher must match section 3's
scoreboard script (make_fig_3_compare_01_cost_scoreboard.py); the script prints a warning if they differ.

Standard library only.
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_4_5_all_methods_side_by_side.py [png_dir]
Writes whitepaper/graphics/fig-4-5-all-methods-side-by-side.svg (760 wide). With png_dir it also
renders fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-4-5-all-methods-side-by-side.svg"

# ---------------------------------------------------------------------------
# Numbers. Laps are "finished of 100 new laps"; seconds are mean seconds per finished lap,
# 3 s added per cone hit; driving steps are decisions by a car, 25 a second; training passes
# are moments going once through the network as it learns (sample-passes).
# ---------------------------------------------------------------------------
LAPS_OF = 100

# Practice from scratch (the lidar car that learned by practice; section 3)
PRACTICE_LAPS = 99                  # DATA.md:656 (dev100, 99/100); DATA.md:415
PRACTICE_SECONDS = 44.52            # DATA.md:415 (dev100, 99, 44.52 s)
PRACTICE_STEPS = 17_000_000         # DATA.md:820
PRACTICE_PASSES = 84_684_800        # DATA.md:820

# Copying a machine teacher (lidar student of the perfect-information car; section 3)
STUDENT_LAPS = 95                   # imitation-learning/distill-dagger/rounds.csv:18 (dev100, finished 95 of 100)
STUDENT_SECONDS = 44.283            # imitation-learning/distill-dagger/rounds.csv:18 (mean_adjusted)
STUDENT_STEPS = 768_492             # DATA.md:815 (the teacher's demonstrations)
STUDENT_PASSES = 26_189_520         # DATA.md:815
assert STUDENT_STEPS < 1_000_000

# Copy of me (the lidar copy of my own driving)
COPY_LAPS = 0                       # imitation-learning/human-bc/results/pick_table.md:10 (picking laps, :3);
                                    # also imitation-learning/human-bc/results/score_cut_1s_mask.json:5
COPY_TRAIN_MOMENTS, COPY_HELDOUT_MOMENTS = 42_769, 11_319   # imitation-learning/human-bc/results/pick_table.md:32
MY_MOMENTS = 54_088                 # imitation-learning/human-bc/README.md:55 (my recorded moments, all of them)
COPY_PASSES = 1_240_301             # imitation-learning/human-bc/results/pick_table.md:34 (chosen copy, right column)
assert COPY_TRAIN_MOMENTS + COPY_HELDOUT_MOMENTS == MY_MOMENTS

# Copy of me, then weight edit (the AI model's ten test drives; no training)
EDIT_LAPS = 100                     # R/final_score.json:16 (picking laps 30000-30099, :8); R/run_summary.json:23
EDIT_SECONDS = 71.1234              # R/final_score.json:26 (mean_adjusted)
EDIT_STEPS = 905_558                # decisions summed over R/work/pass_001..010/laps.json, both cars
EDIT_SIM_STEPS = 1_810_475          # R/run_summary.json:94 (2 simulator steps per decision; the same sum of laps.json)
EDIT_PASSES = 0                     # no training: the edit only wrote numbers
assert EDIT_SIM_STEPS // 2 <= EDIT_STEPS <= EDIT_SIM_STEPS // 2 + 1000   # ends of runs can be one step short

# ---------------------------------------------------------------------------
# Look (page palette; colour roles from the section 4 fact sheet)
# ---------------------------------------------------------------------------
TEXT, MUTED, WHITE, DIVIDER, EDGE = st.TEXT, st.MUTED, st.WHITE, st.DIVIDER, st.GRID_LINE
PRACTICE = st.MUTED                 # #6b7280, practice
COPY = st.HIGHLIGHT                 # #c2410c, copies (the student, the copy of me)
EDIT = "#0f766e"                    # teal, weights written by hand
EDIT_PALE = "#f0fdfa"

W = st.WIDTH
LEFT = 16
CAR_X = LEFT + 15                   # car icon centre
NAME_X = LEFT + 40                  # row name text
NAME_SIZE, SUB_SIZE = 16, 15
HEAD_SIZE, HEAD_SUB_SIZE = 16, 13
VALUE_SIZE = 17
BAR_H = 24
MIN_W = 2.4                         # a part that is not zero is drawn at least this wide
GAP = 8                             # bar end to its number

# Columns: (left edge of the bars, longest bar in px)
COL_LAPS = (204, 48)
COL_SECS = (342, 48)
COL_STEPS = (480, 67.2)
COL_PASSES = (618, 65.6)

HEAD_Y, HEAD_SUB_Y = 24, 42
ROW_TOP0, ROW_H = 54, 58
N_ROWS = 4
NOTE_SIZE, NOTE_LEAD = 13, 18       # the muted note on lap sets under the table
NOTE_LINES = ("Reinforcement learning and imitation learning from a machine teacher share the 100 laps in Section 3.",
              "Imitation learning from my driving was tested on a different set of 100 laps, before and after the weight edit.",
              "The machine teacher row shows the cost of imitation learning with an already trained teacher.")
H = ROW_TOP0 + N_ROWS * ROW_H + 14 + NOTE_LEAD * len(NOTE_LINES)


def mil(v: float) -> str:
    """Millions as on the page: whole from 10M, one decimal below, two below 0.1M."""
    if v == 0:
        return "0"
    m = v / 1e6
    if m >= 10:
        return f"{round(m)}M"
    if m >= 0.1:
        return f"{m:.1f}M"
    return f"{m:.2f}M"


def car(cx: float, cy: float, colour: str) -> str:
    """Top-down car, nose to the right (as in fig-3-compare-01)."""
    return (f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)})"><rect x="-15" y="-8" width="30" height="16" '
            f'rx="5" fill="{colour}"/><rect x="2" y="-6" width="6" height="12" rx="2" fill="{WHITE}" '
            f'opacity="0.85"/></g>')


def rect(x: float, y: float, w: float, h: float, fill: str) -> str:
    return f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="{st.fmt(w)}" height="{st.fmt(h)}" fill="{fill}"/>'


def tspan(s: str, colour: str) -> str:
    return f'<tspan fill="{colour}">{s}</tspan>'


# One row each: name, second line and its colour, car colour, laps, seconds (None: no lap finished),
# stacked parts [(value, colour)] for steps and passes, and the label for each bar.
ROWS = [
    dict(name="Reinforcement", sub="learning", sub_colour=TEXT, sub_weight=700, sub_size=NAME_SIZE, car=PRACTICE,
         laps=PRACTICE_LAPS, secs=PRACTICE_SECONDS,
         steps=[(PRACTICE_STEPS, PRACTICE)], passes=[(PRACTICE_PASSES, PRACTICE)],
         steps_label=mil(PRACTICE_STEPS), passes_label=mil(PRACTICE_PASSES)),
    dict(name="Imitation learning", sub="a machine teacher", sub_colour=MUTED, sub_weight=400, car=COPY,
         laps=STUDENT_LAPS, secs=STUDENT_SECONDS,
         steps=[(STUDENT_STEPS, COPY)], passes=[(STUDENT_PASSES, COPY)],
         steps_label="under 1M", passes_label=mil(STUDENT_PASSES)),
    dict(name="Imitation learning", sub="from my driving", sub_colour=MUTED, sub_weight=400, car=COPY,
         laps=COPY_LAPS, secs=None,
         steps=[(MY_MOMENTS, COPY)], passes=[(COPY_PASSES, COPY)],
         steps_label=mil(MY_MOMENTS), passes_label=mil(COPY_PASSES)),
    dict(name="Imitation of me", sub="then weight edit", sub_colour=EDIT, sub_weight=700, car=EDIT,
         laps=EDIT_LAPS, secs=EDIT_SECONDS,
         steps=[(MY_MOMENTS, COPY), (EDIT_STEPS, EDIT)], passes=[(COPY_PASSES, COPY), (EDIT_PASSES, EDIT)],
         steps_label=tspan("copy", COPY) + " " + tspan(f"+ {mil(EDIT_STEPS)}", EDIT),
         passes_label=tspan("copy", COPY) + " " + tspan(f"+ {mil(EDIT_PASSES)}", EDIT)),
]
assert len(ROWS) == N_ROWS


def stacked(x0: float, y: float, scale: float, parts: list, label: str) -> list:
    """One stacked bar from x0 (each part not zero at least MIN_W wide) and its number after it."""
    out, x = [], x0
    for v, colour in parts:
        if v <= 0:
            continue
        w = max(MIN_W, v * scale)
        out.append(rect(x, y, w, BAR_H, colour))
        x += w
    lx = x + GAP if x > x0 else x0 + GAP
    out.append(st.text(lx, y + BAR_H / 2 + 6, label, VALUE_SIZE, TEXT, 700, escape=False))
    return out


def build() -> str:
    body = []
    rows_bottom = ROW_TOP0 + N_ROWS * ROW_H

    # The edit's row: a pale teal band, so the eye lands there first
    t5 = ROW_TOP0 + (N_ROWS - 1) * ROW_H
    body.append(f'<rect x="{LEFT - 8}" y="{t5 + 2}" width="{W - 2 * LEFT + 16}" height="{ROW_H - 4}" '
                f'rx="8" fill="{EDIT_PALE}"/>')

    # Dividers between the rows (none next to the band)
    for i in range(1, N_ROWS - 1):
        y = ROW_TOP0 + i * ROW_H
        body.append(f'<line x1="{LEFT}" y1="{y}" x2="{W - LEFT}" y2="{y}" stroke="{DIVIDER}" stroke-width="1"/>')

    # Column headings, a zero line under each column
    heads = ((COL_LAPS, "Laps finished", f"of {LAPS_OF} new laps"),
             (COL_SECS, "Seconds a lap", "lower is faster"),
             (COL_STEPS, "Driving steps", ""),
             (COL_PASSES, "Training passes", ""))
    for (x0, _), head, sub in heads:
        body.append(st.text(x0, HEAD_Y, head, HEAD_SIZE, TEXT, 700))
        if sub:
            body.append(st.text(x0, HEAD_SUB_Y, sub, HEAD_SUB_SIZE, MUTED))
        body.append(f'<line x1="{x0 - 0.5}" y1="{ROW_TOP0 + 6}" x2="{x0 - 0.5}" y2="{rows_bottom - 6}" '
                    f'stroke="{EDGE}" stroke-width="1"/>')

    laps_scale = COL_LAPS[1] / LAPS_OF
    secs_scale = COL_SECS[1] / max(r["secs"] for r in ROWS if r["secs"] is not None)
    steps_scale = COL_STEPS[1] / max(sum(v for v, _ in r["steps"]) for r in ROWS)
    passes_scale = COL_PASSES[1] / max(sum(v for v, _ in r["passes"]) for r in ROWS)

    for i, r in enumerate(ROWS):
        top = ROW_TOP0 + i * ROW_H
        bar_y = top + (ROW_H - BAR_H) / 2
        # Name block
        body.append(car(CAR_X, top + 20, r["car"]))
        body.append(st.text(NAME_X, top + 26, r["name"], NAME_SIZE, TEXT, 700))
        body.append(st.text(NAME_X, top + 46, r["sub"], r.get("sub_size", SUB_SIZE), r["sub_colour"], r["sub_weight"]))
        # Laps finished
        x0 = COL_LAPS[0]
        lw = r["laps"] * laps_scale
        if lw > 0:
            body.append(rect(x0, bar_y, max(MIN_W, lw), BAR_H, r["car"]))
        body.append(st.text(x0 + (max(MIN_W, lw) if lw > 0 else 0) + GAP, bar_y + BAR_H / 2 + 6,
                            str(r["laps"]), VALUE_SIZE, TEXT, 700))
        # Seconds a lap
        x0 = COL_SECS[0]
        if r["secs"] is None:
            body.append(st.text(x0 + GAP, bar_y + BAR_H / 2 + 5, "none finished", st.SIZE_SMALL + 1, MUTED))
        else:
            sw = r["secs"] * secs_scale
            body.append(rect(x0, bar_y, sw, BAR_H, r["car"]))
            body.append(st.text(x0 + sw + GAP, bar_y + BAR_H / 2 + 6, f'{r["secs"]:.1f} s', VALUE_SIZE, TEXT, 700))
        # Costs
        body += stacked(COL_STEPS[0], bar_y, steps_scale, r["steps"], r["steps_label"])
        body += stacked(COL_PASSES[0], bar_y, passes_scale, r["passes"], r["passes_label"])

    # The muted note on which laps each row was scored on
    for k, line in enumerate(NOTE_LINES):
        body.append(st.text(LEFT, rows_bottom + 14 + NOTE_SIZE + k * NOTE_LEAD, line, NOTE_SIZE, MUTED))

    title = "All the ways my car learned"
    desc = (f"Four lidar results. Each row reports finishers out of {LAPS_OF} test laps and the cost in steps and passes. "
            f"Reinforcement learning: {PRACTICE_LAPS} laps, {PRACTICE_SECONDS:.1f} s, "
            f"{mil(PRACTICE_STEPS)} driving steps, {mil(PRACTICE_PASSES)} training passes. "
            f"Imitation learning from a machine teacher: {STUDENT_LAPS} laps, {STUDENT_SECONDS:.1f} s, "
            f"under 1M driving steps and {mil(STUDENT_PASSES)} training passes with an already trained teacher. "
            f"Imitation learning from my driving: {COPY_LAPS} laps, {MY_MOMENTS:,} recorded driving moments and "
            f"{mil(COPY_PASSES)} passes. "
            f"Imitation of me, then weight edit: {EDIT_LAPS} laps at {EDIT_SECONDS:.1f} s, the copy plus {mil(EDIT_STEPS)} "
            f"steps of test drives and no new training passes. "
            + " ".join(NOTE_LINES[:2]))
    return st.document(W, H, title, desc, body)


def check_section_3() -> None:
    """Warn if rows 1-2 no longer match section 3's scoreboard script."""
    try:
        import make_fig_3_compare_01_cost_scoreboard as s3
    except Exception as e:  # the check is a guard, not a dependency
        print(f"note: could not read section 3's scoreboard script ({e})")
        return
    pairs = [("PRACTICE_LAPS", PRACTICE_LAPS), ("PRACTICE_STEPS", PRACTICE_STEPS),
             ("PRACTICE_PASSES", PRACTICE_PASSES), ("COPY_LAPS", STUDENT_LAPS),
             ("STUDENT_STEPS", STUDENT_STEPS), ("STUDENT_PASSES", STUDENT_PASSES)]
    for name, mine in pairs:
        theirs = getattr(s3, name, None)
        if theirs != mine:
            print(f"WARNING: section 3 has {name} = {theirs}, this figure uses {mine}")


def main() -> None:
    check_section_3()
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
