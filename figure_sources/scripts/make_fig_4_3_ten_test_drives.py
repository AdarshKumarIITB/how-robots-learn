"""Figure 4-3: ten test drives.

Drive by drive, the AI model tested an edit, read what went wrong and tried a change.
In ten test drives it went from 0 to 64 of 64 practice runs finished, with no training. Tries that
did not help were dropped. The unedited copy, driving the same runs, finished 0 every time.

Shape, top to bottom:
  - Ten rows, one per test drive: drive number, what it tried, a progress bar of finished runs out
    of 64 (teal = kept, grey hatching = dropped), then what still went wrong (or why it was dropped).
    Reading down, each "what went wrong" sits right above the next drive's fix.
  - Last row: the unedited copy on the same runs, an empty bar and an orange 0.
Cut on purpose: the six finished parts and their switch-off results (figure 4-4), lap times,
driving steps, the two one-message tries with no test drives (the text carries them), the 85 number
checks between drives, run seeds and the line/approach split of drives 1-3.

Every number, checked (paths from the repo root; R = imitation-learning/weight-edit/harness/runs/wse1/
runs/budgeted10_r1/):
  - Finished of 64 for each drive, edited car: R/work/pass_001..010/summary.json, edited.all.finished
    (0, 0, 50, 55, 60, 59, 54, 60, 64, 64) and edited.all.laps (64 each).
  - Unedited copy: original.all.finished = 0 in all ten summary.json files.
  - Kept or dropped: drive 1 REJECTED (notes.md:11), drive 2 REJECTED (notes.md:12), drive 6 "no
    measurable gain" (notes.md:57) and the next car E8 is E5 without that limiter (notes.md:68),
    drive 7 REJECTED (notes.md:65-66), drive 8 = drive 5's car + the brake cap only (notes.md:68), on
    the exact runs of drive 6 (notes.md:69, :71; the run lists in pass_006 and pass_008 laps.json match),
    drive 10 on 64 runs never used before (notes.md:85-86; its laps.json shares no run with drives 1-9).
  - What still went wrong:
      drive 1: 64 of 64 crashed (pass_001 summary.json edited.all.crashes = 64).
      drive 2: 57 crashed, 7 stalled (pass_002 summary.json).
      drive 3: 0 crashes, 14 stalls, 11 of them on the wet patch (notes.md:13-14).
      drive 4: remaining failures on or near wet bends, too fast (notes.md:41-42).
      drive 5: all 4 failures a spin from hard braking on dry road (notes.md:50-51).
      drive 8: weave and spin at 23-27 m/s, about 83-97 km/h (notes.md:72-73).
      drive 9: 64 of 64, 0 crashes, 0 stalls (notes.md:79).

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_4_3_ten_test_drives.py [png_dir]
Writes whitepaper/graphics/fig-4-3-ten-test-drives.svg (760 wide). With png_dir it also renders
fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-4-3-ten-test-drives.svg"

# ---------------------------------------------------------------------------
# Numbers (sources in the docstring; R = .../wse1/runs/budgeted10_r1/)
# ---------------------------------------------------------------------------
RUNS = 64                                          # R/work/pass_00N/summary.json edited.all.laps
FINISHED = (0, 0, 50, 55, 60, 59, 54, 60, 64, 64)  # R/work/pass_001..010/summary.json edited.all.finished
COPY_FINISHED = (0,) * 10                          # same files, original.all.finished
DROPPED = {1, 2, 6, 7}                             # notes.md:11, :12, :57 with :68, :65-66
assert len(FINISHED) == len(COPY_FINISHED) == 10
assert all(0 <= f <= RUNS for f in FINISHED) and FINISHED[-1] == RUNS
assert not any(COPY_FINISHED)

# One row per drive: what it added, then what still went wrong (or why it was dropped).
DRIVES = (
    ("Hide its last pedal",           "all crashed"),                # pass_001 crashes 64
    ("Speed control on old wiring",   "crashed or stalled"),         # pass_002: 57 crashes, 7 stalls
    ("Rules for speed and steering",  "stalls, mostly on wet road"),  # notes.md:13-20
    ("Wet-road switch",               "too fast into wet bends"),     # notes.md:41-42
    ("Gentle wet speed, early brake", "spins under hard braking"),    # notes.md:50-51
    ("Softer brake in a slide",       "no gain"),                     # notes.md:57
    ("Drive 6 + brake cap",           "worse"),                       # notes.md:65-66
    ("Drive 5 + brake cap only",      "spins at high speed"),         # notes.md:71-73
    ("Spin damper",                   "none"),                        # notes.md:79
    ("Same car, 64 new runs",         "none"),             # notes.md:85-86
)
assert len(DRIVES) == len(FINISHED)

# ---------------------------------------------------------------------------
# Look (section 4 colour roles: the copy orange, the hand-written edit teal)
# ---------------------------------------------------------------------------
TEXT, MUTED, WHITE, DIVIDER, EDGE = st.TEXT, st.MUTED, st.WHITE, st.DIVIDER, st.EDGE
TEAL = "#0f766e"
ORANGE = st.HIGHLIGHT
TRACK = st.NEUTRAL_TINT                                   # empty part of a bar: runs not finished

W = st.WIDTH
LEFT, RIGHT = 16, W - 16
NUM_X = 34                  # drive number (centre)
LABEL_X = 60                # what it added
BAR_X = 292                 # left end of every bar
BAR_W = 224                 # 64 runs = 224 px (3.5 px a run)
BAR_H = 16
COUNT_X = BAR_X + BAR_W + 12  # finished count, aligned
NOTE_X = COUNT_X + 34       # what still went wrong
ROW_H = 31

HEAD_Y = 24                      # column headings baseline
ROWS_Y = HEAD_Y + 12              # top of the first drive row


def rect(x, y, w, h, fill, stroke=None, rx=0, extra=""):
    s = f' stroke="{stroke}" stroke-width="1.25"' if stroke else ""
    return (f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="{st.fmt(w)}" height="{st.fmt(h)}" '
            f'rx="{st.fmt(rx)}" fill="{fill}"{s}{extra}/>')


def hline(x1, x2, y, colour=DIVIDER, width=1):
    return (f'<line x1="{st.fmt(x1)}" y1="{st.fmt(y)}" x2="{st.fmt(x2)}" y2="{st.fmt(y)}" '
            f'stroke="{colour}" stroke-width="{width}"/>')


def hatch_defs() -> str:
    return (f'<defs><pattern id="fig43-dropped" width="6" height="6" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{WHITE}"/>'
            f'<line x1="0" y1="0" x2="0" y2="6" stroke="{EDGE}" stroke-width="2.4"/></pattern></defs>')


def bar(y, finished, kind):
    """Progress bar: grey track = all 64 runs; fill = runs finished."""
    out = [rect(BAR_X, y, BAR_W, BAR_H, TRACK, None, 3)]
    w = BAR_W * finished / RUNS
    if w > 0:
        if kind == "kept":
            out.append(rect(BAR_X, y, w, BAR_H, TEAL, None, 3))
        else:
            out.append(rect(BAR_X + 0.6, y + 0.6, w - 1.2, BAR_H - 1.2, "url(#fig43-dropped)", EDGE, 3))
    return out


def rows() -> list:
    out = [st.text(NUM_X, HEAD_Y, "Drive", st.SIZE_SMALL, MUTED, 600, "middle"),
           st.text(LABEL_X, HEAD_Y, "What it tried", st.SIZE_SMALL, MUTED, 600),
           st.text(BAR_X, HEAD_Y, f"Runs finished, of {RUNS}", st.SIZE_SMALL, MUTED, 600),
           st.text(NOTE_X, HEAD_Y, "What still went wrong", st.SIZE_SMALL, MUTED, 600),
           hline(LEFT, RIGHT, HEAD_Y + 7)]
    for i, ((added, note), fin) in enumerate(zip(DRIVES, FINISHED)):
        n = i + 1
        top = ROWS_Y + i * ROW_H
        mid = top + ROW_H / 2
        dropped = n in DROPPED
        ink = MUTED if dropped else TEXT
        out.append(st.text(NUM_X, mid + 5.5, str(n), st.SIZE_KEY, ink, 700, "middle"))
        out.append(st.text(LABEL_X, mid + 5.5, added, st.SIZE_KEY, ink, 400 if dropped else 600))
        out += bar(mid - BAR_H / 2, fin, "dropped" if dropped else "kept")
        out.append(st.text(COUNT_X, mid + 6, str(fin), st.SIZE_KEY + 1,
                           MUTED if dropped else TEAL, 700))
        if dropped:
            s = (f'{note}, <tspan font-weight="700" fill="{TEXT}">dropped</tspan>')
            out.append(st.text(NOTE_X, mid + 5, s, st.SIZE_SMALL, MUTED, escape=False))
        elif n == len(DRIVES):
            s = (f'{note}, <tspan font-weight="700" fill="{TEAL}">submitted</tspan>')
            out.append(st.text(NOTE_X, mid + 5, s, st.SIZE_SMALL, MUTED, escape=False))
        else:
            out.append(st.text(NOTE_X, mid + 5, note, st.SIZE_SMALL, MUTED))
    # The unedited copy, quietly, under the drives
    y = ROWS_Y + 10 * ROW_H + 8
    out.append(hline(LEFT, RIGHT, y))
    mid = y + 8 + ROW_H / 2
    out.append(st.text(LABEL_X, mid + 5.5, "Unedited copy, same runs", st.SIZE_KEY, ORANGE, 600))
    out += bar(mid - BAR_H / 2, 0, "kept")
    out.append(st.text(COUNT_X, mid + 6, "0", st.SIZE_KEY + 1, ORANGE, 700))
    out.append(st.text(NOTE_X, mid + 5, "in all ten drives", st.SIZE_SMALL, MUTED))
    return out, mid + 26


def build() -> str:
    r, h = rows()
    body = [hatch_defs(), *r]
    kept = [n for n in range(1, 11) if n not in DROPPED]
    title = "Ten test drives"
    desc = (f"Ten test drives of {RUNS} "
            f"runs each, the same runs for both cars. Runs finished: " +
            ", ".join(f"drive {n}: {f}{' (dropped)' if n in DROPPED else ''}" for n, f in
                      zip(range(1, 11), FINISHED)) +
            f". Kept drives: {', '.join(map(str, kept))}. The unedited copy finished 0 in all ten drives.")
    return st.document(W, h, title, desc, body)


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
