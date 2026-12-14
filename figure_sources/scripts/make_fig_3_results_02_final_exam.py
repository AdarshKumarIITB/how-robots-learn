"""Figure 3-results-02: the final exam of my three practice-trained cars, 1,000 new laps each.

Takeaway: on 1,000 laps never used before, the two cars with real sensors (lidar, bird's-eye
picture) did as well as the car given perfect information. The lidar car left the fewest laps
unfinished (13, against 41 and 44) and was a little slower (44.1 s a lap, against 43.0 and 43.2).

What the reader sees first: three bars of laps NOT finished, the lidar's clearly the shortest;
beside them, three bars of seconds per finished lap, drawn from zero, which look almost the same
(about 1 s on about 43 s). Laps not finished are drawn instead of laps finished because 956-987
on a 0-1,000 axis all look full; no axis is cut.

One bar per car per panel, final exam only: track seeds 50000-50999, one attempt per car, laps
never used by any tool or choice before (RL-Agent-V1/report/log.md:349-351). Each car keeps its
colour from the learning-curves figure (make_fig_3_results_01_learning_curves.py, BLUE, ORANGE,
GREY), and its name is written in that colour next to a car icon of that colour, as the curves
label their lines. Rows follow the order the page meets the cars (perfect information first,
then lidar and picture), so no row is sorted to the top as a winner.

Cut: the earlier 1,000 new laps (moved to the page text; still asserted below), p-values,
95% ranges, where the cars failed, raw lap time and cones, and the same-lap breakdown
(asserted below, left to the text).

Every number, checked in the repo (paths from the repo root apex/):
  Final exam, seeds 50000-50999 (files listed at RL-Agent-V1/report/log.md:351), drawn
    Perfect information 956 of 1,000, 43.19 s   log.md:354
        RL-Agent-V1/analysis/robust_test/scores/exam1000_privileged.json
    Lidar               987 of 1,000, 44.09 s   log.md:352
        RL-Agent-V1/analysis/robust_test/scores/exam1000_lidar_dc1M.json
    Bird's-eye picture  959 of 1,000, 43.03 s   log.md:353
        RL-Agent-V1/analysis/robust_test/scores/exam1000_picture_13M.json
  Not drawn, asserted for the page text:
    Same laps, recomputed from the per-lap records (log.md:355-356):
      lidar vs perfect information: 945 laps both finished, lidar 0.74 s slower on them;
      42 laps only the lidar finished, 11 only the perfect-information car finished.
      picture vs perfect information: 37 vs 34 laps (a tie); picture 0.20 s faster.
    Earlier 1,000 new laps, seeds 40000-40999, the same three models:
      Perfect information 975, 43.28 s   log.md:336
          RL-Agent-V1/analysis/robust_test/scores/fresh1000_privileged_best.json
      Lidar               978, 43.85 s   log.md:332 (same model as the exam one: frozen copy, log.md:331)
          RL-Agent-V1/analysis/lidar_hairpin/scores/fresh1000_lidar_dc16M_1M.json
      Bird's-eye picture  962, 43.10 s   log.md:336
          RL-Agent-V1/analysis/robust_test/scores/fresh1000_picture_13M.json
  Seconds per finished lap = "mean_adjusted" in each file: the average, over finished laps, of
  lap time plus 3 s per cone hit plus 1 s per second off track (the score of figure 2-3,
  whitepaper/whitepaper.html:176), so penalties are included.

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_results_02_final_exam.py [png_dir]
Writes whitepaper/graphics/fig-3-results-02-final-exam.svg (760 wide). With png_dir it also
renders fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import make_fig_3_rl_style as st

ROOT = Path(__file__).resolve().parents[2]          # apex/
OUT = st.output_dir() / "fig-3-results-02-final-exam.svg"
SCORES = ROOT / "docs" / "results"

# ---------------------------------------------------------------------------
# Data: read straight from the score files (each: n, n_finished, mean_adjusted, episodes)
# ---------------------------------------------------------------------------
# Final exam, seeds 50000-50999 (RL-Agent-V1/report/log.md:349-356): drawn
EXAM_FILES = {
    "perfect": SCORES / "exam1000_privileged.json",     # apex/RL-Agent-V1/analysis/robust_test/scores/exam1000_privileged.json
    "lidar": SCORES / "exam1000_lidar_dc1M.json",       # apex/RL-Agent-V1/analysis/robust_test/scores/exam1000_lidar_dc1M.json
    "picture": SCORES / "exam1000_picture_13M.json",    # apex/RL-Agent-V1/analysis/robust_test/scores/exam1000_picture_13M.json
}
# Earlier 1,000 new laps, seeds 40000-40999 (log.md:331-336): not drawn, checked for the page text
EARLIER_FILES = {
    "perfect": SCORES / "fresh1000_privileged_best.json",    # apex/RL-Agent-V1/analysis/robust_test/scores/fresh1000_privileged_best.json
    "lidar": SCORES / "fresh1000_lidar_dc16M_1M.json",     # apex/RL-Agent-V1/analysis/lidar_hairpin/scores/fresh1000_lidar_dc16M_1M.json
    "picture": SCORES / "fresh1000_picture_13M.json",        # apex/RL-Agent-V1/analysis/robust_test/scores/fresh1000_picture_13M.json
}


def load(path: Path, seeds: str) -> dict:
    """One car on one lap set: laps, finished, not finished, seconds per finished lap, per-lap records."""
    d = json.loads(path.read_text(encoding="utf-8"))
    laps = {e["seed"]: e for e in d["episodes"]}
    done = [e for e in laps.values() if e["finished"]]
    assert d["seeds"] == seeds and d["n"] == len(laps) == 1000, path
    assert d["n_finished"] == len(done), path
    mean = sum(e["adjusted"] for e in done) / len(done)
    assert abs(mean - d["mean_adjusted"]) < 1e-6, path
    return {"n": d["n"], "finished": d["n_finished"], "missed": d["n"] - d["n_finished"],
            "score": d["mean_adjusted"], "laps": laps}


def same_laps(a: dict, b: dict) -> tuple:
    """(laps both finished, only a finished, only b finished, a minus b in s where both finished)."""
    assert a["laps"].keys() == b["laps"].keys()
    both = [s for s in a["laps"] if a["laps"][s]["finished"] and b["laps"][s]["finished"]]
    only_a = sum(1 for s in a["laps"] if a["laps"][s]["finished"] and not b["laps"][s]["finished"])
    only_b = sum(1 for s in a["laps"] if b["laps"][s]["finished"] and not a["laps"][s]["finished"])
    diff = sum(a["laps"][s]["adjusted"] - b["laps"][s]["adjusted"] for s in both) / len(both)
    return len(both), only_a, only_b, diff


EXAM = {k: load(p, "50000-50999") for k, p in EXAM_FILES.items()}

# Headline values, as in RL-Agent-V1/report/log.md:352-354
for name, fin, score in (("perfect", 956, 43.19), ("lidar", 987, 44.09), ("picture", 959, 43.03)):
    assert EXAM[name]["finished"] == fin and round(EXAM[name]["score"], 2) == score, name
# Not drawn; for the page text. Same-lap comparisons on the exam laps, log.md:355-356
_b, _a, _p, _d = same_laps(EXAM["lidar"], EXAM["perfect"])
assert (_b, _a, _p, round(_d, 2)) == (945, 42, 11, 0.74)
_b, _a, _p, _d = same_laps(EXAM["picture"], EXAM["perfect"])
assert (_a, _p, round(_d, 2)) == (37, 34, -0.20)
# Not drawn; for the page text. The earlier 1,000 new laps, log.md:332, :336
for name, fin, score in (("perfect", 975, 43.28), ("lidar", 978, 43.85), ("picture", 962, 43.10)):
    earlier = load(EARLIER_FILES[name], "40000-40999")
    assert earlier["finished"] == fin and round(earlier["score"], 2) == score, name

# ---------------------------------------------------------------------------
# Look: each car keeps its colour from the learning-curves figure (fig-3-results-01)
# ---------------------------------------------------------------------------
CARS = [  # top to bottom, in the order the page meets the cars
    ("perfect", "Perfect information", "#1d4ed8"),
    ("lidar", "Lidar", "#c2410c"),
    ("picture", "Bird's-eye picture", "#6b7280"),
]
TEXT, MUTED, WHITE, RULE = st.TEXT, st.MUTED, st.WHITE, st.DIVIDER

W = st.WIDTH
CAR_X, NAME_X = 30, 52           # car icon centre, car name
HEAD_Y, NOTE_Y = 26, 45          # panel heading baseline, its small second line
ROW_TOP, ROW_PITCH = 64, 66      # top of the first bar; row to row
BAR = 28                         # bar height
P1_X, P1_PX = 234, 4.4           # laps not finished: left edge, px per lap
P2_X, P2_PX = 512, 3.5           # seconds per finished lap: left edge, px per second
TICKS1, TICKS2 = (0, 20, 40), (0, 20, 40)
NAME_SIZE, SUB_SIZE, HEAD_SIZE, NUM_SIZE = 17, 14, 16, 16


def halo(svg: str) -> str:
    """White outline behind text so grid lines never cut through it."""
    return svg.replace("<text ", f'<text stroke="{WHITE}" stroke-width="4" stroke-linejoin="round" paint-order="stroke" ', 1)


def car(cx: float, cy: float, colour: str) -> str:
    """Top-down car, nose to the right (the car motif of figure 3-compare-01)."""
    return (f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)})"><rect x="-14" y="-7.5" width="28" '
            f'height="15" rx="5" fill="{colour}"/><rect x="2" y="-5.5" width="6" height="11" rx="2" '
            f'fill="{WHITE}" opacity="0.85"/></g>')


def rect(x: float, y: float, w: float, h: float, fill: str) -> str:
    return (f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="{st.fmt(w)}" height="{st.fmt(h)}" '
            f'rx="2" fill="{fill}"/>')


def panel_axis(x0: float, px: float, ticks: tuple, unit: str, y_top: float, y_bot: float) -> list:
    """Light vertical grid lines with their values under the last row."""
    out = []
    for i, t in enumerate(ticks):
        x = x0 + t * px
        out.append(f'<line x1="{st.fmt(x)}" y1="{st.fmt(y_top)}" x2="{st.fmt(x)}" y2="{st.fmt(y_bot)}" '
                   f'stroke="{st.GRID_LINE if t == 0 else RULE}" stroke-width="1"/>')
        words = f"{t}{unit}" if i == len(ticks) - 1 else f"{t}"
        out.append(st.text(x, y_bot + 17, words, st.SIZE_SMALL, MUTED, 400, "middle"))
    return out


def build() -> str:
    body = []
    y_top = ROW_TOP - 8
    y_bot = ROW_TOP + (len(CARS) - 1) * ROW_PITCH + BAR + 8

    # Panel headings and axes. The seconds heading uses the words of the learning-curves figure.
    body.append(st.text(P1_X, HEAD_Y, "Laps not finished, of 1,000", HEAD_SIZE, TEXT, 600))
    body.append(st.text(P1_X, NOTE_Y, "fewer is better", st.SIZE_SMALL, MUTED))
    body.append(st.text(P2_X, HEAD_Y, "Seconds per finished lap", HEAD_SIZE, TEXT, 600))
    body.append(st.text(P2_X, NOTE_Y, "penalties included, lower is faster", st.SIZE_SMALL, MUTED))
    body += panel_axis(P1_X, P1_PX, TICKS1, " laps", y_top, y_bot)
    body += panel_axis(P2_X, P2_PX, TICKS2, " s", y_top, y_bot)

    for i, (key, name, colour) in enumerate(CARS):
        top = ROW_TOP + i * ROW_PITCH
        ex = EXAM[key]

        # Car icon and name in the car's colour, laps finished under the name
        body.append(car(CAR_X, top + 8, colour))
        body.append(st.text(NAME_X, top + 14, name, NAME_SIZE, colour, 700))
        body.append(st.text(NAME_X, top + 35,
                            f'<tspan font-weight="700" fill="{TEXT}">{ex["finished"]}</tspan> of 1,000 finished',
                            SUB_SIZE, MUTED, escape=False))

        # Laps not finished, and seconds per finished lap from zero
        mid = top + BAR / 2 + 5.5
        w1, w2 = ex["missed"] * P1_PX, ex["score"] * P2_PX
        body.append(rect(P1_X, top, w1, BAR, colour))
        body.append(halo(st.text(P1_X + w1 + 7, mid, f'{ex["missed"]}', NUM_SIZE, TEXT, 700)))
        body.append(rect(P2_X, top, w2, BAR, colour))
        body.append(halo(st.text(P2_X + w2 + 7, mid, f'{ex["score"]:.1f} s', NUM_SIZE, TEXT, 700)))

    height = y_bot + 30
    return st.document(W, height, "The final exam: 1,000 new laps", alt_text(), body)


def alt_text() -> str:
    F, L, P = EXAM["perfect"], EXAM["lidar"], EXAM["picture"]
    return (
        "The final exam of my three cars: 1,000 new laps, one try each. "
        f"Left, laps not finished out of 1,000: perfect information {F['missed']} "
        f"({F['finished']} finished), lidar {L['missed']} ({L['finished']} finished), "
        f"bird's-eye picture {P['missed']} ({P['finished']} finished). "
        "Right, seconds per finished lap, penalties included: "
        f"perfect information {F['score']:.1f}, lidar {L['score']:.1f}, "
        f"bird's-eye picture {P['score']:.1f}. "
        "These bars start at zero and look almost the same.")


def main() -> None:
    svg = build()
    OUT.write_text(svg, encoding="utf-8")
    print(OUT)
    print(alt_text())


if __name__ == "__main__":
    main()
