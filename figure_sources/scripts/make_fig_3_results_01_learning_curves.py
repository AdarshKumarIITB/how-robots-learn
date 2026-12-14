"""Figure 3 results 01: how the three practice-trained cars learned, test by test.

Takeaway: within 2 million practice steps every car could already finish most of the 100 test
laps, but slowly. Most of the next 10 to 15 million steps bought speed: each lap got 8 to 12 s
faster than at the first test, to about 43 s, with big dips on the way. The lidar car kept pace
with the car given perfect information.

Plan
  Reader sees first: two stacked panels on one x axis (millions of driving steps, 0 to 22).
    Top, laps finished of the same 100 test laps: jagged lines that reach 90 to 100.
    Bottom, average seconds per finished lap: three lines falling from 51-56 s to about 43 s.
    The bottom panel is the one that teaches something new: in the top panel the lidar car
    looks done at 2M steps (98 of 100); only the times show it kept learning for 15M more.
  Each line is the lineage of the car I kept and ends at that car (a dot with its value).
    What the same run did after it is drawn faint and dashed, so no kept peak looks typical
    (the picture car's 96 at 13M was followed by 84 to 96).
  Milestones on the figure: the kept cars (big dots with their values); the 2M-step point, a
    dashed guide through both panels (most laps, but slow); the big dips (the lidar car's 44 and
    47); the last stage (a crash cost 100 points, not 5) as a bracket in each car's colour for
    the two cars that had one; "8 to 12 s faster per lap" in the time panel.
  A short note says there is no test before 1M steps and that the kept cars were picked on
    these same 100 laps, so they are a little lucky.
  Cut: the 1,000-lap exam (its own figure), every side run and dead branch, the "final"
    rows of the lidar and picture runs, raw lap times, cone counts, hours.

Data (paths from the repo root; all rows have test == "sel100", the 100 test laps, track seeds
30000-30099, the same for all three cars: RL-Agent-V1/src/evalset.py:11,
RL-PPO-Privileged-inputs/src/evalset.py:11). "finished" = laps finished of "laps" (100);
"mean_adjusted" = average lap time of the finished laps, plus 3 s per cone and 1 s per second
off track.
  Perfect information, RL-PPO-Privileged-inputs/data/runs_table.csv
    stage 1, run 20261027T032422Z-v3s21, ckpt_1000000..ckpt_20000000: lines 46-65
      (27 of 100 at 55.51 s at 1M, line 46; 61 at 51.69 s at 2M, line 47; 38 at 3M, line 48;
      first 90 or more at 11M, 96, line 56); its "final" row at 20,008,960 steps: line 66.
    last stage, run 20261027T182829Z-C_wetbend_s21, started from 20,008,960 steps:
      ckpt_1000000, line 89 = the kept car, 98 of 100 at 43.45 s, drawn at 21,008,960;
      ckpt_2000000, line 91 (98, 43.67 s), drawn faint at 22,008,960.
  Lidar, RL-Agent-V1/runs_table.csv
    stage 1, run v1_lidar_s2, ckpt_1000000..ckpt_16000000: lines 3, 6, 9, 12, 15, 18, 20, 23,
      31, 42, 54, 68, 74, 75, 77, 79 (91 at 54.75 s at 1M, line 3; 98 at 50.19 s at 2M,
      line 6; 44 at 9M, line 31; 47 at 13M, line 74; 94 at 44.52 s at 16M, line 79).
    last stage, run ft_v1_lidar_s2_16000000_dc_wb100_3M, started from the 16M car, drawn at
      16M + its steps: ckpt_250000..ckpt_1000000, lines 98, 100, 102, 103; line 103 = the kept
      car, 100 of 100 at 43.65 s at 17M; ckpt_1250000..ckpt_3000000, lines 104-111, faint.
  Bird's-eye picture, RL-Agent-V1/runs_table.csv, run v1_picture_s3
    ckpt_1000000..ckpt_13000000: lines 4, 7, 10, 14, 17, 21, 26, 36, 50, 64, 73, 76, 78
      (38 at 50.99 s at 1M, line 4; 75 at 48.35 s at 2M, line 7; 53 at 7M, line 26;
      line 78 = the kept car, 96 of 100 at 42.60 s at 13M);
    ckpt_14000000..ckpt_20000000: lines 80, 82, 84, 86, 90, 91, 92, faint. No last stage.
  Last stage, what changed (both cars): a crash cost 100 points (rl2/src/reward_c.py:34,
    RL-Agent-V1/src/reward_c.py:34) instead of 5 in stage 1 (reward "B1": RL-Agent-V1/src/
    envs.py:130, rl2/src/envs.py:125; RL-Agent-V1/src/reward_b.py:75), and practice often
    started just before a bend with the wet patch on it (rl2/runs/20261027T182829Z-C_wetbend_s21/
    config.yaml:13, restart_p_wet_bend 0.5; RL-Agent-V1/runs/ft_v1_lidar_s2_16000000_dc_wb100_3M/
    config.json, restart_p_wet_bend 1.0). The lidar car's judging part also got its own copy of
    the seeing layers (same config.json, decouple_critic true); not shown on the figure.
  Left out on purpose: the lidar scratch run after 16M (lines 81, 83, 85, 87, 88: a dead branch), every other
    lidar run, the picture fine-tune runs (ft_*picture*), the "final" rows of v1_lidar_s2 and
    v1_picture_s3, and the dev100 rows. No test exists before 1M steps (checkpoints every 1M).

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_results_01_learning_curves.py [png_dir]
Writes whitepaper/graphics/fig-3-results-01-learning-curves.svg (760 wide). With png_dir it also
renders fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import csv
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import make_fig_3_rl_style as st

REPO = Path(__file__).resolve().parents[2]
OUT = st.output_dir() / "fig-3-results-01-learning-curves.svg"
PRIV_CSV = REPO / "RL-PPO-Privileged-inputs" / "data" / "runs_table.csv"   # perfect information
V1_CSV = REPO / "RL-Agent-V1" / "runs_table.csv"                           # lidar and picture
TEST = "sel100"                                                             # the 100 test laps
M = 1_000_000


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(path: Path) -> list[dict]:
    """All rows of a runs table, each with its line number in the file (header = line 1)."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            row["line"] = reader.line_num
            rows.append(row)
    return rows


def row_of(rows: list[dict], run: str, ckpt: str) -> dict:
    hits = [r for r in rows if r["run"] == run and r["checkpoint"] == ckpt and r["test"] == TEST]
    assert len(hits) == 1, (run, ckpt, len(hits))
    assert int(hits[0]["laps"]) == 100, hits[0]
    return hits[0]


def point(rows: list[dict], run: str, steps: int, x0: int = 0) -> tuple:
    """(x in driving steps, laps finished of 100, mean adjusted seconds, csv line)."""
    r = row_of(rows, run, f"ckpt_{steps}")
    assert int(r["steps"]) == steps, r
    return (x0 + steps, int(r["finished"]), float(r["mean_adjusted"]), r["line"])


priv_rows, v1_rows = load(PRIV_CSV), load(V1_CSV)

# Perfect information: stage 1, its final row, then the last stage (C_wetbend).
P_RUN, P_LAST = "20261027T032422Z-v3s21", "20261027T182829Z-C_wetbend_s21"
p_final = row_of(priv_rows, P_RUN, "final")
P_START = int(p_final["steps"])                                    # 20,008,960, line 66
PRIV = [point(priv_rows, P_RUN, k * M) for k in range(1, 21)]
PRIV.append((P_START, int(p_final["finished"]), float(p_final["mean_adjusted"]), p_final["line"]))
PRIV.append(point(priv_rows, P_LAST, 1 * M, P_START))             # kept car, line 89
PRIV_AFTER = [PRIV[-1], point(priv_rows, P_LAST, 2 * M, P_START)]  # line 91, not kept

# Lidar: stage 1 to 16M, then the last stage from the 16M car (every 250k steps).
L_RUN, L_LAST = "v1_lidar_s2", "ft_v1_lidar_s2_16000000_dc_wb100_3M"
LIDAR = [point(v1_rows, L_RUN, k * M) for k in range(1, 17)]
LIDAR += [point(v1_rows, L_LAST, k * 250_000, 16 * M) for k in range(1, 5)]   # kept = 1M in
LIDAR_AFTER = [LIDAR[-1]] + [point(v1_rows, L_LAST, k * 250_000, 16 * M) for k in range(5, 13)]

# Bird's-eye picture: one run, kept at 13M; what came after is drawn faint.
C_RUN = "v1_picture_s3"
PIC = [point(v1_rows, C_RUN, k * M) for k in range(1, 14)]
PIC_AFTER = [PIC[-1]] + [point(v1_rows, C_RUN, k * M) for k in range(14, 21)]

# The values handed over as verified (path:line in the docstring).
assert [p[1] for p in PRIV] == [27, 61, 38, 70, 51, 77, 83, 85, 83, 89, 96, 94, 94, 92, 90, 91,
                                92, 92, 94, 98, 98, 98]
assert [p[1] for p in LIDAR[:16]] == [91, 98, 85, 73, 82, 85, 79, 80, 44, 84, 78, 87, 47, 91, 88, 94]
assert [p[1] for p in LIDAR[16:]] == [94, 98, 98, 100]
assert [p[1] for p in PIC + PIC_AFTER[1:]] == [38, 75, 78, 65, 79, 72, 53, 75, 66, 77, 83, 86, 96,
                                               94, 90, 91, 84, 96, 92, 93]
assert P_START == 20_008_960 and p_final["line"] == 66
assert PRIV[-1] == (21_008_960, 98, 43.45, 89)                      # kept perfect-information car
assert LIDAR[-1] == (17_000_000, 100, 43.65, 103)                   # kept lidar car
assert PIC[-1] == (13_000_000, 96, 42.60, 78)                       # kept picture car
# The csv lines cited in the docstring.
assert [p[3] for p in PRIV] == list(range(46, 67)) + [89] and PRIV_AFTER[-1][3] == 91
assert [p[3] for p in LIDAR] == [3, 6, 9, 12, 15, 18, 20, 23, 31, 42, 54, 68, 74, 75, 77, 79,
                                 98, 100, 102, 103]
assert [p[3] for p in LIDAR_AFTER[1:]] == list(range(104, 112))
assert [p[3] for p in PIC + PIC_AFTER[1:]] == [4, 7, 10, 14, 17, 21, 26, 36, 50, 64, 73, 76, 78,
                                               80, 82, 84, 86, 90, 91, 92]
assert (PRIV[0][2], LIDAR[0][2], PIC[0][2]) == (55.51, 54.75, 50.99)  # first test, 1M steps
assert (PRIV[1][2], LIDAR[1][2], PIC[1][2]) == (51.69, 50.19, 48.35)  # 2M steps
assert (PRIV[1][1], LIDAR[1][1], PIC[1][1]) == (61, 98, 75)
GAINS = [first[2] - kept[2] for first, kept in ((PRIV[0], PRIV[-1]), (LIDAR[0], LIDAR[-1]),
                                                (PIC[0], PIC[-1]))]
assert 8 <= min(GAINS) and max(GAINS) <= 12.1, GAINS                 # 12.06, 11.10, 8.39 s

# ---------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------
TEXT, MUTED, WHITE, DIVIDER = st.TEXT, st.MUTED, st.WHITE, st.DIVIDER
BLUE, ORANGE, GREY = "#1d4ed8", "#c2410c", "#6b7280"   # perfect information, lidar, picture
NAME_SIZE, NOTE_SIZE, HEAD_SIZE = 15, 13, 15

W = st.WIDTH
X0, X1, XMAX = 52, 726, 22          # px of 0 and of XMAX million steps
T_HEAD, T_TOP, T_BOT = 20, 66, 246  # top panel: heading baseline, y of 100 laps, y of 0 laps
B_HEAD, B_TOP, B_BOT = 292, 322, 475  # bottom panel: heading, y of 56 s, y of 38 s
S_LO, S_HI = 38, 56
H = 583


def X(steps: float) -> float:
    return X0 + (X1 - X0) * steps / (XMAX * M)


def YL(laps: float) -> float:
    return T_BOT - (T_BOT - T_TOP) * laps / 100


def YS(sec: float) -> float:
    return B_BOT - (B_BOT - B_TOP) * (sec - S_LO) / (S_HI - S_LO)


def one_decimal(v: float) -> str:
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def htext(x, y, s, size=NOTE_SIZE, colour=TEXT, weight=400, anchor="start") -> str:
    """Text with a white halo, so it stays readable where it meets a line."""
    t = st.text(x, y, s, size, colour, weight, anchor)
    return t.replace("<text ", f'<text stroke="{WHITE}" stroke-width="4" stroke-linejoin="round" '
                               f'paint-order="stroke" ', 1)


def line(pts: list, colour: str, width: float = 2.25, dash: str | None = None,
         opacity: float = 1, halo: bool = True) -> str:
    d = " ".join(f"{'M' if i == 0 else 'L'}{st.fmt(x)},{st.fmt(y)}" for i, (x, y) in enumerate(pts))
    out = []
    if halo:
        out.append(f'<path d="{d}" fill="none" stroke="{WHITE}" stroke-width="{width + 3}" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" '
               f'stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}"{extra}/>')
    return "".join(out)


def dots(pts: list, colour: str, r: float = 2.6) -> str:
    return "".join(f'<circle cx="{st.fmt(x)}" cy="{st.fmt(y)}" r="{r}" fill="{colour}"/>' for x, y in pts)


def kept_dot(x: float, y: float, colour: str) -> str:
    return f'<circle cx="{st.fmt(x)}" cy="{st.fmt(y)}" r="5.5" fill="{colour}" stroke="{WHITE}" stroke-width="2"/>'


def leader(x1, y1, x2, y2) -> str:
    return (f'<line x1="{st.fmt(x1)}" y1="{st.fmt(y1)}" x2="{st.fmt(x2)}" y2="{st.fmt(y2)}" '
            f'stroke="{MUTED}" stroke-width="1"/>')


def hline(y: float, colour: str = DIVIDER) -> str:
    return f'<line x1="{X0}" y1="{st.fmt(y)}" x2="{X1}" y2="{st.fmt(y)}" stroke="{colour}" stroke-width="1"/>'


def panel(series: list, key: int, ymap) -> list:
    """Lines of one panel. key 1 = laps finished, 2 = seconds."""
    out = []
    for main, after, colour in series:            # faint "after the kept car" parts first
        out.append(line([(X(p[0]), ymap(p[key])) for p in after], colour, 1.5, None, 0.4, halo=False))
    kept = []
    for main, after, colour in series:
        pts = [(X(p[0]), ymap(p[key])) for p in main]
        out.append(line(pts, colour))
        out.append(dots(pts[:-1], colour))
        kept.append(kept_dot(*pts[-1], colour))
    return out + kept                              # kept cars on top of every line


def build() -> str:
    body = []
    series = [(PIC, PIC_AFTER, GREY), (LIDAR, LIDAR_AFTER, ORANGE), (PRIV, PRIV_AFTER, BLUE)]

    # ---- frames: headings, gridlines, ticks
    body.append(st.text(16, T_HEAD, "Laps finished, of the same 100 test laps", HEAD_SIZE, TEXT, 600))
    body.append(st.text(16, B_HEAD, "Seconds per finished lap, penalties included (lower is faster)",
                        HEAD_SIZE, TEXT, 600))
    for v in (0, 25, 50, 75, 100):
        body.append(hline(YL(v), st.EDGE if v == 0 else DIVIDER))
        body.append(st.text(X0 - 8, YL(v) + 4.5, str(v), NOTE_SIZE, MUTED, anchor="end"))
    for v in (38, 44, 50, 56):
        body.append(hline(YS(v), st.EDGE if v == S_LO else DIVIDER))
        body.append(st.text(X0 - 8, YS(v) + 4.5, str(v), NOTE_SIZE, MUTED, anchor="end"))
    for k in range(0, XMAX + 1, 2):
        for yb in (T_BOT, B_BOT):
            body.append(f'<line x1="{st.fmt(X(k * M))}" y1="{yb}" x2="{st.fmt(X(k * M))}" y2="{yb + 5}" '
                        f'stroke="{st.EDGE}" stroke-width="1"/>')
        body.append(st.text(X(k * M), B_BOT + 20, str(k), NOTE_SIZE, MUTED, anchor="middle"))
    body.append(st.text((X0 + X1) / 2, B_BOT + 42, "Millions of driving steps of practice",
                        NOTE_SIZE, TEXT, anchor="middle"))

    # ---- the 2M-step guide (both panels)
    x2 = X(2 * M)
    for top, bot in ((T_TOP - 4, T_BOT), (B_TOP - 4, B_BOT)):
        body.append(f'<line x1="{st.fmt(x2)}" y1="{top}" x2="{st.fmt(x2)}" y2="{bot}" stroke="{st.EDGE}" '
                    f'stroke-width="1" stroke-dasharray="3 3"/>')

    # ---- lines
    body += panel(series, 1, YL)
    body += panel(series, 2, YS)

    # ---- car names (top panel), next to their lines
    body.append(htext(X(2 * M) + 8, YL(100) - 8, "Lidar", NAME_SIZE, ORANGE, 700))
    body.append(htext(X(1 * M) - 2, YL(27) + 24, "Perfect information", NAME_SIZE, BLUE, 700))
    px, plaps = X(PIC[6][0]), PIC[6][1]                        # the picture car's 7M dip
    body.append(htext(px, YL(26), "Bird's-eye picture", NAME_SIZE, GREY, 700, "middle"))
    body.append(leader(px, YL(26) - 15, px, YL(plaps) + 5))

    # ---- kept values
    for pts in (PIC, LIDAR, PRIV):
        x, laps, sec, _ = pts[-1]
        body.append(htext(X(x), YL(laps) - 11, str(laps), NOTE_SIZE, TEXT, 700, "middle"))
        body.append(htext(X(x), YS(sec) + 22, f"{one_decimal(sec)} s", NOTE_SIZE, TEXT, 700, "middle"))

    # ---- milestone notes
    body.append(htext(x2 + 6, B_TOP + 6, "2M steps: most laps finished, but slowly", NOTE_SIZE, TEXT))
    fx = X(14 * M)
    body.append(htext(fx, YS(52.6), "8 to 12 s faster per lap", NOTE_SIZE, TEXT, 700))
    body.append(htext(fx, YS(52.6) + 17, "from the first test to the kept car", NOTE_SIZE, TEXT))
    # big dips (lidar at 9M and 13M)
    dx, dy = X(11 * M), YL(12)
    body.append(htext(dx, dy, "Big dips on the way", NOTE_SIZE, TEXT, anchor="middle"))
    for p in (LIDAR[8], LIDAR[12]):
        body.append(leader(dx + (X(p[0]) - dx) * 0.45, dy - 14, X(p[0]), YL(p[1]) + 5))
    # last stage: brackets under each car's last stage, in its colour
    by = YL(76)
    for a, b, colour in ((16 * M, LIDAR_AFTER[-1][0], ORANGE), (P_START, PRIV_AFTER[-1][0], BLUE)):
        xa, xb = X(a), X(b)
        body.append(f'<path d="M{st.fmt(xa)},{st.fmt(by - 6)} V{st.fmt(by)} H{st.fmt(xb)} V{st.fmt(by - 6)}" '
                    f'fill="none" stroke="{colour}" stroke-width="1.5"/>')
    lx = (X(16 * M) + X(PRIV_AFTER[-1][0])) / 2
    # The page text gives the crash prices (5, then 100); the figure keeps them out so each number is in one place.
    body.append(htext(lx, by + 18, "Last stage:", NOTE_SIZE, TEXT, anchor="middle"))
    body.append(htext(lx, by + 35, "crashes cost more", NOTE_SIZE, TEXT, anchor="middle"))

    # ---- honesty note
    body.append(st.text(16, H - 30, "No test before 1M steps. Big dot: the car I kept, picked on these "
                        "same 100 laps, so a little lucky.", NOTE_SIZE, MUTED))
    body.append(st.text(16, H - 12, "Faint line: the same practice after the kept car.", NOTE_SIZE, MUTED))

    title = "Learning curves of the three practice cars"
    desc = ("Two charts on one axis: millions of driving steps of practice, 0 to 22; the first test came "
            "after 1 million steps. Three cars: perfect information in blue, lidar in orange, bird's-eye "
            "picture in grey. Top, laps finished of the same 100 test laps. At the first test the lidar "
            "car finished 91, the picture car 38 and the perfect-information car 27; at 2 million steps, "
            "98, 75 and 61. The lines jump up and down on the way, with big dips such as the lidar car's "
            "44 at 9 million and 47 at 13 million steps. The cars I kept finished 96 (picture, 13 million), "
            "100 (lidar, 17 million) and 98 (perfect information, 21 million). A last stage, where crashes "
            "cost more, ran from 16 million steps for the lidar car and from 20 million "
            "for the perfect-information car. Bottom, seconds per finished lap, penalties included, lower is "
            "faster. At 2 million steps most laps were finished, but slowly, at 48 to 52 seconds. All three "
            "lines then fall, and the lidar and perfect-information lines run close together. The kept cars "
            "drove 42.6 seconds (picture), 43.7 (lidar) and 43.5 (perfect information), 8 to 12 seconds "
            "faster per lap than at the first test (51.0, 54.8 and 55.5). Faint lines show the same practice "
            "after each kept car. The kept cars were picked on these same 100 laps, so their scores are a "
            "little lucky.")
    return st.document(W, H, title, desc, body)


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
