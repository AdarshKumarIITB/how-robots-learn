"""Figure 5-mixing-01: how teams mix practice and copying, in three orders.

The one takeaway: real teams rarely use practice or copying alone. They mix them in three orders, and each order
needs one thing to work: a simulator, a decent start, or a person on hand.

What the reader sees first: three columns, each headed by its order drawn as two chips. Solid blue is practice,
solid orange is copying (the colours of the section 3 teacher and student). 1: blue -> orange. 2: orange -> blue.
3: blue <-> orange, back and forth: the robot practises for points on the job, and a person takes over when it
slips; each takeover becomes training data for RL (not a supervised copying loss in HIL-SERL, Sec. 4.3).
Then one row, "What it needs", in bold, followed by one real robot example per order.

Sources for every word with a fact in it
Real robots (research notes: whitepaper/research/section-5-beyond-the-game/04-how-teams-mix-practice-and-copying.md)
  1. ANYmal over mud, snow and rubble, 2020: Lee et al., Science Robotics 5(47), arXiv 2010.11251 (teacher practises
     in simulation with the true terrain, a student with body feel copies it). An Alpine hike, 2022: Miki et al.,
     Science Robotics 7(62), arXiv 2201.08117; abstract: "completed an hour-long hike in the Alps in the time
     recommended for human hikers" (checked on arxiv.org/abs/2201.08117, 2026-12-14).
  2. Physical Intelligence, pi*0.6 with RECAP, arXiv 2511.14759, 18 Nov 2025 (the company's own report): pre-trained
     on demonstrations, then improved by practice on the robot. Abstract: fold laundry in real homes, assemble boxes,
     make espresso drinks; "On some of the hardest tasks, RECAP more than doubles task throughput" (throughput =
     successes per hour, against the same model before practice). Checked on arxiv.org/abs/2511.14759, 2026-12-14.
     "some of" is kept because the abstract says so.
  3. HIL-SERL, Luo, Xu, Wu, Levine, arXiv 2410.21845 (2024): robot arms in one lab practise by reinforcement
     learning (points), starting from 20 to 30 human examples a task (research notes); a person takes over with a
     3D mouse when the robot fails, and the takeovers are used as examples. Abstract: "human-in-the-loop
     vision-based RL", "near-perfect success rates ... within just 1 to 2.5 hours of training" (checked
     2026-12-14); the notes say one task (timing belt) took 6 h, hence "most tasks".

Standard library only (plus the shared style module next to this file). Run from anywhere:
  python3 whitepaper/scripts/make_fig_5_mixing_01_three_ways_to_mix.py [png_dir]
Writes whitepaper/graphics/fig-5-mixing-01-three-ways-to-mix.svg (760 wide). With png_dir, also renders
fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig_3_rl_style as st  # noqa: E402

OUT = st.output_dir() / "fig-5-mixing-01-three-ways-to-mix.svg"

TEXT, MUTED, EDGE, DIVIDER = st.TEXT, st.MUTED, st.EDGE, st.DIVIDER
BLUE, ORANGE, WHITE = st.ACCENT, st.HIGHLIGHT, st.WHITE
NEED_FILL = st.NEUTRAL_TINT

# ---------------------------------------------------------------------------
# Layout (SVG units = css px at 760 wide)
# ---------------------------------------------------------------------------
W = st.WIDTH
CW, GUT = 236, 18                       # column width and gap between columns
XS = [8, 8 + CW + GUT, 8 + 2 * (CW + GUT)]

Y_HEAD = 24                             # column heading baseline
Y_CHIP, CHIP_H = 40, 38                 # chip row
GAP = 30                                # room between the two chips for the arrow
CHIP_W = (CW - GAP) / 2
Y_CAP = Y_CHIP + CHIP_H + 20            # first caption line under the chips
CAP_LINE = 17
Y_RULE1 = Y_CAP + CAP_LINE + 21         # "What it needs"
Y_NEED, NEED_H = Y_RULE1 + 16, 60
Y_RULE2 = Y_NEED + NEED_H + 22          # "On real robots"
Y_REAL = Y_RULE2 + 28
LINE = 19

BODY = 14                               # body text size
CAP = 13                                # captions under the chips

# ---------------------------------------------------------------------------
# Content: one dict per order, same fields in each (keeps the three columns parallel)
# ---------------------------------------------------------------------------
ORDERS = [
    {
        "head": "1. Practise, then copy",
        "chips": [("Practise", "solid", BLUE), ("Copy", "solid", ORANGE)],
        "link": "one-way",
        "caps": [["a teacher", "in a simulator"], ["a student with", "real sensors"]],
        "need": "a simulator", "need_icon": "screen",
        "need_sub": "where the teacher practises",
        "real": ["Four-legged robot ANYmal crossed",
                 "mud, snow and rubble (2020) and",
                 "hiked in the Alps (2022)."],
    },
    {
        "head": "2. Copy, then practise",
        "chips": [("Copy", "solid", ORANGE), ("Practise", "solid", BLUE)],
        "link": "one-way",
        "caps": [["examples", "from people"], ["to get better", "than the copy"]],
        "need": "a decent start", "need_icon": "bar",
        "need_sub": "a copy that sometimes works",
        "real": ["Physical Intelligence's robots fold",
                 "laundry and make espresso (2025).",
                 "Practice more than doubled their",
                 "successes an hour on some of the",
                 "hardest tasks (company report)."],
    },
    {
        "head": "3. Correct on the job",
        "chips": [("Practise", "solid", BLUE), ("Correct", "solid", ORANGE)],
        "link": "both-ways",
        "caps": [["the robot tries", "for points"], ["a person's fix", "becomes data"]],
        "need": "a person on hand", "need_icon": "person",
        "need_sub": "watching, ready to step in",
        "real": ["Robot arms in one lab began with",
                 "20 to 30 human examples a task,",
                 "then practised. Most tasks got close",
                 "to perfect in 1 to 2.5 hours (2024)."],
    },
]
H = Y_REAL + (max(len(o["real"]) for o in ORDERS) - 1) * LINE + 18


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------
def chip(x: float, y: float, word: str, style: str, colour: str) -> str:
    if style == "solid":
        rect = (f'<rect x="{st.fmt(x)}" y="{y}" width="{st.fmt(CHIP_W)}" height="{CHIP_H}" rx="10" '
                f'fill="{colour}"/>')
        ink = WHITE
    else:
        rect = (f'<rect x="{st.fmt(x + 0.75)}" y="{y + 0.75}" width="{st.fmt(CHIP_W - 1.5)}" '
                f'height="{CHIP_H - 1.5}" rx="10" fill="{WHITE}" stroke="{EDGE}" stroke-width="1.5"/>')
        ink = colour
    return rect + st.text(x + CHIP_W / 2, y + CHIP_H / 2 + 5.5, word, 16, ink, 700, "middle")


def arrow(x1: float, x2: float, y: float) -> str:
    """A short arrow from x1 to x2 at height y (either direction)."""
    d = 1 if x2 > x1 else -1
    tip = x2
    base = x2 - d * 8
    return (f'<line x1="{st.fmt(x1)}" y1="{st.fmt(y)}" x2="{st.fmt(base)}" y2="{st.fmt(y)}" '
            f'stroke="{MUTED}" stroke-width="2"/>'
            f'<polygon points="{st.fmt(tip)},{st.fmt(y)} {st.fmt(base)},{st.fmt(y - 5)} '
            f'{st.fmt(base)},{st.fmt(y + 5)}" fill="{MUTED}"/>')


def order_row(x0: float, o: dict) -> list[str]:
    out = [st.text(x0, Y_HEAD, o["head"], 17, TEXT, 600)]
    xa, xb = x0, x0 + CHIP_W + GAP
    for (word, style, colour), cx in zip(o["chips"], (xa, xb)):
        out.append(chip(cx, Y_CHIP, word, style, colour))
    l, r = xa + CHIP_W + 4, xb - 4
    ym = Y_CHIP + CHIP_H / 2
    if o["link"] == "one-way":
        out.append(arrow(l, r, ym))
    else:                                    # back and forth: forward on top, back underneath
        out.append(arrow(l, r, ym - 6))
        out.append(arrow(r, l, ym + 6))
    for lines, cx in zip(o["caps"], (xa, xb)):
        for i, s in enumerate(lines):
            out.append(st.text(cx + CHIP_W / 2, Y_CAP + i * CAP_LINE, s, CAP, MUTED, 400, "middle"))
    return out


def icon(kind: str, cx: float, cy: float) -> str:
    c = MUTED
    if kind == "screen":                     # a monitor: the simulator (same icon as the teacher figure)
        x, y = cx - 13, cy - 12
        return (f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="26" height="18" rx="2.5" fill="none" '
                f'stroke="{c}" stroke-width="2"/>'
                f'<line x1="{st.fmt(cx)}" y1="{st.fmt(y + 18)}" x2="{st.fmt(cx)}" y2="{st.fmt(y + 23)}" '
                f'stroke="{c}" stroke-width="2"/>'
                f'<line x1="{st.fmt(cx - 7)}" y1="{st.fmt(y + 23)}" x2="{st.fmt(cx + 7)}" y2="{st.fmt(y + 23)}" '
                f'stroke="{c}" stroke-width="2"/>')
    if kind == "bar":                        # a level meter, two of four bars lit: a start that already works a bit
        out = []
        for i in range(4):
            bh = 7 + 4 * i
            bx = cx - 14 + i * 8
            out.append(f'<rect x="{st.fmt(bx)}" y="{st.fmt(cy + 10 - bh)}" width="5.5" height="{bh}" rx="1.5" '
                       f'fill="{c if i < 2 else "#d1d5db"}"/>')
        return "".join(out)
    if kind == "person":                     # head and shoulders, as "me as teacher" in section 3
        cy += 1
        return (f'<circle cx="{st.fmt(cx)}" cy="{st.fmt(cy - 8)}" r="6.5" fill="{c}"/>'
                f'<path d="M{st.fmt(cx - 11)} {st.fmt(cy + 12)}C{st.fmt(cx - 11)} {st.fmt(cy + 2)} '
                f'{st.fmt(cx - 6)} {st.fmt(cy + 1)} {st.fmt(cx)} {st.fmt(cy + 1)}C{st.fmt(cx + 6)} {st.fmt(cy + 1)} '
                f'{st.fmt(cx + 11)} {st.fmt(cy + 2)} {st.fmt(cx + 11)} {st.fmt(cy + 12)}Z" fill="{c}"/>')
    raise ValueError(kind)


def need_box(x0: float, o: dict) -> list[str]:
    return [
        f'<rect x="{x0}" y="{Y_NEED}" width="{CW}" height="{NEED_H}" rx="10" fill="{NEED_FILL}"/>',
        icon(o["need_icon"], x0 + 30, Y_NEED + NEED_H / 2),
        st.text(x0 + 56, Y_NEED + 26, o["need"], 17, TEXT, 700),
        st.text(x0 + 56, Y_NEED + 45, o["need_sub"], CAP, MUTED),
    ]


def real_block(x0: float, o: dict) -> list[str]:
    return [st.text(x0, Y_REAL + i * LINE, s, BODY, TEXT) for i, s in enumerate(o["real"])]


def band_rule(y: float, label: str) -> list[str]:
    """A thin rule across all three columns, with the row's name at its left end."""
    w = st.text_width(label, 14, 600)
    return [st.text(8, y + 5, label, 14, MUTED, 600),
            f'<line x1="{st.fmt(8 + w + 12)}" y1="{y}" x2="{W - 8}" y2="{y}" stroke="{DIVIDER}" stroke-width="1.5"/>']


def check_widths() -> None:
    """Warn about any line that may not fit its column (rough widths; the render is the real check)."""
    for o in ORDERS:
        rows = [(s, BODY, 400, CW) for s in o["real"]]
        rows += [(o["head"], 17, 600, CW), (o["need"], 17, 700, CW - 62), (o["need_sub"], CAP, 400, CW - 62)]
        rows += [(s, CAP, 400, CHIP_W + GAP - 6) for lines in o["caps"] for s in lines]
        for s, size, weight, room in rows:
            w = st.text_width(s, size, weight)
            if w > room:
                print(f"  may not fit ({w:.0f} > {room:.0f} px): {s!r}")


def svg() -> str:
    body: list[str] = []
    body += band_rule(Y_RULE1, "What it needs")
    body += band_rule(Y_RULE2, "On real robots")
    for x0, o in zip(XS, ORDERS):
        body += order_row(x0, o)
        body += need_box(x0, o)
        body += real_block(x0, o)
    desc = (
        "Three ways real teams mix practice and copying, side by side. Practice is a blue chip, copying an orange "
        "chip. 1. Practise, then copy: a teacher practises in a simulator, then a student with real sensors copies "
        "it. It needs a simulator, where the teacher practises. On real robots: the four-legged robot ANYmal crossed "
        "mud, snow and rubble (2020) and hiked in the Alps (2022). "
        "2. Copy, then practise: copy examples from people, then practise to get better than the copy. It needs a "
        "decent start, a copy that sometimes works. On real robots: Physical Intelligence's robots fold laundry and "
        "make espresso (2025); practice more than doubled their successes an hour on some of the hardest tasks, "
        "by the company's own report. "
        "3. Correct on the job: back and forth, the robot practises for points, and a person's fixes become training "
        "data for RL. It needs a person on hand, watching, ready to step in. On real robots: robot arms in one lab began "
        "with 20 to 30 human examples a task, then practised; most tasks got close to perfect in 1 to 2.5 hours "
        "(2024)."
    )
    return st.document(W, H, "Three ways to mix practice and copying", desc, body)


def main() -> None:
    check_widths()
    OUT.write_text(svg(), encoding="utf-8")
    print(f"wrote {OUT} ({W} x {H})")


if __name__ == "__main__":
    main()
