"""Figure 5-missing-02: robots with other bodies, and why a skill does not simply carry over.

The one takeaway: a skill is learned for one body. The same task ("pick up the cup") needs a different
command on each body, because bodies differ in joints, hands and camera places, so training on one robot
only partly carries to another. Even in my game, changing only the sensor on the same car meant a new
network, trained from a blank start.

What the reader sees first: one task at the top, fanning out to four simple robot bodies (an arm with a
2-finger gripper, a robot hand with many finger joints, a humanoid, a four-legged robot with an arm). Each
body has its camera in a different place (orange marker, orange label) and its own extra job (balance,
keep four legs steady). A line under the row states the takeaway. Below: on the left, my two cars (same
car, same 2 controls, two sensors, each trained from a blank start); on the right, one study's numbers on
pooled data, and a dated note on where things stand.

Cut on purpose: joint counts per body (no single sourced number per body; the "two controls vs many"
figure covers search size), control speed (not drawable in an icon), company and model names.

Every number on the figure, with its source:
  - My car has 2 controls (steering, one pedal): game/env/racecar_env.py:106-111 (action space shape (2,)).
  - The lidar car gets 128 distances: RL-Agent-V1/src/obs_valid.py:14.
  - Each car trained from a blank start: RL-Agent-V1/runs_table.csv:3-4 (start = scratch for v1_lidar_s2 and
    v1_picture_s3), with different networks: RL-Agent-V1/runs/v1_lidar_s2/config.json:9 (lidar_cnn) and
    RL-Agent-V1/runs/v1_picture_s3/config.json:9 (bev_cnn).
  - 92% vs 73%: Open X-Embodiment (Oct 2023, ICRA 2024), https://arxiv.org/abs/2310.08864, Table I, Google
    Robot column: RT-1 trained on that robot's own data alone 92%, the same model design trained on the pooled
    multi-robot mix (RT-1-X) 73%. Sec. V-A: RT-1-X "does not outperform the RT-1 baseline trained on only the
    embodiment-specific dataset". Not drawn: the much larger RT-2-X scored 91% there (about even).
  - "Pooling did help most robots with little data": same paper, Sec. V-A, RT-1-X beat each lab's own method
    "on 4 of the 5 datasets"; Fig. 3 caption, mean success "50% higher".
  - "As of Dec 2026" note: research notes 07-robots-with-other-bodies.md (whitepaper/research/
    section-5-beyond-the-game/), "State in 2026": pi0.7 (Apr 2026, arxiv.org/abs/2604.15483, one robot pair),
    GR00T 2 (Nov 2026, company claim), Gemini Robotics On-Device 2 (Jul 2026, company claim, "less than 200
    examples"), and a survey of 232 works that found no independent replication (arxiv.org/abs/2611.35605).
The body icons are generic sketches, not real products; camera places are typical for each kind of body.

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_5_missing_02_other_bodies.py [png_dir]
Writes whitepaper/graphics/fig-5-missing-02-other-bodies.svg (760 wide). With png_dir, also renders
fig.png (760) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-5-missing-02-other-bodies.svg"

TEXT, ACCENT, HIGHLIGHT, MUTED = st.TEXT, st.ACCENT, st.HIGHLIGHT, st.MUTED
WHITE, DIVIDER, EDGE, GRID_LINE = st.WHITE, st.DIVIDER, st.EDGE, st.GRID_LINE
ACCENT_PALE, ACCENT_TINT, NEUTRAL_TINT = st.ACCENT_PALE, st.ACCENT_TINT, st.NEUTRAL_TINT
f = st.fmt

INK = TEXT              # robot outlines
FILL = DIVIDER          # robot body parts
FAR = "#c7ccd4"         # far-side legs, drawn behind
CUP, CUP_EDGE = st.CHEESE_YELLOW, st.CHEESE_EDGE

W, H = 760, 606

# Body cards
CARD_Y, CARD_W, CARD_H, CARD_GAP = 84, 173, 206, 12
CARD_X = [16 + i * (CARD_W + CARD_GAP) for i in range(4)]
GROUND = 206            # floor line inside every card


# --------------------------------------------------------------------------- drawing helpers

def line(p, q, colour=INK, width=1.5, dash=None, cap="round", opacity=None) -> str:
    extra = (f' stroke-dasharray="{dash}"' if dash else "") + (f' opacity="{opacity}"' if opacity else "")
    return (f'<line x1="{f(p[0])}" y1="{f(p[1])}" x2="{f(q[0])}" y2="{f(q[1])}" stroke="{colour}" '
            f'stroke-width="{f(width)}" stroke-linecap="{cap}"{extra}/>')


def link(points, width=9, fill=FILL, ink=INK) -> str:
    """An outlined limb through points (round caps and joins)."""
    d = "M" + " L".join(f"{f(x)},{f(y)}" for x, y in points)
    return (f'<path d="{d}" fill="none" stroke="{ink}" stroke-width="{f(width + 3)}" stroke-linecap="round" '
            f'stroke-linejoin="round"/>'
            f'<path d="{d}" fill="none" stroke="{fill}" stroke-width="{f(width)}" stroke-linecap="round" '
            f'stroke-linejoin="round"/>')


def joint(x, y, r=3.4) -> str:
    return f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(r)}" fill="{WHITE}" stroke="{INK}" stroke-width="1.5"/>'


def rrect(x, y, w, h, rx=6, fill=FILL, stroke=INK, sw=1.5) -> str:
    return (f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(rx)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{f(sw)}"/>')


def cup(cx, base, w=20, h=22) -> str:
    """A cup standing on base, handle on the right."""
    top, bw = base - h, w * 0.72
    body = (f'<path d="M{f(cx - w / 2)},{f(top)} L{f(cx + w / 2)},{f(top)} L{f(cx + bw / 2)},{f(base)} '
            f'L{f(cx - bw / 2)},{f(base)} Z" fill="{CUP}" stroke="{CUP_EDGE}" stroke-width="1.5" '
            f'stroke-linejoin="round"/>')
    hx = cx + w / 2 - 1.5
    handle = (f'<path d="M{f(hx)},{f(top + 4)} q8,0 7,7 q-1,6 -8.5,6" fill="none" stroke="{CUP_EDGE}" '
              f'stroke-width="2"/>')
    return handle + body


def camera(x, y, facing="right") -> str:
    """Small orange camera: body centred at (x, y), lens on the facing side."""
    dx, dy = {"right": (1, 0), "left": (-1, 0), "down": (0, 1)}[facing]
    bw, bh = (12, 9) if dy == 0 else (9, 12)
    lens = (x + dx * (bw / 2 + 1.5), y + dy * (bh / 2 + 1.5))
    lw, lh = (4, 7) if dy == 0 else (7, 4)
    return (rrect(x - bw / 2, y - bh / 2, bw, bh, 2, HIGHLIGHT, HIGHLIGHT, 1)
            + rrect(lens[0] - lw / 2, lens[1] - lh / 2, lw, lh, 1, HIGHLIGHT, HIGHLIGHT, 1)
            + f'<circle cx="{f(x)}" cy="{f(y)}" r="2.2" fill="{WHITE}"/>')


def ground(x0, x1, y=GROUND) -> str:
    return line((x0, y), (x1, y), EDGE, 1.5)


def gripper(cx, palm_y, half=11, finger=16) -> str:
    """A 2-finger parallel gripper hanging from palm_y, fingers at cx +/- half."""
    return (link([(cx - half, palm_y), (cx + half, palm_y)], 4)
            + link([(cx - half, palm_y), (cx - half, palm_y + finger)], 3)
            + link([(cx + half, palm_y), (cx + half, palm_y + finger)], 3))


def arrow(p, q, colour=MUTED, width=1.5) -> str:
    ux, uy = q[0] - p[0], q[1] - p[1]
    n = math.hypot(ux, uy)
    ux, uy = ux / n, uy / n
    s = 7
    a = (q[0] - s * ux + s * 0.5 * uy, q[1] - s * uy - s * 0.5 * ux)
    b = (q[0] - s * ux - s * 0.5 * uy, q[1] - s * uy + s * 0.5 * ux)
    end = (q[0] - s * 0.7 * ux, q[1] - s * 0.7 * uy)
    return (line(p, end, colour, width)
            + f'<path d="M{f(q[0])},{f(q[1])} L{f(a[0])},{f(a[1])} L{f(b[0])},{f(b[1])} Z" fill="{colour}"/>')


# --------------------------------------------------------------------------- the four bodies

def arm_body(c) -> list:
    """Robot arm on a table, 2-finger gripper around the cup, camera on the wrist."""
    g = GROUND
    out = [ground(c - 76, c + 76)]
    out.append(f'<path d="M{f(c - 64)},{g} L{f(c - 36)},{g} L{f(c - 41)},{g - 12} L{f(c - 59)},{g - 12} Z" '
               f'fill="{FILL}" stroke="{INK}" stroke-width="1.5" stroke-linejoin="round"/>')
    j0, j1, j2, j3 = (c - 50, g - 16), (c - 44, g - 74), (c + 14, g - 92), (c + 30, g - 62)
    out.append(cup(c + 30, g))
    out.append(link([j0, j1, j2, j3], 9))
    out.append(link([j3, (c + 30, g - 44)], 7))
    out.append(gripper(c + 30, g - 44, half=13, finger=24))
    out += [joint(*p) for p in (j0, j1, j2, j3)]
    out.append(camera(c + 45, g - 62, "right"))
    return out


def hand_body(c) -> list:
    """Robot hand with five many-jointed fingers over the cup, camera on a stand."""
    g = GROUND
    out = [ground(c - 76, c + 76)]
    hx = c + 8                       # middle of the hand
    out.append(cup(hx, g, 22, 24))
    out.append(link([(hx, 92), (hx, 118)], 15))            # forearm from above
    out.append(rrect(hx - 21, 116, 42, 30, 8))              # palm
    # four fingers, three bones each, slightly spread
    for i, x0 in enumerate((-15, -5, 5, 15)):
        lean = (-1.2, -0.4, 0.4, 1.2)[i]
        pts = [(hx + x0, 146), (hx + x0 + lean * 2, 157), (hx + x0 + lean * 3, 167), (hx + x0 + lean * 3.4, 176)]
        out.append(link(pts, 5))
        out += [joint(x, y, 2.3) for x, y in pts[1:3]]
    thumb = [(hx - 20, 136), (hx - 29, 146), (hx - 31, 158), (hx - 27, 168)]
    out.append(link(thumb, 5))
    out += [joint(x, y, 2.3) for x, y in thumb[1:3]]
    out.append(joint(hx, 118, 3.4))                         # wrist
    # camera on a stand, to the left, looking at the hand
    px = c - 60
    out.append(line((px, g), (px, 116), INK, 2.5))
    out.append(line((px - 9, g), (px + 9, g), INK, 2.5))
    out.append(camera(px + 3, 110, "right"))
    return out


def humanoid_body(c) -> list:
    """Humanoid standing on two legs, reaching for a cup on a small table, cameras in the head."""
    g = GROUND
    hx = c - 34
    out = [ground(c - 76, c + 76)]
    # small table with the cup
    tx0, tx1, ty = c + 4, c + 70, 166
    out.append(line((tx0 + 6, ty), (tx0 + 6, g), INK, 2.5))
    out.append(line((tx1 - 6, ty), (tx1 - 6, g), INK, 2.5))
    out.append(rrect(tx0, ty - 3, tx1 - tx0, 6, 2, FILL))
    out.append(cup(c + 36, ty - 3))
    # back arm and far leg
    out.append(link([(hx - 10, 130), (hx - 15, 150), (hx - 13, 168)], 7))
    # legs
    for s in (-1, 1):
        hip, knee, foot = (hx + 7 * s, 160), (hx + 9 * s, 183), (hx + 7 * s, g - 3)
        out.append(link([hip, knee, foot], 8))
        out.append(link([(foot[0] - 2, g - 2), (foot[0] + 8, g - 2)], 3))
        out.append(joint(*knee))
    # torso, neck, head
    out.append(link([(hx, 112), (hx, 122)], 5))
    out.append(rrect(hx - 14, 120, 28, 42, 7))
    out.append(f'<circle cx="{f(hx)}" cy="{104}" r="12" fill="{FILL}" stroke="{INK}" stroke-width="1.5"/>')
    out.append(camera(hx + 7, 103, "right"))
    # reaching arm: shoulder, elbow, wrist, fingers at the cup
    sh, el, wr = (hx + 11, 130), (hx + 30, 146), (c + 18, 152)
    out.append(link([sh, el, wr], 7))
    out.append(link([wr, (c + 25, 150)], 3))
    out.append(link([wr, (c + 25, 156)], 3))
    out += [joint(*sh), joint(*el)]
    return out


def legged_body(c) -> list:
    """Four-legged robot with an arm on its back, gripping a cup on the floor, camera on its front."""
    g = GROUND
    out = [ground(c - 76, c + 76)]
    bx0, bx1, by = c - 58, c + 12, 140
    # far-side legs first (lighter), then near-side legs
    for dx, ink, fill in ((7, FAR, WHITE), (0, INK, FILL)):
        for hip_x, knee_dx in ((bx0 + 10, -8), (bx1 - 10, -8)):
            hip = (hip_x + dx, by + 16)
            knee = (hip_x + dx + knee_dx, by + 40)
            foot = (hip_x + dx + 2, g - 3)
            out.append(link([hip, knee, foot], 7, fill, ink))
            if ink == INK:
                out.append(joint(*knee))
    out.append(rrect(bx0, by, bx1 - bx0, 20, 8))
    out.append(camera(bx1 + 6, by + 10, "right"))
    # arm from the back down to the cup in front
    cx = c + 50
    out.append(cup(cx, g))
    a0, a1, a2, a3 = (bx1 - 14, by), (c + 14, 106), (c + 46, 118), (cx, 160)
    out.append(link([a0, a1, a2, a3], 7))
    out.append(gripper(cx, 166, half=13, finger=20))
    out.append(link([a3, (cx, 166)], 5))
    out += [joint(*p) for p in (a0, a1, a2)]
    return out


BODIES = [
    (arm_body, "Robot arm", "2 fingers", "camera on the wrist"),
    (hand_body, "Robot hand", "5 fingers, many joints", "camera on a stand"),
    (humanoid_body, "Humanoid", "balances on 2 legs", "cameras in the head"),
    (legged_body, "Four legs, one arm", "keeps 4 legs steady", "camera on its front"),
]


# --------------------------------------------------------------------------- my two cars

def car_up(cx, cy) -> str:
    """Top-down car pointing up (the imitation figures' car motif, turned)."""
    return (f'<rect x="{f(cx - 8)}" y="{f(cy - 14)}" width="16" height="28" rx="5" fill="{ACCENT}"/>'
            f'<rect x="{f(cx - 6)}" y="{f(cy - 9)}" width="12" height="6" rx="2" fill="{WHITE}" opacity="0.85"/>')


def lidar_car(cx, cy) -> list:
    out = []
    nose = (cx, cy - 12)
    lengths = [20, 24, 30, 38, 44, 38, 30, 24, 20]
    for i, r in enumerate(lengths):
        a = math.radians(-80 + 20 * i)
        tip = (nose[0] + r * math.sin(a), nose[1] - r * math.cos(a))
        out.append(line(nose, tip, ACCENT, 1.2, opacity=0.5))
        out.append(f'<circle cx="{f(tip[0])}" cy="{f(tip[1])}" r="2.2" fill="{ACCENT}"/>')
    out.append(car_up(cx, cy))
    return out


def picture_car(cx, cy) -> list:
    """The car inside a small bird's-eye grid: road cells pale blue, road edges dark grey."""
    n, s = 7, 9
    x0, y0 = cx - n * s / 2, cy + 16 - n * s
    shift = [1, 1, 1, 0, 0, 0, 0]               # the road steps left as it goes ahead (top rows)
    out = []
    for r in range(n):
        for col in range(n):
            k = col - shift[r]
            fill = ACCENT_TINT if 2 <= k <= 4 else ("#4b5563" if k in (1, 5) else WHITE)
            out.append(f'<rect x="{f(x0 + col * s)}" y="{f(y0 + r * s)}" width="{s}" height="{s}" fill="{fill}" '
                       f'stroke="{GRID_LINE}" stroke-width="0.6"/>')
    out.append(f'<rect x="{f(x0)}" y="{f(y0)}" width="{n * s}" height="{n * s}" fill="none" stroke="{EDGE}" '
               f'stroke-width="1"/>')
    out.append(car_up(cx, cy - 2))
    return out


# --------------------------------------------------------------------------- figure

def build() -> str:
    body = []

    # Task at the top, fanning out to the four bodies
    task = "Same task: “pick up the cup”"
    tw = st.text_width(task, 16, 600) + 64
    bx = (W - tw) / 2
    body.append(st.box(bx, 10, tw, 42, "neutral"))
    body.append(cup(bx + 22, 41, 14, 16))
    body.append(st.text(bx + 40, 37, task, 16, TEXT, 600))
    for i, x in enumerate(CARD_X):
        cx = x + CARD_W / 2
        sx = W / 2 + (i - 1.5) * 34
        body.append(arrow((sx, 53), (cx, CARD_Y - 3)))

    # The four bodies
    for (draw, name, job, cam), x in zip(BODIES, CARD_X):
        c = x + CARD_W / 2
        body.append(st.box(x, CARD_Y, CARD_W, CARD_H, "plain"))
        body += draw(c)
        body.append(st.text(c, 236, name, 16, TEXT, 600, "middle"))
        body.append(st.text(c, 257, job, 14, TEXT, 400, "middle"))
        body.append(st.text(c, 277, cam, 14, HIGHLIGHT, 400, "middle"))

    # The takeaway, under a bracket that spans the four bodies
    yb = CARD_Y + CARD_H + 8
    body.append(f'<path d="M16,{yb} V{yb + 8} H744 V{yb}" fill="none" stroke="{EDGE}" stroke-width="1.5"/>')
    body.append(line((W / 2, yb + 8), (W / 2, yb + 15), EDGE, 1.5))
    body.append(st.text(W / 2, yb + 38, "A skill is learned for one body.", 18, TEXT, 600, "middle"))
    body.append(st.text(W / 2, yb + 60, "Joints, hands and cameras differ, so the same task needs a different "
                        "command on each.", 15, TEXT, 400, "middle"))

    # Bottom row
    top, bh = 388, 204
    # Left: my game
    lx, lw = 16, 292
    body.append(st.box(lx, top, lw, bh, "accent"))
    body.append(st.text(lx + 16, top + 27, "Even in my game", 16, ACCENT, 600))
    body.append(st.text(lx + 16, top + 48, "Same car and 2 controls, two sensors", 14, TEXT))
    cy = top + 120
    body += lidar_car(lx + 78, cy)
    body.append(st.text(lx + lw / 2, cy - 4, "or", 14, MUTED, 400, "middle"))
    body += picture_car(lx + 214, cy)
    body.append(st.text(lx + 78, cy + 34, "128 distances", 14, TEXT, 400, "middle"))
    body.append(st.text(lx + 214, cy + 34, "bird's-eye picture", 14, TEXT, 400, "middle"))
    body.append(st.text(lx + 16, top + bh - 14, "I trained these cars separately.", 14, ACCENT, 600))

    # Right: what one study found, and where things stand
    rx, rw = 322, 422
    body.append(st.box(rx, top, rw, bh, "neutral"))
    x = rx + 16
    body.append(st.text(x, top + 27, "Data from other robots helps only partly", 16, TEXT, 600))
    body.append(st.text(x, top + 48, "A small model, on a robot with lots of data (2023 study)", 13, MUTED))
    bar_x, full = rx + 196, 170
    for k, (lab, v, colour) in enumerate((("its own data only", 92, MUTED),
                                          ("pooled from many robots", 73, HIGHLIGHT))):
        y = top + 62 + k * 28
        body.append(st.text(x, y + 14, lab, 14, TEXT))
        body.append(f'<rect x="{f(bar_x)}" y="{f(y)}" width="{f(full * v / 100)}" height="18" rx="3" '
                    f'fill="{colour}"/>')
        body.append(st.text(bar_x + full * v / 100 + 7, y + 14, f"{v}%", 14, TEXT, 600))
    body.append(st.text(x, top + 134, "Pooling did help most robots with little data of their own.", 13, TEXT))
    body.append(line((x, top + 146), (rx + rw - 16, top + 146), DIVIDER, 1))
    body.append(st.pill(x + 9, top + 174, "as of Dec 2026", MUTED, 13))
    px = x + st.text_width("as of Dec 2026", 13) + 28
    body.append(st.text(px, top + 174, "Some skills carry over.", 13, TEXT, 600))
    body.append(st.text(x, top + 194, "A new body can still need its own training data.", 13, TEXT))
    return st.document(W, H, TITLE, DESC, body)


TITLE = "One task, many bodies"
DESC = ("The same task, pick up the cup, fans out to four robot bodies: a robot arm with 2 fingers and a camera on "
        "the wrist; a robot hand with 5 many-jointed fingers and a camera on a stand; a humanoid that balances on 2 "
        "legs, with cameras in the head; and a four-legged robot with one arm, which keeps 4 legs steady, with a "
        "camera on its front. A skill is learned for one body: joints, hands and cameras differ, so the same task "
        "needs a different command on each. Even in my game, the same car with the same 2 controls had two "
        "sensors, 128 distances or a bird's-eye picture, and I trained these cars separately. Data from other "
        "robots helps only partly: in a 2023 study, on a robot with lots of its own data, a small model trained on its "
        "own data only succeeded 92% of the time, and the same model trained on data pooled from many robots 73%. "
        "Pooling did help most robots with little data of their own. As of Dec 2026, progress is real but patchy: "
        "some skills carry over, but a new body can still need its own training data.")


def main() -> None:
    OUT.write_text(build())
    print(OUT)


if __name__ == "__main__":
    main()
