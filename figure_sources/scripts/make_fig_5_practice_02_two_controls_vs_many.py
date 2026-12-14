"""Figure 5-practice-02: my car had 2 controls; real robots have many more.

The one takeaway: every extra control multiplies the choices at each moment, so the room a learner has to search
grows far faster than the number of controls.

Shape: a one-line rule on top ("Every extra control multiplies the choices"), the illustration label, then five
rows, one body each (my car, a robot arm, a robot hand, a small and a full-size humanoid). Left: a small icon, the
body's name and which model. Middle: the number of controls with what is counted (joints or motors). Right: the
number of choices at each moment, written out in full on a pale box that fits it. A written-out number is as long as
its count of digits, so the boxes grow on a log scale without the reader having to be taught one. One 760-wide SVG,
as for every figure in the paper (no phone variant); the smallest text is 14 px.

Illustration (labelled on the figure): each control gets just 3 settings (less, same, more), so n controls give 3^n
choices at each moment. Real controls move smoothly and real learners set each control separately; they never list
every mix. The figure says so in its footnote, so it does not imply that practice must try every combination.

Every number, checked 2026-12-14:
  - My car, 2 controls (steering and one pedal):
      game/env/racecar_env.py:4 "Action: [steering, longitudinal demand]"; racecar_env.py:106-111 shape=(2,).
  - Robot arm, 7 joints (Franka Research 3, arm only; the gripper is an add-on):
      Franka datasheet R02212 v2.4 (Oct 2025), "Degrees of freedom 7",
      https://franka.de/hubfs/Datasheet_FrankaResearch3_R02212_2.4.pdf
  - Robot hand, 20 motors driving 24 joints (Shadow Dexterous Hand E): spec says "24 movements", 20 Smart Motor
      modules ("Each of the twenty Smart Motor nodes drives a Maxon motor") and "the 20 DOF of the hand",
      https://shadowrobot.com/wp-content/uploads/2025/09/shadow_dexterous_hand_e_technical_specification.pdf
  - Small humanoid, 23 joints (Unitree G1 basic model: 6 per leg, 1 waist, 5 per arm), https://www.unitree.com/g1/
  - Full-size humanoid, 56 (Boston Dynamics Atlas product version, company claim: "Atlas has 56 degrees of freedom,
      fully rotational joints", press release 5 Jan 2026),
      https://bostondynamics.com/blog/boston-dynamics-unveils-new-atlas-robot-to-revolutionize-industry/
  - Choices = 3 ** controls, computed below: 9; 2,187; 3,486,784,401; 94,143,178,827;
      523,347,633,027,360,537,213,511,521 (27 digits).
  Research notes: whitepaper/research/section-5-beyond-the-game/02-controls-and-the-size-of-the-search.md.

Standard library only (the shared helpers in make_fig_3_rl_style.py are standard library too).
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_5_practice_02_two_controls_vs_many.py [png_dir]
Writes whitepaper/graphics/fig-5-practice-02-two-controls-vs-many.svg (760 wide). With png_dir it also renders
fig.png (760 px) and fig-380.png (phone check) there.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-5-practice-02-two-controls-vs-many.svg"

# ---------------------------------------------------------------------------
# Numbers (sources in the docstring)
# ---------------------------------------------------------------------------
SETTINGS = 3   # the illustration: less, same, more
# (icon, name, which body, number of controls, what is counted, short note after the number of choices)
ROWS = [
    ("car", "My car", "steering and one pedal", 2, "", "3 steering × 3 pedal"),
    ("arm", "Robot arm", "Franka arm", 7, "joints", "3 × 3 × 3 × 3 × 3 × 3 × 3"),
    ("hand", "Robot hand", "Shadow hand", 20, "motors", "about 3.5 billion"),
    ("small", "Small humanoid", "Unitree G1, basic model", 23, "joints", "about 94 billion"),
    ("big", "Full-size humanoid", "Boston Dynamics Atlas", 56, "joints", "27 digits"),
]
CHOICES = [SETTINGS ** row[3] for row in ROWS]
assert CHOICES[:3] == [9, 2_187, 3_486_784_401]
assert CHOICES[3] == 94_143_178_827 and len(str(CHOICES[4])) == 27

# ---------------------------------------------------------------------------
# Look (page palette; my car in blue as "my game", real robots in neutral grey)
# ---------------------------------------------------------------------------
TEXT, MUTED, WHITE, DIVIDER = st.TEXT, st.MUTED, st.WHITE, st.DIVIDER
CAR, CAR_BAR = st.ACCENT, st.ACCENT_TINT          # #1d4ed8 on #dbeafe
ROBOT_LINE, ROBOT_FILL, ROBOT_BAR = "#374151", st.DIVIDER, st.DIVIDER

W = st.WIDTH
LEFT, RIGHT = 16, W - 16
ICON_X = 46                 # icon centre
NAME_X = 86                 # name and which body
CTRL_R = 332                # right edge of the controls column (number + what is counted)
NUM_X = 350                 # left edge of the choices boxes
PAD = 9                     # bar padding around its number
NUM_SIZE, CTRL_SIZE, NAME_SIZE, SUB_SIZE, HEAD_SIZE = 19, 22, 16, 14, 16
DIGIT_EM, COMMA_EM = 0.62, 0.30     # tabular digit and comma widths in the page font (checked on the render)
BAR_H = 32

RULE_Y = 26                 # baseline of the rule on top
PILL_Y = 58                 # baseline of the illustration line
HEAD_Y = 100                # column headings
ROW0, ROW_STEP = 142, 58    # centre of the first row; row spacing
FOOT_Y = ROW0 + ROW_STEP * (len(ROWS) - 1) + 66   # room for the last row's note under its bar
H = FOOT_Y + 19 + 12


def number_width(s: str, size: float) -> float:
    """Width of a written-out number in tabular digits (bold), for its bar."""
    return sum((COMMA_EM if ch == "," else DIGIT_EM) for ch in s) * size * 1.03


def num_text(x: float, y: float, s: str, colour: str) -> str:
    return (f'<text x="{st.fmt(x)}" y="{st.fmt(y)}" font-size="{NUM_SIZE}" font-weight="700" fill="{colour}" '
            f'style="font-variant-numeric: tabular-nums">{escape(s)}</text>')


# ---------------------------------------------------------------------------
# Icons, about 44 px, centred on (cx, cy)
# ---------------------------------------------------------------------------
def icon_car(cx: float, cy: float) -> str:
    """Top-down car, nose to the right: the paper's car motif, a little bigger."""
    wheels = "".join(f'<rect x="{x}" y="{y}" width="9" height="5" rx="1.5" fill="{TEXT}"/>'
                     for x in (-15, 7) for y in (-14, 9))
    return (f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)})">{wheels}'
            f'<rect x="-20" y="-11" width="40" height="22" rx="7" fill="{CAR}"/>'
            f'<rect x="3" y="-8" width="8" height="16" rx="2.5" fill="{WHITE}" opacity="0.85"/></g>')


def _joint(x: float, y: float, r: float = 3.2) -> str:
    return f'<circle cx="{st.fmt(x)}" cy="{st.fmt(y)}" r="{st.fmt(r)}" fill="{WHITE}" stroke="{ROBOT_LINE}" stroke-width="1.6"/>'


def _limb(points: str, width: float = 7) -> str:
    """An outlined capsule along a polyline: dark edge, light inside (the section's robot look)."""
    common = 'fill="none" stroke-linecap="round" stroke-linejoin="round"'
    return (f'<polyline points="{points}" stroke="{ROBOT_LINE}" stroke-width="{st.fmt(width)}" {common}/>'
            f'<polyline points="{points}" stroke="{ROBOT_FILL}" stroke-width="{st.fmt(width - 3.4)}" {common}/>')


def icon_arm(cx: float, cy: float) -> str:
    """Side view: base, two links, a wrist and a two-finger gripper, with white joints."""
    parts = [f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)})">',
             f'<path d="M-16,22 L-13,16 L1,16 L4,22 Z" fill="{ROBOT_FILL}" stroke="{ROBOT_LINE}" '
             f'stroke-width="1.6" stroke-linejoin="round"/>',
             _limb("-6,16 -6,3 9,-15 18,-4"),
             _limb("18,-4 23,-3", 4.6), _limb("18,-4 19,2", 4.6),
             _joint(-6, 3), _joint(9, -15), _joint(18, -4, 2.8), '</g>']
    return "".join(parts)


def icon_hand(cx: float, cy: float) -> str:
    """Open hand, palm facing us: palm, four fingers, thumb, with knuckle lines for the many joints."""
    st_ = f'fill="{ROBOT_FILL}" stroke="{ROBOT_LINE}" stroke-width="1.8"'
    out = [f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)})">']
    fingers = [(-11, 15), (-5, 19), (1, 18), (7, 14)]          # x of left edge, height above the palm
    for x, h in fingers:
        out.append(f'<rect x="{x}" y="{-3 - h}" width="5.4" height="{h + 4}" rx="2.7" {st_}/>')
        for k in (1, 2):
            yy = -3 - h + h * k / 3 + 1
            out.append(f'<line x1="{x + 1}" y1="{st.fmt(yy)}" x2="{x + 4.4}" y2="{st.fmt(yy)}" '
                       f'stroke="{ROBOT_LINE}" stroke-width="1"/>')
    # Thumb: an outlined capsule from the palm's lower left, drawn first so the palm covers its root
    out.append(f'<line x1="-8" y1="12" x2="-18" y2="-1" stroke="{ROBOT_LINE}" stroke-width="7.4" stroke-linecap="round"/>')
    out.append(f'<line x1="-8" y1="12" x2="-18" y2="-1" stroke="{ROBOT_FILL}" stroke-width="3.8" stroke-linecap="round"/>')
    out.append(f'<line x1="-15.5" y1="5.8" x2="-12.6" y2="3.8" stroke="{ROBOT_LINE}" stroke-width="1"/>')
    out.append(f'<rect x="-12" y="-4" width="25" height="22" rx="5" {st_}/>')
    out.append(f'<rect x="-8" y="18" width="17" height="5" rx="1.5" fill="{ROBOT_LINE}"/>')
    out.append('</g>')
    return "".join(out)


def icon_humanoid(cx: float, cy: float, scale: float) -> str:
    """Front view: head, body, arms and legs as outlined limbs, with white joints."""
    out = [f'<g transform="translate({st.fmt(cx)},{st.fmt(cy)}) scale({scale})">',
           _limb("-8,-9 -13,2 -14,11", 6.4), _limb("8,-9 13,2 14,11", 6.4),
           _limb("-4.5,5 -5,15 -5,23", 6.4), _limb("4.5,5 5,15 5,23", 6.4),
           f'<rect x="-8.5" y="-12" width="17" height="19" rx="4" fill="{ROBOT_FILL}" stroke="{ROBOT_LINE}" stroke-width="1.8"/>',
           f'<circle cx="0" cy="-18.5" r="5" fill="{ROBOT_FILL}" stroke="{ROBOT_LINE}" stroke-width="1.8"/>']
    for x, y in ((-13, 2), (13, 2), (-5, 15), (5, 15)):
        out.append(_joint(x, y, 2))
    out.append('</g>')
    return "".join(out)


ICONS = {"car": icon_car, "arm": icon_arm, "hand": icon_hand,
         "small": lambda x, y: icon_humanoid(x, y + 3, 0.78), "big": lambda x, y: icon_humanoid(x, y, 1.0)}


# ---------------------------------------------------------------------------
def build() -> str:
    body = []

    # The rule, then the illustration it rests on
    body.append(st.text(LEFT, RULE_Y, "Every extra control multiplies the choices", 19, TEXT, 600))
    body.append(st.pill(LEFT + 9, PILL_Y, "illustration", MUTED, SUB_SIZE))
    tx = LEFT + 9 + st.text_width("illustration", SUB_SIZE) + 22
    body.append(st.text(tx, PILL_Y, f"Suppose each control had just {SETTINGS} settings: less, same or more.",
                        15, TEXT))

    # Column headings
    body.append(st.text(CTRL_R, HEAD_Y, "Controls", HEAD_SIZE, TEXT, 600, anchor="end"))
    body.append(st.text(NUM_X, HEAD_Y, "Choices at each moment", HEAD_SIZE, TEXT, 600))
    body.append(f'<line x1="{LEFT}" y1="{HEAD_Y + 12}" x2="{RIGHT}" y2="{HEAD_Y + 12}" stroke="{DIVIDER}" stroke-width="1"/>')

    for i, ((kind, name, which, n, unit, note), choices) in enumerate(zip(ROWS, CHOICES)):
        cy = ROW0 + i * ROW_STEP
        mine = kind == "car"
        ink = CAR if mine else TEXT
        body.append(ICONS[kind](ICON_X, cy))
        body.append(st.text(NAME_X, cy - 3, name, NAME_SIZE, ink, 600))
        body.append(st.text(NAME_X, cy + 15, which, SUB_SIZE, MUTED))

        # Controls: the number, then what is counted, right-aligned as one group
        unit_w = st.text_width(unit, SUB_SIZE) + 5 if unit else 0
        body.append(st.text(CTRL_R - unit_w, cy + 8, str(n), CTRL_SIZE, ink, 700, anchor="end"))
        if unit:
            body.append(st.text(CTRL_R, cy + 8, unit, SUB_SIZE, MUTED, anchor="end"))
        ctrl_left = CTRL_R - unit_w - st.text_width(str(n), CTRL_SIZE, 700)
        name_right = NAME_X + max(st.text_width(name, NAME_SIZE, 600), st.text_width(which, SUB_SIZE))
        assert name_right < ctrl_left - 12, name

        s = f"{choices:,}"
        bw = number_width(s, NUM_SIZE) + 2 * PAD
        assert NUM_X + bw <= RIGHT, s
        body.append(f'<rect x="{NUM_X}" y="{st.fmt(cy - BAR_H / 2)}" width="{st.fmt(bw)}" height="{BAR_H}" rx="6" '
                    f'fill="{CAR_BAR if mine else ROBOT_BAR}"/>')
        body.append(num_text(NUM_X + PAD, cy + 7, s, ink))
        nx = NUM_X + bw + 10
        if nx + st.text_width(note, SUB_SIZE) <= RIGHT:
            body.append(st.text(nx, cy + 5, note, SUB_SIZE, MUTED))
        else:   # no room to the right (only the last, longest number): under the box's right end
            assert i == len(ROWS) - 1, note
            body.append(st.text(NUM_X + bw, cy + BAR_H / 2 + 17, note, SUB_SIZE, MUTED, anchor="end"))
        if i < len(ROWS) - 1:
            ly = cy + ROW_STEP / 2
            body.append(f'<line x1="{LEFT}" y1="{ly}" x2="{RIGHT}" y2="{ly}" stroke="{DIVIDER}" stroke-width="1"/>')

    # Footnote: the guard against "a learner must try every mix", and where the robot counts come from
    body.append(st.text(LEFT, FOOT_Y, "Real controls move smoothly, and a learner never tries every mix one by one.",
                        SUB_SIZE, MUTED))
    body.append(st.text(LEFT, FOOT_Y + 19, "Robot counts are the makers' own figures, as of Dec 2026.",
                        SUB_SIZE, MUTED))

    title = "Two controls against many"
    desc = ("Every extra control multiplies the choices. Illustration: if each control had just 3 settings (less, "
            "same, more), the choices at each moment are 3 times 3 times 3, once for every control. My car has 2 "
            "controls, steering and one pedal: 3 times 3 is 9 choices. A robot arm (Franka, 7 joints): 2,187. A robot "
            "hand (Shadow, 20 motors): 3,486,784,401, about 3.5 billion. A small humanoid (Unitree G1, basic model, "
            "23 joints): 94,143,178,827, about 94 billion. A full-size humanoid (Boston Dynamics Atlas, 56 joints): "
            "523,347,633,027,360,537,213,511,521, a 27-digit number. Each number is written out in full on a pale "
            "box, so bigger numbers take more room. Real controls move smoothly, and a learner never tries every mix "
            "one by one. Robot counts are the makers' own figures, as of Dec 2026.")
    return st.document(W, H, title, desc, body)


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
