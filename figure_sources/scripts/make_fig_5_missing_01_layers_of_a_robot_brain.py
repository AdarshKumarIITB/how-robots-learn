"""Figure 5-missing-01: the layers of a robot brain, and the one layer my car had.

The one takeaway: practice and copying built one thing in my game, a fast reflex that turns what the car senses
into steering and pedal, 25 times a second. A useful real robot needs more layers around that reflex: a slow
planner on top that turns a request ("tidy the kitchen") into steps, using common sense from language models,
and a world model beside the stack that imagines "what happens next if I do this", so the robot can check a plan
or try a move before making it. Long-range prediction remains an open problem (as of Dec 2026).

What the reader sees first: a stack of three boxes (planner, skill, body) with the middle one in blue and a blue
tab "My car learned only this layer" (my car had a body too, so "learned" keeps it from
reading as "my car had no body"). Beside the stack, a dashed box for the world model, linked to the planner and the
skill by dashed two-way arrows. One line at the foot gives a real example of the two speeds.

Cut on purpose: "System 1 / System 2" names, model sizes, success rates, a third "balance" layer, one brain for
many bodies (another figure), any world-model numbers.

Every fact on the figure, with its source:
  - My car has 2 controls, steering and one pedal: the action space has shape (2,)
    (game/env/racecar_env.py:106-111) and is [steering, longitudinal demand] (game/env/racecar_env.py:4).
  - 25 decisions a second: one game step is 0.02 s (game/env/racecar_env.py:57) and training repeats each action
    2 times, so one decision is 0.04 s (RL-PPO-Privileged-inputs/src/reward_c.py:4); the paper says the same at
    whitepaper/whitepaper.html:615.
  - My car was built by practice and copying, one task (a lap), no world model tried: the task brief and
    whitepaper/whitepaper.html:459 ("it doesn't cover world models").
  - Planners get common sense from language models: SayCan (arXiv 2204.01691) and Gemini Robotics ER 1.5
    (arXiv 2510.03342), in whitepaper/research/section-5-beyond-the-game/06-planning-layers-and-world-models.md:9,14.
  - Two speeds example: Figure's Helix humanoid, 20 Feb 2025. Slow part "operating at 7-9 Hz"; fast part makes
    "continuous robot actions at 200 Hz" (https://figure.ai/news/helix, read 2026-12-14; notes line 11).
    A company claim, so the figure says "the maker's own numbers".
  - World-model prediction errors can grow with longer rollouts:
    notes lines 26 and 39 (V-JEPA 2, arXiv 2506.09985: accuracy "decreases with longer autoregressive rollouts";
    arXiv 2603.25685).
The kitchen request and its three steps are an illustration, not data.
The robot-and-falling-ball icon echoes figure 1.3 (graphics/fig-1-3-each-way-has-a-robot-twin.svg), the
"world models" cell, which itself echoes section 1's baby who drops a toy to check that it falls.

Standard library only. Run from anywhere:
  python3 whitepaper/scripts/make_fig_5_missing_01_layers_of_a_robot_brain.py [png_dir]
Writes whitepaper/graphics/fig-5-missing-01-layers-of-a-robot-brain.svg (760 wide). With png_dir it also writes
fig.png (760 px) and fig-380.png (phone width) there, for checking by eye.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True                     # keep scripts/ free of cache files
import make_fig_3_rl_style as st                   # noqa: E402  (shared page look and PNG renderer)

OUT = st.output_dir() / "fig-5-missing-01-layers-of-a-robot-brain.svg"

TEXT, ACCENT, HIGHLIGHT, MUTED = st.TEXT, st.ACCENT, st.HIGHLIGHT, st.MUTED
EDGE, DIVIDER, PANEL_EDGE = st.EDGE, st.DIVIDER, "#d1d5db"
PANEL = "#f9fafb"                                   # panel fill, as in figure 1.3
W = st.WIDTH

# ---------------------------------------------------------------------------- layout
SX, SW = 16, 404                  # the stack (planner, skill, body)
GX0, GX1 = SX + SW, 520           # gap for the arrows to the world model
WX, WW = GX1, W - 16 - GX1        # the world model
PAD = 18                          # inner left padding of every box
LH = 21                           # line height for 15 px text

Y_REQ = 30                        # centre line of the request bubble
PY, PH = 74, 122                  # planner
SY, SH = PY + PH + 50, 136        # skill (my car's layer)
BY, BH = SY + SH + 56, 60         # body
WY, WH = PY, SY + SH - PY         # world model spans planner and skill
FOOT = BY + BH + 34               # first line of the speeds example
H = FOOT + 20 + 14


def rect(x, y, w, h, fill, stroke, sw=1.5, rx=10, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{st.fmt(x)}" y="{st.fmt(y)}" width="{st.fmt(w)}" height="{st.fmt(h)}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, colour=MUTED, width=2, dash=None, both=False):
    """Straight arrow with a filled head at (x2, y2), and at (x1, y1) too if both."""
    import math
    dx, dy = x2 - x1, y2 - y1
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    hl, hw = 9, 5

    def head(x, y, ux, uy):
        bx, by = x - ux * hl, y - uy * hl
        return (f'<path d="M{st.fmt(x)} {st.fmt(y)} L{st.fmt(bx - uy * hw)} {st.fmt(by + ux * hw)} '
                f'L{st.fmt(bx + uy * hw)} {st.fmt(by - ux * hw)} Z" fill="{colour}"/>')

    sx, sy = (x1 + ux * hl, y1 + uy * hl) if both else (x1, y1)
    ex, ey = x2 - ux * hl, y2 - uy * hl
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out = (f'<line x1="{st.fmt(sx)}" y1="{st.fmt(sy)}" x2="{st.fmt(ex)}" y2="{st.fmt(ey)}" '
           f'stroke="{colour}" stroke-width="{width}"{d}/>' + head(x2, y2, ux, uy))
    if both:
        out += head(x1, y1, -ux, -uy)
    return out


def person(x, y):
    """Tiny person from figure 1.3, top-left corner (x, y), about 16 x 24 px."""
    return (f'<g transform="translate({x},{y})" stroke="{TEXT}" stroke-width="1.5">'
            f'<rect x="2" y="11" width="11" height="12" rx="3.5" fill="{st.HIGHLIGHT_TINT}"/>'
            f'<circle cx="7.5" cy="5.5" r="4" fill="{st.NEUTRAL_TINT}"/></g>')


def robot_and_falling_ball(x, y, scale=0.8):
    """Figure 1.3's world-model icon: a robot predicting where a ball will fall (dashed = imagined)."""
    return (f'<g transform="translate({x},{y}) scale({scale})" stroke-width="2.4" stroke-linecap="round" '
            f'stroke-linejoin="round"><g stroke="{ACCENT}">'
            f'<line x1="15" y1="6" x2="15" y2="10"/><circle cx="15" cy="4" r="2.2" fill="{ACCENT}"/>'
            f'<rect x="3" y="10" width="24" height="18" rx="5" fill="#ffffff"/>'
            f'<circle cx="15" cy="19" r="5.5" fill="{st.ACCENT_TINT}"/>'
            f'<circle cx="15" cy="19" r="1.8" fill="{ACCENT}" stroke="none"/>'
            f'<rect x="5" y="30" width="20" height="16" rx="4" fill="#ffffff"/>'
            f'<line x1="10" y1="46" x2="10" y2="53"/><line x1="20" y1="46" x2="20" y2="53"/></g>'
            f'<circle cx="48" cy="11" r="6" fill="{st.HIGHLIGHT_TINT}" stroke="{TEXT}"/>'
            f'<line x1="48" y1="20" x2="48" y2="34" stroke="{ACCENT}" stroke-dasharray="3 4"/>'
            f'<circle cx="48" cy="45" r="6" fill="none" stroke="{ACCENT}" stroke-dasharray="3 3"/>'
            f'<line x1="37" y1="54" x2="59" y2="54" stroke="{TEXT}"/></g>')


def car(cx, cy):
    """Small top-down car in blue, nose to the right, as in the imitation-learning figures, plus wheels."""
    wheels = "".join(f'<rect x="{st.fmt(cx + dx - 3.5)}" y="{st.fmt(cy + dy - 1.5)}" width="7" height="3" rx="1" '
                     f'fill="{TEXT}"/>' for dx in (-8, 8) for dy in (-9, 9))
    return (wheels + f'<rect x="{st.fmt(cx - 14)}" y="{st.fmt(cy - 8)}" width="28" height="16" rx="5" fill="{ACCENT}"/>'
            f'<rect x="{st.fmt(cx + 2)}" y="{st.fmt(cy - 5)}" width="5" height="10" rx="1.5" fill="#ffffff"/>')


def step_pill(x, y, n, s):
    """Numbered step of the plan; (x, y) = top-left. Returns (markup, width)."""
    w = 26 + st.text_width(s, 14) + 9
    return (rect(x, y, w, 26, "#ffffff", PANEL_EDGE, sw=1.25, rx=13)
            + f'<circle cx="{st.fmt(x + 13)}" cy="{st.fmt(y + 13)}" r="8.5" fill="{st.NEUTRAL_TINT}" stroke="{EDGE}"/>'
            + st.text(x + 13, y + 17.5, str(n), 12, MUTED, 600, "middle")
            + st.text(x + 27, y + 18, s, 14), w)


body = []

# ---------------------------------------------------------------------------- the request coming in
req = "“Please tidy the kitchen”"
rw = st.text_width(req, 15) + 26
body += [person(SX + 2, Y_REQ - 13),
         rect(SX + 28, Y_REQ - 16, rw, 32, "#ffffff", PANEL_EDGE, sw=1.25, rx=16),
         st.text(SX + 28 + 13, Y_REQ + 5, req, 15),
         arrow(SX + 70, Y_REQ + 17, SX + 70, PY - 2)]

# ---------------------------------------------------------------------------- planner
body.append(rect(SX, PY, SW, PH, PANEL, PANEL_EDGE))
body.append(st.text(SX + PAD, PY + 30, "Planner", 20, TEXT, 600))
body.append(st.pill(SX + PAD + st.text_width("Planner", 20, 600) + 22, PY + 28, "slow"))
body.append(st.text(SX + PAD, PY + 55, "Breaks the request into steps, with common sense", 15))
body.append(st.text(SX + PAD, PY + 55 + LH, "from language models (the AI behind chatbots).", 15))
x = SX + PAD
for i, s in enumerate(["pick up the cup", "open dishwasher", "put it in"], 1):
    m, w = step_pill(x, PY + 86, i, s)
    body.append(m)
    x += w + 6

# planner -> skill
ax = SX + 70
body.append(arrow(ax, PY + PH + 2, ax, SY - 2))
body.append(st.text(ax + 14, PY + PH + 30, "one step at a time", st.SIZE_SMALL, MUTED))

# ---------------------------------------------------------------------------- skill (my car's layer)
body.append(rect(SX, SY, SW, SH, st.ACCENT_PALE, ACCENT, sw=2.25))
tab = "My car learned only this layer"
tw = st.text_width(tab, 14, 600) + 24
tx = SX + SW - 14 - tw
body.append(rect(tx, SY - 13, tw, 26, ACCENT, ACCENT, sw=1, rx=13))
body.append(st.text(tx + tw / 2, SY + 5, tab, 14, "#ffffff", 600, "middle"))
body.append(st.text(SX + PAD, SY + 34, "Skill (a reflex)", 20, TEXT, 600))
body.append(st.pill(SX + PAD + st.text_width("Skill (a reflex)", 20, 600) + 22, SY + 32, "fast"))
body.append(st.text(SX + PAD, SY + 59, "Turns what it senses into motor commands.", 15))
body.append(st.text(SX + PAD, SY + 59 + LH,
                    f'Learned by <tspan fill="{ACCENT}" font-weight="600">practice</tspan> and '
                    f'<tspan fill="{HIGHLIGHT}" font-weight="600">copying</tspan>.', 15, escape=False))
body.append(rect(SX + 12, SY + 92, SW - 24, 32, "#ffffff", st.ACCENT_TINT, sw=1.5, rx=8))
body.append(car(SX + 12 + 24, SY + 108))
body.append(st.text(SX + 12 + 48, SY + 113, "steering and one pedal, 25 times a second", 15, ACCENT))

# skill <-> body
dx, ux = SX + 70, SX + 230
body.append(arrow(dx, SY + SH + 2, dx, BY - 2))
body.append(st.text(dx + 14, SY + SH + 33, "commands", st.SIZE_SMALL, MUTED))
body.append(arrow(ux, BY - 2, ux, SY + SH + 2))
body.append(st.text(ux + 14, SY + SH + 33, "what it senses", st.SIZE_SMALL, MUTED))

# ---------------------------------------------------------------------------- body
body.append(rect(SX, BY, SW, BH, PANEL, PANEL_EDGE))
body.append(st.text(SX + PAD, BY + 37, "Body", 20, TEXT, 600))
body.append(st.text(SX + PAD + 58, BY + 36, "motors and sensors (wheels, hands, cameras)", 15))

# ---------------------------------------------------------------------------- world model
body.append(rect(WX, WY, WW, WH, "#ffffff", EDGE, sw=1.75, dash="7 5"))
body.append(robot_and_falling_ball(WX + 16, WY + 16))
body.append(st.text(WX + 76, WY + 46, "World model", 20, TEXT, 600))
wm = ["Imagines the answer to",
      "\u201cwhat happens if I do this?\u201d",
      "so the robot can try a move",
      "in its head before making it."]
for i, s in enumerate(wm):
    body.append(st.text(WX + PAD, WY + 96 + i * LH, s, 15))
yl = WY + WH - 92                  # the prediction caveat sits at the foot of the box
body.append(f'<line x1="{WX + PAD}" y1="{yl}" x2="{WX + WW - PAD}" y2="{yl}" stroke="{DIVIDER}" stroke-width="1.5"/>')
body.append(st.text(WX + PAD, yl + 28, "Still an open problem", 15, TEXT, 600))
body.append(st.text(WX + PAD, yl + 28 + 19, "(as of Dec 2026). Errors can", st.SIZE_SMALL, MUTED))
body.append(st.text(WX + PAD, yl + 28 + 38, "grow with each imagined step.", st.SIZE_SMALL, MUTED))

# links: planner <-> world model, skill <-> world model
gm = (GX0 + GX1) / 2
for y, s in [(PY + 66, "check a plan"), (SY + 66, "try a move")]:
    body.append(arrow(GX0 + 4, y, GX1 - 4, y, EDGE, 2, dash="5 4", both=True))
    body.append(st.text(gm, y - 10, s, st.SIZE_SMALL, MUTED, anchor="middle"))

# ---------------------------------------------------------------------------- the two speeds, one example
body.append(st.text(SX, FOOT, "Figure's Helix reads the scene 7 to 9 times a second with its slower model", st.SIZE_SMALL, MUTED))
body.append(st.text(SX, FOOT + 19, "and sends motor commands 200 times a second, by its maker's own account "
                    "(Figure, Feb 2025).", st.SIZE_SMALL, MUTED))

TITLE = "One design for a robot brain, and the layer my car learned"
DESC = ("One possible design: a stack of three layers with a fourth beside it. A person asks: please tidy the kitchen. Top layer, the "
        "planner (slow): it breaks the request into steps, with common sense from language models, the AI behind "
        "chatbots; example steps: pick up the cup, open dishwasher, put it in. It sends one step at a time to "
        "the middle layer, the skill or reflex (fast), which turns what it senses into motor commands and is "
        "learned by practice and copying. This middle layer is marked: my car learned only this layer; a small car "
        "icon notes steering and one pedal, 25 times a second. The bottom layer is the body: motors and sensors such as "
        "wheels, hands and cameras; commands go down to it and what it senses comes back up. Beside the "
        "planner and the skill, in a dashed box, is the world model, drawn as a robot imagining where a ball will "
        "fall. It imagines the answer to: what happens if I do this? So the robot can try a move in its head before "
        "making it; it links to the planner to check a plan and to the skill to try a move. Long-range prediction remains open "
        "as of December 2026: errors can grow with each imagined step. A note at the foot gives one "
        "example of the two speeds: Figure's Helix reads the scene 7 to 9 times a second with its slower model "
        "and sends motor commands 200 times a second, by its maker's own account (February 2025).")


def main() -> None:
    OUT.write_text(st.document(W, H, TITLE, DESC, body), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
