"""Draw the dry-road speed rule without showing its numeric scale.

The speed target rises with front distance. The distance weight is positive and
the speed weight is negative. See imitation-learning/weight-edit/harness/runs/wse1/
runs/budgeted10_r1/turns/t018/block.py:36-45 and the pedal link at lines 47-55.
"""

from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-4-2-a-rule-becomes-a-neuron.svg"

W, H = st.WIDTH, 256
TEAL, TEAL_TINT, TEAL_PALE = "#0f766e", "#ccfbf1", "#f0fdfa"


def chart():
    return [
        st.text(16, 26, "More free road raises the speed limit", st.SIZE_PANEL, weight=700),
        st.text(44, 58, "Car speed", st.SIZE_KEY, st.MUTED),
        f'<path d="M46,178 L340,88 V72 H46 Z" fill="{st.HIGHLIGHT_TINT}"/>',
        f'<path d="M46,178 L340,88 V202 H46 Z" fill="{TEAL_PALE}"/>',
        f'<path d="M46,72 V202 H340 M42,77 L46,72 50,77 M335,198 L340,202 335,206" '
        f'fill="none" stroke="{st.EDGE}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>',
        f'<path d="M46,178 L340,88" fill="none" stroke="{TEAL}" stroke-width="2.5"/>',
        st.text(75, 107, "Brake", st.SIZE_PANEL, st.HIGHLIGHT, 700),
        st.text(75, 127, "Above the limit", st.SIZE_SMALL, st.TEXT),
        st.text(223, 147, "Speed limit", st.SIZE_SMALL, TEAL, 700),
        st.text(187, 171, "Accelerate", st.SIZE_PANEL, TEAL, 700),
        st.text(187, 190, "Below the limit", st.SIZE_SMALL, st.TEXT),
        st.text(193, 230, "Free road ahead", st.SIZE_KEY, st.MUTED, anchor="middle"),
    ]


def neuron():
    return [
        st.text(400, 26, "The rule in one neuron", st.SIZE_PANEL, weight=700),
        f'<rect x="400" y="49" width="344" height="174" rx="10" fill="{TEAL_PALE}"/>',
        st.text(416, 101, "Free road ahead", weight=600),
        st.text(416, 119, "Positive weight", st.SIZE_SMALL, st.MUTED),
        st.text(416, 166, "Car speed", weight=600),
        st.text(416, 184, "Negative weight", st.SIZE_SMALL, st.MUTED),
        f'<path d="M534,96 H557 L608,121 M534,162 H557 L608,137 M662,129 H687 '
        f'M682,125 L687,129 682,133" fill="none" stroke="{TEAL}" stroke-width="1.7" '
        f'stroke-linecap="round" stroke-linejoin="round"/>',
        f'<circle cx="569" cy="102" r="11" fill="{TEAL_TINT}"/>',
        f'<circle cx="569" cy="156" r="11" fill="{TEAL_TINT}"/>',
        st.text(569, 108, "+", 17, TEAL, 700, "middle"),
        st.text(569, 162, "−", 17, TEAL, 700, "middle"),
        f'<circle cx="635" cy="129" r="27" fill="{st.WHITE}" stroke="{TEAL}" stroke-width="1.7"/>',
        st.text(635, 134, "Neuron", st.SIZE_SMALL, TEAL, 700, "middle"),
        st.text(695, 134, "Pedal", st.SIZE_KEY, st.TEXT, 600),
    ]


def build():
    return st.document(
        W, H, "A rule in one neuron",
        "More free road ahead raises the speed limit. Above the limit, the rule calls for braking. "
        "Below it, the rule calls for acceleration. The same rule is shown in one neuron with a positive "
        "weight on free road ahead and a negative weight on car speed. The neuron feeds the pedal.",
        chart() + neuron(),
    )


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
