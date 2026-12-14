"""Draw two ways to set the car network's weights.

The rounded count comes from imitation-learning/weight-edit/harness/net.py:19-37.
The pictured links are illustrative. The car's inputs and outputs are described in
imitation-learning/weight-edit/harness/INPUT_LAYOUT.md:24-28.
"""

from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-4-1-two-ways-to-set-the-numbers.svg"

W, H = st.WIDTH, 322
TEAL, TEAL_PALE = "#0f766e", "#f0fdfa"
INPUTS = (("Speed", 75), ("Last pedal", 101), ("Lidar distances", 127), ("Wet road ahead", 153))
OUTPUTS = (("Steer", 101), ("Pedal", 137))
LAYERS = [
    [(186, y) for _, y in INPUTS],
    [(330, y) for y in range(69, 173, 24)],
    [(435, y) for y in range(69, 173, 24)],
    [(539, y) for _, y in OUTPUTS],
]
HIGHLIGHT_LINK = (LAYERS[0][1], LAYERS[1][1])


def line(x1, y1, x2, y2, colour, width):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{colour}" stroke-width="{width}" stroke-linecap="round"/>')


def network():
    wires = []
    for left, right in zip(LAYERS, LAYERS[1:]):
        for (x1, y1) in left:
            for (x2, y2) in right:
                wires.append(f"M{x1},{y1} L{x2},{y2}")
    body = [f'<path d="{" ".join(wires)}" fill="none" stroke="{st.DIVIDER}"/>',
            line(*HIGHLIGHT_LINK[0], *HIGHLIGHT_LINK[1], st.TEXT, 1.6)]
    for layer in LAYERS:
        for x, y in layer:
            body.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{st.WHITE}" stroke="{st.TEXT}" stroke-width="1.5"/>')
    for name, y in INPUTS:
        body.append(st.text(170, y + 5, name, anchor="end"))
    for name, y in OUTPUTS:
        body.append(st.text(553, y + 5, name))
    return body


def build():
    body = network()
    body += [
        st.text(258, 24, "A weight sits on each link", st.SIZE_PANEL, weight=600, anchor="middle"),
        st.text(258, 45, "It sets how much one affects the next", st.SIZE_SMALL, st.MUTED, anchor="middle"),
        line(273, 111, 284, 122, st.TEXT, 4),
        '<circle cx="258" cy="97" r="21" fill="white"/>',
        '<clipPath id="fig41-lens"><circle cx="258" cy="97" r="21"/></clipPath>',
        f'<g clip-path="url(#fig41-lens)">{line(*HIGHLIGHT_LINK[0], *HIGHLIGHT_LINK[1], st.TEXT, 3)}</g>',
        f'<circle cx="258" cy="97" r="21" fill="none" stroke="{st.TEXT}" stroke-width="2"/>',
        st.text(744, 84, "About 180,000", st.SIZE_BIG, weight=700, anchor="end"),
        st.text(744, 106, "numbers in all", st.SIZE_KEY, st.MUTED, anchor="end"),
        st.text(380, 205, "Two ways to set them", st.SIZE_KEY, st.MUTED, 600, "middle"),
        f'<path d="M292,200 H194 V222 M468,200 H566 V222" fill="none" stroke="{st.EDGE}" stroke-width="1.5"/>',
    ]
    for x, background, ink, name, method, detail in (
        (16, "#f9fafb", st.TEXT, "Learn them", "Practice or copying", "Adjust many weights a little at a time"),
        (388, TEAL_PALE, TEAL, "Write them", "Like a program", "Choose weights to write a rule"),
    ):
        body += [
            f'<rect x="{x}" y="222" width="356" height="86" rx="10" fill="{background}"/>',
            st.text(x + 18, 255, name, st.SIZE_PANEL, ink, 700),
            st.text(x + 128, 255, method, st.SIZE_SMALL, st.MUTED),
            st.text(x + 18, 282, detail, st.SIZE_KEY),
        ]
    return st.document(W, H, "Two ways to set the numbers",
                       "My car's network has about 180,000 numbers. A weight on a link sets how much one thing "
                       "affects the next. Practice and copying adjust many weights a little at a time. "
                       "The AI model can choose weights to write a rule.", body)


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
