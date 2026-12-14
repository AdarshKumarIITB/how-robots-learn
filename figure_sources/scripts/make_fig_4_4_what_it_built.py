"""Pair the problems on test drives with the changes in the final car.

Parts and their functions: imitation-learning/weight-edit/AUDIT_budgeted10_r1.md:109-124.
Problems and results: the same audit at lines 133-159 and the editor's notes at
imitation-learning/weight-edit/harness/runs/wse1/runs/budgeted10_r1/work/notes.md:10-20,
:24-28, :39-51 and :57-81. The dry brake cap was not tested in isolation.
"""

from pathlib import Path

import make_fig_3_rl_style as st

OUT = st.output_dir() / "fig-4-4-what-it-built.svg"

W = st.WIDTH
TEAL, TEAL_PALE = "#0f766e", "#f0fdfa"
ROWS = (
    ("It reached the hairpin too fast.", "Lower the speed limit when", "there is less free road ahead."),
    ("It braked but still left the road.", "Steer toward the side", "with more open road."),
    ("It got stuck holding the pedal.", "Give the last pedal press", "and turn half as much weight."),
    ("It lost grip around wet patches.", "Brake before the wet patch.", "Drive more gently on wet road."),
    ("Hard braking caused a skid on dry road.", "Limit how hard the car can", "brake on dry road."),
    ("At high speed, it steered into the spin.", "At high speed, steer gently", "against the spin."),
)


def build():
    row_top, row_height = 43, 61
    body = [
        st.text(30, 27, "What went wrong", st.SIZE_PANEL, weight=700),
        st.text(416, 27, "What the AI model changed", st.SIZE_PANEL, TEAL, 700),
    ]
    for index, (problem, rule_top, rule_bottom) in enumerate(ROWS):
        y = row_top + index * row_height
        body += [
            f'<rect x="16" y="{y}" width="336" height="55" rx="8" fill="#f9fafb"/>',
            f'<rect x="402" y="{y}" width="342" height="55" rx="8" fill="{TEAL_PALE}"/>',
            f'<path d="M362,{y + 27} H391 M385,{y + 22} L391,{y + 27} 385,{y + 32}" '
            f'fill="none" stroke="{st.EDGE}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>',
            st.text(30, y + 32, problem, st.SIZE_PANEL, weight=600),
            st.text(416, y + 23, rule_top, st.SIZE_PANEL, TEAL, 600),
            st.text(416, y + 42, rule_bottom, st.SIZE_PANEL, TEAL, 600),
        ]
    return st.document(
        W, row_top + len(ROWS) * row_height + 8, "Six changes to the copy of my driving",
        "The car reached the hairpin too fast, so the model lowered the speed limit when there was less free road. "
        "The car braked but still left the road, so the model steered toward the more open side. "
        "The car got stuck repeating its last pedal press or turn, so the model halved the weight of those inputs. "
        "The car lost grip near wet patches, so the model added earlier braking and gentler speed control on wet road. "
        "Hard braking caused skids on dry road, so the model capped braking on dry road. "
        "At high speed the car steered into a spin, so the model steered gently against it.",
        body,
    )


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
