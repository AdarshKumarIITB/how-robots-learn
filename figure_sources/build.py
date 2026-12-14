"""Generate the whitepaper SVGs from the simulator and published tables."""
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
HELPERS = {"make_fig_3_rl_style.py", "make_fig_3_rl_toy.py"}


def main() -> None:
    output = Path(os.environ.get("APEX_FIGURE_OUTPUT", HERE / "output")).resolve()
    environment = os.environ.copy()
    environment.update(APEX_FIGURE_OUTPUT=str(output), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    for script in sorted((HERE / "scripts").glob("*.py")):
        if script.name in HELPERS:
            continue
        subprocess.run([sys.executable, str(script)], check=True, cwd=HERE.parent, env=environment)
    images = sorted(output.glob("*.svg"))
    for image in images:
        ElementTree.parse(image)
    print(f"Parsed {len(images)} SVG files in {output}")


if __name__ == "__main__":
    main()
