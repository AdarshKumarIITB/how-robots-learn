"""Score a trained policy on a specified set of lap seeds."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import paths  # noqa: E402,F401
from scoring import main, parse_seeds, score  # noqa: E402,F401


if __name__ == "__main__":
    main(ROOT)
