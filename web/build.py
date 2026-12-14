"""Build the Pyodide game bundle for GitHub Pages."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent.parent
BRIDGE = Path(__file__).with_name("apex_browser.py")
BUNDLE = ROOT / "site" / "play" / "game.zip"


def sources(game_dir):
    """Collect the environment, its dependencies, and the desktop keyboard controls."""
    paths = [game_dir / "__init__.py"]
    for folder in ("dynamics", "env", "sensors"):
        paths.extend(sorted((game_dir / folder).glob("*.py")))
    paths.extend(game_dir / "ui" / name for name in ("__init__.py", "keyboard_ctrl.py"))
    files = {f"game/{path.relative_to(game_dir).as_posix()}": path.read_bytes() for path in paths}
    files["apex_browser.py"] = BRIDGE.read_bytes()
    return files


def code_version(files):
    digest = hashlib.sha256()
    for name, source in sorted(files.items()):
        digest.update(name.encode("utf-8") + b"\0" + source + b"\0")
    return f"sha256:{digest.hexdigest()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", type=Path, default=ROOT / "game")
    args = parser.parse_args()

    files = sources(args.game_dir)
    version = code_version(files)
    files["apex-version.txt"] = (version + "\n").encode("utf-8")
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(BUNDLE, "w") as archive:
        for name, data in files.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(f"{BUNDLE.relative_to(ROOT)} ({BUNDLE.stat().st_size:,} bytes) {version}")


if __name__ == "__main__":
    main()
