"""Shared paths, seed ranges and small helpers for the weight-edit harness.

Importing this module puts imitation-learning/human-bc on sys.path and imports its `bc` package. That package puts
distill-dagger, RL-Agent-V1/src and the game code on sys.path (human-bc/bc/__init__.py:16-18, distill-dagger/dd/__init__.py:20-24).
Nothing outside weight-edit/harness is ever written.
"""
from __future__ import annotations
import errno, hashlib, json, os, pathlib, stat, sys
from typing import Iterable, List, Optional, Tuple

HARNESS = pathlib.Path(__file__).resolve().parent            # .../weight-edit/harness
WEIGHT_EDIT = HARNESS.parent                                 # .../imitation-learning/weight-edit
APEX = WEIGHT_EDIT.parents[1]                                # .../apex
HUMAN_BC = APEX / "imitation-learning" / "human-bc"
FROZEN = HUMAN_BC / "frozen" / "cut_1s_mask"                 # the clone, read-only (MANIFEST.sha256)
BUILD = HARNESS / "build"                                    # weight dump, rounded and exact weights, reports
CACHE = HARNESS / "cache"                                    # model folders built from weight files
RUNS = HARNESS / "runs"                                      # default place for run folders
WORKSPACE_MARK = ".editor_workspace"                         # marks a folder the editor can read

if str(HUMAN_BC) not in sys.path:
    sys.path.insert(0, str(HUMAN_BC))
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
import bc  # noqa: E402,F401  (human-bc/bc: sets the paths for RL-Agent-V1 and the game)

# ---- lap seeds --------------------------------------------------------------------------------------------------
# Chosen 2026-11-02. A grep over every text file of the apex repo found no seed in either range (harness/README.md).
PRACTICE = (80000, 80999)       # test-drive passes only
HELDOUT = (90000, 90199)        # final score only; the editor never sees it
PICKING = (30000, 30099)        # final score only, the same laps as human-bc/results/pick_table.md
USED = {                         # never driven by this harness, except the picking laps by the final scorer
    "dev": (10000, 10099), "final, used once": (20000, 20199), "picking": (30000, 30099), "shared baseline": (40000, 40999),
    "used": (50000, 50999), "reserved exam": (60000, 60999), "pick-step practice starts": (70000, 70099)}
MAX_LAPS_PER_PASS = 64
LAP_M = 844.16                   # RL-Agent-V1/src/obs_valid.py:43


def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


for _name, _r in USED.items():   # the two new ranges touch nothing already used
    assert not overlaps(PRACTICE, _r) and not overlaps(HELDOUT, _r), _name
assert not overlaps(PRACTICE, HELDOUT)


def parse_seeds(spec) -> List[int]:
    """A list of ints, an "a-b" string (both ends included) or a comma string. No checks here."""
    if isinstance(spec, str):
        spec = spec.strip()
        if "-" in spec:
            a, b = (int(v) for v in spec.split("-"))
            if a > b: raise ValueError(f"bad seed range {spec!r}")
            return list(range(a, b + 1))
        return [int(v) for v in spec.split(",") if v.strip()]
    out = []
    for v in spec:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v: raise ValueError(f"seed must be an integer, got {v!r}")
        out.append(int(v))
    return out


def check_in(seeds: Iterable[int], rng: Tuple[int, int], what: str) -> List[int]:
    seeds = list(seeds)
    bad = [s for s in seeds if not rng[0] <= s <= rng[1]]
    if bad: raise ValueError(f"{what} seeds must be in {rng[0]}-{rng[1]}; got {bad[:5]}")
    if len(set(seeds)) != len(seeds): raise ValueError(f"{what} seeds repeat")
    return seeds


# ---- files ------------------------------------------------------------------------------------------------------
def sha256_file(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def check_frozen() -> dict:
    """Check the clone against its hash list. Stops on any difference. Never writes there."""
    out = {}
    for line in (FROZEN / "MANIFEST.sha256").read_text().splitlines():
        h, name = line.split()
        if sha256_file(FROZEN / name) != h: raise SystemExit(f"{FROZEN / name} does not match its hash")
        out[name] = h
    return out


def write_json(path, obj) -> pathlib.Path:
    """Laid down in one step, so a stopped job leaves no half-written file."""
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=_plain) + "\n"); tmp.replace(path)
    return path


def _plain(v):
    import numpy as np
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, pathlib.Path): return str(v)
    raise TypeError(f"not JSON: {type(v)}")


class WorkspaceReadError(ValueError):
    """The harness will not read this file from the editor's folder. violation is True when the file is a link, passes
    through one, or has a second name (a hard link): the sandbox refuses to make those, so finding one means it was escaped."""

    def __init__(self, msg: str, violation: bool):
        super().__init__(msg)
        self.violation = violation


def read_workspace_file(work, name, tail: Optional[int] = None, max_bytes: Optional[int] = None) -> bytes:
    """The bytes of the file `name` (a relative path) inside the editor's folder `work`, read without following any link.
    Every part of the path is opened relative to the one before with O_NOFOLLOW, so a link anywhere is refused, and so is
    anything that is not a plain file with one name. Nothing outside `work` can be reached. tail: only the last bytes."""
    rel = pathlib.PurePosixPath(str(name))
    if rel.is_absolute() or not rel.parts or any(p in (".", "..") for p in rel.parts):
        raise WorkspaceReadError(f"{name} is not a path inside the editor's folder", False)
    fds = [os.open(os.path.realpath(work), os.O_RDONLY | os.O_DIRECTORY)]
    try:
        for i, part in enumerate(rel.parts):
            last = i == len(rel.parts) - 1
            try:
                fds.append(os.open(part, os.O_RDONLY | os.O_NOFOLLOW | (os.O_NONBLOCK if last else os.O_DIRECTORY), dir_fd=fds[-1]))
            except OSError as e:          # macOS gives ELOOP for a link, or ENOTDIR for a link opened as a folder
                if e.errno in (errno.ELOOP, errno.ENOTDIR):
                    if e.errno == errno.ELOOP or stat.S_ISLNK(os.stat(part, dir_fd=fds[-1], follow_symlinks=False).st_mode):
                        raise WorkspaceReadError(f"{name} is a link or passes through one ({part})", True) from None
                    raise WorkspaceReadError(f"{name}: {part} is not a folder", False) from None
                raise
        st = os.fstat(fds[-1])
        if not stat.S_ISREG(st.st_mode): raise WorkspaceReadError(f"{name} is not a plain file", False)
        if st.st_nlink != 1: raise WorkspaceReadError(f"{name} is a hard link (one file with {st.st_nlink} names)", True)
        if max_bytes is not None and st.st_size > max_bytes: raise WorkspaceReadError(f"{name} is larger than {max_bytes:,} bytes", False)
        if tail is not None and st.st_size > tail: os.lseek(fds[-1], st.st_size - tail, os.SEEK_SET)
        chunks = []
        while True:
            b = os.read(fds[-1], 1 << 20)
            if not b: break
            chunks.append(b)
        return b"".join(chunks)
    finally:
        for fd in fds: os.close(fd)


def inside_workspace(path) -> bool:
    """True if path is in a folder the editor can read (a parent holds the workspace mark)."""
    p = pathlib.Path(path).resolve()
    return any((q / WORKSPACE_MARK).exists() for q in (p, *p.parents))


def refuse_frozen(path) -> None:
    p = pathlib.Path(path).resolve()
    if p == FROZEN.resolve() or FROZEN.resolve() in p.parents: raise SystemExit(f"refusing to write under the frozen clone: {p}")
