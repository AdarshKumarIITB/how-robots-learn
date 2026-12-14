"""Hash-locked evaluation seed sets, disjoint from training seeds."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable

DEV_SEEDS: tuple[int, ...] = tuple(range(10000, 10100))
FINAL_SEEDS: tuple[int, ...] = tuple(range(20000, 20200))
# Selection seeds (C5): used to pick checkpoints and decide between arms; DEV stays for reporting, FINAL stays untouched.
# Not part of _canonical(): seed_lists_sha256() is unchanged on purpose.
SEL_SEEDS: tuple[int, ...] = tuple(range(30000, 30100))
_EVAL_SEEDS = frozenset(DEV_SEEDS) | frozenset(FINAL_SEEDS) | frozenset(SEL_SEEDS)


def assert_no_overlap(train_bases: Iterable[int]) -> None:
    """Raise AssertionError if any train seed base collides with eval seeds."""
    overlap = sorted(set(train_bases) & _EVAL_SEEDS)
    assert not overlap, f"train seed bases overlap eval seeds: {overlap}"


def _canonical() -> str:
    dev = ",".join(map(str, DEV_SEEDS))
    final = ",".join(map(str, FINAL_SEEDS))
    return f"DEV:{dev}\nFINAL:{final}\n"


def seed_lists_sha256() -> str:
    return hashlib.sha256(_canonical().encode()).hexdigest()
