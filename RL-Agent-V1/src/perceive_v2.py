"""Hand-built perception, version 2 (input set v1_hand2): src/perceive.py with a corrected cone block.

    perceive(bev) -> float32 array of exactly 36 numbers, same layout as src/perceive.py (PERCEIVE_SLICES).
    The road (4), road ahead (17) and wet (3) numbers are exactly perceive.perceive()'s. Only the 12 cone numbers differ.
    cones_found(bev) -> every cone this rule keeps, in slot order: (ahead m, side m, column), for tests and checks.

src/perceive.py is left exactly as it was, so the first hand-built run (set v1_hand) stays reproducible.

Why version 2 (2026-10-28, analysis/hand_cones/). Version 1 listed the 4 cones with the smallest "ahead" anywhere in the
picture, with the sideways offset in the car's frame / 10. 31 % of listed cones were not on the car's road (other legs of
the circuit) and 59 % were more than 8 m to the side, so after the input scaling 1 m of a near cone's side was about 0.06
units (privileged car: 0.76). A first fix (analysis/hand_cones/perceive_fix.py) kept only cones on the car's road and
measured the side from the road middle at the cone's picture row. Its review found three faults, fixed here:
  a. The side was measured along the picture row. Where the road runs at an angle in the picture (a bend seen from its
     start, the hairpin exit seen from the apex, a car turned on the road) a row cuts the road at a slant, so the side
     grows like 1 / cos(angle) and is meaningless when the road runs across the picture: errors up to 7.9 m on the
     recorded laps and 32 m on placed cars, side numbers up to 48 m (12 units after / 4).
  b. Cones up to 5 m behind the car were sorted first (smallest "ahead"), so a cone just passed held slot 1 in 11-15 % of
     steps and the next cone ahead sat in slot 2.
  c. Order by "ahead" in the car frame is not order along the road round the hairpin.

The cone rule, version 2 (reads picture channels 0 drivable, 3 cones, 7 in-map gate; nothing else):
 1. Cones: blobs in channel 3 (8-connected), centroid; ahead = 80 - row (m). Keep ahead in [-5, 80] (as version 1).
 2. The car's two road edges. At the car's row take the car's run of road cells (the run under col 48, else the nearest
    within 6 cells, the rule of perceive.py). The off-road piece touching that run on its left is the LEFT edge, the
    piece touching it on its right is the RIGHT edge (off-road pieces are 4-connected). The road between them is one
    strip, so the two pieces stay apart round any bend, the hairpin included. If either is missing (the run reaches the
    picture side) or both are one piece, no cone is listed (see Known limits).
 3. Side from the road middle = (dR - dL) / 2, left positive, metres. dL and dR are the distances from the cone's centre
    to the nearest cell of the left and right edge. This is the midpoint of the two visible edges, measured square to
    the road at any road angle. On a straight road up the picture it equals the first fix's row midpoint minus cone column.
 4. A cone counts as on the car's road when: its cell or a neighbour is on the road piece joined to the car's run; dL +
    dR <= MAX_EDGE_SUM (15 m; for cones on the car's road dL + dR measured 10.1 to 11.5 m for 98 % of them, median
    10.8 m: the painted width, to cell centres), so a cone on open ground or on a road not bounded by the car's two
    edges fails; and both dL and dR are no larger than the distance to the picture border plus 1 (otherwise the true
    nearest edge could lie outside the picture).
 5. Distance along the road: the shortest path from the car to the cone inside the car's road piece, on a coarse grid of
    BLOCK x BLOCK cells (4 m; cones are at least 14 m apart along the track, game/env/obstacles.py:159). Cones more than
    ROAD_LIMIT_M (80 m) along the road are dropped. The path hugs the inside of a bend, so on the hairpin it reads
    shorter than the centreline; it is used only for the order and the 80 m limit, never as an input.
 6. Order: cones ahead of the car (ahead >= 0) first, nearest along the road first; then cones up to 5 m behind the car,
    nearest first. So slot 1 is the next cone ahead whenever there is one.
 7. 4 slots, each (ahead / 80, side / 4, 1), side / 4 as the privileged car's cone side; empty slots (1, 0, 0), as
    version 1 and the privileged car. The third number (1 = a cone, 0 = empty) tells a real cone from padding.

Checked against the true cones in tests/test_perceive_v2.py (numbers in tests/perceive_v2_check.txt). The wider
review (cars placed every 2 m of the lap at 3 offsets and 10 headings, 4 cone layouts with a third of the cones knocked
and moved; and the first hand-built car's own recorded laps) is summarised in report/log.md, 2026-10-28.

Known limits.
- Knocked cones still show in channel 3 and are listed while they lie on the car's road: the picture does not say
  whether a cone stands, and the cone speed channels 4 and 5 are not used.
- No cone is listed when the car's row does not cut the car's road exactly once (the car turned far across the road,
  or turned inside the hairpin so that its row also cuts the other leg). Measured on placed cars: never with the car
  within 0.5 rad of the road or facing backwards; 8.5 % of cars turned 1 rad (100 of those 144 in the hairpin);
  90 % of cars turned 1.57 rad (square across the road).
- The rule assumes no other road touches the car's road in the picture. On this circuit two parts of the track more
  than 60 m apart along it are never closer than 35.7 m centre to centre (26 m kerb to kerb).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import perceive as _v1
from perceive import (CAR_COL, CAR_ROW, CONE_AHEAD_MAX, CONE_AHEAD_MIN, GRID, N_CONES, PERCEIVE_DIM, PERCEIVE_SLICES,
                      SNAP_CELLS, VIEW_M, _CONE_STRUCT, _EMPTY_CONES, _ROWS_USED, _runs)

SIDE_SCALE = 4.0          # metres per unit: the privileged car's cone side is also divided by 4
MAX_EDGE_SUM = 15.0       # m; cones on the car's road measured dL + dR 10.1-11.5 m (98 %), see the docstring, step 4
WIN = 14                  # cells searched round a cone for its edges (each edge of an on-road cone is within 13 m)
ROAD_LIMIT_M = VIEW_M     # cones further than this along the road are dropped (80 m, the picture's reach)
BLOCK = 4                 # cells per side of a coarse block for the along-road distance (4 m)

_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_NB = GRID // BLOCK
_WR, _WC = np.indices((2 * WIN + 1, 2 * WIN + 1))
_CONE_SL = PERCEIVE_SLICES["cones"]

PERCEIVE_NAMES = tuple(
    name if not name.startswith("cone ") else name.replace("left offset / 10", "side from the road middle / 4")
    for name in _v1.PERCEIVE_NAMES)
assert len(PERCEIVE_NAMES) == PERCEIVE_DIM and len(set(PERCEIVE_NAMES)) == PERCEIVE_DIM


def _coarse_graph():
    """The coarse grid as a graph: every block joined to its 8 neighbours in both directions, length in metres. Built
    once. Each call writes the lengths for its own road into the graph's data (inf = no road at one end), which is
    cheaper than building a new sparse matrix (each worker process has its own copy)."""
    src, dst, length = [], [], []
    for r in range(_NB):
        for c in range(_NB):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and 0 <= r + dr < _NB and 0 <= c + dc < _NB:
                        src.append(r * _NB + c)
                        dst.append((r + dr) * _NB + c + dc)
                        length.append(BLOCK * math.hypot(dr, dc))
    graph = csr_matrix((np.array(length), (np.array(src), np.array(dst))), shape=(_NB * _NB, _NB * _NB))
    graph.sort_indices()
    rows = np.repeat(np.arange(_NB * _NB), np.diff(graph.indptr))
    return graph, rows, graph.indices.copy(), graph.data.copy()


_GRAPH, _G_FROM, _G_TO, _G_LEN = _coarse_graph()


def _car_run(road: np.ndarray):
    """(first col, last col) of the car's run at the car's row: the run under col 48, else the nearest within
    SNAP_CELLS cells (perceive.py's rule, same tie-break); None if there is none."""
    starts, ends, _ = _runs(road[CAR_ROW][None, :])
    best, best_d = -1, SNAP_CELLS + 1
    for j in range(len(starts)):
        a, b = starts[j], ends[j]
        d = 0 if a <= CAR_COL <= b else min(abs(a - CAR_COL), abs(b - CAR_COL))
        if d < best_d:
            best, best_d = j, d
    return None if best < 0 else (starts[best], ends[best])


def _along_road(piece: np.ndarray, car_col: int):
    """Shortest path length (m) from the car's block to every coarse block of the car's road piece, and the block mask."""
    blocks = piece.reshape(_NB, BLOCK, _NB, BLOCK).any(axis=(1, 3))
    flat = blocks.ravel()
    _GRAPH.data[:] = np.where(flat[_G_FROM] & flat[_G_TO], _G_LEN, np.inf)
    src = (CAR_ROW // BLOCK) * _NB + car_col // BLOCK
    dist = dijkstra(_GRAPH, directed=True, indices=src, limit=ROAD_LIMIT_M + 3 * BLOCK)
    return dist.reshape(_NB, _NB), blocks


def cones_found(bev: np.ndarray) -> list:
    """Every cone kept by the version 2 rule, in slot order: (ahead m, side from the road middle m, picture column)."""
    cone_mask = bev[3, :_ROWS_USED] > 0.5
    if not cone_mask.any():
        return []
    road = (bev[0] > 0.5) & (bev[7] > 0.5)                              # all 96 rows: the edges behind the car count too
    run = _car_run(road)
    if run is None:
        return []
    a, b = run
    off_lab, _ = ndimage.label(~road, structure=_FOUR)
    k_left = off_lab[CAR_ROW, a - 1] if a >= 1 else 0
    k_right = off_lab[CAR_ROW, b + 1] if b + 1 < GRID else 0
    if k_left == 0 or k_right == 0 or k_left == k_right:
        return []                                                       # the car stands across the road
    road_lab, _ = ndimage.label(road, structure=_FOUR)
    piece = road_lab == road_lab[CAR_ROW, a]

    lab, n = ndimage.label(cone_mask, structure=_CONE_STRUCT)
    rr, cc = np.nonzero(lab)
    lb = lab[rr, cc]
    cnt = np.bincount(lb, minlength=n + 1)[1:]
    row_c = np.bincount(lb, weights=rr, minlength=n + 1)[1:] / cnt
    col_c = np.bincount(lb, weights=cc, minlength=n + 1)[1:] / cnt

    kept = []
    for rc, ccen in zip(row_c.tolist(), col_c.tolist()):
        ahead = CAR_ROW - rc
        if not (CONE_AHEAD_MIN <= ahead <= CONE_AHEAD_MAX):
            continue
        r, c = int(round(rc)), int(round(ccen))
        if not piece[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].any():
            continue                                                    # not on the car's road piece
        r0, c0 = max(r - WIN, 0), max(c - WIN, 0)
        win = off_lab[r0:r + WIN + 1, c0:c + WIN + 1]
        dr = _WR[:win.shape[0], :win.shape[1]] + (r0 - rc)
        dc = _WC[:win.shape[0], :win.shape[1]] + (c0 - ccen)
        d2 = dr * dr + dc * dc
        on_left, on_right = win == k_left, win == k_right
        if not on_left.any() or not on_right.any():
            continue
        d_left, d_right = math.sqrt(float(d2[on_left].min())), math.sqrt(float(d2[on_right].min()))
        border = min(rc, GRID - 1 - rc, ccen, GRID - 1 - ccen) + 1.0
        if d_left + d_right > MAX_EDGE_SUM or max(d_left, d_right) > border:
            continue
        kept.append((ahead, 0.5 * (d_right - d_left), ccen, r, c))
    if not kept:
        return []

    dist, blocks = _along_road(piece, (a + b) // 2)
    ranked = []
    for ahead, side, ccen, r, c in kept:
        br, bc = r // BLOCK, c // BLOCK
        if blocks[br, bc]:
            along = float(dist[br, bc])
        else:                                                           # the cone's block holds no road: use a neighbour
            along = float(dist[max(br - 1, 0):br + 2, max(bc - 1, 0):bc + 2].min()) + BLOCK
        if along <= ROAD_LIMIT_M:
            ranked.append((ahead < 0.0, along, math.hypot(ahead, ccen - CAR_COL), ahead, side, ccen))
    ranked.sort()
    return [(t[3], t[4], t[5]) for t in ranked]


def cone_block(bev: np.ndarray) -> list:
    """The 12 cone numbers: 4 slots of (ahead / 80, side from the road middle / 4, 1); empty slots (1, 0, 0)."""
    found = cones_found(bev)[:N_CONES]
    out = []
    for ahead, side, _ in found:
        out += [ahead / VIEW_M, side / SIDE_SCALE, 1.0]
    return out + _EMPTY_CONES[:3 * (N_CONES - len(found))]


def perceive(bev: np.ndarray) -> np.ndarray:
    """Picture (8, 96, 96) float32 -> 36 float32 numbers: perceive.perceive() with the cone block from cone_block()."""
    out = _v1.perceive(bev)
    out[_CONE_SL] = cone_block(bev)
    return out
