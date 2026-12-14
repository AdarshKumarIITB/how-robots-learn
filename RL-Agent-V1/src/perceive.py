"""Hand-built perception for car 1 (DESIGN.md section 4, car 1, steps 1-5): the bird's-eye picture -> 36 numbers.

    perceive(bev) -> float32 array of exactly 36 numbers. PERCEIVE_NAMES gives plain-words names, PERCEIVE_SLICES
    gives where each group sits.

Reads only picture channels 0 (drivable road), 3 (cones), 6 (wet look) and 7 (in-map mask, used only as a gate).
Channel 1 (edge lines) is allowed by the brief but not needed: the drivable run already ends at the kerb. It never
reads channel 2 (the centreline, painted from the map) and no telemetry. Pure function: no state, no env, no track
object. (tests/test_perceive.py checks the source for this, and that changing channels 2, 4, 5 changes nothing.)

Picture geometry (verified in game/sensors/bev.py:26-27 and :168-169 and by test_sign_convention):
  The car sits at row 80, col 48. One cell is 1 m. Heading is up (rows decrease). Cell (r, c) is 80 - r metres
  ahead and c - 48 metres to the car's RIGHT (bev.py:41 d_lat = col - 48; bev.py:168-169 puts positive d_lat at
  the car's right-hand side of the world, i.e. the point (x + d_lat*sin(psi), y - d_lat*cos(psi))). So
  ahead = 80 - row and left = -(col - 48), as DESIGN.md says. A cell is centred on the integer row/col, so a
  run of road cells a..b spans a - 0.5 .. b + 0.5.

Sign conventions settled by test_sign_convention / test_lateral_and_heading (these are what the numbers mean):
  lateral position  = where the road centre is at the car's row, seen from the car, left positive, metres.
                      It is MINUS the track error e_y (car left of the centre -> e_y > 0, lateral < 0).
  heading to road   = angle of the road direction relative to the car's nose, positive when the road ahead
                      bends to the car's LEFT. It is MINUS e_psi = atan2(sin_epsi, cos_epsi).
  So lateral ~ -e_y and heading ~ -e_psi: both say "which way the road is, from the car".

The algorithm:
 1. Follow the road. Start at the car's cell in channel 0. Walk up one row at a time, keeping the run of road cells
    that overlaps the run below. Stop when none overlaps, the picture ends, or the run suddenly gets very wide (see
    WIDE_JUMP below). Also walk down 4 rows (to row 84) for the heading fit. If the car's row has no road at col 48,
    take the nearest run within 6 cells; if none, every road number is 0 and the reach is 0.
 2. Road ahead (17): 16 bands of 5 m (band k = rows [75-5k, 80-5k)); midpoint of the followed run averaged over the
    band's rows, as a sideways offset from the car in metres, left positive. Bands after the road ends repeat the
    last value. Then reach = bands with any followed row / 16.
 3. Road (4): lateral position (above); heading to the road = slope angle of the least-squares line through the run
    midpoints over rows 76..84 (fewer if the road ends); gap to the left edge and to the right edge at the car's row
    in metres, from the run's ends (the run includes the kerb, 0.8 m outside the white line; the game ends the lap
    at 4.8 m from the centreline, game/env/racecar_env.py:509). The picture paints the road 10 or 11 cells wide for a
    true 9.6 m (measured in tests/perceive_check.txt), so a centred car reads about 5.0 to 5.5 m each side, not 4.8.
 4. Cones (12): blobs in channel 3 (scipy.ndimage.label, 8-connected) -> centroid -> ahead = 80 - row, left =
    -(col - 48). Keep ahead in [-5, 80], nearest first, 4 of them: (ahead / 80, left / 10, 1). Empty slot: (1, 0, 0).
    Cones anywhere in the picture count (also on another leg of the circuit), as DESIGN.md says.
 5. Wet (3): along the followed road, each band's share of wet (channel 6) cells among the followed run's cells.
    Wet start = distance to the first band with share > 0.5 (0 if the car's own row is wet); wet end = distance to the
    first non-wet band after it. A band's distance is its near edge, measured ALONG the road centre (the polyline
    through the band midpoints), which is 5k + 0.5 m on a straight road and longer on a bend. Along the road, not
    straight up the picture, so it matches the track distance; measured: see tests/perceive_check.txt. Both are
    capped at 80 m and divided by 80 (1.0 = none seen or beyond the view). In-wet flag = 1 if more than half of the
    cells in rows 79..81, cols 46..50 are wet.

Known limit. The method reads the road row by row, so it is sound while the car points within about 30 degrees of the
road. When the car is spun or slides sideways across the road (|e_psi| above about 0.5 rad) the rows run along the road,
and the road numbers are wrong (3.6 percent of the on-track steps of the test drive; see tests/perceive_check.txt). A
road that bends more than about 60 degrees away from straight up the picture is read less well too, so band offsets
beyond a hard bend (a hairpin, the chicane) are rough: that is the reach and the jump the hairpin test measures.

One deviation from the plain walk of DESIGN.md step 1, needed for the hairpin gate (tests/test_perceive.py
test_hairpin): WIDE_JUMP. At a U-turn the road runs sideways across the picture, and a row of it is one very wide
run that also covers the return leg. Its midpoint is meaningless. The walk stops when a row's run is both wider
than WIDE_MIN_CELLS and more than WIDE_GROWTH times the run below it.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy import ndimage

# --- picture geometry (game/sensors/bev.py:26-27) ---
CAR_ROW = 80
CAR_COL = 48
GRID = 96

# --- the plan ---
N_BANDS = 16
BAND_ROWS = 5
N_CONES = 4
SNAP_CELLS = 6              # nearest run within this many cells if the car's own cell is not road
HEADING_ROWS = (76, 84)     # inclusive: least-squares line over these rows
LAST_ROW_DOWN = 84          # the walk goes down to this row for the heading fit
CONE_AHEAD_MIN = -5.0
CONE_AHEAD_MAX = 80.0
WET_FLAG_BOX = (slice(79, 82), slice(46, 51))   # rows 79..81, cols 46..50
WET_SHARE = 0.5
VIEW_M = 80.0

# --- the hairpin guard (see module docstring) ---
WIDE_MIN_CELLS = 20
WIDE_GROWTH = 1.5

PERCEIVE_DIM = 36
PERCEIVE_NAMES = (
    # road (4)
    "road centre offset at the car (lateral position, m, left positive, equals minus e_y)",
    "heading to the road (rad, positive when the road ahead bends left, equals minus e_psi)",
    "gap to the left edge (m)",
    "gap to the right edge (m)",
    # road ahead (17)
    *(f"road midpoint offset {BAND_ROWS * k}-{BAND_ROWS * (k + 1)} m ahead (m, left positive)"
      for k in range(N_BANDS)),
    "road reach (share of the 16 bands with road)",
    # cones (12)
    *(f"cone {i} {part}" for i in range(1, N_CONES + 1)
      for part in ("distance ahead / 80", "left offset / 10", "present")),
    # wet (3)
    "distance to wet start / 80", "distance to wet end / 80", "in wet",
)
PERCEIVE_SLICES = {"road": slice(0, 4), "road_ahead": slice(4, 21), "cones": slice(21, 33), "wet": slice(33, 36)}
assert len(PERCEIVE_NAMES) == PERCEIVE_DIM and len(set(PERCEIVE_NAMES)) == PERCEIVE_DIM

_CONE_STRUCT = np.ones((3, 3), dtype=bool)          # 8-connected
_EMPTY_CONES = [1.0, 0.0, 0.0] * N_CONES
_ROWS_USED = LAST_ROW_DOWN + 1                       # rows 0..84 of the picture
_ZERO_ROAD = np.zeros(21, dtype=np.float32)


def _runs(road: np.ndarray) -> Tuple[list, list, list]:
    """All runs of road cells in every row of `road` (bool, rows x 96).

    Returns (starts, ends, offsets) as plain lists; row r owns entries offsets[r]:offsets[r + 1]; `ends` is the last
    road column of the run (inclusive)."""
    n = road.shape[0]
    pad = np.zeros((n, GRID + 2), dtype=np.int8)
    pad[:, 1:GRID + 1] = road
    edge = np.flatnonzero(pad[:, 1:] - pad[:, :-1])  # +1 where a run starts, -1 just after it ends, row-major
    first = edge[0::2]                               # starts and ends alternate, because every row is closed by a pad
    last = edge[1::2]
    width = GRID + 1
    offsets = np.searchsorted(first, np.arange(n + 1) * width)
    return (first % width).tolist(), (last % width - 1).tolist(), offsets.tolist()


def _follow(starts: list, ends: list, offsets: list):
    """Walk the car's own piece of road. Returns (first_row, last_row, a, b) or None.

    a, b are dicts-free lists indexed by row: a[r], b[r] = first and last road column of the followed run in row r
    (only valid for first_row <= r <= LAST_ROW_DOWN)."""
    r0 = CAR_ROW
    best, best_d = -1, SNAP_CELLS + 1
    for j in range(offsets[r0], offsets[r0 + 1]):
        a, b = starts[j], ends[j]
        d = 0 if a <= CAR_COL <= b else min(abs(a - CAR_COL), abs(b - CAR_COL))
        if d < best_d:
            best, best_d = j, d
    if best < 0:
        return None
    ra = [0] * _ROWS_USED
    rb = [0] * _ROWS_USED
    ra[r0], rb[r0] = starts[best], ends[best]

    # up
    a, b = ra[r0], rb[r0]
    top = r0
    for r in range(r0 - 1, -1, -1):
        best, best_ov = -1, 0
        for j in range(offsets[r], offsets[r + 1]):
            lo = starts[j] if starts[j] > a else a
            hi = ends[j] if ends[j] < b else b
            ov = hi - lo + 1
            if ov > best_ov:
                best, best_ov = j, ov
        if best < 0:
            break
        w_new = ends[best] - starts[best] + 1
        if w_new > WIDE_MIN_CELLS and w_new > WIDE_GROWTH * (b - a + 1):
            break
        a, b = starts[best], ends[best]
        ra[r], rb[r] = a, b
        top = r

    # down
    a, b = ra[r0], rb[r0]
    bottom = r0
    for r in range(r0 + 1, LAST_ROW_DOWN + 1):
        best, best_ov = -1, 0
        for j in range(offsets[r], offsets[r + 1]):
            lo = starts[j] if starts[j] > a else a
            hi = ends[j] if ends[j] < b else b
            ov = hi - lo + 1
            if ov > best_ov:
                best, best_ov = j, ov
        if best < 0:
            break
        a, b = starts[best], ends[best]
        ra[r], rb[r] = a, b
        bottom = r
    return top, bottom, ra, rb


def perceive(bev: np.ndarray) -> np.ndarray:
    """Picture (8, 96, 96) float32 -> 36 float32 numbers; layout in PERCEIVE_NAMES / PERCEIVE_SLICES."""
    out = np.empty(PERCEIVE_DIM, dtype=np.float32)

    # ---- cones (channel 3): 12 numbers ----
    cones = _EMPTY_CONES
    cone_mask = bev[3, :_ROWS_USED] > 0.5
    if cone_mask.any():
        lab, n = ndimage.label(cone_mask, structure=_CONE_STRUCT)
        rr, cc = np.nonzero(lab)
        lb = lab[rr, cc]
        cnt = np.bincount(lb, minlength=n + 1)[1:]
        row_c = np.bincount(lb, weights=rr, minlength=n + 1)[1:] / cnt
        col_c = np.bincount(lb, weights=cc, minlength=n + 1)[1:] / cnt
        ahead = CAR_ROW - row_c
        keep = (ahead >= CONE_AHEAD_MIN) & (ahead <= CONE_AHEAD_MAX)
        if keep.any():
            ahead, left = ahead[keep], -(col_c[keep] - CAR_COL)
            order = np.argsort(ahead, kind="stable")[:N_CONES]
            cones = []
            for i in order.tolist():
                cones += [ahead[i] / VIEW_M, left[i] / 10.0, 1.0]
            cones += _EMPTY_CONES[:3 * (N_CONES - len(order))]
    out[21:33] = cones

    # ---- in-wet flag (channel 6) ----
    wet = bev[6, :_ROWS_USED] > 0.5
    in_wet = 1.0 if int(wet[WET_FLAG_BOX].sum()) > 7 else 0.0           # more than half of 15 cells

    # ---- follow the road (channel 0, gated by channel 7) ----
    road = (bev[0, :_ROWS_USED] > 0.5) & (bev[7, :_ROWS_USED] > 0.5)
    starts, ends, offsets = _runs(road)
    walk = _follow(starts, ends, offsets)
    if walk is None:
        out[0:21] = _ZERO_ROAD
        out[33:36] = (1.0, 1.0, in_wet)
        return out
    top, bottom, ra, rb = walk

    # ---- road (4) ----
    mids = [CAR_COL - 0.5 * (a + b) for a, b in zip(ra, rb)]            # per row, left positive, metres
    lateral = mids[CAR_ROW]
    lo_row, hi_row = max(HEADING_ROWS[0], top), min(HEADING_ROWS[1], bottom)
    heading = 0.0
    if hi_row > lo_row:
        n = hi_row - lo_row + 1
        us = [CAR_ROW - r for r in range(lo_row, hi_row + 1)]
        xs = mids[lo_row:hi_row + 1]
        mu, mx = sum(us) / n, sum(xs) / n
        var = sum((u - mu) ** 2 for u in us)
        slope = sum((u - mu) * (x - mx) for u, x in zip(us, xs)) / var
        heading = math.atan(slope)
    out[0:4] = (lateral, heading,
                CAR_COL + 0.5 - ra[CAR_ROW],                                # gap to the left edge
                rb[CAR_ROW] + 0.5 - CAR_COL)                                # gap to the right edge

    # ---- road ahead (17) and wet (3), band by band ----
    wet_cum = None
    if wet.any():
        wet_cum = np.zeros((_ROWS_USED, GRID + 1), dtype=np.int32)
        np.cumsum(wet[:, :], axis=1, out=wet_cum[:, 1:])
    last = lateral
    reach = 0
    wet_start = wet_end = None
    if wet_cum is not None:
        own_wet = (wet_cum[CAR_ROW, rb[CAR_ROW] + 1] - wet_cum[CAR_ROW, ra[CAR_ROW]]) * 2 > (rb[CAR_ROW] - ra[CAR_ROW] + 1)
        if own_wet:
            wet_start = 0.0
    prev_ahead, prev_mid, path = 0.0, lateral, 0.0                          # path = length along the road centre
    for k in range(N_BANDS):
        r_hi = CAR_ROW - 1 - BAND_ROWS * k                              # nearest row of the band
        r_lo = r_hi - BAND_ROWS + 1                                     # farthest row of the band
        if r_hi < top:
            out[4 + k] = last
            continue
        rows = range(max(r_lo, top), r_hi + 1)
        last = sum(mids[rows.start:rows.stop]) / len(rows)
        out[4 + k] = last
        reach += 1
        if wet_cum is not None:
            # distance along the road centre to the band's near edge (equals 5k + 0.5 on a straight road)
            ahead = CAR_ROW - 0.5 * (rows[0] + rows[-1])
            seg = math.hypot(ahead - prev_ahead, last - prev_mid)
            path += seg
            near = path - (ahead - (BAND_ROWS * k + 0.5)) * seg / (ahead - prev_ahead)
            prev_ahead, prev_mid = ahead, last
            cells = wets = 0
            for r in rows:
                cells += rb[r] - ra[r] + 1
                wets += int(wet_cum[r, rb[r] + 1] - wet_cum[r, ra[r]])
            is_wet = wets > WET_SHARE * cells
            if wet_start is None:
                if is_wet:
                    wet_start = near
            elif wet_end is None and not is_wet:
                wet_end = near
    out[20] = reach / N_BANDS
    out[33:36] = (1.0 if wet_start is None else min(wet_start, VIEW_M) / VIEW_M,
                  1.0 if (wet_start is None or wet_end is None) else min(wet_end, VIEW_M) / VIEW_M,
                  in_wet)
    return out
