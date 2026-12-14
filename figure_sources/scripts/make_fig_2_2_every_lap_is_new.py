"""Figure 2.2, "Every lap is new": one labelled map of the road, then three laps the game drew.

Top: one large map of the road alone, with the named parts marked. Each part has a dark bracket
that runs beside the road from where the part starts to where it ends, and its name plus a short
plain-words gloss. Also the start/finish line and the direction of travel.

Bottom: three small maps of the same road, one per lap. Each lap the game draws new cones, a new
wet patch and new grip (RacecarGymEnv.reset -> SurfaceField.randomize and generate_dynamic_cones).
This script asks the game for three laps and draws them side by side, as a hand-written SVG.

Run from anywhere:
    PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_2_2_every_lap_is_new.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import make_fig_3_rl_style as st

sys.dont_write_bytecode = True  # keep the repo free of __pycache__

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from game.env.racecar_env import RacecarGymEnv  # noqa: E402

OUT = st.output_dir() / "fig-2-2-every-lap-is-new.svg"

# ---- the named parts of the road -----------------------------------------------------------
# Names and extents (arc length s, metres from the start line) from the game code:
#   main straight  s 0-175    game/env/track.py:125,132-139 (x 0-175 m on y = 0)
#   hairpin        s 175-232  game/env/track.py:126,141-147 (radius 18 m half circle);
#                             cone sector "Hairpin" 170-235 at game/env/obstacles.py:146
#   chicane        s 280-350  game/env/track.py:128,155-162 (waypoints x 120 -> 60 m sit at
#                             s 286-350); cone sector "Chicane" 280-360 at obstacles.py:147
#   sweeping curve the big loop: waypoint group "# 5. Sweeping curve" at track.py:164-183;
#                             cone sector "Sweeping curve" 620-720 at obstacles.py:149.
#                             Marked from s 360 to 735, where the loop turns back towards the start.
# Not marked: the short "intermediate straight" (s 232-272, track.py:127) and the "return
# curves" into the start (track.py:130). Brackets stop 2 m short of each end so that
# neighbouring brackets do not touch.
PARTS = {
    "main": (2.0, 173.0),
    "hairpin": (177.0, 230.0),
    "chicane": (282.0, 348.0),
    "sweep": (362.0, 733.0),
}

# Seeds passed to env.reset(seed=...). Found by searching seeds 0-2999 with the game's own
# randomiser so that the wet patch lands on a different named part each lap (hairpin, chicane,
# sweeping curve) and the cone count differs (13, 9, 11). The asserts in main() check this.
SEEDS = (1415, 1321, 129)
WET_ON = ("the hairpin", "the chicane", "the sweeping curve")

# ---- shared style -------------------------------------------------------------------------
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"  # the page's stack
TEXT = "#1f2937"
MUTED = "#6b7280"
GREY_DARK = "#4b5563"
ROAD = "#e5e7eb"
ROAD_EDGE = "#9ca3af"
WET_FILL = "#93c5fd"   # wet patch, as in figures 2.1 and 2.4
WET_TEXT = "#1d4ed8"
CONE = "#c2410c"       # cones, as in figures 2.1 and 2.4
BRACKET = "#4b5563"

WIDTH = 760

# Big map (the road alone, labelled).
BIG_SCALE = 1.42       # px per metre
BIG_LEFT = 150         # px; room on the left for "Sweeping curve"
BIG_TOP = 40           # px; below the first heading
BRACKET_GAP = 4.5      # m between the road edge and its bracket
TICK = 3.0             # m; bracket end ticks point back at the road

# Small maps (one per lap).
SMALL_GAP = 26         # px between the three maps
CONE_R = 2.7           # px; drawn larger than life (a real cone has a 0.25 m radius)
SMALL_HW = 5.0         # m; small maps draw the road 10 m wide, not 8, so the wet patch shows


def f(v: float) -> str:
    """Short number for SVG coordinates."""
    return f"{v:.1f}".rstrip("0").rstrip(".")


def lap_world(env: RacecarGymEnv, seed: int) -> dict:
    """Reset the game with this seed and read back the lap it drew."""
    env.reset(seed=seed)
    sf = env.surface_field
    wet_start, wet_end = sf.wet_s_range
    return {
        "seed": seed,
        "cones": [tuple(o.pos) for o in env.obstacle_manager.obstacles],
        "wet": (float(wet_start), float(wet_end)),
        "wet_grip": float(sf.wet_mu),
        "dry_grip": float(sf.tarmac_mu),
    }


class Map:
    """Draws the track at one scale with its top-left corner at (left, top) px."""

    def __init__(self, track, scale: float, left: float, top: float, box, hw: float) -> None:
        self.track, self.scale, self.left, self.top = track, scale, left, top
        self.hw = hw  # half the drawn road width, m
        self.x_min, self.x_max, self.y_min, self.y_max = box
        self.w = (self.x_max - self.x_min) * scale
        self.h = (self.y_max - self.y_min) * scale

    def px(self, x: float, y: float) -> tuple[float, float]:
        """World metres (x right, y up) to SVG px (y down)."""
        return self.left + (x - self.x_min) * self.scale, self.top + (self.y_max - y) * self.scale

    def at(self, s: float, d: float) -> tuple[float, float]:
        """Point at arc length s and sideways offset d (d > 0 is left of the car = inside the loop)."""
        x, y = self.track.to_cartesian(s % self.track.total_length, d)[:2]
        return self.px(x, y)

    def line(self, s0: float, s1: float, d: float, step: float = 1.0) -> list[tuple[float, float]]:
        n = max(2, int(abs(s1 - s0) / step))
        return [self.at(s0 + (s1 - s0) * i / n, d) for i in range(n + 1)]

    @staticmethod
    def poly(pts, close: bool = False) -> str:
        d = "M" + " L".join(f"{f(a)} {f(b)}" for a, b in pts)
        return d + (" Z" if close else "")

    def road(self) -> str:
        """Both road edges as closed loops (fill with evenodd to get the road)."""
        total, hw = self.track.total_length, self.hw
        n = 720
        left = [self.at(total * i / n, +hw) for i in range(n)]
        right = [self.at(total * i / n, -hw) for i in range(n)]
        return self.poly(left, True) + " " + self.poly(right, True)

    def band(self, s0: float, s1: float) -> str:
        """The full road width between arc lengths s0 and s1."""
        hw = self.hw
        return self.poly(self.line(s0, s1, +hw, 0.5) + self.line(s1, s0, -hw, 0.5), True)


def main() -> None:
    env = RacecarGymEnv(sensors=False)
    track = env.track
    total = track.total_length
    hw = track.half_width  # 4.0 m: the road is 8 m wide

    laps = [lap_world(env, s) for s in SEEDS]
    for lap, (p0, p1) in zip(laps, (PARTS["hairpin"], PARTS["chicane"], PARTS["sweep"])):
        n = len(lap["cones"])
        w0, w1 = lap["wet"]
        # Every lap must sit inside the limits printed in the note.
        assert 9 <= n <= 13, n
        assert 40.0 <= w1 - w0 <= 70.0 and 80.0 <= w0 <= 700.0, lap["wet"]
        assert 0.22 <= lap["wet_grip"] <= 0.35 and 0.90 <= lap["dry_grip"] <= 1.05, lap
        # "Wet patch on X": the patch must sit on that part (within 4 m of its ends).
        assert p0 - 4.0 <= w0 and w1 <= p1 + 4.0, (lap["wet"], p0, p1)
    assert [len(l["cones"]) for l in laps] == [13, 9, 11]
    # The note says the wet patch is "placed at random along most of the lap": it starts at
    # 80-700 m and is 40-70 m long (game/env/surface.py:61-63), so it lies within 80-770 m.
    assert 700.0 + 70.0 < total - 40.0, "the end clip would matter; recheck the note's wording"
    # The note says the wet patch has "less than half the grip": 0.22-0.35 wet vs 0.90-1.05 dry,
    # so wet / dry is 0.21-0.39 on every lap (surface.py:60,65).
    assert 0.35 / 0.90 < 0.5

    # Bounding box of the road in world metres.
    pts = [track.to_cartesian(total * i / 720, d)[:2] for i in range(720) for d in (-SMALL_HW, SMALL_HW)]
    box = (
        min(p[0] for p in pts), max(p[0] for p in pts),
        min(p[1] for p in pts), max(p[1] for p in pts),
    )

    out: list[str] = []

    def text(x, y, s, size=14, weight=400, fill=TEXT, anchor="start") -> None:
        a = "" if anchor == "start" else f' text-anchor="{anchor}"'
        w = "" if weight == 400 else f' font-weight="{weight}"'
        out.append(f'<text x="{f(x)}" y="{f(y)}" font-size="{size}"{w} fill="{fill}"{a}>{s}</text>')

    # ================= Part 1: the road, with its parts named =================
    big = Map(track, BIG_SCALE, BIG_LEFT, BIG_TOP, box, hw)
    out.append('<g id="road-map">')
    text(0, 17, "The road: the same on every lap", size=16, weight=700)
    out.append(f'<path d="{big.road()}" fill="{ROAD}" fill-rule="evenodd" stroke="{ROAD_EDGE}" '
               f'stroke-width="1" stroke-linejoin="round"/>')

    def bracket(s0: float, s1: float, side: int) -> None:
        """Dark line beside the road from s0 to s1; side -1 = outside (right of the car), +1 = inside."""
        d = side * (hw + BRACKET_GAP)
        tip = side * (hw + BRACKET_GAP - TICK)
        body = big.line(s0, s1, d)
        path = [big.at(s0, tip)] + body + [big.at(s1, tip)]
        out.append(f'<path d="{Map.poly(path)}" fill="none" stroke="{BRACKET}" stroke-width="1.6" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')

    def name(x, y, title, gloss, anchor="start") -> None:
        text(x, y, title, size=15, weight=700, anchor=anchor)
        text(x, y + 17, gloss, size=13, fill=MUTED, anchor=anchor)

    # Main straight: bracket under the road; name under the bracket's middle.
    bracket(*PARTS["main"], side=-1)
    x, y = big.at(sum(PARTS["main"]) / 2, -(hw + BRACKET_GAP))
    name(x, y + 20, "Main straight", "long and fast", anchor="middle")

    # Hairpin: a U-shaped bracket round its outside; name to the right of its far end.
    bracket(*PARTS["hairpin"], side=-1)
    x, y = big.at(203.5, -(hw + BRACKET_GAP))  # s 203.5 is the hairpin's far point (193, 18)
    name(x + 9, y - 2, "Hairpin", "tight U-turn")

    # Chicane: bracket above the S-bend; name above the bracket's middle.
    bracket(*PARTS["chicane"], side=-1)
    top_y = min(p[1] for p in big.line(*PARTS["chicane"], -(hw + BRACKET_GAP)))
    x, _ = big.at(sum(PARTS["chicane"]) / 2, 0.0)
    name(x, top_y - 26, "Chicane", "quick S-bend", anchor="middle")

    # Sweeping curve: bracket round the outside of the big loop; name to the left of its far end.
    bracket(*PARTS["sweep"], side=-1)
    left_x = min(p[0] for p in big.line(*PARTS["sweep"], -(hw + BRACKET_GAP)))
    _, y = big.at(623.5, 0.0)  # s 623.5 is the loop's far-left point (-150, 5)
    name(left_x - 9, y - 2, "Sweeping curve", "big, gentle bend", anchor="end")

    # Start/finish line across the road at s = 0, named, with an arrow for the way the cars go.
    a, b = big.at(0.0, +hw + 2.0), big.at(0.0, -hw - 2.0)
    out.append(f'<line x1="{f(a[0])}" y1="{f(a[1])}" x2="{f(b[0])}" y2="{f(b[1])}" '
               f'stroke="{TEXT}" stroke-width="3"/>')
    sx, sy = big.at(0.0, hw + 8.0)
    text(sx + 4, sy + 4, "Start / finish", size=13, fill=TEXT, anchor="middle")
    t0, t1 = (sx + 52, sy), (sx + 92, sy)  # arrow after the words: "Start / finish ->"
    out.append(f'<path d="M{f(t0[0])} {f(t0[1])} L{f(t1[0] - 6)} {f(t1[1])}" stroke="{TEXT}" '
               f'stroke-width="1.6" fill="none"/>')
    out.append(f'<path d="M{f(t1[0])} {f(t1[1])} L{f(t1[0] - 8)} {f(t1[1] - 4.5)} '
               f'L{f(t1[0] - 8)} {f(t1[1] + 4.5)} Z" fill="{TEXT}"/>')
    out.append("</g>")

    # ================= Part 2: three laps =================
    part2_top = BIG_TOP + big.h + 42
    out.append('<g id="three-laps">')
    out.append(
        f'<text x="0" y="{f(part2_top)}" font-size="16" font-weight="700" fill="{TEXT}">'
        f'What changes on every lap: the <tspan fill="{CONE}">cones</tspan>, the '
        f'<tspan fill="{WET_TEXT}">wet patch</tspan> and the grip</text>'
    )
    small_w = (WIDTH - 2 * SMALL_GAP) / 3
    small_scale = small_w / (box[1] - box[0])
    maps_top = part2_top + 18
    # The road is the same on every lap: define it once (both edge loops) and reuse it.
    m = Map(track, small_scale, 0.0, 0.0, box, SMALL_HW)  # local coordinates; each lap is shifted
    small_h = m.h
    out.append(f'<defs><path id="small-road" d="{m.road()}"/></defs>')
    for i, lap in enumerate(laps):
        left = i * (small_w + SMALL_GAP)
        out.append(f'<g id="lap-{i + 1}" transform="translate({f(left)} {f(maps_top)})">')
        out.append(f'<use href="#small-road" fill="{ROAD}" fill-rule="evenodd"/>')
        out.append(f'<path d="{m.band(*lap["wet"])}" fill="{WET_FILL}"/>')
        out.append(f'<use href="#small-road" fill="none" stroke="{ROAD_EDGE}" stroke-width="0.8" '
                   f'stroke-linejoin="round"/>')
        a, b = m.at(0.0, +SMALL_HW + 1.5), m.at(0.0, -SMALL_HW - 1.5)
        out.append(f'<line x1="{f(a[0])}" y1="{f(a[1])}" x2="{f(b[0])}" y2="{f(b[1])}" '
                   f'stroke="{TEXT}" stroke-width="2"/>')
        for x, y in lap["cones"]:
            cx, cy = m.px(x, y)
            out.append(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{CONE_R}" fill="{CONE}"/>')
        out.append("</g>")
        tx = left
        ty = maps_top + m.h + 24
        text(tx, ty, f"Lap {i + 1}", size=15, weight=700)
        text(tx, ty + 21, f"{len(lap['cones'])} cones", size=14, fill=CONE)
        text(tx, ty + 41, f"Wet patch on {WET_ON[i]}", size=14, fill=WET_TEXT)
        text(tx, ty + 61, f"Grip {lap['dry_grip']:.2f} dry, {lap['wet_grip']:.2f} wet", size=14,
             fill=GREY_DARK)
    out.append("</g>")

    # The limits, once, small and muted.
    note_top = maps_top + small_h + 24 + 61 + 34
    note = [
        "Every lap: 9–13 cones, and a wet patch 40–70 m long, placed at random along most of the lap.",
        "Grip 0.90–1.05 dry and 0.22–0.35 wet: the wet patch has less than half the grip.",
    ]
    for k, s in enumerate(note):
        text(0, note_top + k * 19, s, size=13, fill=MUTED)
    height = math.ceil(note_top + 19 + 8)

    desc = (
        "Top: a map of the road, the same on every lap. Cars start on the main straight (long and fast) "
        "and go anticlockwise: the hairpin (a tight U-turn) at the far right, back along the top through "
        "the chicane (a quick S-bend), round the sweeping curve (a big, gentle bend) on the left, and "
        "back to the start. Below: three laps of the same road. "
        + " ".join(
            f"Lap {i + 1}: {len(l['cones'])} cones, wet patch on {WET_ON[i]}, "
            f"grip {l['dry_grip']:.2f} dry and {l['wet_grip']:.2f} wet."
            for i, l in enumerate(laps)
        )
        + " Every lap has 9 to 13 cones and a wet patch 40 to 70 m long."
    )
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" font-family="{FONT}" role="img" '
        f'aria-labelledby="every-lap-title every-lap-desc">',
        '<title id="every-lap-title">Every lap is new: same road, new cones, wet patch and grip</title>',
        f'<desc id="every-lap-desc">{desc}</desc>',
        f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(head + out + ["</svg>"]) + "\n", encoding="utf-8")
    for lap, where in zip(laps, WET_ON):
        print(
            f"seed {lap['seed']}: {len(lap['cones'])} cones, wet {lap['wet'][0]:.1f}-{lap['wet'][1]:.1f} m "
            f"on {where}, wet grip {lap['wet_grip']:.3f}, dry grip {lap['dry_grip']:.3f}"
        )
    print(f"big map {big.w:.0f} x {big.h:.0f} px, small {small_w:.0f} x {small_h:.0f} px, "
          f"figure {WIDTH} x {height} px -> {OUT}")


if __name__ == "__main__":
    main()
