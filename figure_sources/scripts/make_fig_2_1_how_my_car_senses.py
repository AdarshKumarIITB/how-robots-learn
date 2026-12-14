"""Figure 2.1: how my car senses the road, at one real game moment.

Runs the real game headless, drives the car for one second on a fresh random lap, then draws
one SVG from that one moment, as three views of the same patch of road (car pointing up):
  What I see         the game's own picture (game/ui/renderer.py), without its on-screen panels
  What my car gets   lidar: the 128 beams of that moment (env._latest_lidar), beams and hits only
                     or a bird's-eye picture: the bird's-eye grid of that moment (env._latest_bev)
  What we both get   telemetry, shown once under all three: speed and steering. Both are on my screen
                     (renderer.py _draw_hud: speed, "Steer") and in my car's input (RL-Agent-V1/src/obs_valid.py car block).

Text is SVG <text> in the page's font stack. The game picture is embedded as a 2x PNG; beams, the car
and the bird's-eye grid are vector.

Run from anywhere:
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_2_1_how_my_car_senses.py
Writes whitepaper/graphics/fig-2-1-how-my-car-senses.svg (viewBox 760 wide).
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys
from pathlib import Path
import make_fig_3_rl_style as st
from xml.sax.saxutils import escape

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless pygame
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from game.env.racecar_env import RacecarGymEnv  # noqa: E402
from game.ui.renderer import RacecarRenderer  # noqa: E402

OUT = st.output_dir() / "fig-2-1-how-my-car-senses.svg"

# ---------------------------------------------------------------------------
# The moment (found by a search over seeds)
# ---------------------------------------------------------------------------
SEED = 312            # env.reset(seed=SEED): a fresh random lap (cones, wet patch, grip)
S_TARGET_M = 287.0    # where along the lap the car should be after the drive (m)
SPEED_KMH = 60.0      # starting and held speed
DRIVE_S = 1.0         # gentle driving before the snapshot (50 steps of 0.02 s)

# ---------------------------------------------------------------------------
# View: the same area for all three panels, in the car's frame (car points up).
# Edges sit on bird's-eye cell edges (1 m cells, car cell centre = row 80, col 48).
# ---------------------------------------------------------------------------
PPM = 14              # raster pixels per metre (2x)
U = PPM / 2           # SVG units per metre (1x)
LAT_M = 15.5          # metres each side of the car
AHEAD_M = 42.5        # metres ahead of the car
BEHIND_M = 7.5        # metres behind the car
RENDER_PPM = 24.0     # game renderer zoom before scaling down (game default is 12)

# ---------------------------------------------------------------------------
# Page style (whitepaper.html CSS)
# ---------------------------------------------------------------------------
FONT_STACK = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
TEXT = "#1f2937"
ACCENT = "#1d4ed8"
HIGHLIGHT = "#c2410c"
MUTED = "#6b7280"
RULE = "#e5e7eb"
LIGHT = "#f3f4f6"
FRAME = "#d1d5db"
G600 = "#4b5563"
WET = "#93c5fd"

# Bird's-eye colours, by grid channel (game/sensors/bev.py header)
BEV_COLOURS = {"road": RULE, "wet": WET, "edge": G600, "cone": HIGHLIGHT, "off": "#ffffff", "outside": "#f9fafb"}

# ---------------------------------------------------------------------------
# Layout (SVG units = css px at 760 wide)
# ---------------------------------------------------------------------------
FIG_W = 760
PW = int(round(2 * LAT_M * U))             # panel width: 217
PH = int(round((AHEAD_M + BEHIND_M) * U))  # panel height: 350
X_A, X_B, X_C = 1, 275, 542                # game | lidar | bird's-eye  (X_C + PW = 759)
Y_GROUP, Y_TITLE, Y_TAG, Y_PANEL = 24, 58, 81, 94
BOTH_GAP, STRIP_GAP, STRIP_H = 52, 14, 92  # "What we both get": header below the panels, then the strip

LABELS = {
    "group_a": "What I see",
    "group_b": "What my car gets",
    "group_t": "What we both get",
    "title_a": "Game picture",
    "tag_a": "My car never sees this",
    "title_b": "Lidar",
    "tag_b": "Like Waymo's laser scanner",
    "title_c": "Bird's-eye picture",
    "tag_c": "Like Tesla's camera view",
    "or": "or",
    "title_t": "Telemetry",
    "tag_t": "The car's own speed, steering and pedals",
}


# ---------------------------------------------------------------------------
# 1. Run the game to the moment
# ---------------------------------------------------------------------------
def drive_to_moment() -> tuple[RacecarGymEnv, dict]:
    """Fresh lap, place the car, drive gently for DRIVE_S seconds so every sensor is current."""
    env = RacecarGymEnv(sensors=True)
    env.reset(seed=SEED)
    p = env.params
    v = SPEED_KMH / 3.6
    obs, _ = env.place(S_TARGET_M - v * DRIVE_S, 0.0, 0.0, v)
    for _ in range(int(round(DRIVE_S / env.dt))):
        t = obs["telemetry"]
        e_y, sin_epsi, k5, k15 = float(t[9]), float(t[10]), float(t[12]), float(t[13])
        # Follow the road: steer for the bend ahead, plus small corrections back to the middle.
        delta = math.atan(p.wheelbase * 0.5 * (k5 + k15)) - 0.08 * e_y - 0.9 * math.asin(sin_epsi)
        steer = float(np.clip(delta / p.max_steer, -1.0, 1.0))
        u_long = float(np.clip(0.5 * (v - float(t[0])), -1.0, 1.0))  # hold the speed
        obs, terminated, truncated, info = env.step([steer, u_long])
        if terminated or truncated or info["off_track"]:
            raise RuntimeError("the drive left the road; the moment is not valid")
    return env, obs


def car_frame(env: RacecarGymEnv):
    """World (x, y) -> (metres ahead, metres to the right) of the car's centre of gravity."""
    st = env.model.state
    c, s = math.cos(st.psi), math.sin(st.psi)

    def f(x, y):
        dx, dy = np.asarray(x, dtype=float) - st.x, np.asarray(y, dtype=float) - st.y
        return dx * c + dy * s, dx * s - dy * c

    return f


# ---------------------------------------------------------------------------
# 2. The game's own picture, turned so the car points up (raster, 2x)
# ---------------------------------------------------------------------------
def game_render(env: RacecarGymEnv) -> Image.Image:
    """The game's picture of the panel area at PPM, car pointing up: road, kerbs, wet patch, cones and the car."""
    reach = math.hypot(LAT_M, max(AHEAD_M, BEHIND_M)) + 2.0
    size = 2 * int(math.ceil(reach * RENDER_PPM))

    r = RacecarRenderer(env.track)          # the game's renderer (dummy display)
    r.scale_follow = RENDER_PPM
    r.screen_width = r.screen_height = size  # draw onto a large square off-screen surface
    r.surface = pygame.Surface((size, size)).convert(pygame.display.get_surface())
    r._recompute_wet_polygon(env.surface_field.wet_s_range)
    r._build_world_surface()
    st = env.model.state
    r.cam_x, r.cam_y = st.x, st.y            # camera on the car: car at the surface centre
    r._blit_world()                          # road, kerbs, wet patch, sand, barriers
    r._draw_obstacles(env.obstacle_manager)  # cones
    # Leave out the car's faint headlight glow (its only see-through shape), so it is not read as a sensor.
    r._blit_alpha_polygon = lambda color, pts: None
    r._draw_vehicle(st, env.params)          # car
    img = Image.frombytes("RGB", (size, size), pygame.image.tobytes(r.surface, "RGB"))
    r.close()

    c, k = size / 2.0, RENDER_PPM
    box = tuple(int(round(b)) for b in (c - LAT_M * k, c - AHEAD_M * k, c + LAT_M * k, c + BEHIND_M * k))
    rot = img.rotate(90.0 - math.degrees(st.psi), resample=Image.BICUBIC, center=(c, c))
    return rot.crop(box).resize((int(round(2 * LAT_M * PPM)), int(round((AHEAD_M + BEHIND_M) * PPM))), Image.LANCZOS)


def png_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# 3. SVG helpers
# ---------------------------------------------------------------------------
def f2(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def to_u(x0: float, ahead_m, right_m):
    """Car frame (metres ahead, metres right) -> SVG units inside a panel whose left edge is x0."""
    return x0 + (LAT_M + right_m) * U, Y_PANEL + (AHEAD_M - ahead_m) * U


def car_svg(x0: float) -> str:
    """Plain top view of our car (4.2 m x 1.85 m), pointing up, at the CG."""
    hl, hw = 2.1, 0.925
    pts = [(hl, 0.0), (hl - 0.9, hw), (-hl, hw), (-hl, -hw), (hl - 0.9, -hw)]
    xy = " ".join(f"{f2(x)},{f2(y)}" for x, y in (to_u(x0, a, r) for a, r in pts))
    return f'<polygon points="{xy}" fill="{TEXT}"/>'


def text(x, y, s, size, fill=TEXT, weight=None, anchor=None) -> str:
    extra = (f' font-weight="{weight}"' if weight else "") + (f' text-anchor="{anchor}"' if anchor else "")
    return f'<text x="{f2(x)}" y="{f2(y)}" font-size="{size}" fill="{fill}"{extra}>{escape(s)}</text>'


# ---------------------------------------------------------------------------
# 4. Panels
# ---------------------------------------------------------------------------
def lidar_panel(env: RacecarGymEnv) -> list[str]:
    """Only what the lidar gives: a distance along each beam. No road, no cone markers."""
    tocar = car_frame(env)
    scan = env._latest_lidar
    a, rr = tocar(scan.hit_points[:, 0], scan.hit_points[:, 1])
    ox, oy = to_u(X_B, 0.0, 0.0)
    path = " ".join(f"M{f2(ox)} {f2(oy)}L{f2(x)} {f2(y)}" for x, y in (to_u(X_B, a[i], rr[i]) for i in range(len(a))))
    dots = [to_u(X_B, a[i], rr[i]) for i in np.flatnonzero(scan.valid_hits)]   # every hit drawn the same way
    return [
        '<clipPath id="clip-lidar">'
        f'<rect x="{X_B}" y="{Y_PANEL}" width="{PW}" height="{PH}"/></clipPath>',
        f'<rect x="{X_B}" y="{Y_PANEL}" width="{PW}" height="{PH}" fill="#ffffff"/>',
        '<g clip-path="url(#clip-lidar)">',
        f'<path d="{path}" stroke="{ACCENT}" stroke-opacity="0.35" stroke-width="1" fill="none"/>',
        f'<g fill="{ACCENT}">' + "".join(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="2.1"/>' for x, y in dots) + "</g>",
        car_svg(X_B),
        "</g>",
    ]


def bev_panel(env: RacecarGymEnv) -> tuple[list[str], tuple[int, int, int, int]]:
    bev = env._latest_bev                              # (8, 96, 96), car at row 80, col 48
    r0, r1 = int(round(80 - AHEAD_M + 0.5)), int(round(80 + BEHIND_M - 0.5))
    c0, c1 = int(round(48 - LAT_M + 0.5)), int(round(48 + LAT_M - 0.5))
    sub = bev[:, r0:r1 + 1, c0:c1 + 1]
    cls = np.full(sub.shape[1:], "off", dtype=object)  # off the road
    cls[sub[0] > 0.5] = "road"                         # ch 0: road (tarmac and kerbs)
    cls[sub[6] > 0.5] = "wet"                          # ch 6: wet patch
    cls[sub[1] > 0.5] = "edge"                         # ch 1: road edges and barriers
    cls[sub[3] > 0.5] = "cone"                         # ch 3: cones
    cls[sub[7] < 0.5] = "outside"                      # ch 7: outside the map
    rects = []
    for i in range(cls.shape[0]):                      # one rect per run of equal cells in a row
        j = 0
        while j < cls.shape[1]:
            k = j
            while k + 1 < cls.shape[1] and cls[i, k + 1] == cls[i, j]:
                k += 1
            if cls[i, j] != "off":
                rects.append(f'<rect x="{f2(X_C + j * U)}" y="{f2(Y_PANEL + i * U)}" width="{f2((k - j + 1) * U)}" '
                             f'height="{f2(U)}" fill="{BEV_COLOURS[cls[i, j]]}"/>')
            j = k + 1
    out = [f'<rect x="{X_C}" y="{Y_PANEL}" width="{PW}" height="{PH}" fill="#ffffff"/>',
           '<g shape-rendering="crispEdges">', *rects, "</g>", car_svg(X_C)]   # car at row 80, col 48
    return out, (r0, r1, c0, c1)


# ---------------------------------------------------------------------------
# 5. Layout
# ---------------------------------------------------------------------------
def main() -> None:
    pygame.init()
    env, obs = drive_to_moment()
    t = obs["telemetry"]                               # FEATURE_NAMES order (game/sensors/telemetry.py)
    speed_kmh = float(t[0]) * 3.6                      # v_x, forward speed
    steer_deg = math.degrees(float(t[5]))              # delta, front wheel angle, + = left

    y_both = Y_PANEL + PH + BOTH_GAP                   # "What we both get" baseline
    y_strip = y_both + STRIP_GAP
    fig_h = y_strip + STRIP_H + 1

    game_uri = png_data_uri(game_render(env))
    lidar_svg = lidar_panel(env)
    bev_svg, bev_rows_cols = bev_panel(env)

    L = LABELS
    x_div = (X_A + PW + X_B) / 2
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {FIG_W} {fig_h}" width="{FIG_W}" height="{fig_h}" '
        f'font-family="{FONT_STACK}">',
        "<desc>One real moment in my game, shown three ways. What I see: the game picture, which my car never sees. "
        "What my car gets: lidar, like Waymo's laser scanner, or a bird's-eye picture, like the one Tesla makes from "
        "its cameras. What we both get: telemetry, the car's own speed, steering and pedals.</desc>",
        f'<rect width="{FIG_W}" height="{fig_h}" fill="#ffffff"/>',
        # Divider between what I see and what my car gets; it stops above the shared telemetry.
        f'<line x1="{f2(x_div)}" y1="6" x2="{f2(x_div)}" y2="{Y_PANEL + PH}" stroke="{RULE}" stroke-width="1"/>',
        # Labels.
        text(X_A, Y_GROUP, L["group_a"], 24, weight=700),
        text(X_B, Y_GROUP, L["group_b"], 24, weight=700),
        text(X_A, Y_TITLE, L["title_a"], 19, weight=600),
        text(X_A, Y_TAG, L["tag_a"], 16, fill=HIGHLIGHT, weight=600),
        text(X_B, Y_TITLE, L["title_b"], 19, weight=600),
        text(X_B, Y_TAG, L["tag_b"], 16, fill=MUTED),
        text(X_C, Y_TITLE, L["title_c"], 19, weight=600),
        text(X_C, Y_TAG, L["tag_c"], 16, fill=MUTED),
        # "or" between the car's two kinds of input.
        text((X_B + PW + X_C) / 2, Y_PANEL + PH / 2 + 7, L["or"], 20, fill=MUTED, weight=600, anchor="middle"),
        # Panels.
        f'<image x="{X_A}" y="{Y_PANEL}" width="{PW}" height="{PH}" preserveAspectRatio="none" href="{game_uri}"/>',
        *lidar_svg,
        *bev_svg,
    ]
    for x in (X_A, X_B, X_C):
        s.append(f'<rect x="{x - 0.5}" y="{Y_PANEL - 0.5}" width="{PW + 1}" height="{PH + 1}" fill="none" '
                 f'stroke="{FRAME}" stroke-width="1"/>')

    # What we both get: telemetry, shown once under all three panels.
    sx, sw = X_A, X_C + PW - X_A
    s.append(text(X_A, y_both, L["group_t"], 24, weight=700))
    s.append(f'<rect x="{sx}" y="{y_strip}" width="{sw}" height="{STRIP_H}" rx="10" fill="{LIGHT}"/>')
    s.append(text(sx + 18, y_strip + 38, L["title_t"], 19, weight=600))
    s.append(text(sx + 18, y_strip + 64, L["tag_t"], 16, fill=MUTED))
    side = "right" if steer_deg < 0 else "left"
    tiles = [
        (420, f"{speed_kmh:.0f}", " km/h", "Speed"),
        (600, f"{abs(steer_deg):.1f}", "°", f"Steering {side}"),
    ]
    base_y = y_strip + 50
    for tx, num, unit, lab in tiles:
        unit_style = f'font-size="32" fill="{TEXT}"' if unit == "°" else f'font-size="17" font-weight="400" fill="{MUTED}"'
        s.append(f'<text x="{f2(tx)}" y="{f2(base_y)}" font-size="32" font-weight="700" fill="{TEXT}">{escape(num)}'
                 f'<tspan {unit_style}>{escape(unit)}</tspan></text>')
        s.append(text(tx, base_y + 24, lab, 16, fill=G600))
    s.append("</svg>")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(s) + "\n", encoding="utf-8")

    # Facts of the moment, for the report.
    st = env.model.state
    fr = env._latest_frenet
    print(f"seed={SEED} s={fr.s:.2f} m e_y={fr.e_y:+.2f} m psi={math.degrees(st.psi):.1f} deg step={env.step_count}")
    print(f"forward speed {speed_kmh:.2f} km/h, steering {steer_deg:+.2f} deg")
    scan = env._latest_lidar
    print(f"lidar beams {len(scan.ranges)}, valid hits {int(scan.valid_hits.sum())}, bev rows/cols {bev_rows_cols}")
    print(f"game png {len(game_uri) / 1e3:.0f} kB b64")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB, viewBox {FIG_W}x{fig_h})")
    env.close()


if __name__ == "__main__":
    main()
