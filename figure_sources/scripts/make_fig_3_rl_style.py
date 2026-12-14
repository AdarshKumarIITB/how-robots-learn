"""Shared look for the section 3 reinforcement-learning figures (the mouse, the cheese, the cliff).

Every RL figure script in this folder imports this module, so all of them share one grid,
one set of icons, one arrow rule, and one heat scale. Standard library only.
Every drawing helper returns SVG markup as a string; collect the strings in a list and pass
the list to document().

The reference sheet generator writes style-sheet.svg to the figure output directory.

Use the helper in a figure script as follows. NAME is the SVG filename.
  from pathlib import Path
  import make_fig_3_rl_style as st          # same folder: Python finds it when you run the script
  g = st.Grid(24, 40); cx, cy = g.centre((1, 1))   # grid's top-left corner in px; a cell centre
  body = [st.text(24, 26, "Early", st.SIZE_PANEL, weight=600), g.draw()]
  body.append(g.arrows((1, 1), {"up": 0.09, "right": 0.74, "down": 0.08, "left": 0.09}))
  body.append(g.path([(3, 0), (2, 0), (2, 1), (2, 2), (3, 2)], end="fall"))
  body += [g.mouse(st.START), st.label(360, cy + 5, "most likely move", to=(cx + 26, cy))]
  out = st.output_dir() / NAME
  out.write_text(st.document(st.WIDTH, 260, "Short title", "What the figure shows.", body))

Constants
  WIDTH 760 (viewBox width of every figure). FONT: the page font stack.
  Colours: TEXT #1f2937, ACCENT #1d4ed8, HIGHLIGHT #c2410c, MUTED #6b7280,
    GRID_LINE #d1d5db (cell lines), EDGE #9ca3af (grid border, neutral outlines),
    DIVIDER #e5e7eb, ACCENT_TINT #dbeafe, ACCENT_PALE #eff6ff, HIGHLIGHT_TINT #ffedd5,
    NEUTRAL_TINT #f3f4f6, CHEESE_YELLOW #fcd34d, CHEESE_EDGE #a16207.
  Type sizes: SIZE_KEY 15 (key labels), SIZE_SMALL 13 (smallest allowed), SIZE_PANEL 16
    (panel labels, use weight 600), SIZE_BIG 24 (big numbers, use weight 700).
  Grid: ROWS 4, COLS 6, CELL 52 px, GRID_W 312, GRID_H 208. Cells are (row, col), row 0 at
    the top. START (3, 0), CHEESE_AT (3, 5), CLIFF = (3, 1) to (3, 4). Two grids side by side
    fit in 760 px (624 px plus gaps). Every figure uses this cell size.
  Icon sizes that fit one cell: MOUSE_SIZE 46, CHEESE_SIZE 38.
  ALT_ROUTE: keyword preset for a second, contrasting route: g.path(cells, **st.ALT_ROUTE).

The grid: Grid(x, y), with (x, y) the grid's top-left corner in px
  g.rect(cell) -> (x, y, w, h)         the cell's square.
  g.centre(cell) -> (cx, cy)           the cell's centre.
  g.draw(mouse=None, facing="right", values=None, vmin=None, vmax=None, digits=0,
         fills=None, cliff_label="cliff", start_label=False) -> str
      Cells, cliff, cheese and (if mouse is a cell) the mouse. values={cell: number} turns it
      into a heat map: each cell is filled with value_fill() and gets its number in
      value_ink(); vmin/vmax default to the values' own range; the cliff and the cheese
      cells keep their icons. fills={cell: colour} paints any other cells first.
      cliff_label=None hides the word. start_label=True writes "start" in the start cell.
      Layers: anything you append later sits on top. To keep a run's start dot from
      covering the mouse, call g.draw() without the mouse, add runs, then g.mouse(START).
  g.mouse(cell, facing="right", size=MOUSE_SIZE) -> str   mouse on top of what came before.
  g.arrows(cell, probs) -> str
      Policy arrows from the cell centre. probs = {"up": p, "down": p, "left": p, "right": p}
      (missing keys count as 0). Shaft width = 1 + 9 * p px; the head grows with it; every
      arrow has the same length (tip 4 px inside the cell edge). p below ARROW_MIN_P (0.01) is
      left out; p near 0.03 is a hairline. Thin arrows are drawn first, the thickest on top.
  g.path(cells, colour=ACCENT, width=3, dash=None, offset=(0, 0), start_dot=True, end=None)
      A run through cell centres, with round joins and a white halo so runs stay apart.
      offset=(dx, dy) in px shifts the whole run (use about 4 px) so several runs can overlap.
      end: None, "arrow", "cheese" (stops at the cheese with an arrowhead), "fall" (X 14 px
      inside the last cell, just past the edge it crossed, so it stays clear of the word
      "cliff") or "timeout" (clock on the last cell centre). Repeated cells are skipped.
  g.number(cell, s, colour=TEXT, size=SIZE_KEY, weight=600, dy=0) -> str  text in a cell.
  grid(x, y, **kw) is a shortcut for Grid(x, y).draw(**kw).

Icons (each takes its centre in px)
  mouse(cx, cy, size=MOUSE_SIZE, facing="right"|"left"|"up"|"down") grey mouse, pink ear,
      dark eye, curved tail. size is its width, nose to tail tip.
  cheese(cx, cy, size=CHEESE_SIZE)  yellow wedge with holes. size is its width.
  cliff(x, y, w, h, label="cliff")  danger band: highlight tint, hatching, a solid top edge
      (the drop) and the word at its foot. Takes the band's top-left corner and size.
  fall_marker(cx, cy, size=16)      X in highlight with a white halo: where a run falls.
  timeout_marker(cx, cy, size=16)   muted clock: where a run ran out of steps.
  policy_arrows(cx, cy, probs, reach=22)  the same arrows as g.arrows, anywhere (legends).
  run_path(points, colour=ACCENT, width=3, dash=None, start_dot=True, end=None, trim=0)
      the same line as g.path, through px points; trim shortens the last segment.

Heat colours
  value_fill(v, vmin, vmax) -> hex   one blue hue, ACCENT_PALE at vmin to ACCENT at vmax.
  value_ink(v, vmin, vmax) -> hex    TEXT or white, whichever contrasts more with the fill.

Small helpers
  num(v, digits=0, plus=False) -> str   number with the true minus sign (U+2212); plus=True
      gives "+19". Use it for every number shown.
  text(x, y, s, size=SIZE_KEY, colour=TEXT, weight=400, anchor="start", escape=True)
      escape=False lets s carry <tspan> markup.
  label(x, y, s, to, size=SIZE_SMALL, colour=TEXT, weight=400, anchor="start")
      text plus a thin muted leader line from the text to the point to=(x, y), with a dot.
      The text width is estimated, so check the render.
  text_width(s, size=SIZE_KEY, weight=400) -> float  rough width in px, for placing labels.
  box(x, y, w, h, tone="accent"|"highlight"|"neutral"|"plain", rx=10)  rounded box in the
      page style (highlight = #ffedd5 fill, #c2410c stroke: penalties).
  pill(x, y, s, colour=MUTED)  small outlined tag such as "sample values"; (x, y) = left
      end of the text baseline.
  document(width, height, title, desc, body) -> str  the full <svg>: viewBox, page font,
      <title>, <desc>, white background, then body (a list of strings or one string).

"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

# --------------------------------------------------------------------------- constants

WIDTH = 760
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

TEXT, ACCENT, HIGHLIGHT, MUTED = "#1f2937", "#1d4ed8", "#c2410c", "#6b7280"
GRID_LINE, EDGE, DIVIDER = "#d1d5db", "#9ca3af", "#e5e7eb"
ACCENT_TINT, ACCENT_PALE = "#dbeafe", "#eff6ff"
HIGHLIGHT_TINT, NEUTRAL_TINT = "#ffedd5", "#f3f4f6"
CHEESE_YELLOW, CHEESE_EDGE = "#fcd34d", "#a16207"
WHITE = "#ffffff"

SIZE_KEY, SIZE_SMALL, SIZE_PANEL, SIZE_BIG = 15, 13, 16, 24

ROWS, COLS, CELL = 4, 6, 52
GRID_W, GRID_H = COLS * CELL, ROWS * CELL
START, CHEESE_AT = (3, 0), (3, 5)
CLIFF = ((3, 1), (3, 2), (3, 3), (3, 4))
MOUSE_SIZE, CHEESE_SIZE = 46, 38

ARROW_MIN_P = 0.01
ALT_ROUTE = {"colour": MUTED, "dash": "7 6"}



def output_dir() -> Path:
    """Directory for generated figures."""
    import os

    output = Path(os.environ.get("APEX_FIGURE_OUTPUT", Path(__file__).resolve().parents[1] / "output"))
    output.mkdir(parents=True, exist_ok=True)
    return output


_DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
_MOUSE_GREY, _MOUSE_LINE, _MOUSE_EAR, _MOUSE_EYE, _MOUSE_NOSE = "#a3a9b3", "#4b5563", "#f9a8d4", "#111827", "#ec4899"
_CHEESE_TOP, _CHEESE_HOLE = "#fde68a", "#f2b632"
_BLUES = ["#eff6ff", "#dbeafe", "#bfdbfe", "#93c5fd", "#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8"]


# --------------------------------------------------------------------------- small helpers

def fmt(v: float) -> str:
    """Compact coordinate: at most 2 decimals, no trailing zeros."""
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def num(v: float, digits: int = 0, plus: bool = False) -> str:
    """A number for display, with the true minus sign (U+2212)."""
    s = f"{abs(v):.{digits}f}"
    if float(s) == 0:
        return s
    return ("\u2212" if v < 0 else "+" if plus else "") + s


def text_width(s: str, size: float = SIZE_KEY, weight: int = 400) -> float:
    """Rough width in px of s in the page font (to place labels; check the render)."""
    w = 0.0
    for ch in s:
        if ch in "ijlftr.,:;'|!()[] ":
            w += 0.31
        elif ch in "mwMW%":
            w += 0.85
        elif ch.isupper() or ch.isdigit() or ch in "\u2212+=\u00d7":
            w += 0.6
        else:
            w += 0.53
    return w * size * (1.05 if weight >= 600 else 1.0)


def _attrs(**kw) -> str:
    out = []
    for k, v in kw.items():
        if v is None:
            continue
        out.append(f'{k.replace("_", "-")}="{fmt(v) if isinstance(v, (int, float)) else v}"')
    return " ".join(out)


def text(x: float, y: float, s: str, size: float = SIZE_KEY, colour: str = TEXT,
         weight: int = 400, anchor: str = "start", escape: bool = True) -> str:
    """One line of text with its baseline at y."""
    body = _xml_escape(s) if escape else s
    extra = ((f' font-weight="{weight}"' if weight != 400 else "")
             + (f' text-anchor="{anchor}"' if anchor != "start" else ""))
    return f'<text {_attrs(x=x, y=y, font_size=size, fill=colour)}{extra}>{body}</text>'


def label(x: float, y: float, s: str, to: tuple, size: float = SIZE_SMALL, colour: str = TEXT,
          weight: int = 400, anchor: str = "start") -> str:
    """Text plus a thin leader line from the text's nearest edge to the point `to`."""
    w = text_width(s, size, weight)
    left = {"start": x, "middle": x - w / 2, "end": x - w}[anchor]
    top, bottom = y - 0.78 * size, y + 0.22 * size
    tx, ty = to
    sx = min(max(tx, left - 3), left + w + 3)
    sy = min(max(ty, top - 3), bottom + 3)
    return (f'<g><line {_attrs(x1=sx, y1=sy, x2=tx, y2=ty, stroke=MUTED, stroke_width=1)}/>'
            f'<circle {_attrs(cx=tx, cy=ty, r=2, fill=MUTED)}/>'
            f'{text(x, y, s, size, colour, weight, anchor)}</g>')


_TONES = {"accent": (ACCENT_PALE, ACCENT), "highlight": (HIGHLIGHT_TINT, HIGHLIGHT),
          "neutral": (NEUTRAL_TINT, EDGE), "plain": (WHITE, GRID_LINE)}


def box(x: float, y: float, w: float, h: float, tone: str = "accent", rx: float = 10) -> str:
    """Rounded box in the page style."""
    fill, stroke = _TONES[tone]
    return f'<rect {_attrs(x=x, y=y, width=w, height=h, rx=rx, fill=fill, stroke=stroke, stroke_width=1.5)}/>'


def pill(x: float, y: float, s: str, colour: str = MUTED, size: float = SIZE_SMALL) -> str:
    """Small outlined tag (like "schematic" in figure 1.4). (x, y) = text start, baseline."""
    w = text_width(s, size) + 18
    return (f'<rect {_attrs(x=x - 9, y=y - size - 2, width=w, height=size + 9, rx=(size + 9) / 2, fill="none", stroke=EDGE, stroke_width=1.25)}/>'
            + text(x, y, s, size, colour))


def document(width: float, height: float, title: str, desc: str, body) -> str:
    """The full SVG: viewBox, page font, <title>, <desc>, white background, then body."""
    parts = body if isinstance(body, str) else "\n".join(body)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {fmt(width)} {fmt(height)}" '
            f'width="{fmt(width)}" height="{fmt(height)}" font-family="{FONT}" role="img">\n'
            f'<title>{_xml_escape(title)}</title>\n<desc>{_xml_escape(desc)}</desc>\n'
            f'<rect width="{fmt(width)}" height="{fmt(height)}" fill="{WHITE}"/>\n{parts}\n</svg>\n')


# --------------------------------------------------------------------------- icons

def _place(cx: float, cy: float, facing: str) -> str:
    turn = {"right": "", "left": " scale(-1,1)", "up": " rotate(-90)", "down": " rotate(90)"}
    if facing not in turn:
        raise ValueError(f"facing must be one of {sorted(turn)}, got {facing!r}")
    return f'translate({fmt(cx)},{fmt(cy)}){turn[facing]}'


def mouse(cx: float, cy: float, size: float = MOUSE_SIZE, facing: str = "right") -> str:
    """Flat grey mouse; size = width from nose to tail tip."""
    s = size

    def p(x, y):
        return f"{fmt(x * s)},{fmt(y * s)}"

    line = max(1.1, 0.032 * s)
    body = (f"M{p(0.50, 0.10)} C{p(0.38, -0.05)} {p(0.22, -0.17)} {p(0.02, -0.17)} "
            f"C{p(-0.17, -0.17)} {p(-0.28, -0.03)} {p(-0.28, 0.08)} "
            f"C{p(-0.28, 0.19)} {p(-0.19, 0.23)} {p(-0.08, 0.23)} "
            f"L{p(0.24, 0.23)} C{p(0.36, 0.22)} {p(0.45, 0.16)} {p(0.50, 0.10)} Z")
    tail = f"M{p(-0.26, 0.15)} C{p(-0.40, 0.22)} {p(-0.50, 0.16)} {p(-0.48, 0.04)} S{p(-0.40, -0.10)} {p(-0.46, -0.16)}"
    return (f'<g transform="{_place(cx, cy, facing)}" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{tail}" fill="none" stroke="{_MOUSE_LINE}" stroke-width="{fmt(max(1.4, 0.045 * s))}"/>'
            f'<path d="{body}" fill="{_MOUSE_GREY}" stroke="{_MOUSE_LINE}" stroke-width="{fmt(line)}"/>'
            f'<circle {_attrs(cx=0.10 * s, cy=-0.15 * s, r=0.12 * s, fill=_MOUSE_GREY, stroke=_MOUSE_LINE, stroke_width=line)}/>'
            f'<circle {_attrs(cx=0.10 * s, cy=-0.15 * s, r=0.072 * s, fill=_MOUSE_EAR)}/>'
            f'<circle {_attrs(cx=0.30 * s, cy=0.03 * s, r=max(1.2, 0.034 * s), fill=_MOUSE_EYE)}/>'
            f'<circle {_attrs(cx=0.50 * s, cy=0.10 * s, r=max(1.2, 0.04 * s), fill=_MOUSE_NOSE)}/>'
            '</g>')


def cheese(cx: float, cy: float, size: float = CHEESE_SIZE) -> str:
    """Flat cheese wedge with holes; size = width."""
    s = size

    def p(x, y):
        return f"{fmt(cx + x * s)},{fmt(cy + (y + 0.02) * s)}"

    line = max(1.1, 0.035 * s)
    top = f"M{p(-0.50, -0.02)} L{p(0.40, -0.34)} L{p(0.50, -0.02)} Z"
    front = f"M{p(-0.50, -0.02)} L{p(0.50, -0.02)} L{p(0.50, 0.30)} L{p(-0.50, 0.30)} Z"
    holes = [(-0.26, 0.15, 0.065), (0.10, 0.11, 0.085), (0.34, 0.21, 0.05), (-0.04, 0.24, 0.035)]
    out = ['<g stroke-linejoin="round">',
           f'<path d="{front}" fill="{CHEESE_YELLOW}" stroke="{CHEESE_EDGE}" stroke-width="{fmt(line)}"/>',
           f'<path d="{top}" fill="{_CHEESE_TOP}" stroke="{CHEESE_EDGE}" stroke-width="{fmt(line)}"/>']
    for hx, hy, r in holes:
        out.append(f'<circle {_attrs(cx=cx + hx * s, cy=cy + (hy + 0.02) * s, r=r * s, fill=_CHEESE_HOLE)}/>')
    out.append(f'<ellipse {_attrs(cx=cx + 0.22 * s, cy=cy - 0.12 * s, rx=0.06 * s, ry=0.03 * s, fill=_CHEESE_HOLE)}/>')
    out.append("</g>")
    return "".join(out)


def cliff(x: float, y: float, w: float, h: float, label: str | None = "cliff") -> str:
    """Danger band: highlight tint, light hatching, a solid top edge (the drop) and a word."""
    out = [f'<rect {_attrs(x=x, y=y, width=w, height=h, fill=HIGHLIGHT_TINT)}/>']
    seg, k, step = [], x + y + 6, 10
    while k < x + w + y + h:  # 45-degree lines x + y = k, clipped to the band
        xa, xb = max(x, k - (y + h)), min(x + w, k - y)
        if xb > xa:
            seg.append(f"M{fmt(xa)},{fmt(k - xa)} L{fmt(xb)},{fmt(k - xb)}")
        k += step
    out.append(f'<path d="{" ".join(seg)}" stroke="{HIGHLIGHT}" stroke-opacity="0.32" stroke-width="1.2"/>')
    out.append(f'<line {_attrs(x1=x, y1=y + 1.25, x2=x + w, y2=y + 1.25, stroke=HIGHLIGHT, stroke_width=2.5)}/>')
    if label:
        out.append(_cliff_word(x, y, w, h, label))
    return "".join(out)


def _cliff_word(x: float, y: float, w: float, h: float, word: str) -> str:
    """The word at the foot of the cliff band (clear of fall marks), on a tint patch."""
    tw, base = text_width(word, SIZE_SMALL, 600) + 10, y + h - 9
    return (f'<rect {_attrs(x=x + w / 2 - tw / 2, y=base - 13.5, width=tw, height=18, rx=9, fill=HIGHLIGHT_TINT)}/>'
            + text(x + w / 2, base, word, SIZE_SMALL, HIGHLIGHT, 600, "middle"))


def fall_marker(cx: float, cy: float, size: float = 16) -> str:
    """X in highlight colour with a white halo: where a run falls."""
    r, sw = size / 2 - 1, max(2.5, size / 4)
    d = f"M{fmt(cx - r)},{fmt(cy - r)} L{fmt(cx + r)},{fmt(cy + r)} M{fmt(cx - r)},{fmt(cy + r)} L{fmt(cx + r)},{fmt(cy - r)}"
    return (f'<g stroke-linecap="round"><path d="{d}" stroke="{WHITE}" stroke-width="{fmt(sw + 4)}"/>'
            f'<path d="{d}" stroke="{HIGHLIGHT}" stroke-width="{fmt(sw)}"/></g>')


def timeout_marker(cx: float, cy: float, size: float = 16) -> str:
    """Muted clock: where a run ran out of steps."""
    r = size / 2
    sw = max(1.5, size / 9)
    hands = f"M{fmt(cx)},{fmt(cy - 0.55 * r)} L{fmt(cx)},{fmt(cy)} L{fmt(cx + 0.45 * r)},{fmt(cy)}"
    return (f'<g><circle {_attrs(cx=cx, cy=cy, r=r + 1.5, fill=WHITE)}/>'
            f'<circle {_attrs(cx=cx, cy=cy, r=r - sw / 2, fill=WHITE, stroke=MUTED, stroke_width=sw)}/>'
            f'<path d="{hands}" fill="none" stroke="{MUTED}" stroke-width="{fmt(sw)}" stroke-linecap="round" stroke-linejoin="round"/></g>')


# --------------------------------------------------------------------------- arrows and runs

def policy_arrows(cx: float, cy: float, probs: dict, reach: float = 22) -> str:
    """Up to four arrows from (cx, cy); shaft width 1 + 9p px, head scaled to match."""
    bad = set(probs) - set(_DIRS)
    if bad:
        raise ValueError(f"unknown directions {sorted(bad)}; use up, down, left, right")
    shown = sorted((p, d) for d, p in probs.items() if p >= ARROW_MIN_P)
    if not shown:
        return ""
    out = []
    for p, d in shown:
        w = 1 + 9 * p
        hl, hh = 4 + 0.6 * w, 3 + 0.75 * w  # head length and half-width
        ux, uy = _DIRS[d]
        local = [(0, -w / 2), (reach - hl, -w / 2), (reach - hl, -hh), (reach, 0),
                 (reach - hl, hh), (reach - hl, w / 2), (0, w / 2)]
        pts = " ".join(f"{fmt(cx + u * ux - v * uy)},{fmt(cy + u * uy + v * ux)}" for u, v in local)
        out.append(f'<polygon points="{pts}"/>')
    return (f'<g fill="{ACCENT}" stroke="{ACCENT}" stroke-width="0.6" stroke-linejoin="round">'
            + "".join(out) + "</g>")


def _arrowhead(x: float, y: float, ux: float, uy: float, colour: str, width: float) -> str:
    hl, hh = 3 * width + 2, 2 * width + 1.5
    bx, by = x - ux * hl, y - uy * hl
    pts = [(x, y), (bx - uy * hh, by + ux * hh), (bx + uy * hh, by - ux * hh)]
    return (f'<polygon points="{" ".join(f"{fmt(a)},{fmt(b)}" for a, b in pts)}" fill="{colour}" '
            f'stroke="{WHITE}" stroke-width="1.5" stroke-linejoin="round" paint-order="stroke"/>')


def run_path(points: list, colour: str = ACCENT, width: float = 3, dash: str | None = None,
             start_dot: bool = True, end: str | None = None, trim: float = 0) -> str:
    """A run as a line through px points; see the module docstring for `end`."""
    pts = [tuple(map(float, q)) for i, q in enumerate(points) if i == 0 or tuple(q) != tuple(points[i - 1])]
    if end not in (None, "arrow", "cheese", "fall", "timeout"):
        raise ValueError(f"end must be None, arrow, cheese, fall or timeout, got {end!r}")
    ux = uy = 0.0
    if len(pts) >= 2:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        seg = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1e-9)
        ux, uy = (x1 - x0) / seg, (y1 - y0) / seg
        if trim:
            pts[-1] = (x1 - ux * trim, y1 - uy * trim)
    tip = pts[-1]
    line_pts = list(pts)
    if end in ("arrow", "cheese") and len(pts) >= 2:  # stop the line inside the head
        line_pts[-1] = (tip[0] - ux * 2 * width, tip[1] - uy * 2 * width)
    d = "M" + " L".join(f"{fmt(a)},{fmt(b)}" for a, b in line_pts)
    out = ['<g fill="none" stroke-linecap="round" stroke-linejoin="round">',
           f'<path d="{d}" stroke="{WHITE}" stroke-width="{fmt(width + 3)}"/>',
           f'<path d="{d}" stroke="{colour}" stroke-width="{fmt(width)}"'
           + (f' stroke-dasharray="{dash}"' if dash else "") + "/>", "</g>"]
    if start_dot:
        out.append(f'<circle {_attrs(cx=pts[0][0], cy=pts[0][1], r=width + 1.5, fill=colour, stroke=WHITE, stroke_width=1.5)}/>')
    if end in ("arrow", "cheese") and len(pts) >= 2:
        out.append(_arrowhead(tip[0], tip[1], ux, uy, colour, width))
    elif end == "fall":
        out.append(fall_marker(*tip))
    elif end == "timeout":
        out.append(timeout_marker(*tip))
    return "".join(out)


# --------------------------------------------------------------------------- heat colours

def _rgb(h: str) -> tuple:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _lum(h: str) -> float:
    c = [v / 255 for v in _rgb(h)]
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def value_fill(v: float, vmin: float, vmax: float) -> str:
    """Single-hue blue: very light at vmin, the accent blue at vmax (clamped)."""
    t = 0.0 if vmax == vmin else min(max((v - vmin) / (vmax - vmin), 0.0), 1.0)
    pos = t * (len(_BLUES) - 1)
    i = min(int(pos), len(_BLUES) - 2)
    f = pos - i
    a, b = _rgb(_BLUES[i]), _rgb(_BLUES[i + 1])
    return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))


def value_ink(v: float, vmin: float, vmax: float) -> str:
    """Text colour for a heat cell: white or TEXT, whichever contrasts more."""
    lf = _lum(value_fill(v, vmin, vmax))
    on_white = 1.05 / (lf + 0.05)
    on_text = (lf + 0.05) / (_lum(TEXT) + 0.05)
    return WHITE if on_white > on_text else TEXT


# --------------------------------------------------------------------------- the grid

class Grid:
    """The 4 x 6 grid with its top-left corner at (x, y) px. Cells are (row, col)."""

    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y

    def rect(self, cell: tuple) -> tuple:
        r, c = cell
        return self.x + c * CELL, self.y + r * CELL, CELL, CELL

    def centre(self, cell: tuple) -> tuple:
        r, c = cell
        return self.x + (c + 0.5) * CELL, self.y + (r + 0.5) * CELL

    def draw(self, mouse: tuple | None = None, facing: str = "right", values: dict | None = None,
             vmin: float | None = None, vmax: float | None = None, digits: int = 0,
             fills: dict | None = None, cliff_label: str | None = "cliff",
             start_label: bool = False) -> str:
        x, y = self.x, self.y
        out = [f'<rect {_attrs(x=x, y=y, width=GRID_W, height=GRID_H, fill=WHITE)}/>']
        for cell, colour in (fills or {}).items():
            cx, cy, w, h = self.rect(cell)
            out.append(f'<rect {_attrs(x=cx, y=cy, width=w, height=h, fill=colour)}/>')
        heat = {k: v for k, v in (values or {}).items() if k not in CLIFF and k != CHEESE_AT}
        if heat:
            lo = min(heat.values()) if vmin is None else vmin
            hi = max(heat.values()) if vmax is None else vmax
            for cell, v in heat.items():
                cx, cy, w, h = self.rect(cell)
                out.append(f'<rect {_attrs(x=cx, y=cy, width=w, height=h, fill=value_fill(v, lo, hi))}/>')
        cx, cy, _, _ = self.rect(CLIFF[0])
        out.append(cliff(cx, cy, CELL * len(CLIFF), CELL, None))
        lines = [f"M{fmt(x + c * CELL)},{fmt(y)} V{fmt(y + GRID_H)}" for c in range(1, COLS)]
        lines += [f"M{fmt(x)},{fmt(y + r * CELL)} H{fmt(x + GRID_W)}" for r in range(1, ROWS)]
        out.append(f'<path d="{" ".join(lines)}" stroke="{GRID_LINE}" stroke-width="1"/>')
        # the cliff's drop edge again, above the cell lines
        out.append(f'<line {_attrs(x1=cx, y1=cy + 1.25, x2=cx + CELL * len(CLIFF), y2=cy + 1.25, stroke=HIGHLIGHT, stroke_width=2.5)}/>')
        out.append(f'<rect {_attrs(x=x, y=y, width=GRID_W, height=GRID_H, fill="none", stroke=EDGE, stroke_width=1.5)}/>')
        if cliff_label:
            out.append(_cliff_word(cx, cy, CELL * len(CLIFF), CELL, cliff_label))
        out.append(cheese(*self.centre(CHEESE_AT)))
        if start_label:
            sx, sy = self.centre(START)
            out.append(text(sx, sy + 4.5, "start", SIZE_SMALL, MUTED, 400, "middle"))
        if heat:
            for cell, v in heat.items():
                out.append(self.number(cell, num(v, digits), value_ink(v, lo, hi)))
        if mouse is not None:
            out.append(self.mouse(mouse, facing))
        return "\n".join(out)

    def mouse(self, cell: tuple, facing: str = "right", size: float = MOUSE_SIZE) -> str:
        return mouse(*self.centre(cell), size, facing)

    def arrows(self, cell: tuple, probs: dict) -> str:
        return policy_arrows(*self.centre(cell), probs)

    def path(self, cells: list, colour: str = ACCENT, width: float = 3, dash: str | None = None,
             offset: tuple = (0, 0), start_dot: bool = True, end: str | None = None) -> str:
        dx, dy = offset
        pts = [(cx + dx, cy + dy) for cx, cy in (self.centre(c) for c in cells)]
        trim = {"cheese": 14, "fall": CELL / 2 - 14}.get(end, 0)  # X lands just past the edge
        return run_path(pts, colour, width, dash, start_dot, end, trim)

    def number(self, cell: tuple, s: str, colour: str = TEXT, size: float = SIZE_KEY,
               weight: int = 600, dy: float = 0) -> str:
        cx, cy = self.centre(cell)
        return text(cx, cy + 0.35 * size + dy, s, size, colour, weight, "middle")


def grid(x: float, y: float, **kw) -> str:
    """Shortcut for Grid(x, y).draw(**kw)."""
    return Grid(x, y).draw(**kw)


# --------------------------------------------------------------------------- rendering


def _sheet() -> str:
    body: list[str] = []
    left, right = Grid(36, 64), Grid(412, 64)

    # Row 1: the base grid; policy arrows in three cells.
    body.append(text(36, 26, "The grid", SIZE_PANEL, TEXT, 600))
    body.append(left.draw(mouse=START))
    for cell, words in ((START, "start"), (CHEESE_AT, "cheese")):
        cx, cy = left.centre(cell)
        body.append(label(cx, 64 + GRID_H + 24, words, (cx, cy + 16), anchor="middle"))
    body.append(text(412, 26, "Policy arrows (thicker = more likely)", SIZE_PANEL, TEXT, 600))
    body.append(right.draw())
    cases = [((0, 0), {"up": .25, "down": .25, "left": .25, "right": .25}, "25% each way"),
             ((0, 2), {"right": .74, "up": .09, "down": .09, "left": .09}, "74% right"),
             ((0, 4), {"down": .92, "up": .03, "left": .02, "right": .03}, "92% down")]
    for cell, probs, words in cases:
        body.append(right.arrows(cell, probs))
        cx, _ = right.centre(cell)
        body.append(text(cx, 56, words, SIZE_SMALL, MUTED, 400, "middle"))

    # Row 2: two runs; a heat map with sample values.
    top2 = 64 + GRID_H + 88
    runs, heat = Grid(36, top2), Grid(412, top2)
    body.append(text(36, top2 - 18, "Two runs", SIZE_PANEL, TEXT, 600))
    body.append(runs.draw())
    edge = [(3, 0), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (3, 5)]
    body.append(runs.path(edge, end="cheese", offset=(0, -4)))
    body.append(runs.path([(3, 0), (2, 0), (2, 1), (2, 2), (3, 2)], end="fall", offset=(0, 4)))
    body.append(runs.mouse(START))
    gx, gy = runs.centre((3, 2))
    body.append(text(gx, top2 + GRID_H + 20, "falls", SIZE_SMALL, HIGHLIGHT, 600, "middle"))
    body.append(text(36 + GRID_W, top2 + GRID_H + 20, "reaches the cheese", SIZE_SMALL, ACCENT, 600, "end"))
    body.append(text(412, top2 - 18, "Value heat map", SIZE_PANEL, TEXT, 600))
    body.append(pill(552, top2 - 18, "sample values"))
    sample = [[52, 58, 64, 71, 78, 85], [48, 55, 63, 72, 82, 91], [31, 22, 25, 34, 61, 99], [12]]
    values = {(r, c): v for r, row in enumerate(sample) for c, v in enumerate(row)}
    values[(2, 1)] = -8
    body.append(heat.draw(values=values))

    # Row 3: icons at a larger size.
    top3 = top2 + GRID_H + 72
    body.append(text(36, top3, "Icons, larger", SIZE_PANEL, TEXT, 600))
    iy = top3 + 54
    items = [(78, mouse(78, iy, 70), "mouse"), (168, mouse(168, iy, 56, "left"), "left"),
             (238, mouse(238, iy, 56, "up"), "up"), (318, cheese(318, iy, 64), "cheese"),
             (430, cliff(378, iy - 26, 104, 52), "cliff"), (528, fall_marker(528, iy, 24), "fall"),
             (604, timeout_marker(604, iy, 24), "time-out"), (686, mouse(686, iy) + "", "cell size")]
    for x, svg, words in items:
        body.append(svg)
        body.append(text(x, iy + 52, words, SIZE_SMALL, MUTED, 400, "middle"))
    body.append(f'<rect {_attrs(x=660, y=iy - 26, width=CELL, height=CELL, fill="none", stroke=GRID_LINE)}/>')

    # Row 4: arrow widths, route lines, heat scale.
    top4 = iy + 104
    body.append(text(36, top4, "Arrow width = 1 + 9 × p px", SIZE_PANEL, TEXT, 600))
    for i, p in enumerate((0.03, 0.09, 0.25, 0.5, 0.74, 0.92)):
        x = 36 + i * 54
        body.append(f'<rect {_attrs(x=x, y=top4 + 14, width=CELL, height=CELL, fill="none", stroke=GRID_LINE)}/>')
        body.append(policy_arrows(x + CELL / 2, top4 + 14 + CELL / 2, {"right": p}))
        body.append(text(x + CELL / 2, top4 + 14 + CELL + 18, f"{round(p * 100)}%", SIZE_SMALL, MUTED, 400, "middle"))
    body.append(text(412, top4, "Routes", SIZE_PANEL, TEXT, 600))
    ly = top4 + 34
    body.append(run_path([(412, ly), (540, ly)], end="arrow"))
    body.append(text(556, ly + 4.5, "a run (accent)", SIZE_SMALL, TEXT))
    body.append(run_path([(412, ly + 32), (540, ly + 32)], end="timeout", **ALT_ROUTE))
    body.append(text(556, ly + 36.5, "other route, time-out", SIZE_SMALL, TEXT))
    body.append(run_path([(412, ly + 64), (540, ly + 64)], end="fall", start_dot=False))
    body.append(text(556, ly + 68.5, "a run that falls", SIZE_SMALL, TEXT))

    # Row 5: heat scale and palette.
    top5 = top4 + 142
    body.append(text(36, top5, "Heat scale", SIZE_PANEL, TEXT, 600))
    for i in range(11):
        v = i * 10
        body.append(f'<rect {_attrs(x=36 + i * 30, y=top5 + 14, width=30, height=30, fill=value_fill(v, 0, 100))}/>')
        body.append(text(36 + i * 30 + 15, top5 + 34, str(v), SIZE_SMALL, value_ink(v, 0, 100), 600, "middle"))
    body.append(text(412, top5, "Palette and type", SIZE_PANEL, TEXT, 600))
    for i, (name, col) in enumerate([("text", TEXT), ("accent", ACCENT), ("highlight", HIGHLIGHT),
                                     ("muted", MUTED), ("cheese", CHEESE_YELLOW)]):
        body.append(f'<rect {_attrs(x=412 + i * 64, y=top5 + 14, width=56, height=22, rx=4, fill=col)}/>')
        body.append(text(440 + i * 64, top5 + 52, name, SIZE_SMALL, MUTED, 400, "middle"))
    ty = top5 + 92
    body.append(text(36, ty, f"Big number {num(-19)} {num(19, plus=True)}", SIZE_BIG, TEXT, 700))
    body.append(text(300, ty, "Panel label 16", SIZE_PANEL, TEXT, 600))
    body.append(text(440, ty, "Key label 15", SIZE_KEY, TEXT))
    body.append(text(560, ty, "Small label 13", SIZE_SMALL, MUTED))
    body.append(box(660, ty - 20, 64, 28, "highlight", 8))
    body.append(text(692, ty - 1, "box", SIZE_SMALL, HIGHLIGHT, 600, "middle"))
    return document(WIDTH, ty + 20, "RL figure style sheet",
                    "Reference sheet for the section 3 figure style: grid, arrows, runs, heat map "
                    "with sample values, icons, palette and type sizes.", body)


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "style-sheet.svg"
    svg_path.write_text(_sheet(), encoding="utf-8")


if __name__ == "__main__":
    main()
