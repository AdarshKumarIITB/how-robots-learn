"""Builds fig-1-1-four-ways-we-learn.svg (hand-tuned line art, same style as the old fig 1.1)."""
import math, sys
from pathlib import Path
import make_fig_3_rl_style as st

# Writes into whitepaper/graphics/ unless another path is given.
OUT = sys.argv[1] if len(sys.argv) > 1 else str(st.output_dir() / "fig-1-1-four-ways-we-learn.svg")

INK = "#1f2937"; ACC = "#1d4ed8"; HI = "#c2410c"; MUTED = "#6b7280"
G50 = "#f9fafb"; G100 = "#f3f4f6"; G200 = "#e5e7eb"; G300 = "#d1d5db"; G400 = "#9ca3af"
BLUE = "#dbeafe"; SKIN = "#ffedd5"

W = 760
PW, PH = 176, 160               # panel size
XS = [10, 198, 386, 574]         # panel left edges
CX = [x + PW / 2 for x in XS]    # column centres
TOP_Y, BOT_Y = 44, 270           # panel tops
LAB1_Y, LAB2_Y = 227, 453
LEARN_Y = 476                    # top of the "You learn" box
LEARN_H = 58
H = LEARN_Y + LEARN_H + 8

def f(v):
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s

def limb(d, w, col):
    """Body part drawn as an outlined capsule (dark outer stroke, coloured inner stroke)."""
    return (f'<path d="{d}" stroke-width="{w}"/>\n'
            f'<path d="{d}" stroke="{col}" stroke-width="{w - 5}"/>')

def hand(x, y, r=3.5):
    return f'<circle cx="{f(x)}" cy="{f(y)}" r="{r}" fill="{G100}"/>'

def head(x, y, r=11.5):
    return f'<circle cx="{f(x)}" cy="{f(y)}" r="{r}" fill="{G100}"/>'

def eyes(x1, y1, x2, y2, r=2):
    return (f'<circle cx="{f(x1)}" cy="{f(y1)}" r="{r}" fill="{INK}" stroke="none"/>'
            f'<circle cx="{f(x2)}" cy="{f(y2)}" r="{r}" fill="{INK}" stroke="none"/>')

def rot(px, py, ox, oy, deg):
    a = math.radians(deg)
    dx, dy = px - ox, py - oy
    return ox + dx * math.cos(a) - dy * math.sin(a), oy + dx * math.sin(a) + dy * math.cos(a)

GROUND = f'<path d="M12,144 H164" stroke="{G300}" stroke-width="2"/>'

def panel(ix, top, body, comment):
    return (f'\n  <!-- {comment} -->\n'
            f'  <g transform="translate({XS[ix]},{top})" fill="none" stroke="{INK}" stroke-width="2.5" '
            f'stroke-linecap="round" stroke-linejoin="round">\n'
            + "\n".join("    " + ln for ln in body.strip().split("\n")) + "\n  </g>")

# ---------------------------------------------------------------- 1a baby drops a spoon
def p1a():
    dx, dy = 24, 10
    s = []
    s.append(GROUND)
    # spoon path: dotted, from the hand to the floor
    s.append(f'<path d="M111,90 C115,104 119,121 121,142" stroke="{HI}" stroke-width="2.5" stroke-dasharray="0.1 6"/>')
    # high chair
    s.append(f'<path d="M{28+dx},{104+dy} L{18+dx},{143} M{58+dx},{104+dy} L{68+dx},{143} M{21.5+dx},{122+dy} H{64.5+dx}"/>')
    s.append(f'<rect x="{20+dx}" y="{52+dy}" width="9" height="52" rx="4.5" fill="{G200}"/>')
    s.append(f'<path d="M{29+dx},{84+dy} H{56+dx}"/>')
    s.append(f'<rect x="{22+dx}" y="{98+dy}" width="42" height="7" rx="3.5" fill="{G200}"/>')
    # baby, leaning out to look over the side
    s.append(limb(f"M{42+dx},{86+dy} L{45+dx},{78+dy}", 25, SKIN))
    s.append(limb(f"M{46+dx},{95+dy} L{61+dx},{96+dy} L{62+dx},{107+dy}", 10, SKIN))
    s.append(f'<rect x="{54+dx}" y="{80+dy}" width="24" height="6" rx="3" fill="{G200}"/>')
    hx, hy = 50 + dx, 61 + dy
    s.append(head(hx, hy, 12))
    s.append(f'<path d="M{hx-2},{hy-11.5} q1,-6 7,-5"/>')
    s.append(eyes(hx + 4.5, hy + 6, hx + 9.5, hy + 5.5, 2.3))
    # arm held out past the tray, hand just let go
    s.append(limb(f"M{51+dx},84 L{83+dx},84", 9, SKIN))
    s.append(hand(86 + dx, 84.5))
    # the spoon, mid-fall
    sx, sy, a = 117.5, 115, 28
    s.append(f'<g transform="translate({sx},{sy}) rotate({a})">'
             f'<path d="M0,-15 V3"/>'
             f'<ellipse cx="0" cy="9" rx="5" ry="7" fill="{G200}"/></g>')
    # motion ticks beside the spoon
    s.append(f'<path d="M104,106 V114 M132,108 V116" stroke="{MUTED}" stroke-width="2"/>')
    return "\n".join(s)

# ---------------------------------------------------------------- 1b adult catches a tipping glass
def p1b():
    s = [GROUND]
    # table on the right
    s.append(f'<path d="M96,93 V143 M154,93 V143"/>')
    s.append(f'<rect x="88" y="86" width="74" height="7" rx="2" fill="{G200}"/>')
    # glass tipping over the left edge (pivot = its bottom-left corner at the table edge)
    px, py, ang = 90, 86, -42
    s.append(f'<g transform="translate({px},{py}) rotate({ang})">'
             f'<path d="M0.4,-1 L-0.6,-14 H14.6 L13.6,-1 Z" fill="{BLUE}" stroke="none"/>'
             f'<path d="M0,0 L-1.5,-22 H15.5 L14,0 Z"/></g>')

    # orange swing arcs showing the tip
    for r in (30, 35):
        a0, a1 = -74, -94
        x0, y0 = px + r * math.cos(math.radians(a0)), py + r * math.sin(math.radians(a0))
        x1, y1 = px + r * math.cos(math.radians(a1)), py + r * math.sin(math.radians(a1))
        s.append(f'<path d="M{f(x0)},{f(y0)} A{r},{r} 0 0 0 {f(x1)},{f(y1)}" stroke="{HI}" stroke-width="2"/>')
    # standing adult on the left, lunging to catch
    s.append(limb("M36,100 L28,137", 11, G300))
    s.append(limb("M42,100 L52,137", 11, G300))
    s.append(f'<rect x="20" y="137" width="13" height="6" rx="3" fill="{INK}"/>')
    s.append(f'<rect x="48" y="137" width="14" height="6" rx="3" fill="{INK}"/>')
    s.append(limb("M38,96 L44,70", 23, BLUE))
    hx, hy = 52, 49
    s.append(head(hx, hy))
    s.append(f'<path d="M{hx-11},{hy-3} A11.5,11.5 0 0 1 {hx+10},{hy-7} Q{hx-1},{hy-9} {hx-7},{hy-1} Q{hx-10},{hy+3} {hx-11},{hy-3} Z" fill="{INK}"/>')
    s.append(eyes(hx + 6, hy + 3, hx + 10.5, hy + 3))
    # arm reaching down to the glass
    sx, sy, ex, ey = 46, 72, 80, 96
    s.append(limb(f"M{sx},{sy} L{ex},{ey}", 9, BLUE))
    s.append(hand(ex + 2.5, ey + 2, 4))
    # motion lines behind the hand
    L = math.hypot(ex - sx, ey - sy); ux, uy = (ex - sx) / L, (ey - sy) / L
    nx, ny = -uy, ux   # perpendicular, pointing down-left
    for off, back, ln in ((8, 6, 12), (14, 12, 10)):
        ax, ay = ex - ux * back + nx * off, ey - uy * back + ny * off
        bx, by = ax - ux * ln, ay - uy * ln
        s.append(f'<path d="M{f(ax)},{f(ay)} L{f(bx)},{f(by)}" stroke="{MUTED}" stroke-width="2"/>')
    return "\n".join(s)

# ---------------------------------------------------------------- stove + pot shared by 2a / 2b
def stove(spoon_top):
    tx, ty = spoon_top
    s = []
    # steam
    s.append(f'<path d="M86,58 q-4,-5 0,-10 q4,-5 0,-10 M98,60 q-4,-5 0,-10 q4,-5 0,-10" stroke="{MUTED}" stroke-width="2"/>')
    # spoon (lower end hidden by the pot)
    s.append(f'<path d="M{tx},{ty} L97,84" stroke-width="3"/>')
    # stove body, oven door, cooktop
    s.append(f'<rect x="66" y="97" width="52" height="46" rx="2" fill="{G200}"/>')
    s.append(f'<rect x="72" y="110" width="40" height="26" rx="2" fill="{G100}"/>')
    s.append(f'<path d="M76,104 H108"/>')
    s.append(f'<rect x="62" y="90" width="60" height="7" rx="2" fill="{G300}"/>')
    # pot
    s.append(f'<path d="M68,76 H76 M108,76 H116"/>')
    s.append(f'<path d="M76,71 H108 V86 Q108,90 104,90 H80 Q76,90 76,86 Z" fill="{G300}"/>')
    s.append(f'<rect x="73" y="67" width="38" height="5" rx="2.5" fill="{G200}"/>')
    return s

def p2a():
    s = [GROUND]
    s += stove((74, 54))
    # grandparent, standing on the left, stirring
    s.append(limb("M32,102 L28,137", 11, G300))
    s.append(limb("M38,102 L42,137", 11, G300))
    s.append(f'<rect x="20" y="137" width="13" height="6" rx="3" fill="{INK}"/>')
    s.append(f'<rect x="38" y="137" width="14" height="6" rx="3" fill="{INK}"/>')
    s.append(limb("M35,98 L38,70", 23, BLUE))
    hx, hy = 44, 49
    s.append(f'<circle cx="{hx-12}" cy="{hy-9}" r="5.5" fill="{G300}"/>')   # bun
    s.append(head(hx, hy))
    s.append(f'<path d="M{hx-11},{hy-3} A11.5,11.5 0 0 1 {hx+10},{hy-7} Q{hx-1},{hy-9} {hx-7},{hy-1} Q{hx-10},{hy+3} {hx-11},{hy-3} Z" fill="{G300}"/>')
    s.append(eyes(hx + 4.5, hy + 2.5, hx + 9.5, hy + 2.5))
    s.append(f'<path d="M{hx+3.5},{hy+7} q2.5,2.2 5,0" stroke-width="2"/>')
    s.append(limb("M40,72 L71,57", 9, BLUE))
    s.append(hand(74, 55))
    # step stool + child on it, facing left, watching the pot
    s.append(f'<path d="M137,118 L134,143 M155,118 L158,143"/>')
    s.append(f'<rect x="131" y="112" width="30" height="6" rx="3" fill="{G200}"/>')
    s.append(limb("M144,96 L142,106", 10, G300))
    s.append(limb("M150,96 L152,106", 10, G300))
    s.append(f'<rect x="134" y="106" width="11" height="6" rx="3" fill="{INK}"/>')
    s.append(f'<rect x="146" y="106" width="11" height="6" rx="3" fill="{INK}"/>')
    s.append(limb("M147,92 L145,80", 21, SKIN))
    cx, cy = 139, 63
    s.append(head(cx, cy, 11))
    s.append(f'<path d="M{cx+1},{cy-10.8} q-3,-5 -7,-2"/>')
    s.append(eyes(cx - 9, cy + 2, cx - 4, cy + 2))
    s.append(limb("M142,80 L127,88", 9, SKIN))
    s.append(hand(124.5, 89))
    return "\n".join(s)

def p2b():
    s = [GROUND]
    s += stove((76, 60))
    # same child, older, same pose as the grown-up
    s.append(limb("M33,108 L29,137", 10, G300))
    s.append(limb("M38,108 L42,137", 10, G300))
    s.append(f'<rect x="21" y="137" width="12" height="6" rx="3" fill="{INK}"/>')
    s.append(f'<rect x="38" y="137" width="13" height="6" rx="3" fill="{INK}"/>')
    s.append(limb("M36,104 L39,82", 21, SKIN))
    hx, hy = 45, 62
    s.append(head(hx, hy, 11))
    s.append(f'<path d="M{hx-1},{hy-10.8} q3,-5 7,-2"/>')
    s.append(eyes(hx + 4, hy + 1.5, hx + 9, hy + 1.5))
    s.append(f'<path d="M{hx+3},{hy+6.5} q2.5,2.2 5,0" stroke-width="2"/>')
    s.append(limb("M41,84 L73,62", 9, SKIN))
    s.append(hand(76, 60.5))
    return "\n".join(s)

# ---------------------------------------------------------------- 3a / 3b bikes (old figure, nearly as is)
BIKE = """<circle cx="56" cy="112" r="18"/>
<circle cx="112" cy="112" r="18"/>
<circle cx="56" cy="112" r="2" fill="#1f2937"/>
<circle cx="112" cy="112" r="2" fill="#1f2937"/>
<path d="M56,112 L80,114 L72,86 Z M73,90 L102,90 M80,114 L102,92 M104,84 L112,112 M104,84 L102,76 L94,75"/>
<rect x="63" y="81" width="16" height="5" rx="2.5" fill="#1f2937"/>
<circle cx="80" cy="114" r="4" fill="#f9fafb"/>
<path d="M80,114 L86,123 M82,124 H90"/>"""

def p3a():
    s = ['<g transform="translate(3,6)">']
    s.append('<path d="M6,122 C12,113 19,133 26,126 S34,127 40,132 S58,136 68,133 S82,130 92,134 S106,135 116,132" stroke="#6b7280" stroke-width="2" stroke-dasharray="4 4"/>')
    s.append('<path d="M110,72 q4,6 0,12 M135,103 q5,9 0,18 M141,107 q3.5,5 0,10" stroke="#6b7280" stroke-width="2"/>')
    s.append(BIKE)
    s.append('<g transform="rotate(-7 72 78)">')
    s.append(limb("M77,59 L57,54", 9, BLUE))
    s.append(hand(54, 53))
    s.append('</g>')
    s.append(limb("M72,78 L90,92 L86,121", 10, G300))
    # plaster on the knee: a small sign of an earlier fall
    s.append(f'<rect x="82" y="98" width="14" height="6.5" rx="2" fill="{SKIN}" stroke-width="1.5" transform="rotate(-8 89 101)"/>')
    s.append('<rect x="81" y="120" width="12" height="5" rx="2.5" fill="#1f2937"/>')
    s.append('<g transform="rotate(-7 72 78)">')
    s.append('<path d="M68,30 q-5,7 0,14 M62,33 q-3.5,4 0,8 M103,30 q5,7 0,14 M109,33 q3.5,4 0,8" stroke="#6b7280" stroke-width="2"/>')
    s.append(limb("M72,74 L80,58", 21, BLUE))
    s.append(head(85, 41, 11))
    s.append(f'<path d="M72.5,37.5 A12.8,12.8 0 0 1 97.5,37.5 Z" fill="{G200}"/>')
    s.append(eyes(88, 43, 93.5, 43))
    s.append('<circle cx="91" cy="48.5" r="2" stroke-width="2"/>')
    s.append(limb("M81,60 L94,74", 9, BLUE))
    s.append(hand(95, 75))
    s.append('</g>')
    s.append('</g>')
    return "\n".join(s)

def p3b():
    s = ['<g transform="translate(3,6)">']
    s.append('<path d="M8,131 H52" stroke="#6b7280" stroke-width="2" stroke-dasharray="4 4"/>')
    s.append('<path d="M34,44 H64 M24,58 H58 M32,72 H54" stroke="#6b7280" stroke-width="2"/>')
    s.append(BIKE)
    s.append(limb("M72,78 L90,92 L86,121", 10, G300))
    s.append('<rect x="81" y="120" width="12" height="5" rx="2.5" fill="#1f2937"/>')
    s.append(limb("M72,74 L80,58", 21, BLUE))
    s.append(head(85, 41, 11))
    s.append(f'<path d="M72.5,37.5 A12.8,12.8 0 0 1 97.5,37.5 Z" fill="{G200}"/>')
    s.append(eyes(88, 43, 93.5, 43))
    s.append('<path d="M88.5,48 q2.5,2.5 5,0" stroke-width="2"/>')
    s.append(limb("M81,60 L94,74", 9, BLUE))
    s.append(hand(95, 75))
    s.append('</g>')
    return "\n".join(s)

# ---------------------------------------------------------------- 4a / 4b blackjack
def seated(shirt, hair_dark=True, lean=0, head_xy=(39, 65), arm=None, face="plain"):
    """Seated person facing right on a chair; seat top at y=114, feet on y=143."""
    s = []
    s.append('<path d="M22,120 L20,143 M44,120 L46,143"/>')
    s.append(f'<rect x="14" y="74" width="7" height="48" rx="3.5" fill="{G200}"/>')
    s.append(f'<rect x="16" y="114" width="34" height="6" rx="3" fill="{G200}"/>')
    s.append(limb("M34,110 L58,110 L60,137", 11, G300))
    s.append(f'<rect x="56" y="137" width="14" height="6" rx="3" fill="{INK}"/>')
    s.append(limb(f"M32,104 L{35+lean},89", 23, shirt))
    hx, hy = head_xy
    s.append(head(hx, hy))
    return s, hx, hy

def p4a():
    s = [GROUND]
    # speech bubble from the friend (right)
    bx, by, bw, bh = 12, 7, 118, 40
    s.append(f'<path d="M{bx+10},{by} H{bx+bw-10} A10,10 0 0 1 {bx+bw},{by+10} V{by+bh-10} A10,10 0 0 1 {bx+bw-10},{by+bh} '
             f'H{bx+bw-8} L{bx+bw-2},{by+bh+8} L{bx+bw-20},{by+bh} H{bx+10} A10,10 0 0 1 {bx},{by+bh-10} V{by+10} A10,10 0 0 1 {bx+10},{by} Z" '
             f'fill="#ffffff" stroke-width="2"/>')
    # card table between them
    s.append(f'<path d="M66,111 V143 M110,111 V143"/>')
    s.append(f'<path d="M68,96 H108 L116,106 H60 Z" fill="{G200}"/>')
    s.append(f'<rect x="60" y="106" width="56" height="5" fill="{G300}"/>')
    # deck on the table
    s.append(f'<path d="M80,100 L82,95 H94 L96,100 Z" fill="#ffffff" stroke-width="2"/>')
    # listener (left)
    b, hx, hy = seated(SKIN, head_xy=(39, 66))
    s += b
    s.append(f'<path d="M{hx-11},{hy-3} A11.5,11.5 0 0 1 {hx+10},{hy-7} Q{hx-1},{hy-9} {hx-7},{hy-1} Q{hx-10},{hy+3} {hx-11},{hy-3} Z" fill="{INK}"/>')
    s.append(eyes(hx + 5.5, hy + 2, hx + 10, hy + 2))
    s.append(limb("M36,92 L62,99", 9, SKIN))
    s.append(hand(65, 100))
    # friend (right), mirrored
    f_ = []
    fb, fx, fy = seated(BLUE, head_xy=(39, 66))
    f_ += fb
    f_.append(f'<path d="M{fx-6},{fy-10.2} A11.5,11.5 0 0 0 {fx-10.5},{fy+4} Q{fx-4},{fy-6} {fx-6},{fy-10.2} Z" fill="{INK}"/>')
    f_.append(f'<path d="M{fx-6},{fy-10.2} q6,-4 12,-1" />')
    f_.append(eyes(fx + 5.5, fy + 2, fx + 10, fy + 2))
    f_.append(f'<path d="M{fx+3.5},{fy+7} q2.5,2.2 5,0" stroke-width="2"/>')
    # fanned cards in the raised hand
    cx, cy = 60, 84
    for a in (-22, 0, 22):
        f_.append(f'<rect x="{cx-6}" y="{cy-19}" width="12" height="17" rx="2" fill="#ffffff" stroke-width="2" transform="rotate({a} {cx} {cy})"/>')
    f_.append(limb(f"M37,91 L{cx-2},{cy+1}", 9, BLUE))
    f_.append(hand(cx, cy))
    s.append('<g transform="translate(176,0) scale(-1,1)">')
    s += f_
    s.append('</g>')
    return "\n".join(s)

SPADE = "M0,-6 C-2,-3 -6,-0.5 -6,2.5 C-6,5 -3,5.5 -1.2,3.6 L-2.4,7 H2.4 L1.2,3.6 C3,5.5 6,5 6,2.5 C6,-0.5 2,-3 0,-6 Z"
CLUB = "M0,-6.5 a3.2,3.2 0 1 1 -0.01,0 Z"

def p4b():
    s = [GROUND]
    # table, seen a little from above
    s.append(f'<path d="M72,119 V143 M154,119 V143"/>')
    s.append(f'<path d="M76,68 H150 L162,114 H64 Z" fill="{G200}"/>')
    s.append(f'<rect x="64" y="114" width="98" height="5" fill="{G300}"/>')
    # two face-up cards: K and 7
    for x, y, a, t, suit in ((80, 80, -6, "K", "spade"), (104, 81, 6, "7", "club")):
        s.append(f'<g transform="rotate({a} {x+12} {y+16})">'
                 f'<rect x="{x}" y="{y}" width="24" height="32" rx="3" fill="#ffffff" stroke-width="2"/>'
                 f'<text x="{x+12}" y="{y+18}" font-size="16" font-weight="700" fill="{INK}" stroke="none" text-anchor="middle">{t}</text>'
                 + (f'<path d="{SPADE}" transform="translate({x+12},{y+24}) scale(0.55)" fill="{INK}" stroke="none"/>' if suit == "spade" else
                    f'<g transform="translate({x+12},{y+25}) scale(0.5)" fill="{INK}" stroke="none"><circle cx="0" cy="-4" r="3.6"/><circle cx="-3.8" cy="1" r="3.6"/><circle cx="3.8" cy="1" r="3.6"/><path d="M-1.2,1 L-2.6,7 H2.6 L1.2,1 Z"/></g>')
                 + '</g>')
    # blue check
    s.append(f'<path d="M140,46 L146,52 L158,38" stroke="{ACC}" stroke-width="3"/>')
    # listener, leaning in, flat hand over the cards (stand)
    b, hx, hy = seated(SKIN, lean=5, head_xy=(46, 66))
    s += b
    s.append(f'<path d="M{hx-11},{hy-3} A11.5,11.5 0 0 1 {hx+10},{hy-7} Q{hx-1},{hy-9} {hx-7},{hy-1} Q{hx-10},{hy+3} {hx-11},{hy-3} Z" fill="{INK}"/>')
    s.append(eyes(hx + 5.5, hy + 3, hx + 10, hy + 3))
    s.append(f'<path d="M{hx+3.5},{hy+7.5} q2.5,2.2 5,0" stroke-width="2"/>')
    s.append(limb("M42,90 L88,71", 9, SKIN))
    s.append(f'<rect x="87" y="66.5" width="27" height="7" rx="3.5" fill="{G100}"/>')
    # small left-right arrow: the flat hand waves over the cards
    s.append(f'<path d="M91,57 H110 M94.5,53.5 L91,57 L94.5,60.5 M106.5,53.5 L110,57 L106.5,60.5" stroke="{MUTED}" stroke-width="2"/>')
    return "\n".join(s)

# ---------------------------------------------------------------- assemble
desc = ("Four columns, one for each way we learn, each with two everyday scenes and what that way teaches. "
        "Watching the world: a baby in a high chair drops a spoon over the side and watches it fall to the floor; "
        "later, an adult at a table sees a glass tipping off the edge and is already reaching to catch it. You learn how things behave. "
        "Copying: a child on a step stool watches a grandparent stir a pot on the stove; "
        "later, the same child, now taller and without the stool, stirs a pot alone in the same pose. You learn what to do. "
        "Trial and error: a child wobbles on a bike, with a plaster on one knee; later, the child rides smoothly. You learn what works. "
        "Instruction: across a card table a friend holding cards explains blackjack, saying get close to 21, don't go over; "
        "later, the listener plays a first hand, a king and a 7 face up, and holds a flat hand over them to stand; a blue check shows it was the right call. "
        "You learn the rules.")

headers = ["Watching the world", "Copying", "Trial and error", "Instruction"]
top_labels = ["Drop it. Watch it fall.", "Watch someone who knows", "Wobble, fall, adjust", "Hear the rules"]
bot_labels = ["Catch it before it falls", "Do the same", "Ride", "Play your first hand right"]
learned = ["how things behave", "what to do", "what works", "the rules"]

o = []
o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, -apple-system, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">')
o.append('  <title>Four ways we learn</title>')
o.append(f'  <desc>{desc.replace("&", "&amp;")}</desc>\n')
o.append(f'  <rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>\n')
o.append('  <!-- ===================== column headers ===================== -->')
o.append(f'  <g font-size="17" font-weight="600" fill="{INK}" text-anchor="middle">')
for i in range(4):
    o.append(f'    <text x="{f(CX[i])}" y="30">{headers[i]}</text>')
o.append('  </g>\n')
o.append('  <!-- ===================== panel frames ===================== -->')
o.append(f'  <g fill="{G50}" stroke="{G200}" stroke-width="1.5">')
for top in (TOP_Y, BOT_Y):
    for i in range(4):
        o.append(f'    <rect x="{XS[i]}" y="{top}" width="{PW}" height="{PH}" rx="10"/>')
o.append('  </g>\n')
o.append('  <!-- ===================== panel labels ===================== -->')
o.append(f'  <g font-size="14" fill="{INK}" text-anchor="middle">')
for i in range(4):
    o.append(f'    <text x="{f(CX[i])}" y="{LAB1_Y}">{top_labels[i]}</text>')
for i in range(4):
    o.append(f'    <text x="{f(CX[i])}" y="{LAB2_Y}">{bot_labels[i]}</text>')
o.append('  </g>\n')
o.append('  <!-- ===================== down arrows ===================== -->')
o.append(f'  <g fill="none" stroke="{MUTED}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">')
a0, a1 = LAB1_Y + 12, BOT_Y - 12
for i in range(4):
    c = CX[i]
    o.append(f'    <path d="M{f(c)},{a0} V{a1} M{f(c-5.5)},{a1-5.5} L{f(c)},{a1} L{f(c+5.5)},{a1-5.5}"/>')
o.append('  </g>')

o.append(panel(0, TOP_Y, p1a(), "1a  Watching the world: a baby drops a spoon and watches it fall"))
o.append(panel(0, BOT_Y, p1b(), "1b  Watching the world: an adult catches a tipping glass"))
o.append(panel(1, TOP_Y, p2a(), "2a  Copying: a child on a stool watches a grandparent stir a pot"))
o.append(panel(1, BOT_Y, p2b(), "2b  Copying: the same child, older, stirs the pot alone"))
o.append(panel(2, TOP_Y, p3a(), "3a  Trial and error: wobble on the bike"))
o.append(panel(2, BOT_Y, p3b(), "3b  Trial and error: ride"))
o.append(panel(3, TOP_Y, p4a(), "4a  Instruction: a friend explains blackjack"))
# bubble text sits outside the stroked group so it keeps a plain fill
bx, by, bw = XS[3] + 12, TOP_Y + 7, 118
o.append(f'  <g font-size="13" font-weight="600" fill="{INK}" text-anchor="middle">')
o.append(f'    <text x="{f(bx + bw/2)}" y="{by + 17}">Get close to 21.</text>')
o.append(f'    <text x="{f(bx + bw/2)}" y="{by + 33}">Don&#8217;t go over.</text>')
o.append('  </g>')
o.append(panel(3, BOT_Y, p4b(), "4b  Instruction: play the first hand right (king and 7, stand)"))

o.append('\n  <!-- ===================== what you learn ===================== -->')
o.append(f'  <g fill="#ffffff" stroke="{BLUE}" stroke-width="2">')
for i in range(4):
    o.append(f'    <rect x="{XS[i]}" y="{LEARN_Y}" width="{PW}" height="{LEARN_H}" rx="10"/>')
o.append('  </g>')
o.append(f'  <g text-anchor="middle">')
for i in range(4):
    o.append(f'    <text x="{f(CX[i])}" y="{LEARN_Y + 22}" font-size="13" fill="{MUTED}">You learn</text>')
    o.append(f'    <text x="{f(CX[i])}" y="{LEARN_Y + 44}" font-size="16" font-weight="700" fill="{ACC}">{learned[i]}</text>')
o.append('  </g>')
o.append('</svg>\n')

open(OUT, "w").write("\n".join(o))
print("H =", H)
