"""Writes Fig. 1 (OPEX overview) and Fig. 2 (experimental framework) as editable draw.io files.

Open the .drawio files in draw.io (desktop or app.diagrams.net), then File > Export as > PNG
(zoom 300 %, border 10, Light appearance).  Every element stays editable in draw.io; the small
pictures inside the panels are plain SVG drawn below, so they can be changed here and regenerated
with:  python opex/make_diagrams.py   (writes to results/paper-final/diagrams/)
"""
import base64
import math
import os
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "paper-final" / "diagrams"
from xml.sax.saxutils import escape

TEAL, TEAL_T, TEAL_M = "#0B6B76", "#E3F1F2", "#4B9BA3"
AMBER, RED, GREEN = "#E3A21A", "#D9443A", "#2E8B3A"
INK, GREY, LGREY, SIDE = "#111111", "#4B5563", "#E5E7EB", "#6B7280"
FONT = "fontFamily=Helvetica;"

PANEL = f"rounded=1;arcSize=7;html=1;fillColor=#FFFFFF;strokeColor={TEAL};strokeWidth=2.0;"
PANEL_ALT = f"rounded=1;arcSize=4;html=1;fillColor=none;strokeColor={TEAL};strokeWidth=1.6;dashed=1;dashPattern=6 3;"
HEAD = (f"rounded=1;arcSize=16;html=1;whiteSpace=wrap;fillColor={TEAL_T};strokeColor=none;{FONT}fontSize=17;"
        f"fontStyle=1;fontColor={TEAL};align=center;verticalAlign=middle;spacing=0;")
SIDEBOX = f"rounded=1;arcSize=10;html=1;fillColor=#FFFFFF;strokeColor={SIDE};strokeWidth=1.6;"
STEP = (f"rounded=1;arcSize=12;html=1;whiteSpace=wrap;fillColor=#FFFFFF;strokeColor={TEAL_M};strokeWidth=1.3;"
        f"{FONT}fontSize=13;fontColor={INK};align=center;verticalAlign=middle;spacing=3;")
EQ = (f"rounded=1;arcSize=8;html=1;whiteSpace=wrap;fillColor=#F5F7FA;strokeColor=#9CA3AF;strokeWidth=1;"
      f"{FONT}fontSize=14;fontColor={INK};align=center;verticalAlign=middle;spacing=4;")
NOTE = (f"rounded=1;arcSize=20;html=1;whiteSpace=wrap;fillColor=#FFFFFF;strokeColor=#9CA3AF;strokeWidth=1;"
        f"dashed=1;dashPattern=4 3;{FONT}fontSize=14;fontColor={GREY};align=center;verticalAlign=middle;")
ARROW = f"html=1;endArrow=block;endFill=1;endSize=6;strokeColor={INK};strokeWidth=1.8;rounded=1;"
ARROW_T = f"html=1;endArrow=block;endFill=1;endSize=6;strokeColor={TEAL};strokeWidth=1.8;rounded=1;dashed=1;dashPattern=5 3;"


def text(size, color=INK, bold=False, align="center"):
    return (f"text;html=1;whiteSpace=wrap;fillColor=none;strokeColor=none;{FONT}fontSize={size};fontColor={color};"
            f"align={align};verticalAlign=middle;fontStyle={1 if bold else 0};")


def b64(svg):
    return base64.b64encode(svg.strip().encode()).decode()


class Diagram:
    def __init__(self, name):
        self.name, self.cells, self.n = name, [], 2

    def _id(self):
        self.n += 1
        return f"n{self.n}"

    def node(self, x, y, w, h, label, style):
        cid = self._id()
        self.cells.append(f'<mxCell id="{cid}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" vertex="1" '
                          f'parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return cid

    def image(self, x, y, w, h, svg):
        st = f"shape=image;html=1;imageAspect=0;aspect=fixed;image=data:image/svg+xml,{b64(svg)};"
        return self.node(x, y, w, h, "", st)

    def edge(self, p1, p2, style=ARROW, points=()):
        cid = self._id()
        pts = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in points)
        arr = f'<Array as="points">{pts}</Array>' if points else ""
        self.cells.append(f'<mxCell id="{cid}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                          f'<mxPoint x="{p1[0]}" y="{p1[1]}" as="sourcePoint"/><mxPoint x="{p2[0]}" y="{p2[1]}" '
                          f'as="targetPoint"/>{arr}</mxGeometry></mxCell>')

    def label(self, x, y, w, h, s, size=14, color=INK, bold=True):
        return self.node(x, y, w, h, s, text(size, color, bold))

    def panel(self, x, y, w, h, title, style=PANEL, head_h=52):
        self.node(x, y, w, h, "", style)
        self.node(x + 10, y + 10, w - 20, head_h, title, HEAD)

    def write(self, path, w, h):
        xml = (f'<mxfile host="drawio"><diagram name="{self.name}" id="{self.name}">'
               f'<mxGraphModel dx="{w}" dy="{h}" grid="0" page="1" pageScale="1" pageWidth="{w}" pageHeight="{h}" '
               f'background="#FFFFFF" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
               + "".join(self.cells) + '</root></mxGraphModel></diagram></mxfile>')
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)


# ------------------------------------------------------------------ small SVG pictures
def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Helvetica, Arial, sans-serif">{body}</svg>')


def network(sparse=False):
    xs, layers = (12, 45, 78), ((15, 35, 55), (10, 35, 60), (25, 45))
    keep = {(0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 1, 0), (1, 0, 0), (1, 1, 1), (1, 2, 1)}
    lines = []
    for li in range(2):
        for a, ya in enumerate(layers[li]):
            for b, yb in enumerate(layers[li + 1]):
                on = (li, a, b) in keep
                if sparse and not on:
                    lines.append(f'<line x1="{xs[li]}" y1="{ya}" x2="{xs[li+1]}" y2="{yb}" stroke="#D1D5DB" '
                                 f'stroke-width="1" stroke-dasharray="2 2"/>')
                else:
                    lines.append(f'<line x1="{xs[li]}" y1="{ya}" x2="{xs[li+1]}" y2="{yb}" stroke="#9CA3AF" '
                                 f'stroke-width="{1.6 if sparse else 1.2}"/>')
    dots = "".join(f'<circle cx="{xs[0]}" cy="{y}" r="6" fill="{TEAL}"/>' for y in layers[0])
    dots += "".join(f'<circle cx="{xs[1]}" cy="{y}" r="6" fill="{TEAL_M}"/>' for y in layers[1])
    dots += "".join(f'<circle cx="{xs[2]}" cy="{y}" r="6" fill="#1F2937"/>' for y in layers[2])
    return svg(90, 70, "".join(lines) + dots)


def wave(x0, y0, w, amp, phase, freq, color, sw=1.8):
    pts = []
    for i in range(61):
        t = i / 60
        y = y0 - amp * (math.sin(2 * math.pi * freq * t + phase) * 0.7 + 0.3 * math.sin(2 * math.pi * 3.1 * freq * t))
        pts.append(f"{x0 + w * t:.1f},{y:.1f}")
    return f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="{sw}"/>'


def sensor_icon():
    body = (f'<rect x="20" y="8" width="50" height="34" rx="6" fill="#FFFFFF" stroke="{SIDE}" stroke-width="1.6"/>'
            + wave(25, 26, 40, 9, 0, 1.6, TEAL, 1.6)
            + f'<rect x="12" y="50" width="66" height="7" rx="3.5" fill="{LGREY}"/>'
            + f'<rect x="12" y="50" width="30" height="7" rx="3.5" fill="{TEAL_M}"/>')
    return svg(90, 60, body)


def calibration_svg():
    b = wave(5, 22, 62, 9, 0.0, 2.0, TEAL) + wave(5, 62, 62, 9, 1.3, 1.4, AMBER)
    b += f'<line x1="70" y1="22" x2="92" y2="40" stroke="{GREY}" stroke-width="1.3"/>'
    b += f'<line x1="70" y1="62" x2="92" y2="46" stroke="{GREY}" stroke-width="1.3"/>'
    b += f'<circle cx="100" cy="43" r="10" fill="#FFFFFF" stroke="{GREY}" stroke-width="1.4"/>'
    b += f'<text x="100" y="48" text-anchor="middle" font-size="13" font-style="italic" fill="{INK}">λ</text>'
    b += f'<line x1="111" y1="43" x2="122" y2="43" stroke="{GREY}" stroke-width="1.3"/>'
    blend = []
    for i in range(61):
        t = i / 60
        f1 = math.sin(2 * math.pi * 2.0 * t) * 0.7 + 0.3 * math.sin(2 * math.pi * 6.2 * t)
        f2 = math.sin(2 * math.pi * 1.4 * t + 1.3) * 0.7 + 0.3 * math.sin(2 * math.pi * 4.34 * t + 1.3)
        blend.append(f"{125 + 62 * t:.1f},{43 - 10 * (0.6 * f1 + 0.4 * f2):.1f}")
    b += f'<polyline points="{" ".join(blend)}" fill="none" stroke="#1F2937" stroke-width="1.8"/>'
    b += f'<text x="36" y="84" text-anchor="middle" font-size="11" fill="{GREY}">two windows</text>'
    b += f'<text x="156" y="84" text-anchor="middle" font-size="11" fill="{GREY}">mixup blend</text>'
    return svg(195, 90, b)


def mask_svg():
    rows, cols, c = 6, 8, 14
    kept = {(r, k) for r in range(rows) for k in range(cols) if (r * 7 + k * 5 + r * k) % 9 in (0, 4)}
    b = ""
    for r in range(rows):
        for k in range(cols):
            fill = TEAL if (r, k) in kept else "#F3F4F6"
            b += f'<rect x="{4 + k * c}" y="{4 + r * c}" width="{c - 2}" height="{c - 2}" rx="2" fill="{fill}" stroke="#D1D5DB" stroke-width="0.6"/>'
    y = 4 + rows * c + 10
    b += f'<rect x="6" y="{y}" width="10" height="10" rx="2" fill="{TEAL}"/><text x="20" y="{y + 9}" font-size="11" fill="{GREY}">kept</text>'
    b += f'<rect x="58" y="{y}" width="10" height="10" rx="2" fill="#F3F4F6" stroke="#D1D5DB" stroke-width="0.6"/><text x="72" y="{y + 9}" font-size="11" fill="{GREY}">pruned</text>'
    return svg(4 + cols * c + 4, y + 14, b)


def kl_svg():
    vals = [0.62, 0.48, 0.36, 0.22, 0.30, 0.44, 0.57]
    best = vals.index(min(vals))
    bw, gap, base, top = 20, 8, 82, 70
    b = f'<line x1="6" y1="{base}" x2="{12 + 7 * (bw + gap)}" y2="{base}" stroke="{GREY}" stroke-width="1.2"/>'
    for i, v in enumerate(vals):
        x = 12 + i * (bw + gap)
        h = v * top / max(vals)
        col = TEAL if i == best else "#C9CED6"
        b += f'<rect x="{x}" y="{base - h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>'
        b += f'<text x="{x + bw / 2}" y="{base + 14}" text-anchor="middle" font-size="11" fill="{GREY}">a{i}</text>'
    x = 12 + best * (bw + gap) + bw / 2
    yb = base - vals[best] * top / max(vals) - 16
    b += f'<circle cx="{x}" cy="{yb}" r="9" fill="{GREEN}"/>'
    b += f'<polyline points="{x - 4},{yb} {x - 1},{yb + 3.5} {x + 4.5},{yb - 3.5}" fill="none" stroke="#FFFFFF" stroke-width="2"/>'
    b += f'<text x="4" y="10" font-size="11" fill="{GREY}">output KL</text>'
    return svg(14 + 7 * (bw + gap), base + 18, b)


def person(x, y, color, cane=False):
    s = (f'<circle cx="{x}" cy="{y}" r="4.2" fill="{color}"/>'
         f'<path d="M{x - 6},{y + 21} L{x - 6},{y + 11} Q{x - 6},{y + 6} {x - 1},{y + 6} L{x + 1},{y + 6} '
         f'Q{x + 6},{y + 6} {x + 6},{y + 11} L{x + 6},{y + 21} Z" fill="{color}"/>')
    if cane:
        s += f'<path d="M{x + 10},{y + 22} L{x + 10},{y + 9} Q{x + 10},{y + 6} {x + 7},{y + 6}" fill="none" stroke="{INK}" stroke-width="1.4"/>'
    return s


def data_svg():
    b = "".join(person(14 + i * 17, 8, TEAL) for i in range(5))
    b += "".join(person(126 + i * 17, 8, AMBER, cane=(i in (1, 3))) for i in range(5))
    b += f'<text x="48" y="45" text-anchor="middle" font-size="11" fill="{GREY}">HARTH (22)</text>'
    b += f'<text x="164" y="45" text-anchor="middle" font-size="11" fill="{GREY}">HAR70+ (18)</text>'
    b += f'<rect x="10" y="54" width="200" height="40" rx="4" fill="#FFFFFF" stroke="#D1D5DB"/>'
    for i in range(1, 8):
        b += f'<line x1="{10 + i * 25}" y1="54" x2="{10 + i * 25}" y2="94" stroke="#E5E7EB" stroke-width="1"/>'
    b += wave(12, 68, 196, 7, 0, 3.0, TEAL, 1.4) + wave(12, 82, 196, 6, 1.0, 2.2, AMBER, 1.4)
    return svg(220, 98, b)


def model_svg():
    blocks = ["Conv", "Trans.", "FC", "LSTM", "Attn"]
    b = ""
    for i, t in enumerate(blocks):
        x = 4 + i * 43
        b += f'<rect x="{x}" y="22" width="34" height="40" rx="5" fill="{TEAL_T}" stroke="{TEAL}" stroke-width="1.3"/>'
        b += f'<text x="{x + 17}" y="46" text-anchor="middle" font-size="10" font-weight="bold" fill="{TEAL}">{t}</text>'
        if i < 4:
            b += (f'<line x1="{x + 35}" y1="42" x2="{x + 41}" y2="42" stroke="{INK}" stroke-width="1.3"/>'
                  f'<polygon points="{x + 42},42 {x + 38},39.5 {x + 38},44.5" fill="{INK}"/>')
    b += f'<rect x="4" y="70" width="207" height="10" rx="5" fill="{LGREY}"/>'
    b += f'<text x="108" y="12" text-anchor="middle" font-size="11" fill="{GREY}">frozen after training</text>'
    return svg(215, 84, b)


def sparsity_svg():
    b = ""
    for g, (lab, keep) in enumerate([("50 %", 0.5), ("70 %", 0.3), ("80 %", 0.2), ("90 %", 0.1)]):
        x0 = 4 + g * 53
        n = 0
        for r in range(5):
            for k in range(5):
                idx = (r * 5 + k) * 7 % 25
                on = idx < round(keep * 25)
                b += (f'<rect x="{x0 + k * 9}" y="{6 + r * 9}" width="7.5" height="7.5" rx="1" '
                      f'fill="{TEAL if on else "#F3F4F6"}" stroke="#D1D5DB" stroke-width="0.5"/>')
        b += f'<text x="{x0 + 22}" y="66" text-anchor="middle" font-size="11" fill="{GREY}">{lab}</text>'
    b += f'<text x="108" y="84" text-anchor="middle" font-size="11" fill="{GREY}">PTQ: 4 / 3 / 2 bits</text>'
    return svg(215, 90, b)


def shap_svg():
    rows, cols, c = 6, 8, 17
    b = ""
    for r in range(rows):
        for k in range(cols):
            v = math.sin(0.9 * r + 0.6 * k) * math.cos(0.4 * k - 0.3 * r)
            col = RED if v > 0 else "#2B6CB0"
            op = min(0.9, abs(v) * 1.1 + 0.08)
            b += (f'<rect x="{26 + k * c}" y="{4 + r * c}" width="{c - 2}" height="{c - 2}" rx="2" fill="{col}" '
                  f'fill-opacity="{op:.2f}"/>')
    b += (f'<text x="12" y="{4 + rows * c / 2}" text-anchor="middle" font-size="11" fill="{GREY}" '
          f'transform="rotate(-90 12 {4 + rows * c / 2})">6 channels</text>')
    b += f'<text x="{26 + cols * c / 2}" y="{4 + rows * c + 14}" text-anchor="middle" font-size="11" fill="{GREY}">8 segments × 16 samples</text>'
    return svg(26 + cols * c + 6, 4 + rows * c + 20, b)


def eval_svg():
    base, top = 78, 64
    b = f'<line x1="20" y1="{base}" x2="200" y2="{base}" stroke="{GREY}" stroke-width="1.2"/>'
    bars = [("orig.", 0.917, "#9CA3AF"), ("general", 0.89, TEAL), ("older", 0.86, AMBER)]
    for i, (lab, v, col) in enumerate(bars):
        x = 30 + i * 58
        h = v * top
        b += f'<rect x="{x}" y="{base - h:.1f}" width="30" height="{h:.1f}" fill="{col}"/>'
        b += f'<text x="{x + 15}" y="{base + 14}" text-anchor="middle" font-size="11" fill="{GREY}">{lab}</text>'
    ymin = base - 0.86 * top
    b += f'<line x1="20" y1="{ymin:.1f}" x2="200" y2="{ymin:.1f}" stroke="{INK}" stroke-width="1.3" stroke-dasharray="4 3"/>'
    b += f'<text x="200" y="{ymin - 4:.1f}" text-anchor="end" font-size="11" font-weight="bold" fill="{INK}">FA-LCI = min</text>'
    b += f'<text x="20" y="10" font-size="11" fill="{GREY}">LCI (agreement with original SHAP)</text>'
    return svg(205, base + 18, b)


OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ Fig. 1: OPEX overview
d = Diagram("fig01-opex-overview")
PY, PH = 60, 350

# input
d.node(20, 100, 150, 250, "", SIDEBOX)
d.label(25, 108, 140, 44, "TinyHAR<br>(frozen)", 17)
d.image(50, 156, 90, 70, network())
d.label(25, 228, 140, 22, "original model", 14, GREY, False)
d.image(50, 258, 90, 60, sensor_icon())
d.label(25, 318, 140, 26, "unlabelled windows", 14, GREY, False)

# A. calibration
ax, aw = 205, 230
d.panel(ax, PY, aw, PH, "A. Label-Free<br>Calibration Set")
d.image(ax + 17, PY + 85, 195, 90, calibration_svg())
d.label(ax + 10, PY + 195, aw - 20, 26, "≈ 1,960 windows", 17)
d.label(ax + 10, PY + 225, aw - 20, 60, "≤ 10 HARTH windows per<br>subject and activity (≈ 980)<br>+ mixup blends", 14, GREY, False)
d.label(ax + 10, PY + 305, aw - 20, 26, "no activity labels", 14, TEAL, True)

# B. layer-wise output-preserving pruning, inside the per-budget loop
ox, ow = 470, 420
d.node(ox, 18, ow, 404, "", PANEL_ALT)
d.label(ox + 10, 22, ow - 20, 22, "repeated for each of 7 layer budgets a<sub>0</sub> … a<sub>6</sub>", 14, TEAL, True)
bx, bw = ox + 15, ow - 30
d.panel(bx, PY, bw, PH, "B. Output-Preserving Pruning<br>(layer by layer)")
steps = ["<b>B.1</b><br>collect<br><i>X</i><sub>ℓ</sub>, <i>X̂</i><sub>ℓ</sub>",
         "<b>B.2</b><br>ridge<br>target <i>W</i><sup>*</sup><sub>ℓ</sub>",
         "<b>B.3</b><br>OBC keeps<br><i>k</i><sub>ℓ</sub> weights",
         "<b>B.4</b><br>ridge<br>repair"]
sw, sg, sy = 78, 18, PY + 72
sx0 = bx + (bw - 4 * sw - 3 * sg) / 2
for i, s in enumerate(steps):
    d.node(sx0 + i * (sw + sg), sy, sw, 62, s, STEP)
    if i < 3:
        d.edge((sx0 + i * (sw + sg) + sw, sy + 31), (sx0 + (i + 1) * (sw + sg), sy + 31))
ly = sy + 78
d.edge((sx0 + 3 * (sw + sg) + sw / 2, sy + 62), (sx0 + sw / 2, sy + 62), ARROW_T,
       points=[(sx0 + 3 * (sw + sg) + sw / 2, ly), (sx0 + sw / 2, ly)])
d.label(sx0 + 90, ly + 2, 200, 20, "next layer ℓ + 1", 13, TEAL, True)
d.image(bx + 16, PY + 190, 120, 108, mask_svg())
d.node(bx + 146, PY + 192, bw - 160, 62,
       "<i>W</i><sup>*</sup><sub>ℓ</sub> = argmin<sub><i>W</i></sub><br>‖<i>X</i><sub>ℓ</sub><i>W</i><sup>0</sup><sub>ℓ</sub>"
       " − <i>X̂</i><sub>ℓ</sub><i>W</i>‖² + λ‖<i>W</i>‖²", EQ)
d.label(bx + 146, PY + 258, bw - 160, 40, "match the original layer outputs, given the pruned model's inputs", 13, GREY, False)
d.label(bx + 10, PY + 312, bw - 20, 26, "then: final ridge refit of all layers (masks fixed)", 14, INK, True)

# C. budget selection
cx, cw = 935, 240
d.panel(cx, PY, cw, PH, "C. Budget Selection<br>by Output KL")
d.image(cx + 21, PY + 82, 198, 100, kl_svg())
d.node(cx + 15, PY + 196, cw - 30, 44,
       "<i>b</i><sup>*</sup> = argmin<sub><i>b</i></sub> KL(<i>p</i><sub>θ</sub> ‖ <i>p</i><sub>θ̃<sub><i>b</i></sub></sub>)", EQ)
d.label(cx + 10, PY + 258, cw - 20, 26, "closest outputs win", 17)
d.label(cx + 10, PY + 290, cw - 20, 44, "on the calibration set;<br>no labels, no SHAP", 14, GREY, False)

# output
qx = 1210
d.node(qx, 100, 160, 250, "", SIDEBOX)
d.label(qx + 5, 108, 150, 44, "pruned<br>TinyHAR", 17)
d.image(qx + 35, 156, 90, 70, network(sparse=True))
d.label(qx + 5, 228, 150, 40, "Setting A<br>(80 % / 90 % sparsity)", 14, GREY, False)
d.node(qx + 12, 280, 136, 56, "+ KD, 20 epochs<br>(Setting B)", NOTE)

# arrows
d.edge((170, 225), (ax, 225))
d.label(ax + aw - 2, 200, 40, 22, "<i>X̃</i>", 15)
d.edge((ax + aw, 225), (bx, 225))
d.edge((bx + bw, 225), (cx, 225))
d.label(ox + ow - 4, 200, 50, 22, "×7", 14)
d.edge((cx + cw, 225), (qx, 225))
d.label(cx + cw - 2, 200, 40, 22, "<i>b</i><sup>*</sup>", 15)
d.edge((95, 350), (bx + bw / 2, 422), points=[(95, 440), (bx + bw / 2, 440)])
d.label(220, 418, 220, 20, "original weights <i>W</i><sup>0</sup>", 14)
d.node(395, 460, 600, 30, "Not used at any step: activity labels · SHAP attributions · gradient-based training", NOTE)
d.write(OUT / "paper-fig1-opex-overview.drawio", 1390, 505)

# ------------------------------------------------------------------ Fig. 2: experimental framework
d = Diagram("fig02-experimental-framework")
W, G, X0, Y0, H = 250, 62, 20, 20, 370
panels = [
    ("A. Data &amp;<br>Subjects", data_svg(), (220, 98), "40 subjects, 6-ch. accel.",
     "50 Hz · 2.56 s windows · 7 activities<br>HAR70+: test only<br>(5 walking-aid users)"),
    ("B. Model<br>Selection", model_svg(), (215, 84), "TinyHAR (frozen)",
     "best of 5 tuned candidates<br>54,273 parameters · macro-F1 0.824"),
    ("C. Compression<br>Settings", sparsity_svg(), (215, 90), "A: one-shot · B: + KD",
     "A: magnitude, Wanda, OBC,<br>SparseGPT, OPEX<br>B: LAMP, magnitude, Park et al.,<br>OPEX + KD"),
    ("D. SHAP<br>Explanations", shap_svg(), (168, 122), "48 segment features",
     "GradientExplainer on 1,200 fixed<br>windows (30 per subject);<br>occlusion as a second explainer"),
    ("E. Fairness-Aware<br>Evaluation", eval_svg(), (205, 96), "per-subject LCI &amp; FA-LCI",
     "accuracy gaps · noise floor τ<sub>k</sub><br>one-sided Wilcoxon over 40 subjects"),
]
links = ["windows", "<i>f</i><sub>θ</sub>", "pruned<br>models", "SHAP<br>maps"]
for i, (title, pic, (pw, ph), cap, sub) in enumerate(panels):
    x = X0 + i * (W + G)
    d.panel(x, Y0, W, H, title)
    d.image(x + (W - pw) / 2, Y0 + 72 + (125 - ph) / 2, pw, ph, pic)
    d.label(x + 8, Y0 + 210, W - 16, 26, cap, 16)
    d.label(x + 8, Y0 + 238, W - 16, 74, sub, 13, GREY, False)
    if i < 4:
        d.edge((x + W, Y0 + 140), (x + W + G, Y0 + 140))
        d.label(x + W, Y0 + 96, G, 40, links[i], 12)
d.node(X0 + 10, Y0 + 322, W - 20, 34, "5 subject-wise folds", NOTE)
d.node(X0 + 3 * (W + G) + 10, Y0 + 322, W - 20, 34, "ceiling: 0.917 overall", NOTE)
d.node(X0 + 4 * (W + G) + 10, Y0 + 322, W - 20, 34, "worse-off group decides", NOTE)
d.node(X0 + 2 * (W + G) + 10, Y0 + 322, W - 20, 34, "50 / 70 / 80 / 90 % sparsity", NOTE)
d.node(X0 + 1 * (W + G) + 10, Y0 + 322, W - 20, 34, "tuned on HARTH inner validation", NOTE)
d.write(OUT / "paper-fig2-experimental-framework.drawio", 2 * X0 + 5 * W + 4 * G, Y0 + H + 20)
print("written")
