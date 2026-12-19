"""Generate the original architecture diagram (SVG) used on the project page."""
from __future__ import annotations

import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "project_page" / "assets" / "img" / "architecture.svg"
OUT.parent.mkdir(parents=True, exist_ok=True)

W, H = 1160, 660
parts = []
parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Differential Transformer architecture diagram">')
parts.append('''
<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#7a869c"/>
  </marker>
  <marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#2563eb"/>
  </marker>
  <marker id="arrow-green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#059669"/>
  </marker>
  <style>
    .t { font-family: Inter, "Segoe UI", Arial, sans-serif; fill: #0b1220; }
    .m { font-family: Inter, "Segoe UI", Arial, sans-serif; fill: #5a6478; }
    .tiny { font-family: Inter, "Segoe UI", Arial, sans-serif; fill: #7a8498; }
    .mono { font-family: "JetBrains Mono", Consolas, monospace; }
  </style>
</defs>
''')

# ---------- helpers ----------
def rect(x, y, w, h, fill="#ffffff", stroke="#d8e0ef", rx=14, dash=None, sw=1.2, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d}/>')

def text(x, y, s, cls="t", size=13, weight="500", fill=None, anchor="start", letter=None, style=None):
    attrs = [f'x="{x}"', f'y="{y}"', f'class="{cls}"', f'font-size="{size}"', f'font-weight="{weight}"', f'text-anchor="{anchor}"']
    if fill: attrs.append(f'fill="{fill}"')
    if letter: attrs.append(f'letter-spacing="{letter}"')
    if style: attrs.append(f'style="{style}"')
    parts.append(f'<text {" ".join(attrs)}>{s}</text>')

def line(x1, y1, x2, y2, stroke="#7a869c", sw=1.5, marker="arrow", dash=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d}{m} stroke-linecap="round"/>')

def path(d, stroke="#7a869c", sw=1.5, marker="arrow", dash=None, opacity=1.0):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    parts.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{ds}{m} stroke-linecap="round" stroke-linejoin="round"/>')

def box(x, y, w, h, title, sub="", fill="#ffffff", stroke="#d8e0ef", title_fill="#0b1220", title_size=13, sub_size=10.5, rx=13):
    rect(x, y, w, h, fill=fill, stroke=stroke, rx=rx)
    if sub:
        text(x + w/2, y + h/2 - 2, title, size=title_size, weight="700", fill=title_fill, anchor="middle")
        text(x + w/2, y + h/2 + 14, sub, size=sub_size, weight="500", fill="#667085", anchor="middle")
    else:
        text(x + w/2, y + h/2 + 5, title, size=title_size, weight="700", fill=title_fill, anchor="middle")

def heat_tile(x, y, size, n=5, seed=1, kind="blue"):
    rnd = random.Random(seed)
    cell = size / n
    gap = 1.2
    for r in range(n):
        for c in range(n):
            v = rnd.random()
            if kind == "blue":
                # light to strong blue
                rcol = int(235 - 140*v); gcol = int(244 - 80*v); bcol = int(255 - 18*v)
            else:
                rcol = 255; gcol = int(246 - 92*v); bcol = int(238 - 160*v)
            parts.append(f'<rect x="{x + c*cell:.2f}" y="{y + r*cell:.2f}" width="{cell-gap:.2f}" height="{cell-gap:.2f}" rx="1.4" fill="rgb({rcol},{gcol},{bcol})"/>')

# ---------- header ----------
text(30, 28, "OVERVIEW", cls="tiny", size=10.5, weight="800", letter="2.2")
text(30, 50, "The macro architecture stays a decoder-only Transformer.", cls="t", size=16, weight="700")
text(30, 68, "The change is inside the attention block.", cls="m", size=12.5)

# overview boxes
y0 = 88
h0 = 46
box(30, y0, 98, h0, "Tokens", "x₁ … xₙ", fill="#f8fafc", stroke="#dbe3ef", title_size=12.5, sub_size=9.5)
box(168, y0, 132, h0, "Embedding", "token + position", fill="#f8fafc", stroke="#dbe3ef", title_size=12.5, sub_size=9.5)
box(350, y0, 246, h0, "N × Diff Transformer", "attention + SwiGLU FFN", fill="#eff6ff", stroke="#93c5fd", title_fill="#1d4ed8", title_size=12.5, sub_size=9.5)
box(646, y0, 146, h0, "Final RMSNorm", "", fill="#f8fafc", stroke="#dbe3ef", title_size=12.5)
box(832, y0, 122, h0, "LM head", "", fill="#f8fafc", stroke="#dbe3ef", title_size=12.5)
box(994, y0, 118, h0, "logits", "", fill="#f8fafc", stroke="#dbe3ef", title_size=12.5)
for x1, x2 in [(128, 164), (300, 346), (596, 642), (792, 828), (954, 990)]:
    line(x1, y0 + h0/2, x2, y0 + h0/2, stroke="#9aa6b8", sw=1.4, marker="arrow")

# ---------- expanded layer ----------
rect(18, 140, 1124, 502, fill="#fbfcff", stroke="#d9e2f0", dash="2 0", rx=18)
text(40, 170, "INSIDE ONE LAYER", cls="tiny", size=10.5, weight="800", letter="2.2")
text(40, 191, "Differential attention sub-layer (pre-RMSNorm residual layout)", cls="t", size=15, weight="700")

# input / projections
box(40, 300, 66, 46, "X", "", fill="#f8fafc", stroke="#dbe3ef", title_size=14)
box(130, 300, 116, 46, "pre-RMSNorm", "", fill="#f8fafc", stroke="#dbe3ef", title_size=12.5)
line(106, 323, 126, 323, stroke="#9aa6b8", sw=1.4)
# branch
line(252, 323, 266, 323, stroke="#9aa6b8", sw=1.4, marker=None)
line(258, 237, 258, 409, stroke="#9aa6b8", sw=1.4, marker=None)
for yy in (237, 323, 409):
    line(258, yy, 276, yy, stroke="#9aa6b8", sw=1.4)
# projection boxes
box(280, 211, 180, 52, "Q₁ / Q₂", "X W_Q  ·  two sub-heads", fill="#eff6ff", stroke="#bfdbfe", title_fill="#1d4ed8", title_size=13, sub_size=9.5)
box(280, 297, 180, 52, "K₁ / K₂", "X W_K  ·  two sub-heads", fill="#eff6ff", stroke="#bfdbfe", title_fill="#1d4ed8", title_size=13, sub_size=9.5)
box(280, 383, 180, 52, "V", "X W_V  ·  width 2d", fill="#fff7ed", stroke="#fed7aa", title_fill="#c2410c", title_size=13, sub_size=9.5)

# arrows Q/K -> two maps box
line(460, 237, 516, 235, stroke="#93c5fd", sw=1.3, marker="arrow-blue")
line(460, 323, 516, 310, stroke="#fdba74", sw=1.3, marker="arrow")
line(460, 409, 736, 409, stroke="#fdba74", sw=1.3, marker=None)
path("M 736 409 L 736 354 L 786 354", stroke="#fdba74", sw=1.3, marker="arrow")

# two maps box
box(520, 185, 230, 165, "", "", fill="#ffffff", stroke="#dbe3ef", rx=15)
text(540, 208, "two softmax maps", cls="t", size=12.5, weight="750")
text(540, 238, "A₁ = softmax(Q₁K₁ᵀ/√d)", cls="t", size=10.5, weight="550", fill="#1d4ed8")
text(540, 318, "A₂ = softmax(Q₂K₂ᵀ/√d)", cls="t", size=10.5, weight="550", fill="#c2410c")
heat_tile(654, 214, 46, n=5, seed=3, kind="blue")
heat_tile(654, 294, 46, n=5, seed=7, kind="orange")

# subtraction box
box(790, 210, 172, 96, "", "", fill="#ecfdf5", stroke="#a7f3d0", rx=15)
text(876, 236, "A₁ − λ A₂", cls="t", size=14, weight="750", fill="#047857", anchor="middle")
text(876, 258, "λ = exp(λq1·λk1)", cls="mono", size=8.8, weight="500", fill="#047857", anchor="middle")
text(876, 272, "  − exp(λq2·λk2) + λinit", cls="mono", size=8.8, weight="500", fill="#047857", anchor="middle")
text(876, 292, "learnable, shared by all heads", cls="tiny", size=8.8, anchor="middle")
line(750, 262, 786, 255, stroke="#6ee7b7", sw=1.4, marker="arrow-green")

# tensor mixing
box(790, 330, 172, 48, "⊗ V", "value width 2d", fill="#ffffff", stroke="#dbe3ef", title_size=13, sub_size=9.5)
line(876, 306, 876, 326, stroke="#6ee7b7", sw=1.4, marker="arrow-green")
box(790, 398, 172, 44, "head-wise RMSNorm", "", fill="#ffffff", stroke="#dbe3ef", title_size=12)
box(790, 458, 172, 44, "× (1 − λinit)", "", fill="#ffffff", stroke="#dbe3ef", title_size=12)
box(790, 518, 172, 44, "Concat → W_O", "", fill="#ffffff", stroke="#dbe3ef", title_size=12)
for a, b in [(378, 394), (442, 454), (502, 514)]:
    line(876, a, 876, b - 2, stroke="#9aa6b8", sw=1.4)
text(876, 592, "→ + residual", cls="m", size=11, weight="600", anchor="middle")
text(876, 608, "→ SwiGLU FFN → + residual", cls="tiny", size=9.5, anchor="middle")

# bottom note left
rect(40, 474, 430, 112, fill="#ffffff", stroke="#e5ebf5", rx=14)
text(58, 498, "Why half the heads?", cls="t", size=12.5, weight="750")
text(58, 519, "Baseline: 2h heads, one map each.", cls="m", size=10.5)
text(58, 537, "Diff: h heads, two maps per head.", cls="m", size=10.5)
text(58, 555, "h differential heads ↔ 2h sub-heads; V is width 2d.", cls="m", size=10.5)
text(58, 573, "Parameters and FLOPs stay matched.", cls="m", size=10.5)

text(40, 620, "Maps are illustrative; the actual training uses RMSNorm, RoPE, no bias, causal masks and SwiGLU.", cls="tiny", size=9.5)

parts.append('</svg>')
OUT.write_text("\n".join(parts), encoding="utf-8")
print("wrote", OUT)
