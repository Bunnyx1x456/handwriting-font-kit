"""python3 pipeline/preview.py [text file]  -> work/view/preview.png: text set with the font exactly as Word shapes it (calt/liga on)"""

import sys
import cfg
from PIL import Image, ImageDraw, ImageFont

TXT = [
    "Щастям б'єш жук їх глицю в фон й ґедзь пріч",
    "Літери з'єднуються внизу, посередині, зверху",
    "аааааа оооооо ннннннн 1111111 2222222",
    "The quick brown fox jumps over the lazy dog",
    "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789",
    "2 + 3 = 5; a² + b² = c²; x₁ ≥ 0; √144 = 12; √(x + y)",
    "( ) [ ] { } | ∫ № % & @ ≈ ~ * → ⇒ ∞ ∑ XIV, XIX",
    "α β γ δ ε θ λ μ ν ξ π ρ σ τ υ φ ψ ω Δ Σ Ω",
]


def render(lines, out, size=64, lh=1.12, w=1500):
    F = ImageFont.truetype(cfg.TTF, size, layout_engine=ImageFont.Layout.RAQM)
    im = Image.new("RGB", (w, int(len(lines) * size * lh + size * 0.8)), "white")
    d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        d.text((30, int(i * size * lh + size * 0.95)), l, font=F, fill=cfg.RGB, anchor="ls")
    im.save(out)
    print(out, im.size)


if __name__ == "__main__":
    render(
        open(sys.argv[1], encoding="utf8").read().splitlines() if len(sys.argv) > 1 else TXT,
        cfg.path("work", "view", "preview.png"),
    )
