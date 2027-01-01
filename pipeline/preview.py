"""python3 pipeline/preview.py [text file]  -> work/view/preview.png: text set with the font exactly as Word shapes it (calt/liga on)"""

import sys

import cfg
import uharfbuzz as hb
from fontTools.ttLib import TTFont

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


def shape(text, order=TTFont(cfg.TTF).getGlyphOrder()):
    """HarfBuzz shaping: [(glyph name, x, advance), ...], width"""
    font = hb.Font(hb.Face(hb.Blob.from_file_path(cfg.TTF)))
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf)
    x, out = 0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        out.append((order[info.codepoint], x, pos.x_advance))
        x += pos.x_advance
    return out, x


def render(lines, out, size=64, lh=1.12, w=1500):
    from charts import P, cairo, gs

    h, k = int(len(lines) * size * lh + size * 0.8), size / 2000
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, w, h)
    c = cairo.Context(s)
    c.set_source_rgb(1, 1, 1)
    c.paint()
    c.set_source_rgb(*[v / 255 for v in cfg.RGB])
    for i, l in enumerate(lines):
        for name, x, _ in shape(l)[0]:
            c.save()
            c.translate(30 + x * k, int(i * size * lh + size * 0.95))
            c.scale(k, -k)
            gs[name].draw(P(gs, c))
            c.fill()
            c.restore()
    s.write_to_png(out)
    print(out, (w, h))


if __name__ == "__main__":
    render(
        open(sys.argv[1], encoding="utf8").read().splitlines() if len(sys.argv) > 1 else TXT,
        cfg.path("work", "view", "preview.png"),
    )
