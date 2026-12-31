"""Illustrations for the README -> docs/img/: stages of the pipeline and shaping with contextual forms.

usage: python3 pipeline/figures.py [letter]      (run it after build.py)
"""

import os
import sys

import cairocffi as cairo
import cv2
import numpy as np
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from PIL import Image

import cfg
from desk import S, fld
from glyphs import SAM, SEL

OUT = os.path.join(cfg.KIT, "docs", "img")
INK, MUTED, LINE = (0.12, 0.14, 0.19), (0.42, 0.45, 0.50), (0.88, 0.89, 0.91)
ACCENT, SECOND = (0.10, 0.36, 0.72), (0.80, 0.33, 0.10)
FONT = TTFont(cfg.TTF)
GLYPHS = FONT.getGlyphSet()


class CairoPen(BasePen):
    def __init__(self, ctx):
        super().__init__(GLYPHS)
        self.ctx = ctx

    def _moveTo(self, p):
        self.ctx.move_to(*p)

    def _lineTo(self, p):
        self.ctx.line_to(*p)

    def _curveToOne(self, a, b, c):
        self.ctx.curve_to(*a, *b, *c)

    def _closePath(self):
        self.ctx.close_path()


def canvas(w, h):
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, w, h)
    ctx = cairo.Context(surface)
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    return surface, ctx


def label(ctx, text, x, y, size=17, color=MUTED, center=False):
    ctx.select_font_face("DejaVu Sans")
    ctx.set_font_size(size)
    ctx.set_source_rgb(*color)
    ctx.move_to(x - ctx.text_extents(text)[4] / 2 if center else x, y)
    ctx.show_text(text)


def glyph(ctx, name, x, y, scale, color=INK, stroke=None):
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(scale, -scale)
    GLYPHS[name].draw(CairoPen(ctx))
    ctx.set_source_rgb(*color)
    if stroke:
        ctx.set_line_width(stroke / scale)
        ctx.stroke()
    else:
        ctx.fill()
    ctx.restore()


def shape(text):
    """HarfBuzz shaping: [(glyph name, x, advance), ...]"""
    font = hb.Font(hb.Face(hb.Blob.from_file_path(cfg.TTF)))
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf)
    names, x, out = FONT.getGlyphOrder(), 0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        out.append((names[info.codepoint], x, pos.x_advance))
        x += pos.x_advance
    return out, x


def paste(ctx, rgb, x, y, w, h):
    f = cfg.path("work", "panel.png")
    Image.fromarray(rgb).resize((w, h), Image.LANCZOS).save(f)
    ctx.set_source_surface(cairo.ImageSurface.create_from_png(f), x, y)
    ctx.paint()


def stages(letter):
    i = next(k for k in SEL[letter] if not isinstance(k, str))
    s, side, gap = SAM[i], 300, 34
    names = ["1  photo", "2  ink density", "3  de-slanted sample", "4  quadratic outline", "5  joined in context"]
    surface, ctx = canvas(5 * side + 4 * gap + 40, side + 70)
    # position of the sample on its page, 31 units per grid cell
    q, photo = fld(s["pg"]), cv2.cvtColor(cv2.imread(cfg.path("work", "pg", s["pg"] + ".png")), cv2.COLOR_BGR2RGB)
    r = next(r for r in cfg.layout()["ROWS"] if r["pg"] == s["pg"] and r["ch"] == letter)
    half, cx, cy = 38, int(s["x"]), int(np.mean(r["y"]))
    x0, y0 = max(0, cx - half), max(0, cy - half)
    box = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
    mask = cv2.copyMakeBorder((s["mask"] * 255).astype(np.uint8), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=0)
    n = max(mask.shape)
    square = np.zeros((n, n), np.uint8)
    oy, ox = (n - mask.shape[0]) // 2, (n - mask.shape[1]) // 2
    square[oy : oy + mask.shape[0], ox : ox + mask.shape[1]] = mask
    density = (255 * np.exp(-q[box] * 1.8)).astype(np.uint8)
    for k, img in enumerate(
        (photo[box], cv2.cvtColor(density, cv2.COLOR_GRAY2RGB), cv2.cvtColor(255 - square, cv2.COLOR_GRAY2RGB))
    ):
        paste(ctx, np.ascontiguousarray(img), 20 + k * (side + gap), 10, side, side)
    # outline with its control points
    name = "uni%04X" % ord(letter)
    g = FONT["glyf"][name]
    scale = 0.74 * side / max(g.yMax - g.yMin, g.xMax - g.xMin)
    x = 20 + 3 * (side + gap) + (side - (g.xMax + g.xMin) * scale) / 2
    y = 10 + side / 2 + (g.yMax + g.yMin) * scale / 2
    glyph(ctx, name, x, y, scale, (0.86, 0.89, 0.94))
    glyph(ctx, name, x, y, scale, ACCENT, 1.4)
    for (px, py), on in zip(g.coordinates, g.flags):
        ctx.arc(x + px * scale, y - py * scale, 2.2, 0, 7)
        ctx.set_source_rgb(*(SECOND if on & 1 else ACCENT))
        ctx.fill()
    run, width = shape("м" + letter + "н")
    scale = 0.84 * side / width
    for j, (n_, gx, _) in enumerate(run):
        glyph(ctx, n_, 20 + 4 * (side + gap) + 0.06 * side + gx * scale, 10 + side * 0.62, scale, (INK, ACCENT, INK)[j])
    for k, text in enumerate(names):
        X = 20 + k * (side + gap)
        ctx.rectangle(X + 0.5, 10.5, side - 1, side - 1)
        ctx.set_source_rgb(*LINE)
        ctx.set_line_width(1)
        ctx.stroke()
        label(ctx, text, X, side + 42)
    surface.write_to_png(os.path.join(OUT, "pipeline.png"))


def alternates():
    rows = [
        ("аааааа", "one letter, repeated"),
        ("комова", "exit strokes follow the next letter"),
        ("111111", "figures"),
    ]
    surface, ctx = canvas(1640, 590)
    for i, (text, note) in enumerate(rows):
        run, width = shape(text)
        base, scale = 120 + i * 190, 0.082
        label(ctx, note, 24, base + 62, 16)
        for j, (name, x, adv) in enumerate(run):
            glyph(ctx, name, 24 + x * scale, base, scale, (INK, ACCENT)[j % 2])
        for j, (name, x, adv) in enumerate(run):
            label(
                ctx, name.replace("uni", "u"), 880 + (j % 3) * 250, base - 62 + (j // 3) * 40, 17, (INK, ACCENT)[j % 2]
            )
    surface.write_to_png(os.path.join(OUT, "alternates.png"))


def copies():
    """text preview and formulas made by preview.py and check.py"""
    for name in ("preview", "formulas"):
        f = cfg.path("work", "view", name + ".png")
        if os.path.exists(f):
            im = np.asarray(Image.open(f).convert("RGB"))
            ys, xs = np.where(im.min(2) < 250)
            im = im[max(0, ys.min() - 24) : ys.max() + 24, max(0, xs.min() - 24) : xs.max() + 24]
            Image.fromarray(im).quantize(64).save(os.path.join(OUT, name + ".png"), optimize=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    stages(sys.argv[1] if len(sys.argv) > 1 else "а")
    alternates()
    copies()
    print(OUT, sorted(os.listdir(OUT)))
