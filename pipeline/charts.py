"""Charts of all variants of the finished font -> out/alternates_*.png"""

import math
import cfg
from fontTools.ttLib import TTFont
from fontTools.pens.basePen import BasePen
from osdep import cairo, find_font

F = TTFont(cfg.TTF)
gs = F.getGlyphSet()


class P(BasePen):
    def __init__(s, g, c):
        super().__init__(g)
        s.c = c

    def _moveTo(s, p):
        s.c.move_to(*p)

    def _lineTo(s, p):
        s.c.line_to(*p)

    def _curveToOne(s, a, b, c):
        s.c.curve_to(*a, *b, *c)

    def _closePath(s):
        s.c.close_path()


def chart(chars, out, title, cols=3, size=92, nv=6, ini=False):
    chars = [c for c in chars if ("uni%04X.i0" % ord(c) if ini else "uni%04X" % ord(c)) in gs]
    if not chars:
        return
    cell = 112
    lab = 54
    bw = lab + nv * cell + 30
    rh = 132
    rows = math.ceil(len(chars) / cols)
    W = bw * cols + 20
    H = rows * rh + 84
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(s)
    c.set_source_rgb(1, 1, 1)
    c.paint()
    c.select_font_face(find_font(title, cfg.LABEL_FONT)[1])
    c.set_font_size(24)
    c.set_source_rgb(0.2, 0.2, 0.2)
    c.move_to(18, 36)
    c.show_text(title)
    k = size / 2000
    for b in range(cols):
        for v in range(nv):
            c.set_font_size(14)
            c.set_source_rgb(0.55, 0.55, 0.55)
            c.move_to(10 + b * bw + lab + v * cell + 34, 66)
            c.show_text(str(v + 1))
    for j, ch in enumerate(chars):
        b, r = j // rows, j % rows
        x0 = 10 + b * bw
        y0 = 76 + r * rh
        base = y0 + 88
        if r % 2 == 0:
            c.set_source_rgb(0.965, 0.975, 0.99)
            c.rectangle(x0, y0, bw - 20, rh)
            c.fill()
        c.set_source_rgb(0.8, 0.86, 0.93)
        c.set_line_width(1)
        c.move_to(x0 + lab - 6, base + 0.5)
        c.line_to(x0 + bw - 26, base + 0.5)
        c.stroke()
        c.set_font_size(24)
        c.set_source_rgb(0.45, 0.45, 0.45)
        c.move_to(x0 + 10, base)
        c.select_font_face(find_font(ch, cfg.LABEL_FONT)[1])
        c.show_text(ch)
        for v in range(nv):
            n = "uni%04X.i%d" % (ord(ch), v) if ini else "uni%04X" % ord(ch) + (f".v{v}" if v else "")
            n = n + ".f" if n + ".f" in gs else n
            if n not in gs:
                continue
            g = F["glyf"][n]
            X = x0 + lab + v * cell + (cell - (g.xMax - g.xMin) * k) / 2 - g.xMin * k
            c.save()
            c.translate(X, base)
            c.scale(k, -k)
            gs[n].draw(P(gs, c))
            c.set_source_rgb(*[v_ / 255 for v_ in cfg.RGB])
            c.fill()
            c.restore()
    f = cfg.path("out", out + ".png")
    s.write_to_png(f)
    print(f)


if __name__ == "__main__":
    L = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
    A = "abcdefghijklmnopqrstuvwxyz"
    chart(L.upper() + A.upper(), "alternates_capitals", "Capitals")
    chart(L + A, "alternates_lowercase", "Lowercase")
    chart("0123456789", "alternates_figures", "Figures: 12 alternates", cols=1, nv=12)
    chart(L + A, "alternates_initial", "Word-initial forms", ini=True)
    chart("()[]{}|∫№≈~%&@*γμνξθυφβσΩψπω∆∑√∞<>≤≥=≠→←⇒⇐!?+−.,’:/\\Θ", "alternates_symbols", "Symbols and Greek")
