"""Makes demo_project/: synthetic photos of capture pages. The glyphs come from a system font reduced to a skeleton, perturbed and
rendered with a pen model, uneven light, noise and perspective, so the whole pipeline can be tested without anybody's handwriting. usage: python3 demo/make_demo.py [folder] [font.ttf]
"""

import sys
import os
import shutil
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "demo_project"))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from osdep import find_font, imwrite

LETTERS = "AaЯяЇїҐґ09"
CAND = ["LiberationSerif-Italic.ttf", "DejaVuSerif-Italic.ttf", "DejaVuSans-Oblique.ttf", "timesi.ttf"]
SIGNS = ".,!?:;\"'’+=-−/<>≤≥≠≈~*%&@№√∑∞→←⇒πφθμνγσωψξυβΩ∆"


def installed(name):
    try:
        return bool(ImageFont.truetype(name, 10))
    except OSError:
        return False


FT = sys.argv[2] if len(sys.argv) > 2 else next(filter(installed, CAND), None) or find_font(LETTERS)[0]
R = np.random.RandomState(4)
P = 44
U = 31
Z = P / U
SY = ImageFont.truetype(find_font(SIGNS)[0], int(46 * Z * 2))  # P: px per square in the 'photo'
F = ImageFont.truetype(FT, int(62 * Z * 2))


def shape(ch, f):
    b = f.getbbox(ch, anchor="ls")
    w, h = b[2] - b[0] + 40, b[3] - b[1] + 40
    im = Image.new("L", (w, h))
    ImageDraw.Draw(im).text((20 - b[0], 20 - b[1]), ch, font=f, fill=255, anchor="ls")
    m = np.asarray(im) > 127
    big = cv2.connectedComponents(m.astype(np.uint8))[0]
    sk = skeletonize(m)
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    dots = np.zeros_like(m)
    n, l, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    for k in range(1, n):
        if max(st[k, 2:4]) < 0.2 * f.size:
            cv2.circle(im2 := dots.astype(np.uint8), tuple(int(v) for v in ce[k]), 3, 1, -1)
            dots |= im2 > 0
    return (sk | dots), (20 - b[0], 20 - b[1])


def cursive(ch, f):
    """Letters a quick hand writes in one stroke, unlike the printed italic: у, y, д, з with a long tail, ґ with its foot to the left,
    б with the tail from the right side of its bowl, р open at the bottom like п"""
    s, (ox, oy) = shape({"у": "и", "y": "u", "д": "а"}.get(ch, ch), f)
    n = int(f.size)
    s = np.pad(s, n)
    ox, oy = ox + n, oy + n
    u = -f.getbbox("x", anchor="ls")[1] / 23  # px in 1/23 of the height of x
    ys, xs = np.where(s)
    Y = (oy - ys) / u
    X = (xs - ox) / u - 0.3 * Y  # upright
    if ch == "ґ":
        keep = Y > 99
        foot, bar = [(-5.5, 2.6), (-4, 0.6), (-2, 0.4), (-0.8, 2.5), (0.2, 7), (1.5, 23.5)], [(1.5, 23.5), (3, 19.6), (7, 19), (12, 19.6), (13, 26)]
        new = [foot, bar]
    elif ch == "б":
        keep = Y > 99
        a = np.radians(np.arange(40, 371, 15))
        bowl = np.stack([8 + 7.6 * np.cos(a), 11 + 11 * np.sin(a)], 1)
        tail = [(15, 15.5), (13.4, 19.6), (10.8, 23.4), (8, 26.8), (6.2, 30), (6.3, 33), (8.6, 35.2), (12.4, 36), (16.8, 35.6), (21.2, 34.5)]
        new = [[*bowl, *tail]]
    elif ch == "р":
        keep = Y > 99
        arch = [(0, 5), (0.5, 10), (2.3, 16), (5, 20.6), (8, 22.3), (10.6, 20.8), (11.3, 17), (11.2, 11), (11.2, 5), (12.2, 1.4), (14.4, 0.3), (17, 3)]
        new = [[(0, 24), (0, -14.5)], arch]
    else:
        y = 6 if ch == "з" else 4
        a = X[abs(Y - y - 3) < 1.5].max()
        keep = Y > y if ch == "з" else (Y > y) & ((X < a + 1.5) | (Y > 14)) | (X < a - 2.5)
        new = [[(a, y + 2), (a, y - 1), (a - 0.3, -4), (a - 0.6, -10), (a - 2, -13), (a - 4.5, -13.6), (a - 6.5, -12)]]
    s[:] = False
    s[ys[keep], xs[keep]] = True
    g = s.astype(np.uint8)
    for q in new:
        q = np.array(q, float)
        t = np.linspace(0, len(q) - 1, 300)
        v = np.stack([np.interp(t, np.arange(len(q)), q[:, i]) for i in (0, 1)], 1)
        v = np.stack([np.convolve(np.pad(v[:, i], 20, "edge"), np.ones(41) / 41, "valid") for i in (0, 1)], 1)
        cv2.polylines(g, [np.int32(np.stack([ox + (v[:, 0] + 0.3 * v[:, 1]) * u, oy - v[:, 1] * u], 1))], False, 1)
    return g > 0, (ox, oy)


_C = {}


def stamp(A, ch, x, y, f, k=1.0):
    """draw ch with its writing line at y (px of the photo), shaken"""
    if (ch, id(f)) not in _C:
        _C[ch, id(f)] = (cursive if ch in "уyдзґбр" else shape)(ch, f)
    s, (ox, oy) = _C[ch, id(f)]
    h, w = s.shape
    a = R.uniform(-0.03, 0.03)
    sx, sy = 0.5 * k * R.uniform(0.95, 1.05), 0.5 * k * R.uniform(0.95, 1.05)
    sh = R.uniform(-0.05, 0.05)
    W = np.float32([[sx, sh, 60 - ox * sx - oy * sh], [a, sy, 140 - ox * a - oy * sy]])
    n = lambda: cv2.GaussianBlur(R.normal(0, 1, (260, 320)).astype(np.float32), (0, 0), 12) * 13 * Z / 1.4
    ys, xs = np.where(s)
    X = W[0, 0] * xs + W[0, 1] * ys + W[0, 2]
    Y = W[1, 0] * xs + W[1, 1] * ys + W[1, 2]
    nx, ny = n(), n()
    ii = np.clip(Y.astype(int), 0, 259), np.clip(X.astype(int), 0, 319)
    X = X + nx[ii]
    Y = Y + ny[ii]
    g = np.zeros((260 * 4, 320 * 4), np.uint8)
    for u, v in zip((X * 4).astype(int), (Y * 4).astype(int)):
        cv2.circle(g, (int(u), int(v)), int(1.15 * Z * 4), 255, -1)
    g = cv2.resize(g, (320, 260), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x0, y0 = int(x) - 60, int(y) - 140
    X0, Y0 = max(0, x0), max(0, y0)
    X1, Y1 = min(A.shape[1], x0 + 320), min(A.shape[0], y0 + 260)
    if X1 > X0 and Y1 > Y0:
        A[Y0:Y1, X0:X1] = np.maximum(A[Y0:Y1, X0:X1], g[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0])
    return (f.getlength(ch)) * 0.5 * k


def paper(nx, ny):
    im = np.full((ny * P, nx * P, 3), (243, 246, 248), np.float32)
    for v in range(0, nx * P, P):
        im[:, v : v + 2] = (222, 190, 150)
    for v in range(0, ny * P, P):
        im[v : v + 2] = (222, 190, 150)
    return im


def photo(im, A, fn, persp=False):
    A = np.clip(A * R.uniform(0.9, 1.0, 1), 0, 1)[..., None] * 0.86
    im = im * (1 - A) + np.array((120, 50, 38)) * A
    h, w = A.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    im = im * (1 - 0.16 * xx / w - 0.08 * yy / h)[..., None] + R.normal(0, 2.2, im.shape)
    C = None
    if persp:
        m = int(0.03 * w)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[m * 2, m], [w - m, m * 2], [w - m * 2, h - m], [m, h - m * 2]])
        M = cv2.getPerspectiveTransform(src, dst)
        im = cv2.warpPerspective(im, M, (w, h), borderValue=(90, 110, 120))
        q = np.float32([[P, P], [w - P, P], [w - P, h - P], [P, h - P]]).reshape(-1, 1, 2)
        C = [(round(float(a), 1), round(float(b), 1)) for a, b in cv2.perspectiveTransform(q, M)[:, 0]]
    imwrite(os.path.join(OUT, "photos", fn), np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return C


shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT + "/photos")
PG = {}
ROWS = []
BR = []
uk = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
la = "abcdefghijklmnopqrstuvwxyz"
J = [
    ("A", uk, 7, 2, F),
    ("B", uk.upper(), 6, 3, F),
    ("C", la, 7, 2, F),
    ("D", la.upper(), 6, 3, F),
    ("E", "0123456789", 12, 2, F),
    ("G", SIGNS, 7, 3, SY),
]
for pg, chs, n, step, f in J:
    nx = int(n * (3 if step == 3 else 2.4)) + 4
    ny = len(chs) * step + 3
    im = paper(nx, ny)
    A = np.zeros(im.shape[:2], np.float32)
    per = pg == "B"
    for r, c in enumerate(chs):
        y = (r * step + step + 0.5) * P - (P * 0.5)
        for k in range(n):
            stamp(A, c, (1.6 + k * (3 if step == 3 else 2.4)) * P + R.uniform(-3, 3), y + R.uniform(-1.5, 1.5), f)
        o = (U, U) if per else (0, 0)
        b = y / Z
        b0, b1 = (b - (66 if step == 3 else 44), b + (24 if step == 3 else 17))
        m0 = 0
        ROWS.append(
            f"dict(pg='{pg}', ch={c!r}, y=({b0+m0:.0f},{b1+m0:.0f}), gap={8 if c in 'ї!?:;=№%≈≤≥≠⇒∞\"ЇЁ' else 3}{', base=%d'%round(b) if c.isalpha() and f is F and c.islower() else ''})"
        )
    C = photo(im, A, pg + ".jpg", per)
    PG[pg] = f"dict(file='{pg}.jpg'" + (f", corners={C}, squares=({nx-2},{ny-2}), margin=1." if per else "") + ")"
# brackets: pairs, 2 to 10 squares high
os.environ["FONT_PROJECT"] = OUT
import drawn

nx = 30
H = [2, 3, 4, 6, 8, 10]
rows = [(s, h) for s in ("()", "[]", "{}") for h in H] + [("|", 2), ("|", 4), ("|", 8), ("∫", 3)]
ny = sum(h + 1 for s, h in rows) + 2
im = paper(nx, ny)
A = np.zeros(im.shape[:2], np.float32)
y = P
sd = 0
import brk

for s, h in rows:
    x = 1.5 * P
    while x < (nx - 3) * P:
        for c in s:
            sd += 1
            L = drawn.shape(c, h * U * 0.96, sd) if c != "∫" else brk.drawn_lines(c, sd, h * U * 0.96)
            X = np.concatenate(L)
            g = np.zeros((A.shape[0] * 2, A.shape[1] * 2), np.uint8)
            for q in L:
                cv2.polylines(
                    g,
                    [
                        np.round(
                            np.stack(
                                [
                                    (
                                        x
                                        + (
                                            q[:, 0]
                                            - X[:, 0].min()
                                            + 0.45 * (q[:, 1] - X[:, 1].min()) * (0.15 if h > 4 else 0.3)
                                        )
                                        * Z
                                    )
                                    * 2,
                                    (y + (X[:, 1].max() - q[:, 1]) * Z) * 2,
                                ],
                                1,
                            )
                        ).astype(np.int32)
                    ],
                    False,
                    255,
                    int(2.3 * Z * 2),
                    cv2.LINE_AA,
                )
            A = np.maximum(A, cv2.resize(g, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA) / 255.0)
            x += (3.4 if h < 6 else 4.4) * P
    BR.append(f"({s!r},{h},'H',{(y-P*.3)/Z:.0f},{(y+(h+.3)*P)/Z:.0f},8,{nx*U-8})")
    y += (h + 1) * P
photo(im, A, "H.jpg")
PG["H"] = "dict(file='H.jpg')"
open(OUT + "/settings.py", "w", encoding="utf8").write(
    "FAMILY='Demo Hand'; MATH='Demo Math'; AUTHOR='demo'; VERSION='1.0'; SLANT=.30\n"
)
open(OUT + "/layout.py", "w", encoding="utf8").write(
    "PAGES={"
    + ",\n".join(f"{k!r}:{v}" for k, v in PG.items())
    + "}\nROWS=[\n"
    + ",\n".join(ROWS)
    + "]\nBRACKETS=[\n"
    + ",\n".join(BR)
    + "]\n"
)
open(OUT + "/selection.py", "w").write("")
print("demo project:", OUT, "font", FT)
print("now:")
if os.name == "nt":
    print(f'  $env:FONT_PROJECT = "{OUT}"\n  python pipeline/build.py')
else:
    print(f"  FONT_PROJECT='{OUT}' python3 pipeline/build.py")
