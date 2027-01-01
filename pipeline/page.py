"""Photo -> ink density without the printed grid, 31 px per 5 mm square (work/pg/<page>.npy) + a ruler picture to read coordinates from.
usage: python3 pipeline/page.py [page ...]
layout.PAGES = {'A': dict(file='a.jpg', pitch=None, corners=None, squares=None, mode='green', rot=0)}
  pitch    size of a square in the photo, px (None = measured)
  corners  4 crossings of the grid in the photo [(x,y) left-top, right-top, right-bottom, left-bottom] with squares=(nx,ny) between them: removes perspective
  mode     'green': blue/violet ink on a light-blue grid (best). 'filter': the grid is as dark as the ink or of the same colour
"""

import sys
import cfg
import cv2
import numpy as np
from osdep import imwrite
from PIL import Image, ImageOps
from scipy.ndimage import percentile_filter

U = 31


def read(f):
    im = ImageOps.exif_transpose(Image.open(cfg.path("photos", f))).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def pitch(im):
    """size of a square: autocorrelation of local strips in both directions; peaks at 1, 2, 3 periods and hollows between them"""
    r = im[..., 2].astype(np.float32)
    k = max(1.0, max(r.shape) / 3600)
    r = cv2.resize(r, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else r
    s = np.clip(r - cv2.GaussianBlur(r, (0, 0), 8), -25, 10)
    h, w = s.shape
    s = s[h // 20 : -(h // 20), w // 20 : -(w // 20)]
    P = []
    for ax in (0, 1):
        N = s.shape[1 - ax]
        AC = np.zeros(N)
        A = []
        for a in range(0, s.shape[ax] - 60, 60):
            t = -(s[a : a + 60].mean(0) if ax == 0 else s[:, a : a + 60].mean(1))
            t = t - cv2.GaussianBlur(t[None], (0, 0), 15)[0]
            ac = np.correlate(t, t, "full")[N - 1 :]
            ac = ac / (ac[0] + 1e-6)
            A.append(ac)
        AC = np.median(A, 0)
        AC = cv2.GaussianBlur(AC[None], (0, 0), 1.0)[0]
        top = min(200, N // 4)
        val = [
            (
                np.min([AC[int(round(i * m))] for m in (1, 2, 3) if i * m < N - 1])
                - np.mean([AC[int(round(i * (m - 0.5)))] for m in (1, 2, 3) if i * (m - 0.5) < N - 1]),
                i,
            )
            for i in np.arange(12, top, 0.5)
        ]
        i = max(val)[1]
        near = lambda v: max(AC[max(0, int(round(v)) - 1) : int(round(v)) + 2])
        for z in (5, 3, 2):  # a multiple of the square was found: the true one has a peak of its own
            if i / z >= 12 and near(i / z) > 0.5 * near(i):
                i = i / z
                break
        m = max(1, min(8, int((N - 4) // i) - 1))
        j = int(round(i * m))
        q = AC[j - m - 1 : j + m + 2]
        P.append(((j - m - 1 + int(np.argmax(q))) / m, max(val)[0]))
    a, b = P[0], P[1]
    return (
        float((a[0] + b[0]) / 2 if abs(a[0] - b[0]) < 0.12 * a[0] else max(P, key=lambda q: q[1])[0]) * k
    )  # squares are square: if the directions disagree, trust the clearer one


def ink(im, mode="green"):
    o = []
    for c in ((1,) if mode == "green" else (2,)):
        g = im[..., c]
        bg = cv2.medianBlur(cv2.dilate(g, np.ones((9, 9))), 41).astype(np.float32)
        bg = np.maximum(cv2.GaussianBlur(bg, (0, 0), 6), 30)
        o.append(-np.log(np.clip(g / bg, 0.02, 1)).astype(np.float32))
    q = o[0]
    if mode == "green":
        return np.clip(q - 0.08, 0, 1.6).astype(np.float32)
    q = q - percentile_filter(q, 45, size=(1, 45))
    v = percentile_filter(q, 45, size=(45, 1))
    return np.clip(q - np.clip(v, 0, None), 0, 1.6).astype(np.float32)


def slant(q):
    sm = (q > 0.35).astype(np.uint8) * 255
    B = []
    for s in np.arange(-0.3, 0.95, 0.05):
        H = 0
        for y in range(60, q.shape[0] - 60, 60):
            st = sm[y : y + 40]
            H += (
                cv2.warpAffine(st, np.float32([[1, s, -s * 20], [0, 1, 0]]), (st.shape[1], 40)).sum(0).astype(float)
                ** 2
            ).sum()
        B.append((H, round(float(s), 2)))
    return max(B)[1]


def prepare(k, d):
    im = read(d["file"])
    if d.get("rot"):
        im = np.ascontiguousarray(np.rot90(im, -d["rot"] // 90))
    if d.get("corners"):
        nx, ny = d["squares"]
        M_ = d.get("margin", 1.0)
        src = np.float32(d["corners"])
        dst = np.float32([[0, 0], [nx, 0], [nx, ny], [0, ny]]) * U + M_ * U
        W, H = int((nx + 2 * M_) * U), int((ny + 2 * M_) * U)
        big = 2
        im = cv2.warpPerspective(
            im, cv2.getPerspectiveTransform(src, dst * big), (W * big, H * big), flags=cv2.INTER_AREA
        )
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        p = U
    else:
        p = d.get("pitch") or pitch(im)
        assert p, "the grid was not found: give pitch or corners"
        s = U / p
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    q = ink(im, d.get("mode", "green"))
    np.save(cfg.path("work", "pg", k + ".npy"), q)
    imwrite(cfg.path("work", "pg", k + ".png"), im)
    # ruler picture: numbers are the coordinates used in layout.ROWS / WORDS / BRACKETS
    v = cv2.cvtColor((255 * np.exp(-q * 1.8)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    z = 1.4
    v = cv2.resize(v, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    h, w = v.shape[:2]
    v = cv2.copyMakeBorder(v, 16, 0, 34, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for x in range(0, int(w / z), 50):
        X = 34 + int(x * z)
        v[16:, X] = v[16:, X] * 0.6 + np.array((90, 90, 255) if x % 100 == 0 else (255, 205, 160)) * 0.4
        if x % 100 == 0:
            cv2.putText(v, str(x), (X - 9, 12), 0, 0.42, (0, 0, 200), 1, cv2.LINE_AA)
    for y in range(0, int(h / z), 25):
        Y = 16 + int(y * z)
        v[Y, 34:] = v[Y, 34:] * 0.6 + np.array((90, 90, 255) if y % 100 == 0 else (255, 205, 160)) * 0.4
        if y % 50 == 0:
            cv2.putText(v, str(y), (1, Y + 4), 0, 0.42, (0, 0, 200), 1, cv2.LINE_AA)
    f = cfg.path("work", "view", f"page_{k}.png")
    imwrite(f, v)
    print(k, "square", round(p, 2), "px, size in units", q.shape[::-1], "slant", slant(q), "->", f)


if __name__ == "__main__":
    P = cfg.layout()["PAGES"]
    for k in sys.argv[1:] or P:
        prepare(k, P[k])
