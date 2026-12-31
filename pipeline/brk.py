"""Brackets, bars and integral signs: photographed ones (data/brackets.pkl, made by brackets.py) or drawn ones -> pen lines in px, y up, bottom = 0"""

import pickle
import os
import cfg
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import skeletonize

_p = os.path.join(cfg.PROJ, "data", "brackets.pkl")
BK = pickle.load(open(_p, "rb")) if os.path.exists(_p) else []
CELL = 38.65
G = CELL / 31  # px per capture-grid cell inside a formula -> scale of the photographed line
T = [1.4, 1.75, 2.1, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10, 12, 14]
from sel import PICK, TXT
import drawn

# PICK: one id per height in T (math font). TXT: six ids of small ones (text font). An id ('d',sign,k) = drawn by formula.
for _c in "()[]{}|":
    PICK.setdefault(_c, [("d", _c, i) for i in range(len(T))])
for _c in "()[]{}|∫":
    TXT.setdefault(_c, [("d", _c, 50 + i) for i in range(6)])


def drawn_lines(ch, k, H):
    if ch == "∫":
        r = np.random.RandomState(700 + k)
        P = [(18, 54), (12.5, 58.5), (8.5, 51), (6, 22), (3, -6), (-1.5, -16), (-7, -12)]
        P = [(x + r.uniform(-0.8, 0.8), y + r.uniform(-0.8, 0.8)) for x, y in P]
        L = [drawn.spl(P, 160)]
    else:
        L = drawn.shape(ch, H, ord(ch) * 7 + k)
    A = np.concatenate(L)
    return [q - A.min(0) for q in L]


def skel(o):
    Z = 4
    u = cv2.GaussianBlur(cv2.resize(o["raw"], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC), (0, 0), Z * 0.5)
    m = (u > (0.15 if o["ch"] == "∫" else 0.24)).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    k = 1 + int(np.argmax([u[l == j].sum() for j in range(1, n)]))
    m = l == k
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3))) > 0
    sk = skeletonize(m)
    ys, xs = np.where(sk)
    id_ = {(y, x): i for i, (y, x) in enumerate(zip(ys, xs))}
    N = [[] for _ in id_]
    E = []
    for (y, x), i in id_.items():
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            j = id_.get((y + dy, x + dx))
            if j is None:
                continue
            if dy and dx and ((y, x + dx) in id_ or (y + dy, x) in id_):
                continue
            N[i].append(j)
            N[j].append(i)
            E.append((i, j))
    P = np.stack([xs, -ys], 1).astype(float) / Z
    dead = set()
    for i in range(len(N)):  # prune short spurs
        if len(N[i]) != 1:
            continue
        path = [i]
        p, c = None, i
        while True:
            nx = [j for j in N[c] if j != p]
            if len(nx) != 1 or len(path) > 3.2 * Z:
                break
            p, c = c, nx[0]
            if len(N[c]) > 2:
                dead |= set(path)
                break
            path.append(c)
    for _ in range(5 if o["ch"] in "{}" else 14):
        Q = P.copy()
        for i, n_ in enumerate(N):
            a = [j for j in n_ if j not in dead]
            if len(a) >= 2:
                Q[i] = 0.4 * P[i] + 0.6 * P[a].mean(0)
        P = Q
    return [P[[i, j]] for i, j in E if i not in dead and j not in dead]


_C = {}
_W = {}


def lines(idx):
    if idx in _C:
        return _C[idx]
    o = BK[idx]
    if o["ch"] in "{}∫":
        L = skel(o)
    else:
        x, y = o["x"], o["y"]
        d = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        n = max(12, int(d[-1] * 1.5))
        t = np.linspace(0, d[-1], n)
        x = np.interp(t, d, x)
        y = np.interp(t, d, y)
        s = 2.0 if o["ch"] == "|" else 0.8 if o["ch"] in "[]" else 1.3
        L = [np.stack([gaussian_filter1d(x, s, mode="nearest"), gaussian_filter1d(y, s, mode="nearest")], 1)]
        if o["ch"] in "[]":  # keep the ends of the hooks at full length
            L[0][0] = [x[0], y[0]]
            L[0][-1] = [x[-1], y[-1]]
    R = cv2.filter2D(
        np.pad(o["raw"], 4).astype(np.float32),
        -1,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)).astype(np.float32),
    )  # how much ink lies around a point of the line
    w = [
        cv2.remap(R, (q[:, 0] + 4).astype(np.float32)[None], (4 - q[:, 1]).astype(np.float32)[None], cv2.INTER_LINEAR)[
            0
        ]
        for q in L
    ]
    me = np.median(np.concatenate(w))
    _W[idx] = [np.clip((x / me) ** 0.5, 0.76, 1.22) for x in w]
    A = np.concatenate(L)
    lo = A.min(0)
    L = [q - lo for q in L]
    _C[idx] = L
    return L


def strokes(idx, H, wf=1.0, mir=False):
    """pen lines scaled to height H px (centre line), left = 0, bottom = 0"""
    if isinstance(idx, (tuple, list)):
        L = drawn_lines(idx[1], idx[2], H)
        h = max(q[:, 1].max() for q in L)
        return [np.stack([q[:, 0] * wf, q[:, 1] * H / h], 1) for q in L]
    L = lines(idx)
    h = max(q[:, 1].max() for q in L)
    sy = H / h
    f = sy / G
    sx = G * f**0.45 * wf
    return [np.stack([q[:, 0] * sx, q[:, 1] * sy], 1) for q in L]


def widths(idx):
    if isinstance(idx, (tuple, list)):
        return [np.ones(len(q)) for q in drawn_lines(idx[1], idx[2], 60)]
    lines(idx)
    return _W[idx]


def rough(L, W, sd, a=1.0, H=60):
    """procedural variation of a pen line: pressure, low-frequency noise, lean and bend"""
    r = np.random.RandomState(sd)
    A = np.concatenate(L)
    y0, y1 = A[:, 1].min(), A[:, 1].max()
    x0, x1 = A[:, 0].min(), A[:, 0].max()
    n = int((y1 - y0) / 1.2) + 8
    gy = np.linspace(y0 - 2, y1 + 2, n)
    f = lambda s, amp: (lambda v: v / v.std() * amp)(gaussian_filter1d(r.normal(0, 1, n + 40), s)[20 : 20 + n])
    dx = f(2.6, 0.13 * a) + f(7, 0.27 * a) + f(max(9, n / 5), min(2.2, 0.012 * (y1 - y0) + 0.35) * a)
    dw = f(2.4, 0.05) + f(8, 0.06)
    ln = r.uniform(-0.045, 0.045) * a * min(1, 70 / (y1 - y0) + 0.25)
    gx = f(3, 0.35 * a)
    O = []
    V = []
    for q, w in zip(L, W):
        if len(q) > 2:
            d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
            t = np.linspace(0, d[-1], max(4, int(d[-1] / 0.7)))
            w = np.interp(t, d, w)
            q = np.stack([np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])], 1)
        k = np.interp(q[:, 1], gy, np.arange(n))
        X = q[:, 0] + np.interp(k, np.arange(n), dx) + ln * (q[:, 1] - (y0 + y1) / 2)
        Y = q[:, 1] + np.interp((q[:, 0] - x0) / max(1, x1 - x0) * (n - 1), np.arange(n), gx)
        O.append(np.stack([X, Y], 1))
        V.append(np.clip(w + np.interp(k, np.arange(n), dw), 0.70, 1.25))
    return O, V


def ink(M, P, w, pen):
    """draw a line of changing thickness; P in canvas px (x right, y down)"""
    for a, b, u, v in zip(P[:-1], P[1:], w[:-1], w[1:]):
        k = max(1, int(np.hypot(*(b - a)) / (pen * 0.18)))
        for t in np.arange(k) / k:
            c = a + (b - a) * t
            cv2.circle(
                M,
                (int(round(c[0] * 16)), int(round(c[1] * 16))),
                int(round(pen * (u + (v - u) * t) * 8)),
                1,
                -1,
                cv2.LINE_8,
                4,
            )
    cv2.circle(
        M, (int(round(P[-1][0] * 16)), int(round(P[-1][1] * 16))), int(round(pen * w[-1] * 8)), 1, -1, cv2.LINE_8, 4
    )


PW = {
    "(": 0.87,
    ")": 0.87,
    "[": 0.89,
    "]": 0.89,
    "{": 0.79,
    "}": 0.79,
    "|": 0.86,
    "∫": 0.82,
    "√": 0.82,
}  # line weight next to the letters
