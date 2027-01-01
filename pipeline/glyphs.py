"""Samples -> clean shapes with entry / exit strokes -> smooth outlines. Everything is kept de-slanted (shear K) until outline()."""

import pickle
import os
import cfg
import numpy as np
import cv2
import zlib
from sel import *
from bridge import bridges

S = 6
K = cfg.SLANT
PEN = cfg.PEN  # S: raster px per unit, 31 units = one 5 mm square
_p = os.path.join(cfg.PROJ, "data", "samples.pkl")
SAM = pickle.load(open(_p, "rb")) if os.path.exists(_p) else []
ALPHA = {s["src"][6:]: i for i, s in enumerate(SAM) if s["src"].startswith("alpha:") and len(s["src"]) == 7}
lcC = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
ucC = lcC.upper()
lcL = "abcdefghijklmnopqrstuvwxyz"
ucL = lcL.upper()
DG = "0123456789"
# exit types: B bottom/loop, O side of bowl, N none
EX = {}
for c in "агґдеєжзиіїйклмнпрстухцчшщя":
    EX[c] = "B"
for c in "бвоьюф":
    EX[c] = "O"
for c in "acdehiklmntuxgy":
    EX[c] = "B"
for c in "bo":
    EX[c] = "O"
for c in "fjpqszvwrґ":
    EX[c] = "N"
for c in "АИЙКЛМНПТХЖЄЕСЯЦШЩЧЗ":
    EX[c] = "B"
for c in "Д":
    EX[c] = "O"
for c in "БВГҐІЇОРУФЬЮ" + ucL + DG:
    EX.setdefault(c, "N")
EN = {c: "m" for c in lcC + lcL}
for c in "лмя":
    EN[c] = "l"
for c in "гґзчz":
    EN[c] = "h"
YT = {"l": 2.0, "m": 12.5, "h": 23.0}
DX = {"l": 4.5, "m": 9.5, "h": 14.0}


class C:
    """binary canvas, S px per unit; origin col ox, baseline row oy"""

    last = True  # the sample ends freely: written alone or at the end of a word, not cut from the middle of one

    def __init__(s, m, ox, oy):
        s.m = m
        s.ox = ox
        s.oy = oy


def sdf(m):
    m = m.astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)


def penw(d):
    r = (d >= cv2.dilate(d, np.ones((3, 3))) - 1e-3) & (d > 0.45 * S)
    return 2 * float(np.median(d[r])) if r.any() else PEN * S


def closing(m, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0


def load(i, scale=None, target=None, power=0.75, close=0, lo=0.62):
    s = SAM[i]
    m = s["mask"].copy()
    cl = int(s["cl"])
    base = float(s["base"])
    if i in CROP:
        m[:, cl + CROP[i] * S :] = False
    if i in BOT:
        m[int(base + BOT[i] * S) :] = False
    if i in CLOSE:
        close = int(CLOSE[i] * S)
    if close:
        m = closing(m, close)
    if i not in NOBR and i not in ADD:
        w = penw(sdf(m))
        q = m.astype(np.uint8)
        for a, b in bridges(m, s["f"].astype(np.float32)):
            cv2.line(
                q, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), 1, max(1, int(round(w * 0.85)))
            )
        m = q > 0
    if i in TOUCH:
        w = penw(sdf(m))
        q = C(np.pad(m, 20 * S), cl + 20 * S, int(round(base)) + 20 * S)
        for x0, y0, x1, y1 in TOUCH[i].get("erase", []):
            q.m[int(q.oy - y1 * S) : int(q.oy - y0 * S), int(q.ox + x0 * S) : int(q.ox + x1 * S)] = False
        for L in TOUCH[i].get("add", []):
            L = np.array(L, float)
            if len(L) > 2:
                from scipy.interpolate import splprep, splev

                t, _ = splprep(L.T, s=0, k=2)
                L = np.array(splev(np.linspace(0, 1, 50), t)).T
            pen(q, L, w / S * 0.92)
        m = q.m
        cl += 20 * S
        base += 20 * S
    pad = 30 * S
    m = np.pad(m, ((pad, pad), (pad, pad)))
    cl += pad
    base += pad
    if i in ADD:
        q = C(m, cl, int(base))
        for L in ADD[i]:
            L = np.array(L, float)
            if len(L) == 2:
                pen(q, L)
            else:
                from scipy.interpolate import splprep, splev

                t, _ = splprep(L.T, s=0, k=3)
                q.m[:] = False
                pen(q, np.array(splev(np.linspace(0, 1, 80), t)).T)
        m = q.m
    ys = np.where(m.any(1))[0]
    if scale is None:
        if target:
            h = (base - ys.min()) / S
            scale = (target / h) ** power
        elif s["xh"]:
            scale = (29 / s["xh"]) ** 0.8
        else:
            scale = 1.0
        scale *= SCALE.get(i, 1.0)
    scale = float(np.clip(scale, lo, 1.4))
    if i in MAIN:
        n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        m = l == 1 + int(np.argmax(st[1:, 4]))
    if i in CRUMB:
        n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            if st[k, 4] < CRUMB[i] * S * S:
                m[l == k] = False
    if i in SHEAR:
        M = np.float32([[1, -SHEAR[i], SHEAR[i] * base], [0, 1, 0]])
        m = cv2.warpAffine(m.astype(np.uint8) * 255, M, (m.shape[1], m.shape[0])) > 127
    d = sdf(m)
    d = cv2.GaussianBlur(d, (0, 0), S * 0.4)
    d = cv2.resize(d, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) * scale
    w = penw(d)
    dl = 0.0 if i in FAT else float(np.clip((PEN * S - w) / 2, -0.75 * S, 0.6 * S))
    return C(d + dl > 0, int(cl * scale), int(round(base * scale)))


def crop(c, pad=30):
    ys, xs = np.where(c.m)
    a, b, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    p = pad * S
    return C(np.pad(c.m[a:b, x0:x1], p), c.ox - x0 + p, c.oy - a + p)


def warp(c, seed, amt=1.0, L=11, A=0.8):
    rng = np.random.RandomState(seed)
    H, W = c.m.shape
    sx = 1 + rng.uniform(-0.075, 0.075) * amt
    sy = 1 + rng.uniform(-0.05, 0.06) * amt
    sh = rng.uniform(-0.07, 0.07) * amt
    ro = np.deg2rad(rng.uniform(-1.8, 1.8)) * amt
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X = (xx - c.ox) / S
    Y = (c.oy - yy) / S

    def noise(a, l):
        n = rng.randn(int(H / S / l) + 4, int(W / S / l) + 4).astype(np.float32)
        n = cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
        return n * a

    u = X / sx - sh * Y + ro * Y + noise(A * amt, L) * np.clip(1.2 - abs(Y) / 60, 0.4, 1)
    v = Y / sy - ro * X + noise(A * amt, L) * np.clip(abs(Y) / 8, 0.25, 1)
    d = sdf(c.m).astype(np.float32)
    r = cv2.remap(
        d, (c.ox + u * S).astype(np.float32), (c.oy - v * S).astype(np.float32), cv2.INTER_LINEAR, borderValue=-50
    )
    w = penw(r)
    return C(r + (PEN * S * rng.uniform(0.95, 1.06) - w) / 2 * 0.7 > 0, c.ox, c.oy)


def band(c, y0, y1):
    return c.m[max(0, int(c.oy - y1 * S)) : max(0, int(c.oy - y0 * S))]


def left(c, ys):
    for a, b in ys:
        q = np.where(band(c, a, b).any(0))[0]
        if len(q):
            return (q.min() - c.ox) / S
    return (np.where(c.m.any(0))[0].min() - c.ox) / S


def right(c, a, b):
    q = np.where(band(c, a, b).any(0))[0]
    return (q.max() - c.ox) / S if len(q) else None


def shift(c, dx):
    c.ox += int(round(dx * S))
    return c


def runs(col):
    d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def find_exit(c, lo, hi, mode):
    """trace the thin exit stroke from the right; returns (xe,ye,cleaned canvas)"""
    n, l, st, _ = cv2.connectedComponentsWithStats(c.m.astype(np.uint8), connectivity=8)
    if n > 2:
        big = 1 + int(np.argmax(st[1:, 4]))
        mm = c.m.copy()
        for k in range(1, n):
            if (
                k != big
                and st[k, 4] < 0.3 * st[big, 4]
                and st[k, 1] > c.oy - 24 * S
                and st[k, 0] > st[big, 0] + 0.5 * st[big, 2]
            ):
                mm[l == k] = False
        c = C(mm, c.ox, c.oy)
    r0, r1 = int(c.oy - hi * S), int(c.oy - lo * S)
    B = c.m[r0:r1]
    cols = np.where(B.any(0))[0]
    if not len(cols):
        return None
    m = c.m.copy()
    x = cols.max()
    prev = None
    best = None
    tr = []
    miss = 0
    while x > 0:
        rr = runs(B[:, x])
        if not rr:
            break
        if prev is None:
            rr = [max(rr, key=lambda t: t[1])] if mode == "B" else rr[-1:]
        cand = [(abs((a + b) / 2 - prev), a, b) for a, b in rr] if prev is not None else [(0, rr[0][0], rr[0][1])]
        q, a, b = min(cand)
        mid = (a + b) / 2
        if (b - a) > 2.6 * PEN * S:
            break
        if prev is not None and q > 1.2 * S:
            break
        tr.append((x, a, b, mid))
        prev = mid
        x -= 1
    if len(tr) < 1.2 * S:
        return None
    T = np.array(tr, float)
    if mode == "B":
        # lowest point (max row) along the trace; ignore first descending bits
        j = int(np.argmax(T[:, 3]))
        # stop slightly right of the lowest point
        j = max(0, j - int(0.6 * S)) if j > int(0.6 * S) else j
    else:
        j = len(T) - 1
    xe = T[j, 0]
    ye = (c.oy - (r0 + T[j, 3])) / S
    for x, a, b, mid in tr[:j]:
        m[r0 + a - 1 : r0 + b + 1, x] = False
    # drop debris right of xe left in the band
    if mode == "O":
        holes = (
            lambda q: sum(
                1
                for z in cv2.connectedComponentsWithStats((~q).astype(np.uint8), connectivity=4)[2][1:, 4]
                if z > S * S * 4
            )
            - 1
        )
        if holes(c.m) == 0 or holes(m) < holes(c.m):
            return None
    out = C(m, c.ox, c.oy)
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        if st[k, 4] < S * S * 4 and st[k, 1] > c.oy - 20 * S:
            m[l == k] = False
    return (xe - c.ox) / S, ye, out, len(tr) / S


def holes(m):
    return cv2.connectedComponents((~m).astype(np.uint8), connectivity=4)[0] - 2


def free_end(c, body):
    """True if what was cut off was the end of a stroke; a piece bitten out of the letter touches the rest on two sides"""
    cut = cv2.dilate((c.m & ~body.m).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    n, _, st, _ = cv2.connectedComponentsWithStats((cut & body.m).astype(np.uint8), connectivity=8)
    return (st[1:, 4] > S).sum() <= 1 and holes(body.m) >= holes(c.m)


def cut_exit(c):
    """Erase the stroke to the next letter that leaves from the side of the letter (р, у, д in a sample taken from a word)"""
    r0 = max(0, int(c.oy - 26 * S))
    B = c.m[r0 : int(c.oy - S)]
    cols = np.where(B.any(0))[0]
    tr = []
    for x in range(cols.max(), 0, -1) if len(cols) else ():
        rr = runs(B[:, x])
        if not rr:
            break
        a, b = min(rr, key=lambda t: abs(sum(t) / 2 - tr[-1][3])) if tr else rr[-1]
        if b - a > 1.7 * PEN * S or tr and abs((a + b) / 2 - tr[-1][3]) > 1.2 * S:
            break
        tr.append((x, a, b, (a + b) / 2))
    if len(tr) < 2.5 * S:
        return c
    m = c.m.copy()
    for x, a, b, _ in tr:
        m[r0 + a - 1 : r0 + b + 1, x] = False
    q = C(m, c.ox, c.oy)
    return q if free_end(c, q) else c


def find_tip(c, lo, hi=15):
    """End of a hook too short to be traced: the rightmost ink near the writing line, unless it belongs to a taller stroke"""
    r0 = int(c.oy - hi * S)
    B = c.m[r0 : int(c.oy - lo * S)]
    cols = np.where(B.any(0))[0]
    if not len(cols):
        return None
    x = int(cols.max() - 0.3 * PEN * S)
    a, b = max(runs(B[:, x]), key=lambda t: t[1], default=(0, 0))
    return ((x - c.ox) / S, (c.oy - r0 - (a + b) / 2) / S) if a > S else None


def cut_entry(ch, c):
    """Erase the stroke that comes from the previous letter: follow it from the left up to the body or to its highest point"""
    if EN.get(ch) not in ("m", "h"):
        return c  # л, м, я begin with a hook of their own
    r0, low = max(0, int(c.oy - 31 * S)), int(c.oy - 14 * S)
    B = c.m[r0 : int(c.oy + 3 * S)]
    cols = np.where(c.m[low : int(c.oy + 3 * S)].any(0))[0]  # it starts in the lower half; a serif on top is not followed
    if not len(cols):
        return c
    tr = []
    for x in range(cols.min(), cols.max() + 1):
        rr = runs(B[:, x])
        if not rr:
            break
        a, b = min(rr, key=lambda t: abs(sum(t) / 2 - tr[-1][3])) if tr else max(rr, key=lambda t: t[1])
        mid, k = (a + b) / 2, min(len(tr), S)
        slope = (tr[-1][3] - tr[-k][3]) / (k - 1) if k > 2 else 0  # the steeper the stroke, the taller its column
        if (b - a) / np.hypot(1, slope) > 2 * PEN * S or tr and abs(mid - tr[-1][3]) > (1.2 + abs(slope) / 3) * S:
            break
        if tr and mid > min(t[3] for t in tr) + 0.6 * S or EN[ch] == "h" and mid < c.oy - r0 - (YT["h"] + 2) * S:
            break
        tr.append((x, a, b, mid))
    if len(tr) < 2.5 * S or tr[0][3] - min(t[3] for t in tr) < 2 * S:
        return c  # nothing there, or a stroke that does not rise: a part of the letter
    m = c.m.copy()
    for x, a, b, _ in tr[: len(tr) - int(0.4 * PEN * S)]:
        m[r0 + a - 1 : r0 + b + 1, x] = False
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        if st[k, 4] < S * S * 4 and st[k, 1] > c.oy - 24 * S:
            m[l == k] = False
    if m.sum() < 0.6 * c.m.sum() or holes(m) < holes(c.m):
        return c
    return C(m, c.ox, c.oy)


def bez(c, P, w=PEN):
    t = np.linspace(0, 1, 40)[:, None]
    P = np.array(P, float)
    q = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t * t * P[2] + t**3 * P[3]
    pen(c, q, w)


def pen(c, q, w=PEN, closed=False):
    pts = np.stack([c.ox + q[:, 0] * S, c.oy - q[:, 1] * S], 1)
    m = c.m.astype(np.uint8)
    cv2.polylines(m, [np.round(pts * 16).astype(np.int32)], closed, 1, max(1, int(round(w * S))), cv2.LINE_8, 4)
    c.m = m > 0


ZL = {"l": [(0, 4), (-3, 8)], "m": [(10, 16), (6, 20), (0, 25)], "h": [(20, 26), (14, 30), (6, 30)]}


def overhang(ch, c):
    """How far a crossbar (t) reaches to the left of the entry point. lower() then adds a short stroke from the previous letter
    to the stem; at the beginning of a word that stroke must not appear (see mkfont.job)."""
    e = EN.get(ch, "m")
    if e not in "mh":
        return 0
    c = C(c.m, c.ox, c.oy)
    shift(c, left(c, ZL[e]))
    return max(0, -4.5 - left(c, [(16, 31)] if e == "m" else [(5, 18)]))


def lower(ch, c, rng, ini=False):
    """returns dict form-> (canvas, advance px). Forms m, l, h reach for the next letter. Form f ends the word: the letter as it
    was written, with nothing drawn after it; only a sample cut out of a word gets a short tail where its stroke was cut."""
    e = EN.get(ch, "m")
    end = c.last
    c = crop(c, 34)
    lx = left(c, ZL[e])
    shift(c, lx)  # origin at entry ink
    if ini:  # first letter of a word: no entry stroke, normal side bearing
        lx = left(c, [(0, 30)])
        shift(c, lx - 1.0)
        ov = (np.where(c.m.any(0))[0].min() - c.ox) / S
        if ov < -7:
            shift(c, ov + 7)
    d = 0 if ini else overhang(ch, c)
    if d:
        shift(c, -d)
        pen(c, np.array([[0.2, YT[e] - 0.6], [d + 0.9, YT[e] + 0.5]]))
    if e == "l" and not ini:
        q = np.where(band(c, -3, 9).any(0))[0]
        if len(q):
            x = q.min()
            col = np.where(c.m[int(c.oy - 9 * S) : int(c.oy + 3 * S), x : x + 2].any(1))[0].mean()
            y = (9 * S - col) / S
            xx = (x - c.ox) / S
            if abs(y - YT["l"]) > 1.2 and y < 8:
                pen(c, np.array([[xx - 1.5, YT["l"]], [xx + 0.6, y]]))
    ex = EX[ch]
    F = {}
    bodyR = lambda q, a, b: right(q, a, b) if right(q, a, b) is not None else 0
    if ex == "N":
        got = None if end else find_exit(c, 1, 26, "O")
        if got is not None and got[3] > 2.5:
            c = got[2]  # the stroke to the next letter was cut out of a word together with this one
        adv = max(bodyR(c, 0, 29), bodyR(c, 8, 20)) + 2.0
        for f in "mlhf":
            F[f] = (c, adv)
        return F
    if ex == "B":
        lo = -9 if ch in "дузфgyц" else -6
        got = next((g for g in (find_exit(c, lo, h, "B") for h in (24, 15, 9)) if g is not None), None)
        if got is not None and got[1] <= 5 and free_end(c, got[2]):
            xe, ye, body, L = got
        else:  # no exit stroke that reaches the line: cutting would break the letter
            if not end:
                c = cut_exit(c)
            body, tip = c, find_tip(c, lo)
            if tip:
                xe, ye = tip
            elif holes(c.m) > 0:
                ex = "O"  # joined from the side of its bowl
            else:
                adv = bodyR(c, -8, 30) + 2.0
                return {f: (c, adv) for f in "mlhf"}  # y without a loop: nothing to join with
    if ex == "B":
        up = bodyR(body, 7, 30)
        for f in "mlh":
            q = C(body.m.copy(), c.ox, c.oy)
            dx = DX[f] * rng.uniform(0.92, 1.12)
            yt = YT[f] + rng.uniform(-1.2, 1.2) * (0 if f == "l" else 1)
            adv = max(xe + dx, up + (2.2 if f != "l" else 1.2))
            dx = adv + 0.9 - xe
            dy = yt - ye
            if ye > 5:
                bez(q, [(xe, ye), (xe + 0.3 * dx, ye + 0.15 * dy), (xe + 0.7 * dx, ye + 0.6 * dy), (xe + dx, yt)])
            elif f == "l":
                bez(q, [(xe, ye), (xe + 0.35 * dx, ye - 0.2), (xe + 0.65 * dx, yt - 0.6), (xe + dx, yt)])
            else:
                bez(q, [(xe, ye), (xe + 0.38 * dx, ye + 0.02 * dy), (xe + 0.68 * dx, ye + 0.48 * dy), (xe + dx, yt)])
            F[f] = (q, adv)
        if end or body is c:
            F["f"] = (C(c.m.copy(), c.ox, c.oy), bodyR(c, -8, 30) + 2.2)
            return F
        q = C(body.m.copy(), c.ox, c.oy)
        tl = rng.uniform(5, 7.5)
        bez(q, [(xe, ye), (xe + 0.4 * tl, ye), (xe + 0.75 * tl, ye + 0.25 * tl), (xe + tl, ye + 0.55 * tl)])
        F["f"] = (q, max(xe + tl, up) + 2.0)
        return F
    # bowl letters
    got = find_exit(c, 1, 26, "O")
    body = c
    if got is not None and got[3] > 2.5:
        xe, ye, body, L = got
    rr = bodyR(body, 7, 22)
    B = band(body, 7, 22)
    col = int(body.ox + rr * S) - 1
    ii = np.where(B[:, max(0, col - 2) : col + 1].any(1))[0]
    if got is None or got[3] <= 2.5:
        xe = rr - 0.8
        ye = 22 - ii.mean() / S if len(ii) else 14
    for f in "mlh":
        q = C(body.m.copy(), c.ox, c.oy)
        yt = YT[f] + rng.uniform(-1.2, 1.2) * (0 if f == "l" else 1)
        dx0 = {"m": 6.0, "l": 6.5, "h": 8.5}[f] * rng.uniform(0.9, 1.15)
        adv = max(xe + dx0, rr + 3.6)
        dx = adv + 0.9 - xe
        sag = min(3.0, max(0.8, (ye + yt) / 2 - 3)) if f != "l" else 0.5
        y0 = ye
        bez(
            q,
            [
                (xe, y0),
                (xe + 0.3 * dx, min(y0, yt) - sag + (0 if y0 <= yt + 4 else (y0 - yt) * 0.55)),
                (xe + 0.65 * dx, yt - sag * 0.8),
                (xe + dx, yt),
            ],
        )
        F[f] = (q, adv)
    F["f"] = (C(body.m.copy(), c.ox, c.oy), max(rr, bodyR(body, 0, 30)) + 2.2)
    return F


def upper(ch, c, rng):
    end = c.last
    c = crop(c, 34)
    lx = left(c, [(0, 30)])
    shift(c, lx - 1.0)
    ov = (np.where(c.m.any(0))[0].min() - c.ox) / S
    if ov < -7:
        shift(c, ov + 7)
    F = {}
    ex = EX[ch]
    R0 = right(c, 0, 28) or 0
    Rt = right(c, 28, 60) or 0
    advN = max(R0 + (3.6 if ch in ucL else 2.8), Rt + (2.6 if ch in ucL else 0.3))
    if ex == "N":
        for f in "mlhf":
            F[f] = (c, advN)
        return F
    got = (
        next((g for g in (find_exit(c, -8, h, "B") for h in (22, 14, 9)) if g is not None), None) if ex == "B" else None
    )
    if got is not None and got[1] <= 9 and (got[1] > 5 or not free_end(c, got[2])):
        got = None  # no exit stroke that reaches the line: join without cutting
    if ex == "B" and got is not None:
        xe, ye, body, L = got
        if ye > 9:  # not a real bottom exit
            for f in "mlhf":
                F[f] = (c, advN)
            return F
    else:
        body = c
        q = np.where(band(c, 0, 12).any(0))[0]
        xe = (q.max() - c.ox) / S - 0.6 if len(q) else R0
        col = int(c.ox + xe * S)
        ii = np.where(band(c, 0, 12)[:, col - 2 : col + 1].any(1))[0]
        ye = 12 - ii.mean() / S if len(ii) else 5
    if ex == "B" and got is not None:  # leftovers of the trimmed exit stroke
        n, l, st, _ = cv2.connectedComponentsWithStats(body.m.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            if st[k, 4] < 40 * S * S and st[k, 0] > body.ox + (xe - 1) * S and st[k, 1] > body.oy - 22 * S:
                body.m[l == k] = False
    up = right(body, 6, 30) or 0
    for f in "mlh":
        q = C(body.m.copy(), c.ox, c.oy)
        dx = (DX[f] + 0.5) * rng.uniform(0.95, 1.15)
        yt = YT[f]
        adv = max(xe + dx, up + 2.4, Rt - 9)
        dx = adv + 0.9 - xe
        dy = yt - ye
        bez(q, [(xe, ye), (xe + 0.38 * dx, ye + 0.02 * dy), (xe + 0.68 * dx, ye + 0.48 * dy), (xe + dx, yt)])
        F[f] = (q, adv)
    q = C(body.m.copy(), c.ox, c.oy)
    if ex == "B" and (got is None or end):
        F["f"] = (c, advN)
    elif ex == "B":
        tl = rng.uniform(5, 7)
        bez(q, [(xe, ye), (xe + 0.4 * tl, ye), (xe + 0.75 * tl, ye + 0.25 * tl), (xe + tl, ye + 0.5 * tl)])
        F["f"] = (q, max(xe + tl + 1.5, up + 2, Rt - 4))
    else:
        F["f"] = (c, advN)
    return F


TOP, BOT_ = 52.8, -22.65  # every glyph must stay inside the line box (Word clips the rest)


def fit(Y, y0):
    a, b = Y.max(), Y.min()
    Y = Y.copy()
    if a > TOP:
        q = Y > y0
        Y[q] = y0 + (Y[q] - y0) * (TOP - y0) / (a - y0)
    if b < BOT_:
        q = Y < 0
        Y[q] *= BOT_ / b
    return Y


def outline(c, y0=0):
    """smooth contours in px units, y up, in final slanted frame"""
    from skimage import measure

    c = crop(c, 4)
    d = cv2.GaussianBlur(sdf(c.m).astype(np.float32), (0, 0), S * 0.42)
    out = []
    for p in measure.find_contours(d, 0.0):
        if len(p) < 8 or np.hypot(*(p[0] - p[-1])) > 1e-6:
            continue
        y = (c.oy - p[:-1, 0] - 0.5) / S
        x = (p[:-1, 1] + 0.5 - c.ox) / S
        seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
        L = seg.sum()
        if L < 4:
            continue
        n = max(8, int(L / 1.75))
        t = np.r_[0, np.cumsum(seg)]
        u = np.arange(n) * L / n
        X = np.interp(u, t, np.r_[x, x[0]])
        Y = np.interp(u, t, np.r_[y, y[0]])
        a = 0.5 * np.sum(X * np.roll(Y, -1) - np.roll(X, -1) * Y)
        if abs(a) < 1.2:
            continue
        out.append((X, Y, a))
    if not out:
        return out
    Z = np.concatenate([o[1] for o in out])
    F = fit(Z, y0)
    k = 0
    res = []
    for X, Y, a in out:
        y = F[k : k + len(Y)]
        k += len(Y)
        res.append((X + K * y, y, a))
    return res


def seed(*a):
    return zlib.crc32(repr(a).encode()) & 0x7FFFFFFF


def variants(ch, sizes, L=None):
    """list of NV canvases"""
    L = L or SEL[ch]
    ids = [ALPHA[i] if isinstance(i, str) else i for i in L][:NV]
    res = []
    for i in ids:
        c = sizes(i)
        joined = [i in TRIM or i not in KEEP and not SAM[i].get(k, True) for k in ("first", "last")]
        if joined[0] and ch in EN:
            c = cut_entry(ch, c)
        c.last = not joined[1]
        res.append(c)
    j = 0
    while len(res) < NV:
        big = ch in ucC + ucL
        res.append(
            warp(
                res[j % len(ids)],
                seed(ch, len(res)),
                1.1 if len(ids) == 1 else 1.0,
                19 if big else 12,
                1.15 if big else 0.85,
            )
        )
        res[-1].last = res[j % len(ids)].last
        j += 1
    for c in res:  # specks: drop them, but keep (and firm up) the dots of i, ї, j
        n, l, st, ce = cv2.connectedComponentsWithStats(c.m.astype(np.uint8), connectivity=8)
        mm = c.m.astype(np.uint8)
        for k in range(1, n):
            if st[k, 4] >= 5.5 * S * S:
                continue
            if ch in "іїйijЇЙ" and ce[k][1] < c.oy - 22 * S:
                cv2.circle(mm, (int(ce[k][0]), int(ce[k][1])), int(1.35 * S), 1, -1)
            else:
                mm[l == k] = 0
        c.m = mm > 0
    return res


def xsize(ch):
    tall = set("бвbdfhkl")
    xx = set("агґдеєжзиіїйклмнопрстуфхцчшщьюяaceijmnopqrsuvwxyzgt")

    def f(i):
        s = SAM[i]
        if s["xh"]:
            return load(i)
        m = s["mask"]
        ys = np.where(m.any(1))[0]
        h = (s["base"] - ys.min()) / S
        if ch in "іїйij":
            return load(i, scale=1.0)
        if ch in tall:
            return load(i, target=50, power=0.6)
        if ch == "t":
            return load(i, target=40, power=0.6)
        return load(i, target=29, power=0.7)

    return f


def csize(ch):
    return lambda i: load(i, target=52, power=0.65, close=int(1.2 * S) if ch == "V" else 0)
