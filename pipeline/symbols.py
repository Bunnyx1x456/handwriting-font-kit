"""Symbols, Greek, Roman numerals: real samples resized to fixed heights, the rest drawn with the same pen."""

from glyphs import *
from basic import BASIC


def blank():
    return C(np.zeros((130 * S, 150 * S), bool), 40 * S, 85 * S)


def place(i, bottom=None, center=None, top=None, scale=1.0, close=0, lo=0.62):
    c = load(i, scale=scale, close=close, lo=lo)
    ys, xs = np.where(c.m)
    b = ys.max() + 1
    t = ys.min()
    if bottom is not None:
        oy = b + bottom * S
    elif center is not None:
        oy = (b + t) / 2 + center * S
    else:
        oy = t + top * S
    c.oy = int(oy)
    c.ox = int(xs.min())
    return c


def poly(strokes, seed_=0, w=PEN, slant=True):
    """strokes: lists of (x,y) in final frame (upright) -> smooth pen lines with tiny wobble"""
    from scipy.interpolate import splprep, splev

    rng = np.random.RandomState(seed_)
    c = blank()
    for st in strokes:
        cl = st[0] == "c"
        P = np.array(st[1:] if isinstance(st[0], str) else st, float)
        P = P + rng.normal(0, 0.22, P.shape)
        if len(P) == 1:
            q = np.array([P[0], P[0] + [0.5, 0.3]])
            pen(c, np.stack([q[:, 0] - K * q[:, 1], q[:, 1]], 1), w * 1.25)
            continue
        if len(P) == 2:
            q = P[0] + (P[1] - P[0]) * np.linspace(0, 1, 12)[:, None]
            b = rng.normal(0, 0.35)
            n = np.array([-(P[1] - P[0])[1], (P[1] - P[0])[0]])
            n = n / np.hypot(*n)
            q = q + n * (b * np.sin(np.linspace(0, np.pi, 12)))[:, None]
        elif isinstance(st[0], str) and st[0] == "l":
            q = P
        else:
            t, _ = splprep(P.T, s=0, k=min(3, len(P) - 1), per=0)
            q = np.array(splev(np.linspace(0, 1, 90), t)).T
        pen(c, np.stack([q[:, 0] - K * q[:, 1], q[:, 1]], 1), w)
    return c


def fin(c, lsb=1.6, rsb=2.2, adv=None):
    """slanted-frame bearings"""
    ys, xs = np.where(c.m)
    X = (xs - c.ox) / S + K * (c.oy - ys) / S * 0.55
    x0 = X.min()
    shift(c, x0 - lsb)
    a = X.max() - x0 + lsb + rsb
    return c, (adv or a)


def join2(a, b, dx, dy=0):
    H = blank()
    for c, ox, oy in ((a, 0, 0), (b, dx, dy)):
        ys, xs = np.where(c.m)
        y = ys - c.oy + H.oy - int(oy * S)
        x = xs - c.ox + H.ox + int(ox * S)
        H.m[y, x] = True
    return H


def flip(c):
    """mirror horizontally in the final (slanted) frame"""
    ys, xs = np.where(c.m)
    X = (xs - c.ox) / S + K * (c.oy - ys) / S
    Y = (c.oy - ys) / S
    n = blank()
    X = -X + X.max()
    x = ((X - K * Y) * S + n.ox).round().astype(int)
    y = (n.oy - Y * S).astype(int)
    n.m[y, x] = True
    n.m = closing(n.m, 2)
    return n


def small(c, k, dy, w=0.86):
    d = sdf(c.m)
    d = cv2.resize(d, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) * k
    pw = penw(d)
    m = d + (PEN * S * w - pw) / 2 > 0
    return C(m, int(c.ox * k), int(c.oy * k + dy * S))


POS = {
    "+": dict(center=14),
    "=": dict(center=14),
    "-": dict(center=12.5),
    "/": dict(bottom=-6),
    ":": dict(bottom=1),
    ";": dict(bottom=-7),
    ".": dict(bottom=-0.5),
    ",": dict(bottom=-9),
    "!": dict(bottom=-0.5),
    "?": dict(bottom=-0.5),
    "#": dict(bottom=-6),
    "(": dict(bottom=-9),
    ")": dict(bottom=-9),
    "@": dict(bottom=-9),
    "<": dict(center=14),
    "[": dict(bottom=-7),
    "]": dict(bottom=-7),
    "≠": dict(center=14),
    "∞": dict(center=14),
    "→": dict(center=13),
    "↔": dict(center=13),
    "∑": dict(bottom=-8),
    "√": dict(bottom=-4),
    "∈": dict(bottom=0),
    "±": dict(bottom=-1),
    '"': dict(top=50),
    "'": dict(top=38),
    "№": dict(bottom=0),
    "%": dict(bottom=-1),
    "…": dict(bottom=-0.5),
    "·": dict(center=13),
    "φ": dict(bottom=-13),
    "π": dict(bottom=-1),
    "∫": dict(bottom=-15),
}
HT = {"(": 54, ")": 54, "[": 52, "]": 52, "/": 54, "!": 50, "?": 50, "@": 52, "#": 50, "№": 50, "∑": 60, "∫": 74}
NPOS = {
    "№": (50, -1),
    "%": (44, -1),
    "&": (52, -2),
    "@": (50, -10),
    "ν": (28, 0),
    "γ": (43, -15),
    "μ": (45, -17),
    "θ": (39, -0.5),
    "ξ": (62, -16),
    "υ": (36, 0),
    "φ": (50, -18),
    "β": (66, -17),
    "σ": (37, 0),
    "Ω": (45, 0),
    "ψ": (52, -17),
    "π": (42, 0),
    "ω": (27, 0),
    "∆": (45, -0.5),
    "∑": (57, -5),
    "√": (54, -2.5),
    "!": (48, -0.5),
    "?": (47, -0.5),
    "/": (54, -6),
    "\\": (52, -6),
    "Θ": (51, 0),
    "Ψ": (60, -9),
}
NCEN = {
    "≈": (0.92, 14),
    "~": (0.95, 14),
    "*": (0.92, 24),
    "∞": (0.95, 14),
    "<": (0.82, 14),
    ">": (0.82, 14),
    "≤": (0.86, 13),
    "≥": (0.86, 13),
    "=": (0.9, 14),
    "≠": (0.88, 14),
    "→": (0.9, 14),
    "←": (0.9, 14),
    "⇒": (0.8, 14),
    "⇐": (0.8, 14),
    "+": (0.85, 14),
    "−": (0.85, 14),
    "-": (0.62, 12.5),
    "–": (0.85, 12.5),
    "—": (1.15, 12.5),
}
from brk import TXT, strokes, widths, rough, ink, PW

BRH = {
    "(": (54, -9),
    ")": (54, -9),
    "[": (52, -8),
    "]": (52, -8),
    "{": (58, -10),
    "}": (58, -10),
    "|": (60, -10),
    "∫": (68, -16.5),
}


def bcanvas(L, W=None):
    """pen lines given in the upright frame -> canvas"""
    A = np.concatenate(L)
    y1 = max(A[:, 1].max(), 0) + 30
    y0 = min(A[:, 1].min(), 0) - 30
    X = A[:, 0] - K * A[:, 1]
    ox = 40 - X.min()
    m = np.zeros((int((y1 - y0) * S) + 1, int((X.max() - X.min() + 90) * S)), bool)
    c = C(m, int(ox * S), int(y1 * S))
    M = c.m.astype(np.uint8)
    for k, q in enumerate(L):
        p = np.stack([c.ox + (q[:, 0] - K * q[:, 1]) * S, c.oy - q[:, 1] * S], 1)
        if W is not None:
            ink(M, p, W[k], PEN * S)
            continue
        cv2.polylines(M, [np.round(p * 16).astype(np.int32)], False, 1, max(1, int(round(PEN * S))), cv2.LINE_8, 4)
    c.m = M > 0
    return c


def newbase(ch):
    out = []
    if ch in TXT:
        H, b = BRH[ch]
        seen = {}
        if ch in "()[]{}":
            for n, i in enumerate(TXT[ch]):
                r = np.random.RandomState(seed("br", ch, n))
                h = H * r.uniform(0.90, 1.07)
                L = [
                    q + [0, b + (H - h) * r.uniform(0.2, 0.8) + PEN / 2]
                    for q in strokes(i, h - PEN, r.uniform(0.82, 1.18))
                ]
                Lr, Wr = rough(L, widths(i), seed("br", ch, n, "r"))
                out.append(bcanvas(Lr, [w * PW[ch] for w in Wr]))
            return out
        for i in TXT[ch]:
            L = [q + [0, b + PEN / 2] for q in strokes(i, H - PEN, 0.95 if ch not in "|∫" else 0.85)]
            if ch == "|":
                L = [q + np.stack([0.10 * q[:, 1], 0 * q[:, 1]], 1) for q in L]
            W_ = [np.full(len(q), PW[ch]) for q in L]
            out.append(bcanvas(L, W_) if i not in seen else warp(bcanvas(L, W_), 77, 0.8))
            seen[i] = 1
        return out
    for i in NEW[ch]:
        if i == "d":
            out.append(
                poly(
                    [[p if isinstance(p, str) else (p[0] + 0.0 * p[1], p[1]) for p in q] for q in BASIC[ch]],
                    seed("basic", ch),
                )
            )
            continue
        if ch in NPOS:
            h, b = NPOS[ch]
            ys = np.where(load(i, scale=1.0, close=int(0.8 * S) if ch in "∑√" else 0).m.any(1))[0]
            h0 = (ys.max() - ys.min() + 1) / S
            out.append(place(i, bottom=b, scale=h / h0, close=int(0.8 * S) if ch in "∑√" else 0, lo=0.45))
        elif ch in NCEN:
            out.append(place(i, center=NCEN[ch][1], scale=NCEN[ch][0]))
        elif ch == ".":
            out.append(place(i, bottom=-0.5, scale=0.85))
        elif ch in "'’":
            out.append(place(i, top=30.5, scale=0.85))
        elif ch == ",":
            ys = np.where(load(i, scale=1.0).m.any(1))[0]
            c0 = place(i, top=5.0, scale=17.5 * SCALE.get(i, 1.0) / ((ys.max() - ys.min() + 1) / S))
            if i in FAT:  # firm tail, so that it never reads as a full stop
                yy, xx = np.where(c0.m)
                b = yy.max()
                tx = (xx[yy > b - S].mean() - c0.ox) / S
                ty = (c0.oy - b) / S
                bez(c0, [(tx + 0.4, ty + 2.5), (tx + 0.3, ty + 1), (tx - 0.1, ty - 0.8), (tx - 0.7, ty - 2.2)], 1.5)
            out.append(c0)
        else:
            out.append(place(i, bottom=1, scale=0.8))
    return out


def symbase(ch):
    if ch in NEW:
        return newbase(ch)
    out = []
    for i in SEL[ch][:NV]:
        s = SAM[i]
        ys = np.where(s["mask"].any(1))[0]
        h = (ys.max() - ys.min()) / S
        sc = 1.0
        if ch in HT:
            sc = float(np.clip((HT[ch] / h) ** 0.7, 0.7, 1.35))
        out.append(place(i, scale=sc, close=int(0.8 * S) if ch in "∑√" else 0, **POS.get(ch, dict(bottom=0))))
    return out


def symvars(ch, n=NV):
    r = symbase(ch)
    k = len(r)
    j = 0
    while len(r) < n:
        r.append(warp(r[j % k], seed(ch, len(r)), 0.9))
        j += 1
    return r[:n]


def roots(c):
    """root sign -> {0: alone, n: bar long enough for n characters}; returns canvas, advance"""
    c = crop(c, 60)
    ys, xs = np.where(c.m)
    top = ys.min()
    cols = np.where(c.m.any(0))[0]
    xr = cols.max()
    xc = xr
    low = np.array([np.where(c.m[:, x])[0].max() if c.m[:, x].any() else -1 for x in range(c.m.shape[1])])
    while xc > cols.min() and (low[xc] < 0 or low[xc] - top < 17 * S):
        xc -= 1
    xc += int(2.5 * S)
    shift(c, (cols.min() - c.ox) / S - 2)
    L0 = (xr - xc) / S
    out = {}
    hang = (xc - c.ox) / S
    for n in range(0, 17):
        if n == 1:
            continue
        L = 19.5 * max(n, 1) + 3
        H, Wd = c.m.shape
        W2 = int(Wd + max(0, (L - L0)) * S + 4)
        X = np.arange(W2, dtype=np.float32)
        sx = np.where(X < xc, X, np.where(X < xc + L * S, xc + (X - xc) * L0 / L, xr + (X - xc - L * S)))
        mx = np.repeat(sx[None].astype(np.float32), H, 0)
        my = np.repeat(np.arange(H, dtype=np.float32)[:, None], W2, 1)
        m = cv2.remap((c.m * 255).astype(np.uint8), mx, my, cv2.INTER_LINEAR, borderValue=0) > 127
        q = C(m, c.ox, c.oy)
        out[n] = (q, hang + 1.2)
    return out


def synth():
    G = {}
    P = poly

    def T(st, sd, k=0.24):
        return P([[a if isinstance(a, str) else (a[0] + k * a[1], a[1]) for a in q] for q in st], sd)

    G["δ"] = T([[(17, 42), (10, 46), (4, 41), (9, 31), (17, 19), (14, 5), (6, 1), (0, 8), (2, 19), (11, 26)]], 60)
    G["ζ"] = T([[(2, 46), (6, 42), (15, 45), (5, 33), (-1, 18), (2, 7), (12, 3), (15, -5), (9, -10)]], 61)
    G["η"] = T(
        [[(-6, 20), (-2, 27), (1, 22), (0, 10), (0, 1)], [(0, 11), (8, 24), (14, 27), (17, 19), (15, 2), (13, -15)]], 62
    )
    G["ι"] = T([[(0, 28), (-1, 10), (3, 1), (9, 5)]], 63)
    G["κ"] = T([[(0, 28), (0, 1)], [(15, 28), (1, 13)], [(4, 16), (10, 3), (16, 2)]], 64)
    G["ο"] = T([["c", (9, 28), (1, 22), (0, 8), (7, 1), (14, 6), (15, 20), (10, 28), (6, 27)]], 65)
    G["ρ"] = T([[(0, -18), (1, 6), (4, 22), (12, 28), (17, 20), (15, 7), (8, 1), (1, 7)]], 66)
    G["ς"] = T([[(14, 26), (7, 28), (0, 19), (2, 8), (11, 3), (13, -5), (8, -9)]], 67)
    G["τ"] = T([[(-5, 22), (0, 27), (17, 28)], [(7, 27), (5, 10), (8, 1), (14, 5)]], 68)
    G["χ"] = T([[(-3, 24), (2, 27), (9, 8), (16, -13), (21, -11)], [(15, 28), (1, -14)]], 69)
    G["Γ"] = T([[(0, 0), (0, 50)], [(-3, 49.5), (23, 50.5)]], 70)
    G["Λ"] = T([["l", (-2, 0), (11, 50), (23, 0)]], 71)
    G["Ξ"] = T([[(0, 49), (24, 50)], [(4, 26), (19, 27)], [(-1, 1), (25, 2)]], 72)
    G["⇔"] = P(
        [
            [(3, 17.5), (30, 18.5)],
            [(3, 10), (30, 11)],
            ["l", (10, 24), (-1, 14), (8, 5)],
            ["l", (24, 24), (34, 14.5), (22, 5)],
        ],
        73,
    )
    G["*"] = P([[(0, 34), (12, 42)], [(1, 43), (11, 33)], [(6, 45), (6.5, 31)]], 1)
    G["×"] = P([[(0, 5), (17, 22)], [(1, 22), (16, 5)]], 2)
    G["÷"] = P([[(0, 13), (19, 14.5)], [(9.5, 23)], [(9.5, 4.5)]], 3)
    G["&"] = P(
        [
            [
                (24, 1),
                (14, 14),
                (6, 28),
                (5, 38),
                (10, 43),
                (15, 38),
                (12, 29),
                (3, 18),
                (0, 9),
                (4, 1),
                (12, 1),
                (20, 9),
                (24, 17),
            ]
        ],
        5,
    )
    G["$"] = P(
        [[(21, 36), (16, 42), (8, 41), (5, 34), (10, 27), (17, 20), (17, 10), (9, 4), (1, 8)], [(15, 50), (8, -4)]], 6
    )
    G["€"] = P(
        [
            [(25, 37), (19, 42), (10, 37), (5, 25), (5, 12), (11, 4), (20, 6), (24, 10)],
            [(-1, 26), (17, 28)],
            [(-2, 18), (15, 20)],
        ],
        7,
    )
    G["₴"] = P(
        [
            [(5, 36), (12, 42), (20, 38), (19, 30), (8, 20), (3, 12), (7, 4), (15, 5), (21, 11)],
            [(-2, 27), (25, 29)],
            [(-3, 18), (24, 20)],
        ],
        8,
    )
    G["_"] = P([[(0, -6), (26, -6)]], 9)
    G["~"] = P([[(0, 12), (5, 17), (11, 14), (17, 11), (23, 16)]], 10)
    G["≈"] = P([[(0, 17), (5, 22), (11, 19), (17, 16), (23, 21)], [(-2, 7), (4, 12), (10, 9), (16, 6), (22, 11)]], 11)
    G["^"] = P([["l", (0, 30), (8, 45), (14, 31)]], 12)
    G["{"] = P([[(18, 48), (12, 46), (11, 36), (9, 26), (3, 20), (7, 15), (6, 4), (4, -5), (10, -8)]], 13)
    G["}"] = P([[(6, 48), (14, 46), (14, 36), (13, 26), (19, 20), (12, 15), (11, 4), (8, -6), (1, -8)]], 14)
    G["|"] = P([[(9, 52), (6, -10)]], 15)
    G["\\"] = P([[(0, 48), (12, -6)]], 16)
    G["§"] = P(
        [
            [(17, 41), (12, 46), (6, 42), (8, 35), (16, 28), (17, 21), (11, 18)],
            [(10, 31), (4, 27), (3, 20), (12, 12), (13, 4), (7, 0), (1, 4)],
        ],
        17,
    )
    G["©"] = P(
        [
            ["c", (20, 42), (6, 36), (0, 20), (8, 4), (24, 2), (36, 14), (36, 32), (24, 42), (18, 42)],
            [(24, 28), (18, 30), (13, 24), (14, 15), (21, 13), (25, 17)],
        ],
        18,
    )
    G["°"] = P([["c", (6, 48), (1, 44), (1, 38), (6, 36), (10, 40), (9, 46), (4, 48)]], 19)
    G["•"] = P([[(3, 14), (5, 15), (3.5, 13), (4.5, 15.5)]], 20, w=5)
    G["–"] = P([[(0, 12), (20, 13.5)]], 21)
    G["—"] = P([[(0, 12), (34, 14)]], 22)
    G["−"] = P([[(0, 13.5), (17, 14.5)]], 23)
    G["⇒"] = P([[(0, 17), (23, 18.5)], [(0, 10), (23, 11)], ["l", (17, 24), (28, 14.5), (16, 5)]], 24)
    G["`"] = P([[(0, 48), (5, 40)]], 25)
    G["∂"] = P([[(3, 36), (10, 40), (17, 32), (18, 18), (12, 3), (4, 2), (0, 10), (5, 20), (12, 21), (18, 15)]], 26)
    G["∆"] = P([["l", (0, 1), (14, 42), (26, 1), (-1, 1)]], 27)
    G["α"] = P([[(24, 26), (18, 12), (10, 1), (3, 3), (1, 13), (6, 24), (13, 24), (17, 12), (20, 2), (25, 3)]], 28)
    G["β"] = P(
        [[(-3, -14), (3, 10), (8, 34), (15, 42), (20, 36), (15, 26), (9, 23), (17, 21), (19, 10), (12, 2), (4, 4)]], 29
    )
    G["λ"] = P([[(3, 42), (8, 40), (14, 20), (22, 1), (26, 3)], [(13, 24), (0, 0)]], 30)
    G["ε"] = P([[(16, 25), (9, 28), (4, 23), (10, 16), (2, 10), (4, 2), (12, 1), (18, 5)]], 31)
    G["Ω"] = P([[(0, 1), (8, 1), (4, 14), (4, 30), (14, 41), (26, 36), (28, 20), (20, 1), (29, 2)]], 32)
    G["∅"] = P(
        [["c", (14, 38), (4, 30), (2, 14), (10, 3), (22, 8), (25, 24), (18, 37), (11, 38)], [(0, -2), (27, 43)]], 33
    )
    G["∫"] = P([[(18, 54), (13, 58), (9, 50), (6, 22), (3, -6), (-1, -15), (-6, -11)]], 50)
    G["∈"] = P([[(20, 27), (11, 27), (3, 20), (2, 11), (8, 3), (19, 1)], [(2, 14.5), (16, 15.5)]], 51)
    G["≠"] = P([[(0, 18.5), (17, 20)], [(-1, 10), (16, 11)], [(4, 0), (13, 31)]], 53)
    G["↔"] = P([[(0, 13), (30, 15)], ["l", (8, 21), (-1, 13), (6, 5)], ["l", (23, 23), (31, 15), (22, 7)]], 52)
    d = symvars(".", 3)
    G["…"] = join2(join2(d[0], d[1], 7.5), d[2], 15.5, 0.4)
    G[":"] = join2(d[0], d[1], 1.0, 18.5)
    G["·"] = C(d[0].m.copy(), d[0].ox, int(d[0].oy + 12 * S))
    G["¬"] = P([["l", (0, 18), (18, 19), (17, 9)]], 34)
    G["∠"] = P([["l", (18, 32), (0, 2), (24, 2)]], 35)
    G["∟"] = P([["l", (0, 26), (0, 2), (20, 2)]], 36)
    G["⊥"] = P([[(0, 1), (22, 2)], [(11, 2), (13, 34)]], 37)
    G["∥"] = P([[(3, 40), (0, -4)], [(11, 41), (8, -4)]], 38)
    G["↑"] = P([[(6, 0), (9, 38)], ["l", (0, 28), (9, 39), (16, 27)]], 39)
    G["↓"] = P([[(9, 39), (6, 0)], ["l", (0, 12), (6, 0), (15, 11)]], 40)
    lt = symbase("<")
    G[">"] = flip(lt[0])
    G["←"] = flip(symbase("→")[0])
    bar = lambda sd: P([[(1, 2), (21, 3.5)]], sd)

    def up(c, d):
        c = C(c.m.copy(), c.ox, c.oy)
        c.oy += int(d * S)
        return c

    G["≤"] = join2(up(lt[0], 3), bar(41), 0)
    G["≥"] = join2(up(G[">"], 3), bar(42), 0)
    ch = P([["l", (7, 22), (0, 13.5), (6, 5)], ["l", (15, 23), (8, 14), (14, 5.5)]], 43)
    G["«"] = ch
    G["»"] = flip(ch)
    G["‹"] = P([["l", (7, 22), (0, 13.5), (6, 5)]], 44)
    G["›"] = flip(G["‹"])
    q = symbase('"')[0]
    G["“"] = q
    G["”"] = symvars('"', 3)[2]
    lo = C(q.m.copy(), q.ox, q.oy)
    lo.oy -= int(47 * S)
    G["„"] = lo
    a = symbase("'")
    G["’"] = a[0]
    G["‘"] = a[-1]
    if ";" not in SEL:
        G[";"] = join2(symbase(",")[0], d[0], 1.0, 18.5)
    for k in list(G):
        if k in NEW:
            del G[k]
    s1 = C(a[0].m.copy(), a[0].ox, a[0].oy)
    s1.oy -= int(27 * S)
    G["‚"] = s1
    return G


# ---- Roman numerals out of vertical bars, with the lines above and below
def roman(ch, i):
    rg = np.random.RandomState(seed("rom", ch, i))
    H = 47.0 + rg.uniform(-0.8, 0.8)
    ids = TXT["|"]
    h = H - PEN
    j = lambda a: rg.uniform(-a, a)

    def bar(k):
        q = np.concatenate(strokes(ids[k % 6], h, 0.8))
        o = np.argsort(q[:, 1])
        q = q[o]
        slope = np.polyfit(q[:, 1], q[:, 0], 1)[0]
        if abs(slope) > 0.12:  # a strongly leaning bar would make the numerals collide
            q = np.stack([q[:, 0] - slope * q[:, 1], q[:, 1]], 1)
        q = q - [q[:, 0].mean(), 0]
        return q + [0, PEN / 2]

    def tilt(q, dx):
        t = q[:, 1:2] / H
        return np.concatenate([q[:, :1] + dx * (t - 0.0), q[:, 1:]], 1)

    L = []
    if ch == "I":
        w = 9.6
        L = [bar(i) + [w / 2 + j(0.4), 0]]
    elif ch == "V":
        w = 24.0
        L = [tilt(bar(i), -10.4 + j(0.7)) + [w / 2 - 0.2, 0], tilt(bar(i + 3), 9.2 + j(0.7)) + [w / 2 + 0.2, 0]]
    else:
        w = 24.0
        a = 8.6 + j(0.7)
        L = [tilt(bar(i + 1), -2 * a) + [w / 2 + a, 0], tilt(bar(i + 4), 2 * a) + [w / 2 - a, 0]]
    for y0 in (H - PEN * 0.4, PEN * 0.4):
        x = np.linspace(-0.9, w + 0.9, 14)
        L.append(np.stack([x, y0 + j(0.35) + np.cumsum(rg.normal(0, 0.07, 14)) + (x - w / 2) * j(0.012)], 1))
    return L, w


def romcanvas(L):
    return bcanvas(*rough(L, [np.ones(len(q)) for q in L], seed("rc", len(L), round(float(L[0][0, 0]), 2)), 0.45))
