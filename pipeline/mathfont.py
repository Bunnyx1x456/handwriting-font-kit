"""Math font for Word / MathML: the text font + big brackets, roots, operators, math alphabets and a MATH table -> work/math_raw.ttf (then mfix.py)"""

import cfg
import glyphs as G0
from mkfont import *
from fontTools.ttLib import TTFont
from fontTools.otlLib.builder import buildMathTable
import math

FAM = cfg.MATH
PS = cfg.ps(FAM)
G0.fit = lambda Y, y0: Y
from drawn import AX, wob, spl, shape
from brk import PICK, TXT, CELL, T as TS, strokes, widths, rough, ink, PW


def canv(paths, h, extra=30, w=PEN, W=None):
    """paths: arrays (x,y) px, upright frame"""
    allp = np.concatenate(paths)
    y1 = allp[:, 1].max() + extra
    y0 = allp[:, 1].min() - extra
    ox = 140 + int(K * max(0, y1))
    m = np.zeros((int((y1 - y0) * S) + 1, int((ox + allp[:, 0].max() + 60 + K * max(0, -y0)) * S)), bool)
    c = C(m, int(ox * S), int(y1 * S))
    if W is not None:
        M = c.m.astype(np.uint8)
        for q, v in zip(paths, W):
            ink(M, np.stack([c.ox + (q[:, 0] - K * q[:, 1]) * S, c.oy - q[:, 1] * S], 1), v, w * S)
        c.m = M > 0
        return c
    for q in paths:
        pen(c, np.stack([q[:, 0] - K * q[:, 1], q[:, 1]], 1), w)
    return c


def real(ch, h, i):
    P = [q + [0, AX - h / 2] for q in strokes(PICK[ch][i], h)]
    if ch == "|" and h < 90:
        P = [q + np.stack([0.10 * q[:, 1], 0 * q[:, 1]], 1) for q in P]
    return P


def rootpaths():
    from skimage.graph import route_through_array

    R = []
    for i in NEW["√"]:
        if i == "d":
            continue
        m = SAM[i]["mask"]
        m = np.pad(m, 12)
        ys, xs = np.where(m)
        X = xs / S + K * (-ys / S)
        a = int(np.argmin(X + 0.0 * ys))
        e = int(np.argmax(X))
        d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        c = 1 / (0.02 + np.clip(d / 6, 0, 1)) + (~m) * 60
        pt, _ = route_through_array(c, (ys[a], xs[a]), (ys[e], xs[e]), fully_connected=True, geometric=True)
        pt = np.array(pt, float)
        x = pt[:, 1] / S - K * pt[:, 0] / S
        y = -pt[:, 0] / S
        jb = int(np.argmin(y))
        up = np.where(y[jb:] > y.max() - 0.10 * (y.max() - y.min()))[0]
        k = jb + (int(up[0]) if len(up) else len(y) - jb - 1)
        x, y = x[: k + 1], y[: k + 1]
        from scipy.ndimage import gaussian_filter1d as gf

        x, y = gf(x, 5, mode="nearest"), gf(y, 5, mode="nearest")
        x -= x.min()
        y -= y.min()
        R.append(np.stack([x, y], 1)[::3])
        print("root", i, len(pt), R[-1].max(0).round(1), "low at", round(float(x[np.argmin(y)]), 1))
    return R


ROOTS = None


def rootreal(h, i):
    global ROOTS
    if ROOTS is None:
        ROOTS = rootpaths()
    if not ROOTS:
        return shape("√", h, 900 + i)
    q = ROOTS[i % len(ROOTS)].copy()
    H = h - PEN
    w = (H / q[:, 1].max()) ** 0.62 * (1 if h < 60 else 1.0)
    q[:, 1] *= H / q[:, 1].max()
    q[:, 0] *= w
    q[:, 1] += AX - h / 2
    return [q, np.array([q[-1], [q[-1, 0] + 1.6, AX + h / 2 - PEN / 2]])]


def gl(ch, h, sd, lsb=2.6, rsb=2.6, i=0):
    P = real(ch, h, i) if ch in PICK else rootreal(h, i) if ch == "√" else shape(ch, h, sd)
    W = None
    if ch in "()[]{}":
        P, W = rough(P, widths(PICK[ch][i]), sd, 1.15)
        W = [w * PW[ch] * 0.97 for w in W]
    elif ch in PW:
        W = [np.full(len(q), PW[ch]) for q in P]
    A = np.concatenate(P)
    x0 = A[:, 0].min() - PEN / 2
    x1 = A[:, 0].max() + PEN / 2
    if ch == "√":
        lsb, rsb = 1.5, -PEN / 2 - 0.4
    if h < 60 and ch in "([{":
        rsb -= 4.2
    if h > 60 and ch in "([{":
        lsb += 3.2
    if h > 60 and ch in ")]}":
        rsb += 1.5
    if ch == "|":
        if h > 60:
            lsb += 2.6
            rsb += 2.6
        else:
            lsb += 3.4
            rsb += 1.2
    if h < 60 and ch in ")]}":
        lsb -= 2.5
    for q in P:
        q[:, 0] += lsb - x0
    gg, adv = to_glyph(canv(P, h, W=W), x1 - x0 + lsb + rsb)
    # both brackets of a pair get nearly the same height
    co = gg.coordinates
    ys = [y for _, y in co]
    lo, hi = min(ys), max(ys)
    L = (AX - (h + PEN) / 2) * U
    H = (AX + (h + PEN) / 2) * U
    if ch in "()[]{}":
        r = np.random.RandomState(sd + 5)
        e = min(3.4, 0.03 * h) * U
        L += r.uniform(-1, 0.55) * e
        H += r.uniform(-0.55, 1) * e
    for i, (x, y) in enumerate(list(co)):
        co[i] = (x, round(L + (y - lo) * (H - L) / (hi - lo)))
    return gg, adv


def part(P, adv):
    return to_glyph(canv(P, 0, W=[np.full(len(q), 0.80) for q in P]), adv)


if __name__ == "__main__":
    f = TTFont(cfg.TTF)
    g = f["glyf"]
    hm = f["hmtx"]
    order = f.getGlyphOrder()[:]
    cm = dict(f.getBestCmap())
    NG = {}

    def add(n, t):
        NG[n] = t

    have = set(order)
    # ---- extra operators
    ex = {}
    P_ = poly
    ex[0x2207] = P_([["l", (-6, 41), (22, 42), (5, 2), (-6, 41)]], 201)
    ex[0x220F] = P_([[(4, -6), (6, 50)], [(24, -6), (26, 50)], [(-3, 49), (34, 51)]], 202)
    ex[0x2209] = P_(
        [[(20, 27), (11, 27), (3, 20), (2, 11), (8, 3), (19, 1)], [(2, 14.5), (16, 15.5)], [(3, -6), (18, 35)]], 203
    )
    ex[0x2282] = P_([[(22, 26), (10, 26), (2, 19), (3, 9), (10, 3), (21, 3)]], 204)
    ex[0x2286] = P_([[(22, 30), (10, 30), (2, 23), (3, 14), (10, 8), (21, 8)], [(2, 0), (22, 1)]], 205)
    ex[0x222A] = P_([[(0, 28), (0, 10), (8, 1), (17, 8), (19, 29)]], 206)
    ex[0x2229] = P_([[(0, 0), (2, 20), (10, 28), (18, 20), (18, 0)]], 207)
    ex[0x2200] = P_([["l", (-4, 42), (8, 0), (22, 43)], [(2, 24), (16, 25)]], 208)
    ex[0x2203] = P_([["l", (-2, 42), (16, 42.5), (16, 0), (-3, 0)], [(0, 21), (16, 22)]], 209)
    ex[0x2227] = P_([["l", (0, 0), (9, 26), (18, 0)]], 210)
    ex[0x2228] = P_([["l", (0, 26), (9, 0), (18, 27)]], 211)
    ex[0x226A] = P_([["l", (12, 24), (0, 13.5), (11, 4)], ["l", (24, 25), (13, 14), (23, 4)]], 212)
    ex[0x2026 + 0] = None
    ex[0x22EF] = P_([[(1, 14)], [(10, 14.5)], [(19, 14)]], 213)
    ex[0x22EE] = P_([[(4, 34)], [(4, 17)], [(4, 0)]], 214)
    ex[0x22F1] = P_([[(0, 32)], [(10, 17)], [(20, 2)]], 215)
    ex[0x25A1] = P_([["l", (0, 0), (0, 30), (26, 30), (26, 0), (0, 0)]], 216)
    ex[0x2B1A] = ex[0x25A1]
    for cp, c in ex.items():
        if c is None or cp in cm:
            continue
        q, a = fin(crop(C(c.m.copy(), c.ox, c.oy), 30), 2.4, 2.6)
        n = "uni%04X.m" % cp
        add(n, to_glyph(q, a))
        cm[cp] = n
    # ---- stretchy delimiters: heights are multiples of one capture-grid cell = 1090 units
    HS = [54] + [t * CELL for t in TS[1:]]
    VV = {}
    VA = {}
    D = {
        "(": 0x28,
        ")": 0x29,
        "[": 0x5B,
        "]": 0x5D,
        "{": 0x7B,
        "}": 0x7D,
        "|": 0x7C,
        "‖": 0x2016,
        "⌈": 0x2308,
        "⌉": 0x2309,
        "⌊": 0x230A,
        "⌋": 0x230B,
        "⟨": 0x27E8,
        "⟩": 0x27E9,
        "√": 0x221A,
    }
    for ch, cp in D.items():
        L = []
        for i, h in enumerate(HS):
            if ch == "√" and i == 0:
                h = 50
            n = "m%04X.s%d" % (cp, i)
            add(n, gl(ch, h, cp * 7 + i, i=i))
            L.append((n, int(round((h + PEN) * U))))
        cm[cp] = L[0][0]
        VV[L[0][0]] = L
    # assemblies for anything taller
    EH = 26.0

    def ends(ch):
        s = 1 if ch in "([{" else -1
        t = np.linspace(0, 1, 60)
        if ch in "()":
            W = 20.0
            H = 80.0
            x = W * (1 - np.sin(np.pi / 2 * t) ** 0.62)
            top = [np.stack([s * x, H * (1 - t)], 1)]
            bot = [np.stack([s * x[::-1], H * (1 - t)], 1)]
            mid = None
        elif ch in "[]":
            H = 40.0
            top = [np.array([[0, 0], [0, H]], float), np.array([[0, H], [s * 15, H + 0.6]], float)]
            bot = [np.array([[0, H], [0, 0]], float), np.array([[0, 0], [s * 15, 0.6]], float)]
            mid = None
        else:
            H = 60.0
            top = [spl([(s * 13, H), (s * 6, H - 1.5), (s * 1.5, H - 10), (0, H - 26), (0, 0)], 80)]
            bot = [spl([(0, H), (0, 26), (s * 1.5, 10), (s * 6, 1.5), (s * 13, 0)], 80)]
            mid = [spl([(0, 80), (0, 60), (-s * 3, 46), (-s * 13, 40), (-s * 3, 34), (0, 20), (0, 0)], 120)]
        return top, bot, mid

    for ch in "()[]{}":
        cp = D[ch]
        T, B, M = ends(ch)
        E = [np.array([[0, 0], [0, EH]], float)]
        X = np.concatenate([p for q in (T, B, M or [], E) for p in q])[:, 0]
        x0 = X.min() - PEN / 2 - 2.6
        adv = X.max() + PEN / 2 + 2.6 - x0
        con = int(12 * U)
        parts = []
        for nmx, Q, ext in (("b", B, 0), ("e", E, 1), ("m", M, 0), ("e2", E if M else None, 1), ("t", T, 0)):
            if Q is None:
                continue
            Q = [q - [x0, 0] for q in Q]
            h = max(q[:, 1].max() for q in Q)
            n = "m%04X.%s" % (cp, nmx)
            if nmx != "e2":
                add(n, part([q.copy() for q in Q], adv))
            else:
                n = "m%04X.e" % cp
            full = int(round((h + PEN) * U))
            parts.append((n, ext, 0 if nmx == "b" else con, 0 if nmx == "t" else con, full))
        VA[cm[cp]] = (parts, 0)
    for ch in "|‖":
        cp = D[ch]
        Q = [np.array([[0, 0], [0, EH]], float)] + ([np.array([[8.5, 0], [8.5, EH]], float)] if ch == "‖" else [])
        off = 2.6 + PEN / 2
        Q = [q + [off, 0] for q in Q]
        n = "m%04X.e" % cp
        add(n, part(Q, (8.5 if ch == "‖" else 0) + 2 * off))
        full = int(round((EH + PEN) * U))
        con = int(12 * U)
        VA[cm[cp]] = ([(n, 0, 0, con, full), (n, 1, con, con, full), (n, 0, con, 0, full)], 0)

    # root: tall version = foot + straight riser
    # ---- big operators
    def bigop(cp, c, name):
        q, a = fin(crop(C(c.m.copy(), c.ox, c.oy), 60), 2.4, 2.6)
        add(name, to_glyph(q, a))
        ys = np.where(c.m.any(1))[0]
        return (name, int((ys.max() - ys.min() + 1) / S * U))

    sg = cm[0x2211]
    i_ = NEW["∑"][0]
    q = (
        load(i_, scale=1.45, close=int(0.8 * S))
        if i_ != "d"
        else poly([[p if isinstance(p, str) else (p[0] * 1.45, p[1] * 1.45) for p in s_] for s_ in BASIC["∑"]], 995)
    )
    ys = np.where(q.m.any(1))[0]
    q.oy = int((ys.max() + ys.min()) / 2 + AX * S)
    VV[sg] = [(sg, int(57 * U)), bigop(0x2211, q, "uni2211.big")]

    def Ir(idx, H, n):
        L = [q + [0, AX - H / 2] for q in strokes(idx, H - PEN)]
        A = np.concatenate(L)
        L = [q + [2.6 - A[:, 0].min(), 0] for q in L]
        add(n, to_glyph(canv(L, 0, W=[np.full(len(q), PW["∫"]) for q in L]), A[:, 0].max() - A[:, 0].min() + 5.4))
        return (n, int(H * U))

    IN_ = list(BIGINT or TXT["∫"][:4])
    VV["m222B.s0"] = [Ir(IN_[k % len(IN_)], H, f"m222B.s{k}") for k, H in enumerate((70, 104, 150, 205))]
    cm[0x222B] = "m222B.s0"

    # ---- math alphabets -> the six handwritten variants of every letter and digit
    def V(ch, i):
        b = "uni%04X" % ord(ch) + (f".v{i}" if i else "")
        return b + ".f" if b + ".f" in have else b if b in have else None

    ALPH = [
        (0x1D434, 0),
        (0x1D468, 1),
        (0x1D49C, 2),
        (0x1D400, 3),
        (0x1D608, 4),
        (0x1D670, 5),
        (0x1D504, 1),
        (0x1D538, 2),
        (0x1D5A0, 3),
        (0x1D4D0, 4),
        (0x1D5D4, 5),
        (0x1D63C, 1),
        (0x1D56C, 2),
    ]
    HOLE = {
        0x1D455: 0x210E,
        0x1D49D: 0x212C,
        0x1D4A0: 0x2130,
        0x1D4A1: 0x2131,
        0x1D4A3: 0x210B,
        0x1D4A4: 0x2110,
        0x1D4A7: 0x2112,
        0x1D4A8: 0x2133,
        0x1D4AD: 0x211B,
        0x1D4BA: 0x212F,
        0x1D4BC: 0x210A,
        0x1D4C4: 0x2134,
        0x1D506: 0x212D,
        0x1D50B: 0x210C,
        0x1D50C: 0x2111,
        0x1D515: 0x211C,
        0x1D51D: 0x2128,
        0x1D53A: 0x2102,
        0x1D53F: 0x210D,
        0x1D545: 0x2115,
        0x1D547: 0x2119,
        0x1D548: 0x211A,
        0x1D549: 0x211D,
        0x1D551: 0x2124,
    }
    import string

    for b, v in ALPH:
        for k, ch in enumerate(string.ascii_uppercase + string.ascii_lowercase):
            cp = HOLE.get(b + k, b + k)
            cm[cp] = V(ch, v)
    for b, v in ((0x1D7CE, 1), (0x1D7D8, 2), (0x1D7E2, 3), (0x1D7EC, 4), (0x1D7F6, 5)):
        for d in range(10):
            cm[b + d] = V(str(d), v)
    GU = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΘΣΤΥΦΧΨΩ∇"
    GLw = "αβγδεζηθικλμνξοπρςστυφχψω∂εθκφρπ"
    for b, v in ((0x1D6E2, 0), (0x1D6A8, 1), (0x1D71C, 2), (0x1D756, 3), (0x1D790, 4)):
        for k, ch in enumerate(GU + GLw):
            n = cm.get(ord(ch))
            if n and v and f"{n}.v{v}" in have:
                n = f"{n}.v{v}"
            if n:
                cm[b + k] = n
    for a, b in {
        0x2217: 0x2A,
        0x223C: 0x7E,
        0x22C5: 0xB7,
        0x2219: 0xB7,
        0x2212: 0x2212,
        0x2032: 0x2032,
        0x2223: 0x7C,
        0x2225: 0x2016,
        0x27F9: 0x21D2,
        0x27F6: 0x2192,
        0x3D5: 0x3C6,
        0x2113: 0x6C,
    }.items():
        cm[a] = cm.get(b, cm.get(a))
    e = TTGlyphPen(None).glyph()
    for cp, w in {
        0x2061: 0,
        0x2062: 0,
        0x2063: 0,
        0x2064: 0,
        0x200B: 0,
        0x200A: 0.06,
        0x2009: 0.167,
        0x205F: 0.222,
        0x2005: 0.25,
        0x2004: 0.33,
        0x2002: 0.5,
        0x2003: 1,
        0x2006: 0.167,
        0x2007: 0.35,
        0x2008: 0.2,
        0x202F: 0.167,
    }.items():
        n = "sp%04X" % cp
        NG[n] = (e, int(w * 2000))
        cm[cp] = n
    # ---- heavier copies for sub/superscripts, so the pen line keeps its width when the text shrinks (feature ssty)
    SS = {}

    def heavy(n, r=0.30):
        cc, ends_, _ = g[n].getCoordinates(g)
        k = 0
        polys = []
        for e in ends_:
            polys.append(np.array(cc[k : e + 1], float) / U)
            k = e + 1
        A = np.concatenate(polys)
        y1 = A[:, 1].max() + 12
        x0 = A[:, 0].min() - 12
        W = int((A[:, 0].max() + 12 - x0) * S)
        H = int((y1 - A[:, 1].min() + 12) * S)
        m = np.zeros((H, W), np.uint8)
        # undo the slant: canvas frame is x-K*y
        cv2.fillPoly(
            m,
            [np.round(np.stack([(q[:, 0] - x0) * S, (y1 - q[:, 1]) * S], 1) * 16).astype(np.int32) for q in polys],
            1,
            cv2.LINE_8,
            4,
        )
        from skimage import measure

        d = cv2.GaussianBlur(sdf(m > 0).astype(np.float32), (0, 0), S * 0.35) + r * S
        p = TTGlyphPen(None)
        res = []
        for q in measure.find_contours(d, 0.0):
            if len(q) < 8:
                continue
            X = (q[:-1, 1] + 0.5) / S + x0
            Y = y1 - (q[:-1, 0] + 0.5) / S
            ar = 0.5 * np.sum(X * np.roll(Y, -1) - np.roll(X, -1) * Y)
            if abs(ar) < 1.2:
                continue
            sg_ = np.r_[0, np.cumsum(np.hypot(np.diff(np.r_[X, X[0]]), np.diff(np.r_[Y, Y[0]])))]
            L = sg_[-1]
            k_ = max(8, int(L / 1.9))
            u__ = np.arange(k_) * L / k_
            res.append((np.interp(u__, sg_, np.r_[X, X[0]]), np.interp(u__, sg_, np.r_[Y, Y[0]]), ar))
        if not res:
            return None
        rev = max(res, key=lambda t: abs(t[2]))[2] > 0
        for X, Y, ar in res:
            P = [(round(x * U), round(y * U)) for x, y in zip(X, Y)]
            P = P[::-1] if rev else P
            mid = (round((P[-1][0] + P[0][0]) / 2), round((P[-1][1] + P[0][1]) / 2))
            p.moveTo(mid)
            p.qCurveTo(*P, mid)
            p.closePath()
        return p.glyph()

    src = [
        cm[k]
        for k in list(range(0x30, 0x3A))
        + list(range(0x1D7CE, 0x1D800))
        + list(range(0x1D434, 0x1D4D0))
        + list(range(0x1D608, 0x1D6A4))
        + list(range(0x1D6C2, 0x1D7CA))
        + [0x2B, 0x2212, 0x3D, 0x28, 0x29, 0x221E, 0x210E]
        if k in cm
    ]
    for n in dict.fromkeys(src):
        if n in have and g[n].numberOfContours:
            t = heavy(n)
        else:
            t = None
        if t:
            NG[n + ".ss"] = (t, hm[n][0])
            SS[n] = n + ".ss"
    # ---- write
    order += list(NG)
    f.setGlyphOrder(order)
    for n, (gg, a) in NG.items():
        g.glyphs[n] = gg
        g.glyphOrder = order
        gg.recalcBounds(g)
        hm.metrics[n] = (a, getattr(gg, "xMin", 0) or 0)
    fe = (
        open(cfg.path("work", "font.fea"), encoding="utf8")
        .read()
        .replace(
            "languagesystem cyrl dflt;",
            "languagesystem cyrl dflt; languagesystem math dflt; languagesystem grek dflt;",
            1,
        )
    )
    fe += "\nfeature ssty { " + " ".join(f"sub {a} by {b};" for a, b in SS.items()) + " } ssty;"
    del f["GSUB"]
    addOpenTypeFeaturesFromString(f, fe)
    from fontTools.ttLib.tables._c_m_a_p import CmapSubtable

    cm = {k_: v_ for k_, v_ in cm.items() if v_}
    T = []
    for pid, eid, fmt in ((0, 3, 4), (0, 4, 12), (3, 1, 4), (3, 10, 12)):
        t = CmapSubtable.newSubtable(fmt)
        t.platformID, t.platEncID, t.language = pid, eid, 0
        t.cmap = {k: v for k, v in cm.items() if v and (fmt == 12 or k < 0x10000)}
        T.append(t)
    f["cmap"].tables = T
    u = u_ = lambda x: int(round(x * U))
    K0 = dict(
        ScriptPercentScaleDown=74,
        ScriptScriptPercentScaleDown=60,
        DelimitedSubFormulaMinHeight=2300,
        DisplayOperatorMinHeight=u(78),
        MathLeading=120,
        AxisHeight=u(AX),
        AccentBaseHeight=u(29),
        FlattenedAccentBaseHeight=u(52),
        SubscriptShiftDown=u(11),
        SubscriptTopMax=u(24),
        SubscriptBaselineDropMin=u(8),
        SuperscriptShiftUp=u(23),
        SuperscriptShiftUpCramped=u(19),
        SuperscriptBottomMin=u(11),
        SuperscriptBaselineDropMax=u(14),
        SubSuperscriptGapMin=u(8),
        SuperscriptBottomMaxWithSubscript=u(22),
        SpaceAfterScript=u(2.4),
        UpperLimitGapMin=u(5),
        UpperLimitBaselineRiseMin=u(8),
        LowerLimitGapMin=u(5),
        LowerLimitBaselineDropMin=u(38),
        StackTopShiftUp=u(24),
        StackTopDisplayStyleShiftUp=u(32),
        StackBottomShiftDown=u(24),
        StackBottomDisplayStyleShiftDown=u(32),
        StackGapMin=u(8),
        StackDisplayStyleGapMin=u(14),
        StretchStackTopShiftUp=u(24),
        StretchStackBottomShiftDown=u(32),
        StretchStackGapAboveMin=u(5),
        StretchStackGapBelowMin=u(5),
        FractionNumeratorShiftUp=u(20),
        FractionNumeratorDisplayStyleShiftUp=u(23),
        FractionDenominatorShiftDown=u(18),
        FractionDenominatorDisplayStyleShiftDown=u(32),
        FractionNumeratorGapMin=u(4),
        FractionNumDisplayStyleGapMin=u(6),
        FractionRuleThickness=u(PEN * 0.92),
        FractionDenominatorGapMin=u(4.5),
        FractionDenomDisplayStyleGapMin=u(6.5),
        SkewedFractionHorizontalGap=u(10),
        SkewedFractionVerticalGap=u(4),
        OverbarVerticalGap=u(5),
        OverbarRuleThickness=u(PEN * 0.92),
        OverbarExtraAscender=u(2),
        UnderbarVerticalGap=u(5),
        UnderbarRuleThickness=u(PEN * 0.92),
        UnderbarExtraDescender=u(2),
        RadicalVerticalGap=u(4),
        RadicalDisplayStyleVerticalGap=u(5),
        RadicalRuleThickness=u(PEN * 0.86),
        RadicalExtraAscender=u(2),
        RadicalKernBeforeDegree=u(4),
        RadicalKernAfterDegree=u(-12),
        RadicalDegreeBottomRaisePercent=58,
    )
    ital = {cm[0x222B]: u(5), "m222B.s1": u(8), "m222B.s2": u(10), "m222B.s3": u(12)}
    for n in set(v for k, v in cm.items() if v and (0x1D400 <= k < 0x1D7CC or k in HOLE.values())):
        if n in have and g[n].numberOfContours:
            ink = max([x for x, y in g[n].getCoordinates(g)[0] if y > u_(24)] or [0]) - hm[n][0]
            if ink > -u_(1.5):
                ital[n] = int(ink + u_(2.0))
    for a, b in SS.items():
        if a in ital:
            ital[b] = ital[a]
    allv = set(n for L in VV.values() for n, _ in L) | {p[0] for A, _ in VA.values() for p in A}
    buildMathTable(
        f,
        constants=K0,
        italicsCorrections=ital,
        extendedShapes=allv,
        minConnectorOverlap=u(3),
        vertGlyphVariants=VV,
        vertGlyphAssembly=VA,
    )
    nt = f["name"]
    for r in nt.names[:]:
        s = r.toUnicode()
        r.string = {1: FAM, 3: PS + ";" + cfg.VERSION, 4: FAM, 5: "Version " + cfg.VERSION, 6: PS}.get(r.nameID, s)
    o = f["OS/2"]
    o.ulUnicodeRange2 |= (1 << 6) | (1 << 5) | (1 << 25)
    o.ulUnicodeRange3 |= 1 << 25
    f["head"].fontRevision = float(cfg.VERSION)
    f["maxp"].numGlyphs = len(order)
    f.save(cfg.RAWM)
    print(PS, len(order), "glyphs", len(cm), "chars")
