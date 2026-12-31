"""Rows of separate characters -> samples.
layout.ROWS = [dict(pg='A', ch='а', y=(100,150), x=(0,900)), ...]   one character repeated along the row
              [dict(pg='A', ch='АаБбВв', ...)]                         several characters: one drawing of each, in this order
 options: gap (3) distance that separates two characters, px; join smaller for tight rows, larger for ї ! ? : = № %
          slant (cfg.SLANT) lean used to group the pieces; amin (18) smallest area; base: y of the writing line; top: keep only things above this y
Coordinates: read them from work/view/page_<pg>.png. Rows already taken are skipped, so new ones can be added at any time (--reset starts again).
"""

import sys
import os
import cfg
import store
import cv2
import numpy as np
from desk import desk, fld, S, K

Z = 4
XLOW = "аеєжзийіїклмнопстхчшьюявгacemnorsuvwxzi"
XDESC = "руцщgpqyjзд"
TALLD = "фf"  # letters without a tail / with a tail / tall with a tail
UDESC = "ДЦЩQ"
_C = {}


def components(pg):
    if pg not in _C:
        u = cv2.GaussianBlur(cv2.resize(fld(pg), None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC), (0, 0), Z * 0.4)
        loc = cv2.GaussianBlur(cv2.dilate(u, np.ones((Z * 4 + 1, Z * 4 + 1))), (0, 0), Z * 1.2)
        _C[pg] = cv2.connectedComponentsWithStats(
            (u > np.maximum(0.24, np.minimum(0.42 * loc, 0.5))).astype(np.uint8), connectivity=8
        )
    return _C[pg]


def groups(r):
    n, l, st, ce = components(r["pg"])
    y0, y1 = r["y"]
    x0, x1 = r.get("x", (0, 1e9))
    sl = r.get("slant", K)
    gap = r.get("gap", 3)
    it = []
    flat = set("≈~=−-№%±≤≥→←⇒⇐ґїійЇЙij")
    for j in range(1, n):
        x, y, w, h = st[j, :4] / Z
        a = st[j, 4] / Z / Z
        cx, cy = ce[j] / Z
        if (
            a < (1.2 if set(r["ch"]) & flat else 3)
            or not (y0 < cy < y1 and x0 < cx < x1)
            or w > r.get("wmax", 95)
            or h > r.get("hmax", 100)
        ):
            continue
        if h < 2.2 and w > 5 and not set(r["ch"]) & flat:
            continue  # crumbs of the printed lines
        if "top" in r and cy > r["top"]:
            continue
        sx, sy, sw, sh = st[j, :4]
        yy, xx = np.where(l[sy : sy + sh, sx : sx + sw] == j)
        d = (xx + sx) / Z + sl * ((yy + sy) / Z - (y0 + y1) / 2)
        it.append([d.min(), d.max(), x, x + w, y, y + h, a, [j]])
    it.sort(key=lambda t: t[0])
    G = []
    for t in it:
        if G and t[0] < G[-1][1] + gap:
            p = G[-1]
            p[1] = max(p[1], t[1])
            p[2] = min(p[2], t[2])
            p[3] = max(p[3], t[3])
            p[4] = min(p[4], t[4])
            p[5] = max(p[5], t[5])
            p[6] += t[6]
            p[7] = p[7] + t[7]
        else:
            G.append(t)
    return [t for t in G if t[6] >= r.get("amin", 18 if len(set(r["ch"]) & set(".,'’:;-")) == 0 else 5)]


def cut(pg, ch, t):
    n, l, st, ce = components(pg)
    xa, xb, ya, yb = t[2:6]
    b0 = int(round(yb))
    up = int(yb - ya) + 10
    xs0 = int(xa - abs(K) * up) - 8
    xs1 = int(xb + abs(K) * up) + 8
    f = desk(pg, b0, xs0, xs1, up=up, dn=8)
    X0, X1, Y0, Y1 = [max(0, int(v * Z)) for v in (xa - 3, xb + 3, ya - 3, yb + 3)]
    R = cv2.dilate(np.isin(l[Y0:Y1, X0:X1], t[7]).astype(np.uint8) * 255, np.ones((5, 5)))
    R = cv2.warpAffine(
        R,
        np.float32([[Z / S, -K * Z / S, (xs0 + K * up) * Z - X0], [0, Z / S, (b0 - up) * Z - Y0]]),
        (f.shape[1], f.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    m = (f > 1) & (R > 60)
    ys, xs = np.where(m)
    if not len(ys):
        return None
    return dict(
        ch=ch,
        src=f"{pg}:{ch}:{int(xa)}",
        pg=pg,
        f=np.clip(np.where(R > 60, f, 0), 0, 4).astype(np.float16),
        mask=m,
        cl=int(xs.min()),
        cr=int(xs.max()),
        base=float(ys.max()),
        xh=None,
        first=True,
        last=True,
        box=True,
        top=ya,
        bot=yb,
        x=(xa + xb) / 2,
        yb0=b0,
        up=up,
    )


def baselines(out, given):
    """letters with a tail: the writing line is found from the height of the letters without one on the same page"""
    for pg in {o["pg"] for o in out}:
        P = [o for o in out if o["pg"] == pg]
        med = lambda s, k: (lambda v: float(np.median(v)) if v else None)(
            [o["bot"] - o["top"] for o in P if o["ch"] in s]
        )
        xh = med("аеимнопсткacemnorsuvwxz", 0) or 29.0
        cap = med("АБВЕИКЛМНОПРСТABDEFHIKLMNOPRSTUV", 0) or xh * 1.75
        tall = med("вбhklbd", 0) or xh * 1.7
        for o in P:
            c = o["ch"]
            b = given.get(id(o))
            if b is None:
                b = (
                    o["top"] + xh
                    if c in XDESC
                    else o["top"] + tall if c in TALLD else o["top"] + cap if c in UDESC else None
                )
            if b is not None and b <= o["bot"] + 4:
                o["base"] = float((b - o["yb0"] + o["up"]) * S)
            if c.isalpha() and c.islower() and ord(c) < 0x530 and ord(c) > 0x40 and not 0x370 <= ord(c) < 0x400:
                o["xh"] = xh
        print("page", pg, "x-height", round(xh, 1), "capitals", round(cap, 1))


if __name__ == "__main__":
    if "--reset" in sys.argv:
        for f in (store.F, store.J):
            if os.path.exists(f):
                os.remove(f)
    SA = store.load()
    D = store.done()
    N0 = len(SA)
    out = []
    giv = {}
    for r in cfg.layout()["ROWS"]:
        k = store.key("row", r)
        if k in D:
            continue
        G = groups(r)
        D.append(k)
        if len(r["ch"]) > 1 and len(G) != len(r["ch"]):
            print(f"!! row {r['ch']!r}: {len(G)} drawings found, {len(r['ch'])} expected - change gap/amin/x/y")
        for i, t in enumerate(G):
            c = r["ch"] if len(r["ch"]) == 1 else r["ch"][i] if i < len(r["ch"]) else None
            if c is None:
                break
            o = cut(r["pg"], c, t)
            if o:
                out.append(o)
                if "base" in r:
                    giv[id(o)] = r["base"]
        print(r["pg"], r["ch"], len(G))
    baselines(out, giv)
    for o in out:
        for k in ("top", "bot", "yb0", "up"):
            o.pop(k)
    store.save(SA + out, D)
    print("samples:", N0, "+", len(out))
