"""Letters cut out of joined words (optional: gives real joins and more variety).
layout.WORDS = [('A', 262, 'мама', [100,138,170,208,240]), ...]   page, y of the writing line, letters ('_' = skip), cuts between them (one more than letters)
Read the cuts from the ruler picture: python3 pipeline/words.py --ruler A 262 90 420   ->  work/view/ruler.png (columns are de-slanted, so a cut is a straight vertical line)
"""

import sys
import cfg
import store
import cv2
import numpy as np
from desk import desk, fld, S, K, UP
from osdep import imwrite

DESC = set("рудфзцщgjpqyQ,;")
TALL = set("вбdfhklbtії й".replace(" ", ""))
XH = set("аегєжиклмнопстхчшьюяґacemnorsuvwxz")
PARTS = set("іїйіijЇЙ")


def comps(m):
    n, l, st, c = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return n, l, st, c


def refine(f, cx, x0, lo, hi):
    """cut near cx: low-ink column just left of next stem, inside x-height band"""
    band = (f[lo:hi] > 1).sum(0).astype(float)
    band = cv2.GaussianBlur(band[None, :], (0, 0), S * 0.4)[0]
    c = int((cx - x0) * S)
    r = int(4.5 * S)
    a = max(0, c - r)
    b = min(len(band) - 1, c + r)
    pos = np.arange(a, b)
    cost = band[a:b] + 0.35 * np.abs(pos - c)
    j = a + int(np.argmin(cost))
    base = band[j]
    # push right to the next stem
    lim = min(len(band) - 1, j + 3 * S)
    while j < lim and band[j + 1] <= base + 0.8 * S:
        j += 1
    return j


G = []


def add_word(pg, y0, txt, cuts, wi):
    """cut near the given columns, give loose pieces (dots, accents) to the right letter, find the writing line and the x-height of the word"""
    x0 = cuts[0] - 26
    x1 = cuts[-1] + 26
    f = desk(pg, y0, x0, x1)
    m = f > 1
    b0 = UP * S
    lo, hi = b0 - 26 * S, b0 + 3 * S
    cc = []
    for i, c in enumerate(cuts):
        if i in (0, len(cuts) - 1):
            cc.append(int((c - x0) * S))
        else:
            cc.append(refine(f, c, x0, lo, hi))
    N = len(txt)
    cut = m.copy()
    ybl = b0 + 4 * S
    for c in cc:
        cut[:ybl, max(0, c - 1) : c + 1] = False
    n, l, st, ce = comps(cut)
    H, Wd = m.shape
    cell = np.zeros(Wd, int) - 1
    for i in range(N):
        cell[cc[i] : cc[i + 1]] = i
    owner = {}
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if a < S * S * 5:
            continue
        sub = l[y : y + h, x : x + w] == j
        yy = max(0, ybl - y)
        up = sub[:yy]
        colsum = up.sum(0) if up.size and up.any() else sub.sum(0) * 0
        cnt = {}
        for xx in range(w):
            k = cell[x + xx]
            if colsum[xx]:
                cnt[k] = cnt.get(k, 0) + colsum[xx]
        if not cnt:  # wholly below baseline -> foreign
            continue
        if len([k for k, v in cnt.items() if v > S * S * 6]) > 1:
            owner[j] = "split"
        else:
            owner[j] = max(cnt, key=cnt.get)
    masks = [np.zeros_like(m) for _ in range(N)]
    for j, o in owner.items():
        x, y, w, h, a = st[j]
        touch = y <= 1 or y + h >= H - 1
        if o == "split":
            for i in range(N):
                masks[i][:, cc[i] : cc[i + 1]] |= (l == j)[:, cc[i] : cc[i + 1]]
        elif o >= 0:
            masks[o] |= l == j
    # accents
    marks = []
    for i in range(N):
        n2, l2, s2, c2 = comps(masks[i])
        if n2 <= 1:
            continue
        # main comp = biggest touching x-height zone
        zone = [(l2[b0 - 24 * S : b0 + 2 * S] == j).sum() for j in range(1, n2)]
        main = 1 + int(np.argmax(zone))
        keep = l2 == main
        d = cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 3)
        for j in range(1, n2):
            if j == main:
                continue
            cmp = l2 == j
            dist = d[cmp].min() / S
            bot = (s2[j, 1] + s2[j, 3] - b0) / S
            top = (s2[j, 1] - b0) / S
            if bot < -20 and top < -24 and txt[i] not in "бБПТГ" and txt[i].islower():
                if s2[j, 1] > 1 and s2[j, 4] < S * S * 110:
                    marks.append((cmp, c2[j][0]))
                continue
            if (
                dist < (9 if txt[i].isupper() else 3.2)
                and not (s2[j, 1] <= 1 or s2[j, 1] + s2[j, 3] >= H - 1)
                and top < 4
            ):
                keep |= cmp
        masks[i] = keep
    for i in range(N):
        if txt[i] in PARTS:
            mid = (cc[i] + cc[i + 1]) / 2
            c = [(abs(cx - mid), k) for k, (cm, cx) in enumerate(marks)]
            c.sort()
            need = {"ї": 2}.get(txt[i], 1)
            for dd, k in c[:need]:
                if dd < 16 * S:
                    masks[i] |= marks[k][0]
    # baseline & x height
    pts = []
    tops = []
    for i, ch in enumerate(txt):
        if ch == "_" or not masks[i].any():
            continue
        ys = np.where(masks[i].any(1))[0]
        if ch not in DESC and ch not in "ДЖЗ":
            pts.append(((cc[i] + cc[i + 1]) / 2, ys.max()))
        if ch in XH:
            tops.append(((cc[i] + cc[i + 1]) / 2, ys.min()))
    if not pts:
        pts = [((cc[0] + cc[-1]) / 2, b0)]
    P = np.array(pts, float)
    if len(P) >= 4:
        sl = [(P[a, 1] - P[b, 1]) / (P[a, 0] - P[b, 0]) for a in range(len(P)) for b in range(a)]
        s = float(np.clip(np.median(sl), -0.12, 0.12))
    else:
        s = 0.0
    ic = float(np.median(P[:, 1] - s * P[:, 0]))
    xh = None
    if tops:
        xh = float(np.median([(s * x + ic - y) for x, y in tops])) / S
    for i, ch in enumerate(txt):
        if ch == "_" or not masks[i].any():
            continue
        xc = (cc[i] + cc[i + 1]) / 2
        base = s * xc + ic
        ys = np.where(masks[i].any(1))[0]
        if ch not in DESC and ch not in "ДЖЗ":
            base = 0.65 * ys.max() + 0.35 * base
        nl = i + 1 < N
        pl = i > 0
        G.append(
            dict(
                ch=ch,
                src=f"{pg}{wi}:{txt}:{i}",
                pg=pg,
                f=f,
                mask=masks[i],
                cl=cc[i],
                cr=cc[i + 1],
                base=base,
                xh=xh,
                last=not nl,
                first=not pl,
            )
        )


def strip(pg, y0, x0, x1, up=58, dn=34, s=4, k=K):
    """deskewed view; x' = x + k*(y-y0). ruler is in x' coords"""
    q = fld(pg)
    n = np.exp(-q * 1.5) * 255
    n = n.astype(np.uint8)
    W = (x1 - x0) * s
    H = (up + dn) * s
    # dst(X,Y)-> src: y=Y/s+y0-up ; x = X/s+x0 - k*(y-y0)
    M = np.float32([[1 / s, -k / s, x0 + k * up], [0, 1 / s, y0 - up]])
    v = cv2.warpAffine(n, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=255)
    v = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
    for x in range((x0 + 4) // 5 * 5, x1, 5):
        X = (x - x0) * s
        if x % 10 == 0:
            ov = v[:, X : X + 1].astype(int)
            v[:, X : X + 1] = (ov * 0.6 + np.array((60, 60, 255) if x % 50 == 0 else (255, 170, 90)) * 0.4).astype(
                np.uint8
            )
        if x % 20 == 0:
            cv2.putText(v, str(x), (X - 9, 10), 0, 0.38, (0, 0, 200), 1, cv2.LINE_AA)
    Y = up * s
    v[Y : Y + 1] = (0, 160, 0)
    cv2.putText(v, f"{pg}{y0}", (2, H - 4), 0, 0.4, (0, 120, 0), 1)
    return v


def ruler(specs, out, w=330, s=4, **kw):
    rows = []
    for sp in specs:
        pg, y0, x0, x1 = sp[:4]
        x = x0
        while x < x1 - 25:
            e = min(x1, x + w)
            st = strip(pg, y0 + (round((x - x0) * sp[4]) if len(sp) > 4 else 0), x, e, s=s, **kw)
            if st.shape[1] < w * s:
                st = cv2.copyMakeBorder(st, 0, 0, 0, w * s - st.shape[1], cv2.BORDER_CONSTANT, value=(230, 230, 230))
            rows += [st, np.full((3, w * s, 3), 90, np.uint8)]
            x += w - 20
    imwrite(out, np.vstack(rows))
    print(out, np.vstack(rows).shape)


if __name__ == "__main__":
    if "--ruler" in sys.argv:
        i = sys.argv.index("--ruler")
        pg, y, x0, x1 = sys.argv[i + 1], *[int(v) for v in sys.argv[i + 2 : i + 5]]
        ruler([(pg, y, x0, x1)], cfg.path("work", "view", "ruler.png"))
        sys.exit()
    SA = store.load()
    D = store.done()
    N0 = len(SA)
    out = []
    for i, w in enumerate(cfg.layout()["WORDS"]):
        k = store.key("word", w)
        if k in D:
            continue
        pg, y, t, c = w[:4]
        assert len(c) == len(t) + 1, ("cuts must be one more than letters", w)
        add_word(pg, y, t, c, i)
        D.append(k)
    for g in G:
        ys, xs = np.where(g["mask"])
        pad = 3 * S
        a, b, c, d = max(0, ys.min() - pad), ys.max() + pad, max(0, xs.min() - pad), xs.max() + pad
        out.append(
            dict(
                ch=g["ch"],
                src="word:" + g["src"],
                pg=g["pg"],
                f=np.clip(g["f"][a:b, c:d], 0, 4).astype(np.float16),
                mask=g["mask"][a:b, c:d],
                cl=int(g["cl"] - c),
                cr=int(g["cr"] - c),
                base=float(g["base"] - a),
                xh=g["xh"],
                first=g["first"],
                last=g["last"],
                box=False,
            )
        )
    store.save(SA + out, D)
    print("samples:", N0, "+", len(out))
