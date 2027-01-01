"""Tall brackets, bars and integral signs -> one pen line each (data/brackets.pkl).
layout.BRACKETS = [('()', 3, 'B', y0, y1, x0, x1), ...]   sign pair '()', '[]', '{}' or '|', '∫'; height in squares; page; the area of the row
Draw every row in pairs with 2 free squares between the brackets. An orange dot on the review picture = the traced line left the ink: do not use that one.
"""

import cfg
import cv2
import pickle
import numpy as np
from desk import fld
from osdep import imwrite
from skimage.graph import route_through_array

OUT = []
for chs, n, pg, y0, y1, x0, x1 in cfg.layout()["BRACKETS"]:
    y0, y1, x0, x1 = [max(0, int(v)) for v in (y0, y1, x0, x1)]
    q = fld(pg)[y0:y1, x0:x1]
    Z = 3
    u = cv2.GaussianBlur(cv2.resize(q, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC), (0, 0), Z * 0.55)
    m = (u > 0.17).astype(np.uint8)
    N, l, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    I = []
    H = y1 - y0
    for j in range(1, N):
        x, y, w, h, a = st[j] / Z
        a = st[j, 4] / Z / Z
        mx = u[l == j].max()
        if a < 7 or mx < 0.35:
            continue
        I.append([x, x + w, y, y + h, a, [j]])
    I.sort()
    G = []
    for t in I:
        if G and t[0] < G[-1][1] + (1.5 if chs != "|" else 2):
            p = G[-1]
            p[0] = min(p[0], t[0])
            p[1] = max(p[1], t[1])
            p[2] = min(p[2], t[2])
            p[3] = max(p[3], t[3])
            p[4] += t[4]
            p[5] += t[5]
        else:
            G.append(t)
    G = [g for g in G if g[3] - g[2] > 0.72 * n * 31]
    k = 0
    for g in G:
        X0 = max(0, int(g[0] * Z) - 9)
        X1 = int(g[1] * Z) + 9
        sub = u[:, X0:X1]
        M = np.isin(l[:, X0:X1], g[5])
        ys, xs = np.where(M)
        h = ys.max() - ys.min()
        T = ys < ys.min() + 0.10 * h
        B = ys > ys.max() - 0.10 * h
        mid = (ys > ys.min() + 0.3 * h) & (ys < ys.max() - 0.3 * h)
        xm = np.median(xs[mid]) if mid.any() else xs.mean()

        def pick(mask, side):
            yy, xx = ys[mask], xs[mask]
            if side == "r":
                i = np.argmax(xx)
            elif side == "l":
                i = np.argmin(xx)
            elif side == "t":
                i = np.argmin(yy)
            else:
                i = np.argmax(yy)
            return int(yy[i]), int(xx[i])

        # which bracket of the pair
        xt = xs[T].mean()
        xb = xs[B].mean()
        xx_ = (xt + xb) / 2
        if chs == "|":
            ch = "|"
            a, b = pick(T, "t"), pick(B, "b")
        elif chs == "∫":
            ch = "∫"
            a, b = pick(T, "r"), pick(ys > ys.max() - 0.18 * h, "l")
        elif chs == "()":
            ch = "(" if xx_ > xm else ")"
            a, b = pick(T, "t"), pick(B, "b")
        elif chs == "[]":
            ch = "[" if xx_ > xm else "]"
            sd = "r" if ch == "[" else "l"
            a, b = pick(T, sd), pick(B, sd)
        else:
            c_ = (ys > ys.min() + 0.4 * h) & (ys < ys.min() + 0.62 * h)
            left = xm - xs[c_].min()
            right = xs[c_].max() - xm
            ch = "{" if left > right else "}"
            sd = "r" if ch == "{" else "l"
            a, b = pick(ys < ys.min() + 0.14 * h, sd), pick(ys > ys.max() - 0.14 * h, sd)
        if len(chs) == 2 and len(G) % 2 == 0 and ch != chs[k % 2]:  # the row is made of pairs, so the order decides
            ch = chs[k % 2]
            sd = "r" if ch in "([{" else "l"
            if ch in "[]":
                a, b = pick(T, sd), pick(B, sd)
            elif ch in "{}":
                a, b = pick(ys < ys.min() + 0.14 * h, sd), pick(ys > ys.max() - 0.14 * h, sd)
        cost = 1 / (0.035 + np.clip(np.where(M, sub, sub * 0.45), 0, 1.0))
        pth, _ = route_through_array(cost, a, b, fully_connected=True, geometric=True)
        pth = np.array(pth, float)
        x = pth[:, 1] / Z
        y = pth[:, 0] / Z
        ink = sub[pth[:, 0].astype(int), pth[:, 1].astype(int)]
        OUT.append(
            dict(
                ch=ch,
                n=n,
                pg=pg,
                k=k,
                x=x,
                y=-y,
                cov=float((ink > 0.17).mean()),
                raw=(fld(pg)[y0:y1, x0:x1][:, max(0, int(g[0]) - 3) : int(g[1]) + 4]),
                off=X0 / Z - max(0, int(g[0]) - 3),
            )
        )
        k += 1
pickle.dump(OUT, open(cfg.path("data", "brackets.pkl"), "wb"))
print(len(OUT), "signs")
from collections import Counter

print(sorted(Counter((o["ch"], o["n"]) for o in OUT).items()))


# review: raw ink in grey, traced path in red
def sheet(chs, fn, z=1.6):
    R = []
    for n in range(1, 16):
        T = []
        for i, o in enumerate(OUT):
            if o["n"] != n or o["ch"] not in chs:
                continue
            v = cv2.resize(
                (255 * np.exp(-o["raw"] * 1.6)).astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC
            )
            v = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
            pts = np.stack([(o["x"] + o["off"]) * z, -o["y"] * z], 1)
            w = cv2.copyMakeBorder(v, 14, 0, 0, 34, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            pts[:, 1] += 14
            cv2.polylines(w, [np.round(pts * 8).astype(np.int32)], False, (0, 0, 255), 1, cv2.LINE_AA, 3)
            cv2.putText(w, str(i), (0, 11), 0, 0.36, (150, 60, 0), 1, cv2.LINE_AA)
            if o["cov"] < 0.93:
                cv2.circle(w, (w.shape[1] - 8, 8), 4, (0, 140, 255), -1)
            T.append(w)
        if T:
            h = max(t.shape[0] for t in T)
            R.append(
                np.hstack(
                    [
                        cv2.copyMakeBorder(t, 0, h - t.shape[0] + 4, 0, 2, cv2.BORDER_CONSTANT, value=(235, 235, 235))
                        for t in T
                    ]
                )
            )
    if not R:
        return
    W = max(r.shape[1] for r in R)
    im = np.vstack(
        [cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in R]
    )
    imwrite(fn, im)
    print(fn, im.shape)


for s_, f_ in (("()", "round"), ("[]", "square"), ("{}", "curly"), ("|∫", "bars")):
    sheet(s_, cfg.path("work", "view", f"brackets_{f_}.png"))
