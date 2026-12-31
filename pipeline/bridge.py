"""Gaps left in a pen line where the printed grid was removed."""

import numpy as np
import cv2
from skimage.morphology import skeletonize

S = 6


def bridges(m, f):
    """gaps in a pen line that still carry faint ink: list of (p,q) in pixel coords (x,y)"""
    sk = skeletonize(m)
    ys, xs = np.where(sk)
    K = np.ones((3, 3), np.uint8)
    nb = cv2.filter2D(sk.astype(np.uint8), -1, K) - 1
    ep = [(x, y) for x, y in zip(xs, ys) if nb[y, x] == 1]
    n, l = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    P = np.stack([xs, ys], 1).astype(float)
    out = []

    def tang(e):  # outward direction at the end point
        d = np.hypot(P[:, 0] - e[0], P[:, 1] - e[1])
        q = P[(d < 3.2 * S) & (d > 1.2 * S)]
        if not len(q):
            return None
        v = np.array(e) - q.mean(0)
        return v / (np.hypot(*v) + 1e-6)

    T = [tang(e) for e in ep]
    cand = []

    def ok(p, q, cap):
        L = np.hypot(q[0] - p[0], q[1] - p[1])
        k = max(2, int(L))
        xi = np.linspace(p[0], q[0], k + 1).round().astype(int)
        yi = np.linspace(p[1], q[1], k + 1).round().astype(int)
        on = m[yi, xi]
        gap = ~on
        if gap.sum() < 0.3 * S or gap.sum() > cap * S or np.abs(np.diff(on.astype(int))).sum() != 2:
            return None
        g = f[yi, xi][gap]
        return None if g.mean() < (0.3 if cap > 2.5 else 0.42) or g.min() < 0.1 else L - 3 * S * g.mean()

    for i, e in enumerate(ep):
        if T[i] is None:
            continue
        for j in range(i):
            if T[j] is None:
                continue
            v = np.array(ep[j], float) - e
            L = np.hypot(*v)
            if L < 1.2 * S or L > 9 * S:
                continue
            if v @ T[i] < 0.5 * L or -(v @ T[j]) < 0.5 * L:
                continue
            sc = ok(e, ep[j], 6.5)
            if sc is not None:
                cand.append((sc, i, j))
    used = set()
    for sc, i, j in sorted(cand):
        if i in used or j in used:
            continue
        used |= {i, j}
        out.append((ep[i], ep[j]))
    for i, e in enumerate(ep):  # end point almost touching another stroke
        if i in used or T[i] is None:
            continue
        d = np.hypot(P[:, 0] - e[0], P[:, 1] - e[1])
        best = None
        for j in np.where((d > 1.6 * S) & (d < 5 * S))[0]:
            v = P[j] - np.array(e)
            if v @ T[i] < 0.86 * d[j]:
                continue
            sc = ok(e, P[j], 1.6)
            if sc is not None and (best is None or sc < best[0]):
                best = (sc, tuple(P[j]))
        if best:
            out.append((e, best[1]))
    # drop duplicates
    u = []
    for a, b in out:
        c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if all(np.hypot(c[0] - (p[0] + q[0]) / 2, c[1] - (p[1] + q[1]) / 2) > 2.5 * S for p, q in u):
            u.append((a, b))
    return u
