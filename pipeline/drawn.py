"""Brackets, bars and root signs drawn by formula: used when there is no photographed one."""

import numpy as np
import cfg

PEN = cfg.PEN
AX = 14.0  # AX: height of the math axis (middle of brackets, bar of a fraction)


def wob(rng, h, a):
    ph = rng.uniform(0, 2 * np.pi, 3)
    k = np.array([1, 2.2, 3.7]) * rng.uniform(0.8, 1.2, 3)
    am = np.array([1, 0.55, 0.3]) * a
    return lambda t: sum(am[i] * np.sin(2 * np.pi * k[i] * t / 2 + ph[i]) for i in range(3))


def spl(P, n=160):
    from scipy.interpolate import PchipInterpolator

    P = np.array(P, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    u = np.linspace(0, d[-1], n)
    return np.stack([PchipInterpolator(d, P[:, 0])(u), PchipInterpolator(d, P[:, 1])(u)], 1)


def shape(ch, h, sd):
    rng = np.random.RandomState(sd)
    t = np.linspace(0, 1, 200)
    top = AX + h / 2
    y = top - h * t
    a = 0.35 + 0.0035 * h
    n = wob(rng, h, a)
    lean = (0.13 if ch in "|‖" else 0.20) * max(0, 1 - (h - 54) / 150)
    if ch in "()":
        W = 6.5 + 0.05 * h
        b = np.sin(np.pi * np.clip(t, 0, 1)) ** 0.62
        x = W * (1 - b) if ch == "(" else W * b
        P = [np.stack([x + n(t), y], 1)]
    elif ch in "|‖":
        P = [np.stack([n(t) * 1.2, y], 1)]
        if ch == "‖":
            m = wob(rng, h, a)
            P.append(np.stack([8.5 + m(t), y + rng.uniform(-1, 1)], 1))
    elif ch in "[]⌈⌉⌊⌋":
        L = 8 + 0.03 * h
        s = 1 if ch in "[⌈⌊" else -1
        P = [np.stack([n(t), y], 1)]
        x0, x1 = P[0][0, 0], P[0][-1, 0]
        if ch in "[]⌈⌉":
            P.append(
                spl(
                    [
                        (x0 - s * 0.6, top + 0.2),
                        (x0 + s * L * 0.5, top + rng.uniform(-0.2, 0.6)),
                        (x0 + s * L, top + rng.uniform(0, 1.2)),
                    ],
                    30,
                )
            )
        if ch in "[]⌊⌋":
            P.append(
                spl(
                    [
                        (x1 - s * 0.6, top - h),
                        (x1 + s * L * 0.5, top - h + rng.uniform(-0.4, 0.4)),
                        (x1 + s * L, top - h + rng.uniform(0, 1.4)),
                    ],
                    30,
                )
            )
    elif ch in "{}":
        W = 13 + 0.035 * h
        r = min(0.12, 9 / h + 0.02)
        c = 0.5
        Q = [
            (W, 0),
            (W * 0.66, r * 0.12),
            (W * 0.5, r * 0.8),
            (W * 0.47, r * 1.8),
            (W * 0.46, 0.3),
            (W * 0.42, c - r * 1.2),
            (W * 0.30, c - r * 0.35),
            (0, c),
            (W * 0.30, c + r * 0.35),
            (W * 0.44, c + r * 1.2),
            (W * 0.48, 0.7),
            (W * 0.49, 1 - r * 1.8),
            (W * 0.54, 1 - r * 0.8),
            (W * 0.70, 1 - r * 0.12),
            (W * 1.03, 1),
        ]
        q = spl([(x * 0.9, top - h * v) for x, v in Q], 260)
        tt = (top - q[:, 1]) / h
        q[:, 0] += n(tt) * 0.8
        P = [q]
        if ch == "}":
            q[:, 0] = W - q[:, 0]
    elif ch in "⟨⟩":
        W = 7 + 0.09 * h
        s = 1 if ch == "⟨" else -1
        P = [np.array([[W, top], [0, AX], [W, top - h]]) * [s, 1]]
    elif ch == "√":
        B = AX - h / 2
        W = 15 + 0.17 * h
        x = lambda v: v * W
        P = [
            spl([(0, B + h * min(0.58, 30 / h)), (x(0.10), B + h * min(0.60, 32 / h)), (x(0.30), B)], 40),
            spl([(x(0.30), B), (x(0.62) + rng.uniform(-0.4, 0.4), B + h * 0.55), (x(0.93), top - 1.2)], 60),
            np.array([[x(0.93), top - 1.2], [W + 0.5, top - PEN / 2]]),
        ]
    for q in P:
        q[:, 0] += lean * (q[:, 1] - AX) * (1 if ch != "√" else 0)
    return P
