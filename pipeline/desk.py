"""De-slanted, enlarged view of a region of a page: S px per unit, ink where the value is above 1."""

import cfg
import cv2
import numpy as np

S = 6
K = cfg.SLANT
UP = 70
DN = 48
_F = {}


def fld(pg):
    if pg not in _F:
        _F[pg] = np.load(cfg.path("work", "pg", pg + ".npy")).astype(np.float32)
    return _F[pg]


def desk(pg, y0, x0, x1, up=UP, dn=DN, k=K):
    """y0: writing line; x0..x1: columns at the writing line (x' = x + k*(y-y0))"""
    q = fld(pg)
    W = int((x1 - x0) * S)
    H = int((up + dn) * S)
    v = cv2.warpAffine(
        q,
        np.float32([[1 / S, -k / S, x0 + k * up], [0, 1 / S, y0 - up]]),
        (W, H),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderValue=0,
    )
    v = cv2.GaussianBlur(v, (0, 0), S * 0.5)
    loc = cv2.dilate(v, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (S * 4 + 1, S * 4 + 1)))
    loc = cv2.GaussianBlur(loc, (0, 0), S * 1.5)
    return v / np.maximum(0.2, np.minimum(0.48 * loc, 0.5))
