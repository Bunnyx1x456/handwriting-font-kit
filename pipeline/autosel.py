"""First choice of samples -> data/auto.json, and review sheets of everything -> work/view/review_*.png (green frame = chosen).
Look at every sheet, then correct the choice by hand in selection.py."""

import json
import os
import cfg
import store
import cv2
import pickle
import numpy as np
from osdep import label_font
from PIL import Image, ImageDraw

S = 6
K = cfg.SLANT
SA = store.load()
T = [1.4, 1.75, 2.1, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10, 12, 14]
RESIZED = set("№%&@νγμθξυφβσΩψπω∆∑√!?/\\ΘΨ≈~*∞<>≤≥=≠→←⇒⇐+−-–—.,:'’")


def pieces(m):
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return int((st[1:, 4] > 2.5 * S * S).sum())


def feat(s):
    m = s["mask"]
    ys, xs = np.where(m)
    f = s["f"][m].astype(np.float32)
    return [np.ptp(ys) / S, np.ptp(xs) / S, m.sum() / S / S, min(3.0, float(np.median(f)))]


def choose(L, n):
    if len(L) <= 2:
        return L
    F = np.array([feat(SA[i]) for i in L])
    P = np.array([pieces(SA[i]["mask"]) for i in L])
    mode = int(np.bincount(P).argmax())
    me = np.median(F[:, :3], 0)
    sp = np.maximum(np.median(np.abs(F[:, :3] - me), 0) * 1.48, 0.05 * me + 0.3)
    z = np.abs((F[:, :3] - me) / sp).max(1) + 2.5 * (P != mode)
    o = sorted(range(len(L)), key=lambda j: (z[j] > 2.4, z[j] > 2.4 and z[j], -F[j, 3]))
    return [L[j] for j in o[:n]]


def slanted(m, z):
    h, w = m.shape
    e = int(abs(K) * h) + 4
    v = cv2.warpAffine(
        m.astype(np.uint8) * 255, np.float32([[1, -K, K * h + (e if K < 0 else 0)], [0, 1, 0]]), (w + 2 * e, h)
    )
    ys, xs = np.where(v > 0)
    v = v[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return Image.fromarray(255 - v).resize(
        (max(1, int(v.shape[1] * z / S)), max(1, int(v.shape[0] * z / S))), Image.BOX
    )


def review(chs, fn, A, W=16, cw=88, chh=104):
    F1 = label_font("0123456789", 11, cfg.LABEL_FONT)
    R = []
    for c in chs:
        I = [i for i, s in enumerate(SA) if s["ch"] == c]
        R += [(c, I[a : a + W]) for a in range(0, len(I), W)]
    if not R:
        return
    im = Image.new("RGB", (34 + W * cw, len(R) * chh), "white")
    d = ImageDraw.Draw(im)
    for r, (c, I) in enumerate(R):
        d.text((5, r * chh + 34), c, font=label_font(c, 22, cfg.LABEL_FONT), fill=(40, 40, 40))
        for k, i in enumerate(I):
            X = 34 + k * cw
            Y = r * chh
            t = slanted(SA[i]["mask"], 1.25)
            q = min(1, (cw - 8) / t.width, (chh - 20) / t.height)
            t = t.resize((max(1, int(t.width * q)), max(1, int(t.height * q))))
            im.paste(t.convert("RGB"), (X + 4, Y + 16))
            on = i in A.get(c, [])
            d.rectangle(
                (X, Y, X + cw - 3, Y + chh - 3), outline=(0, 150, 60) if on else (215, 215, 215), width=3 if on else 1
            )
            d.text((X + 5, Y + 3), str(i), font=F1, fill=(150, 30, 30))
    im.save(fn)
    print(fn, im.size)


if __name__ == "__main__":
    C = {}
    for i, s in enumerate(SA):
        C.setdefault(s["ch"], []).append(i)
    A = dict(SEL={}, NEW={}, DIG12={}, INI={}, CRUMB={}, PICK={}, TXT={})
    for c, L in C.items():
        if c.isdigit():
            A["DIG12"][c] = choose(L, 12)
            A["SEL"][c] = A["DIG12"][c]
            continue
        A["NEW" if c in RESIZED else "SEL"][c] = choose(L, 6)
        if c in "→←⇒⇐≤≥=≠<>+−-/\\≈~*":
            for i in L:
                A["CRUMB"][i] = 5 if c in "≈~*" else 9
        if (
            c.isalpha() and c.islower() and not 0x370 <= ord(c) < 0x400
        ):  # first letter of a word: written with nothing in front of it
            q = [i for i in A["SEL"].get(c, []) if SA[i]["first"]] or [i for i in L if SA[i]["first"]][:6]
            if q:
                A["INI"][c] = q
    f = os.path.join(cfg.PROJ, "data", "brackets.pkl")
    if os.path.exists(f):
        B = pickle.load(open(f, "rb"))
        r = np.random.RandomState(3)
        for c in "()[]{}|∫":
            I = [i for i, o in enumerate(B) if o["ch"] == c and o["cov"] >= 0.93]
            if not I:
                continue
            used = {}
            P = []
            for h in T:
                i = min(
                    I,
                    key=lambda i: (
                        abs(B[i]["n"] - max(2, min(h, max(B[j]["n"] for j in I)))) * 2 + used.get(i, 0) * 1.5
                    ),
                )
                used[i] = used.get(i, 0) + 1
                P.append(i)
            if c != "∫":
                A["PICK"][c] = P
            q = sorted(I, key=lambda i: B[i]["n"])[:6]
            A["TXT"][c] = [q[k % len(q)] for k in range(6)]
    json.dump(A, open(cfg.path("data", "auto.json"), "w", encoding="utf8"), ensure_ascii=False, indent=0)
    ALL = {**A["SEL"], **A["NEW"]}
    full = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
    lat = "abcdefghijklmnopqrstuvwxyz"
    print(
        "no samples for:",
        "".join(c for c in full + full.upper() + lat + lat.upper() + "0123456789" if c not in C) or "-",
    )
    print("fewer than 4:", "".join(c for c, L in C.items() if len(L) < 4) or "-")
    cy = lambda s: [c for c in s if c in C]
    rest = [c for c in C if c not in full + full.upper() + lat + lat.upper() + "0123456789"]
    for n, s in dict(
        uk_small1=full[:11],
        uk_small2=full[11:22],
        uk_small3=full[22:],
        uk_big1=full.upper()[:17],
        uk_big2=full.upper()[17:],
        lat_small1=lat[:13],
        lat_small2=lat[13:],
        lat_big1=lat.upper()[:13],
        lat_big2=lat.upper()[13:],
        digits="0123456789",
        signs1=rest[:16],
        signs2=rest[16:32],
        signs3=rest[32:],
    ).items():
        review(cy(s), cfg.path("work", "view", f"review_{n}.png"), ALL)
    from glyphs import penw, sdf

    w = [penw(sdf(s["mask"])) / S for s in SA[:: max(1, len(SA) // 150)]]
    print("median pen width", round(float(np.median(w)), 2), "(settings.PEN =", cfg.PEN, ")")
