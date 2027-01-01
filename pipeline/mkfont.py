"""Text font: glyphs, cmap, OpenType features (calt = liga = clig) -> out/<Family>-Regular.ttf"""

import os
import cfg
from symbols import *
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from multiprocessing import Pool
import time

U = cfg.UNITS
UPM = 2000
FAMILY = cfg.FAMILY


def nm(ch):
    return "uni%04X" % ord(ch)


def to_glyph(c, adv, y0=0):
    p = TTGlyphPen(None)
    cs = outline(c, y0)
    if cs:
        big = max(cs, key=lambda t: abs(t[2]))
        rev = big[2] > 0  # TrueType: outer clockwise (negative area, y up)
        for X, Y, a in cs:
            P = [(round(x * U), round(y * U)) for x, y in zip(X, Y)]
            if rev:
                P = P[::-1]
            Q = [P[0]]
            for q in P[1:]:
                if q != Q[-1]:
                    Q.append(q)
            if Q[-1] == Q[0]:
                Q.pop()
            if len(Q) < 4:
                continue
            mid = (round((Q[-1][0] + Q[0][0]) / 2), round((Q[-1][1] + Q[0][1]) / 2))
            p.moveTo(mid)
            p.qCurveTo(*Q, mid)
            p.closePath()
    return p.glyph(), int(round(adv * U))


def job(ch):
    out = {}
    if ch.isalpha() and ch in EX:
        low = ch.islower()
        V = variants(ch, xsize(ch) if low else csize(ch))
        for i, v in enumerate(V):
            F = (lower if low else upper)(ch, v, np.random.RandomState(seed(ch, i, "f")))
            n = nm(ch) + (f".v{i}" if i else "")
            done = {}
            for f in "mlhf":
                c, a = F[f]
                k = id(c)
                if k in done:
                    continue  # same shape for every context
                done[k] = 1
                out[n + ("" if f == "m" else "." + f)] = to_glyph(c, a, 29 if low else 0)
        first = variants(ch, xsize(ch), INI[ch]) if ch in INI else []
        if low and not first and (EN[ch] in "hl" or any(overhang(ch, v) for v in V)):
            first = V  # no word-initial samples: the ordinary ones, without the stroke that comes from the previous letter
        if first:
            for i, v in enumerate(first):
                F = lower(ch, v, np.random.RandomState(seed(ch, i, "ini")), True)
                n = f"{nm(ch)}.i{i}"
                done = {}
                for f in "mlhf":
                    c, a = F[f]
                    if id(c) in done:
                        continue
                    done[id(c)] = 1
                    out[n + ("" if f == "m" else "." + f)] = to_glyph(c, a, 29)
    elif ch in DG:
        L = DIG12[ch][:12]
        V = [load(i, target=37, power=0.8) for i in L]
        j = 0
        while len(V) < 12:
            V.append(warp(V[j], seed(ch, "d", j), 0.9))
            j += 1
        for i, v in enumerate(V):
            v = crop(v)
            c, a = fin(v, 1.6, 2.3)
            out[nm(ch) + (f".v{i}" if i else "")] = to_glyph(c, a)
            if i == 0:
                for tag, dy in (("sup", 25), ("sub", -9)):
                    if ch in SUPR:
                        q = load(SUPR[ch], target=22.5, power=1.0, lo=0.4)
                        q.oy = int(q.oy + dy * S)
                    else:
                        q = small(v, 0.60, dy)
                    q, b = fin(crop(q), 1.2, 1.4)
                    out[nm(ch) + "." + tag] = to_glyph(q, b)
    elif ch in "'’":
        for i, v in enumerate(symvars(ch, NV)):
            n = nm(ch) + (f".v{i}" if i else "")
            v = crop(v)
            xs = np.where(v.m.any(0))[0]
            rg = np.random.RandomState(seed("apo", i))
            q = C(
                v.m.copy(), int(xs.min() - (6.5 + rg.uniform(-0.8, 0.8)) * S), v.oy
            )  # free-standing, as in з'єднується
            out[n] = to_glyph(q, (xs.max() - q.ox) / S + 6.5 + rg.uniform(-0.8, 0.8))
            z = C(v.m.copy(), q.ox + int(4 * S), q.oy)
            out[n + ".c"] = to_glyph(z, (xs.max() - z.ox) / S + 6.5)  # after letters that end with a tail
            h = C(v.m.copy(), v.ox, v.oy + int(14 * S))
            h, a = fin(h, 0.2, 1.6)
            out[n + ".p"] = to_glyph(h, a)
            h = shift(C(h.m, h.ox, h.oy), -6.5)
            out[n + ".q"] = to_glyph(h, a + 6.5)  # prime / English apostrophe: high and close
    elif ch == "√":
        for i, v in enumerate(symvars(ch, NV)):
            for n, (c, a) in roots(v).items():
                out[nm(ch) + (f".v{i}" if i else "") + (f".w{n}" if n else "")] = to_glyph(c, a)
    elif ch in SEL:
        for i, v in enumerate(symvars(ch, NV if ch in VSYM or ch in NEW and ch not in "–—" else 1)):
            c, a = fin(crop(v), *BR.get(ch, (1.8, 2.4)))
            out[nm(ch) + (f".v{i}" if i else "")] = to_glyph(c, a)
    return out


VSYM = '+=-.,();/!?"'
NB = {
    "[": (2.6, 1.2),
    "]": (1.2, 2.6),
    "{": (2.2, 1.2),
    "}": (1.2, 2.2),
    "|": (3.4, 3.4),
    "∫": (2, -6),
    "№": (1.8, 1.2),
    "&": (1.8, 2),
    "@": (1.8, 2.2),
    "%": (1.8, 2),
    "*": (1.8, 2),
    "≈": (3, 3.2),
    "~": (3, 3.2),
    "\\": (5, 3),
    "ν": (1.5, -1.5),
    "γ": (1.5, -1.5),
    "μ": (-3, 1.5),
    "θ": (1.5, 2),
    "ξ": (1.5, 1.5),
    "υ": (1.5, -5),
    "φ": (1.5, 1.5),
    "β": (-4, 1.5),
    "σ": (1.5, -1),
    "Ω": (1.5, 2),
    "ψ": (1.5, 1),
    "π": (1.5, 0),
    "ω": (1.5, 1),
    "∆": (2, 2),
    "∑": (2, 2.5),
    "∞": (3, 3),
    ">": (3, 3.2),
    "≤": (3, 3.2),
    "≥": (3, 3.2),
    "←": (3, 3),
    "⇒": (3, 3),
    "⇐": (3, 3),
    "−": (3, 3.2),
    "–": (1.5, 1.5),
    "—": (1.5, 1.5),
    ":": (2, 2.4),
    "Θ": (1.5, 2),
    "Ψ": (1.5, 1),
}
BR = {
    "'": (-1, 0.5),
    "’": (-1, 0.5),
    "№": (1.8, -5),
    ".": (1.6, 2.2),
    ",": (1.2, 2.2),
    "(": (2.5, 1.0),
    ")": (1.0, 2.5),
    "+": (3, 3.2),
    "=": (3, 3.2),
    "<": (3, 3.2),
    "≠": (3, 3.2),
    "-": (2.2, 2.4),
    "→": (3, 3),
    "↔": (3, 3),
    "·": (2.5, 2.5),
    "√": (2, 0),
}
BR.update(NB)
if __name__ == "__main__":
    t0 = time.time()
    full = lcC + ucC + lcL + ucL + DG
    miss = [c for c in full if c not in SEL]
    print("no samples for:", "".join(miss) or "-")
    chars = "".join(c for c in full if c in SEL) + "".join(
        k for k in SEL if not (k.isalpha() and k in EX) and k not in DG
    )
    with Pool(2) as po:
        R = po.map(job, chars, chunksize=4)
    GL = {}
    for r in R:
        GL.update(r)
    SY = synth()
    for ch, c in SY.items():
        lr = (3, 3.2) if ch in "×÷≤≥>≈←⇒−↔" else BR.get(ch, (1.8, 2.2))
        if ch in "–—":
            lr = (1.5, 1.5)
        q, a = fin(crop(c, 20), *lr)
        GL[nm(ch)] = to_glyph(q, a)
    for ch, cp in (
        ("I", 0x2160),
        ("V", 0x2164),
        ("X", 0x2169),
    ):  # separate Roman I, V, X: six drawings each, bars touch
        for i in range(NV):
            L, w = roman(ch, i)
            L = [np.stack([q[:, 0] + K * q[:, 1], q[:, 1]], 1) for q in L]
            q = romcanvas(L)
            n_ = "uni%04X" % cp + (f".v{i}" if i else "")
            GL[n_] = to_glyph(q, w)
            GL[n_ + ".e"] = (GL[n_][0], GL[n_][1] + int(4.6 * U))

    def rom(s, k=1.0, seed_=0):
        x = 0
        A = []
        for t, ch in enumerate(s):
            L, w = roman(ch, (t + seed_) % NV)
            A += [q * [k, k] + [x + 0.0, 0] for q in L]
            x += w * k
        return to_glyph(
            romcanvas([np.stack([q[:, 0] + K * q[:, 1], q[:, 1]], 1) for q in A]), x + 4.6 * (0.8 if k < 1 else 1)
        )

    for i, s in enumerate(["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]):
        if len(s) > 1:
            GL["uni%04X" % (0x2160 + i)] = rom(s, 1.0, i)
        GL["uni%04X" % (0x2170 + i)] = rom(s, 0.62, i)
    first = lambda c: SMALL.get(c, (lambda v: ALPHA[v] if isinstance(v, str) else v)(SEL[c][0])) if c in SEL else None
    if first("n") is not None:
        n0 = load(first("n"), target=29)
        q, a = fin(crop(small(n0, 0.58, 25)), 1.2, 1.4)
        GL["uni207F"] = to_glyph(q, a)
    q, a = fin(crop(small(symbase("+")[0], 0.6, 20)), 1.2, 1.4)
    GL["uni207A"] = to_glyph(q, a)
    q, a = fin(crop(small(symbase("-")[0], 0.7, 20)), 1.2, 1.4)
    GL["uni207B"] = to_glyph(q, a)
    for cp, i, t in (
        (0x2099, first("n"), 29),
        (0x1D62, first("i"), None),
        (0x2C7C, first("j"), None),
        (0x2093, first("x"), 29),
        (0x2090, first("a"), 29),
        (0x2096, first("k"), 29),
    ):
        if i is None:
            continue
        z = load(i, target=t) if t else load(i, scale=1.0)
        q, a = fin(crop(small(z, 0.58, -9)), 1.2, 1.4)
        GL["uni%04X" % cp] = to_glyph(q, a)
    q, a = fin(crop(small(symbase("+")[0], 0.6, -7)), 1.2, 1.4)
    GL["uni208A"] = to_glyph(q, a)
    q, a = fin(crop(small(symbase("-")[0], 0.7, -7)), 1.2, 1.4)
    GL["uni208B"] = to_glyph(q, a)
    print("glyphs", len(GL), round(time.time() - t0, 1), "s")
    SP = [18.5, 17.5, 20, 17, 21, 19]
    e = TTGlyphPen(None).glyph()
    for i, w in enumerate(SP):
        GL["space" + (f".v{i}" if i else "")] = (e, int(w * U))
    # notdef: small box
    c = poly([["l", (0, 0), (0, 40), (22, 40), (22, 0), (0, 0)]], 99)
    q, a = fin(crop(c))
    GL[".notdef"] = to_glyph(q, a)
    order = [".notdef", "space"] + sorted(k for k in GL if k not in (".notdef", "space"))
    cmap = {0x20: "space", 0xA0: "space"}
    for n in GL:
        if n.startswith("uni") and "." not in n:
            cmap[int(n[3:], 16)] = n
    for i, cp in enumerate([0x2070, 0xB9, 0xB2, 0xB3, 0x2074, 0x2075, 0x2076, 0x2077, 0x2078, 0x2079]):
        if "uni%04X.sup" % (0x30 + i) in GL:
            cmap[cp] = "uni%04X.sup" % (0x30 + i)
            cmap[0x2080 + i] = "uni%04X.sub" % (0x30 + i)
    al = {
        0x216C: 0x4C,
        0x216D: 0x43,
        0x216E: 0x44,
        0x216F: 0x4D,
        0x2BC: 0x2019,
        0x2032: 0x27,
        0x2033: 0x22,
        0x2010: 0x2D,
        0x2011: 0x2D,
        0xAD: 0x2D,
        0x2015: 0x2014,
        0x22C5: 0xB7,
        0x2219: 0xB7,
        0x3A3: 0x2211,
        0x394: 0x2206,
        0x2126: 0x3A9,
        0x3D5: 0x3C6,
        0x3A6: 0x424,
        0x3A0: 0x41F,
        0x220F: 0x41F,
        0x2223: 0x7C,
        0x2215: 0x2F,
        0x2044: 0x2F,
        0x3F5: 0x2208,
        0xB5: 0x3BC,
        0x3D1: 0x3B8,
        0x27F9: 0x21D2,
        0x391: 0x41,
        0x392: 0x42,
        0x395: 0x45,
        0x396: 0x5A,
        0x397: 0x48,
        0x399: 0x49,
        0x39A: 0x4B,
        0x39C: 0x4D,
        0x39D: 0x4E,
        0x39F: 0x4F,
        0x3A1: 0x50,
        0x3A4: 0x54,
        0x3A5: 0x59,
        0x3A7: 0x58,
    }
    for k, v in al.items():
        if v in cmap:
            cmap.setdefault(k, cmap[v])
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf({k: GL[k][0] for k in order})
    gt = fb.font["glyf"]
    fb.setupHorizontalMetrics({k: (GL[k][1], getattr(gt[k], "xMin", 0) or 0) for k in order})
    ymax = max(getattr(gt[k], "yMax", 0) or 0 for k in order)
    ymin = min(getattr(gt[k], "yMin", 0) or 0 for k in order)
    print("y", ymin, ymax)
    asc, desc = 1503, -653
    fb.setupHorizontalHeader(ascent=asc, descent=desc, lineGap=0)
    ps = cfg.ps(FAMILY)
    ver = "%.3f" % float(cfg.VERSION)
    fb.setupNameTable(
        dict(
            familyName=FAMILY,
            styleName="Regular",
            uniqueFontIdentifier=f"{ps};{ver}",
            fullName=FAMILY,
            psName=ps,
            version="Version " + ver,
            copyright="Handwriting font" + (" - " + cfg.AUTHOR if cfg.AUTHOR else ""),
        )
    )
    fb.setupOS2(
        sTypoAscender=asc,
        sTypoDescender=desc,
        sTypoLineGap=0,
        usWinAscent=max(asc, 0),
        usWinDescent=-desc,
        sxHeight=int(29 * U),
        sCapHeight=int(52 * U),
        fsType=0,
        fsSelection=0x40 | 0x80,
        usWeightClass=400,
        ulUnicodeRange1=(1 << 0) | (1 << 1) | (1 << 7) | (1 << 9) | (1 << 31),
        ulUnicodeRange2=(1 << 1) | (1 << 3) | (1 << 5) | (1 << 6),
        ulCodePageRange1=(1 << 0) | (1 << 2) | (1 << 3) | (1 << 29),
        achVendID="HAND",
        usDefaultChar=0,
        usBreakChar=32,
        usMaxContext=17,
    )
    fb.font["OS/2"].panose.bFamilyType = 3
    fb.font["OS/2"].version = 4
    fb.setupPost(italicAngle=cfg.ITALIC, keepGlyphNames=True)
    fb.font["head"].macStyle = 0
    fb.font["head"].fontRevision = float(cfg.VERSION)
    # ---------- features
    base = [n for n in order if ("." not in n) and (n + ".v1") in GL]

    def grp(n):
        return (0 if n == "space" else int(n[3:], 16) * 7 + 3) % 5

    V = lambda n, i: n if i == 0 else f"{n}.v{i}"
    fea = ["languagesystem DFLT dflt; languagesystem latn dflt; languagesystem cyrl dflt;"]
    for g in range(5):
        fea.append(f'@B{g}=[{" ".join(n for n in base if grp(n)==g)}];')
    for i in range(NV):
        for g in range(5):
            fea.append(f'@P{i}_{g}=[{" ".join(V(n,i) for n in base if grp(n)==g)}];')
    # Roman numerals typed as letters: XIX, IV, VIII ... (Latin I V X or Ukrainian І Х), two or more in a row, not part of a word
    RP = [
        (a, b)
        for a, b in zip(
            ["uni0049", "uni0056", "uni0058", "uni0406", "uni0425"],
            ["uni2160", "uni2164", "uni2169", "uni2160", "uni2169"],
        )
        if a in GL
    ]
    RM = [a for a, b in RP]
    RO = [b for a, b in RP]
    LK = []
    LT = [n for k, n in cmap.items() if (chr(k).isalnum() and k < 0x530 and n not in RM)]
    if RM:
        LK.append("ROMAN")
        fea.append(f"@RM=[{' '.join(RM)}]; @RO=[uni2160 uni2164 uni2169]; @LT=[{' '.join(sorted(set(LT)))}];")
        fea.append("lookup TOROM { " + " ".join(f"sub {a} by {b};" for a, b in zip(RM, RO)) + " } TOROM;")
        fea.append(
            "lookup ROMAN { sub @RO @RM' lookup TOROM; ignore sub [@LT @RM] @RM';"
            + "".join(" ignore sub @RM' " + "@RM " * k + "@LT;" for k in range(0, 9))
            + " sub @RM' lookup TOROM @RM; } ROMAN;"
        )
        fea.append("feature ss01 { lookup TOROM; } ss01;")
    for i in range(1, NV):
        fea.append(f"lookup V{i} {{")
        fea += [f" sub {n} by {n}.v{i};" for n in base]
        fea.append(f"}} V{i};")
    fea.append("lookup RND {")
    for i in range(NV):
        for g in range(5):
            for h in range(5):
                k = (i + 1 + ((g * 2 + h * 3 + i * g) % 5)) % NV
                if k:
                    fea.append(f" sub @P{i}_{g} @B{h}' lookup V{k};")
                else:
                    fea.append(f" ignore sub @P{i}_{g} @B{h}';")
    fea.append("} RND;")
    LK.append("RND")
    dig = [nm(d) for d in DG if nm(d) + ".v11" in GL]
    D6 = [V(n, i) for n in dig for i in range(6)]
    if dig:
        fea.append(
            "lookup TO12 { " + " ".join(f"sub {V(n,i)} by {V(n,i+6)};" for n in dig for i in range(6)) + " } TO12;"
        )
    HA = [
        V(n, i)
        for n in base
        for i in range(NV)
        if (grp(n) * 3 + i * 5 + (int(n[3:], 16) if n != "space" else 1)) % 7 in (1, 2, 4, 6)
    ] + [V(n, i) for n in dig for i in range(6, 12) if i % 2]
    if dig:
        LK.append("DIG12")
        fea.append(f"lookup DIG12 {{ sub [{' '.join(HA)}] [{' '.join(D6)}]' lookup TO12; }} DIG12;")
    allv = lambda chs: [x for c in chs for i in range(NV) for x in (V(nm(c), i), f"{nm(c)}.i{i}") if x in GL]
    lets = lcC + lcL
    for f, name in (("l", "LOW"), ("h", "HIGH"), ("f", "FIN")):
        fea.append(f"lookup TO{name} {{")
        fea += [f" sub {n[:-2]} by {n};" for n in order if n.endswith("." + f) and n.startswith("uni")]
        fea.append(f"}} TO{name};")
    J = [n for c in lets + ucC for n in allv(c) if n + ".f" in GL]
    fea.append(f'@J=[{" ".join(J)}];')
    for k in "mlh":
        fea.append(
            f'@E{k}=[{" ".join(n+x for c in lets if EN[c]==k for n in allv(c) for x in ("",".l",".h",".f") if n+x in GL)}];'
        )
    LK.append("ROMEND")
    ra = [V(n, i) for n in ("uni2160", "uni2164", "uni2169") for i in range(NV)]
    fea.append("lookup TORE { " + " ".join(f"sub {a} by {a}.e;" for a in ra) + " } TORE;")
    fea.append(f"@RA=[{' '.join(ra)}]; lookup ROMEND {{ ignore sub @RA' @RA; sub @RA' lookup TORE; }} ROMEND;")
    # first letter of a word, or after a letter that does not join: take a sample without an entry stroke
    I0 = [(V(nm(c), i), f"{nm(c)}.i{i}") for c in lets for i in range(NV) if f"{nm(c)}.i{i}" in GL]
    if I0:
        LK.append("INI")
        fea.append("lookup TOINI { " + " ".join(f"sub {a} by {b};" for a, b in I0) + " } TOINI;")
    if I0:
        fea.append(
            f"lookup INI {{ ignore sub @J [{' '.join(a for a,b in I0)}]'; sub [{' '.join(a for a,b in I0)}]' lookup TOINI; }} INI;"
        )
    has = lambda k: any(EN[c] == k and c in SEL for c in lets)
    LK.append("FORM")
    fea.append(
        "lookup FORM {"
        + (" ignore sub @J' @Em;" if has("m") else "")
        + (" sub @J' lookup TOLOW @El;" if has("l") else "")
        + (" sub @J' lookup TOHIGH @Eh;" if has("h") else "")
        + " sub @J' lookup TOFIN; } FORM;"
    )
    ap = [V(nm(c), i) for c in "'’" for i in range(NV)]
    lat = [
        n
        for n in order
        if n.startswith("uni")
        and ".w" not in n
        and ((chr(int(n[3:7], 16)).isalnum() and int(n[3:7], 16) < 0x400) or int(n[3:7], 16) in (0x29, 0x5D))
    ]
    fea.append("lookup TOPR { " + " ".join(f"sub {a} by {a}.p;" for a in ap) + " } TOPR;")
    fea.append("lookup TOPQ { " + " ".join(f"sub {a} by {a}.q;" for a in ap) + " } TOPQ;")
    ff = [n for n in order if n.split(".")[0] == nm("f")]
    LK.append("PRIME")
    fea.append(
        "lookup PRIME {"
        + (f" sub [{' '.join(ff)}] [{' '.join(ap)}]' lookup TOPQ;" if ff else "")
        + f" sub [{' '.join([n for n in lat if n not in ff]+[a+x for a in ap for x in('.p','.q')])}] [{' '.join(ap)}]' lookup TOPR; }} PRIME;"
    )
    tail = [n + ".f" for c in lcC if EX[c] == "B" for n in allv(c) if n + ".f" in GL]
    if tail:
        LK.append("APOC")
        fea.append("lookup TOPC { " + " ".join(f"sub {a} by {a}.c;" for a in ap) + " } TOPC;")
    if tail:
        fea.append(f"lookup APOC {{ sub [{' '.join(tail)}] [{' '.join(ap)}]' lookup TOPC; }} APOC;")
    # root sign: the bar covers the number, the letters or the bracket that follows
    an = [
        n
        for n in order
        if n.startswith("uni") and ".w" not in n and (chr(int(n[3:7], 16)).isalnum() and int(n[3:7], 16) < 0x400)
    ]
    par = lambda c: [n for n in order if n.split(".")[0] == nm(c)]
    inn = [
        n for n in order if n.startswith("uni") and ".w" not in n and n.split(".")[0] not in (nm(")"), nm("√"), nm("("))
    ] + [n for n in order if n.startswith("space")]
    fea.append(f'@AN=[{" ".join(an)}]; @OP=[{" ".join(par("("))}]; @CL=[{" ".join(par(")"))}]; @IN=[{" ".join(inn)}];')
    Rn = [V(nm("√"), i) for i in range(NV)]
    fea.append(f'@RT=[{" ".join(Rn)}];')
    for n in range(2, 17):
        fea.append(f"lookup W{n} {{ " + " ".join(f"sub {r} by {r}.w{n};" for r in Rn) + f" }} W{n};")
    fea.append("lookup ROOT {")
    for n in range(16, 2, -1):
        fea.append(f" sub @RT' lookup W{n} @OP " + "@IN " * (n - 2) + "@CL;")
    for n in range(15, 1, -1):
        fea.append(f" sub @RT' lookup W{n} @OP " + "@IN " * (n - 1) + ";")
    for n in range(5, 1, -1):
        fea.append(f" sub @RT' lookup W{n} " + "@AN " * n + ";")
    fea.append("} ROOT;")
    LK.append("ROOT")
    for ft in ("calt", "liga", "clig"):
        fea.append(f"feature {ft} {{ " + " ".join(f"lookup {l};" for l in LK) + f" }} {ft};")
    open(cfg.path("work", "font.fea"), "w", encoding="utf8").write("\n".join(fea))
    addOpenTypeFeaturesFromString(fb.font, "\n".join(fea))
    from fontTools.ttLib import newTable

    g = newTable("gasp")
    g.version = 1
    g.gaspRange = {0xFFFF: 0x000F}
    fb.font["gasp"] = g
    out = cfg.TTF
    fb.save(out)
    print(out, os.path.getsize(out) // 1024, "KB", round(time.time() - t0, 1), "s")
