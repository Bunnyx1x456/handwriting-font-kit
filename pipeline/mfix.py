"""Give the math font the same table layout as fonts Word is known to accept (Latin Modern Math, Cambria Math)."""

import cfg
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import otTables as ot
from fontTools.otlLib.builder import buildCoverage
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString


def fix(src, dst, fam, ps, ver):
    f = TTFont(src)
    g = f["glyf"]
    o = f["OS/2"]
    h = f["head"]
    order = f.getGlyphOrder()
    S = set(order)
    o.usWinAscent = h.yMax
    o.usWinDescent = -h.yMin  # like Latin Modern Math / Cambria Math: nothing may be cut
    o.panose.bFamilyType = 2
    o.panose.bSerifStyle = 0
    o.panose.bWeight = 5
    ss = [(n[:-3], n) for n in order if n.endswith(".ss") and n[:-3] in S]
    del f["GSUB"]
    addOpenTypeFeaturesFromString(
        f,
        "languagesystem DFLT dflt; languagesystem math dflt; feature ssty { "
        + " ".join(f"sub {a} by {b};" for a, b in ss)
        + " } ssty;",
    )
    cm = f.getBestCmap()
    L = sorted(
        {
            n
            for k, n in cm.items()
            if (0x41 <= k < 0x7B or 0x370 <= k < 0x400 or 0x1D400 <= k < 0x1D800 or 0x2100 <= k < 0x2140)
            and g[n].numberOfContours
        },
        key=f.getGlyphID,
    )
    L += [b for a, b in ss if a in set(L)]
    L = sorted(set(L), key=f.getGlyphID)
    T = ot.MathTopAccentAttachment()
    T.TopAccentCoverage = buildCoverage(L, f.getReverseGlyphMap())
    T.TopAccentAttachment = []
    for n in T.TopAccentCoverage.glyphs:
        r = ot.MathValueRecord()
        G = g[n]
        top = [x for x, y in G.getCoordinates(g)[0] if y > G.yMax - 0.25 * (G.yMax - G.yMin)]
        r.Value = int((min(top) + max(top)) / 2)
        T.TopAccentAttachment.append(r)
    T.TopAccentAttachmentCount = len(L)
    f["MATH"].table.MathGlyphInfo.MathTopAccentAttachment = T
    # horizontal constructions must not be empty: arrows and accents, as in Latin Modern Math
    H = sorted(
        {
            cm[c]
            for c in (
                0x2190,
                0x2192,
                0x2194,
                0x21D0,
                0x21D2,
                0x21D4,
                0x5E,
                0x7E,
                0xAF,
                0x5F,
                0x302,
                0x303,
                0x304,
                0x305,
            )
            if c in cm and g[cm[c]].numberOfContours
        },
        key=f.getGlyphID,
    )
    V = f["MATH"].table.MathVariants
    V.HorizGlyphCoverage = buildCoverage(H, f.getReverseGlyphMap())
    V.HorizGlyphConstruction = []
    for n in V.HorizGlyphCoverage.glyphs:
        c = ot.MathGlyphConstruction()
        r = ot.MathGlyphVariantRecord()
        r.VariantGlyph = n
        r.AdvanceMeasurement = g[n].xMax - g[n].xMin
        c.MathGlyphVariantRecord = [r]
        c.VariantCount = 1
        c.GlyphAssembly = None
        V.HorizGlyphConstruction.append(c)
    V.HorizGlyphCount = len(H)
    print("horizontal", len(H), "accents", len(L))
    from fontTools.ttLib import newTable

    G = newTable("GDEF")
    G.table = ot.GDEF()
    G.table.Version = 0x00010000
    G.table.AttachList = G.table.LigCaretList = G.table.MarkAttachClassDef = None
    G.table.GlyphClassDef = ot.GlyphClassDef()
    G.table.GlyphClassDef.classDefs = {n: 1 for n in order if n != ".notdef"}
    f["GDEF"] = G
    o.ulCodePageRange1 |= (1 << 30) | 1
    for r in f["name"].names:
        r.string = {1: fam, 3: f"{ps};{ver}", 4: fam, 5: f"Version {ver}", 6: ps}.get(r.nameID, r.toUnicode())
    h.fontRevision = float(ver)
    f.save(dst)


if __name__ == "__main__":
    fix(cfg.RAWM, cfg.MTTF, cfg.MATH, cfg.ps(cfg.MATH), "%.3f" % float(cfg.VERSION))
    print(cfg.MTTF)
