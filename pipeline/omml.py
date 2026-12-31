"""Word formulas (OMML) set in the generated math font.
Alternates inside equations do not rely on calt: each math alphabet (bold, script, sans...) of the font
maps to another drawing, and T() cycles through the alphabets. The document mathFont itself must stay Cambria Math (see README).
"""

import random
import cfg

MF = cfg.MATH
R = random.Random(11)
last = {}


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def wr(sz=None):
    return (
        f'<w:rPr><w:rFonts w:ascii="{MF}" w:hAnsi="{MF}" w:cs="{MF}"/>'
        + (f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>' if sz else "")
        + "</w:rPr>"
    )


DV = [
    '<m:sty m:val="p"/>',
    '<m:sty m:val="b"/>',
    '<m:scr m:val="double-struck"/><m:sty m:val="p"/>',
    '<m:scr m:val="sans-serif"/><m:sty m:val="p"/>',
    '<m:scr m:val="sans-serif"/><m:sty m:val="b"/>',
    '<m:scr m:val="monospace"/><m:sty m:val="p"/>',
]
LV = [
    '<m:sty m:val="i"/>',
    '<m:sty m:val="bi"/>',
    '<m:scr m:val="script"/><m:sty m:val="p"/>',
    '<m:sty m:val="b"/>',
    '<m:scr m:val="sans-serif"/><m:sty m:val="i"/>',
    '<m:scr m:val="monospace"/><m:sty m:val="p"/>',
]


class O:
    sz = None


def r(t, pr=""):
    return (
        f"<m:r>" + (f"<m:rPr>{pr}</m:rPr>" if pr else "") + wr(O.sz) + f'<m:t xml:space="preserve">{esc(t)}</m:t></m:r>'
    )


def T(s):
    o = ""
    for c in s:
        if c.isascii() and c.isalnum():
            v = R.choice([i for i in range(6) if i != last.get(c)])
            last[c] = v
            o += r(c, (DV if c.isdigit() else LV)[v])
        else:
            o += r(c, '<m:sty m:val="p"/>')
    return o


CP = lambda: f"<m:ctrlPr>{wr(O.sz)}</m:ctrlPr>"


def frac(a, b):
    return f"<m:f><m:fPr>{CP()}</m:fPr><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"


def sub(a, b):
    return f"<m:sSub><m:sSubPr>{CP()}</m:sSubPr><m:e>{a}</m:e><m:sub>{b}</m:sub></m:sSub>"


def sup(a, b):
    return f"<m:sSup><m:sSupPr>{CP()}</m:sSupPr><m:e>{a}</m:e><m:sup>{b}</m:sup></m:sSup>"


def dl(e, l="(", r_=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{l}"/><m:endChr m:val="{r_}"/>{CP()}</m:dPr><m:e>{e}</m:e></m:d>'


def cell(x):
    if isinstance(x, tuple):
        return x[0]
    n = x.startswith("-") and len(x) > 1
    y = x[1:] if n else x
    m = r("−") if n else ""
    if "/" in y:
        a, b = y.split("/")
        return m + frac(T(a), T(b))
    return m + T(y)


def mat(rows, jc="center", gap=220):
    Q = [q.split() if isinstance(q, str) else q for q in rows]
    n = len(Q[0])
    return (
        f'<m:m><m:mPr><m:plcHide m:val="1"/><m:cGpRule m:val="3"/><m:cGp m:val="{gap}"/><m:mcs><m:mc><m:mcPr><m:count m:val="{n}"/><m:mcJc m:val="{jc}"/></m:mcPr></m:mc></m:mcs>{CP()}</m:mPr>'
        + "".join("<m:mr>" + "".join(f"<m:e>{cell(c)}</m:e>" for c in q) + "</m:mr>" for q in Q)
        + "</m:m>"
    )


def para(e, jc="left"):
    return f'<w:p><w:pPr><w:pStyle w:val="Formula"/></w:pPr><m:oMathPara><m:oMathParaPr><m:jc m:val="{jc}"/></m:oMathParaPr><m:oMath>{e}</m:oMath></m:oMathPara></w:p>'


def inline(e, ppr=""):
    ppr = ppr.replace("<w:pPr>", '<w:pPr><w:pStyle w:val="Formula"/>') or '<w:pPr><w:pStyle w:val="Formula"/></w:pPr>'
    return f"<w:p>{ppr}<m:oMath>{e}</m:oMath></w:p>"
