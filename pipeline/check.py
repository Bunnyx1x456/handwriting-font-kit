"""Checks: OpenType sanitizer, glyphs outside the Word line box, shaping of the features, document pages and formulas.
Headless LibreOffice may leave formulas empty, so they are rendered through MathML in Chromium when pandoc and playwright are installed.
"""

import sys
import os
import re
import glob
import subprocess
import shutil
from pathlib import Path
import cfg
from fontTools.ttLib import TTFont


def ots(f):
    r = subprocess.run([sys.executable, "-m", "ots", f], capture_output=True, text=True, errors="replace")
    print("sanitizer", os.path.basename(f), "OK" if r.returncode == 0 else "FAILED " + r.stderr[-300:])


def font():
    for f in (cfg.TTF, cfg.MTTF):
        ots(f)
    f = TTFont(cfg.TTF)
    g = f["glyf"]
    o = f["OS/2"]
    bad = [
        n
        for n in f.getGlyphOrder()
        if g[n].numberOfContours and (g[n].yMax > o.usWinAscent or g[n].yMin < -o.usWinDescent)
    ]
    print(
        "text font:",
        len(f.getGlyphOrder()),
        "glyphs,",
        len(f.getBestCmap()),
        "characters; outside the line box (Word would clip them):",
        bad or "none",
    )
    import uharfbuzz as hb

    B = hb.Font(hb.Face(hb.Blob.from_file_path(cfg.TTF)))
    N = f.getGlyphOrder()
    for t in ("аааааа", "мама", "з'єднується", "XIX 1111"):
        b = hb.Buffer()
        b.add_str(t)
        b.guess_segment_properties()
        hb.shape(B, b)
        print(" ", t, [N[x.codepoint].replace("uni", "") for x in b.glyph_infos])
    m = TTFont(cfg.MTTF)
    print(
        "math font:",
        len(m.getGlyphOrder()),
        "glyphs; MATH variants",
        m["MATH"].table.MathVariants.VertGlyphCount,
        "top accents",
        m["MATH"].table.MathGlyphInfo.MathTopAccentAttachment.TopAccentAttachmentCount,
    )


def pages(f, out):
    so = shutil.which("soffice") or shutil.which("libreoffice")
    if not so:
        return print("no LibreOffice: pages not drawn")
    d = os.path.dirname(cfg.path("work", "check", "x"))
    subprocess.run([so, "--headless", "--convert-to", "pdf", "--outdir", d, f], capture_output=True)
    q = os.path.join(d, os.path.basename(f)[:-5] + ".pdf")
    subprocess.run(["pdftoppm", "-r", "60", "-png", q, os.path.join(d, out)])
    print(" ", out, len(glob.glob(os.path.join(d, out + "-*.png"))), "pages ->", d)


def formulas(f):
    if not shutil.which("pandoc"):
        return
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return
    h = subprocess.run(["pandoc", "-t", "html", "--mathml", f], capture_output=True, text=True).stdout
    M = [
        re.sub(r"<annotation.*?</annotation>", "", m, flags=re.S)
        for m in re.findall(r"""<math display="block".*?</math>""", h, re.S)
    ]
    A = {
        "double-struck": 0x1D7D8,
        "sans-serif": 0x1D7E2,
        "bold-sans-serif": 0x1D7EC,
        "monospace": 0x1D7F6,
        "bold": 0x1D7CE,
    }
    cv = lambda m: re.sub(
        r'<mn mathvariant="([^"]+)">([^<]*)</mn>',
        lambda k: "<mn>" + "".join(chr(A[k[1]] + int(c)) if c.isdigit() and k[1] in A else c for c in k[2]) + "</mn>",
        m,
    )
    w = cfg.path("work", "check", "formulas.html")
    open(w, "w", encoding="utf8").write(
        f'<meta charset=utf-8><style>@font-face{{font-family:M;src:url("{Path(cfg.MTTF).as_uri()}")}}body{{margin:20px;color:#{cfg.INK};width:900px}}math{{font-family:M;font-size:26pt;margin:8px 26px 8px 0}}mtd{{padding:0 6pt!important}}</style>'
        + "".join(cv(m) for m in M)
    )
    with sync_playwright() as pl:
        b = pl.chromium.launch()
        g = b.new_page(viewport=dict(width=960, height=700))
        g.goto(Path(w).as_uri())
        g.wait_for_timeout(500)
        o = cfg.path("work", "view", "formulas.png")
        g.screenshot(path=o, full_page=True)
        b.close()
        print(len(M), "formulas ->", o)


if __name__ == "__main__":
    font()
    V = next(iter(glob.glob("/mnt/skills/*/docx/scripts/office/validate.py")), None)
    f = cfg.path("out", "Specimen.docx")
    if os.path.exists(f):
        if V:
            print(
                "Specimen", subprocess.run([sys.executable, V, f], capture_output=True, text=True).stdout.strip()[-200:]
            )
        pages(f, "Specimen")
        formulas(f)
