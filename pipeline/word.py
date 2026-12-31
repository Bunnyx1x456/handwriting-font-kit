"""Minimal .docx writer: text, OMML formulas and tables, with both fonts embedded.

Only what a font specimen needs; see specimen.py for an example. Lengths are in mm.
"""

import os
import uuid
import zipfile

import cfg
import omml

HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
PKG = "http://schemas.openxmlformats.org/package/2006/"
WML = "application/vnd.openxmlformats-officedocument.wordprocessingml."
NS = (
    " ".join(
        f'xmlns:{prefix}="{uri}"'
        for prefix, uri in {
            "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
            "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
            "w14": "http://schemas.microsoft.com/office/word/2010/wordml",
            "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
            "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
        }.items()
    )
    + ' mc:Ignorable="w14"'
)
CENTER = '<w:pPr><w:jc w:val="center"/></w:pPr>'


def twips(mm):
    return int(round(mm * 1440 / 25.4))


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rfonts(name):
    return f'<w:rFonts w:ascii="{name}" w:hAnsi="{name}" w:eastAsia="{name}" w:cs="{name}"/>'


def paragraph(text="", style=None):
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    run = f'<w:r><w:t xml:space="preserve">{esc(text)}</w:t></w:r>' if text else ""
    return f"<w:p>{ppr}{run}</w:p>"


def table(widths, rows, height=12):
    """widths in mm; a cell is a string, or a one-element tuple with an OMML formula"""

    def cell(c, w):
        body = (
            omml.inline(c[0], CENTER)
            if isinstance(c, tuple)
            else f'<w:p>{CENTER}<w:r><w:t xml:space="preserve">{esc(c)}</w:t></w:r></w:p>'
        )
        return f'<w:tc><w:tcPr><w:tcW w:w="{twips(w)}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{body}</w:tc>'

    grid = "".join(f'<w:gridCol w:w="{twips(w)}"/>' for w in widths)
    lines = "".join(
        f'<w:tr><w:trPr><w:cantSplit/><w:trHeight w:val="{twips(height)}" w:hRule="atLeast"/></w:trPr>'
        + "".join(cell(c, w) for c, w in zip(row, widths))
        + "</w:tr>"
        for row in rows
    )
    return (
        f'<w:tbl><w:tblPr><w:tblStyle w:val="Grid"/><w:tblW w:w="{twips(sum(widths))}" w:type="dxa"/>'
        f'<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{lines}</w:tbl>'
    )


def styles(size):
    borders = "".join(
        f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="9CA3AF"/>'
        for side in ("top", "left", "bottom", "right", "insideH", "insideV")
    )
    return HEAD + (
        f"<w:styles {NS}><w:docDefaults><w:rPrDefault><w:rPr>{rfonts('Arial')}"
        f'<w:color w:val="{cfg.INK}"/><w:sz w:val="{2 * size}"/><w:szCs w:val="{2 * size}"/>'
        f'<w:lang w:val="{cfg.LANG}" w:eastAsia="en-US" w:bidi="ar-SA"/></w:rPr></w:rPrDefault>'
        '<w:pPrDefault><w:pPr><w:spacing w:before="0" w:after="0" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
        f'<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/>'
        f'<w:rPr>{rfonts(cfg.FAMILY)}<w:kern w:val="2"/><w14:ligatures w14:val="standardContextual"/><w14:cntxtAlts/></w:rPr></w:style>'
        '<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont"><w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/></w:style>'
        '<w:style w:type="paragraph" w:customStyle="1" w:styleId="Formula"><w:name w:val="Formula"/><w:qFormat/>'
        '<w:pPr><w:spacing w:before="120" w:after="120"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:customStyle="1" w:styleId="Label"><w:name w:val="Label"/><w:next w:val="Normal"/><w:qFormat/>'
        '<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="60"/></w:pPr><w:rPr><w:color w:val="6B7280"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style>'
        '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:uiPriority w:val="99"/><w:semiHidden/>'
        '<w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/>'
        '<w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>'
        f'<w:style w:type="table" w:customStyle="1" w:styleId="Grid"><w:name w:val="Specimen Grid"/><w:basedOn w:val="TableNormal"/><w:tblPr><w:tblBorders>{borders}</w:tblBorders></w:tblPr></w:style>'
        "</w:styles>"
    )


def settings():
    """The document math font stays Cambria Math: with a custom font here Word renders no
    formula at all. The custom math font is applied to the runs instead (omml.py)."""
    return HEAD + (
        f'<w:settings {NS}><w:embedTrueTypeFonts/><w:defaultTabStop w:val="567"/><w:compat>'
        '<w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
        '<m:mathPr><m:mathFont m:val="Cambria Math"/><m:brkBin m:val="before"/><m:brkBinSub m:val="--"/><m:smallFrac m:val="0"/><m:dispDef/>'
        '<m:lMargin m:val="0"/><m:rMargin m:val="0"/><m:defJc m:val="left"/><m:wrapIndent m:val="1440"/><m:intLim m:val="subSup"/><m:naryLim m:val="undOvr"/></m:mathPr>'
        f'<w:themeFontLang w:val="{cfg.LANG}"/></w:settings>'
    )


def font_table(key):
    def entry(name, rid, panose, charset, family):
        return (
            f'<w:font w:name="{name}"><w:panose1 w:val="{panose}"/><w:charset w:val="{charset}"/><w:family w:val="{family}"/>'
            f'<w:pitch w:val="variable"/><w:embedRegular r:id="{rid}" w:fontKey="{{{key}}}"/></w:font>'
        )

    return HEAD + (
        f"<w:fonts {NS}>"
        + entry(cfg.FAMILY, "rId1", "03000000000000000000", "CC", "script")
        + entry(cfg.MATH, "rId2", "02000505000000000000", "00", "auto")
        + "</w:fonts>"
    )


def obfuscate(data, key):
    """ECMA-376 font embedding: the first 32 bytes are XOR-ed with the reversed font key."""
    k = bytes.fromhex(key.replace("-", ""))[::-1]
    return bytes(b ^ k[i % 16] for i, b in enumerate(data[:32])) + data[32:]


def relationships(items):
    links = "".join(f'<Relationship Id="{i}" Type="{REL}{kind}" Target="{target}"/>' for i, kind, target in items)
    return HEAD + f'<Relationships xmlns="{PKG}relationships">{links}</Relationships>'


class Document:
    """Collects body XML and writes the package."""

    def __init__(self, size=24, page=(210, 297), margin=20):
        self.size, self.page, self.margin, self.body = size, page, margin, []

    def add(self, *xml):
        self.body.extend(xml)
        return self

    def text(self, *lines):
        return self.add(*(paragraph(line) for line in lines))

    def label(self, text):
        return self.add(paragraph(text, "Label"))

    def formula(self, xml):
        return self.add(omml.para(xml))

    def table(self, widths, rows):
        return self.add(table(widths, rows), paragraph())

    def save(self, out):
        w, h = self.page
        m = twips(self.margin)
        section = (
            f'<w:sectPr><w:pgSz w:w="{twips(w)}" w:h="{twips(h)}"/>'
            f'<w:pgMar w:top="{m}" w:right="{m}" w:bottom="{m}" w:left="{m}" w:header="0" w:footer="0" w:gutter="0"/></w:sectPr>'
        )
        key = str(uuid.uuid5(uuid.NAMESPACE_DNS, cfg.FAMILY)).upper()
        parts = {"document": "document.main", "styles": "styles", "settings": "settings", "fontTable": "fontTable"}
        types = (
            HEAD
            + f'<Types xmlns="{PKG}content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="odttf" ContentType="application/vnd.openxmlformats-officedocument.obfuscatedFont"/>'
            + "".join(f'<Override PartName="/word/{n}.xml" ContentType="{WML}{t}+xml"/>' for n, t in parts.items())
            + "</Types>"
        )
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", types)
            z.writestr("_rels/.rels", relationships([("rId1", "officeDocument", "word/document.xml")]))
            z.writestr(
                "word/document.xml",
                HEAD + f'<w:document {NS}><w:body>{"".join(self.body)}{section}</w:body></w:document>',
            )
            z.writestr(
                "word/_rels/document.xml.rels",
                relationships(
                    [
                        ("rId1", "styles", "styles.xml"),
                        ("rId2", "settings", "settings.xml"),
                        ("rId3", "fontTable", "fontTable.xml"),
                    ]
                ),
            )
            z.writestr("word/styles.xml", styles(self.size))
            z.writestr("word/settings.xml", settings())
            z.writestr("word/fontTable.xml", font_table(key))
            z.writestr(
                "word/_rels/fontTable.xml.rels",
                relationships([("rId1", "font", "fonts/font1.odttf"), ("rId2", "font", "fonts/font2.odttf")]),
            )
            for i, f in enumerate((cfg.TTF, cfg.MTTF), 1):
                with open(f, "rb") as src:
                    z.writestr(f"word/fonts/font{i}.odttf", obfuscate(src.read(), key))
        print(out, os.path.getsize(out) // 1024, "KB")
        return out
