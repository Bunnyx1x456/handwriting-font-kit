"""Which sample goes into which variant. Defaults -> data/auto.json (autosel.py) -> selection.py of the project (hand corrections win)."""

import json
import os
import cfg
from basic import BASIC

NV = 6  # variants of every letter
SEL = {}
NEW = {}  # character -> sample ids; NEW: symbols that are resized to the heights in symbols.NPOS / NCEN
DIG12 = {}
SUPR = {}
INI = {}  # 12 variants of a digit; real superscript digits; samples for the first letter of a word
SMALL = {}
SCALE = {}  # sample used for tiny n x a k i j; extra scale of one sample
MAIN = set()
FAT = set()
NOBR = set()  # keep the largest piece only; keep the pen width as it is; do not bridge gaps
TRIM = set()
KEEP = set()  # cut off the strokes to the neighbours / leave them (default: cut in samples taken from words)
CROP = {}
BOT = {}
CLOSE = {}
CRUMB = {}
SHEAR = {}
ADD = {}
TOUCH = {}  # see selection.py for the meaning
PICK = {}
TXT = {}
BIGINT = []  # brackets for the math font / for the text font (ids in data/brackets.pkl)
_f = os.path.join(cfg.PROJ, "data", "auto.json")
if os.path.exists(_f):
    _a = json.load(open(_f, encoding="utf8"))
    SEL.update(_a["SEL"])
    NEW.update(_a["NEW"])
    DIG12.update(_a["DIG12"])
    INI.update(_a["INI"])
    PICK.update(_a.get("PICK", {}))
    TXT.update(_a.get("TXT", {}))
    CRUMB.update({int(k): v for k, v in _a.get("CRUMB", {}).items()})
cfg.run("selection.py", globals())
for _k, _v in DIG12.items():
    SEL.setdefault(_k, _v)
for _k in "0123456789":
    if _k in SEL:
        DIG12.setdefault(_k, SEL[_k])
SEL.update(NEW)
for _c in "()[]{}|∫":
    NEW[_c] = SEL[_c] = ["b"]  # brackets come from brk.py
for _c in BASIC:
    if _c not in SEL:
        SEL[_c] = NEW[_c] = ["d"]  # no sample: drawn by basic.py
