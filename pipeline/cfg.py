"""Paths and settings of the active font project.

The project folder is $FONT_PROJECT, or ./project next to this package. It holds
settings.py, layout.py, selection.py and photos/; everything generated goes to data/, work/ and out/.
"""

import math
import os

CODE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(CODE)
PROJ = os.path.abspath(os.environ.get("FONT_PROJECT") or os.path.join(KIT, "project"))


def path(*parts):
    """Path inside the project; missing folders are created."""
    p = os.path.join(PROJ, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def run(name, ns):
    """Execute a python file of the project inside the dictionary ns."""
    f = os.path.join(PROJ, name)
    if os.path.exists(f):
        exec(compile(open(f, encoding="utf8").read(), f, "exec"), ns)
    return ns


def layout():
    return run("layout.py", dict(PAGES={}, ROWS=[], WORDS=[], BRACKETS=[]))


def ps(family):
    """PostScript name of a family."""
    return family.replace(" ", "") + "-Regular"


_s = dict(
    FAMILY="My Hand",
    MATH="My Math",
    AUTHOR="",
    VERSION="1.0",
    SLANT=0.45,
    PEN=2.42,
    UNITS=28.2,
    INK="1F2430",
    LANG="uk-UA",
    LABEL_FONT="DejaVuSans.ttf",
)
run("settings.py", _s)

FAMILY, MATH, AUTHOR, VERSION = _s["FAMILY"], _s["MATH"], _s["AUTHOR"], _s["VERSION"]
SLANT, PEN, UNITS = _s["SLANT"], _s["PEN"], _s["UNITS"]
INK, LANG, LABEL_FONT = _s["INK"], _s["LANG"], _s["LABEL_FONT"]
RGB = tuple(int(INK[i : i + 2], 16) for i in (0, 2, 4))
ITALIC = -round(math.degrees(math.atan(SLANT)))

TTF = path("out", ps(FAMILY) + ".ttf")
MTTF = path("out", ps(MATH) + ".ttf")
RAWM = path("work", "math_raw.ttf")
