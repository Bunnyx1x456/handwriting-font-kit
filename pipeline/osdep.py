"""What differs between operating systems: the cairo binding, system fonts and image files in folders with non-Latin names."""

import os
from functools import lru_cache

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import ImageFont

try:
    import cairo  # pycairo: its Windows wheels contain the cairo library
except ImportError:
    import cairocffi as cairo  # noqa: F401  uses the cairo library of the system

# DejaVu Sans covers everything; the others come with Windows and macOS
FONTS = ("DejaVuSans.ttf", "segoeui.ttf", "seguisym.ttf", "arial.ttf", "Arial Unicode.ttf", "Arial.ttf")


@lru_cache(None)
def _font(name):
    """(path, family, characters) of an installed font, or None"""
    try:
        f = ImageFont.truetype(name, 10)
    except OSError:
        return None
    return f.path, f.getname()[0], frozenset(TTFont(f.path, lazy=True, fontNumber=0).getBestCmap())


@lru_cache(None)
def find_font(text, first=None):
    """The installed font that lacks the fewest characters of text -> (path, family, missing characters)"""
    found = [f for f in map(_font, ([first] if first else []) + list(FONTS)) if f]
    if not found:
        raise SystemExit("No label font found: install DejaVu Sans or set LABEL_FONT in settings.py")
    missing = lambda f: "".join(c for c in text if ord(c) not in f[2])
    path, family, _ = best = min(found, key=lambda f: len(missing(f)))
    return path, family, missing(best)


def label_font(text, size, first=None):
    return ImageFont.truetype(find_font(text, first)[0], size)


def imread(f):
    """cv2.imread cannot open paths with Cyrillic letters on Windows"""
    return cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)


def imwrite(f, im, params=()):
    ok, data = cv2.imencode(os.path.splitext(f)[1], im, list(params))
    if not ok:
        raise OSError("cannot encode " + f)
    data.tofile(f)
