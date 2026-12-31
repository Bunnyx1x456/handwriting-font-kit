# Where each character is on the photos. Coordinates are read from work/view/page_<page>.png (31 units = 1 grid cell).
# All fields are described at the top of pipeline/page.py, rows.py, words.py and brackets.py.

PAGES = {
    # "A": dict(file="letters1.jpg"),
    # "B": dict(file="letters2.jpg", corners=[(210, 180), (2900, 150), (2950, 3900), (180, 3880)], squares=(32, 42)),  # perspective
}

ROWS = [
    # dict(pg="A", ch="а", y=(20, 75)),               # one character repeated along the row
    # dict(pg="A", ch="ї", y=(80, 140), gap=8),       # larger gap for characters made of several parts
    # dict(pg="A", ch="у", y=(140, 210), base=180),   # explicit baseline if the automatic one is off
    # dict(pg="B", ch="АаБбВв", y=(30, 90)),          # different characters in a row, one drawing of each
]

WORDS = [
    # ("A", 262, "мама", [100, 138, 170, 208, 240]),  # optional: letters cut out of connected words
]

BRACKETS = [
    # ("()", 2, "C", 10, 90, 60, 900),                # sign, height in grid cells, page, y0, y1, x0, x1
]
