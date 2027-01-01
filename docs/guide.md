# Building a font from your own handwriting

## 1. Capture pages

Write on 5 mm grid paper (the grid is the scale reference) with one pen, at your normal speed.

| Page | Content | Repeats |
|---|---|---|
| 1–2 | lowercase letters, one letter per row, **not connected** | 8–12 |
| 3 | capitals | 6–8 |
| 4 | the second alphabet, if needed | 6–8 |
| 5 | figures 0–9, then small superscript figures | 14–20 |
| 6 | punctuation, operators, Greek letters you need | 6–8 |
| 7 | brackets `( ) [ ] { }`, bars and `∫` in pairs, 2 to 10 cells high | 6–10 pairs |

Leave one or two empty cells between characters, one row between lines and two cells inside a pair of brackets.
Photograph from above in daylight, without flash or hand shadow.

## 2. Steps

The project folder is `project/`, or any folder given in `FONT_PROJECT`. On Windows type `python` instead of `python3`.

| Step | Command | Check |
|---|---|---|
| Names, slant | edit `settings.py` | |
| Photo → ink, 31 units per cell | `python3 pipeline/page.py` | `work/view/page_*.png`: a printed cell measures 31 units (otherwise set `pitch`) |
| Mark the rows | edit `layout.py`, run `python3 pipeline/rows.py` | the number of characters found per row matches the page |
| Brackets | `python3 pipeline/brackets.py` | `work/view/brackets_*.png`: the red line follows the ink |
| Letters from connected words (optional) | `python3 pipeline/words.py --ruler …`, then `python3 pipeline/words.py` | |
| First choice of samples | `python3 pipeline/autosel.py` | **every** `work/view/review_*.png`; a green frame marks the chosen ones |
| Corrections | edit `selection.py`; `python3 pipeline/sample.py NUMBER` shows a sample with a ruler | |
| Fonts, specimen, checks | `python3 pipeline/build.py` | `out/`, `work/view/preview.png`, `work/view/formulas.png` |

Sample numbers never change: new photos only append samples, so an existing selection stays valid.

## 3. What to look for

- Judge the slant by eye on the page picture; the printed estimate is a hint.
- Too many characters in a row: raise `gap` (a character fell apart) or `amin` (dirt). Too few: lower `gap`.
- Strokes break where they cross a printed line. Most gaps are bridged; add the rest with `TOUCH`.
- Letters with a tail get their baseline from the height of the other letters. If one jumps, give its row a `base`.
- Word-initial forms (`INI`) must have nothing drawn before the letter. A letter with a wide crossbar, such as `t`, gets these forms from its ordinary samples if none are chosen.
- Joining strokes are drawn by the font, not copied from the samples. They are cut off samples taken from words; if an isolated letter was written with such a stroke, add its number to `TRIM`. The last letter of a word keeps its own ending and gets no stroke after it.
- One bad alternate shows up in every paragraph: three good ones beat six mixed ones.

## 4. How the font is organised

- 31 px per grid cell, 6 raster px per unit. Letters are processed upright (shear `K`) and slanted again in the last step.
- `EX` in `glyphs.py` says where a letter ends (`B` bottom, `O` side of a bowl, `T` top right, `L` the loop of its tail, `N` no join), `EN` where it begins (`l`, `m`, `h`).
  A join goes to the place where the first stroke of the next letter starts, the way a pen moves: to the top of `i` or `к`, to the side of `a` or `о`, under the crossbar of `t`.
  The beginning of that stroke is cut off and drawn again together with the join (`lead_in()`), so the two run into each other without a bump.
  Letters that end at the bottom are moved up or down a little so that their last turn is on the line, where the join runs.
  The letters in `LOOP` (`у`, `д`, `р`, `з`, `ф`, `ц`, `щ`, `f`, `j`, `p`, `y`) get a loop instead of the tail they were written with, also at the end of a word. The loop of `р` and `p` is narrow, in line with the stem. A letter written without a tail stays as it is.
  Forms `.l`, `.h`, `.f` hold the exit for a low, high or missing next letter; `lower()` draws the stroke. Adapt these tables to another hand.
- `XIX` or `IV` typed as letters become Roman numerals, and `√` extends its bar over the number or bracket that follows.

## 5. Before release

- `python3 pipeline/check.py`: both fonts pass the sanitizer and no glyph leaves the line box.
- Read the line `no samples for:` in the build log: those characters are missing or drawn by formula.
- Open `Specimen.docx` in Microsoft Word. An installed font with the same family name wins over the embedded one, so uninstall old versions or rename the family.

## Files

| Files | Role |
|---|---|
| `cfg.py`, `sel.py`, `store.py`, `osdep.py` | settings, selection, sample storage, differences between operating systems |
| `page.py`, `desk.py`, `rows.py`, `words.py`, `brackets.py` | photo → samples |
| `autosel.py`, `sample.py` | first choice and inspection of samples |
| `bridge.py`, `glyphs.py`, `symbols.py`, `basic.py`, `brk.py`, `drawn.py` | samples → outlines, joins, symbols, brackets |
| `mkfont.py`, `mathfont.py`, `mfix.py` | font assembly |
| `omml.py`, `word.py`, `specimen.py` | Word specimen |
| `check.py`, `preview.py`, `charts.py`, `figures.py`, `build.py` | checks, pictures, build script |
