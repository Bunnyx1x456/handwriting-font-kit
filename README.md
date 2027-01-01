# Handwriting → OpenType + Word math font pipeline

[Українською](README.uk.md)

A Python pipeline that turns photos of a person's own handwriting into two working fonts:

- a **text font** with contextual joining and alternates (`calt`, `liga`), Ukrainian Cyrillic, Latin, Greek, figures and symbols;
- a **math font** with an OpenType `MATH` table that Microsoft Word accepts in its equation editor.

![Pipeline stages](docs/img/pipeline.png)

![Text set with the generated font](docs/img/preview.png)

All pictures here come from the synthetic demo: its input pages are generated from a system font, so the repository contains nobody's handwriting.

## What it does

| Stage | Approach |
|---|---|
| Photo → ink | grid pitch by autocorrelation, optional perspective correction, ink optical density in the channel where the printed grid is faint |
| Ink → samples | connected components grouped in a slanted frame, baseline and x-height estimated per page |
| Repair | skeleton end points are matched to bridge strokes broken where the grid was removed |
| Sample → glyph | signed distance field, stroke-width normalisation, sub-pixel contours, quadratic TrueType outlines |
| Joining | the exit stroke is traced and redrawn for three entry heights; `calt` picks the form from the next letter |
| Alternates | up to 6 drawings per letter and 12 per figure, chosen by a chain of contextual rules |
| Math | 17 sizes of brackets and radicals, glyph assemblies for anything taller, `ssty` script forms, `MATH` constants |
| Word | a `.docx` specimen with both fonts embedded and formulas written as OMML |

![Contextual forms chosen by HarfBuzz](docs/img/alternates.png)

![Equations set with the generated math font](docs/img/formulas.png)

## Quick start

Linux and macOS:

```bash
pip install -r requirements.txt
python3 demo/make_demo.py
FONT_PROJECT=$PWD/demo_project python3 pipeline/build.py
```

Windows (PowerShell):

```powershell
pip install -r requirements.txt
python demo/make_demo.py
$env:FONT_PROJECT = "$PWD\demo_project"
python pipeline/build.py
```

The run takes two to six minutes and writes two `.ttf` files, `Specimen.docx` and charts of all alternates to `demo_project/out/`.
LibreOffice, Poppler, pandoc and Playwright are optional and only used to render check pictures.

To build a font from your own handwriting, follow [docs/guide.md](docs/guide.md).

## Results

| | Demo (synthetic) | Reference build (private dataset) |
|---|---|---|
| Text font | 3,949 glyphs, 338 characters | 3,666 glyphs, 339 characters |
| Math font | 4,700 glyphs, 1,397 characters | 4,417 glyphs, 1,398 characters |
| OpenType Sanitizer | passes | passes |

The reference build uses about 1,770 samples cut from real pages. Its matrices, fractions and brackets were checked in Microsoft Word.

## Notes on Word

Observations that shaped the design:

1. **Document math font.** With a custom font in `m:mathFont`, Word rendered no equations at all. The document keeps Cambria Math, and the custom font is set on the runs.
2. **Table layout of the math font.** It mirrors fonts Word is known to accept, such as Latin Modern Math: `usWinAscent`/`usWinDescent` equal to the bounding box, top accent attachments, non-empty horizontal coverage and a `GDEF` table (`mfix.py`).
3. **Line box clipping.** Word clips ink outside `usWinAscent`/`usWinDescent`, so text glyphs are fitted into that box.
4. **Alternates inside equations.** They do not rely on `calt`: the drawings are mapped to the Unicode math alphabets, and the OMML writer cycles through them.
5. **Features switched off.** `calt` can be disabled in Word, so the same lookups are also registered under `liga` and `clig`.

OpenType has no randomness: an alternate depends on its neighbours, so the same text always looks the same.

## Limitations

- The automatic choice of samples is a first draft and needs a visual review.
- Joins are modelled by code, not copied from connected writing.
- Characters without samples are drawn by formula and look neutral.
- Photos must show a 5 mm grid, which serves as the scale reference.

## Responsible use

Digitise only your own handwriting, or someone else's with their consent. Signatures are out of scope.

## Credits

Concept, handwriting dataset, review of samples and testing in Word: [Bunnyx1x456](https://github.com/Bunnyx1x456). The code was written with Claude (Anthropic).

## License

[MIT](LICENSE)
