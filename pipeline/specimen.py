"""Type specimen for Word -> out/Specimen.docx: text, contextual alternates, symbols and formulas."""

import cfg
from omml import T, cell, dl, frac, mat, r, sub, sup
from word import Document


def x(i):
    return sub(T("x"), T(str(i)))


def specimen():
    d = Document()
    d.label("Українська · Ukrainian")
    d.text("Щастям б'єш жук їх глицю в фон й ґедзь пріч.")
    d.label("English")
    d.text("The quick brown fox jumps over the lazy dog.")
    d.label("Contextual alternates: neighbouring repeats use different drawings")
    d.text("аааааа оооооо нннннн eeeeee 111111 222222")
    d.label("Capitals and figures")
    d.text("АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789, XIV, XIX")
    d.label("Symbols and Greek")
    d.text("a² + b² = c², x₁ ≥ 0, √144 = 12, √(x + y), n → ∞", "α β γ δ ε θ λ μ π σ φ ω Δ Σ Ω № % & @")
    d.label("Word equations: stretchy delimiters, matrices, fractions, scripts")
    d.formula(T("A=") + dl(mat(["1 2 3", "0 -4 1/2", "5 0 1"])) + T("  B=") + dl(mat(["1 -2", "0 7"]), "[", "]"))
    d.formula(T("Δ=") + dl(mat(["1 2", "3 4"]), "|", "|") + T("=") + r("−") + T("2"))
    system = [[(T("5") + x(1) + T("+2") + x(2) + T("≤10"),)], [(T("3") + x(1) + r("−") + x(2) + T("≥4"),)]]
    d.formula(dl(mat(system, jc="left"), "{", ""))
    d.formula(sup(T("A"), r("−") + T("1")) + T("=") + frac(T("1"), T("15")) + dl(mat(["7 -2", "0 1"]), "[", "]"))
    d.label("Native Word table")
    d.table([30, 25, 25, 25, 25], [["x", "0", "1", "2", "3"], ["y", (cell("1/2"),), "1", "3", "-7"]])
    return d.save(cfg.path("out", "Specimen.docx"))


if __name__ == "__main__":
    specimen()
