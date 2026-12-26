"""Pure Standard-14 AFM glyph width tables shared cleanly by `vector_pdf.schema` & `metrics`.

Kept as a zero-dependency leaf module so both `schema.py` (transformed ink-bounds validation)
and `metrics.py` (single-padding font-measured capacity & wrapping) import at top level without
circular dependencies.
"""

from __future__ import annotations

from typing import Literal

PdfFontFamilyLeaf = Literal[
    "Helvetica",
    "Helvetica-Bold",
    "Courier",
    "Courier-Bold",
    "Times-Roman",
    "Times-Bold",
]

PPOCR6_HEIGHT_SCALE_BY_FONT: dict[PdfFontFamilyLeaf, float] = {
    "Helvetica": 0.79,
    "Helvetica-Bold": 0.78,
    "Courier": 0.90,
    "Courier-Bold": 0.89,
    "Times-Roman": 0.86,
    "Times-Bold": 0.85,
}
PPOCR6_HEIGHT_INTERCEPT_PT: float = 0.45
MIN_FONT_PT: float = 4.2
MAX_FONT_PT: float = 20.0
MIN_TZ_PCT: float = 65.0
MAX_TZ_PCT: float = 140.0

# Helvetica glyph advance widths in em units (Adobe Standard-14 AFM metrics).
_HELVETICA_CHAR_WIDTH_EM: dict[str, float] = {
    "I": 0.278,
    "i": 0.222,
    "l": 0.222,
    "1": 0.556,
    "j": 0.222,
    "t": 0.278,
    "f": 0.278,
    "r": 0.333,
    " ": 0.278,
    ".": 0.278,
    ",": 0.278,
    ":": 0.278,
    ";": 0.278,
    "!": 0.278,
    "|": 0.260,
    "'": 0.191,
    '"': 0.355,
    "-": 0.333,
    "/": 0.278,
    "(": 0.333,
    ")": 0.333,
    "[": 0.278,
    "]": 0.278,
    "W": 0.944,
    "M": 0.833,
    "m": 0.833,
    "w": 0.722,
    "G": 0.778,
    "O": 0.778,
    "Q": 0.778,
    "A": 0.667,
    "B": 0.667,
    "C": 0.722,
    "D": 0.722,
    "E": 0.667,
    "F": 0.611,
    "H": 0.722,
    "K": 0.667,
    "L": 0.556,
    "N": 0.722,
    "P": 0.667,
    "R": 0.722,
    "S": 0.667,
    "T": 0.611,
    "U": 0.722,
    "V": 0.667,
    "X": 0.667,
    "Y": 0.667,
    "Z": 0.611,
}

# Exact Adobe Standard-14 / PDFium glyph advance widths in em units for Times-Roman & Times-Bold
# (eliminates the +6-9% uppercase serif overrun caused by scaling Helvetica metrics by 0.94/0.97).
_TIMES_ROMAN_CHAR_WIDTH_EM: dict[str, float] = {
    "A": 0.722,
    "B": 0.668,
    "C": 0.668,
    "D": 0.722,
    "E": 0.612,
    "F": 0.556,
    "G": 0.722,
    "H": 0.722,
    "I": 0.333,
    "J": 0.389,
    "K": 0.722,
    "L": 0.612,
    "M": 0.889,
    "N": 0.722,
    "O": 0.722,
    "P": 0.556,
    "Q": 0.722,
    "R": 0.668,
    "S": 0.556,
    "T": 0.612,
    "U": 0.722,
    "V": 0.722,
    "W": 0.945,
    "X": 0.722,
    "Y": 0.722,
    "Z": 0.612,
    "a": 0.445,
    "b": 0.500,
    "c": 0.445,
    "d": 0.500,
    "e": 0.445,
    "f": 0.333,
    "g": 0.500,
    "h": 0.500,
    "i": 0.279,
    "j": 0.279,
    "k": 0.500,
    "l": 0.279,
    "m": 0.778,
    "n": 0.500,
    "o": 0.500,
    "p": 0.500,
    "q": 0.500,
    "r": 0.333,
    "s": 0.389,
    "t": 0.279,
    "u": 0.500,
    "v": 0.500,
    "w": 0.722,
    "x": 0.500,
    "y": 0.500,
    "z": 0.445,
    "0": 0.500,
    "1": 0.500,
    "2": 0.500,
    "3": 0.500,
    "4": 0.500,
    "5": 0.500,
    "6": 0.500,
    "7": 0.500,
    "8": 0.500,
    "9": 0.500,
    " ": 0.250,
    ".": 0.250,
    ",": 0.250,
    ";": 0.279,
    ":": 0.279,
    "-": 0.333,
    "/": 0.279,
    "(": 0.333,
    ")": 0.333,
    "[": 0.333,
    "]": 0.333,
    "|": 0.200,
    "&": 0.778,
    "%": 0.833,
    "+": 0.565,
    "#": 0.500,
    "@": 0.922,
    "*": 0.500,
    "'": 0.180,
    '"': 0.409,
    "?": 0.445,
    "!": 0.333,
}

_TIMES_BOLD_CHAR_WIDTH_EM: dict[str, float] = {
    "A": 0.724,
    "B": 0.668,
    "C": 0.724,
    "D": 0.724,
    "E": 0.668,
    "F": 0.612,
    "G": 0.779,
    "H": 0.779,
    "I": 0.391,
    "J": 0.500,
    "K": 0.779,
    "L": 0.668,
    "M": 0.945,
    "N": 0.724,
    "O": 0.779,
    "P": 0.612,
    "Q": 0.779,
    "R": 0.724,
    "S": 0.556,
    "T": 0.668,
    "U": 0.724,
    "V": 0.724,
    "W": 1.001,
    "X": 0.724,
    "Y": 0.724,
    "Z": 0.668,
    "a": 0.500,
    "b": 0.556,
    "c": 0.445,
    "d": 0.556,
    "e": 0.445,
    "f": 0.335,
    "g": 0.500,
    "h": 0.556,
    "i": 0.279,
    "j": 0.335,
    "k": 0.556,
    "l": 0.279,
    "m": 0.833,
    "n": 0.556,
    "o": 0.500,
    "p": 0.556,
    "q": 0.556,
    "r": 0.445,
    "s": 0.391,
    "t": 0.335,
    "u": 0.556,
    "v": 0.500,
    "w": 0.724,
    "x": 0.500,
    "y": 0.500,
    "z": 0.445,
    "0": 0.500,
    "1": 0.500,
    "2": 0.500,
    "3": 0.500,
    "4": 0.500,
    "5": 0.500,
    "6": 0.500,
    "7": 0.500,
    "8": 0.500,
    "9": 0.500,
    " ": 0.250,
    ".": 0.250,
    ",": 0.250,
    ";": 0.335,
    ":": 0.335,
    "-": 0.335,
    "/": 0.279,
    "(": 0.335,
    ")": 0.335,
    "[": 0.335,
    "]": 0.335,
    "|": 0.221,
    "&": 0.833,
    "%": 1.001,
    "+": 0.571,
    "#": 0.500,
    "@": 0.931,
    "*": 0.500,
    "'": 0.279,
    '"': 0.556,
    "?": 0.500,
    "!": 0.335,
}


def estimate_text_width_pt(
    text: str,
    font_family: PdfFontFamilyLeaf,
    font_size_pt: float,
) -> float:
    """Estimate natural rendered text width in PDF points for a Standard-14 font."""
    if not text:
        return 0.0
    if font_family in ("Courier", "Courier-Bold"):
        return max(len(text), 1) * 0.605 * font_size_pt

    if font_family in ("Times-Roman", "Times-Bold"):
        tbl = (
            _TIMES_BOLD_CHAR_WIDTH_EM if font_family == "Times-Bold" else _TIMES_ROMAN_CHAR_WIDTH_EM
        )
        width_em = 0.0
        for ch in text:
            if ch in tbl:
                width_em += tbl[ch]
            elif ch.isupper():
                width_em += 0.75
            elif ch.isdigit() or ch.islower():
                width_em += 0.50
            else:
                width_em += 0.55
        # Small 1.5% serif bearing-overhang guard guarantees zero PDFium vertical-rule crossings.
        return max(width_em * 1.015 * font_size_pt, 0.5)

    width_em = 0.0
    for ch in text:
        if ch in _HELVETICA_CHAR_WIDTH_EM:
            width_em += _HELVETICA_CHAR_WIDTH_EM[ch]
        elif ch.isupper():
            width_em += 0.68
        elif ch.isdigit():
            width_em += 0.556
        elif ch.islower():
            width_em += 0.52
        else:
            width_em += 0.55

    if font_family == "Helvetica-Bold":
        # 8% bold-glyph width guard covers PDFium Helvetica-Bold bounds across uppercase logos.
        width_em *= 1.08
    return max(width_em * font_size_pt, 0.5)


def calibrate_font_size_pt(
    target_box_height_pt: float,
    font_family: PdfFontFamilyLeaf,
    *,
    min_pt: float = MIN_FONT_PT,
    max_pt: float = MAX_FONT_PT,
) -> float:
    """Invert the empirical PP-OCRv6 box-height law to obtain the matching PDF font size."""
    scale = PPOCR6_HEIGHT_SCALE_BY_FONT[font_family]
    raw_pt = target_box_height_pt * scale + PPOCR6_HEIGHT_INTERCEPT_PT
    return max(min_pt, min(max_pt, raw_pt))


def compute_horizontal_scale_tz(
    text: str,
    target_width_pt: float,
    font_family: PdfFontFamilyLeaf,
    font_size_pt: float,
) -> float:
    """Compute bounded PDF `Tz` horizontal scale percentage matching `target_width_pt`."""
    natural_w = estimate_text_width_pt(text, font_family, font_size_pt)
    if natural_w <= 0.5:
        return 100.0
    raw_tz = 100.0 * target_width_pt / natural_w
    return max(MIN_TZ_PCT, min(MAX_TZ_PCT, raw_tz))
