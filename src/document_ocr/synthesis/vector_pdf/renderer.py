"""Pure-Python zero-dependency Direct Vector PDF 1.4 Renderer for Bills of Lading.

Replaces Chromium HTML/CSS rendering for exact-coordinate Bill of Lading synthesis:
  - Draws exact vector strokes with per-side border styles (none/hairline/thin/medium/dashed),
  - Draws Standard-14 PDF fonts with Step-2d empirically calibrated PP-OCRv6 heights & `Tz` widths,
  - Supports rotated `90 deg` vertical margin sidebars and optional translucent watermarks,
  - Validates all page bounds & text non-overlap invariants loudly BEFORE emitting bytes.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

from document_ocr.synthesis.vector_pdf.metrics import (
    estimate_text_width_pt,
)
from document_ocr.synthesis.vector_pdf.schema import (
    BorderWeight,
    PdfFontFamily,
    VectorDocumentSpec,
    VectorPageSpec,
    _position_text_line,
    validate_page_geometry,
)

_FONT_RESOURCE_REFS: dict[PdfFontFamily, bytes] = {
    "Helvetica": b"/F1",
    "Helvetica-Bold": b"/F2",
    "Courier": b"/F3",
    "Courier-Bold": b"/F4",
    "Times-Roman": b"/F5",
    "Times-Bold": b"/F6",
}

_FONT_BASE_NAMES: tuple[tuple[bytes, bytes], ...] = (
    (b"/F1", b"/Helvetica"),
    (b"/F2", b"/Helvetica-Bold"),
    (b"/F3", b"/Courier"),
    (b"/F4", b"/Courier-Bold"),
    (b"/F5", b"/Times-Roman"),
    (b"/F6", b"/Times-Bold"),
)

_BORDER_STROKE_SPEC: dict[BorderWeight, tuple[float, bytes]] = {
    "none": (0.0, b"[] 0 d"),
    "hairline": (0.35, b"[] 0 d"),
    "thin": (0.55, b"[] 0 d"),
    "medium": (1.05, b"[] 0 d"),
    "dashed": (0.55, b"[2.5 2.0] 0 d"),
}


_PUNCTUATION: dict[int, str] = str.maketrans(
    {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)

# Explicit lossless transliteration for Latin letters outside WinAnsi (cp1252) so Turkish/Polish/
# Central-European/Nordic diacritics NEVER silently collapse into '?' inside PDF streams.
_NON_WINANSI_LATIN_MAP: dict[int, str] = (
    str.maketrans(
        {
            "\u0130": "I",  # Latin capital I with dot above
            "\u0131": "i",  # Latin small dotless i
            "\u015e": "S",  # Ş
            "\u015f": "s",  # ş
            "\u011e": "G",  # Ğ
            "\u011f": "g",  # ğ
            "\u017b": "Z",  # Ż
            "\u017c": "z",  # ż
            "\u0179": "Z",  # Ź
            "\u017a": "z",  # ź
            "\u0141": "L",  # Ł
            "\u0142": "l",  # ł
            "\u0104": "A",  # Ą
            "\u0105": "a",  # ą
            "\u0106": "C",  # Ć
            "\u0107": "c",  # ć
            "\u010c": "C",  # Č
            "\u010d": "c",  # č
            "\u0118": "E",  # Ę
            "\u0119": "e",  # ę
            "\u0143": "N",  # Ń
            "\u0144": "n",  # ń
            "\u015a": "S",  # Ś
            "\u015b": "s",  # ś
            "\u0102": "A",  # Ă
            "\u0103": "a",  # ă
            "\u0218": "S",  # Ș
            "\u0219": "s",  # ș
            "\u021a": "T",  # Ț
            "\u021b": "t",  # ț
            "\u0110": "D",  # Đ
            "\u0111": "d",  # đ
            "\u0150": "O",  # Ő
            "\u0151": "o",  # ő
            "\u0170": "U",  # Ű
            "\u0171": "u",  # ű
            "\u016e": "U",  # Ů
            "\u016f": "u",  # ů
            "\u0158": "R",  # Ř
            "\u0159": "r",  # ř
            "\u0164": "T",  # Ť
            "\u0165": "t",  # ť
            "\u010e": "D",  # Ď
            "\u010f": "d",  # ď
            "\u0147": "N",  # Ň
            "\u0148": "n",  # ň
            "\u011a": "E",  # Ě
            "\u011b": "e",  # ě
        }
    )
    | _PUNCTUATION
)


def normalize_winansi_text(text: str) -> str:
    """Losslessly map Latin characters outside WinAnsi (cp1252) to clean ASCII base letters.

    Preserves all native cp1252 characters (e.g., é, ü, ö, ä, ç, ñ, á, ó, °, €, £) intact.
    Must be called BEFORE locking R35 targets and rendering PDFs so printed ink and targets
    agree 100% without silent '?' corruption.
    """
    mapped = text.translate(_NON_WINANSI_LATIN_MAP)
    out_chars: list[str] = []
    for ch in mapped:
        try:
            ch.encode("cp1252")
            out_chars.append(ch)
        except UnicodeEncodeError:
            decomposed = unicodedata.normalize("NFKD", ch)
            base = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
            if base:
                try:
                    base.encode("cp1252")
                    out_chars.append(base)
                    continue
                except UnicodeEncodeError:
                    pass
            raise ValueError(
                f"Character {ch!r} (U+{ord(ch):04X}) in {text!r} cannot be losslessly encoded "
                "into Standard-14 WinAnsi (cp1252); embed a TrueType font or sanitize upstream."
            ) from None
    return "".join(out_chars)


def is_winansi_encodable(text: str) -> bool:
    """Return True iff every character in `text` encodes natively into WinAnsi (cp1252)."""
    try:
        text.translate(_PUNCTUATION).encode("cp1252")
        return True
    except UnicodeEncodeError:
        return False


def normalize_target_winansi(obj: object) -> object:
    """Recursively apply `normalize_winansi_text` to all strings in a nested target structure."""
    if isinstance(obj, str):
        return normalize_winansi_text(obj)
    if isinstance(obj, list):
        return [normalize_target_winansi(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(normalize_target_winansi(v) for v in obj)
    if isinstance(obj, dict):
        return {k: normalize_target_winansi(v) for k, v in obj.items()}
    return obj


def encode_pdf_winansi_literal(text: str) -> bytes:
    """Encode text into a WinAnsi PDF literal body (without outer parens).

    Fails loudly with `ValueError` on any unencodable character — NEVER substitutes '?'.
    """
    try:
        # Encode once per line. Escape the PDF literal delimiters only after
        # WinAnsi conversion so byte validation and glyph measurement agree.
        raw = (
            text.encode("ascii")
            if text.isascii()
            else text.translate(_PUNCTUATION).encode("cp1252")
        )
    except UnicodeEncodeError as exc:
        ch = text[exc.start]
        raise ValueError(
            f"Unencodable non-WinAnsi glyph {ch!r} (U+{ord(ch):04X}) in PDF text {text!r}. "
            "Normalize both target and display text via `normalize_winansi_text` upstream."
        ) from exc
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _stroke_segment(
    cmds: list[bytes],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    weight: BorderWeight,
    rgb: tuple[float, float, float],
) -> None:
    if weight == "none":
        return
    width_pt, dash_cmd = _BORDER_STROKE_SPEC[weight]
    r, g, b = rgb
    cmds.append(
        f"{r:.3f} {g:.3f} {b:.3f} RG {width_pt:.2f} w ".encode("ascii")
        + dash_cmd
        + f" {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S\n".encode("ascii")
    )


def build_vector_page_stream(
    page: VectorPageSpec,
    *,
    validate: bool = True,
    check_text_overlaps: bool = True,
    check_horizontal_ink_bounds: bool = False,
) -> bytes:
    """Compile a `VectorPageSpec` into a raw PDF 1.4 content stream."""
    if validate:
        validate_page_geometry(
            page,
            check_text_overlaps=check_text_overlaps,
            check_horizontal_ink_bounds=check_horizontal_ink_bounds,
        )

    w_pt = page.page_width_pt
    h_pt = page.page_height_pt
    cmds: list[bytes] = []

    # 1. Page background fill
    bg_r, bg_g, bg_b = page.background_rgb
    cmds.append(
        f"{bg_r:.3f} {bg_g:.3f} {bg_b:.3f} rg 0 0 {w_pt:.2f} {h_pt:.2f} re f\n".encode("ascii")
    )

    # 2. Optional faint diagonal/horizontal watermark behind form ink
    if page.watermark_text:
        wm_esc = encode_pdf_winansi_literal(page.watermark_text)
        wm_fs = 54.0
        wm_w = estimate_text_width_pt(page.watermark_text, "Helvetica-Bold", wm_fs)
        wx = max(20.0, (w_pt - wm_w) * 0.5)
        wy = h_pt * 0.48
        cmds.append(
            b"0.86 0.86 0.86 rg BT /F2 "
            + f"{wm_fs:.1f} Tf 1 0 0 1 {wx:.2f} {wy:.2f} Tm (".encode("ascii")
            + wm_esc
            + b") Tj ET\n"
        )

    # 3. Region fills first (so borders draw cleanly on top)
    for rect in page.rects:
        if rect.fill_rgb is None:
            continue
        fr, fg, fb = rect.fill_rgb
        px1 = rect.x1 * w_pt
        py_bot = h_pt * (1.0 - rect.y2)
        rw = (rect.x2 - rect.x1) * w_pt
        rh = (rect.y2 - rect.y1) * h_pt
        cmds.append(
            f"{fr:.3f} {fg:.3f} {fb:.3f} rg {px1:.2f} {py_bot:.2f} {rw:.2f} {rh:.2f} re f\n".encode(
                "ascii"
            )
        )

    # 4. Region per-side borders
    for rect in page.rects:
        if not rect.borders.any_drawn():
            continue
        px1, px2 = rect.x1 * w_pt, rect.x2 * w_pt
        py_top, py_bot = h_pt * (1.0 - rect.y1), h_pt * (1.0 - rect.y2)
        _stroke_segment(cmds, px1, py_top, px2, py_top, rect.borders.top, rect.stroke_rgb)
        _stroke_segment(cmds, px1, py_bot, px2, py_bot, rect.borders.bottom, rect.stroke_rgb)
        _stroke_segment(cmds, px1, py_top, px1, py_bot, rect.borders.left, rect.stroke_rgb)
        _stroke_segment(cmds, px2, py_top, px2, py_bot, rect.borders.right, rect.stroke_rgb)

    # 5. Explicit standalone vector rules
    for rule in page.rules:
        _stroke_segment(
            cmds,
            rule.x1 * w_pt,
            h_pt * (1.0 - rule.y1),
            rule.x2 * w_pt,
            h_pt * (1.0 - rule.y2),
            rule.weight,
            rule.color_rgb,
        )

    # Reset dash state before text drawing
    cmds.append(b"[] 0 d\n")

    # 6. Positioned text lines
    for line in page.text_lines:
        txt = line.text.strip()
        if not txt:
            continue
        fref = _FONT_RESOURCE_REFS[line.font_family]
        tr, tg, tb = line.color_rgb
        esc = encode_pdf_winansi_literal(txt)
        fs, tz, px, py, _, _, _ = _position_text_line(line, txt, w_pt, h_pt)
        axes = "0 1 -1 0" if line.rotated_ccw_90 else "1 0 0 1"
        cmds.append(
            f"{tr:.3f} {tg:.3f} {tb:.3f} rg BT ".encode("ascii")
            + fref
            + f" {fs:.2f} Tf {tz:.1f} Tz {axes} {px:.2f} {py:.2f} Tm (".encode("ascii")
            + esc
            + b") Tj ET\n"
        )

    return b"".join(cmds)


def render_vector_document_pdf_bytes(
    doc: VectorDocumentSpec,
    *,
    validate: bool = True,
    check_text_overlaps: bool = True,
) -> bytes:
    """Compile a multi-page `VectorDocumentSpec` directly into valid PDF 1.4 bytes."""
    n_pages = len(doc.pages)
    # Object numbering:
    #   1: Catalog
    #   2: Pages
    #   3..8: Standard-14 Type1 Font objects (/F1../F6)
    #   9..: alternating (Page object, Content stream object) per page
    font_obj_ids = list(range(3, 3 + len(_FONT_BASE_NAMES)))
    font_res_entries = b" ".join(
        fref + f" {oid} 0 R".encode("ascii")
        for (fref, _), oid in zip(_FONT_BASE_NAMES, font_obj_ids, strict=True)
    )
    font_res_dict = b"<< /Font << " + font_res_entries + b" >> >>"

    first_page_oid = 3 + len(_FONT_BASE_NAMES)
    page_oids = [first_page_oid + 2 * i for i in range(n_pages)]
    kids_bytes = b" ".join(f"{oid} 0 R".encode("ascii") for oid in page_oids)

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [ ".encode("ascii")
        + kids_bytes
        + f" ] /Count {n_pages} >>".encode("ascii"),
    ]
    for _, base_name in _FONT_BASE_NAMES:
        objects.append(
            b"<< /Type /Font /Subtype /Type1 /BaseFont "
            + base_name
            + b" /Encoding /WinAnsiEncoding >>"
        )

    for idx, page in enumerate(doc.pages):
        stream = build_vector_page_stream(
            page,
            validate=validate,
            check_text_overlaps=check_text_overlaps,
        )
        content_oid = page_oids[idx] + 1
        w_pt = page.page_width_pt
        h_pt = page.page_height_pt
        mbox = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_pt:.2f} {h_pt:.2f}] /Resources "
        page_dict = (
            mbox.encode("ascii")
            + font_res_dict
            + f" /Contents {content_oid} 0 R >>".encode("ascii")
        )
        stream_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream"
        )
        objects.append(page_dict)
        objects.append(stream_obj)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for oid, obj_bytes in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{oid} 0 obj\n".encode("ascii"))
        out.extend(obj_bytes)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    out.extend(trailer.encode("ascii"))
    return bytes(out)


def render_vector_document_pdf(
    doc: VectorDocumentSpec,
    out_path: Path,
    *,
    validate: bool = True,
    check_text_overlaps: bool = True,
) -> Path:
    """Write a compiled multi-page `VectorDocumentSpec` to `out_path` and return it."""
    pdf_bytes = render_vector_document_pdf_bytes(
        doc,
        validate=validate,
        check_text_overlaps=check_text_overlaps,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pdf_bytes)
    return out_path
