"""Cross-check Standard-14 metrics against actual emitted PDF, page geometry and Clerk."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from typing import get_args

import numpy as np
import pypdfium2 as pdfium
import pytest

from document_ocr.synthesis.flow_v8.clerk import _CargoLineItem, _pack_cargo_items_into_canvas
from document_ocr.synthesis.flow_v8.packets import carrier_identity_from_r35_scenario
from document_ocr.synthesis.flow_v8.renderer import (
    RenderRegionSpec,
    build_unified_table_column_plan,
)
from document_ocr.synthesis.vector_pdf import (
    PdfFontFamily,
    VectorDocumentSpec,
    VectorPageSpec,
    VectorRule,
    VectorTextLine,
    encode_pdf_winansi_literal,
    estimate_text_width_pt,
    render_vector_document_pdf_bytes,
)
from document_ocr.synthesis.vector_pdf._font_widths import text_vertical_extents_pt
from document_ocr.synthesis.vector_pdf.metrics import (
    OPTICAL_CLEARANCE_PT,
    fit_horizontal_scale_tz,
    fit_text_into_box,
)
from document_ocr.synthesis.vector_pdf.schema import compute_text_line_ink_box_norm


@pytest.mark.parametrize("face", get_args(PdfFontFamily))
def test_all_printable_winansi_metrics_match_pdfium(face: PdfFontFamily) -> None:
    """Anchor-to-anchor displacement measures advances independently of side bearings."""
    glyphs = []
    for value in range(32, 256):
        if value == 127:
            continue
        try:
            glyphs.append(bytes([value]).decode("cp1252"))
        except UnicodeDecodeError:
            continue
    assert len(glyphs) == 218
    size = 10.0
    repeats = 16
    pages = []
    for ch in ["", *glyphs]:
        line = VectorTextLine(
            text="H" + ch * repeats + "H",
            x1=0.03,
            y1=0.20,
            x2=0.97,
            y2=0.25,
            font_family=face,
            font_size_pt=size,
            explicit_tz_pct=100,
        )
        pages.append(VectorPageSpec(text_lines=(line,)))
    baseline = round(pages[0].page_height_pt * (1.0 - 0.225) - 0.34 * size, 2)
    data = render_vector_document_pdf_bytes(VectorDocumentSpec("anchors", tuple(pages)))
    doc = pdfium.PdfDocument(data)
    try:
        # Page zero is HH. Subtract its advance to isolate the repeated test glyph.
        with closing(doc[0]) as page:
            text = page.get_textpage()
            reference = text.get_charbox(1)[0] - text.get_charbox(0)[0]
        for i, ch in enumerate(glyphs, 1):
            with closing(doc[i]) as page:
                text = page.get_textpage()
                span = text.get_charbox(text.count_chars() - 1)[0] - text.get_charbox(0)[0]
                observed = (span - reference) / repeats
                assert estimate_text_width_pt(ch, face, size) == pytest.approx(observed, abs=1e-4)
                if ch in (" ", "\xa0"):
                    assert text_vertical_extents_pt(ch, face, size) == (0, 0)
                else:
                    _, bottom, _, top = text.get_charbox(1)
                    assert text_vertical_extents_pt(ch, face, size) == pytest.approx(
                        (top - baseline, baseline - bottom), abs=1e-4
                    )
    finally:
        doc.close()


def test_literal_escaping_and_unsupported_glyphs() -> None:
    raw = "Été — “Café” (A\\B)\xa0€"
    assert encode_pdf_winansi_literal(raw) == 'Été - "Café" \\(A\\\\B\\) €'.encode("cp1252")
    for face in get_args(PdfFontFamily):
        with pytest.raises(ValueError, match=r"U\+0130"):
            estimate_text_width_pt("İ", face, 10.0)
    with pytest.raises(ValueError, match=r"U\+0130"):
        encode_pdf_winansi_literal("Été İ")


def test_fit_compression_never_rounds_across_the_wall() -> None:
    # Old Helvetica assigned 0.52 em to 'o' and reported a false natural fit.
    text = "o" * 24
    width = 24 * 5.56 * 0.9359
    fit = fit_text_into_box(
        text, width, 16, font_size_pt=10, min_font_size_pt=10, atomic_tokens=True
    )
    assert fit.fit_ok and fit.lines == (text,)
    assert fit.recommended_tz_pct == 93.5 and fit.used_font_size_pt == 10
    assert fit.widest_line_pt == pytest.approx(24 * 5.56 * 0.935)
    assert fit.widest_line_pt <= width
    too_narrow = fit_text_into_box(
        text, 95, 16, font_size_pt=10, min_font_size_pt=10, atomic_tokens=True
    )
    assert not too_narrow.fit_ok and too_narrow.unbreakable_token_failed
    assert too_narrow.lines == (text,)


def test_center_overflow_uses_same_origin_as_writer() -> None:
    line = VectorTextLine(
        "W" * 20, 0.50, 0.10, 0.55, 0.12, align="center", font_size_pt=10, explicit_tz_pct=100
    )
    x1, _, x2, _ = compute_text_line_ink_box_norm(line, 600, 800)
    assert x1 == 0.5
    assert x2 == pytest.approx(0.5 + 20 * 9.44 / 600)
    rotated = replace(line, rotated_ccw_90=True, y1=0.6, y2=0.65)
    _, y1, _, _ = compute_text_line_ink_box_norm(rotated, 600, 800)
    assert y1 == pytest.approx(0.65 - 20 * 9.44 / 800)


def _dark_pixels(spec: VectorPageSpec, dpi: int) -> np.ndarray:
    doc = pdfium.PdfDocument(render_vector_document_pdf_bytes(VectorDocumentSpec("ink", (spec,))))
    try:
        page = doc[0]
        bitmap = page.render(scale=dpi / 72.0, grayscale=True)
        return np.asarray(bitmap.to_numpy()) < 145
    finally:
        doc.close()


@pytest.mark.parametrize("dpi", [200, 400])
@pytest.mark.parametrize(
    ("text", "font", "size", "height", "clearance"),
    [("Cargo", "Helvetica-Bold", 17.69, 16.20, 1.6), ("PORT, ZZ", "Times-Roman", 10.48, 9.2, 0.73)],
)
def test_descenders_clear_a_fitted_horizontal_rule(
    dpi: int, text: str, font: PdfFontFamily, size: float, height: float, clearance: float
) -> None:
    # Constrained brand and route cells, measured in points.
    spec = VectorPageSpec(aspect_ratio=1.5, page_width_pt=150)
    line = VectorTextLine(
        text,
        0.1,
        0.2,
        0.9,
        0.2 + height / 100,
        font_family=font,
        font_size_pt=size,
        explicit_tz_pct=100,
    )
    y = line.y2 + clearance / 100
    glyphs = _dark_pixels(replace(spec, text_lines=(line,)), dpi)
    strokes = _dark_pixels(replace(spec, rules=(VectorRule(0.05, y, 0.95, y),)), dpi)
    assert glyphs.any() and strokes.any() and not np.any(glyphs & strokes)
    # A true crossing must be detected by the same optical check.
    control = VectorRule(0.05, 0.2 + height / 200, 0.95, 0.2 + height / 200)
    assert np.any(glyphs & _dark_pixels(replace(spec, rules=(control,)), dpi))


@pytest.mark.parametrize("inset", [0.0, 0.02])
@pytest.mark.parametrize("interrupted", [False, True])
def test_cargo_padding_and_divider_clearance(inset: float, interrupted: bool) -> None:
    region = RenderRegionSpec(
        region_id="cargo",
        role="cargo_canvas",
        region_kind="cargo_table",
        box=(0.05, 0.45, 0.95, 0.75),
        borders=(True, True, True, True),
    )
    plan = build_unified_table_column_plan(
        "cargo", 0.05, 0.95, [0.22, 0.34, 0.74, 0.87], first_col_inset_rel=inset
    )
    carrier = carrier_identity_from_r35_scenario(
        {"transport": {"carrierName": "TEST LINE"}}, {}, {}, seed=1
    )
    item = _CargoLineItem(
        kind="container_row",
        col_values={
            "marks_and_container": "ABCD1234567",
            "packages": "100 CTNS",
            "description": "CARGO",
            "gross_weight": "100 KGS",
            "measurement": "25 CBM",
        },
        full_lines=("ABCD1234567 100 CTNS CARGO 100 KGS 25 CBM",),
        fact_paths=(),
    )
    note = _CargoLineItem(
        kind="note_block", col_values={}, full_lines=("FULL WIDTH",), fact_paths=()
    )
    lines, rules, _, remaining = _pack_cargo_items_into_canvas(
        [item, note, item] if interrupted else [item, note],
        region,
        plan,
        carrier,
        595.28,
        841.89,
        0,
        row_gap_pt=1.5,
        border_weight="thin",
        stroke_rgb=(0.18,) * 3,
        entry_rgb=(0.04,) * 3,
    )
    assert not remaining
    left = next(line for line in lines if line.text == "ABCD1234567")
    assert left.x1 == pytest.approx(0.05 + max(2.4 / 595.28, plan.first_col_inset_norm))
    full = next(line for line in lines if line.text == "FULL WIDTH")
    dividers = [r for r in rules if r.x1 == r.x2 and r.y1 < full.y1]
    assert dividers
    assert (full.y1 - max(r.y2 for r in dividers)) * 841.89 == pytest.approx(OPTICAL_CLEARANCE_PT)


def test_inline_principal_uses_emitted_size_and_fitting_scale() -> None:
    # A narrow signature row from the advance audit, using only
    # the 36.444 em measured advance. Rounding both operands up crossed the
    # 255.55 pt reservation even though each individual error was sub-point.
    width = 255.55
    natural = 36.444 * round(7.856411795999595, 2)
    scale = fit_horizontal_scale_tz(width, natural)
    assert natural * scale / 100 <= width < natural * (scale + 0.1) / 100
    assert scale == 89.2
    assert fit_horizontal_scale_tz(88.0, 100.0) == 88.0
    assert fit_horizontal_scale_tz(90.0, 89.0) == 100.0
    assert fit_horizontal_scale_tz(0.0, 89.0) == 0.0
