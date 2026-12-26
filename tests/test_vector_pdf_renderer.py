"""Unit tests for the canonical Direct Vector PDF Renderer and Calibrated Scan Pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from document_ocr.synthesis.vector_pdf import (
    PageGeometryValidationError,
    RegionBorders,
    ScanDegradationSpec,
    VectorDocumentSpec,
    VectorPageSpec,
    VectorRect,
    VectorRule,
    VectorTextLine,
    apply_calibrated_scan_profile,
    calibrate_font_size_pt,
    compute_horizontal_scale_tz,
    estimate_cell_capacity,
    render_vector_document_pdf,
    render_vector_document_pdf_bytes,
    validate_page_geometry,
)


def _sample_cover_page() -> VectorPageSpec:
    return VectorPageSpec(
        aspect_ratio=595.28 / 841.89,
        rects=(
            VectorRect(
                x1=0.04,
                y1=0.05,
                x2=0.50,
                y2=0.18,
                borders=RegionBorders(top="thin", right="thin", bottom="thin", left="thin"),
                region_id="R01_shipper",
            ),
            VectorRect(
                x1=0.50,
                y1=0.05,
                x2=0.96,
                y2=0.18,
                borders=RegionBorders(top="thin", right="none", bottom="dashed", left="none"),
                fill_rgb=(0.97, 0.98, 0.99),
                region_id="R02_bl_open",
            ),
        ),
        rules=(VectorRule(x1=0.04, y1=0.35, x2=0.96, y2=0.35, weight="medium"),),
        text_lines=(
            VectorTextLine(
                text="Shipper / Exporter",
                x1=0.05,
                y1=0.055,
                x2=0.22,
                y2=0.064,
                font_family="Helvetica-Bold",
                region_id="R01_shipper",
            ),
            VectorTextLine(
                text="AL NOOR TRADING LLC",
                x1=0.05,
                y1=0.072,
                x2=0.32,
                y2=0.084,
                font_family="Courier",
                region_id="R01_shipper",
            ),
            VectorTextLine(
                text="B/L No. MAEU99812345",
                x1=0.52,
                y1=0.070,
                x2=0.80,
                y2=0.084,
                font_family="Helvetica-Bold",
                align="right",
                region_id="R02_bl_open",
            ),
            VectorTextLine(
                text="SIDEBAR REG NO 12345",
                x1=0.012,
                y1=0.20,
                x2=0.024,
                y2=0.45,
                font_family="Helvetica",
                rotated_ccw_90=True,
                region_id="R00_sidebar",
            ),
        ),
        watermark_text="COPY",
        page_role="cover_bl",
    )


def test_multipage_vector_pdf_valid_and_extractable(tmp_path: Path) -> None:
    rider_page = VectorPageSpec(
        aspect_ratio=0.7727,  # US Letter aspect ratio
        text_lines=(
            VectorTextLine(
                text="CONTINUED ON PAGE 2 — MSCU1234567 / SL99182",
                x1=0.05,
                y1=0.08,
                x2=0.72,
                y2=0.095,
                font_family="Courier-Bold",
            ),
        ),
        page_role="continuation_rider",
    )
    doc = VectorDocumentSpec(document_id="TEST_VEC_001", pages=(_sample_cover_page(), rider_page))
    out_pdf = render_vector_document_pdf(doc, tmp_path / "out.pdf")
    raw = out_pdf.read_bytes()
    assert raw.startswith(b"%PDF-1.4\n")
    assert b"/Count 2 >>" in raw
    assert b"(AL NOOR TRADING LLC) Tj" in raw
    assert b"(B/L No. MAEU99812345) Tj" in raw
    assert b"(CONTINUED ON PAGE 2 - MSCU1234567 / SL99182) Tj" in raw
    assert b"/MediaBox [0 0 595.28 841.89]" in raw
    assert b"/MediaBox [0 0 595.28 770.39]" in raw
    assert raw.endswith(b"%%EOF\n")


def test_geometry_validator_catches_overlapping_text_loudly() -> None:
    bad_page = VectorPageSpec(
        text_lines=(
            VectorTextLine(text="STATIC BRAND HEADER", x1=0.05, y1=0.10, x2=0.40, y2=0.12),
            VectorTextLine(text="SHIPPER LINE ONE", x1=0.06, y1=0.104, x2=0.38, y2=0.122),
        )
    )
    with pytest.raises(PageGeometryValidationError, match="Overlapping text lines"):
        validate_page_geometry(bad_page)

    # Explicit dot-matrix overprint opt-in is allowed when declared intentionally
    ok_overprint = VectorPageSpec(
        text_lines=(
            VectorTextLine(text="For delivery apply to", x1=0.50, y1=0.25, x2=0.70, y2=0.262),
            VectorTextLine(
                text="UNIFREIGHT GLOBAL",
                x1=0.51,
                y1=0.252,
                x2=0.80,
                y2=0.266,
                allow_overlap=True,
            ),
        )
    )
    pdf_bytes = render_vector_document_pdf_bytes(
        VectorDocumentSpec("OVERPRINT_OK", pages=(ok_overprint,))
    )
    assert pdf_bytes.startswith(b"%PDF-1.4")


def test_geometry_validator_catches_out_of_bounds_rect() -> None:
    oob_page = VectorPageSpec(
        rects=(VectorRect(x1=0.04, y1=0.04, x2=1.08, y2=0.20, region_id="R_BAD"),),
    )
    with pytest.raises(PageGeometryValidationError, match="out of page bounds"):
        validate_page_geometry(oob_page)


def test_per_font_ppocr6_height_calibration_and_capacity() -> None:
    # Step-2d empirical law: Courier & Times require larger pt size than Helvetica
    # for identical PP-OCRv6 box_h.
    h_helv = calibrate_font_size_pt(10.0, "Helvetica")
    h_times = calibrate_font_size_pt(10.0, "Times-Roman")
    h_cour = calibrate_font_size_pt(10.0, "Courier")
    assert h_helv < h_times < h_cour
    assert 65.0 <= compute_horizontal_scale_tz("MAERSK LINE", 80.0, "Helvetica", 8.0) <= 140.0

    max_lines, max_chars = estimate_cell_capacity(
        240.0, 90.0, font_family="Helvetica", font_size_pt=8.0
    )
    assert max_lines >= 8
    assert max_chars >= 40


def test_calibrated_scan_profiles_deterministic_and_bounded() -> None:
    base = Image.new("RGB", (400, 560), color=(255, 255, 255))

    dig_img, dig_rcpt = apply_calibrated_scan_profile(
        base, ScanDegradationSpec(profile="digital", dpi=200, seed=7)
    )
    assert dig_rcpt.rotation_ccw_degrees == 0.0
    assert dig_rcpt.jpeg_quality is None
    assert np.array_equal(np.asarray(base), np.asarray(dig_img))

    s1, r1 = apply_calibrated_scan_profile(
        base, ScanDegradationSpec(profile="scan", dpi=200, seed=42)
    )
    s2, r2 = apply_calibrated_scan_profile(
        base, ScanDegradationSpec(profile="scan", dpi=200, seed=42)
    )
    assert r1 == r2
    assert abs(r1.rotation_ccw_degrees) <= 0.38
    assert np.array_equal(np.asarray(s1), np.asarray(s2))

    _, r_fax = apply_calibrated_scan_profile(
        base, ScanDegradationSpec(profile="noisy_scan_fax", dpi=180, seed=99)
    )
    assert abs(r_fax.rotation_ccw_degrees) <= 0.45
    assert r_fax.jpeg_quality is not None and 68 <= r_fax.jpeg_quality <= 78
