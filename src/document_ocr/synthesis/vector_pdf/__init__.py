"""Direct Vector PDF rendering and calibrated scan simulation for Bill of Lading synthesis."""

from document_ocr.synthesis.vector_pdf.metrics import (
    PPOCR6_HEIGHT_INTERCEPT_PT,
    PPOCR6_HEIGHT_SCALE_BY_FONT,
    calibrate_font_size_pt,
    compute_horizontal_scale_tz,
    estimate_cell_capacity,
    estimate_text_width_pt,
)
from document_ocr.synthesis.vector_pdf.renderer import (
    build_vector_page_stream,
    encode_pdf_winansi_literal,
    is_winansi_encodable,
    normalize_target_winansi,
    normalize_winansi_text,
    render_vector_document_pdf,
    render_vector_document_pdf_bytes,
)
from document_ocr.synthesis.vector_pdf.scan_profiles import (
    ScanDegradationReceipt,
    apply_calibrated_scan_profile,
)
from document_ocr.synthesis.vector_pdf.schema import (
    BorderWeight,
    PageGeometryValidationError,
    PdfFontFamily,
    RegionBorders,
    ScanDegradationSpec,
    ScanProfileName,
    TextAlign,
    VectorDocumentSpec,
    VectorPageSpec,
    VectorRect,
    VectorRule,
    VectorTextLine,
    validate_page_geometry,
)

__all__ = [
    "PPOCR6_HEIGHT_INTERCEPT_PT",
    "PPOCR6_HEIGHT_SCALE_BY_FONT",
    "BorderWeight",
    "PageGeometryValidationError",
    "PdfFontFamily",
    "RegionBorders",
    "ScanDegradationReceipt",
    "ScanDegradationSpec",
    "ScanProfileName",
    "TextAlign",
    "VectorDocumentSpec",
    "VectorPageSpec",
    "VectorRect",
    "VectorRule",
    "VectorTextLine",
    "apply_calibrated_scan_profile",
    "build_vector_page_stream",
    "calibrate_font_size_pt",
    "compute_horizontal_scale_tz",
    "encode_pdf_winansi_literal",
    "estimate_cell_capacity",
    "estimate_text_width_pt",
    "is_winansi_encodable",
    "normalize_target_winansi",
    "normalize_winansi_text",
    "render_vector_document_pdf",
    "render_vector_document_pdf_bytes",
    "validate_page_geometry",
]
