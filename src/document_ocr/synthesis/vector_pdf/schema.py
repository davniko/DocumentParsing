"""Typed geometry, styling, and validation contracts for Direct Vector PDF rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from document_ocr.synthesis.vector_pdf._font_widths import (
    calibrate_font_size_pt,
    compute_horizontal_scale_tz,
    estimate_text_width_pt,
    text_vertical_extents_pt,
)

BorderWeight = Literal["none", "hairline", "thin", "medium", "dashed"]
PdfFontFamily = Literal[
    "Helvetica",
    "Helvetica-Bold",
    "Courier",
    "Courier-Bold",
    "Times-Roman",
    "Times-Bold",
]
TextAlign = Literal["left", "center", "right"]
ScanProfileName = Literal["digital", "scan", "photocopy", "noisy_scan_fax"]


class PageGeometryValidationError(ValueError):
    """Raised loudly when a page spec violates physical bounds or non-overlap invariants."""


@dataclass(frozen=True, slots=True)
class RegionBorders:
    """Independent per-side border style unifying ruled, semi-ruled, and borderless forms."""

    top: BorderWeight = "none"
    right: BorderWeight = "none"
    bottom: BorderWeight = "none"
    left: BorderWeight = "none"

    def any_drawn(self) -> bool:
        return any(s != "none" for s in (self.top, self.right, self.bottom, self.left))


@dataclass(frozen=True, slots=True)
class VectorRule:
    """Explicit normalized vector line `(x1, y1) -> (x2, y2)` in top-down `[0, 1]` coords."""

    x1: float
    y1: float
    x2: float
    y2: float
    weight: BorderWeight = "thin"
    color_rgb: tuple[float, float, float] = (0.20, 0.20, 0.20)


@dataclass(frozen=True, slots=True)
class VectorRect:
    """Normalized rectangular form region with optional fill and independent 4-side borders."""

    x1: float
    y1: float
    x2: float
    y2: float
    borders: RegionBorders = field(default_factory=RegionBorders)
    fill_rgb: tuple[float, float, float] | None = None
    stroke_rgb: tuple[float, float, float] = (0.20, 0.20, 0.20)
    region_id: str = ""


@dataclass(frozen=True, slots=True)
class VectorTextLine:
    """Single positioned text line in normalized top-down `[0, 1]` page coordinates.

    When `font_size_pt` is `None`, the renderer derives the exact PDF font size from the box
    dimension using the empirically calibrated Step-2d PP-OCRv6 height law.
    """

    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    font_family: PdfFontFamily = "Helvetica"
    font_size_pt: float | None = None
    align: TextAlign = "left"
    color_rgb: tuple[float, float, float] = (0.05, 0.05, 0.05)
    rotated_ccw_90: bool = False
    match_box_width_tz: bool = True
    explicit_tz_pct: float | None = None
    region_id: str = ""
    allow_overlap: bool = False


@dataclass(frozen=True, slots=True)
class VectorPageSpec:
    """Complete immutable drawing specification for one Bill of Lading page."""

    aspect_ratio: float = 595.28 / 841.89  # A4 portrait width / height
    page_width_pt: float = 595.28
    background_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rects: tuple[VectorRect, ...] = ()
    rules: tuple[VectorRule, ...] = ()
    text_lines: tuple[VectorTextLine, ...] = ()
    watermark_text: str | None = None
    page_role: str = "cover_bl"

    @property
    def page_height_pt(self) -> float:
        if self.aspect_ratio <= 0.1 or self.aspect_ratio > 3.0:
            raise PageGeometryValidationError(f"Invalid page aspect_ratio: {self.aspect_ratio}")
        return self.page_width_pt / self.aspect_ratio


@dataclass(frozen=True, slots=True)
class VectorDocumentSpec:
    """Multi-page Bill of Lading vector document specification."""

    document_id: str
    pages: tuple[VectorPageSpec, ...]

    def __post_init__(self) -> None:
        if not self.pages:
            raise PageGeometryValidationError("VectorDocumentSpec must contain at least one page")


@dataclass(frozen=True, slots=True)
class ScanDegradationSpec:
    """Calibrated capture/scan simulation settings matching real B/L PP-OCRv6 statistics."""

    profile: ScanProfileName = "digital"
    dpi: int = 200
    seed: int = 0


def _position_text_line(
    line: VectorTextLine,
    txt: str,
    page_width_pt: float,
    page_height_pt: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Resolve the writer's font, scale, baseline origin, advance, ascent and descent."""
    bw = max(2.0, (line.x2 - line.x1) * page_width_pt)
    bh = max(2.0, (line.y2 - line.y1) * page_height_pt)
    rotated = line.rotated_ccw_90
    fs = line.font_size_pt
    if fs is None:
        fs = (
            calibrate_font_size_pt(bw, line.font_family, max_pt=14.0)
            if rotated
            else calibrate_font_size_pt(bh, line.font_family)
        )
    # Precision of the Tf, Tz and Tm operands in the PDF content stream.
    fs = round(fs, 2)
    if line.explicit_tz_pct is not None:
        tz = float(line.explicit_tz_pct)
    elif line.match_box_width_tz:
        tz = compute_horizontal_scale_tz(txt, bh if rotated else bw, line.font_family, fs)
    else:
        tz = 100.0
    tz = round(tz, 1)
    advance = estimate_text_width_pt(txt, line.font_family, fs) * (tz / 100.0)
    ascent, descent = text_vertical_extents_pt(txt, line.font_family, fs)
    if rotated:
        px = line.x1 * page_width_pt + bw * 0.78
        py = page_height_pt * (1.0 - line.y2)
    else:
        px = line.x1 * page_width_pt
        if line.align == "right":
            px = line.x2 * page_width_pt - advance
        elif line.align == "center":
            px += max(0.0, (bw - advance) * 0.5)
        # Keep the existing baseline grid when it fits. A descender or accent
        # escaping the line allocation needs the actual ink centered instead.
        offset = 0.34 * fs
        half_height = (line.y2 - line.y1) * page_height_pt * 0.5
        if offset + descent > half_height or ascent - offset > half_height:
            offset = 0.5 * (ascent - descent)
        py = page_height_pt * (1.0 - 0.5 * (line.y1 + line.y2)) - offset
    return fs, tz, round(px, 2), round(py, 2), advance, ascent, descent


def compute_text_line_ink_box_norm(
    line: VectorTextLine,
    page_width_pt: float,
    page_height_pt: float,
) -> tuple[float, float, float, float]:
    """Union of allocated box and transformed advance and vertical ink extents."""
    txt = line.text.strip()
    if not txt:
        return (line.x1, line.y1, line.x2, line.y2)
    _, _, px, py, advance, ascent, descent = _position_text_line(
        line, txt, page_width_pt, page_height_pt
    )
    if line.rotated_ccw_90:
        left, right = px - ascent, px + descent
        bottom, top = py, py + advance
    else:
        left, right = px, px + advance
        bottom, top = py - descent, py + ascent
    return (
        min(line.x1, left / page_width_pt),
        min(line.y1, 1.0 - top / page_height_pt),
        max(line.x2, right / page_width_pt),
        max(line.y2, 1.0 - bottom / page_height_pt),
    )


def validate_page_geometry(
    page: VectorPageSpec,
    *,
    bounds_tol: float = 0.005,
    overlap_tol: float = 0.002,
    check_text_overlaps: bool = True,
    check_horizontal_ink_bounds: bool = False,
) -> None:
    """Fail loudly on invalid coordinates, inverted boxes, or unintended text-line collisions."""
    page_h_pt = page.page_height_pt  # Validates aspect_ratio
    page_w_pt = page.page_width_pt
    if page_w_pt <= 50.0:
        raise PageGeometryValidationError(f"page_width_pt too small: {page_w_pt}")

    for idx, rect in enumerate(page.rects):
        if rect.x2 <= rect.x1 or rect.y2 <= rect.y1:
            raise PageGeometryValidationError(
                f"Invalid rect[{idx}] ({rect.region_id}): non-positive area "
                f"{(rect.x1, rect.y1, rect.x2, rect.y2)}"
            )
        if (
            rect.x1 < -bounds_tol
            or rect.y1 < -bounds_tol
            or rect.x2 > 1.0 + bounds_tol
            or rect.y2 > 1.0 + bounds_tol
        ):
            raise PageGeometryValidationError(
                f"Rect[{idx}] ({rect.region_id}) out of page bounds: "
                f"{(rect.x1, rect.y1, rect.x2, rect.y2)}"
            )

    active_boxes: list[tuple[int, VectorTextLine, tuple[float, float, float, float]]] = []
    for idx, line in enumerate(page.text_lines):
        if not line.text.strip():
            continue
        if line.x2 <= line.x1 or line.y2 <= line.y1:
            raise PageGeometryValidationError(
                f"Invalid text_line[{idx}] {line.text[:30]!r}: non-positive box"
            )
        # Always compute exact ink bounds for rotated 90-deg text; optionally for horizontal too.
        if line.rotated_ccw_90 or check_horizontal_ink_bounds:
            eff_box = compute_text_line_ink_box_norm(line, page_w_pt, page_h_pt)
        else:
            eff_box = (line.x1, line.y1, line.x2, line.y2)

        ex1, ey1, ex2, ey2 = eff_box
        if (
            ex1 < -bounds_tol
            or ey1 < -bounds_tol
            or ex2 > 1.0 + bounds_tol
            or ey2 > 1.0 + bounds_tol
        ):
            raise PageGeometryValidationError(
                f"text_line[{idx}] {line.text[:30]!r} ink box out of page bounds: "
                f"{(round(ex1, 4), round(ey1, 4), round(ex2, 4), round(ey2, 4))}"
            )
        if check_horizontal_ink_bounds and not line.rotated_ccw_90 and not line.allow_overlap:
            box_bleed_tol = 0.008
            if ex2 > line.x2 + box_bleed_tol or ex1 < line.x1 - box_bleed_tol:
                raise PageGeometryValidationError(
                    f"text_line[{idx}] {line.text[:30]!r} ink bleeds outside compartment x-bounds: "
                    f"({round(ex1, 4)}..{round(ex2, 4)}) vs "
                    f"({round(line.x1, 4)}..{round(line.x2, 4)})"
                )
        if check_text_overlaps and not line.allow_overlap:
            active_boxes.append((idx, line, eff_box))

    if check_text_overlaps and len(active_boxes) >= 2:
        # Sort by effective ink y1 for fast sweep-line collision check
        active_boxes.sort(key=lambda item: item[2][1])
        for pos, (i, a, abox) in enumerate(active_boxes):
            ax1, ay1, ax2, ay2 = abox
            for j, b, bbox in active_boxes[pos + 1 :]:
                bx1, by1, bx2, by2 = bbox
                if by1 >= ay2 - overlap_tol:
                    break
                ox = min(ax2, bx2) - max(ax1, bx1)
                oy = min(ay2, by2) - max(ay1, by1)
                if ox > overlap_tol and oy > overlap_tol:
                    min_h = min(ay2 - ay1, by2 - by1)
                    min_w = min(ax2 - ax1, bx2 - bx1)
                    # Any overlap involving a rotated sidebar is checked strictly against ink area.
                    if (
                        a.rotated_ccw_90
                        or b.rotated_ccw_90
                        or (oy > 0.35 * min_h and ox > 0.15 * min_w)
                    ):
                        raise PageGeometryValidationError(
                            f"Overlapping text lines [{i}] {a.text[:28]!r} and [{j}] "
                            f"{b.text[:28]!r}: "
                            f"ink_a={(round(ax1, 4), round(ay1, 4), round(ax2, 4), round(ay2, 4))},"
                            f" ink_b="
                            f"{(round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4))}"
                        )
