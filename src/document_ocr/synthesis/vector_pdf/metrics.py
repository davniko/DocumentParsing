"""Empirically calibrated Standard-14 PDF font metrics, single-padding capacity & atomic wrapping.

Preserves `estimate_cell_capacity` for frozen Flow V7 backward compatibility while adding
Stage-0C calibrated primitives for Flow V8:
- `compute_single_pad_line_capacity`: charges actual first-line glyph height + optical clearance
  once (NEVER double-subtracting padding!), fixing the ~50% real-field rejection bug.
- `fit_text_into_box`: uses actual AFM-shaped `estimate_text_width_pt(...)` word wrapping and
  NEVER silently slices atomic identifiers (returns explicit `CellFitResult` overflow flags!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from document_ocr.synthesis.vector_pdf._font_widths import (
    MAX_FONT_PT,
    MAX_TZ_PCT,
    MIN_FONT_PT,
    MIN_TZ_PCT,
    PPOCR6_HEIGHT_INTERCEPT_PT,
    PPOCR6_HEIGHT_SCALE_BY_FONT,
    calibrate_font_size_pt,
    compute_horizontal_scale_tz,
    estimate_text_width_pt,
)
from document_ocr.synthesis.vector_pdf.schema import PdfFontFamily

FIRST_LINE_GLYPH_RATIO: float = 0.78
OPTICAL_CLEARANCE_PT: float = 1.0
DEFAULT_LINE_PITCH_RATIO: float = 1.24


@dataclass(frozen=True, slots=True)
class CellFitResult:
    """Explicit, zero-silent-truncation text-fit diagnosis for a single form cell."""

    lines: tuple[str, ...]
    fit_ok: bool
    vertical_overflow: bool
    horizontal_overflow: bool
    unbreakable_token_failed: bool
    max_lines: int
    required_lines: int
    widest_line_pt: float
    available_width_pt: float
    used_font_size_pt: float
    recommended_tz_pct: float = 100.0


def estimate_cell_capacity(
    box_width_pt: float,
    box_height_pt: float,
    *,
    font_family: PdfFontFamily = "Helvetica",
    font_size_pt: float = 7.5,
    line_pitch_ratio: float = 1.25,
    pad_x_pt: float = 4.0,
    pad_y_pt: float = 4.0,
) -> tuple[int, int]:
    """Legacy capacity helper preserved strictly for frozen Flow V7 callers."""
    usable_w = max(0.0, box_width_pt - 2.0 * pad_x_pt)
    usable_h = max(0.0, box_height_pt - 2.0 * pad_y_pt)
    avg_char_w = (0.60 if "Courier" in font_family else 0.62) * font_size_pt
    line_pitch = font_size_pt * line_pitch_ratio
    max_chars = math.floor(usable_w / max(avg_char_w, 1.0))
    max_lines = math.floor(usable_h / max(line_pitch, 1.0))
    return max(0, max_lines), max(0, max_chars)


def compute_single_pad_line_capacity(
    usable_w_pt: float,
    usable_h_pt: float,
    *,
    font_family: PdfFontFamily = "Helvetica",
    font_size_pt: float = 7.0,
    line_pitch_ratio: float = DEFAULT_LINE_PITCH_RATIO,
    optical_clearance_pt: float = OPTICAL_CLEARANCE_PT,
) -> int:
    """Compute vertical line capacity on an ALREADY-padded entry box (single-padding law!).

    Line 1 requires only actual cap/glyph height (`0.78 * fs`) plus `optical_clearance_pt`
    (~1.0 pt). Additional lines `2..N` each require full inter-line pitch `line_pitch_ratio * fs`.
    """
    _ = font_family  # Reserved if per-family ascender calibration is ever tuned separately
    if usable_w_pt < font_size_pt * 0.9 or usable_h_pt <= 0.0:
        return 0
    first_line_h = font_size_pt * FIRST_LINE_GLYPH_RATIO + optical_clearance_pt
    if usable_h_pt + 1e-6 < first_line_h:
        return 0
    pitch = max(1.0, font_size_pt * line_pitch_ratio)
    extra = math.floor((usable_h_pt - first_line_h + 1e-6) / pitch)
    return 1 + max(0, extra)


def _wrap_by_shaped_width(
    text: str,
    max_width_pt: float,
    font_family: PdfFontFamily,
    font_size_pt: float,
    *,
    atomic_tokens: bool,
) -> tuple[list[str], bool, bool, float]:
    """Word-wrap `text` using exact AFM width estimates; NEVER silently slices atomic tokens!"""
    if max_width_pt <= 0.5:
        return [], True, True, 0.0

    lines: list[str] = []
    horizontal_overflow = False
    unbreakable_failed = False
    widest = 0.0

    for para in text.splitlines():
        words = para.split()
        if not words:
            continue
        cur = ""
        for word in words:
            candidate = f"{cur} {word}".strip() if cur else word
            cand_w = estimate_text_width_pt(candidate, font_family, font_size_pt)
            if cand_w <= max_width_pt + 1e-6:
                cur = candidate
                widest = max(widest, cand_w)
                continue

            if cur:
                lines.append(cur)
                widest = max(widest, estimate_text_width_pt(cur, font_family, font_size_pt))
                cur = ""

            word_w = estimate_text_width_pt(word, font_family, font_size_pt)
            if word_w <= max_width_pt + 1e-6:
                cur = word
                widest = max(widest, word_w)
                continue

            # Single token wider than `max_width_pt`!
            if atomic_tokens:
                # Never slice atomic IDs (B/L number, container ID, seal, amount)!
                horizontal_overflow = True
                unbreakable_failed = True
                lines.append(word)
                widest = max(widest, word_w)
            else:
                # Try clean split at punctuation boundaries before declaring overflow.
                sub_parts = _split_at_punctuation(word, max_width_pt, font_family, font_size_pt)
                for sp in sub_parts:
                    sp_w = estimate_text_width_pt(sp, font_family, font_size_pt)
                    widest = max(widest, sp_w)
                    if sp_w > max_width_pt + 1e-6:
                        horizontal_overflow = True
                        unbreakable_failed = True
                    lines.append(sp)
        if cur:
            lines.append(cur)
            widest = max(widest, estimate_text_width_pt(cur, font_family, font_size_pt))

    return lines, horizontal_overflow, unbreakable_failed, widest


def _split_at_punctuation(
    token: str,
    max_width_pt: float,
    font_family: PdfFontFamily,
    font_size_pt: float,
) -> list[str]:
    """Split a long non-atomic compound word only at clean delimiters (`/`, `-`, `,`)."""
    delimiters = ("/", "-", ",")
    parts = [token]
    for sep in delimiters:
        next_parts: list[str] = []
        for p in parts:
            if estimate_text_width_pt(p, font_family, font_size_pt) <= max_width_pt + 1e-6:
                next_parts.append(p)
                continue
            if sep in p:
                chunks = p.split(sep)
                for idx, ch in enumerate(chunks):
                    piece = f"{ch}{sep}" if idx < len(chunks) - 1 else ch
                    if piece:
                        next_parts.append(piece)
            else:
                next_parts.append(p)
        parts = next_parts
    return parts


def fit_horizontal_scale_tz(available_width_pt: float, natural_width_pt: float) -> float:
    """Largest non-stretching, fitting PDF Tz at the writer's tenth-percent precision.

    Use the natural advance at the actual two-decimal Tf. A consumer that requires
    a higher legibility floor must reflow or report overflow. One ULP guards a
    mathematically exact tenth against floating-point division rounding it down.
    """
    if natural_width_pt <= available_width_pt:
        return 100.0
    if available_width_pt <= 0.0:
        return 0.0
    units = math.nextafter(1000.0 * available_width_pt / natural_width_pt, math.inf)
    return math.floor(units) / 10.0


def fit_text_into_box(
    text: str,
    usable_w_pt: float,
    usable_h_pt: float,
    *,
    font_family: PdfFontFamily = "Helvetica",
    font_size_pt: float = 7.0,
    min_font_size_pt: float = 5.0,
    line_pitch_ratio: float = DEFAULT_LINE_PITCH_RATIO,
    optical_clearance_pt: float = OPTICAL_CLEARANCE_PT,
    min_tz_pct: float = 78.0,
    atomic_tokens: bool = False,
) -> CellFitResult:
    """Fit `text` cleanly into an already-padded `(usable_w_pt, usable_h_pt)` box.

    Tries `font_size_pt` first, stepping smoothly down to `min_font_size_pt` (0.4 pt increments)
    and bounded horizontal scaling down to `min_tz_pct` ONLY when needed to prevent overflow.
    Never silently truncates or slices atomic tokens — reports exact overflow flags when
    the physical box genuinely cannot accommodate the text legibly.
    """
    cleaned = text.strip()
    if not cleaned:
        return CellFitResult(
            lines=(),
            fit_ok=True,
            vertical_overflow=False,
            horizontal_overflow=False,
            unbreakable_token_failed=False,
            max_lines=compute_single_pad_line_capacity(
                usable_w_pt,
                usable_h_pt,
                font_family=font_family,
                font_size_pt=font_size_pt,
                line_pitch_ratio=line_pitch_ratio,
                optical_clearance_pt=optical_clearance_pt,
            ),
            required_lines=0,
            widest_line_pt=0.0,
            available_width_pt=usable_w_pt,
            used_font_size_pt=font_size_pt,
            recommended_tz_pct=100.0,
        )

    # Candidate font sizes from nominal down to `min_font_size_pt`
    candidate_sizes: list[float] = []
    fs = float(font_size_pt)
    while fs >= min_font_size_pt + 1e-6:
        candidate_sizes.append(round(fs, 2))
        fs -= 0.4
    if not candidate_sizes or abs(candidate_sizes[-1] - min_font_size_pt) > 1e-3:
        candidate_sizes.append(round(min_font_size_pt, 2))

    # Effective horizontal allowance with bounded legibility-safe `Tz` compression
    tz_scale = 100.0 / max(MIN_TZ_PCT, min(100.0, min_tz_pct))
    best_result: CellFitResult | None = None

    for cand_fs in candidate_sizes:
        max_lines = compute_single_pad_line_capacity(
            usable_w_pt,
            usable_h_pt,
            font_family=font_family,
            font_size_pt=cand_fs,
            line_pitch_ratio=line_pitch_ratio,
            optical_clearance_pt=optical_clearance_pt,
        )
        # First try natural 100% Tz width, then bounded compressed width if needed
        for allow_compress in (False, True):
            eff_w = usable_w_pt * (tz_scale if allow_compress else 1.0)
            lines, h_ov, unbrk_fail, widest = _wrap_by_shaped_width(
                cleaned,
                eff_w,
                font_family,
                cand_fs,
                atomic_tokens=atomic_tokens,
            )
            v_ov = max_lines < len(lines) or max_lines < 1
            actual_tz = fit_horizontal_scale_tz(usable_w_pt, widest)
            if actual_tz < 100.0:
                actual_tz = max(math.ceil(10.0 * min_tz_pct) / 10.0, actual_tz)
            rendered_widest = widest * (actual_tz / 100.0)
            h_ov_final = h_ov or (rendered_widest > usable_w_pt + 1e-6)
            fit_ok = (not v_ov) and (not h_ov_final) and (not unbrk_fail) and len(lines) > 0

            res = CellFitResult(
                lines=tuple(lines),
                fit_ok=fit_ok,
                vertical_overflow=v_ov,
                horizontal_overflow=h_ov_final,
                unbreakable_token_failed=unbrk_fail,
                max_lines=max_lines,
                required_lines=len(lines),
                widest_line_pt=rendered_widest,
                available_width_pt=usable_w_pt,
                used_font_size_pt=cand_fs,
                recommended_tz_pct=actual_tz,
            )
            if fit_ok:
                return res
            best_result = res

    assert best_result is not None
    return best_result


__all__ = [
    "DEFAULT_LINE_PITCH_RATIO",
    "FIRST_LINE_GLYPH_RATIO",
    "MAX_FONT_PT",
    "MAX_TZ_PCT",
    "MIN_FONT_PT",
    "MIN_TZ_PCT",
    "OPTICAL_CLEARANCE_PT",
    "PPOCR6_HEIGHT_INTERCEPT_PT",
    "PPOCR6_HEIGHT_SCALE_BY_FONT",
    "CellFitResult",
    "calibrate_font_size_pt",
    "compute_horizontal_scale_tz",
    "compute_single_pad_line_capacity",
    "estimate_cell_capacity",
    "estimate_text_width_pt",
    "fit_horizontal_scale_tz",
    "fit_text_into_box",
]
