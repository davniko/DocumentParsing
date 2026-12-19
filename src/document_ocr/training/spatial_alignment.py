"""Exact character-to-BPE-token 2D spatial geometry alignment for native Paddle pages.

Pure Python (zero torch dependency) so both HuggingFace training tokenization and
live vLLM T5Gemma2 inference call the exact same alignment function bit-for-bit.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from document_ocr.spatial_inputs.paddle import PaddlePage, serialize, validate
from document_ocr.spatial_inputs.page_budget import clip_paddle_pages_to_token_budget
from document_ocr.training.spatial_config import SpatialEmbeddingConfig

SPATIAL_FEATURE_NAMES: tuple[str, ...] = (
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "w",
    "h",
    "log_w",
    "log_h",
    "dx1_prev",
    "dy1_prev",
    "dh_prev",
    "same_line_prev",
)
SPATIAL_FEATURE_DIM: int = len(SPATIAL_FEATURE_NAMES)
_ZERO_FEATURES: tuple[float, ...] = (0.0,) * SPATIAL_FEATURE_DIM
_LOG_SIZE_EPS: float = 1e-3
_LOG_SIZE_SCALE: float = abs(math.log(_LOG_SIZE_EPS))


class SpatialTokenRole(IntEnum):
    """Categorical role of every encoder input token."""

    PAD = 0
    SPECIAL = 1
    PAGE_HEADER = 2
    REGION_START = 3
    REGION_MID = 4
    REGION_END = 5
    REGION_SINGLE = 6
    NEWLINE = 7
    PROMPT_OTHER = 8


NUM_SPATIAL_ROLES: int = len(SpatialTokenRole)


@dataclass(frozen=True, slots=True)
class CharSpanGeometry:
    """Character span in raw Paddle text with normalized 2D geometry and local deltas."""

    char_start: int
    char_end: int
    page_id: int  # 1-based clamped page index
    region_index: int  # -1 for non-region spans (page headers, newlines)
    kind: str  # "page_header" | "region" | "newline"
    x1: float
    y1: float
    x2: float
    y2: float
    w: float
    h: float
    dx1_prev: float
    dy1_prev: float
    dh_prev: float
    same_line_prev: float


@dataclass(frozen=True, slots=True)
class AlignedSpatialTokens:
    """Tokenized input plus exact per-token 2D geometry, page indices, and roles."""

    input_ids: list[int]
    attention_mask: list[int]
    spatial_features: list[list[float]]
    spatial_pages: list[int]
    spatial_roles: list[int]
    original_length: int
    truncated: bool
    page_clipped: bool = False


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _clamp_delta(value: float) -> float:
    return -1.0 if value < -1.0 else (1.0 if value > 1.0 else value)


def _norm_log_size(size: float) -> float:
    """Map positive normalized box size in (0, 1] smoothly into [0, 1]."""

    clamped = max(size, _LOG_SIZE_EPS)
    return _clamp01(1.0 + math.log(clamped) / _LOG_SIZE_SCALE)


def build_paddle_character_layout(
    pages: tuple[PaddlePage, ...],
    *,
    max_pages: int | None = 16,
) -> tuple[str, list[CharSpanGeometry]]:
    """Serialize Paddle pages as raw text while recording exact region character spans."""

    validate(pages)
    parts: list[str] = []
    spans: list[CharSpanGeometry] = []
    cursor = 0

    for page_pos, page in enumerate(pages):
        raw_page_id = page.index + 1
        page_id = raw_page_id if max_pages is None else min(raw_page_id, max_pages)
        if page_pos > 0:
            sep = "\n\n"
            parts.append(sep)
            spans.append(
                CharSpanGeometry(
                    char_start=cursor,
                    char_end=cursor + len(sep),
                    page_id=page_id,
                    region_index=-1,
                    kind="newline",
                    x1=0.0,
                    y1=0.0,
                    x2=0.0,
                    y2=0.0,
                    w=0.0,
                    h=0.0,
                    dx1_prev=0.0,
                    dy1_prev=0.0,
                    dh_prev=0.0,
                    same_line_prev=0.0,
                )
            )
            cursor += len(sep)

        header = f"--- PAGE {page.index + 1} ---"
        parts.append(header)
        spans.append(
            CharSpanGeometry(
                char_start=cursor,
                char_end=cursor + len(header),
                page_id=page_id,
                region_index=-1,
                kind="page_header",
                x1=0.0,
                y1=0.0,
                x2=0.0,
                y2=0.0,
                w=0.0,
                h=0.0,
                dx1_prev=0.0,
                dy1_prev=0.0,
                dh_prev=0.0,
                same_line_prev=0.0,
            )
        )
        cursor += len(header)

        # Header newline always follows "--- PAGE k ---" in paddle.serialize_pages.
        parts.append("\n")
        spans.append(
            CharSpanGeometry(
                char_start=cursor,
                char_end=cursor + 1,
                page_id=page_id,
                region_index=-1,
                kind="newline",
                x1=0.0,
                y1=0.0,
                x2=0.0,
                y2=0.0,
                w=0.0,
                h=0.0,
                dx1_prev=0.0,
                dy1_prev=0.0,
                dh_prev=0.0,
                same_line_prev=0.0,
            )
        )
        cursor += 1

        prev_x1: float | None = None
        prev_y1: float | None = None
        prev_y2: float | None = None
        prev_h: float | None = None
        for reg_pos, region in enumerate(page.regions):
            if reg_pos > 0:
                parts.append("\n")
                spans.append(
                    CharSpanGeometry(
                        char_start=cursor,
                        char_end=cursor + 1,
                        page_id=page_id,
                        region_index=-1,
                        kind="newline",
                        x1=0.0,
                        y1=0.0,
                        x2=0.0,
                        y2=0.0,
                        w=0.0,
                        h=0.0,
                        dx1_prev=0.0,
                        dy1_prev=0.0,
                        dh_prev=0.0,
                        same_line_prev=0.0,
                    )
                )
                cursor += 1

            x1 = _clamp01(region.box[0] / page.width)
            y1 = _clamp01(region.box[1] / page.height)
            x2 = _clamp01(region.box[2] / page.width)
            y2 = _clamp01(region.box[3] / page.height)
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)

            if prev_x1 is None or prev_y1 is None or prev_y2 is None or prev_h is None:
                dx1_prev = 0.0
                dy1_prev = 0.0
                dh_prev = 0.0
                same_line_prev = 0.0
            else:
                dx1_prev = _clamp_delta(x1 - prev_x1)
                dy1_prev = _clamp_delta(y1 - prev_y1)
                dh_prev = _clamp_delta((h - prev_h) / max(prev_h, 1e-4))
                # Vertical overlap >= 50% of the shorter box indicates a shared visual line.
                overlap = min(y2, prev_y2) - max(y1, prev_y1)
                shorter_box = min(max(h, 1e-4), max(prev_h, 1e-4))
                same_line_prev = 1.0 if overlap >= 0.5 * shorter_box else 0.0

            prev_x1, prev_y1, prev_y2, prev_h = x1, y1, y2, h
            text = region.text
            parts.append(text)
            if text:
                spans.append(
                    CharSpanGeometry(
                        char_start=cursor,
                        char_end=cursor + len(text),
                        page_id=page_id,
                        region_index=region.index,
                        kind="region",
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        w=w,
                        h=h,
                        dx1_prev=dx1_prev,
                        dy1_prev=dy1_prev,
                        dh_prev=dh_prev,
                        same_line_prev=same_line_prev,
                    )
                )
                cursor += len(text)

    raw_text = "".join(parts)
    expected_raw = serialize(pages, geometry="none")
    if raw_text != expected_raw:
        raise RuntimeError(
            "spatial character layout diverged from paddle.serialize(geometry='none')"
        )
    return raw_text, spans


def _build_region_feature_vector(
    span: CharSpanGeometry,
    *,
    tok_start: int,
    tok_end: int,
    config: SpatialEmbeddingConfig,
) -> list[float]:
    if config.subtoken_x_interpolation and span.char_end > span.char_start:
        span_len = float(span.char_end - span.char_start)
        rel_start = _clamp01((max(tok_start, span.char_start) - span.char_start) / span_len)
        rel_end = _clamp01((min(tok_end, span.char_end) - span.char_start) / span_len)
        if rel_end <= rel_start:
            rel_end = min(1.0, rel_start + 1.0 / span_len)
        x1 = span.x1 + span.w * rel_start
        x2 = span.x1 + span.w * rel_end
    else:
        x1 = span.x1
        x2 = span.x2

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (span.y1 + span.y2)
    log_w = _norm_log_size(span.w) if config.include_log_size else 0.0
    log_h = _norm_log_size(span.h) if config.include_log_size else 0.0
    if config.include_local_deltas:
        deltas = (span.dx1_prev, span.dy1_prev, span.dh_prev, span.same_line_prev)
    else:
        deltas = (0.0, 0.0, 0.0, 0.0)
    return [
        x1,
        span.y1,
        x2,
        span.y2,
        cx,
        cy,
        span.w,
        span.h,
        log_w,
        log_h,
        deltas[0],
        deltas[1],
        deltas[2],
        deltas[3],
    ]


def align_paddle_pages_to_tokens(
    pages: tuple[PaddlePage, ...],
    *,
    tokenizer: Any,
    config: SpatialEmbeddingConfig,
    prompt_prefix: str = "",
    prompt_suffix: str = "",
    add_special_tokens: bool = True,
    max_length: int | None = None,
    truncation: bool = False,
    max_page_tokens: int | None = None,
) -> AlignedSpatialTokens:
    """Tokenize raw Paddle pages and align every BPE token to its exact 2D bbox geometry."""

    page_clipped = False
    if max_page_tokens is not None:
        bounded = clip_paddle_pages_to_token_budget(
            pages,
            tokenizer=tokenizer,
            max_page_tokens=max_page_tokens,
            add_special_tokens=add_special_tokens,
        )
        pages = bounded.pages
        page_clipped = bool(bounded.cuts)

    clamp_pages = None if config.page_encoder_type == "hybrid_continuous" else config.max_pages
    raw_text, raw_spans = build_paddle_character_layout(pages, max_pages=clamp_pages)
    prefix_len = len(prompt_prefix)
    full_text = f"{prompt_prefix}{raw_text}{prompt_suffix}"

    full_encoding = tokenizer(
        full_text,
        add_special_tokens=add_special_tokens,
        padding=False,
        truncation=False,
        return_attention_mask=True,
        return_offsets_mapping=True,
    )
    original_length = len(full_encoding["input_ids"])
    if max_length is not None and original_length > max_length:
        if not truncation:
            raise ValueError(
                "spatial-aligned source length exceeds max_source_length; "
                f"observed={original_length}, configured={max_length}"
            )
        encoding = tokenizer(
            full_text,
            add_special_tokens=add_special_tokens,
            padding=False,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
            return_offsets_mapping=True,
        )
        was_truncated = True
    else:
        encoding = full_encoding
        was_truncated = False

    input_ids: list[int] = list(encoding["input_ids"])
    attention_mask: list[int] = list(encoding["attention_mask"])
    offsets: Sequence[tuple[int, int]] = encoding["offset_mapping"]
    if len(offsets) != len(input_ids):
        raise RuntimeError("fast tokenizer offset_mapping length disagrees with input_ids")

    shifted_starts = [prefix_len + span.char_start for span in raw_spans]
    doc_start = prefix_len
    doc_end = prefix_len + len(raw_text)

    spatial_features: list[list[float]] = []
    spatial_pages: list[int] = []
    spatial_roles: list[int] = []
    region_token_groups: dict[tuple[int, int], list[int]] = {}

    for tok_idx, (c_start, c_end) in enumerate(offsets):
        if c_start == c_end:
            spatial_features.append(list(_ZERO_FEATURES))
            spatial_pages.append(0)
            spatial_roles.append(int(SpatialTokenRole.SPECIAL))
            continue

        if c_end <= doc_start or c_start >= doc_end:
            spatial_features.append(list(_ZERO_FEATURES))
            spatial_pages.append(0)
            spatial_roles.append(int(SpatialTokenRole.PROMPT_OTHER))
            continue

        # Locate the span covering the token's primary document character (skip leading spaces
        # only if a BPE token straddles a newline boundary into the next region).
        probe = max(c_start, doc_start)
        span_idx = bisect.bisect_right(shifted_starts, probe) - 1
        span = raw_spans[max(0, span_idx)]
        abs_end = prefix_len + span.char_end
        # If a token spans across a newline into a region, assign it to the region it enters.
        if span.kind == "newline" and c_end > abs_end and span_idx + 1 < len(raw_spans):
            next_span = raw_spans[span_idx + 1]
            if next_span.kind == "region" and prefix_len + next_span.char_start < c_end:
                span = next_span

        if span.kind == "region":
            rel_start = c_start - prefix_len
            rel_end = c_end - prefix_len
            feats = _build_region_feature_vector(
                span, tok_start=rel_start, tok_end=rel_end, config=config
            )
            spatial_features.append(feats)
            spatial_pages.append(span.page_id)
            spatial_roles.append(int(SpatialTokenRole.REGION_MID))
            region_token_groups.setdefault((span.page_id, span.region_index), []).append(tok_idx)
        elif span.kind == "page_header":
            spatial_features.append(list(_ZERO_FEATURES))
            spatial_pages.append(span.page_id)
            spatial_roles.append(int(SpatialTokenRole.PAGE_HEADER))
        else:
            spatial_features.append(list(_ZERO_FEATURES))
            spatial_pages.append(span.page_id)
            spatial_roles.append(int(SpatialTokenRole.NEWLINE))

    # Refine per-region token boundary roles: SINGLE, START, MID, END.
    for indices in region_token_groups.values():
        if len(indices) == 1:
            spatial_roles[indices[0]] = int(SpatialTokenRole.REGION_SINGLE)
        else:
            spatial_roles[indices[0]] = int(SpatialTokenRole.REGION_START)
            spatial_roles[indices[-1]] = int(SpatialTokenRole.REGION_END)

    return AlignedSpatialTokens(
        input_ids=input_ids,
        attention_mask=attention_mask,
        spatial_features=spatial_features,
        spatial_pages=spatial_pages,
        spatial_roles=spatial_roles,
        original_length=original_length,
        truncated=was_truncated,
        page_clipped=page_clipped,
    )


def prompt_document_affixes(
    *,
    rendered_template: str,
    placeholder: str,
) -> tuple[str, str]:
    """Split a rendered prompt template cleanly into (prefix, suffix) around {{document_text}}."""

    occurrences = rendered_template.count(placeholder)
    if occurrences != 1:
        raise ValueError(
            f"spatial alignment requires exactly one placeholder {placeholder!r}, "
            f"found {occurrences}"
        )
    prefix, suffix = rendered_template.split(placeholder, 1)
    return prefix, suffix


def validate_aligned_spatial_tokens(aligned: AlignedSpatialTokens) -> None:
    """Fail-closed invariant check on aligned spatial token arrays."""

    length = len(aligned.input_ids)
    if (
        len(aligned.attention_mask) != length
        or len(aligned.spatial_features) != length
        or len(aligned.spatial_pages) != length
        or len(aligned.spatial_roles) != length
    ):
        raise ValueError("aligned spatial token arrays have mismatched lengths")
    for idx, feat in enumerate(aligned.spatial_features):
        if len(feat) != SPATIAL_FEATURE_DIM:
            raise ValueError(
                f"spatial feature vector at token {idx} has dim {len(feat)}, "
                f"expected {SPATIAL_FEATURE_DIM}"
            )
        if not all(math.isfinite(val) for val in feat):
            raise ValueError(f"non-finite spatial feature at token {idx}")


def aligned_to_feature_dict(aligned: AlignedSpatialTokens) -> Mapping[str, Any]:
    """Convert AlignedSpatialTokens to the exact HF Dataset row schema."""

    return {
        "input_ids": aligned.input_ids,
        "attention_mask": aligned.attention_mask,
        "spatial_features": aligned.spatial_features,
        "spatial_pages": aligned.spatial_pages,
        "spatial_roles": aligned.spatial_roles,
    }
