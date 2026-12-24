"""Bind per-page print constraints to a raw attempt and its selection decision."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any, TypeGuard

from document_ocr.synthesis.direct_layout.continuation_bounds import (
    BOTTOM_CLEARANCE,
    SIDE_AND_TOP_CLEARANCE,
)
from document_ocr.synthesis.direct_layout.engine_names import STRUCTURAL_ENGINE_NAMES

_REUSED = "no physical fit observation on reused PNG"
_JINJA_FLAGS = {
    "clipped_x": "clipped_x",
    "clipped_y": "clipped_y",
    "hidden_nodes": "hidden_text",
    "outside_page": "outside_page",
}
_REASONS = {
    "boxed_fit": {"empty_boxed_cover", "clipped_text", "hidden_text"},
    "jinja_fit": {
        *_JINJA_FLAGS.values(),
        "empty_jinja_sheet",
        "stamp_no_space",
        "stamp_overlaps_text",
    },
    "continuation_fit": {
        "empty_continuation",
        "text_outside_printable_sheet_or_hidden",
        "frame_outside_printable_sheet",
        "body_outside_frame",
        "footer_outside_frame",
        "body_footer_overlap",
    },
}
_FIT_KINDS = frozenset(_REASONS)
_BOXED_COUNTS = {"text_rects", "clipped", "hidden_nodes"}


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_fit_requirements(meta: dict[str, Any]) -> None:
    """Production manifests must opt into measurement before OCR or reuse."""
    if (
        type(meta.get("fit_protocol")) is not int
        or meta["fit_protocol"] != 1
        or (
            "boxed_fit_protocol" in meta
            and (
                type(meta["boxed_fit_protocol"]) is not int
                or meta["boxed_fit_protocol"] != 1
                or meta.get("structural_engine") != "flow_boxed_liner"
            )
        )
        or type(meta.get("total_pages")) is not int
        or meta["total_pages"] < 1
        or meta.get("structural_engine") not in STRUCTURAL_ENGINE_NAMES
        or any(not _number(meta.get(k)) or meta[k] <= 0 for k in ("page_w_mm", "page_h_mm"))
    ):
        raise ValueError("Invalid physical fit requirements")


def _checks(meta: dict[str, Any], count: int) -> Iterator[tuple[int, str]]:
    validate_fit_requirements(meta)
    if type(count) is not int or meta["total_pages"] != count:
        raise ValueError("Invalid physical fit page count")
    if meta["structural_engine"] == "jinja_pool":
        yield 0, "jinja_fit"
    elif "boxed_fit_protocol" in meta:
        yield 0, "boxed_fit"
    for index in range(1, count):
        yield index, "continuation_fit"


def _violations(receipt: dict[str, Any], index: int, kind: str) -> list[str]:
    reasons = receipt.get("violations")
    if (
        type(receipt.get("index")) is not int
        or receipt["index"] != index
        or not isinstance(reasons, list)
        or any(not isinstance(v, str) for v in reasons)
        or len(set(reasons)) != len(reasons)
        or (reasons != [_REUSED] and not set(reasons) <= _REASONS[kind])
    ):
        raise ValueError(f"Invalid fit disposition for page {index}")
    return reasons


def _box(value: Any, *, normalized: bool = False, empty: bool = False) -> TypeGuard[list[float]]:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(map(_number, value))
        and value[0] <= value[2]
        and value[1] <= value[3]
        and (empty or (value[0] < value[2] and value[1] < value[3]))
        and (not normalized or (min(value) >= 0 and max(value) <= 1))
    )


def _counts(obj: dict[str, Any], *names: str) -> bool:
    return all(type(obj.get(k)) is int and obj[k] >= 0 for k in names)


def _check_boxed(report: dict[str, Any], reasons: list[str]) -> None:
    for key in ("requested", "realized"):
        stage = report.get(key)
        if (
            not isinstance(stage, dict)
            or stage.keys() != _BOXED_COUNTS
            or not _counts(stage, *_BOXED_COUNTS)
            or stage["clipped"] > stage["text_rects"]
        ):
            raise ValueError(f"Invalid {key} boxed measurement")
    # A difficult draw can be repaired. Reject only what remains in the print.
    after = report["realized"]
    if (
        (after["text_rects"] == 0) != ("empty_boxed_cover" in reasons)
        or bool(after["clipped"]) != ("clipped_text" in reasons)
        or bool(after["hidden_nodes"]) != ("hidden_text" in reasons)
    ):
        raise ValueError("Inconsistent boxed disposition")


def _check_jinja(report: dict[str, Any], reasons: list[str]) -> None:
    before, limits, after = (report.get(k) for k in ("requested", "constrained", "realized"))
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError("Missing Jinja measurements")
    for stage in (before, after):
        if (
            not _box(stage.get("root_px"))
            or not _counts(
                stage,
                "text_rects",
                "hidden_nodes",
                "clipped_x",
                "clipped_y",
                "clipped_clauses",
                "clipped_stamp",
            )
            or max(stage["clipped_x"], stage["clipped_y"]) > stage["text_rects"]
            or max(stage["clipped_clauses"], stage["clipped_stamp"])
            > stage["clipped_x"] + stage["clipped_y"]
        ):
            raise ValueError("Invalid Jinja measurement")
    if (
        not isinstance(limits, dict)
        or not _box(limits.get("writable_px"))
        or not _counts(limits, "reflowed_flex_items", "wrapped_table_cells")
        or any(not isinstance(obj.get("row_gap"), str) for obj in (before, limits))
        or not _number(limits.get("zoom"))
        or limits["zoom"] <= 0
        or not _number(before.get("base_pt"))
        or before["base_pt"] <= 0
        or not _counts(after, "outside_page", "decorative_bleed")
        or not _box(after.get("tilted_sheet_px"))
        or not isinstance(after.get("sections"), list)
        or "stamp" not in limits
    ):
        raise ValueError("Missing or invalid Jinja layout")
    for i, section in enumerate(after["sections"]):
        if (
            not isinstance(section, dict)
            or type(section.get("index")) is not int
            or section["index"] != i
            or not isinstance(section.get("class_name"), str)
            or not _box(section.get("requested_px"), empty=True)
            or not _box(section.get("realized_px"), empty=True)
        ):
            raise ValueError("Invalid Jinja section")
    stamp = limits["stamp"]
    if stamp is not None and (
        not isinstance(stamp, dict)
        or not _box(stamp.get("requested_px"), empty=True)
        or not _box(stamp.get("realized_px"), empty=True)
        or not _counts(stamp, "reserved_padding_px")
    ):
        raise ValueError("Invalid Jinja stamp")
    if (
        any(bool(after[field]) != (code in reasons) for field, code in _JINJA_FLAGS.items())
        or (after["text_rects"] == 0) != ("empty_jinja_sheet" in reasons)
        or (limits["stamp"] is None and any(r.startswith("stamp_") for r in reasons))
    ):
        raise ValueError("Inconsistent Jinja disposition")


def _check_continuation(report: dict[str, Any], reasons: list[str]) -> None:
    proposed, preferred, actual = (report.get(k) for k in ("requested", "constrained", "realized"))
    body, footer, shift = (report.get(k) for k in ("body", "footer", "displacement"))
    if (
        not _box(proposed, normalized=True)
        or not _box(preferred, normalized=True)
        or not _box(actual)
        or not _box(body)
        or "footer" not in report
        or (footer is not None and not _box(footer))
        or type(report.get("signature")) is not bool
        or (report["signature"] and footer is None)
        or not isinstance(shift, list)
        or not all(map(_number, shift))
        or shift != [a - p for a, p in zip(actual, proposed, strict=True)]
        or not _counts(report, "text_nodes", "outside_nodes", "frame_overhang_nodes")
        or max(report["outside_nodes"], report["frame_overhang_nodes"]) > report["text_nodes"]
    ):
        raise ValueError("Invalid continuation measurement")
    # Mirror the frame's half-CSS-pixel tolerance, converting the normalized
    # dimensions on each axis separately. Preferred overhang alone is allowed.
    dx, dy = 0.5 / float(report["width_px"]), 0.5 / float(report["height_px"])

    def outside(inner: list[float], outer: list[float]) -> bool:
        return (
            inner[0] < outer[0] - dx
            or inner[2] > outer[2] + dx
            or inner[1] < outer[1] - dy
            or inner[3] > outer[3] + dy
        )

    bounds = [preferred[0], SIDE_AND_TOP_CLEARANCE, preferred[2], 1 - BOTTOM_CLEARANCE]
    flags = {
        "empty_continuation": report["text_nodes"] == 0,
        "text_outside_printable_sheet_or_hidden": report["outside_nodes"] > 0,
        "frame_outside_printable_sheet": outside(actual, bounds),
        "body_outside_frame": outside(body, actual),
        "footer_outside_frame": footer is not None and outside(footer, actual),
        "body_footer_overlap": footer is not None and body[3] > footer[1] + dy,
    }
    if {k for k, v in flags.items() if v} != set(reasons):
        raise ValueError("Inconsistent continuation disposition")


def fit_summary(meta: dict[str, Any], transforms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every requested check needs an indexed receipt. Preserve failed draws for audit."""
    requested = dict(_checks(meta, len(transforms)))
    # html_realizer emits widths and heights in millimeters to one decimal.
    # Blink can round either edge by one layout unit (1/64 CSS pixel).
    paper = tuple(float(f"{meta[k]:.1f}") * 96 / 25.4 for k in ("page_w_mm", "page_h_mm"))
    results = []
    for index, frame in enumerate(transforms):
        kind = requested.get(index)
        found = _FIT_KINDS.intersection(frame)
        if frame.get("source") not in ("reused_png", "chromium_pdf"):
            raise ValueError(f"Unknown fit source on page {index}")
        if frame["source"] == "reused_png" and kind and not found:
            reasons = [_REUSED]
        else:
            if found != ({kind} if kind else set()):
                raise ValueError(f"Fit receipt membership mismatch on page {index}")
            if not kind:
                continue
            receipt = frame[kind]
            if (
                not isinstance(receipt, dict)
                or type(receipt.get("schema_version")) is not int
                or receipt["schema_version"] != 1
                or frame["source"] != "chromium_pdf"
                or any(
                    not _number(receipt.get(k)) or receipt[k] <= 0 or abs(receipt[k] - px) > 2 / 64
                    for k, px in zip(("width_px", "height_px"), paper, strict=True)
                )
            ):
                raise ValueError(f"Invalid fit receipt on page {index}")
            reasons = _violations(receipt, index, kind).copy()
            if reasons == [_REUSED]:
                raise ValueError("Rendered PDF has a reused PNG disposition")
            if kind == "jinja_fit":
                _check_jinja(receipt, reasons)
            elif kind == "boxed_fit":
                _check_boxed(receipt, reasons)
            else:
                _check_continuation(receipt, reasons)
        results.append({"index": index, "kind": kind, "violations": reasons})
    return results


def fit_rejection(meta: dict[str, Any], count: int) -> str | None:
    """Return a rejection on measured infeasibility. Missing measurements are errors."""
    if "fit_protocol" not in meta and "boxed_fit_protocol" not in meta and "layout_fit" not in meta:
        return None
    results = meta.get("layout_fit")
    if not isinstance(results, list):
        raise ValueError("Missing physical fit summary")
    failure = None
    for (index, kind), row in zip(_checks(meta, count), results, strict=True):
        if not isinstance(row, dict) or row.get("kind") != kind:
            raise ValueError(f"Unexpected fit summary on page {index}")
        if _violations(row, index, kind) and failure is None:
            failure = f"physical_fit:{kind}:page:{index}"
    return failure
