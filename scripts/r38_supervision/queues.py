"""Lossless review routing. Category membership is never an approval or a loss mask."""

from __future__ import annotations

from collections import defaultdict

from .store import address, check


def topic(reason):
    # The first token identifies a page control or a region. The next
    # identifies that region's field. Keep the original issue with every item.
    fields = reason.split(":")
    field = fields[0]
    if field.startswith("R") and field[1:].isdigit() and len(fields) > 1:
        field = fields[1]
    if field.startswith(
        ("control_", "ownership", "unresolved_ownership", "entered_span", "entered_text", "mixed_")
    ):
        return "ownership"
    if field.startswith(("cargo_logical_records", "unresolved_record", "unresolved_cargo")):
        return "cargo_records"
    if (
        field.startswith(("table_", "pixel_table", "pixel_divider", "pixel_header"))
        or "column" in field
    ):
        return "columns"
    if field.startswith(("skew_", "rotation_", "curvature_", "bow_")):
        return "image_frame"
    if field.startswith(("font_", "base_font", "caption_", "n_static_lines", "static_chrome")):
        return "typography_and_print"
    if field.startswith(
        (
            "borders",
            "unknown_border",
            "pixel_border",
            "pixel_default",
            "pixel_fill",
            "fill_",
            "default_border",
            "pixel_vector",
        )
    ):
        return "ruling_and_fill"
    if field.startswith(
        (
            "post_snap",
            "strict_",
            "native_box",
            "polygon_",
            "invalid_canonical",
            "pixel_shared",
            "unresolved_shared",
            "outer_margins",
            "wired_",
        )
    ):
        return "geometry"
    if field.startswith(
        ("duplicate_singleton", "region_kind", "semantic_role", "orientation", "region_slots")
    ):
        return "region_semantics"
    if field.startswith(("selected_role", "first_page", "non_ocean", "pair_", "page_role")):
        return "document_sequence"
    if field in {
        "has_freight_table",
        "capture_profile",
        "carrier_tier",
        "transport",
        "negotiability",
        "doc_type",
        "form_style",
        "visual",
        "visual_defects",
    }:
        return "page_controls"
    # Preserve new codes as named queues instead of ignoring them.
    return "review_" + field


def route(pages, proposals):
    for p in pages:
        key = address(p)
        queues = defaultdict(set)
        if p["stage_status"] == "unrequested":
            queues["scope"].add(p["use"] + ":" + p["disposition"])
        else:
            row = proposals[key]
            check(row["proposal_sha256"] == p["proposal_sha256"], "Detached queue")
            if row["reader_errors"]:
                queues["reader_rejected"].update(row["reader_errors"])
            else:
                queues["independent_audit"].add("proposal_only")
        for reason in p["review_reasons"]:
            if key in proposals and (
                reason == "reader_failed" or reason in proposals[key]["reader_errors"]
            ):
                continue
            queues[topic(reason)].add(reason)
        check(queues, "Unaccounted page")
        for queue, reasons in sorted(queues.items()):
            yield dict(
                sha256=key[0],
                page_index=key[1],
                pdf_id=p["native_ref"]["pdf_id"],
                logical_index=p["native_ref"]["logical_index"],
                split=p["split"],
                use=p["use"],
                queue=queue,
                reasons=sorted(reasons),
                training_approved=False,
            )
