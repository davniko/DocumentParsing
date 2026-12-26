"""Exercise the private page projection with actual reader validation and synthetic evidence."""

import json
from copy import deepcopy

import pytest

from scripts.r38_supervision import projection, reader


def _region(i, role, box, fixed):
    return dict(
        id=f"R{i:02d}",
        region_kind=role,
        semantic_role=role,
        box_1000=box,
        orientation="horizontal",
        borders=dict.fromkeys(("left", "right", "top", "bottom"), True),
        static_chrome_kind="cargo_col_hdrs" if fixed else "none",
        caption_placement="top_left" if fixed else "none",
        static_line_ids=fixed,
        clerk_line_ids=[],
        mixed_line_ids=[],
        mixed_line_splits=[],
        unresolved_line_ids=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )


def _example(*, conflicts=False, mixed=True):
    items = [
        ("  ", [1, 1, 3, 5]),
        ("Heading", [20, 20, 60, 30]),
        ("Units", [100, 20, 140, 50]),
        ("Ref: Δ", [10, 100, 70, 120]),
    ]
    shared = dict(
        height_raw=200,
        width_raw=160,
        role="F",
        use="bill",
        split="train",
        raster_only=False,
        clockwise_degrees=90,
        training_approved=False,
        page_sha256="hash",
        raster_sha256="raster",
    )
    page = dict(
        **shared,
        source_sha256="source",
        source_page_index=3,
        page_index=0,
        raster_pdf_rotation=270,
        deskew_wh=[200, 250],
        review_reasons=[],
        ocr_lines=[
            dict(native_idx=i, text=t, conf=0.9, box_raw=b, box_deskewed=b)
            for i, (t, b) in enumerate(items)
        ],
    )
    summary = dict(
        **shared,
        sha256="source",
        page_index=3,
        review_reasons=[],
        limitations=[],
        pdf_rotate_meta=270,
        primitive_sha256="primitive",
    )
    obj = dict(
        kind="text",
        active=True,
        clipped=False,
        render_mode=0,
        font_index=0,
        text="Heading",
        fill_rgba=[10, 10, 10, 255],
        quad_raster=[[10, 10], [50, 20]],
    )
    data = dict(**summary, fonts=[{"base": "ABCDEF+Helvetica-Bold"}], objects=[obj])
    controls = dict(
        doc_type="SWB",
        carrier_tier="large_carrier",
        capture_profile="digital",
        form_style="full_ruled",
        has_freight_table=False,
        transport="ocean",
        page_role="cover_bl",
        base_font_family="Helvetica",
        negotiability="non_negotiable",
    )
    body = _region(1, "cargo_canvas", [50, 300, 950, 900], [])
    if mixed:
        body.update(
            mixed_line_ids=[3],
            mixed_line_splits=[dict(line_id=3, static_text="Ref:", clerk_text="Δ")],
        )
    else:
        body.update(clerk_line_ids=[3])
    header = _region(2, "cargo_header", [50, 100, 950, 300], [1, 2])
    header["table_column_headers"] = [[1], [2]]
    obs = dict(
        **controls,
        regions=[body, header],
        visual_defects=[],
        evidence={k: dict(observation="Illustrative", line_ids=[1]) for k in controls},
        cargo_logical_records=[dict(record_type="goods_item", line_ids=[3], continuation="none")],
        unresolved_record_line_ids=[],
    )
    proof = [dict(native_idx=1, start=0, end=7, text="Heading")] if conflicts else []
    checked = reader.validate_response(page, obs, reasoning_tokens=10, verified_spans=proof)
    assert not checked["errors"]
    regions = deepcopy(checked["parsed"]["regions"])
    for r in regions:
        r["box_norm_raw_vlm"] = [x / 1000 for x in r["box_1000"]]
        r["box_norm_canonical"] = r["box_norm_raw_vlm"].copy()
        r["fill_style"] = "none"
        r["vlm_borders"] = r["borders"]
        r["borders"] = dict.fromkeys(r["vlm_borders"], "none")
        r["edge_details"] = {k: dict(weight=v) for k, v in r["borders"].items()}
    measured = dict(
        regions=regions,
        review_reasons=[],
        outer_margins_norm=[0.05, 0.1, 0.05, 0.1],
        default_border_weight="none",
        pixel_audit=dict(post_snap_full_in_pct=100, nonblank_lines=3),
        freight_columns=[],
        container_columns=[],
        cargo_columns=[
            dict(k=0, x_start=0.1, hdr_left_divider="none", body_left_divider="none"),
            dict(k=1, x_start=0.4, hdr_left_divider="thin", body_left_divider="none"),
        ],
    )
    return page, checked, measured, summary, data


def test_reorder_masks_private_spans_and_controls():
    args = _example()
    before = deepcopy(args)
    result = projection.build_proposal(*args)
    assert args == before
    assert "ocr_lines" not in result and "Heading" not in json.dumps(result, allow_nan=False)
    assert result["training_approved"] is False
    assert result["page_index"] == 0 and result["source_page_index"] == 3
    assert result["pdf_rotate_meta"] == 270 and result["clockwise_degrees"] == 90
    assert result["reader_to_canonical"] == {"R01": "R02", "R02": "R01"}
    header, cargo = result["regions"]
    assert header["reader_id"] == "R02" and header["id"] == "R01"
    assert header["borders"]["left"] == "none" and header["vlm_borders"]["left"] is True
    assert header["caption_h_norm"] == 20 / 250 and header["n_static_lines_bucket"] == "2"
    assert header["sanitized_static_texts"] is None
    assert result["masks"]["sanitized_static_texts"].startswith("withheld")
    assert result["masks"]["regions"] == ["proposed", "unresolved"] + ["unused"] * 50
    assert result["masks"]["cargo_columns"] == ["proposed"] * 2 + ["unused"] * 5
    assert result["masks"]["freight_columns"] == ["unused"] * 7
    assert result["cargo_columns"][1]["body_left_divider"] == "none"
    assert result["base_font_family"] == "Helvetica"
    assert result["outer_margins_norm"] == args[2]["outer_margins_norm"]
    assert result["diagnostics"]["exact_mixed_split_count"] == 1
    assert cargo["mixed_line_splits"][0]["clerk_span"] == [5, 6]
    assert cargo["caption_h_norm"] is None
    assert "R02:caption_h_norm:unknown" in result["review_reasons"]
    assert result["cargo_logical_records"][0]["line_ids"] == [3]
    assert result["masks"]["cargo_logical_records"] == ["proposed"]


def test_uncaptioned_and_remapped_conflicting_ownership():
    args = _example(mixed=False, conflicts=True)
    result = projection.build_proposal(*args)
    header, cargo = result["regions"]
    assert cargo["caption_h_norm"] == 0.0 and cargo["n_static_lines_bucket"] == "0"
    assert header["caption_h_norm"] is None and header["n_static_lines_bucket"] is None
    assert header["ownership_confidence_mask"] == {"1": "unresolved", "2": "proposed"}
    assert result["masks"]["cargo_columns"][:2] == ["unresolved", "unresolved"]
    assert "R01:entered_span_conflict=1" in result["review_reasons"]
    assert "R02:entered_span_conflict=1" in result["reader_review_reasons"]


def test_failed_reader_preserves_failed_state():
    page, _, measured, summary, data = _example()
    failed = reader.validate_response(page, None, reasoning_tokens=0)
    result = projection.build_proposal(page, failed, None, summary, data)
    assert {"reader_failed", "missing_reasoning", "missing_content"} <= set(
        result["review_reasons"]
    )
    assert result["regions"] is result["freight_columns"] is result["cargo_logical_records"] is None
    assert result["masks"]["regions"] == ["unresolved"] * 52
    assert result["masks"]["cargo_columns"] == ["unresolved"] * 7
    with pytest.raises(ValueError, match="Reader outcome"):
        projection.build_proposal(page, failed, measured, summary, data)


def test_independent_gates_and_per_slot_review():
    args = _example(mixed=False)
    page, _, measured, _, _ = args
    page["review_reasons"] = ["bow_curvature"]
    measured["pixel_audit"]["post_snap_full_in_pct"] = 91.9
    measured["regions"][0]["box_norm_canonical"][1] = 0.2
    measured["regions"][0]["fill_style"] = None
    measured["cargo_columns"][1]["body_left_divider"] = None
    measured["review_reasons"] = ["pixel_divider_unresolved"]
    out = projection.build_proposal(*args)
    assert {
        "post_snap_containment_below_92pct",
        "post_snap_overlap:R01:R02",
        "R02:fill_style:unknown",
        "bow_curvature",
        "pixel_divider_unresolved",
        "cargo_columns[1].body_left_divider:unknown",
    } <= set(out["review_reasons"])
    assert out["masks"]["cargo_columns"][1] == "unresolved"
    measured["cargo_columns"] = None
    assert projection.build_proposal(*args)["masks"]["cargo_columns"] == ["unresolved"] * 7


def test_missing_table_evidence_differs_from_absence_and_single_column():
    args = _example()
    _, checked, measured, _, _ = args
    for r in (checked["parsed"]["regions"][1], measured["regions"][1]):
        r["table_column_headers"] = []
    measured["cargo_columns"] = []
    result = projection.build_proposal(*args)
    assert result["cargo_columns"] is None
    assert result["container_columns"] == []
    assert result["masks"]["cargo_columns"] == ["unresolved"] * 7
    for r in (checked["parsed"]["regions"][1], measured["regions"][1]):
        r["table_column_headers"] = [[1, 2]]
    measured["cargo_columns"] = [
        dict(k=0, x_start=0.1, hdr_left_divider="none", body_left_divider="none")
    ]
    assert projection.build_proposal(*args)["masks"]["cargo_columns"] == (
        ["proposed"] + ["unused"] * 6
    )


def test_conditioning_conflict_and_unresolved_record():
    args = _example()
    args[1]["parsed"]["form_style"] = "borderless_overlay"
    args[1]["parsed"]["cargo_logical_records"][0]["continuation"] = None
    result = projection.build_proposal(*args)
    assert result["masks"]["controls"]["form_style"] == "unresolved"
    assert result["masks"]["cargo_logical_records"] == ["unresolved"]
    assert "form_style:borderless_with_measured_rules" in result["review_reasons"]
    assert "cargo_logical_records[0]:unknown" in result["review_reasons"]


def test_excess_regions_never_truncated_or_packable():
    args = _example()
    _, checked, measured, _, _ = args
    for i in range(3, 54):
        raw = _region(i, "margin_sidebar", [0, 0, 10, 10], [])
        raw["ownership_confidence_mask"] = {}
        checked["parsed"]["regions"].append(raw)
        measured["regions"].append(
            {
                **measured["regions"][0],
                **raw,
                "vlm_borders": raw["borders"],
                "borders": dict.fromkeys(raw["borders"], "none"),
                "box_norm_raw_vlm": [0, 0, 0.01, 0.01],
                "box_norm_canonical": [0, 0, 0.01, 0.01],
            }
        )
    result = projection.build_proposal(*args)
    assert "region_slots_exceeded" in result["review_reasons"]
    assert len(result["regions"]) == 53
    assert result["masks"]["regions"] == ["unresolved"] * 52


@pytest.mark.parametrize(
    "override",
    [
        dict(active=False),
        dict(clipped=True),
        dict(render_mode=3),
        dict(render_mode=7),
        dict(fill_rgba=[0, 0, 0, 0]),
        dict(quad_raster=[[-20, 0], [-10, 1]]),
        dict(text={"utf16le_hex": "00"}),
    ],
)
def test_font_does_not_inherit_reader_prediction(override):
    args = _example()
    args[-1]["objects"][0].update(override)
    out = projection.build_proposal(*args)
    assert out["reader_font_family"] == "Helvetica"
    assert out["base_font_family"] is None
    assert out["masks"]["controls"]["base_font_family"] == "unresolved"


def test_no_font_mapping_by_analogy_or_tie():
    args = _example()
    data = args[-1]
    data["fonts"].append(dict(base="Arial"))
    data["objects"].append({**data["objects"][0], "font_index": 1})
    assert projection.build_proposal(*args)["base_font_family"] is None
    data["fonts"][0]["base"] = "Times-Italic"
    data["objects"][1]["text"] = "A"
    result = projection.build_proposal(*args)
    assert result["font_audit"]["declared_family"] == "Times-Roman"
    assert result["base_font_family"] is None
    assert "base_font_family:reader_vector_conflict" in result["review_reasons"]


def test_bindings_and_measured_schema():
    for i, field, value in (
        (0, "source_page_index", 0),
        (0, "training_approved", True),
        (3, "raster_sha256", "other"),
        (4, "pdf_rotate_meta", 90),
        (2, "default_border_weight", "dashed"),
    ):
        args = _example()
        args[i][field] = value
        with pytest.raises(ValueError):
            projection.build_proposal(*args)
    args = _example()
    args[2]["regions"][0]["static_line_ids"] = [1]
    with pytest.raises(ValueError, match="Detached reader"):
        projection.build_proposal(*args)
    args = _example()
    args[2]["cargo_columns"][0]["hdr_left_divider"] = "thin"
    with pytest.raises(ValueError, match="Invalid column"):
        projection.build_proposal(*args)


def test_all_bucket_boundaries():
    assert [projection._bucket(n) for n in (0, 1, 2, 3, 5, 6, 15, 16)] == [
        "0",
        "1",
        "2",
        "3_5",
        "3_5",
        "6_15",
        "6_15",
        "16_plus",
    ]
