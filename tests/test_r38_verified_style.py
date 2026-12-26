"""Registered OCR and PDF fragment evidence, conditional A3 caption projection."""

import json
from copy import deepcopy

import pytest

from scripts.r38_refine import style
from scripts.r38_refine import verified_style as verified
from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import encode, sha


def _case():
    text = "EXAMPLE 10,05"
    page = dict(
        pdf_id="sample",
        page_index=0,
        n_pages=1,
        source_sha256="a" * 64,
        source_page_index=3,
        raster_sha256="b" * 64,
        page_sha256="c" * 64,
        ocr_pipeline="d" * 64,
        clockwise_degrees=0,
        raster_only=False,
        width_raw=100,
        height_raw=200,
        effective_dpi=120,
        raster_renderer="test",
        raster_pdf_rotation=0,
        role="F",
        use="bill",
        split="train",
        training_approved=False,
        deskew_wh=[100, 200],
        deskew_M_fwd=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        deskew_M_inv=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    line = dict(
        native_idx=0,
        text=text,
        detection_index=0,
        conf=1.0,
        box_raw=[10, 20, 90, 35],
        polygon_raw=[[10, 20], [90, 20], [90, 35], [10, 35]],
    )
    page["inverse_error_px"], corners, boxes = frames.projection(page, [line])
    box = boxes[0].tolist()
    line.update(box_deskewed=box, raw_box_corners_deskewed=corners[0].tolist())
    region = dict(
        id="R01",
        orientation="horizontal",
        ownership_confidence_mask={"0": "proposed"},
        static_line_ids=[],
        clerk_line_ids=[0],
        mixed_line_ids=[],
        mixed_line_splits=[],
        unresolved_line_ids=[],
    )
    addr = dict(sha256=page["source_sha256"], page_index=3)
    common = dict(split="train", split_group_id="s", isolation_group_id="i")
    group = dict(
        **addr,
        **common,
        disposition="development",
        role="F",
        use="bill",
        development_eligible=True,
        training_approved=False,
    )
    obs = dict(page, ocr_lines=[line])
    ref = dict(
        **addr,
        logical_index=0,
        pdf_id="sample",
        raster_sha256=page["raster_sha256"],
        record_sha256=controls._raw_hash(obs),
    )
    p = dict(
        page,
        split_binding=group,
        native_ref=ref,
        primitive_sha256="e" * 64,
        regions=[region],
        reader_errors=[],
        control_line_ids=[0],
        control_spans=1,
        stage_status="needs_review",
    )
    p["proposal_sha256"] = sha(encode(p))
    proof = [dict(native_idx=0, start=8, end=13)]
    refs = dict(
        **addr,
        **common,
        logical_index=0,
        native_record_sha256=ref["record_sha256"],
        proposal_sha256=p["proposal_sha256"],
        arm="development",
        proof_spans=proof,
    )
    runs = [
        dict(object_index=3, span=[0, 7], box_px=[12, 21, 45, 33]),
        dict(object_index=7, span=[8, 13], box_px=[48, 22, 89, 32]),
    ]
    part = dict(
        kind="entered",
        span=[0, 13],
        nonspace_chars=12,
        font_chars={"0": 12},
        pdf_box_status="observed",
        pdf_box_px=[12, 21, 89, 33],
    )
    typed = dict(
        native_idx=0,
        id="R01",
        orientation="horizontal",
        axis_status="pdf_direction",
        polygon_box_px=box,
        pdf_status="exact_sequence",
        pdf_direction="horizontal",
        pieces=[part],
        runs=runs,
    )
    placement = dict(homogeneous_basis=True, em_basis_px=[10.0, 0.0, 4.0, 11.0])
    piece = dict(
        native_idx=0,
        region_id="R01",
        kind="entered",
        span=[0, 13],
        format=style._format(text),
        placement=placement,
        text_relation="whitespace_differs",
    )
    frame = dict(deskewed_bgr_sha256="f" * 64, training_approved=False)
    row = dict(
        **addr,
        pdf_id="sample",
        logical_index=0,
        proposal_sha256=p["proposal_sha256"],
        stage_status="needs_review",
        annotation_lane="development",
        training_approved=False,
        semantic=dict(training_approved=False, reuse_approved=False, refs=refs),
        typography=dict(training_approved=False, lines=[typed], fonts=[{}]),
        ink=dict(**frame, proposal_sha256=p["proposal_sha256"]),
        style=dict(
            **frame,
            refs=deepcopy(refs),
            deskew_wh=page["deskew_wh"],
            primitive_sha256=p["primitive_sha256"],
            pieces=[piece],
            reuse_approved=False,
        ),
    )
    return row, p, obs


def test_precise_entry_evidence_and_no_literal_reuse():
    args = _case()
    prior = deepcopy(args)
    out = verified.analyze(*args)
    assert args == prior
    assert json.loads(encode(out)) == out
    assert b"EXAMPLE" not in encode(out) and b"10,05" not in encode(out)
    assert not out["training_approved"] and not out["reuse_approved"]
    assert out["lines"][0]["pieces"][0]["em_normal_px"] == 11
    entry = out["entries"][0]
    assert not entry["exact_piece"] and entry["font_index"] == 0
    assert entry["format"]["numeric_shapes"] == [dict(offset=0, shape=[2, ",", 2])]
    assert entry["pdf"] == dict(object_indices=[7], status="observed", box_px=[48, 22, 89, 32])
    assert out["counts"]["entry_subpiece_formats"] == 1


def test_stale_frame_format_spans_and_object_links_rejected():
    row, p, page = _case()
    page["ocr_lines"][0]["text"] = "wrong"
    with pytest.raises(ValueError, match="Detached or restricted"):
        verified.analyze(row, p, page)
    row, p, page = _case()
    row["style"]["pieces"][0]["format"] = {}
    with pytest.raises(ValueError, match="Changed OCR style"):
        verified.analyze(row, p, page)
    row, p, page = _case()
    row["typography"]["lines"][0]["runs"][0]["object_index"] = 7
    with pytest.raises(ValueError, match="repeated PDF"):
        verified.analyze(row, p, page)
    row, p, page = _case()
    row["semantic"]["refs"]["proof_spans"][0]["start"] = 2
    with pytest.raises(ValueError, match="Detached style"):
        verified.analyze(row, p, page)


def test_scoped_failure_does_not_invent_negatives():
    row, p, page = _case()
    p.update(regions=None, reader_errors=["invalid"], stage_status="reader_failed")
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    row.update(
        stage_status=p["stage_status"],
        proposal_sha256=p["proposal_sha256"],
        style=None,
        ink=None,
        typography=None,
        semantic=None,
    )
    out = verified.analyze(row, p, page)
    assert out["status"] == "reader_failed" and not out["entries"] and not out["regions"]


@pytest.mark.parametrize("kind", ["fixed", "issuer"])
def test_mixed_uncrossed_pdf_caption_counts_once(kind):
    report = verified.analyze(*_case())
    result = verified.caption(report, "R01", {0: [(0, 7, kind), (8, 13, "entry")]})
    assert result["n_static_lines_bucket"] == "1"
    assert result["source"] == "pdf_run_fragment" and result["caption_h_norm"] == 12 / 200
    assert result["fragments"][0]["object_indices"] == [3]
    assert all(result["masks"].values())
    crossed = verified.caption(report, "R01", {0: [(0, 4, kind), (4, 13, "notice")]})
    assert crossed["fragments"][0]["status"] == "cross_boundary_run"
    assert crossed["caption_h_norm"] is None and crossed["source"] is None
    assert crossed["masks"]["n_static_lines_bucket"]


def test_whole_precedes_mixed_and_unresolved_masks_both_scalars():
    report = verified.analyze(*_case())
    first = report["lines"][0]
    report["lines"].append(dict(first, native_idx=3))
    report["regions"]["R01"]["line_indices"].append(1)
    kinds = {0: [(0, 7, "fixed"), (8, 13, "counter")], 3: [(0, 13, "issuer")]}
    result = verified.caption(report, "R01", kinds)
    assert result["height_line_ids"] == [3] and result["stationery_line_ids"] == [0, 3]
    assert result["n_static_lines_bucket"] == "2" and result["caption_h_norm"] == 15 / 200
    assert result["source"] == "ocr_whole_line"
    for extra in ([(0, 13, "unresolved")], [(0, 4, "fixed")], []):
        kinds[3] = extra
        result = verified.caption(report, "R01", kinds)
        assert result["caption_h_norm"] is result["n_static_lines_bucket"] is None
        assert result["masks"]["orientation"]


@pytest.mark.parametrize("kind", ["entry", "counter", "status", "notice", "unresolved"])
def test_no_negative_claim_for_dynamic_chrome_or_empty_regions(kind):
    report = verified.analyze(*_case())
    result = verified.caption(report, "R01", {0: [(0, 13, kind)]})
    assert result["caption_h_norm"] is result["n_static_lines_bucket"] is None
    report["regions"]["R01"]["line_indices"] = []
    empty = verified.caption(report, "R01", {})
    assert not any(empty["masks"].values())


def test_scanned_mixed_only_masks_height_and_preserves_count():
    report = verified.analyze(*_case())
    report["lines"][0].update(
        runs=[], pdf_status="no_candidates", axis_status="polygon_axis_only", pdf_direction=None
    )
    out = verified.caption(report, "R01", {0: [(0, 7, "fixed"), (8, 13, "counter")]})
    assert out["caption_h_norm"] is None and out["n_static_lines_bucket"] == "1"
    assert out["fragments"][0]["status"] == "unmatched"


@pytest.mark.parametrize("advance", ["rotated_ccw_90", "rotated_cw_90", "rotated_180", None])
def test_direction_perpendicular_thickness_or_explicit_abstention(advance):
    report = verified.analyze(*_case())
    report["regions"]["R01"]["orientation"] = "rotated_ccw_90"
    report["lines"][0].update(
        pdf_direction=advance,
        polygon_box_px=[10, 20, 19, 180],
        axis_status="pdf_direction" if advance else "polygon_axis_only",
    )
    result = verified.caption(report, "R01", {0: [(0, 13, "fixed")]})
    if advance == "rotated_ccw_90":
        assert result["caption_h_norm"] == 9 / 200
    else:
        assert result["orientation"] is result["caption_h_norm"] is None
    assert result["n_static_lines_bucket"] == "1"


def test_invalid_ownership_does_not_certify_another_line():
    report = verified.analyze(*_case())
    for bad in (
        {2: [(0, 13, "fixed")]},
        {0: [(0, 8, "fixed"), (7, 13, "counter")]},
        {0: [(0, 14, "fixed")]},
        {False: [(0, 13, "fixed")]},
    ):
        with pytest.raises(ValueError):
            verified.caption(report, "R01", bad)
