"""Use synthetic documents only, including the independent physical vacancy pass."""

import json
from copy import deepcopy

import pytest
from test_r38_no_caption import _entry, _fixture
from test_r38_verified_style import _case

from scripts.r38_refine import no_caption, ownership
from scripts.r38_refine import verified_chrome as vc
from scripts.r38_supervision.store import encode, sha


def _mixed(*, separate=True, counter=False):
    row, p, page = _case()
    region = p["regions"][0]
    fields = dict(
        orientation="horizontal",
        region_kind="ref_box",
        semantic_role="page_number" if counter else "bl_number",
    )
    region.update(
        **fields,
        clerk_line_ids=[],
        mixed_line_ids=[0],
        static_chrome_kind="caption_only",
        caption_placement="inline_left",
        box_norm_canonical=[0, 0, 1, 1],
        mixed_line_splits=[
            dict(
                line_id=0,
                static_text="EXAMPLE",
                clerk_text="10,05",
                static_span=[0, 7],
                clerk_span=[8, 13],
            )
        ],
    )
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    for r in (row, row["ink"], row["semantic"]["refs"], row["style"]["refs"]):
        r["proposal_sha256"] = p["proposal_sha256"]
    for r in (row["semantic"]["refs"], row["style"]["refs"]):
        r.update(review_sha256="review", proof_spans=[])
    row.update(allocation=dict(allocation_px={}), targeted=None)
    if not separate:
        row["typography"]["lines"][0]["runs"] = []

    def span(a, b, kind):
        first = dict(start=a, end=b, kind=kind, region_id="R01", mask="proposed")
        second = dict(first, kind="counter" if counter and kind == "entry" else kind)
        return dict(
            native_idx=0, start=a, end=b, first=first, second=second, proof_indices=[], reasons=[]
        )

    row["semantic"].update(
        spans=[span(0, 7, "fixed"), span(8, 13, "entry")],
        regions=[
            dict(
                region_id="R01",
                first=fields,
                second=dict(fields, instance="primary"),
                reasons=["unresolved_canonical_slot"],
            )
        ],
    )
    row["variation"] = dict(flags=[], evidence=[])
    stationery = dict(
        sha256=row["sha256"],
        page_index=row["page_index"],
        caption_cleared=False,
        native_record_sha256=p["native_ref"]["record_sha256"],
        facts=[],
    )
    styles = dict(
        proposal_sha256=p["proposal_sha256"],
        deskew_wh=page["deskew_wh"],
        regions={"R01": dict(orientation="horizontal", line_indices=[0])},
        lines=[
            dict(
                region_id="R01",
                native_idx=0,
                spaces=[7],
                length=13,
                axis_status="pdf_direction" if separate else "polygon_axis_only",
                pdf_direction="horizontal" if separate else None,
                runs=row["typography"]["lines"][0]["runs"],
            )
        ],
    )
    owners = ownership.analyze(row, p, page, stationery, styles)
    return row, p, page, owners, None


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("counter", [True, False])
def test_positive_mixed_placement_does_not_require_height_or_grant_reuse(separate, counter):
    args = _mixed(separate=separate, counter=counter)
    before = deepcopy(args)
    out = vc.analyze(*args)
    assert before == args
    assert json.loads(encode(out)) == out
    assert b"EXAMPLE" not in encode(out) and b"10,05" not in encode(out)
    assert out["training_approved"] is out["reuse_approved"] is False
    r = out["regions"][0]
    assert r["static_chrome_kind"] == "caption_only"
    assert r["caption_placement"] == "inline_left"
    assert all(r["masks"].values())
    assert args[3]["captions"][0]["masks"]["caption_h_norm"] is separate
    assert r["proof"]["placement_basis"] == (
        "separate_pdf_runs" if separate else "mixed_ltr_native_order"
    )


def test_separate_pdf_evidence_overrides_native_order():
    args = _mixed()
    args[0]["typography"]["lines"][0]["runs"][0]["box_px"] = [10, 1, 30, 8]
    r = vc.analyze(*args)["regions"][0]
    assert r["static_chrome_kind"] == "caption_only" and r["caption_placement"] is None
    assert (
        vc._mixed(
            {"text": "REF نسخ"},
            {"runs": []},
            [dict(kind="fixed", start=0, end=3), dict(kind="entry", start=4, end=7)],
        )
        is None
    )


@pytest.mark.parametrize("problem", ["ownership", "role", "incoming", "focus", "absent"])
def test_disagreement_is_masked(problem):
    row, p, page, owners, z = _mixed()
    if problem == "ownership":
        owners["spans"][0]["layout_supported"] = False
    elif problem == "role":
        row["semantic"]["regions"][0]["second"]["semantic_role"] = "document_title"
    elif problem == "incoming":
        owners["captions"][0]["incoming_disputes"] = [1]
    elif problem == "focus":
        row["targeted"] = dict(
            regions=[dict(region_id="R01", semantic_role=dict(status="disputed"))]
        )
    else:
        row["semantic"]["regions"][0]["second"] = None
    r = vc.analyze(row, p, page, owners, z)["regions"][0]
    assert not any(r["masks"].values())
    assert r["static_chrome_kind"] is r["caption_placement"] is None


@pytest.mark.parametrize("blank", [True, False])
def test_zero_requires_independent_white_interior(blank, monkeypatch):
    row, p, page, image, owners = _fixture(blank=blank)
    row["targeted"] = None
    row["typography"]["lines"] = (
        []
        if blank
        else [dict(native_idx=0, id="R01", polygon_box_px=page["ocr_lines"][0]["box_raw"])]
    )
    monkeypatch.setattr(no_caption, "_intervene", lambda *args: [_entry(image)])
    zero = no_caption.analyze(row, p, page, image, owners, originals=object())
    args = (row, p, page, owners)
    assert vc.analyze(*args, None)["regions"][0]["static_chrome_kind"] is None
    r = vc.analyze(*args, zero)["regions"][0]
    assert r["static_chrome_kind"] == r["caption_placement"] == "none"
    zero["regions"][0]["proof"]["residual_nonwhite_pixels"] = 1
    with pytest.raises(ValueError, match="negative"):
        vc.analyze(*args, zero)


def test_stale_measurement_or_input_is_rejected():
    args = _mixed()
    args[2]["ocr_lines"][0]["text"] = "wrong"
    with pytest.raises(ValueError, match="Detached"):
        vc.analyze(*args)
    args = _mixed()
    args[3]["spans"].pop()
    with pytest.raises(ValueError, match="suffix"):
        vc.analyze(*args)
    args = _mixed()
    args[3]["training_approved"] = True
    with pytest.raises(ValueError, match="restricted"):
        vc.analyze(*args)


def test_reader_failure_preserves_unknowns():
    m, p, page, owners, _ = _mixed()
    p.update(regions=None, reader_errors=["invalid"], stage_status="reader_failed")
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    m.update(
        stage_status=p["stage_status"],
        proposal_sha256=p["proposal_sha256"],
        style=None,
        ink=None,
        typography=None,
        semantic=None,
    )
    owners.update(spans=None, captions=None)
    out = vc.analyze(m, p, page, owners, None)
    assert out["regions"] is None and out["counts"] == {"reader_failed": 1}


def test_geometry_does_not_copy_top_left_or_inline_without_evidence():
    def measure(claim, label, entry):
        r = dict(orientation="horizontal", caption_placement=claim, mixed_line_ids=[])
        boxes = {0: label, 1: entry}
        return vc._placement(r, [0, 0, 100, 100], boxes, [0], boxes, None, None, "field_stationery")

    label = [5, 5, 45, 20]
    same = [50, 4, 95, 21]
    below = [5, 22, 82, 37]
    assert measure("top_left", label, below) == "upper_left_footprint"
    assert measure("inline_left", label, same) == "separate_native_lines"
    assert measure("top_left", label, same) is None
    assert measure("inline_left", label, below) is None
    assert measure("top_center", label, below) is None
    assert measure("top_center", [25, 5, 75, 20], below) == "upper_center_quantized"


def test_brand_legal_and_rotated_assignment():
    r = dict(
        region_kind="brand_header",
        semantic_role="brand_logo",
        orientation="horizontal",
        static_chrome_kind="brand_chrome",
        caption_placement="none",
    )
    assert vc._kind(None, None, r, {"issuer"}, {}, [0]) == "issuer_header"
    assert vc._kind(None, None, r, {"entry"}, {}, []) is None
    assert (
        vc._kind(None, None, r | {"static_chrome_kind": "form_code_stamp"}, {"issuer"}, {}, [0])
        is None
    )
    r.update(
        region_kind="legal_clause",
        semantic_role="legal_prose",
        static_chrome_kind="legal_prose",
        caption_placement="full_cell_prose",
    )
    boxes = {0: [10, 5, 80, 40], 1: [10, 55, 80, 90]}
    basis = vc._kind(None, None, r, {"fixed"}, boxes, [0, 1])
    assert basis == "fixed_legal_lines"
    assert (
        vc._placement(r, [0, 0, 100, 100], boxes, [0, 1], None, None, None, basis)
        == "legal_rows_both_halves"
    )
    r.update(orientation="rotated_ccw_90", static_chrome_kind="rotated_legal")
    assert vc._kind(None, None, r, {"fixed"}, boxes, [0, 1]) == "rotated_legal_text"
    r.update(
        region_kind="margin_sidebar",
        semantic_role="margin_sidebar",
        caption_placement="rotated_sidebar",
    )
    assert (
        vc._placement(r, [0, 0, 20, 100], boxes, [0, 1], None, None, None, None)
        == "pdf_sidebar_advance"
    )
    assert vc._kind(None, None, r, {"fixed"}, boxes, [0, 1]) is None


@pytest.mark.parametrize("freight", [True, False])
def test_heading_requires_ordered_groups(freight):
    m = dict(targeted=None)
    p = dict(has_freight_table=freight)
    r = dict(
        id="R01",
        orientation="horizontal",
        table_column_headers=[[0], [1]],
        table_columns_resolved=True,
        region_kind="freight_table" if freight else "cargo_header",
        semantic_role="freight_charges" if freight else "cargo_header",
        static_chrome_kind="freight_col_hdrs" if freight else "cargo_col_hdrs",
    )
    boxes = {0: [10, 5, 40, 20], 1: [55, 5, 80, 20]}
    assert vc._kind(m, p, r, {"fixed"}, boxes, [0, 1]) == "aligned_heading_groups"
    boxes[1][0] = 38
    assert vc._kind(m, p, r, {"fixed"}, boxes, [0, 1]) is None
