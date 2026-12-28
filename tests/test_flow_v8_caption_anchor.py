"""The horizontal target and the pre-existing V2 placement target are independent."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from document_ocr.synthesis.flow_v8 import caption_anchor as anchor
from document_ocr.synthesis.flow_v8.compiler import _merge_region_evidence
from document_ocr.synthesis.flow_v8.schema import RegionEvidence


def example(*, placement=None, proposal="top_center", x=75):
    base = {"source_sha256": "synthetic", "source_page_index": 4}
    payload = dict(
        base,
        ocr_lines=[
            {
                "native_idx": 0,
                "box_raw": [x, 2, x + 50, 12],
                "polygon_raw": [[x, 2], [x + 50, 2], [x + 50, 12], [x, 12]],
            }
        ],
    )
    r = dict(
        id="R01",
        semantic_role="port_loading",
        region_kind="route_box",
        orientation="horizontal",
        box_norm_canonical=[0, 0, 1, 1],
        static_line_ids=[0],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        caption_placement=proposal,
    )
    prop = dict(
        base,
        proposal_sha256="p",
        regions=[r],
        deskew_wh=[200, 100],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
    )
    binding = dict(sha256="synthetic", page_index=4, proposal_sha256="p")
    cell = dict(
        binding=binding,
        decisions={
            "ownership": [{"native_idx": 0, "spans": [{"kind": "fixed", "region_id": "R01"}]}]
        },
    )
    vals = dict(
        semantic_role=r["semantic_role"],
        region_kind=r["region_kind"],
        orientation="horizontal",
        static_chrome_kind="caption_only",
        n_static_lines_bucket="1",
        print_present=True,
        x1=0,
        y1=0,
        x2=1,
        y2=1,
        caption_placement=placement,
    )
    region = _merge_region_evidence(
        r,
        dict(values=vals, mask={k: v is not None for k, v in vals.items()}),
        "conditional",
        r,
        None,
    )
    return region, payload, prop, cell


def applied(case, *, prior=None, review=None):
    original, payload, prop, cell = case
    witness = anchor.compute_caption_anchors(
        payload, prop, cell, review, {"R01": prior} if prior else {}
    )
    r = anchor.apply_caption_anchor(original, witness)
    assert replace(r, caption_anchor=None, caption_anchor_source="unobserved") == original
    assert RegionEvidence.from_dict(r.to_dict()) == r
    return r


@pytest.mark.parametrize(
    ("prior", "x", "placement", "expected"),
    [
        ("top_center", 75, "above", "center"),
        ("top_left", 4, "above", "left"),
        ("inline_left", 4, "beside", "left"),
    ],
)
def test_restore_named_parent_grant_even_without_complete_region(prior, x, placement, expected):
    case = example(placement=placement, x=x, proposal=prior)
    reg = replace(case[0], v2_box_mask=(False, True, True, True))
    result = applied((reg, *case[1:]), prior=prior)
    assert result.caption_anchor == expected
    assert result.caption_anchor_source == f"v1_{prior}"


def test_horizontal_does_not_impute_vertical_and_no_vote_does_not_impute_left():
    r = applied(example(proposal=None))
    assert r.caption_anchor == "center" and r.caption_anchor_source == "paired_geometry"
    assert r.caption_placement is None and not r.v2_placement_granted
    region, payload, prop, _ = example(placement="above")
    no_read = anchor.compute_caption_anchors(payload, prop, None, None, None)
    assert anchor.apply_caption_anchor(region, no_read).caption_anchor is None
    assert anchor.apply_caption_anchor(region, None) == region


def test_mixed_inline_keeps_order_only_and_cannot_be_measured_as_static():
    case = example(placement="beside", proposal="inline_left")
    case[2]["regions"][0].update(static_line_ids=[], mixed_line_ids=[0])
    assert applied(case).caption_anchor is None
    r = applied(case, prior="inline_left")
    assert (r.caption_anchor, r.caption_anchor_source) == ("left", "v1_inline_left_mixed")


@pytest.mark.parametrize(
    "reason", ["unresolved", "different_owner", "entry_span", "multiple", "missing"]
)
def test_inference_requires_unmixed_ownership(reason):
    case = example()
    prop = case[2]["regions"][0]
    segments = case[3]["decisions"]["ownership"][0]["spans"]
    if reason == "unresolved":
        prop.update(unresolved_line_ids=[1])
    elif reason == "different_owner":
        segments[0].update(region_id="R02")
    elif reason == "entry_span":
        segments.append({"kind": "entry", "region_id": "R01"})
    elif reason == "multiple":
        prop.update(static_line_ids=[0, 1])
    else:
        segments.clear()
    assert applied(case).caption_anchor is None


@pytest.mark.parametrize(
    "changes",
    [
        {"reader_adverse_instance": True},
        {"attr_adverse_basis": True},
        {"reader_explicit_kind_conflict": True},
        {"reader_explicit_role_conflict": True},
        {"reader_pair_role_agreed": False},
        {"reader_pair_kind_agreed": False},
        {"orientation": "rotated_ccw_90"},
        {"static_chrome_kind": "brand_chrome"},
        {"print_present": False},
        {"region_kind": "cargo_header"},
        {"n_static_lines_bucket": "2"},
        {"v2_box_mask": (False, True, True, True)},
        {"box": (0, 0, 0.9, 1)},
    ],
)
def test_conflicts_and_incomplete_measurement_cannot_create_anchor(changes):
    original, *rest = example()
    assert applied((replace(original, **changes), *rest)).caption_anchor is None


def test_two_geometry_views_and_certified_frames_must_agree():
    case = example(x=5)
    case[1]["ocr_lines"][0]["box_raw"] = [5, 2, 190, 12]
    assert applied(case).caption_anchor is None
    region, *rest = example()
    allocated = replace(
        region, v2_box_mask=(False, True, False, True), v2_allocated_mask=(True, False, True, False)
    )
    assert applied((allocated, *rest)).caption_anchor == "center"


def test_center_with_offset_and_deskewed_shift():
    case = example(x=65)
    case[2]["deskew_M_fwd"][0][2] = 10
    assert applied(case).caption_anchor == "center"
    for rect in ((5, 2, 195, 12), (31, 2, 81, 12), (0, -1, 50, 12), (140, 2, 190, 12)):
        assert anchor._axis((0, 0, 200, 100), rect) is None


def test_disagreement_with_a_proposal_is_separate_from_a_second_read():
    case = example(proposal="top_left")
    r = applied(case)
    assert (r.caption_anchor, r.caption_anchor_source) == ("center", "paired_geometry_dissent")
    review = dict(
        binding=case[3]["binding"],
        decisions={
            "regions": [
                dict(
                    id="R01",
                    caption_placement="top_left",
                    basis="mixed",
                    static_chrome_kind="caption_only",
                )
            ]
        },
    )
    assert applied(case, review=review).caption_anchor is None
    assert applied(example(proposal="full_cell_prose")).caption_anchor is None
    opposed = applied(example(proposal="top_left", placement="above"), prior="top_left")
    assert (opposed.caption_anchor, opposed.caption_anchor_source) == (None, "conflict_measured")
    conflict = applied(example(placement="beside"), prior="top_center")
    assert conflict.caption_anchor is None and conflict.caption_placement == "beside"


def test_brand_category_dispute_preserves_independent_placement_but_dynamic_read_does_not():
    initial, *rest = example(placement="above")
    case = replace(initial, static_chrome_kind=None, v2_chrome_granted=False), *rest
    vote = dict(
        id="R01", caption_placement="top_center", basis="mixed", static_chrome_kind="brand_chrome"
    )
    review = dict(binding=case[3]["binding"], decisions={"regions": [vote]})
    assert applied(case, review=review, prior="top_center").caption_anchor == "center"
    vote["basis"] = "dynamic"
    assert applied(case, review=review, prior="top_center").caption_anchor is None


@pytest.mark.parametrize("issue", ["detached", "read", "index", "ownership", "frame", "region"])
def test_source_corruption_stops_compilation(issue):
    case = example()
    if issue == "detached":
        case[1]["source_page_index"] = 0
    elif issue == "read":
        case[3]["binding"]["proposal_sha256"] = "wrong"
    elif issue == "index":
        case[1]["ocr_lines"][0]["native_idx"] = 1
    elif issue == "ownership":
        case[3]["decisions"]["ownership"] *= 2
    elif issue == "frame":
        case[2]["deskew_wh"] = [0, 100]
    else:
        case[2]["regions"] *= 2
    with pytest.raises(ValueError):
        applied(case)


def test_pinned_grant_source_rejects_mutation_and_unnamed_slots(tmp_path, monkeypatch):
    folder = tmp_path / "ml-release-12823"
    (folder / "fields").mkdir(parents=True)
    file = folder / "fields" / "0000.jsonl"
    row = dict(
        sha256="synthetic",
        page_index=5,
        annotation_lane="development",
        split="train",
        proposal_sha256="p",
        isolation_group_id="a",
        split_group_id="b",
    )
    field = dict(mask={"caption_placement": True}, values={"caption_placement": "top_center"})
    pad = dict(mask={"caption_placement": False}, values={"caption_placement": None})

    def freeze():
        data = dict(
            row,
            field_supervision_approved=True,
            targets=dict(region_order=["r"], regions=[field, pad]),
        )
        file.write_text(json.dumps(data) + "\n")
        receipt = folder / "summary.json"
        receipt.write_text(
            json.dumps(
                {"files": {"fields/0000.jsonl": hashlib.sha256(file.read_bytes()).hexdigest()}}
            )
        )
        monkeypatch.setattr(
            anchor, "V1_ANCHOR_SHA256", hashlib.sha256(receipt.read_bytes()).hexdigest()
        )

    freeze()
    extraction = tmp_path / "extraction-12823"
    assert anchor.load_caption_anchors(extraction, [row]) == {("synthetic", 5): {"r": "top_center"}}
    assert anchor.load_caption_anchors(extraction, [dict(row, page_index=6)]) == {}
    with pytest.raises(ValueError, match="Unbound"):
        anchor.load_caption_anchors(extraction, [dict(row, split_group_id="other")])
    file.write_text("")
    with pytest.raises(ValueError, match="shard"):
        anchor.load_caption_anchors(extraction, [row])
    pad["mask"]["caption_placement"] = True
    freeze()
    with pytest.raises(ValueError, match="padding"):
        anchor.load_caption_anchors(extraction, [row])
    (folder / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="release"):
        anchor.load_caption_anchors(extraction, [row])
