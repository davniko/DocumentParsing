"""Pure sidecar controls with exact sample cells and synthetic ink."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.r38_refine import geometry, geometry_checks, ink
from scripts.r38_supervision import extents, frames
from scripts.r38_supervision.store import encode, sha


def _case(
    *,
    overlap=False,
    extra=None,
    lane="development",
    stratum="recent_silver",
    mask="proposed",
    rule=False,
):
    image = np.full((100, 100, 3), 255, np.uint8)
    image[34:44, 28:37] = 0
    boxes = [[10, 20, 80, 95]]
    native = [[20, 30, 89, 50]]
    if overlap:
        boxes = [[10, 20, 60, 95], [50, 20, 90, 95]]
        native = [[20, 30, 39, 50], [65, 30, 80, 50]]
        image[34:44, 67:72] = 0
        if extra == "two_columns":
            boxes = [[10, 20, 90, 60], [10, 50, 45, 95], [55, 50, 90, 95]]
            native = [[20, 30, 78, 48], [20, 68, 35, 80], [65, 68, 80, 80]]
            image[72:76, 23:28] = 0
            image[72:76, 69:72] = 0
        if extra == "ink":
            image[37, 55] = 0
    else:
        image[33:44, 75:87] = 0
        if extra == "ink":
            image[65, 85] = 0
        if extra == "blank":
            native.append([82, 60, 86, 80])
        if extra == "neighbor":
            boxes.append([85, 70, 95, 85])
        if rule:
            image[20:95, 79:81] = 0
    lines = []
    for i, (x, y, u, v) in enumerate(native):
        lines.append(
            dict(
                native_idx=i,
                detection_index=i,
                text="   " if i == 1 and not overlap else "X",
                polygon_raw=[[x, y], [u, y], [u, v], [x, v]],
                box_raw=[x, y, u, v],
            )
        )
    page = dict(
        pdf_id="sample",
        source_sha256="a" * 64,
        source_page_index=3,
        page_index=0,
        raster_sha256="b" * 64,
        page_sha256="c" * 64,
        ocr_pipeline="d" * 64,
        clockwise_degrees=90,
        width_raw=100,
        height_raw=100,
        deskew_wh=[100, 100],
        deskew_M_fwd=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        deskew_M_inv=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        split="train",
        use="bill",
        role="F",
        training_approved=False,
    )
    page["inverse_error_px"], corners, aligned = frames.projection(page, lines)
    for line, quad, box in zip(lines, corners.tolist(), aligned.tolist(), strict=True):
        line.update(raw_box_corners_deskewed=quad, box_deskewed=box)
    regions = []
    for i, box in enumerate(boxes):
        rid = f"R{i + 1:02d}"
        own = [i] if not i or overlap else []
        r = dict(
            id=rid,
            reader_id=rid,
            region_kind="party_box",
            semantic_role="shipper",
            orientation="horizontal",
            box_1000=[10 * q for q in box],
            box_norm_raw_vlm=[q / 100 for q in box],
            box_norm_canonical=[q / 100 * 100 / 100 for q in box],
            edge_details={k: dict(status="no_supported_rule") for k in ink.SIDES},
            borders=dict.fromkeys(ink.SIDES, "none"),
            vlm_borders=dict.fromkeys(ink.SIDES, False),
            ownership_confidence_mask={str(k): mask for k in own},
            static_line_ids=[],
            clerk_line_ids=own,
            mixed_line_ids=[],
            unresolved_line_ids=[],
        )
        if rule:
            r["edge_details"]["right"] = dict(
                status="observed", width_px=2, measured_px=80, canonical_px=80, span_px=[20, 70]
            )
            r["borders"]["right"] = "thin"
        regions.append(r)
    spills = [] if overlap else [0]
    group = dict(
        role="F",
        split="train",
        use="bill",
        sha256="a" * 64,
        page_index=3,
        disposition=lane,
        development_eligible=lane == "development",
        training_approved=False,
    )
    proposal = dict(
        **deepcopy(page),
        reader_errors=[],
        reader_to_canonical={r["id"]: r["id"] for r in regions},
        stratum=stratum,
        split_binding=group,
        regions=regions,
        pixel_audit=dict(
            nonblank_lines=len(native) if overlap else 1,
            tolerance_norm=0.012,
            strict_spills=spills,
            post_snap_spills=spills,
            page_bg_lab=[100, 0, 0],
        ),
        review_reasons=["post_snap_overlap:R01:R02"] if overlap else [],
    )
    if extra == "two_columns":
        proposal["review_reasons"].append("post_snap_overlap:R01:R03")
    page["ocr_lines"] = lines
    proposal["extent_audit"] = extents.audit(page, proposal)
    proposal["proposal_sha256"] = sha(encode(proposal))
    return page, proposal, image, ink.analyze(page, proposal, image)


@pytest.mark.parametrize(
    ("lane", "stratum"),
    [
        ("development", "recent_silver"),
        ("development", "exposed"),
        ("development", "comparison"),
        ("development", "extension"),
        ("boundary_review", "known_form"),
        ("sparse_review", "sparse_review"),
    ],
)
def test_conditional_recovery_lineage_and_immutability(lane, stratum):
    args = _case(lane=lane, stratum=stratum)
    p, q, image, a = args
    before = deepcopy((p, q, a))
    bgr = image.copy()
    result = geometry.analyze(*args)
    assert result["allocation_px"] == {"R01": [10, 20, 89, 95]}
    assert result["changes"][0]["dark_native_ids"] == [0]
    assert result["before"]["polygon_spills"] == [0] and not result["after"]["strict_spills"]
    assert result["training_approved"] is result["physical_strokes_changed"] is False
    assert result["writable_area_claimed"] is False
    assert json.loads(encode(result)) == result
    geometry.validate(*args, result)
    assert before == (p, q, a)
    np.testing.assert_array_equal(image, bgr)


@pytest.mark.parametrize(
    ("lane", "stratum"),
    [
        ("development", "sparse_review"),
        ("held", "recent_silver"),
        ("boundary_review", "comparison"),
    ],
)
def test_reject_unauthorized_or_detached_lane(lane, stratum):
    with pytest.raises(ValueError, match="Outside bill"):
        geometry.analyze(*_case(lane=lane, stratum=stratum))


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"rule": True}, "not_open"),
        ({"mask": "unresolved"}, "not_open"),
        ({"extra": "ink"}, "unattributed_mark"),
        ({"extra": "blank"}, "other_detection"),
        ({"extra": "neighbor"}, "other_region"),
    ],
)
def test_do_not_extend_into_other_evidence(kwargs, reason):
    result = geometry.analyze(*_case(**kwargs))
    assert result["before"] == result["after"]
    assert result["allocation_px"] == {}
    assert result["held_counts"] == {reason: 1}


def test_paper_only_midpoint_and_overprint():
    result = geometry.analyze(*_case(overlap=True))
    assert result["allocation_px"] == {"R01": [10, 20, 55, 95], "R02": [55, 20, 90, 95]}
    assert result["changes"][0]["corridor_px"] == [50, 60]
    assert result["before"]["substantial_overlap_pairs"] == [["R01", "R02"]]
    assert not result["after"]["overlap_pairs"]
    changed = geometry.analyze(*_case(overlap=True, extra="ink"))
    assert not changed["changes"] and changed["held_counts"] == {"no_unique_clear_axis": 1}


def test_guard_checks_all_pairs_and_owner_projections():
    p, q, *_ = _case(overlap=True)
    base = geometry_checks.Baseline(p, q)
    trial = base.rects.copy()
    trial[0, 0] = 15
    # Shrinking the left side leaves the absolute overlap unchanged but
    # increases its IoU. Never silently trade another pair for the target.
    assert base.guard(trial) == "pair_intersection_increased"
    trial[0, 2] = 31
    assert base.guard(trial) == "new_spill"


def test_replay_rejects_modified_image_results_or_initial_ink():
    args = _case()
    result = geometry.analyze(*args)
    result["allocation_px"]["R01"][2] = 99
    with pytest.raises(ValueError, match="Changed geometry"):
        geometry.validate(*args, result)
    args[-1]["lines"][0]["status"] = "box_only"
    with pytest.raises(ValueError, match="Changed ink"):
        geometry.validate(*args, result)
    args[2][0, 0] = 0
    with pytest.raises(ValueError, match="Detached geometry"):
        geometry.analyze(*args)


def test_one_facing_wall_and_two_columns_are_checked_simultaneously():
    args = _case(overlap=True, extra="two_columns")
    base = geometry_checks.Baseline(*args[:2])
    interim = base.rects.copy()
    interim[0, 3] = interim[1, 1] = 55
    assert base.guard(interim) == "canonical_order_changed"
    result = geometry.analyze(*args)
    assert len(result["changes"]) == 2 and not result["after"]["overlap_pairs"]
    assert result["allocation_px"] == {
        "R01": [10, 20, 90, 55],
        "R02": [10, 55, 45, 95],
        "R03": [base.rects[2, 0], 55, 90, 95],
    }
