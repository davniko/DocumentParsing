"""Reproduce asymmetric ray search and independently check the joint alternative."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_r38_relocalized import _payload
from test_r38_rule_audit import _case, _sign

from scripts.r38_refine import (
    clear_ends,
    drawn_edges,
    geometry,
    ink,
    open_edges,
    path_ends,
    relocalized,
    rule_audit,
    verified_rules,
)
from scripts.r38_refine import joint_allocation as joint
from scripts.r38_supervision import controls, extents, pixels, reader
from scripts.r38_supervision.store import address, encode, sha


def _sample(*, pdf=True, rotate=False, cross=False, error=None, lane="development"):
    page, p, image, vector, wired = _case(disposition=lane, raster=not pdf)
    page.update(
        deskew_applied=False,
        n_pages=1,
        effective_dpi=120,
        raster_renderer="test",
        raster_pdf_rotation=0,
    )
    p["stratum"] = dict(development="recent_silver", boundary_review="known_form")[lane]
    page["ocr_lines"] = []
    image.fill(255)
    vector.update(counts={}, review_reasons=[])
    path = vector["objects"][0] if pdf else None
    vector["objects"] = []

    def paint(x, y, u, v, *, draw=True, native=True):
        if draw:
            image[y : v + 1, x : u + 1] = 0
        if pdf and native:
            pts = [(x + 0.5, y + 0.5), (u + 0.5, v + 0.5)]
            if rotate:
                pts = [(b, a) for a, b in pts]
            vector["objects"].append(
                dict(
                    path,
                    object_id=[6 + len(vector["objects"])],
                    stroke_rgba=[0, 0, 0, 255],
                    clipped=error == "clipped",
                    segments=[["M", *pts[0], False], ["L", *pts[1], False]],
                )
            )

    paint(450, 100, 450, 599 if cross else 349)
    if cross:
        paint(50, 350, 849, 350, native=error != "missing_crossing")
        # A later opaque layer may hide a junction even if both full-length
        # path declarations and all four independent line profiles agree.
        if error in ("occluded", "gray_overlay"):
            image[342:359, 442:459] = 255 if error == "occluded" else 180
        if error == "broken_arm":
            image[349:352, 452:455] = 255
    if error == "competing":
        paint(486, 100, 486, 349)
    if error == "unrendered":
        paint(482, 100, 482, 349, draw=False)
    if error == "hole":
        image[150:305, 450] = 255
    if rotate:
        image = image.transpose(1, 0, 2).copy()
    regions = []
    for row in range(2 if cross else 1):
        for right in [False, True]:
            i = len(regions)
            lo = 100 + 250 * row
            start = {"mismatched_seed": 399, "at_limit": 398}.get(error, 395)
            box = [start if right else 50, lo, 850 if right else 395, lo + 250]
            if right and error == "short_anchor":
                box[3] += 20
            x = 530 if right else 130
            if right and error == "overrun":
                x = 440
            if right and error == "outside":
                x = 330
            y = lo + 80
            flags = dict.fromkeys(joint.SIDES, False)
            flags["left" if right else "right"] = not (right and error == "no_intent")
            if cross:
                flags["top" if row else "bottom"] = True
            if rotate:
                flags = dict(
                    left=flags["top"],
                    top=flags["left"],
                    right=flags["bottom"],
                    bottom=flags["right"],
                )
                box = [box[1], box[0], box[3], box[2]]
                x, y = y, x
            line = [x, y, x + 40, y + 20]
            quad = [[x, y], [x + 40, y], [x + 40, y + 20], [x, y + 20]]
            page["ocr_lines"].append(
                dict(
                    native_idx=i,
                    detection_index=i,
                    text="Label",
                    conf=1.0,
                    box_raw=line,
                    box_deskewed=line,
                    polygon_raw=quad,
                    raw_box_corners_deskewed=quad,
                )
            )
            rid = f"R{i + 1:02d}"
            regions.append(
                dict(
                    id=rid,
                    reader_id=rid,
                    box_1000=box,
                    region_kind="party_box",
                    semantic_role="consignee" if right else "shipper",
                    orientation="horizontal",
                    ownership_confidence_mask={str(i): "proposed"},
                    static_line_ids=[i],
                    clerk_line_ids=[],
                    mixed_line_ids=[],
                    unresolved_line_ids=[],
                    table_column_headers=[],
                    borders=flags,
                )
            )
    p["native_ref"] = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        record_sha256=controls._raw_hash(page),
    )
    p.update(pixels.measure_page(image, page, regions, vectors=vector, wired=wired))
    p.update(
        primitive_sha256=sha(encode(vector)),
        reader_to_canonical={r["id"]: r["id"] for r in regions},
        masks={t + "_columns": ["unused"] * 7 for t in pixels._TABLES},
    )
    p["extent_audit"] = extents.audit(page, p)
    p["review_reasons"] += reader.post_snap_reasons(p)
    _sign(p)
    q = ink.analyze(page, p, image)
    a = geometry.analyze(page, p, image, q)
    m = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=page["page_index"],
        pdf_id=page["pdf_id"],
        stage_status=p["stage_status"],
        annotation_lane=verified_rules._LANES[lane],
        training_approved=False,
        proposal_sha256=p["proposal_sha256"],
        rules=rule_audit.analyze(page, p, image, vector, wired),
        ink=q,
        allocation=a,
        targeted=None,
        semantic=dict(
            regions=[dict(region_id=r["id"], status="matched_proposal") for r in regions],
            training_approved=False,
            reuse_approved=False,
            spans=[
                dict(native_idx=i, first={"region_id": r["id"]}, second={"region_id": r["id"]})
                for i, r in enumerate(regions)
            ],
            refs=dict(
                p["native_ref"],
                proposal_sha256=p["proposal_sha256"],
                native_record_sha256=p["native_ref"]["record_sha256"],
            ),
        ),
    )
    if error == "placement":
        m["semantic"]["spans"][1]["second"]["region_id"] = "R01"
    rules = verified_rules.analyze(m, p, page)
    opens = open_edges.analyze(m, p, page, image)
    more = drawn_edges.analyze(
        m, p, page, image, rules, opens, originals=SimpleNamespace(vec={address(m): vector})
    )
    ends = clear_ends.analyze(m, p, page, image, rules, opens, more)
    paths = path_ends.analyze(m, p, page, image, rules, opens, more, ends, vector=vector)
    o = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        alternate=None,
        screen=dict(boxes={r["id"]: r["box_norm_canonical"] for r in p["regions"]}),
        local=dict(rules=rules, opens=opens, more=more, ends=ends, paths=paths),
    )
    return m, p, page, image, vector, o


def _analyze(data):
    m, p, page, image, vector, o = data
    return joint.analyze(m, p, page, image, vector=vector, observation=o)


@pytest.mark.parametrize("lane", ["development", "boundary_review"])
@pytest.mark.parametrize("pdf", [True, False])
@pytest.mark.parametrize("rotate", [True, False])
def test_real_ray_remeasured_on_both_faces(pdf, rotate, lane):
    m, p, page, image, vector, o = sample = _sample(pdf=pdf, rotate=rotate, lane=lane)
    axis = int(rotate)
    before = encode([m, p, page, vector, o])
    raster = image.copy()
    first, second = p["regions"]
    a = first["edge_details"][joint.SIDES[axis + 2]]
    b = second["edge_details"][joint.SIDES[axis]]
    assert a["mode"] == "ray" and a["status"] == "observed"
    assert b["status"] == "no_supported_rule" and m["allocation"]["after"][joint._OVERLAP]
    result = _analyze(sample)
    assert result["resolved"] and result["reason"] == "joint_drawn_wall"
    assert not result["training_approved"] and not result["reuse_approved"]
    assert result == json.loads(encode(result)) == _analyze(sample)
    assert encode([m, p, page, vector, o]) == before and np.array_equal(image, raster)
    alt = result["alternate"]
    assert (
        alt["mechanism"] == "joint_drawn_wall"
        and alt["geometry"]["original_boxes"] == o["screen"]["boxes"]
    )
    assert (
        not alt["geometry"]["after"][joint._OVERLAP]
        and not alt["geometry"]["after"][joint._CENTERS]
    )
    (move,) = alt["changes"]
    assert move["side"] == joint.SIDES[axis] and move["region_id"] == "R02"
    assert move["previous_px"] == 395 and move["edge"]["center_px"] == 450.5
    assert move["edge"]["weight"] == ("thin" if pdf else None)
    (pair,) = move["edge"]["proof"]["paired"]
    assert pair["region_index"] == 0 and pair["edge"]["center_px"] == 450.5


def test_four_cells_require_all_segments_at_same_junction():
    result = _analyze(_sample(cross=True))
    assert result["resolved"], result["reason"]
    alt = result["alternate"]
    assert len(alt["changes"]) == 2 and len(alt["junctions"]) == 2
    assert all(len(j) == 4 for j in alt["junctions"])
    assert all(s["edge"]["pdf_status"] == "corroborated" for j in alt["junctions"] for s in j)
    for segments in alt["junctions"]:
        for item in segments:
            ink = item["junction_ink"]
            assert ink["pixel_xy"] == [450, 350] and ink["peak_gray"] == 0
            assert ink["flank_gray"] == [255] * 4
    assert len(alt["perpendicular"]) == 4


@pytest.mark.parametrize("issue", ["occluded", "gray_overlay", "broken_arm"])
def test_paths_do_not_prove_a_hidden_crossing(issue):
    result = _analyze(_sample(cross=True, error=issue))
    assert result["reason"] == "unconfirmed_junction" and result["alternate"] is None


@pytest.mark.parametrize(
    "issue",
    [
        "mismatched_seed",
        "competing",
        "unrendered",
        "clipped",
        "short_anchor",
        "no_intent",
        "overrun",
        "outside",
        "hole",
        "placement",
        "missing_crossing",
    ],
)
def test_ambiguous_wall_masks_whole_page(issue):
    sample = _sample(error=issue, cross=issue == "missing_crossing")
    result = _analyze(sample)
    assert not result["resolved"] and result["alternate"] is None


def test_integer_reader_seed_at_tolerance():
    assert _analyze(_sample(error="at_limit"))["resolved"]


def test_joint_coverage_requires_the_entire_strip_in_the_paired_neighbor():
    # The projected cells exactly partition the row. The middle cell,
    # however, cannot account for the entire strip relinquished on its right.
    before = np.array([[0, 0, 35, 100], [10, 0, 50, 100], [20, 0, 90, 100]])
    after = before.copy()
    after[1:, 0] = [35, 50]
    walls = [joint._Wall((0, 2), (1, 0), (25, 45)), joint._Wall((1, 2), (2, 0), (45, 70))]
    assert not joint._covered(before, after, walls)
    before[2, 0] = 35
    assert joint._covered(before, after, walls)
    assert not joint._covered(before, after, walls[:1])


def test_expansion_foreign_detection_and_conflicting_prior_hold():
    m, p, page, _, _, o = _sample()
    base = joint.gc.Baseline(page, p)
    start = base.rects
    trial, walls = joint._plan(base, start, m, o["local"])
    assert joint._geometry(base, start, trial, walls) is None
    wider = start.copy()
    wider[1, 0] -= 1
    assert joint._geometry(base, start, wider, walls) == "invalid_or_expanded_cell"
    base.boxes = np.vstack([base.boxes, [400, 180, 420, 200]])
    assert joint._geometry(base, start, trial, walls) == "crossed_detection"
    old = joint._prior(o["local"], *walls[0].anchor)
    o["local"]["more"]["regions"][0]["edges"]["right"] = dict(old, center_px=old["center_px"] + 1)
    with pytest.raises(ValueError, match="Conflicting established side"):
        joint._plan(base, start, m, o["local"])


def test_no_overwriting_an_existing_correction():
    sample = _sample()
    sample[-1]["alternate"] = _analyze(sample)["alternate"]
    result = _analyze(sample)
    assert result["reason"] == "existing_alternate" and result["alternate"] is None


@pytest.mark.parametrize("issue,expected", [(None, 1), ("no_intent", 0), ("short_anchor", 0)])
def test_geometry_precedes_loading_assets(issue, expected):
    m, p, page, image, vector, o = sample = _sample(error=issue)
    assets = Mock(return_value=(image, vector))
    result = joint.analyze_lazy(m, p, page, observation=o, assets=assets)
    assert assets.call_count == expected
    assert result == _analyze(sample)


def test_supplier_failures_are_explicit():
    m, p, page, image, vector, o = _sample()
    with pytest.raises(ValueError, match="asset supplier"):
        joint.analyze_lazy(m, p, page, observation=o, assets=None)
    with pytest.raises(OSError, match="read error"):
        joint.analyze_lazy(
            m, p, page, observation=o, assets=Mock(side_effect=OSError("read error"))
        )
    image[0, 0] = 0
    with pytest.raises(ValueError):
        joint.analyze_lazy(m, p, page, observation=o, assets=lambda: (image, vector))


def test_distinct_bands_or_different_pixel_centers_cannot_merge():
    (move,) = _analyze(_sample())["alternate"]["changes"]
    proof = move["edge"]["proof"]
    other = deepcopy(proof["paired"][0]["edge"]["proof"])
    assert joint._same_rule(proof, other, 450.5, 1000)
    other["directional"]["measured_px"] = 451.5
    assert not joint._same_rule(proof, other, 450.5, 1000)
    other["directional"]["measured_px"] = 450.5
    other["inverse"]["band_px"] = [450, 452]
    assert not joint._same_rule(proof, other, 450.5, 1000)


def test_projection_is_atomic_and_erasures_replay():
    sample = _sample()
    alt = _analyze(sample)["alternate"]
    payload = _payload(alt)
    payload["regions"][0]["values"]["y1"] = 0.1
    payload["regions"][1] = deepcopy(payload["regions"][0])
    assert relocalized.project(payload, alt, proposal_sha256=alt["proposal_sha256"]) is not None
    revised = relocalized.project(payload, alt, proposal_sha256=alt["proposal_sha256"])
    slot = revised["regions"][1]["values"]
    assert slot["x1"] == 0.4505 and slot["border_left"] == "thin"
    assert slot["static_chrome_kind"] is None and slot["caption_placement"] is None
    assert revised["conditioning"]["values"]["form_style"] is None
    assert relocalized.project(revised, alt, proposal_sha256=alt["proposal_sha256"]) is None
    alt["changes"][0]["edge"]["center_px"] = 420.5
    with pytest.raises(ValueError, match="Detached alternate"):
        relocalized.project(payload, alt, proposal_sha256=alt["proposal_sha256"])


@pytest.mark.parametrize(
    "event", ["image", "vector", "text", "scope", "screen", "ends", "paths", "proposal"]
)
def test_detached_measurements_rejected(event):
    _, p, page, image, vector, o = sample = _sample()
    if event == "image":
        image[0, 0] = 0
    elif event == "vector":
        vector["objects"].clear()
    elif event == "text":
        page["ocr_lines"][0]["text"] = "Changed"
    elif event == "scope":
        o["reuse_approved"] = True
    elif event == "screen":
        o["screen"]["boxes"] = {}
    elif event in ("ends", "paths"):
        o["local"][event]["reuse_approved"] = True
    else:
        p["primitive_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        _analyze(sample)
