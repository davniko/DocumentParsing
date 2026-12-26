"""Offline recovery controls. Exercise real classification, alignment and placement checks."""

import json
from copy import deepcopy

import numpy as np
import pytest
from test_r38_distinct_groups import _group, _readings
from test_r38_joint_allocation import _analyze
from test_r38_joint_allocation import _sample as _joint_sample
from test_r38_relocalized import _read, _sample
from test_r38_rule_audit import _case, _sign

from scripts.r38_refine import geometry, ink, rule_audit, screen
from scripts.r38_refine import local_isolation as iso
from scripts.r38_refine import verified_rules as vr
from scripts.r38_supervision import controls, extents, pixels, reader
from scripts.r38_supervision.store import encode, sha


def _args(m, p, page, rules, alt=None):
    header = {
        k: m[k]
        for k in (
            "pdf_id",
            "logical_index",
            "sha256",
            "page_index",
            "annotation_lane",
            "proposal_sha256",
            "training_approved",
        )
    }

    def simple():
        return dict(
            proposal_sha256=p["proposal_sha256"],
            training_approved=False,
            reuse_approved=False,
            regions=[dict(id=r["id"], proof=None) for r in p["regions"]],
        )

    o = dict(
        **header,
        reuse_approved=False,
        screen=dict(**header, boxes=screen.geometry(p, m["allocation"])[0]),
        local=dict(rules=rules, fill=simple(), chrome=simple()),
        alternate=alt,
    )
    return p, m, o, page


def _scene(boxes, text, *, cuts=False, borrowed=False):
    page, p, image, vector, wired = _case(raster=not borrowed)
    page.update(
        deskew_applied=False,
        n_pages=1,
        effective_dpi=120,
        raster_renderer="test",
        raster_pdf_rotation=0,
        ocr_lines=[],
    )
    image.fill(255)
    regs = []
    for i, (box, native) in enumerate(zip(boxes, text, strict=True)):
        x, y, u, v = native
        quad = [[x, y], [u, y], [u, v], [x, v]]
        page["ocr_lines"].append(
            dict(
                native_idx=i,
                detection_index=i,
                text="LABEL",
                conf=1.0,
                box_raw=native,
                polygon_raw=quad,
                box_deskewed=native,
                raw_box_corners_deskewed=quad,
            )
        )
        rid = f"R{i + 1:02d}"
        regs.append(
            dict(
                id=rid,
                reader_id=rid,
                box_1000=box,
                region_kind="party_box",
                semantic_role="shipper",
                orientation="horizontal",
                ownership_confidence_mask={str(i): "proposed"},
                static_line_ids=[i],
                clerk_line_ids=[],
                mixed_line_ids=[],
                unresolved_line_ids=[],
                table_column_headers=[],
                borders=dict.fromkeys(iso.SIDES, False if cuts else None),
            )
        )
    if borrowed:
        # The same stroke is censored at x=300 on the left by the neighbor's OCR.
        image[200:290, 299] = 40
        image[200:400, 300] = 0
        vector["objects"][0].update(
            stroke_width=0, segments=[["M", 300.4, 200, False], ["L", 300.4, 400, False]]
        )
        regs[0]["borders"]["right"] = True
        regs[1]["borders"]["left"] = True
    p.update(
        native_ref=dict(
            sha256=page["source_sha256"],
            page_index=page["source_page_index"],
            record_sha256=controls._raw_hash(page),
        ),
        stratum="recent_silver",
        primitive_sha256=sha(encode(vector)),
        reader_to_canonical={r["id"]: r["id"] for r in regs},
        masks={t + "_columns": ["unused"] * 7 for t in pixels._TABLES},
    )
    p.update(pixels.measure_page(image, page, regs, vectors=vector, wired=wired))
    p["extent_audit"] = extents.audit(page, p)
    p["review_reasons"] += reader.post_snap_reasons(p)
    _sign(p)
    q = ink.analyze(page, p, image)
    m = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=page["page_index"],
        pdf_id=page["pdf_id"],
        stage_status=p["stage_status"],
        annotation_lane="development",
        training_approved=False,
        proposal_sha256=p["proposal_sha256"],
        rules=rule_audit.analyze(page, p, image, vector, wired),
        ink=q,
        allocation=geometry.analyze(page, p, image, q),
    )
    return _args(m, p, page, vr.analyze(m, p, page))


def _pair(**options):
    m, p, page, _, rules, *_ = sample = _sample(pair=True, **options)
    return _args(m, p, page, rules, _read(sample))


def _reseal(alt):
    del alt["observation_sha256"]
    alt["observation_sha256"] = sha(encode(alt))


@pytest.mark.parametrize("lane", ["development", "boundary_review", "sparse_review"])
def test_consistent_synchronous_wall_shift_stays_separate_without_borrowed_proofs(lane):
    args = _pair(white=False, lane=lane)
    p = args[0]
    a, b = p["regions"]
    assert a["box_norm_raw_vlm"][2] == b["box_norm_raw_vlm"][0] == 0.094
    assert a["box_norm_canonical"][2] == b["box_norm_canonical"][0] == 0.1005
    before = encode(args)
    for skip in [set(), {"R01"}, {"R02"}, {"R01", "R02"}]:
        output = iso.isolate(*args, skip)
        assert output["blocked_regions"] == sorted(skip) == list(output["reasons"])
        assert output["proposal_sha256"] == p["proposal_sha256"]
        assert output["training_approved"] is output["reuse_approved"] is False
        assert output == json.loads(encode(output)) == iso.isolate(*args, frozenset(skip))
        assert b"LABEL" not in encode(output)
    assert before == encode(args)


def test_overlap_seeds_both_cells_even_if_only_a_tiny_sliver_interacts_with_third():
    boxes = [[10, 20, 240, 100], [200, 20, 350, 100], [349, 20, 400, 100], [400, 20, 501, 100]]
    native = [[11, 30, 30, 50], [260, 30, 290, 50], [360, 30, 375, 50], [410, 40, 470, 60]]
    args = _scene(boxes, native)
    assert args[1]["allocation"]["after"]["substantial_overlap_pairs"] == [["R01", "R02"]]
    result = iso.isolate(*args, set())
    assert result["blocked_regions"] == ["R01", "R02", "R03"]
    assert result["reasons"]["R03"] == [dict(peer="R02", reason="interacting_geometry")]
    assert iso.isolate(*args, {"R01"})["reasons"]["R01"] == [
        dict(reason="requested"),
        dict(peer="R02", reason="substantial_overlap"),
    ]


def test_released_cut_avoids_stale_overlap_but_explicit_cut_witness_is_atomic():
    args = _scene(
        [[10, 20, 240, 100], [200, 20, 350, 100]], [[11, 30, 30, 50], [260, 30, 290, 50]], cuts=True
    )
    assert not iso.isolate(*args, set())["blocked_regions"]
    for peer, rid in (("R01", "R02"), ("R02", "R01")):
        assert iso.isolate(*args, {peer})["reasons"][rid] == [
            dict(reason="paired_allocation", peer=peer)
        ]
    args[1]["allocation"]["changes"].clear()
    with pytest.raises(ValueError, match="Unaccounted allocation"):
        iso.isolate(*args, {"R01"})


def test_center_owner_and_its_assigned_envelope_propagate_despite_disjoint_boxes():
    boxes = [[10, 20, 100, 100], [150, 20, 260, 100], [265, 20, 400, 100], [500, 20, 650, 100]]
    native = [[160, 30, 195, 50], [200, 30, 270, 50], [300, 30, 315, 50], [550, 40, 570, 60]]
    args = _scene(boxes, native)
    assert not args[1]["allocation"]["after"]["overlap_pairs"]
    result = iso.isolate(*args, set())
    assert result["blocked_regions"] == ["R01", "R02", "R03"]
    assert result["reasons"]["R01"] == [dict(reason="polygon_center_outside", native_idx=0)]
    assert result["reasons"]["R02"] == [dict(reason="interacting_geometry", peer="R01")]
    assert result["reasons"]["R03"] == [dict(reason="interacting_geometry", peer="R02")]


def test_equality_on_one_axis_in_different_frames_does_not_allow_crossing():
    p, _, _, page = _pair(white=False)
    base = iso.geometry_checks.Baseline(page, p)
    start = base.rects.copy()
    # Remove ownership as a confound for this pure common-axis test.
    base.owners = base.ids = np.array([], dtype=int)
    swapped = start[::-1].copy()
    assert iso._interactions(base, start, swapped)[0, 1]
    assert not iso._interactions(base, start, start)[0, 1]
    p["regions"][1]["box_norm_raw_vlm"][0] -= 0.001
    assert iso._interactions(base, start, start)[0, 1]


def test_independent_reciprocal_dependencies_without_intersection():
    args = _scene(
        [[100, 200, 300, 400], [300, 200, 500, 400]],
        [[150, 235, 180, 255], [300, 200, 330, 220]],
        borrowed=True,
    )
    before = deepcopy(args)
    assert iso.isolate(*args, {"R02"})["reasons"]["R01"] == [
        dict(reason="shared_wall_reference", peer="R02")
    ]
    assert iso.isolate(*args, {"R01"})["reasons"]["R02"] == [
        dict(
            reason="alignment_changed",
            side="left",
            original_px=300,
            without_blocked_px=300.5,
            round=1,
            omitted=["R01"],
        )
    ]
    assert before == args
    proof = args[2]["local"]["rules"]["regions"][0]["edges"]["right"]["proof"]
    del proof["shared_wall"]
    with pytest.raises(ValueError, match="Detached isolated rule"):
        iso.isolate(*args, {"R02"})


@pytest.mark.parametrize("head", ["fill", "chrome"])
def test_only_the_distinct_group_claimant_depends_on_actual_membership(head):
    p, m, o, page = _pair(white=False)
    for r in p["regions"]:
        r.update(semantic_role="other_ref_box")
    _readings(m, p, o)
    for r in m["semantic"]["spans"]:
        r.update(placement_status="matched_proposal")
    for obj in [m["rules"], o["local"]["fill"], o["local"]["chrome"], o["local"]["rules"]]:
        obj.update(proposal_sha256=p["proposal_sha256"])
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    o["local"]["owners"] = dict(
        training_approved=False,
        reuse_approved=False,
        captions=[
            dict(region_id=r["id"], orientation=r["orientation"], masks=dict(orientation=True))
            for r in p["regions"]
        ],
    )
    w = _group(p, m, o)
    group = w.members["R01"].proof()
    o["local"][head]["regions"][0]["proof"] = dict(distinct_group=group)
    assert iso.isolate(p, m, o, page, {"R02"})["reasons"]["R01"] == [
        dict(reason=head + "_group", peer="R02")
    ]
    assert iso.isolate(p, m, o, page, {"R01"})["blocked_regions"] == ["R01"]
    group["members"].pop()
    with pytest.raises(ValueError, match="group witness"):
        iso.isolate(p, m, o, page, {"R02"})


def test_changed_wall_seam_is_atomic_across_facing_regions():
    args = _pair()
    assert len(args[2]["alternate"]["changes"]) == 2
    for peer, rid in (("R01", "R02"), ("R02", "R01")):
        assert iso.isolate(*args, {peer})["reasons"][rid] == [
            dict(reason="changed_wall", peer=peer)
        ]


@pytest.fixture(scope="module")
def paired_view():
    return _pair()


@pytest.mark.parametrize("cross", [False, True])
def test_joint_alternate_does_not_waive_the_original_overlap(cross):
    m, p, page, _, _, minimal = sample = _joint_sample(cross=cross)
    alt = _analyze(sample)["alternate"]
    p, m, o, page = _args(m, p, page, minimal["local"]["rules"], alt)
    o["local"].update(minimal["local"])
    assert not alt["geometry"]["after"]["substantial_overlap_pairs"]
    assert iso.isolate(p, m, o, page, set())["blocked_regions"] == [r["id"] for r in p["regions"]]
    if cross:
        alt["junctions"].pop()
    else:
        alt["changes"][0]["edge"]["proof"]["paired"].clear()
    _reseal(alt)
    with pytest.raises(ValueError, match="joint"):
        iso.isolate(p, m, o, page, set())


@pytest.mark.parametrize(
    "fault",
    [
        "approved",
        "split",
        "page",
        "proposal",
        "local",
        "observation",
        "screen",
        "summary",
        "alternate",
        "previous",
        "order",
        "boxes",
        "edge",
        "unknown",
        "request_type",
    ],
)
def test_veto_detached_inputs(fault, paired_view):
    p, m, o, page = deepcopy(paired_view)
    s = {"R01"}
    if fault == "approved":
        o["reuse_approved"] = True
    elif fault == "split":
        page["split"] = "val"
    elif fault == "page":
        page["ocr_lines"][0]["text"] = "wrong"
    elif fault == "proposal":
        p["regions"][0]["reader_id"] = "R02"
    elif fault == "local":
        o["local"]["fill"]["regions"].reverse()
    elif fault == "observation":
        o["page_index"] += 1
    elif fault == "screen":
        o["screen"]["boxes"]["R01"] = [0.0, 0.0, 1.0, 1.0]
    elif fault == "summary":
        m["allocation"]["after"]["polygon_center_outside"] = [0]
    elif fault == "unknown":
        s = {"R03"}
    elif fault == "request_type":
        s = ["R01"]
    else:
        alt = o["alternate"]
        if fault == "previous":
            alt["changes"][0]["previous_px"] += 1
        elif fault == "order":
            alt["geometry"]["order"].reverse()
        elif fault == "boxes":
            alt["geometry"]["alternate_boxes"]["R01"][0] += 0.01
        elif fault == "edge":
            alt["changes"][0]["edge"]["coordinate_mask"] = False
        _reseal(alt)
        if fault == "alternate":
            alt["observation_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        iso.isolate(p, m, o, page, s)
