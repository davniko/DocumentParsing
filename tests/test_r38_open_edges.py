"""Private-data-free checks on positive open cut and local negative border evidence."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_r38_geometry import _case
from test_r38_rule_audit import _case as raw_case
from test_r38_verified_rules import _case_row

from scripts.r38_refine import geometry, ink, open_edges, rule_audit
from scripts.r38_supervision import extents
from scripts.r38_supervision.store import encode, sha


def _sample(*, change=None, **kw):
    page, p, image, _ = _case(**kw)
    page.update(raster_only=False, deskew_applied=False)
    p.update(raster_only=False, stage_status="needs_review")
    # Keep the actual cuts fixed but make the canvas large enough for the
    # inverse detector to sample pixel centers within ±0.003 of a cut.
    image = np.pad(image, ((0, 100), (0, 100), (0, 0)), constant_values=255)
    for obj in (page, p):
        obj.update(width_raw=200, height_raw=200, deskew_wh=[200, 200])
    for r in p["regions"]:
        r["box_1000"] = [q // 2 for q in r["box_1000"]]
        for field in ("box_norm_canonical", "box_norm_raw_vlm"):
            r[field] = [v / 2 for v in r[field]]
        for side, detail in r["edge_details"].items():
            if detail["status"] == "no_supported_rule":
                detail.update(
                    weight="none",
                    span_px=[22, 90] if side in ("left", "right") else [15, 45],
                    peak_continuity=0,
                )
            else:
                detail["weight"] = r["borders"][side]
    if change:
        change(image, p)
    p["extent_audit"] = extents.audit(page, p)
    p.pop("proposal_sha256")
    p["proposal_sha256"] = sha(encode(p))
    evidence = ink.analyze(page, p, image)
    audit = geometry.analyze(page, p, image, evidence)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    disposition = p["split_binding"]["disposition"]
    rules = dict(
        training_approved=False,
        disposition=disposition,
        proposal_sha256=p["proposal_sha256"],
        deskewed_bgr_sha256=evidence["deskewed_bgr_sha256"],
        regions=[rule_audit._region(r, gray, ([], [])) for r in p["regions"]],
    )
    row = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=page["page_index"],
        pdf_id=page["pdf_id"],
        stage_status=p["stage_status"],
        proposal_sha256=p["proposal_sha256"],
        annotation_lane={
            "development": "development",
            "boundary_review": "known_form",
            "sparse_review": "sparse_review",
        }[disposition],
        training_approved=False,
        rules=rules,
        ink=evidence,
        allocation=audit,
    )
    return row, p, page, image


@pytest.mark.parametrize(
    ("lane", "stratum"),
    [
        ("development", "recent_silver"),
        ("boundary_review", "known_form"),
        ("sparse_review", "sparse_review"),
    ],
)
def test_unmoved_and_allocated_edges_have_distinct_cut_provenance(lane, stratum):
    row, p, page, image = _sample(lane=lane, stratum=stratum)
    raw = encode([row, p, page])
    before = image.copy()
    result = open_edges.analyze(row, p, page, image)
    assert result == json.loads(encode(result)) == open_edges.analyze(row, p, page, image)
    assert raw == encode([row, p, page]) and np.array_equal(before, image)
    assert result["training_approved"] is result["reuse_approved"] is False
    r = result["regions"][0]
    left, right = r["edges"]["left"], r["edges"]["right"]
    assert left["center_px"] == 10 and left["coordinate_norm"] == 0.05
    assert left["weight_mask"] and left["weight"] == "none"
    assert left["proof"]["uniform_bgr"] and "allocation" not in left["proof"]
    assert right["center_px"] == 89 and right["proof"]["allocation"] == ["row/allocation/changes/0"]
    assert right["mask"] and right["coordinate_mask"] and right["weight_mask"]


def test_disjoint_white_seam_does_not_count_as_foreign_occupancy():
    r = open_edges.analyze(*_sample(overlap=True))["regions"]
    a, b = r[0]["edges"]["right"], r[1]["edges"]["left"]
    assert a["center_px"] == b["center_px"] == 55
    assert a["weight"] == b["weight"] == "none"


def test_failed_reader_retains_no_open_or_negative_claims():
    row, p, page = _case_row(failed=True)
    result = open_edges.analyze(row, p, page, raw_case(failed=True)[2])
    assert result["regions"] is None and result["review_reasons"] == ["reader_failed"]


@pytest.mark.parametrize("event", ["ink", "blank", "neighbor"])
def test_failed_extension_never_becomes_clear_cut(event):
    row, p, page, image = _sample(extra=event)
    assert not row["allocation"]["changes"]
    out = open_edges.analyze(row, p, page, image)["regions"][0]["edges"]["right"]
    assert not out["coordinate_mask"] and out["reasons"] == ["owned_extent_outside"]


@pytest.mark.parametrize("cut", [22, 30])
def test_foreign_region_or_native_detection_vetoes_even_a_zero_width_margin(cut):
    base = SimpleNamespace(own=[[0]], boxes=np.array([[10, 10, 22, 20], [21, 12, 25, 17]]))
    rects = np.array([[8, 8, cut, 25], [21, 10, 40, 20]])
    assert open_edges._space(base, rects, 0, 2, {}) == "foreign_region"
    rects[1, 0] = cut
    assert open_edges._space(base, rects, 0, 2, {}) == "foreign_detection"


def test_unknown_ownership_or_positive_rule_cannot_certify_openness():
    v = open_edges.analyze(*_sample(mask="unresolved"))
    assert all(not e["mask"] for e in v["regions"][0]["edges"].values())
    v = open_edges.analyze(*_sample(rule=True))
    assert v["regions"][0]["edges"]["right"]["reasons"] == ["not_open_proposal"]


@pytest.mark.parametrize(
    "cause", ["declaration", "short_line", "reader", "band", "positive_detector"]
)
def test_negative_requires_all_independent_evidence(cause):
    def edit(image, p):
        if cause == "short_line":
            p["regions"][0]["edge_details"]["left"]["peak_continuity"] = 0.25
        if cause == "reader":
            p["regions"][0]["vlm_borders"]["left"] = True
        if cause == "band":
            image[20:95, 10] = 0

    row, p, page, image = _sample(change=edit)
    b = row["rules"]["regions"][0]["edges"]["left"]
    if cause == "declaration":
        b["paths"] = [dict(center_px=10)]
    if cause == "positive_detector":
        b["peak_samples"] = 17
    e = open_edges.analyze(row, p, page, image)["regions"][0]["edges"]["left"]
    assert not e["mask"] and e["weight"] is None and e["center_px"] is None


@pytest.mark.parametrize("cause", ["identity", "raster", "lane", "ink", "cut", "query", "raw_slot"])
def test_reject_detached_inputs(cause):
    row, p, page, image = _sample()
    if cause == "identity":
        row["page_index"] += 1
    if cause == "raster":
        image[0, 0] = 0
    if cause == "lane":
        row["annotation_lane"] = "validation"
    if cause == "ink":
        row["ink"]["probe_height_px"] += 1
    if cause == "cut":
        row["allocation"]["allocation_px"]["R01"][2] -= 1
    if cause == "query":
        row["rules"]["regions"][0]["edges"]["left"]["query_px"] += 1
    if cause == "raw_slot":
        p["regions"][0]["id"] = "new"
    with pytest.raises(ValueError):
        open_edges.analyze(row, p, page, image)


def _paper_case():
    page = dict(deskew_wh=[1000, 1000], deskew_applied=False)
    return page, np.full((1000, 1000, 3), 255, np.uint8)


@pytest.mark.parametrize("mode", ["solid", "dash", "faint", "chroma", "foreign_mark", "shifted"])
@pytest.mark.parametrize("axis", [0, 1])
def test_injected_rules_and_single_distractions_veto_the_paper_claim(mode, axis):
    page, image = _paper_case()
    v = image if axis else image.transpose(1, 0, 2)
    if mode == "solid":
        v[100, 200:400] = 0
    elif mode == "dash":
        v[102, 200:400:4] = 0
    elif mode == "faint":
        v[99, 200:400] = 254
    elif mode == "chroma":
        v[101, 200:400] = [250, 255, 255]
    elif mode == "foreign_mark":
        v[100, 399] = 0
    elif mode == "shifted":
        v[97, 200:400] = 0
    why = open_edges._paper(page, image, [100, 0, 0], 24, axis, 100, (200, 400), {})
    assert why in {"nonpaper_cut", "nearby_linear_mark", "nonuniform_corridor"}


def test_paper_cut_without_uniform_neighborhood_masks_border_only():
    def edit(image, p):
        image[30, 10] = 254

    row, p, page, image = _sample(change=edit)
    out = open_edges.analyze(row, p, page, image)["regions"][0]["edges"]["left"]
    assert out["mask"] and out["center_px"] == 10
    assert not out["weight_mask"] and out["weight"] is None
    assert out["reasons"] == ["border_unresolved"]


def test_interpolated_outside_fill_and_short_page_margins_are_not_observations():
    page, image = _paper_case()
    assert (
        open_edges._paper(page, image, [100, 0, 0], 21, 0, 2, (200, 400), {})
        == "outside_observed_raster"
    )
    page.update(
        deskew_applied=True, deskew_M_inv=[[1, 0, -95], [0, 1, 0]], width_raw=1000, height_raw=1000
    )
    assert open_edges._inside(page, 97, 200, 103, 400)
    page["deskew_M_inv"][0][2] = -96
    assert (
        open_edges._paper(page, image, [100, 0, 0], 21, 0, 100, (200, 400), {})
        == "outside_observed_raster"
    )


def test_crop_halo_exactly_replays_whole_page_blackhat_and_paper_distance():
    rng = np.random.default_rng(42)
    im = np.full((131, 143, 3), 255, np.uint8)
    im[5:80, 9:30] = rng.integers(210, 255, size=(75, 21, 3), dtype=np.uint8)
    im[37:50, 25:46] = 0
    paper = [100, 0, 0]
    for height in (1, 12, 25):
        whole = ink._contrast(im, paper, height)[0]
        for x, y, u, v in ((18, 0, 32, 115), (13, 20, 38, 53), (2, 49, 143, 55), (9, 53, 48, 131)):
            assert np.array_equal(
                open_edges._contrast(im, paper, height, x, y, u, v), whole[y:v, x:u]
            )
