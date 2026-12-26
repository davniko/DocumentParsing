"""Private-data-free controls on the entire original cut and transverse flanks."""

import json

import numpy as np
import pytest
from test_r38_open_edges import _sample
from test_r38_rule_audit import _case
from test_r38_verified_rules import _case_row

from scripts.r38_refine import clear_ends, drawn_edges, open_edges, verified_rules
from scripts.r38_supervision.store import encode


def _proofs(m, p, page, image):
    rules = verified_rules.analyze(m, p, page)
    opens = open_edges.analyze(m, p, page, image)
    more = drawn_edges.analyze(m, p, page, image, rules, opens, originals=None)
    return m, p, page, image, rules, opens, more


def _example(*, sides=("top",), edit=None, missing=None, **kwargs):
    def draw(image, p):
        p["masks"] = {}
        p["pixel_audit"]["table_evidence"] = {}
        for label in ("cargo", "container", "freight"):
            p[label + "_columns"] = None
            p["masks"][label + "_columns"] = ["unresolved"] * 7
            p["pixel_audit"]["table_evidence"][label] = []
        r = p["regions"][0]
        if missing:
            r[missing] = None
        for side in sides:
            x = dict(left=10, top=20, bottom=95)[side]
            if side == "left":
                image[:, x - 1 : x + 1] = 0
                span = [25, 75]
            else:
                image[x - 1 : x + 1] = 0
                span = [15, 65]
            r["vlm_borders"][side] = True
            r["borders"][side] = "thin"
            r["edge_details"][side] = dict(
                status="observed",
                weight="thin",
                span_px=span,
                width_px=2,
                support_px=50,
                measured_px=x,
                canonical_px=x,
            )
        if edit:
            edit(image, r)

    m, p, page, image = _sample(change=draw, **kwargs)
    m["rules"]["rectangles"] = []
    m["semantic"] = dict(
        spans=[
            dict(native_idx=j, first=dict(region_id=r["id"]), second=dict(region_id=r["id"]))
            for r in p["regions"]
            for j in r["clerk_line_ids"]
        ]
    )
    m["targeted"] = None
    return _proofs(m, p, page, image)


def _observe(args, side="left"):
    return clear_ends.analyze(*args)["regions"][0]["edges"][side]


def _masked(out):
    assert out["mask"] is out["coordinate_mask"] is out["weight_mask"] is False
    assert out["coordinate_norm"] is out["weight"] is out["center_px"] is None


@pytest.mark.parametrize(
    ("walls", "side", "x", "span"),
    [
        (("top",), "left", 10, [21, 95]),
        (("bottom",), "left", 10, [20, 94]),
        (("top", "bottom"), "left", 10, [21, 94]),
        (("left",), "top", 20, [11, 89]),
        (("left",), "bottom", 95, [11, 89]),
    ],
)
def test_exact_proof_both_axes_and_ends(walls, side, x, span):
    args = _example(sides=walls)
    before = encode(args[:3] + args[4:])
    image = args[3].copy()
    old = args[5]["regions"][0]["edges"][side]
    assert old["reasons"] == ["nonpaper_cut"]
    result = clear_ends.analyze(*args)
    assert result == json.loads(encode(result)) == clear_ends.analyze(*args)
    assert result["training_approved"] is result["reuse_approved"] is False
    assert before == encode(args[:3] + args[4:]) and np.array_equal(image, args[3])
    row = result["regions"][0]["edges"]
    e = row[side]
    assert e["status"] == "perpendicular_end"
    assert e["mask"] is e["weight_mask"] is e["coordinate_mask"] is True
    assert e["weight"] == "none" and e["center_px"] == x and e["coordinate_norm"] == x / 200
    assert e["proof"]["span_px"] == span and e["proof"]["pure_white"]
    assert e["proof"]["original_span_px"] == old["proof"]["span_px"]
    assert [w["side"] for w in e["proof"]["endpoints"]] == list(walls)
    for wall in walls:
        _masked(row[wall])
    _masked(row["right"])


@pytest.mark.parametrize("missing", ["region_kind", "semantic_role"])
def test_missing_label_does_not_change_physical_occupancy(missing):
    args = _example(sides=(), missing=missing)
    out = _observe(args)
    assert out["weight"] == "none" and out["status"] == "uniform_paper"
    assert out["proof"]["missing_label"] == missing
    assert out["proof"]["pure_white"] and out["proof"]["span_px"] == [20, 95]
    assert args[1]["regions"][0][missing] is None
    # The right side needs an extension, which is not an allowed repair.
    assert _observe(args, "right")["reasons"] == ["owned_extent_outside"]
    _masked(_observe(_example(missing=missing)))


@pytest.mark.parametrize(
    "damage",
    [
        "dot",
        "dash",
        "faint",
        "chroma",
        "end",
        "extension",
        "gap",
        "flank",
        "stem",
        "width",
        "reader",
        "colored",
        "gray",
        "veto",
    ],
)
def test_one_unexplained_sample_or_disputed_footprint_masks_the_cut(damage):
    def edit(image, r):
        if damage == "dot":
            image[72, 10] = 0
        if damage == "dash":
            image[21:94:4, 9] = 0
        if damage == "faint":
            image[46, 9] = 254
        if damage == "chroma":
            image[46, 9, 2] = 254
        if damage == "end":
            image[94, 9] = 0
        if damage == "extension":
            image[21, 10] = 0
        if damage == "gap":
            image[20, 9] = 255
        if damage == "flank":
            image[19, 7] = 255
        if damage == "stem":
            image[20, 11:] = 255
        if damage == "width":
            r["edge_details"]["top"]["width_px"] = 1
        if damage == "reader":
            r["vlm_borders"]["top"] = False
        if damage == "colored":
            image[20, :, 1] = 1
        if damage == "gray":
            image[19:21] = 1
        if damage == "veto":
            r["vlm_borders"]["left"] = True

    _masked(_observe(_example(edit=edit)))


@pytest.mark.parametrize(
    "veto",
    [
        "both_missing",
        "reader",
        "sidebar",
        "orientation",
        "vector",
        "weak",
        "chroma",
        "dispute",
        "focus",
    ],
)
def test_single_missing_label_never_overrides_other_vetoes(veto):
    def edit(image, r):
        if veto == "both_missing":
            r["region_kind"] = None
        if veto == "reader":
            r["vlm_borders"]["left"] = True
        if veto == "sidebar":
            r["region_kind"] = "margin_sidebar"
        if veto == "orientation":
            r["orientation"] = None
        if veto == "vector":
            r["edge_details"]["left"]["vector_conflict"] = True
        if veto == "weak":
            r["edge_details"]["left"]["peak_continuity"] = 0.25
        if veto == "chroma":
            image[79, 9, 2] = 254

    args = _example(sides=(), missing="semantic_role", edit=edit)
    if veto == "dispute":
        args[0]["semantic"]["spans"][0]["second"]["region_id"] = None
    if veto == "focus":
        args[0]["targeted"] = dict(spans=[dict(native_idx=0, span_index=0, focus=None)])
    _masked(_observe(args))


def test_unconfirmed_assignment_declaration_and_prior_observations_veto():
    _masked(_observe(_example(mask="unresolved")))
    _masked(_observe(_example(sides=())))
    args = _example(sides=(), missing="region_kind")
    args[0]["rules"]["regions"][0]["edges"]["left"]["paths"] = [dict(center_px=10)]
    _masked(_observe(_proofs(*args[:4])))
    args = _example()
    args[-1]["regions"][0]["edges"]["left"].update(
        coordinate_mask=True, center_px=10, coordinate_norm=0.05
    )
    _masked(_observe(args))


@pytest.mark.parametrize(
    "cause", ["proposal", "peer", "raster", "scope", "region", "footprint", "interval"]
)
def test_reject_detached_inputs(cause):
    args = _example()
    _m, p, page, image, rules, opens, more = args
    if cause == "proposal":
        p["regions"][0]["id"] = "new"
    if cause == "peer":
        more["proposal_sha256"] = "x"
    if cause == "raster":
        image[0, 0] = 0
    if cause == "scope":
        page["split"] = "validation"
    if cause == "region":
        opens["regions"][0]["id"] = "new"
    if cause == "footprint":
        rules["regions"][0]["edges"]["top"]["center_px"] += 1
    if cause == "interval":
        opens["regions"][0]["edges"]["left"]["proof"]["span_px"][0] += 1
    with pytest.raises(ValueError):
        clear_ends.analyze(*args)


def test_failed_reader_has_no_negative_evidence():
    args = _proofs(*_case_row(failed=True), _case(failed=True)[2])
    result = clear_ends.analyze(*args)
    assert result["regions"] is None and result["review_reasons"] == ["reader_failed"]


def test_foreign_occupancy_and_incoming_dispute_both_veto():
    args = _example(sides=(), missing="region_kind", overlap=True)
    assert _observe(args, "right")["reasons"] == ["foreign_region"]
    assert _observe(args)["mask"]
    args[0]["targeted"] = dict(
        spans=[dict(native_idx=1, span_index=1, focus=dict(region_id="R01"))]
    )
    assert _observe(args)["reasons"] == ["unresolved_placement"]


def test_controls_at_deskew_boundary_and_minimum_remaining_span():
    m, p, page, image, rules, *_ = _example()
    args = (p["regions"][0], m["rules"]["regions"][0], rules["regions"][0])
    # The cut itself maps to valid source pixels. The negative flank does not.
    page.update(deskew_applied=True, deskew_M_inv=[[1, 0, -7], [0, 1, 0]])
    assert open_edges._inside(page, 9, 20, 11, 95)
    view = image.transpose(1, 0, 2)
    assert clear_ends._endpoints(page, view, 0, 10, [20, 95], *args, {}) == "unobserved_flank"
    page["deskew_applied"] = False
    assert clear_ends._endpoints(page, view, 0, 10, [20, 28], *args, {}) == "insufficient_interior"
