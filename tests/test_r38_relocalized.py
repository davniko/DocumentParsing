"""Synthetic tests for selective color-peak recovery with real physical detectors."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_r38_rule_audit import _case, _sign

from scripts.r38_refine import drawn_edges as de
from scripts.r38_refine import geometry, ink
from scripts.r38_refine import open_edges as oe
from scripts.r38_refine import relocalized as rel
from scripts.r38_refine import rule_audit as ra
from scripts.r38_refine import verified_rules as vr
from scripts.r38_supervision import controls, extents
from scripts.r38_supervision import pixels as px
from scripts.r38_supervision.store import address, encode, sha


def _sample(
    *,
    pdf=True,
    pair=False,
    white=True,
    intent=True,
    lane="development",
    crossed=False,
    horizontal=False,
    table=False,
    different=False,
    crowded=False,
    conflict=False,
    clipped=False,
    opposite=False,
    original_path=False,
):
    page, p, image, vector, wired = _case(disposition=lane, raster=not pdf)
    p.update(
        stratum={
            "development": "recent_silver",
            "boundary_review": "known_form",
            "sparse_review": "sparse_review",
        }[lane]
    )
    page.update(
        deskew_applied=False,
        n_pages=1,
        effective_dpi=120,
        raster_renderer="test",
        raster_pdf_rotation=0,
    )
    vector.update(counts={}, review_reasons=[])
    image.fill(255)
    region = slice(200, 401) if crossed else slice(210, 391)
    image[region, 100] = (128, 0, 0) if white else (0, 0, 0)
    if horizontal:
        image = image.transpose(1, 0, 2).copy()
    if pdf:
        vector["objects"][0]["stroke_rgba"] = [0, 0, 128 if white else 0, 255]
        vector["objects"][0]["segments"] = [["M", 100.5, 200.5, False], ["L", 100.5, 400.5, False]]
    if original_path:
        path = deepcopy(vector["objects"][0])
        path.update(object_id=[7], segments=[["M", 93.5, 200.5, False], ["L", 93.5, 400.5, False]])
        vector["objects"].append(path)
    if clipped:
        vector["objects"][0]["clipped"] = True
    if horizontal and pdf:
        vector["objects"][0]["segments"] = [["M", 200.5, 100.5, False], ["L", 400.5, 100.5, False]]
    page["ocr_lines"] = []
    regs = []
    peak = 108 if opposite else 94
    boxes = [[peak, 200, 300, 401]]
    if pair:
        boxes.insert(0, [20, 200, peak, 401])
    for i, box in enumerate(boxes):
        x = box[0] + 30
        u = x + 20
        y = 260
        v = 280
        if crowded:
            x = 97
        if horizontal:
            x, y, u, v = y, x, v, u
            box = [box[1], box[0], box[3], box[2]]
        quad = [[x, y], [u, y], [u, v], [x, v]]
        page["ocr_lines"].append(
            dict(
                native_idx=i,
                detection_index=i,
                text="Label",
                conf=1.0,
                box_raw=[x, y, u, v],
                polygon_raw=quad,
                box_deskewed=[x, y, u, v],
                raw_box_corners_deskewed=quad,
            )
        )
        rid = f"R{i + 1:02d}"
        r = dict(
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
            borders=dict.fromkeys(de.SIDES, False),
        )
        if table:
            r["semantic_role"] = "cargo_canvas"
        if horizontal:
            r["borders"]["top" if box[1] == peak else "bottom"] = intent
        else:
            r["borders"]["left" if box[0] == peak else "right"] = intent
        if different and i == 1:
            r["borders"]["left"] = False
        regs.append(r)
    p["native_ref"] = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        record_sha256=controls._raw_hash(page),
    )
    p.update(px.measure_page(image, page, regs, vectors=vector, wired=wired))
    p.update(
        primitive_sha256=sha(encode(vector)),
        reader_to_canonical={r["id"]: r["id"] for r in regs},
        masks={t + "_columns": ["unused"] * 7 for t in px._TABLES},
    )
    p["extent_audit"] = extents.audit(page, p)
    _sign(p)
    q = ink.analyze(page, p, image)
    a = geometry.analyze(page, p, image, q)
    m = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=page["page_index"],
        pdf_id=page["pdf_id"],
        stage_status=p["stage_status"],
        annotation_lane=vr._LANES[lane],
        training_approved=False,
        proposal_sha256=p["proposal_sha256"],
        rules=ra.analyze(page, p, image, vector, wired),
        ink=q,
        allocation=a,
        targeted=None,
        semantic=dict(
            regions=[dict(region_id=r["id"], status="matched_proposal") for r in regs],
            training_approved=False,
            reuse_approved=False,
            spans=[
                dict(native_idx=i, first={"region_id": r["id"]}, second={"region_id": r["id"]})
                for i, r in enumerate(regs)
            ],
            refs=dict(
                sha256=page["source_sha256"],
                page_index=page["source_page_index"],
                proposal_sha256=p["proposal_sha256"],
                native_record_sha256=p["native_ref"]["record_sha256"],
            ),
        ),
    )
    if conflict:
        m["semantic"]["spans"][1]["second"]["region_id"] = "R01"
    rules = vr.analyze(m, p, page)
    opens = oe.analyze(m, p, page, image)
    more = de.analyze(
        m, p, page, image, rules, opens, originals=SimpleNamespace(vec={address(m): vector})
    )
    return m, p, page, image, rules, opens, more, vector


def _read(args):
    return rel.analyze(*args[:-1], vector=args[-1])


@pytest.mark.parametrize("lane", ["development", "boundary_review", "sparse_review"])
@pytest.mark.parametrize("pdf", [True, False])
def test_new_position_has_joint_flank_witness_and_inverse_without_mutation(lane, pdf):
    args = _sample(pdf=pdf, lane=lane)
    before = encode([*args[:3], *args[4:]])
    untouched = args[3].copy()
    assert rel.needs_assets(args[6])
    row = _read(args)
    assert row == json.loads(encode(row)) == _read(args)
    assert before == encode([*args[:3], *args[4:]]) and np.array_equal(args[3], untouched)
    assert row["training_approved"] is row["reuse_approved"] is False
    assert row["geometry"]["before"] == row["geometry"]["after"]
    assert row["counts"] == dict(screened=1, added_coordinates=1, added_weights=int(pdf))
    (move,) = row["changes"]
    edge = move["edge"]
    assert move["previous_px"] == 93.5 and move["side"] == "left"
    assert (
        edge["coordinate_mask"] and edge["center_px"] == 100.5 and edge["coordinate_norm"] == 0.1005
    )
    assert edge["weight_mask"] is pdf and edge["weight"] == ("thin" if pdf else None)
    assert edge["proof"]["flank"] == dict(joint_samples=181, span_samples=181, signed_offset_px=7)
    assert edge["proof"]["inverse"]["status"] == "dark_band"
    assert edge["proof"]["directional"]["span_px"] == [210, 391]
    assert row["fill_recheck"]["regions"]["R01"]["mask"]
    assert rel in rel.modules() and rel.chroma in rel.modules()


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("opposite", [False, True])
def test_two_facing_cells_move_atomically_both_axes(horizontal, opposite):
    args = _sample(pair=True, horizontal=horizontal, opposite=opposite)
    row = _read(args)
    assert len(row["changes"]) == 2 and not row["held"]
    assert [c["side"] for c in row["changes"]] == (
        ["bottom", "top"] if horizontal else ["right", "left"]
    )
    assert {c["edge"]["center_px"] for c in row["changes"]} == {100.5}
    assert {c["edge"]["proof"]["flank"]["signed_offset_px"] for c in row["changes"]} == {
        -7 if opposite else 7
    }
    assert row["geometry"]["before"] == row["geometry"]["after"]


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(pair=True, different=True), "incomplete_or_conflicting_wall"),
        (dict(pair=True, conflict=True), "unconfirmed_assignment"),
        (dict(pair=True, crossed=True), "open_paper_conflict"),
        (dict(crowded=True), "increased_spill"),
        (dict(clipped=True), "unverified_declaration"),
        (dict(original_path=True), "contrary_original_evidence"),
        (dict(intent=False), "unconfirmed_assignment"),
    ],
)
def test_reject_conflicts_and_stale_open_cuts(options, reason):
    row = _read(_sample(**options))
    assert not row["changes"] and reason in row["review_reasons"]
    assert row["counts"]["screened"] == len(row["held"])
    assert row["geometry"] is row["invalidations"] is None


def test_confirmed_ordinary_edge_is_not_reconsidered():
    args = _sample(white=False)
    assert args[4]["regions"][0]["edges"]["left"]["weight_mask"]
    assert not rel.needs_assets(args[6])
    row = _read(args)
    assert not row["changes"] and not row["held"]
    assert rel.project({}, row, proposal_sha256=args[1]["proposal_sha256"]) is None


@pytest.mark.parametrize("event", ["prior", "more", "image", "vector", "text", "scope"])
def test_detached_inputs_are_errors(event):
    args = _sample()
    m, _, page, image, rules, _, more, vector = args
    if event == "prior":
        rules["regions"][0]["edges"]["left"]["coordinate_mask"] = True
    elif event == "more":
        more["regions"][0]["edges"]["left"]["proof"]["offset_px"] = 9
    elif event == "image":
        image[0, 0] = 0
    elif event == "vector":
        vector["owner"][0] = "bad"
    elif event == "text":
        page["ocr_lines"][0]["text"] = "Replacement"
    elif event == "scope":
        m["training_approved"] = True
    with pytest.raises(ValueError):
        _read(args)


def _token(spec, **items):
    return rel.masks.token(dict.fromkeys(spec) | items, spec)


def _payload(obs, zero=False):
    masks = rel.masks
    table = {
        name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
    }
    table["cargo"][0] = _token(masks.COLUMN, used=True, x_start=0.25)
    slots = [_token(masks.REGION) for _ in range(masks.REGION_COUNT)]
    slots[0] = _token(
        masks.REGION,
        orientation="horizontal",
        semantic_role="shipper",
        static_chrome_kind="caption_only",
        fill_style="none",
        caption_h_norm=0 if zero else 0.01,
        n_static_lines_bucket="0" if zero else "1",
        y1=0.2,
        border_top="none",
    )
    return masks.validate(
        dict(
            region_order=obs["geometry"]["order"].copy(),
            regions=slots,
            tables=table,
            conditioning=_token(masks.CONDITION, form_style="full_ruled"),
            page=_token(masks.PAGE, aspect_ratio=1.0),
        )
    )


@pytest.mark.parametrize("zero", [True, False])
def test_alternate_masks_dependent_groups_rechecks_fill_and_keeps_native_heights(zero):
    obs = _read(_sample(table=True))
    data = _payload(obs, zero)
    old = deepcopy(data)
    out = rel.project(data, obs, proposal_sha256=obs["proposal_sha256"])
    assert out is rel.masks.validate(out)
    assert data == old
    v = out["regions"][0]["values"]
    assert v["x1"] == 0.1005 and v["border_left"] == "thin" and v["border_top"] == "none"
    assert v["semantic_role"] == "shipper" and v["fill_style"] == "none"
    assert v["static_chrome_kind"] is None and out["conditioning"]["values"]["form_style"] is None
    assert v["caption_h_norm"] == (None if zero else 0.01)
    assert v["n_static_lines_bucket"] == (None if zero else "1")
    assert not any(out["tables"]["cargo"][0]["mask"].values())
    assert out["page"]["values"]["margin_left"] == 0.1005
    assert out["page"]["values"]["margin_top"] == 0.2
    assert out["page"]["values"]["margin_bottom"] is None
    assert out["page"]["values"]["default_border_weight"] is None
    assert rel.project(out, obs, proposal_sha256=obs["proposal_sha256"]) is None


def test_partial_margin_proof_and_other_corrections_never_overridden():
    obs = _read(_sample(pair=True))
    data = _payload(obs)
    row = rel.project(data, obs, proposal_sha256=obs["proposal_sha256"])
    assert not any(row["page"]["mask"][k] for k in rel.masks.MARGINS)
    data["regions"][1] = _token(rel.masks.REGION, x1=0.0935)
    assert rel.project(data, obs, proposal_sha256=obs["proposal_sha256"]) is None
    data["regions"][1] = _token(rel.masks.REGION, y1=0.201)
    assert rel.project(data, obs, proposal_sha256=obs["proposal_sha256"]) is None
    data = _payload(obs)
    data["region_order"].reverse()
    assert rel.project(data, obs, proposal_sha256=obs["proposal_sha256"]) is None
    obs["changes"][0]["edge"]["weight"] = "hairline"
    with pytest.raises(ValueError, match="Detached alternate"):
        rel.project(_payload(obs), obs, proposal_sha256=obs["proposal_sha256"])


def test_geometry_guard_preserves_existing_spill_amount_order_walls_and_intersections():
    _, p, page, *_ = _sample(pair=True)
    base = rel.gc.Baseline(page, p)
    original = base.rects.copy()

    def guard(i, slot, value, *, before=original):
        trial = before.copy()
        trial[i, slot] = value
        return rel._guard(base, before, trial)

    assert guard(0, 2, 95) == "increased_overlap"
    assert guard(0, 2, 90) == "lost_shared_wall"
    assert guard(1, 1, 199) == "changed_order"
    assert guard(1, 2, 90) == "invalid_geometry"
    # This line already spills. The spill count would hide a further loss.
    before = original.copy()
    before[1, 2] = 140.0
    assert guard(1, 2, 139, before=before) == "increased_spill"
    # The intersection area stays constant while the overlap fraction worsens.
    before[0, 2] = 103
    assert guard(0, 0, 21, before=before) == "increased_overlap"


def test_unassigned_foreign_detection_and_conflicting_wall_protect_existing_slots():
    args = _sample(pair=True)
    _, p, page, *_ = args
    base = rel.gc.Baseline(page, p)
    start = base.rects.copy()
    after = start.copy()
    after[0, 2] = after[1, 0] = 100.5
    assert rel._guard(base, start, after) is None
    base.boxes = np.vstack((base.boxes, [96.0, 225.0, 99.0, 236.0]))
    assert rel._guard(base, start, after) == "foreign_detection"
    row = _read(args)
    candidates = {
        (i, j): c["edge"] for i, j, c in ((0, 2, row["changes"][0]), (1, 0, row["changes"][1]))
    }
    assert rel._wall_conflicts(base, start, after, candidates) is None
    candidates[1, 0]["proof"]["directional"]["corroborated_pt"] = 2.0
    assert rel._wall_conflicts(base, start, after, candidates) == "conflicting_wall_evidence"
    candidates[1, 0]["proof"]["directional"]["status"] = "no_supported_rule"
    assert rel._wall_conflicts(base, start, after, candidates) == "contrary_neighbor"


def test_failed_reader_never_generates_a_geometry_or_permission():
    page, p, image, vector, wired = _case(failed=True)
    p["primitive_sha256"] = sha(encode(vector))
    _sign(p)
    m = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=0,
        pdf_id=page["pdf_id"],
        stage_status="reader_failed",
        annotation_lane="development",
        training_approved=False,
        proposal_sha256=p["proposal_sha256"],
        rules=ra.analyze(page, p, image, vector, wired),
        ink=None,
        allocation=None,
    )
    rules = vr.analyze(m, p, page)
    opens = oe.analyze(m, p, page, image)
    more = de.analyze(
        m, p, page, image, rules, opens, originals=SimpleNamespace(vec={address(m): vector})
    )
    row = rel.analyze(m, p, page, image, rules, opens, more, vector=vector)
    assert row["review_reasons"] == ["reader_failed"]
    assert row["geometry"] is None and not row["changes"]
    assert row["training_approved"] is row["reuse_approved"] is False
