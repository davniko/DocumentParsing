"""Private-data-free checks on positive-only rule evidence and relative proof paths."""

import json
from copy import deepcopy

import pytest
from test_r38_rule_audit import _case, _sign

from scripts.r38_refine import rule_audit
from scripts.r38_refine import verified_rules as vr
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import encode, sha


def _case_row(*, disposition="development", failed=False, raster=False, hairline=False):
    page, p, image, vector, wired = _case(disposition=disposition, failed=failed, raster=raster)
    if hairline:
        vector["objects"][0]["stroke_width"] = 0
    if not failed:
        index = Corroboration(page, vector, None)
        region = p["regions"][0]
        for j, side in enumerate(vr._SIDES):
            detail = region["edge_details"][side]
            x = region["box_norm_canonical"][j] * 1000
            detail.update(
                status="observed",
                weight="hairline",
                width_px=1,
                canonical_px=x,
                measured_px=x,
                support_px=190,
            )
            index.compare_rule(j % 2, detail)
        region["borders"] = {s: d["weight"] for s, d in region["edge_details"].items()}
        header = deepcopy(region["edge_details"]["left"])
        header.pop("canonical_px")
        header.update(span_px=[215, 255], support_px=40)
        body = dict(status="no_supported_rule", weight="none")
        p["cargo_columns"] = [
            dict(k=0, x_start=0.01, hdr_left_divider="none", body_left_divider="none"),
            dict(k=1, x_start=0.1005, hdr_left_divider=header["weight"], body_left_divider="none"),
        ]
        p["pixel_audit"]["table_evidence"] = dict(
            cargo=[dict(k=1, header=header, body=body)], container=[], freight=[]
        )
        p["container_columns"] = []
        p["freight_columns"] = None
        p["masks"] = dict(
            cargo_columns=["proposed"] * 2 + ["unused"] * 5,
            container_columns=["unused"] * 7,
            freight_columns=["unresolved"] * 7,
        )
        _sign(p)
    rules = rule_audit.analyze(page, p, image, vector, wired)
    ink = allocation = None
    if not failed:
        ink = dict(
            training_approved=False,
            proposal_sha256=p["proposal_sha256"],
            deskewed_bgr_sha256=rules["deskewed_bgr_sha256"],
        )
        allocation = dict(
            proposal_sha256=p["proposal_sha256"],
            training_approved=False,
            scope="conditional_allocation_only",
            physical_strokes_changed=False,
            writable_area_claimed=False,
            ink_sha256=sha(encode(ink)),
            changes=[],
            allocation_px={},
            after=dict(substantial_overlap_pairs=[], polygon_center_outside=[]),
        )
    row = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=page["page_index"],
        pdf_id=page["pdf_id"],
        stage_status=p["stage_status"],
        proposal_sha256=p["proposal_sha256"],
        annotation_lane=vr._LANES[disposition],
        training_approved=False,
        rules=rules,
        ink=ink,
        allocation=allocation,
    )
    return row, p, page


@pytest.mark.parametrize("lane", ["development", "boundary_review", "sparse_review"])
def test_corroborated_sides_are_replayable_without_source_mutation(lane):
    row, p, page = _case_row(disposition=lane)
    before = encode([row, p, page])
    v = vr.analyze(row, p, page)
    assert before == encode([row, p, page])
    assert json.loads(encode(v)) == v == vr.analyze(row, p, page)
    assert v["training_approved"] is v["reuse_approved"] is False
    (r,) = v["regions"]
    assert v["counts"]["region/pdf_and_raster"] == 4
    left = r["edges"]["left"]
    assert left["mask"] and left["coordinate_mask"] and left["weight_mask"]
    assert left["center_px"] == 100.5 and left["coordinate_norm"] == 0.1005
    assert left["weight"] == "thin" and left["width_pt"] == 1.0 and not left["device_hairline"]
    assert left["proof"]["witness_index"] == left["proof"]["vector_match_index"] == 0
    assert r["dimensions"]["width"] == dict(
        mask=True, status="stroke_centers", size_px=200, size_norm=0.2
    )
    assert "semantic_role" not in r and "owner" not in v["rectangles"][0]


def test_device_hairline_is_not_an_absent_line():
    row, p, page = _case_row(hairline=True)
    e = vr.analyze(row, p, page)["regions"][0]["edges"]["bottom"]
    assert e["device_hairline"] and e["width_pt"] == 0 and e["weight"] == "hairline"


def test_raster_only_observation_measures_position_but_never_physical_weight():
    row, p, page = _case_row(raster=True)
    result = vr.analyze(row, p, page)
    e = result["regions"][0]["edges"]["right"]
    assert e["status"] == "paired_raster" and e["coordinate_mask"]
    assert e["weight"] is e["width_pt"] is e["device_hairline"] is None
    assert (
        not e["weight_mask"] and e["proof"]["band_width_px"] == e["proof"]["source_width_px"] == 1
    )
    assert result["counts"]["rectangle/unresolved"] == 4
    assert not result["rectangles"][0]["dimensions"]["width"]["mask"]


@pytest.mark.parametrize("raster", [True, False])
def test_failure_never_invents_regions_or_empty_tracks(raster):
    v = vr.analyze(*_case_row(failed=True, raster=raster))
    assert v["regions"] is v["tables"] is None
    assert v["review_reasons"] == ["reader_failed"]
    assert v["rectangles"][0]["edges"]["left"]["weight_mask"] is (not raster)


@pytest.mark.parametrize(
    "change", ["digest", "permission", "lane", "ink", "region", "binding", "span", "frame"]
)
def test_reject_detached_or_restricted_inputs(change):
    row, p, page = _case_row()
    if change == "digest":
        p["regions"][0]["id"] = "new"
    elif change == "permission":
        row["rules"]["training_approved"] = True
    elif change == "lane":
        row["annotation_lane"] = "known_form"
    elif change == "ink":
        row["ink"]["lines"] = []
    elif change == "region":
        row["rules"]["regions"][0]["id"] = "wrong"
    elif change == "binding":
        row["page_index"] = page["page_index"]
    elif change == "span":
        row["rules"]["regions"][0]["edges"]["top"]["span_px"][0] += 1
    else:
        page["deskew_wh"][0] += 1
    with pytest.raises(ValueError, match="Detached"):
        vr.analyze(row, p, page)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("position", "position_conflict"),
        ("id", "declaration_disagreement"),
        ("width", "raster_width_conflict"),
        ("faint", "weak_directional_support"),
        ("multiple", "multiple_declarations"),
        ("missing", "unconfirmed_declaration"),
        ("displaced", "displaced"),
        ("dashed", "discontinuous_or_conflicting_declaration"),
    ],
)
def test_conflicts_abstain_without_fabricating_open_sides(change, reason):
    row, p, _ = _case_row()
    b = row["rules"]["regions"][0]["edges"]["left"]
    e = p["regions"][0]["edge_details"]["left"]
    if change == "position":
        b["paths"][0]["center_px"] += 1.01
    elif change == "id":
        b["paths"][0]["witnesses"][0]["object_id"] = [99]
    elif change == "width":
        e["width_px"] = 4
    elif change == "faint":
        e["support_px"] = 151
    elif change == "multiple":
        b["pdf_status"] = "multiple_declarations"
    elif change == "missing":
        b.update(paths=[], pdf_status="no_matching_declaration")
        e["vector_matches"][0]["offset_px"] = 1.01
    elif change == "displaced":
        b["pdf_status"] = "displaced"
    else:
        e["weight"] = "dashed"
    result = vr._positive(b, {}, 1000, e["canonical_px"], e)
    assert not result["mask"] and not result["weight_mask"] and reason in result["reasons"]
    assert result["weight"] is result["coordinate_norm"] is None


def test_short_or_clipped_path_can_only_veto_paired_raster_position_and_never_grants_weight():
    row, p, _ = _case_row()
    b = row["rules"]["regions"][0]["edges"]["left"]
    b.update(paths=[], pdf_status="no_matching_declaration")
    e = p["regions"][0]["edge_details"]["left"]
    e["vector_matches"][0]["clipped"] = True
    result = vr._positive(b, {}, 1000, e["canonical_px"], e)
    assert result["coordinate_mask"] and not result["weight_mask"]
    assert result["status"] == "paired_raster" and result["width_pt"] is None
    e["vector_matches"].append(dict(e["vector_matches"][0], offset_px=0.1))
    result = vr._positive(b, {}, 1000, e["canonical_px"], e)
    assert not result["mask"] and "competing_declarations" in result["reasons"]


def test_explicit_abstention_on_contrary_dark_band_or_competing_opposite_side():
    row, p, page = _case_row()
    b = row["rules"]["regions"][0]["edges"]["left"]
    contrary = vr._positive(b, {}, 1000, None, dict(status="no_supported_rule"))
    assert not contrary["mask"] and "contrary_rule_evidence" in contrary["reasons"]
    row["rules"]["regions"][0]["dimensions"]["width"]["status"] = "crossed_or_coincident"
    r = vr.analyze(row, p, page)["regions"][0]
    assert not r["dimensions"]["width"]["mask"] and r["dimensions"]["height"]["mask"]
    for side in ("left", "right"):
        assert not r["edges"][side]["mask"] and not r["edges"][side]["weight_mask"]


def test_table_start_is_not_a_physical_rule_and_header_does_not_transfer_to_body():
    row, p, page = _case_row()
    tables = vr.analyze(row, p, page)["tables"]
    first, second = tables["cargo"]["tracks"]
    assert first["x_start"] is None and not first["x_start_mask"]
    assert second["x_start"] == 0.1005 and second["x_start_mask"]
    assert second["header"]["weight_mask"] and not second["body"]["weight_mask"]
    assert second["body"]["weight"] is None
    assert tables["container"]["tracks"] == [] and tables["freight"]["tracks"] is None
    assert tables["freight"]["source_slots"] == ["unresolved"] * 7


def test_short_tick_cannot_borrow_coverage_and_conflicting_track_masks_x():
    row, p, _ = _case_row()
    vertical = list(vr._vertical(row["rules"]))
    for b, _ in vertical:
        b["peak_samples"] -= 10
    track = vr._table(p, "cargo", vertical, 1000)["tracks"][1]
    assert track["header"]["reasons"] == ["no_local_vertical_band"] and not track["x_start_mask"]
    for b, _ in vertical:
        b["peak_samples"] += 10
    p["cargo_columns"][1]["x_start"] = 0.103
    track = vr._table(p, "cargo", vertical, 1000)["tracks"][1]
    assert track["reasons"] == ["track_position_conflict"] and track["header"]["mask"]
    p["masks"]["cargo_columns"][1] = "unresolved"
    assert not vr._table(p, "cargo", vertical, 1000)["tracks"][1]["x_start_mask"]


def _cut_case():
    regions, audits, boxes, changes = [], [], {}, []
    for rid, side, original in (("T", "bottom", 210), ("L", "top", 190), ("R", "top", 190)):
        box = {"T": [0, 0, 500, 210], "L": [0, 190, 250, 300], "R": [250, 190, 500, 300]}[rid]
        regions.append(
            dict(
                id=rid,
                box_norm_canonical=[x / 1000 for x in box],
                edge_details={side: dict(status="no_supported_rule")},
                orientation="horizontal",
                region_kind="field",
                semantic_role="name",
                ownership_confidence_mask={"0": "proposed"},
                borders={side: "none"},
                vlm_borders={side: False},
            )
        )
        audits.append(dict(edges={side: dict(status="weak_or_open", paths=[])}))
        slot = dict(region_id=rid, side=side, original_px=original)
        if rid == "T":
            top = slot
        else:
            changes.append(dict(kind="separate_on_paper", sides=[top, slot], cut_px=200))
        box[vr._SIDES.index(side)] = 200
        boxes[rid] = box
    return dict(
        rules=dict(regions=audits), allocation=dict(changes=changes, allocation_px=boxes)
    ), dict(regions=regions)


def test_connected_open_cut_all_or_nothing_even_when_one_side_faces_two():
    row, p = _cut_case()
    cuts = vr._cuts(row, p, [1000, 1000])
    assert len(cuts) == 3 and all(c == ([0, 1], 200, True) for c in cuts.values())
    row["rules"]["regions"][2]["edges"]["top"]["status"] = "dark_band"
    assert all(not c[2] for c in vr._cuts(row, p, [1000, 1000]).values())
    row["allocation"]["allocation_px"]["R"][3] = 200
    with pytest.raises(ValueError, match="collapsed"):
        vr._cuts(row, p, [1000, 1000])
