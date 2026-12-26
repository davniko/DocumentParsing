"""Directional loss, proof scope and anti-duplication tests for allocation export."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_r38_local_targets import _assemble, _records

from scripts.r38_refine import allocation_release as out
from scripts.r38_refine import allocation_support as support
from scripts.r38_refine import certify, local_targets, masks
from scripts.r38_supervision.store import encode, sha


def _positive(good=True):
    return dict(accepted=good, reason="witness")


def test_only_single_witness_survives():
    f = NS(requested={("R02", "right"), ("R01", "left"), ("R02", "bottom"), ("R03", "top")})
    ruled = {k: _positive(k[1] in ("right", "top")) for k in f.requested}
    opened = {k: _positive(k[1] in ("left", "top")) for k in f.requested}
    pos, stats = out._positions(f, ruled, opened)
    assert [(p["source"], p["side"]) for p in pos] == [("open", "left"), ("ruled", "right")]
    assert stats == {"disputed_edge": 1, "ruled/witness": 4, "open/witness": 4}
    opened.pop(("R03", "top"))
    with pytest.raises(ValueError, match="Incomplete"):
        out._positions(f, ruled, opened)


def _parts():
    d = _assemble(_records())
    rid = d["region_order"][0]
    t = d["regions"][0]
    t["values"].update(x1=None, border_left=None, fill_style=None, semantic_role="shipper")
    t["mask"].update(x1=False, border_left=False, fill_style=False, semantic_role=True)
    t["values"].update(y1=None, border_top=None)
    t["mask"].update(y1=False, border_top=False)
    f = support.Frame(
        {rid: [0, 0.01, 0.8, 0.9]},
        frozenset([rid]),
        frozenset([(rid, "left")]),
        {rid: [0.1, 0.2, 0.3, 0.4]},
        frozenset(),
    )
    trace = dict(
        positions=[dict(id=rid, side="left", source="open", evidence=_positive())],
        controls=dict(doc_type=dict(value="SWB", evidence={"witness": 1}, reason="title")),
        fill=dict(regions=[dict(id=rid, mask=True, fill_style="none")]),
        tint=None,
        strokes=None,
        captions={},
        caption_veto={},
        drawn={},
        absence=dict(tables={t: dict(start=None) for t in masks.TABLES}, has_freight_table=None),
        freight=dict(mask_track=False, mask_presence=False, reason="outside_singleton"),
    )
    return masks.validate(d), rid, f, trace


def test_new_location_does_not_decide_a_rule_or_duplicate_a_bound():
    d, rid, f, proof = _parts()
    before = encode(d)
    m = out.merge(d, f, proof)
    assert encode(d) == before
    assert m["regions"][0]["values"]["x1"] == 0 and m["regions"][0]["mask"]["x1"]
    assert m["regions"][0]["values"]["border_left"] is None
    assert m["regions"][0]["values"]["fill_style"] == "none"
    assert m["conditioning"]["values"]["doc_type"] == "SWB"
    bounds = support.inequalities(m, f)
    assert "x1" not in bounds[rid] and bounds[rid]["y1"] == 0.2
    assert set(bounds) == {rid} and all(not m["regions"][0]["mask"][k] for k in bounds[rid])


@pytest.mark.parametrize(
    "event",
    [
        "erase",
        "repeat",
        "source",
        "missing",
        "move",
        "empty",
        "wrong_fill",
        "page",
        "veto",
        "evidence",
    ],
)
def test_bad_delta_fails(event):
    d, _rid, f, proof = _parts()
    p = proof["positions"][0]
    if event == "erase":
        d["regions"][0] = local_targets.blank(masks.REGION)
    if event == "repeat":
        proof["positions"].append(p)
    if event == "source":
        p["source"] = "proposal"
    if event == "missing":
        p["evidence"]["accepted"] = False
    if event == "move":
        p["side"] = "top"
    if event == "empty":
        proof["fill"]["regions"][0]["mask"] = False
    if event == "wrong_fill":
        proof["fill"]["regions"][0]["fill_style"] = "light_tint"
    if event == "page":
        proof["controls"]["page_role"] = proof["controls"]["doc_type"]
    if event == "veto":
        proof["freight"]["mask_presence"] = True
    if event == "evidence":
        proof["controls"]["doc_type"]["evidence"] = {}
    with pytest.raises(ValueError):
        out.merge(d, f, proof)


def test_centered_counterevidence_can_withdraw_only_the_claimed_left_alignment():
    d, rid, f, trace = _parts()
    t = d["regions"][0]
    t["values"]["caption_placement"] = "top_left"
    t["mask"]["caption_placement"] = True
    before = encode(d)
    trace["caption_veto"][rid] = dict(
        value="top_left", reason="conflict", evidence={"center": True}
    )
    new = out.merge(d, f, trace)["regions"][0]
    assert not new["mask"]["caption_placement"] and new["values"]["caption_placement"] is None
    assert encode(d) == before
    for wrong in ("none", "top_center"):
        t["values"]["caption_placement"] = wrong
        with pytest.raises(ValueError, match="withdrawal"):
            out.merge(d, f, trace)


def test_one_withdrawal_does_not_assert_empty_track_or_change_siblings():
    d, rid, f, trace = _parts()
    d["tables"]["freight"] = [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
    d["tables"]["freight"][0] = masks.token(
        dict(used=True, x_start=0.2, hdr_left_divider="none", body_left_divider="none"),
        masks.COLUMN,
    )
    out._add(d["conditioning"], "has_freight_table", True)
    trace["freight"].update(mask_track=True, mask_presence=True)
    m = out.merge(d, f, trace)
    assert m["conditioning"]["values"]["has_freight_table"] is None
    assert all(not any(t["mask"].values()) for t in m["tables"]["freight"])
    assert d["tables"]["freight"][0]["values"]["used"] is True
    assert d["tables"]["cargo"] == m["tables"]["cargo"]
    trace["controls"]["has_freight_table"] = dict(
        value=True, reason="present", evidence={"id": rid}
    )
    with pytest.raises(ValueError):
        out.merge(d, f, trace)


@pytest.mark.parametrize("final", [True, False])
def test_no_extra_permissions(final):
    row = dict.fromkeys(certify._ID, "key")
    d, _rid, f, proof = _parts()
    payload = out.package(row, proof, d, support.inequalities(d, f), final)
    assert payload["scope_sha256"] == sha(encode(proof))
    assert payload["field_supervision_approved"] is final
    assert payload["loss_weight"] == (1 if final else None)
    for k in (
        *certify._DENY,
        "training_approved",
        "packet_inheritance_approved",
        "inventory_approved",
    ):
        assert payload[k] is False


@pytest.mark.parametrize(
    "case",
    [
        "paired",
        "candidate",
        "disputed",
        "different",
        "compound",
        "unknown",
        "missing",
        "duplicate",
        "line",
    ],
)
def test_placement_matches_every_native_occurrence(case):
    a = NS(index=dict(R01=0, R02=1), own=[[7], []])
    rows = [dict(region_id=k, second=dict(instance="primary")) for k in a.index]
    atom = dict(
        native_idx=7,
        first=dict(region_id="R01"),
        second=dict(region_id="R01"),
        placement_status="matched_proposal",
    )
    m = dict(semantic=dict(regions=rows, spans=[atom]))
    if case == "candidate":
        atom.update(placement_status=case, second=None)
    if case == "disputed":
        atom["placement_status"] = case
    if case == "different":
        atom["second"]["region_id"] = "R02"
    if case == "compound":
        rows[0]["second"]["instance"] = case
    if case == "missing":
        rows[0]["second"] = None
    if case == "unknown":
        atom["first"]["region_id"] = "R03"
    if case == "duplicate":
        rows.append(rows[0])
    if case == "line":
        atom["native_idx"] = 5
    if case in ("unknown", "duplicate", "line"):
        with pytest.raises(ValueError):
            support._placements(m, a)
        return
    ok, dispute = support._placements(m, a)
    assert bool(ok.keys() - dispute) == (case == "paired")
    if case == "different":
        assert dispute == set(a.index)


@pytest.mark.parametrize("change", ["hash", "shape", "dtype", "pixel"])
def test_raster_frame(change):
    im = np.zeros((4, 3, 3), np.uint8)
    m = dict(rules=dict(deskewed_bgr_sha256=sha(memoryview(im))))
    p = dict(deskew_wh=[3, 4])
    support.bind_image(im, p, m)
    if change == "hash":
        m["rules"]["deskewed_bgr_sha256"] = "f" * 64
    if change == "shape":
        p["deskew_wh"].reverse()
    if change == "dtype":
        im = im.astype(np.uint16)
    if change == "pixel":
        im[0, 0, 1] = 1
    with pytest.raises(ValueError):
        support.bind_image(im, p, m)


@pytest.mark.parametrize("event", ["paired", "weight", "different", "erased", "detached"])
def test_drawn_only_on_positive_measured_side_without_class(event):
    d, rid, f, proof = _parts()
    d = out.merge(d, f, proof)
    edge = dict(
        status="paired_raster",
        weight=None,
        coordinate_mask=True,
        weight_mask=False,
        coordinate_norm=0.0,
        reasons=["physical_weight_unresolved"],
    )
    sides = {s: {"status": "unresolved"} for s in masks.SIDES}
    sides["left"] = edge
    observation = dict(local=dict(rules=dict(regions=[dict(id=rid, edges=sides)])))
    if event == "weight":
        out._add(d["regions"][0], "border_left", "hairline")
    if event == "different":
        edge["coordinate_norm"] = 0.01
    if event == "erased":
        f = support.Frame(f.boxes, frozenset(), frozenset(), {}, frozenset())
    if event == "detached":
        edge["coordinate_mask"] = False
    if event in ("different", "detached"):
        with pytest.raises(ValueError):
            support.drawn(d, f, observation, [])
    else:
        assert support.drawn(d, f, observation, []) == (
            {rid: {"left": "paired_raster"}} if event == "paired" else {}
        )


def test_drawn_allocation_compared_to_open():
    d, rid, f, proof = _parts()
    d = out.merge(d, f, proof)
    sides = {s: {"status": "unresolved"} for s in masks.SIDES}
    observation = dict(local=dict(rules=dict(regions=[dict(id=rid, edges=sides)])))
    assert support.drawn(d, f, observation, proof["positions"]) == {}
    proof["positions"][0]["source"] = "ruled"
    assert support.drawn(d, f, observation, proof["positions"]) == {rid: {"left": "ruled"}}


@pytest.mark.parametrize("start", [0, 2, 6])
def test_close_table_with_no_divider_or_position_inference(start):
    d, _, f, proof = _parts()
    slots = [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
    for j in range(start):
        out._add(slots[j], "used", True)
    d["tables"]["freight"] = slots
    proof["absence"]["tables"]["freight"]["start"] = start
    if start == 0:
        proof["absence"]["has_freight_table"] = False
    before = encode(d)
    m = out.merge(d, f, proof)
    assert before == encode(d)
    for i, c in enumerate(m["tables"]["freight"]):
        assert c["values"]["used"] is (i < start)
        assert c["values"]["x_start"] is None
        assert c["values"]["body_left_divider"] == (None if i < start else "[UNUSED]")
    assert m["conditioning"]["values"]["has_freight_table"] is (None if start else False)


@pytest.mark.parametrize("start", [True, -1, 7, 1, 0.0, "0"])
def test_unknown_does_not_close(start):
    d, _, f, proof = _parts()
    d["tables"]["container"] = [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
    proof["absence"]["tables"]["container"]["start"] = start
    with pytest.raises(ValueError):
        out.merge(d, f, proof)


def test_tint_stroke_and_placement_independent_from_ownership():
    d, rid, f, proof = _parts()
    proof.update(
        strokes=dict(regions=[dict(id=rid, side="left", weight="thin")]),
        fill=None,
        tint=dict(regions=[dict(id=rid, mask=True, fill_style="light_tint")]),
        captions={rid: dict(value="top_left", reason="caption", evidence={"proof": 1})},
    )
    proof["positions"][0]["source"] = "ruled"
    d["regions"][0]["values"]["caption_placement"] = None
    d["regions"][0]["mask"]["caption_placement"] = False
    v = out.merge(d, f, proof)["regions"][0]["values"]
    assert (v["fill_style"], v["border_left"], v["caption_placement"]) == (
        "light_tint",
        "thin",
        "top_left",
    )
    proof["fill"] = dict(regions=[dict(id=rid, mask=True, fill_style="none")])
    with pytest.raises(ValueError):
        out.merge(d, f, proof)
