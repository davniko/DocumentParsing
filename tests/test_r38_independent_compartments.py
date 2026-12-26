"""An empty parent slot plus independent wall centers must never imply a type."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_ml_projection import _independent
from test_r38_verified_rules import _case_row

from scripts.r38_refine import independent_compartments as ic
from scripts.r38_refine import later_components, masks
from scripts.r38_refine import ml_postflight_fields as fields
from scripts.r38_refine import ml_projection as projection
from scripts.r38_refine import ml_projection_audit as audit
from scripts.r38_supervision.store import encode, sha


def _blank(names):
    return masks.token(dict.fromkeys(names), names)


def _sample():
    m, p, page = _case_row()
    walls = ic.verified_rules.analyze(m, p, page)
    r = p["regions"][0]
    rid = r["id"]
    native = page["ocr_lines"][0]
    points = [[128, 225], [171, 225], [171, 250], [128, 250]]
    native.update(
        polygon_raw=points,
        box_raw=[128, 225, 171, 250],
        raw_box_corners_deskewed=points,
        box_deskewed=[128, 225, 171, 250],
    )
    original = dict(region_kind="ref_box", semantic_role="declared_value", orientation="horizontal")
    other = dict(original, region_kind="execution_box", peer=None, instance="primary")
    r.update(
        original,
        reader_id=rid,
        ownership_confidence_mask={"0": "proposed"},
        table_column_headers=[],
        static_line_ids=[0],
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        static_chrome_kind="caption_only",
        caption_placement="top_left",
        box_norm_raw_vlm=r["box_norm_canonical"],
    )
    p.update(
        transport="ocean",
        native_ref=dict(sha256=m["sha256"], page_index=m["page_index"], record_sha256="b" * 64),
        diagnostics=dict(nonblank_count=1, conflicting_native_ids=[]),
        stratum="extension",
        extent_audit=dict(polygon_spills=[], polygon_center_outside=[]),
    )
    p["pixel_audit"]["strict_spills"] = []
    q = dict(
        region_id=rid,
        status="disputed",
        canonical_mask="proposed",
        canonical_slot=0,
        first=original,
        second=other,
        first_same_role=[],
        second_same_role=[],
        reasons=["region_kind:disputed"],
        fields=dict(dict.fromkeys(original, "matched_proposal"), region_kind="disputed"),
    )
    span = dict(
        native_idx=0,
        first=dict(region_id=rid),
        second=dict(region_id=rid),
        placement_status="matched_proposal",
    )
    m.update(
        semantic=dict(
            refs=dict(call_id=2),
            regions=[q],
            spans=[span],
            page_role=dict(status="matched_proposal"),
        ),
        targeted=None,
        comparison_derivation=None,
    )
    base = ic.geometry_checks.Baseline(page, p)
    m["allocation"].update(before=base.summary(base.rects), after=base.summary(base.rects))
    atom = dict(
        native_idx=0, region_id=rid, layout_supported=True, reasons=[], basis="reread", kind="fixed"
    )
    owners = dict(spans=[atom], captions=[{}])
    style = dict(regions=[dict(proof=None)])
    screen = dict(boxes={rid: r["box_norm_canonical"]}, cardinality=dict(unresolved_instances=[]))
    o = dict(
        m,
        screen=screen,
        local=dict(owners=owners, rules=walls, fill=style, chrome=style),
        alternate=None,
    )
    row = dict(
        m,
        raster_sha256=page["raster_sha256"],
        role="F",
        native_record_sha256="b" * 64,
        review_call_id=2,
        attribute_call_id=None,
        source_decision="bill_measured",
        split="train",
        use="bill",
        route="review",
        annotation_holds=[],
        transfer_approved=False,
    )
    data = dict(
        region_order=[rid],
        regions=[_blank(masks.REGION) for _ in range(masks.REGION_COUNT)],
        page=_blank(masks.PAGE),
        conditioning=_blank(masks.CONDITION),
        tables={
            name: [_blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    item = dict(
        blockers=[],
        unknown_slots=[rid],
        independent_primaries=[],
        blocked_regions=[rid],
        reasons={rid: ["not_confirmed_primary", "unconfirmed_type"]},
        disputed_roles=[],
        disputed_kinds=[rid],
        page_objections=["multiple_compounds"],
    )
    trace = dict(proposal_sha256=p["proposal_sha256"], reasons={rid: [dict(reason="requested")]})
    proof = dict(
        cells=item,
        masked_role=True,
        erased=[rid],
        physical=[trace],
        alternate_sha256=None,
        erased_tracks=list(masks.TABLES),
        target_sha256=sha(encode(data)),
        tables=dict(blocked_regions=[], tracks={n: dict(region_ids=[]) for n in masks.TABLES}),
    )
    frame = SimpleNamespace(moved=set(), eligible=set(), boxes=deepcopy(screen["boxes"]))
    args = p, m, o, row, data, proof
    return SimpleNamespace(
        p=p,
        m=m,
        r=r,
        base=base,
        o=o,
        q=q,
        atom=atom,
        span=span,
        proof=proof,
        cells=item,
        frame=frame,
        row=row,
        page=page,
        data=data,
        rid=rid,
        trace=trace,
        call=lambda review=None: ic.analyze(*args, review, page, frame=frame),
    )


@pytest.fixture
def c():
    return _sample()


def _review(c):
    c.row["attribute_call_id"] = 3
    decision = dict(
        missing=[],
        has_freight_table=False,
        tables={
            name: dict(present=False, groups=[], region_id=None, line_ids=[])
            for name in masks.TABLES
        },
        regions=[
            dict(
                id=c.rid,
                basis="fixed",
                static_chrome_kind="caption_only",
                caption_placement="top_left",
                line_ids=[0],
            )
        ],
    )
    return dict(binding=c.row, errors=[], decisions=decision, call_id=3, training_approved=False)


@pytest.mark.parametrize("role", [False, True])
@pytest.mark.parametrize("issuer", [False, True])
def test_exactly_one_disputed_head_only(c, role, issuer):
    if role:
        c.q["second"].update(region_kind=c.r["region_kind"], semantic_role="other_ref_box")
        c.q["fields"].update(region_kind="matched_proposal", semantic_role="disputed")
        c.q["reasons"] = ["semantic_role:disputed"]
        c.cells.update(disputed_kinds=[], disputed_roles=[c.rid])
    if issuer:
        c.q["reasons"].append("issuer_specific")
        c.atom["kind"] = "issuer"
    prior = encode([c.p, c.m, c.o, c.proof, c.data])
    result = c.call()
    assert result == c.call() and set(result) == {c.rid}
    item = result[c.rid]
    assert item["source"] == "independent_geometry"
    assert item["coordinates"] == dict(zip(masks.XY, c.frame.boxes[c.rid], strict=True))
    assert item["evidence"]["prior_veto"] == "category_dispute"
    assert item["evidence"]["disputed_field"] == ("semantic_role" if role else "region_kind")
    assert item["evidence"]["walls"] == ["pdf_and_raster"] * 4
    assert b"Example" not in encode(result)
    assert prior == encode([c.p, c.m, c.o, c.proof, c.data])
    assert ic in projection.modules() and ic not in later_components.modules()


@pytest.mark.parametrize(
    "name",
    [
        "both",
        "role_drift",
        "kind_null",
        "kind_table",
        "role_core",
        "unknown",
        "primary",
        "peer",
        "same",
        "no_owner",
        "occurrence",
        "withdrawn",
        "mask",
        "ownership",
        "atom",
        "indirect",
        "reason",
        "atom_reason",
        "late",
        "missing",
        "extra",
        "table",
        "slot",
        "masked",
        "not_cover",
        "interacting",
        "exposed_unknown",
        "restricted",
        "sheet",
        "second",
        "linked",
        "incoming",
        "shared",
        "weak",
        "partial",
        "header",
        "targeted",
        "confirmed_elsewhere",
        "conflicting_native",
        "joint",
        "atom_missing",
        "foreign",
        "derived",
        "orientation",
        "raster",
        "nonlocalized",
        "heading",
        "disputed_placement",
        "changed",
    ],
)
def test_no_grant_when_ambiguous(c, name):
    if name == "both":
        c.q["second"]["semantic_role"] = "other_ref_box"
        c.q["fields"]["semantic_role"] = "disputed"
        c.cells["disputed_roles"] = [c.rid]
    if name == "role_drift":
        c.q["first"]["semantic_role"] = "other_ref_box"
    if name == "kind_null":
        c.q["second"]["region_kind"] = None
    if name == "kind_table":
        c.q["second"]["region_kind"] = "freight_table"
    if name == "role_core":
        c.q["second"]["semantic_role"] = "shipper"
    if name == "unknown":
        c.cells["unknown_slots"] = []
    if name == "primary":
        c.q["second"]["instance"] = "compound"
    if name == "peer":
        c.q["second"]["peer"] = "R02"
    if name == "same":
        c.q["second_same_role"] = ["R02"]
    if name == "no_owner":
        c.atom["layout_supported"] = False
    if name == "occurrence":
        c.o["screen"]["cardinality"]["unresolved_instances"] = [c.rid]
    if name == "withdrawn":
        c.cells["disputed_kinds"] = []
    if name == "mask":
        c.q["canonical_mask"] = "unresolved"
    if name == "ownership":
        c.r["ownership_confidence_mask"]["0"] = "unresolved"
    if name == "atom":
        c.atom["kind"] = "unresolved"
    if name == "indirect":
        c.atom["basis"] = "unknown"
    if name == "reason":
        c.q["reasons"].append("fixed_vs_variable")
    if name == "atom_reason":
        c.atom["reasons"].append("conflict")
    if name == "late":
        c.proof["function"] = {}
    if name == "missing":
        c.cells["page_objections"] = []
    if name == "extra":
        c.cells["reasons"][c.rid].append("compound")
    if name == "table":
        c.proof["tables"]["tracks"]["freight"]["region_ids"] = [c.rid]
    if name == "slot":
        c.q["canonical_slot"] = 2
    if name == "masked":
        c.proof["masked_role"] = False
    if name == "not_cover":
        c.p["role"] = "R"
    if name == "interacting":
        c.trace["reasons"][c.rid].append(dict(reason="alignment_changed"))
    if name == "exposed_unknown":
        c.cells["blockers"] = ["bad_inventory"]
    if name == "restricted":
        c.cells["localized_objections"] = ["issue"]
    if name == "sheet":
        c.p["page_index"] = 1
    if name == "second":
        c.q["second"] = None
    if name == "linked":
        c.o["local"]["fill"]["regions"][0]["proof"] = dict(distinct_group=[c.rid])
    if name == "incoming":
        c.o["local"]["owners"]["captions"][0]["incoming_disputes"] = [0]
    if name == "shared":
        c.o["local"]["rules"]["regions"][0]["edges"]["left"]["proof"]["shared_wall"] = {}
    if name == "weak":
        c.o["local"]["rules"]["regions"][0]["edges"]["right"]["status"] = "unresolved"
    if name == "partial":
        c.proof["maritime"] = {}
    if name == "header":
        c.r["table_column_headers"] = [[0]]
    if name == "targeted":
        c.m["targeted"] = {"revision": True}
    if name == "confirmed_elsewhere":
        c.cells["independent_primaries"] = [c.rid]
    if name == "conflicting_native":
        c.p["diagnostics"]["conflicting_native_ids"] = [0]
    if name == "joint":
        c.frame.moved.add(c.rid)
    if name == "atom_missing":
        c.o["local"]["owners"]["spans"] = []
    if name == "foreign":
        c.span["second"] = None
    if name == "derived":
        c.m["comparison_derivation"] = dict(
            reason="same_whole_line_abstained_twice", lines=[0], training_approved=False
        )
    if name == "orientation":
        c.q["second"]["orientation"] = "rotated"
    if name == "raster":
        c.p["reader_errors"] = ["invalid"]
    if name == "nonlocalized":
        c.cells["page_objections"].append("page_scope_unresolved")
    if name == "heading":
        c.r["static_chrome_kind"] = "freight_col_hdrs"
    if name == "disputed_placement":
        c.span["placement_status"] = "disputed"
    if name == "changed":
        c.m["allocation"]["allocation_px"][c.rid] = [1, 2, 3, 4]
    assert not c.call()


@pytest.mark.parametrize(
    "name",
    ["positive", "compound", "unknown", "missing", "entry", "contradiction", "track", "uncited"],
)
def test_attribute_observation_cannot_vote_away_a_defect(c, name):
    review = _review(c)
    decision = review["decisions"]
    item = decision["regions"][0]
    if name == "compound":
        item["basis"] = "compound"
    if name == "unknown":
        decision["missing"] = None
    if name == "missing":
        decision["missing"] = ["extra"]
    if name == "entry":
        item["basis"] = "dynamic"
    if name == "contradiction":
        item["caption_placement"] = "bottom_left"
    if name == "track":
        decision["tables"]["freight"]["line_ids"] = [0]
    if name == "uncited":
        item["line_ids"] = []
    assert bool(c.call(review)) == (name == "positive")


@pytest.mark.parametrize("failure", ["partner", "envelope", "snaps"])
def test_geometry_must_survive_erased_peers(c, monkeypatch, failure):
    if failure == "partner":
        monkeypatch.setattr(
            ic.local_isolation, "_dependencies", lambda *a: iter([("R02", c.rid, "changed_wall")])
        )
    if failure == "envelope":
        monkeypatch.setattr(ic.independent_boxes, "_isolated", lambda *a: False)
    if failure == "snaps":
        monkeypatch.setattr(ic.independent_boxes, "_snaps", lambda *a: None)
    assert not c.call()


@pytest.mark.parametrize(
    "failure",
    [
        "detached",
        "source",
        "placement",
        "page",
        "target",
        "authority",
        "native",
        "wall",
        "unmasked",
        "active",
        "table_claim",
    ],
)
def test_detached_provenance(c, failure):
    if failure == "detached":
        c.proof["target_sha256"] = "wrong"
    if failure == "source":
        c.m["semantic"]["refs"]["call_id"] = 9
    if failure == "placement":
        c.frame.boxes[c.rid][2] += 0.01
    if failure == "page":
        c.p["stratum"] = "exposed"
    if failure == "target":
        c.q["region_id"] = "R02"
    if failure == "authority":
        c.row["transfer_approved"] = True
    if failure == "native":
        c.p["native_ref"]["record_sha256"] = "wrong"
    if failure == "wall":
        c.o["local"]["rules"]["regions"][0]["edges"]["right"]["center_px"] += 1
    if failure == "unmasked":
        c.data["regions"][0]["values"]["semantic_role"] = "shipper"
    if failure == "active":
        c.data["regions"][0]["mask"]["x1"] = True
    if failure == "table_claim":
        c.data["tables"]["cargo"][0]["mask"]["used"] = True
    if failure in ("unmasked", "active", "table_claim"):
        c.proof["target_sha256"] = sha(encode(c.data))
    with pytest.raises(ValueError):
        c.call()


def _project(c):
    parent, extra, _, frame = _independent()
    event = c.call()[c.rid]
    event["coordinates"] = dict(zip(masks.XY, frame.boxes[c.rid], strict=True))
    extra["independent"] = {c.rid: event}
    return parent, extra, frame


def test_projector_and_auditor_forbid_contradictory_types(c):
    parent, extra, frame = _project(c)
    result = projection.project(parent, extra)
    audit.check_projection(parent, extra, result, frame)
    slot = result["targets"]["regions"][2]
    assert {h for h, v in slot["mask"].items() if v} == set(masks.XY)
    extra["independent_types"][c.rid] = dict(
        source="paired_role_kind",
        semantic_role="shipper",
        region_kind="party_box",
        reason="matched_native_title",
        evidence=dict(region_index=0, native_ids=[0], title_native_id=0),
    )
    with pytest.raises(ValueError, match="Cannot type"):
        projection.project(parent, extra)
    with pytest.raises(ValueError, match="Typed disputed"):
        audit.check_projection(parent, extra, result, frame)


@pytest.mark.parametrize(
    "failure",
    [
        "normal",
        "type",
        "reason",
        "wall",
        "snap",
        "dispute",
        "id",
        "actor",
        "veto",
        "other",
        "origin",
        "competing",
        "link",
        "role",
        "index",
        "attribute",
    ],
)
def test_postflight_requires_exact_local_veto(c, failure):
    e = dict(independent=c.call(), independent_types={})
    diag = dict(type_veto={c.rid: ["category_dispute"]})
    event = e["independent"][c.rid]
    ev = event["evidence"]
    if failure == "type":
        e["independent_types"][c.rid] = {}
    if failure == "reason":
        event["reason"] = "ordinary"
    if failure == "wall":
        ev["walls"].pop()
    if failure == "snap":
        ev["snapped_sides"] = ["not_side"]
    if failure == "dispute":
        ev["disputed_field"] = "semantic_role"
    if failure == "id":
        ev["native_ids"] = [False]
    if failure == "actor":
        c.proof["tables"]["blocked_regions"] = [c.rid]
    if failure == "veto":
        diag["type_veto"] = {}
    if failure == "other":
        ev["prior_veto"] = "alignment_changed"
    if failure == "origin":
        c.proof["physical"][0]["reasons"][c.rid] = []
    if failure == "competing":
        c.cells["reasons"][c.rid].append("compound")
    if failure == "link":
        c.proof["tables"]["tracks"]["container"]["region_ids"] = [c.rid]
    if failure == "role":
        c.proof["masked_role"] = False
    if failure == "index":
        ev["region_index"] = 1
    if failure == "attribute":
        ev["attribute_line_ids"] = [0]
    if failure == "normal":
        fields._compartments(c.row, c.proof, e, diag)
    else:
        with pytest.raises(ValueError):
            fields._compartments(c.row, c.proof, e, diag)
