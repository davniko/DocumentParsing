"""An A2 peer relationship cannot itself license a type or a partial group."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_distinct_groups import _readings
from test_r38_independent_compartments import _blank, _review
from test_r38_local_isolation import _scene

from scripts.r38_refine import (
    cardinality,
    component_scope,
    independent_distinct,
    masks,
    ml_postflight_fields,
    ml_projection,
    ml_projection_audit,
)
from scripts.r38_supervision.store import encode, sha


def _case(role, *, overlap=False, overhang=False):
    p, m, o, page = _scene(
        [[100, 100, 700 if overlap else 300, 300], [600, 100, 900, 300]],
        [[120, 130, 220, 180], [650, 130, 980 if overhang else 820, 170]],
    )
    p.update(
        transport="ocean",
        page_role="cover_bl",
        diagnostics=dict(nonblank_count=2, conflicting_native_ids=[]),
    )
    m.update(
        semantic=dict(refs=dict(call_id=2), page_role=dict(status="matched_proposal"), spans=[]),
        comparison_derivation=None,
        typography=dict(lines=[]),
        variation=dict(evidence=[]),
    )
    o.update(scope=dict(blocks=[], page_role="cover_bl"))
    owners = o["local"]["owners"] = dict(spans=[], captions=[])
    for i, r in enumerate(p["regions"]):
        rid = r["id"]
        r.update(
            semantic_role=role,
            region_kind="ref_box",
            static_chrome_kind="caption_only",
            caption_placement="top_left",
        )
        n = len(page["ocr_lines"][i]["text"])
        obs = dict(region_id=rid, kind="fixed", start=0, end=n)
        m["semantic"]["spans"].append(
            dict(
                start=0,
                end=n,
                first=dict(obs, mask="proposed"),
                second=obs,
                native_idx=i,
                ownership_status="matched_proposal",
                placement_status="matched_proposal",
                reasons=[],
            )
        )
        owners["spans"].append(
            dict(
                obs,
                native_idx=i,
                layout_supported=True,
                reasons=[],
                basis="reread",
                semantic_index=i,
            )
        )
        owners["captions"].append(
            dict(region_id=rid, orientation="horizontal", masks=dict(orientation=True))
        )
    _readings(m, p, o)
    row = dict(
        m,
        role="F",
        use="bill",
        split=p["split"],
        source_decision="bill_measured",
        raster_sha256=p["raster_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        route="review",
        annotation_holds=[],
        transfer_approved=False,
        review_call_id=2,
        attribute_call_id=None,
    )
    ids = ["R01", "R02"]
    data = dict(
        region_order=ids,
        regions=[_blank(masks.REGION) for _ in range(masks.REGION_COUNT)],
        page=_blank(masks.PAGE),
        conditioning=_blank(masks.CONDITION),
        tables={
            name: [_blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    cells = component_scope.isolate(
        p,
        m,
        o,
        dict(
            blockers=["multiple_compounds"],
            unknown_slots=[],
            blocked_regions=[],
            reasons={},
            disputed_kinds=[],
            disputed_roles=[],
        ),
    )
    assert cells["reasons"] == {"R02": ["not_confirmed_primary"]}
    reason = dict(
        proposal_sha256=p["proposal_sha256"],
        reasons={rid: [dict(reason="requested")] for rid in ids},
    )
    proof = dict(
        cells=cells,
        masked_role=True,
        erased=ids.copy(),
        physical=[reason],
        alternate_sha256=None,
        erased_tracks=list(masks.TABLES),
        target_sha256=sha(encode(data)),
        tables=dict(blocked_regions=[], tracks={n: dict(region_ids=[]) for n in masks.TABLES}),
    )
    frame = SimpleNamespace(moved=set(), eligible=set(), boxes=deepcopy(o["screen"]["boxes"]))
    return SimpleNamespace(
        p=p,
        m=m,
        o=o,
        page=page,
        frame=frame,
        proof=proof,
        data=data,
        cells=cells,
        row=row,
        rid=ids[0],
        q=m["semantic"]["regions"][1],
        owners=owners,
    )


@pytest.fixture(scope="module")
def observed():
    return _case("other_ref_box")


@pytest.fixture
def c(observed):
    return deepcopy(observed)


def _call(c, review=None):
    return independent_distinct.analyze(
        c.p, c.m, c.o, c.row, c.data, c.proof, review, c.page, frame=c.frame
    )


def _direct(c):
    review = _review(c)
    cells = review["decisions"]["regions"]
    cells.append(dict(cells[0], id="R02", line_ids=[1]))
    return review


def _extra(c, review=None):
    grants = _call(c, review)
    assert set(grants) == {"R01", "R02"}
    diag = dict(type_veto={rid: ["linked_distinct_group"] for rid in grants})
    extra = dict(
        controls={},
        font=None,
        columns=dict(starts=[], drawn=[], suffix=None),
        entry={},
        tint={},
        rotation={},
        freight=False,
        borders=dict(drawn={}, absent={}, diagnostics={}),
        boxes={},
        independent=grants,
        independent_types={},
    )
    return extra, diag


@pytest.mark.parametrize("role", ["other_ref_box", "signature"])
@pytest.mark.parametrize("reviewed", [True, False])
def test_complete_positive_assignment_only(role, reviewed):
    c = _case(role)
    review = _direct(c) if reviewed else None
    original = encode([c.p, c.m, c.o, c.data, c.row, c.proof, review])
    extra, diag = _extra(c, review)
    assert _call(c, review) == extra["independent"]
    assert b"LABEL" not in encode(extra)
    parent = dict(targets=c.data, drawn={}, bounds={})
    result = ml_projection.project(parent, extra)
    ml_projection_audit.check_projection(parent, extra, result, c.frame)
    ml_postflight_fields._compartments(c.row, c.proof, extra, diag)
    targets = result["targets"]
    for i, rid in enumerate(c.data["region_order"]):
        assert {k: v for k, v in targets["regions"][i]["values"].items() if v is not None} == dict(
            zip(masks.XY, c.frame.boxes[rid], strict=True)
        )
        assert not any(v is not None for v in result["border_present"][rid].values())
    assert (
        targets["conditioning"] == c.data["conditioning"] and targets["tables"] == c.data["tables"]
    )
    assert original == encode([c.p, c.m, c.o, c.data, c.row, c.proof, review])
    assert independent_distinct in ml_projection.modules()


@pytest.mark.parametrize(
    "event",
    [
        "held_edge",
        "moved",
        "other_page",
        "partial",
        "loose_primary",
        "track",
        "issue",
        "scope",
        "multiple",
        "unconfirmed",
        "targeted",
        "repeat",
        "multiple_primaries",
        "field",
        "appeal",
        "incoming",
        "unknown",
        "untied",
        "horizontal",
        "duplicate",
        "canonical",
        "owner",
        "heading",
        "disputed_line",
        "disputed_owner",
        "foreign_span",
        "missing_confidence",
        "variable",
        "link",
        "placement",
        "unsafe",
        "unsafe_peer",
        "alternate_rectangle",
        "edge_conflict",
        "unwitnessed",
        "all_tracks",
        "localized",
        "later",
        "type_resolution",
        "derivation",
        "physical",
        "core_role",
    ],
)
def test_one_gap_rejects_both_occurrences(c, event):
    p, m, o, cells = c.p, c.m, c.o, c.cells
    if event == "held_edge":
        o["alternate"] = dict(held=[dict(region_id="R02")], changes=[])
    if event == "moved":
        c.frame.moved.add("R01")
    if event == "other_page":
        p["page_index"] = 1
    if event == "partial":
        c.proof["erased"].remove("R02")
    if event == "loose_primary":
        cells["independent_primaries"] = []
    if event == "track":
        c.proof["tables"]["tracks"]["cargo"]["region_ids"].append("R02")
    if event == "issue":
        cells["page_objections"].append("unlocalized")
    if event == "scope":
        o["scope"]["blocks"].append("issue")
    if event == "multiple":
        cells["reasons"]["R02"].append("compound")
    if event == "unconfirmed":
        cells["unknown_slots"].append("R02")
    if event == "targeted":
        m["targeted"] = dict(regions=["R01"])
    if event == "repeat":
        c.q["second"]["instance"] = "repeat"
    if event == "multiple_primaries":
        c.q["second"].update(instance="primary", peer=None)
    if event == "field":
        c.q["second"]["region_kind"] = "execution_box"
    if event == "appeal":
        c.q["reasons"].append("issuer_specific")
    if event == "incoming":
        c.owners["captions"][1]["incoming_disputes"] = [0]
    if event == "unknown":
        c.q["fields"]["semantic_role"] = "unresolved"
    if event == "untied":
        c.q["first_same_role"] = []
    if event == "horizontal":
        p["regions"][1]["orientation"] = "rotated_ccw"
    if event == "duplicate":
        c.q["second_same_role"].append("R01")
    if event == "canonical":
        c.q["canonical_slot"] = 0
    if event == "owner":
        c.owners["spans"][0]["basis"] = "inferred"
    if event == "heading":
        p["regions"][1]["table_column_headers"] = [[1]]
    s = m["semantic"]["spans"][1]
    if event == "disputed_line":
        s["second"]["kind"] = "entry"
    if event == "disputed_owner":
        s["ownership_status"] = "disputed"
    if event == "foreign_span":
        s["second"]["region_id"] = "R01"
    if event == "missing_confidence":
        p["regions"][1]["ownership_confidence_mask"]["1"] = "unresolved"
    if event == "variable":
        s["reasons"].append("variable")
    if event == "link":
        c.q["second"]["peer"] = None
    if event == "placement":
        s["placement_status"] = "disputed"
    if event == "unsafe":
        p["diagnostics"]["conflicting_native_ids"].append(1)
    if event == "unsafe_peer":
        m["variation"]["evidence"].append(
            dict(native_idx=1, peer_group_counts={"ocr_disagreement": 1})
        )
    if event == "alternate_rectangle":
        m["rules"]["rectangles"].append(
            dict(native_centers=[1], all_pdf_corroborated=True, box_px=[610, 100, 900, 300])
        )
    if event == "edge_conflict":
        p["regions"][0]["edge_details"]["left"]["vector_conflict"] = True
    if event == "unwitnessed":
        m["rules"]["regions"][0]["edges"]["left"]["status"] = "multiple_bands"
    if event == "all_tracks":
        c.proof["erased_tracks"].pop()
    if event == "localized":
        cells["localized_objections"] = ["instance_fragment"]
    if event == "later":
        c.proof["function"] = {}
    if event == "type_resolution":
        cells["reasons"].clear()
    if event == "derivation":
        m["comparison_derivation"] = dict(lines=[1])
    if event == "physical":
        c.proof["physical"][0]["reasons"]["R02"].append(dict(reason="alignment_changed"))
    if event == "core_role":
        for q in m["semantic"]["regions"]:
            q["first"]["semantic_role"] = q["second"]["semantic_role"] = "shipper"
    o["screen"]["cardinality"] = cardinality.analyze(m["semantic"])
    assert not _call(c)


@pytest.mark.parametrize("event", ["overlap", "overhang"])
def test_disjoint_canonical_placements_required(event):
    c = _case("other_ref_box", **{event: True})
    assert not _call(c)


@pytest.mark.parametrize(
    "event",
    [
        "compound",
        "failed",
        "table",
        "foreign",
        "basis",
        "chrome",
        "missing",
        "uncertain",
        "fragment",
    ],
)
def test_attribute_challenges_survive(c, event):
    review = _direct(c)
    d = review["decisions"]
    second = d["regions"][1]
    if event == "compound":
        second["basis"] = "compound"
    if event == "failed":
        review.update(decisions=None, errors=["no_reading"])
    if event == "table":
        d["tables"]["freight"]["line_ids"] = [1]
    if event == "foreign":
        second["line_ids"] = [0]
    if event == "basis":
        second["basis"] = "entry_only"
    if event == "chrome":
        second["static_chrome_kind"] = "none"
    if event == "missing":
        d["missing"] = [{"line_ids": [0]}]
    if event == "uncertain":
        d["missing"] = None
    if event == "fragment":
        second["basis"] = "fragment"
    assert not _call(c, review)


@pytest.mark.parametrize(
    "event", ["address", "cardinality", "slot", "detached", "order", "rights", "blank"]
)
def test_detached_inputs_are_errors(c, event):
    if event == "address":
        c.page["source_page_index"] += 1
    if event == "cardinality":
        c.o["screen"]["cardinality"]["groups"][0]["first"].reverse()
    if event == "slot":
        c.data["regions"][1]["values"]["semantic_role"] = "other_ref_box"
        c.data["regions"][1]["mask"]["semantic_role"] = True
        c.proof["target_sha256"] = sha(encode(c.data))
    if event == "detached":
        c.proof["target_sha256"] = "0" * 64
    if event == "order":
        c.owners["captions"].reverse()
    if event == "rights":
        c.row["annotation_holds"].append("held")
    if event == "blank":
        c.owners["spans"][1]["start"] = 1
    with pytest.raises(ValueError):
        _call(c)


@pytest.mark.parametrize(
    "event",
    [
        "partial",
        "typed",
        "renamed",
        "link",
        "orphan",
        "review",
        "overlap",
        "bad_parent",
        "position",
        "veto",
        "wrong_anchor",
        "missing_attribute",
        "track",
    ],
)
def test_audit_catches_wire_counterfeits(c, event):
    extra, diag = _extra(c, _direct(c))
    grants = extra["independent"]
    witness = grants["R02"]["evidence"]
    parent = dict(targets=c.data, drawn={}, bounds={})
    if event == "partial":
        del grants["R02"]
    if event == "typed":
        result = ml_projection.project(parent, extra)
        extra["independent_types"]["R01"] = dict(source="paired_role_kind")
        with pytest.raises(ValueError):
            ml_projection.project(parent, extra)
        with pytest.raises(ValueError):
            ml_projection_audit.check_projection(parent, extra, result, c.frame)
    if event == "renamed":
        grants["R01"]["reason"] = "unknown"
    if event == "link":
        witness["prior_veto"] = "alignment_changed"
    if event == "orphan":
        witness["members"] = ["R02"]
    if event == "review":
        witness["review_call_id"] += 1
    if event == "overlap":
        witness.update(native_ids=[0], attribute_line_ids=[0])
    if event == "bad_parent":
        c.proof["cells"]["reasons"]["R02"].append("compound")
    if event == "position":
        witness["region_index"] = 0
    if event == "veto":
        diag["type_veto"].clear()
    if event == "wrong_anchor":
        witness["primary"] = "R02"
    if event == "missing_attribute":
        witness["attribute_line_ids"] = None
    if event == "track":
        c.proof["tables"]["tracks"]["freight"]["region_ids"] = ["R01"]
    with pytest.raises(ValueError):
        ml_postflight_fields._compartments(c.row, c.proof, extra, diag)
