"""An isolated freight extent can never authorize a heading, field or chart."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_attribute_tables import _review
from test_r38_independent_compartments import _blank

from scripts.r38_refine import (
    geometry_checks,
    independent_freight,
    masks,
    ml_postflight_fields,
    ml_projection,
    ml_projection_audit,
)
from scripts.r38_supervision.store import encode, sha


@pytest.fixture(scope="module")
def observed():
    (p, m, o, d, page), _ = _review(prior=True)
    p.update(
        transport="ocean",
        diagnostics=dict(nonblank_count=3, conflicting_native_ids=[]),
        extent_audit=dict(polygon_spills=[], polygon_center_outside=[]),
    )
    p["reader_evidence"]["has_freight_table"]["line_ids"] = [0, 1, 2]
    p["regions"][0].update(
        reader_id="R01", ownership_confidence_mask=dict.fromkeys(("0", "1", "2"), "proposed")
    )
    base = geometry_checks.Baseline(page, p)
    m["allocation"].update(before=base.summary(base.rects), after=base.summary(base.rects))
    m.update(comparison_derivation=None, typography=dict(lines=[]))
    sem = m["semantic"]
    sem["refs"]["call_id"] = 5
    sem["page_role"]["status"] = "matched_proposal"
    q = sem["regions"][0]
    q.update(
        canonical_slot=0,
        canonical_mask="proposed",
        status="matched_proposal",
        reasons=[],
        first_same_role=[],
        second_same_role=[],
        fields=dict.fromkeys(q["first"], "matched_proposal"),
    )
    for s, a in zip(sem["spans"], o["local"]["owners"]["spans"], strict=True):
        s.update(ownership_status="matched_proposal", placement_status="matched_proposal")
        s["first"]["mask"] = "proposed"
        a.update(basis="reread", reasons=[])
    for key in ("fill", "chrome"):
        o["local"][key] = dict(regions=[dict(proof=None)])
    r = p["regions"][0]
    o.update(
        screen=dict(boxes={"R01": r["box_norm_canonical"]}),
        scope=dict(blocks=[], page_role="cover_bl"),
        alternate=None,
    )
    row = dict(
        m,
        source_decision="bill_measured",
        role="F",
        use="bill",
        split=p["split"],
        annotation_holds=[],
        route="review",
        review_call_id=5,
        attribute_call_id=None,
        transfer_approved=False,
        raster_sha256=p["raster_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
    )
    data = dict(
        region_order=["R01"],
        page=_blank(masks.PAGE),
        conditioning=_blank(masks.CONDITION),
        regions=[_blank(masks.REGION) for _ in range(masks.REGION_COUNT)],
        tables={
            name: [_blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    cells = dict(
        blockers=[],
        page_objections=["compound_table_anchor"],
        reasons={"R01": ["dependent_role"]},
        unknown_slots=[],
        independent_primaries=[],
        blocked_regions=["R01"],
        disputed_roles=[],
        disputed_kinds=[],
    )
    track = dict(
        blocked=False,
        region_ids=["R01"],
        observation_status="supported_groups",
        source_reasons=[],
        source_warnings=[],
        diagnostics=[],
        repetitions=[],
        attribute_conflicts=[],
        header_geometry="single_header",
        observation_reasons=[],
        body_ids=[],
        header_candidates=[
            dict(region_id="R01", groups=deepcopy(r["table_column_headers"]), resolved=True)
        ],
        measurement_sha256=sha(encode(o["local"]["columns"]["tables"]["freight"])),
        attribute=None,
    )
    tables = dict(
        blocked_regions=[],
        blocked_tracks=[],
        tracks=dict(cargo=dict(region_ids=[]), container=dict(region_ids=[]), freight=track),
    )
    proof = dict(
        masked_role=True,
        erased_tracks=list(masks.TABLES),
        erased=["R01"],
        target_sha256=sha(encode(data)),
        alternate_sha256=None,
        cells=cells,
        tables=tables,
        physical=[
            dict(proposal_sha256=p["proposal_sha256"], reasons={"R01": [dict(reason="requested")]})
        ],
    )
    frame = SimpleNamespace(moved=set(), eligible=set(), boxes=deepcopy(o["screen"]["boxes"]))
    return SimpleNamespace(
        p=p,
        m=m,
        o=o,
        q=q,
        r=r,
        row=row,
        page=page,
        data=data,
        proof=proof,
        track=track,
        frame=frame,
        decision=d,
    )


@pytest.fixture
def c(observed):
    return deepcopy(observed)


def _call(c, review=None):
    return independent_freight.analyze(
        c.p, c.m, c.o, c.row, c.data, c.proof, review, c.page, frame=c.frame
    )


def _direct(c):
    c.row["attribute_call_id"] = 6
    for name in ("cargo", "container"):
        c.decision["tables"][name]["line_ids"] = []
    c.track["attribute"] = dict(region_id="R01", groups=c.r["table_column_headers"], present=True)
    return dict(binding=c.row, decisions=c.decision, training_approved=False, errors=[], call_id=6)


def _extra(c, review=None):
    grants = _call(c, review)
    assert set(grants) == {"R01"}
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
    return extra, dict(type_veto={"R01": ["dependent_freight"]})


@pytest.mark.parametrize("direct", [False, True])
def test_one_complete_multi_column_freight_region_only(c, direct):
    review = _direct(c) if direct else None
    original = encode([c.p, c.m, c.o, c.data, c.proof, c.row, review])
    extra, diag = _extra(c, review)
    parent = dict(targets=c.data, drawn={}, bounds={})
    result = ml_projection.project(parent, extra)
    ml_projection_audit.check_projection(parent, extra, result, c.frame)
    ml_postflight_fields._compartments(c.row, c.proof, extra, diag)
    assert original == encode([c.p, c.m, c.o, c.data, c.proof, c.row, review])
    assert _call(c, review) == extra["independent"]
    assert b"Label" not in encode(extra)
    targets = result["targets"]
    assert (
        targets["conditioning"] == c.data["conditioning"] and targets["tables"] == c.data["tables"]
    )
    assert {k: v for k, v in targets["regions"][0]["values"].items() if v is not None} == dict(
        zip(masks.XY, c.frame.boxes["R01"], strict=True)
    )
    assert not any(v is not None for v in result["border_present"]["R01"].values())
    assert independent_freight in ml_projection.modules()


@pytest.mark.parametrize(
    "event",
    [
        "first",
        "cited",
        "not_single",
        "other_objection",
        "linked",
        "support",
        "competing",
        "warning",
        "underived",
        "moved",
        "children",
        "kind",
        "compound",
        "chrome",
        "track",
        "instance",
        "incoming",
        "pressure",
        "unsafe",
        "indirect",
        "mask",
        "role",
        "physical",
        "counterclaim",
        "held",
        "foreign",
        "table",
        "group",
        "heading",
        "missing",
        "extra",
        "failed",
    ],
)
def test_keep_veto_on_unproven_component(c, event):
    proof, t, p = c.proof, c.track, c.p
    d = _direct(c)
    answer = c.decision["tables"]["freight"]
    if event == "first":
        p["has_freight_table"] = False
    if event == "cited":
        p["reader_evidence"]["has_freight_table"]["line_ids"] = [1]
    if event == "not_single":
        t["region_ids"].append("R02")
    if event == "other_objection":
        proof["cells"]["reasons"]["R01"].append("compound")
    if event == "linked":
        t["body_ids"] = ["R02"]
    if event == "support":
        t["observation_status"] = "disputed_groups"
    if event == "competing":
        t["attribute_conflicts"].append("defective_anchor")
    if event == "warning":
        t["source_warnings"].append("unknown_freight_columns")
    if event == "underived":
        c.m["comparison_derivation"] = dict(lines=[1])
    if event == "moved":
        c.frame.moved.add("R01")
    if event == "children":
        c.r["table_column_headers"] = [[0]]
    if event == "kind":
        c.q["first"]["region_kind"] = "execution_box"
    if event == "compound":
        c.q["second"]["instance"] = "compound"
    if event == "chrome":
        c.r["static_chrome_kind"] = "caption_only"
    if event == "track":
        proof["tables"]["blocked_tracks"].append("freight")
    if event == "instance":
        c.q["first_same_role"].append("R02")
    if event == "incoming":
        c.o["local"]["owners"]["captions"][0]["incoming_disputes"] = [0]
    if event == "pressure":
        proof["physical"][0]["reasons"]["R01"].append(dict(reason="alignment_changed"))
    if event == "unsafe":
        p["diagnostics"]["conflicting_native_ids"] = [0]
    if event == "indirect":
        c.o["local"]["owners"]["spans"][0]["basis"] = "inferred"
    if event == "mask":
        c.q["canonical_mask"] = "unresolved"
    if event == "role":
        p["role"] = "R"
    if event == "physical":
        c.r["edge_details"]["left"]["vector_conflict"] = True
    if event == "counterclaim":
        c.m["rules"]["rectangles"].append(
            dict(native_centers=[0, 1, 2], all_pdf_corroborated=True, box_px=[100, 105, 900, 650])
        )
    if event == "held":
        c.o["alternate"] = dict(held=[dict(region_id="R01")], changes=[])
    if event == "foreign":
        c.decision["tables"]["container"]["line_ids"] = [2]
    if event == "table":
        answer["headings"] = False
    if event == "group":
        answer["groups"].reverse()
    if event == "heading":
        c.decision["regions"][0]["line_ids"] = [1]
    if event == "missing":
        c.decision["missing"] = [dict(line_ids=[0])]
    if event == "extra":
        c.decision["regions"][0]["basis"] = "extra"
    if event == "failed":
        d.update(decisions=None, errors=["no_reading"])
    assert _call(c, d) == {}


@pytest.mark.parametrize(
    "event",
    [
        "holder",
        "proof",
        "measurement",
        "scope",
        "table",
        "group",
        "active",
        "title",
        "reference",
        "track",
        "condition",
    ],
)
def test_mismatched_freight_records_rejected(c, event):
    extra, diag = _extra(c, _direct(c))
    ev = extra["independent"]["R01"]["evidence"]
    if event == "holder":
        c.row["annotation_holds"].append("held")
        with pytest.raises(ValueError):
            _call(c, _direct(c))
        return
    if event == "proof":
        c.track["measurement_sha256"] = "0" * 64
        with pytest.raises(ValueError):
            _call(c, _direct(c))
        return
    if event == "measurement":
        ev["measurement_sha256"] = "0" * 64
    if event == "scope":
        c.proof["cells"]["reasons"]["R01"].append("disputed")
    if event == "table":
        c.track["attribute"]["groups"] = []
    if event == "group":
        ev["heading_ids"].pop()
    if event == "active":
        c.track["blocked"] = True
    if event == "title":
        parent = dict(targets=c.data, drawn={}, bounds={})
        before = ml_projection.project(parent, extra)
        extra["independent_types"]["R01"] = dict(source="paired_role_kind")
        with pytest.raises(ValueError):
            ml_projection.project(parent, extra)
        with pytest.raises(ValueError):
            ml_projection_audit.check_projection(parent, extra, before, c.frame)
    if event == "reference":
        ev["attribute_line_ids"] = [77]
    if event == "track":
        extra["freight"] = True
    if event == "condition":
        extra["controls"]["doc_type"] = dict(value="SWB")
    with pytest.raises(ValueError):
        ml_postflight_fields._compartments(c.row, c.proof, extra, diag)
