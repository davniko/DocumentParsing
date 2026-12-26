"""An explicitly cited payment field can be independent of a withheld table."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
from test_r38_secondary_cells import _physical

from scripts.r38_refine import (
    absence_context as context,
)
from scripts.r38_refine import (
    attribute_tables,
    local_isolation,
    masks,
    recheck,
)
from scripts.r38_refine import (
    local_certificate_audit as audit,
)
from scripts.r38_refine import (
    local_decision as writer,
)
from scripts.r38_supervision.store import PARENT, address, encode, sha


def _case():
    # R01 is a payment field. R02 has the same initial label but the
    # cell reader sees it as a possible freight table. R03 is unrelated.
    first = ("freight_payable", "freight_payable", "signature")
    second = ("freight_payable", "freight_charges", "signature")
    ids = ("R01", "R02", "R03")
    src = dict(sha256="a" * 64, page_index=0)
    binding = dict(**src, selection=PARENT, proposal_sha256="b" * 64, raster="c" * 64)
    key = address(src)
    regions = []
    compared = []
    spans = []
    atoms = []
    direct = []
    for i, rid in enumerate(ids):
        a, b = 2 * i, 2 * i + 1
        zone = dict(semantic_role=first[i], region_kind="ref_box")
        regions.append(
            dict(
                **zone,
                id=rid,
                static_chrome_kind="caption_only",
                static_line_ids=[a],
                clerk_line_ids=[b],
                mixed_line_ids=[],
                unresolved_line_ids=[],
                ownership_confidence_mask={str(a): "proposed", str(b): "proposed"},
                table_column_headers=[],
                table_columns_resolved=True,
            )
        )
        compared.append(
            dict(
                region_id=rid,
                first=zone,
                second=dict(zone, semantic_role=second[i], instance="primary", peer=None),
                reasons=["first_duplicate_singleton"] if i < 2 else [],
                fields=dict.fromkeys(zone, "matched_proposal"),
                canonical_mask="proposed",
            )
        )
        for j in (a, b):
            owner = dict(region_id=rid)
            spans.append(
                dict(
                    native_idx=j,
                    first=owner,
                    second=owner.copy(),
                    ownership_status="matched_proposal",
                    placement_status="matched_proposal",
                )
            )
            atoms.append(
                dict(
                    native_idx=j,
                    **owner,
                    kind="entry" if j == b else "fixed",
                    reasons=[],
                    layout_supported=True,
                )
            )
        direct.append(
            dict(id=rid, line_ids=[a, b], basis="mixed", static_chrome_kind="caption_only")
        )
    prior = dict(
        binding=dict(binding, task=recheck.TASK),
        call_id=100,
        status="answered",
        errors=[],
        training_approved=False,
        decisions=dict(regions=[dict(r["second"], id=r["region_id"]) for r in compared]),
    )
    refs = dict(**src, arm="development", call_id=100, review_sha256=sha(encode(prior)))
    m = dict(
        **src,
        semantic=dict(
            regions=compared, spans=spans, refs=refs, page_role=dict(status="matched_proposal")
        ),
        targeted=None,
        typography=dict(lines=[]),
        variation=dict(evidence=[]),
        allocation=dict(after=dict(substantial_overlap_pairs=[], polygon_center_outside=[])),
    )
    p = dict(
        regions=regions,
        role="F",
        page_role="cover_bl",
        transport="ocean",
        stratum="development",
        proposal_sha256=binding["proposal_sha256"],
        raster_sha256=binding["raster"],
        has_freight_table=False,
        freight_columns=[],
        diagnostics=dict(nonblank_count=6, conflicting_native_ids=[]),
        masks=dict(
            controls=dict(has_freight_table="proposed"),
            freight_columns=["unused"] * masks.TRACK_COUNT,
        ),
        pixel_audit=dict(internal_header_rules={}),
        reader_evidence=dict(dict.fromkeys(masks.CONDITION), has_freight_table=dict(line_ids=[0])),
    )
    for name in ("cargo", "container"):
        p[name + "_columns"] = []
        p["masks"][name + "_columns"] = ["unused"] * masks.TRACK_COUNT
    table = dict(status="proposed_empty", header_id=None, body_id=None)
    o = dict(
        **src,
        scope=dict(blocks=[], page_role="cover_bl"),
        annotation_lane="development",
        local=dict(
            columns=dict(tables={t: table.copy() for t in masks.TABLES}),
            owners=dict(captions=[dict(region_id=r) for r in ids], spans=atoms),
            controls=dict(evidence=dict(page_role=dict(local_ids=[]), doc_type=dict(line_ids=[]))),
        ),
    )
    d = dict(
        regions=direct,
        doc_ids=[],
        carrier_ids=[],
        missing=[],
        tables={
            t: dict(
                groups=[],
                present=False,
                headings=False,
                region_id=None,
                line_ids=[0] if t == "freight" else [4],
            )
            for t in masks.TABLES
        },
    )
    review = dict(
        binding=dict(binding, task=recheck.ATTRIBUTE_TASK),
        status="answered",
        call_id=101,
        training_approved=False,
        errors=[],
        decisions=d,
    )
    row = dict(
        **src,
        measurement=dict(sha256=sha(encode(m))),
        observation=dict(sha256=sha(encode(o))),
        proposal_sha256=p["proposal_sha256"],
        raster_sha256=p["raster_sha256"],
        review_call_id=100,
        attribute_call_id=101,
        annotation_holds=[],
        route="review",
        source_decision="bill_measured",
        annotation_lane="development",
        training_approved=False,
    )
    cells = dict(
        page_objections=["compound_table_anchor"],
        blockers=[],
        blocked_regions=["R02"],
        independent_primaries=["R01", "R03"],
        unknown_slots=[],
        disputed_roles=["R02"],
        disputed_kinds=[],
    )
    tables = dict(
        tracks={
            name: dict(
                region_ids=["R02"] if name == "freight" else [],
                source_reasons=[],
                source_warnings=[],
                attribute_conflicts=[],
                measured_fields=0,
                observation_status="proposed_empty",
            )
            for name in masks.TABLES
        },
        attribute_sha256=sha(encode(review)),
        blocked_regions=[],
        blocked_tracks=[],
        withheld_conditioning=[],
    )
    proof = dict(cells=cells, tables=tables)
    sources = NS(checks={key: prior}, attributes={key: review})
    lost = {"R01", "R02"}
    return p, m, o, row, {}, proof, lost, review, sources, [_physical(p, m, o, {}, lost)]


@pytest.fixture
def case(monkeypatch):
    # Synthetic observations exercise real review bindings, link indexing
    # and both closures. Raster and PDF geometry are replayed separately.
    monkeypatch.setattr(attribute_tables, "_bind", lambda *a: {})
    monkeypatch.setattr(local_isolation, "isolate", _physical)
    return _case()


def test_writer_and_audit_keep_all_other_exclusions(case):
    p, m, o, _row, page, proof, lost, review, _sources, steps = case
    decision = review["decisions"]
    old = writer.isolate(p, m, o, page, proof["cells"], proof["tables"], decision, False)
    prior = audit._closure(p, m, o, page, proof, decision, joint=False)
    assert old == prior == (lost, {"freight"}, False, steps)
    readback = deepcopy(case)
    before = deepcopy(proof)
    assert context.after(*case) == audit._payment_context(*readback) == {"R02"}
    assert proof == readback[5]
    assert lost == {"R01", "R02"}
    receipt = proof.pop("absence_context")
    assert proof == before
    assert receipt["region_id"] == "R01"
    assert receipt["native_ids"] == [0, 1] and receipt["context_ids"] == [0]
    assert receipt["prior"] == ["R01", "R02"]
    assert receipt["erased_anchors"] == ["R02"]
    assert receipt["physical"]["blocked_regions"] == ["R02"]


def _refresh(case):
    _, m, o, row, _, proof, _, review, *_ = case
    row["measurement"]["sha256"] = sha(encode(m))
    row["observation"]["sha256"] = sha(encode(o))
    proof["tables"]["attribute_sha256"] = sha(encode(review))


@pytest.mark.parametrize(
    "event",
    [
        "positive",
        "unknown",
        "headings",
        "groups",
        "nonempty",
        "measured",
        "warning",
        "source",
        "presence",
        "actor",
        "anchor_alive",
        "peer",
        "moved",
        "competing",
        "other_table",
        "other_assignment",
        "misread",
        "ownership",
        "atom",
        "conflict",
        "incoming",
        "prior_veto",
        "foreign_role",
        "core",
        "unconfirmed",
        "fragment",
        "same_track",
        "other_objection",
        "other_loss",
        "unknown_slot",
        "not_isolated",
        "role",
        "alternate_joint",
        "missing",
        "not_full",
        "caption",
        "incomplete",
        "unresolved",
        "no_entry",
        "all_lost",
        "inactive",
        "approval_lane",
        "exposed",
    ],
)
def test_unresolved_or_direct_dependency_remains_erased(case, event):
    p, m, o, _row, _, proof, lost, review, _sources, steps = case
    d = review["decisions"]
    t = d["tables"]["freight"]
    q = m["semantic"]["regions"][0]
    src = o["local"]["columns"]["tables"]["freight"]
    track = proof["tables"]["tracks"]["freight"]
    if event == "positive":
        t["present"] = True
    elif event == "unknown":
        t["present"] = None
    elif event == "headings":
        t["headings"] = True
    elif event == "groups":
        t["groups"] = [[0]]
    elif event == "nonempty":
        p["freight_columns"] = [True]
    elif event == "measured":
        track["measured_fields"] = 1
    elif event == "warning":
        track["source_warnings"] = ["unclear"]
    elif event == "source":
        src["body_id"] = "R02"
    elif event == "presence":
        p["has_freight_table"] = True
    elif event == "actor":
        t["region_id"] = "R01"
    elif event == "anchor_alive":
        lost.remove("R02")
    elif event == "peer":
        m["semantic"]["regions"][1]["second"]["peer"] = "R01"
    elif event == "moved":
        m["semantic"]["spans"][1]["second"]["region_id"] = "R03"
    elif event == "competing":
        d["regions"][1]["line_ids"].append(1)
    elif event == "other_table":
        d["tables"]["cargo"]["line_ids"].append(0)
    elif event == "other_assignment":
        d["tables"]["cargo"]["region_id"] = "R01"
    elif event == "misread":
        p["diagnostics"]["conflicting_native_ids"] = [1]
    elif event == "ownership":
        m["semantic"]["spans"][1]["ownership_status"] = "disputed"
    elif event == "atom":
        o["local"]["owners"]["spans"][0]["kind"] = "entry"
    elif event == "conflict":
        track["attribute_conflicts"] = ["presence_disagreement"]
    elif event == "incoming":
        o["local"]["owners"]["captions"][0]["incoming_disputes"] = [0]
    elif event == "prior_veto":
        proof["cells"]["blocked_regions"].append("R01")
    elif event == "foreign_role":
        p["regions"][0]["semantic_role"] = "signature"
    elif event == "core":
        proof["cells"]["independent_primaries"] = ["R03"]
    elif event == "unconfirmed":
        q["fields"]["region_kind"] = "disputed"
    elif event == "fragment":
        d["regions"][0]["basis"] = "fragment"
    elif event == "same_track":
        proof["tables"]["blocked_regions"] = ["R01"]
    elif event == "other_objection":
        proof["cells"]["blockers"] = ["unsafe"]
    elif event == "other_loss":
        steps[0]["reasons"]["R01"] = [dict(reason="interacting_geometry")]
    elif event == "unknown_slot":
        proof["cells"]["unknown_slots"] = ["R01"]
    elif event == "not_isolated":
        proof["cells"]["page_objections"] = []
    elif event == "role":
        p["role"] = "R"
    elif event == "alternate_joint":
        proof["wall"] = dict(resolved=True)
    elif event == "missing":
        d["missing"] = None
    elif event == "not_full":
        d["regions"][0]["line_ids"] = [1]
    elif event == "caption":
        d["regions"][0]["static_chrome_kind"] = "freight_col_hdrs"
    elif event == "incomplete":
        o["local"]["owners"]["spans"].pop(0)
    elif event == "unresolved":
        p["regions"][0]["ownership_confidence_mask"]["1"] = "unresolved"
    elif event == "no_entry":
        d["regions"][0]["basis"] = "fixed"
    elif event == "all_lost":
        lost.add("R03")
    elif event == "inactive":
        review["decisions"] = None
    elif event == "approval_lane":
        proof["function"] = dict(function="numbered_first")
    elif event == "exposed":
        p["stratum"] = "exposed"
    else:
        raise AssertionError
    _refresh(case)
    assert context.after(*case) == audit._payment_context(*case) == lost
    assert "absence_context" not in proof


@pytest.mark.parametrize("bad", ["call", "source", "header", "geometry", "receipt"])
def test_detached_or_changed_source_fails_readback(case, monkeypatch, bad):
    _p, _m, _o, row, _, proof, _lost, review, sources, _steps = case
    if bad == "call":
        row["attribute_call_id"] += 1
    elif bad == "source":
        sources.attributes[address(row)] = {}
    elif bad == "header":
        review["decisions"]["regions"][0]["basis"] = "fixed"
    elif bad == "geometry":
        monkeypatch.setattr(
            local_isolation, "isolate", lambda *a: dict(_physical(*a), training_approved=True)
        )
    else:
        proof["tables"]["attribute_sha256"] = "stale"
    with pytest.raises(ValueError):
        context.after(*case)
    with pytest.raises(ValueError):
        audit._payment_context(*case)


def test_restoring_payment_cannot_remove_other_support(case, monkeypatch):
    monkeypatch.setattr(local_isolation, "isolate", lambda *a: _physical(*a[:-1], a[-1] | {"R03"}))
    assert context.after(*case) == audit._payment_context(*case) == case[6]
    assert "absence_context" not in case[5]


def test_audit_rechecks_outgoing_claims(case, monkeypatch):
    w = context.witness(*case)
    case[7]["decisions"]["tables"]["cargo"]["line_ids"] = [1]
    monkeypatch.setattr(context, "witness", lambda *a: w)
    with pytest.raises(ValueError, match="Active payment dependency"):
        audit._payment_context(*case)
