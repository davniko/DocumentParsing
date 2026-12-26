"""V2 freight permissions on synthetic printed cells and scope controls."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_local_controls import _freight

from scripts.r38_refine import masks
from scripts.r38_supervision.store import encode, sha
from scripts.r38_v2 import controls


@pytest.fixture
def sheet(monkeypatch):
    p, m, o, page, _, data, _ = _freight(transport=(1, 2))
    o["alternate"] = None
    header = data["regions"][0]
    header["values"]["static_chrome_kind"] = "freight_col_hdrs"
    header["mask"]["static_chrome_kind"] = True
    claim = dict(
        present=True, headings=True, groups=[[0, 2], [1]], region_id="R01", line_ids=[0, 1, 2]
    )
    cell = dict(id="R01", basis="fixed", static_chrome_kind="freight_col_hdrs", line_ids=[0, 1, 2])
    tables = {k: dict(groups=None, line_ids=[], present=None, region_id=None) for k in masks.TABLES}
    tables["freight"] = claim
    binding = dict(p["native_ref"], proposal_sha256=p["proposal_sha256"])
    attribute = dict(
        binding=binding,
        errors=[],
        decisions=dict(has_freight_table=True, regions=[cell], tables=tables, missing=[]),
        training_approved=False,
    )
    # Isolate the control from the v1 source loader, table restriction replay
    # and frame construction. Use real column, atom, mask and citation checks.
    report = dict(tracks={"freight": {"blocked": False}}, withheld_conditioning=[])
    frame = SimpleNamespace(eligible={"R01"}, centers={"R01": [0, 1, 2]}, moved=set())
    monkeypatch.setattr(controls.track_scope, "analyze", lambda *a, **k: report)
    monkeypatch.setattr(controls.allocation_support, "prepare", lambda *a: frame)
    trace = dict(
        proposal_sha256=p["proposal_sha256"],
        role="cover_bl",
        values=dict.fromkeys(set(masks.CONDITION) - {"page_role"}),
        proof={},
        excluded=[],
        tracks=[],
        alternate_sha256=None,
        frame_sha256=None,
        training_approved=False,
        reuse_approved=False,
    )
    proof = dict(
        target_sha256=sha(encode(masks.validate(data))),
        controls=dict(trace, proof_sha256=sha(encode(trace))),
        erased=[],
        erased_tracks=[],
        masked_role=False,
        cells={},
        tables=report,
    )
    return SimpleNamespace(
        ml=dict(
            targets=deepcopy(data),
            field_supervision_approved=True,
            training_approved=False,
            joint_conditioning_approved=False,
        ),
        native=page,
        local_index={"scope": "local"},
        proposal=p,
        measurement=m,
        observation=o,
        manifest={},
        attribute=attribute,
        local=dict(targets=data),
        local_trace=dict(proof=proof),
        frame=frame,
    )


@pytest.mark.parametrize("agreement", ["ordered_groups", "whole_band"])
def test_positive_only_with_replayable_evidence(sheet, agreement):
    if agreement == "whole_band":
        sheet.attribute["decisions"]["tables"]["freight"].update(groups=None, region_id=None)
    # A later independently granted identity must not change this witness.
    c = sheet.ml["targets"]["conditioning"]
    c["values"]["carrier_tier"] = "large_carrier"
    c["mask"]["carrier_tier"] = True
    before = deepcopy(sheet)
    (grant,) = list(controls.claims(sheet))
    assert sheet == before
    assert grant.path == ("control", "has_freight_table") and grant.value is True
    assert grant.witness["header_agreement"] == agreement
    assert grant.witness["line_ids"] == [0, 1, 2] and grant.witness["slots"] == [0, 1]
    assert json.loads(encode(grant.witness)) == grant.witness


def test_only_independent_role_and_transport_citations_support_scope(sheet):
    args = sheet.proposal, sheet.measurement, sheet.observation, "cover_bl"
    assert controls._scope(*args, {0, 1}) == dict(
        page_role=dict(retained=[0], excluded=[]), transport=dict(retained=[1], excluded=[2])
    )
    assert controls._scope(*args, {1, 2}) is None
    assert controls._scope(*args, {0}) is None


@pytest.mark.parametrize(
    "cause",
    [
        "blank",
        "single",
        "prior_false",
        "lost_type",
        "masked_role",
        "held",
        "legal",
        "air",
        "role_conflict",
        "uncited",
        "packet_disagreement",
        "unknown_citation",
        "prior_veto",
        "moved_neighbor",
        "movement",
        "role_only",
        "payment",
        "missing",
        "unknown",
        "reassigned",
        "reader_split",
        "extra_citation",
        "lost_title",
        "incomplete_band",
        "cross_track",
        "unresolved",
        "contested_native",
        "contested_placement",
        "contested_owner",
        "track_veto",
        "withheld",
        "restricted",
    ],
)
def test_abstain_without_full_local_support(sheet, cause):
    d = sheet.attribute["decisions"]
    t = d["tables"]["freight"]
    out = sheet.ml["targets"]
    proof = sheet.local_trace["proof"]
    semantic = sheet.measurement["semantic"]
    if cause == "blank":
        out["tables"]["freight"] = [
            masks.token(dict.fromkeys(masks.COLUMN), masks.COLUMN)
        ] * masks.TRACK_COUNT
    elif cause == "single":
        out["tables"]["freight"][1] = out["tables"]["freight"][2]
    elif cause == "prior_false":
        out["conditioning"]["values"]["has_freight_table"] = False
        out["conditioning"]["mask"]["has_freight_table"] = True
    elif cause == "lost_type":
        out["regions"][0]["mask"]["semantic_role"] = False
        out["regions"][0]["values"]["semantic_role"] = None
    elif cause == "masked_role":
        out["conditioning"]["values"]["page_role"] = None
        out["conditioning"]["mask"]["page_role"] = False
    elif cause == "held":
        sheet.ml = None
    elif cause == "legal":
        sheet.proposal["role"] = "L"
    elif cause == "air":
        sheet.proposal["transport"] = "air"
    elif cause == "role_conflict":
        semantic["page_role"]["second"] = "legal_terms"
    elif cause == "uncited":
        sheet.observation["local"]["controls"]["evidence"]["page_role"]["source"] = None
    elif cause == "packet_disagreement":
        sheet.observation["local"]["controls"]["evidence"]["page_role"]["local_ids"] = [1]
    elif cause == "unknown_citation":
        sheet.proposal["reader_evidence"]["transport"]["line_ids"].append(4)
    elif cause == "prior_veto":
        sheet.observation["attribute_history"] = dict(
            proposal_sha256=sheet.proposal["proposal_sha256"],
            training_approved=False,
            attempts=[dict(blocked_regions=["R01"])],
            blocked_regions=["R01"],
            blocked_tracks=[],
        )
    elif cause == "moved_neighbor":
        sheet.frame.moved.add("R02")
        sheet.observation["alternate"] = dict(invalidations=dict(tables=["freight"]))
    elif cause == "movement":
        sheet.frame.eligible.clear()
    elif cause == "role_only":
        sheet.attribute = None
    elif cause == "payment":
        sheet.proposal["regions"][0]["semantic_role"] = "freight_payable"
    elif cause == "missing":
        d["missing"] = None
    elif cause == "unknown":
        t["headings"] = None
    elif cause == "reassigned":
        t["region_id"] = "R02"
    elif cause == "reader_split":
        t["groups"] = [[0], [1, 2]]
    elif cause == "extra_citation":
        t["line_ids"].append(3)
    elif cause == "lost_title":
        t["line_ids"].pop()
    elif cause == "incomplete_band":
        d["regions"][0]["line_ids"].pop()
    elif cause == "cross_track":
        d["tables"]["cargo"]["line_ids"] = [1]
    elif cause == "unresolved":
        sheet.proposal["regions"][0]["unresolved_line_ids"] = [1]
    elif cause == "contested_native":
        sheet.proposal["diagnostics"]["conflicting_native_ids"] = [0]
    elif cause == "contested_placement":
        semantic["spans"][0]["placement_status"] = "disputed"
    elif cause == "contested_owner":
        semantic["spans"][0]["ownership_status"] = "disputed"
    elif cause == "track_veto":
        proof["tables"]["tracks"]["freight"]["blocked"] = True
    elif cause == "withheld":
        proof["tables"]["withheld_conditioning"] = ["has_freight_table"]
    elif cause == "restricted":
        proof["cells"]["localized_objections"] = {}
    else:
        raise AssertionError(cause)
    assert not list(controls.claims(sheet))


@pytest.mark.parametrize("source", ["role", "proof", "track", "review", "rights"])
def test_detached_inputs_are_errors(sheet, source):
    proof = sheet.local_trace["proof"]
    if source == "role":
        sheet.ml["targets"]["conditioning"]["values"]["page_role"] = "hybrid_rider"
    elif source == "proof":
        proof["target_sha256"] = "changed"
    elif source == "track":
        proof["tables"] = {}
    elif source == "review":
        sheet.attribute["binding"]["proposal_sha256"] = "changed"
    elif source == "rights":
        sheet.ml["training_approved"] = True
    with pytest.raises(ValueError):
        list(controls.claims(sheet))
