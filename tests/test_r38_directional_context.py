"""Directional exclusions in the conditional writer and independent reader."""

from copy import deepcopy

import pytest
from test_r38_track_scope import _case, _review

from scripts.r38_refine import local_certificate_audit as audit
from scripts.r38_refine import local_decision as writer
from scripts.r38_refine import track_scope


def _scene(*, secondary="initial", assignment=False):
    p, m, o = _case(second=secondary, assigned=assignment)
    review = _review(p, m, o)
    claim = review["decisions"]["tables"]["container"]
    # A rejected freight heading plus a shipper and the document title are
    # context for an absent container schedule, never its header or body.
    claim["line_ids"] = [40, 80, 120]
    return p, m, o, review


def _proof(args, blocked=()):
    p, m, o, review = args
    return dict(
        cells=dict(blocked_regions=list(blocked)),
        tables=track_scope.analyze(p, m, o, attribute=review),
    )


def _paper(monkeypatch, extra=()):
    def isolate(p, m, o, page, excluded):
        blocked = excluded | set(extra)
        return dict(
            proposal_sha256=p["proposal_sha256"],
            training_approved=False,
            reuse_approved=False,
            blocked_regions=sorted(blocked),
            reasons=dict.fromkeys(blocked),
        )

    monkeypatch.setattr(writer.local_isolation, "isolate", isolate)


def _both(args, proof, *, joint=False):
    p, m, o, review = args
    decision = review["decisions"]
    old = deepcopy((args, proof))
    result = writer.isolate(p, m, o, None, proof["cells"], proof["tables"], decision, joint)
    replay = audit._closure(p, m, o, None, proof, decision, joint=joint)
    assert old == (args, proof)
    assert replay == result
    return result[:3]


@pytest.mark.parametrize("secondary", ["initial", "review", "crop"])
@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("assignment", [True, False])
def test_unaffected_by_context_only_across_review_paths(monkeypatch, secondary, joint, assignment):
    args = _scene(secondary=secondary, assignment=assignment)
    _paper(monkeypatch)
    proof = _proof(args)
    expected = {"R03", "R04"}
    if assignment:
        expected.add("R07")
    assert set(proof["tables"]["blocked_regions"]) == expected
    assert _both(args, proof, joint=joint) == (expected, {"freight", "container"}, assignment)


@pytest.mark.parametrize("reason", ["physical", "semantic", "absent"])
def test_negative_becomes_unusable_when_one_citation_is_lost(monkeypatch, reason):
    args = _scene(secondary=None)
    _paper(monkeypatch, {"R05"} if reason == "physical" else ())
    proof = _proof(args, {"R05"} if reason == "semantic" else ())
    assert not proof["tables"]["blocked_tracks"]
    lost, tracks, hide = _both(args, proof)
    assert lost == ({"R05"} if reason != "absent" else set())
    assert tracks == ({"container"} if reason != "absent" else set())
    assert not hide


@pytest.mark.parametrize(
    "basis",
    [
        "body_only",
        "heading",
        "group",
        "prior_heading",
        "prior_body",
        "prior_focus",
        "prior_review",
        "prior_conflict",
        "header_alarm",
        "disputed",
        "unresolved",
        "measured",
        "stale_mask",
        "initial_positive",
    ],
)
def test_other_claims_restore_two_way_quarantine(monkeypatch, basis):
    args = _scene()
    p, m, _, review = args
    t = review["decisions"]["tables"]["container"]
    _paper(monkeypatch)
    # First check the bound, ordinary case. Then challenge one premise in
    # the closure itself. Authentication of receipts is a separate check.
    proof = _proof(args)
    assert _both(args, proof)[0] == {"R03", "R04"}
    table = proof["tables"]["tracks"]["container"]
    if basis == "body_only":
        t.update(present=True, region_id=None, headings=False)
    elif basis == "heading":
        t.update(present=True, region_id="R06", headings=True, groups=None)
    elif basis == "group":
        t.update(present=True, region_id=None, headings=True, groups=[[100]])
    elif basis == "prior_heading":
        p["regions"][5]["semantic_role"] = "container_header"
    elif basis == "prior_body":
        p["regions"][5]["semantic_role"] = "container_schedule_band"
    elif basis == "prior_focus":
        m["targeted"] = dict(
            regions=[
                dict(region_id="R06", focus=dict(semantic_role="container_header", peer=None))
            ],
            spans=[],
        )
    elif basis == "prior_review":
        m["semantic"]["regions"][5]["second"]["semantic_role"] = "container_schedule_band"
    elif basis == "prior_conflict":
        table["attribute_conflicts"].append("different_header_cell")
    elif basis == "header_alarm":
        p["pixel_audit"]["internal_header_rules"]["container"] = [0]
    elif basis == "disputed":
        table["source_reasons"].append("column_overflow")
    elif basis == "unresolved":
        table["source_warnings"].append("unknown_container_columns")
    elif basis == "measured":
        table["measured_fields"] = 1
    elif basis == "stale_mask":
        p["masks"]["container_columns"][0] = "proposed"
    elif basis == "initial_positive":
        p["container_columns"] = [{"k": 0}]
    lost, tracks, hide = _both(args, proof)
    assert {"R03", "R04", "R05", "R07"} <= lost
    if basis in {"heading", "group", "prior_heading", "prior_body", "prior_focus", "prior_review"}:
        assert "R06" in lost
    assert tracks == {"container", "freight"}
    assert hide


def test_a_positive_claim_still_crosses_the_same_context_cells(monkeypatch):
    args = _scene()
    _paper(monkeypatch)
    tables = args[3]["decisions"]["tables"]
    tables["cargo"]["line_ids"].append(80)
    proof = _proof(args)
    assert _both(args, proof) == ({"R03", "R04"}, {"freight", "container"}, False)
    proof = _proof(args, {"R05"})
    assert _both(args, proof) == (
        {"R01", "R02", "R03", "R04", "R05"},
        {"cargo", "container", "freight"},
        False,
    )


def test_absent_claim_cannot_overrule_present_freight(monkeypatch):
    p, m, o, review = args = _scene()
    _paper(monkeypatch)
    # Drive a positive first freight declaration despite absence of
    # localized physical actors. There must still be a reverse edge.
    proof = _proof(args)
    actors, neighbors, owners = track_scope._links(p, m, review["decisions"])
    actors["freight"].clear()

    def links(*_):
        return deepcopy((actors, neighbors, owners))

    monkeypatch.setattr(track_scope, "_links", links)
    p["freight_columns"] = []
    p["masks"]["freight_columns"] = list(p["masks"]["container_columns"])
    o["local"]["columns"]["tables"]["freight"] = deepcopy(
        o["local"]["columns"]["tables"]["container"]
    )
    proof["tables"]["tracks"]["freight"] = deepcopy(proof["tables"]["tracks"]["container"])
    review["decisions"]["tables"]["freight"] = deepcopy(review["decisions"]["tables"]["container"])
    review["decisions"]["has_freight_table"] = False
    assert _both(args, proof) == ({"R03", "R04", "R05", "R07"}, {"freight", "container"}, True)


def test_audit_does_not_repeat_writer_direction_error(monkeypatch):
    p, m, o, review = args = _scene()
    _paper(monkeypatch)
    proof = _proof(args)
    monkeypatch.setattr(writer, "_context_only", lambda *a: False)
    bad = writer.isolate(p, m, o, None, proof["cells"], proof["tables"], review["decisions"], False)
    correct = audit._closure(p, m, o, None, proof, review["decisions"], joint=False)
    assert bad[0] == {"R03", "R04", "R05", "R07"}
    assert correct[0] == {"R03", "R04"}
