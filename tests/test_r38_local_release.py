"""Exercise release gating where a page has several independent objections."""

import json
from collections import defaultdict
from types import SimpleNamespace

import pytest
from test_r38_local_targets import _assemble, _records

from scripts.r38_refine import certify
from scripts.r38_refine import local_decision as d
from scripts.r38_refine import local_release as pub
from scripts.r38_supervision.store import encode, sha


def _role(stage="R", function="continuation", role=None):
    observed = dict(
        sha256="a" * 64,
        page_index=5,
        annotation_lane="development",
        scope=dict(page_role="hybrid_rider"),
    )
    proposal = dict(role=stage, proposal_sha256="b" * 64)
    proof = dict(
        **observed,
        **proposal,
        stage=stage,
        function=function,
        resolved_role=role,
        remove_blocks=["page_role_evidence"],
        training_approved=False,
        identity_certified=False,
        loss_mask=False,
        reuse_approved=False,
        transfer_approved=False,
    )
    return proposal, observed, proof


@pytest.mark.parametrize("role", [None, "hybrid_rider", "continuation_rider"])
def test_subset_of_role_issues(role):
    p, o, proof = _role(role=role)
    assert d.function(p, o, None) == ("hybrid_rider", set())
    assert d.function(p, o, proof) == (role, {"page_role_evidence"})


@pytest.mark.parametrize("stage", ["R", "L"])
def test_later_sheet_membership_without_subtype(stage):
    p, o, proof = _role(stage, "later_sheet")
    assert d.function(p, o, proof) == (None, {"page_role_evidence"})
    with pytest.raises(ValueError):
        d.function(p, o, dict(proof, resolved_role="legal_terms"))
    with pytest.raises(ValueError):
        d.function(p, o, dict(proof, remove_blocks=["entered_cargo_on_terms"]))


def test_alarm_only_cannot_assign_terms():
    p, o, proof = _role("L", None)
    proof["remove_blocks"] = ["entered_cargo_on_terms"]
    o["scope"] = dict(page_role=None)
    assert d.function(p, o, proof) == (None, {"entered_cargo_on_terms"})
    for key, v in (("remove_blocks", ["page_scope_unresolved"]), ("resolved_role", "legal_terms")):
        with pytest.raises(ValueError):
            d.function(p, o, dict(proof, **{key: v}))
    proof.update(function="terms", resolved_role="legal_terms")
    assert d.function(p, o, proof) == ("legal_terms", {"entered_cargo_on_terms"})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("stage", "L"),
        ("annotation_lane", "known_form"),
        ("proposal_sha256", "x"),
        ("page_index", 0),
        ("sha256", "y"),
        ("function", "terms"),
        ("remove_blocks", ["entered_cargo_on_terms"]),
        ("remove_blocks", ["possible_copy"]),
        ("training_approved", True),
        ("identity_certified", True),
        ("transfer_approved", True),
        ("loss_mask", True),
        ("reuse_approved", True),
        ("resolved_role", "cover_bl"),
    ],
)
def test_role_exceptions_are_local(key, value):
    p, o, proof = _role()
    proof[key] = value
    with pytest.raises(ValueError):
        d.function(p, o, proof)


def test_track_closure_reaches_all_dependencies():
    actors = dict(cargo={"body", "heading"}, container={"ship", "n"}, freight={"g"})
    neighbors = {i: set() for i in ("body", "heading", "ship", "a", "b", "n", "g")}
    neighbors["a"].add("b")
    neighbors["b"].add("ship")
    neighbors["n"].add("body")
    lost, tracks = {"a"}, set()
    d._propagate(lost, tracks, actors, neighbors)
    assert lost == neighbors.keys() - {"g"}
    assert tracks == {"cargo", "container"}


def test_mixed_physical_and_semantic_dependencies(monkeypatch):
    p, m, o, _ = _records()
    calls = []

    def isolate(p, m, o, page, excluded):
        calls.append(set(excluded))
        more = excluded | {"R01"}
        return dict(
            proposal_sha256=p["proposal_sha256"],
            training_approved=False,
            reuse_approved=False,
            blocked_regions=sorted(more),
            reasons=dict.fromkeys(more),
        )

    monkeypatch.setattr(d.local_isolation, "isolate", isolate)
    links = d.track_scope._links(p, m, None)
    links[1]["R01"].add("R07")
    monkeypatch.setattr(d.track_scope, "_links", lambda *a: links)
    cells = d.cell_scope.analyze(p, m, o, None)
    tracks = d.track_scope.analyze(p, m, o)
    lost, blocked, _, steps = d.isolate(p, m, o, None, cells, tracks, None, False)
    assert {"R01", "R07", "R03", "R04"} <= lost and "freight" in blocked
    assert len(steps) == len(calls) == 2 and "R07" in calls[-1] - calls[0]


def test_two_geometric_issues_are_not_sent_to_wall_only_solver():
    issues = {"polygon_center_outside", "substantial_overlap_pairs"}
    assert d._joint(None, None, None, None, None, None, issues) is None


@pytest.mark.parametrize("fault", [None, "unresolved", "after", "before", "privilege", "proposal"])
def test_joint_requires_complete_physical_proof(monkeypatch, fault):
    p = dict(proposal_sha256="d")
    m = dict(allocation=dict(after=dict(substantial_overlap_pairs=[[0, 1]])))
    ev = SimpleNamespace(corpus=SimpleNamespace(image=lambda k: None), vec={})
    alt = dict(
        mechanism="joint_drawn_wall",
        changes=[1],
        geometry=dict(before=m["allocation"]["after"], after={key: [] for key in d._GEOMETRY}),
    )
    hit = dict(
        proposal_sha256="d",
        resolved=True,
        alternate=alt,
        training_approved=False,
        reuse_approved=False,
    )
    if fault == "after":
        alt["geometry"]["after"]["polygon_center_outside"] = [1]
    if fault == "before":
        alt["geometry"]["before"] = {}
    if fault == "privilege":
        hit["reuse_approved"] = True
    if fault == "proposal":
        hit["proposal_sha256"] = "e"
    if fault == "unresolved":
        hit.update(resolved=False, alternate=None)
    monkeypatch.setattr(d.joint_allocation, "analyze_lazy", lambda *a, **kw: hit)

    def run():
        return d._joint(SimpleNamespace(ev=ev), 0, m, p, {}, None, {"substantial_overlap_pairs"})

    if fault in {None, "unresolved"}:
        assert run() == hit
    else:
        with pytest.raises(ValueError):
            run()


def _item():
    data = _assemble(_records())
    row = dict.fromkeys(certify._ID, "key")
    row.update(
        route="review",
        blocks=["column_overflow"],
        target=None,
        training_approved=False,
        source_decision="bill_measured",
        split="train",
        use="bill",
        annotation_holds=[],
        annotation_lane="development",
        role="F",
    )
    proof = dict(target_sha256=sha(encode(data)))
    return row, data, proof


@pytest.mark.parametrize("final", [True, False])
def test_payload_permissions_and_shard_offsets(final):
    row, data, proof = _item()
    payload = pub.package(row, data, proof, final)
    assert payload["loss_weight"] == (1 if final else None)
    assert payload["field_supervision_approved"] is final
    assert payload["scope_sha256"] == sha(encode(proof))
    assert all(
        payload[k] is False
        for k in (
            *certify._DENY,
            "training_approved",
            "inventory_approved",
            "packet_inheritance_approved",
        )
    )
    shards = defaultdict(bytearray)
    offset = 0
    for _ in range(2):
        link = pub._add(shards, 12, "cells", payload)
        assert link["offset"] == offset
        offset += link["length"]
        raw = bytes(shards[link["file"]][link["offset"] : offset])
        assert sha(raw) == link["sha256"] and json.loads(raw) == payload
        record = pub._index(row, "local", "source", link, {"proof": 0}, [])
        assert record["parent_row_sha256"] == sha(encode(row))
    assert offset == len(shards["cells/0012.jsonl"])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("route", "joint"),
        ("target", {"file": "no"}),
        ("blocks", []),
        ("annotation_lane", "sparse_review"),
        ("split", "val"),
        ("use", "local"),
        ("training_approved", True),
        ("annotation_holds", ["reserve"]),
        ("source_decision", "bill_reader_failed"),
    ],
)
def test_restricted(key, value):
    row, data, proof = _item()
    row[key] = value
    with pytest.raises(ValueError):
        pub.package(row, data, proof, True)


def test_type_preserving_substitution_is_rejected():
    row, data, proof = _item()
    data["page"]["values"]["aspect_ratio"] += 0.1
    with pytest.raises(ValueError):
        pub.package(row, data, proof, True)


@pytest.mark.parametrize(
    ("scope", "owner", "target", "trace", "pending"),
    [
        ("local", None, {"x": 0}, 1, []),
        ("local", "source", {}, None, []),
        ("base", "source", {}, None, []),
        ("held", None, None, None, []),
        ("held", "source", None, None, ["reason"]),
        ("held", None, {}, None, ["reason"]),
    ],
)
def test_inconsistent_route(scope, owner, target, trace, pending):
    row, _, _ = _item()
    with pytest.raises(ValueError):
        pub._index(row, scope, owner, target, trace, pending)
