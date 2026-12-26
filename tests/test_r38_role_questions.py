"""Authenticated and synthetic negative controls for rider review selection."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from test_r38_conditional_questions import _population, _receipt
from test_r38_focused import packet as packet
from test_r38_focused import private as private
from test_r38_page_resolution import F, R, _case
from test_r38_revisit import LATER
from test_r38_revisit import inventory as inventory

from scripts.r38_refine import role_questions as rq
from scripts.r38_supervision.store import address, encode, sha


@pytest.mark.parametrize("final", [True, False])
def test_authenticated_receipt_rejects_input_or_output_drift(tmp_path, monkeypatch, capsys, final):
    receipt = _receipt(tmp_path, monkeypatch, final)
    monkeypatch.setattr(rq, "ROOT", tmp_path)
    monkeypatch.setattr(rq, "code", rq.conditional.audit.code)
    digest = sha(receipt.read_bytes())
    capsys.readouterr()
    rq.run("build", 3, digest, final)
    initial = json.loads(capsys.readouterr().out)
    rq.run("verify", 3, digest, final)
    assert initial == json.loads(capsys.readouterr().out)
    assert initial["counts"] == dict(outside=1)
    assert set(initial["files"]) == {"later_known_form.jsonl", "later_development.jsonl"}
    with pytest.raises(ValueError):
        rq.run("verify", 3, "0" * 64, final)
    out = tmp_path / "role-questions-00003" / "later_development.jsonl"
    out.write_bytes(b" ")
    with pytest.raises(ValueError):
        rq.run("verify", 3, digest, final)


def _records(x, known=False):
    s, pages = _population(x, known)
    p = s.proposals[LATER]
    p.update(page_role="cover_bl", raster_sha256="b" * 64)
    p["sequence_check"]["evidence_sha256"] = sha(encode(s.pairs[LATER]))
    row, item, _, _, proof, _ = pages[LATER]
    row["raster_sha256"] = p["raster_sha256"]
    item.update(scope="held", remaining=sorted(rq._HOLDS))
    proof["cells"].update(blockers=[], blocked_regions=[])
    return s, pages[LATER]


@pytest.mark.parametrize("known", [False, True])
def test_rank_only_supported_visible_cells_without_rewriting_source(inventory, known, monkeypatch):
    s, record = _records(inventory, known)
    inputs = NS(s=s)
    old = deepcopy(record)
    monkeypatch.setattr(rq, "_support", lambda *args: None)
    monkeypatch.setattr(rq.recheck, "authorize", lambda *args: None)
    jobs, counts = rq.queues(inputs, [record])
    lane = "later_" + s.members[LATER]["annotation_lane"]
    assert counts == {lane: 1}
    assert [address(v) for v in jobs[lane]] == [LATER]
    assert set(jobs[lane][0]) == {"sha256", "page_index", "proposal_sha256"}
    assert old == record
    with pytest.raises(ValueError, match="Duplicate"):
        rq.queues(inputs, [record, record])
    record[4]["cells"]["blocked_regions"] = ["R01"]
    assert rq.queues(inputs, [record])[1] == dict(no_supported_semantics=1)


@pytest.mark.parametrize(
    "fault",
    [
        "checks",
        "focus",
        "attributes",
        "other_hold",
        "role",
        "unstable",
        "exposed",
        "ineligible",
        "digest",
        "blocked",
    ],
)
def test_unfit_review_or_detached_proposal_rejected(inventory, fault):
    s, record = _records(inventory)
    row, item, _, _, proof, _ = record
    if fault in ("checks", "focus", "attributes"):
        getattr(s, fault)[LATER] = {}
    elif fault == "other_hold":
        item["remaining"].append("possible_copy")
    elif fault == "role":
        row["role"] = "L"
    elif fault == "unstable":
        s.pairs[LATER]["status"] = "failed"
    elif fault == "exposed":
        s.proposals[LATER]["stratum"] = "exposed"
    elif fault == "ineligible":
        s.members[LATER]["annotation_eligible"] = False
    elif fault == "digest":
        s.proposals[LATER]["sequence_check"]["evidence_sha256"] = "b" * 64
    else:
        proof["cells"]["blockers"].append("unbound")
    if fault in ("digest", "ineligible"):
        with pytest.raises(ValueError, match="Detached"):
            rq._screen(s, LATER, row, item, proof)
    else:
        assert rq._screen(s, LATER, row, item, proof)


def _rider(monkeypatch):
    x, _, m, o, native = _case(monkeypatch)
    packet = next(iter(x.packets.values()))
    q = packet["pages"][1]
    q["pair_role"] = "continuation_rider"
    x.s.proposals[R]["page_role"] = "cover_bl"
    x.s.proposals[R]["raster_sha256"] = "1" * 64
    x.s.proposals[F]["raster_sha256"] = "2" * 64
    m["semantic"]["page_role"]["first"] = "cover_bl"
    return x, m, o, q, native


@pytest.mark.parametrize("role", ["continuation_rider", "hybrid_rider"])
def test_only_new_independent_corroboration_could_resolve(monkeypatch, role):
    x, m, o, q, native = _rider(monkeypatch)
    q["pair_role"] = role
    monkeypatch.setattr(rq.resolution, "_structure", lambda *args: (role, {}))
    old = deepcopy((m, o, q))
    assert rq._support(x, R, m, o) is None
    assert old == (m, o, q)
    args = (o, q, native[R], x.s.proposals[F], [native[F]])
    assert rq.resolution._rider(x.s.proposals[R], m, *args) is None
    m["semantic"]["page_role"]["second"] = role
    assert rq.resolution._rider(x.s.proposals[R], m, *args)[:2] == ("continuation", role)
    assert rq._support(x, R, m, o) == "unconfirmed_packet"


@pytest.mark.parametrize(
    "fault",
    [
        "alarm",
        "identity",
        "copy",
        "partial",
        "unchanged",
        "uncited",
        "opposing",
        "uncertain",
        "exposed",
        "duplicate",
        "signal",
        "semantic",
        "reference",
    ],
)
def test_exact_identity_sequence_and_independent_layout_required(monkeypatch, fault):
    x, m, o, q, native = _rider(monkeypatch)
    if fault == "alarm":
        q["reasons"].append(rq.resolution._ALARM)
    elif fault == "identity":
        q["same_shipment"] = False
    elif fault == "copy":
        q["relationship"] = "repeat"
    elif fault == "partial":
        q["reference"]["first"]["full_entry"] = False
    elif fault == "unchanged":
        native[R][3] = native[F][3]
    elif fault == "uncited":
        q["later_line_ids"] = [1]
    elif fault == "opposing":
        q["pair_role"] = "hybrid_rider"
    elif fault == "uncertain":
        m["semantic"]["page_role"]["status"] = "unresolved"
    elif fault == "exposed":
        x.s.proposals[F]["stratum"] = "exposed"
    elif fault == "duplicate":
        x.s.proposals[R]["raster_sha256"] = x.s.proposals[F]["raster_sha256"]
    elif fault == "signal":
        o["packet"]["earlier_body_observed"] = False
    elif fault == "semantic":
        m["semantic"]["regions"] = [dict(fields=dict(semantic_role="disputed"))]
    else:
        native[R][1] = replace(native[R][1], text=native[R][1].text[:-1] + "!")
    assert rq._support(x, R, m, o)
