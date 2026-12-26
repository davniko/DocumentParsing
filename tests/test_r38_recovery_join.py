"""Offline verified overlay tests. No filesystem, ledger, or model required."""

import io
import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from test_r38_focus import case as case
from test_r38_focus import response as response
from test_r38_focus_compare import _setup
from test_r38_focus_recovery import _args

from scripts.r38_refine import focus_compare
from scripts.r38_refine import recovery_join as join
from scripts.r38_supervision import reader
from scripts.r38_supervision.store import PARENT, encode, sha


def _seal(p):
    p.pop("proposal_sha256", None)
    p["proposal_sha256"] = sha(encode(p))


@pytest.fixture
def inventory(monkeypatch):
    k = "doc", 5
    source = dict(sha256=k[0], page_index=k[1])
    payload = dict(content="Rejected answer")
    binding = dict(**source, selection=PARENT, raster="raster")
    attempt = dict(
        call_id=2,
        status="answered",
        errors=["missing_ids"],
        binding=binding,
        cost_or_reservation_nano=1,
        response_sha256=sha(encode(payload)),
        training_approved=False,
    )
    native = dict(**source, record_sha256="native")
    proposal = dict(
        training_approved=False,
        use="bill",
        raster_sha256="raster",
        reader_errors=attempt["errors"],
        attempts=[attempt],
        native_ref=native,
        split_binding={"split": "train"},
        stage_status="reader_failed",
        regions=None,
    )
    _seal(proposal)
    decision = dict(
        **source,
        training_approved=False,
        task="bill",
        call_id=2,
        source_sha256=proposal["proposal_sha256"],
        response_sha256=attempt["response_sha256"],
        original_errors=attempt["errors"],
        decision="no_repair_in_prefix",
    )
    measurement = dict(
        **source,
        logical_index=0,
        pdf_id="test",
        annotation_lane="known_form",
        training_approved=False,
        proposal_sha256=proposal["proposal_sha256"],
        semantic=None,
        comparison_derivation=None,
        targeted=None,
    )
    raw = encode(measurement)
    bound = dict(
        **measurement,
        decision="bill_reader_failed",
        use="bill",
        role="F",
        split="train",
        isolation_group_id="g",
        split_group_id="s",
        annotation_holds=[],
        measurement=dict(file="part", offset=1, length=len(raw), sha256=sha(raw)),
    )
    corpus = NS(db=NS(pages={k: native}, documents=[]), groups={k: proposal["split_binding"]})
    s = NS(
        plan=NS(corpus=corpus, guard=lambda key: None),
        proposals={k: proposal},
        pairs={},
        work=[k],
        focus={},
        rejections={},
        checks={},
        name="extraction-00002",
        meta=dict(counts=dict(calls=2), ledger_sha256="ledger"),
    )
    inputs = NS(
        name="audit-00002",
        s=s,
        parents={s.name: "extraction", "audit-00002": "audit"},
        receipts={"part": "full"},
        directory=Path("/fixture"),
        filename=lambda i: "part",
        pages={k: bound, ("local", 0): dict(decision="limited_reader_failed")},
        blocks=[[k]],
    )
    parents = {
        s.name: "extraction",
        "membership": join.scope.MEMBERSHIP,
        "invariance_membership": join.evidence.PEERS,
    }
    files = {name + ".jsonl": [] for name in join._FILES}
    files["decisions.jsonl"] = [decision]
    meta = dict(
        use="private_review_only",
        transfer_approved=False,
        ledger_sha256="ledger",
        parents=parents,
        files=dict.fromkeys(files, "hash"),
        counts=dict(outcomes={"bill_no_repair_in_prefix": 1}, measurements={}, documents=0),
    )

    def pinned(name, digest):
        assert name == "recovery-00002" and digest == "recovery"
        return meta

    monkeypatch.setattr(join.acquire, "pinned", pinned)
    monkeypatch.setattr(join.scope, "original", lambda: {"counts": {"calls": 1}})
    monkeypatch.setattr(join, "table", lambda root, name, hashes: files[name])
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    monkeypatch.setattr(Path, "open", lambda self, mode: io.BytesIO(b"!" + raw))
    # Use an in-memory receipt table. The code under test must request read-only access.
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "create table calls(id integer,binding text,status text,cost integer,"
        "result text,digest text)"
    )
    text = json.dumps(payload)
    conn.execute(
        "insert into calls values(?,?,?,?,?,?)",
        (2, json.dumps(binding), "answered", 1, text, sha(text.encode())),
    )

    def connect(path, **opts):
        assert opts["uri"] and path.endswith("?mode=ro")
        return conn

    monkeypatch.setattr(join.sqlite3, "connect", connect)
    yield inputs, k, bound, proposal, decision, meta, files, conn
    conn.close()


def test_sparse_join_does_not_replace_failed_reader(inventory):
    inputs, key, bound, p, *_ = inventory
    before = deepcopy((bound, p, inputs.parents))
    out, stats = join.join(inputs, "recovery")
    assert set(out) == {key}
    row = out[key]
    assert row["bill_failed"] and not row["pair_failed"]
    assert row["bill"]["decision"]["decision"] == "no_repair_in_prefix"
    assert row["bill"]["derived"] is None
    assert row["comparison"] is row["focus"] is row["pair"] is None
    assert row["loss_mask"] is row["training_approved"] is row["transfer_approved"] is False
    assert row["annotation_lane"] == "known_form" and row["page_index"] == 5
    assert row["logical_index"] == 0 and row["measurement_sha256"] == bound["measurement"]["sha256"]
    assert stats["bill_no_repair_in_prefix"] == stats["limited_reader_failed_out_of_scope"] == 1
    assert before == (bound, p, inputs.parents)


@pytest.mark.parametrize(
    "change",
    [
        "prefix",
        "parent",
        "transfer",
        "extra",
        "missing",
        "duplicate",
        "summary",
        "proposal",
        "scope",
        "held",
        "approved",
        "index",
        "file",
        "response",
        "ledger",
        "missing_call",
        "attempt",
        "errors",
        "no_disposition",
        "promotion",
    ],
)
def test_detachment_is_fatal(inventory, change):
    inputs, _, b, p, d, meta, files, db = inventory
    if change == "prefix":
        meta["ledger_sha256"] = "other"
    if change == "parent":
        meta["parents"]["membership"] = "other"
    if change == "transfer":
        meta["transfer_approved"] = True
    if change == "extra":
        meta["files"]["untrusted"] = "x"
    if change == "missing":
        files["decisions.jsonl"].clear()
    if change == "duplicate":
        files["decisions.jsonl"].append(d)
    if change == "summary":
        meta["counts"]["documents"] = 3
    if change == "proposal":
        p["stage_status"] = "needs_review"
    if change == "scope":
        b["use"] = "local"
    if change == "held":
        b["annotation_holds"] = ["held"]
    if change == "approved":
        d["training_approved"] = True
    if change == "index":
        b["measurement"]["offset"] = 0
    if change == "file":
        b["measurement"]["file"] = "../part"
    if change == "response":
        d["response_sha256"] = "other"
    if change == "ledger":
        db.execute("update calls set cost=2")
    if change == "missing_call":
        db.execute("delete from calls")
    if change == "attempt":
        d["call_id"] = 1
    if change == "errors":
        d["original_errors"] = []
    if change == "no_disposition":
        d["decision"] = "unresolved"
        meta["counts"]["outcomes"] = {"bill_unresolved": 1}
    if change == "promotion":
        d["derived_proposal_sha256"] = "wrong"
    with pytest.raises((ValueError, KeyError)):
        join.join(inputs, "recovery")


@pytest.mark.parametrize("bad", [True, False])
def test_exact_focus_receipts_and_masked_failures(case, response, bad):
    response["lines"][0]["pieces"][0]["column"] = None
    if bad:
        response["lines"][2]["pieces"][0]["text"] = "wrong"
    page, m, p, _, job = _setup(case, response)
    proofs, authority = case[2], case[4]
    _, _, _, result, entry, _ = _args((page, p, proofs, job, authority), response)
    original = result["previous_attempt"]
    wire = dict(
        model=reader.MODEL_ID, finish_reason="stop", reasoning_tokens=1, content=encode({}).decode()
    )
    calls = {11: (11, original["binding"], "answered", 1, wire), 12: entry}
    k = "doc", 3
    s = NS(focus={k: result}, checks={}, members={k: authority})
    m["targeted"] = focus_compare.analyze(page, m, p, result, job)
    out = join._focused(s, k, page, p, proofs, m, calls)
    assert out["failed"] is bad
    assert out["abstained_line_ids"] == [0]
    assert out["failed_line_ids"] == ([3] if bad else [])
    assert (out["recovery"] is not None) == bad
    assert out["loss_mask"] is False
    if bad:
        assert out["recovery"]["retained_line_ids"] == [0, 2]
    m["targeted"]["loss_mask"] = True
    with pytest.raises(ValueError, match="Detached focused comparison"):
        join._focused(s, k, page, p, proofs, m, calls)


def test_failed_pair_never_supplies_reference(inventory):
    inputs, k, _, p, _, _, _, _ = inventory
    s = inputs.s
    entry = (2, {}, "answered", 1, {"content": "invalid"})
    pair = dict(parsed=None, previous_attempt=None, errors=["no_context"])
    s.pairs[k] = pair
    digest = sha(encode(pair))
    p["sequence_check"] = dict(evidence_sha256=digest)
    decision = dict(
        call_id=2,
        original_errors=pair["errors"],
        source_sha256=digest,
        response_sha256=sha(encode(entry[4])),
        decision="no_repair_in_prefix",
    )
    join._failure(s, k, "pair", entry, p, decision, "source", 1)
    decision["reference_issues"] = {"first": {"native_idx": 0}}
    with pytest.raises(ValueError, match="Changed recovery disposition"):
        join._failure(s, k, "pair", entry, p, decision, "source", 1)


def test_derived_measurement_requires_private_recovered_packet(inventory):
    _, k, b, p, d, _, _, _ = inventory
    p.update(
        pdf_id=b["pdf_id"],
        source_sha256=k[0],
        source_page_index=k[1],
        page_index=0,
        split="train",
        role="F",
        stratum="recovery",
        control_spans=0,
        control_line_ids=[],
    )
    receipt = dict(withheld_unknown_notes={"carrier_tier": {}})
    alt = dict(
        p,
        stage_status="needs_review",
        reader_errors=[],
        regions=[{}],
        carrier_tier=None,
        recovery_derivation=receipt,
        reader_evidence=dict(carrier_tier=None),
        masks=dict(controls=dict(carrier_tier="unresolved")),
    )
    _seal(alt)
    h = alt["proposal_sha256"]
    d.update(derivation=receipt, derived_proposal_sha256=h, decision="derived_review_only")
    refs = dict(
        sha256=k[0],
        page_index=k[1],
        native_record_sha256="native",
        arm=b["annotation_lane"],
        review_sha256=None,
        proposal_sha256=h,
    )
    measurement = dict(
        b,
        stage_status="needs_review",
        proposal_sha256=h,
        semantic=dict(refs=refs, training_approved=False, reuse_approved=False),
    )
    args = k, p, d, alt, measurement, {"test": {"a": 1}}, {"test": {"b": 2}}
    result = join._derived(*args)
    assert result["proposal_sha256"] == h
    assert result["measurement_sha256"] == sha(encode(measurement))
    assert result["packet_sha256"] != result["document_sha256"]
    measurement["semantic"]["training_approved"] = True
    with pytest.raises(ValueError):
        join._derived(*args)
