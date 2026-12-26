"""Offline cross-page evidence and review routing, including an external rider."""

from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 sequence checks use the Paddle image tools")

from scripts.r38_supervision import queues, release, sequence, store, transport

COVER = ("a" * 64, 5)
RIDER = ("b" * 64, 3)
TERMS = (COVER[0], 6)
PDF = "private-packet"
REF = "A1234-BL"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Only in-memory test doubles may supply sequence evidence")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    for name in ("init", "reserve", "finish", "submit", "records"):
        monkeypatch.setattr(transport, name, forbidden)
    monkeypatch.setattr(sequence.acquire, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(sequence.acquire.httpx, "Client", forbidden)
    monkeypatch.setattr(sequence.acquire, "Corpus", forbidden)
    monkeypatch.setattr(sequence.acquire, "dispatch", forbidden)


@pytest.fixture
def corpus():
    chain, groups, native, views = [], {}, {}, {}
    for i, (k, role) in enumerate([(COVER, "F"), (RIDER, "R"), (TERMS, "L")]):
        raster = store.sha(store.encode(k))
        groups[k] = dict(
            sha256=k[0],
            page_index=k[1],
            role=role,
            split="expansion",
            use="bill",
            owner=list(COVER),
            development_eligible=True,
            disposition="development",
            isolation_group_id="block",
            split_group_id="shipment",
            training_approved=False,
        )
        native[k] = dict(
            sha256=k[0], page_index=k[1], pdf_id=PDF, logical_index=i, raster_sha256=raster
        )
        member = dict(
            source_sha256=k[0],
            source_page_index=k[1],
            page_index=i,
            role=role,
            raster_sha256=raster,
        )
        chain.append(dict(member, artwork="primary"))
        views[k] = dict(
            member,
            pdf_id=PDF,
            n_pages=3,
            deskew_wh=[100, 90],
            training_approved=False,
            split="expansion",
            use="bill",
            ocr_lines=[
                dict(
                    native_idx=0,
                    text=f"Ref {REF}",
                    box_raw=[2, 3, 80, 10],
                    box_deskewed=[2, 3, 80, 10],
                    conf=0.98,
                )
            ],
        )
    doc = dict(
        owner=list(COVER),
        source_sha256=COVER[0],
        use="bill",
        pdf_id=PDF,
        split="expansion",
        training_approved=False,
        sequence_observed=True,
        pages=chain,
    )
    return SimpleNamespace(
        db=SimpleNamespace(pages=native, documents=[doc, dict(owner=None)]),
        groups=groups,
        development=dict.fromkeys(groups, "sample"),
        page=views.__getitem__,
        image=lambda k: np.full((90, 100, 3), 255, np.uint8),
    )


def entry(corpus, key=RIDER, **changes):
    a, b, raw = sequence.packet(corpus, key, COVER)
    binding = dict(
        selection=store.PARENT,
        sha256=key[0],
        page_index=key[1],
        raster=b["raster_sha256"],
        first_page=[*COVER, a["raster_sha256"]],
        attempt=1,
        request_sha256=store.sha(raw),
    )
    result = dict(
        page_role="continuation_rider",
        same_shipment=True,
        relationship="continuation",
        first_line_ids=[0],
        later_line_ids=[0],
        observation="Shared reference with new items",
        repeated_reference=dict(kind="bill", text=REF, first_id=0, later_id=0),
    )
    data = dict(
        model=transport.reader.MODEL_ID,
        finish_reason="stop",
        reasoning_tokens=10,
        content=json.dumps({**result, **changes}),
    )
    return 2, binding, "answered", 50, data


def proposals(corpus):
    rows = {}
    for k in corpus.development:
        page = corpus.page(k)
        role = ("cover_bl", "continuation_rider", "legal_terms")[page["page_index"]]
        row = {f: v for f, v in page.items() if f != "ocr_lines"}
        row.update(
            page_role=role,
            pixel_audit=dict(strict_full_in_pct=100, strict_spills=[], shared_wall_gap_after=0),
            reader_errors=[],
            review_reasons=[],
        )
        rows[k] = release.gate(row, [], ["existing_flag"] if k == TERMS else [])
    return rows


def test_packet_selection_separates_jobs_and_preserves_wire_identity(corpus):
    assert sequence.members(corpus) == {RIDER: COVER, TERMS: COVER}
    record = entry(corpus)
    single = (1, {k: v for k, v in record[1].items() if k != "first_page"}, "answered", 10, {})
    done, todo = sequence.jobs(corpus, [single, record])
    assert done == [(RIDER, COVER, record)] and todo == [(TERMS, COVER)]
    assert sequence.acquire.index([single, record]) == {RIDER: [single]}
    paired = sequence.replay(corpus, done[0])
    assert paired["diagnostics"]["exact_reference"] is True
    assert paired["parsed"]["repeated_reference"]["first_span"] == [4, 12]
    assert paired["response_sha256"] == store.sha(store.encode(record[-1]))
    assert paired["training_approved"] is False
    rows = proposals(corpus)
    before = deepcopy(rows)
    release.reconcile(paired, rows)
    assert rows[COVER] == before[COVER] and rows[TERMS] == before[TERMS]
    row = rows[RIDER]
    assert row["sequence_check"] == dict(
        call_id=2, evidence_sha256=store.sha(store.encode(paired)), issues=[]
    )
    assert row["stage_status"] == "checks_passed_pending_audit"
    assert row["proposal_sha256"] != before[RIDER]["proposal_sha256"]
    assert row["proposal_sha256"] == store.sha(
        store.encode({k: v for k, v in row.items() if k != "proposal_sha256"})
    )
    assert REF not in json.dumps(row)
    with pytest.raises(ValueError):
        release.reconcile(paired, rows)


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("doc", "use", "local"),
        ("doc", "split", "val"),
        ("doc", "sequence_observed", False),
        ("doc", "training_approved", True),
        ("member", "artwork", "reserved"),
        ("member", "page_index", 2),
        ("member", "raster_sha256", "other"),
        ("group", "owner", list(TERMS)),
        ("group", "use", "fixed"),
        ("group", "development_eligible", False),
        ("group", "training_approved", True),
        ("group", "split_group_id", "other"),
        ("group", "isolation_group_id", "other"),
        ("group", "sha256", COVER[0]),
        ("native", "page_index", 0),
        ("native", "pdf_id", "other"),
    ],
)
def test_no_detached_or_restricted_occurrence(corpus, target, field, value):
    doc = corpus.db.documents[0]
    table = {
        "doc": doc,
        "member": doc["pages"][1],
        "group": corpus.groups[RIDER],
        "native": corpus.db.pages[RIDER],
    }
    table[target][field] = value
    with pytest.raises(ValueError):
        sequence.members(corpus)


def test_partial_or_duplicate_packet(corpus):
    doc = corpus.db.documents[0]
    duplicate = dict(doc["pages"][1], page_index=3)
    doc["pages"].append(duplicate)
    with pytest.raises(ValueError):
        sequence.members(corpus)
    doc["pages"].pop()
    doc["pages"].pop()
    with pytest.raises(ValueError):
        sequence.members(corpus)


@pytest.mark.parametrize(
    "key,field,value",
    [
        (COVER, "source_sha256", RIDER[0]),
        (RIDER, "source_page_index", 0),
        (RIDER, "pdf_id", "other"),
        (RIDER, "page_index", 0),
        (RIDER, "n_pages", 1),
    ],
)
def test_wrong_page_returned_before_wire_assembly(corpus, key, field, value):
    corpus.page(key)[field] = value
    with pytest.raises(ValueError):
        sequence.packet(corpus, RIDER, COVER)


@pytest.mark.parametrize(
    "field,value",
    [
        ("first_page", [*COVER, "other"]),
        ("raster", "other"),
        ("request_sha256", "other"),
        ("page_index", 1),
        ("sha256", COVER[0]),
    ],
)
def test_changed_binding_rejected_even_for_identical_ocr(corpus, field, value):
    record = entry(corpus)
    record[1][field] = value
    with pytest.raises(ValueError):
        sequence.replay(corpus, (RIDER, COVER, record))


def test_pending_foreign_and_unsettled_outcomes(corpus):
    record = entry(corpus)
    with pytest.raises(ValueError, match="Pending"):
        sequence.replay(corpus, (RIDER, COVER, (*record[:2], "pending", 1, None)))
    record[1].update(sha256=COVER[0], page_index=COVER[1])
    with pytest.raises(ValueError):
        sequence.jobs(corpus, [record])
    assert sequence.validation(None, None, "incomplete", {})["errors"] == ["api:incomplete"]


@pytest.mark.parametrize(
    "key,change,wanted",
    [
        (
            RIDER,
            dict(relationship="repeat", page_role="cover_bl"),
            {"pair_possible_copy", "pair_role_disagreement", "pair_continuation_unconfirmed"},
        ),
        (
            RIDER,
            dict(relationship="other", same_shipment=False, repeated_reference=None),
            {"pair_shipment_disagreement", "pair_continuation_unconfirmed"},
        ),
        (RIDER, dict(page_role=None), {"pair_role_unconfirmed", "pair_role_disagreement"}),
        (RIDER, dict(repeated_reference=None), {"pair_no_exact_reference"}),
        (RIDER, dict(first_line_ids=[]), {"pair_read_rejected"}),
        (TERMS, {}, {"pair_terms_unconfirmed", "pair_role_disagreement"}),
    ],
)
def test_independent_verdicts_route_without_replacing_single_page(corpus, key, change, wanted):
    result = sequence.replay(corpus, (key, COVER, entry(corpus, key, **change)))
    rows = proposals(corpus)
    before = deepcopy(rows[key])
    release.reconcile(result, rows)
    row = rows[key]
    assert set(row["sequence_check"]["issues"]) == wanted
    assert row["stage_status"] == "needs_review" and row["training_approved"] is False
    assert set(row["review_reasons"]) == wanted.union(before["review_reasons"])
    for field in ("page_role", "role", "reader_errors", "pixel_audit"):
        assert row[field] == before[field]
    p = dict(
        corpus.groups[key],
        native_ref=corpus.db.pages[key],
        **{k: row[k] for k in ("stage_status", "proposal_sha256", "review_reasons")},
    )
    routed = {r["queue"]: r for r in queues.route([p], rows)}
    assert routed["document_sequence"]["reasons"] == sorted(wanted)
    assert routed["independent_audit"]["reasons"] == ["proposal_only"]
    assert all(
        r["training_approved"] is False and r["page_index"] == key[1] for r in routed.values()
    )
    if key == TERMS:
        assert routed["review_existing_flag"]["reasons"] == ["existing_flag"]


def test_no_orphan_or_foreign_pair(corpus):
    paired = sequence.replay(corpus, (RIDER, COVER, entry(corpus)))
    rows = proposals(corpus)
    rows[COVER]["pdf_id"] = "different"
    with pytest.raises(ValueError):
        release.reconcile(paired, rows)
    del rows[COVER]
    with pytest.raises(ValueError):
        release.reconcile(paired, rows)


def test_scope_and_reader_rejection_queues_keep_all_reasons(corpus):
    p = dict(
        corpus.groups[TERMS],
        native_ref=corpus.db.pages[TERMS],
        proposal_sha256=None,
        stage_status="unrequested",
        review_reasons=["curvature_unmeasured"],
    )
    routing = {r["queue"]: r["reasons"] for r in queues.route([p], {})}
    assert routing == {"scope": ["bill:development"], "image_frame": ["curvature_unmeasured"]}
    row = release.gate(
        dict(
            training_approved=False,
            pixel_audit=None,
            reader_errors=["schema"],
            review_reasons=["reader_failed", "schema"],
        ),
        ["R01:ownership:unknown"],
        ["polygon_center_outside"],
    )
    p.update(stage_status=row["stage_status"], review_reasons=row["review_reasons"])
    with pytest.raises(ValueError, match="Detached queue"):
        list(queues.route([p], {TERMS: row}))
    p["proposal_sha256"] = row["proposal_sha256"]
    routing = {r["queue"]: r["reasons"] for r in queues.route([p], {TERMS: row})}
    assert routing == {
        "reader_rejected": ["schema"],
        "ownership": ["R01:ownership:unknown"],
        "geometry": ["polygon_center_outside"],
    }


def test_one_repair_replays_bound_feedback_and_both_verdicts(corpus, monkeypatch):
    prior = entry(corpus, first_line_ids=[])
    records = [prior]
    first = sequence.replay(corpus, (RIDER, COVER, prior))
    assert first["errors"] and first["parsed"] is None
    monkeypatch.setattr(sequence.acquire, "Corpus", lambda: corpus)
    monkeypatch.setattr(transport, "init", lambda: None)
    monkeypatch.setattr(transport, "records", lambda: iter(records))

    def submit(client, key, raster, raw, attempt, *, first_page):
        assert client is None and key == RIDER and raster == prior[1]["raster"]
        assert first_page == prior[1]["first_page"] and attempt == 2
        prompt = json.loads(raw)["messages"][-1]
        assert prompt["role"] == "user" and prompt["content"].endswith(json.dumps(first["errors"]))
        binding = dict(prior[1], attempt=attempt, request_sha256=store.sha(raw))
        outcome = ("answered", entry(corpus)[-1], 40)
        records.append((3, binding, outcome[0], outcome[2], outcome[1]))
        return 3, *outcome

    def dispatch(jobs, workers, work):
        assert jobs == [(RIDER, COVER, first["errors"])] and workers == 1
        assert work(None, jobs[0]) == ("parsed", 40)

    monkeypatch.setattr(transport, "submit", submit)
    monkeypatch.setattr(sequence.acquire, "dispatch", dispatch)
    sequence.run(1, repair=True)
    (job,), remaining = sequence.jobs(corpus, records)
    assert remaining == [(TERMS, COVER)]
    paired = sequence.replay(corpus, job)
    assert paired["parsed"] and not paired["errors"] and paired["previous_attempt"] == first
    sequence.run(1, repair=True)
    assert len(records) == 2
    with pytest.raises(ValueError, match="Unjustified"):
        sequence.replay(corpus, (*job[:3], entry(corpus)))
    with pytest.raises(ValueError):
        sequence.jobs(corpus, [*records, (4, dict(records[-1][1], attempt=3), *records[-1][2:])])
    records[-1][1]["request_sha256"] = prior[1]["request_sha256"]
    with pytest.raises(ValueError, match="Detached pair"):
        sequence.replay(corpus, job)


def test_measured_sequence_disagreement_cannot_count_twice(corpus):
    from scripts.r38_supervision import measure

    result = sequence.replay(corpus, (RIDER, COVER, entry(corpus)))
    rows = proposals(corpus)
    rows[RIDER]["page_role"] = "cover_bl"
    release.reconcile(result, rows)
    stats = measure.paired(list(rows.values()), [result])
    assert stats["pairs"] == stats["validated"] == stats["rider_called_cover_alone"] == 1
    assert stats["of_which_paired_continuation"] == 1
    with pytest.raises(ValueError):
        measure.paired(list(rows.values()), [result, result])
    result["parsed"]["same_shipment"] = False
    with pytest.raises(ValueError):
        measure.paired(list(rows.values()), [result])
