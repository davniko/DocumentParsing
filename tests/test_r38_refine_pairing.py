"""Offline page-pair authorization on complete and partly suppressed packets."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 dispatch uses upright frames")

from scripts.r38_refine import pairing, scope
from scripts.r38_supervision import acquire, sequence, store, transport

FACE = ("a" * 64, 5)
SUPPRESSED = (FACE[0], 6)
RIDER = ("b" * 64, 0)
TERMS = (FACE[0], 8)


def forbidden(*args, **kwargs):
    pytest.fail("No network, corpus or ledger access")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(acquire, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(acquire, "httpx", SimpleNamespace(Client=forbidden))
    for name in ("Corpus", "dispatch", "pinned"):
        monkeypatch.setattr(acquire, name, forbidden)
    for name in ("init", "reserve", "finish", "submit", "records"):
        monkeypatch.setattr(transport, name, forbidden)
    monkeypatch.setattr(scope, "snapshot", forbidden)
    monkeypatch.setattr(pairing.pool, "dispatch", forbidden)
    monkeypatch.setattr(scope, "original", lambda: {"counts": {"calls": 0}})


@pytest.fixture
def plan():
    native, groups, pages, chain = {}, {}, {}, []
    for i, (k, role) in enumerate(((FACE, "F"), (SUPPRESSED, "L"), (RIDER, "R"), (TERMS, "L"))):
        member = dict(
            source_sha256=k[0],
            source_page_index=k[1],
            page_index=i,
            role=role,
            artwork="repeat" if k == SUPPRESSED else "primary",
        )
        chain.append(member)
        if k == SUPPRESSED:
            continue
        member["raster_sha256"] = store.sha(store.encode(k))
        groups[k] = dict(
            sha256=k[0],
            page_index=k[1],
            role=role,
            owner=list(FACE),
            use="bill",
            split="expansion",
            disposition="development",
            development_eligible=True,
            training_approved=False,
            split_group_id="g",
            isolation_group_id="i",
        )
        native[k] = dict(
            sha256=k[0],
            page_index=k[1],
            logical_index=i,
            raster_sha256=member["raster_sha256"],
            pdf_id="packet",
        )
        pages[k] = dict(
            member,
            pdf_id="packet",
            n_pages=4,
            deskew_wh=[90, 60],
            ocr_lines=[
                dict(
                    native_idx=0,
                    text=f"Shipment {role}",
                    conf=1.0,
                    box_raw=[1, 2, 70, 18],
                    box_deskewed=[1, 2, 70, 18],
                )
            ],
        )
    doc = dict(
        use="bill",
        split="expansion",
        pdf_id="packet",
        owner=list(FACE),
        sequence_observed=True,
        training_approved=False,
        pages=chain,
    )
    docs = [
        doc,
        dict(use="fixed", owner=None),
        dict(use="local", owner=["x", 0]),
        dict(use="bill", owner=["reserved", 0]),
    ]
    corpus = SimpleNamespace(
        db=SimpleNamespace(pages=native, documents=docs),
        groups=groups,
        page=pages.__getitem__,
        image=lambda k: np.full((60, 90, 3), 255, np.uint8),
    )
    obj = SimpleNamespace(
        corpus=corpus, pages={FACE: "prior", RIDER: "extension", TERMS: "comparison"}
    )
    cls = scope.Plan
    obj.guard = lambda k: cls.guard(obj, k)
    obj.lane = lambda name: cls.lane(obj, name)
    return obj


def single(i, key, status="answered"):
    binding = dict(
        sha256=key[0],
        page_index=key[1],
        selection=store.PARENT,
        attempt=1,
        request_sha256=store.sha(store.encode(key)),
        raster=store.sha(store.encode(key)),
    )
    return i, binding, status, 1, None if status == "pending" else {}


def pair(plan, i=3, *, valid=True, errors=()):
    a, b, raw = sequence.packet(plan.corpus, RIDER, FACE, errors)
    binding = dict(
        selection=store.PARENT,
        sha256=RIDER[0],
        page_index=RIDER[1],
        attempt=2 if errors else 1,
        first_page=[*FACE, a["raster_sha256"]],
        raster=b["raster_sha256"],
        request_sha256=store.sha(raw),
    )
    result = dict(
        page_role="continuation_rider",
        same_shipment=True,
        relationship="continuation",
        first_line_ids=[0] if valid else [],
        later_line_ids=[0],
        observation="Synthetic continuation",
        repeated_reference=None,
    )
    data = dict(
        model=transport.reader.MODEL_ID,
        finish_reason="stop",
        reasoning_tokens=5,
        content=json.dumps(result),
    )
    return i, binding, "answered", 8, data


@pytest.mark.parametrize("artwork", ["reserved", "repeat"])
def test_nonadjacent_cross_file_pair_preserves_suppressed_terms(plan, artwork):
    plan.corpus.db.documents[0]["pages"][1]["artwork"] = artwork
    assert pairing.members(plan) == {RIDER: FACE, TERMS: FACE}
    assert plan.corpus.db.pages[RIDER]["logical_index"] == 2
    assert SUPPRESSED not in plan.corpus.db.pages
    records = [single(1, FACE), single(2, RIDER), single(3, TERMS, "pending")]
    assert pairing.history(plan, records) == ([], [(RIDER, FACE, ())])
    assert pairing.history(plan, records[1:]) == ([], [])
    review = (4, dict(selection=store.PARENT, task="cell_review"), "pending", 1, None)
    assert pairing.history(plan, [*records, review]) == ([], [(RIDER, FACE, ())])


@pytest.mark.parametrize(
    ("which", "changes"),
    [
        ("doc", dict(training_approved=True)),
        ("doc", dict(sequence_observed=False)),
        ("doc", dict(split="val")),
        ("face", dict(role="R")),
        ("group", dict(owner=list(TERMS))),
        ("group", dict(split_group_id="other")),
        ("group", dict(isolation_group_id="other")),
        ("group", dict(development_eligible=False)),
        ("group", dict(training_approved=True)),
        ("group", dict(use="local")),
        ("group", dict(disposition="reserve")),
        ("member", dict(page_index=1)),
        ("member", dict(artwork="reserved")),
        ("member", dict(raster_sha256="changed")),
        ("suppressed", dict(role="R")),
        ("suppressed", dict(artwork="missing")),
        ("native", dict(pdf_id="different")),
        ("native", dict(logical_index=1)),
        ("native", dict(page_index=2)),
    ],
)
def test_restricted_or_detached_members(plan, which, changes):
    doc = plan.corpus.db.documents[0]
    target = dict(
        doc=doc,
        face=plan.corpus.groups[FACE],
        group=plan.corpus.groups[RIDER],
        member=doc["pages"][2],
        suppressed=doc["pages"][1],
        native=plan.corpus.db.pages[RIDER],
    )[which]
    target.update(changes)
    with pytest.raises(ValueError):
        pairing.members(plan)


def test_suppressed_artwork_cannot_reappear_and_primaries_cannot_disappear(plan):
    plan.corpus.db.pages[SUPPRESSED] = {}
    with pytest.raises(ValueError, match="Forbidden artwork"):
        pairing.members(plan)
    del plan.corpus.db.pages[SUPPRESSED]
    plan.corpus.db.documents[0]["pages"].pop()
    with pytest.raises(ValueError, match="Missing"):
        pairing.members(plan)


def test_missing_foreign_or_excessive_pair_attempts(plan):
    original = pair(plan)
    with pytest.raises(ValueError, match="Unbound"):
        pairing.history(plan, [single(1, FACE), original])
    staged = [single(1, FACE), single(2, RIDER)]
    foreign = dict(original[1], sha256=SUPPRESSED[0], page_index=SUPPRESSED[1])
    with pytest.raises(ValueError, match="Foreign"):
        pairing.history(plan, [*staged, (3, foreign, *original[2:])])
    attempts = [(i + 2, dict(original[1], attempt=i), *original[2:]) for i in (1, 2, 3)]
    with pytest.raises(ValueError, match="Unbound"):
        pairing.history(plan, [*staged, *attempts])


def install(plan, records, monkeypatch):
    monkeypatch.setattr(acquire, "Corpus", lambda: plan.corpus)
    monkeypatch.setattr(scope, "Plan", lambda corpus: plan)
    monkeypatch.setattr(scope, "snapshot", lambda: records)


def test_one_repair_and_exact_replay(plan, monkeypatch):
    invalid = pair(plan, valid=False)
    records = [single(1, FACE), single(2, RIDER), invalid, single(4, TERMS)]
    original = sequence.replay(plan.corpus, (RIDER, FACE, invalid))
    assert original["errors"]
    corrected = pair(plan, i=5, errors=original["errors"])
    install(plan, records, monkeypatch)

    def submit(client, key, raster, raw, attempt, *, first_page):
        assert key == RIDER and raster == corrected[1]["raster"] and attempt == 2
        assert first_page == corrected[1]["first_page"]
        assert store.sha(raw) == corrected[1]["request_sha256"]
        records.append(corrected)
        return corrected[0], corrected[2], corrected[4], corrected[3]

    def send(jobs, workers, work):
        assert workers == 1 and jobs == [(RIDER, FACE, original["errors"])]
        assert work(object(), jobs[0]) == ("parsed", 8)

    monkeypatch.setattr(transport, "submit", submit)
    monkeypatch.setattr(pairing.pool, "dispatch", send)
    pairing.run("extension", 1, repair=True, send=True)
    (task,), missing = pairing.history(plan, records)
    assert task == (RIDER, FACE, corrected, invalid) and missing == [(TERMS, FACE, ())]
    assert sequence.replay(plan.corpus, task)["previous_attempt"] == original
    monkeypatch.setattr(pairing.pool, "dispatch", forbidden)
    pairing.run("extension", 1, repair=True, send=True)
    pairing.run("extension", 1, repair=False, send=True)
    corrected[1]["request_sha256"] = invalid[1]["request_sha256"]
    with pytest.raises(ValueError, match="Detached"):
        pairing.run("extension", 1, repair=False, send=True)


def test_dry_runs_and_pending_pair_are_lane_local(plan, monkeypatch):
    records = [single(1, FACE), single(2, RIDER), single(3, TERMS)]
    install(plan, records, monkeypatch)
    pairing.run("extension", 1, False, False)
    records.append((*pair(plan, i=4)[:2], "pending", 1, None))
    pairing.run("comparison", 1, False, False)
    with pytest.raises(ValueError, match="Pending"):
        pairing.run("extension", 1, False, True)
    with pytest.raises(ValueError, match="worker"):
        pairing.run("extension", 0, False, True)
