"""Synthetic acquisition inputs, in-memory records, no HTTP client or ledger."""

import json
import sqlite3
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 acquisition uses the Paddle frame pipeline")

from scripts.r38_supervision import acquire as a

FACE = ("a" * 64, 4)
NEW = ("b" * 64, 0)
RASTER = "c" * 64
PRIVATE = "SYNTHETIC_OCR_DO_NOT_LOG"
TOKEN = "SYNTHETIC_TOKEN_DO_NOT_LOG"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Block default paths and dispatch even if a test fails unexpectedly."""

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external access")

    def fake_client(*, headers, trust_env, timeout):
        assert headers == {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
        assert trust_env is False and timeout > 0
        return nullcontext(SimpleNamespace(post=forbidden))

    monkeypatch.setattr(a, "os", SimpleNamespace(environ={"OPENROUTER_API_KEY": TOKEN}))
    monkeypatch.setattr(a, "httpx", SimpleNamespace(Client=fake_client))
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(a, "ROOT", tmp_path)
    monkeypatch.setattr(a, "PANEL", tmp_path / "panel.json")
    monkeypatch.setattr(a.native, "NativeIndex", forbidden)
    monkeypatch.setattr(a.frames, "records", forbidden)
    monkeypatch.setattr(a.frames, "image", forbidden)
    for fn in ("reserve", "finish", "submit"):
        monkeypatch.setattr(a.transport, fn, forbidden)
    records = []
    monkeypatch.setattr(a.transport, "init", lambda: None)
    monkeypatch.setattr(a.transport, "records", lambda: iter(records))
    return records


@pytest.fixture
def corpus():
    def page(key):
        return dict(
            source_sha256=key[0],
            source_page_index=key[1],
            page_index=0,
            raster_sha256=RASTER,
            deskew_wh=[90, 70],
            role="F",
            ocr_lines=[
                dict(
                    native_idx=0,
                    text=PRIVATE,
                    conf=0.9,
                    box_raw=[4, 5, 75, 18],
                    box_deskewed=[4, 5, 75, 18],
                )
            ],
        )

    return SimpleNamespace(
        pilot={FACE: "known"},
        development={NEW: "novel"},
        page=page,
        image=lambda key: np.full((70, 90, 3), 255, np.uint8),
    )


def answer(content="{}"):
    return dict(model=a.reader.MODEL_ID, content=content, finish_reason="stop", reasoning_tokens=10)


def valid_content():
    fields = dict.fromkeys(a.reader.Observation.model_fields["evidence"].annotation.model_fields)
    region = dict(
        id="R01",
        region_kind="ref_box",
        semantic_role="bl_number",
        orientation="horizontal",
        box_1000=[0, 0, 1000, 700],
        borders=dict(top=False, left=False, bottom=False, right=False),
        static_chrome_kind="none",
        caption_placement="none",
        static_line_ids=[],
        clerk_line_ids=[0],
        mixed_line_ids=[],
        mixed_line_splits=[],
        unresolved_line_ids=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )
    return json.dumps(
        dict(
            **fields,
            evidence=fields,
            visual_defects=[],
            regions=[region],
            cargo_logical_records=[],
            unresolved_record_line_ids=[],
        )
    )


def entry(
    corpus,
    key=FACE,
    *,
    serial=1,
    attempt=1,
    scheme="price",
    feedback=(),
    content="{}",
    status="answered",
):
    body = a.payload(corpus.page(key), corpus.image(key), feedback)
    if scheme == "probe":
        raw = a.encode(dict(body, provider=a.transport.ROUTE))
    else:
        assert scheme in ("price", "throughput")
        raw = a.transport.prepare(body, by_price=scheme == "price")
    binding = dict(
        selection=a.PARENT,
        sha256=key[0],
        page_index=key[1],
        raster=RASTER,
        request_sha256=a.sha(raw),
        attempt=attempt,
    )
    return serial, binding, status, 1, answer(content) if status == "answered" else None


def test_original_three_wire_versions_and_repair(corpus):
    # Deliberately put the older formats beyond the original serial cutovers.
    first = entry(corpus, scheme="probe", serial=20)
    second = entry(corpus, scheme="throughput", serial=21, attempt=2)
    errors = a.validation(corpus.page(FACE), second)["errors"]
    assert errors
    repair = entry(corpus, serial=22, attempt=3, feedback=errors, content=valid_content())
    calls = [first, second, repair]
    assert a.index(calls) == {FACE: calls}
    for n, stage in enumerate(("probe", "blind", "repair"), 1):
        assert a.verify_lineage(FACE, corpus.page(FACE), corpus.image(FACE), calls[:n]) == stage
    assert a.validation(corpus.page(FACE), repair)["parsed"]
    # Removing diagnostic feedback changes the exact request digest.
    calls[-1] = entry(corpus, serial=22, attempt=3)
    with pytest.raises(ValueError, match="Unreproducible"):
        a.verify_lineage(FACE, corpus.page(FACE), corpus.image(FACE), calls)


def test_unjustified_rereads(corpus):
    page, image = corpus.page(FACE), corpus.image(FACE)
    repeated = entry(corpus, serial=2, attempt=2)
    for first in (entry(corpus, content=valid_content()), entry(corpus, status="incomplete")):
        with pytest.raises(ValueError, match="Unjustified"):
            a.verify_lineage(FACE, page, image, [first, repeated])
    first = entry(corpus)
    repair = entry(corpus, serial=2, attempt=2, feedback=a.validation(page, first)["errors"])
    extra = entry(corpus, serial=3, attempt=3, feedback=a.validation(page, repair)["errors"])
    with pytest.raises(ValueError, match="Unjustified"):
        a.verify_lineage(FACE, page, image, [first, repair, extra])


def test_validation_requires_usable_answer_and_forwards_controls(corpus):
    page = corpus.page(FACE)
    for field in ("model", "finish_reason"):
        bad = entry(corpus, content=valid_content())
        bad[-1][field] = "unexpected"
        with pytest.raises(ValueError, match="Unusable"):
            a.validation(page, bad)
    assert a.validation(page, entry(corpus, status="incomplete"))["errors"] == ["api:incomplete"]
    content = json.loads(valid_content())
    content["regions"][0].update(static_line_ids=[0], clerk_line_ids=[])
    row = entry(corpus, content=json.dumps(content))
    span = dict(native_idx=0, start=0, end=9, text=PRIVATE[:9])
    checked = a.validation(page, row, spans=[span])
    assert checked["diagnostics"]["conflicting_native_ids"] == [0]
    assert "R01:entered_span_conflict=0" in checked["review_reasons"]


@pytest.mark.parametrize("change", ["digest", "raster", "ordinal", "pixels", "text"])
def test_detached_request(corpus, change):
    row = entry(corpus)
    page, image = corpus.page(FACE), corpus.image(FACE)
    if change == "digest":
        row[1]["request_sha256"] = "wrong"
    elif change == "raster":
        row[1]["raster"] = "wrong"
    elif change == "ordinal":
        row[1]["page_index"] = page["page_index"]
    elif change == "pixels":
        image[:] = 0
    else:
        page["ocr_lines"][0]["text"] = "wrong"
    with pytest.raises(ValueError):
        a.verify_lineage(FACE, page, image, [row])


@pytest.mark.parametrize("bad", [{"attempt": 0}, {"attempt": 2}, {"selection": "foreign"}])
def test_index_rejects_bad_history(corpus, bad):
    item = entry(corpus)
    item[1].update(bad)
    with pytest.raises(ValueError, match="lineage"):
        a.index([item])


def test_first_reads_resume_without_repeating(offline, corpus, monkeypatch, capsys):
    offline.append(entry(corpus))
    sent = []

    def dispatch(client, key, raster, raw, attempt):
        sent.append(key)
        assert key == NEW and raster == RASTER and attempt == 1
        request = json.loads(raw)
        assert request["provider"] == a.transport.routing(True)
        assert len(request["messages"]) == 2 and PRIVATE in raw.decode()
        return 12, "answered", answer(valid_content()), 1

    monkeypatch.setattr(a.transport, "submit", dispatch)
    a.acquire(corpus, [FACE, NEW], workers=2, repair=False)
    assert sent == [NEW]
    text = capsys.readouterr().out
    assert "parsed" in text and TOKEN not in text and PRIVATE not in text


def test_repair_is_limited_to_validator_errors(offline, corpus, monkeypatch, capsys):
    previous = entry(corpus)
    offline.extend([previous, entry(corpus, NEW, serial=12, content=valid_content())])
    expected = a.validation(corpus.page(FACE), previous)["errors"]
    sent = []

    def dispatch(client, key, raster, raw, attempt):
        sent.append(key)
        assert key == FACE and attempt == 2
        body = json.loads(raw)
        assert len(body["messages"]) == 3
        feedback = body["messages"][-1]["content"]
        assert feedback.endswith(json.dumps(expected)) and PRIVATE not in feedback
        return 13, "answered", answer(), 1

    monkeypatch.setattr(a.transport, "submit", dispatch)
    a.acquire(corpus, [FACE, NEW], workers=1, repair=True)
    assert sent == [FACE] and "invalid" in capsys.readouterr().out


@pytest.mark.parametrize("repair", [True, False])
def test_corrupt_history_stops_other_jobs_before_dispatch(offline, corpus, repair):
    previous = entry(corpus)
    previous[1]["request_sha256"] = "stale"
    offline.append(previous)
    if repair:
        offline.append(entry(corpus, NEW, serial=2))
    with pytest.raises(ValueError, match="Unreproducible"):
        a.acquire(corpus, [NEW, FACE], workers=2, repair=repair)


@pytest.mark.parametrize("repair", [True, False])
@pytest.mark.parametrize("outside", ["pending", "answered"])
def test_no_work_needs_no_client_or_key_and_ignores_outside_history(
    offline, corpus, repair, outside, monkeypatch
):
    other = entry(corpus, NEW, serial=2, status=outside)
    other[1]["request_sha256"] = "foreign"
    offline.extend([entry(corpus, content=valid_content()), other])
    monkeypatch.setattr(a.os, "environ", {})
    monkeypatch.setattr(a.httpx, "Client", lambda **kwargs: pytest.fail("No client expected"))
    a.acquire(corpus, [FACE], workers=2, repair=repair)


@pytest.mark.parametrize(("keys", "workers"), [([("other", 0)], 1), ([FACE, FACE], 1), ([FACE], 0)])
def test_invalid_panel_or_worker_count(corpus, keys, workers):
    with pytest.raises(ValueError):
        a.acquire(corpus, keys, workers, False)


def test_pending_and_failed_requests_are_not_auto_retried(offline, corpus):
    offline.append(entry(corpus, status="pending"))
    for repair in (False, True):
        with pytest.raises(ValueError, match="Unsettled"):
            a.acquire(corpus, [NEW, FACE], 1, repair)
    for status in ("http_error", "incomplete", "unconfirmed", "missing_reasoning", "wrong_model"):
        offline[:] = [entry(corpus, status=status)]
        a.acquire(corpus, [FACE], 1, True)
    offline[:] = [entry(corpus, scheme="probe")]
    a.acquire(corpus, [FACE], 1, True)
    first = entry(corpus)
    errors = a.validation(corpus.page(FACE), first)["errors"]
    offline[:] = [first, entry(corpus, serial=2, attempt=2, feedback=errors)]
    a.acquire(corpus, [FACE], 1, True)


def test_bounded_failure_stops_next_request(corpus, monkeypatch):
    sent = []

    def fail(client, key, raster, raw, attempt):
        sent.append(key)
        return 11, "unconfirmed", {"error_type": "ReadTimeout"}, a.transport.RESERVE

    monkeypatch.setattr(a.transport, "submit", fail)
    with pytest.raises(ValueError, match="stopped on unconfirmed"):
        a.acquire(corpus, [FACE, NEW], 1, False)
    assert len(sent) == 1


def test_permissions_and_pins(monkeypatch, tmp_path):
    p = tmp_path / "splits" / "summary.json"
    p.parent.mkdir()
    data = a.encode(dict(selection_sha256=a.PARENT, training_approved=False, files={}))
    p.write_bytes(data)
    assert a.pinned("splits", a.sha(data)) == json.loads(data)
    p.write_bytes(data + b" ")
    with pytest.raises(ValueError):
        a.pinned("splits", a.sha(data))
    p.write_bytes(a.encode(dict(selection_sha256=a.PARENT, training_approved=True)))
    with pytest.raises(ValueError, match="approved"):
        a.pinned("splits", a.sha(p.read_bytes()))


def test_scope_and_development_independent_bindings(monkeypatch):
    rows = [
        dict(
            sha256=str(i),
            page_index=2,
            owner=[str(i), 2],
            use="bill",
            role="F",
            training_approved=False,
            split="train",
            development_eligible=True,
        )
        for i in range(199)
    ]
    db = SimpleNamespace(
        selected={a.address(r): dict(r, raster_sha256=RASTER) for r in rows},
        pages={a.address(r): dict(raster_sha256=RASTER, logical_index=0) for r in rows},
    )
    transforms = {k: dict(training_approved=False, raster_sha256=RASTER) for k in db.selected}
    dev = [dict(r, stratum="test", raster_sha256=RASTER, logical_index=0) for r in rows]
    monkeypatch.setattr(a, "pinned", lambda *args: {"files": {}})
    monkeypatch.setattr(a, "table", lambda path, *args: rows if path.name == "splits" else dev)
    groups = a.scope(db, transforms)
    assert len(a.development(db, groups)) == len(rows)
    for field, value in (
        ("role", "R"),
        ("logical_index", 2),
        ("split", "val"),
        ("training_approved", True),
        ("development_eligible", False),
        ("raster_sha256", "other"),
    ):
        old = deepcopy(dev[0])
        dev[0][field] = value
        with pytest.raises(ValueError):
            a.development(db, groups)
        dev[0] = old
    dev.pop()
    with pytest.raises(ValueError, match="Missing"):
        a.development(db, groups)
    transforms[a.address(rows[0])]["training_approved"] = True
    with pytest.raises(ValueError, match="scope"):
        a.scope(db, transforms)


def test_exposed_requires_unique_bound_faces(tmp_path, monkeypatch):
    raster = tmp_path / "mock"
    raster.write_bytes(b"synthetic raster")
    payload = a.encode([dict(tag="G03_sample", raster_wsl=str(raster))])
    a.PANEL.write_bytes(payload)
    monkeypatch.setattr(a, "PANEL_SHA", a.sha(payload))
    monkeypatch.setattr(a, "EXPOSED", ("G03",))
    item = dict(raster_sha256=a.sha(raster.read_bytes()), use="bill", role="F", split="train")
    db = SimpleNamespace(selected={FACE: item})
    assert a.exposed(db) == {FACE: "G03"}
    db.selected[NEW] = item
    with pytest.raises(ValueError):
        a.exposed(db)
    del db.selected[NEW]
    item["split"] = "val"
    with pytest.raises(ValueError, match="scope"):
        a.exposed(db)


def test_rejected_endpoint_replays_once_and_cannot_repeat_old_route(corpus, offline, monkeypatch):
    page, image = corpus.page(NEW), corpus.image(NEW)
    raw = a.transport.prepare(a.payload(page, image), by_price=True)
    order = json.loads(raw)
    assert order["provider"].pop("ignore") == ["primalabs"]
    original = json.dumps(order, ensure_ascii=False, separators=(",", ":")).encode()
    failed = entry(corpus, NEW, status="missing_reasoning")
    failed[1]["request_sha256"] = a.sha(original)
    failed = (*failed[:4], dict(provider="PrimaLabs", reasoning_tokens=0))
    offline.append(failed)
    assert a.verify_lineage(NEW, page, image, offline) == "quarantined_route"
    posted = []

    def mock(client, key, raster, wire, attempt):
        assert wire == raw and key == NEW and attempt == 2
        posted.append(key)
        return 2, "answered", answer(valid_content()), 1

    monkeypatch.setattr(a.transport, "submit", mock)
    a.acquire(corpus, [NEW], 1, True)
    assert posted == [NEW]
    corrected = entry(corpus, NEW, serial=2, attempt=2, content=valid_content())
    offline.append(corrected)
    assert a.verify_lineage(NEW, page, image, offline) == "blind"
    a.acquire(corpus, [NEW], 1, True)
    assert posted == [NEW]
    corrected[1]["request_sha256"] = a.sha(original)
    with pytest.raises(ValueError, match="reroute"):
        a.verify_lineage(NEW, page, image, offline)
