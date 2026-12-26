"""Simulate review requests with synthetic frames, a scratch ledger and no provider access."""

import json
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

pytest.importorskip("cv2", reason="Review acquisition uses upright Paddle frames")

from scripts.r38_refine import recheck as rc
from scripts.r38_supervision import transport

A, B = ("a" * 64, 2), ("b" * 64, 3)
SECRET = "PRIVATE_EXAMPLE_OCR"
TOKEN = "SYNTHETIC_OFFLINE_KEY"


def synthetic(key):
    box = [0, 0, 45, 12]
    page = dict(
        pdf_id="omit_pdf",
        page_index=0,
        n_pages=1,
        source_sha256=key[0],
        source_page_index=key[1],
        raster_sha256="c" * 64,
        page_sha256="d" * 64,
        ocr_pipeline="engine",
        clockwise_degrees=0,
        raster_only=False,
        width_raw=60,
        height_raw=40,
        effective_dpi=200,
        raster_renderer="test",
        raster_pdf_rotation=0,
        role="F",
        use="bill",
        split="train",
        training_approved=False,
        ocr_lines=[
            dict(
                native_idx=0,
                text=SECRET + str(key[1]),
                detection_index=0,
                box_raw=box,
                box_deskewed=box,
                conf=1,
                polygon_raw=[],
            )
        ],
        deskew_wh=[60, 40],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
    )
    cell = dict(
        id="R01", semantic_role="bl_number", region_kind="ref_box", orientation="horizontal"
    )
    source = dict(sha256=key[0], page_index=key[1])
    proposal = dict(
        **{k: v for k, v in page.items() if k != "ocr_lines"},
        regions=[
            dict(
                cell,
                box_norm_canonical=[0, 0, 1, 1],
                static_line_ids=[],
                clerk_line_ids=[0],
                mixed_line_ids=[],
                unresolved_line_ids=[],
                mixed_line_splits=[],
            )
        ],
        native_ref=dict(source, record_sha256=rc.controls._raw_hash(page)),
        split_binding=dict(
            source,
            split="train",
            use="bill",
            training_approved=False,
            development_eligible=True,
            disposition="development",
        ),
        control_line_ids=[0],
        control_spans=1,
        reader_errors=[],
        page_role="cover_bl",
        cargo_logical_records=[],
    )
    proposal["proposal_sha256"] = rc.sha(rc.encode(proposal))
    output = dict(
        page_role="cover_bl",
        page_evidence="Titled face",
        splits=[],
        cargo=[],
        unresolved_cargo=[],
        regions=[
            dict(
                cell,
                instance="primary",
                peer=None,
                evidence="Top right number field",
                fixed=[],
                issuer=[],
                entry=[0],
                counter=[],
                status=[],
                notice=[],
                unresolved=[],
            )
        ],
    )
    return page, proposal, output


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Use real reservation, settlement and snapshot checks against isolated SQLite."""

    def forbidden(*args, **kwargs):
        pytest.fail("Attempted real transport")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    scratch = tmp_path / "calls.sqlite3"
    transport.init(scratch)
    monkeypatch.setattr(transport, "DB", scratch)
    for name in ("reserve", "records", "finish", "init"):
        monkeypatch.setattr(transport, name, partial(getattr(transport, name), path=scratch))
    seed = dict(selection=rc.PARENT, sha256=A[0], page_index=A[1], attempt=1)
    transport.finish(transport.reserve(seed), "answered", {}, cost=19)
    prefix = list(transport.records())
    meta = dict(counts=dict(calls=1), ledger_sha256=rc.sha(rc.encode(prefix)))
    monkeypatch.setattr(rc.scope, "original", lambda: meta)

    data = {k: synthetic(k) for k in (A, B)}
    image = np.zeros((40, 60, 3), np.uint8)
    corpus = SimpleNamespace(page=lambda k: data[k][0], image=lambda k: image, pilot={})
    checked = []

    def lane(name):
        assert name == "prior"
        return list(data)

    plan = SimpleNamespace(
        original={k: v[1] for k, v in data.items()}, lane=lane, guard=checked.append
    )
    monkeypatch.setattr(rc.acquire, "Corpus", lambda: corpus)
    monkeypatch.setattr(rc.scope, "Plan", lambda c: plan)

    def spans(k, page):
        assert page is data[k][0]
        return [dict(native_idx=0, start=0, end=len(SECRET), text=SECRET)]

    monkeypatch.setattr(rc.controls, "Controls", lambda: SimpleNamespace(spans=spans))
    monkeypatch.setattr(rc.pool, "os", SimpleNamespace(environ={"OPENROUTER_API_KEY": TOKEN}))

    responses = []
    sent = []

    def post(url, *, content, follow_redirects):
        assert url == transport.URL and follow_redirects is False
        pending = [entry for entry in transport.records() if entry[2] == "pending"]
        assert len(pending) == 1 and pending[0][3] == transport.RESERVE
        assert pending[0][1]["request_sha256"] == rc.sha(content)
        sent.append(json.loads(content))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    client = SimpleNamespace(post=post)

    def connect(*, timeout, trust_env, headers, event_hooks):
        assert len(event_hooks["request"]) == 1
        assert timeout > 0 and trust_env is False
        assert headers == {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"}
        return nullcontext(client)

    monkeypatch.setattr(rc.pool, "httpx", SimpleNamespace(Client=connect))

    def raw(k=A, errors=None):
        p, r, _ = data[k]
        return rc.payload(p, r, image, errors)

    def bind(k=A, body=None, attempt=1):
        p, r, _ = data[k]
        return rc.binding(p, r, raw(k) if body is None else body, attempt)

    def replay(entries, k=A):
        p, r, _ = data[k]
        return rc.replay(p, r, image, entries, spans(k, p))

    return SimpleNamespace(
        data=data,
        client=client,
        raw=raw,
        bind=bind,
        replay=replay,
        responses=responses,
        sent=sent,
        checked=checked,
        meta=meta,
    )


def answer(content, *, tokens=8, model=rc.reader.MODEL_ID, reason="stop", cost=0.0000000012):
    return httpx.Response(
        200,
        json=dict(
            id="mock",
            model=model,
            provider="synthetic",
            choices=[dict(message=dict(content=json.dumps(content)), finish_reason=reason)],
            usage=dict(
                completion_tokens_details=dict(reasoning_tokens=tokens),
                prompt_tokens=33,
                completion_tokens=21,
                cost=cost,
            ),
        ),
    )


def test_dry_run_resume_and_budget_evidence(offline, capsys):
    mock = offline
    rc.run(1, None, False, False)
    assert not mock.sent and len(rc.scope.snapshot()) == 1
    assert mock.checked == [A, B, A, B]
    mock.responses.extend(answer(mock.data[k][2]) for k in (A, B))
    rc.run(1, 1, False, True)
    entries = rc.index(rc.scope.snapshot())
    assert list(entries) == [A] and len(mock.sent) == 1
    request = mock.sent[0]
    assert request["provider"] == transport.routing(True)
    assert request["response_format"]["json_schema"]["strict"] is True
    assert request["reasoning"] == {"effort": "xhigh"}
    assert request["max_tokens"] == transport.OUTPUT_LIMIT
    assert "omit_pdf" not in json.dumps(request)
    assert (
        json.dumps(rc.adjudicate_schema.Review.model_json_schema(), separators=(",", ":"))
        in request["messages"][0]["content"]
    )
    record = mock.replay(entries[A])
    assert record["cost_or_reservation_nano"] == 2
    assert record["decisions"] and record["previous_attempt"] is None
    assert record["training_approved"] is False
    assert record["binding"] == mock.bind()
    assert record["response_sha256"] == rc.sha(rc.encode(entries[A][0][-1]))
    assert not record["errors"] and not record["review_reasons"]
    rc.run(1, None, True, True)
    assert len(mock.sent) == 1
    rc.run(1, None, False, True)
    rc.run(1, None, False, True)
    assert len(mock.sent) == 2
    assert set(rc.index(rc.scope.snapshot())) == {A, B}
    assert sum(e[3] for e in rc.scope.snapshot()) == 23
    logged = capsys.readouterr()
    assert all(x not in logged.out + logged.err for x in (SECRET, TOKEN))


def test_one_answered_repair_only(offline):
    mock = offline
    # Structural failures, not contradictory historical controls, can trigger repair.
    corrected = mock.data[A][2]
    corrected["regions"][0].update(entry=[], fixed=[0])
    mock.responses.extend([answer({"do_not_echo": True}), answer(corrected)])
    rc.run(1, 1, False, True)
    first = mock.replay(rc.index(rc.scope.snapshot())[A])
    assert first["errors"] and first["decisions"] is None
    rc.run(1, None, True, True)
    rc.run(1, None, True, True)
    rows = rc.index(rc.scope.snapshot())[A]
    assert [row[1]["attempt"] for row in rows] == [1, 2]
    assert len(mock.sent) == 2
    feedback = mock.sent[1]["messages"][-1]
    assert feedback["role"] == "user" and "schema_mismatch" in feedback["content"]
    assert "do_not_echo" not in feedback["content"] and SECRET not in feedback["content"]
    second = mock.replay(rows)
    assert second["previous_attempt"] == first and second["decisions"]
    assert second["diagnostics"]["conflicting_native_ids"] == [0]
    assert "positive_entry_conflict=0" in second["review_reasons"]
    assert not second["training_approved"]
    with pytest.raises(ValueError, match="Unjustified"):
        mock.replay([*rows, rows[-1]])


def test_repeated_invalid_repair_is_terminal(offline):
    mock = offline
    bad = mock.data[A][2]
    bad["regions"][0]["entry"] = [0, 0]
    mock.responses.extend([answer(bad), answer(bad)])
    for repair in (False, True, True):
        rc.run(1, 1, repair, True)
    assert len(mock.sent) == 2
    assert "duplicate_native" in mock.sent[-1]["messages"][-1]["content"]
    assert mock.replay(rc.index(rc.scope.snapshot())[A])["errors"] == ["duplicate_native=[0]"]


@pytest.mark.parametrize(
    "response,status,cost",
    [
        (httpx.ReadTimeout(SECRET), "unconfirmed", transport.RESERVE),
        (httpx.Response(502, json={"error": SECRET}), "http_error", transport.RESERVE),
        (httpx.Response(200, text="not json"), "unconfirmed", transport.RESERVE),
        (answer({}, cost=100), "unconfirmed", transport.RESERVE),
        (answer({}, reason="length"), "incomplete", 2),
        (answer({}, model="other"), "wrong_model", 2),
        (answer({}, tokens=0), "missing_reasoning", 2),
    ],
)
def test_uncertain_or_unusable_never_repaired(offline, response, status, cost):
    mock = offline
    mock.responses.append(response)
    outcome = rc.submit(mock.client, mock.bind(), mock.raw())
    assert outcome == rc.scope.snapshot()[-1]
    assert outcome[2:4] == (status, cost) and SECRET not in str(outcome[-1])
    assert mock.replay([outcome])["errors"] == ["api:" + status]
    rc.run(1, None, True, True)
    assert len(mock.sent) == 1
    with pytest.raises(ValueError, match="Unjustified"):
        mock.replay([outcome, outcome])


def test_budget_blocks_post_and_pending_cannot_resume(offline, monkeypatch):
    mock = offline
    monkeypatch.setattr(transport, "LIMIT", transport.RESERVE + 18)
    with pytest.raises(rc.pool.BudgetBlocked, match="Insufficient budget"):
        rc.run(1, 1, False, True)
    assert not mock.sent
    monkeypatch.setattr(transport, "LIMIT", transport.RESERVE + 19)
    transport.reserve(mock.bind())
    with pytest.raises(ValueError, match="Pending review"):
        rc.run(1, None, False, True)
    assert not mock.sent
    with pytest.raises(ValueError, match="Unsettled"):
        rc.scope.snapshot(through=2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_tokens", 1),
        ("model", "other"),
        ("reasoning", {"effort": "high"}),
        ("provider", dict(transport.routing(True), zdr=False)),
        ("provider", dict(transport.routing(True), data_collection="allow")),
        ("provider", dict(transport.routing(True), ignore=[])),
        ("response_format", {"type": "json_object"}),
        ("new_field", True),
    ],
)
def test_reject_wire_mutations_before_reservation(offline, field, value):
    raw = rc.encode(dict(json.loads(offline.raw()), **{field: value}))
    with pytest.raises(ValueError, match="Bad cell review"):
        rc.submit(offline.client, offline.bind(body=raw), raw)
    assert not offline.sent and len(rc.scope.snapshot()) == 1


@pytest.mark.parametrize("key", ["task", "selection", "attempt", "request_sha256"])
def test_changed_control(offline, key):
    binding = offline.bind()
    binding[key] = "wrong"
    with pytest.raises(
        ValueError, match="Wrong review task" if key == "task" else "Bad cell review"
    ):
        rc.submit(offline.client, binding, offline.raw())
    assert len(rc.scope.snapshot()) == 1


@pytest.mark.parametrize(
    "key", ["proposal_sha256", "raster", "request_sha256", "sha256", "page_index"]
)
def test_replay_binds_page_and_original(offline, key):
    offline.responses.append(answer(offline.data[A][2]))
    entry = rc.submit(offline.client, offline.bind(), offline.raw())
    with pytest.raises(ValueError, match="Unjustified"):
        offline.replay([entry, entry])
    entry[1][key] = "wrong"
    with pytest.raises(ValueError, match="Detached review"):
        offline.replay([entry])


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "other"),
        ("finish_reason", "length"),
        ("reasoning_tokens", 0),
        ("reasoning_tokens", True),
    ],
)
def test_wrong_answer_metadata(offline, field, value):
    offline.responses.append(answer(offline.data[A][2]))
    entry = rc.submit(offline.client, offline.bind(), offline.raw())
    entry[-1][field] = value
    with pytest.raises(ValueError, match="Unusable"):
        offline.replay([entry])


@pytest.mark.parametrize(
    "change", [{"task": "other"}, {"selection": "other"}, {"first_page": []}, {"attempt": 2}]
)
def test_index_rejects_mixed_tasks_and_order(offline, change):
    row = (1, dict(offline.bind(), **change), "answered", 2, {})
    with pytest.raises(ValueError):
        rc.index([row])


def test_unknown_review_scope_and_tampered_prefix(offline):
    mocked = offline
    mocked.meta["ledger_sha256"] = "wrong"
    with pytest.raises(ValueError, match="lineage"):
        rc.run(1, None, False, True)
    mocked.meta["ledger_sha256"] = rc.sha(rc.encode(list(transport.records())))
    transport.reserve(dict(mocked.bind(), page_index=11))
    with pytest.raises(ValueError, match="Unexpected review scope"):
        rc.run(1, None, False, True)
    assert not mocked.sent


@pytest.mark.parametrize(
    "kind", ["unknown", "typed", "split_ref", "in_record", "repeat", "changed", "changed_error"]
)
def test_double_abstention_reconciles_only_redundant_whole_line_refs(kind):
    from scripts.r38_refine import abstention

    p, r, obj = synthetic(A)
    region = obj["regions"][0]
    region.update(entry=[], unresolved=[0])
    obj["unresolved_cargo"] = [0]
    if kind == "typed":
        region.update(unresolved=[], issuer=[0])
    if kind == "in_record":
        obj["unresolved_cargo"] = []
        obj["cargo"] = [
            dict(refs=[0], evidence="claim", record_type="goods_item", continuation="none")
        ]
    if kind == "split_ref":
        obj["unresolved_cargo"] = [[0, 0]]
    if kind == "repeat":
        obj["unresolved_cargo"] = [0, 0]
    data = dict(
        content=json.dumps(obj), model=rc.reader.MODEL_ID, finish_reason="stop", reasoning_tokens=10
    )
    entry = (5, {"key": "ref"}, "answered", 8, data)
    result = rc.validate(p, r, entry, [])
    review = dict(result, previous_attempt={"call_id": 4})
    assert not review["decisions"] and not abstention.candidate(result | {"previous_attempt": None})
    if kind == "split_ref":
        assert not abstention.candidate(review)
        return
    assert abstention.candidate(review)
    if kind in {"changed", "changed_error"}:
        if kind == "changed":
            data["content"] += " "
        else:
            review["errors"] = ["ambiguous_or_nonentry_ref=9"]
        with pytest.raises(ValueError):
            abstention.reconcile(p, r, [], review, entry)
        return
    original = rc.encode(review)
    derived, receipt = abstention.reconcile(p, r, [], review, entry)
    assert rc.encode(review) == original and data["content"] == json.dumps(obj)
    if kind == "unknown":
        assert receipt["lines"] == [0] and receipt["original_review_sha256"] == rc.sha(original)
        assert not derived["training_approved"] and not derived["errors"]
        d = derived["decisions"]
        assert d["ownership"][0]["spans"][0]["kind"] == "unresolved"
        assert d["cargo"] == d["unresolved_cargo"] == []
    else:
        assert receipt is None and derived == review


def test_original_sender_respects_focus_lock_and_retired_keys(offline, monkeypatch):
    x = offline
    with rc.focused._single_sender(True), pytest.raises(BlockingIOError):
        rc.run(1, None, False, True)
    rc.acquire.Corpus().pilot = {A: "exposed"}
    monkeypatch.setattr(rc.focused, "index", lambda records: {B: [object()]})
    rc.run(1, None, False, True)
    assert not x.sent
    for key in (A, B):
        transport.finish(
            transport.reserve(x.bind(key)),
            "answered",
            dict(model=rc.reader.MODEL_ID, reasoning_tokens=8, finish_reason="stop", content="{}"),
            cost=19,
        )
    rc.run(1, None, True, True)
    assert not x.sent


def test_band_rubric_does_not_change_archive_replay(offline):
    p, r, data = offline.data[A]
    response = answer(data)
    status, obj, cost = transport.extract(response)
    raw = rc.payload(p, r, np.zeros((40, 60, 3), np.uint8), None, units=None)
    b = offline.bind(body=raw)
    del b["region_units"]
    entry = (1, b, status, cost, obj)
    assert offline.replay([entry])["decisions"]
    b["region_units"] = rc.UNITS
    with pytest.raises(ValueError, match="Detached review"):
        offline.replay([entry])
