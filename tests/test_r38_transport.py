"""Entirely synthetic transport. A second guard prevents live ledger access."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from functools import partial
from threading import Barrier

import httpx
import pytest
from PIL import Image

from scripts.r38_supervision import reader, transport
from scripts.r38_supervision.store import PARENT, sha

KEY = ("a" * 64, 4)
RASTER = "b" * 64
SECRET = "PRIVATE_SYNTHETIC_SENTINEL"


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    """Use a fresh ledger for every test, including submit's bound defaults."""
    path = tmp_path / "test.sqlite3"
    connect = sqlite3.connect

    def private_only(database, *args, **kwargs):
        assert database == path, "Attempted to access a non-test ledger"
        return connect(database, *args, **kwargs)

    def reject_wire(*args, **kwargs):
        raise AssertionError("Only a mock transport may handle these requests")

    monkeypatch.setattr(sqlite3, "connect", private_only)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject_wire)
    monkeypatch.setattr(transport, "DB", path)
    for fn in ("init", "reserve", "finish", "records"):
        monkeypatch.setattr(transport, fn, partial(getattr(transport, fn), path=path))
    transport.init()
    return path


@pytest.fixture
def body():
    page = dict(
        deskew_wh=[120, 120],
        ocr_lines=[
            dict(
                native_idx=0,
                text=SECRET + " 貨",
                conf=0.99,
                box_raw=[1, 2, 60, 20],
                box_deskewed=[1, 2, 60, 20],
            )
        ],
    )
    return reader.build_request(page, Image.new("RGB", (120, 120), "white"))


def response():
    return dict(
        id="gen-123-test",
        provider="Mock",
        model=reader.MODEL_ID,
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    role="assistant",
                    content='{"ok":true}',
                    reasoning=SECRET,
                    reasoning_details=[{"text": SECRET}],
                ),
            )
        ],
        usage=dict(
            prompt_tokens=30,
            completion_tokens=24,
            cost=0.0000019,
            completion_tokens_details=dict(reasoning_tokens=10),
        ),
        debug=SECRET,
    )


def submit(raw, outcome):
    sent = []

    def mock(request):
        sent.append(request)
        assert request.method == "POST"
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.content == raw
        # Already committed before the provider sees the request.
        pending = list(transport.records())
        assert pending[-1][2:] == ("pending", transport.RESERVE, None)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with httpx.Client(
        transport=httpx.MockTransport(mock),
        headers={"Authorization": "Bearer " + SECRET},
        trust_env=False,
    ) as client:
        result = transport.submit(client, KEY, RASTER, raw, 1)
    assert len(sent) == 1
    serial, status, data, cost = result
    [(i, binding, recorded, paid, saved)] = list(transport.records())
    assert (i, recorded, paid, saved) == (serial, status, cost, data)
    assert binding == dict(
        selection=PARENT,
        sha256=KEY[0],
        page_index=KEY[1],
        raster=RASTER,
        request_sha256=sha(raw),
        attempt=1,
    )
    return status, data, cost


def test_wire_caps_order_and_zdr(body):
    before = deepcopy(body)
    raw = transport.prepare(body)
    request = json.loads(raw)
    assert raw == transport.prepare(body) and body == before
    assert request["model"] == reader.MODEL_ID == "deepseek/deepseek-v4.1-flash-1214"
    assert request["max_tokens"] == transport.OUTPUT_LIMIT == 65536
    assert request["reasoning"] == {"effort": "xhigh"} and "temperature" not in request
    assert request["provider"] == dict(
        zdr=True,
        data_collection="deny",
        require_parameters=True,
        max_price=dict(prompt=0.15, completion=0.6, image=0, request=0),
        quantizations=["fp8", "bf16"],
        sort="throughput",
    )
    assert transport.NANO == 10**9
    assert transport.RESERVE == 1048576 * 150 + 65536 * 600
    assert transport.LIMIT == 63 * transport.NANO
    system, user = request["messages"]
    assert system["role"] == "system" and user == body["messages"][1]
    assert SECRET not in system["content"] and SECRET in user["content"][0]["text"]
    assert "貨".encode() in raw
    grammar = request["response_format"]["json_schema"]
    assert grammar["strict"] is True
    order = list(grammar["schema"]["properties"])
    assert order.index("regions") < order.index("cargo_logical_records")
    contract = json.dumps(reader.Observation.model_json_schema(), separators=(",", ":"))
    assert system["content"].endswith(contract)


def test_schema_order_is_enforced(body):
    expected = transport.prepare(body)

    def reverse(value):
        if isinstance(value, dict):
            return {k: reverse(v) for k, v in reversed(value.items())}
        if isinstance(value, list):
            return list(map(reverse, value))
        return value

    body["response_format"] = reverse(body["response_format"])
    assert transport.prepare(body) == expected


def test_price_route_retains_privacy_and_stricter_charge_limit(body):
    baseline = json.loads(transport.prepare(body))
    raw = transport.prepare(body, by_price=True)
    budget = json.loads(raw)
    assert budget["provider"] == dict(
        zdr=True,
        data_collection="deny",
        require_parameters=True,
        max_price=dict(prompt=0.15, completion=0.3, image=0, request=0),
        sort="price",
        ignore=["primalabs"],
    )
    assert baseline | {"provider": budget["provider"]} == budget
    status, _, cost = submit(raw, httpx.Response(200, json=response()))
    assert (status, cost) == ("answered", 1900)
    assert json.loads(transport.prepare(body)) == baseline


def test_redirect_does_not_forward_sensitive_payload(body):
    sent = []

    def redirect(request):
        sent.append(request)
        assert len(sent) == 1 and str(request.url) == transport.URL
        return httpx.Response(
            307,
            headers={"Location": "https://untrusted.invalid/"},
            json={"error": {"code": 307, "message": SECRET}},
        )

    with httpx.Client(
        transport=httpx.MockTransport(redirect), follow_redirects=True, trust_env=False
    ) as client:
        _, status, record, cost = transport.submit(
            client, KEY, RASTER, transport.prepare(body, by_price=True), 1
        )
    assert len(sent) == 1 and status == "http_error" and cost == transport.RESERVE
    assert SECRET not in json.dumps(record)


@pytest.mark.parametrize(
    "change", ["grammar", "model", "provider", "reasoning", "tokens", "format"]
)
def test_reject_request_override(body, change):
    if change == "grammar":
        body["response_format"]["json_schema"]["strict"] = False
    elif change == "format":
        body["response_format"]["type"] = "json_object"
    elif change == "model":
        body["model"] = "unapproved"
    elif change == "provider":
        body["provider"] = {"zdr": False}
    elif change == "reasoning":
        body["reasoning"]["effort"] = "low"
    else:
        body["max_tokens"] += 1
    with pytest.raises(ValueError):
        transport.prepare(body)
    assert list(transport.records()) == []


@pytest.mark.parametrize("by_price", [False, True])
@pytest.mark.parametrize(
    "change",
    ["zdr", "retention", "max_price", "model", "tokens", "redirect", "duplicate", "schema"],
)
def test_submit_cannot_bypass_prepare(body, change, by_price):
    payload = json.loads(transport.prepare(body, by_price=by_price))
    if change == "zdr":
        del payload["provider"]["zdr"]
    elif change == "retention":
        payload["provider"]["data_collection"] = "allow"
    elif change == "max_price":
        payload["provider"]["max_price"]["completion"] = 0.6 if by_price else 0.61
    elif change == "model":
        payload["model"] = "unapproved"
    elif change == "tokens":
        payload["max_tokens"] += 1
    elif change == "schema":
        props = payload["response_format"]["json_schema"]["schema"]["properties"]
        props["regions"] = props.pop("regions")
    elif change == "redirect":
        payload["models"] = ["alternate"]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    if change == "duplicate":
        raw = raw.replace(b'"zdr":true', b'"zdr":false,"zdr":true')
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda r: pytest.fail("Unsafe send")), trust_env=False
        ) as client,
        pytest.raises(ValueError),
    ):
        transport.submit(client, KEY, RASTER, raw, 1)
    assert not list(transport.records())


def test_answered_redaction(body, ledger, capsys):
    raw = transport.prepare(body)
    status, data, cost = submit(raw, httpx.Response(200, json=response()))
    assert status == "answered" and cost == 1900
    assert data["content"] == '{"ok":true}' and data["reasoning_tokens"] == 10
    assert "reasoning" not in data and "reasoning_details" not in data
    assert SECRET not in json.dumps(list(transport.records()))
    assert SECRET.encode() not in ledger.read_bytes()
    assert SECRET not in str(capsys.readouterr())


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("finish_reason", "length", "incomplete"),
        ("finish_reason", "content_filter", "incomplete"),
        ("content", None, "incomplete"),
        ("content", "", "incomplete"),
        ("content", "  \n", "incomplete"),
        ("reasoning_tokens", 0, "missing_reasoning"),
        ("reasoning_tokens", True, "missing_reasoning"),
        ("reasoning_tokens", None, "missing_reasoning"),
        ("model", "other", "wrong_model"),
    ],
)
def test_billable_nonanswers_settle_once(body, field, value, expected):
    result = response()
    if field == "finish_reason":
        result["choices"][0][field] = value
    elif field == "content":
        result["choices"][0]["message"][field] = value
    elif field == "reasoning_tokens":
        result["usage"]["completion_tokens_details"][field] = value
    else:
        result[field] = value
    status, data, cost = submit(transport.prepare(body), httpx.Response(200, json=result))
    assert status == expected and cost == 1900 and SECRET not in json.dumps(data)


@pytest.mark.parametrize("reasoning", [1.5, {"details": SECRET}, SECRET])
def test_invalid_reasoning_never_reaches_ledger(body, ledger, reasoning):
    payload = response()
    payload["usage"]["completion_tokens_details"]["reasoning_tokens"] = reasoning
    status, data, cost = submit(transport.prepare(body), httpx.Response(200, json=payload))
    assert (status, cost) == ("missing_reasoning", 1900)
    assert data["reasoning_tokens"] is None
    assert SECRET.encode() not in ledger.read_bytes()


@pytest.mark.parametrize(
    "outcome",
    [
        httpx.ReadTimeout(SECRET),
        httpx.ConnectError(SECRET),
        httpx.Response(200, content=SECRET),
        httpx.Response(503, content=SECRET),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"usage": None}),
    ],
)
def test_no_retry_when_billing_uncertain(body, outcome):
    status, data, cost = submit(transport.prepare(body), outcome)
    assert status == "unconfirmed" and cost == transport.RESERVE
    assert SECRET not in json.dumps(data)


@pytest.mark.parametrize("code", [200, 400, 429, 503])
@pytest.mark.parametrize("value", [429, SECRET, {"message": SECRET}])
def test_provider_failure_never_echoes_private_data(body, ledger, code, value):
    result = dict(
        error=dict(code=value, message=SECRET, metadata=dict(raw=SECRET)), usage=dict(cost=0)
    )
    status, data, cost = submit(transport.prepare(body), httpx.Response(code, json=result))
    assert status == "http_error" and cost == transport.RESERVE
    assert SECRET not in json.dumps(data) and SECRET.encode() not in ledger.read_bytes()


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        ("0", 0),
        ("0.0", 0),
        ("1e-1000000000", 1),
        ("0.00000000001", 1),
        ("0.00000000100000000000000000000000000001", 2),
        ("0.00000345000001", 3451),
        ("0.196608", 196608000),
        ("true", None),
        ("null", None),
        ('"0"', None),
        ("-0.00000000001", None),
        ("0.1966080001", None),
        ("0.196608000000000000000000000000000000001", None),
        ('0.2,"cost":0', None),
    ],
)
def test_exact_cost_and_untrusted_values(body, number, expected):
    result = response()
    result["usage"]["cost"] = "<replace>"
    payload = json.dumps(result).replace('"<replace>"', number)
    status, _, cost = submit(transport.prepare(body), httpx.Response(200, text=payload))
    if expected is None:
        with pytest.raises(ValueError):
            transport.extract(httpx.Response(200, text=payload))
        assert status == "unconfirmed" and cost == transport.RESERVE
    else:
        assert status == "answered" and cost == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", {"text": SECRET}),
        ("model", [SECRET]),
        ("provider", None),
        ("prompt_tokens", True),
        ("prompt_tokens", -1),
        ("completion_tokens", {"text": SECRET}),
        ("finish_reason", {"error": SECRET}),
    ],
)
def test_malformed_provider_metadata(body, field, value):
    payload = response()
    if field in ("prompt_tokens", "completion_tokens"):
        payload["usage"][field] = value
    elif field == "finish_reason":
        payload["choices"][0][field] = value
    else:
        payload[field] = value
    with pytest.raises(ValueError) as exc:
        transport.extract(httpx.Response(200, json=payload))
    assert SECRET not in str(exc.value)
    status, data, cost = submit(transport.prepare(body), httpx.Response(200, json=payload))
    assert status == "unconfirmed" and cost == transport.RESERVE and SECRET not in json.dumps(data)


def test_duplicate_binding_rejected_before_provider(body):
    raw = transport.prepare(body)
    submit(raw, httpx.Response(200, json=response()))
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda r: pytest.fail("Repeated request")),
            trust_env=False,
        ) as client,
        pytest.raises((ValueError, sqlite3.IntegrityError)),
    ):
        transport.submit(client, KEY, RASTER, raw, 1)
    assert len(list(transport.records())) == 1


def test_process_interrupt_leaves_pending_reservation(body):
    class Interrupted(BaseException):
        pass

    def interrupt(request):
        raise Interrupted

    raw = transport.prepare(body)
    with (
        httpx.Client(transport=httpx.MockTransport(interrupt), trust_env=False) as client,
        pytest.raises(Interrupted),
    ):
        transport.submit(client, KEY, RASTER, raw, 1)
    [(_, _, status, cost, result)] = list(transport.records())
    assert (status, cost, result) == ("pending", transport.RESERVE, None)


def test_exhausted_budget_never_dispatches(monkeypatch, body):
    monkeypatch.setattr(transport, "LIMIT", transport.RESERVE - 1)
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda r: pytest.fail("Overspend")),
            trust_env=False,
        ) as client,
        pytest.raises(ValueError, match="Budget"),
    ):
        transport.submit(client, KEY, RASTER, transport.prepare(body), 1)
    assert not list(transport.records())


@pytest.mark.parametrize("omit", ["cost", "usage", "details", "provider", "choices", "message"])
def test_omitted_fields(body, omit):
    result = response()
    if omit == "cost":
        del result["usage"]["cost"]
    elif omit == "details":
        del result["usage"]["completion_tokens_details"]
    elif omit == "message":
        del result["choices"][0]["message"]
    else:
        del result[omit]
    status, _, cost = submit(transport.prepare(body), httpx.Response(200, json=result))
    if omit == "details":
        assert status == "missing_reasoning" and cost == 1900
    else:
        assert status == "unconfirmed" and cost == transport.RESERVE


def test_concurrent_reservations_cannot_exceed_budget(monkeypatch):
    monkeypatch.setattr(transport, "LIMIT", 3 * transport.RESERVE)
    start = Barrier(10)

    def book(i):
        start.wait(timeout=10)
        try:
            return transport.reserve({"n": i})
        except ValueError as exc:
            assert "budget" in str(exc).lower()
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        booked = [i for i in pool.map(book, range(10)) if i is not None]
    assert len(set(booked)) == len(booked) == 3
    assert sum(row[3] for row in transport.records()) == transport.LIMIT
    transport.init()
    with pytest.raises(ValueError, match="Budget"):
        transport.reserve({"next": 1})
    transport.finish(booked[0], "answered", {}, cost=0)
    transport.reserve({"next": 2})
    assert sum(row[3] for row in transport.records()) == transport.LIMIT


def test_concurrent_replay_has_one_reservation():
    start = Barrier(8)

    def book(_):
        start.wait(timeout=10)
        try:
            return transport.reserve({"n": 0})
        except sqlite3.IntegrityError:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        booked = [i for i in pool.map(book, range(8)) if i is not None]
    assert len(booked) == 1
    assert list(transport.records()) == [(booked[0], {"n": 0}, "pending", transport.RESERVE, None)]


def test_duplicate_binding_and_settlement(ledger):
    serial = transport.reserve({"n": 0})
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        transport.reserve({"n": 0})
    for cost in (-1, True, transport.RESERVE + 1):
        with pytest.raises(ValueError):
            transport.finish(serial, "answered", {}, cost=cost)
    with pytest.raises(ValueError):
        transport.finish(serial, "pending", {}, cost=0)
    transport.finish(serial, "answered", {"ok": True}, cost=1)
    with pytest.raises(ValueError):
        transport.finish(serial, "answered", {}, cost=0)
    with closing(sqlite3.connect(ledger)) as conn, conn:
        conn.execute("UPDATE calls SET result='{}'")
    with pytest.raises(ValueError):
        list(transport.records())


@pytest.mark.parametrize(
    "operation",
    [
        "update calls set cost=0",
        "update calls set binding='{}'",
        "update calls set status='pending'",
        "delete from calls",
    ],
)
def test_accounting_immutable(ledger, operation):
    serial = transport.reserve({"n": 1})
    transport.finish(serial, "answered", {"ok": True}, cost=19)
    with closing(sqlite3.connect(ledger)) as conn, conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(operation)
    assert list(transport.records()) == [(serial, {"n": 1}, "answered", 19, {"ok": True})]


def test_stalled_consumer_does_not_hold_database_lock(ledger):
    a, b = [transport.reserve({"n": n}) for n in (1, 2)]
    source = transport.records()
    assert next(source)[0] == a
    with closing(sqlite3.connect(ledger, timeout=0)) as db, db:
        db.execute("begin exclusive")
    transport.finish(b, "answered", {}, cost=1)
    assert next(source)[2] == "pending"
    assert list(transport.records())[-1][2] == "answered"


def test_lock_preserves_reservation_and_detaches_result(ledger, monkeypatch):
    i = transport.reserve({"n": 1})
    connect = sqlite3.connect

    def immediate(db, timeout):
        return connect(db, timeout=0)

    monkeypatch.setattr(sqlite3, "connect", immediate)
    with closing(connect(ledger)) as db, db:
        db.execute("begin immediate")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            transport.finish(i, "answered", {"content": "synthetic"}, cost=1)
    detached = json.loads((ledger.with_suffix(".uncommitted") / f"{i}.json").read_bytes())
    assert detached == dict(
        serial=i,
        status="answered",
        cost=1,
        response={"content": "synthetic"},
        digest=sha(transport.encode({"content": "synthetic"})),
    )
    assert list(transport.records()) == [(i, {"n": 1}, "pending", transport.RESERVE, None)]


@pytest.mark.parametrize(
    "status,raw,digest",
    [
        ("pending", "x", None),
        ("pending", None, "x"),
        ("answered", None, "x"),
        ("answered", "x", None),
    ],
)
def test_reject_broken_bodies_even_with_covering_index(ledger, status, raw, digest):
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute(
            "insert into calls (binding,status,cost,result,digest) values(?,?,?,?,?)",
            ("{}", status, transport.RESERVE, raw, digest),
        )
        assert transport.capacity(db)[2]
    with pytest.raises(ValueError, match="Corrupt ledger"):
        transport.reserve({"n": 2})
