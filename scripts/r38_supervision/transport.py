"""One private, crash-conservative R38 spend ledger. No automatic network retries."""

from __future__ import annotations

import fcntl
import json
import sqlite3
from collections import deque
from contextlib import closing, contextmanager
from decimal import ROUND_CEILING, Decimal, localcontext

import httpx

from document_ocr.atomic import atomic_publish_bytes

from . import reader
from .store import PARENT, ROOT, check, encode, sha

URL = "https://openrouter.ai/api/v1/chat/completions"
DB = ROOT / "deepseek" / "calls.sqlite3"
NANO = 10**9
# Total R38 ceiling, inclusive of the pilot and every outstanding or unknown charge.
# At $41.722682 charged or reserved, another $11.375108 was available
# and authorized for targeted recovery. The final $10 extension is on top
# of the rounded-down cumulative $53, not a fresh allowance per run.
LIMIT = 63 * NANO
# $/million tokens. Charge the worst allowed combined context and all completion
# tokens independently until OpenRouter reports the actual cost.
PRICES = {"prompt": 0.15, "completion": 0.6, "image": 0, "request": 0}
OUTPUT_LIMIT = 65536
RESERVE = 1048576 * 150 + OUTPUT_LIMIT * 600
ROUTE = {"zdr": True, "data_collection": "deny", "require_parameters": True, "max_price": PRICES}


def routing(by_price):
    if by_price:
        return dict(
            ROUTE, sort="price", max_price=dict(PRICES, completion=0.30), ignore=["primalabs"]
        )
    return dict(ROUTE, sort="throughput", quantizations=["fp8", "bf16"])


def matches_price_request(raw, digest):
    """Verify both sides of the route quarantine. Never send the quarantined format."""
    if sha(raw) == digest:
        return True
    obj = json.loads(raw)
    check(obj["provider"] == routing(True), "Expected price route")
    del obj["provider"]["ignore"]
    return sha(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()) == digest


def prepare(body, *, by_price=False):
    check(
        body["model"] == reader.MODEL_ID
        and body["max_tokens"] == reader.MAX_TOKENS
        and body["reasoning"] == {"effort": "xhigh"}
        and body["response_format"]["type"] == "json_schema"
        and set(body)
        == {"model", "max_tokens", "temperature", "reasoning", "response_format", "messages"},
        "Unexpected paid request",
    )
    check(
        body["response_format"]["json_schema"] == reader.JSON_SCHEMA_SPEC, "Changed output grammar"
    )
    request = dict(
        body,
        provider=routing(by_price),
        response_format=dict(type="json_schema", json_schema=reader.JSON_SCHEMA_SPEC),
        max_tokens=OUTPUT_LIMIT,
    )
    del request["temperature"]
    system, *tail = request["messages"]
    # The grammar alone need not be visible to the reasoning model. Show the
    # compact form with named definitions once, in dependency order.
    contract = json.dumps(reader.Observation.model_json_schema(), separators=(",", ":"))
    system = dict(
        system,
        content=system["content"]
        + "\nUse the following exact output schema. Work through the page once in visual order. "
        "Resolve each line as you go, then check the ID partition and derive cargo records "
        "from the final cargo clerk and mixed sets only. Do not iterate over alternative "
        "transcriptions. Abstain locally where necessary.\n" + contract,
    )
    request["messages"] = [system, *tail]
    # Ordered generation matters. The region assignments come before cargo records.
    return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


_BAD_BODY = """(status='pending' and (result is not null or digest is not null))
              or (status!='pending' and (result is null or digest is null))"""


@contextmanager
def _writer(path):
    # SQLite's busy timeout counts time spent competing with other local
    # writers. Queue across WSL processes before starting that clock. This
    # lock is released on process death and is never held across HTTP.
    with path.with_suffix(".writer").open("ab") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        with closing(sqlite3.connect(path, timeout=60)) as db, db:
            yield db


def capacity(db):
    # One snapshot. Both the budget scan and the failure test run on small
    # indexes, without reading the sensitive response bodies on every poll.
    return db.execute(
        f"""select coalesce(sum(cost),0),count(*) filter(where status='pending'),
            count(*) filter(where typeof(cost)!='integer' or cost<0 or cost>?
             or status is null or (status='pending' and cost!=?))
            + exists(select 1 from calls where {_BAD_BODY}) from calls""",
        (RESERVE, RESERVE),
    ).fetchone()


def init(path=DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _writer(path) as db:
        db.execute("""create table if not exists calls (
            id integer primary key, created text default current_timestamp,
            binding text unique not null,
            status text not null, cost integer not null, result text, digest text)""")
        db.execute("create index if not exists by_spend on calls(status,cost)")
        db.execute(f"create index if not exists by_error on calls(status) where {_BAD_BODY}")
        db.execute("""create trigger if not exists preserve_spend before delete on calls
                       begin select raise(abort,'Cannot remove reservations'); end""")
        db.execute("""create trigger if not exists preserve_history before update on calls
                       when OLD.id != NEW.id or OLD.binding != NEW.binding
                       or OLD.created != NEW.created or NEW.cost<0 or NEW.cost>OLD.cost
                       or (OLD.status!='pending' and
                       (OLD.status!=NEW.status or OLD.cost!=NEW.cost or OLD.digest!=NEW.digest))
                       begin select raise(abort,'Invalid reservation change'); end""")


def reserve(binding, path=DB):
    with _writer(path) as db:
        db.execute("begin immediate")
        used, _, bad = capacity(db)
        check(not bad, "Corrupt ledger")
        check(used + RESERVE <= LIMIT, "Budget insufficient including pending requests")
        return db.execute(
            "insert into calls(binding,status,cost) values(?,?,?)",
            (encode(binding).decode(), "pending", RESERVE),
        ).lastrowid


def finish(serial, status, payload, cost=RESERVE, path=DB):
    result = encode(payload)
    check(type(cost) is int and 0 <= cost <= RESERVE and status != "pending", "Invalid settlement")
    try:
        with _writer(path) as db:
            n = db.execute(
                """update calls set status=?,cost=?,result=?,digest=?
                          where id=? and status='pending'""",
                (status, cost, result.decode(), sha(result), serial),
            ).rowcount
            check(n == 1, "Unknown or previously settled request")
    except sqlite3.OperationalError:
        # A detached response is neither a settlement nor permission to send
        # again. Keep the exact billable evidence available for investigation.
        atomic_publish_bytes(
            path.with_suffix(".uncommitted") / f"{serial}.json",
            encode(
                dict(serial=serial, status=status, cost=cost, response=payload, digest=sha(result))
            ),
        )
        raise


def records(path=DB):
    with closing(sqlite3.connect(path, timeout=60)) as db:
        # A paused iterator must not hold a read lock on a live spend ledger.
        rows = deque(
            db.execute("select id,binding,status,cost,result,digest from calls order by id")
        )
    while rows:
        i, b, status, cost, raw, digest = rows.popleft()
        check(
            type(cost) is int
            and 0 <= cost <= RESERVE
            and (
                (cost == RESERVE and raw is None and digest is None)
                if status == "pending"
                else isinstance(raw, str) and sha(raw.encode()) == digest
            ),
            "Corrupt response",
        )
        yield i, json.loads(b), status, cost, json.loads(raw) if raw else None


def _unique(items):
    result = dict(items)
    check(len(result) == len(items), "Duplicate wire keys")
    return result


def extract(response):
    d = response.json(parse_float=Decimal, object_pairs_hook=_unique)
    if response.status_code != 200 or "error" in d:
        return (
            "http_error",
            dict(http=response.status_code),
            RESERVE,
        )
    usage = d["usage"]
    actual = usage["cost"]
    check(isinstance(actual, Decimal) or type(actual) is int, "Unknown response cost")
    check(Decimal(actual).is_finite() and actual >= 0, "Invalid cost")
    check(actual <= Decimal(RESERVE) / NANO, "Unexpected charge")
    with localcontext() as ctx:
        ctx.rounding = ROUND_CEILING
        ctx.prec = len(Decimal(actual).as_tuple().digits) + 10
        cost = int((Decimal(actual) * NANO).to_integral_value(rounding=ROUND_CEILING))
    check(0 <= cost <= RESERVE, "Unexpected charge")
    (choice,) = d["choices"]
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens")
    if type(reasoning) is not int or reasoning < 0:
        reasoning = None
    content = choice["message"].get("content")
    check(
        all(
            isinstance(x, str) and x.strip()
            for x in (d["id"], d["model"], d["provider"], choice["finish_reason"])
        )
        and all(
            type(usage[x]) is int and usage[x] >= 0 for x in ("prompt_tokens", "completion_tokens")
        )
        and (content is None or isinstance(content, str)),
        "Invalid metadata",
    )
    data = dict(
        model=d["model"],
        generation_id=d["id"],
        provider=d["provider"],
        finish_reason=choice["finish_reason"],
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        reasoning_tokens=reasoning,
        content=content,
    )
    if d["model"] != reader.MODEL_ID:
        return "wrong_model", data, cost
    if choice["finish_reason"] != "stop" or not isinstance(content, str) or not content.strip():
        return "incomplete", data, cost
    if type(reasoning) is not int or reasoning <= 0:
        return "missing_reasoning", data, cost
    return "answered", data, cost


def pair_payload(messages):
    from .sequence_reader import JSON_SCHEMA_SPEC

    req = dict(
        model=reader.MODEL_ID,
        max_tokens=OUTPUT_LIMIT,
        reasoning={"effort": "xhigh"},
        provider=routing(True),
        response_format=dict(type="json_schema", json_schema=JSON_SCHEMA_SPEC),
        messages=messages,
    )
    return json.dumps(req, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def submit(client: httpx.Client, key, raster, raw: bytes, attempt: int, *, first_page=None):
    if first_page is not None:
        from .sequence_reader import JSON_SCHEMA_SPEC as schema

        check(
            len(first_page) == 3
            and type(first_page[1]) is int
            and tuple(first_page[:2]) != key
            and type(attempt) is int
            and attempt in (1, 2),
            "Invalid sequence binding",
        )
    else:
        schema = reader.JSON_SCHEMA_SPEC
    request = json.loads(raw, object_pairs_hook=_unique)
    check(
        set(request)
        == {"model", "max_tokens", "reasoning", "response_format", "provider", "messages"}
        and request["provider"] in (routing(True), routing(False))
        and request["provider"]["zdr"] is True
        and request["provider"]["require_parameters"] is True
        and request["model"] == reader.MODEL_ID
        and request["max_tokens"] == OUTPUT_LIMIT
        and request["reasoning"] == {"effort": "xhigh"}
        and json.dumps(request["response_format"])
        == json.dumps(dict(type="json_schema", json_schema=schema)),
        "Refusing unauthorized request",
    )
    del request
    binding = dict(
        selection=PARENT,
        sha256=key[0],
        page_index=key[1],
        raster=raster,
        request_sha256=sha(raw),
        attempt=attempt,
    )
    if first_page is not None:
        binding["first_page"] = list(first_page)
    serial = reserve(binding)
    try:
        response = client.post(URL, content=raw, follow_redirects=False)
        status, data, cost = extract(response)
    except (
        httpx.HTTPError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        # A timeout can be billable. Nothing except verified usage releases a reservation.
        status, data, cost = "unconfirmed", {"error_type": type(exc).__name__}, RESERVE
    finish(serial, status, data, cost)
    return serial, status, data, cost
