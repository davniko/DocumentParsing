"""The extra controls use the same inventory, parent, locks and billing as full reviews."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
from test_r38_focused import packet as packet
from test_r38_focused import private as private
from test_r38_focused import seal
from test_r38_revisit import KEY, LATER, THIRD, _data, known_form, pair
from test_r38_revisit import inventory as inventory

from scripts.r38_refine import attribute_review as ar
from scripts.r38_supervision.store import address, sha


@pytest.fixture
def scene(inventory):
    x = inventory
    for k, page in x.pages.items():
        p = x.proposals[k]
        page.update(deskew_M_inv=page["deskew_M_fwd"], inverse_error_px=0.0)
        poly = [[2, 10], [75, 10], [75, 18], [2, 18]]
        page["ocr_lines"][0].update(polygon_raw=poly, raw_box_corners_deskewed=poly)
        p.update(
            inverse_error_px=0.0,
            deskew_M_inv=page["deskew_M_inv"],
            stage_status="needs_review",
            doc_type=None,
            carrier_tier=None,
            has_freight_table=False,
            form_style="full_ruled",
        )
        p["regions"][0].update(static_chrome_kind="none", caption_placement=None)
        p["native_ref"]["record_sha256"] = ar.controls._raw_hash(page)
        seal(p)
    known_form(x)
    return x


def abstention():
    return dict(
        carrier_tier=None,
        carrier_basis=None,
        carrier_ids=[],
        doc_type=None,
        doc_basis=None,
        doc_ids=[],
        form_style=None,
        form_cells=[],
        missing=None,
        tables={
            k: dict(present=None, headings=None, region_id=None, line_ids=[], groups=None)
            for k in ("cargo", "freight", "container")
        },
        regions=[
            dict(id="R01", line_ids=[], basis=None, caption_placement=None, static_chrome_kind=None)
        ],
    )


def test_attributes_accounted_and_blind(scene, monkeypatch):
    x = scene
    pair(x)
    args = x.args(KEY, LATER, THIRD)
    preview = ar.run(**args, limit=1)
    assert preview["lanes"] == {"known_form": 1} and preview["eligible"] == 3
    answers = [{}, abstention(), abstention(), abstention()]
    reserved = []

    def reserve(record):
        reserved.append(record)
        return len(x.rows) + 1

    def post(url, content, follow_redirects):
        b = reserved[-1]
        assert url == ar.transport.URL and not follow_redirects
        assert b["request_sha256"] == sha(content) and b["membership"] == ar.scope.MEMBERSHIP
        assert b"private_fixture_a_030" not in content and b"never_send" not in content
        assert json.loads(content)["provider"] == ar.transport.routing(True)
        return "answered", _data(answers.pop(0)), 1

    def dispatch(jobs, workers, work):
        while jobs:
            status, cost = work(SimpleNamespace(post=post), jobs.pop())
            assert status in ("invalid", "parsed") and cost == 1

    monkeypatch.setattr(ar.transport, "reserve", reserve)
    monkeypatch.setattr(
        ar.transport, "finish", lambda i, s, d, c: x.rows.append((i, reserved[-1], s, c, d))
    )
    monkeypatch.setattr(ar.transport, "extract", lambda r: r)
    monkeypatch.setattr(ar.pool, "dispatch", dispatch)
    assert ar.run(**args, send=True)["selected"] == 3
    assert ar.run(**args, send=True)["selected"] == 0
    assert ar.run(**args, repair=True, send=True)["selected"] == 1
    assert ar.run(**args, repair=True, send=True)["selected"] == 0
    assert [address(b) for b in reserved] == [KEY, LATER, THIRD, KEY]
    assert not ar.recheck.index(x.rows)
    prior = ar.index(x.rows)
    replayed = ar.replay(x.plan, KEY, x.page, x.p, x.image, prior[KEY])
    assert replayed["previous_attempt"]["errors"] and replayed["decisions"]
    reserved[-1]["request_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        ar.run(**args)


@pytest.mark.parametrize(
    "reason", ["unpaired", "exposed", "restricted", "unsettled", "nonconsecutive"]
)
def test_disallowed_attribute_history_or_sources(scene, reason):
    x = scene
    if reason != "unpaired":
        pair(x)
    if reason == "exposed":
        x.proposals[THIRD]["stratum"] = "exposed"
        seal(x.proposals[THIRD])
    if reason == "restricted":
        x.plan.authority[THIRD]["annotation_holds"] = ["held"]
    args = x.args(KEY, LATER, THIRD)
    if reason in {"unsettled", "nonconsecutive"}:
        b = ar.binding(x.page, x.p, b"bad", 1 if reason == "unsettled" else 2)
        x.rows.append(
            (len(x.rows) + 1, b, "pending" if reason == "unsettled" else "answered", 1, None)
        )
    with pytest.raises(ValueError):
        ar.run(**args, limit=1, send=True)


@pytest.mark.parametrize("reason", ["schema", "membership", "zdr", "task", "reasoning", "hash"])
def test_before_reserve(scene, reason):
    x = scene
    obj = json.loads(ar.payload(x.page, x.p, x.image, None))
    if reason == "schema":
        obj["response_format"]["json_schema"] = ar.recheck.adjudicate.JSON_SCHEMA_SPEC
    if reason == "zdr":
        obj["provider"]["zdr"] = False
    if reason == "reasoning":
        obj["reasoning"] = {}
    raw = json.dumps(obj).encode()
    b = ar.binding(x.page, x.p, raw, 1)
    if reason == "task":
        b["task"] = "other"
    if reason == "hash":
        b["request_sha256"] = None
    if reason == "membership":
        b.pop("membership")
    with pytest.raises(ValueError):
        ar.recheck.submit(None, b, raw)


@pytest.mark.parametrize("module", [ar, ar.recheck])
@pytest.mark.parametrize("repair", [True, False])
def test_review_units_are_blind_and_historical_requests_are_replay_only(scene, module, repair):
    x = scene
    arguments = (x.page, x.p, x.image, ["schema_mismatch"] if repair else None)
    old = module.payload(*arguments, units=None)
    raw = module.payload(*arguments)
    old_body = json.loads(old)
    current = json.loads(raw)
    rule = ar.recheck.TABLE_BANDS
    assert "one broad canvas" in rule and "two separate grids" in rule
    assert "single table" in rule and "do not make a compound" in rule
    assert current["messages"][0]["content"].count(rule) == 1
    current["messages"][0]["content"] = current["messages"][0]["content"].replace(rule, "")
    assert current == old_body
    attempt = 2 if repair else 1
    prior = module.binding(x.page, x.p, old, attempt)
    del prior["region_units"]
    ar.recheck.check_replay(prior, module.binding(x.page, x.p, old, attempt))
    with pytest.raises(ValueError, match="Detached review"):
        ar.recheck.check_replay(prior, module.binding(x.page, x.p, raw, attempt))
    for label in (None, "future", False):
        with pytest.raises(ValueError, match="Unknown review inventory"):
            ar.recheck.recorded_units(dict(prior, region_units=label))
    for b in (prior, module.binding(x.page, x.p, old, attempt)):
        with pytest.raises(ValueError, match="Bad cell review"):
            ar.recheck.submit(None, b, old)


def test_attribute_replay_uses_the_recorded_question_not_the_current_one(scene):
    x = scene
    raw = ar.payload(x.page, x.p, x.image, None, units=None)
    b = ar.binding(x.page, x.p, raw, 1)
    del b["region_units"]
    entry = (1, b, "answered", 1, _data(abstention()))
    r = ar.replay(x.plan, KEY, x.page, x.p, x.image, [entry])
    assert r["binding"] == b and r["decisions"]
    b["region_units"] = ar.recheck.UNITS
    with pytest.raises(ValueError, match="Detached review"):
        ar.replay(x.plan, KEY, x.page, x.p, x.image, [entry])


def _failed_pair(x, *, status="answered", valid=False):
    for attempt in (1, 2):
        bad = {"ignored": "NEVER_ECHO_GENERATED_DATA"}
        errors = ["schema_mismatch"] if attempt == 2 else None
        raw = ar.payload(x.page, x.p, x.image, errors)
        b = ar.binding(x.page, x.p, raw, attempt)
        outcome = status if attempt == 2 else "answered"
        answer = abstention() if valid and attempt == 2 else bad
        x.rows.append((len(x.rows) + 1, b, outcome, 1, _data(answer)))
    return ar.replay(x.plan, KEY, x.page, x.p, x.image, x.rows[-2:])


def _seal_attributes(x, record):
    kw = x.args(KEY)
    folder = x.root / f"extraction-{kw['through']:05d}"
    path = folder / "summary.json"
    meta = json.loads(path.read_bytes())
    # Bind this separate, already-reviewed row to the parent extraction.
    raw = ar.encode(record)
    (folder / "attribute_reviews.jsonl").write_bytes(raw)
    meta["files"]["attribute_reviews.jsonl"] = sha(raw)
    meta["counts"]["attribute_reviews"] = 1
    body = ar.encode(meta)
    path.write_bytes(body)
    kw["sha256"] = sha(body)
    return kw


@pytest.mark.parametrize("final", ["parsed", "invalid", "incomplete"])
def test_clarify_live_contract_offline_and_final_attempt(scene, monkeypatch, final):
    x = scene
    prior = _failed_pair(x)
    kw = _seal_attributes(x, prior)
    before = json.dumps(x.rows)
    preview = ar.run(**kw, clarify=True)
    assert preview["eligible"] == preview["selected"] == 1
    assert preview["clarification"] == ar.attribute_chain.VERSION
    assert before == json.dumps(x.rows)
    assert not ar.run(**kw)["selected"]
    assert not ar.run(**kw, repair=True)["selected"]
    reserved = []

    def reserve(record):
        reserved.append(record)
        return len(x.rows) + 1

    def post(url, content, follow_redirects):
        assert url == ar.transport.URL and not follow_redirects
        b = reserved[-1]
        assert b["attempt"] == 3 and b["previous_sha256"] == sha(ar.encode(prior))
        assert b["request_sha256"] == sha(content)
        assert all(
            w not in content
            for w in (b"NEVER_ECHO_GENERATED_DATA", b"never_send", b"private_fixture_a_030")
        )
        body = json.loads(content)
        assert body["provider"] == ar.transport.routing(True)
        assert body["reasoning"] == {"effort": "xhigh"}
        assert body["model"] == ar.reader.MODEL_ID
        assert body["messages"][0]["content"].count(ar.CLARIFY) == 1
        assert body["messages"][-1]["content"].endswith("schema_mismatch")
        status = "incomplete" if final == "incomplete" else "answered"
        return status, _data(abstention() if final == "parsed" else {}), 1

    def dispatch(jobs, workers, work):
        assert len(jobs) == 1 and workers == 2
        status, cost = work(SimpleNamespace(post=post), jobs.pop())
        assert (status, cost) == (final, 1)

    monkeypatch.setattr(ar.transport, "reserve", reserve)
    monkeypatch.setattr(ar.transport, "extract", lambda r: r)
    monkeypatch.setattr(
        ar.transport, "finish", lambda i, s, d, c: x.rows.append((i, reserved[-1], s, c, d))
    )
    monkeypatch.setattr(ar.pool, "dispatch", dispatch)
    report = ar.run(**kw, clarify=True, send=True)
    assert report["ordered_bindings_sha256"] == preview["ordered_bindings_sha256"]
    assert not ar.run(**kw, clarify=True, send=True)["selected"]
    assert not ar.run(**kw, repair=True, send=True)["selected"]
    assert not ar.run(**kw, send=True)["selected"]
    assert len(reserved) == 1
    rows = ar.index(x.rows)[KEY]
    assert len(rows) == 3 and ar.recheck.index(x.rows) == {}
    result = ar.replay(x.plan, KEY, x.page, x.p, x.image, rows)
    assert result["previous_attempt"] == prior and bool(result["decisions"]) == (final == "parsed")
    assert len(ar.attribute_chain.attempts(result)) == 3
    with pytest.raises(ValueError):
        ar.index([*x.rows, x.rows[-1]])
    x.rows[-1][1]["previous_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        ar.run(**kw, clarify=True)


@pytest.mark.parametrize(
    "case", ["unseen", "one", "unsealed", "incomplete", "valid", "both", "stale", "newer"]
)
def test_clarification_rejects_unauthorised_or_finished_review(scene, monkeypatch, case):
    x = scene
    monkeypatch.setattr(ar.pool, "dispatch", lambda *a: pytest.fail("unauthorised dispatch"))
    if case == "unseen":
        kw = x.args(KEY)
    else:
        prior = _failed_pair(
            x, status="incomplete" if case == "incomplete" else "answered", valid=case == "valid"
        )
        if case in {"one", "newer"}:
            latest = x.rows.pop()
            kw = _seal_attributes(x, prior["previous_attempt"])
            if case == "newer":
                x.rows.append(latest)
        elif case == "unsealed":
            kw = x.args(KEY)
        else:
            if case == "stale":
                prior["errors"] = ["missing_content"]
            kw = _seal_attributes(x, prior)
    if case in {"one", "valid", "incomplete"}:
        assert ar.run(**kw, clarify=True)["eligible"] == 0
    else:
        with pytest.raises(ValueError):
            ar.run(**kw, clarify=True, repair=case == "both")


def test_citation_map_exact_overlap_unrounded_original_cells(scene, monkeypatch):
    x = scene
    real = ar.attributes._bind
    lines = {1: {"box_deskewed": [1, 1, 6, 6]}, 7: {"box_deskewed": [6, 2, 7, 5]}}
    cells = {"R01": [1, 0, 6, 6], "R02": [5.99999, 0, 8, 7], "R03": [10, 2, 12, 7]}

    def bind(page, p):
        real(page, p)
        return {k: dict(v, text="ocr") for k, v in lines.items()}, cells

    monkeypatch.setattr(ar.attributes, "_bind", bind)
    body = json.loads(ar.payload(x.page, x.p, x.image, ["header_citations"], clarify=True))
    text = body["messages"][1]["content"][1]["text"]
    assert json.loads(text.removeprefix("Cell citation candidates ")) == {
        "R01": [1],
        "R02": [1, 7],
        "R03": [],
    }
    for errors in (None, [], ["private_generated_text"]):
        with pytest.raises(ValueError):
            ar.payload(x.page, x.p, x.image, errors, clarify=True)
    with pytest.raises(ValueError):
        ar.payload(x.page, x.p, x.image, ["header_citations"], clarify=True, units=None)


@pytest.mark.parametrize(
    "case",
    [
        "version",
        "history",
        "digest",
        "status",
        "parsed",
        "units",
        "raw",
        "unverified",
        "downgrade",
        "cell",
        "hidden",
        "forged",
    ],
)
def test_clarify_rejects_modified_third_request_before_reservation(scene, monkeypatch, case):
    x = scene
    prior = _failed_pair(x)
    raw = ar.payload(x.page, x.p, x.image, prior["errors"], clarify=True)
    b = ar.binding(x.page, x.p, raw, 3, previous=prior)
    proof = (x.page, x.p, x.image, prior)
    if case == "version":
        b["clarification"] = "other"
    if case == "history":
        prior["previous_attempt"]["response_sha256"] = "0" * 64
    if case == "digest":
        b["previous_sha256"] = "f" * 64
    if case == "status":
        prior["status"] = "http_error"
    if case == "parsed":
        prior["previous_attempt"]["decisions"] = abstention()
    if case == "units":
        del b["region_units"]
    if case == "raw":
        raw = ar.payload(x.page, x.p, x.image, prior["errors"])
        b["request_sha256"] = sha(raw)
    if case == "unverified":
        proof = None
    if case == "downgrade":
        proof = None
        b = ar.binding(x.page, x.p, raw, 2)
    if case == "cell":
        b["task"] = ar.recheck.TASK
    if case == "hidden":
        body = json.loads(raw)
        body["messages"].append({"role": "user", "content": "previous response"})
        raw = ar.encode(body)
        b["request_sha256"] = sha(raw)
    if case == "forged":
        prior["errors"] = ["api:incomplete"]
        b["previous_sha256"] = sha(ar.encode(prior))
    monkeypatch.setattr(ar.transport, "reserve", lambda *a: pytest.fail("reservation"))
    with pytest.raises(ValueError):
        ar.recheck.submit(None, b, raw, clarification=proof)
