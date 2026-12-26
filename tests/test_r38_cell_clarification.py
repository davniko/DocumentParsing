"""Third cell attempt. Fake parent, fake billing, exact replay, no live database or network."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
from test_r38_attribute_review import abstention
from test_r38_attribute_review import scene as scene
from test_r38_focused import packet as packet
from test_r38_focused import private as private
from test_r38_focused import seal
from test_r38_recheck import synthetic
from test_r38_revisit import KEY, LATER, THIRD, _data, _parent, pair
from test_r38_revisit import inventory as inventory

from scripts.r38_refine import cell_clarification as cc
from scripts.r38_refine import recheck as rc
from scripts.r38_supervision.store import address, check, encode, sha

PIN = "1" * 64


def _bad():
    content = synthetic(KEY)[2]
    content["regions"][0]["entry"] = [0, 0]
    content["regions"][0]["evidence"] = "never_send_previous_answer"
    return _data(content)


def _pair(x, k):
    page, p = x.pages[k], x.proposals[k]
    old = k != THIRD
    entries = []
    previous = None
    attr = None
    for n in (1, 2):
        payload = rc.payload(
            page,
            p,
            x.image,
            previous["errors"] if previous else None,
            units=None if old else rc.UNITS,
        )
        b = rc.binding(page, p, payload, n)
        if old:
            del b["region_units"]
        data = _bad()
        status = "answered"
        if n == 2 and k == KEY:
            first = cc.attribute_review
            raw = first.payload(page, p, x.image, None)
            ab = first.binding(page, p, raw, 1)
            item = (len(x.rows) + 1, ab, "answered", 5, _data(abstention()))
            x.rows.append(item)
            attr = first.replay(x.plan, k, page, p, x.image, [item])
            assert attr["decisions"]
            status = "unconfirmed"
            data = {"error_type": "WorkerStopped", "category": "cell_repair"}
        if n == 2 and k == LATER:
            status = "incomplete"
            data = dict(_bad(), finish_reason="error", content="")
        entry = (len(x.rows) + 1, b, status, 9, data)
        entries.append(entry)
        x.rows.append(entry)
        previous = rc.replay(page, p, x.image, entries, [])
    x.entries[k] = entries
    x.prior[k] = previous
    x.authorized[k] = {
        "sha256": k[0],
        "page_index": k[1],
        "role": p["role"],
        "annotation_lane": x.plan.authority[k]["annotation_lane"],
        "proposal_sha256": p["proposal_sha256"],
        "raster_sha256": page["raster_sha256"],
        "prior_review_sha256": sha(encode(previous)),
        "prior_request_sha256": [e[1]["request_sha256"] for e in entries],
        "prior_call_ids": [e[0] for e in entries],
        "prior_status": previous["status"],
        "prior_attribute_call_id": attr["call_id"] if attr else None,
        "prior_attribute_sha256": sha(encode(attr)) if attr else None,
        "training_approved": False,
    }


@pytest.fixture
def panel(scene, monkeypatch):
    x = scene
    x.entries = {}
    x.prior = {}
    x.authorized = {}
    pair(x)
    for k in (KEY, LATER, THIRD):
        _pair(x, k)
    parent = _parent(x, reviews=list(x.prior.values()))
    x.params = dict(**parent, plan_sha256=PIN, workers=2)
    for field, v in [("THROUGH", parent["through"]), ("EXTRACTION", parent["sha256"])]:
        monkeypatch.setattr(cc.authority, field, v)
    monkeypatch.setattr(cc, "LEDGER", sha(encode(x.rows)))
    monkeypatch.setattr(
        cc,
        "_CONTEXT",
        dict(
            cc._CONTEXT,
            through=parent["through"],
            extraction_sha256=parent["sha256"],
            ledger_sha256=cc.LEDGER,
        ),
    )

    def approved(pin):
        check(pin == PIN, "Changed plan")
        return x.authorized

    def verify(pin, key):
        row = approved(pin).get(key)
        check(row is not None, "Wrong page")
        return row

    monkeypatch.setattr(cc.authority, "authorized", approved)
    monkeypatch.setattr(cc.authority, "verify", verify)
    monkeypatch.setattr(
        cc.authority, "run", lambda mode: PIN if mode == "verify" else pytest.fail("No publication")
    )
    stopped = deepcopy(x.entries[KEY][1])

    def stopped_entry(i, b, incident, budget):
        check(
            i == stopped[0] and b == stopped[1] and incident == budget == {}, "Unknown interruption"
        )
        return stopped[3], stopped[4]

    def closed(entry):
        check(entry == stopped, "Unexpected interrupted review")
        return False

    monkeypatch.setattr(cc, "read_checked", lambda path, pin: b"{}")
    monkeypatch.setattr(cc.interruption, "stopped_entry", stopped_entry)
    monkeypatch.setattr(cc.interruption, "identified", closed)
    return x


def _prepare(x, key=KEY):
    page, p = x.pages[key], x.proposals[key]
    raw = rc.payload(page, p, x.image, None, clarify=True)
    b = cc.binding(page, p, raw, x.prior[key], PIN)
    return b, raw, (page, p, x.image, x.entries[key], [])


def test_dry(panel):
    before = deepcopy(panel.rows)
    report = cc.run(**panel.params)
    assert report["selected"] == report["eligible"] == report["listed"] == 3
    assert report["roles"] == {"F": 2, "R": 1}
    assert report["lanes"] == {"known_form": 2, "development": 1}
    assert report["earlier_attributes"] == 1
    assert report["prior_status"] == {"answered": 1, "incomplete": 1, "unconfirmed": 1}
    assert panel.rows == before and not report["send"]
    assert report["ordered_bindings_sha256"] == sha(
        encode([_prepare(panel, k)[0] for k in panel.entries])
    )


@pytest.mark.parametrize("final", ["parsed", "invalid", "incomplete", "unconfirmed"])
def test_reserve_once_no_retry_and_replay(panel, monkeypatch, final):
    x = panel
    reserved = []

    def reserve(record):
        reserved.append(record)
        return len(x.rows) + 1

    def post(url, content, follow_redirects):
        assert url == rc.transport.URL and not follow_redirects
        b = reserved[-1]
        k = address(b)
        assert content == _prepare(x, k)[1]
        assert b["request_sha256"] == sha(content) and b["region_units"] == rc.UNITS
        assert b["previous_sha256"] == sha(encode(x.prior[k]))
        assert b["plan_sha256"] == PIN and b["ledger_sha256"] == cc.LEDGER
        assert b"never_send" not in content and b"private_fixture_a_030" not in content
        assert b"duplicate_native" not in content and b"api:incomplete" not in content
        d = json.loads(content)
        assert len(d["messages"]) == 2 and d["reasoning"] == {"effort": "xhigh"}
        assert d["provider"] == cc.transport.routing(True) and d["provider"]["zdr"]
        assert (
            d["provider"]["data_collection"] == "deny"
            and d["max_tokens"] == cc.transport.OUTPUT_LIMIT
        )
        assert (
            d["model"] == cc.reader.MODEL_ID
            and d["response_format"]["json_schema"] == rc.adjudicate.JSON_SCHEMA_SPEC
        )
        if final == "unconfirmed":
            raise ValueError("private")
        return (
            ("incomplete", dict(_bad(), finish_reason="error"), 1)
            if final == "incomplete"
            else ("answered", _bad() if final == "invalid" else _data(synthetic(k)[2]), 1)
        )

    def dispatch(jobs, workers, work):
        assert workers == 2
        with pytest.raises(BlockingIOError), cc.focused._single_sender(True):
            pytest.fail("lost focus lock")
        while jobs:
            status, cost = work(SimpleNamespace(post=post), jobs.pop())
            assert status == final and cost == (
                cc.transport.RESERVE if final == "unconfirmed" else 1
            )

    monkeypatch.setattr(cc.transport, "reserve", reserve)
    monkeypatch.setattr(cc.transport, "extract", lambda r: r)
    monkeypatch.setattr(
        cc.transport, "finish", lambda i, s, d, c: x.rows.append((i, reserved[-1], s, c, d))
    )
    monkeypatch.setattr(cc.pool, "dispatch", dispatch)
    a = cc.run(**x.params, limit=1)
    b = cc.run(**x.params, send=True, limit=1)
    assert a["ordered_bindings_sha256"] == b["ordered_bindings_sha256"]
    assert cc.run(**x.params, send=True)["selected"] == 2
    assert cc.run(**x.params, send=True)["selected"] == 0
    assert [address(b) for b in reserved] == list(x.entries)
    for k, h in rc.index(x.rows).items():
        r = rc.replay(x.pages[k], x.proposals[k], x.image, h, [])
        assert r["previous_attempt"] == x.prior[k] and r["training_approved"] is False
        assert bool(r["decisions"]) == (final == "parsed")
        assert cc.verify_prior(k, r["binding"], r["previous_attempt"]) == x.authorized[k]
        with pytest.raises(ValueError):
            rc.index([*h, h[-1]])
        with pytest.raises(ValueError):
            rc.replay(x.pages[k], x.proposals[k], x.image, [*h, h[-1]], [])


def test_checklist_keeps_native_gaps_and_empty_boxes(scene):
    page, p = scene.page, scene.p
    page["ocr_lines"].extend(
        [
            dict(page["ocr_lines"][0], native_idx=1, text=" "),
            dict(page["ocr_lines"][0], native_idx=2, text="R02"),
        ]
    )
    p["regions"][0]["clerk_line_ids"].append(2)
    blank = dict(
        p["regions"][0],
        id="R02",
        semantic_role="shipper",
        region_kind="party_box",
        static_line_ids=[],
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
    )
    p["regions"].append(blank)
    p["native_ref"]["record_sha256"] = cc.controls._raw_hash(page)
    seal(p)
    raw = rc.payload(page, p, scene.image, None, clarify=True)
    b = json.loads(raw)
    plain = json.loads(rc.payload(page, p, scene.image, None))
    guide = b["messages"][0]["content"]
    assert guide.replace(cc.GUIDE, "") == plain["messages"][0]["content"]
    assert guide.count(rc.TABLE_BANDS) == 1 and "only entry is legal" in guide
    contents = b["messages"][1]["content"]
    assert [contents[0], contents[2]] == plain["messages"][1]["content"]
    assert json.loads(contents[1]["text"].removeprefix("Ownership checklist ")) == {
        "required_regions": ["R01", "R02"],
        "required_native_ids": [0, 2],
        "initial_locations": {"R01": [0, 2], "R02": []},
    }
    for kw in ({"errors": ["private"]}, {"errors": None, "units": None}):
        with pytest.raises(ValueError):
            rc.payload(page, p, scene.image, clarify=True, **kw)


@pytest.mark.parametrize(
    "reason",
    [
        "first_success",
        "second_success",
        "no_errors",
        "api_error",
        "api_first",
        "decision",
        "reconciled",
        "no_first",
        "bad_order",
        "new_second",
        "reservation",
        "stale_worker",
        "unapproved_source",
        "unknown_status",
        "no_bands",
        "reuse",
        "not_sealed",
        "bad_proposal",
        "wrong_page",
        "pin",
        "through",
        "selection",
        "ledger",
        "parent",
        "attempt",
        "extra",
        "missing",
        "status",
        "request",
        "img",
        "body",
        "override",
        "provider",
        "other_key",
        "force_old",
        "without_proof",
        "different_old_request",
        "different_history",
    ],
)
def test_before_reservation(panel, reason):
    x = panel
    b, raw, proof = deepcopy(_prepare(x))
    prior = deepcopy(x.prior[KEY])
    if reason == "first_success":
        prior["previous_attempt"].update(errors=[], decisions={"regions": []})
    elif reason == "second_success":
        prior.update(errors=[], decisions={})
    elif reason == "no_errors":
        prior["errors"] = []
    elif reason == "api_error":
        prior["errors"] = ["api:http_error"]
    elif reason == "api_first":
        prior["previous_attempt"].update(errors=["api:incomplete"], status="incomplete")
    elif reason == "decision":
        prior["decisions"] = {}
    elif reason == "reconciled":
        prior["derivation"] = {"private": True}
    elif reason == "no_first":
        prior["previous_attempt"] = None
    elif reason == "bad_order":
        prior["call_id"] = prior["previous_attempt"]["call_id"]
    elif reason == "new_second":
        prior["call_id"] = x.params["through"] + 1
    elif reason == "reservation":
        prior["cost_or_reservation_nano"] += 1
    elif reason == "stale_worker":
        prior["response_sha256"] = "0" * 64
    elif reason == "unapproved_source":
        prior["training_approved"] = True
    elif reason == "unknown_status":
        prior.update(status="http_error", errors=["api:http_error"])
    elif reason == "no_bands":
        del b["region_units"]
    elif reason == "reuse":
        b["request_sha256"] = x.entries[KEY][0][1]["request_sha256"]
    elif reason == "not_sealed":
        x.authorized[KEY]["prior_review_sha256"] = "0" * 64
    elif reason == "bad_proposal":
        b["proposal_sha256"] = "5" * 64
    elif reason == "wrong_page":
        b["page_index"] += 1
    elif reason == "pin":
        b["plan_sha256"] = "0" * 64
    elif reason == "through":
        b["through"] += 1
    elif reason == "selection":
        b["selection"] = "5" * 64
    elif reason == "ledger":
        b["ledger_sha256"] = "0" * 64
    elif reason == "parent":
        b["certificate_sha256"] = "0" * 64
    elif reason == "attempt":
        b["attempt"] = True
    elif reason == "extra":
        b["new"] = 1
    elif reason == "missing":
        del b["previous_sha256"]
    elif reason == "status":
        proof[3][-1][4]["category"] = "single"
    elif reason == "request":
        b["request_sha256"] = "0" * 64
    elif reason == "img":
        proof[2][:] = 0
    elif reason == "body":
        raw = raw + b" "
    elif reason == "override":
        raw = rc.payload(x.page, x.p, x.image, None)
    elif reason == "provider":
        req = json.loads(raw)
        req["provider"]["zdr"] = False
        raw = encode(req)
    elif reason == "other_key":
        proof = _prepare(x, LATER)[2]
    elif reason == "force_old":
        b = rc.binding(x.page, x.p, raw, 2)
        proof = None
    elif reason == "without_proof":
        proof = None
    elif reason == "different_old_request":
        proof[3][0][1]["request_sha256"] = "f" * 64
    elif reason == "different_history":
        proof[3][0][4]["content"] = "{}"
    else:
        raise AssertionError(reason)
    if prior != x.prior[KEY]:
        with pytest.raises(ValueError):
            cc.verify_prior(KEY, b, prior)
        return
    if reason in ("provider", "override", "body"):
        b["request_sha256"] = sha(raw)
    with pytest.raises(ValueError):
        rc.submit(None, b, raw, clarification=proof)


@pytest.mark.parametrize(
    "change",
    [
        "prior",
        "pending",
        "fourth",
        "attempt",
        "extra_first",
        "unconfirmed",
        "prefix_status",
        "wrong_model",
        "wrong_finish",
        "fraudulent_worker",
        "membership",
        "outside",
        "order",
    ],
)
def test_index_rechecks_chain(panel, change):
    x = panel
    k = LATER if change in ("wrong_model", "wrong_finish") else KEY
    b, _, _ = _prepare(x, k)
    prior = x.entries[k]
    receipt = (len(x.rows) + 1, b, "answered", 1, _data(synthetic(k)[2]))
    rows = [*prior, receipt]
    if change == "prior":
        b["previous_sha256"] = "f" * 64
    elif change == "pending":
        rows[-1] = (receipt[0], b, "pending", 0, None)
    elif change == "fourth":
        rows.append(receipt)
    elif change == "attempt":
        b["attempt"] = 3.0
    elif change == "extra_first":
        rows[0][1]["clarification"] = cc.VERSION
    elif change == "unconfirmed":
        rows[1][4]["error_type"] = "HTTPError"
    elif change == "prefix_status":
        rows[0] = (rows[0][0], rows[0][1], "incomplete", 1, {})
    elif change == "wrong_model":
        rows[1][4]["model"] = "other"
    elif change == "wrong_finish":
        rows[1][4].update(finish_reason="stop", content="{}")
    elif change == "fraudulent_worker":
        rows[1][4]["other"] = True
    elif change == "membership":
        b["membership"] = "f" * 64
    elif change == "outside":
        b["page_index"] = 12345
    elif change == "order":
        rows[1] = (rows[1][0] + 1, *rows[1][1:])
    else:
        raise AssertionError(change)
    with pytest.raises(ValueError):
        rc.index(rows)


@pytest.mark.parametrize(
    "mutation",
    [
        "selection_pin",
        "source_pin",
        "negative",
        "worker",
        "ledger",
        "raster",
        "proposal",
        "lane",
        "answer",
        "early",
        "late",
        "focus",
        "cropped",
        "no_attribute",
        "scope",
        "known",
        "pair",
        "reconciled",
        "parent_hash",
        "send_drift",
        "missing_parent",
    ],
)
def test_whole_signed_cohort_preflight_before_limit(panel, mutation, monkeypatch):
    x = panel
    if mutation == "selection_pin":
        x.params["plan_sha256"] = "f" * 64
    elif mutation == "source_pin":
        x.params["sha256"] = "f" * 64
    elif mutation == "negative":
        x.params["limit"] = -1
    elif mutation == "worker":
        x.params["workers"] = True
    elif mutation == "ledger":
        x.rows[0][4]["n"] = 0
    elif mutation == "raster":
        x.authorized[THIRD]["raster_sha256"] = "f" * 64
    elif mutation == "proposal":
        x.authorized[THIRD]["proposal_sha256"] = "f" * 64
    elif mutation == "lane":
        x.authorized[THIRD]["annotation_lane"] = "known_form"
    elif mutation == "answer":
        x.authorized[THIRD]["prior_review_sha256"] = "f" * 64
    elif mutation == "early":
        x.authorized[KEY]["prior_attribute_call_id"] += 1
    elif mutation == "late":
        x.authorized[KEY]["prior_attribute_sha256"] = "f" * 64
    elif mutation == "focus":
        x.rows.append(
            (len(x.rows) + 1, dict(x.entries[THIRD][0][1], task=cc.focused.TASK), "answered", 9, {})
        )
    elif mutation == "cropped":
        x.rows.append(
            (len(x.rows) + 1, dict(x.entries[THIRD][0][1], task=rc.limited.TASK), "answered", 9, {})
        )
    elif mutation == "no_attribute":
        x.authorized[THIRD]["prior_attribute_call_id"] = 15
    elif mutation == "scope":
        x.authorized[THIRD]["training_approved"] = True
    elif mutation == "known":
        x.plan.authority[KEY]["annotation_holds"] = ["scope"]
    elif mutation == "pair":
        x.plan.corpus.db.documents[0]["sequence_observed"] = False
    elif mutation == "reconciled":
        monkeypatch.setattr(cc.abstention, "candidate", lambda previous: True)
        monkeypatch.setattr(cc.abstention, "reconcile", lambda *a: (None, {}))
    elif mutation == "parent_hash":
        monkeypatch.setattr(cc, "_stable_code", lambda: {"invalid": "wrong"})
    elif mutation == "send_drift":
        orig = cc.scope.snapshot
        calls = []

        def drift():
            rows = orig()
            if calls:
                rows.append(
                    (
                        len(rows) + 1,
                        dict(x.entries[THIRD][0][1], task=cc.focused.TASK),
                        "answered",
                        9,
                        {},
                    )
                )
            calls.append(0)
            return rows

        monkeypatch.setattr(cc.scope, "snapshot", drift)
    elif mutation == "missing_parent":
        monkeypatch.setattr(cc.authority, "run", lambda mode: "f" * 64)
    else:
        raise AssertionError(mutation)
    x.params.setdefault("limit", 1)
    with pytest.raises(ValueError):
        cc.run(**x.params, send=True)
