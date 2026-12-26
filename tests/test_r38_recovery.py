"""Exhausted response recovery is offline, exact and confined to a derived review."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_reader import observation as observation
from test_r38_reader import page as page

pytest.importorskip("cv2")

from scripts.r38_refine import recovery, recovery_rules
from scripts.r38_supervision import reader, release, sequence_reader, store

KEY = ("synthetic", 4)


def _data(observation):
    return dict(
        model=reader.MODEL_ID,
        finish_reason="stop",
        reasoning_tokens=40,
        content=json.dumps(observation),
    )


@pytest.mark.parametrize("caption", ["Label:  ", "Label : ", "Label   :"])
def test_exact_caption_and_unknown_preserved(page, observation, caption):
    page["ocr_lines"][5]["text"] = "Label: Aβ二"
    split = observation["regions"][2]["mixed_line_splits"][0]
    split["static_text"] = caption
    observation["carrier_tier"] = None
    original = deepcopy((page, observation))
    data = _data(observation)
    proofs = [dict(native_idx=5, start=7, end=10, text="Aβ二")]
    result, receipt = recovery_rules.bill(page, data, proofs)
    assert not result["errors"]
    obs = result["parsed"]
    assert obs["carrier_tier"] is obs["evidence"]["carrier_tier"] is None
    assert "carrier_tier:unknown" in result["review_reasons"]
    assert obs["cargo_logical_records"] == observation["cargo_logical_records"]
    fixed = obs["regions"][2]["mixed_line_splits"][0]
    assert fixed == dict(
        line_id=5, clerk_text="Aβ二", static_text="Label:", static_span=[0, 6], clerk_span=[7, 10]
    )
    assert receipt["training_approved"] is False
    assert receipt["original_response_sha256"] == store.sha(store.encode(data))
    assert receipt["caption_padding_removed"][0]["native_idx"] == 5
    proof = observation["evidence"]["carrier_tier"]
    assert receipt["withheld_unknown_notes"]["carrier_tier"] == {
        "note_sha256": store.sha(store.encode(proof)),
        "line_ids": [0],
    }
    assert (page, observation) == original
    assert data == _data(observation)


@pytest.mark.parametrize(
    "native,caption,clerk",
    [
        ("Label: Aβ二", "Label:  ", "β二"),
        ("Label: Aβ二", "Label:  ", "Aβ"),
        ("Label: Aβ二", "Label:  ", "aβ二"),
        ("Label: Aβ二", "Label:  ", " Aβ二 "),
        ("Label: Aβ二", "Label:  ", ""),
        ("Label: Aβ二", "Lab el:  ", "Aβ二"),
        ("Label: Aβ二", "Label.", "Aβ二"),
        ("Label: Aβ二", "Label\t: ", "Aβ二"),
        ("Label: Aβ二", "Label: A", "β二"),
        ("Aβ二: Aβ二", "Aβ二 : ", "Aβ二"),
        ("Aβ二 Label:", "Label : ", "Aβ二"),
        ("Label: Aβ二 extra", "Label : ", "Aβ二"),
        ("Label : Aβ二", "Label: ", "Aβ二"),
        (" : Aβ二", " :  ", "Aβ二"),
    ],
)
def test_no_fuzzy_split(native, caption, clerk):
    assert recovery_rules._caption(native, caption, clerk) is None


@pytest.mark.parametrize("ids", [[0, 0], [1], [91], [], [True], [-1]])
def test_bad_unknown_citations_remain_invalid(page, observation, ids):
    observation["doc_type"] = None
    observation["evidence"]["doc_type"]["line_ids"] = ids
    assert recovery_rules.bill(page, _data(observation), []) is None


@pytest.mark.parametrize(
    "defect", ["control", "proof", "empty", "no_reasoning", "duplicate", "line", "record"]
)
def test_never_fix_mixed_failure_or_contradiction(page, observation, defect):
    page["ocr_lines"][5]["text"] = "Label: Aβ二"
    observation["regions"][2]["mixed_line_splits"][0]["static_text"] = "Label:  "
    observation["doc_type"] = None
    proofs = []
    if defect == "control":
        observation["has_freight_table"] = True
    elif defect == "proof":
        proofs = [dict(native_idx=5, start=0, end=5, text="Label")]
    elif defect == "empty":
        observation["evidence"]["doc_type"]["observation"] = " "
    elif defect == "line":
        observation["regions"][2]["mixed_line_ids"] = [4]
    elif defect == "record":
        observation["cargo_logical_records"][0]["line_ids"] = [5]
    data = _data(observation)
    if defect == "no_reasoning":
        data["reasoning_tokens"] = 0
    elif defect == "duplicate":
        data["content"] = '{"doc_type":null,' + data["content"][1:]
    assert recovery_rules.bill(page, data, proofs) is None


def test_success_does_not_trigger_recovery(page, observation):
    assert recovery_rules.bill(page, _data(observation), []) is None


@pytest.mark.parametrize(
    "text,issue",
    [
        ("XX01234", "partial_alphanumeric_reference"),
        ("01234Z", "partial_alphanumeric_reference"),
        ("01234 01234", "ambiguous"),
        ("ABCDE", "absent"),
    ],
)
def test_repeated_reference_rejection_stands(page, text, issue):
    page["ocr_lines"][0]["text"] = "01234"
    later = deepcopy(page)
    later["ocr_lines"][0]["text"] = text
    # A legitimate occurrence on another line cannot rescue a bad citation.
    later["ocr_lines"][3]["text"] = "01234"
    pair = dict(
        page_role="continuation_rider",
        same_shipment=True,
        relationship="continuation",
        first_line_ids=[0],
        later_line_ids=[0, 3],
        observation="A repeated reference is claimed.",
        repeated_reference=dict(kind="bill", first_id=0, later_id=0, text="01234"),
    )
    data = _data(pair)
    verdict = sequence_reader.validate_pair(page, later, data["content"], reasoning_tokens=40)
    assert verdict["parsed"] is None
    evidence = recovery_rules.reference_issues(page, later, data, verdict["errors"])
    assert evidence == {"later": dict(native_idx=0, problem=issue, exact_lines=1)}
    assert data == _data(pair)
    assert recovery_rules.reference_issues(page, later, data, ["later:missing_evidence"]) == {}


@pytest.fixture
def failed(page, observation, monkeypatch):
    page["effective_dpi"] = 150
    observation["negotiability"] = None
    calls = [
        (n, dict(sha256=KEY[0], page_index=KEY[1], attempt=n), "answered", 123, _data(observation))
        for n in (1, 2)
    ]
    rejected, history = release.attempts(page, calls, [])
    assert rejected["errors"] == ["negotiability:evidence_for_unknown"]
    old = dict(
        stage_status="reader_failed",
        regions=None,
        use="bill",
        reader_errors=rejected["errors"],
        attempts=history,
        control_spans=0,
        control_line_ids=[],
        proposal_sha256="old",
        split_binding={},
        native_ref={},
        stratum="comparison",
        training_approved=False,
    )
    ev = SimpleNamespace(
        corpus=SimpleNamespace(
            page=lambda k: page, image=lambda k: object(), db=object(), groups={}
        ),
        history=SimpleNamespace(spans=lambda k, p: [], issues=lambda *args: []),
        vec=SimpleNamespace(get=lambda k: {}, pages={KEY: {}}),
        wired={KEY: dict(candidates=[])},
        baseline=lambda k: ["baseline"],
    )
    plan = SimpleNamespace(guard=lambda k: store.check(k == KEY, "Bad key"))
    s = SimpleNamespace(
        plan=plan,
        ev=ev,
        members={KEY: {"annotation_eligible": True}},
        proposals={KEY: old},
        work=[KEY],
        focus={},
        attributes={},
        pairs={},
        checks={},
        pages={KEY: {"proposal_sha256": "old"}},
        docs={"doc": {}},
        meta={"ledger_sha256": store.sha(store.encode(calls))},
        name="extraction-00002",
    )
    monkeypatch.setattr(recovery.dispatch, "replay", lambda *args: None)
    monkeypatch.setattr(recovery.pixels, "measure_page", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        recovery.extents,
        "audit",
        lambda *args: dict(polygon_center_outside=1, polygon_tolerant_spills=1),
    )
    monkeypatch.setattr(
        recovery.projection,
        "build_proposal",
        lambda p, v, *args: dict(
            training_approved=False,
            pixel_audit=None,
            pdf_id="doc",
            review_reasons=v["review_reasons"],
            reader_errors=v["errors"],
            reader_evidence=v["parsed"]["evidence"],
            negotiability=v["parsed"]["negotiability"],
            masks=dict(controls=dict(negotiability="unresolved")),
        ),
    )
    return s, calls


def test_overlay_preserves_every_original_rejection(failed, monkeypatch):
    s, calls = failed
    old = s.proposals[KEY]
    frozen = deepcopy(old)
    monkeypatch.setattr(recovery.evidence, "Evidence", lambda through, digest: s)
    monkeypatch.setattr(recovery.scope, "snapshot", lambda through: calls)
    monkeypatch.setattr(recovery.dispatch, "index", lambda records: ({}, {KEY: records}))
    monkeypatch.setattr(recovery.pairing, "history", lambda plan, records: ([], []))
    monkeypatch.setattr(recovery.evidence, "eligible", lambda *args: [KEY])
    monkeypatch.setattr(recovery.documents, "assemble", lambda *args: [dict(pdf_id="doc")])
    result, (decision,) = recovery.derive(2, "pinned")
    assert decision["decision"] == "derived_review_only"
    assert old == frozen
    updated = result.proposals[KEY]
    assert updated["attempts"] == frozen["attempts"]
    assert updated["stage_status"] == "needs_review"
    assert "derived_reader_recovery" in updated["review_reasons"]
    assert "polygon_beyond_tolerance" in updated["review_reasons"]
    assert result.pages[KEY]["proposal_sha256"] == updated["proposal_sha256"]
    assert updated["recovery_derivation"]["extraction_sha256"] == "pinned"
    assert updated["recovery_derivation"]["original_proposal_sha256"] == "old"
    assert updated["recovery_derivation"]["call_id"] == 2
    assert updated["training_approved"] is decision["training_approved"] is False


def test_attribute_chain_reconciled_without_recovery(failed, monkeypatch):
    s, calls = failed
    s.proposals[KEY]["reader_errors"] = []
    previous = None
    for i in [3, 4]:
        b = dict(task="attribute_review", sha256=KEY[0], page_index=KEY[1], attempt=i - 2)
        body = {"content": str(i)}
        calls.append((i, b, "answered", 123, body))
        previous = dict(
            call_id=i,
            binding=b,
            status="answered",
            cost_or_reservation_nano=123,
            response_sha256=store.sha(store.encode(body)),
            training_approved=False,
            previous_attempt=previous,
        )
    s.attributes[KEY] = previous
    s.meta["ledger_sha256"] = store.sha(store.encode(calls))
    monkeypatch.setattr(recovery.evidence, "Evidence", lambda through, digest: s)
    monkeypatch.setattr(recovery.scope, "snapshot", lambda through: calls)
    monkeypatch.setattr(recovery.dispatch, "index", lambda records: ({}, {KEY: records[:2]}))
    monkeypatch.setattr(recovery.pairing, "history", lambda plan, records: ([], []))
    assert recovery.derive(4, "pinned") == (s, [])
    s.attributes[KEY]["previous_attempt"] = None
    with pytest.raises(ValueError, match="Detached calls"):
        recovery.derive(4, "pinned")


@pytest.mark.parametrize(
    "defect", ["attempt", "key", "scope", "partial", "review", "proof", "attribute"]
)
def test_detached_or_forbidden_page(failed, defect):
    s, calls = failed
    p = s.proposals[KEY]
    if defect == "attempt":
        p["attempts"][-1]["response_sha256"] = "other"
    if defect == "key":
        calls[-1][1]["page_index"] += 1
    if defect == "scope":
        s.members[KEY]["annotation_eligible"] = False
    if defect == "partial":
        p["use"] = "fixed"
    if defect == "review":
        s.focus[KEY] = {}
    if defect == "attribute":
        s.attributes[KEY] = {}
    if defect == "proof":
        p["control_line_ids"] = [0]
    with pytest.raises(ValueError):
        recovery._bill(s, KEY, [], calls, "pin")
    assert p["stage_status"] == "reader_failed"


def test_only_latest_exhausted_call(failed):
    s, calls = failed
    assert recovery._bill(s, KEY, [], calls[:1], "pin")["decision"] == "no_repair_in_prefix"
    calls[-1][4]["content"] = "{}"
    page = s.ev.corpus.page(KEY)
    verdict, attempts = release.attempts(page, calls, [])
    s.proposals[KEY].update(attempts=attempts, reader_errors=verdict["errors"])
    assert recovery._bill(s, KEY, [], calls, "pin")["decision"] == "unresolved"
    assert s.proposals[KEY]["proposal_sha256"] == "old"
