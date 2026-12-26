"""Synthetic reconstruction and receipt tests. No corpus, ledger, or publication."""

import json
import sqlite3
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 measurements use upright frames")

from scripts.r38_refine import reading, review, scope
from scripts.r38_supervision import acquire, reader, store, transport

FACE = ("a" * 64, 4)
RIDER = ("b" * 64, 7)


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected data, network or publication access")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(acquire, "httpx", SimpleNamespace(Client=forbidden))
    for name in ("Corpus", "dispatch", "pinned"):
        monkeypatch.setattr(acquire, name, forbidden)
    for name in ("init", "reserve", "finish", "submit", "records"):
        monkeypatch.setattr(transport, name, forbidden)
    monkeypatch.setattr(scope, "snapshot", forbidden)
    monkeypatch.setattr(review, "ROOT", tmp_path)
    monkeypatch.setattr(review, "publish", forbidden)
    monkeypatch.setattr(review.release, "Evidence", forbidden)


def receipt(row):
    serial, binding, status, cost, data = row
    return dict(
        call_id=serial,
        binding=deepcopy(binding),
        status=status,
        cost_or_reservation_nano=cost,
        response_sha256=store.sha(store.encode(data)),
        training_approved=False,
    )


@pytest.fixture
def history():
    rows = []
    for serial, (key, attempt) in enumerate(
        ((FACE, 1), (RIDER, 1), (RIDER, 1), (RIDER, 2), (FACE, 1), (FACE, 2)), 1
    ):
        extra = {}
        if serial in (3, 4):
            extra["first_page"] = [*FACE, "first_raster"]
        if serial in (5, 6):
            extra["task"] = "cell_review"
        binding = dict(
            sha256=key[0], page_index=key[1], selection=store.PARENT, attempt=attempt, **extra
        )
        rows.append((serial, binding, "answered", 100 + serial, {"response": serial}))
    proposals = {
        k: dict(attempts=[receipt(r)]) for k, r in zip((FACE, RIDER), rows[:2], strict=True)
    }
    pair = dict(
        **receipt(rows[3]),
        parsed={"page_role": "hybrid_rider"},
        previous_attempt=dict(**receipt(rows[2]), previous_attempt=None),
    )
    proposals[RIDER]["sequence_check"] = dict(evidence_sha256=store.sha(store.encode(pair)))
    check = dict(
        **receipt(rows[5]),
        decisions={"accepted": False},
        previous_attempt=dict(**receipt(rows[4]), previous_attempt=None),
    )
    return rows, proposals, [pair], [check]


def test_trace_reconciles_every_attempt_and_failed_transport(history):
    rows, proposals, pairs, checks = history
    review.trace_calls(*history)
    rows[-1] = (*rows[-1][:2], "unconfirmed", transport.RESERVE, {"error_type": "Timeout"})
    checks[0].update(receipt(rows[-1]))
    review.trace_calls(rows, proposals, pairs, checks)
    with pytest.raises(ValueError, match="Detached calls"):
        review.trace_calls(*history[:3], [])


@pytest.mark.parametrize(
    "change", ["approval", "duplicate", "absent", "binding", "status", "amount", "response"]
)
def test_trace_rejects_drift_in_any_branch(history, change):
    rows, proposals, pairs, checks = history
    if change == "approval":
        checks[0]["previous_attempt"]["training_approved"] = True
    elif change == "duplicate":
        proposals[FACE]["attempts"].append(pairs[0]["previous_attempt"])
    elif change == "absent":
        pairs[0]["previous_attempt"] = None
    elif change == "binding":
        pairs[0]["binding"]["first_page"][-1] = "changed"
    elif change == "status":
        checks[0]["status"] = "wrong_model"
    elif change == "amount":
        pairs[0]["previous_attempt"]["cost_or_reservation_nano"] += 1
    else:
        rows[0][-1]["response"] = "different"
    with pytest.raises(ValueError):
        review.trace_calls(*history)


def response(valid):
    fields = dict.fromkeys(reader.Observation.model_fields["evidence"].annotation.model_fields)
    region = dict(
        id="R01",
        semantic_role="bl_number",
        region_kind="ref_box",
        box_1000=[0, 0, 1000, 1000],
        orientation=None,
        borders=dict.fromkeys(("top", "bottom", "left", "right")),
        static_chrome_kind=None,
        caption_placement=None,
        static_line_ids=[0],
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )
    obj = dict(
        **fields,
        evidence=fields,
        regions=[region],
        visual_defects=[],
        cargo_logical_records=[],
        unresolved_record_line_ids=[] if valid else [0],
    )
    return dict(
        model=reader.MODEL_ID, finish_reason="stop", content=json.dumps(obj), reasoning_tokens=10
    )


@pytest.fixture
def recovery(monkeypatch):
    page = dict(
        source_sha256=FACE[0],
        source_page_index=FACE[1],
        page_index=0,
        raster_sha256="raster",
        deskew_wh=[90, 60],
        role="F",
        effective_dpi=155,
        ocr_lines=[
            dict(
                native_idx=0,
                text="PrivateMock",
                conf=1.0,
                box_raw=[1, 1, 80, 10],
                box_deskewed=[1, 1, 80, 10],
            )
        ],
    )
    image = np.full((60, 90, 3), 255, np.uint8)
    spans = [dict(native_idx=0, start=0, end=7, text="Private")]
    corpus = SimpleNamespace(
        page=lambda k: page,
        image=lambda k: image,
        db=SimpleNamespace(pages={FACE: {"logical_index": 0}}),
        groups={FACE: {"use": "bill"}},
    )
    evidence = SimpleNamespace(
        corpus=corpus,
        history=SimpleNamespace(spans=lambda k, p: spans, issues=lambda k, p, obs: ["independent"]),
        vec=SimpleNamespace(get=lambda k: "vectors", pages={FACE: "page-vector"}),
        wired={FACE: {"candidates": ["wall"]}},
        panels={FACE: "original-stratum"},
        baseline=lambda k: ["baseline"],
    )
    earlier = [
        (
            1,
            dict(selection=store.PARENT, sha256=FACE[0], page_index=FACE[1], attempt=1),
            "answered",
            4,
            response(False),
        )
    ]
    errors = acquire.validation(page, earlier[0])["errors"]
    assert errors == ["record_ids_not_entered_cargo=[0]"]
    original = dict(reader_errors=errors, regions=None)
    plan = SimpleNamespace(
        original={FACE: original},
        pages={FACE: "recovery"},
        guard=lambda key: store.check(key == FACE, "Unauthorized"),
    )
    raw = reading.payload(page, image, errors)
    binding = dict(earlier[0][1], attempt=2, raster="raster", request_sha256=store.sha(raw))
    entries = [(2, binding, "answered", 8, response(True))]

    def measure(visible, current, regions, *, dpi, vectors, wired):
        assert visible is image and current is page and dpi == 155
        assert vectors == "vectors" and wired == ["wall"]
        assert regions[0]["ownership_confidence_mask"] == {"0": "unresolved"}
        return dict(strict_full_in_pct=100, strict_spills=[], shared_wall_gap_after=0)

    def projection(current, validated, measured, ref, vector):
        assert current is page and ref == "page-vector" and vector == "vectors"
        return dict(
            pixel_audit=measured,
            reader_errors=validated["errors"],
            review_reasons=validated["review_reasons"],
            training_approved=False,
        )

    monkeypatch.setattr(review.pixels, "measure_page", measure)
    monkeypatch.setattr(review.projection, "build_proposal", projection)
    monkeypatch.setattr(
        review.extents,
        "audit",
        lambda p, r: dict(polygon_center_outside=1, polygon_tolerant_spills=2),
    )
    return evidence, plan, FACE, earlier, entries


def test_recovery_replays_prior_rejection_before_new_physical_review(recovery):
    _, plan, _, earlier, entries = recovery
    before = deepcopy(plan.original)
    key, row = review.evaluate(*recovery)
    assert key == FACE and plan.original == before
    assert row["stage_status"] == "needs_review" and row["training_approved"] is False
    assert row["attempts"][0]["errors"] == before[key]["reader_errors"]
    assert row["attempts"][1]["errors"] == []
    assert row["control_spans"] == 1 and row["control_line_ids"] == [0]
    assert {
        "baseline",
        "independent",
        "polygon_center_outside",
        "polygon_beyond_tolerance",
        "R01:entered_span_conflict=0",
    } <= set(row["review_reasons"])
    assert row["proposal_sha256"] == store.sha(
        store.encode({k: v for k, v in row.items() if k != "proposal_sha256"})
    )
    review.trace_calls(earlier + entries, {key: row}, [], [])


def test_recovery_refuses_different_prompt_and_success_replacement(recovery):
    _, plan, key, _, entries = recovery
    entries[0][1]["request_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Detached"):
        review.evaluate(*recovery)
    plan.original[key]["regions"] = [{}]
    with pytest.raises(ValueError, match="overwrite"):
        review.evaluate(*recovery)


def test_persistent_failure_does_not_invent_measurements(recovery, monkeypatch):
    ev, _, _, _, entries = recovery
    entries[0] = (*entries[0][:4], response(False))
    monkeypatch.setattr(review.pixels, "measure_page", forbidden)
    monkeypatch.setattr(review.extents, "audit", forbidden)
    ev.history.issues = forbidden
    _, row = review.evaluate(*recovery)
    assert row["stage_status"] == "reader_failed" and row["pixel_audit"] is None
    assert row["extent_audit"] is None and row["control_issues"] == []
    assert [a["call_id"] for a in row["attempts"]] == [1, 2]


@pytest.fixture
def pipeline(history, monkeypatch):
    rows, originals, pairs, checks = history
    state = SimpleNamespace(occurrences=4700, n_proposals=2, snapshots=[])
    ev = SimpleNamespace(
        panels={},
        inventory=lambda proposals: [],
        history=SimpleNamespace(spans=lambda k, page: []),
        corpus=SimpleNamespace(db=None, groups={}, page=lambda k: {}, image=lambda k: None),
    )
    plan = SimpleNamespace(
        original=originals,
        pages=dict.fromkeys(originals, "prior"),
        guard=lambda k: store.check(k == FACE, "Forbidden"),
    )
    monkeypatch.setattr(scope, "snapshot", lambda through: rows[:through])
    monkeypatch.setattr(scope, "original", lambda: {"counts": {"calls": 2}})
    monkeypatch.setattr(scope, "Plan", lambda corpus: plan)
    monkeypatch.setattr(review.release, "Evidence", lambda: ev)
    monkeypatch.setattr(review, "code", lambda *modules: {"source": "pin"})
    monkeypatch.setattr(review.pairing, "history", lambda plan, records: ([RIDER], []))
    monkeypatch.setattr(review.sequence, "replay", lambda corpus, k: pairs[0])
    monkeypatch.setattr(review.recheck, "replay", lambda *args: checks[0])
    monkeypatch.setattr(
        review.documents, "assemble", lambda *args: [{"n_proposals": state.n_proposals}]
    )
    monkeypatch.setattr(review.queues, "route", lambda *args: [{"queue": "independent_audit"}])
    monkeypatch.setattr(
        review.release, "counts", lambda *args: dict(occurrences=state.occurrences, attempted=2)
    )

    def publish(mode, root, data, **receipt):
        state.snapshots.append((mode, root, data, receipt))
        return "mock-receipt"

    monkeypatch.setattr(review, "publish", publish)
    return state


def test_full_review_sees_newly_reconciled_later_page(monkeypatch, pipeline, history):
    rows, originals, _, checks = history
    plan = scope.Plan(None)
    plan.guard = lambda k: store.check(k == RIDER, "unexpected")
    new = originals.pop(RIDER)
    expected = new.pop("sequence_check")
    for r in rows[-2:]:
        r[1].update(sha256=RIDER[0], page_index=RIDER[1])
    checks[0]["binding"] = rows[-1][1]
    checks[0]["previous_attempt"]["binding"] = rows[-2][1]
    monkeypatch.setattr(review.dispatch, "index", lambda records: ({FACE: []}, {RIDER: []}))
    monkeypatch.setattr(review, "evaluate", lambda *args: (RIDER, new))
    monkeypatch.setattr(
        review.release, "reconcile", lambda pair, p: p[RIDER].update(sequence_check=expected)
    )

    def replay(page, proposal, image, records, spans):
        assert proposal is new and proposal["sequence_check"] == expected
        return checks[0]

    monkeypatch.setattr(review.recheck, "replay", replay)
    review.run("build", through=6, workers=2)
    assert len(pipeline.snapshots) == 1


@pytest.mark.parametrize("mode", ["build", "verify"])
def test_snapshot_identity_and_old_sequence_preservation(mode, pipeline, history):
    rows, originals, pairs, checks = history
    before = deepcopy(originals)
    review.run(mode, through=6, workers=2)
    ((used, path, data, meta),) = pipeline.snapshots
    assert used == mode and path.name == "extraction-00006" and originals == before
    assert meta["parents"][scope.ORIGINAL] == scope.RECEIPT
    assert (
        meta["ledger_sha256"] == store.sha(store.encode(rows))
        and meta["use"] == "private_review_only"
    )
    assert data["pairs"] == pairs and data["cell_reviews"] == checks
    assert meta["counts"]["pair_calls"] == 2 and meta["counts"]["cell_reviews"] == 1


@pytest.mark.parametrize(
    "reason", ["code", "pair", "occurrences", "proposals", "calls", "identity", "workers"]
)
def test_changed_snapshot_refused_before_publish(reason, pipeline, history, monkeypatch):
    rows, originals, pairs, _ = history
    if reason == "code":
        pins = iter(["pin", "changed"])
        monkeypatch.setattr(review, "code", lambda *modules: next(pins))
    elif reason == "pair":
        pairs[0]["parsed"] = None
    elif reason == "occurrences":
        pipeline.occurrences -= 1
    elif reason == "proposals":
        pipeline.n_proposals -= 1
    elif reason == "calls":
        rows[-1][-1]["response"] = 99
    elif reason == "identity":
        del originals[RIDER]
    with pytest.raises(ValueError):
        review.run("build", through=6, workers=0 if reason == "workers" else 2)
    assert not pipeline.snapshots
