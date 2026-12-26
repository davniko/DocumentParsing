"""Replay, authorization and dispatch checks using only synthetic records and rasters."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 dispatch uses the upright frame pipeline")

from scripts.r38_refine import dispatch, reading, scope
from scripts.r38_supervision import acquire, reader, transport


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected file, ledger or network access")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(scope, "ROOT", tmp_path)
    monkeypatch.setattr(scope, "table", forbidden)
    monkeypatch.setattr(acquire, "pinned", forbidden)
    monkeypatch.setattr(acquire, "Corpus", forbidden)
    monkeypatch.setattr(acquire, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(acquire, "httpx", SimpleNamespace(Client=forbidden))
    monkeypatch.setattr(dispatch.pool, "dispatch", forbidden)
    for name in ("init", "reserve", "finish", "records", "submit"):
        monkeypatch.setattr(transport, name, forbidden)


def document(i, status="unrequested", **options):
    page = dict(
        source_sha256=f"{i:064x}", source_page_index=3, artwork="primary", stage_status=status
    )
    owner = dict(
        use="bill",
        disposition="development",
        development_eligible=True,
        training_approved=False,
        split="train",
        n_primary=1,
        n_occurrences=1,
        isolation_group_id=i,
        stage_status=status,
        pages=[page],
    )
    return {**owner, **options}


def test_project_exposure_partial_and_sequence_only():
    docs = [document(i) for i in range(6)]
    docs[2].update(n_occurrences=2)
    docs[2]["pages"].append(dict(artwork="repeat", stage_status="sequence_only"))
    docs[3]["stage_status"] = "incomplete"
    docs[4]["use"] = "fixed"
    docs[5]["disposition"] = "protected"
    sources = [dict(isolation_group_id=0, benchmark24=True)]
    development = [dict(isolation_group_id=1)]
    assert scope.project(docs, sources, development) == {
        (f"{i:064x}", 3): "extension" for i in range(4)
    }
    docs[2]["pages"][1]["stage_status"] = "unrequested"
    with pytest.raises(ValueError, match="secondary"):
        scope.project(docs, sources, development)


def test_project_duplicate_and_invalid_owner():
    item = document(1)
    with pytest.raises(ValueError, match="Duplicate owner"):
        scope.project([item, item], [], [])
    for update in (
        dict(development_eligible=False),
        dict(split="val"),
        dict(training_approved=True),
    ):
        with pytest.raises(ValueError, match="Invalid development owner"):
            scope.project([{**item, **update}], [], [])
    with pytest.raises(ValueError, match="baseline"):
        scope.project([document(1, "other")], [], [])


def page(key):
    box = [1, 2, 55, 14]
    return dict(
        source_sha256=key[0],
        source_page_index=key[1],
        page_index=0,
        role="F",
        raster_sha256=scope.sha(scope.encode(key)),
        deskew_wh=[90, 60],
        ocr_lines=[
            dict(
                native_idx=0,
                text="synthetic-" + key[0][-6:],
                box_raw=box,
                box_deskewed=box,
                conf=0.9,
            )
        ],
    )


def response(valid):
    fields = dict.fromkeys(reader.Observation.model_fields["evidence"].annotation.model_fields)
    cell = dict(
        id="R01",
        semantic_role="bl_number",
        region_kind="ref_box",
        box_1000=[0, 0, 1000, 1000],
        orientation=None,
        borders=dict.fromkeys(("top", "bottom", "left", "right")),
        static_chrome_kind=None,
        caption_placement=None,
        static_line_ids=[],
        clerk_line_ids=[0],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )
    obj = dict(
        **fields,
        evidence=fields,
        regions=[cell],
        visual_defects=[],
        cargo_logical_records=[],
        unresolved_record_line_ids=[] if valid else [0],
    )
    return dict(
        model=reader.MODEL_ID, finish_reason="stop", content=json.dumps(obj), reasoning_tokens=12
    )


@pytest.fixture
def panel(monkeypatch):
    # Exercise Plan's real cohort equality checks without reading the originals.
    docs = [
        document(
            i,
            "reader_failed" if i < 5 else "needs_review" if i < 210 else "unrequested",
            split="train" if i < 551 else "expansion",
        )
        for i in range(853)
    ]
    sources = [dict(isolation_group_id=i, benchmark24=True) for i in range(551, 853)]
    groups, refs, proposals, rows = {}, {}, [], []
    for i, doc in enumerate(docs):
        key = (doc["pages"][0]["source_sha256"], 3)
        ref = dict(sha256=key[0], page_index=3, pdf_id=f"synthetic-{i}")
        refs[key] = ref
        groups[key] = dict(doc, **ref, role="F")
        if i >= 210:
            continue
        errors = ["R01:empty_or_repeated_header"] if i < 5 else []
        proposals.append(
            dict(native_ref=ref, reader_errors=errors, regions=None if errors else [{}])
        )
        for attempt in range(1, 3 if errors else 2):
            binding = dict(
                sha256=key[0], page_index=key[1], selection=scope.PARENT, attempt=attempt
            )
            rows.append((len(rows) + 1, binding, "answered", 1, {}))
    files = {
        "proposals.jsonl": proposals,
        "documents.jsonl": docs,
        "sources.jsonl": sources,
        "bills.jsonl": [],
    }
    pins = {scope.ORIGINAL: scope.RECEIPT, **acquire.PINS}
    meta = dict(files={}, ledger_sha256=scope.sha(scope.encode(rows)), counts={"calls": len(rows)})

    def pinned(stage, digest):
        assert pins[stage] == digest
        return meta

    keys = list(groups)
    corpus = SimpleNamespace(
        db=SimpleNamespace(pages=refs),
        pilot=dict.fromkeys(keys[199:210]),
        development=dict.fromkeys(keys[:199]),
        groups=groups,
        page=page,
        image=lambda key: np.full((60, 90, 3), 255, np.uint8),
    )
    monkeypatch.setattr(acquire, "pinned", pinned)
    monkeypatch.setattr(scope, "table", lambda root, name, pins: files[name])
    monkeypatch.setattr(acquire, "Corpus", lambda: corpus)
    monkeypatch.setattr(transport, "records", lambda: iter(rows))
    return SimpleNamespace(
        corpus=corpus, plan=scope.Plan(corpus), files=files, rows=rows, first=len(rows)
    )


def append(panel, key, *, status="answered", valid=True, errors=None, attempt=1):
    raw = reading.payload(page(key), panel.corpus.image(key), errors)
    binding = dict(
        selection=scope.PARENT,
        sha256=key[0],
        page_index=key[1],
        raster=page(key)["raster_sha256"],
        request_sha256=scope.sha(raw),
        attempt=attempt,
    )
    data = response(valid) if status == "answered" else None
    panel.rows.append((len(panel.rows) + 1, binding, status, 1, data))
    return panel.rows[-1]


def test_plan_pins_populations_owners_and_order(panel):
    keys = panel.plan.lane("recovery")
    assert keys == sorted(
        keys, key=lambda k: scope.sha(scope.encode([panel.corpus.db.pages[k]["pdf_id"], k]))
    )
    with pytest.raises(ValueError, match="Unknown"):
        panel.plan.lane("unknown")
    assert len(panel.plan.lane("extension")) == 302
    removed = panel.files["documents.jsonl"].pop()
    with pytest.raises(ValueError, match="scope"):
        scope.Plan(panel.corpus)
    panel.files["documents.jsonl"].append(removed)
    panel.files["proposals.jsonl"].pop()
    with pytest.raises(ValueError, match="Detached"):
        scope.Plan(panel.corpus)


@pytest.mark.parametrize(
    "change",
    [
        dict(split="val"),
        dict(training_approved=True),
        dict(development_eligible=False),
        dict(use="fixed"),
        dict(disposition="reserve"),
        dict(page_index=0),
    ],
)
def test_guard_rechecks_permissions_after_plan_creation(panel, change):
    key = panel.plan.lane("recovery")[0]
    panel.corpus.groups[key].update(change)
    with pytest.raises(ValueError, match="scope"):
        dispatch.schedule(panel.plan, "recovery", panel.rows, False)


def test_snapshot_boundaries_and_whole_ledger_integrity(panel):
    item = append(panel, panel.plan.lane("comparison")[0], status="pending")
    assert scope.snapshot() == panel.rows
    assert scope.snapshot(panel.first) == panel.rows[:-1]
    for boundary in (panel.first - 1, panel.first + 1, panel.first + 2):
        with pytest.raises(ValueError):
            scope.snapshot(boundary)
    for tampered in (
        (999, *item[1:]),
        (item[0], dict(item[1], selection="foreign"), *item[2:]),
        (*item[:3], transport.LIMIT, item[-1]),
    ):
        panel.rows[-1] = tampered
        with pytest.raises(ValueError, match="lineage"):
            scope.snapshot(panel.first)
    panel.rows.pop()
    panel.rows[0][1]["attempt"] += 1
    with pytest.raises(ValueError, match="lineage"):
        scope.snapshot()


def test_index_isolates_other_task_types_and_keeps_attempt_ordinals(panel):
    key = panel.plan.lane("recovery")[0]
    for extra in (dict(first_page=["other", 0, "raster"]), dict(task="review")):
        panel.rows.append(
            (len(panel.rows) + 1, dict(selection=scope.PARENT, **extra), "pending", 1, None)
        )
    item = append(panel, key, attempt=3, errors=panel.plan.original[key]["reader_errors"])
    prior, new = dispatch.index(scope.snapshot())
    assert len(prior[key]) == 2 and new == {key: [item]}
    item[1]["attempt"] = 4
    with pytest.raises(ValueError, match="Nonconsecutive"):
        dispatch.index(panel.rows)
    item[1]["attempt"] = True
    with pytest.raises(ValueError, match="binding"):
        dispatch.index(panel.rows)
    with pytest.raises(ValueError, match="Missing"):
        dispatch.index(panel.rows[: panel.first - 1])


def test_prevent_successful_overwrite_and_foreign_work(panel):
    with pytest.raises(ValueError, match="overwrite"):
        dispatch.schedule(panel.plan, "prior", panel.rows, False)
    append(panel, ("f" * 64, 5))
    with pytest.raises(ValueError, match="Foreign"):
        dispatch.schedule(panel.plan, "comparison", panel.rows, False)


def test_recovery_and_one_validation_repair_only(panel):
    key = panel.plan.lane("recovery")[0]
    expected = panel.plan.original[key]["reader_errors"]
    assert dispatch.schedule(panel.plan, "recovery", panel.rows, False)[0] == (key, 3, expected)
    append(panel, key, errors=expected, attempt=3, valid=False)
    issues = ["record_ids_not_entered_cargo=[0]"]
    assert dispatch.schedule(panel.plan, "recovery", panel.rows, True) == [(key, 4, issues)]
    assert key not in [
        job[0] for job in dispatch.schedule(panel.plan, "recovery", panel.rows, False)
    ]
    append(panel, key, errors=issues, attempt=4, valid=False)
    assert dispatch.schedule(panel.plan, "recovery", panel.rows, True) == []
    append(panel, key, errors=issues, attempt=5)
    with pytest.raises(ValueError, match="Unjustified"):
        dispatch.schedule(panel.plan, "recovery", panel.rows, False)


@pytest.mark.parametrize(
    "status",
    ["incomplete", "unconfirmed", "wrong_model", "http_error", "missing_reasoning", "answered"],
)
def test_no_repeat_on_failure_or_valid_answer(panel, status):
    key = panel.plan.lane("comparison")[0]
    append(panel, key, status=status)
    assert dispatch.schedule(panel.plan, "comparison", panel.rows, True) == []
    assert len(dispatch.schedule(panel.plan, "comparison", panel.rows, False)) == 340
    append(panel, key, attempt=2)
    with pytest.raises(ValueError, match="Unjustified"):
        dispatch.schedule(panel.plan, "comparison", panel.rows, True)


@pytest.mark.parametrize("repair", [True, False])
@pytest.mark.parametrize(
    "drift", ["pending", "request", "raster", "pixels", "page", "unknown_status"]
)
def test_selected_lane_preflight_blocks_dispatch_even_beyond_limit(panel, repair, drift):
    keys = panel.plan.lane("comparison")
    append(panel, keys[0], valid=False)
    key = keys[-1]
    item = append(
        panel, key, status=drift if drift in {"pending", "unknown_status"} else "answered"
    )
    if drift == "request":
        item[1]["request_sha256"] = "wrong"
    elif drift == "raster":
        item[1]["raster"] = "other"
    elif drift == "pixels":
        panel.corpus.image = lambda k: np.zeros((60, 90, 3), np.uint8)
    elif drift == "page":
        panel.corpus.page = lambda k: dict(page(k), source_page_index=4)
    with pytest.raises(ValueError, match=r"Unsettled|Detached"):
        dispatch.run("comparison", workers=1, limit=1, repair=repair, send=True)


def test_pending_on_other_lane_and_mocked_dispatch(panel, monkeypatch, capsys):
    append(panel, panel.plan.lane("extension")[0], status="pending")
    keys = panel.plan.lane("comparison")
    append(panel, keys[0])
    expected = keys[1:4]
    calls = []

    def submit(client, key, raster, raw, attempt):
        assert client is sentinel and raster == page(key)["raster_sha256"] and attempt == 1
        assert raw == reading.payload(page(key), panel.corpus.image(key))
        calls.append(key)
        if key == expected[2]:
            return 500, "incomplete", {}, 5
        return 499, "answered", response(key == expected[0]), 3

    def dispatch_fake(jobs, workers, work):
        assert workers == 2
        assert [work(sentinel, job) for job in jobs] == [
            ("parsed", 3),
            ("invalid", 3),
            ("incomplete", 5),
        ]

    sentinel = object()
    monkeypatch.setattr(dispatch.pool, "dispatch", dispatch_fake)
    monkeypatch.setattr(transport, "submit", submit)
    dispatch.run("comparison", workers=2, limit=3, repair=False, send=True)
    assert calls == expected
    assert "synthetic-" not in capsys.readouterr().out


def test_no_eligible_jobs_and_dry_run_never_use_transport(panel):
    dispatch.run("comparison", 2, True, None, True)
    dispatch.run("comparison", 1, False, 2, False)
    panel.corpus.page = lambda k: page(("f" * 64, 1))
    with pytest.raises(ValueError, match="Duplicate request"):
        dispatch.run("comparison", 1, False, 2, False)


@pytest.mark.parametrize(("workers", "limit"), [(0, None), (1, 0), (1, -1)])
def test_invalid_run_size_fails_before_initialization(workers, limit):
    with pytest.raises(ValueError, match="run size"):
        dispatch.run("recovery", workers, False, limit, True)


def test_repeat_only_bound_unsaved_results(panel, monkeypatch):
    key = panel.plan.lane("comparison")[0]
    i, b, *_ = append(panel, key, status="unconfirmed")
    issue = dispatch.interruption
    decision = issue.failure(i, b)
    loss = (i, b, "unconfirmed", transport.RESERVE, decision)
    panel.rows[-1] = loss
    monkeypatch.setattr(
        issue,
        "report",
        lambda: {"failed": {"database_is_locked": {str(i): decision["binding_sha256"]}}},
    )
    assert dispatch.schedule(panel.plan, "comparison", panel.rows, True) == [(key, 2, issue.REPLAY)]
    assert dispatch.request(page(key), panel.corpus.image(key), issue.REPLAY) == reading.payload(
        page(key), panel.corpus.image(key)
    )
    for changed in [
        (i + 1, *loss[1:]),
        (*loss[:3], 0, decision),
        (i, {**b, "attempt": 2}, *loss[2:]),
        (*loss[:-1], {**decision, "incident_sha256": "x"}),
    ]:
        with pytest.raises(ValueError, match="Unbound"):
            issue.identified(changed)


def test_recover_confirmed_exhaustion_without_changing_inputs(panel):
    key = panel.plan.lane("comparison")[0]
    entry = append(panel, key, status="incomplete")
    metadata = dict(
        model=reader.MODEL_ID,
        finish_reason="length",
        completion_tokens=transport.OUTPUT_LIMIT,
        reasoning_tokens=transport.OUTPUT_LIMIT,
        content=None,
    )
    panel.rows[-1] = (*entry[:-1], metadata)
    (job,) = dispatch.schedule(panel.plan, "comparison", panel.rows, True)
    assert job == (key, 2, ["completion_length"])
    raw = dispatch.request(page(key), panel.corpus.image(key), job[2])
    expected = json.loads(reading.payload(page(key), panel.corpus.image(key)))
    actual = json.loads(raw)
    assert actual["messages"][0]["content"].endswith(expected["messages"][0]["content"])
    assert actual["messages"][0]["content"] != expected["messages"][0]["content"]
    actual["messages"][0] = expected["messages"][0]
    assert actual == expected
    binding = dict(entry[1], attempt=2, request_sha256=scope.sha(raw))
    panel.rows.append((len(panel.rows) + 1, binding, "incomplete", 1, metadata))
    assert not dispatch.schedule(panel.plan, "comparison", panel.rows, True)
    for field in ("model", "finish_reason", "completion_tokens", "reasoning_tokens"):
        assert dispatch.rejection(page(key), (*entry[:-1], {**metadata, field: None})) is None
