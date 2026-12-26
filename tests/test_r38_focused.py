"""Synthetic, sealed parent snapshots. No external data, real router or ledger."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from scripts.r38_refine import focused as f
from scripts.r38_supervision.store import PARENT, encode, sha

KEY = ("a" * 64, 3)


def forbidden(*args, **kwargs):
    pytest.fail("No network or ledger operation")


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(f.httpx, "Client", forbidden)
    monkeypatch.setattr(f, "ROOT", tmp_path)
    monkeypatch.setattr(f.acquire, "ROOT", tmp_path)
    monkeypatch.setattr(f.acquire, "Corpus", forbidden)
    monkeypatch.setattr(f.transport, "DB", tmp_path / "unused")
    for fn in ("reserve", "finish", "init", "records", "submit", "extract"):
        monkeypatch.setattr(f.transport, fn, forbidden)
    monkeypatch.setattr(f.pool, "dispatch", forbidden)
    monkeypatch.setattr(f.controls, "Controls", forbidden)
    monkeypatch.setattr(f.scope, "snapshot", forbidden)


def seal(p):
    p.pop("proposal_sha256", None)
    p["proposal_sha256"] = sha(encode(p))


@pytest.fixture
def packet():
    box = [2, 10, 75, 18]
    page = dict(
        pdf_id="synthetic",
        page_index=0,
        n_pages=1,
        source_sha256=KEY[0],
        source_page_index=KEY[1],
        raster_sha256="raster",
        page_sha256="page",
        ocr_pipeline="mock",
        clockwise_degrees=0,
        raster_only=False,
        width_raw=100,
        height_raw=300,
        effective_dpi=200,
        raster_renderer="synthetic",
        raster_pdf_rotation=0,
        role="F",
        use="bill",
        split="train",
        training_approved=False,
        deskew_wh=[100, 300],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        ocr_lines=[
            dict(
                native_idx=0,
                text="Page 1 of 2",
                box_raw=box,
                box_deskewed=box,
                conf=1.0,
                detection_index=0,
                polygon_raw=[],
            )
        ],
    )
    region = dict(
        id="R01",
        semantic_role="page_number",
        region_kind="brand_header",
        orientation="horizontal",
        box_norm_canonical=[0, 0, 1, 0.12],
        static_line_ids=[0],
        clerk_line_ids=[],
        mixed_line_ids=[],
        mixed_line_splits=[],
        unresolved_line_ids=[],
        table_column_headers=[],
        table_columns_resolved=True,
        ownership_confidence_mask={"0": "proposed"},
    )
    ref = dict(sha256=KEY[0], page_index=KEY[1])
    group = dict(
        ref,
        split="train",
        use="bill",
        role="F",
        training_approved=False,
        development_eligible=True,
        disposition="development",
        split_group_id="s",
        isolation_group_id="i",
    )
    p = dict(
        {k: v for k, v in page.items() if k != "ocr_lines"},
        regions=[region],
        reader_errors=[],
        native_ref=dict(
            ref,
            record_sha256=f.controls._raw_hash(page),
            logical_index=0,
            pdf_id="synthetic",
            raster_sha256="raster",
        ),
        split_binding=group,
        control_line_ids=[],
        control_spans=0,
        page_role="cover_bl",
        masks=dict(
            regions=["proposed"] + ["unused"] * 51,
            controls=dict(page_role="proposed"),
            cargo_logical_records=[],
        ),
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
        extent_audit=dict(spill_measurements=[]),
        review_reasons=["never_send_my_reason"],
        historical_notes="never_send_my_answer",
    )
    seal(p)
    authority = dict(
        group,
        annotation_eligible=True,
        annotation_lane="development",
        limited_review_eligible=False,
        annotation_holds=[],
        shipment_boundaries=[],
        raster_only=False,
        pdf_id="synthetic",
        logical_index=0,
        raster_sha256="raster",
        transfer_approved=False,
    )
    image = np.full((300, 100, 3), 255, np.uint8)
    rows = [(1, dict(ref, selection=PARENT, attempt=1), "answered", 4, {"mock": "private_β"})]
    doc = dict(
        use="bill",
        owner=list(KEY),
        training_approved=False,
        sequence_observed=True,
        pages=[dict(source_sha256=KEY[0], source_page_index=KEY[1], artwork="primary")],
    )
    corpus = SimpleNamespace(
        page=lambda k: page, image=lambda k: image, db=SimpleNamespace(documents=[doc])
    )
    plan = SimpleNamespace(
        authority={KEY: authority},
        pages={KEY: "development"},
        corpus=corpus,
        guard=lambda k: f.check(k == KEY, "Unauthorized"),
    )
    return SimpleNamespace(
        page=page,
        p=p,
        authority=authority,
        image=image,
        rows=rows,
        plan=plan,
        control=SimpleNamespace(spans=lambda k, p: []),
    )


def parent(x, through=1, *, checks=(), pairs=()):
    directory = f.ROOT / f"extraction-{through:05d}"
    directory.mkdir(exist_ok=True)
    files = {}
    for name, rows in (("cell_reviews", checks), ("proposals", [x.p]), ("pairs", pairs)):
        file = directory / (name + ".jsonl")
        data = b"".join(map(encode, rows))
        file.write_bytes(data)
        files[file.name] = sha(data)
    prefix = sha(encode(x.rows[:through]))
    info = dict(
        selection_sha256=PARENT,
        training_approved=False,
        use="private_review_only",
        files=files,
        counts=dict(calls=through, attempted=1, cell_reviews=len(checks), pair_pages=len(pairs)),
        parents={
            **f.release.PARENTS,
            f.scope.ORIGINAL: f.scope.RECEIPT,
            "membership": f.scope.MEMBERSHIP,
        },
        ledger_sha256=prefix,
    )
    raw = encode(info)
    (directory / "summary.json").write_bytes(raw)
    return f._Parent(through, sha(raw), prefix)


def prepare(x, source, errors=None):
    job = f.focus.plan(x.page, x.p, None, [], x.authority)
    raw = f.payload(x.page, x.p, x.image, job, x.authority, errors)
    return f.binding(job, x.p, source.through, source.digest, raw, 2 if errors else 1), raw


def append(x, source, *, invalid=False, errors=None):
    b, _ = prepare(x, source, errors)
    line = dict(
        native_idx=0,
        pieces=[dict(text=None, region_id="R01", kind="counter", column="none")],
        evidence="number at top",
    )
    content = dict(lines=[] if invalid else [line], regions=[])
    data = dict(
        model=f.reader.MODEL_ID,
        reasoning_tokens=10,
        finish_reason="stop",
        content=json.dumps(content),
    )
    x.rows.append((len(x.rows) + 1, b, "answered", 15, data))
    return x.rows[-1]


def replay(x, review=None):
    return f.replay(x.page, x.p, review, [], x.authority, x.image, f.index(x.rows)[KEY])


def test_wire_is_blind_ordered_and_deterministic(packet):
    x = packet
    source = parent(x)
    b, raw = prepare(x, source)
    assert (b, raw) == prepare(x, source)
    body = json.loads(raw)
    assert b["task"] == "focus_review" and b["selection"] == PARENT
    assert body["provider"] == f.transport.routing(True) and body["provider"]["zdr"]
    assert body["max_tokens"] == f.transport.OUTPUT_LIMIT and body["reasoning"] == {
        "effort": "xhigh"
    }
    assert len(body["messages"]) == 2 and body["model"] == f.reader.MODEL_ID
    assert body["response_format"]["json_schema"] == f.focus.JSON_SCHEMA_SPEC
    assert b"never_send" not in raw and b"private_" not in raw and b"Page 1 of 2" in raw
    assert x.p["proposal_sha256"].encode() not in raw
    _, raw = prepare(x, source, ["schema:private_path"])
    assert b"schema_mismatch" in raw and b"private_path" not in raw
    with pytest.raises(ValueError, match="feedback"):
        prepare(x, source, ["positive_entry_conflict=0"])


def test_original_parent_survives_later_review_and_repair(packet):
    x = packet
    source = parent(x)
    first = append(x, source, invalid=True)
    previous = replay(x)
    assert previous["errors"] == ["line_target_set"]
    later = dict(call_id=3, previous_attempt=None, decisions={"unrelated": True})
    x.rows.append((3, {"task": "cell_review"}, "answered", 3, {}))
    repaired = append(x, source, errors=previous["errors"])
    result = replay(x, later)
    assert result["previous_attempt"] == previous and result["call_id"] == 4
    assert result["decisions"]["lines"][0]["spans"][0]["kind"] == "counter"
    assert result["response_sha256"] == sha(encode(repaired[-1]))
    assert result["training_approved"] is result["reuse_approved"] is False
    assert first[1]["request_sha256"] != repaired[1]["request_sha256"]
    assert f._prefixes(x.rows, {1, 3}) == {n: sha(encode(x.rows[:n])) for n in (1, 3)}
    x.rows.append((5, dict(repaired[1], attempt=3), *repaired[2:]))
    with pytest.raises(ValueError, match="Repeated"):
        f.index(x.rows)


@pytest.mark.parametrize(
    "field",
    [
        "raster",
        "request_sha256",
        "proposal_sha256",
        "job_sha256",
        "review_sha256",
        "membership",
        "selection",
        "pair_sha256",
        "extraction_sha256",
    ],
)
def test_tampered_binding_fails_closed(packet, field):
    x = packet
    row = append(x, parent(x))
    row[1][field] = "changed"
    with pytest.raises(ValueError):
        replay(x)


def test_no_rebill_after_parent_change_or_success(packet):
    x = packet
    original = parent(x)
    append(x, original)
    source = parent(x, 2)
    for repair in (False, True):
        jobs, stats = f.schedule(
            x.plan, source, x.control, f.index(x.rows), repair=repair, covers_only=True
        )
        assert jobs == [] and stats["replayed"] == 1
    x.p["historical_notes"] = "different"
    seal(x.p)
    with pytest.raises(ValueError, match="Changed proposal"):
        f.schedule(x.plan, parent(x, 2), x.control, f.index(x.rows), repair=False, covers_only=True)
    append(x, source)
    with pytest.raises(ValueError, match="Repeated"):
        f.index(x.rows)


def test_old_receipt_and_row_bytes_must_match(packet):
    x = packet
    source = parent(x)
    entry = append(x, source)
    x.rows[0][4]["mock"] = "wrong"
    with pytest.raises(ValueError, match="extraction"):
        f.index(x.rows)
    x.rows[0][4]["mock"] = "private_β"
    entry[1]["through"] = 2
    with pytest.raises(ValueError, match="binding"):
        f.index(x.rows)
    entry[1]["through"] = 1
    (source.directory / "proposals.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="record"):
        source.get(KEY)


def test_pending_and_unauthorized_are_not_resumed(packet):
    x = packet
    source = parent(x)
    row = append(x, source)
    x.rows[-1] = (*row[:2], "pending", f.transport.RESERVE, None)
    with pytest.raises(ValueError, match="Pending"):
        f.schedule(x.plan, source, x.control, f.index(x.rows), repair=False, covers_only=True)
    x.authority["annotation_eligible"] = False
    with pytest.raises(ValueError, match="Ineligible"):
        f.schedule(x.plan, source, x.control, {}, repair=False, covers_only=True)


def test_nonfaces_require_complete_pairs(packet):
    x = packet
    source = parent(x)
    k = ("b" * 64, 1)
    x.plan.corpus.db.documents[0]["pages"].append(
        dict(source_sha256=k[0], source_page_index=k[1], artwork="primary")
    )
    x.plan.guard = lambda key: f.check(key in (KEY, k), "unauthorized")
    source.pages[k] = source.pages[KEY]
    assert f._complete(x.plan, source) == set()
    source.pairs[k] = ("comparison", False, KEY)
    assert f._complete(x.plan, source) == set()
    source.pairs[k] = ("comparison", True, KEY)
    assert f._complete(x.plan, source) == {k}
    source.pairs[k] = ("comparison", True, k)
    with pytest.raises(ValueError, match="owner"):
        f._complete(x.plan, source)


@pytest.mark.parametrize(
    "change", ["model", "provider", "max_tokens", "reasoning", "response_format"]
)
def test_unsafe_request_refused_before_any_reservation(packet, change):
    b, raw = prepare(packet, parent(packet))
    body = json.loads(raw)
    if change == "provider":
        body[change]["zdr"] = False
    else:
        body[change] = None
    altered = json.dumps(body).encode()
    b["request_sha256"] = sha(altered)
    with pytest.raises(ValueError, match="Unsafe"):
        f._submit(None, b, altered)


def test_run_builds_deterministic_requests_then_mock_pool(packet, monkeypatch, capsys):
    x = packet
    source = parent(x)
    expected, raw = prepare(x, source)
    monkeypatch.setattr(f.scope, "snapshot", lambda: x.rows)
    monkeypatch.setattr(f.scope, "Inventory", lambda c: x.plan)
    monkeypatch.setattr(f.acquire, "Corpus", lambda: x.plan.corpus)
    monkeypatch.setattr(f.controls, "Controls", lambda: x.control)
    f.run(1, source.digest, 2, limit=1, covers_only=True)
    assert str(len(raw)) in capsys.readouterr().out
    calls = []

    def submit(client, b, request):
        assert b == expected and request == raw
        calls.append(b)
        return append(x, source)

    def send(jobs, workers, work):
        assert workers == 2 and len(jobs) == 1
        assert work(object(), jobs.pop()) == ("parsed", 15)

    monkeypatch.setattr(f, "_submit", submit)
    monkeypatch.setattr(f.pool, "dispatch", send)
    f.run(1, source.digest, 2, send=True)
    f.run(1, source.digest, 2, send=True)
    assert calls == [expected]
    with f._single_sender(True), pytest.raises(BlockingIOError), f._single_sender(True):
        pytest.fail("Two simultaneous senders")


def test_uncertain_transport_settles_one_full_reservation(packet, monkeypatch):
    b, raw = prepare(packet, parent(packet))
    events = []

    def reserve(record):
        assert record == b
        events.append("reserve")
        return 2

    def post(url, *, content, follow_redirects):
        assert url == f.transport.URL and not follow_redirects and content == raw
        events.append("attempt")
        raise f.httpx.ReadTimeout("private-error")

    monkeypatch.setattr(f.transport, "reserve", reserve)
    monkeypatch.setattr(f.transport, "finish", lambda *args: events.append(args))
    entry = f._submit(SimpleNamespace(post=post), b, raw)
    assert events == [
        "reserve",
        "attempt",
        (2, "unconfirmed", {"error_type": "ReadTimeout"}, f.transport.RESERVE),
    ]
    assert entry[2:] == ("unconfirmed", f.transport.RESERVE, {"error_type": "ReadTimeout"})


@pytest.mark.parametrize("status", ["pending", "answered", "unconfirmed"])
def test_first_crop_refuses_changed_cell_review_after_parent(packet, monkeypatch, status):
    x = packet
    source = parent(x)
    binding = dict(sha256=KEY[0], page_index=KEY[1], task="cell_review")
    x.rows.append((2, binding, status, 1, {}))
    monkeypatch.setattr(f.scope, "snapshot", lambda: x.rows)
    monkeypatch.setattr(f.scope, "Inventory", lambda c: x.plan)
    monkeypatch.setattr(f.acquire, "Corpus", lambda: x.plan.corpus)
    monkeypatch.setattr(f.controls, "Controls", lambda: x.control)
    with pytest.raises(ValueError, match="later full review"):
        f.run(1, source.digest, 1, send=True)
    binding["page_index"] += 1
    f.run(1, source.digest, 1)
