"""Offline publication. Synthetic ledger and pages, real request and evidence checks."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 release requires the Paddle CPU image tools")

from scripts.r38_supervision import release as r
from scripts.r38_supervision import store

HIDDEN = "SYNTHETIC_LINE_MUST_STAY_PRIVATE"
PASSED = "checks_passed_pending_audit"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Attempted to access a real ledger, service or corpus")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(r.acquire, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(r.acquire.httpx, "Client", forbidden)
    for name in ("init", "reserve", "finish", "submit"):
        monkeypatch.setattr(r.transport, name, forbidden)
    for module, name in (
        (r.acquire, "Corpus"),
        (r.acquire, "pinned"),
        (r.vectors, "VectorIndex"),
        (r.skew_audit, "records"),
        (r.cells, "records"),
        (r.controls, "Controls"),
    ):
        monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(r, "ROOT", tmp_path)
    rows = []
    monkeypatch.setattr(r.transport, "records", lambda: iter(rows))
    return rows


@pytest.mark.parametrize(
    "errors,reasons,want",
    [
        ([], [], PASSED),
        ([], ["flag"], "needs_review"),
        (["error"], [], "reader_failed"),
        (["error"], ["flag"], "reader_failed"),
    ],
)
def test_status_precedence(errors, reasons, want):
    assert r.status(errors, reasons) == want


def audit(**changes):
    values = dict(
        strict_full_in_pct=92,
        strict_spills=[],
        shared_wall_gap_after=None,
        nonblank_lines=10,
        post_snap_spills=[],
        post_snap_full_in_pct=100,
    )
    return {**values, **changes}


def test_gate_union_strict_boundary_and_final_digest():
    row = dict(training_approved=False, review_reasons=[], reader_errors=[], pixel_audit=audit())
    raw = r.gate(row, [], [])
    assert raw["stage_status"] == PASSED and raw["training_approved"] is False
    assert raw.pop("proposal_sha256") == store.sha(store.encode(raw))
    raw.update(
        pixel_audit=audit(strict_full_in_pct=91.99, strict_spills=[0], shared_wall_gap_after=0.1),
        review_reasons=["prior", "same"],
    )
    result = r.gate(raw, ["same", "frame"], ["same", "control", "extra"])
    assert result["review_reasons"] == sorted(
        [
            "same",
            "prior",
            "frame",
            "control",
            "extra",
            "strict_containment_below_92pct",
            "native_box_protrudes",
            "unresolved_shared_wall",
        ]
    )
    assert result["stage_status"] == "needs_review"
    assert result.pop("proposal_sha256") == store.sha(store.encode(result))
    with pytest.raises(ValueError, match="Training flag"):
        r.gate({**raw, "training_approved": True}, [], [])


def test_failed_reader_does_not_need_pixel_data():
    row = dict(
        training_approved=False,
        review_reasons=["reader_failed"],
        reader_errors=["schema"],
        pixel_audit=None,
    )
    assert r.gate(row, ["wired_empty"], [])["stage_status"] == "reader_failed"
    assert row["review_reasons"] == ["reader_failed", "wired_empty"]


def _answer():
    controls = dict.fromkeys(r.reader_schema.PageEvidence.model_fields)
    region = dict(
        id="R01",
        region_kind="ref_box",
        semantic_role="bl_number",
        orientation="horizontal",
        box_1000=[100, 100, 900, 900],
        borders=dict.fromkeys(("left", "right", "top", "bottom"), False),
        static_chrome_kind="none",
        caption_placement="none",
        static_line_ids=[],
        clerk_line_ids=[0],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )
    data = dict(
        **controls,
        evidence=controls,
        regions=[region],
        visual_defects=[],
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
    )
    return dict(
        model=r.reader.MODEL_ID, content=json.dumps(data), finish_reason="stop", reasoning_tokens=5
    )


def _corpus(monkeypatch, *, full=False):
    """Match the pinned release's counts for the prefix replay, without real records."""
    groups, selected, native, docs = {}, {}, {}, []
    # A full test has 2,395 faces, 2,113 riders and 192 legal references.
    size = 2395 if full else 3
    for i in range(size):
        s = f"{i:064x}"
        owner = [s, 4]
        members = []
        roles = ["F"] + (["R"] if full and i < 2113 else [])
        for j, role in enumerate(roles):
            key = s, 4 + j
            common = dict(
                sha256=s,
                page_index=key[1],
                role=role,
                split="train",
                use="bill",
                owner=owner,
                training_approved=False,
            )
            groups[key] = dict(
                **common,
                split_group_id=s,
                isolation_group_id=s,
                family_group_id=None,
                disposition="development",
                development_eligible=True,
            )
            selected[key] = dict(**common, artwork="primary", raster_sha256=s, group_id=None)
            native[key] = dict(
                sha256=s,
                page_index=key[1],
                pdf_id=s + ".4",
                logical_index=j,
                raster_sha256=s,
                record_sha256=s,
            )
            members.append(
                dict(
                    source_sha256=s,
                    source_page_index=key[1],
                    page_index=j,
                    role=role,
                    artwork="primary",
                    raster_sha256=s,
                )
            )
        if full and i < 192:
            members.append(
                dict(
                    source_sha256=s,
                    source_page_index=6,
                    page_index=2,
                    role="L",
                    artwork="reserved" if i < 32 else "repeat",
                )
            )
        docs.append(
            dict(
                pdf_id=s + ".4",
                source_sha256=s,
                owner=owner,
                split="train",
                group_id=None,
                use="bill",
                training_approved=False,
                sequence_observed=True,
                pages=members,
            )
        )
    face, fresh, other = [(f"{i:064x}", 4) for i in range(3)]

    def summary(k):
        return dict(
            sha256=k[0],
            page_index=k[1],
            width_raw=180,
            height_raw=180,
            raster_sha256=k[0],
            page_sha256=k[0],
            clockwise_degrees=0,
            role=groups[k]["role"],
            split="train",
            use="bill",
            raster_only=False,
            training_approved=False,
            primitive_sha256=k[0],
            pdf_rotate_meta=0,
            review_reasons=[],
            limitations=[],
        )

    summaries = {k: summary(k) for k in groups}

    def raw(k):
        line = dict(
            text=HIDDEN,
            native_idx=0,
            detection_index=0,
            polygon_raw=[[40, 50], [145, 50], [145, 67], [40, 67]],
            raw_box_corners_deskewed=[[40, 50], [145, 50], [145, 67], [40, 67]],
            box_raw=[40, 50, 145, 67],
            box_deskewed=[40, 50, 145, 67],
            conf=0.99,
        )
        return dict(
            source_sha256=k[0],
            source_page_index=k[1],
            pdf_id=native[k]["pdf_id"],
            page_index=native[k]["logical_index"],
            n_pages=len(docs[int(k[0], 16)]["pages"]),
            role=groups[k]["role"],
            split="train",
            use="bill",
            raster_only=False,
            width_raw=180,
            height_raw=180,
            raster_sha256=k[0],
            page_sha256=k[0],
            raster_pdf_rotation=0,
            effective_dpi=200,
            ocr_pipeline="test",
            clockwise_degrees=0,
            training_approved=False,
            ocr_lines=[line],
        )

    def page(k):
        return dict(
            raw(k),
            deskew_M_inv=[[1, 0, 0], [0, 1, 0]],
            inverse_error_px=0,
            deskew_wh=[180, 180],
            deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
            review_reasons=[],
        )

    db = SimpleNamespace(pages=native, documents=docs, selected=selected, get=raw)
    corpus = SimpleNamespace(
        db=db,
        page=page,
        image=lambda k: np.full((180, 180, 3), 255, np.uint8),
        groups=groups,
        pilot={face: "known"},
        development={fresh: "fresh"},
        transforms={k: dict(bow_curvature_norm=0, deskew_applied=False) for k in groups},
    )
    vec = SimpleNamespace(pages=summaries, get=lambda k: dict(summaries[k], objects=[], fonts=[]))
    wired = {k: dict(candidates=[]) for k in groups}
    skew = {k: dict(review_reasons=[]) for k in groups}
    controls = SimpleNamespace(spans=lambda k, p: [], issues=lambda k, p, obs: ["independent"])
    monkeypatch.setattr(r.acquire, "Corpus", lambda: corpus)
    monkeypatch.setattr(r.vectors, "VectorIndex", lambda: vec)
    monkeypatch.setattr(r.controls, "Controls", lambda: controls)
    monkeypatch.setattr(r.cells, "records", lambda: wired)
    monkeypatch.setattr(r.skew_audit, "records", lambda: skew)
    pins = []
    monkeypatch.setattr(r.acquire, "pinned", lambda name, pin: pins.append((name, pin)))
    return SimpleNamespace(
        corpus=corpus,
        vec=vec,
        wired=wired,
        skew=skew,
        pins=pins,
        face=face,
        fresh=fresh,
        other=other,
    )


def _entry(fixture, k, serial, *, probe=False, attempt=1, outcome="answered"):
    body = r.acquire.payload(fixture.corpus.page(k), fixture.corpus.image(k))
    raw = (
        store.encode(dict(body, provider=r.transport.ROUTE))
        if probe
        else r.transport.prepare(body, by_price=True)
    )
    binding = dict(
        sha256=k[0],
        page_index=k[1],
        selection=store.PARENT,
        attempt=attempt,
        raster=k[0],
        request_sha256=store.sha(raw),
    )
    data = _answer() if outcome == "answered" else dict(error_type="Timeout")
    return serial, binding, outcome, serial, data


def test_inventory_accounts_for_every_page_and_baseline_signal(monkeypatch):
    x = _corpus(monkeypatch)
    x.corpus.transforms[x.other]["bow_curvature_norm"] = None
    x.vec.pages[x.other]["review_reasons"] = ["vector", "common"]
    x.skew[x.other]["review_reasons"] = ["common", "skew"]
    x.wired[x.fresh]["candidates"] = [{}] * 300
    ev = r.Evidence()
    assert dict(x.pins) == r.PARENTS
    assert ev.baseline(x.fresh) == ["wired_at_capacity"]
    x.wired[x.fresh]["candidates"].pop()
    assert ev.baseline(x.fresh) == []
    rows = list(ev.inventory({}))
    assert len(rows) == 3 and [v["stratum"] for v in rows] == ["exposed", "fresh", None]
    assert all(v["stage_status"] == "unrequested" and v["proposal_sha256"] is None for v in rows)
    assert rows[-1]["review_reasons"] == [
        "common",
        "curvature_unmeasured",
        "skew",
        "vector",
        "wired_empty",
    ]
    assert rows[-1]["review_reasons"] == rows[-1]["baseline_issues"]
    assert rows[0]["native_ref"] == x.corpus.db.pages[x.face]
    del x.skew[x.other]
    with pytest.raises(ValueError, match="Incomplete evidence"):
        r.Evidence()


def test_off_panel_wrong_raster_and_changed_request_are_not_processed(monkeypatch):
    x = _corpus(monkeypatch)
    ev = r.Evidence()
    with pytest.raises(ValueError, match="Off-panel"):
        ev.evaluate((x.other, [_entry(x, x.other, 1)]))
    for k in ("raster", "request_sha256", "page_index"):
        entry = _entry(x, x.face, 1)
        entry[1][k] = 0 if k == "page_index" else "changed"
        with pytest.raises(ValueError):
            ev.evaluate((x.face, [entry]))


def test_attempts_latest_failure_is_retained_and_content_is_withheld(monkeypatch):
    x = _corpus(monkeypatch)
    first = _entry(x, x.face, 1, probe=True)
    second = _entry(x, x.face, 2, attempt=2, outcome="unconfirmed")
    key, result = r.Evidence().evaluate((x.face, [first, second]))
    assert key == x.face and result["stage_status"] == "reader_failed"
    assert result["reader_errors"] == ["api:unconfirmed"] and result["pixel_audit"] is None
    a, b = result["attempts"]
    assert not a["errors"] and b["errors"] == result["reader_errors"]
    assert a["response_sha256"] == store.sha(store.encode(first[-1]))
    assert "content" not in a["metadata"] and a["metadata"]["reasoning_tokens"] == 5
    with pytest.raises(ValueError, match="Pending"):
        r.attempts(x.corpus.page(key), [(3, {}, "pending", 1, None)], [])


def test_counts_keep_failures_retries_post_snap_and_controls_distinct():
    records = [
        (1, {}, "incomplete", 1, {}),
        (2, {}, "answered", 8, {}),
        (3, {}, "unconfirmed", 12, {}),
    ]
    valid = dict(
        reader_errors=[],
        pixel_audit=audit(strict_spills=[1, 4], post_snap_spills=[1]),
        regions=[{}, {}],
        control_line_ids=[3, 4],
        control_issues=["a", "b"],
    )
    pages = [
        dict(stratum="a", stage_status="needs_review"),
        dict(stratum="a", stage_status="reader_failed"),
        dict(stratum="b", stage_status="unrequested"),
        dict(stratum=None, stage_status="unrequested"),
    ]
    docs = [dict(n_occurrences=5, stage_status="incomplete")]
    stats = r.counts(pages, docs, records, {1: valid, 2: dict(reader_errors=["timeout"])})
    assert stats["attempted"] == 2 and stats["parsed"] == 1 and stats["calls"] == 3
    assert stats["measured_lines"] == 10 and stats["measured_regions"] == 2
    assert stats["strict_spills"] == 2 and stats["tolerance_spills"] == 1
    assert stats["control_lines_checked"] == 2 and stats["control_issues"] == 1
    assert stats["panel_status"] == {
        "a": {"needs_review": 1, "reader_failed": 1},
        "b": {"unrequested": 1},
    }
    assert stats["page_status"]["unrequested"] == 2 and stats["document_status"] == {
        "incomplete": 1
    }
    assert stats["occurrences"] == 5 and stats["cost_or_reservation_nano"] == 21
    assert stats["training_approved"] == 0


@pytest.mark.parametrize(
    "case", ["pending", "budget", "gap", "duplicate", "missing", "reversed", "through", "workers"]
)
def test_invalid_prefix_fails_before_evidence(case, offline, tmp_path):
    status = "pending" if case == "pending" else "answered"
    cost = r.transport.LIMIT if case == "budget" else 1
    offline.extend([(1, {}, "answered", 1, {}), (2, {}, status, cost, {})])
    if case == "gap":
        offline.pop(0)
    if case == "duplicate":
        offline[1] = offline[0]
    if case == "missing":
        offline.pop()
    if case == "reversed":
        offline.reverse()
    with pytest.raises(ValueError, match=r"prefix|boundary"):
        r.run("build", 0 if case == "through" else 2, 0 if case == "workers" else 1)
    assert not list(tmp_path.iterdir())


def test_offline_publication_frozen_prefix_and_receipts(offline, monkeypatch, tmp_path, capsys):
    x = _corpus(monkeypatch, full=True)
    offline.extend(
        [
            _entry(x, x.fresh, 1, outcome="unconfirmed"),
            _entry(x, x.face, 2),
            (3, {}, "pending", r.transport.RESERVE, None),
        ]
    )
    r.run("build", 2, 2)
    root = tmp_path / "review-00002"
    release = (root / "summary.json").read_bytes()
    receipt = json.loads(release)
    out = capsys.readouterr().out
    assert HIDDEN not in out
    assert json.loads(out)["receipt"] == store.sha(release)
    assert receipt["ledger_sha256"] == store.sha(store.encode(offline[:2]))
    assert receipt["parents"] == r.PARENTS and receipt["use"] == "private_review_only"
    assert receipt["training_approved"] is False and receipt["code"] == store.code(*r.modules())
    stats = receipt["counts"]
    assert (stats["pages"], stats["documents"], stats["occurrences"]) == (4508, 2395, 4700)
    assert stats["page_status"] == {"unrequested": 4506, "needs_review": 1, "reader_failed": 1}
    assert stats["measured_lines"] == stats["parsed"] == stats["control_issues"] == 1
    assert stats["cost_or_reservation_nano"] == 3
    for name, digest in receipt["files"].items():
        raw = store.read_checked(root / name, digest)
        assert HIDDEN.encode() not in raw
    props = store.table(root, "proposals.jsonl", receipt["files"])
    assert [p["source_sha256"] for p in props] == [x.face[0], x.fresh[0]]
    assert "independent" in props[0]["review_reasons"]
    r.run("verify", 2, 1)
    assert json.loads(capsys.readouterr().out)["receipt"] == store.sha(release)
    with pytest.raises(ValueError, match="unsettled"):
        r.run("build", 3, 1)
    assert not (tmp_path / "review-00003").exists()
    (root / "proposals.jsonl").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Changed release file"):
        r.run("verify", 2, 1)


@pytest.mark.parametrize(
    "panel,field,value",
    [
        ("face", "role", "R"),
        ("face", "split", "expansion"),
        ("face", "development_eligible", False),
        ("face", "use", "local"),
        ("fresh", "split", "val"),
        ("fresh", "use", "fixed"),
        ("fresh", "development_eligible", False),
        ("fresh", "training_approved", True),
    ],
)
def test_scope_preflight_precedes_read(monkeypatch, panel, field, value):
    x = _corpus(monkeypatch)
    ev = r.Evidence()
    key = getattr(x, panel)
    record = _entry(x, key, 1)
    x.corpus.groups[key][field] = value
    x.corpus.page = lambda _: pytest.fail("Attempted to access a restricted sample")
    with pytest.raises(ValueError, match="Out-of-scope proposal"):
        ev.evaluate((key, [record]))


def test_partial_population_does_not_publish(offline, monkeypatch, tmp_path):
    x = _corpus(monkeypatch)
    offline.append(_entry(x, x.face, 1))
    with pytest.raises(ValueError, match="Coverage"):
        r.run("build", 1, 1)
    assert not list(tmp_path.iterdir())


def test_measure_checked_proposals(offline, monkeypatch, tmp_path):
    from scripts.r38_supervision import measure

    monkeypatch.setattr(measure, "ROOT", tmp_path)
    x = _corpus(monkeypatch, full=True)
    offline.extend(
        [
            _entry(x, x.face, 1, probe=True, outcome="incomplete"),
            _entry(x, x.face, 2, attempt=2),
            _entry(x, x.fresh, 3, outcome="incomplete"),
        ]
    )
    r.run("build", 3, 1)
    summary = measure.read(3)
    assert summary["all"]["observed"]["pages"] == 2
    assert summary["all"]["observed"]["parsed"] == 1
    assert summary["development"]["observed"]["pages"] == 1
    assert summary["all"]["rechecks"]["probe_failures"] == 1
    assert HIDDEN not in json.dumps(summary)
    entries = store.table(
        tmp_path / "review-00003",
        "proposals.jsonl",
        json.loads((tmp_path / "review-00003/summary.json").read_bytes())["files"],
    )
    entries[0]["diagnostics"]["nonblank_count"] += 1
    with pytest.raises(ValueError):
        measure.population(entries)
