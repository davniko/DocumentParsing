"""Probe capture identity, OCR reorderings and fail-closed lineage publication."""

from __future__ import annotations

import json
import queue
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from document_ocr.hashing import canonical_json_sha256 as digest
from document_ocr.hashing import sha256_file
from document_ocr.paddle_ocr import backend
from document_ocr.synthesis.evidence import lineage
from scripts import run_pillar1_validation_batch as runner


def _native() -> dict[str, Any]:
    # Two indistinguishable recognition strings at the same location with
    # different confidences, a near-row permutation and one unmatched detection.
    boxes = [[50, 5, 65, 20], [10, 7, 45, 25], [10, 7, 45, 25]]
    polys = [[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in boxes]
    return {
        "dt_polys": [*polys, [[0, 0], [1, 0], [0, 1]]],
        "rec_polys": polys,
        "rec_texts": ["RIGHT", "LEFT", "LEFT"],
        "rec_scores": [0.20001, 0.91426, 0.83214],
        "rec_boxes": boxes,
    }


def test_worker_preserves_native_rows_and_assigns_scores_to_their_owners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Result(dict[str, Any]):
        @property
        def json(self) -> dict[str, Any]:
            return {"res": _native()}

    result = Result(doc_preprocessor_res={"output_img": np.zeros((70, 100, 3))})
    engine = SimpleNamespace(predict_iter=lambda _: iter([result]))
    fake = SimpleNamespace(engine=engine, close=Mock())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    monkeypatch.setattr(backend, "PaddleBackend", lambda _: fake)
    tasks: queue.SimpleQueue[Any] = queue.SimpleQueue()
    outputs: queue.SimpleQueue[Any] = queue.SimpleQueue()
    raster = tmp_path / "page.png"
    Image.new("RGB", (100, 70)).save(raster)
    expected_hash = sha256_file(raster)
    tasks.put(("doc", 0, str(raster), 100, 70, False))
    tasks.put(None)
    runner._ocr_queue_worker(0, 1, tasks, outputs, "cpu", 2, str(tmp_path), True)
    status, payload = outputs.get_nowait()
    assert status == "ok" and outputs.get_nowait() == ("done", 0)
    assert not raster.exists()
    obs = payload["observation"]
    assert obs["ordered_to_native"] == [1, 2, 0]
    assert obs["native"] == backend.normalize_result(_native(), 100, 70)
    assert obs["native"]["unrecognized_detection_indices"] == [3]
    assert obs["raster_sha256"] == expected_hash
    assert obs["native_sha256"] == digest(obs["native"])
    assert obs["page_sha256"] == digest(payload["page"])
    assert [(r["text"], r["score"]) for r in payload["page"]["regions"]] == [
        ("LEFT", 0.9143),
        ("LEFT", 0.8321),
        ("RIGHT", 0.2),
    ]


def _draw() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "shipment_id": lineage.shipment_id(7),
        "batch": {"base_seed": 7, "index": 0, "count": 1},
        "sampled_target": {"negotiability": None},
        "sampled_target_sha256": digest({"negotiability": None}),
        "target_sha256": digest({"negotiability": None}),
        "changes": [],
        "plan": {
            "scenario_seed": 7,
            "renderer_seed": 2007,
            "condition": {"corridor": "other"},
            "page0": {"condition": {"corridor": "other"}},
        },
        "scan": {"dpi": 200, "profile": "digital", "page_seeds": [7]},
    }


def test_stable_draws_preserve_the_logical_shipment_across_variants() -> None:
    draw = _draw()
    ids = lineage.draw_ids(draw)
    assert lineage.draw_ids(json.loads(json.dumps(draw))) == ids
    draw["scan"]["dpi"] = 180
    changed = lineage.draw_ids(draw)
    assert {k for k in ids if changed[k] != ids[k]} == {"capture_id", "attempt_id"}
    draw["plan"]["renderer_seed"] += 1
    assert lineage.draw_ids(draw)["layout_id"] != ids["layout_id"]
    draw["target_sha256"] = digest({"negotiability": "negotiable"})
    assert lineage.draw_ids(draw)["variant_id"] != ids["variant_id"]
    assert lineage.draw_ids(draw)["shipment_id"] == ids["shipment_id"]


def test_changes_distinguish_absence_null_and_nested_owners() -> None:
    before = {"a": [{"b": 3}, {"b": 5}], "c": None}
    after = {"a": [{"b": 5}, {"b": 3}], "d": None}
    assert lineage.changes(before, after) == [
        {"path": "a[0].b", "before": 3, "after": 5},
        {"path": "a[1].b", "before": 5, "after": 3},
        {"path": "c", "before": None},
        {"path": "d", "after": None},
    ]


def test_verification_rejects_reassigned_scores_incorrect_mapping_and_stale_plan() -> None:
    gen = _draw()
    gen.update(lineage.draw_ids(gen))
    doc = {
        "documentId": "doc",
        "seed": 7,
        "target": gen["sampled_target"],
        "render_meta": {"scan_profile": "digital", "dpi": 200},
        "html_meta": {"total_pages": 1},
    }
    gen.update(documentId="doc", manifest_row_sha256=digest(doc))
    native = backend.normalize_result(_native(), 100, 70)
    page, observed = lineage.observe_page(native, 0, "f" * 64)
    observed["transform"] = {"source": "reused_png", "raster_size": [100, 70]}
    record = {"documentId": "doc", "pages": [page], "target": doc["target"]}
    cap = {
        "schema_version": 1,
        "documentId": "doc",
        **lineage.draw_ids(gen),
        "generation_sha256": digest(gen),
        "target_sha256": digest(record["target"]),
        "record_sha256": digest(record),
        "changes": [],
        "pages": [observed],
    }
    lineage.verify_document(doc, record, gen, cap)
    observed["transform"]["boxed_fit"] = {}
    with pytest.raises(ValueError, match="Undeclared physical fit summary"):
        lineage.verify_document(doc, record, gen, cap)
    del observed["transform"]["boxed_fit"]
    forged = dict(record, html_meta={"authored_conflicts": []})
    with pytest.raises(ValueError, match="Authored constraints changed"):
        lineage.verify_document(doc, forged, gen, dict(cap, record_sha256=digest(forged)))
    forged = dict(record, html_meta={"scenario_conflicts": ["invented"]})
    with pytest.raises(ValueError, match="Scenario conflict"):
        lineage.verify_document(doc, forged, gen, dict(cap, record_sha256=digest(forged)))
    stale = dict(gen, scan=dict(gen["scan"], page_seeds=[7, 38]))
    stale.update(lineage.draw_ids(stale))
    with pytest.raises(ValueError, match="Generation"):
        lineage.verify_generation(doc, stale)
    observed["ordered_to_native"].reverse()
    with pytest.raises(ValueError, match="Observation"):
        lineage.verify_document(doc, record, gen, cap)
    observed["ordered_to_native"].reverse()
    page["regions"][0]["score"] = 0.2
    cap["record_sha256"] = digest(record)
    observed["page_sha256"] = digest(page)
    with pytest.raises(ValueError, match="Observation"):
        lineage.verify_document(doc, record, gen, cap)
    gen["plan"]["page0"]["condition"]["corridor"] = "uae"
    with pytest.raises(ValueError, match="Generation"):
        lineage.verify_generation(doc, gen)


def test_authored_conflicts_recomputed_even_with_fresh_hashes() -> None:
    draw = _draw()
    draw["plan"]["render_options"] = {}
    draw.update(lineage.draw_ids(draw))
    doc = {
        "documentId": "doc",
        "seed": 7,
        "target": draw["sampled_target"],
        "render_meta": {"scan_profile": "digital", "dpi": 200},
        "html_meta": {"total_pages": 1, "authored_conflicts": []},
    }
    draw.update(documentId="doc", manifest_row_sha256=digest(doc))
    with pytest.raises(ValueError, match="Authored constraints disagree"):
        lineage.verify_generation(doc, draw)
    doc["html_meta"]["authored_conflicts"] = ["expected_single_goods_item"]
    draw.update(manifest_row_sha256=digest(doc))
    lineage.verify_generation(doc, draw)


@pytest.mark.parametrize("profile", ["digital", "scan", "photocopy", "noisy_scan_fax"])
def test_scan_receipt_does_not_change_raster(profile: str) -> None:
    img = Image.new("RGB", (37, 61), "white")
    receipt: dict[str, Any] = {}
    first = runner._apply_scan_profile(img, profile=profile, seed=12)
    second = runner._apply_scan_profile(img, profile=profile, seed=12, receipt=receipt)
    assert first.tobytes() == second.tobytes()
    assert receipt["profile"] == profile and receipt["seed"] == 12
    assert (receipt["rotation_ccw_degrees"] == 0) == (profile == "digital")


@pytest.mark.parametrize("boxed", [False, True])
def test_forged_fit_cannot_clear_a_missing_measurement_even_with_updated_record_digest(
    boxed: bool,
) -> None:
    from document_ocr.synthesis.evidence.fit import fit_summary

    gen = _draw()
    gen.update(lineage.draw_ids(gen))
    meta = {
        "total_pages": 1,
        "fit_protocol": 1,
        "structural_engine": "flow_boxed_liner" if boxed else "jinja_pool",
        **({"boxed_fit_protocol": 1} if boxed else {}),
        "page_w_mm": 210,
        "page_h_mm": 297,
    }
    doc = {
        "documentId": "doc",
        "seed": 7,
        "target": gen["sampled_target"],
        "render_meta": {"scan_profile": "digital", "dpi": 200},
        "html_meta": meta,
    }
    gen.update(documentId="doc", manifest_row_sha256=digest(doc))
    page, observed = lineage.observe_page(backend.normalize_result(_native(), 100, 70), 0, "f" * 64)
    observed["transform"] = {"source": "reused_png", "raster_size": [100, 70]}
    results = fit_summary(meta, [observed["transform"]])
    recorded_meta = dict(meta, layout_fit=results)
    record = {
        "documentId": "doc",
        "pages": [page],
        "target": doc["target"],
        "html_meta": recorded_meta,
    }
    cap = {
        "schema_version": 1,
        "documentId": "doc",
        **lineage.draw_ids(gen),
        "generation_sha256": digest(gen),
        "target_sha256": digest(record["target"]),
        "record_sha256": digest(record),
        "changes": [],
        "pages": [observed],
    }
    lineage.verify_document(doc, record, gen, cap)
    if boxed:
        del recorded_meta["boxed_fit_protocol"]
        cap["record_sha256"] = digest(record)
        with pytest.raises(ValueError, match="Physical fit lineage mismatch"):
            lineage.verify_document(doc, record, gen, cap)
        recorded_meta["boxed_fit_protocol"] = True
        cap["record_sha256"] = digest(record)
        with pytest.raises(ValueError, match="Invalid physical fit requirements"):
            lineage.verify_document(doc, record, gen, cap)
        recorded_meta["boxed_fit_protocol"] = 1
    for key in ("page_w_mm", "page_h_mm"):
        recorded_meta[key] = 999
        cap["record_sha256"] = digest(record)
        with pytest.raises(ValueError, match="Physical fit lineage mismatch"):
            lineage.verify_document(doc, record, gen, cap)
        recorded_meta[key] = meta[key]
    assert results[0]["violations"]
    results[0]["violations"].clear()
    cap["record_sha256"] = digest(record)
    with pytest.raises(ValueError, match="Physical fit lineage mismatch"):
        lineage.verify_document(doc, record, gen, cap)


def test_no_partial_sidecar_on_interruption(tmp_path: Path) -> None:
    path = tmp_path / lineage.GENERATION_FILE
    with pytest.raises(OSError, match="interrupted"), lineage.write_rows(path) as emit:
        emit(_draw())
        raise OSError("interrupted")
    assert not list(tmp_path.iterdir())
    with lineage.write_rows(path) as emit:
        emit(_draw())
    assert list(lineage.read_lineage(tmp_path, path.name)) == [_draw()]


@pytest.mark.parametrize("item", [("page",), None])
def test_full_queue_retries_pages_and_shutdown_signals(item: Any) -> None:
    tasks = Mock()
    tasks.put.side_effect = [queue.Full, queue.Full, None]
    live = SimpleNamespace(exitcode=None)
    runner._enqueue_ocr(tasks, item, [live], [])
    assert [call.args for call in tasks.put.call_args_list] == [(item,)] * 3
    assert all(call.kwargs["timeout"] > 0 for call in tasks.put.call_args_list)


@pytest.mark.parametrize("codes", [[0], [-9], [-9, None]])
def test_full_queue_detects_worker_exit(codes: list[int | None]) -> None:
    tasks = Mock()
    tasks.put.side_effect = queue.Full
    workers = [SimpleNamespace(exitcode=code) for code in codes]
    with pytest.raises(RuntimeError, match="workers exited"):
        runner._enqueue_ocr(tasks, ("page",), workers, [])
    assert tasks.put.call_count == 1


def test_full_queue_detects_hung_worker_and_surfaces_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = Mock()
    tasks.put.side_effect = queue.Full
    live = SimpleNamespace(exitcode=None)
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 91])))
    with pytest.raises(TimeoutError, match="queue stopped"):
        runner._enqueue_ocr(tasks, None, [live], [])
    with pytest.raises(RuntimeError, match="detection failed"):
        runner._enqueue_ocr(tasks, None, [live], ["detection failed"])
    assert tasks.put.call_count == 1


def test_drain_renews_allowance_only_on_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    results: list[Any] = []
    collector = Mock()
    worker = Mock()
    worker.exitcode = 0
    collector.is_alive.side_effect = [True, True, False]
    collector.join.side_effect = lambda **_: results.append({})
    monkeypatch.setattr(
        runner, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 80, 160, 0, 91]))
    )
    runner._drain_workers(collector, [worker], results, [])
    assert len(results) == 2
    stalled = Mock()
    stalled.is_alive.return_value = True
    worker.exitcode = None
    with pytest.raises(TimeoutError, match="collection stopped"):
        runner._drain_workers(stalled, [worker], results, [])
    stalled.join.assert_called_once_with(timeout=runner._OCR_POLL_SECONDS)


@pytest.mark.parametrize("worker_exit", [-9, None])
def test_ocr_aborts_without_leaving_feeder_or_publishing_on_worker_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_exit: int | None
) -> None:
    gen = _draw()
    doc = {
        "documentId": "doc",
        "seed": 7,
        "target": gen["sampled_target"],
        "render_meta": {"scan_profile": "digital", "dpi": 200},
        "html_meta": {"total_pages": 1},
    }
    gen.update(lineage.draw_ids(gen), documentId="doc", manifest_row_sha256=digest(doc))
    with lineage.write_rows(tmp_path / lineage.GENERATION_FILE) as emit:
        emit(gen)
    (tmp_path / "batch_manifest.json").write_text(
        json.dumps({"documents": [doc], "n_docs": 1, "base_seed": 7})
    )
    (tmp_path / "png").mkdir()
    Image.new("RGB", (100, 70)).save(tmp_path / "png/doc_p0.png")
    tasks, results = Mock(), Mock()
    tasks.put.side_effect = [None, queue.Full]
    incoming: queue.Queue[Any] = queue.Queue()
    results.get.side_effect = incoming.get
    worker = Mock(pid=999, exitcode=worker_exit)
    worker.is_alive.return_value = worker_exit is None
    ctx = Mock()
    ctx.Queue.side_effect = [tasks, results]
    ctx.Process.return_value = worker
    monkeypatch.setattr(runner.multiprocessing, "get_context", lambda _: ctx)
    monkeypatch.setattr(runner, "_OCR_STALL_SECONDS", 0.0)
    monkeypatch.setattr(runner, "_OCR_POLL_SECONDS", 0.01)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises((TimeoutError, RuntimeError), match=r"queue stopped|workers exited"):
        runner.run_phase_ocr(
            tmp_path,
            tmp_path / "previews",
            device="cpu",
            n_workers=1,
            cpu_threads=1,
            preview_limit=0,
            reuse_pngs=True,
        )
    assert tasks.put.call_args_list[-1].args == (None,)
    assert worker.kill.called == (worker_exit is None)
    worker.join.assert_called_once()
    tasks.cancel_join_thread.assert_called_once()
    tasks.close.assert_called_once()
    results.close.assert_called_once()
    assert not (tmp_path / lineage.CAPTURE_FILE).exists()
    assert not (tmp_path / "batch_records.jsonl").exists()
