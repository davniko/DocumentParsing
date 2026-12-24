"""Exercise the production CLI, receipts and selection without a model service."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_r35_donor_free_dataset as builder
import r37_shard_recipe as recipe

from document_ocr.hashing import canonical_json_sha256 as digest
from document_ocr.synthesis.evidence import lineage


class FakeBatch:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.failure = ""

    def __call__(self, cmd: list[str], *, check: bool) -> None:
        assert check
        self.commands.append(cmd)

        def value(name: str) -> str:
            return cmd[cmd.index("--" + name) + 1]

        root = Path(value("out-dir"))
        manifest = root / "batch_manifest.json"
        if value("phase") == "generate":
            count = int(value("n-docs"))
            base = int(value("base-seed"))
            ratio = float(value("large-carrier-ratio"))
            docs = []
            (root / "html").mkdir()
            for i in range(count):
                seed = base + 17 * i
                cohort = "large_carrier" if int((i + 1) * ratio) > int(i * ratio) else "boutique"
                html = f"html/{seed}.html"
                (root / html).write_text(str(seed))
                docs.append(
                    dict(
                        seed=seed,
                        documentId=str(seed),
                        html_rel=html,
                        html_meta={
                            # The stub's empty target is not a single-item bill.
                            "authored_conflicts": ["expected_single_goods_item"],
                            "total_pages": 1,
                            "structural_engine": "flow_boxed_liner",
                            "fit_protocol": 1,
                            "page_w_mm": 210.0,
                            "page_h_mm": 297.0,
                        },
                        render_meta={"pool_kind": cohort, "scan_profile": "digital", "dpi": 200},
                        target={},
                    )
                )
            if self.failure == "missing_fit_protocol":
                del docs[0]["html_meta"]["fit_protocol"]
            if self.failure == "missing_load_check":
                del docs[0]["html_meta"]["authored_conflicts"]
            if self.failure == "invalid_engine":
                docs[0]["html_meta"]["structural_engine"] = "jinja_pol"
            llm = None
            if "--llm-linguistics" in cmd:
                llm = dict(
                    model=value("llm-model"),
                    reasoning_effort=value("llm-reasoning"),
                    n_docs=count,
                    prompt_version=recipe.PROMPT_VERSION,
                )
                (root / "llm_linguistics_cache.jsonl").write_text("{}\n" * count)
                (root / "llm_linguistics_summary.json").write_text(json.dumps(llm))
            with lineage.write_rows(root / lineage.GENERATION_FILE) as emit:
                for i, doc in enumerate(docs):
                    seed = doc["seed"]
                    gen = {
                        "schema_version": 1,
                        "documentId": doc["documentId"],
                        "shipment_id": lineage.shipment_id(seed),
                        "sampled_target": {},
                        "changes": [],
                        "sampled_target_sha256": digest({}),
                        "target_sha256": digest({}),
                        "manifest_row_sha256": digest(doc),
                        "html_sha256": builder._sha256_file(root / doc["html_rel"]),
                        "batch": {"base_seed": base, "index": i},
                        "plan": {
                            "render_options": {},
                            "condition": {},
                            "page0": {"condition": {}},
                            "scenario_seed": seed,
                            "renderer_seed": seed + 2000,
                        },
                        "scan": {"profile": "digital", "dpi": 200, "page_seeds": [seed]},
                    }
                    emit({**gen, **lineage.draw_ids(gen)})
            if self.failure == "seed":
                docs[0]["seed"] += 1
            if self.failure == "pool":
                docs[0]["render_meta"]["pool_kind"] = "wrong"
            manifest.write_text(
                json.dumps(
                    dict(
                        base_seed=base,
                        n_docs=count,
                        total_pages=count,
                        documents=docs,
                        large_carrier_ratio=ratio,
                        llm_linguistics=llm,
                        large_carrier_brand_swap_prob=float(value("large-carrier-brand-swap-prob")),
                    )
                )
            )
            return
        assert value("phase") == "ocr"
        rows = json.loads(manifest.read_text())["documents"]
        with lineage.write_rows(root / lineage.CAPTURE_FILE) as emit:
            for row, gen in zip(
                rows, lineage.read_lineage(root, lineage.GENERATION_FILE), strict=True
            ):
                native = {"lines": [], "width": 200, "height": 200}
                page, receipt = lineage.observe_page(native, 0, "0" * 64)
                row["pages"] = [page]
                if self.failure != "missing_fit_summary":
                    row["html_meta"]["layout_fit"] = []
                emit(
                    {
                        "schema_version": 1,
                        "documentId": row["documentId"],
                        **lineage.draw_ids(gen),
                        "generation_sha256": digest(gen),
                        "record_sha256": digest(row),
                        "ocr_settings_sha256": digest({}),
                        "alignment": {
                            "events": [],
                            "unaligned_paths": [],
                            "exact_count": 0,
                            "aligned_count": 0,
                        },
                        "target_sha256": digest({}),
                        "changes": [],
                        "pages": [
                            {
                                **receipt,
                                "transform": {
                                    "source": "chromium_pdf",
                                    "pdf_sha256": "a" * 64,
                                    "raster_size": [200, 200],
                                    "seed": row["seed"],
                                    "profile": "digital",
                                    "dpi": 200,
                                },
                            }
                        ],
                    }
                )
        previews = root / "previews"
        previews.mkdir(exist_ok=True)
        for doc in rows[: int(value("preview-limit"))]:
            (previews / f"{doc['documentId']}_p0_ocr.png").write_bytes(b"preview")
        if self.failure == "page":
            rows[0]["pages"] = []
        if self.failure == "order":
            rows.reverse()
        if self.failure == "short":
            rows.pop()
        (root / "batch_records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        if self.failure == "interrupt":
            raise RuntimeError("interrupted OCR")


def _normalize(raw, *, split, shard_name, **kwargs):
    key = raw["documentId"]
    return dict(
        raw,
        documentId=f"{shard_name}__{key}",
        split=split,
        joinedRawTextSha256=key,
        target={"billOfLadingNumber": key},
    ), None


@pytest.fixture
def batch(tmp_path, monkeypatch):
    for name in ("boutique", "large"):
        pool = tmp_path / name
        pool.mkdir()
        (pool / "doc.html.j2").write_text("ABC")
        (pool / "doc.meta.json").write_text('{"validated":true}')
    runner = FakeBatch()
    monkeypatch.setattr(builder.subprocess, "run", runner)
    monkeypatch.setattr(recipe, "_dependencies", lambda args: {"sha": "original", "paddle": {}})
    monkeypatch.setattr(builder, "_normalize_clean_r35_record", _normalize)
    val = tmp_path / "validation.jsonl"
    val.write_text("test")
    monkeypatch.setattr(builder, "DEFAULT_VAL_PATH", val)
    monkeypatch.setattr(
        builder, "_load_and_verify_validation", lambda p, t: ([], builder._sha256_file(p), set())
    )
    return runner


def _cli(root: Path, *args: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sys,
            "argv",
            [
                "build",
                "--out-dir",
                str(root / "build"),
                "--shard-size",
                "2",
                "--sft-clean-target",
                "1",
                "--rl-clean-target",
                "1",
                "--large-carrier-ratio",
                "0.5",
                "--large-carrier-brand-swap-prob",
                "0.22",
                "--preview-limit",
                "8",
                "--jinja-pool-dir",
                str(root / "boutique"),
                "--large-carrier-pool-dir",
                str(root / "large"),
                "--extra-validation-paths",
                "--device",
                "gpu",
                *args,
            ],
        )
        builder.main()


_SINGLE = ("--only-shard-index", "0")
_SHARD = "build/_shards/sft_train_shard_00"


def test_single_full_and_rl_share_commands_and_verify_every_row(tmp_path, batch):
    _cli(tmp_path, *_SINGLE, "--llm-linguistics")
    _cli(tmp_path, "--llm-linguistics", "--force-refresh-shard")
    assert len(batch.commands) == 6
    assert batch.commands[:2] == batch.commands[2:4]
    assert len(list((tmp_path / "build/_shards").glob("sft_train_shard_00.superseded-*"))) == 1
    for generate, ocr in zip(batch.commands[::2], batch.commands[1::2], strict=True):
        assert generate[generate.index("--large-carrier-pool-dir") + 1] == str(tmp_path / "large")
        assert generate[generate.index("--large-carrier-ratio") + 1] == "0.5"
        assert generate[generate.index("--large-carrier-brand-swap-prob") + 1] == "0.22"
        assert "--llm-linguistics" in generate
        assert ocr[ocr.index("--device") + 1] == "gpu:0"
        assert ocr[ocr.index("--preview-limit") + 1] == "8"
    out = tmp_path / "build"
    manifest = out / "dataset-manifest.json"
    frozen = manifest.read_bytes()
    assert json.loads(frozen)["evidence_verification"] == "pending"
    meta = json.loads(frozen)
    for split, seed in (("sft_train", 1_000_000), ("rl_train", 10_000_000)):
        stats = meta["collection_stats"][split]
        assert stats["raw_generated"] == 2
        assert stats["by_pool"] == {
            "boutique": {"generated": 1, "selected": 1},
            "large_carrier": {"generated": 1, "unvisited_after_quota": 1},
        }
        assert stats["accepted"] == stats["visited"] == stats["unvisited_after_quota"] == 1
        events = builder._load_jsonl(Path(stats["receipts"][0]["decisions"]))
        assert [e["decision"] for e in events] == ["selected", "unvisited_after_quota"]
        assert [e["seed"] for e in events] == [seed, seed + 17]
        assert [e["pool"] for e in events] == ["boutique", "large_carrier"]
    files = [p for p in out.rglob("*") if p.is_file()]
    modified = [p.stat().st_mtime_ns for p in files]
    _cli(tmp_path, "--llm-linguistics")
    assert [p.stat().st_mtime_ns for p in files] == modified
    assert manifest.read_bytes() == frozen and len(batch.commands) == 6
    with pytest.raises(ValueError, match="different dataset"):
        _cli(tmp_path, "--llm-linguistics", "--sft-clean-target", "2")
    with pytest.raises(ValueError, match="published receipts"):
        _cli(tmp_path, "--llm-linguistics", "--force-refresh-shard")
    (out / "sft-donor-free-train.jsonl").write_text("bad")
    with pytest.raises(ValueError, match="Published file digest"):
        _cli(tmp_path, "--llm-linguistics")


@pytest.mark.parametrize(
    "filename",
    [
        "large/doc.html.j2",
        "large/doc.meta.json",
        "boutique/doc.html.j2",
        "boutique/doc.meta.json",
    ],
)
def test_same_size_content_replacement_invalidates_shard(tmp_path, batch, filename):
    _cli(tmp_path, *_SINGLE)
    path = tmp_path / filename
    path.write_text(path.read_text().replace("ABC", "XYZ").replace("true", "null"))
    with pytest.raises(ValueError, match="Stale shard"):
        _cli(tmp_path, *_SINGLE)
    assert len(batch.commands) == 2


@pytest.mark.parametrize(
    "option",
    [
        ("--shard-size", "1"),
        ("--sft-base-seed", "2"),
        ("--large-carrier-brand-swap-prob", "0.4"),
        ("--llm-linguistics",),
        ("--preview-limit", "1"),
        ("--pipeline-version", "other"),
        ("--device", "cpu"),
        ("--large-carrier-ratio", "0"),
    ],
)
def test_changed_recipe_never_resumes_stale_manifest(tmp_path, batch, option):
    _cli(tmp_path, *_SINGLE)
    with pytest.raises(ValueError, match="Stale shard"):
        _cli(tmp_path, *_SINGLE, *option)
    assert len(batch.commands) == 2


@pytest.mark.parametrize(
    "file",
    [
        "batch_records.jsonl",
        "batch_manifest.json",
        lineage.GENERATION_FILE,
        lineage.CAPTURE_FILE,
        "llm_linguistics_cache.jsonl",
        "llm_linguistics_summary.json",
        "html/1000000.html",
        "previews/1000000_p0_ocr.png",
    ],
)
def test_output_integrity(tmp_path, batch, file):
    args = (*_SINGLE, "--keep-shard-binaries", "--llm-linguistics")
    _cli(tmp_path, *args)
    (tmp_path / _SHARD / file).write_text("bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        _cli(tmp_path, *args)
    assert len(batch.commands) == 2


def test_recover_after_ocr_without_new_linguistic_request(tmp_path, batch):
    batch.failure = "interrupt"
    with pytest.raises(RuntimeError, match="interrupted"):
        _cli(tmp_path, *_SINGLE, "--llm-linguistics")
    assert not (tmp_path / _SHARD / "shard_done.json").exists()
    batch.failure = ""
    _cli(tmp_path, *_SINGLE, "--llm-linguistics")
    assert [c[3] for c in batch.commands] == ["generate", "ocr", "ocr"]
    assert len(list((tmp_path / _SHARD).glob("interrupted-*.jsonl"))) == 2
    (tmp_path / _SHARD / "generation_done.json").unlink()
    with pytest.raises(ValueError, match="Incomplete shard"):
        _cli(tmp_path, *_SINGLE, "--llm-linguistics")
    assert len(batch.commands) == 3


@pytest.mark.parametrize(
    "failure", ["short", "order", "page", "seed", "pool", "missing_fit_summary"]
)
def test_faulty_phase_never_completes(tmp_path, batch, failure):
    batch.failure = failure
    with pytest.raises(ValueError):
        _cli(tmp_path)
    assert not (tmp_path / _SHARD / "shard_done.json").exists()
    assert not (tmp_path / "build/dataset-manifest.json").exists()


def test_missing_load_verification_blocks_shard_before_ocr(tmp_path, batch):
    batch.failure = "missing_load_check"
    with pytest.raises(ValueError, match="Missing load plan verification"):
        _cli(tmp_path)
    assert len(batch.commands) == 1
    assert not (tmp_path / "build/dataset-manifest.json").exists()


@pytest.mark.parametrize("failure", ["missing_fit_protocol", "invalid_engine"])
def test_missing_physical_requirements_block_generation_before_ocr(tmp_path, batch, failure):
    batch.failure = failure
    with pytest.raises(ValueError, match="Invalid physical fit requirements"):
        _cli(tmp_path)
    assert len(batch.commands) == 1
    assert not (tmp_path / _SHARD / "generation_done.json").exists()
    assert not (tmp_path / _SHARD / "shard_done.json").exists()


@pytest.mark.parametrize(
    "args",
    [
        ("--only-shard-index", "-1"),
        ("--only-shard-index", "90"),
        ("--shard-size", "5884"),
        ("--shard-size", "0"),
        ("--oversample-factor", "nan"),
        ("--preview-limit", "-1"),
        ("--large-carrier-ratio", "1.1"),
        ("--large-carrier-brand-swap-prob", "-1"),
    ],
)
def test_invalid_config_never_dispatches(tmp_path, batch, args):
    with pytest.raises(ValueError):
        _cli(tmp_path, *args)
    assert not batch.commands


def test_schema_exception_retains_context_and_blocks_publication(tmp_path, batch, monkeypatch):
    monkeypatch.setattr(
        builder, "_normalize_clean_r35_record", Mock(side_effect=ValueError("broken"))
    )
    with pytest.raises(ValueError, match="broken") as error:
        _cli(tmp_path)
    assert "1000000" in error.value.__notes__[0]
    ledger = tmp_path / "build/decisions/sft_train_shard_00.failed.jsonl"
    event, tail = builder._load_jsonl(ledger)
    assert tail["decision"] == "unvisited_after_exception"
    assert event["attempt_id"] != tail["attempt_id"]
    assert event["decision"] == "exception" and event["error_type"] == "ValueError"
    assert not (tmp_path / "build/dataset-manifest.json").exists()


def test_no_progress_and_deduplication(tmp_path, batch, monkeypatch):
    monkeypatch.setattr(
        builder, "_normalize_clean_r35_record", Mock(side_effect=[(None, "miss"), (None, "miss")])
    )
    with pytest.raises(RuntimeError, match="No progress"):
        _cli(tmp_path)
    assert not (tmp_path / "build/dataset-manifest.json").exists()

    def duplicate(raw, **kwargs):
        row, _ = _normalize(raw, **kwargs)
        row["target"]["billOfLadingNumber"] = "constant"
        return row, None

    monkeypatch.setattr(builder, "_normalize_clean_r35_record", duplicate)
    with pytest.raises(RuntimeError, match="No progress"):
        _cli(tmp_path)
    rows = builder._load_jsonl(tmp_path / "build/decisions/rl_train_shard_00.jsonl")
    assert [r["reason"] for r in rows] == ["dup_bl_number"] * 2
    assert not (tmp_path / "build/dataset-manifest.json").exists()


def test_rl_only_does_not_create_empty_sft(tmp_path, batch):
    _cli(tmp_path, "--sft-clean-target", "0", "--large-carrier-ratio", "0")
    assert not (tmp_path / "build/sft-donor-free-train.jsonl").exists()
    assert (tmp_path / "build/rl-donor-free-train.jsonl").is_file()


def test_changed_dependency_and_changed_membership(tmp_path, batch, monkeypatch):
    _cli(tmp_path)
    commands = len(batch.commands)
    with monkeypatch.context() as mp:
        mp.setattr(recipe, "_dependencies", lambda args: {"sha": "changed"})
        with pytest.raises(ValueError, match="Stale shard"):
            _cli(tmp_path, *_SINGLE)
    path = tmp_path / "build/decisions/rl_train_shard_00.jsonl"
    path.write_text("changed")
    with pytest.raises(ValueError, match="Published decisions"):
        _cli(tmp_path)
    assert len(batch.commands) == commands


def test_verification_does_not_replace_changed_results(tmp_path, batch, monkeypatch):
    _cli(tmp_path)
    paths = [p for p in (tmp_path / "build").rglob("*") if p.is_file()]
    before = {p: p.read_bytes() for p in paths}

    def changed(raw, **kwargs):
        row, _ = _normalize(raw, **kwargs)
        row["target"]["billOfLadingNumber"] += "modified"
        return row, None

    monkeypatch.setattr(builder, "_normalize_clean_r35_record", changed)
    with pytest.raises(ValueError, match="Publication mismatch"):
        _cli(tmp_path)
    assert before == {p: p.read_bytes() for p in paths}


def test_incomplete_jsonl_does_not_replace_prior_file(tmp_path):
    path = tmp_path / "output.jsonl"
    path.write_text("prior\n")
    with pytest.raises(ValueError, match="Out of range"):
        builder._write_jsonl_and_hash(path, [{"ok": 1}, {"invalid": float("inf")}])
    assert path.read_text() == "prior\n"
    assert list(tmp_path.iterdir()) == [path]


def test_wrong_batch_size_prebuilt_tail_fails(tmp_path, batch):
    _cli(tmp_path, *_SINGLE, "--shard-size", "100")
    with pytest.raises(ValueError, match="Stale shard"):
        _cli(tmp_path, "--shard-size", "100")
    assert len(batch.commands) == 2
    assert not (tmp_path / "build/dataset-manifest.json").exists()


def test_explicit_missing_validation_file_fails_before_build(tmp_path, batch, monkeypatch):
    def validate(path, _task):
        return [], builder._sha256_file(path), set()

    monkeypatch.setattr(builder, "_load_and_verify_validation", validate)
    with pytest.raises(FileNotFoundError):
        _cli(tmp_path, "--extra-validation-paths", str(tmp_path / "missing"))
    assert not batch.commands


@pytest.mark.parametrize(
    "defect", ["source", "settings", "pdf", "page", "history", "delta", "counts"]
)
def test_production_receipts_require_matching_settings_and_complete_frames(defect):
    cap = {
        "ocr_settings_sha256": digest({}),
        "pages": [
            {
                "raster_sha256": "1" * 64,
                "transform": {"source": "chromium_pdf", "pdf_sha256": "a" * 64},
            },
            {
                "raster_sha256": "2" * 64,
                "transform": {"source": "chromium_pdf", "pdf_sha256": "a" * 64},
            },
        ],
        "changes": [{"path": "foo", "before": "bar", "after": "baz"}],
        "alignment": {
            "events": [{"path": "foo", "status": "aligned", "before": "bar", "after": "baz"}],
            "exact_count": 0,
            "aligned_count": 1,
            "unaligned_paths": [],
        },
    }
    lineage.verify_production_capture(cap, digest({}))
    second = cap["pages"][1]
    if defect == "source":
        second["transform"]["source"] = "reused_png"
    elif defect == "settings":
        cap["ocr_settings_sha256"] = "0" * 64
    elif defect == "pdf":
        second["transform"]["pdf_sha256"] = "b" * 64
    elif defect == "page":
        second["raster_sha256"] = "unreadable"
    elif defect == "history":
        del cap["alignment"]
    elif defect == "delta":
        cap["changes"] = []
    else:
        cap["alignment"]["exact_count"] = 1
    with pytest.raises(ValueError):
        lineage.verify_production_capture(cap, digest({}))
