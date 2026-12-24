"""Production Resumable Sharded Builder for the 100% Donor-Free R35 Dataset.

Orchestrates disjoint, reproducible shard generation (Flow + R35 scenario + 24-theme HTML/CSS
-> headless Chromium PDF -> rasterization -> GPU PP-OCRv6), strict Gate-0 100%-clean leaf-survival
filtering, strict `BillOfLadingR35DirectTarget` canonicalization, strict Paddle page geometry
validation (`serialize(geometry="none")` + `joinedRawTextSha256`), cross-split deduplication,
and hash-pinned `dataset-manifest.json` emission.

Use a single writer per output directory and shared shards directory. Publication
pins preserve completed evidence across builds. They are not interprocess locks.

Supports two execution modes:
  1. Production sharded build (resumable per shard):
       python scripts/build_r35_donor_free_dataset.py \\
         --out-dir data/curated/mpci-bl-r35-paddle-spatial-v1 \\
         --sft-clean-target 10000 --rl-clean-target 3500 --shard-size 1000
  2. Zero-synthesis dry-run verification against an existing completed pilot directory:
       python scripts/build_r35_donor_free_dataset.py \\
         --dry-run-from-pilot artifacts/pillar1-validation-500-v21 \\
         --out-dir artifacts/r35-dry-run-verification \\
         --sft-clean-target 350 --rl-clean-target 100
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from document_ocr.atomic import (  # noqa: E402
    atomic_publish_bytes,
    atomic_publish_json,
    atomic_write_json,
    read_regular_file_bytes,
)
from document_ocr.hashing import canonical_json_sha256  # noqa: E402
from document_ocr.spatial_inputs.paddle import pages_from_record  # noqa: E402
from document_ocr.spatial_inputs.paddle import serialize as serialize_paddle  # noqa: E402
from document_ocr.spatial_inputs.paddle import validate as validate_paddle  # noqa: E402
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (  # noqa: E402
    PROMPT_VERSION as LLM_PROMPT_VERSION,
)
from document_ocr.synthesis.evidence.fit import validate_fit_requirements  # noqa: E402
from document_ocr.synthesis.evidence.lineage import (  # noqa: E402
    CAPTURE_FILE,
    GENERATION_FILE,
    read_lineage,
    verify_document,
    verify_generation,
    verify_production_capture,
)
from document_ocr.training.config import TrainingConfig  # noqa: E402
from document_ocr.training.tasks import TrainingTask, get_training_task  # noqa: E402

# Share the eligibility decision with the standalone quality audits.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from r37_acceptance import Policy, assess_record, eligibility_receipt  # noqa: E402
from r37_shard_recipe import DOC_STRIDE, SEED_STRIDE, ShardRecipe  # noqa: E402

DEFAULT_TRAIN_PYTHON = "/home/davidn/.local/share/venvs/documentparsing-train/bin/python"
DEFAULT_OCR_PYTHON = "/mnt/d/Projects/DocumentParsing/environments/paddle-ocr/.venv/bin/python"
R35_TASK_NAME = "bill_of_lading_extraction_r35_reduced_direct"
DEFAULT_VAL_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-r35.jsonl"
)
DEFAULT_EXT_VAL_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-ext-r35.jsonl"
)
DEFAULT_PIPELINE_VERSION = "r36_flow_pool_v1"
DEFAULT_SFT_BASE_CONFIG = (
    REPO_ROOT
    / "configs"
    / "training"
    / "deployment"
    / "r35_e10_spatial2d_donor_free_local_offline.yaml"
)


@dataclass(frozen=True)
class ShardSpec:
    split: str
    shard_index: int
    base_seed: int
    n_docs: int
    shard_dir: Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
    return records


def _normalize_clean_r35_record(
    raw_rec: dict[str, Any],
    *,
    split: str,
    shard_name: str,
    r35_task: TrainingTask,
    policy: Policy = Policy.CURRENT,
    provenance: str = "pillar1_v30_donor_free",
) -> tuple[dict[str, Any] | None, str | None]:
    """Publish only the canonical fields, keeping the decision trace outside model inputs."""
    assessment = assess_record(raw_rec, r35_task, policy=policy)
    if assessment.record is None:
        return None, assessment.reason
    candidate = assessment.record
    base_doc_id = str(raw_rec["documentId"])
    # Prefix with shard name so documentIds are globally unique across shards & splits.
    unique_doc_id = (
        f"{shard_name}__{base_doc_id}"
        if not base_doc_id.startswith(f"{shard_name}__")
        else base_doc_id
    )

    clean_rec: dict[str, Any] = {
        "documentId": unique_doc_id,
        "sourceDocumentId": unique_doc_id,
        "split": split,
        "provenance": provenance,
        "render_meta": raw_rec.get("render_meta", {}),
        "html_meta": candidate["html_meta"],
        "pages": candidate["pages"],
        "joinedRawText": candidate["joinedRawText"],
        "joinedRawTextSha256": candidate["joinedRawTextSha256"],
        "target": candidate["target"],
    }
    return clean_rec, None


def _shard_pin(shard_dir: Path) -> Path:
    # Store outside the shard itself so a missing shard still has a protected name.
    return shard_dir.parent / ".published" / f"{shard_dir.name}.sha256"


def _check_published_marker(marker: Path, expected: str) -> None:
    if not marker.is_file() or marker.is_symlink() or _sha256_file(marker) != expected:
        raise ValueError(f"Published shard mismatch: {marker}")


def _protect_publication(collection: dict[str, Any]) -> None:
    """Reserve each verified shard before making a manifest visible to other builds."""
    for stats in collection.values():
        for receipt in stats["receipts"]:
            marker = Path(receipt["shard"])
            digest = receipt["shard_sha256"]
            _check_published_marker(marker, digest)
            pin = _shard_pin(marker.parent)
            payload = digest.encode("ascii")
            if pin.exists():
                if read_regular_file_bytes(pin) != payload:
                    raise ValueError(f"Published shard pin mismatch: {pin}")
            else:
                atomic_publish_bytes(pin, payload)


def _shard_spec(
    args: argparse.Namespace, split: str, index: int, n_docs: int, root: Path
) -> ShardSpec:
    start = args.sft_base_seed if split == "sft_train" else args.rl_base_seed
    base = start + index * SEED_STRIDE
    if index < 0 or n_docs < 1 or (n_docs - 1) * DOC_STRIDE >= SEED_STRIDE:
        raise ValueError(f"Invalid shard index or size for the seed schedule: {index}, {n_docs}")
    if split == "sft_train" and base + SEED_STRIDE > args.rl_base_seed:
        raise ValueError("SFT seed block would overlap RL")
    shard = root / f"{split}_shard_{index:02d}"
    if shard.is_symlink():
        raise ValueError(
            f"Share the shards directory instead of linking individual shards: {shard}"
        )
    # A new output directory can still select a shared, already published shard.
    # Check every dispatch, including the single-shard path and later quota shards.
    pin = _shard_pin(shard)
    if pin.exists() or pin.is_symlink():
        if args.force_refresh_shard:
            raise ValueError(f"Use a new shards directory to preserve published receipts: {shard}")
        _check_published_marker(
            shard / "shard_done.json", read_regular_file_bytes(pin).decode("ascii")
        )
    return ShardSpec(split, index, base, n_docs, shard)


@dataclass(frozen=True)
class Attempt:
    raw: dict[str, Any]
    lineage: dict[str, str]


def _run_shard(spec: ShardSpec, *, recipe: ShardRecipe, force_refresh: bool) -> list[Attempt]:
    """Resume only independently verified generation or OCR phase outputs."""
    root = spec.shard_dir
    done = root / "shard_done.json"
    manifest_path = root / "batch_manifest.json"
    records_path = root / "batch_records.jsonl"
    identity = {
        "schema_version": 2,
        "recipe": asdict(recipe),
        "split": spec.split,
        "shard_index": spec.shard_index,
        "base_seed": spec.base_seed,
        "n_docs": spec.n_docs,
    }
    if force_refresh and root.exists():
        # Preserve evidence and keep old linguistic cache rows out of new requests.
        archive = root.with_name(f"{root.name}.superseded-{time.time_ns()}")
        root.rename(archive)
        print(f"  [REFRESH] Previous shard retained at {archive}", flush=True)

    generated = root / "generation_done.json"
    outputs = [manifest_path, root / GENERATION_FILE]
    if recipe.linguistics:
        outputs.extend(
            [root / "llm_linguistics_cache.jsonl", root / "llm_linguistics_summary.json"]
        )
    existing = root.exists()
    reuse = done.is_file()
    generate, ocr = recipe.commands(root, spec.base_seed, spec.n_docs)
    if existing:
        if not generated.is_file():
            raise ValueError(
                f"Incomplete shard {root}. Use a fresh directory or --force-refresh-shard"
            )
        marker = json.loads(generated.read_text(encoding="utf-8"))
        checksum = marker.pop("receipt_sha256", None)
        if marker.get("identity") != identity or checksum != canonical_json_sha256(marker):
            raise ValueError(f"Stale shard {root}. Use a fresh directory or --force-refresh-shard")
        if marker["outputs"] != {p.name: _sha256_file(p) for p in outputs}:
            raise ValueError(f"Shard digest mismatch: {root}")
    else:
        root.mkdir(parents=True)
        print(f"  [GENERATE] {root.name} count={spec.n_docs} seed={spec.base_seed}", flush=True)
        subprocess.run(generate, check=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recipe.verify_generation(manifest, spec.n_docs, spec.base_seed)
    docs = manifest["documents"]
    for doc in docs:
        validate_fit_requirements(doc["html_meta"])
        if "authored_conflicts" not in doc["html_meta"]:
            raise ValueError(f"Missing load plan verification for {doc['documentId']}")
    if not reuse or not recipe.cleanup_binaries:
        html = {}
        for doc, generated_row in zip(docs, read_lineage(root, GENERATION_FILE), strict=True):
            verify_generation(doc, generated_row)
            expected = f"html/{doc['documentId']}.html"
            if doc["html_rel"] != expected or Path(doc["documentId"]).name != doc["documentId"]:
                raise ValueError(f"Invalid HTML path {doc['html_rel']!r}")
            html[expected] = _sha256_file(root / expected)
            if generated_row["html_sha256"] != html[expected]:
                raise ValueError(f"HTML digest mismatch: {root / expected}")
        if existing and html != marker["html_sha256"]:
            raise ValueError(f"HTML digest mismatch: {root}")

    if not existing:
        marker = {
            "identity": identity,
            "outputs": {p.name: _sha256_file(p) for p in outputs},
            "html_sha256": html,
        }
        atomic_write_json(generated, {**marker, "receipt_sha256": canonical_json_sha256(marker)})
    if not reuse:
        for interrupted in (records_path, root / CAPTURE_FILE):
            if interrupted.exists():
                interrupted.rename(root / f"interrupted-{time.time_ns()}-{interrupted.name}")
        print(f"  [OCR] {root.name} device={recipe.device}", flush=True)
        subprocess.run(ocr, check=True)
    completion = {
        "generation_sha256": _sha256_file(generated),
        "records_sha256": _sha256_file(records_path),
        "capture_sha256": _sha256_file(root / CAPTURE_FILE),
        "previews": {
            doc["documentId"]: _sha256_file(root / "previews" / f"{doc['documentId']}_p0_ocr.png")
            for doc in docs[: recipe.preview_limit]
        },
    }
    if reuse and json.loads(done.read_text(encoding="utf-8")) != completion:
        raise ValueError(f"OCR digest mismatch: {root}")
    rows = _load_jsonl(records_path)
    attempts = []
    settings_sha = canonical_json_sha256(recipe.dependencies["paddle"])
    for doc, row, gen, cap in zip(
        docs,
        rows,
        read_lineage(root, GENERATION_FILE),
        read_lineage(root, CAPTURE_FILE),
        strict=True,
    ):
        if row["documentId"] != doc["documentId"] or row["render_meta"] != doc["render_meta"]:
            raise ValueError(f"Generated and OCR document mismatch at {doc['documentId']}")
        expected_pages = doc["html_meta"]["total_pages"]
        if [p["index"] for p in row["pages"]] != list(range(expected_pages)):
            raise ValueError(f"Page count or order mismatch at {doc['documentId']}")

        verify_document(doc, row, gen, cap)
        verify_production_capture(cap, settings_sha)
        if gen["html_sha256"] != marker["html_sha256"][doc["html_rel"]]:
            raise ValueError(f"HTML lineage mismatch for {doc['documentId']}")
        attempts.append(
            Attempt(
                row,
                {
                    k: gen[k]
                    for k in ("shipment_id", "variant_id", "layout_id", "capture_id", "attempt_id")
                },
            )
        )

    if reuse:
        print(f"  [RESUME] Verified {root.name} ({spec.n_docs} documents)", flush=True)
    else:
        atomic_write_json(done, completion)
        if recipe.cleanup_binaries:
            for sub in ("pdf", "png", "ocr_tmp", "html"):
                if (root / sub).is_dir():
                    shutil.rmtree(root / sub)
    return attempts


def _summarize_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    page_counts: collections.Counter[int] = collections.Counter()
    themes: collections.Counter[str] = collections.Counter()
    engines: collections.Counter[str] = collections.Counter()
    jinja_templates: collections.Counter[str] = collections.Counter()
    doc_types: collections.Counter[str] = collections.Counter()
    carriers: set[str] = set()
    with_pid = 0
    with_sp = 0
    with_marks = 0
    with_han = 0

    for rec in records:
        page_counts[len(rec["pages"])] += 1
        hm = rec.get("html_meta") or {}
        themes[str(hm.get("theme", "unknown"))] += 1
        engines[str(hm.get("structural_engine", "flow_boxed_liner"))] += 1
        if hm.get("jinja_template_id"):
            jinja_templates[str(hm["jinja_template_id"])] += 1
        t = rec["target"]
        doc_types[str(t.get("documentType"))] += 1
        cname = (t.get("transport") or {}).get("carrierName")
        if cname:
            carriers.add(str(cname).strip().upper())
        pts = t.get("parties") or {}
        has_pid = any(
            isinstance(pts.get(r), dict) and bool(pts[r].get("partyIdentifiers"))
            for r in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator")
        ) or any(bool(np_p.get("partyIdentifiers")) for np_p in (pts.get("notifyParties") or []))
        if has_pid:
            with_pid += 1
        if any(
            bool(s.get("sealingParty"))
            for c in (t.get("containerInformation") or [])
            for s in (c.get("seals") or [])
        ):
            with_sp += 1
        if any(bool(g.get("marksAndNumbers")) for g in (t.get("goodsItemDetails") or [])):
            with_marks += 1
        if any(bool(g.get("handlingInstructions")) for g in (t.get("goodsItemDetails") or [])):
            with_han += 1

    n = max(1, len(records))
    return {
        "records": len(records),
        "unique_carriers": len(carriers),
        "themes_covered": len(themes),
        "engines": dict(engines),
        "jinja_templates_covered": len(jinja_templates),
        "page_distribution": {str(k): v for k, v in sorted(page_counts.items())},
        "document_types": dict(doc_types),
        "rate_party_identifiers": round(with_pid / n, 4),
        "rate_sealing_party": round(with_sp / n, 4),
        "rate_marks_and_numbers": round(with_marks / n, 4),
        "rate_handling_instructions": round(with_han / n, 4),
    }


def _collect_split_from_shards(
    *,
    args: argparse.Namespace,
    recipe: ShardRecipe,
    split: str,
    target_clean: int,
    shards_root: Path,
    r35_task: TrainingTask,
    global_seen_doc_ids: set[str],
    global_seen_text_sha: set[str],
    global_seen_bl_numbers: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Preserve first-clean selection while accounting for the entire generated batch."""
    clean: list[dict[str, Any]] = []
    rejected: collections.Counter[str] = collections.Counter()
    raw_total = 0
    unvisited = 0
    receipts: list[dict[str, Any]] = []
    by_pool: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    published = (args.out_dir / "dataset-manifest.json").is_file()
    shard_size = args.shard_size
    factor = args.oversample_factor
    provenance = (
        f"pillar1_{recipe.pipeline_version}"
        + ("_llm" if recipe.linguistics else "")
        + "_donor_free"
    )

    while len(clean) < target_clean:
        remaining = target_clean - len(clean)
        # Preserve the production tail policy. Flow draws depend on exact batch size.
        planned = shard_size
        if remaining < int(shard_size / factor) - 25:
            planned = min(shard_size, max(64, math.ceil(remaining * factor)))
        spec = _shard_spec(args, split, len(receipts), planned, shards_root)
        rows = _run_shard(spec, recipe=recipe, force_refresh=args.force_refresh_shard)
        raw_total += len(rows)
        ledger = args.out_dir / "decisions" / f"{spec.shard_dir.name}.jsonl"
        decisions: list[dict[str, Any]] = [
            {
                **attempt.lineage,
                "documentId": attempt.raw["documentId"],
                "split": split,
                "shard_index": spec.shard_index,
                "seed": spec.base_seed + DOC_STRIDE * index,
                "pages": len(attempt.raw["pages"]),
                "pool": attempt.raw["render_meta"]["pool_kind"],
            }
            for index, attempt in enumerate(rows)
        ]
        for index, (attempt, event) in enumerate(zip(rows, decisions, strict=True)):
            raw = attempt.raw
            if len(clean) == target_clean:
                event["decision"] = "unvisited_after_quota"
                unvisited += 1
                continue
            try:
                rec, reason = _normalize_clean_r35_record(
                    raw,
                    split=split,
                    shard_name=spec.shard_dir.name,
                    r35_task=r35_task,
                    provenance=provenance,
                )
            except Exception as exc:
                event.update(decision="exception", error_type=type(exc).__name__, detail=str(exc))
                for tail in decisions[index + 1 :]:
                    tail["decision"] = "unvisited_after_exception"
                _write_jsonl_and_hash(ledger.with_suffix(".failed.jsonl"), decisions)
                exc.add_note(f"{spec.shard_dir.name} record {index}: {raw['documentId']}")
                raise
            event["eligibility"] = eligibility_receipt(rec, reason)
            if rec is not None:
                doc_id = rec["documentId"]
                text_sha = rec["joinedRawTextSha256"]
                bl_no = str(rec["target"].get("billOfLadingNumber") or "").strip().upper()
                if doc_id in global_seen_doc_ids:
                    reason = "dup_document_id"
                elif text_sha in global_seen_text_sha:
                    reason = "dup_text_sha256"
                elif bl_no and bl_no in global_seen_bl_numbers:
                    reason = "dup_bl_number"
                else:
                    global_seen_doc_ids.add(doc_id)
                    global_seen_text_sha.add(text_sha)
                    if bl_no:
                        global_seen_bl_numbers.add(bl_no)
                    clean.append(rec)
                    event.update(
                        decision="selected",
                        output_id=doc_id,
                        text_sha256=text_sha,
                        target_sha256=event["eligibility"]["target_sha256"],
                    )
                    continue
            if not reason:
                raise RuntimeError(f"No rejection reason for {raw['documentId']}")
            rejected[reason] += 1
            event.update(decision="rejected", reason=reason)

        for decision in decisions:
            counts = by_pool[decision["pool"]]
            counts["generated"] += 1
            counts[decision["decision"]] += 1
        digest, n = _write_jsonl_and_hash(ledger, decisions, verify_only=published)
        marker = spec.shard_dir / "shard_done.json"
        receipts.append(
            {
                "shard": str(marker),
                "shard_sha256": _sha256_file(marker),
                "decisions": str(ledger),
                "decisions_sha256": digest,
                "generated": n,
            }
        )
        print(
            f"  [COLLECT {split}] clean={len(clean)}/{target_clean} "
            f"generated={raw_total} unvisited={unvisited}",
            flush=True,
        )
        if target_clean - len(clean) == remaining:
            raise RuntimeError(
                f"No progress toward {split} quota in {spec.shard_dir.name}. See {ledger}"
            )

    visited = raw_total - unvisited
    if visited != len(clean) + sum(rejected.values()):
        raise RuntimeError(f"Incomplete accounting for {split}")
    start = args.sft_base_seed if split == "sft_train" else args.rl_base_seed
    return clean, {
        "raw_generated": raw_total,
        "visited": visited,
        "unvisited_after_quota": unvisited,
        "accepted": len(clean),
        "acceptance_rate": round(len(clean) / visited, 4) if visited else None,
        "shards_used": len(receipts),
        "base_seed_start": start,
        "base_seed_end_exclusive": start + len(receipts) * SEED_STRIDE,
        "reject_reasons": dict(rejected.most_common()),
        "by_pool": {key: dict(value) for key, value in by_pool.items()},
        "receipts": receipts,
    }


def _write_jsonl_and_hash(
    path: Path, records: list[dict[str, Any]], *, verify_only: bool = False
) -> tuple[str, int]:
    """Stream ordered rows, preserving every file under a completed publication."""
    digest = hashlib.sha256()

    def encoded_rows() -> Iterator[bytes]:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            payload = (line + "\n").encode("utf-8")
            digest.update(payload)
            yield payload

    if verify_only:
        with path.open("rb") as prior:
            for current, expected in zip(prior, encoded_rows(), strict=True):
                if current != expected:
                    raise ValueError(f"Publication mismatch: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
            temporary = Path(fh.name)
            try:
                fh.writelines(encoded_rows())
                fh.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    return digest.hexdigest(), len(records)


def _load_and_verify_validation(
    val_path: Path, r35_task: TrainingTask
) -> tuple[list[dict[str, Any]], str, set[str]]:
    if not val_path.is_file():
        raise FileNotFoundError(f"Required R35 validation gold file not found: {val_path}")
    val_rows = _load_jsonl(val_path)
    val_text_shas: set[str] = set()
    for row in val_rows:
        r35_task.canonicalize(row["target"])
        pages_obj = pages_from_record({"pages": row["pages"]})
        validate_paddle(pages_obj)
        canonical_text = serialize_paddle(pages_obj, geometry="none")
        if row.get("joinedRawText") != canonical_text:
            raise ValueError(f"Validation record {row.get('documentId')!r} joinedRawText mismatch")
        expected_sha = _sha256_text(canonical_text)
        if row.get("joinedRawTextSha256") != expected_sha:
            raise ValueError(
                f"Validation record {row.get('documentId')!r} joinedRawTextSha256 mismatch"
            )
        val_text_shas.add(expected_sha)
    return val_rows, _sha256_file(val_path), val_text_shas


def run_dry_run_from_pilot(
    *,
    pilot_dir: Path,
    out_dir: Path,
    val_path: Path,
    sft_clean_target: int,
    rl_clean_target: int,
) -> Path:
    """Verify post-OCR filtering, canonicalization, dedup, manifest, & data contract on a pilot."""
    if min(sft_clean_target, rl_clean_target) < 0 or not (sft_clean_target or rl_clean_target):
        raise ValueError("Dry-run targets must be nonnegative and request at least one document")
    manifest_path = out_dir / "dataset-manifest.json"
    sft_path = out_dir / "sft-donor-free-train.jsonl"
    rl_path = out_dir / "rl-donor-free-train.jsonl"
    for path in (manifest_path, sft_path, rl_path):
        if path.is_symlink():
            raise ValueError(f"Refusing a symbolic link as pilot output: {path}")
    published = manifest_path.exists()
    if (
        published
        and json.loads(read_regular_file_bytes(manifest_path)).get("mode") != "dry_run_from_pilot"
    ):
        raise ValueError("A different dataset is published here. Use a new dry-run directory")
    r35_task = get_training_task(R35_TASK_NAME)
    val_rows, val_sha, val_text_shas = _load_and_verify_validation(val_path, r35_task)
    pilot_records = _load_jsonl(pilot_dir / "batch_records.jsonl")

    seen_doc_ids: set[str] = {str(r["documentId"]) for r in val_rows}
    seen_text_sha: set[str] = set(val_text_shas)
    seen_bl_numbers: set[str] = set()
    reject_reasons: collections.Counter[str] = collections.Counter()
    all_clean: list[dict[str, Any]] = []

    for raw_rec in pilot_records:
        clean_rec, reason = _normalize_clean_r35_record(
            raw_rec,
            split="dry_run_pool",
            shard_name=pilot_dir.name,
            r35_task=r35_task,
        )
        if clean_rec is None:
            reject_reasons[reason or "unknown"] += 1
            continue
        doc_id = clean_rec["documentId"]
        text_sha = clean_rec["joinedRawTextSha256"]
        bl_no = str(clean_rec["target"].get("billOfLadingNumber") or "").strip().upper()
        if (
            doc_id in seen_doc_ids
            or text_sha in seen_text_sha
            or (bl_no and bl_no in seen_bl_numbers)
        ):
            reject_reasons["duplicate"] += 1
            continue
        seen_doc_ids.add(doc_id)
        seen_text_sha.add(text_sha)
        if bl_no:
            seen_bl_numbers.add(bl_no)
        all_clean.append(clean_rec)

    if len(all_clean) < sft_clean_target + rl_clean_target:
        total_req = sft_clean_target + rl_clean_target
        raise RuntimeError(
            f"Dry-run pilot produced only {len(all_clean)} clean docs, fewer than requested "
            f"sft({sft_clean_target}) + rl({rl_clean_target}) = {total_req}"
        )

    sft_rows = [{**r, "split": "sft_train"} for r in all_clean[:sft_clean_target]]
    rl_rows = [
        {**r, "split": "rl_train"}
        for r in all_clean[sft_clean_target : sft_clean_target + rl_clean_target]
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    # A repeat verifies published rows byte-for-byte. A failed pilot can resume
    # at an identical completed split without replacing any pre-existing file.
    sft_sha, sft_n = _write_jsonl_and_hash(
        sft_path, sft_rows, verify_only=published or sft_path.exists()
    )
    rl_sha, rl_n = _write_jsonl_and_hash(
        rl_path, rl_rows, verify_only=published or rl_path.exists()
    )

    manifest = {
        "schema_version": 1,
        "mode": "dry_run_from_pilot",
        "pilot_source": str(pilot_dir),
        "task": R35_TASK_NAME,
        "provenance": "100pct_donor_free_pillar1_v21",
        "pilot_raw_records": len(pilot_records),
        "pilot_clean_records": len(all_clean),
        "pilot_acceptance_rate": round(len(all_clean) / max(1, len(pilot_records)), 4),
        "pilot_reject_reasons": dict(reject_reasons.most_common()),
        "files": {
            "sft_train": {"path": str(sft_path), "sha256": sft_sha, "records": sft_n},
            "rl_train": {"path": str(rl_path), "sha256": rl_sha, "records": rl_n},
            "validation": {"path": str(val_path), "sha256": val_sha, "records": len(val_rows)},
        },
        "summaries": {
            "sft_train": _summarize_split(sft_rows),
            "rl_train": _summarize_split(rl_rows),
        },
    }
    atomic_publish_bytes(
        manifest_path,
        (json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode(),
    )
    print(
        f"[DRY-RUN OK] pilot={len(pilot_records)} -> clean={len(all_clean)} "
        f"({100.0 * len(all_clean) / max(1, len(pilot_records)):.1f}%) | "
        f"SFT={sft_n} ({sft_sha[:12]}...) | RL={rl_n} ({rl_sha[:12]}...) | "
        f"Val={len(val_rows)} -> {manifest_path}",
        flush=True,
    )
    return manifest_path


def _emit_r36_sft_config(
    *,
    config_out_path: Path,
    sft_path: Path,
    sft_sha: str,
    sft_n: int,
    val_path: Path,
    val_sha: str,
    val_n: int,
    pipeline_version: str,
    linguistics: dict[str, Any] | None,
    jinja_tpl_count: int,
) -> Path:
    """Emit a hash-pinned, schema-validated R36 SFT YAML with max_page_tokens=6140."""
    base_cfg = yaml.safe_load(DEFAULT_SFT_BASE_CONFIG.read_text(encoding="utf-8"))
    sft_rel = sft_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    val_rel = val_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    base_cfg["run"]["run_id"] = "r36-r64-local-e10-spatial2d-donor-free-10k-flow-pool"
    base_cfg["dataset"]["splits"]["train"] = [
        {"path": sft_rel, "sha256": sft_sha, "records": int(sft_n)}
    ]
    base_cfg["dataset"]["splits"]["validation"] = [
        {"path": val_rel, "sha256": val_sha, "records": int(val_n)}
    ]
    base_cfg["dataset"]["preprocessing"]["max_page_tokens"] = 6140
    base_cfg["peft"]["adapter_name"] = (
        "t5gemma2_270m_mpci_bl_r36_spatial2d_donor_free_e10_eva_a32_r64_local"
    )
    tags = base_cfg["logging"]["mlflow"]["tags"]
    tags["dataset"] = f"{sft_path.parent.name}-donor-free"
    tags["provenance"] = f"100pct-donor-free-{pipeline_version}"
    if linguistics:
        model = linguistics["model"].replace("/", "-")
        tags["provenance"] += f"-{model}-{linguistics['reasoning_effort']}"
    tags["jinja_templates_validated"] = str(jinja_tpl_count)
    tags["max_page_tokens"] = "6140"
    tags["sft_train_records"] = str(sft_n)
    # Fail loudly if the emitted YAML violates any TrainingConfig contract!
    TrainingConfig.model_validate(base_cfg)
    config_out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# R36 donor-free SFT config\n"
        f"# Validated by build_r35_donor_free_dataset.py ({pipeline_version}, "
        f"{jinja_tpl_count} template files, max_page_tokens=6140).\n"
    )
    config_text = header + yaml.safe_dump(base_cfg, sort_keys=False, allow_unicode=True)
    atomic_publish_bytes(config_out_path, config_text.encode("utf-8"))
    return config_out_path


def run_production_build(args: argparse.Namespace) -> Path:
    r35_task = get_training_task(R35_TASK_NAME)
    val_rows, val_sha, val_text_shas = _load_and_verify_validation(args.validation_path, r35_task)
    extra_val_paths = args.extra_validation_paths
    if extra_val_paths is None:
        extra_val_paths = (
            [DEFAULT_EXT_VAL_PATH]
            if DEFAULT_EXT_VAL_PATH.is_file() and args.validation_path != DEFAULT_EXT_VAL_PATH
            else []
        )
    extra_val_rows: list[dict[str, Any]] = []
    extra_files = []
    for evp in extra_val_paths:
        if evp.resolve() != args.validation_path.resolve():
            ev_rows, ev_sha, ev_shas = _load_and_verify_validation(evp, r35_task)
            extra_files.append({"path": str(evp), "sha256": ev_sha, "records": len(ev_rows)})
            extra_val_rows.extend(ev_rows)
            val_text_shas.update(ev_shas)
    all_val_rows = val_rows + extra_val_rows

    if args.sft_base_seed < 0 or args.rl_base_seed < args.sft_base_seed + SEED_STRIDE:
        raise ValueError("SFT and RL require disjoint, nonnegative seed blocks")
    if (
        min(args.sft_clean_target, args.rl_clean_target) < 0
        or not math.isfinite(args.oversample_factor)
        or args.oversample_factor < 1
    ):
        raise ValueError("Targets must be nonnegative and oversampling finite and at least one")
    if args.only_shard_index is None and not (args.sft_clean_target or args.rl_clean_target):
        raise ValueError("No requested documents")
    if args.emit_sft_config and (args.only_shard_index is not None or not args.sft_clean_target):
        raise ValueError("Config emission requires a full build with SFT records")

    out_dir: Path = args.out_dir
    shards_root: Path = args.shards_dir or (out_dir / "_shards")
    if args.emit_sft_config:
        for path in (out_dir, args.validation_path):
            if not path.resolve().is_relative_to(REPO_ROOT):
                raise ValueError(f"SFT config requires repository-relative dataset paths: {path}")
    first_split = (
        args.only_shard_split
        if args.only_shard_index is not None
        else ("sft_train" if args.sft_clean_target else "rl_train")
    )
    initial_spec = _shard_spec(
        args, first_split, args.only_shard_index or 0, args.shard_size, shards_root
    )
    assembly = {
        "policy": Policy.CURRENT.value,
        "shard_size": args.shard_size,
        "oversample_factor": args.oversample_factor,
        "sft_base_seed": args.sft_base_seed,
        "rl_base_seed": args.rl_base_seed,
        "sft_clean_target": args.sft_clean_target,
        "rl_clean_target": args.rl_clean_target,
        "shard_stride": SEED_STRIDE,
        "document_stride": DOC_STRIDE,
        "extra_validation": extra_files,
    }
    manifest_path = out_dir / "dataset-manifest.json"
    if manifest_path.exists() and args.force_refresh_shard:
        raise ValueError("Refresh requires a new output directory to preserve published receipts")
    if args.only_shard_index is None:
        for target, filename in (
            (args.sft_clean_target, "sft-donor-free-train.jsonl"),
            (args.rl_clean_target, "rl-donor-free-train.jsonl"),
        ):
            if not target and (out_dir / filename).exists():
                raise ValueError(f"Unrequested split exists at {out_dir / filename}")
    recipe = ShardRecipe.resolve(args)
    if manifest_path.exists() and args.only_shard_index is None:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            previous.get("recipe") != asdict(recipe)
            or previous.get("assembly") != assembly
            or previous["files"]["validation"]["sha256"] != val_sha
        ):
            raise ValueError("A different dataset is published here. Use a new output directory")
        for entry in previous["files"].values():
            if _sha256_file(Path(entry["path"])) != entry["sha256"]:
                raise ValueError(f"Published file digest mismatch: {entry['path']}")
        for split, stats in previous["collection_stats"].items():
            for i, receipt in enumerate(stats["receipts"]):
                marker = shards_root / f"{split}_shard_{i:02d}" / "shard_done.json"
                if str(marker) != receipt["shard"]:
                    raise ValueError(f"Published shard mismatch: {marker}")
                _check_published_marker(marker, receipt["shard_sha256"])
                if _sha256_file(Path(receipt["decisions"])) != receipt["decisions_sha256"]:
                    raise ValueError(f"Published decisions differ for {marker}")

    seen_doc_ids: set[str] = {str(r["documentId"]) for r in all_val_rows}
    seen_text_sha: set[str] = set(val_text_shas)
    seen_bl_numbers: set[str] = {
        str((r.get("target") or {}).get("billOfLadingNumber") or "").strip().upper()
        for r in all_val_rows
        if (r.get("target") or {}).get("billOfLadingNumber")
    }

    if args.only_shard_index is not None:
        spec = initial_spec
        if manifest_path.exists():
            previous = json.loads(read_regular_file_bytes(manifest_path))
            if previous.get("mode") != "production_sharded":
                raise ValueError(
                    "A different dataset is published here. Use a new output directory"
                )
            stats = previous["collection_stats"].get(spec.split)
            if stats is not None and "receipts" not in stats:
                raise ValueError("Cannot verify published shards without receipts")
            if stats is not None and spec.shard_index < len(stats["receipts"]):
                receipt = stats["receipts"][spec.shard_index]
                marker = spec.shard_dir / "shard_done.json"
                if marker.resolve() != Path(receipt["shard"]).resolve():
                    raise ValueError(f"Published shard mismatch: {marker}")
                _check_published_marker(marker, receipt["shard_sha256"])
        _run_shard(spec, recipe=recipe, force_refresh=args.force_refresh_shard)
        records_path = spec.shard_dir / "batch_records.jsonl"
        print(f"[SINGLE SHARD COMPLETE] {spec.shard_dir.name} -> {records_path}", flush=True)
        return records_path

    print(
        f"[BUILD R35 DONOR-FREE] SFT target={args.sft_clean_target} | "
        f"RL target={args.rl_clean_target} | shard_size={args.shard_size} | "
        f"oversample={args.oversample_factor:.2f}",
        flush=True,
    )

    def collect(split: str, target: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return _collect_split_from_shards(
            args=args,
            recipe=recipe,
            split=split,
            target_clean=target,
            shards_root=shards_root,
            r35_task=r35_task,
            global_seen_doc_ids=seen_doc_ids,
            global_seen_text_sha=seen_text_sha,
            global_seen_bl_numbers=seen_bl_numbers,
        )

    sft_rows, sft_stats = collect("sft_train", args.sft_clean_target)
    rl_rows, rl_stats = collect("rl_train", args.rl_clean_target)

    sft_path = out_dir / "sft-donor-free-train.jsonl"
    files_meta: dict[str, Any] = {
        "validation": {
            "path": str(args.validation_path),
            "sha256": val_sha,
            "records": len(val_rows),
        },
    }
    summaries_meta = {}
    collection_meta = {}
    for split, path, rows, stats in (
        ("sft_train", sft_path, sft_rows, sft_stats),
        ("rl_train", out_dir / "rl-donor-free-train.jsonl", rl_rows, rl_stats),
    ):
        if rows:
            sha, count = _write_jsonl_and_hash(path, rows, verify_only=manifest_path.is_file())
            files_meta[split] = {"path": str(path), "sha256": sha, "records": count}
            summaries_meta[split] = _summarize_split(rows)
            collection_meta[split] = stats

    manifest = {
        "schema_version": 2,
        "mode": "production_sharded",
        "evidence_verification": "pending",
        "pipeline_version": recipe.pipeline_version,
        "recipe": asdict(recipe),
        "assembly": assembly,
        "validation_exclusion_docs": len(all_val_rows),
        "task": R35_TASK_NAME,
        "provenance": (
            f"100pct_donor_free_pillar1_{args.pipeline_version}_llm "
            f"({args.llm_model}, {LLM_PROMPT_VERSION})"
            if args.llm_linguistics
            else f"100pct_donor_free_pillar1_{args.pipeline_version}"
        ),
        "collection_stats": collection_meta,
        "files": files_meta,
        "summaries": summaries_meta,
    }
    if args.emit_sft_config is not None:
        cfg_p = _emit_r36_sft_config(
            config_out_path=args.emit_sft_config,
            sft_path=sft_path,
            sft_sha=files_meta["sft_train"]["sha256"],
            sft_n=len(sft_rows),
            val_path=args.validation_path,
            val_sha=val_sha,
            val_n=len(val_rows),
            pipeline_version=str(args.pipeline_version),
            linguistics=recipe.linguistics,
            jinja_tpl_count=recipe.jinja_template_count,
        )
        print(f"[SFT CONFIG EMITTED & VALIDATED] -> {cfg_p}", flush=True)
    _protect_publication(collection_meta)
    atomic_publish_json(manifest_path, manifest)
    print(
        "[CANDIDATES ONLY] Bounded evidence verification is pending. "
        "Audit each proposed split with scripts/audit_r37_evidence.py --require-complete.",
        flush=True,
    )
    print(
        f"[BUILD COMPLETE] SFT={len(sft_rows)} | RL={len(rl_rows)} | "
        f"Val={len(val_rows)} ({val_sha}) -> {manifest_path}",
        flush=True,
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resumable Sharded 100% Donor-Free R35 Dataset Builder"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1",
    )
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument("--validation-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument(
        "--extra-validation-paths",
        type=Path,
        nargs="*",
        default=None,
        help="Additional exclusions (defaults to Val-Ext-89 if present).",
    )
    parser.add_argument("--pipeline-version", default=DEFAULT_PIPELINE_VERSION)
    parser.add_argument("--jinja-pool-dir", type=Path, default=None)
    parser.add_argument("--large-carrier-ratio", type=float, default=0.0)
    parser.add_argument("--large-carrier-pool-dir", type=Path, default=None)
    parser.add_argument("--large-carrier-brand-swap-prob", type=float, default=0.15)
    parser.add_argument(
        "--emit-sft-config",
        type=Path,
        default=None,
        help="Optional path to auto-emit a hash-pinned, schema-validated R36 SFT YAML config.",
    )
    parser.add_argument("--sft-clean-target", type=int, default=10000)
    parser.add_argument("--rl-clean-target", type=int, default=3500)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--oversample-factor", type=float, default=1.10)
    parser.add_argument("--sft-base-seed", type=int, default=1_000_000)
    parser.add_argument("--rl-base-seed", type=int, default=10_000_000)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--n-workers", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--train-python", default=DEFAULT_TRAIN_PYTHON)
    parser.add_argument("--ocr-python", default=DEFAULT_OCR_PYTHON)
    parser.add_argument("--cleanup-shard-binaries", action="store_true", default=True)
    parser.add_argument(
        "--keep-shard-binaries", dest="cleanup_shard_binaries", action="store_false"
    )
    parser.add_argument("--dry-run-from-pilot", type=Path, default=None)
    parser.add_argument("--only-shard-index", type=int, default=None)
    parser.add_argument(
        "--only-shard-split",
        choices=("sft_train", "rl_train"),
        default="sft_train",
    )
    parser.add_argument("--preview-limit", type=int, default=4)
    parser.add_argument("--llm-linguistics", action="store_true")
    parser.add_argument("--llm-model", default="openai/gpt-6-luna")
    parser.add_argument("--llm-reasoning", default="medium")
    parser.add_argument("--llm-concurrency", type=int, default=48)
    parser.add_argument(
        "--force-refresh-shard",
        action="store_true",
        help="Archive unfinished build shards and regenerate. LLM calls can incur new charges.",
    )
    args = parser.parse_args()

    if args.dry_run_from_pilot is not None:
        if args.force_refresh_shard or args.only_shard_index is not None or args.emit_sft_config:
            parser.error(
                "Pilot verification cannot refresh or generate shards or emit an SFT config"
            )
        run_dry_run_from_pilot(
            pilot_dir=args.dry_run_from_pilot,
            out_dir=args.out_dir,
            val_path=args.validation_path,
            sft_clean_target=args.sft_clean_target,
            rl_clean_target=args.rl_clean_target,
        )
    else:
        run_production_build(args)


if __name__ == "__main__":
    main()
