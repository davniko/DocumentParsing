"""Production Resumable Sharded Builder for the 100% Donor-Free R35 Dataset.

Orchestrates disjoint, reproducible shard generation (Flow + R35 scenario + 24-theme HTML/CSS
-> headless Chromium PDF -> rasterization -> GPU PP-OCRv6), strict Gate-0 100%-clean leaf-survival
filtering, strict `BillOfLadingR35DirectTarget` canonicalization, strict Paddle page geometry
validation (`serialize(geometry="none")` + `joinedRawTextSha256`), cross-split deduplication,
and hash-pinned `dataset-manifest.json` emission.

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
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from document_ocr.spatial_inputs.paddle import pages_from_record  # noqa: E402
from document_ocr.spatial_inputs.paddle import serialize as serialize_paddle  # noqa: E402
from document_ocr.spatial_inputs.paddle import validate as validate_paddle  # noqa: E402
from document_ocr.synthesis.direct_layout.post_ocr_align import (  # noqa: E402
    align_r35_target_to_ocr,
    audit_r35_verbatim_and_contradictions,
)
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (  # noqa: E402
    PROMPT_VERSION as LLM_PROMPT_VERSION,
)
from document_ocr.training.config import TrainingConfig  # noqa: E402
from document_ocr.training.tasks import TrainingTask, get_training_task  # noqa: E402

# Import the exact Gate-0 audit function from the sibling validation runner (no duplicate logic).
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pillar1_validation_batch import _audit_gate0_r35  # noqa: E402

DEFAULT_TRAIN_PYTHON = "/home/davidn/.local/share/venvs/documentparsing-train/bin/python"
DEFAULT_OCR_PYTHON = "/mnt/d/Projects/DocumentParsing/environments/paddle-ocr/.venv/bin/python"
R35_TASK_NAME = "bill_of_lading_extraction_r35_reduced_direct"
DEFAULT_VAL_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-r35.jsonl"
)
DEFAULT_EXT_VAL_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-ext-r35.jsonl"
)
DEFAULT_JINJA_POOL_DIR = (
    REPO_ROOT / "data" / "synthesis" / "v33_template_pool" / "validated"
)
DEFAULT_PIPELINE_VERSION = "r36_flow_pool_v1"
DEFAULT_SFT_BASE_CONFIG = (
    REPO_ROOT / "configs" / "training" / "deployment" / "r35_e10_spatial2d_donor_free_local_offline.yaml"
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
    require_gate0_clean: bool = True,
    provenance: str = "pillar1_v30_donor_free",
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and canonicalize one post-OCR record into the exact `training/data.py` contract.

    Returns `(canonical_record, None)` on pass, or `(None, rejection_reason)` on Gate-0 miss.
    Schema or Paddle structural errors fail loudly (never silently swallowed).
    """
    raw_pages = raw_rec.get("pages")
    if not isinstance(raw_pages, list) or not raw_pages:
        raise ValueError(f"Record {raw_rec.get('documentId')!r} missing non-empty 'pages'")

    # Validate Paddle page geometry and rebuild canonical `joinedRawText` with `--- PAGE k ---`
    # headers so `src/document_ocr/training/data.py` passes strict equality verification.
    pages_obj = pages_from_record({"pages": raw_pages})
    validate_paddle(pages_obj)
    canonical_joined = serialize_paddle(pages_obj, geometry="none")
    joined_sha256 = _sha256_text(canonical_joined)

    # Align free-text verbatim leaves to exact post-OCR PP-OCRv6 text (supporting v30 piecewise disjoint segments!).
    html_meta_cur = dict(raw_rec.get("html_meta") or {})
    disjoint_segs = html_meta_cur.get("disjoint_verbatim_segments") or None
    aligned_raw_target, align_rep = align_r35_target_to_ocr(
        raw_rec["target"],
        pages_obj,
        disjoint_segments=disjoint_segs,
    )
    if align_rep.aligned_disjoint_segments:
        merged_segs = dict(disjoint_segs or {})
        merged_segs.update(align_rep.aligned_disjoint_segments)
        html_meta_cur["disjoint_verbatim_segments"] = merged_segs

    # Pre-canonicalization verbatim/non-Latin check so noisy scans or out-of-order disjoint spans reject cleanly at Gate-0.
    if require_gate0_clean:
        if align_rep.unaligned_paths and disjoint_segs:
            for up in align_rep.unaligned_paths:
                if up in disjoint_segs:
                    return None, f"gate0_miss:disjoint_unaligned:{up.split('[')[0]}"
        pre_fails = audit_r35_verbatim_and_contradictions(aligned_raw_target, pages_obj)
        if pre_fails:
            return None, f"gate0_miss:{pre_fails[0].split('[')[0]}"

    # Strict R35 Pydantic canonicalization (fails loudly on any schema contract violation).
    canonical_target = r35_task.canonicalize(aligned_raw_target)

    # Gate-0 exact post-OCR leaf survival check.
    if require_gate0_clean:
        probe_rec = {**raw_rec, "joinedRawText": canonical_joined, "target": canonical_target}
        g0 = _audit_gate0_r35(probe_rec)
        if g0["missed"]:
            first_path = g0["missed"][0][0].split("[")[0]
            return None, f"gate0_miss:{first_path}"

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
        "html_meta": html_meta_cur,
        "pages": raw_pages,
        "joinedRawText": canonical_joined,
        "joinedRawTextSha256": joined_sha256,
        "target": canonical_target,
    }
    return clean_rec, None


def _run_shard(
    spec: ShardSpec,
    *,
    train_python: str,
    ocr_python: str,
    device: str,
    n_workers: int,
    cpu_threads: int,
    cleanup_binaries: bool,
    preview_limit: int = 4,
    llm_linguistics: bool = False,
    llm_model: str = "openai/gpt-6-luna",
    llm_reasoning: str = "medium",
    llm_concurrency: int = 32,
    force_refresh: bool = False,
    pipeline_version: str = DEFAULT_PIPELINE_VERSION,
    jinja_pool_dir: Path | None = None,
    large_carrier_ratio: float = 0.0,
    large_carrier_pool_dir: Path | None = None,
    large_carrier_brand_swap_prob: float = 0.15,
) -> Path:
    """Execute or resume one disjoint Flow-generate + GPU-OCR shard."""
    done_marker = spec.shard_dir / "shard_done.json"
    records_path = spec.shard_dir / "batch_records.jsonl"
    manifest_path = spec.shard_dir / "batch_manifest.json"
    eff_pool_dir = jinja_pool_dir or DEFAULT_JINJA_POOL_DIR
    jinja_tpl_count = len(list(eff_pool_dir.glob("*.html.j2"))) if eff_pool_dir.is_dir() else 0
    if (not force_refresh) and done_marker.is_file() and records_path.is_file():
        meta = json.loads(done_marker.read_text(encoding="utf-8"))
        llm_match = (
            bool(meta.get("llm_linguistics", False)) == bool(llm_linguistics)
            and (
                (not llm_linguistics)
                or (
                    str(meta.get("llm_model") or "") == llm_model
                    and str(meta.get("llm_reasoning") or "") == llm_reasoning
                    and str(meta.get("llm_prompt_version") or "") == LLM_PROMPT_VERSION
                )
            )
        )
        if (
            int(meta.get("n_docs", -1)) >= spec.n_docs
            and int(meta.get("base_seed", -1)) == spec.base_seed
            and str(meta.get("pipeline_version") or "") == pipeline_version
            and int(meta.get("jinja_template_count", -1)) == jinja_tpl_count
            and abs(float(meta.get("large_carrier_ratio", 0.0)) - float(large_carrier_ratio)) < 1e-6
            and llm_match
        ):
            print(
                f"  [RESUME] Skipping completed shard {spec.shard_dir.name} "
                f"(n_docs={spec.n_docs}, base_seed={spec.base_seed}, llm={llm_linguistics}, "
                f"ver={pipeline_version}, tpls={jinja_tpl_count})",
                flush=True,
            )
            return records_path

    spec.shard_dir.mkdir(parents=True, exist_ok=True)
    runner_script = REPO_ROOT / "scripts" / "run_pillar1_validation_batch.py"

    # Invalidate stale procedural manifest when upgrading an existing shard to LLM linguistics or force-refreshing
    need_generate = force_refresh or (not manifest_path.is_file())
    if (not need_generate) and llm_linguistics:
        man_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        man_llm = man_meta.get("llm_linguistics") or {}
        if (
            not man_llm
            or str(man_llm.get("model") or "") != llm_model
            or str(man_llm.get("reasoning_effort") or "") != llm_reasoning
            or str(man_llm.get("prompt_version") or "") != LLM_PROMPT_VERSION
            or int(man_meta.get("n_docs", -1)) != spec.n_docs
        ):
            need_generate = True

    if need_generate:
        for stale_sub in ("html", "pdf", "png", "ocr_tmp", "previews"):
            stale_dir = spec.shard_dir / stale_sub
            if stale_dir.is_dir():
                shutil.rmtree(stale_dir)
        t_gen = time.perf_counter()
        print(
            f"  [SHARD {spec.shard_dir.name}] Phase 1 generate: n_docs={spec.n_docs} "
            f"base_seed={spec.base_seed} llm={llm_linguistics}({llm_model})",
            flush=True,
        )
        gen_cmd = [
            train_python,
            str(runner_script),
            "--phase",
            "generate",
            "--n-docs",
            str(spec.n_docs),
            "--base-seed",
            str(spec.base_seed),
            "--out-dir",
            str(spec.shard_dir),
        ]
        if jinja_pool_dir is not None:
            gen_cmd.extend(["--jinja-pool-dir", str(jinja_pool_dir)])
        if large_carrier_ratio > 0.0:
            gen_cmd.extend(
                [
                    "--large-carrier-ratio",
                    str(large_carrier_ratio),
                    "--large-carrier-brand-swap-prob",
                    str(large_carrier_brand_swap_prob),
                ]
            )
            if large_carrier_pool_dir is not None:
                gen_cmd.extend(["--large-carrier-pool-dir", str(large_carrier_pool_dir)])
        if llm_linguistics:
            gen_cmd.extend(
                [
                    "--llm-linguistics",
                    "--llm-model",
                    llm_model,
                    "--llm-reasoning",
                    llm_reasoning,
                    "--llm-concurrency",
                    str(llm_concurrency),
                ]
            )
        subprocess.run(gen_cmd, check=True)
        print(
            f"  [SHARD {spec.shard_dir.name}] Phase 1 done in {time.perf_counter() - t_gen:.1f}s",
            flush=True,
        )

    # Phase 2: Headless Chromium PDF -> rasterization -> GPU PP-OCRv6
    t_ocr = time.perf_counter()
    print(
        f"  [SHARD {spec.shard_dir.name}] Phase 2 OCR: device={device} workers={n_workers}",
        flush=True,
    )
    subprocess.run(
        [
            ocr_python,
            str(runner_script),
            "--phase",
            "ocr",
            "--out-dir",
            str(spec.shard_dir),
            "--device",
            device,
            "--n-workers",
            str(n_workers),
            "--cpu-threads",
            str(cpu_threads),
            "--preview-limit",
            str(preview_limit),
        ],
        check=True,
    )
    if not records_path.is_file():
        raise RuntimeError(
            f"Shard {spec.shard_dir.name} completed OCR without writing {records_path}"
        )

    if cleanup_binaries:
        for sub in ("pdf", "png", "ocr_tmp", "html"):
            target_sub = spec.shard_dir / sub
            if target_sub.is_dir():
                shutil.rmtree(target_sub)

    done_marker.write_text(
        json.dumps(
            {
                "pipeline_version": pipeline_version,
                "jinja_pool_dir": str(eff_pool_dir),
                "jinja_template_count": jinja_tpl_count,
                "large_carrier_ratio": float(large_carrier_ratio),
                "large_carrier_pool_dir": str(large_carrier_pool_dir) if large_carrier_pool_dir else None,
                "large_carrier_brand_swap_prob": float(large_carrier_brand_swap_prob),
                "split": spec.split,
                "shard_index": spec.shard_index,
                "n_docs": spec.n_docs,
                "base_seed": spec.base_seed,
                "llm_linguistics": bool(llm_linguistics),
                "llm_model": llm_model if llm_linguistics else None,
                "llm_reasoning": llm_reasoning if llm_linguistics else None,
                "llm_prompt_version": LLM_PROMPT_VERSION if llm_linguistics else None,
                "ocr_seconds": round(time.perf_counter() - t_ocr, 1),
                "records_sha256": _sha256_file(records_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return records_path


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
    split: str,
    target_clean: int,
    shard_size: int,
    oversample_factor: float,
    base_seed_start: int,
    shards_root: Path,
    r35_task: TrainingTask,
    global_seen_doc_ids: set[str],
    global_seen_text_sha: set[str],
    global_seen_bl_numbers: set[str],
    train_python: str,
    ocr_python: str,
    device: str,
    n_workers: int,
    cpu_threads: int,
    cleanup_binaries: bool,
    llm_linguistics: bool = False,
    llm_model: str = "openai/gpt-6-luna",
    llm_reasoning: str = "medium",
    llm_concurrency: int = 32,
    pipeline_version: str = DEFAULT_PIPELINE_VERSION,
    jinja_pool_dir: Path | None = None,
    large_carrier_ratio: float = 0.0,
    large_carrier_pool_dir: Path | None = None,
    large_carrier_brand_swap_prob: float = 0.15,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate/resume shards until `target_clean` 100%-Gate-0-clean unique R35 docs are ready."""
    if target_clean <= 0:
        return [], {"raw_generated": 0, "accepted": 0, "rejected": {}}

    clean_records: list[dict[str, Any]] = []
    reject_reasons: collections.Counter[str] = collections.Counter()
    raw_total = 0
    shard_idx = 0
    seed_stride = (
        100_000  # Each shard gets a strictly disjoint 100,000-seed block (doc_seed = base + i*17)
    )

    while len(clean_records) < target_clean:
        remaining = target_clean - len(clean_records)
        if remaining >= int(shard_size / max(oversample_factor, 1.0)) - 25:
            planned = shard_size
        else:
            planned = min(shard_size, max(64, math.ceil(remaining * oversample_factor)))
        spec = ShardSpec(
            split=split,
            shard_index=shard_idx,
            base_seed=base_seed_start + shard_idx * seed_stride,
            n_docs=planned,
            shard_dir=shards_root / f"{split}_shard_{shard_idx:02d}",
        )
        records_path = _run_shard(
            spec,
            train_python=train_python,
            ocr_python=ocr_python,
            device=device,
            n_workers=n_workers,
            cpu_threads=cpu_threads,
            cleanup_binaries=cleanup_binaries,
            llm_linguistics=llm_linguistics,
            llm_model=llm_model,
            llm_reasoning=llm_reasoning,
            llm_concurrency=llm_concurrency,
            pipeline_version=pipeline_version,
            jinja_pool_dir=jinja_pool_dir,
            large_carrier_ratio=large_carrier_ratio,
            large_carrier_pool_dir=large_carrier_pool_dir,
            large_carrier_brand_swap_prob=large_carrier_brand_swap_prob,
        )
        raw_rows = _load_jsonl(records_path)
        prov_tag = (
            f"pillar1_{pipeline_version}_llm_donor_free"
            if llm_linguistics
            else f"pillar1_{pipeline_version}_donor_free"
        )
        for raw_rec in raw_rows:
            raw_total += 1
            clean_rec, reason = _normalize_clean_r35_record(
                raw_rec,
                split=split,
                shard_name=spec.shard_dir.name,
                r35_task=r35_task,
                require_gate0_clean=True,
                provenance=prov_tag,
            )
            if clean_rec is None:
                reject_reasons[reason or "unknown"] += 1
                continue
            doc_id = clean_rec["documentId"]
            text_sha = clean_rec["joinedRawTextSha256"]
            bl_no = str(clean_rec["target"].get("billOfLadingNumber") or "").strip().upper()
            if doc_id in global_seen_doc_ids:
                reject_reasons["dup_document_id"] += 1
                continue
            if text_sha in global_seen_text_sha:
                reject_reasons["dup_text_sha256"] += 1
                continue
            if bl_no and bl_no in global_seen_bl_numbers:
                reject_reasons["dup_bl_number"] += 1
                continue
            global_seen_doc_ids.add(doc_id)
            global_seen_text_sha.add(text_sha)
            if bl_no:
                global_seen_bl_numbers.add(bl_no)
            clean_records.append(clean_rec)
            if len(clean_records) >= target_clean:
                break
        pct_acc = 100.0 * len(clean_records) / max(1, raw_total)
        print(
            f"  [COLLECT {split}] shard={shard_idx:02d} clean={len(clean_records)}/{target_clean} "
            f"(raw_seen={raw_total}, accept_rate={pct_acc:.1f}%)",
            flush=True,
        )
        shard_idx += 1

    stats = {
        "raw_generated": raw_total,
        "accepted": len(clean_records),
        "acceptance_rate": round(len(clean_records) / max(1, raw_total), 4),
        "shards_used": shard_idx,
        "base_seed_start": base_seed_start,
        "base_seed_end_exclusive": base_seed_start + shard_idx * seed_stride,
        "reject_reasons": dict(reject_reasons.most_common()),
    }
    return clean_records, stats


def _write_jsonl_and_hash(path: Path, records: list[dict[str, Any]]) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    return _sha256_file(path), len(records)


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
            require_gate0_clean=True,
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
    sft_path = out_dir / "sft-donor-free-train.jsonl"
    rl_path = out_dir / "rl-donor-free-train.jsonl"
    sft_sha, sft_n = _write_jsonl_and_hash(sft_path, sft_rows)
    rl_sha, rl_n = _write_jsonl_and_hash(rl_path, rl_rows)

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
    manifest_path = out_dir / "dataset-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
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
    llm_model: str,
    llm_reasoning: str,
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
    tags["provenance"] = (
        f"100pct-donor-free-{pipeline_version}-{llm_model.replace('/', '-')}-{llm_reasoning}"
    )
    tags["jinja_templates_validated"] = str(jinja_tpl_count)
    tags["max_page_tokens"] = "6140"
    tags["sft_train_records"] = str(sft_n)
    # Fail loudly if the emitted YAML violates any TrainingConfig contract!
    TrainingConfig.model_validate(base_cfg)
    config_out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# R36 Flagship SFT Config (100% Donor-Free Flow-Compiled Jinja2 Pool + Coupled LLM Linguistics)\n"
        f"# Auto-emitted & schema-validated by build_r35_donor_free_dataset.py ({pipeline_version}, "
        f"{jinja_tpl_count} validated templates, max_page_tokens=6140 matching live serving).\n"
    )
    config_out_path.write_text(
        header + yaml.safe_dump(base_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return config_out_path


def run_production_build(args: argparse.Namespace) -> Path:
    r35_task = get_training_task(R35_TASK_NAME)
    val_rows, val_sha, val_text_shas = _load_and_verify_validation(args.validation_path, r35_task)
    extra_val_paths = args.extra_validation_paths
    if extra_val_paths is None:
        extra_val_paths = (
            [DEFAULT_EXT_VAL_PATH]
            if DEFAULT_EXT_VAL_PATH.is_file() and DEFAULT_EXT_VAL_PATH != args.validation_path
            else []
        )
    extra_val_rows: list[dict[str, Any]] = []
    for evp in extra_val_paths:
        if evp.is_file() and evp != args.validation_path:
            ev_rows, _, ev_shas = _load_and_verify_validation(evp, r35_task)
            extra_val_rows.extend(ev_rows)
            val_text_shas.update(ev_shas)
    all_val_rows = val_rows + extra_val_rows

    # Disjointness invariant: SFT seeds in [sft_base_seed, rl_base_seed), RL in [rl_base_seed, inf).
    if args.rl_base_seed <= args.sft_base_seed + 5_000_000:
        raise ValueError(
            "rl_base_seed must be at least 5,000,000 above sft_base_seed for disjoint seed blocks"
        )

    out_dir: Path = args.out_dir
    shards_root: Path = args.shards_dir or (out_dir / "_shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_root.mkdir(parents=True, exist_ok=True)

    seen_doc_ids: set[str] = {str(r["documentId"]) for r in all_val_rows}
    seen_text_sha: set[str] = set(val_text_shas)
    seen_bl_numbers: set[str] = {
        str((r.get("target") or {}).get("billOfLadingNumber") or "").strip().upper()
        for r in all_val_rows
        if (r.get("target") or {}).get("billOfLadingNumber")
    }

    if args.only_shard_index is not None:
        idx_s = int(args.only_shard_index)
        split_s = str(args.only_shard_split)
        base_start = args.sft_base_seed if split_s == "sft_train" else args.rl_base_seed
        spec = ShardSpec(
            split=split_s,
            shard_index=idx_s,
            base_seed=base_start + idx_s * 100_000,
            n_docs=int(args.shard_size),
            shard_dir=shards_root / f"{split_s}_shard_{idx_s:02d}",
        )
        records_path = _run_shard(
            spec,
            train_python=args.train_python,
            ocr_python=args.ocr_python,
            device=args.device,
            n_workers=args.n_workers,
            cpu_threads=args.cpu_threads,
            cleanup_binaries=args.cleanup_shard_binaries,
            preview_limit=int(args.preview_limit),
            llm_linguistics=bool(args.llm_linguistics),
            llm_model=str(args.llm_model),
            llm_reasoning=str(args.llm_reasoning),
            llm_concurrency=int(args.llm_concurrency),
            force_refresh=bool(args.force_refresh_shard),
            pipeline_version=str(args.pipeline_version),
            jinja_pool_dir=args.jinja_pool_dir,
            large_carrier_ratio=float(args.large_carrier_ratio),
            large_carrier_pool_dir=args.large_carrier_pool_dir,
            large_carrier_brand_swap_prob=float(args.large_carrier_brand_swap_prob),
        )
        print(f"[SINGLE SHARD COMPLETE] {spec.shard_dir.name} -> {records_path}", flush=True)
        return records_path

    print(
        f"[BUILD R35 DONOR-FREE] SFT target={args.sft_clean_target} | "
        f"RL target={args.rl_clean_target} | shard_size={args.shard_size} | "
        f"oversample={args.oversample_factor:.2f}",
        flush=True,
    )
    sft_rows, sft_stats = _collect_split_from_shards(
        split="sft_train",
        target_clean=args.sft_clean_target,
        shard_size=args.shard_size,
        oversample_factor=args.oversample_factor,
        base_seed_start=args.sft_base_seed,
        shards_root=shards_root,
        r35_task=r35_task,
        global_seen_doc_ids=seen_doc_ids,
        global_seen_text_sha=seen_text_sha,
        global_seen_bl_numbers=seen_bl_numbers,
        train_python=args.train_python,
        ocr_python=args.ocr_python,
        device=args.device,
        n_workers=args.n_workers,
        cpu_threads=args.cpu_threads,
        cleanup_binaries=args.cleanup_shard_binaries,
        llm_linguistics=bool(args.llm_linguistics),
        llm_model=str(args.llm_model),
        llm_reasoning=str(args.llm_reasoning),
        llm_concurrency=int(args.llm_concurrency),
        pipeline_version=str(args.pipeline_version),
        jinja_pool_dir=args.jinja_pool_dir,
    )
    rl_rows, rl_stats = _collect_split_from_shards(
        split="rl_train",
        target_clean=args.rl_clean_target,
        shard_size=args.shard_size,
        oversample_factor=args.oversample_factor,
        base_seed_start=args.rl_base_seed,
        shards_root=shards_root,
        r35_task=r35_task,
        global_seen_doc_ids=seen_doc_ids,
        global_seen_text_sha=seen_text_sha,
        global_seen_bl_numbers=seen_bl_numbers,
        train_python=args.train_python,
        ocr_python=args.ocr_python,
        device=args.device,
        n_workers=args.n_workers,
        cpu_threads=args.cpu_threads,
        cleanup_binaries=args.cleanup_shard_binaries,
        llm_linguistics=bool(args.llm_linguistics),
        llm_model=str(args.llm_model),
        llm_reasoning=str(args.llm_reasoning),
        llm_concurrency=int(args.llm_concurrency),
        pipeline_version=str(args.pipeline_version),
        jinja_pool_dir=args.jinja_pool_dir,
    )

    sft_path = out_dir / "sft-donor-free-train.jsonl"
    sft_sha, sft_n = _write_jsonl_and_hash(sft_path, sft_rows)
    files_meta: dict[str, Any] = {
        "sft_train": {"path": str(sft_path), "sha256": sft_sha, "records": sft_n},
        "validation": {
            "path": str(args.validation_path),
            "sha256": val_sha,
            "records": len(val_rows),
        },
    }
    summaries_meta: dict[str, Any] = {"sft_train": _summarize_split(sft_rows)}
    collection_meta: dict[str, Any] = {"sft_train": sft_stats}
    rl_msg = "RL=skipped(0)"
    if args.rl_clean_target > 0:
        rl_path = out_dir / "rl-donor-free-train.jsonl"
        rl_sha, rl_n = _write_jsonl_and_hash(rl_path, rl_rows)
        files_meta["rl_train"] = {"path": str(rl_path), "sha256": rl_sha, "records": rl_n}
        summaries_meta["rl_train"] = _summarize_split(rl_rows)
        collection_meta["rl_train"] = rl_stats
        rl_msg = f"RL={rl_n} ({rl_sha})"

    eff_pool_dir = args.jinja_pool_dir or DEFAULT_JINJA_POOL_DIR
    jinja_tpl_count = len(list(eff_pool_dir.glob("*.html.j2"))) if eff_pool_dir.is_dir() else 0
    manifest = {
        "schema_version": 1,
        "mode": "production_sharded",
        "pipeline_version": str(args.pipeline_version),
        "jinja_pool_dir": str(eff_pool_dir),
        "jinja_template_count": jinja_tpl_count,
        "validation_exclusion_docs": len(all_val_rows),
        "task": R35_TASK_NAME,
        "provenance": (
            f"100pct_donor_free_pillar1_{args.pipeline_version}_llm ({args.llm_model}, {LLM_PROMPT_VERSION})"
            if args.llm_linguistics
            else f"100pct_donor_free_pillar1_{args.pipeline_version}"
        ),
        "collection_stats": collection_meta,
        "files": files_meta,
        "summaries": summaries_meta,
    }
    manifest_path = out_dir / "dataset-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.emit_sft_config is not None:
        cfg_p = _emit_r36_sft_config(
            config_out_path=args.emit_sft_config,
            sft_path=sft_path,
            sft_sha=sft_sha,
            sft_n=sft_n,
            val_path=args.validation_path,
            val_sha=val_sha,
            val_n=len(val_rows),
            pipeline_version=str(args.pipeline_version),
            llm_model=str(args.llm_model),
            llm_reasoning=str(args.llm_reasoning),
            jinja_tpl_count=jinja_tpl_count,
        )
        print(f"[SFT CONFIG EMITTED & VALIDATED] -> {cfg_p}", flush=True)
    print(
        f"[BUILD COMPLETE] SFT={sft_n} ({sft_sha}) | {rl_msg} | "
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
        help="Extra real validation JSONL files excluded from training (defaults to Val-Ext-89 if present).",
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
    parser.add_argument("--force-refresh-shard", action="store_true")
    args = parser.parse_args()

    if args.dry_run_from_pilot is not None:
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
