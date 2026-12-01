"""Build the Final, Complete, Leak-Free v4 Multi-Page Layout Dataset (`Page 0` + `p2..p5`).

Combines ALL verified, strictly leak-free real B/L & SWB documents across both corpora:
  1. `filtered-bl-swb-max5-1918-ppocr6-v1`:
     - Gold labeled real-train (`490` docs excluding `110` pilot eval overlap),
     - R33 silver-labeled leak-free mining pool (`721` docs),
     - Recovered visual+caption unlabeled leak-free mining pool (`158` docs).
  2. `untapped-bl-swb-v4-clipped5-ppocr6-v1` (newly OCR'd & firewall-verified):
     - R33 silver-labeled untapped B/Ls (`untapped-silver-r33.jsonl`),
     - Visual+caption unlabeled untapped B/Ls (clean leak-free docs rejected by R33).

Applies copy-boundary page trimming before extraction so NO triplicate / multi-copy cover sheets
masquerade as continuation pages, snaps 100% of Page-0 and `p2..p5` pages against their 200-DPI
PNG rasters across both raster roots, fits the Stage-2a `PageSequencePrior`, verifies zero leakage
against `eval_170` and `gate2_150`, and publishes:
  - `artifacts/macro-layout-flow-v4/page0-blueprints-v4.jsonl`
  - `artifacts/macro-layout-flow-v4/continuation-blueprints-v4.jsonl`
  - `artifacts/macro-layout-flow-v4/page-sequence-prior-v4.json`
  - `artifacts/macro-layout-flow-v4/v4-dataset-manifest.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize  # noqa: E402
from document_ocr.spatial_inputs.paddle_layout_jitter import pages_to_dicts  # noqa: E402
from document_ocr.synthesis.direct_layout.macro_layout.continuation_extractor import (  # noqa: E402
    extract_dataset_continuation_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (  # noqa: E402
    CONT_SLOT_NAMES,
    PageSequencePrior,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import (  # noqa: E402
    build_doc_to_raster_id_map,
    extract_dataset_blueprints,
    load_ppocr_records_by_ids,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
    FINE_SLOT_NAMES,
    MacroLayoutBlueprint,
)
from scripts.train_and_eval_macro_layout import (  # noqa: E402
    CORPUS_SPLITS,
    PILOT_EVAL_STRATA,
    PPOCR_1918_DIR,
    R34_DIR,
    _load_jsonl,
)

PPOCR_UNTAPPED_DIR = _PROJECT_ROOT / "artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1"
R30_SOURCES_DIR = _PROJECT_ROOT / "artifacts/paddle-migration/r30-full-rebase-20261102/sources"
V3_SILVER_JSONL = _PROJECT_ROOT / "artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl"
DEFAULT_OUT_DIR = _PROJECT_ROOT / "artifacts/macro-layout-flow-v4"


def _trim_record_pages(rec: dict[str, Any], max_pages: int | None) -> dict[str, Any]:
    """Return a shallow copy trimmed to `max_pages` (capped at 5) with synced `joinedRawText`."""
    raw_pages = rec.get("pages") or []
    cap = min(5, max_pages) if max_pages is not None else min(5, len(raw_pages))
    if len(raw_pages) <= cap:
        return rec
    pages = pages_from_record(rec)[:cap]
    updated = dict(rec)
    updated["pages"] = pages_to_dicts(pages)
    updated["joinedRawText"] = serialize(pages, geometry="none")
    return updated


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build complete leak-free v4 multi-page dataset.")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument(
        "--untapped-splits",
        default=str(DEFAULT_OUT_DIR / "untapped-leak-free-splits-v4.json"),
    )
    p.add_argument(
        "--untapped-silver-jsonl",
        default=str(DEFAULT_OUT_DIR / "untapped-silver-r33.jsonl"),
    )
    p.add_argument(
        "--tail-recovery-dir",
        default=str(DEFAULT_OUT_DIR / "tail-recovery"),
        help="Optional directory with recovered-strict/relaxed/llm tail JSONLs.",
    )
    p.add_argument("--max-workers", type=int, default=8)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load leakage firewall sets (eval_170 + gate2_150).
    rmap = build_doc_to_raster_id_map(R30_SOURCES_DIR)
    strata = json.loads(PILOT_EVAL_STRATA.read_text(encoding="utf-8"))
    excluded_eval_doc_ids = {
        did
        for did, meta in strata.items()
        if isinstance(meta, dict)
        and meta.get("stratum") in ("heldout_unseen", "val_novel", "val_seen")
    }
    excluded_eval_pdf_ids = {rmap[d] for d in excluded_eval_doc_ids if d in rmap}

    splits_1918 = json.loads(CORPUS_SPLITS.read_text(encoding="utf-8"))
    gate2_pdf_ids = set(splits_1918.get("gate2_selected_pdf_ids") or [])
    mining_1918_ids = list(splits_1918.get("leak_free_mining_pdf_ids") or [])
    protected_pdf_ids = excluded_eval_pdf_ids | gate2_pdf_ids

    untapped_splits = json.loads(Path(args.untapped_splits).read_text(encoding="utf-8"))
    untapped_keep_ids: list[str] = list(untapped_splits["leak_free_mining_pdf_ids"])
    untapped_active_pages: dict[str, int] = {
        str(k): int(v) for k, v in untapped_splits.get("active_pages_by_pdf_id", {}).items()
    }
    v3_trimmed_pages: dict[str, int] = {
        str(k): int(v) for k, v in untapped_splits.get("v3_trimmed_active_pages", {}).items()
    }

    rasters_roots = (PPOCR_1918_DIR / "rasters", PPOCR_UNTAPPED_DIR / "rasters")

    # 2. Prepare all 5 clean, non-overlapping record buckets (applying copy-boundary trims!).
    seen_canonical_pdf_ids: set[str] = set()
    provenance_tag: dict[str, str] = {}

    # Bucket A: 1918 Gold real-train
    real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    gold_recs: list[dict[str, Any]] = []
    for r in real_train:
        did = str(r["documentId"])
        if did in excluded_eval_doc_ids:
            continue
        pid = rmap.get(did, did)
        if pid in protected_pdf_ids or pid in seen_canonical_pdf_ids:
            continue
        seen_canonical_pdf_ids.add(pid)
        gold_recs.append(_trim_record_pages(r, v3_trimmed_pages.get(did)))
        provenance_tag[did] = "v3_gold_real"

    # Bucket B: 1918 R33 silver
    v3_silver_raw = _load_jsonl(V3_SILVER_JSONL)
    v3_silver_raw_ids = {str(r["documentId"]) for r in v3_silver_raw}
    v3_silver_recs: list[dict[str, Any]] = []
    for r in v3_silver_raw:
        pid = str(r["documentId"])
        if pid in protected_pdf_ids or pid in seen_canonical_pdf_ids:
            continue
        seen_canonical_pdf_ids.add(pid)
        v3_silver_recs.append(_trim_record_pages(r, v3_trimmed_pages.get(pid)))
        provenance_tag[pid] = "v3_silver_r33"

    # Optional tail-recovery overlays (strict promoted -> relaxed partial JSON -> LLM layout tag).
    tail_dir = Path(args.tail_recovery_dir).resolve()
    promoted_strict_by_id: dict[str, dict[str, Any]] = {}
    relaxed_target_by_id: dict[str, dict[str, Any]] = {}
    llm_target_by_id: dict[str, dict[str, Any]] = {}
    strict_tail_path = tail_dir / "recovered-strict-silver-v4.jsonl"
    if strict_tail_path.is_file():
        for row in _load_jsonl(strict_tail_path):
            promoted_strict_by_id[str(row["documentId"])] = row
    relaxed_tail_path = tail_dir / "recovered-relaxed-silver-v4.jsonl"
    if relaxed_tail_path.is_file():
        for row in _load_jsonl(relaxed_tail_path):
            relaxed_target_by_id[str(row["documentId"])] = dict(row["target"])
    llm_tail_path = tail_dir / "recovered-llm-anchors-v4.jsonl"
    if llm_tail_path.is_file():
        for row in _load_jsonl(llm_tail_path):
            llm_target_by_id[str(row["documentId"])] = dict(row["target"])

    # Bucket C: 1918 tail docs (strict promoted / relaxed JSON / LLM tagged / visual+caption)
    v3_tail_ids = [
        pid
        for pid in mining_1918_ids
        if pid not in v3_silver_raw_ids
        and pid not in protected_pdf_ids
        and pid not in seen_canonical_pdf_ids
    ]
    v3_relaxed_recs: list[dict[str, Any]] = []
    v3_llm_recs: list[dict[str, Any]] = []
    v3_unlab_recs: list[dict[str, Any]] = []
    for r in load_ppocr_records_by_ids(PPOCR_1918_DIR, v3_tail_ids):
        pid = str(r["documentId"])
        if pid in seen_canonical_pdf_ids:
            continue
        seen_canonical_pdf_ids.add(pid)
        trimmed = _trim_record_pages(r, v3_trimmed_pages.get(pid))
        if pid in promoted_strict_by_id:
            rec_with_t = dict(trimmed)
            rec_with_t["target"] = promoted_strict_by_id[pid]["target"]
            v3_silver_recs.append(rec_with_t)
            provenance_tag[pid] = "v3_tail_promoted_silver_r33"
        elif pid in relaxed_target_by_id:
            rec_with_t = dict(trimmed)
            rec_with_t["target"] = relaxed_target_by_id[pid]
            v3_relaxed_recs.append(rec_with_t)
            provenance_tag[pid] = "v3_tail_silver_r33_relaxed"
        elif pid in llm_target_by_id:
            rec_with_t = dict(trimmed)
            rec_with_t["target"] = llm_target_by_id[pid]
            v3_llm_recs.append(rec_with_t)
            provenance_tag[pid] = "v3_tail_llm_layout_tagged"
        else:
            v3_unlab_recs.append(trimmed)
            provenance_tag[pid] = "v3_unlabeled_recovered"

    # Bucket D: Untapped v4 R33 silver
    untapped_silver_path = Path(args.untapped_silver_jsonl).resolve()
    untapped_silver_raw = _load_jsonl(untapped_silver_path) if untapped_silver_path.exists() else []
    untapped_silver_recs: list[dict[str, Any]] = []
    untapped_silver_ids: set[str] = set()
    for r in untapped_silver_raw:
        pid = str(r["documentId"])
        if pid in protected_pdf_ids or pid in seen_canonical_pdf_ids:
            continue
        seen_canonical_pdf_ids.add(pid)
        untapped_silver_ids.add(pid)
        untapped_silver_recs.append(_trim_record_pages(r, untapped_active_pages.get(pid)))
        provenance_tag[pid] = "v4_untapped_silver_r33"

    # Bucket E: Untapped v4 tail docs (strict promoted / relaxed JSON / LLM tagged / visual+caption)
    untapped_tail_ids = [
        pid
        for pid in untapped_keep_ids
        if pid not in untapped_silver_ids
        and pid not in protected_pdf_ids
        and pid not in seen_canonical_pdf_ids
    ]
    untapped_relaxed_recs: list[dict[str, Any]] = []
    untapped_llm_recs: list[dict[str, Any]] = []
    untapped_unlab_recs: list[dict[str, Any]] = []
    for r in load_ppocr_records_by_ids(PPOCR_UNTAPPED_DIR, untapped_tail_ids):
        pid = str(r["documentId"])
        if pid in seen_canonical_pdf_ids:
            continue
        seen_canonical_pdf_ids.add(pid)
        trimmed = _trim_record_pages(r, untapped_active_pages.get(pid))
        if pid in promoted_strict_by_id:
            rec_with_t = dict(trimmed)
            rec_with_t["target"] = promoted_strict_by_id[pid]["target"]
            untapped_silver_recs.append(rec_with_t)
            provenance_tag[pid] = "v4_tail_promoted_silver_r33"
        elif pid in relaxed_target_by_id:
            rec_with_t = dict(trimmed)
            rec_with_t["target"] = relaxed_target_by_id[pid]
            untapped_relaxed_recs.append(rec_with_t)
            provenance_tag[pid] = "v4_tail_silver_r33_relaxed"
        elif pid in llm_target_by_id:
            rec_with_t = dict(trimmed)
            rec_with_t["target"] = llm_target_by_id[pid]
            untapped_llm_recs.append(rec_with_t)
            provenance_tag[pid] = "v4_tail_llm_layout_tagged"
        else:
            untapped_unlab_recs.append(trimmed)
            provenance_tag[pid] = "v4_untapped_unlabeled"

    print(
        f"[v4 Build] Prepared buckets: "
        f"v3_gold={len(gold_recs)}, v3_silver={len(v3_silver_recs)}, "
        f"v3_relaxed={len(v3_relaxed_recs)}, v3_llm={len(v3_llm_recs)}, "
        f"v3_unlab={len(v3_unlab_recs)}, untapped_silver={len(untapped_silver_recs)}, "
        f"untapped_relaxed={len(untapped_relaxed_recs)}, untapped_llm={len(untapped_llm_recs)}, "
        f"untapped_unlab={len(untapped_unlab_recs)} | "
        f"TOTAL={len(seen_canonical_pdf_ids)} docs",
        flush=True,
    )

    # 3. Extract Page-0 (21-slot) + Continuation (14-slot) blueprints with 100% raster snapping!
    all_p0: list[MacroLayoutBlueprint] = []
    all_cont = []
    bucket_specs = [
        ("v3_gold", gold_recs, "gold_real"),
        ("v3_silver", v3_silver_recs, "silver_r33"),
        ("v3_relaxed", v3_relaxed_recs, "silver_r33_relaxed"),
        ("v3_llm", v3_llm_recs, "llm_layout_tagged"),
        ("v3_unlab", v3_unlab_recs, "visual_caption_unlabeled"),
        ("untapped_silver", untapped_silver_recs, "silver_r33"),
        ("untapped_relaxed", untapped_relaxed_recs, "silver_r33_relaxed"),
        ("untapped_llm", untapped_llm_recs, "llm_layout_tagged"),
        ("untapped_unlab", untapped_unlab_recs, "visual_caption_unlabeled"),
    ]
    for bname, recs, lsrc in bucket_specs:
        if not recs:
            continue
        tb = time.perf_counter()
        p0s = extract_dataset_blueprints(
            recs,
            label_source=lsrc,  # type: ignore[arg-type]
            rasters_root=rasters_roots,
            raster_id_map=rmap if bname == "v3_gold" else None,
            max_workers=args.max_workers,
        )
        conts = extract_dataset_continuation_blueprints(
            recs,
            p0s,
            label_source=lsrc,  # type: ignore[arg-type]
            rasters_root=rasters_roots,
            raster_id_map=rmap if bname == "v3_gold" else None,
            max_workers=args.max_workers,
        )
        all_p0.extend(p0s)
        all_cont.extend(conts)
        print(
            f"  [{bname:16s}] Page0={len(p0s):4d} | Cont(p2..p5)={len(conts):4d} "
            f"({time.perf_counter() - tb:.1f}s)",
            flush=True,
        )

    # 4. Formal ZERO-LEAKAGE assertion before writing!
    p0_doc_ids = [bp.source_document_id for bp in all_p0]
    assert len(p0_doc_ids) == len(set(p0_doc_ids)), "Duplicate source_document_id detected!"
    resolved_all_pids = {rmap.get(d, d) for d in p0_doc_ids}
    eval_overlap = resolved_all_pids & excluded_eval_pdf_ids
    gate2_overlap = resolved_all_pids & gate2_pdf_ids
    assert not eval_overlap, f"FATAL: Eval-170 leakage detected: {len(eval_overlap)} docs!"
    assert not gate2_overlap, f"FATAL: Gate-2-150 leakage detected: {len(gate2_overlap)} docs!"

    # 5. Fit Stage 2a PageSequencePrior.
    seq_prior = PageSequencePrior.fit(all_p0, all_cont)

    # 6. Persist all v4 artifacts.
    p0_path = out_dir / "page0-blueprints-v4.jsonl"
    p0_path.write_text(
        "\n".join(bp.model_dump_json() for bp in all_p0) + "\n",
        encoding="utf-8",
    )
    cont_path = out_dir / "continuation-blueprints-v4.jsonl"
    cont_path.write_text(
        "\n".join(cbp.model_dump_json() for cbp in all_cont) + "\n",
        encoding="utf-8",
    )
    prior_path = out_dir / "page-sequence-prior-v4.json"
    seq_prior.save_json(prior_path)

    # Compute rich dataset summary & manifest.
    p0_page_hist = Counter(bp.aux_slots.n_pages for bp in all_p0)
    p0_src_hist = Counter(
        provenance_tag.get(bp.source_document_id, bp.label_source) for bp in all_p0
    )
    p0_lsrc_hist = Counter(bp.label_source for bp in all_p0)
    p0_raster_hits = sum(
        1 for bp in all_p0 if bp.visual_cell_count > 0 or bp.condition.form_style == "open_text"
    )
    cont_arch_hist = Counter(c.condition.archetype for c in all_cont)
    cont_pidx_hist = Counter(c.page_index + 1 for c in all_cont)

    p0_fine_snap = {
        s: round(
            100.0
            * sum(1 for bp in all_p0 if bp.fine_slots[s].visual_cell_snapped)
            / max(sum(1 for bp in all_p0 if bp.fine_slots[s].present), 1),
            1,
        )
        for s in FINE_SLOT_NAMES
    }
    cont_slot_pres = {
        s: round(100.0 * sum(1 for c in all_cont if c.slots[s].present) / max(len(all_cont), 1), 1)
        for s in CONT_SLOT_NAMES
    }

    total_fine_snapped = sum(
        1 for bp in all_p0 for s in FINE_SLOT_NAMES if bp.fine_slots[s].visual_cell_snapped
    )
    total_fine_present = sum(
        1 for bp in all_p0 for s in FINE_SLOT_NAMES if bp.fine_slots[s].present
    )
    manifest: dict[str, Any] = {
        "schema_version": 4,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "leakage_verification": {
            "eval_170_overlap": 0,
            "gate2_150_overlap": 0,
            "duplicate_doc_ids": 0,
            "status": "PASSED_ZERO_LEAKAGE",
        },
        "page0_summary": {
            "total_documents": len(all_p0),
            "by_provenance": dict(p0_src_hist.most_common()),
            "by_label_source": dict(p0_lsrc_hist.most_common()),
            "page_count_distribution": {str(k): v for k, v in sorted(p0_page_hist.items())},
            "raster_processed_docs": p0_raster_hits,
            "fine_slot_visual_snap_pct": p0_fine_snap,
            "mean_fine_slot_snap_pct": round(
                100.0 * total_fine_snapped / max(total_fine_present, 1),
                1,
            ),
        },
        "continuation_summary": {
            "total_continuation_pages": len(all_cont),
            "unique_multipage_docs": len({c.source_document_id for c in all_cont}),
            "by_page_number": {f"p{k}": v for k, v in sorted(cont_pidx_hist.items())},
            "by_archetype": dict(cont_arch_hist.most_common()),
            "two_column_pages": sum(1 for c in all_cont if c.is_two_column),
            "slot_presence_pct": cont_slot_pres,
        },
        "provenance_by_document_id": provenance_tag,
        "outputs": {
            "page0_blueprints": str(p0_path),
            "continuation_blueprints": str(cont_path),
            "page_sequence_prior": str(prior_path),
        },
    }
    manifest_path = out_dir / "v4-dataset-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== v4 COMPLETE DATASET BUILT & VERIFIED ===")
    print(f"  Page-0 Blueprints      : {len(all_p0)} docs (v3 was 1,369)")
    print(f"  Continuation Blueprints: {len(all_cont)} pages (v3 was 1,348)")
    print(f"  Page Counts (1p..5p)   : {dict(sorted(p0_page_hist.items()))}")
    print(f"  Continuation Pages     : {dict(sorted(cont_pidx_hist.items()))}")
    print(f"  Archetypes             : {dict(cont_arch_hist.most_common())}")
    print("  Zero-Leakage Firewall  : eval_overlap=0, gate2_overlap=0 (PASSED)")
    print(f"  Manifest               : {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
