"""GPU Inference-Only Silver Labeling for Leak-Free Real Mining Pools (Track 3).

Runs a finished R33/R34 PEFT adapter (deterministic greedy decoding) over leak-free
unlabeled real B/Ls listed in a splits JSON (`leak_free_mining_pdf_ids`), optionally
honoring per-document `active_pages_by_pdf_id` duplicate-copy page trims, reading
PaddleOCRv6 page JSONs directly from disk, applying exact `PageBudget(6144)`, validating
each prediction strictly against `BillOfLadingR33DirectTarget`, and writing resumable
silver-labeled records (plus optional raw rejected diagnostics).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.hashing import canonical_json_bytes, sha256_bytes  # noqa: E402
from document_ocr.label_schemas.bill_of_lading_r33 import (  # noqa: E402
    BillOfLadingR33DirectTarget,
)
from document_ocr.spatial_inputs.paddle import (  # noqa: E402
    PaddlePage,
    PaddleRegion,
    serialize,
    serialize_pages,
    validate,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import pages_to_dicts  # noqa: E402
from document_ocr.spatial_inputs.page_budget import PageBudget  # noqa: E402
from document_ocr.synthesis.direct_layout.blueprint import (  # noqa: E402
    verify_target_grounding,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order  # noqa: E402
from document_ocr.training.t5gemma2_inference import (  # noqa: E402
    DEFAULT_MAX_BATCH_TOKENS,
    build_repetition_loop_stopping_criteria,
    configure_cuda_allocator_for_inference,
    load_merged_t5gemma2_for_inference,
    plan_token_budget_batches,
)

# Must execute before PyTorch initializes its CUDA caching allocator.
_CUDA_ALLOCATOR_CONF = configure_cuda_allocator_for_inference()

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import StoppingCriteriaList  # noqa: E402


def _load_doc_from_ppocr_dir(
    doc_id: str,
    pages_root: Path,
    *,
    active_pages: int | None = None,
) -> tuple[list[PaddlePage], str, int]:
    """Load and reading-order PaddleOCR page JSONs for one document.

    When `active_pages` is specified (from `active_pages_by_pdf_id`), only the leading
    `active_pages` pages are loaded so duplicate copy scans are excluded before encoding.
    Returns `(pages, raw_text, trimmed_page_count)`.
    """
    doc_dir = pages_root / doc_id
    if not doc_dir.is_dir():
        raise FileNotFoundError(f"Missing PaddleOCR page directory for {doc_id}: {doc_dir}")
    page_files = sorted(doc_dir.glob("*.json"))
    if not page_files:
        raise ValueError(f"No page JSON files found in {doc_dir}")
    trimmed_pages = 0
    if active_pages is not None:
        if isinstance(active_pages, bool) or active_pages < 1 or active_pages > len(page_files):
            raise ValueError(
                f"Invalid active_pages={active_pages!r} for {doc_id} "
                f"(available pages={len(page_files)})"
            )
        trimmed_pages = len(page_files) - active_pages
        page_files = page_files[:active_pages]

    pages: list[PaddlePage] = []
    for p_idx, pfile in enumerate(page_files):
        payload = json.loads(pfile.read_text(encoding="utf-8"))
        res = payload["result"]
        pw, ph = float(res["width"]), float(res["height"])
        raw_regions: list[PaddleRegion] = []
        for idx, line in enumerate(res.get("lines") or []):
            txt = str(line.get("text") or "").strip()
            bbox = line.get("bbox")
            if not txt or not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            x1 = max(0.0, min(pw - 1.0, x1))
            y1 = max(0.0, min(ph - 1.0, y1))
            x2 = max(x1 + 1.0, min(pw, x2))
            y2 = max(y1 + 1.0, min(ph, y2))
            raw_regions.append(PaddleRegion(idx, txt, (x1, y1, x2, y2)))
        ordered = rectangle_order(raw_regions)
        pages.append(PaddlePage(p_idx, pw, ph, tuple(ordered)))

    validate(pages)
    raw_text = serialize(pages, geometry="none")
    return pages, raw_text, trimmed_pages


def _load_fast_tokenizer(adapter_dir: Path) -> Tokenizer:
    candidates = [
        adapter_dir / "tokenizer.json",
        Path.home()
        / ".cache/huggingface/hub/models--google--t5gemma-2-270m-270m"
        / "snapshots/7c38f16641f455ef0685b18431faf1b17722d5a1/tokenizer.json",
    ]
    for path in candidates:
        if path.exists():
            tok = Tokenizer.from_file(str(path))
            tok.no_truncation()
            tok.no_padding()
            return tok
    raise FileNotFoundError(f"Could not locate tokenizer.json in {candidates}")


def _extract_active_pages_map(splits: Mapping[str, Any]) -> dict[str, int]:
    """Parse optional `active_pages_by_pdf_id` from a splits manifest with strict validation."""
    raw_map = splits.get("active_pages_by_pdf_id")
    if raw_map is None:
        return {}
    if not isinstance(raw_map, Mapping):
        raise TypeError("splits['active_pages_by_pdf_id'] must be a mapping when present")
    result: dict[str, int] = {}
    for doc_id, count in raw_map.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(
                f"active_pages_by_pdf_id[{doc_id!r}] must be a positive int, got {count!r}"
            )
        result[str(doc_id)] = count
    return result


def _write_rejected_record(
    rej_fh: Any,
    *,
    doc_id: str,
    reason: str,
    hit_loop: bool,
    encoder_tokens: int,
    raw_prediction: str,
    parsed_obj: dict[str, Any] | None = None,
    detail: str = "",
) -> None:
    if rej_fh is None:
        return
    rej_fh.write(
        json.dumps(
            {
                "documentId": doc_id,
                "reason": reason,
                "detail": detail,
                "loopDetected": hit_loop,
                "encoderTokens": encoder_tokens,
                "parsedJson": parsed_obj,
                "rawPrediction": raw_prediction,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run R33 silver inference on a leak-free mining pool.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--adapter-dir", required=True)
    p.add_argument(
        "--splits-json",
        default=str(
            _PROJECT_ROOT / "data/curated/staging/macro-layout-pilot-v1/corpus-splits.json"
        ),
    )
    p.add_argument(
        "--ppocr-dir",
        default=str(_PROJECT_ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1"),
    )
    p.add_argument("--out-jsonl", required=True)
    p.add_argument(
        "--rejected-out-jsonl",
        default=None,
        help="Optional JSONL path to record rejected predictions and failure reasons.",
    )
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--max-batch-tokens", type=int, default=DEFAULT_MAX_BATCH_TOKENS)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--disable-repetition-watchdog", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    adapter_dir = Path(args.adapter_dir).resolve()
    splits_path = Path(args.splits_json).resolve()
    ppocr_dir = Path(args.ppocr_dir).resolve()
    out_jsonl = Path(args.out_jsonl).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rejected_jsonl = (
        Path(args.rejected_out_jsonl).resolve() if args.rejected_out_jsonl else None
    )
    if rejected_jsonl is not None:
        rejected_jsonl.parent.mkdir(parents=True, exist_ok=True)

    resolved_cfg = json.loads((run_dir / "resolved-config.json").read_text(encoding="utf-8"))
    prompt_text = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    placeholder = resolved_cfg["prompt"]["placeholder"]
    max_source_tokens = int(resolved_cfg["dataset"]["preprocessing"]["max_source_length"])
    max_new_tokens = min(
        int(args.max_new_tokens),
        int(resolved_cfg["evaluation"]["generation_max_length"]),
    )

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    doc_ids: list[str] = list(splits["leak_free_mining_pdf_ids"])
    active_pages_map = _extract_active_pages_map(splits)
    if args.limit > 0:
        doc_ids = doc_ids[: args.limit]

    already_done: set[str] = set()
    if args.resume and out_jsonl.exists():
        with out_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    already_done.add(str(json.loads(line)["documentId"]))
    if args.resume and rejected_jsonl is not None and rejected_jsonl.exists():
        with rejected_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    already_done.add(str(json.loads(line)["documentId"]))
    todo_ids = [d for d in doc_ids if d not in already_done]
    print(
        f"[Silver Mining] total={len(doc_ids)} already_done={len(already_done)} "
        f"todo={len(todo_ids)} alloc_conf={_CUDA_ALLOCATOR_CONF}",
        flush=True,
    )
    if not todo_ids:
        print("[Silver Mining] All requested documents already processed.", flush=True)
        return 0

    fast_tok = _load_fast_tokenizer(adapter_dir)
    budget = PageBudget(fast_tok, 6144)
    prompt_overhead_tokens = len(
        fast_tok.encode(prompt_text.replace(placeholder, "")).ids
    ) + 2

    device = torch.device(args.device)
    model, hf_tok, offloaded_vision_params = load_merged_t5gemma2_for_inference(
        resolved_cfg=resolved_cfg,
        adapter_dir=adapter_dir,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pages_root = ppocr_dir / "pages"
    t_prep = time.perf_counter()
    loaded_docs: list[tuple[str, list[PaddlePage], str, list[str]]] = []
    n_copy_trimmed = 0
    n_pages_trimmed = 0
    for did in todo_ids:
        active_cap = active_pages_map.get(did)
        pages, raw_text, trimmed = _load_doc_from_ppocr_dir(
            did, pages_root, active_pages=active_cap
        )
        if trimmed > 0:
            n_copy_trimmed += 1
            n_pages_trimmed += trimmed
        ser_pages = list(serialize_pages(pages, geometry="centroid"))
        loaded_docs.append((did, pages, raw_text, ser_pages))

    # Apply PageBudget once up-front to obtain exact encoder token lengths for descending
    # token-budget batching (eliminates intra-batch padding waste and WDDM fragmentation).
    bounded_views = []
    for start in range(0, len(loaded_docs), 128):
        chunk_pages = [doc[3] for doc in loaded_docs[start : start + 128]]
        bounded_views.extend(budget.apply(chunk_pages))

    exact_encoder_tokens = [
        min(max_source_tokens, max(1, prompt_overhead_tokens + view.tokens))
        for view in bounded_views
    ]
    batch_plans = plan_token_budget_batches(
        exact_encoder_tokens,
        max_batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        sort_descending=True,
    )
    print(
        f"[Silver Mining] Prepared {len(loaded_docs)} docs ({n_copy_trimmed} copy-trimmed) in "
        f"{time.perf_counter() - t_prep:.1f}s -> {len(batch_plans)} batches "
        f"(max_bs={args.batch_size}, max_batch_tokens={args.max_batch_tokens}, "
        f"max_new={max_new_tokens}, vision_offloaded={offloaded_vision_params / 1e6:.1f}M, "
        f"watchdog={'OFF' if args.disable_repetition_watchdog else 'ON'})",
        flush=True,
    )

    t0 = time.perf_counter()
    n_valid_json = 0
    n_valid_schema = 0
    n_accepted = 0
    n_rejected = 0
    n_loop_stopped = 0
    done_n = 0
    prev_cap: int | None = None
    prev_peak_tokens: int | None = None

    mode = "a" if (args.resume and out_jsonl.exists()) else "w"
    rej_exists = rejected_jsonl is not None and rejected_jsonl.exists()
    rej_mode = "a" if (args.resume and rej_exists) else "w"
    rej_fh = rejected_jsonl.open(rej_mode, encoding="utf-8") if rejected_jsonl is not None else None
    try:
        with out_jsonl.open(mode, encoding="utf-8") as out_fh:
            for plan in batch_plans:
                if device.type == "cuda" and (
                    (prev_cap is not None and plan.batch_size_cap != prev_cap)
                    or (
                        prev_peak_tokens is not None
                        and plan.max_tokens <= int(prev_peak_tokens * 0.75)
                    )
                ):
                    torch.cuda.empty_cache()
                prev_cap = plan.batch_size_cap
                prev_peak_tokens = plan.max_tokens

                batch_indices = plan.indices
                prompts = [
                    prompt_text.replace(placeholder, bounded_views[idx].text)
                    for idx in batch_indices
                ]
                encoded = hf_tok(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_source_tokens,
                ).to(device)

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "num_beams": 1,
                    "use_cache": True,
                }
                watchdog = None
                if not args.disable_repetition_watchdog:
                    watchdog = build_repetition_loop_stopping_criteria(
                        eos_token_ids=model.generation_config.eos_token_id,
                        pad_token_id=hf_tok.pad_token_id,
                        batch_size=len(batch_indices),
                        prompt_length=1,
                    )
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList([watchdog])

                with torch.inference_mode():
                    generated = model.generate(**encoded, **gen_kwargs)
                decoded = hf_tok.batch_decode(generated, skip_special_tokens=True)
                if watchdog is not None:
                    n_loop_stopped += watchdog.loop_detected_count

                for row_pos, (doc_idx, pred_str) in enumerate(
                    zip(batch_indices, decoded, strict=True)
                ):
                    did, pages, raw_text, _ = loaded_docs[doc_idx]
                    view = bounded_views[doc_idx]
                    hit_loop = bool(watchdog is not None and watchdog.loop_detected[row_pos])
                    enc_toks = exact_encoder_tokens[doc_idx]

                    try:
                        parsed = json.loads(pred_str.strip())
                    except json.JSONDecodeError as err:
                        n_rejected += 1
                        _write_rejected_record(
                            rej_fh,
                            doc_id=did,
                            reason="loop_truncated" if hit_loop else "json_decode_error",
                            hit_loop=hit_loop,
                            encoder_tokens=enc_toks,
                            raw_prediction=pred_str,
                            detail=str(err),
                        )
                        continue
                    if not isinstance(parsed, dict):
                        n_rejected += 1
                        _write_rejected_record(
                            rej_fh,
                            doc_id=did,
                            reason="non_object_json",
                            hit_loop=hit_loop,
                            encoder_tokens=enc_toks,
                            raw_prediction=pred_str,
                        )
                        continue
                    n_valid_json += 1

                    try:
                        BillOfLadingR33DirectTarget.model_validate_json(
                            canonical_json_bytes(parsed), strict=True
                        )
                    except Exception as err:
                        n_rejected += 1
                        _write_rejected_record(
                            rej_fh,
                            doc_id=did,
                            reason="schema_validation_error",
                            hit_loop=hit_loop,
                            encoder_tokens=enc_toks,
                            raw_prediction=pred_str,
                            parsed_obj=parsed,
                            detail=str(err),
                        )
                        continue
                    n_valid_schema += 1

                    # Require B/L + Shipper + Consignee for high-precision macro boxes.
                    parties = parsed.get("parties") or {}
                    if not (
                        parsed.get("billOfLadingNumber")
                        and isinstance(parties.get("shipper"), dict)
                        and isinstance(parties.get("consignee"), dict)
                    ):
                        n_rejected += 1
                        _write_rejected_record(
                            rej_fh,
                            doc_id=did,
                            reason="missing_core_macro_fields",
                            hit_loop=hit_loop,
                            encoder_tokens=enc_toks,
                            raw_prediction=pred_str,
                            parsed_obj=parsed,
                        )
                        continue

                    missing_g = verify_target_grounding(raw_text, parsed)
                    rec = {
                        "documentId": did,
                        "sourceDocumentId": did,
                        "labelSource": "silver_r33",
                        "pages": pages_to_dicts(pages),
                        "joinedRawText": raw_text,
                        "joinedRawTextSha256": sha256_bytes(raw_text.encode("utf-8")),
                        "positionedText6144": view.text,
                        "positionedText6144Sha256": sha256_bytes(view.text.encode("utf-8")),
                        "target": parsed,
                        "silverGroundingMissingCount": len(missing_g),
                    }
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_accepted += 1

                out_fh.flush()
                if rej_fh is not None:
                    rej_fh.flush()
                done_n += len(batch_indices)
                if done_n % 32 < len(batch_indices) or done_n == len(loaded_docs):
                    elapsed = time.perf_counter() - t0
                    rate = done_n / max(elapsed, 1e-3)
                    eta = (len(loaded_docs) - done_n) / max(rate, 1e-3)
                    vram_msg = ""
                    if device.type == "cuda":
                        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
                        resv_gib = torch.cuda.memory_reserved(device) / (1024**3)
                        vram_msg = f" peak_alloc={peak_gib:.2f}GiB resv={resv_gib:.2f}GiB"
                    print(
                        f"  [{done_n}/{len(loaded_docs)}] accepted={n_accepted} "
                        f"valid_schema={n_valid_schema} rejected={n_rejected} "
                        f"loops={n_loop_stopped} rate={rate:.2f} doc/s "
                        f"ETA={eta / 60.0:.1f}m{vram_msg}",
                        flush=True,
                    )
    finally:
        if rej_fh is not None:
            rej_fh.close()

    peak_alloc_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )
    peak_resv_gib = (
        round(torch.cuda.max_memory_reserved(device) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "n_requested": len(todo_ids),
        "n_copy_trimmed": n_copy_trimmed,
        "n_pages_trimmed": n_pages_trimmed,
        "n_valid_json": n_valid_json,
        "n_valid_schema": n_valid_schema,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "n_loop_stopped": n_loop_stopped,
        "accept_rate_pct": round(100.0 * n_accepted / max(len(todo_ids), 1), 1),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "docs_per_second": round(len(todo_ids) / max(time.perf_counter() - t0, 1e-6), 3),
        "peak_cuda_allocated_gib": peak_alloc_gib,
        "peak_cuda_reserved_gib": peak_resv_gib,
        "vision_tower_offloaded_params": offloaded_vision_params,
        "cuda_allocator_conf": _CUDA_ALLOCATOR_CONF,
        "out_jsonl": str(out_jsonl),
    }
    summary_path = out_jsonl.with_name("silver-mining-summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
