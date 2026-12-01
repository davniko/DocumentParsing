"""GPU Inference-Only Gate D Evaluator for Hybrid Template Panels (Zero Training).

Loads a finished R33/R34 PEFT adapter + its `resolved-config.json` and `prompt.txt`, runs
deterministic greedy decoding over `gate-d-hybrids.jsonl` (produced on CPU by
`scripts/generate_gate_d_hybrids.py`), scores via official `structured_metrics` (overall,
per-generator mode, valid-JSON-only, valid-schema-only), and exports the 15 lowest-F1
discrepancies for rapid human triage before committing to a 16h training run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.hashing import canonical_json_bytes  # noqa: E402
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize_pages  # noqa: E402
from document_ocr.spatial_inputs.page_budget import PageBudget  # noqa: E402
from document_ocr.training.metrics import assess_prediction, structured_metrics  # noqa: E402
from document_ocr.training.t5gemma2_inference import (  # noqa: E402
    DEFAULT_MAX_BATCH_TOKENS,
    build_repetition_loop_stopping_criteria,
    configure_cuda_allocator_for_inference,
    load_merged_t5gemma2_for_inference,
    plan_token_budget_batches,
)
from document_ocr.training.tasks import get_training_task  # noqa: E402

# Must execute before PyTorch initializes its CUDA caching allocator.
_CUDA_ALLOCATOR_CONF = configure_cuda_allocator_for_inference()

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import StoppingCriteriaList  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run inference-only Gate D scoring on a checkpoint."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--hybrids-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-batch-tokens", type=int, default=DEFAULT_MAX_BATCH_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=0)
    parser.add_argument("--disable-repetition-watchdog", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    return parser


def _resolve_input_texts(
    records: list[dict[str, Any]],
    *,
    input_field: str,
    adapter_dir: Path,
) -> list[str]:
    """Return exact input texts matching `input_field`, applying `PageBudget(6144)` if needed."""
    texts: list[str | None] = [None] * len(records)
    missing_indices: list[int] = []
    missing_pages: list[list[str]] = []

    for idx, rec in enumerate(records):
        val = rec.get(input_field)
        if val is not None:
            texts[idx] = str(val)
        elif input_field == "positionedText6144":
            pages = pages_from_record(rec)
            missing_indices.append(idx)
            missing_pages.append(list(serialize_pages(pages, geometry="centroid")))
        elif "positionedText" in rec:
            texts[idx] = str(rec["positionedText"])
        else:
            raise KeyError(
                f"Record {rec.get('documentId', idx)} missing required input field {input_field!r}"
            )

    if missing_indices:
        tok_json = adapter_dir / "tokenizer.json"
        if not tok_json.exists():
            raise FileNotFoundError(f"Fast tokenizer.json missing at {tok_json} for PageBudget")
        fast_tok = Tokenizer.from_file(str(tok_json))
        fast_tok.no_truncation()
        fast_tok.no_padding()
        budget = PageBudget(fast_tok, limit=6144)
        for start in range(0, len(missing_indices), 128):
            chunk_idx = missing_indices[start : start + 128]
            chunk_pages = missing_pages[start : start + 128]
            views = budget.apply(chunk_pages)
            for idx, view in zip(chunk_idx, views, strict=True):
                texts[idx] = view.text

    return [t if t is not None else "" for t in texts]


def _measure_prompt_token_lengths(
    tokenizer: Any,
    prompts: list[str],
    *,
    max_source_tokens: int,
) -> list[int]:
    """Measure exact capped encoder token lengths in chunks for token-budget batching."""
    lengths: list[int] = []
    for start in range(0, len(prompts), 128):
        chunk = prompts[start : start + 128]
        encoded = tokenizer(
            chunk,
            add_special_tokens=True,
            padding=False,
            truncation=True,
            max_length=max_source_tokens,
            return_attention_mask=False,
        )
        lengths.extend(max(1, len(ids)) for ids in encoded["input_ids"])
    return lengths


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    adapter_dir = Path(args.adapter_dir).resolve()
    hybrids_path = Path(args.hybrids_jsonl).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = json.loads((run_dir / "resolved-config.json").read_text(encoding="utf-8"))
    prompt_text = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    placeholder = resolved_cfg["prompt"]["placeholder"]
    task_name = resolved_cfg["task"]
    input_field = resolved_cfg["dataset"]["fields"]["input_text"]
    max_source_tokens = int(resolved_cfg["dataset"]["preprocessing"]["max_source_length"])
    max_new_tokens = (
        int(args.max_new_tokens)
        if args.max_new_tokens > 0
        else int(resolved_cfg["evaluation"]["generation_max_length"])
    )
    case_sensitive = bool(resolved_cfg["evaluation"].get("case_sensitive", False))
    task = get_training_task(task_name)

    records = [json.loads(line) for line in hybrids_path.open(encoding="utf-8")]
    if args.limit > 0:
        records = records[: args.limit]
    if not records:
        raise ValueError(f"no records found in {hybrids_path}")

    # Fail fast (<0.2s) if any reference target violates the training task's canonical contract.
    for idx, rec in enumerate(records):
        try:
            task.canonicalize(rec["target"])
        except Exception as err:
            raise ValueError(
                f"Reference target {rec.get('documentId', idx)} failed task.canonicalize(): {err}"
            ) from err

    device = torch.device(args.device)
    model, tokenizer, offloaded_vision_params = load_merged_t5gemma2_for_inference(
        resolved_cfg=resolved_cfg,
        adapter_dir=adapter_dir,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    input_texts = _resolve_input_texts(records, input_field=input_field, adapter_dir=adapter_dir)
    full_prompts = [prompt_text.replace(placeholder, txt) for txt in input_texts]
    prompt_token_lengths = _measure_prompt_token_lengths(
        tokenizer,
        full_prompts,
        max_source_tokens=max_source_tokens,
    )
    batch_plans = plan_token_budget_batches(
        prompt_token_lengths,
        max_batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        sort_descending=True,
    )
    print(
        f"[Gate D] {len(records)} docs -> {len(batch_plans)} token-budget batches "
        f"(max_bs={args.batch_size}, max_batch_tokens={args.max_batch_tokens}, "
        f"max_new={max_new_tokens}, vision_offloaded={offloaded_vision_params / 1e6:.1f}M, "
        f"alloc_conf={_CUDA_ALLOCATOR_CONF}, "
        f"watchdog={'OFF' if args.disable_repetition_watchdog else 'ON'})",
        flush=True,
    )

    decoded_by_idx: list[str | None] = [None] * len(records)
    t0 = time.perf_counter()
    done = 0
    n_loop_stopped = 0
    prev_cap: int | None = None
    prev_peak_tokens: int | None = None

    with torch.inference_mode():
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
            prompts = [full_prompts[i] for i in batch_indices]
            enc = tokenizer(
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
                    pad_token_id=tokenizer.pad_token_id,
                    batch_size=len(batch_indices),
                    prompt_length=1,
                )
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([watchdog])

            out_ids = model.generate(**enc, **gen_kwargs)
            if watchdog is not None:
                n_loop_stopped += watchdog.loop_detected_count
            decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            for idx, pred_txt in zip(batch_indices, decoded, strict=True):
                decoded_by_idx[idx] = pred_txt

            done += len(batch_indices)
            if done % 32 < len(batch_indices) or done == len(records):
                elapsed = max(time.perf_counter() - t0, 1e-6)
                rate = done / elapsed
                eta_m = (len(records) - done) / max(rate, 1e-6) / 60.0
                vram_msg = ""
                if device.type == "cuda":
                    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
                    vram_msg = f" peak_alloc={peak_gib:.2f}GiB"
                print(
                    f"  [{done}/{len(records)}] loops={n_loop_stopped} "
                    f"rate={rate:.2f} doc/s ETA={eta_m:.1f}m{vram_msg}",
                    flush=True,
                )

    generated_texts: list[str] = []
    reference_texts: list[str] = []
    predictions_rows: list[dict[str, Any]] = []
    for rec, pred_txt_opt in zip(records, decoded_by_idx, strict=True):
        if pred_txt_opt is None:
            raise RuntimeError(f"Missing decoded output for {rec.get('documentId')}")
        pred_txt = pred_txt_opt
        ref_txt = canonical_json_bytes(rec["target"]).decode("utf-8")
        generated_texts.append(pred_txt)
        reference_texts.append(ref_txt)
        assess = assess_prediction(pred_txt, ref_txt, task, case_sensitive=case_sensitive)
        tp = len(assess.predicted_field_values & assess.reference_field_values)
        p_tot = len(assess.predicted_field_values)
        r_tot = len(assess.reference_field_values)
        doc_f1 = (2.0 * tp / (p_tot + r_tot)) if (p_tot + r_tot) else 1.0
        predictions_rows.append(
            {
                "document_id": rec["documentId"],
                "generator": rec.get("generator") or rec.get("generatorMode") or "unknown",
                "archetype": rec.get("archetype", ""),
                "json_valid": assess.json_valid,
                "schema_valid": assess.schema_valid,
                "canonical_exact_match": assess.canonical_exact_match,
                "doc_field_f1": round(doc_f1, 4),
                "generated_text": pred_txt,
                "reference_text": ref_txt,
            }
        )

    overall_metrics, _ = structured_metrics(
        generated_texts, reference_texts, task, case_sensitive=case_sensitive
    )
    vj_rows = [r for r in predictions_rows if r["json_valid"]]
    vs_rows = [r for r in predictions_rows if r["schema_valid"]]
    vj_metrics = (
        structured_metrics(
            [r["generated_text"] for r in vj_rows],
            [r["reference_text"] for r in vj_rows],
            task,
            case_sensitive=case_sensitive,
        )[0]
        if vj_rows
        else {}
    )
    vs_metrics = (
        structured_metrics(
            [r["generated_text"] for r in vs_rows],
            [r["reference_text"] for r in vs_rows],
            task,
            case_sensitive=case_sensitive,
        )[0]
        if vs_rows
        else {}
    )

    by_gen: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in predictions_rows:
        by_gen[row["generator"]].append(row)
    per_generator_metrics = {
        g: structured_metrics(
            [r["generated_text"] for r in rows],
            [r["reference_text"] for r in rows],
            task,
            case_sensitive=case_sensitive,
        )[0]
        for g, rows in sorted(by_gen.items())
    }

    discrepancies = sorted(
        predictions_rows,
        key=lambda r: (r["json_valid"], r["schema_valid"], r["doc_field_f1"]),
    )[:15]

    with (out_dir / "gate-d-predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in predictions_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "gate-d-top15-discrepancies.json").write_text(
        json.dumps(discrepancies, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    elapsed_total = time.perf_counter() - t0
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
    report = {
        "elapsed_seconds": round(elapsed_total, 2),
        "docs_per_second": round(len(predictions_rows) / max(elapsed_total, 1e-6), 3),
        "n_docs": len(predictions_rows),
        "n_loop_stopped": n_loop_stopped,
        "peak_cuda_allocated_gib": peak_alloc_gib,
        "peak_cuda_reserved_gib": peak_resv_gib,
        "vision_tower_offloaded_params": offloaded_vision_params,
        "cuda_allocator_conf": _CUDA_ALLOCATOR_CONF,
        "run_dir": str(run_dir),
        "adapter_dir": str(adapter_dir),
        "overall_metrics": overall_metrics,
        "valid_json_only_metrics": vj_metrics,
        "valid_schema_only_metrics": vs_metrics,
        "per_generator_metrics": per_generator_metrics,
    }
    (out_dir / "gate-d-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
