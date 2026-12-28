"""Stage 2.2: Privacy-Safe DSPy 3.5.1 GEPA Optimization of the DeepSeek Reverse-KIE Clerk.

Uses strictly train-only carrier-disjoint real Reverse-KIE pairs from Stage 2.0 (`120 train` /
`32 gepa_val`, 0 overlap with Val-60/Ext-89/Real-600/test_unseen_carriers).

Guarantees:
  1. OpenRouter ZDR (`data_collection: deny`, `zdr: True`) + `high` reasoning + `max_tokens=24576`.
  2. 100% zero-shot instruction evolution (0 few-shot demos copied from real bills).
  3. `PrivacyGuardedInstructionProposer` scrubs traces pre-reflection AND scans every proposed
     instruction post-reflection against real carrier brands + private entity firewall terms.
  4. Hard SpendLedger dollar ceiling (`--budget-usd`, default $2.60) prevents any runaway cost.
  5. Logs exact Before (`Empirical 2B` + `Zero-Shot DeepSeek`) vs After (`DSPy-GEPA DeepSeek`)
     scores across every sub-metric on `gepa_val`.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import dspy

from document_ocr.synthesis.flow_v8.clerk_v2.dspy_clerk import (
    INITIAL_CLERK_INSTRUCTIONS,
    PrivacyGuardedInstructionProposer,
    ReverseKIEClerkModule,
    _scan_text_for_privacy_leaks,
    build_clerk_gepa_metric,
)
from document_ocr.synthesis.flow_v8.clerk_v2.empirical_clerk import build_empirical_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.openrouter_engine import (
    DEFAULT_CLERK_MODEL,
    OpenRouterZeroRetentionEngine,
    SpendLedger,
)
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    BlankFormSummary,
    ClerkExecutionPlan,
    ClerkPersona,
)
from scripts.clerk_v2_stage20_build_dataset import deserialize_blank_geom

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data/corpora/clerk_v2_reverse_kie_260"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts/flow_v8/clerk_v2"


def load_reverse_kie_examples(
    dataset_path: Path,
    *,
    min_gold_recall: float = 0.85,
) -> dict[str, list[dspy.Example]]:
    """Load carrier-disjoint DSPy `Example` splits from Stage 2.0 verified dataset."""
    by_split: dict[str, list[dspy.Example]] = {
        "train": [],
        "gepa_val": [],
        "dev_extra": [],
        "test_unseen_carriers": [],
    }
    for raw_ln in dataset_path.read_text(encoding="utf-8").splitlines():
        if not raw_ln.strip():
            continue
        row = json.loads(raw_ln)
        split = str(row["split"])
        if split not in by_split:
            continue
        audit_meta = row.get("gold_vs_r35_audit") or {}
        if float(audit_meta.get("fact_recall") or 0.0) < min_gold_recall:
            continue
        blank = BlankFormSummary.model_validate(row["blank_summary"])
        persona = ClerkPersona.model_validate(row["inferred_persona"])
        gold_plan = ClerkExecutionPlan.model_validate(row["gold_plan"])
        cover_geom = deserialize_blank_geom(row["cover_geometry"])
        r35_json = json.dumps(row["r35_target"], separators=(",", ":"))

        ex = dspy.Example(
            pdf_id=str(row["pdf_id"]),
            blank_form=blank,
            persona=persona,
            r35_target_json=r35_json,
            gold_plan=gold_plan,
            cover_geometry=cover_geom,
            gold_n_pages=int(row["n_pages"]),
        ).with_inputs("blank_form", "persona", "r35_target_json")
        by_split[split].append(ex)
    return by_split


def evaluate_clerk_arm(
    examples: list[dspy.Example],
    metric_fn: Any,
    *,
    predict_fn: Any,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Evaluate any clerk backend (`predict_fn(ex) -> dspy.Prediction`) cleanly in parallel."""
    scores: list[float] = []
    pass_count = 0
    errors = 0

    def _one(ex: dspy.Example) -> tuple[float, bool, str | None]:
        try:
            pred = predict_fn(ex)
            res = metric_fn(ex, pred)
            sc = float(res.score)
            passed = "R35 AUDIT: PASS" in str(res.feedback)
            return sc, passed, None
        except Exception as exc:
            return 0.0, False, f"{type(exc).__name__}: {str(exc)[:160]}"

    err_samples: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_one, ex) for ex in examples]
        for fut in as_completed(futs):
            sc, ok, err_msg = fut.result()
            scores.append(sc)
            if ok:
                pass_count += 1
            if err_msg is not None:
                errors += 1
                if len(err_samples) < 3:
                    err_samples.append(err_msg)

    n = max(1, len(scores))
    out: dict[str, Any] = {
        "n_eval": len(scores),
        "mean_score": round(sum(scores) / n, 4),
        "median_score": round(sorted(scores)[len(scores) // 2], 4) if scores else 0.0,
        "audit_pass_rate": round(pass_count / n, 4),
        "parse_or_runtime_errors": errors,
    }
    if err_samples:
        out["sample_errors"] = err_samples
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.2: Privacy-Safe DSPy GEPA Clerk Optimization")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-metric-calls", type=int, default=260)
    parser.add_argument("--max-val", type=int, default=20)
    parser.add_argument("--reflection-minibatch", type=int, default=4)
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--budget-usd", type=float, default=2.40)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--eval-baseline-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.data_dir / "reverse_kie_dataset_260.jsonl"
    fw_path = args.data_dir / "private_entity_firewall.json"
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Missing {dataset_path}; run Stage 2.0 extract-r35 first.")

    private_terms = set(json.loads(fw_path.read_text(encoding="utf-8")).get("terms") or [])
    base_leaks = _scan_text_for_privacy_leaks(INITIAL_CLERK_INSTRUCTIONS, private_terms)
    if base_leaks:
        raise RuntimeError(f"Privacy firewall false-positive on INITIAL_CLERK_INSTRUCTIONS: {base_leaks}")
    splits = load_reverse_kie_examples(dataset_path, min_gold_recall=0.85)
    trainset = splits["train"]
    valset = splits["gepa_val"][: max(12, int(args.max_val))]
    print(
        f"[STAGE 2.2 LOAD] train={len(trainset)}, gepa_val={len(valset)}, "
        f"dev_extra={len(splits['dev_extra'])}, unseen_test={len(splits['test_unseen_carriers'])}, "
        f"firewall_terms={len(private_terms)}",
        flush=True,
    )
    if len(trainset) < 20 or len(valset) < 12:
        raise RuntimeError(f"Insufficient clean Reverse-KIE examples: train={len(trainset)}, val={len(valset)}")

    metric_fn = build_clerk_gepa_metric(allow_real_brands=True)

    # 1. Baseline A: $0 Empirical Layer 2B Clerk on gepa_val
    emp_res = evaluate_clerk_arm(
        valset,
        metric_fn,
        predict_fn=lambda ex: dspy.Prediction(
            plan=build_empirical_clerk_plan(ex.blank_form, json.loads(ex.r35_target_json), ex.persona, seed=args.seed)
        ),
        max_workers=4,
    )
    print(f"[VAL BASELINE — Empirical 2B ($0)] {json.dumps(emp_res)}", flush=True)

    # 2. Configure shared Zero-Retention OpenRouter Engine + SpendLedger for Task & Reflection LMs
    ledger = SpendLedger(budget_usd=args.budget_usd)
    task_engine = OpenRouterZeroRetentionEngine(
        reasoning_effort="high",
        reasoning_max_tokens=10000,
        default_max_tokens=24576,
        force_json_object_mode=False,
        ledger=ledger,
    )
    refl_engine = OpenRouterZeroRetentionEngine(
        reasoning_effort="high",
        reasoning_max_tokens=10000,
        default_max_tokens=24576,
        force_json_object_mode=True,
        ledger=ledger,
    )
    task_lm = dspy.LM(
        model=f"openrouter/{DEFAULT_CLERK_MODEL}",
        engine=task_engine,
        temperature=0.35,
        max_tokens=24576,
        cache=True,
    )
    reflection_lm = dspy.LM(
        model=f"openrouter/{DEFAULT_CLERK_MODEL}",
        engine=refl_engine,
        temperature=0.5,
        max_tokens=24576,
        cache=False,
    )

    try:
        dspy.configure(lm=task_lm, adapter=dspy.JSONAdapter())

        # 3. Baseline B: Zero-Shot DeepSeek (INITIAL_CLERK_INSTRUCTIONS) on gepa_val
        t0 = time.perf_counter()
        zero_shot = ReverseKIEClerkModule(INITIAL_CLERK_INSTRUCTIONS)
        zs_res = evaluate_clerk_arm(
            valset,
            metric_fn,
            predict_fn=lambda ex: zero_shot(
                blank_form=ex.blank_form,
                persona=ex.persona,
                r35_target_json=ex.r35_target_json,
            ),
            max_workers=args.num_threads,
        )
        print(
            f"[VAL BASELINE — Zero-Shot DeepSeek (high)] {json.dumps(zs_res)} "
            f"spend={json.dumps(ledger.snapshot())} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        if args.eval_baseline_only:
            return

        # 4. Run Privacy-Safe DSPy GEPA Optimization!
        t_gepa = time.perf_counter()
        proposer = PrivacyGuardedInstructionProposer(
            private_terms=private_terms,
            reflection_lm=reflection_lm,
        )
        gepa_log_dir = args.out_dir / "gepa_logs"
        gepa_log_dir.mkdir(parents=True, exist_ok=True)
        optimizer = dspy.GEPA(
            metric=metric_fn,
            max_metric_calls=args.max_metric_calls,
            reflection_minibatch_size=args.reflection_minibatch,
            candidate_selection_strategy="pareto",
            reflection_lm=reflection_lm,
            instruction_proposer=proposer,
            add_format_failure_as_feedback=True,
            use_merge=True,
            max_merge_invocations=4,
            num_threads=args.num_threads,
            track_stats=True,
            log_dir=str(gepa_log_dir),
            seed=args.seed,
        )
        compiled = optimizer.compile(
            student=ReverseKIEClerkModule(INITIAL_CLERK_INSTRUCTIONS),
            trainset=trainset,
            valset=valset,
        )
        evolved_instr = compiled.generate_plan.signature.instructions

        # Hard Zero-Private-Leak Firewall verification BEFORE saving!
        leaks = _scan_text_for_privacy_leaks(evolved_instr, private_terms)
        if leaks:
            raise RuntimeError(f"Privacy firewall REJECTED compiled GEPA instruction: leaks={leaks}")

        # 5. Measure exact DSPy-GEPA score on gepa_val
        gepa_val_res = evaluate_clerk_arm(
            valset,
            metric_fn,
            predict_fn=lambda ex: compiled(
                blank_form=ex.blank_form,
                persona=ex.persona,
                r35_target_json=ex.r35_target_json,
            ),
            max_workers=args.num_threads,
        )

        # Save compiled DSPy artifact cleanly
        compiled_payload = {
            "model": DEFAULT_CLERK_MODEL,
            "optimizer": "dspy.GEPA",
            "reasoning_effort": "high",
            "privacy_leaks": leaks,
            "proposer_stats": {
                "accepted_proposals": proposer.accepted_proposals,
                "blocked_proposals": proposer.blocked_proposals,
            },
            "val_comparison": {
                "empirical_2b": emp_res,
                "zero_shot_deepseek": zs_res,
                "gepa_deepseek": gepa_val_res,
            },
            "spend": ledger.snapshot(),
            "elapsed_gepa_sec": round(time.perf_counter() - t_gepa, 1),
            "initial_instructions": INITIAL_CLERK_INSTRUCTIONS,
            "evolved_instructions": evolved_instr,
        }
        out_file = args.out_dir / "gepa_compiled_clerk_v1.json"
        out_file.write_text(json.dumps(compiled_payload, indent=2), encoding="utf-8")
        print("=== STAGE 2.2 DSPY GEPA OPTIMIZATION COMPLETE ===", flush=True)
        print(
            json.dumps(
                {k: v for k, v in compiled_payload.items() if "instructions" not in k},
                indent=2,
            ),
            flush=True,
        )
    finally:
        task_engine.close()
        refl_engine.close()


if __name__ == "__main__":
    main()
