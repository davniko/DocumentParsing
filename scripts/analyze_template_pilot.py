"""Immediate stdout + JSON comparative analyzer for the Option A Template Pilot runs.

Compares Arm B (Control: Base R34 Synth) vs. Arm C (Treatment: Hybrids) — and optionally Arm A
(Real-Only Floor) — across:
  - All 170 eval docs
  - Strictly Unseen Real Clusters (27 val-novel + 110 held-out clusters = 137 docs!)
  - Official 60 real-val docs
  - Compact 1-page vs. Multi-page & 0-container vs. 1+ container slices
  - Raw, Valid-JSON-Only, and Valid-Schema-Only Composite F1 + per-component F1
  - Paired document-level Win / Tie / Loss counts and 1,000x paired bootstrap 95% CI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.training.metrics import assess_prediction, structured_metrics  # noqa: E402
from document_ocr.training.tasks import get_training_task  # noqa: E402


def _latest_predictions(run_dir: Path) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    """Return the final (or best) evaluation directory's predictions and resolved config."""

    resolved = json.loads((run_dir / "resolved-config.json").read_text(encoding="utf-8"))
    eval_root = run_dir / "evaluations"
    step_dirs = sorted(
        (p for p in eval_root.iterdir() if p.is_dir() and p.name.startswith("step-")),
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not step_dirs:
        raise FileNotFoundError(f"no step evaluations found in {eval_root}")
    # Pick best checkpoint by official eval_extraction_composite_f1.
    best_eval_dir = None
    best_score = -1.0
    for sd in step_dirs:
        subs = sorted(x for x in sd.iterdir() if x.is_dir())
        if not subs:
            continue
        cand = subs[-1]
        evj = json.loads((cand / "evaluation.json").read_text(encoding="utf-8"))
        score = float(evj["metrics"].get("eval_extraction_composite_f1", 0.0))
        if score >= best_score:
            best_score = score
            best_eval_dir = cand
    assert best_eval_dir is not None
    preds = [
        json.loads(line) for line in (best_eval_dir / "predictions.jsonl").open(encoding="utf-8")
    ]
    return best_eval_dir, preds, resolved


def _doc_field_f1(pred_txt: str, ref_txt: str, task: Any, *, case_sensitive: bool) -> float:
    a = assess_prediction(pred_txt, ref_txt, task, case_sensitive=case_sensitive)
    tp = len(a.predicted_field_values & a.reference_field_values)
    den = len(a.predicted_field_values) + len(a.reference_field_values)
    return (2.0 * tp / den) if den else 1.0


def _score_slice(
    preds: list[dict[str, Any]],
    task: Any,
    *,
    case_sensitive: bool,
) -> dict[str, Any]:
    if not preds:
        return {"n": 0}
    all_m, _ = structured_metrics(
        [p["generated_text"] for p in preds],
        [p["reference_text"] for p in preds],
        task,
        case_sensitive=case_sensitive,
    )
    vj = [p for p in preds if p["json_valid"]]
    vs = [p for p in preds if p["schema_valid"]]
    vj_comp = (
        structured_metrics(
            [p["generated_text"] for p in vj],
            [p["reference_text"] for p in vj],
            task,
            case_sensitive=case_sensitive,
        )[0]["extraction_composite_f1"]
        if vj
        else 0.0
    )
    vs_comp = (
        structured_metrics(
            [p["generated_text"] for p in vs],
            [p["reference_text"] for p in vs],
            task,
            case_sensitive=case_sensitive,
        )[0]["extraction_composite_f1"]
        if vs
        else 0.0
    )
    return {
        "n": len(preds),
        "comp": round(float(all_m["extraction_composite_f1"]), 4),
        "fld": round(float(all_m["field_value_f1"]), 4),
        "rel": round(float(all_m["cargo_relation_f1"]), 4),
        "cat": round(float(all_m["category_value_f1"]), 4),
        "json_pct": round(float(all_m["json_valid"]) * 100.0, 1),
        "sch_pct": round(float(all_m["schema_valid"]) * 100.0, 1),
        "vj_comp": round(float(vj_comp), 4),
        "vs_comp": round(float(vs_comp), 4),
    }


def _paired_bootstrap_delta(
    scores_b: list[float], scores_c: list[float], *, n_boot: int = 1000, seed: int = 42
) -> dict[str, Any]:
    diffs = np.array(scores_c, dtype=np.float64) - np.array(scores_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "mean_doc_f1_delta": round(float(diffs.mean()), 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
        "wins_c": int(np.sum(diffs > 1e-4)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-4)),
        "losses_c": int(np.sum(diffs < -1e-4)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Option A Template Pilot runs.")
    parser.add_argument("--strata-json", required=True)
    parser.add_argument("--arm-b-dir", required=True)
    parser.add_argument("--arm-c-dir", required=True)
    parser.add_argument("--arm-c-label", default="Arm C (Hybrids)")
    parser.add_argument("--arm-a-dir", default=None)
    parser.add_argument("--arm-d-dir", default=None)
    parser.add_argument("--arm-d-label", default="Arm D (v4 DiT Flow)")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)

    strata = json.loads(Path(args.strata_json).read_text(encoding="utf-8"))
    arm_dirs: list[tuple[str, Path]] = []
    if args.arm_a_dir and Path(args.arm_a_dir).exists():
        arm_dirs.append(("Arm A (Real-Only)", Path(args.arm_a_dir)))
    arm_dirs.append(("Arm B (Base Control)", Path(args.arm_b_dir)))
    arm_dirs.append((args.arm_c_label, Path(args.arm_c_dir)))
    if args.arm_d_dir and Path(args.arm_d_dir).exists():
        arm_dirs.append((args.arm_d_label, Path(args.arm_d_dir)))

    loaded: dict[str, tuple[str, dict[str, dict[str, Any]], Any, bool]] = {}
    for label, rdir in arm_dirs:
        ev_dir, preds, cfg = _latest_predictions(rdir)
        task = get_training_task(cfg["task"])
        cs = bool(cfg["evaluation"].get("case_sensitive", False))
        loaded[label] = (ev_dir.parent.name, {p["document_id"]: p for p in preds}, task, cs)

    slices: list[tuple[str, Any]] = [
        ("ALL_170", lambda _did, _m: True),
        ("STRICTLY_UNSEEN_137", lambda _did, m: m["stratum"] in ("val_novel", "heldout_unseen")),
        ("OFFICIAL_VAL_60", lambda _did, m: m["source"] == "official_real_val_60"),
        ("VAL_NOVEL_ONLY", lambda _did, m: m["stratum"] == "val_novel"),
        ("HELDOUT_UNSEEN_110", lambda _did, m: m["stratum"] == "heldout_unseen"),
        ("COMPACT_1_PAGE", lambda _did, m: m["n_pages"] == 1),
        ("MULTI_PAGE_2PLUS", lambda _did, m: m["n_pages"] >= 2),
        ("ZERO_CONTAINER", lambda _did, m: m["container_bucket"] == "0_ctr"),
    ]

    summary: dict[str, Any] = {"slices": {}}
    print("\n" + "=" * 112)
    print("  TEMPLATE PILOT OPTION A — COMPARATIVE OVERVIEW (170-DOC CLUSTER-DISJOINT REAL EVAL)")
    print("=" * 112)

    for sl_name, pred_fn in slices:
        dids = [did for did, meta in strata.items() if pred_fn(did, meta)]
        summary["slices"][sl_name] = {}
        print(f"\n--- Slice: {sl_name} (n={len(dids)}) ---")
        print(
            f"  {'Arm':24s} {'Ckpt':10s} | {'CompF1':>7s} {'FldF1':>7s} {'RelF1':>7s} "
            f"{'CatF1':>7s} | {'JSON%':>6s} {'Sch%':>6s} | {'VJ_Comp':>7s} {'VS_Comp':>7s}"
        )
        for label, (ckpt, pmap, task, cs) in loaded.items():
            sub = [pmap[d] for d in dids if d in pmap]
            sc = _score_slice(sub, task, case_sensitive=cs)
            summary["slices"][sl_name][label] = {"checkpoint": ckpt, **sc}
            if sc.get("n", 0) > 0:
                print(
                    f"  {label:24s} {ckpt:10s} | {sc['comp']:7.4f} {sc['fld']:7.4f} "
                    f"{sc['rel']:7.4f} {sc['cat']:7.4f} | "
                    f"{sc['json_pct']:5.1f}% {sc['sch_pct']:5.1f}% | "
                    f"{sc['vj_comp']:7.4f} {sc['vs_comp']:7.4f}"
                )

    # Paired doc-level bootstrap delta: primary treatment vs Arm B (and Arm D vs Arm B/C if present)
    def _run_paired(ref_label: str, cand_label: str) -> dict[str, Any]:
        _, pmap_ref, task_ref, cs_ref = loaded[ref_label]
        _, pmap_cand, task_cand, cs_cand = loaded[cand_label]
        res: dict[str, Any] = {}
        print(f"\n--- Paired Doc-Level Field-F1 Delta: {cand_label} minus {ref_label} ---")
        for sl_name in (
            "ALL_170",
            "STRICTLY_UNSEEN_137",
            "OFFICIAL_VAL_60",
            "MULTI_PAGE_2PLUS",
            "COMPACT_1_PAGE",
        ):
            pred_fn = dict(slices)[sl_name]
            dids = [
                d
                for d, m in strata.items()
                if pred_fn(d, m) and d in pmap_ref and d in pmap_cand
            ]
            s_ref = [
                _doc_field_f1(
                    pmap_ref[d]["generated_text"],
                    pmap_ref[d]["reference_text"],
                    task_ref,
                    case_sensitive=cs_ref,
                )
                for d in dids
            ]
            s_cand = [
                _doc_field_f1(
                    pmap_cand[d]["generated_text"],
                    pmap_cand[d]["reference_text"],
                    task_cand,
                    case_sensitive=cs_cand,
                )
                for d in dids
            ]
            pb = _paired_bootstrap_delta(s_ref, s_cand)
            res[sl_name] = pb
            print(
                f"  {sl_name:22s}: mean_delta={pb['mean_doc_f1_delta']:+.4f} "
                f"(95% CI [{pb['ci95_low']:+.4f}, {pb['ci95_high']:+.4f}]) | "
                f"wins={pb['wins_c']} ties={pb['ties']} losses={pb['losses_c']}"
            )
        return res

    summary["paired_c_minus_b"] = _run_paired("Arm B (Base Control)", args.arm_c_label)
    if args.arm_d_dir and args.arm_d_label in loaded:
        summary["paired_d_minus_b"] = _run_paired("Arm B (Base Control)", args.arm_d_label)
        summary["paired_d_minus_c"] = _run_paired(args.arm_c_label, args.arm_d_label)
    print("=" * 112 + "\n")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
