"""Head-to-Head 4-Gate Benchmark: Base R34 vs Zone-Mix vs Quadrant-Mix vs Elastic vs Track 3 CVAE.

Evaluates every template generator (plus the combined portfolio) under identical, strictly
leak-free panels and prints a single executive comparison table to stdout:
  - Gate 1: Spatial Realism Discriminator AUC (0.50 = indistinguishable from real) + diversity
  - Gate A: 150-doc Strictly Unseen Boutique Panel coverage gain (`mean_max_sim`, `% uncovered`)
  - Gate B: Forensic Purity (% clean + per-defect breakdown)
  - Gate C: TSTR Zero-Shot 9-Role Unseen-Layout Transfer Macro-F1 (matched train count!)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, serialize  # noqa: E402
from document_ocr.spatial_inputs.paddle_layout_jitter import (  # noqa: E402
    PaddleLayoutJitterPolicy,
    pages_to_dicts,
)
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool  # noqa: E402
from document_ocr.synthesis.direct_layout.pretrain_validation import (  # noqa: E402
    compute_unseen_layout_coverage,
    run_forensic_purity_audit,
    run_tstr_unseen_transfer_benchmark,
)
from document_ocr.synthesis.direct_layout.realism_audit import (  # noqa: E402
    extract_spatial_audit_features,
    run_gate1_discriminator_and_novelty,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order  # noqa: E402

R34_DIR = _PROJECT_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
PRE_JITTER_B3 = (
    _PROJECT_ROOT
    / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
    / "pass-b3-realism-drifts/synthetic-train.jsonl"
)
PILOT_EVAL_STRATA = _PROJECT_ROOT / "data/curated/staging/template-pilot-v1/eval-strata.json"
CORPUS_SPLITS = _PROJECT_ROOT / "data/curated/staging/macro-layout-pilot-v1/corpus-splits.json"
PPOCR_1918_DIR = _PROJECT_ROOT / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_gate2_panel(limit: int = 150) -> list[dict[str, Any]]:
    splits = json.loads(CORPUS_SPLITS.read_text(encoding="utf-8"))
    pages_root = PPOCR_1918_DIR / "pages"
    out: list[dict[str, Any]] = []
    for did in list(splits["gate2_selected_pdf_ids"])[:limit]:
        ddir = pages_root / did
        if not ddir.is_dir():
            continue
        pages: list[PaddlePage] = []
        for p_idx, pf in enumerate(sorted(ddir.glob("*.json"))):
            res = json.loads(pf.read_text(encoding="utf-8"))["result"]
            pw, ph = float(res["width"]), float(res["height"])
            regs: list[PaddleRegion] = []
            for idx, ln in enumerate(res.get("lines") or []):
                txt = str(ln.get("text") or "").strip()
                bb = ln.get("bbox")
                if not txt or not bb or len(bb) != 4:
                    continue
                x1, y1, x2, y2 = (float(v) for v in bb)
                x1 = max(0.0, min(pw - 1.0, x1))
                y1 = max(0.0, min(ph - 1.0, y1))
                x2 = max(x1 + 1.0, min(pw, x2))
                y2 = max(y1 + 1.0, min(ph, y2))
                regs.append(PaddleRegion(idx, txt, (x1, y1, x2, y2)))
            pages.append(PaddlePage(p_idx, pw, ph, tuple(rectangle_order(regs))))
        if pages:
            out.append(
                {
                    "documentId": did,
                    "pages": pages_to_dicts(pages),
                    "joinedRawText": serialize(pages, geometry="none"),
                    "target": {},
                }
            )
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Head-to-head 4-Gate template generator comparison.")
    p.add_argument("--track3-jsonl", required=True)
    p.add_argument("--flow-jsonl", default="")
    p.add_argument("--n-per-arm", type=int, default=200)
    p.add_argument("--out-json", required=True)
    p.add_argument("--seed", type=int, default=3571)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.perf_counter()

    track3_docs = _load_jsonl(Path(args.track3_jsonl).resolve())
    flow_docs = _load_jsonl(Path(args.flow_jsonl).resolve()) if args.flow_jsonl else []
    n_arm = min(args.n_per_arm, len(track3_docs))
    if flow_docs:
        n_arm = min(n_arm, len(flow_docs))
    if n_arm < 40:
        raise ValueError(
            f"Need at least 40 Track 3 docs for fair comparison, got {len(track3_docs)}"
        )
    track3_eval = track3_docs[:n_arm]
    flow_eval = flow_docs[:n_arm] if flow_docs else []

    real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    val_real = _load_jsonl(R34_DIR / "validation.jsonl")
    r34_synth = _load_jsonl(R34_DIR / "synthetic-train.jsonl")
    strata = json.loads(PILOT_EVAL_STRATA.read_text(encoding="utf-8"))
    excluded_ids = {
        did
        for did, meta in strata.items()
        if isinstance(meta, dict)
        and meta.get("stratum") in ("heldout_unseen", "val_novel", "val_seen")
    }

    # Unique leak-free base templates (1 per template) for Gate A and Gate 1 novelty reference.
    seen_tpl: set[str] = set()
    base_unique: list[dict[str, Any]] = []
    safe_r34: list[dict[str, Any]] = []
    for rec in r34_synth:
        sid = str(rec.get("sourceDocumentId") or "")
        if sid in excluded_ids:
            continue
        safe_r34.append(rec)
        if sid not in seen_tpl:
            seen_tpl.add(sid)
            base_unique.append(rec)

    ref_fps = np.vstack([extract_spatial_audit_features(r)[1] for r in base_unique])
    ref_fps = ref_fps / np.maximum(np.linalg.norm(ref_fps, axis=1, keepdims=True), 1e-8)

    gate2_panel = _load_gate2_panel(limit=150)
    unseen_real_eval = [r for r in real_train if r["documentId"] in excluded_ids] + val_real

    # Sample matched `n_arm` batches from Zone-Mix, Quadrant-Mix, and Boutique-Elastic!
    pool = HybridTemplatePool.from_jsonl_sources(
        synthetic_paths=[PRE_JITTER_B3],
        real_train_path=R34_DIR / "real-train.jsonl",
        max_descendants_per_template=8,
        exclude_template_ids=excluded_ids,
    )
    jpol = PaddleLayoutJitterPolicy(seed=args.seed)
    zm_docs, _ = pool.sample_batch(
        n_templates=n_arm,
        mode="zone_mix",
        descendants_per_template=1,
        jitter_policy=jpol,
        seed=args.seed + 1,
    )
    qm_docs, _ = pool.sample_batch(
        n_templates=n_arm,
        mode="quadrant_mix",
        descendants_per_template=1,
        jitter_policy=jpol,
        seed=args.seed + 2,
    )
    qe_docs, _ = pool.sample_batch(
        n_templates=n_arm,
        mode="boutique_elastic",
        descendants_per_template=1,
        container_bucket_weights={"0_ctr": 0.12, "1_ctr": 0.48, "2_4_ctr": 0.28, "5plus_ctr": 0.12},
        page_bucket_weights={"1_page": 0.35, "2_page": 0.40, "3plus_page": 0.25},
        jitter_policy=jpol,
        seed=args.seed + 3,
    )

    rng = random.Random(args.seed + 9)
    base_sample = rng.sample(safe_r34, min(2 * n_arm, len(safe_r34)))
    third = n_arm // 3
    portfolio_docs = zm_docs[:third] + qe_docs[:third] + track3_eval[: (n_arm - 2 * third)]

    arms: list[tuple[str, list[dict[str, Any]]]] = [
        ("Base R34 Only", base_sample[:n_arm]),
        ("Zone-Mix v2.3", zm_docs[:n_arm]),
        ("Quadrant-Mix v1", qm_docs[:n_arm]),
        ("Boutique-Elastic QM", qe_docs[:n_arm]),
        ("Track 3 Macro-CVAE", track3_eval[:n_arm]),
        *([("Macro-Flow (Upg A+B)", flow_eval[:n_arm])] if flow_eval else []),
        ("Portfolio (ZM+QE+T3)", portfolio_docs),
    ]

    # Pre-compute Base-only Gate C baseline (matched `2 * n_arm` total training docs!).
    base_c = run_tstr_unseen_transfer_benchmark(
        train_records=base_sample[: 2 * n_arm],
        unseen_real_records=unseen_real_eval,
        seed=args.seed,
    )
    base_c_f1 = base_c["unseen_real_macro_f1_9roles"]

    results: dict[str, Any] = {
        "n_per_arm": n_arm,
        "n_gate2_unseen": len(gate2_panel),
        "n_unseen_real_eval": len(unseen_real_eval),
        "arms": {},
    }

    print("\n" + "=" * 116)
    print(
        f"HEAD-TO-HEAD 4-GATE GENERATOR RACE (matched n={n_arm}/arm | "
        f"Gate A: {len(gate2_panel)} unseen boutique | Gate C: {len(unseen_real_eval)} unseen real)"
    )
    print("=" * 116)
    print(
        f"  {'Generator Arm':22s} | {'G1 AUC':>6s} {'Div':>5s} {'Nov%':>5s} | "
        f"{'GA dSim':>7s} {'GA dUnc':>7s} {'Imp%':>5s} | "
        f"{'GB Grd':>6s} {'GB Sem':>6s} | {'GC F1':>6s} {'GC dF1':>7s}"
    )
    print("-" * 116)

    for name, docs in arms:
        g1 = run_gate1_discriminator_and_novelty(
            real_records=real_train,
            candidate_records=docs,
            existing_template_fps=ref_fps,
            seed=args.seed,
        )
        ga = compute_unseen_layout_coverage(
            unseen_records=gate2_panel,
            base_records=base_unique,
            candidate_records=docs,
        )
        gb = run_forensic_purity_audit(docs)
        if name == "Base R34 Only":
            gc = base_c
        else:
            gc = run_tstr_unseen_transfer_benchmark(
                train_records=base_sample[:n_arm] + docs[:n_arm],
                unseen_real_records=unseen_real_eval,
                seed=args.seed,
            )
        gc_f1 = gc["unseen_real_macro_f1_9roles"]
        gc_delta = round(gc_f1 - base_c_f1, 4)

        vr = gb["violation_rates_pct"]
        sem_err = sum(
            vr.get(k, 0.0)
            for k in (
                "brand_conflict",
                "exporter_country_conflict",
                "consignee_country_conflict",
                "corridor_conflict",
                "negotiability_conflict",
                "rider_bl_conflict",
            )
        )
        results["arms"][name] = {
            "gate1": g1,
            "gate_a": ga,
            "gate_b": gb,
            "gate_c": gc,
            "gate_c_delta_vs_base": gc_delta,
        }
        print(
            f"  {name:22s} | {g1['discriminator_cv_auc_mean']:6.4f} "
            f"{g1['within_layout_diversity']:5.3f} "
            f"{g1['pct_distinct_from_ref_sim_lt_085']:5.1f} | "
            f"{ga['delta_mean_max_sim']:+7.4f} {ga['delta_uncovered_lt_065_pp']:+6.2f}p "
            f"{ga['pct_unseen_improved']:5.1f} | "
            f"{vr.get('grounding_failure', 0.0):5.1f}% {sem_err:5.1f}% | "
            f"{gc_f1:6.4f} {gc_delta:+7.4f}"
        )

    print("=" * 116)
    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_path = Path(args.out_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved head-to-head comparison to: {out_path}\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
