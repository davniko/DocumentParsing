"""Track 3 End-to-End Macro-Layout CVAE Training, Realization, Visual Audit & 4-Gate Benchmark.

Stages:
  1. Extracts `MacroLayoutBlueprint`s from 600 gold `real-train.jsonl` docs (+ optional silver
     R33-labeled 885 leak-free mining pool docs with pure-NumPy/PIL visual ruled-line form-cell
     detection and optional PaddleX `PP-DocLayout` JSON boxes).
  2. Trains `MacroLayoutCVAE` (`~1.6M` params, ~1-3 min on GPU / ~30-60s on CPU for small epochs).
  3. Samples novel conditional boutique-HBL + multi-regime macro blueprints with explicit L1
     novelty filtering and deterministic zero-overlap projection.
  4. Realizes blueprints into Gate-0-grounded real-OCR synthetic B/Ls via `realize_blueprint_batch`
     using strictly leak-free donors from `HybridTemplatePool`.
  5. Renders 6 visual audit PNGs and evaluates on the full 4-Gate Zero-Training Scoreboard
     (Gate 1 Realism AUC, Gate A 150-doc Gate-2 Unseen Boutique Coverage, Gate B Forensic Purity,
     Gate C TSTR 9-Role Zero-Shot Transfer Macro-F1), printing an immediate stdout overview!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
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
from document_ocr.synthesis.direct_layout.macro_layout.extractor import (  # noqa: E402
    extract_dataset_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.model import (  # noqa: E402
    MacroLayoutTrainConfig,
    sample_macro_blueprints,
    save_macro_layout_checkpoint,
    train_macro_layout_cvae,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (  # noqa: E402
    RealizationConfig,
    realize_blueprint_batch,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
    MACRO_ZONE_NAMES,
    LayoutCondition,
    MacroLayoutBlueprint,
    compute_zone_overlap_area,
)
from document_ocr.synthesis.direct_layout.pretrain_validation import (  # noqa: E402
    compute_unseen_layout_coverage,
    run_forensic_purity_audit,
    run_tstr_unseen_transfer_benchmark,
)
from document_ocr.synthesis.direct_layout.realism_audit import (  # noqa: E402
    extract_spatial_audit_features,
    run_gate1_discriminator_and_novelty,
)
from document_ocr.synthesis.direct_layout.visualizer import render_page_image  # noqa: E402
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


def _load_gate2_unseen_panel(
    splits_path: Path, ppocr_dir: Path, limit: int = 150
) -> list[dict[str, Any]]:
    """Load the 150 strictly unseen Gate-2 boutique B/Ls directly from PaddleOCR page JSONs."""
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    pdf_ids = list(splits["gate2_selected_pdf_ids"])[:limit]
    pages_root = ppocr_dir / "pages"
    out: list[dict[str, Any]] = []
    for did in pdf_ids:
        doc_dir = pages_root / did
        if not doc_dir.is_dir():
            continue
        pfiles = sorted(doc_dir.glob("*.json"))
        pages: list[PaddlePage] = []
        for p_idx, pf in enumerate(pfiles):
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


def _sample_target_conditions(n: int, seed: int) -> list[LayoutCondition]:
    """Build a diverse conditioning mix matching real 1p/2p/3+p & container distributions."""
    rng = random.Random(seed)
    tiers = ["forwarder_hbl", "regional_liner", "major_liner"]
    tier_w = [0.60, 0.25, 0.15]
    pages = ["1_page", "2_page", "3plus_page"]
    page_w = [0.35, 0.40, 0.25]
    ctrs = ["0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"]
    ctr_w = [0.10, 0.48, 0.29, 0.13]
    negs = ["negotiable", "non_negotiable"]
    neg_w = [0.62, 0.38]
    corrs = ["egypt_acid", "uae", "other"]
    corr_w = [0.55, 0.18, 0.27]
    styles = ["ruled_grid", "semi_ruled", "open_text"]
    style_w = [0.50, 0.35, 0.15]

    conds: list[LayoutCondition] = []
    for _ in range(n):
        conds.append(
            LayoutCondition(
                carrier_tier=rng.choices(tiers, weights=tier_w, k=1)[0],  # type: ignore[arg-type]
                page_bucket=rng.choices(pages, weights=page_w, k=1)[0],  # type: ignore[arg-type]
                container_bucket=rng.choices(ctrs, weights=ctr_w, k=1)[0],  # type: ignore[arg-type]
                negotiability=rng.choices(negs, weights=neg_w, k=1)[0],  # type: ignore[arg-type]
                corridor=rng.choices(corrs, weights=corr_w, k=1)[0],  # type: ignore[arg-type]
                form_style=rng.choices(styles, weights=style_w, k=1)[0],  # type: ignore[arg-type]
            )
        )
    return conds


def _print_scoreboard(report: dict[str, Any]) -> None:
    print("\n" + "=" * 86)
    print("TRACK 3 LEARNED MACRO-LAYOUT GENERATOR PILOT — ZERO-TRAINING 4-GATE SCOREBOARD")
    print("=" * 86)
    ext = report["extraction"]
    tr = report["cvae_training"]
    rl = report["realization"]
    print(
        f"Blueprints Extracted : {ext['total_blueprints']} "
        f"(gold={ext['gold_blueprints']}, silver={ext['silver_blueprints']}, "
        f"visual_snapped_zones={ext['pct_zones_visual_snapped']:.1f}%, "
        f"logo_detected={ext['pct_logo_detected']:.1f}%, "
        f"stamp_detected={ext['pct_stamp_detected']:.1f}%)"
    )
    print(
        f"MacroLayoutCVAE      : {tr['n_params']:,} params | epochs={tr['config']['epochs']} | "
        f"best_val_recon={tr['best_val_recon']:.4f} | "
        f"time={tr['elapsed_seconds']:.1f}s ({tr['device']})"
    )
    print(
        f"Realized Gate-0 Docs : {rl['realized_docs']}/{rl['requested_blueprints']} "
        f"({rl['realize_accept_rate_pct']:.1f}% accept) | "
        f"mean_bp_overlap={report['sampled_blueprints']['mean_overlap_area']:.6f}"
    )

    if "gate1_realism" in report:
        g1 = report["gate1_realism"]
        print(
            f"\n[Gate 1] Realism AUC (0.50=ideal): {g1['discriminator_cv_auc_mean']:.4f} "
            f"+/- {g1['discriminator_cv_auc_std']:.4f} | "
            f"within_div={g1['within_layout_diversity']:.4f} "
            f"(real={g1['real_within_layout_diversity']:.4f}) | "
            f"novel_vs_ref<0.85={g1['pct_distinct_from_ref_sim_lt_085']:.1f}%"
        )
    if "gate_a_unseen_coverage" in report:
        ga = report["gate_a_unseen_coverage"]
        b = ga["base_only"]
        bp = ga["base_plus_candidate"]
        print(
            f"[Gate A] 150-Doc Unseen Boutique Coverage:\n"
            f"         Base R34 Only        : mean_max_sim={b['mean_max_sim']:.4f} | "
            f"well>=0.75={b['pct_well_covered_ge_075']:.1f}% | "
            f"uncovered<0.65={b['pct_uncovered_lt_065']:.1f}%\n"
            f"         Base + Macro-CVAE    : mean_max_sim={bp['mean_max_sim']:.4f} "
            f"({ga['delta_mean_max_sim']:+.4f}) | "
            f"well>=0.75={bp['pct_well_covered_ge_075']:.1f}% | "
            f"uncovered<0.65={bp['pct_uncovered_lt_065']:.1f}% "
            f"({ga['delta_uncovered_lt_065_pp']:+.2f}pp) | "
            f"docs_improved={ga['pct_unseen_improved']:.1f}%"
        )
    if "gate_b_purity" in report:
        gb = report["gate_b_purity"]
        vr = gb["violation_rates_pct"]
        print(
            f"[Gate B] Forensic Purity ({gb['n_audited']} docs): "
            f"grounding_fail={vr.get('grounding_failure', 0.0):.1f}% | "
            f"brand_conflict={vr.get('brand_conflict', 0.0):.1f}% | "
            f"exporter={vr.get('exporter_country_conflict', 0.0):.1f}% | "
            f"consignee={vr.get('consignee_country_conflict', 0.0):.1f}% | "
            f"corridor={vr.get('corridor_conflict', 0.0):.1f}% | "
            f"neg={vr.get('negotiability_conflict', 0.0):.1f}% | "
            f"rider_bl={vr.get('rider_bl_conflict', 0.0):.1f}%"
        )
    if "gate_c_tstr" in report:
        gc = report["gate_c_tstr"]
        b_f1 = gc["base_only"]["unseen_real_macro_f1_9roles"]
        m_f1 = gc["base_plus_macro"]["unseen_real_macro_f1_9roles"]
        print(
            f"[Gate C] TSTR Zero-Shot 9-Role Unseen Transfer Macro-F1:\n"
            f"         Base R34 Only        : {b_f1:.4f}\n"
            f"         Base + Macro-CVAE    : {m_f1:.4f} ({gc['delta_macro_f1']:+.4f})"
        )
    print("=" * 86 + "\n", flush=True)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train & benchmark Track 3 MacroLayoutCVAE.")
    p.add_argument(
        "--out-dir",
        default=str(_PROJECT_ROOT / "artifacts/macro-layout-pilot-v1"),
    )
    p.add_argument("--silver-jsonl", default="")
    p.add_argument("--paddlex-root", default="")
    p.add_argument("--no-visual-cells", action="store_true")
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--n-sample-blueprints", type=int, default=260)
    p.add_argument("--temperature", type=float, default=1.05)
    p.add_argument("--min-novelty", type=float, default=0.020)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-renders", type=int, default=6)
    p.add_argument("--skip-gates", action="store_true")
    p.add_argument("--seed", type=int, default=3541)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t_all = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract gold real-train blueprints (+ optional silver 885 with visual ruled-line cells).
    t0 = time.perf_counter()
    real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    # Exclude heldout Option-A eval clusters from donor pool if strata file exists!
    excluded_ids: set[str] = set()
    if PILOT_EVAL_STRATA.exists():
        strata = json.loads(PILOT_EVAL_STRATA.read_text(encoding="utf-8"))
        excluded_ids = {
            did
            for did, meta in strata.items()
            if isinstance(meta, dict)
            and meta.get("stratum") in ("heldout_unseen", "val_novel", "val_seen")
        }

    # Filter gold blueprints to strictly exclude Option-A heldout clusters so zero leakage exists!
    gold_records = [r for r in real_train if r["documentId"] not in excluded_ids]
    print(
        f"[Stage 1] Extracting gold blueprints from {len(gold_records)} real-train docs...",
        flush=True,
    )
    gold_bps = extract_dataset_blueprints(
        gold_records,
        label_source="gold_real",
        paddlex_root=Path(args.paddlex_root) if args.paddlex_root else None,
    )

    silver_bps: list[MacroLayoutBlueprint] = []
    if args.silver_jsonl:
        silver_path = Path(args.silver_jsonl).resolve()
        if not silver_path.exists():
            raise FileNotFoundError(f"Silver JSONL not found: {silver_path}")
        silver_records = _load_jsonl(silver_path)
        rasters_root = None if args.no_visual_cells else (PPOCR_1918_DIR / "rasters")
        print(
            f"[Stage 1] Extracting silver blueprints from {len(silver_records)} docs "
            f"(visual_cells={'ON' if rasters_root else 'OFF'})...",
            flush=True,
        )
        silver_bps = extract_dataset_blueprints(
            silver_records,
            label_source="silver_r33",
            rasters_root=rasters_root,
            paddlex_root=Path(args.paddlex_root) if args.paddlex_root else None,
        )

    all_bps = gold_bps + silver_bps
    with (out_dir / "extracted-blueprints.jsonl").open("w", encoding="utf-8") as fh:
        for bp in all_bps:
            fh.write(bp.model_dump_json() + "\n")

    n_zone_present = sum(1 for bp in all_bps for z in MACRO_ZONE_NAMES if bp.zones[z].present)
    n_zone_snapped = sum(
        1
        for bp in all_bps
        for z in MACRO_ZONE_NAMES
        if bp.zones[z].present and bp.zones[z].visual_cell_snapped
    )
    ext_stats = {
        "total_blueprints": len(all_bps),
        "gold_blueprints": len(gold_bps),
        "silver_blueprints": len(silver_bps),
        "pct_zones_visual_snapped": round(100.0 * n_zone_snapped / max(n_zone_present, 1), 1),
        "pct_logo_detected": round(
            100.0
            * sum(1 for bp in all_bps if bp.aux_slots.logo_rect is not None)
            / max(len(all_bps), 1),
            1,
        ),
        "pct_stamp_detected": round(
            100.0
            * sum(1 for bp in all_bps if bp.aux_slots.stamp_rect is not None)
            / max(len(all_bps), 1),
            1,
        ),
        "carrier_tier_dist": dict(Counter(bp.condition.carrier_tier for bp in all_bps)),
        "form_style_dist": dict(Counter(bp.condition.form_style for bp in all_bps)),
        "bl_placement_dist": dict(Counter(bp.aux_slots.bl_placement for bp in all_bps)),
        "notify_placement_dist": dict(Counter(bp.aux_slots.notify_placement for bp in all_bps)),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    # 2. Train MacroLayoutCVAE
    print(
        f"[Stage 2] Training MacroLayoutCVAE on {len(all_bps)} blueprints ({args.device})...",
        flush=True,
    )
    train_cfg = MacroLayoutTrainConfig(epochs=args.epochs, seed=args.seed)
    model, train_report = train_macro_layout_cvae(all_bps, config=train_cfg, device=args.device)
    save_macro_layout_checkpoint(model, train_report, out_dir / "checkpoint")

    # 3. Sample diverse novel conditional macro blueprints
    print(
        f"[Stage 3] Sampling {args.n_sample_blueprints} novel conditional blueprints...", flush=True
    )
    target_conds = _sample_target_conditions(args.n_sample_blueprints, seed=args.seed + 11)
    sampled_bps = sample_macro_blueprints(
        model,
        target_conds,
        temperature=args.temperature,
        seed=args.seed + 22,
        device=args.device,
        reference_blueprints=all_bps,
        min_l1_novelty=args.min_novelty,
        id_prefix="macro_cvae_v1",
    )
    overlaps = [compute_zone_overlap_area(bp.zones) for bp in sampled_bps]
    sampled_stats = {
        "n_sampled": len(sampled_bps),
        "mean_overlap_area": round(float(np.mean(overlaps)), 6),
        "max_overlap_area": round(float(np.max(overlaps)), 6),
        "pct_zero_overlap": round(100.0 * float(np.mean([o < 1e-6 for o in overlaps])), 1),
    }

    # 4. Realize sampled blueprints into Gate-0-grounded real-OCR B/Ls
    print("[Stage 4] Indexing leak-free HybridTemplatePool and realizing blueprints...", flush=True)
    pool = HybridTemplatePool.from_jsonl_sources(
        synthetic_paths=[PRE_JITTER_B3],
        real_train_path=R34_DIR / "real-train.jsonl",
        max_descendants_per_template=8,
        exclude_template_ids=excluded_ids,
    )
    jitter_pol = PaddleLayoutJitterPolicy(seed=args.seed + 33)
    realized_docs, realize_stats = realize_blueprint_batch(
        sampled_bps,
        pool,
        seed=args.seed + 44,
        config=RealizationConfig(),
        jitter_policy=jitter_pol,
    )
    gen_path = out_dir / "generated-macro-samples.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for rec in realized_docs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Render visual inspection PNGs
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths: list[str] = []
    for idx, rec in enumerate(realized_docs[: args.n_renders]):
        img = render_page_image(
            rec,
            page_index=0,
            header_title=f"Track 3 Macro-CVAE #{idx + 1} | {rec['documentId']}",
        )
        p_out = renders_dir / f"macro_cvae_{idx + 1:02d}_p0.png"
        img.save(p_out)
        rendered_paths.append(str(p_out))

    report: dict[str, Any] = {
        "extraction": ext_stats,
        "cvae_training": train_report,
        "sampled_blueprints": sampled_stats,
        "realization": realize_stats,
        "rendered_pngs": rendered_paths,
        "generated_jsonl": str(gen_path),
    }

    # 5. Full 4-Gate Zero-Training Benchmark
    if not args.skip_gates and len(realized_docs) >= 20:
        print("[Stage 5] Running 4-Gate Zero-Training Validation (Gates 1, A, B, C)...", flush=True)
        r34_synth = _load_jsonl(R34_DIR / "synthetic-train.jsonl")
        rng = random.Random(args.seed + 55)
        # Representative base-R34 sample (1 doc per template) for Gates 1/A/C comparison.
        seen_tpl: set[str] = set()
        base_unique: list[dict[str, Any]] = []
        for rec in r34_synth:
            sid = str(rec.get("sourceDocumentId") or "")
            if sid not in seen_tpl and sid not in excluded_ids:
                seen_tpl.add(sid)
                base_unique.append(rec)
        base_sample_c = rng.sample(r34_synth, min(600, len(r34_synth)))

        ref_fps = np.vstack([extract_spatial_audit_features(r)[1] for r in base_unique])
        ref_fps = ref_fps / np.maximum(np.linalg.norm(ref_fps, axis=1, keepdims=True), 1e-8)

        report["gate1_realism"] = run_gate1_discriminator_and_novelty(
            real_records=real_train,
            candidate_records=realized_docs,
            existing_template_fps=ref_fps,
            seed=args.seed,
        )

        if CORPUS_SPLITS.exists() and (PPOCR_1918_DIR / "pages").is_dir():
            gate2_panel = _load_gate2_unseen_panel(CORPUS_SPLITS, PPOCR_1918_DIR, limit=150)
            if gate2_panel:
                report["gate_a_unseen_coverage"] = compute_unseen_layout_coverage(
                    unseen_records=gate2_panel,
                    base_records=base_unique,
                    candidate_records=realized_docs,
                )

        report["gate_b_purity"] = run_forensic_purity_audit(realized_docs)

        # Gate C: TSTR zero-shot 9-role transfer onto strictly unseen real clusters!
        val_real = _load_jsonl(R34_DIR / "validation.jsonl")
        unseen_eval_real = [r for r in real_train if r["documentId"] in excluded_ids] + val_real
        if unseen_eval_real:
            n_half = min(len(realized_docs), len(base_sample_c) // 2)
            base_only_c = run_tstr_unseen_transfer_benchmark(
                train_records=base_sample_c[: 2 * n_half],
                unseen_real_records=unseen_eval_real,
                seed=args.seed,
            )
            mixed_c = run_tstr_unseen_transfer_benchmark(
                train_records=base_sample_c[:n_half] + realized_docs[:n_half],
                unseen_real_records=unseen_eval_real,
                seed=args.seed,
            )
            report["gate_c_tstr"] = {
                "base_only": base_only_c,
                "base_plus_macro": mixed_c,
                "delta_macro_f1": round(
                    mixed_c["unseen_real_macro_f1_9roles"]
                    - base_only_c["unseen_real_macro_f1_9roles"],
                    4,
                ),
            }

    report["total_elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    summary_path = out_dir / "macro-layout-pilot-summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_scoreboard(report)
    print(f"Full JSON report saved to: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
