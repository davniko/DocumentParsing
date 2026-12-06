"""Macro-Layout OT-CFM Flow Training, Realization, Visual Audit & 4-Gate Benchmark (v3 DiT + MLP).

Supports both:
  - `--backbone dit` (Proposal #1 default): 21-fine-slot Set-Transformer / DiT OT-CFM
    (`MacroLayoutDiTFlow`, 258-D token state, AdaLN-Zero cross-slot self-attention, native
    presence-masked loss for optional slots, 21-slot LACE overlap/hierarchy penalties).
  - `--backbone mlp`: 148-D AdaLN Residual MLP OT-CFM (`MacroLayoutFlow`).

v3 Dataset Extraction Upgrades:
  1. 100% Gold-Raster Snapping: joins `doc_<id> -> pdf_<source_sha256>` via
     `artifacts/paddle-migration/r30-full-rebase-20261102/sources/` so all 490 gold docs get
     visual ruled-line & cell snapping alongside silver/recovered docs.
  2. Cross-ID Zero-Leakage Firewall: filters out any silver/mining `pdf_<sha>` that resolves
     to an excluded eval doc (170), Gate-2 doc (150), or duplicate gold doc (490).
  3. 158 Leak-Free Rejection Recovery (`--recover-unlabeled-mining`): recovers the 158 hardest
     leak-free real B/Ls rejected during R33 silver-mining via visual-cell + caption extraction.
  4. 3-Way Page Buckets (`1_page` / `2_page` / `3plus_page`) + Balanced Donor Realization.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy  # noqa: E402
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool  # noqa: E402
from document_ocr.synthesis.direct_layout.macro_layout.extractor import (  # noqa: E402
    build_doc_to_raster_id_map,
    extract_dataset_blueprints,
    load_ppocr_records_by_ids,
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (  # noqa: E402
    MacroLayoutDiTConfig,
    MacroLayoutFlowConfig,
    sample_dit_flow_blueprints,
    sample_flow_blueprints,
    save_macro_dit_flow_checkpoint,
    save_macro_flow_checkpoint,
    train_macro_dit_flow,
    train_macro_layout_flow,
)
from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (  # noqa: E402
    FlowOptimizerConfig,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (  # noqa: E402
    RealizationConfig,
    realize_blueprint_batch,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
    FINE_SLOT_NAMES,
    MACRO_ZONE_NAMES,
    MacroLayoutBlueprint,
    compute_fine_slot_overlap_area,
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
from document_ocr.training.tasks import get_training_task  # noqa: E402
from scripts.train_and_eval_macro_layout import (  # noqa: E402
    CORPUS_SPLITS,
    PILOT_EVAL_STRATA,
    PPOCR_1918_DIR,
    PRE_JITTER_B3,
    R34_DIR,
    _load_gate2_unseen_panel,
    _load_jsonl,
    _sample_target_conditions,
)

R30_SOURCES_DIR = _PROJECT_ROOT / "artifacts/paddle-migration/r30-full-rebase-20261102/sources"


def _distribution_fidelity_stats(
    real_bps: list[MacroLayoutBlueprint],
    sampled_bps: list[MacroLayoutBlueprint],
    *,
    backbone: str,
) -> dict[str, Any]:
    """Measure variance preservation & tail coverage of Flow samples vs. real blueprints."""
    # Always compute apples-to-apples 148-D coarse metrics for direct comparison vs v1 MLP.
    r_mat = np.vstack([bp.to_flow_feature_vector() for bp in real_bps])
    s_mat = np.vstack([bp.to_flow_feature_vector() for bp in sampled_bps])
    active = r_mat.std(axis=0) > 1e-4
    ratios = s_mat.std(axis=0)[active] / r_mat.std(axis=0)[active]

    box_idx = [z * 10 + k for z in range(10) for k in (1, 2, 3, 4)] + list(range(100, 110))
    r_box = r_mat[:, box_idx]
    s_box = s_mat[:, box_idx]
    nn_l1 = np.abs(r_box[:, None, :] - s_box[None, :, :]).mean(axis=2).min(axis=1)

    stats: dict[str, Any] = {
        "std_ratio_mean": round(float(ratios.mean()), 3),
        "std_ratio_p50": round(float(np.median(ratios)), 3),
        "blueprint_nn_l1_mean": round(float(nn_l1.mean()), 4),
        "real_aspect_p05_50_95": [
            round(float(v), 3)
            for v in np.percentile([b.page_aspect_ratio for b in real_bps], [5, 50, 95])
        ],
        "flow_aspect_p05_50_95": [
            round(float(v), 3)
            for v in np.percentile([b.page_aspect_ratio for b in sampled_bps], [5, 50, 95])
        ],
        "real_bl_x1_p05_50_95": [
            round(float(v), 3)
            for v in np.percentile([b.zones["bl_number"].x1 for b in real_bps], [5, 50, 95])
        ],
        "flow_bl_x1_p05_50_95": [
            round(float(v), 3)
            for v in np.percentile([b.zones["bl_number"].x1 for b in sampled_bps], [5, 50, 95])
        ],
        "real_upper_topology_dist": dict(Counter(b.upper_topology for b in real_bps)),
        "flow_upper_topology_dist": dict(Counter(b.upper_topology for b in sampled_bps)),
        "real_page_bucket_dist": dict(Counter(b.condition.page_bucket for b in real_bps)),
        "flow_page_bucket_dist": dict(Counter(b.condition.page_bucket for b in sampled_bps)),
    }
    if backbone == "dit" and all(b.fine_slots for b in real_bps) and all(
        b.fine_slots for b in sampled_bps
    ):
        rd = np.vstack([b.to_dit_flow_vector() for b in real_bps])
        sd = np.vstack([b.to_dit_flow_vector() for b in sampled_bps])
        d_act = rd.std(axis=0) > 1e-4
        d_rat = sd.std(axis=0)[d_act] / rd.std(axis=0)[d_act]
        stats["dit_258d_std_ratio_mean"] = round(float(d_rat.mean()), 3)
        stats["dit_258d_std_ratio_p50"] = round(float(np.median(d_rat)), 3)
    return stats


def _print_scoreboard(report: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print(
        f"MACRO-LAYOUT FLOW ({report['backbone'].upper()}) + DUAL-TOPOLOGY REALIZER"
        " — 4-GATE SCOREBOARD"
    )
    print("=" * 96)
    ext = report["extraction"]
    tr = report["flow_training"]
    fid = report["distribution_fidelity"]
    rl = report["realization"]
    sb = report["sampled_blueprints"]
    print(
        f"Blueprints Extracted : {ext['total_blueprints']} "
        f"(gold={ext['gold_blueprints']}, silver={ext['silver_blueprints']}, "
        f"recovered={ext['recovered_unlabeled_blueprints']}) | "
        f"snapped zones={ext['pct_zones_visual_snapped']:.1f}%, "
        f"fine_slots={ext['pct_fine_slots_visual_snapped']:.1f}%"
    )
    print(
        f"Model                : {tr['model_family']} | {tr['n_params']:,} params | "
        f"epochs={tr['config']['epochs']} | best_epoch={tr.get('best_epoch')} | "
        f"best_val_vel_mse={tr['best_val_vel_mse']:.5f} | "
        f"time={tr['elapsed_seconds']:.1f}s ({tr['device']})"
    )
    print(
        f"Distribution Fidelity: coarse_std_ratio={fid['std_ratio_mean']:.3f} "
        f"(p50={fid['std_ratio_p50']:.3f}) | bp_NN_L1={fid['blueprint_nn_l1_mean']:.4f} | "
        f"sample_s={sb['sampling_seconds']:.2f}s"
    )
    print(
        f"Realized Gate-0+B    : {rl['realized_docs']}/{rl['requested_blueprints']} "
        f"({rl['realize_accept_rate_pct']:.1f}% accept) | "
        f"pages={rl['page_bucket_dist']} | "
        f"donors={rl['unique_donors_used']} (max_use={rl['max_single_donor_uses']}) | "
        f"bp_ov={sb['mean_overlap_area']:.6f} / fine_ov={sb['mean_fine_slot_overlap_area']:.6f}"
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
            f"         Base + Macro-Flow    : mean_max_sim={bp['mean_max_sim']:.4f} "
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
            f"total_clean={gb['total_clean_docs_pct']:.2f}% | "
            f"col={vr.get('severe_box_collision', 0.0):.1f}% | "
            f"dup={vr.get('duplicate_cargo_header', 0.0):.1f}% | "
            f"grd={vr.get('grounding_failure', 0.0):.1f}% | "
            f"exp={vr.get('exporter_country_conflict', 0.0):.1f}% | "
            f"brand={vr.get('brand_conflict', 0.0):.1f}%"
        )
    if "gate_c_tstr" in report:
        gc = report["gate_c_tstr"]
        b_f1 = gc["base_only"]["unseen_real_macro_f1_9roles"]
        m_f1 = gc["base_plus_flow"]["unseen_real_macro_f1_9roles"]
        print(
            f"[Gate C] TSTR Zero-Shot 9-Role Unseen Transfer Macro-F1:\n"
            f"         Base R34 Only        : {b_f1:.4f}\n"
            f"         Base + Macro-Flow    : {m_f1:.4f} ({gc['delta_macro_f1']:+.4f})"
        )
    print("=" * 96 + "\n", flush=True)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train & benchmark v3 MacroLayoutDiTFlow / MLP Flow.")
    p.add_argument("--backbone", choices=("dit", "mlp"), default="dit")
    p.add_argument("--out-dir", default=str(_PROJECT_ROOT / "artifacts/macro-layout-flow-v3"))
    p.add_argument(
        "--silver-jsonl",
        default=str(_PROJECT_ROOT / "artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl"),
    )
    p.add_argument("--r30-sources-dir", default=str(R30_SOURCES_DIR))
    p.add_argument("--no-recover-unlabeled-mining", action="store_true")
    p.add_argument("--reuse-blueprints", default="")
    p.add_argument("--no-visual-cells", action="store_true")
    p.add_argument("--epochs", type=int, default=240)
    p.add_argument(
        "--optimizer",
        choices=("schedule_free_adamw", "adamw"),
        default="schedule_free_adamw",
    )
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--sf-warmup-steps", type=int, default=None)
    p.add_argument("--sf-warmup-fraction", type=float, default=0.05)
    p.add_argument("--sf-r", type=float, default=0.0)
    p.add_argument("--sf-weight-lr-power", type=float, default=2.0)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-sample-blueprints", type=int, default=650)
    p.add_argument("--ode-steps", type=int, default=24)
    p.add_argument("--cfg-scale", type=float, default=1.35)
    p.add_argument("--min-novelty", type=float, default=0.018)
    p.add_argument("--max-donor-uses", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-renders", type=int, default=10)
    p.add_argument("--skip-gates", action="store_true")
    p.add_argument("--seed", type=int, default=3741)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t_all = time.perf_counter()
    tracemalloc.start()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    excluded_ids: set[str] = set()
    if PILOT_EVAL_STRATA.exists():
        strata = json.loads(PILOT_EVAL_STRATA.read_text(encoding="utf-8"))
        excluded_ids = {
            did
            for did, meta in strata.items()
            if isinstance(meta, dict)
            and meta.get("stratum") in ("heldout_unseen", "val_novel", "val_seen")
        }

    # Resolve exact `doc_<id> -> pdf_<sha256>` mapping for gold raster snapping + cross-ID firewall.
    raster_id_map: dict[str, str] = {}
    r30_dir = Path(args.r30_sources_dir).resolve()
    if r30_dir.is_dir():
        raster_id_map = build_doc_to_raster_id_map(r30_dir)
    excluded_pdf_ids = {raster_id_map[d] for d in excluded_ids if d in raster_id_map}

    t0 = time.perf_counter()
    leakage_audit: dict[str, int] = {
        "silver_eval_overlaps_removed": 0,
        "silver_gold_duplicates_removed": 0,
        "recovered_eval_overlaps_removed": 0,
        "recovered_gate2_overlaps_removed": 0,
    }
    if args.reuse_blueprints:
        bp_in = Path(args.reuse_blueprints).resolve()
        if not bp_in.exists():
            raise FileNotFoundError(f"Cached blueprints not found: {bp_in}")
        all_bps = [
            MacroLayoutBlueprint.model_validate_json(line)
            for line in bp_in.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        gold_bps = [b for b in all_bps if b.label_source == "gold_real"]
        silver_bps = [b for b in all_bps if b.label_source == "silver_r33"]
        recovered_bps = [b for b in all_bps if b.label_source == "visual_caption_unlabeled"]
    else:
        rasters_root = None if args.no_visual_cells else (PPOCR_1918_DIR / "rasters")
        gold_records = [r for r in real_train if r["documentId"] not in excluded_ids]
        gold_pdf_ids = {
            raster_id_map[r["documentId"]]
            for r in gold_records
            if r["documentId"] in raster_id_map
        }
        print(
            f"[Stage 1] Extracting gold blueprints from {len(gold_records)} real-train docs "
            f"(raster_map={len(gold_pdf_ids)}/{len(gold_records)})...",
            flush=True,
        )
        gold_bps = extract_dataset_blueprints(
            gold_records,
            label_source="gold_real",
            rasters_root=rasters_root,
            raster_id_map=raster_id_map,
        )

        gate2_pdf_ids: set[str] = set()
        mining_pdf_ids: list[str] = []
        if CORPUS_SPLITS.exists():
            splits = json.loads(CORPUS_SPLITS.read_text(encoding="utf-8"))
            gate2_pdf_ids = set(splits.get("gate2_selected_pdf_ids") or [])
            mining_pdf_ids = list(splits.get("leak_free_mining_pdf_ids") or [])

        silver_bps: list[MacroLayoutBlueprint] = []
        raw_silver_ids: set[str] = set()
        if args.silver_jsonl:
            silver_path = Path(args.silver_jsonl).resolve()
            if not silver_path.exists():
                raise FileNotFoundError(f"Silver JSONL not found: {silver_path}")
            silver_raw = _load_jsonl(silver_path)
            raw_silver_ids = {str(r["documentId"]) for r in silver_raw}
            clean_silver: list[dict[str, Any]] = []
            for r in silver_raw:
                pid = str(r["documentId"])
                if pid in excluded_pdf_ids or pid in gate2_pdf_ids:
                    leakage_audit["silver_eval_overlaps_removed"] += 1
                    continue
                if pid in gold_pdf_ids:
                    leakage_audit["silver_gold_duplicates_removed"] += 1
                    continue
                clean_silver.append(r)
            print(
                f"[Stage 1] Extracting silver blueprints from {len(clean_silver)} leak-free docs "
                f"(removed {leakage_audit['silver_eval_overlaps_removed']} eval + "
                f"{leakage_audit['silver_gold_duplicates_removed']} gold dupes)...",
                flush=True,
            )
            silver_bps = extract_dataset_blueprints(
                clean_silver,
                label_source="silver_r33",
                rasters_root=rasters_root,
            )

        recovered_bps: list[MacroLayoutBlueprint] = []
        if not args.no_recover_unlabeled_mining and mining_pdf_ids:
            rejected_ids = [pid for pid in mining_pdf_ids if pid not in raw_silver_ids]
            clean_rej_ids: list[str] = []
            for pid in rejected_ids:
                if pid in excluded_pdf_ids or pid in gold_pdf_ids:
                    leakage_audit["recovered_eval_overlaps_removed"] += 1
                    continue
                if pid in gate2_pdf_ids:
                    leakage_audit["recovered_gate2_overlaps_removed"] += 1
                    continue
                clean_rej_ids.append(pid)
            print(
                f"[Stage 1] Recovering {len(clean_rej_ids)} leak-free unlabeled mining PDFs "
                f"(visual+caption 21-slot extraction)...",
                flush=True,
            )
            rej_records = load_ppocr_records_by_ids(PPOCR_1918_DIR, clean_rej_ids)
            recovered_bps = extract_dataset_blueprints(
                rej_records,
                label_source="visual_caption_unlabeled",
                rasters_root=rasters_root,
            )

        all_bps = gold_bps + silver_bps + recovered_bps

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
    n_fine_present = sum(
        1
        for bp in all_bps
        for s in FINE_SLOT_NAMES
        if s in bp.fine_slots and bp.fine_slots[s].present
    )
    n_fine_snapped = sum(
        1
        for bp in all_bps
        for s in FINE_SLOT_NAMES
        if s in bp.fine_slots and bp.fine_slots[s].present and bp.fine_slots[s].visual_cell_snapped
    )
    n_docs_with_visual_cells = sum(1 for bp in all_bps if bp.visual_cell_count > 0)
    ext_stats = {
        "total_blueprints": len(all_bps),
        "gold_blueprints": len(gold_bps),
        "silver_blueprints": len(silver_bps),
        "recovered_unlabeled_blueprints": len(recovered_bps),
        "docs_with_visual_cells": n_docs_with_visual_cells,
        "pct_docs_with_visual_cells": round(
            100.0 * n_docs_with_visual_cells / max(len(all_bps), 1), 1
        ),
        "pct_zones_visual_snapped": round(100.0 * n_zone_snapped / max(n_zone_present, 1), 1),
        "pct_fine_slots_visual_snapped": round(100.0 * n_fine_snapped / max(n_fine_present, 1), 1),
        "upper_topology_dist": dict(Counter(bp.upper_topology for bp in all_bps)),
        "page_bucket_dist": dict(Counter(bp.condition.page_bucket for bp in all_bps)),
        "leakage_audit": leakage_audit,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    # 2. Train Flow Matching Model (DiT 21-slot or MLP 148-D)
    opt_cfg = FlowOptimizerConfig(
        name=args.optimizer,
        warmup_steps=args.sf_warmup_steps,
        warmup_fraction=args.sf_warmup_fraction,
        r=args.sf_r,
        weight_lr_power=args.sf_weight_lr_power,
    )
    print(
        f"[Stage 2] Training {args.backbone.upper()} Flow on {len(all_bps)} blueprints "
        f"({args.device}, epochs={args.epochs}, opt={args.optimizer})...",
        flush=True,
    )
    if args.backbone == "dit":
        dit_cfg = MacroLayoutDiTConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            epochs=args.epochs,
            learning_rate=args.lr if args.lr is not None else MacroLayoutDiTConfig.learning_rate,
            weight_decay=args.weight_decay,
            optimizer=opt_cfg,
            seed=args.seed,
        )
        dit_model, train_report = train_macro_dit_flow(all_bps, config=dit_cfg, device=args.device)
        save_macro_dit_flow_checkpoint(dit_model, train_report, out_dir / "checkpoint")
    else:
        flow_cfg = MacroLayoutFlowConfig(
            epochs=args.epochs,
            learning_rate=args.lr if args.lr is not None else MacroLayoutFlowConfig.learning_rate,
            weight_decay=args.weight_decay,
            optimizer=opt_cfg,
            seed=args.seed,
        )
        mlp_model, train_report = train_macro_layout_flow(
            all_bps, config=flow_cfg, device=args.device
        )
        save_macro_flow_checkpoint(mlp_model, train_report, out_dir / "checkpoint")

    # 3. Sample diverse novel conditional blueprints via Heun RK2 + CFG
    print(
        f"[Stage 3] Sampling {args.n_sample_blueprints} blueprints "
        f"(steps={args.ode_steps}, cfg={args.cfg_scale})...",
        flush=True,
    )
    target_conds = _sample_target_conditions(args.n_sample_blueprints, seed=args.seed + 11)
    t_samp = time.perf_counter()
    if args.backbone == "dit":
        sampled_bps = sample_dit_flow_blueprints(
            dit_model,
            target_conds,
            n_steps=args.ode_steps,
            cfg_scale=args.cfg_scale,
            seed=args.seed + 22,
            device=args.device,
            reference_blueprints=all_bps,
            min_l1_novelty=args.min_novelty,
            id_prefix="macro_dit_v3",
        )
    else:
        sampled_bps = sample_flow_blueprints(
            mlp_model,
            target_conds,
            n_steps=args.ode_steps,
            cfg_scale=args.cfg_scale,
            seed=args.seed + 22,
            device=args.device,
            reference_blueprints=all_bps,
            min_l1_novelty=args.min_novelty,
            id_prefix="macro_flow_v3",
        )
    sampling_seconds = time.perf_counter() - t_samp

    overlaps = [compute_zone_overlap_area(bp.zones) for bp in sampled_bps]
    fine_overlaps = [compute_fine_slot_overlap_area(bp.fine_slots) for bp in sampled_bps]
    sampled_stats = {
        "n_sampled": len(sampled_bps),
        "sampling_seconds": round(sampling_seconds, 3),
        "blueprints_per_second": round(len(sampled_bps) / max(sampling_seconds, 1e-4), 1),
        "mean_overlap_area": round(float(np.mean(overlaps)), 6),
        "max_overlap_area": round(float(np.max(overlaps)), 6),
        "pct_zero_overlap": round(100.0 * float(np.mean([o < 1e-6 for o in overlaps])), 1),
        "mean_fine_slot_overlap_area": round(float(np.mean(fine_overlaps)), 6),
        "max_fine_slot_overlap_area": round(float(np.max(fine_overlaps)), 6),
    }
    dist_fid = _distribution_fidelity_stats(all_bps, sampled_bps, backbone=args.backbone)

    # 4. Realize via Upgrade B Dual-Topology Realizer (with balanced donor uses)
    print("[Stage 4] Indexing leak-free HybridTemplatePool and realizing blueprints...", flush=True)
    pool = HybridTemplatePool.from_jsonl_sources(
        synthetic_paths=[PRE_JITTER_B3],
        real_train_path=R34_DIR / "real-train.jsonl",
        max_descendants_per_template=8,
        exclude_template_ids=excluded_ids,
    )
    jitter_pol = PaddleLayoutJitterPolicy(seed=args.seed + 33)
    realize_cfg = RealizationConfig(
        max_donor_uses=args.max_donor_uses if args.max_donor_uses > 0 else None,
    )
    realized_docs, realize_stats = realize_blueprint_batch(
        sampled_bps,
        pool,
        seed=args.seed + 44,
        config=realize_cfg,
        jitter_policy=jitter_pol,
    )
    r33_task = get_training_task("bill_of_lading_extraction_r33_reduced_direct")
    for rec in realized_docs:
        r33_task.canonicalize(rec["target"])

    gen_path = out_dir / "generated-flow-samples.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for rec in realized_docs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths: list[str] = []
    for idx, rec in enumerate(realized_docs[: args.n_renders]):
        topo = rec.get("upperTopology", "")
        n_pg = len(rec.get("pages") or [])
        img = render_page_image(
            rec,
            page_index=0,
            header_title=f"DiT-Flow #{idx + 1} [{topo} | {n_pg}p] | {rec['documentId']}",
        )
        p_out = renders_dir / f"macro_flow_{idx + 1:02d}_p0.png"
        img.save(p_out)
        rendered_paths.append(str(p_out))

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report: dict[str, Any] = {
        "backbone": args.backbone,
        "extraction": ext_stats,
        "flow_training": train_report,
        "distribution_fidelity": dist_fid,
        "sampled_blueprints": sampled_stats,
        "realization": realize_stats,
        "rendered_pngs": rendered_paths,
        "generated_jsonl": str(gen_path),
        "peak_python_memory_mb": round(peak_mem_bytes / (1024.0 * 1024.0), 1),
    }

    # 5. Full 4-Gate Zero-Training Benchmark
    if not args.skip_gates and len(realized_docs) >= 20:
        print("[Stage 5] Running 4-Gate Zero-Training Validation (Gates 1, A, B, C)...", flush=True)
        r34_synth = _load_jsonl(R34_DIR / "synthetic-train.jsonl")
        rng = random.Random(args.seed + 55)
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
                "base_plus_flow": mixed_c,
                "delta_macro_f1": round(
                    mixed_c["unseen_real_macro_f1_9roles"]
                    - base_only_c["unseen_real_macro_f1_9roles"],
                    4,
                ),
            }

    report["total_elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    summary_path = out_dir / "macro-layout-flow-summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_scoreboard(report)
    print(f"Full JSON report saved to: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
