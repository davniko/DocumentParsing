"""Proposal #2 CLI: Flow Inpainting & Failure-Mode Targeted Augmentation (`FlowEdit`).

Once error analysis on a KIE training run flags hard/failed real template IDs, this CLI lets you
generate targeted geometric neighbors or partially-pinned layout variations in one command:

  Mode 1 (`augment` — FlowEdit partial-noise ODE):
    Starts from `x_{t_start} = (1 - t_start) * eps + t_start * x1_seed` (default `t_start=0.45`)
    and integrates forward `t_start -> 1.0` via `MacroLayoutDiTFlow` CFG Heun RK2.

  Mode 2 (`inpaint` — Exact OT-path Conditional Flow Inpainting):
    Pins chosen fine slots (`--pin-slots place_of_issue,issue_sob_date,freight_terms`) along the
    exact OT interpolation path while freely flowing all unpinned slots around them.

Optionally realizes the generated blueprints straight into Gate-0 & Gate-B verified OCR records
(`--realize`) ready for additive mixing into the next training run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (  # noqa: E402
    augment_around_blueprints,
    inpaint_dit_flow_blueprints,
    load_macro_dit_flow_checkpoint,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (  # noqa: E402
    RealizationConfig,
    realize_blueprint_batch,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
    FINE_SLOT_NAMES,
    MacroLayoutBlueprint,
    compute_fine_slot_overlap_area,
    compute_zone_overlap_area,
)
from document_ocr.synthesis.direct_layout.pretrain_validation import (  # noqa: E402
    run_forensic_purity_audit,
)
from document_ocr.synthesis.direct_layout.visualizer import render_page_image  # noqa: E402
from document_ocr.training.tasks import get_training_task  # noqa: E402
from scripts.train_and_eval_macro_layout import (  # noqa: E402
    PILOT_EVAL_STRATA,
    PPOCR_1918_DIR,
    PRE_JITTER_B3,
    R34_DIR,
    _load_jsonl,
)

R30_SOURCES_DIR = _PROJECT_ROOT / "artifacts/paddle-migration/r30-full-rebase-20261102/sources"


def _load_doc_ids(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"doc_ids file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            return {str(x) for x in payload}
        if isinstance(payload, dict) and "documentIds" in payload:
            return {str(x) for x in payload["documentIds"]}
        raise ValueError(f"Unsupported JSON doc_ids format in {path}")
    return {ln.strip() for ln in text.splitlines() if ln.strip()}


def _measure_pin_preservation(
    seeds: list[MacroLayoutBlueprint],
    inpainted: list[MacroLayoutBlueprint],
    pinned_slots: list[str],
    n_per_seed: int,
) -> dict[str, Any]:
    """Measure exact L1 drift on pinned slots vs. variation on unpinned present slots."""
    pin_errs: list[float] = []
    unpinned_diffs: list[float] = []
    pinned_set = set(pinned_slots)
    unpinned_names = [s for s in FINE_SLOT_NAMES if s not in pinned_set]

    for s_idx, seed_bp in enumerate(seeds):
        for k in range(n_per_seed):
            out_bp = inpainted[s_idx * n_per_seed + k]
            for ps in pinned_slots:
                a = seed_bp.fine_slots[ps]
                b = out_bp.fine_slots[ps]
                if a.present and b.present:
                    pin_errs.append(
                        float(
                            np.mean(
                                [
                                    abs(a.x1 - b.x1),
                                    abs(a.y1 - b.y1),
                                    abs(a.x2 - b.x2),
                                    abs(a.y2 - b.y2),
                                ]
                            )
                        )
                    )
            for us in unpinned_names:
                a = seed_bp.fine_slots[us]
                b = out_bp.fine_slots[us]
                if a.present and b.present:
                    unpinned_diffs.append(
                        float(
                            np.mean(
                                [
                                    abs(a.x1 - b.x1),
                                    abs(a.y1 - b.y1),
                                    abs(a.x2 - b.x2),
                                    abs(a.y2 - b.y2),
                                ]
                            )
                        )
                    )
    return {
        "pinned_slots": pinned_slots,
        "pinned_mean_l1_error": round(float(np.mean(pin_errs)) if pin_errs else 0.0, 6),
        "pinned_max_l1_error": round(float(np.max(pin_errs)) if pin_errs else 0.0, 6),
        "unpinned_mean_l1_variation": round(
            float(np.mean(unpinned_diffs)) if unpinned_diffs else 0.0, 6
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Flow Inpainting & FlowEdit Failure-Mode Targeted Layout Augmentation."
    )
    p.add_argument(
        "--checkpoint",
        default=str(
            _PROJECT_ROOT
            / "artifacts/macro-layout-flow-v4/trained-v4-xl/stage1-page0-dit/"
            "macro_layout_dit_flow.pt"
        ),
        help="Stage-1 Page-0 DiT Flow checkpoint (base or mask-conditioned inpainting).",
    )
    p.add_argument(
        "--blueprints-jsonl",
        default=str(_PROJECT_ROOT / "artifacts/macro-layout-flow-v4/page0-blueprints-v4.jsonl"),
        help="Source 21-slot blueprints JSONL (mutually exclusive with --records-jsonl).",
    )
    p.add_argument(
        "--records-jsonl",
        default="",
        help="Optional raw OCR records JSONL to extract blueprints from directly.",
    )
    p.add_argument(
        "--doc-ids-file",
        default="",
        help="Optional newline-delimited or JSON list of failure/seed documentIds to target.",
    )
    p.add_argument("--max-seeds", type=int, default=16)
    p.add_argument("--mode", choices=("augment", "inpaint"), default="inpaint")
    p.add_argument("--t-start", type=float, default=0.45)
    p.add_argument(
        "--pin-slots",
        default="shipper,consignee,port_of_loading,place_of_delivery,place_of_issue,issue_sob_date",
        help="Comma-separated fine slot names to pin in `--mode inpaint`.",
    )
    p.add_argument("--pin-cargo-columns", action="store_true")
    p.add_argument("--pin-global", action="store_true")
    p.add_argument("--n-per-seed", type=int, default=8)
    p.add_argument("--ode-steps", type=int, default=24)
    p.add_argument("--cfg-scale", type=float, default=1.45)
    p.add_argument("--min-l1-novelty", type=float, default=0.008)
    p.add_argument("--max-l1-distance", type=float, default=0.16)
    p.add_argument("--realize", action="store_true")
    p.add_argument("--max-donor-uses", type=int, default=8)
    p.add_argument("--max-single-record-donor-uses", type=int, default=2)
    p.add_argument("--max-descendants-per-template", type=int, default=32)
    p.add_argument("--n-renders", type=int, default=6)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=3771)
    p.add_argument("--out-dir", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    target_ids = _load_doc_ids(Path(args.doc_ids_file).resolve()) if args.doc_ids_file else None

    if args.records_jsonl:
        recs = _load_jsonl(Path(args.records_jsonl).resolve())
        if target_ids is not None:
            recs = [r for r in recs if str(r.get("documentId")) in target_ids]
        recs = recs[: args.max_seeds]
        raster_map = build_doc_to_raster_id_map(R30_SOURCES_DIR) if R30_SOURCES_DIR.is_dir() else {}
        seeds = extract_dataset_blueprints(
            recs,
            label_source="gold_real",
            rasters_root=PPOCR_1918_DIR / "rasters",
            raster_id_map=raster_map,
        )
    else:
        bp_path = Path(args.blueprints_jsonl).resolve()
        if not bp_path.exists():
            raise FileNotFoundError(f"Blueprints JSONL not found: {bp_path}")
        all_bps = [
            MacroLayoutBlueprint.model_validate_json(line)
            for line in bp_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if target_ids is not None:
            seeds = [
                b
                for b in all_bps
                if b.source_document_id in target_ids or b.blueprint_id in target_ids
            ]
        else:
            seeds = all_bps
        seeds = seeds[: args.max_seeds]

    if not seeds:
        raise ValueError("Zero seed blueprints matched the provided filter criteria.")

    model = load_macro_dit_flow_checkpoint(Path(args.checkpoint).resolve(), device=args.device)

    t_gen = time.perf_counter()
    mode_metrics: dict[str, Any]
    if args.mode == "augment":
        gen_bps, mode_metrics = augment_around_blueprints(
            model,
            seeds,
            t_start=args.t_start,
            n_per_seed=args.n_per_seed,
            cfg_scale=args.cfg_scale,
            min_l1_novelty=args.min_l1_novelty,
            max_l1_distance=args.max_l1_distance,
            seed=args.seed,
            device=args.device,
            id_prefix="failure_aug",
        )
    else:
        pin_list = [s.strip() for s in args.pin_slots.split(",") if s.strip()]
        gen_bps = inpaint_dit_flow_blueprints(
            model,
            seeds,
            pin_list,
            n_per_seed=args.n_per_seed,
            pin_global=args.pin_global,
            pin_cargo_columns=args.pin_cargo_columns,
            n_steps=args.ode_steps,
            cfg_scale=args.cfg_scale,
            seed=args.seed,
            device=args.device,
            project=True,
            id_prefix="layout_inpaint",
        )
        mode_metrics = _measure_pin_preservation(seeds, gen_bps, pin_list, args.n_per_seed)
    gen_seconds = time.perf_counter() - t_gen

    bp_out = out_dir / "generated-blueprints.jsonl"
    with bp_out.open("w", encoding="utf-8") as fh:
        for bp in gen_bps:
            fh.write(bp.model_dump_json() + "\n")

    overlaps = [compute_zone_overlap_area(b.zones) for b in gen_bps]
    fine_overlaps = [compute_fine_slot_overlap_area(b.fine_slots) for b in gen_bps]

    report: dict[str, Any] = {
        "mode": args.mode,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "inpaint_conditioning": bool(getattr(model, "inpaint_conditioning", False)),
        "n_seeds": len(seeds),
        "seed_doc_ids": [b.source_document_id for b in seeds],
        "n_generated_blueprints": len(gen_bps),
        "generation_seconds": round(gen_seconds, 3),
        "mean_zone_overlap_area": round(float(np.mean(overlaps)), 6),
        "mean_fine_slot_overlap_area": round(float(np.mean(fine_overlaps)), 6),
        "mode_metrics": mode_metrics,
        "blueprints_jsonl": str(bp_out),
    }

    if args.realize:
        excluded_ids: set[str] = set()
        if PILOT_EVAL_STRATA.exists():
            strata = json.loads(PILOT_EVAL_STRATA.read_text(encoding="utf-8"))
            excluded_ids = {
                did
                for did, meta in strata.items()
                if isinstance(meta, dict)
                and meta.get("stratum") in ("heldout_unseen", "val_novel", "val_seen")
            }
        pool = HybridTemplatePool.from_jsonl_sources(
            synthetic_paths=[PRE_JITTER_B3],
            real_train_path=R34_DIR / "real-train.jsonl",
            max_descendants_per_template=args.max_descendants_per_template,
            exclude_template_ids=excluded_ids,
        )
        jitter_pol = PaddleLayoutJitterPolicy(seed=args.seed + 33)
        realize_cfg = RealizationConfig(
            max_donor_uses=args.max_donor_uses if args.max_donor_uses > 0 else None,
            max_single_record_donor_uses=(
                args.max_single_record_donor_uses
                if args.max_single_record_donor_uses > 0
                else None
            ),
        )
        realized, r_stats = realize_blueprint_batch(
            gen_bps,
            pool,
            seed=args.seed + 44,
            config=realize_cfg,
            jitter_policy=jitter_pol,
        )
        r34_task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
        for rec in realized:
            r34_task.canonicalize(rec["target"])

        rec_out = out_dir / "realized-augmented-samples.jsonl"
        with rec_out.open("w", encoding="utf-8") as fh:
            for rec in realized:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        renders_dir = out_dir / "renders"
        renders_dir.mkdir(parents=True, exist_ok=True)
        for i, rec in enumerate(realized[: args.n_renders]):
            img = render_page_image(
                rec,
                page_index=0,
                header_title=f"{args.mode.upper()} #{i + 1} | {rec['documentId']}",
            )
            img.save(renders_dir / f"{args.mode}_{i + 1:02d}_p0.png")

        report["realization"] = r_stats
        report["gate_b_purity"] = run_forensic_purity_audit(realized)
        report["realized_jsonl"] = str(rec_out)

    report["total_elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    summary_path = out_dir / "augmentation-report.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
