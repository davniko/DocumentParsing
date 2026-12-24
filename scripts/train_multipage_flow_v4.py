"""Two-Stage Conditional Multi-Page Layout Flow Training & Validation CLI (`v4` Complete Dataset).

Trains and validates the complete Two-Stage Multi-Page Flow architecture on the leak-free `v4`
dataset (`artifacts/macro-layout-flow-v4/`):
  - Stage 1 (`--stage page0` or `all`): 21-slot AdaLN-Zero DiT OT-CFM (`MacroLayoutDiTFlow`,
    258-D token space) on all `v4` Page-0 blueprints (100% raster-snapped).
  - Stage 2b (`--stage continuation` or `all`): 14-slot AdaLN-Zero DiT OT-CFM
    (`ContinuationPageDiTFlow`, 162-D token space, 57-D conditioning on Page-0 style + previous
    page + archetype + page position) on all `v4` `p2..p5` continuation blueprints.
  - Optional `--run-eval`: runs Stage 1 -> Stage 2a (`PageSequencePrior`) -> Stage 2b
    autoregressive multi-page sampling, compositional realization with verified zero-GT distractor
    pages, continuation distribution fidelity checks, and full 4-Gate validation (Gate 1 Realism,
    Gate 2 Unseen-150 Coverage, Gate B Forensic Purity, Gate C TSTR Transfer).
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
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy  # noqa: E402
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool  # noqa: E402
from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (  # noqa: E402
    ContinuationDiTConfig,
    load_continuation_dit_checkpoint,
    sample_multipage_document_blueprints,
    save_continuation_dit_checkpoint,
    train_continuation_dit_flow,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_realizer import (  # noqa: E402
    ContinuationDistractorPool,
    realize_multipage_batch,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (  # noqa: E402
    ContinuationPageBlueprint,
    PageSequencePrior,
    compute_cont_slot_overlap_area,
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (  # noqa: E402
    InpaintMaskConfig,
    MacroLayoutDiTConfig,
    load_macro_dit_flow_checkpoint,
    save_macro_dit_flow_checkpoint,
    train_macro_dit_flow,
)
from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (  # noqa: E402
    FlowOptimizerConfig,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (  # noqa: E402
    RealizationConfig,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
    MacroLayoutBlueprint,
    compute_fine_slot_overlap_area,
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


def _load_p0_blueprints(path: Path) -> list[MacroLayoutBlueprint]:
    if not path.exists():
        raise FileNotFoundError(f"Page-0 v4 blueprints JSONL not found: {path}")
    return [
        MacroLayoutBlueprint.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_cont_blueprints(path: Path) -> list[ContinuationPageBlueprint]:
    if not path.exists():
        raise FileNotFoundError(f"Continuation v4 blueprints JSONL not found: {path}")
    return [
        ContinuationPageBlueprint.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _continuation_fidelity_stats(
    real_conts: list[ContinuationPageBlueprint],
    gen_conts: list[ContinuationPageBlueprint],
) -> dict[str, Any]:
    """Compare generated 14-slot continuation layouts against real v4 continuation pages."""
    if not real_conts or not gen_conts:
        return {"n_real": len(real_conts), "n_gen": len(gen_conts)}
    r_mat = np.vstack([c.to_dit_flow_vector() for c in real_conts])
    g_mat = np.vstack([c.to_dit_flow_vector() for c in gen_conts])
    active = r_mat.std(axis=0) > 1e-4
    ratios = g_mat.std(axis=0)[active] / r_mat.std(axis=0)[active]
    overlaps = [compute_cont_slot_overlap_area(c.slots) for c in gen_conts]

    real_arch = Counter(c.condition.archetype for c in real_conts)
    gen_arch = Counter(c.condition.archetype for c in gen_conts)
    return {
        "n_real_cont_pages": len(real_conts),
        "n_gen_cont_pages": len(gen_conts),
        "std_ratio_mean": round(float(ratios.mean()), 3),
        "std_ratio_p50": round(float(np.median(ratios)), 3),
        "max_slot_overlap": round(float(max(overlaps)), 6),
        "real_two_col_rate_pct": round(
            100.0 * float(np.mean([c.is_two_column for c in real_conts])), 1
        ),
        "gen_two_col_rate_pct": round(
            100.0 * float(np.mean([c.is_two_column for c in gen_conts])), 1
        ),
        "real_archetype_top": dict(real_arch.most_common()),
        "gen_archetype_top": dict(gen_arch.most_common()),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train & evaluate Two-Stage Multi-Page Layout Flow on the v4 complete dataset."
    )
    p.add_argument(
        "--config",
        default=None,
        help="Optional YAML config file supplying default arguments (CLI flags override YAML).",
    )
    p.add_argument(
        "--dataset-dir",
        default=str(_PROJECT_ROOT / "artifacts/macro-layout-flow-v4"),
    )
    p.add_argument(
        "--out-dir",
        default=str(_PROJECT_ROOT / "artifacts/macro-layout-flow-v4/trained-v4"),
    )
    p.add_argument(
        "--stage",
        choices=("all", "page0", "continuation"),
        default="all",
    )
    p.add_argument("--device", default="cuda")
    # Mask-conditioned inpainting mode & warm-start checkpoints
    p.add_argument(
        "--inpaint-mode",
        action="store_true",
        help="Train mask-conditioned inpainting DiT (widened slot/global input channels).",
    )
    p.add_argument(
        "--drop-corridor",
        action="store_true",
        help="Exclude destination corridor from Flow conditioning (17-D Page-0 / 54-D Cont).",
    )
    p.add_argument(
        "--unified-doc-split",
        action="store_true",
        help="Use one shared document-level 10%% validation set across Stage 1 and Stage 2b.",
    )
    p.add_argument(
        "--warm-start-p0",
        default=None,
        help="Base Stage-1 Page-0 checkpoint path for zero-init warm-start inpainting.",
    )
    p.add_argument(
        "--warm-start-cont",
        default=None,
        help="Base Stage-2b Continuation checkpoint path for zero-init warm-start inpainting.",
    )
    # Optimizer configuration (defaults to Schedule-Free AdamW; no external cosine decay).
    p.add_argument(
        "--optimizer",
        choices=("schedule_free_adamw", "adamw"),
        default="schedule_free_adamw",
    )
    p.add_argument(
        "--p0-optimizer",
        choices=("schedule_free_adamw", "adamw"),
        default=None,
    )
    p.add_argument(
        "--cont-optimizer",
        choices=("schedule_free_adamw", "adamw"),
        default=None,
    )
    p.add_argument("--sf-warmup-steps", type=int, default=None)
    p.add_argument("--sf-warmup-fraction", type=float, default=0.05)
    p.add_argument("--sf-r", type=float, default=0.0)
    p.add_argument("--sf-weight-lr-power", type=float, default=2.0)
    p.add_argument("--val-t-grid-size", type=int, default=8)
    # Stage 1 (Page-0 21-slot DiT)
    p.add_argument("--p0-epochs", type=int, default=500)
    p.add_argument("--p0-d-model", type=int, default=192)
    p.add_argument("--p0-n-heads", type=int, default=6)
    p.add_argument("--p0-n-layers", type=int, default=4)
    p.add_argument("--p0-batch-size", type=int, default=64)
    p.add_argument("--p0-lr", type=float, default=8.0e-4)
    p.add_argument("--p0-weight-decay", type=float, default=1.0e-4)
    p.add_argument("--p0-overlap-weight", type=float, default=0.8)
    p.add_argument("--p0-hierarchy-weight", type=float, default=0.5)
    p.add_argument("--p0-seed", type=int, default=3741)
    # Stage 2b (Continuation 14-slot DiT)
    p.add_argument("--cont-epochs", type=int, default=500)
    p.add_argument("--cont-d-model", type=int, default=192)
    p.add_argument("--cont-n-heads", type=int, default=6)
    p.add_argument("--cont-n-layers", type=int, default=4)
    p.add_argument("--cont-batch-size", type=int, default=64)
    p.add_argument("--cont-lr", type=float, default=8.0e-4)
    p.add_argument("--cont-weight-decay", type=float, default=1.0e-4)
    p.add_argument("--cont-overlap-weight", type=float, default=0.8)
    p.add_argument("--cont-hierarchy-weight", type=float, default=0.4)
    p.add_argument("--cont-seed", type=int, default=3811)
    # Optional evaluation
    p.add_argument("--run-eval", action="store_true")
    p.add_argument("--eval-n-docs", type=int, default=650)
    p.add_argument("--n-ode-steps", type=int, default=24)
    p.add_argument("--cfg-scale", type=float, default=1.45)
    p.add_argument("--max-donor-uses", type=int, default=8)
    return p


def _parse_args_with_yaml(argv: list[str] | None) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse CLI args with optional YAML defaults (explicit CLI flags always win)."""
    parser = _build_parser()
    pre_args, _ = parser.parse_known_args(argv)
    yaml_cfg: dict[str, Any] = {}
    if pre_args.config:
        cfg_path = Path(pre_args.config)
        if not cfg_path.is_absolute():
            cfg_path = (_PROJECT_ROOT / cfg_path).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Flow training config not found: {cfg_path}")
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Flow training config must be a YAML mapping: {cfg_path}")
        yaml_cfg = loaded
        known_dests = {a.dest for a in parser._actions}
        unknown_keys = sorted(set(yaml_cfg) - known_dests - {"inpaint_mask"})
        if unknown_keys:
            raise ValueError(f"Unknown keys in flow training config {cfg_path}: {unknown_keys}")
        defaults = {k: v for k, v in yaml_cfg.items() if k in known_dests}
        parser.set_defaults(**defaults)
    return parser.parse_args(argv), yaml_cfg


def _resolve_optional_path(raw: str | None) -> str | None:
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = (_PROJECT_ROOT / path).resolve()
    return str(path)


def main(argv: list[str] | None = None) -> int:
    args, yaml_cfg = _parse_args_with_yaml(argv)
    ds_dir = Path(args.dataset_dir)
    if not ds_dir.is_absolute():
        ds_dir = (_PROJECT_ROOT / ds_dir).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (_PROJECT_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_mask_cfg = yaml_cfg.get("inpaint_mask") or {}
    if not isinstance(raw_mask_cfg, dict):
        raise ValueError("inpaint_mask in YAML config must be a mapping")
    p0_mask_cfg = InpaintMaskConfig(**raw_mask_cfg)
    cont_mask_kwargs = dict(raw_mask_cfg)
    cont_mask_kwargs["max_local_unpinned"] = min(
        int(cont_mask_kwargs.get("max_local_unpinned", 2)), 2
    )
    cont_mask_cfg = InpaintMaskConfig(**cont_mask_kwargs)
    warm_p0 = _resolve_optional_path(args.warm_start_p0)
    warm_cont = _resolve_optional_path(args.warm_start_cont)
    inpaint_mode = bool(args.inpaint_mode or warm_p0 or warm_cont)
    include_corridor = not bool(args.drop_corridor)

    p0_bps = _load_p0_blueprints(ds_dir / "page0-blueprints-v4.jsonl")
    cont_bps = _load_cont_blueprints(ds_dir / "continuation-blueprints-v4.jsonl")
    val_doc_ids: frozenset[str] | None = None
    if args.unified_doc_split:
        all_doc_ids = sorted(
            {bp.source_document_id for bp in p0_bps}
            | {bp.source_document_id for bp in cont_bps}
        )
        split_rng = np.random.default_rng(args.p0_seed)
        perm_docs = list(split_rng.permutation(all_doc_ids))
        n_val_docs = max(2, min(180, round(0.10 * len(all_doc_ids))))
        val_doc_ids = frozenset(perm_docs[:n_val_docs])
    prior_path = ds_dir / "page-sequence-prior-v4.json"
    seq_prior = (
        PageSequencePrior.load_json(prior_path)
        if prior_path.exists()
        else PageSequencePrior.fit(p0_bps, cont_bps)
    )

    mode_tag = "Inpaint" if inpaint_mode else "Base"
    corr_tag = "corridor=ON" if include_corridor else "corridor=OFF"
    print(
        f"[v4 Two-Stage {mode_tag} Flow ({corr_tag})] Loaded Page-0={len(p0_bps)} | "
        f"Continuation p2..p5={len(cont_bps)} | Device={args.device} | Stage={args.stage}"
        + (f" | UnifiedValDocs={len(val_doc_ids)}" if val_doc_ids is not None else ""),
        flush=True,
    )

    summary: dict[str, Any] = {
        "dataset_dir": str(ds_dir),
        "out_dir": str(out_dir),
        "device": args.device,
        "inpaint_mode": inpaint_mode,
        "include_corridor": include_corridor,
        "unified_doc_split": bool(args.unified_doc_split),
        "n_unified_val_docs": len(val_doc_ids) if val_doc_ids is not None else None,
        "warm_start_p0": warm_p0,
        "warm_start_cont": warm_cont,
        "n_page0_blueprints": len(p0_bps),
        "n_continuation_blueprints": len(cont_bps),
    }

    p0_ckpt_dir = out_dir / "stage1-page0-dit"
    cont_ckpt_dir = out_dir / "stage2-continuation-dit"
    p0_model = None
    cont_model = None

    if args.stage in ("all", "page0"):
        p0_opt_name = args.p0_optimizer or args.optimizer
        p0_opt_cfg = FlowOptimizerConfig(
            name=p0_opt_name,
            warmup_steps=args.sf_warmup_steps,
            warmup_fraction=args.sf_warmup_fraction,
            r=args.sf_r,
            weight_lr_power=args.sf_weight_lr_power,
        )
        print(
            f"[Stage 1] Training 21-slot MacroLayoutDiTFlow ({mode_tag}) "
            f"(epochs={args.p0_epochs}, d_model={args.p0_d_model}, layers={args.p0_n_layers}, "
            f"opt={p0_opt_name}, lr={args.p0_lr}, warm_start={bool(warm_p0)})...",
            flush=True,
        )
        p0_cfg = MacroLayoutDiTConfig(
            d_model=args.p0_d_model,
            n_heads=args.p0_n_heads,
            n_layers=args.p0_n_layers,
            epochs=args.p0_epochs,
            batch_size=args.p0_batch_size,
            learning_rate=args.p0_lr,
            weight_decay=args.p0_weight_decay,
            overlap_weight=args.p0_overlap_weight,
            hierarchy_weight=args.p0_hierarchy_weight,
            val_t_grid_size=args.val_t_grid_size,
            inpaint_conditioning=inpaint_mode,
            inpaint_mask=p0_mask_cfg,
            include_corridor=include_corridor,
            warm_start_checkpoint=warm_p0,
            optimizer=p0_opt_cfg,
            seed=args.p0_seed,
        )
        p0_model, p0_report = train_macro_dit_flow(
            p0_bps, config=p0_cfg, device=args.device, val_doc_ids=val_doc_ids
        )
        p0_ckpt = save_macro_dit_flow_checkpoint(p0_model, p0_report, p0_ckpt_dir)
        summary["stage1_page0"] = {
            "checkpoint": str(p0_ckpt),
            "inpaint_conditioning": inpaint_mode,
            "n_params": p0_report["n_params"],
            "elapsed_seconds": p0_report["elapsed_seconds"],
            "best_epoch": p0_report["best_epoch"],
            "best_val_vel_mse": p0_report["best_val_vel_mse"],
            "best_val_overlap": p0_report["best_val_overlap"],
            "val_grid": p0_report["val_grid"],
            "optimizer": p0_report["optimizer"],
            "final_history": p0_report["history"][-1],
        }
        if inpaint_mode:
            summary["stage1_page0"]["best_val_base_vel_mse"] = p0_report["best_val_base_vel_mse"]
            summary["stage1_page0"]["best_val_inpaint_vel_mse"] = p0_report[
                "best_val_inpaint_vel_mse"
            ]
        print(
            f"  [Stage 1 DONE] params={p0_report['n_params']:,} | "
            f"best_epoch={p0_report['best_epoch']}/{args.p0_epochs} | "
            f"best_val_vel_mse={p0_report['best_val_vel_mse']:.5f} | "
            f"opt={p0_report['optimizer']['name']} | "
            f"elapsed={p0_report['elapsed_seconds']:.1f}s -> {p0_ckpt}",
            flush=True,
        )

    if args.stage in ("all", "continuation"):
        cont_opt_name = args.cont_optimizer or args.optimizer
        cont_opt_cfg = FlowOptimizerConfig(
            name=cont_opt_name,
            warmup_steps=args.sf_warmup_steps,
            warmup_fraction=args.sf_warmup_fraction,
            r=args.sf_r,
            weight_lr_power=args.sf_weight_lr_power,
        )
        print(
            f"[Stage 2b] Training 14-slot ContinuationPageDiTFlow ({mode_tag}) "
            f"(epochs={args.cont_epochs}, d_model={args.cont_d_model}, "
            f"layers={args.cont_n_layers}, opt={cont_opt_name}, lr={args.cont_lr}, "
            f"warm_start={bool(warm_cont)})...",
            flush=True,
        )
        cont_cfg = ContinuationDiTConfig(
            d_model=args.cont_d_model,
            n_heads=args.cont_n_heads,
            n_layers=args.cont_n_layers,
            epochs=args.cont_epochs,
            batch_size=args.cont_batch_size,
            learning_rate=args.cont_lr,
            weight_decay=args.cont_weight_decay,
            overlap_weight=args.cont_overlap_weight,
            hierarchy_weight=args.cont_hierarchy_weight,
            val_t_grid_size=args.val_t_grid_size,
            inpaint_conditioning=inpaint_mode,
            inpaint_mask=cont_mask_cfg,
            include_corridor=include_corridor,
            warm_start_checkpoint=warm_cont,
            optimizer=cont_opt_cfg,
            seed=args.cont_seed,
        )
        cont_model, cont_report = train_continuation_dit_flow(
            cont_bps, config=cont_cfg, device=args.device, val_doc_ids=val_doc_ids
        )
        cont_ckpt = save_continuation_dit_checkpoint(cont_model, cont_report, cont_ckpt_dir)
        summary["stage2_continuation"] = {
            "checkpoint": str(cont_ckpt),
            "inpaint_conditioning": inpaint_mode,
            "n_params": cont_report["n_params"],
            "elapsed_seconds": cont_report["elapsed_seconds"],
            "best_epoch": cont_report["best_epoch"],
            "best_val_vel_mse": cont_report["best_val_vel_mse"],
            "best_val_overlap": cont_report["best_val_overlap"],
            "val_grid": cont_report["val_grid"],
            "optimizer": cont_report["optimizer"],
            "final_history": cont_report["history"][-1],
        }
        if inpaint_mode:
            summary["stage2_continuation"]["best_val_base_vel_mse"] = cont_report[
                "best_val_base_vel_mse"
            ]
            summary["stage2_continuation"]["best_val_inpaint_vel_mse"] = cont_report[
                "best_val_inpaint_vel_mse"
            ]
        print(
            f"  [Stage 2b DONE] params={cont_report['n_params']:,} | "
            f"best_epoch={cont_report['best_epoch']}/{args.cont_epochs} | "
            f"best_val_vel_mse={cont_report['best_val_vel_mse']:.5f} | "
            f"opt={cont_report['optimizer']['name']} | "
            f"elapsed={cont_report['elapsed_seconds']:.1f}s -> {cont_ckpt}",
            flush=True,
        )

    if args.run_eval:
        if p0_model is None:
            p0_model = load_macro_dit_flow_checkpoint(
                p0_ckpt_dir / "macro_layout_dit_flow.pt", device=args.device
            )
        if cont_model is None:
            cont_model = load_continuation_dit_checkpoint(
                cont_ckpt_dir / "continuation_page_dit_flow.pt", device=args.device
            )

        t_ev = time.perf_counter()
        target_conds = _sample_target_conditions(args.eval_n_docs, seed=3921)
        mp_docs = sample_multipage_document_blueprints(
            p0_model,
            cont_model,
            seq_prior,
            target_conds,
            reference_p0_blueprints=p0_bps,
            n_steps=args.n_ode_steps,
            p0_cfg_scale=args.cfg_scale,
            cont_cfg_scale=args.cfg_scale,
            min_p0_l1_novelty=0.015,
            seed=3931,
            device=args.device,
        )
        gen_p0s = [d.page0 for d in mp_docs]
        gen_conts = [c for d in mp_docs for c in d.continuation_pages]
        max_p0_ov = max(compute_fine_slot_overlap_area(b.fine_slots) for b in gen_p0s)
        cont_fid = _continuation_fidelity_stats(cont_bps, gen_conts)

        # Build leak-free donor pool + verified zero-GT distractor pool.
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
        leak_free_gold = [r for r in real_train if r["documentId"] not in excluded_ids]
        donor_pool = HybridTemplatePool.from_jsonl_sources(
            synthetic_paths=[PRE_JITTER_B3],
            real_train_path=R34_DIR / "real-train.jsonl",
            max_descendants_per_template=8,
            exclude_template_ids=excluded_ids,
        )
        distractor_pool = ContinuationDistractorPool.from_records(leak_free_gold)

        real_cfg = RealizationConfig(max_donor_uses=args.max_donor_uses)
        realized, real_stats = realize_multipage_batch(
            gen_p0s,
            [d.continuation_pages for d in mp_docs],
            donor_pool,
            distractor_pool=distractor_pool,
            seed=3941,
            config=real_cfg,
            jitter_policy=PaddleLayoutJitterPolicy(seed=3942),
        )
        r34_task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
        for rec in realized:
            r34_task.canonicalize(rec["target"])

        real_path = out_dir / "multipage-realized-v4.jsonl"
        real_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in realized) + "\n",
            encoding="utf-8",
        )

        # Run full 4-Gate validation when realized batch is large enough.
        gate_results: dict[str, Any] = {}
        if len(realized) >= 20:
            r34_synth = _load_jsonl(R34_DIR / "synthetic-train.jsonl")
            rng = random.Random(3955)
            seen_tpl: set[str] = set()
            base_unique: list[dict[str, Any]] = []
            for rec in r34_synth:
                sid = str(rec.get("sourceDocumentId") or "")
                if sid not in seen_tpl and sid not in excluded_ids:
                    seen_tpl.add(sid)
                    base_unique.append(rec)
            base_sample_c = rng.sample(r34_synth, min(600, len(r34_synth)))

            ref_fps = np.vstack([extract_spatial_audit_features(r)[1] for r in base_unique])
            ref_fps = ref_fps / np.maximum(
                np.linalg.norm(ref_fps, axis=1, keepdims=True), 1e-8
            )
            gate1 = run_gate1_discriminator_and_novelty(
                real_records=real_train,
                candidate_records=realized,
                existing_template_fps=ref_fps,
                seed=3951,
            )
            gate_a: dict[str, Any] = {}
            if CORPUS_SPLITS.exists() and (PPOCR_1918_DIR / "pages").is_dir():
                gate2_panel = _load_gate2_unseen_panel(
                    CORPUS_SPLITS, PPOCR_1918_DIR, limit=150
                )
                if gate2_panel:
                    gate_a = compute_unseen_layout_coverage(
                        unseen_records=gate2_panel,
                        base_records=base_unique,
                        candidate_records=realized,
                    )
            gate_b = run_forensic_purity_audit(realized)

            val_real = _load_jsonl(R34_DIR / "validation.jsonl")
            unseen_eval_real = [
                r for r in real_train if r["documentId"] in excluded_ids
            ] + val_real
            gate_c: dict[str, Any] = {}
            if unseen_eval_real:
                n_half = min(len(realized), len(base_sample_c) // 2)
                base_only_c = run_tstr_unseen_transfer_benchmark(
                    train_records=base_sample_c[: 2 * n_half],
                    unseen_real_records=unseen_eval_real,
                    seed=3961,
                )
                mixed_c = run_tstr_unseen_transfer_benchmark(
                    train_records=base_sample_c[:n_half] + realized[:n_half],
                    unseen_real_records=unseen_eval_real,
                    seed=3961,
                )
                gate_c = {
                    "base_only_macro_f1": base_only_c["unseen_real_macro_f1_9roles"],
                    "base_plus_v4_macro_f1": mixed_c["unseen_real_macro_f1_9roles"],
                    "delta_macro_f1": round(
                        mixed_c["unseen_real_macro_f1_9roles"]
                        - base_only_c["unseen_real_macro_f1_9roles"],
                        4,
                    ),
                }
            gate_results = {
                "gate1_realism": gate1,
                "gate_a_unseen_coverage": gate_a,
                "gate_b_purity": gate_b,
                "gate_c_tstr": gate_c,
            }

        summary["evaluation"] = {
            "eval_elapsed_seconds": round(time.perf_counter() - t_ev, 1),
            "p0_max_fine_slot_overlap": round(float(max_p0_ov), 6),
            "continuation_fidelity": cont_fid,
            "distractor_pool_size": len(distractor_pool),
            "multipage_realization": real_stats,
            "four_gates": gate_results,
        }
        print(
            f"[Eval DONE] realized={real_stats['realized_documents']}/{args.eval_n_docs} "
            f"({real_stats['realize_accept_rate_pct']}%) | "
            f"max_aspect_drift={real_stats['max_p0_pk_aspect_drift']} | "
            f"mid_doc_legal={real_stats['mid_doc_legal_inserts']} | "
            f"4-gates={gate_results}",
            flush=True,
        )

    sum_path = out_dir / "multipage-flow-v4-summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
