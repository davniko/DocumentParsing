"""Train Role-Conditioned `FlowV7DiT` on certified R38 V2 supervision (`ml-release-12823-v2`)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from document_ocr.synthesis.flow_v7 import (
    FlowV7Config,
    FlowV7Trainer,
    build_group_disjoint_split,
    evaluate_flow_v7_checkpoint,
    load_flow_v7_checkpoint,
    load_v2_pages,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Role-Conditioned FlowV7DiT on R38 V2.")
    parser.add_argument("--config", type=Path, required=True, help="Path to FlowV7 YAML config.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output artifact directory.")
    parser.add_argument(
        "--ot-mode",
        choices=("independent", "masked_ot"),
        default=None,
        help="Optional override for batch noise pairing mode.",
    )
    parser.add_argument(
        "--max-epochs", type=int, default=None, help="Optional max_epochs override."
    )
    parser.add_argument(
        "--min-epochs", type=int, default=None, help="Optional min_epochs override."
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Optional eval_every_epochs override.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda, cpu).")
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Run Gates 1-4 evaluation & triptych gallery on best.pt right after training.",
    )
    parser.add_argument("--n-donor-free", type=int, default=40, help="Donor-free eval forms.")
    parser.add_argument("--n-gallery", type=int, default=20, help="Gallery triptych PNG count.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = FlowV7Config.from_dict(raw_cfg)

    updates: dict[str, object] = {}
    if args.ot_mode is not None:
        updates["ot_mode"] = args.ot_mode
    if args.max_epochs is not None:
        updates["max_epochs"] = args.max_epochs
    if args.min_epochs is not None:
        updates["min_epochs"] = args.min_epochs
    if args.eval_every is not None:
        updates["eval_every_epochs"] = args.eval_every
    if args.seed is not None:
        updates["seed"] = args.seed
    if updates:
        cfg = replace(cfg, **updates)

    pages = load_v2_pages(
        Path(cfg.dataset_dir),
        cfg.summary_sha256,
        lanes=frozenset(cfg.lanes),
        min_active_boxes=cfg.min_active_boxes_per_page,
        include_types_only=cfg.include_types_only_pages,
        use_transport_family_collapse=cfg.use_transport_family_collapse,
    )
    train_pages, val_pages, split_stats = build_group_disjoint_split(
        pages,
        val_group_fraction=cfg.val_group_fraction,
        seed=cfg.split_seed,
    )

    trainer = FlowV7Trainer(
        cfg,
        train_pages,
        val_pages,
        split_stats,
        args.output_dir,
        device=args.device,
    )
    result = trainer.train()
    print(
        json.dumps(
            {
                "experiment_name": cfg.experiment_name,
                "mode": cfg.mode,
                "ot_mode": cfg.ot_mode,
                "best_epoch": result.best_epoch,
                "stopped_epoch": result.stopped_epoch,
                "early_stopped": result.early_stopped,
                "best_val_loss": round(result.best_val_loss, 5),
                "best_val_box_vel": round(result.best_val_box_vel, 5),
                "wall_seconds": round(result.total_wall_seconds, 2),
                "split_stats": result.split_stats,
                "best_checkpoint": str(result.best_checkpoint_path),
            },
            indent=2,
        )
    )

    if args.run_eval:
        dev = torch.device(
            args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        best_model, _ = load_flow_v7_checkpoint(result.best_checkpoint_path, device=dev)
        eval_report = evaluate_flow_v7_checkpoint(
            best_model,
            train_pages,
            val_pages,
            args.output_dir / "eval_best",
            device=dev,
            n_donor_free=args.n_donor_free,
            n_gallery=args.n_gallery,
            seed=cfg.seed + 500,
            render_gallery=True,
        )
        print(
            json.dumps(
                {
                    "eval_dir": str(args.output_dir / "eval_best"),
                    "gate1a": eval_report["gate1a_heldout_unseen_val"],
                    "gate1b": eval_report["gate1b_donor_free_blueprints"],
                    "gate2": eval_report["gate2_control_obedience"],
                    "gate3": eval_report["gate3_realism_and_fair_clerking"],
                    "gate4": eval_report["gate4_anti_memorization_and_diversity"],
                },
                indent=2,
            )
        )
        best_sample_ckpt = args.output_dir / "best_sample.pt"
        if best_sample_ckpt.exists():
            sample_model, sample_payload = load_flow_v7_checkpoint(best_sample_ckpt, device=dev)
            if sample_payload.get("epoch") != result.best_epoch:
                sample_eval = evaluate_flow_v7_checkpoint(
                    sample_model,
                    train_pages,
                    val_pages,
                    args.output_dir / "eval_best_sample",
                    device=dev,
                    n_donor_free=args.n_donor_free,
                    n_gallery=args.n_gallery,
                    seed=cfg.seed + 500,
                    render_gallery=True,
                )
                print(
                    json.dumps(
                        {
                            "eval_dir": str(args.output_dir / "eval_best_sample"),
                            "epoch": sample_payload.get("epoch"),
                            "gate1a": sample_eval["gate1a_heldout_unseen_val"],
                            "gate1b": sample_eval["gate1b_donor_free_blueprints"],
                            "gate2": sample_eval["gate2_control_obedience"],
                            "gate3": sample_eval["gate3_realism_and_fair_clerking"],
                            "gate4": sample_eval["gate4_anti_memorization_and_diversity"],
                        },
                        indent=2,
                    )
                )


if __name__ == "__main__":
    main()
