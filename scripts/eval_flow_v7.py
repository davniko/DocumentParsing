"""Evaluate a saved `FlowV7DiT` checkpoint with Gates 1-4 & render the 20-form triptych gallery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from document_ocr.synthesis.flow_v7 import (
    build_group_disjoint_split,
    evaluate_flow_v7_checkpoint,
    load_flow_v7_checkpoint,
    load_v2_pages,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate FlowV7DiT checkpoint (Gates 1-4 + Gallery)."
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Path to best.pt checkpoint."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Evaluation output directory."
    )
    parser.add_argument(
        "--n-donor-free", type=int, default=40, help="Number of donor-free blueprints."
    )
    parser.add_argument(
        "--n-gallery", type=int, default=20, help="Number of gallery triptych PNGs."
    )
    parser.add_argument(
        "--ode-steps", type=int, default=None, help="Optional Heun ODE steps override."
    )
    parser.add_argument("--seed", type=int, default=7501, help="Evaluation RNG seed.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda, cpu).")
    parser.add_argument("--no-gallery", action="store_true", help="Skip PNG gallery rendering.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dev = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, payload = load_flow_v7_checkpoint(args.checkpoint, device=dev)
    cfg = model.config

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

    # Guard loudly that the unseen validation fold matches the training checkpoint's exact split!
    ckpt_hash = payload.get("split_stats", {}).get("val_group_ids_sha256")
    if ckpt_hash is not None and ckpt_hash != split_stats["val_group_ids_sha256"]:
        cur_hash = split_stats["val_group_ids_sha256"]
        raise RuntimeError(
            f"Validation fold hash mismatch! checkpoint={ckpt_hash}, current={cur_hash}"
        )

    report = evaluate_flow_v7_checkpoint(
        model,
        train_pages,
        val_pages,
        args.output_dir,
        device=dev,
        n_donor_free=args.n_donor_free,
        n_gallery=args.n_gallery,
        steps=args.ode_steps,
        seed=args.seed,
        render_gallery=not args.no_gallery,
    )
    print(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "epoch": payload.get("epoch"),
                "output_dir": str(args.output_dir),
                "gate1a": report["gate1a_heldout_unseen_val"],
                "gate1b": report["gate1b_donor_free_blueprints"],
                "gate2": report["gate2_control_obedience"],
                "gate3": report["gate3_realism_and_fair_clerking"],
                "gate4": report["gate4_anti_memorization_and_diversity"],
                "gallery_count": report["gallery_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
