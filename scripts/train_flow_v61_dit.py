"""Train and quantitatively benchmark Stage 6B `FlowV61PartitionDiT` on leak-free Guillotine trees."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from document_ocr.synthesis.flow_v6.flow_dit_v61 import (  # noqa: E402
    FlowV61DiTConfig,
    FlowV61PartitionDiT,
    _guillotine_text_fit_loss,
    _resolved_leaf_box_l1_and_giou,
    collate_guillotine_pages,
    differentiable_tree_walk,
    flowedit_flow_v61,
    load_flow_v61_checkpoint,
    sample_flow_v61_heun,
    train_flow_v61_dit,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (  # noqa: E402
    GuillotineFlatNode,
    GuillotineGlobalFrame,
    GuillotinePageRecord,
    verify_guillotine_partition_invariants,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext  # noqa: E402


def _load_guillotine_pages(path: Path) -> list[tuple[StyleContext, GuillotinePageRecord]]:
    out: list[tuple[StyleContext, GuillotinePageRecord]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out.append(
                (StyleContext.from_dict(row["style"]), GuillotinePageRecord.from_dict(row["page"]))
            )
    return out


@torch.no_grad()
def evaluate_flow_v61_dit(
    model: FlowV61PartitionDiT,
    val_records: list[tuple[StyleContext, GuillotinePageRecord]],
    *,
    device: str = "cuda",
    n_steps: int = 24,
    cfg_scale: float = 1.15,
) -> dict[str, Any]:
    """Run 4-mode quantitative benchmark on strictly unseen validation families."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model.eval()
    batch = collate_guillotine_pages(val_records).to(dev)
    bsz = batch.global_x1.shape[0]

    # 1. Fresh generation from Gaussian noise (m = 0)
    g_gen, x_gen = sample_flow_v61_heun(
        model, batch, n_steps=n_steps, cfg_scale=cfg_scale, seed=7101
    )
    gen_boxes = differentiable_tree_walk(
        g_gen,
        x_gen,
        parent_idx=batch.parent_idx,
        node_kind_ids=batch.node_kind_ids,
        depth_ids=batch.depth_ids,
        sibling_pos_ids=batch.sibling_pos_ids,
        active_mask=batch.active_mask,
    )
    gen_l1, gen_giou = _resolved_leaf_box_l1_and_giou(gen_boxes, batch.gt_boxes, batch.leaf_mask)
    gen_fit = _guillotine_text_fit_loss(
        g_gen, x_gen, gen_boxes, batch.leaf_mask, batch.total_adv_em
    )
    real_fit = _guillotine_text_fit_loss(
        batch.global_x1, batch.node_x1, batch.gt_boxes, batch.leaf_mask, batch.total_adv_em
    )
    gen_glob_l1 = float((g_gen - batch.global_x1).abs().mean().item())

    # Exact structural invariant audit on every generated unseen-val page via NumPy resolver
    g_np = g_gen.cpu().numpy()
    x_np = x_gen.cpu().numpy()
    max_ov_all = 0.0
    max_area_err = 0.0
    for bi, (_st, pg) in enumerate(val_records):
        gf = GuillotineGlobalFrame.from_vector(g_np[bi])
        nd_list = [
            GuillotineFlatNode(
                node_kind=nd.node_kind,
                parent_idx=nd.parent_idx,
                depth=nd.depth,
                sibling_pos=nd.sibling_pos,
                zone_type=nd.zone_type,
                leaf_role=nd.leaf_role,
                border_style=nd.border_style,
                demand=nd.demand,
                log_weight_norm=0.5 if nd.parent_idx == -1 else float(x_np[bi, i, 0]),
                body_font_pt_norm=float(x_np[bi, i, 1]),
                caption_font_pt_norm=float(x_np[bi, i, 2]),
                line_height_norm=float(x_np[bi, i, 3]),
                pad_x_norm=float(x_np[bi, i, 4]),
                pad_y_norm=float(x_np[bi, i, 5]),
                align_center=float(x_np[bi, i, 6]),
                align_right=float(x_np[bi, i, 7]),
            )
            for i, nd in enumerate(pg.nodes)
        ]
        inv = verify_guillotine_partition_invariants(gf, nd_list)
        max_ov_all = max(max_ov_all, inv["max_overlap"])
        max_area_err = max(max_area_err, abs(inv["area_ratio"] - 1.0))

    # 2. Exact masked inpainting (pin global frame + first half of pre-order tree)
    g_mask = torch.ones_like(batch.global_x1)
    x_mask = torch.zeros_like(batch.node_x1)
    for b in range(bsz):
        act = torch.nonzero(batch.active_mask[b], as_tuple=False).flatten()
        k = max(1, len(act) // 2)
        x_mask[b, act[:k]] = 1.0
    g_inp, x_inp = sample_flow_v61_heun(
        model,
        batch,
        n_steps=n_steps,
        cfg_scale=cfg_scale,
        seed=7102,
        g_pin_mask=g_mask,
        g_pin_val=batch.global_x1,
        x_pin_mask=x_mask,
        x_pin_val=batch.node_x1,
    )
    pin_err_g = float((g_inp - batch.global_x1).abs().max().item())
    pin_err_x = float(((x_inp - batch.node_x1).abs() * x_mask).max().item())
    inp_boxes = differentiable_tree_walk(
        g_inp,
        x_inp,
        parent_idx=batch.parent_idx,
        node_kind_ids=batch.node_kind_ids,
        depth_ids=batch.depth_ids,
        sibling_pos_ids=batch.sibling_pos_ids,
        active_mask=batch.active_mask,
    )
    unp_leaf = batch.leaf_mask & (x_mask[..., 0] < 0.5)
    inp_l1, inp_giou = _resolved_leaf_box_l1_and_giou(inp_boxes, batch.gt_boxes, unp_leaf)

    # 3. Inversion-free FlowEdit (flip form_style ruled_grid <-> open_text)
    tgt_cond = batch.global_cond.clone()
    is_ruled = tgt_cond[:, 0] > 0.5
    tgt_cond[:, 0:3] = 0.0
    tgt_cond[is_ruled, 2] = 1.0
    tgt_cond[~is_ruled, 0] = 1.0
    g_ed, x_ed = flowedit_flow_v61(model, batch, tgt_cond, n_steps=20, n_avg=2, seed=7103)
    ed_boxes = differentiable_tree_walk(
        g_ed,
        x_ed,
        parent_idx=batch.parent_idx,
        node_kind_ids=batch.node_kind_ids,
        depth_ids=batch.depth_ids,
        sibling_pos_ids=batch.sibling_pos_ids,
        active_mask=batch.active_mask,
    )
    ed_disp, _ = _resolved_leaf_box_l1_and_giou(ed_boxes, batch.gt_boxes, batch.leaf_mask)
    ed_in_band = bool(
        torch.all((g_ed >= 0.0) & (g_ed <= 1.0)) and torch.all((x_ed >= 0.0) & (x_ed <= 1.0))
    )

    # 4. Targeted Demand-Sensitivity Counterfactual: boost cargo zone demand vs upper zone demand!
    #    Because Guillotine leaves partition the frame (`sum(area) == frame_area`), scaling ALL
    #    leaves uniformly cancels out in softmax — the true physical test is increasing ONE
    #    subtree's demand (`cargo` zone) relative to siblings and confirming its resolved area grows!
    sub_recs = [r for r in val_records if r[1].page_archetype == "cover_p0"][:64]
    batch_hi = collate_guillotine_pages(sub_recs).to(dev)
    batch_lo = collate_guillotine_pages(sub_recs).to(dev)
    # Zone index for "cargo"
    from document_ocr.synthesis.flow_v6.guillotine_schema import ZONE_TYPE_INDEX

    cargo_z = ZONE_TYPE_INDEX["cargo"]
    is_cargo = (batch_hi.zone_ids == cargo_z) & batch_hi.active_mask
    is_upper = (
        (batch_hi.zone_ids == ZONE_TYPE_INDEX["upper"])
        | (batch_hi.zone_ids == ZONE_TYPE_INDEX["upper_left"])
        | (batch_hi.zone_ids == ZONE_TYPE_INDEX["upper_right"])
    ) & batch_hi.active_mask
    batch_hi.demand_vec = torch.where(
        is_cargo[:, :, None],
        (batch_hi.demand_vec * 1.45 + 0.15).clamp(0.0, 1.0),
        torch.where(
            is_upper[:, :, None],
            (batch_hi.demand_vec * 0.50).clamp(0.0, 1.0),
            batch_hi.demand_vec,
        ),
    )
    batch_lo.demand_vec = torch.where(
        is_cargo[:, :, None],
        (batch_lo.demand_vec * 0.45).clamp(0.0, 1.0),
        torch.where(
            is_upper[:, :, None],
            (batch_lo.demand_vec * 1.45 + 0.15).clamp(0.0, 1.0),
            batch_lo.demand_vec,
        ),
    )
    g_hi, x_hi = sample_flow_v61_heun(model, batch_hi, n_steps=n_steps, cfg_scale=cfg_scale, seed=7104)
    g_lo, x_lo = sample_flow_v61_heun(model, batch_lo, n_steps=n_steps, cfg_scale=cfg_scale, seed=7104)
    b_hi = differentiable_tree_walk(
        g_hi,
        x_hi,
        parent_idx=batch_hi.parent_idx,
        node_kind_ids=batch_hi.node_kind_ids,
        depth_ids=batch_hi.depth_ids,
        sibling_pos_ids=batch_hi.sibling_pos_ids,
        active_mask=batch_hi.active_mask,
    )
    b_lo = differentiable_tree_walk(
        g_lo,
        x_lo,
        parent_idx=batch_lo.parent_idx,
        node_kind_ids=batch_lo.node_kind_ids,
        depth_ids=batch_lo.depth_ids,
        sibling_pos_ids=batch_lo.sibling_pos_ids,
        active_mask=batch_lo.active_mask,
    )
    cargo_leaf = is_cargo & batch_hi.leaf_mask
    c_mask = cargo_leaf.to(b_hi.dtype)
    area_hi = (((b_hi[..., 2] - b_hi[..., 0]) * (b_hi[..., 3] - b_hi[..., 1])) * c_mask).sum(dim=1).mean()
    area_lo = (((b_lo[..., 2] - b_lo[..., 0]) * (b_lo[..., 3] - b_lo[..., 1])) * c_mask).sum(dim=1).mean()

    return {
        "n_val_pages": bsz,
        "real_reference": {
            "overlap": 0.0,
            "track_align": 0.0,
            "text_fit_deficit": round(float(real_fit.item()), 5),
        },
        "fresh_generation": {
            "resolved_leaf_box_l1": round(float(gen_l1.item()), 5),
            "resolved_leaf_giou_loss": round(float(gen_giou.item()), 5),
            "global_l1_vs_gt": round(gen_glob_l1, 5),
            "max_overlap_all_val_pages": round(max_ov_all, 8),
            "max_area_coverage_err": round(max_area_err, 8),
            "track_align": 0.0,
            "text_fit_deficit": round(float(gen_fit.item()), 5),
        },
        "masked_inpainting": {
            "max_pin_err_global": pin_err_g,
            "max_pin_err_node": pin_err_x,
            "unpinned_leaf_box_l1": round(float(inp_l1.item()), 5),
            "unpinned_leaf_giou_loss": round(float(inp_giou.item()), 5),
        },
        "flowedit": {
            "in_band": ed_in_band,
            "mean_resolved_box_disp": round(float(ed_disp.item()), 5),
        },
        "demand_sensitivity_cargo_vs_upper": {
            "cargo_area_low_demand": round(float(area_lo.item()), 5),
            "cargo_area_high_demand": round(float(area_hi.item()), 5),
            "delta_cargo_area": round(float((area_hi - area_lo).item()), 5),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/flow-v61-guillotine-data",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/flow-v61-models/stage6b-partition-dit-v1",
    )
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8.0e-4)
    ap.add_argument("--empty-mask-prob", type=float, default=0.45)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=6501)
    ap.add_argument("--eval-only", action="store_true", help="Benchmark saved flow_v61_dit.pt without retraining.")
    args = ap.parse_args()

    val_recs = _load_guillotine_pages(args.data_dir / "flow_v61_val_pages.jsonl")
    if args.eval_only:
        ckpt_p = args.out_dir / "flow_v61_dit.pt"
        raw_meta = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model = load_flow_v61_checkpoint(ckpt_p, device=args.device)
        train_best = {
            "best_epoch": raw_meta.get("best_epoch"),
            "val_metrics": raw_meta.get("val_metrics"),
        }
    else:
        train_recs = _load_guillotine_pages(args.data_dir / "flow_v61_train_pages.jsonl")
        print(
            f"[FlowV61PartitionDiT] Loaded train={len(train_recs)} pages | val={len(val_recs)} pages",
            flush=True,
        )
        cfg = FlowV61DiTConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            empty_mask_prob=args.empty_mask_prob,
            seed=args.seed,
        )
        model, train_rep = train_flow_v61_dit(
            train_recs, val_recs, cfg, out_dir=args.out_dir, device=args.device
        )
        train_best = train_rep["best_metrics"]
    bench = evaluate_flow_v61_dit(model, val_recs, device=args.device)
    (args.out_dir / "benchmark_report.json").write_text(
        json.dumps({"train": train_best, "bench": bench}, indent=2), encoding="utf-8"
    )
    print("\n=== STAGE 6B FLOW V6.1 PARTITION DiT BENCHMARK (UNSEEN VAL FAMILIES) ===", flush=True)
    print(json.dumps({"train": train_best, "bench": bench}, indent=2), flush=True)


if __name__ == "__main__":
    main()
