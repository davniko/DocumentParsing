"""Train and benchmark Stage 6B `FlowV6DiT` on the leak-free Flow v6 structural corpus."""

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

from document_ocr.synthesis.flow_v6.flow_dit import (  # noqa: E402
    FlowV6DiT,
    FlowV6DiTConfig,
    _physical_text_fit_loss,
    _shared_track_alignment_loss,
    _sibling_overlap_loss,
    collate_flow_v6_pages,
    flowedit_flow_v6,
    sample_flow_v6_heun,
    train_flow_v6_dit,
)
from document_ocr.synthesis.flow_v6.schema import (  # noqa: E402
    FlowV6PageRecord,
    StyleContext,
)


def _load_page_records(path: Path) -> list[tuple[StyleContext, FlowV6PageRecord]]:
    out: list[tuple[StyleContext, FlowV6PageRecord]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out.append(
                (StyleContext.from_dict(row["style"]), FlowV6PageRecord.from_dict(row["page"]))
            )
    return out


@torch.no_grad()
def evaluate_flow_v6_dit(
    model: FlowV6DiT,
    val_records: list[tuple[StyleContext, FlowV6PageRecord]],
    *,
    device: str = "cuda",
    n_steps: int = 24,
    cfg_scale: float = 1.2,
) -> dict[str, Any]:
    """Run 4-mode quantitative benchmark on strictly unseen validation families."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model.eval()
    batch = collate_flow_v6_pages(val_records).to(dev)
    bsz, _m_len, _ = batch.elem_x1.shape

    # 1. Fresh generation from noise (m = 0)
    g_gen, e_gen = sample_flow_v6_heun(
        model, batch, n_steps=n_steps, cfg_scale=cfg_scale, seed=7001
    )
    m_f = batch.active_mask[:, :, None].to(e_gen.dtype)
    gen_ov = float(_sibling_overlap_loss(e_gen, batch.active_mask, batch.parent_idx).item())
    gen_trk = float(
        _shared_track_alignment_loss(
            e_gen, batch.active_mask, batch.parent_idx, batch.track_ids
        ).item()
    )
    gen_fit = float(
        _physical_text_fit_loss(
            g_gen, e_gen, batch.active_mask, batch.parent_idx, batch.total_adv_em
        ).item()
    )
    real_ov = float(
        _sibling_overlap_loss(batch.elem_x1, batch.active_mask, batch.parent_idx).item()
    )
    real_trk = float(
        _shared_track_alignment_loss(
            batch.elem_x1, batch.active_mask, batch.parent_idx, batch.track_ids
        ).item()
    )
    real_fit = float(
        _physical_text_fit_loss(
            batch.global_x1, batch.elem_x1, batch.active_mask, batch.parent_idx, batch.total_adv_em
        ).item()
    )
    gen_box_l1 = float(
        (
            ((e_gen[..., :4] - batch.elem_x1[..., :4]).abs() * m_f).sum()
            / (m_f.sum() * 4.0).clamp(min=1.0)
        ).item()
    )
    gen_glob_l1 = float((g_gen - batch.global_x1).abs().mean().item())

    # 2. Masked inpainting (pin global frame + first half of active elements)
    g_mask = torch.ones_like(batch.global_x1)
    e_mask = torch.zeros_like(batch.elem_x1)
    for b in range(bsz):
        act = torch.nonzero(batch.active_mask[b], as_tuple=False).flatten()
        k = max(1, len(act) // 2)
        e_mask[b, act[:k]] = 1.0
    g_inp, e_inp = sample_flow_v6_heun(
        model,
        batch,
        n_steps=n_steps,
        cfg_scale=cfg_scale,
        seed=7002,
        g_pin_mask=g_mask,
        g_pin_val=batch.global_x1,
        e_pin_mask=e_mask,
        e_pin_val=batch.elem_x1,
    )
    pin_err_g = float((g_inp - batch.global_x1).abs().max().item())
    pin_err_e = float(((e_inp - batch.elem_x1).abs() * e_mask).max().item())
    unp_e = (1.0 - e_mask) * m_f
    inp_unp_l1 = float(
        (
            ((e_inp[..., :4] - batch.elem_x1[..., :4]).abs() * unp_e[..., :4]).sum()
            / unp_e[..., :4].sum().clamp(min=1.0)
        ).item()
    )
    inp_ov = float(_sibling_overlap_loss(e_inp, batch.active_mask, batch.parent_idx).item())

    # 3. Inversion-free FlowEdit (flip form_style ruled_grid <-> open_text)
    tgt_cond = batch.global_cond.clone()
    is_ruled = tgt_cond[:, 0] > 0.5
    tgt_cond[:, 0:3] = 0.0
    tgt_cond[is_ruled, 2] = 1.0
    tgt_cond[~is_ruled, 0] = 1.0
    g_ed, e_ed = flowedit_flow_v6(model, batch, tgt_cond, n_steps=20, n_avg=2, seed=7003)
    ed_disp = float(
        (
            ((e_ed[..., :4] - batch.elem_x1[..., :4]).abs() * m_f).sum()
            / (m_f.sum() * 4.0).clamp(min=1.0)
        ).item()
    )
    ed_ov = float(_sibling_overlap_loss(e_ed, batch.active_mask, batch.parent_idx).item())
    ed_in_band = bool(
        torch.all((g_ed >= 0.0) & (g_ed <= 1.0)) and torch.all((e_ed >= 0.0) & (e_ed <= 1.0))
    )

    # 4. Demand-sensitivity counterfactual (scale active demand up vs down on same noise seed!)
    batch_hi = collate_flow_v6_pages(val_records[:64]).to(dev)
    batch_lo = collate_flow_v6_pages(val_records[:64]).to(dev)
    batch_hi.demand_vec = (batch_hi.demand_vec * 1.35).clamp(0.0, 1.0)
    batch_lo.demand_vec = (batch_lo.demand_vec * 0.45).clamp(0.0, 1.0)
    _, e_hi = sample_flow_v6_heun(model, batch_hi, n_steps=n_steps, cfg_scale=cfg_scale, seed=7004)
    _, e_lo = sample_flow_v6_heun(model, batch_lo, n_steps=n_steps, cfg_scale=cfg_scale, seed=7004)
    m64 = batch_hi.active_mask.to(e_hi.dtype)
    area_hi = ((e_hi[..., 2] * e_hi[..., 3]) * m64).sum() / m64.sum().clamp(min=1.0)
    area_lo = ((e_lo[..., 2] * e_lo[..., 3]) * m64).sum() / m64.sum().clamp(min=1.0)

    return {
        "n_val_pages": bsz,
        "real_reference": {
            "overlap": round(real_ov, 5),
            "track_align": round(real_trk, 5),
            "text_fit_deficit": round(real_fit, 5),
        },
        "fresh_generation": {
            "box_l1_vs_gt": round(gen_box_l1, 5),
            "global_l1_vs_gt": round(gen_glob_l1, 5),
            "overlap": round(gen_ov, 5),
            "track_align": round(gen_trk, 5),
            "text_fit_deficit": round(gen_fit, 5),
        },
        "masked_inpainting": {
            "max_pin_err_global": pin_err_g,
            "max_pin_err_elem": pin_err_e,
            "unpinned_box_l1_vs_gt": round(inp_unp_l1, 5),
            "overlap": round(inp_ov, 5),
        },
        "flowedit": {
            "in_band": ed_in_band,
            "mean_box_disp": round(ed_disp, 5),
            "overlap": round(ed_ov, 5),
        },
        "demand_sensitivity": {
            "mean_area_low_demand": round(float(area_lo.item()), 5),
            "mean_area_high_demand": round(float(area_hi.item()), 5),
            "delta_area": round(float((area_hi - area_lo).item()), 5),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark Stage 6B FlowV6DiT.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/flow-v6-structural-data",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/flow-v6-models/stage6b-dit-v1",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8.0e-4)
    parser.add_argument("--empty-mask-prob", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=6401)
    args = parser.parse_args()

    train_recs = _load_page_records(args.data_dir / "flow_v6_train_pages.jsonl")
    val_recs = _load_page_records(args.data_dir / "flow_v6_val_pages.jsonl")
    print(
        f"[FlowV6DiT] Loaded train={len(train_recs)} pages | val={len(val_recs)} pages", flush=True
    )

    cfg = FlowV6DiTConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        empty_mask_prob=args.empty_mask_prob,
        seed=args.seed,
    )
    model, train_rep = train_flow_v6_dit(
        train_recs, val_recs, cfg, out_dir=args.out_dir, device=args.device
    )
    bench = evaluate_flow_v6_dit(model, val_recs, device=args.device)
    (args.out_dir / "benchmark_report.json").write_text(
        json.dumps(bench, indent=2), encoding="utf-8"
    )
    print("\n=== STAGE 6B FLOW V6 BENCHMARK (UNSEEN VAL FAMILIES) ===", flush=True)
    print(json.dumps({"train": train_rep["best_metrics"], "bench": bench}, indent=2), flush=True)


if __name__ == "__main__":
    main()
