"""Unit tests for Stage 6B Flow v6.1 Differentiable Guillotine Partition DiT."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from document_ocr.synthesis.flow_v6.flow_dit_v61 import (
    FlowV61DiTConfig,
    FlowV61PartitionDiT,
    _guillotine_text_fit_loss,
    collate_guillotine_pages,
    differentiable_tree_walk,
    flowedit_flow_v61,
    sample_flow_v61_heun,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext


def _load_sample_pages(k: int = 4) -> list[tuple[StyleContext, GuillotinePageRecord]]:
    p = Path("artifacts/flow-v61-guillotine-data/flow_v61_val_pages.jsonl")
    if not p.exists():
        pytest.skip("Flow v6.1 corpus not built on disk")
    out: list[tuple[StyleContext, GuillotinePageRecord]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out.append(
                (StyleContext.from_dict(row["style"]), GuillotinePageRecord.from_dict(row["page"]))
            )
            if len(out) >= k:
                break
    return out


def test_differentiable_tree_walk_matches_numpy_exact_and_propagates_grad() -> None:
    recs = _load_sample_pages(4)
    batch = collate_guillotine_pages(recs)

    g_hat = batch.global_x1.clone().requires_grad_(True)
    x_hat = batch.node_x1.clone().requires_grad_(True)
    pred_boxes = differentiable_tree_walk(
        g_hat,
        x_hat,
        parent_idx=batch.parent_idx,
        node_kind_ids=batch.node_kind_ids,
        depth_ids=batch.depth_ids,
        sibling_pos_ids=batch.sibling_pos_ids,
        active_mask=batch.active_mask,
    )

    # 1. Exact numerical match against NumPy `resolve_flat_tree_boxes`
    for b, (_st, pg) in enumerate(recs):
        ref = torch.tensor(resolve_flat_tree_boxes(pg.global_frame, pg.nodes), dtype=torch.float32)
        got = pred_boxes[b, : len(pg.nodes)].detach()
        max_diff = float((ref - got).abs().max().item())
        assert max_diff < 1e-4, f"TreeWalk mismatch on sample {b}: max_diff={max_diff}"

    # 2. Gradient flows cleanly from leaf text-fit loss into internal split logits AND global frame!
    loss = _guillotine_text_fit_loss(
        g_hat, x_hat, pred_boxes, batch.leaf_mask, batch.total_adv_em + 60.0
    )
    loss.backward()
    assert g_hat.grad is not None and torch.isfinite(g_hat.grad).all()
    assert x_hat.grad is not None and torch.isfinite(x_hat.grad).all()
    # Nonzero gradient on internal split logits (`dim 0`) and leaf typography (`dim 1`)
    assert float(x_hat.grad[..., 0].abs().sum().item()) > 0.0
    assert float(x_hat.grad[..., 1].abs().sum().item()) > 0.0


def test_flow_v61_dit_forward_inpaint_exact_pin_and_flowedit() -> None:
    recs = _load_sample_pages(3)
    batch = collate_guillotine_pages(recs)
    cfg = FlowV61DiTConfig(d_model=64, n_heads=4, n_layers=2, epochs=1)
    model = FlowV61PartitionDiT(cfg)
    model.eval()

    # 1. Fresh generation
    g_gen, x_gen = sample_flow_v61_heun(model, batch, n_steps=4, cfg_scale=1.15, seed=11)
    assert torch.all((g_gen >= 0.0) & (g_gen <= 1.0))
    assert torch.all((x_gen >= 0.0) & (x_gen <= 1.0))

    # 2. Exact masked inpainting (`max_pin_err == 0.0`)
    g_mask = torch.ones_like(batch.global_x1)
    x_mask = torch.zeros_like(batch.node_x1)
    x_mask[:, :5, :] = 1.0
    g_inp, x_inp = sample_flow_v61_heun(
        model,
        batch,
        n_steps=4,
        cfg_scale=1.15,
        seed=12,
        g_pin_mask=g_mask,
        g_pin_val=batch.global_x1,
        x_pin_mask=x_mask,
        x_pin_val=batch.node_x1,
    )
    assert float((g_inp - batch.global_x1).abs().max().item()) == 0.0
    assert float(((x_inp - batch.node_x1).abs() * x_mask).max().item()) == 0.0

    # 3. Inversion-free FlowEdit stays in `[0, 1]`
    tgt_cond = batch.global_cond.clone()
    tgt_cond[:, 0:3] = torch.tensor([0.0, 0.0, 1.0])
    g_ed, x_ed = flowedit_flow_v61(model, batch, tgt_cond, n_steps=4, n_avg=1, seed=13)
    assert torch.all((g_ed >= 0.0) & (g_ed <= 1.0))
    assert torch.all((x_ed >= 0.0) & (x_ed <= 1.0))
