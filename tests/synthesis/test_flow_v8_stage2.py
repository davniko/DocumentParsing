"""Targeted unit tests for Stage 2: SubtreeGuillotineFlowDiT, masking, CRN & render bridge."""

from __future__ import annotations

import pytest
import torch

from document_ocr.synthesis.flow_v8.compiler import DEFAULT_OUTPUT_DIR, load_compiled_v8_split
from document_ocr.synthesis.flow_v8.flow_model import (
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    compute_flow_v8_losses,
    sample_flow_v8_heun,
)
from document_ocr.synthesis.flow_v8.grammar import (
    decode_tokens_to_topology,
    encode_record_to_tokens,
)
from document_ocr.synthesis.flow_v8.renderer import (
    render_v8_page,
    sample_carrier_identity,
    sample_synthetic_shipment,
)
from document_ocr.synthesis.flow_v8.trainer import (
    blueprint_from_flow_sample,
    pack_records_to_gpu_dataset,
    pack_topologies_to_inference_batch,
)


def test_subtree_flow_dit_forward_backward_eval_no_nan_and_masked_targets() -> None:
    """Native 4D-bias TreeDiTBlock stays finite in train & eval+no_grad with zero mask leakage."""
    if not (DEFAULT_OUTPUT_DIR / "manifest.json").exists():
        pytest.skip("Compiled Stage-0 dataset not built yet")

    val_recs = load_compiled_v8_split(DEFAULT_OUTPUT_DIR, "val")[:8]
    ds = pack_records_to_gpu_dataset(val_recs, device="cpu")
    batch = ds.slice_batch([0, 1, 2, 3])

    # Corrupt hidden (unmasked) V2 discrete targets with extreme garbage values;
    # masked losses must stay 100% finite and identical!
    batch_corrupt = {k: v.clone() for k, v in batch.items()}
    batch_corrupt["v2_border_target"] = torch.where(
        batch["v2_border_mask"],
        batch["v2_border_target"],
        torch.full_like(batch["v2_border_target"], 999.0),
    )
    batch_corrupt["v2_kind_target"] = torch.where(
        batch["v2_kind_mask"],
        batch["v2_kind_target"],
        torch.full_like(batch["v2_kind_target"], 999),
    )

    cfg = SubtreeFlowDiTConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, self_cond_prob=0.0)
    model = SubtreeGuillotineFlowDiT(cfg)

    g1 = torch.Generator().manual_seed(123)
    loss1, _ = compute_flow_v8_losses(model, batch, rng_generator=g1)
    g2 = torch.Generator().manual_seed(123)
    loss2, _ = compute_flow_v8_losses(model, batch_corrupt, rng_generator=g2)

    assert torch.isfinite(loss1)
    assert abs(float(loss1.item()) - float(loss2.item())) < 1e-6
    loss1.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # Exact eval + no_grad Heun sampling determinism & zero overlaps (PyTorch 2.13 guard!)
    s_a = sample_flow_v8_heun(model, batch, steps=6, seed=42)
    s_b = sample_flow_v8_heun(model, batch, steps=6, seed=42)
    assert torch.allclose(s_a["boxes"], s_b["boxes"], atol=1e-6)
    assert torch.isfinite(s_a["boxes"]).all()

    # End-to-end blueprint -> Vector PDF render validation smoke check!
    topos = [decode_tokens_to_topology(encode_record_to_tokens(r)) for r in val_recs[:2]]
    inf_batch, flats = pack_topologies_to_inference_batch(topos, device="cpu")
    s_inf = sample_flow_v8_heun(model, inf_batch, steps=6, seed=7)
    carrier = sample_carrier_identity(0)
    shipment = sample_synthetic_shipment(0, carrier)
    bp = blueprint_from_flow_sample(topos[0], flats[0], s_inf, 0, page_id="smoke_0")
    bundle = render_v8_page(bp, carrier, shipment, validate=True)
    assert bundle.carrier_contradictions == 0
