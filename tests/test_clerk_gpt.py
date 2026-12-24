"""Unit tests for ClerkGPT schema, HL-Gauss coordinate bins, VTN model, and zone-scoped decoder."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest
import torch

from document_ocr.synthesis.flow_v6.clerk_free_canvas_realizer import (
    _split_text_across_lines,
    render_clerk_free_canvas_html,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_decode import sample_clerk_pages_batched
from document_ocr.synthesis.flow_v6.clerk_gpt_model import (
    ClerkGPT,
    ClerkGPTConfig,
    ClerkGPTPageDataset,
    collate_clerk_gpt_batch,
    hl_gauss_cross_entropy,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_schema import (
    build_deterministic_form_groups,
    build_inventory_from_r35_target,
    decode_h_bin,
    decode_xyw_bin,
    encode_h_bin,
    encode_xyw_bin,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import GuillotineDocumentRecord
from document_ocr.synthesis.flow_v6.planner_6a_v61 import PlannedGuillotineDocument
from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile


def test_coordinate_quantization_precision_and_hl_gauss_monotonicity() -> None:
    """Focused 256-bin height grid preserves sub-pixel precision in [0.002, 0.022]; HL-Gauss is smooth."""
    for h_true in (0.0025, 0.0068, 0.0089, 0.0114, 0.0142, 0.0215):
        h_rec = decode_h_bin(encode_h_bin(h_true))
        assert abs(h_rec - h_true) <= 0.00011, f"h={h_true} -> {h_rec}"
    for v_true in (0.0, 0.0442, 0.2815, 0.5000, 0.9688, 1.0):
        v_rec = decode_xyw_bin(encode_xyw_bin(v_true))
        assert abs(v_rec - v_true) <= 0.0011

    # HL-Gauss loss must strongly prefer predicting bin 101 over bin 200 when target is bin 100
    tgt = torch.tensor([100])
    mask = torch.tensor([True])
    logits_near = torch.full((1, 256), -5.0)
    logits_near[0, 101] = 5.0
    logits_far = torch.full((1, 256), -5.0)
    logits_far[0, 200] = 5.0
    l_near = hl_gauss_cross_entropy(logits_near, tgt, mask, sigma=1.0)
    l_far = hl_gauss_cross_entropy(logits_far, tgt, mask, sigma=1.0)
    assert l_near < l_far - 2.0


def test_clerk_gpt_forward_backward_and_zone_scoped_completeness() -> None:
    """ClerkGPT trains cleanly on real compiled pages and guarantees 100% completeness even untrained."""
    val_pages_p = Path("artifacts/flow-v61-clerk-data/clerk_gpt_val_pages.jsonl")
    val_docs_p = Path("artifacts/flow-v61-guillotine-data/flow_v61_val_docs.jsonl")
    if not val_pages_p.exists() or not val_docs_p.exists():
        pytest.skip("Compiled ClerkGPT val corpus not on disk")

    recs = [json.loads(ln) for ln in val_pages_p.open(encoding="utf-8") if ln.strip()][:8]
    ds = ClerkGPTPageDataset(recs, augment=True)
    batch = collate_clerk_gpt_batch([ds[i] for i in range(4)])

    cfg = ClerkGPTConfig(d_model=128, n_heads=4, d_ff=256, enc_layers=2, dec_layers=2, vtn_layers=1, z_dim=16)
    model = ClerkGPT(cfg)
    model.train()
    losses = model.forward_loss(batch, kl_weight=0.02)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 20 and all(g == g for g in grad_norms)

    # Full-size param count check (~8M-10M params)
    full_m = ClerkGPT(ClerkGPTConfig())
    n_params = sum(p.numel() for p in full_m.parameters())
    assert 6_000_000 <= n_params <= 14_000_000, f"Unexpected param count: {n_params}"

    # Verify 100% zone-scoped completeness even on an UNTRAINED random-weight model!
    gdocs = [GuillotineDocumentRecord.from_dict(json.loads(ln)) for ln in val_docs_p.open(encoding="utf-8") if ln.strip()][:4]
    rng = random.Random(123)
    surf = DocSurfaceProfile.sample(rng)
    sample_target = {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "TESTBL998877",
        "negotiability": "negotiable",
        "parties": {
            "shipper": {
                "name": "ALPHA MARINE EXPORTS LTD",
                "addressLine": "12 HARBOUR ROAD, SINGAPORE 098765",
                "partyIdentifiers": [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "SG12345678"}],
            },
            "consignee": {"name": "DUBAI GULF TRADING FZE", "addressLine": "JAFZA PLOT 44, DUBAI, UAE"},
        },
        "transport": {"carrierName": "OCEANIC LINE", "vesselName": "MV HORIZON", "voyageNumber": "240E"},
        "route": {"portOfLoading": {"name": "SINGAPORE"}, "portOfDischarge": {"name": "JEBEL ALI"}},
        "freight": {"paymentArrangement": "prepaid", "paymentPlace": {"name": "SINGAPORE"}},
        "containerInformation": [
            {
                "equipmentIdentifier": "MSCU1234567",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "SL900123"}],
            }
        ],
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL HYDRAULIC VALVES AND FITTINGS",
                "hsCodes": ["84812010"],
                "numberAndTypeOfPackages": [{"packageQuantity": 40, "packageFamily": "PALLET"}],
                "grossWeight": {"value": 12450.5, "unit": "kilogram"},
                "volume": {"value": 28.4, "unit": "cubic_metre"},
            }
        ],
        "issueDate": "2026-05-12",
        "placeOfIssue": {"name": "SINGAPORE"},
    }
    items = []
    for gd in gdocs[:2]:
        inv = build_inventory_from_r35_target(
            target=sample_target,
            surf=surf,
            page_index=0,
            page_archetype="cover_p0",
            page_ctrs=sample_target["containerInformation"],
            date_fmt_fn=str,
            rng=rng,
        )
        assert any(s.atom_type == "consignee_name" and "ORDER" in s.display_text.upper() for s in inv)
        groups, _ = build_deterministic_form_groups(gd.pages[0])
        assert any(g.group_kind == "cargo_canvas" for g in groups)
        items.append((gd.pages[0], gd.style, inv))

    gen_pages = sample_clerk_pages_batched(model, items, enforce_completeness=True, seed=99)
    for gp in gen_pages:
        assert gp.required_slots_placed == gp.required_slots_total, (
            f"Incomplete decode: {gp.required_slots_placed}/{gp.required_slots_total}"
        )
        assert len(gp.lines) >= gp.required_slots_total
        for ln in gp.lines:
            assert 0.0 <= ln.box[0] < ln.box[2] <= 1.0
            assert 0.0 <= ln.box[1] < ln.box[3] <= 1.0

    # Stage 3 Dumb Absolute-Canvas Realizer: verbatim fidelity + blank/filled wall invariance!
    chunks = _split_text_across_lines("PLOT MO-0428 P.O. BOX 18493 HAMRIYAH FREE ZONE SHARJAH UAE", [0.22, 0.25, 0.20])
    assert len(chunks) == 3 and " ".join(chunks) == "PLOT MO-0428 P.O. BOX 18493 HAMRIYAH FREE ZONE SHARJAH UAE"

    plan_doc = PlannedGuillotineDocument(
        style=gdocs[0].style,
        pages=(gdocs[0].pages[0],),
        container_presentation="p0_only",
        n_ctrs_on_p0=1,
        has_legal_sheet=False,
        compositional_mix=False,
    )
    filled_html, f_meta = render_clerk_free_canvas_html(
        plan=plan_doc, clerk_pages=[gen_pages[0]], target=sample_target, seed=77, blank_only=False
    )
    blank_html, _ = render_clerk_free_canvas_html(
        plan=plan_doc, clerk_pages=[gen_pages[0]], target=sample_target, seed=77, blank_only=True
    )
    assert "<!-- FLOW_V61_CLERK_GPT_FREE_CANVAS -->" in filled_html
    assert f_meta["p0_req_placed"] == f_meta["p0_req_total"]
    assert "TESTBL998877" in filled_html
    assert "MSCU1234567" in filled_html
    assert "SL900123" in filled_html
    assert "TESTBL998877" not in blank_html
    assert "MSCU1234567" not in blank_html
    # Background form walls must be 100% character-identical between Blank and Filled!
    assert re.findall(r"<div class='cf-wall'[^>]+></div>", blank_html) == re.findall(
        r"<div class='cf-wall'[^>]+></div>", filled_html
    )
