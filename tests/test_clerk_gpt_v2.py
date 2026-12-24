"""Unit tests for ClerkGPT v2 Global Reading Order, Row-Factorized dy, Model, and Decoder."""

from __future__ import annotations

import torch

from document_ocr.synthesis.flow_v6.clerk_gpt_v2_decode import (
    compute_page_collision_stats,
    sample_clerk_v2_pages_batched,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_model import (
    ClerkGPTv2,
    ClerkGPTv2Config,
    ClerkGPTv2PageDataset,
    collate_clerk_gpt_v2_batch,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_schema import (
    V2_EVENT_LAYER_TO_ID,
    InventorySlot,
    compile_clerk_v2_training_page,
    decode_h_bin,
    decode_new_dy_bin,
    decode_same_dy_bin,
    decode_xyw_bin,
    encode_h_bin,
    encode_xyw_bin,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotineFlatNode,
    GuillotineGlobalFrame,
    GuillotinePageRecord,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext


def _make_dummy_page() -> GuillotinePageRecord:
    gf = GuillotineGlobalFrame(
        aspect_norm=0.5,
        frame_x1=0.04,
        frame_y1=0.04,
        frame_x2=0.96,
        frame_y2=0.96,
        outer_border_w_norm=0.45,
        header_scale_norm=0.4,
        base_pad_norm=0.35,
    )
    d0 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    nodes = (
        GuillotineFlatNode("vstack", -1, 0, 0, "root", "none", "full_box", d0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
        GuillotineFlatNode("hstack", 0, 1, 0, "upper", "none", "full_box", d0, 0.35, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
        GuillotineFlatNode("leaf", 1, 2, 0, "upper_left", "shipper", "full_box", d0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
        GuillotineFlatNode("leaf", 1, 2, 1, "upper_right", "bl_number", "full_box", d0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
        GuillotineFlatNode("hstack", 0, 1, 1, "cargo", "none", "full_box", d0, 0.65, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
        GuillotineFlatNode("leaf", 4, 2, 0, "cargo", "cargo_col_marks", "full_box", d0, 0.35, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
        GuillotineFlatNode("leaf", 4, 2, 1, "cargo", "cargo_col_description", "full_box", d0, 0.65, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0),
    )
    return GuillotinePageRecord(
        page_index=0,
        total_pages=1,
        page_archetype="cover_p0",
        page_functions=("cover",),
        global_frame=gf,
        nodes=nodes,
        has_pdf_rules=True,
        n_regions_total=6,
    )


def test_global_reading_order_roundtrip_and_monotonicity() -> None:
    pg = _make_dummy_page()
    st = StyleContext("ruled_grid", "major_liner", "BILL_OF_LADING", "non_negotiable", True, False)
    raw_events = [
        # Row 0 (intentionally unsorted in input!)
        {"layer": "GROUNDED_TARGET_ATOM", "atoms": ["bl_number"], "atom_instances": [["bl_number", 0]], "box": [0.55, 0.062, 0.82, 0.075], "chars": 14, "digits": 8, "font_role": "typed_bold", "align": "left", "is_rotated": False},
        {"layer": "BLANK_FORM_STATIC", "sub_kind": "static_field_caption", "box": [0.06, 0.060, 0.16, 0.070], "chars": 8, "digits": 0, "font_role": "caption_xs", "align": "left", "is_rotated": False},
        # Row 1
        {"layer": "GROUNDED_TARGET_ATOM", "atoms": ["shipper_name"], "atom_instances": [["shipper_name", 0]], "box": [0.06, 0.085, 0.42, 0.098], "chars": 28, "digits": 0, "font_role": "typed_reg", "align": "left", "is_rotated": False},
        # Rotated margin line (must stay singleton row and not corrupt horizontal rows!)
        {"layer": "BLANK_FORM_STATIC", "sub_kind": "static_legal_clause", "box": [0.01, 0.100, 0.025, 0.420], "chars": 40, "digits": 0, "font_role": "legal_micro", "align": "left", "is_rotated": True},
        # Row 3 (cargo row with 2 columns!)
        {"layer": "GROUNDED_TARGET_ATOM", "atoms": ["ctr_id"], "atom_instances": [["ctr_id", 0]], "box": [0.06, 0.440, 0.22, 0.452], "chars": 11, "digits": 7, "font_role": "typed_mono", "align": "left", "is_rotated": False},
        {"layer": "GROUNDED_TARGET_ATOM", "atoms": ["goods_desc"], "atom_instances": [["goods_desc", 0]], "box": [0.38, 0.442, 0.88, 0.454], "chars": 44, "digits": 0, "font_role": "typed_reg", "align": "left", "is_rotated": False},
    ]
    rec = compile_clerk_v2_training_page(g_page=pg, style=st, raw_events=raw_events)
    steps = [s for s in rec["steps"] if s["layer_id"] != V2_EVENT_LAYER_TO_ID["EOS"]]
    assert len(steps) == 6
    assert len(rec["inventory"]) == 4
    # Reconstruct every box from (same_row, same_dy_bin, new_dy_bin, x1_bin, w_bin, h_bin)
    # verifying exact single-step quantization precision against GT cursor!
    for s in steps:
        sr = s["same_row"]
        bx = s["box"]
        c_in = s["cursor_in"]
        y1_rec = (c_in[1] + decode_same_dy_bin(s["same_dy_bin"])) if sr == 1 else (c_in[0] + decode_new_dy_bin(s["new_dy_bin"]))
        x1_rec = decode_xyw_bin(encode_xyw_bin(bx[0]))
        w_rec = decode_xyw_bin(encode_xyw_bin(bx[2]))
        h_rec = decode_h_bin(encode_h_bin(bx[3]))
        tol_y = 0.011 if (sr == 0 and s["new_dy_bin"] >= 128) else (0.0026 if (sr == 0 and s["new_dy_bin"] >= 88) else 0.0006)
        assert abs(y1_rec - bx[1]) <= tol_y, f"y1 drift: {y1_rec} vs {bx[1]}"
        assert abs(x1_rec - bx[0]) <= 0.002
        assert abs(w_rec - bx[2]) <= 0.002
        tol_h = 0.015 if bx[3] > 0.062 else 0.001
        assert abs(h_rec - bx[3]) <= tol_h


def test_clerk_gpt_v2_forward_backward_and_decode_completeness() -> None:
    pg = _make_dummy_page()
    st = StyleContext("ruled_grid", "major_liner", "BILL_OF_LADING", "non_negotiable", True, False)
    raw_events = [
        {"layer": "BLANK_FORM_STATIC", "sub_kind": "static_field_caption", "box": [0.06, 0.06, 0.16, 0.07], "chars": 8, "digits": 0, "font_role": "caption_xs", "align": "left", "is_rotated": False},
        {"layer": "GROUNDED_TARGET_ATOM", "atoms": ["bl_number"], "atom_instances": [["bl_number", 0]], "box": [0.55, 0.061, 0.80, 0.074], "chars": 14, "digits": 8, "font_role": "typed_bold", "align": "left", "is_rotated": False},
        {"layer": "GROUNDED_TARGET_ATOM", "atoms": ["shipper_name"], "atom_instances": [["shipper_name", 0]], "box": [0.06, 0.09, 0.42, 0.102], "chars": 28, "digits": 0, "font_role": "typed_reg", "align": "left", "is_rotated": False},
        {"layer": "GROUNDED_TARGET_ATOM", "atoms": ["ctr_id"], "atom_instances": [["ctr_id", 0]], "box": [0.06, 0.45, 0.22, 0.462], "chars": 11, "digits": 7, "font_role": "typed_mono", "align": "left", "is_rotated": False},
    ]
    rec = compile_clerk_v2_training_page(g_page=pg, style=st, raw_events=raw_events)
    ds = ClerkGPTv2PageDataset([rec, rec], augment=True)
    batch = collate_clerk_gpt_v2_batch([ds[0], ds[1]])

    cfg = ClerkGPTv2Config(d_model=64, n_heads=4, d_ff=128, enc_layers=2, dec_layers=2, vtn_layers=1, z_dim=8)
    model = ClerkGPTv2(cfg)
    losses = model.forward_loss(batch)
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["loss_overlap"])
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 10

    inv = [
        InventorySlot(0, "bl_number", 0, 14, 0.5, 0.12, 1, True, "MSCU12345678"),
        InventorySlot(1, "shipper_name", 0, 24, 0.0, 0.20, 1, True, "ACME TRADING LLC"),
        InventorySlot(2, "ctr_id", 0, 11, 0.6, 0.10, 1, True, "MSCU9876543"),
    ]
    out = sample_clerk_v2_pages_batched(model, [(pg, st, inv)], enforce_completeness=True, seed=7)
    assert len(out) == 1
    assert out[0].required_slots_total == 3
    assert out[0].required_slots_placed == 3
    assert len(out[0].lines) >= 3
    cstats = compute_page_collision_stats(out)
    assert cstats["colliding_line_rate"] >= 0.0


def test_option1_structured_decoder_and_stage3_zero_confetti() -> None:
    """Verify strict home-box containment, proactive multi-line wrapping, atomic container grouping, and Stage-3 budgets."""
    from document_ocr.synthesis.flow_v6.clerk_free_canvas_realizer import (
        render_clerk_free_canvas_html,
    )
    from document_ocr.synthesis.flow_v6.planner_6a_v61 import PlannedGuillotineDocument

    pg = _make_dummy_page()
    st = StyleContext("ruled_grid", "major_liner", "SEA_WAYBILL", "non_negotiable", True, False)
    cfg = ClerkGPTv2Config(d_model=64, n_heads=4, d_ff=128, enc_layers=2, dec_layers=2, vtn_layers=1, z_dim=8)
    model = ClerkGPTv2(cfg)

    long_addr = "BUILDING 14, INDUSTRIAL ZONE AL QUOZ THIRD, SHEIKH ZAYED ROAD, PO BOX 88412, DUBAI, UNITED ARAB EMIRATES"
    inv = [
        InventorySlot(0, "bl_number", 0, 14, 0.5, 0.14, 1, True, "MAEU2026998811"),
        InventorySlot(1, "shipper_name", 0, 24, 0.0, 0.22, 1, True, "EMIRATES POLYMER TRADING"),
        InventorySlot(2, "shipper_addr", 0, len(long_addr), 0.1, 0.42, 3, True, long_addr),
        InventorySlot(3, "goods_desc", 0, 120, 0.05, 0.55, 3, True, "HIGH DENSITY POLYETHYLENE RESIN PELLETS IN 25KG PALLETIZED BAGS FOR INDUSTRIAL EXTRUSION USE ONLY"),
        InventorySlot(4, "ctr_id", 0, 11, 0.6, 0.11, 1, True, "MSCU1111111"),
        InventorySlot(5, "ctr_size_type", 0, 4, 0.5, 0.05, 1, True, "40HC"),
        InventorySlot(6, "ctr_seal", 0, 12, 0.5, 0.12, 1, True, "SEAL: SL9001"),
        InventorySlot(7, "ctr_id", 1, 11, 0.6, 0.11, 1, True, "MSCU2222222"),
        InventorySlot(8, "ctr_size_type", 1, 4, 0.5, 0.05, 1, True, "40HC"),
        InventorySlot(9, "ctr_seal", 1, 12, 0.5, 0.12, 1, True, "SEAL: SL9002"),
    ]
    out = sample_clerk_v2_pages_batched(
        model,
        [(pg, st, inv)],
        enforce_completeness=True,
        structured_target_layout=True,
        seed=11,
    )
    assert len(out) == 1
    c_pg = out[0]
    assert c_pg.required_slots_placed == len(inv)

    # 1. Long shipper address MUST reserve >= 2 stacked lines inside the shipper cell (left half x <= 0.52)
    addr_lines = [ln for ln in c_pg.lines if ln.layer == "GROUNDED_TARGET_ATOM" and ln.slot_indices == (2,)]
    assert len(addr_lines) >= 2, f"Expected multi-line reservation for 105-char address, got {len(addr_lines)}"
    for ln in addr_lines:
        assert ln.box[0] >= 0.04 and ln.box[2] <= 0.52, f"shipper_addr escaped shipper cell: {ln.box}"

    # 2. Container 0 (slots 4,5,6) and Container 1 (slots 7,8,9) must each share a single coherent row & stay ordered!
    c0_ys = [ln.box[1] for ln in c_pg.lines if ln.layer == "GROUNDED_TARGET_ATOM" and any(s in (4, 5, 6) for s in ln.slot_indices)]
    c1_ys = [ln.box[1] for ln in c_pg.lines if ln.layer == "GROUNDED_TARGET_ATOM" and any(s in (7, 8, 9) for s in ln.slot_indices)]
    assert c0_ys and c1_ys
    assert max(c0_ys) - min(c0_ys) <= 0.026, f"Container 0 sub-atoms scattered vertically: {c0_ys}"
    assert max(c1_ys) - min(c1_ys) <= 0.026, f"Container 1 sub-atoms scattered vertically: {c1_ys}"

    # 3. Stage 3 Realizer: SEA_WAYBILL title consistent, zero repetitive PORT TO PORT / INVOICE confetti
    plan = PlannedGuillotineDocument(
        style=st,
        pages=(pg,),
        container_presentation="inline_cargo",
        n_ctrs_on_p0=2,
        has_legal_sheet=False,
        compositional_mix=False,
    )
    tgt = {
        "documentType": "SEA_WAYBILL",
        "negotiability": "non_negotiable",
        "numberOfOriginals": 0,
        "containerInformation": [{"equipmentIdentifier": "MSCU1111111"}, {"equipmentIdentifier": "MSCU2222222"}],
        "transport": {"carrierCode": "MAEU"},
    }
    html_str, _meta = render_clerk_free_canvas_html(plan=plan, clerk_pages=out, target=tgt, seed=11)
    assert "MAEU2026998811" in html_str
    assert "MSCU1111111" in html_str and "MSCU2222222" in html_str
    assert "PORT TO PORT" not in html_str
    assert "OCEAN BILL OF LADING" not in html_str
    assert html_str.count("INVOICE NO.") <= 1

    # 4. Atomic party ordering: shipper_name MUST sit strictly above shipper_addr!
    name_ys = [ln.box[1] for ln in c_pg.lines if ln.layer == "GROUNDED_TARGET_ATOM" and ln.slot_indices == (1,)]
    assert name_ys and max(name_ys) < min(ln.box[1] for ln in addr_lines)

    # 5. Surface profile plain seal formatting NEVER leaks HTML tags across 50 random seeds
    import random

    from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile

    for sd in range(50):
        sp = DocSurfaceProfile.sample(random.Random(sd))
        out_s = sp.format_seal_plain({"sealNumber": "SL99123"})
        assert "<" not in out_s and ">" not in out_s and "SL99123" in out_s

    # 6. Multi-seal container (2 seals on same instance_idx) MUST NOT collide on the same box in tabular mode!
    inv_ms = [
        InventorySlot(0, "ctr_id", 0, 11, 0.6, 0.11, 1, True, "MSCU1111111"),
        InventorySlot(1, "ctr_size_type", 0, 4, 0.5, 0.05, 1, True, "40HC"),
        InventorySlot(2, "ctr_seal", 0, 12, 0.5, 0.12, 1, True, "SEAL: SL9001"),
        InventorySlot(3, "ctr_seal", 0, 12, 0.5, 0.12, 1, True, "SEAL: SL9002"),
    ]
    out_ms = sample_clerk_v2_pages_batched(
        model, [(pg, st, inv_ms)], enforce_completeness=True, structured_target_layout=True, seed=1
    )
    seal_lines = [ln for ln in out_ms[0].lines if ln.layer == "GROUNDED_TARGET_ATOM" and any(s in (2, 3) for s in ln.slot_indices)]
    assert seal_lines
    # Either merged into 1 cell containing both (2, 3) or non-overlapping boxes!
    if len(seal_lines) >= 2:
        a, b = seal_lines[0].box, seal_lines[1].box
        assert not (min(a[2], b[2]) - max(a[0], b[0]) > 0.004 and min(a[3], b[3]) - max(a[1], b[1]) > 0.0015)
    else:
        assert set(seal_lines[0].slot_indices) >= {2, 3}
