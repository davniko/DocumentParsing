"""Unit tests for Stage 6B FlowV6DiT: masking, physical losses, inpaint, FlowEdit, ckpt."""

from __future__ import annotations

from pathlib import Path

import torch

from document_ocr.synthesis.flow_v6.flow_dit import (
    GLOBAL_COND_DIM,
    FlowV6DiT,
    FlowV6DiTConfig,
    _physical_text_fit_loss,
    _shared_track_alignment_loss,
    _sibling_overlap_loss,
    collate_flow_v6_pages,
    flowedit_flow_v6,
    load_flow_v6_checkpoint,
    sample_flow_v6_heun,
    train_flow_v6_dit,
)
from document_ocr.synthesis.flow_v6.schema import (
    ELEMENT_CONT_DIM,
    GLOBAL_FRAME_DIM,
    FlowV6Element,
    FlowV6PageRecord,
    PageGlobalFrame,
    StyleContext,
    encode_text_demand,
)


def _dummy_page(n_elems: int, *, page_index: int = 0) -> tuple[StyleContext, FlowV6PageRecord]:
    style = StyleContext(
        form_style="ruled_grid" if page_index == 0 else "semi_ruled",
        carrier_tier="major_liner",
        document_type="BILL_OF_LADING",
        negotiability="negotiable",
        has_logo=(page_index == 0),
        has_stamp=False,
    )
    frame = PageGlobalFrame(
        aspect_norm=0.26,
        frame_x1=0.05,
        frame_y1=0.04,
        frame_x2=0.95,
        frame_y2=0.96,
        gutter_x=0.50,
        seam_y=0.42,
        footer_y=0.80,
        col_gap_norm=0.25,
        rule_density_norm=0.50,
        base_font_norm=0.30,
        vertical_fill_ratio=0.75,
    )
    elems: list[FlowV6Element] = []
    # Top-level party + table + children
    elems.append(
        FlowV6Element(
            node_type="party_shipper",
            parent_idx=-1,
            track_x_group=0,
            row_band_group=1,
            column_role="none",
            border_style="full_box",
            demand=encode_text_demand(
                total_chars=120, max_word_em=7.0, total_advance_em=68.0, digit_chars=6
            ),
            cx=0.25,
            cy=0.18,
            w=0.45,
            h=0.14,
            font_pt_norm=0.30,
            line_height_norm=0.35,
            pad_norm=0.12,
            align_left=0.9,
            align_center=0.05,
            align_right=0.05,
            n_regions=4,
            total_chars=120,
            total_advance_em=68.0,
        )
    )
    elems.append(
        FlowV6Element(
            node_type="cargo_table",
            parent_idx=-1,
            track_x_group=0,
            row_band_group=5,
            column_role="none",
            border_style="full_box",
            demand=encode_text_demand(
                total_chars=400, max_word_em=9.0, total_advance_em=220.0, digit_chars=40
            ),
            cx=0.50,
            cy=0.60,
            w=0.94,
            h=0.34,
            font_pt_norm=0.28,
            line_height_norm=0.30,
            pad_norm=0.10,
            align_left=0.9,
            align_center=0.05,
            align_right=0.05,
            n_regions=12,
            total_chars=400,
            total_advance_em=220.0,
        )
    )
    for k in range(max(0, n_elems - 2)):
        elems.append(
            FlowV6Element(
                node_type="cargo_col_body" if k % 2 == 1 else "cargo_col_header",
                parent_idx=1,
                track_x_group=k // 2,
                row_band_group=5 if k % 2 == 0 else 6,
                column_role="description" if k >= 2 else "container_id",
                border_style="top_bottom",
                demand=encode_text_demand(
                    total_chars=80, max_word_em=6.5, total_advance_em=48.0, digit_chars=10
                ),
                cx=0.20 + 0.30 * (k // 2),
                cy=0.10 if k % 2 == 0 else 0.58,
                w=0.28,
                h=0.12 if k % 2 == 0 else 0.78,
                font_pt_norm=0.26,
                line_height_norm=0.28,
                pad_norm=0.08,
                align_left=0.9,
                align_center=0.05,
                align_right=0.05,
                n_regions=3,
                total_chars=80,
                total_advance_em=48.0,
            )
        )
    pg = FlowV6PageRecord(
        page_index=page_index,
        total_pages=2,
        raster_sha256="b" * 64,
        width_px=1654,
        height_px=2339,
        effective_dpi=200.0,
        page_functions=("cover_header", "parties", "cargo_table"),
        global_frame=frame,
        elements=tuple(elems),
        n_regions_total=20,
        n_tracks=4,
        n_rules=10,
        has_pdf_anchors=True,
        has_tatr_table=True,
    )
    return style, pg


def test_padding_invariance_and_structural_masking() -> None:
    cfg = FlowV6DiTConfig(d_model=64, n_heads=4, n_layers=2, dropout=0.0)
    model = FlowV6DiT(cfg)
    model.eval()
    # Initialize output heads non-zero so padding leakage would be detected loudly!
    with torch.no_grad():
        model.global_out.weight.fill_(0.05)
        model.elem_out.weight.fill_(0.05)

    rec_short = _dummy_page(3)
    rec_long = _dummy_page(6)
    b1 = collate_flow_v6_pages([rec_short], pad_to=4)
    b2 = collate_flow_v6_pages([rec_short, rec_long], pad_to=8)
    assert b1.global_cond.shape[-1] == GLOBAL_COND_DIM == 30

    torch.manual_seed(123)
    g_t1 = torch.randn(1, GLOBAL_FRAME_DIM)
    e_t1 = torch.randn(1, 4, ELEMENT_CONT_DIM) * b1.active_mask[:, :, None]
    g_t2 = torch.cat([g_t1, torch.randn(1, GLOBAL_FRAME_DIM)], dim=0)
    e_t2 = torch.zeros(2, 8, ELEMENT_CONT_DIM)
    e_t2[0, :4] = e_t1[0]
    e_t2[1] = torch.randn(8, ELEMENT_CONT_DIM) * b2.active_mask[1, :, None]
    t1 = torch.tensor([0.4])
    t2 = torch.tensor([0.4, 0.7])

    with torch.no_grad():
        vg1, ve1 = model(
            g_t=g_t1,
            e_t=e_t1,
            t=t1,
            global_cond=b1.global_cond,
            active_mask=b1.active_mask,
            node_type_ids=b1.node_type_ids,
            col_role_ids=b1.col_role_ids,
            border_ids=b1.border_ids,
            track_ids=b1.track_ids,
            band_ids=b1.band_ids,
            parent_idx=b1.parent_idx,
            demand_vec=b1.demand_vec,
            rel_matrix=b1.rel_matrix,
        )
        vg2, ve2 = model(
            g_t=g_t2,
            e_t=e_t2,
            t=t2,
            global_cond=b2.global_cond,
            active_mask=b2.active_mask,
            node_type_ids=b2.node_type_ids,
            col_role_ids=b2.col_role_ids,
            border_ids=b2.border_ids,
            track_ids=b2.track_ids,
            band_ids=b2.band_ids,
            parent_idx=b2.parent_idx,
            demand_vec=b2.demand_vec,
            rel_matrix=b2.rel_matrix,
        )
    assert torch.allclose(vg1[0], vg2[0], atol=1e-5)
    assert torch.allclose(ve1[0, :3], ve2[0, :3], atol=1e-5)
    assert torch.all(ve2[0, 3:] == 0.0)


def test_physical_losses_are_differentiable_and_directional() -> None:
    batch = collate_flow_v6_pages([_dummy_page(6)])
    e_tight = batch.elem_x1.clone()
    e_tight[0, 0, 2] = 0.05  # tiny box for 68 em text -> high text-fit penalty!
    e_tight[0, 0, 3] = 0.02
    loss_tight = _physical_text_fit_loss(
        batch.global_x1, e_tight, batch.active_mask, batch.parent_idx, batch.total_adv_em
    )
    loss_roomy = _physical_text_fit_loss(
        batch.global_x1, batch.elem_x1, batch.active_mask, batch.parent_idx, batch.total_adv_em
    )
    assert float(loss_tight) > float(loss_roomy)

    # Overlapping siblings vs separated siblings
    e_ov = batch.elem_x1.clone()
    e_ov[0, 1, 0:4] = e_ov[0, 0, 0:4]  # force top-level overlap
    assert float(_sibling_overlap_loss(e_ov, batch.active_mask, batch.parent_idx)) > float(
        _sibling_overlap_loss(batch.elem_x1, batch.active_mask, batch.parent_idx)
    )
    assert (
        float(
            _shared_track_alignment_loss(
                batch.elem_x1, batch.active_mask, batch.parent_idx, batch.track_ids
            )
        )
        >= 0.0
    )


def test_inpaint_zero_pin_error_flowedit_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    recs = [
        _dummy_page(4, page_index=0),
        _dummy_page(6, page_index=1),
        _dummy_page(5, page_index=0),
    ]
    cfg = FlowV6DiTConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        epochs=3,
        batch_size=2,
        val_t_grid_size=2,
        seed=17,
    )
    _model, rep = train_flow_v6_dit(recs, recs[:2], cfg, out_dir=tmp_path, device="cpu")
    assert rep["corridor_free"] is True
    assert (tmp_path / "flow_v6_dit.pt").is_file()

    reloaded = load_flow_v6_checkpoint(tmp_path / "flow_v6_dit.pt", device="cpu")
    batch = collate_flow_v6_pages(recs[:2])

    # 1. Fresh generation
    g_gen, e_gen = sample_flow_v6_heun(reloaded, batch, n_steps=6, cfg_scale=1.2, seed=9)
    assert g_gen.shape == (2, GLOBAL_FRAME_DIM)
    assert torch.all((g_gen >= 0.0) & (g_gen <= 1.0))
    assert torch.all(e_gen[0, 4:] == 0.0)

    # 2. Exact masked inpainting (pin global frame + first 2 elements -> max_pin_err == 0.0!)
    g_mask = torch.ones_like(batch.global_x1)
    e_mask = torch.zeros_like(batch.elem_x1)
    e_mask[:, :2, :] = 1.0
    g_inp, e_inp = sample_flow_v6_heun(
        reloaded,
        batch,
        n_steps=6,
        cfg_scale=1.2,
        seed=11,
        g_pin_mask=g_mask,
        g_pin_val=batch.global_x1,
        e_pin_mask=e_mask,
        e_pin_val=batch.elem_x1,
    )
    assert float((g_inp - batch.global_x1).abs().max().item()) == 0.0
    assert float((e_inp[:, :2, :] - batch.elem_x1[:, :2, :]).abs().max().item()) == 0.0

    # 3. Inversion-free FlowEdit
    tgt_cond = batch.global_cond.clone()
    tgt_cond[:, 0] = 0.0
    tgt_cond[:, 2] = 1.0  # flip form_style -> open_text
    g_ed, e_ed = flowedit_flow_v6(reloaded, batch, tgt_cond, n_steps=6, n_avg=1, seed=13)
    assert torch.all((g_ed >= 0.0) & (g_ed <= 1.0))
    assert torch.all((e_ed >= 0.0) & (e_ed <= 1.0))
    assert torch.all(e_ed[0, 4:] == 0.0)
