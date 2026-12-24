"""Unit tests for Decoupled Blank-Form + BlockClerkFlow schema, extractor, and Stage 3 realizer."""

from __future__ import annotations

import random

import torch

from document_ocr.synthesis.flow_v6.blank_form_flow_model import (
    BlankFormFlowConfig,
    BlankFormFurnitureFlow,
    collate_blank_form_pages,
    compute_blank_form_flow_loss,
    sample_blank_form_heun,
)
from document_ocr.synthesis.flow_v6.block_clerk_flow_model import (
    BlockClerkFlow,
    BlockClerkFlowConfig,
    collate_block_clerk_pages,
    compute_block_clerk_flow_loss,
    sample_block_clerk_heun,
)
from document_ocr.synthesis.flow_v6.block_realizer import render_decoupled_block_document_html
from document_ocr.synthesis.flow_v6.clerk_style_planner import (
    ClerkStylePlanner,
    ClerkStylePlannerConfig,
    build_planner_context_vector,
    clerk_style_to_ids,
    demand_summary_from_r35_target,
)
from document_ocr.synthesis.flow_v6.decoupled_block_extractor import extract_decoupled_page_blocks
from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    MACRO_STATIC_ROLES,
    PPOCR6_BOX_H_PAD_PT,
    PPOCR6_BOX_H_SCALE,
    ClerkStylePlan,
    LeafCaptionBlock,
    MacroStaticBlock,
    box_to_home_rel,
    build_clerk_block_demands_from_r35_target,
    home_rel_to_box,
    ppocr6_box_h_to_font_pt,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotineFlatNode,
    GuillotineGlobalFrame,
    GuillotinePageRecord,
    normalize_log_weight,
    ratios_to_centered_log_weights,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext
from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile


def _make_node(
    kind: str,
    parent_idx: int,
    depth: int,
    sibling_pos: int,
    zone_type: str,
    leaf_role: str = "none",
    lw_norm: float = 0.5,
) -> GuillotineFlatNode:
    return GuillotineFlatNode(
        node_kind=kind,
        parent_idx=parent_idx,
        depth=depth,
        sibling_pos=sibling_pos,
        zone_type=zone_type,
        leaf_role=leaf_role,
        border_style="full_box",
        demand=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        log_weight_norm=lw_norm,
        body_font_pt_norm=0.45,
        caption_font_pt_norm=0.35,
        line_height_norm=0.4,
        pad_x_norm=0.3,
        pad_y_norm=0.3,
        align_center=0.0,
        align_right=0.0,
    )


def _make_sample_p0_guillotine() -> GuillotinePageRecord:
    """Minimal valid 4-band Guillotine Page 0 tree with upper/route/cargo/footer leaves."""
    gf = GuillotineGlobalFrame(
        aspect_norm=0.5,
        frame_x1=0.04,
        frame_y1=0.04,
        frame_x2=0.96,
        frame_y2=0.95,
        outer_border_w_norm=0.4,
        header_scale_norm=0.5,
        base_pad_norm=0.4,
    )
    band_lw = [normalize_log_weight(z) for z in ratios_to_centered_log_weights([0.26, 0.14, 0.40, 0.20])]
    ur_lw = [normalize_log_weight(z) for z in ratios_to_centered_log_weights([0.40, 0.60])]
    cargo_lw = [normalize_log_weight(z) for z in ratios_to_centered_log_weights([0.24, 0.16, 0.40, 0.20])]
    nodes = (
        _make_node("vstack", -1, 0, 0, "root", "none", 0.5),
        # Band 0: upper (idx 1)
        _make_node("hstack", 0, 1, 0, "upper", "none", band_lw[0]),
        _make_node("vstack", 1, 2, 0, "upper_left", "none", 0.5),
        _make_node("leaf", 2, 3, 0, "upper_left", "shipper", 0.5),
        _make_node("leaf", 2, 3, 1, "upper_left", "consignee", 0.5),
        _make_node("vstack", 1, 2, 1, "upper_right", "none", 0.5),
        _make_node("leaf", 5, 3, 0, "upper_right", "bl_number", ur_lw[0]),
        _make_node("leaf", 5, 3, 1, "upper_right", "carrier_notice_aux", ur_lw[1]),
        # Band 1: route (idx 8)
        _make_node("hstack", 0, 1, 1, "route", "none", band_lw[1]),
        _make_node("leaf", 8, 2, 0, "route", "vessel_voyage", 0.5),
        _make_node("leaf", 8, 2, 1, "route", "port_of_loading", 0.5),
        # Band 2: cargo (idx 11)
        _make_node("hstack", 0, 1, 2, "cargo", "none", band_lw[2]),
        _make_node("leaf", 11, 2, 0, "cargo", "cargo_col_marks", cargo_lw[0]),
        _make_node("leaf", 11, 2, 1, "cargo", "cargo_col_packages", cargo_lw[1]),
        _make_node("leaf", 11, 2, 2, "cargo", "cargo_col_description", cargo_lw[2]),
        _make_node("leaf", 11, 2, 3, "cargo", "cargo_col_weight", cargo_lw[3]),
        # Band 3: footer (idx 16)
        _make_node("hstack", 0, 1, 3, "footer", "none", band_lw[3]),
        _make_node("leaf", 16, 2, 0, "footer", "freight_table_band", 0.5),
        _make_node("leaf", 16, 2, 1, "footer", "witness_legal_footer", 0.5),
    )
    return GuillotinePageRecord(
        page_index=0,
        total_pages=1,
        page_archetype="p0_standard",
        page_functions=("header", "cargo", "footer"),
        global_frame=gf,
        nodes=nodes,
        has_pdf_rules=True,
        n_regions_total=30,
        upper_topology="two_col",
        cargo_table_has_h_rules=True,
        cargo_table_has_v_rules=True,
    )


def _sample_r35_target(*, negotiable: bool = False) -> dict:
    return {
        "documentType": "BILL_OF_LADING",
        "negotiability": "negotiable" if negotiable else "non_negotiable",
        "billOfLadingNumber": "MSCU987654321",
        "bookingNumber": "BKG-445566",
        "numberOfOriginals": 3,
        "issueDate": "2026-08-14",
        "placeOfIssue": {"name": "DUBAI, UAE"},
        "shippedOnBoardDate": "2026-08-14",
        "serviceMode": {"loadMode": "FULL_CONTAINER_LOAD", "receiptStage": "CY", "deliveryStage": "CY"},
        "parties": {
            "shipper": {
                "name": "AL NOOR POLYMERS LLC",
                "addressLine": "PLOT 44 JEBEL ALI INDUSTRIAL AREA, DUBAI, UAE",
                "country": "AE",
                "partyIdentifiers": [{"identifierType": "TRN", "value": "100456789000003"}],
            },
            "consignee": {
                "name": "DELTA PACKAGING TRADING CO",
                "addressLine": "12 PORT SAID STREET, ALEXANDRIA, EGYPT",
                "country": "EG",
                "partyIdentifiers": [{"identifierType": "TAX_ID", "value": "554-889-102"}],
            },
            "notifyParties": [{"sameAs": "consignee"}],
        },
        "transport": {
            "carrierName": "MEDITERRANEAN GLOBAL LINE",
            "carrierCode": "MGLU",
            "vesselName": "MSC AURORA",
            "voyageNumber": "412W",
        },
        "route": {
            "portOfLoading": {"name": "JEBEL ALI, UAE"},
            "portOfDischarge": {"name": "ALEXANDRIA, EGYPT"},
        },
        "freight": {
            "freightPaymentTerms": "PREPAID",
            "freightPayableAt": {"name": "DUBAI"},
        },
        "goodsItemDetails": [
            {
                "description": "POLYETHYLENE RESIN GRANULES IN 25KG WOVEN BAGS",
                "hsCodes": ["390110"],
                "marksAndNumbers": ["ANP/EGY/01-800"],
                "numberAndTypeOfPackages": [{"packageQuantity": 800, "packageFamily": "BAG"}],
                "grossWeight": {"value": 20450.0, "unit": "KGM"},
                "volume": {"value": 28.4, "unit": "MTQ"},
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "MSCU1234567", "packageQuantity": 400},
                    {"equipmentIdentifier": "TCNU7654321", "packageQuantity": 400},
                ],
            }
        ],
        "containerInformation": [
            {
                "equipmentIdentifier": "MSCU1234567",
                "equipmentSizeType": "40HC",
                "seals": [
                    {"sealNumber": "SL900112", "sealSource": "CARRIER"},
                    {"sealNumber": "CS887766", "sealSource": "CUSTOMS"},
                ],
                "verifiedGrossMass": {"value": 24300.0, "unit": "KGM"},
            },
            {
                "equipmentIdentifier": "TCNU7654321",
                "equipmentSizeType": "40HC",
                "seals": [{"sealNumber": "SL900113", "sealSource": "CARRIER"}],
                "verifiedGrossMass": {"value": 24100.0, "unit": "KGM"},
            },
        ],
    }


def test_ppocr6_font_law_inverse_and_multiline_clamp() -> None:
    page_h_pt = 841.89
    for true_pt in (5.0, 6.5, 8.0, 10.0, 12.0):
        obs_box_h_norm = (PPOCR6_BOX_H_PAD_PT + PPOCR6_BOX_H_SCALE * true_pt) / page_h_pt
        recovered = ppocr6_box_h_to_font_pt(obs_box_h_norm, page_h_pt)
        assert abs(recovered - true_pt) <= 0.03, f"Expected {true_pt}, got {recovered}"

    # Tight multi-line paragraph (pitch = 8.0pt) must clamp font_pt <= 8.0 * 0.78 = 6.24pt!
    tight_pitch_norm = 8.0 / page_h_pt
    big_box_h_norm = (PPOCR6_BOX_H_PAD_PT + PPOCR6_BOX_H_SCALE * 8.5) / page_h_pt
    clamped = ppocr6_box_h_to_font_pt(
        big_box_h_norm,
        page_h_pt,
        pitch_norm=tight_pitch_norm,
        is_multiline=True,
    )
    assert clamped <= 6.25


def test_extractor_separates_numbered_captions_corner_vat_and_selective_legal() -> None:
    g_pg = _make_sample_p0_guillotine()
    pw, ph = 1000.0, 1000.0
    regions = [
        # 0: Numbered shipper caption (Blank Form)
        {"text": "1. Shipper/Exporter", "box": [45, 45, 220, 52]},
        # 1: Shipper name (Clerk)
        {"text": "AL NOOR POLYMERS LLC", "box": [48, 65, 260, 75]},
        # 2: Shipper ID in right corner of Shipper cell (dx = 0.25 >= 0.14!)
        {"text": "TRN: 100456789000003", "box": [300, 65, 480, 75]},
        # 3: Vessel & Voyage on SAME row (merged!)
        {"text": "MSC AURORA / 412W", "box": [48, 320, 260, 330]},
        # 4: Port of loading
        {"text": "JEBEL ALI, UAE", "box": [520, 320, 700, 330]},
        # 5-6: Genuine 2-line legal witness prose in bottom-right footer
        {"text": "RECEIVED by the Carrier in apparent good order and condition", "box": [500, 810, 940, 817]},
        {"text": "IN WITNESS WHEREOF three original Bills of Lading have been signed", "box": [500, 822, 940, 829]},
        # 7: Tiny stray bottom-left line -> MUST NOT hallucinate bottom_left_legal!
        {"text": "REF 12", "box": [55, 840, 110, 848]},
        # 8: Commercial cargo clause -> cargo_remarks_0 (ONLY 1 cluster, NOT 2!)
        {"text": "SHIPPER'S LOAD, STOW AND COUNT — SAID TO CONTAIN", "box": [430, 620, 760, 629]},
    ]
    grounded = {
        1: [("shipper_name", 0)],
        2: [("shipper_id", 0)],
        3: [("vessel_name", 0), ("voyage_no", 0)],
        4: [("port_loading", 0)],
    }
    font_shas = {0: "form_f", 5: "form_f", 6: "form_f", 1: "clerk_f", 2: "clerk_f", 3: "clerk_f", 4: "clerk_f", 8: "clerk_f"}

    lcaps, mblks, cstyle, cblks, _meta = extract_decoupled_page_blocks(
        g_page=g_pg,
        regions=regions,
        page_width=pw,
        page_height=ph,
        grounded_atoms_by_ri=grounded,
        font_sha_by_ri=font_shas,
    )
    cap_by_role = {c.leaf_role: c for c in lcaps if c.exists}
    assert "shipper" in cap_by_role
    assert cap_by_role["shipper"].caption_style == "numbered_prefix"
    assert cap_by_role["shipper"].caption_number == 1

    mb_by_role = {m.role: m for m in mblks}
    assert mb_by_role["bottom_right_legal"].exists is True
    assert mb_by_role["bottom_left_legal"].exists is False
    assert mb_by_role["carrier_brand_hq"].exists is False

    assert cstyle.party_id_style == "right_corner"
    assert cstyle.merge_vessel_voyage is True
    assert cstyle.n_cargo_remarks_blocks == 1

    blk_roles = {b.role for b in cblks}
    assert "shipper_id_corner" in blk_roles
    assert "vessel_voyage_block" in blk_roles
    assert "cargo_remarks_0" in blk_roles
    assert "cargo_remarks_1" not in blk_roles


def test_demands_and_realizer_across_all_5_container_modes() -> None:
    g_pg = _make_sample_p0_guillotine()
    tgt = _sample_r35_target(negotiable=True)
    style = StyleContext("ruled_grid", "major_liner", "BILL_OF_LADING", "negotiable", True, False)
    lcaps = [
        LeafCaptionBlock(3, "shipper", True, 0.02, 0.04, 0.55, 0.007, 1.18, 1, "numbered_prefix", "left", 1),
        LeafCaptionBlock(14, "cargo_col_description", True, 0.02, 0.02, 0.85, 0.007, 1.18, 1, "upper_bold", "left", 0),
    ]
    mblks = [
        MacroStaticBlock("header_title", True, 0.04, 0.015, 0.45, 0.022, 0.014, 1.15, 1, "left", False),
        MacroStaticBlock("bottom_right_legal", True, 0.50, 0.80, 0.45, 0.10, 0.0068, 1.20, 6, "left", False),
    ]

    for mode in ("column_aligned", "open_canvas_mid_table", "edi_80col_mono", "hapag_stacked_ctr", "inline_slash"):
        rng = random.Random(101)
        surf = DocSurfaceProfile.sample(rng)
        cstyle = ClerkStylePlan(
            cargo_layout_mode=mode,
            party_id_style="right_corner",
            merge_vessel_voyage=True,
            merge_issue_place_date=True,
            sob_placement="cargo_canvas",
            freight_terms_placement="cargo_canvas",
            clerk_font_family="mono_edi" if mode == "edi_80col_mono" else "sans_reg",
            n_cargo_remarks_blocks=1,
        )
        demands = build_clerk_block_demands_from_r35_target(
            g_page=g_pg,
            target=tgt,
            surf=surf,
            clerk_style=cstyle,
            page_ctrs=tgt["containerInformation"],
            date_fmt_fn=lambda d: str(d),
            rng=rng,
        )
        # Verify negotiable consignee prefix, right-corner IDs, and zero raw HTML tag leaks!
        by_role = {b.role: b for b in demands}
        assert "shipper_id_corner" in by_role
        assert any("ORDER" in v.upper() for _, v in by_role["consignee_block"].payload_items)
        for b in demands:
            for _, val in b.payload_items:
                assert "<span" not in val and "</" not in val

        html_doc, _meta = render_decoupled_block_document_html(
            style=style,
            pages_data=[(g_pg, lcaps, mblks, demands)],
            clerk_style=cstyle,
            target=tgt,
            seed=101,
            blank_only=False,
        )
        assert "MSCU1234567" in html_doc
        assert "TCNU7654321" in html_doc
        assert "SL900112" in html_doc and "CS887766" in html_doc
        assert "&lt;span" not in html_doc
        assert "GROUNDED_TARGET_ATOM" in html_doc

    # Verify blank_only omits all Clerk blocks!
    blank_html, _ = render_decoupled_block_document_html(
        style=style,
        pages_data=[(g_pg, lcaps, mblks, demands)],
        clerk_style=cstyle,
        target=tgt,
        seed=101,
        blank_only=True,
    )
    assert "GROUNDED_TARGET_ATOM" not in blank_html
    assert "BLANK_FORM_STATIC" in blank_html


def test_blank_form_flow_forward_loss_and_heun_sampler() -> None:
    g_pg = _make_sample_p0_guillotine()
    style = StyleContext("ruled_grid", "major_liner", "BILL_OF_LADING", "non_negotiable", True, False)
    lcaps = [
        LeafCaptionBlock(3, "shipper", True, 0.02, 0.04, 0.55, 0.007, 1.18, 1, "numbered_prefix", "left", 1),
        LeafCaptionBlock(14, "cargo_col_description", True, 0.02, 0.02, 0.85, 0.007, 1.18, 1, "upper_bold", "left", 0),
    ]
    mblks = [
        MacroStaticBlock("header_title", True, 0.04, 0.015, 0.45, 0.022, 0.014, 1.15, 1, "left", False),
        MacroStaticBlock("bottom_right_legal", True, 0.50, 0.80, 0.45, 0.10, 0.0068, 1.20, 6, "left", False),
    ]
    cfg = BlankFormFlowConfig(d_model=64, n_heads=4, n_layers=2, use_minibatch_ot=False)
    model = BlankFormFurnitureFlow(cfg)
    batch = collate_blank_form_pages([(style, g_pg, lcaps, mblks), (style, g_pg, lcaps, mblks)])
    loss, parts = compute_blank_form_flow_loss(model, batch)
    assert torch.isfinite(loss)
    assert parts["total"] > 0.0
    loss.backward()

    model.eval()
    sampled = sample_blank_form_heun(model, [(style, g_pg)], n_steps=4, cfg_scale=1.1, seed=7)
    assert len(sampled) == 1
    out_lcaps, out_mblks = sampled[0]
    assert len(out_mblks) == len(MACRO_STATIC_ROLES)
    assert len(out_lcaps) == sum(1 for nd in g_pg.nodes if nd.node_kind == "leaf")
    # Verify exact box_to_home_rel <-> home_rel_to_box invertibility
    hb = (0.04, 0.14, 0.49, 0.25)
    ux, uy, uw, uh = box_to_home_rel(0.06, 0.16, 0.35, 0.08, hb)
    rx, ry, rw, rh = home_rel_to_box(ux, uy, uw, uh, hb)
    assert abs(rx - 0.06) < 1e-5 and abs(ry - 0.16) < 1e-5 and abs(rw - 0.35) < 1e-5 and abs(rh - 0.08) < 1e-5


def test_stage2a_planner_and_stage2b_block_clerk_flow_end_to_end() -> None:
    g_pg = _make_sample_p0_guillotine()
    tgt = _sample_r35_target(negotiable=False)
    style = StyleContext("ruled_grid", "major_liner", "BILL_OF_LADING", "non_negotiable", True, False)
    lcaps = [
        LeafCaptionBlock(3, "shipper", True, 0.02, 0.04, 0.55, 0.007, 1.18, 1, "numbered_prefix", "left", 1),
        LeafCaptionBlock(14, "cargo_col_description", True, 0.02, 0.02, 0.85, 0.007, 1.18, 1, "upper_bold", "left", 0),
    ]
    mblks = [
        MacroStaticBlock("header_title", True, 0.04, 0.015, 0.45, 0.022, 0.014, 1.15, 1, "left", False),
        MacroStaticBlock("bottom_right_legal", True, 0.50, 0.80, 0.45, 0.10, 0.0068, 1.20, 6, "left", False),
    ]

    # Stage 2A ClerkStylePlanner forward & sampling
    ctx_np = build_planner_context_vector(
        style=style,
        g_page=g_pg,
        macro_blocks=mblks,
        demand_summary=demand_summary_from_r35_target(tgt, has_rider_pages=False),
    )
    planner = ClerkStylePlanner(ClerkStylePlannerConfig(d_model=64, n_heads=4, n_layers=2))
    ctx_t = torch.from_numpy(ctx_np)[None, :].repeat(2, 1)
    ids_t = torch.tensor([clerk_style_to_ids(ClerkStylePlan())] * 2, dtype=torch.long)
    lgs = planner(ctx_t, ids_t)
    assert len(lgs) == 8
    planner.eval()
    sampled_styles = planner.sample(ctx_t, has_p0_ctrs=[True, True], has_rider_pages=[False, False], seed=11)
    assert len(sampled_styles) == 2
    assert sampled_styles[0].cargo_layout_mode != "rider_deferred"

    # Stage 2B BlockClerkFlow forward, loss, backward, and Heun ODE sampling
    rng = random.Random(19)
    surf = DocSurfaceProfile.sample(rng)
    cstyle = sampled_styles[0]
    demands = build_clerk_block_demands_from_r35_target(
        g_page=g_pg,
        target=tgt,
        surf=surf,
        clerk_style=cstyle,
        page_ctrs=tgt["containerInformation"],
        date_fmt_fn=lambda d: str(d),
        rng=rng,
    )
    b_model = BlockClerkFlow(BlockClerkFlowConfig(d_model=64, n_heads=4, n_layers=2, use_minibatch_ot=False))
    batch = collate_block_clerk_pages(
        [(style, g_pg, lcaps, mblks, cstyle, demands), (style, g_pg, lcaps, mblks, cstyle, demands)]
    )
    loss, parts = compute_block_clerk_flow_loss(b_model, batch)
    assert torch.isfinite(loss)
    assert parts["total"] > 0.0
    loss.backward()

    b_model.eval()
    placed = sample_block_clerk_heun(
        b_model,
        [(style, g_pg, lcaps, mblks, cstyle, demands)],
        n_steps=4,
        cfg_scale=1.1,
        seed=23,
    )
    assert len(placed) == 1
    assert len(placed[0]) == len(demands)
    # Every payload item preserved verbatim (100% shipment completeness by construction!)
    assert [b.role for b in placed[0]] == [d.role for d in demands]
    assert [b.payload_items for b in placed[0]] == [d.payload_items for d in demands]


def test_v3_regression_guards_multi_notify_final_dest_and_quadrant_captions() -> None:
    """Verify v3 fixes: multi-notify emission, finalDestination alongside placeOfDelivery,
    caption-before-legal precedence, and Liberation Mono font selection."""
    g_pg = _make_sample_p0_guillotine()
    tgt = _sample_r35_target(negotiable=False)
    tgt["parties"]["notifyParties"] = [
        {"name": "PRIMARY NOTIFY LLC", "addressLine": "10 PORT ROAD, DUBAI"},
        {"name": "SECOND NOTIFY TRADING", "addressLine": "22 DOCK STREET, SHARJAH"},
    ]
    tgt["route"]["placeOfDelivery"] = {"name": "JEBEL ALI"}
    tgt["route"]["finalDestination"] = {"name": "AL QUOZ BONDED DEPOT"}

    rng = random.Random(77)
    surf = DocSurfaceProfile.sample(rng)
    cstyle = ClerkStylePlan(cargo_layout_mode="edi_80col_mono", clerk_font_family="mono_edi")
    demands = build_clerk_block_demands_from_r35_target(
        g_page=g_pg,
        target=tgt,
        surf=surf,
        clerk_style=cstyle,
        page_ctrs=tgt["containerInformation"],
        date_fmt_fn=lambda d: str(d),
        rng=rng,
    )
    by_role = {b.role: b for b in demands}
    notify_blob = " ".join(v for _, v in by_role["notify_block"].payload_items)
    assert "PRIMARY NOTIFY LLC" in notify_blob
    assert "SECOND NOTIFY TRADING" in notify_blob
    deliv_blob = " ".join(v for _, v in by_role["place_delivery_block"].payload_items)
    assert "JEBEL ALI" in deliv_blob
    assert "AL QUOZ BONDED DEPOT" in deliv_blob

    style = StyleContext("ruled_grid", "major_liner", "BILL_OF_LADING", "non_negotiable", True, False)
    html_doc, _ = render_decoupled_block_document_html(
        style=style,
        pages_data=[(g_pg, [], [], demands)],
        clerk_style=cstyle,
        target=tgt,
        seed=77,
    )
    assert "DejaVu Sans Mono" not in html_doc
    assert "Liberation Mono" in html_doc

    # Verify long Consignee/Notify captions containing "Carrier" stay as LeafCaptionBlock, not upper_right_legal!
    pw, ph = 1000.0, 1400.0
    regs = [
        {"text": "CONSIGNEE: This B/L is not negotiable unless marked To Order", "box": [50, 250, 440, 263]},
        {"text": "RECEIVED BY THE CARRIER in apparent good order and condition", "box": [510, 260, 940, 272]},
        {"text": "subject to all the terms and conditions on the reverse side", "box": [510, 275, 940, 287]},
    ]
    lcaps, mblks, _cs, _cblks, _meta = extract_decoupled_page_blocks(
        g_page=g_pg, regions=regs, page_width=pw, page_height=ph, grounded_atoms_by_ri={}
    )
    cons_cap = next(c for c in lcaps if c.leaf_role == "consignee")
    ur_leg = next(m for m in mblks if m.role == "upper_right_legal")
    assert cons_cap.exists
    assert ur_leg.exists and ur_leg.x1 >= 0.44



