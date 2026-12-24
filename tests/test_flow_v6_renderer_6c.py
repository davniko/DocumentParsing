"""Unit tests for Stage 6C thin obedient Flow v6 HTML/CSS renderer (6A -> 6B -> 6C end-to-end)."""

from __future__ import annotations

import re

from document_ocr.synthesis.flow_v6.flow_dit import (
    FlowV6DiT,
    FlowV6DiTConfig,
    collate_flow_v6_pages,
    sample_flow_v6_heun,
)
from document_ocr.synthesis.flow_v6.planner_6a import EmpiricalPresentationPlanner6A
from document_ocr.synthesis.flow_v6.renderer_6c import render_flow_v6_document_html
from document_ocr.synthesis.flow_v6.schema import (
    FlowV6DocumentRecord,
    FlowV6Element,
    FlowV6PageRecord,
    PageGlobalFrame,
    StyleContext,
    encode_text_demand,
)


def test_end_to_end_stage_6a_6b_6c_renders_all_target_facts_and_respects_52pt_floor() -> None:
    frame = PageGlobalFrame(0.26, 0.04, 0.04, 0.96, 0.96, 0.5, 0.42, 0.80, 0.2, 0.5, 0.3, 0.75)
    el = FlowV6Element(
        node_type="cargo_table",
        parent_idx=-1,
        track_x_group=0,
        row_band_group=6,
        column_role="description",
        border_style="full_box",
        demand=encode_text_demand(
            total_chars=180, max_word_em=7.0, total_advance_em=100.0, digit_chars=8
        ),
        cx=0.5,
        cy=0.6,
        w=0.9,
        h=0.3,
        font_pt_norm=0.25,
        line_height_norm=0.3,
        pad_norm=0.1,
        align_left=0.9,
        align_center=0.05,
        align_right=0.05,
    )
    style = StyleContext(form_style="ruled_grid", carrier_tier="major_liner")
    doc = FlowV6DocumentRecord(
        schema_version=1,
        pdf_id="pdf_demo",
        source_document_id="doc_demo",
        family_group_id="g_demo",
        split="train",
        source_cohort="train",
        label_source="gold_real",
        style=style,
        demand_summary={"n_pages": 1, "n_distinct_equipment": 1},
        pages=(
            FlowV6PageRecord(
                page_index=0,
                total_pages=1,
                raster_sha256="d" * 64,
                width_px=1654,
                height_px=2339,
                effective_dpi=200.0,
                page_functions=("cover_header", "parties", "cargo_table", "signature"),
                global_frame=frame,
                elements=(el,),
                n_regions_total=40,
                n_tracks=3,
                n_rules=8,
                has_pdf_anchors=True,
                has_tatr_table=True,
            ),
        ),
    )
    planner = EmpiricalPresentationPlanner6A.fit([doc])
    target = {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "HLCU9988776655",
        "bookingNumber": "BKG445566",
        "transport": {
            "carrierName": "NORTHERN STAR LINE",
            "vesselName": "MV AURORA",
            "voyageNumber": "512W",
        },
        "route": {
            "portOfLoading": {"name": "NHAVA SHEVA"},
            "portOfDischarge": {"name": "JEBEL ALI"},
        },
        "parties": {
            "shipper": {"name": "APEX METALS INDIA PVT LTD", "addressLine": "PLOT 88, PUNE, INDIA"},
            "consignee": {
                "name": "AL MANARA INDUSTRIAL LLC",
                "addressLine": "JEBEL ALI FREE ZONE, DUBAI",
            },
            "deliveryAgent": {"name": "GULF PORT AGENTS LLC", "addressLine": "PORT RASHID, DUBAI"},
        },
        "goodsItemDetails": [
            {
                "description": "PRECISION STAINLESS VALVES",
                "marksAndNumbers": ["AL MANARA/DXB", "C/NO 1-50"],
                "numberAndTypeOfPackages": [{"packageQuantity": 50, "typeOfPackages": "CT"}],
                "grossWeight": {"value": 12500.0, "unit": "KGS"},
                "volume": {"value": 24.0, "unit": "CBM"},
            }
        ],
        "containerInformation": [
            {
                "equipmentIdentifier": "HLXU1234567",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "SL991122"}],
            }
        ],
        "freight": {"paymentArrangement": "PREPAID", "paymentPlace": {"name": "MUMBAI"}},
        "placeOfIssue": {"name": "MUMBAI"},
        "issueDate": "2026-04-02",
    }

    plan = planner.plan_document(target=target, style=style, seed=7)
    model = FlowV6DiT(FlowV6DiTConfig(d_model=64, n_heads=4, n_layers=2))
    batch = collate_flow_v6_pages(
        [(plan.style, pg.to_placeholder_page_record()) for pg in plan.pages]
    )
    g_out, e_out = sample_flow_v6_heun(model, batch, n_steps=4, cfg_scale=1.1, seed=7)

    html_doc, meta = render_flow_v6_document_html(
        plan=plan,
        page_globals=[g_out[i].numpy() for i in range(len(plan.pages))],
        page_elements=[e_out[i].numpy() for i in range(len(plan.pages))],
        target=target,
        seed=7,
    )
    assert meta["structural_engine"] == "flow_v6_obedient"
    assert meta["total_pages"] == len(plan.pages)
    for required in (
        "HLCU9988776655",
        "BKG445566",
        "MV AURORA",
        "NHAVA SHEVA",
        "JEBEL ALI",
        "APEX METALS INDIA PVT LTD",
        "AL MANARA INDUSTRIAL LLC",
        "GULF PORT AGENTS LLC",
        "PRECISION STAINLESS VALVES",
        "HLXU1234567",
        "SL991122",
        "12500.0 KGS",
    ):
        assert required in html_doc, f"Missing target string in Flow v6 HTML: {required}"

    # Verify every emitted font-size respects the 5.2pt legibility floor!
    pts = [float(m) for m in re.findall(r"font-size:([0-9.]+)pt", html_doc)]
    assert pts and min(pts) >= 5.2


def test_stage_6c_width_aware_freight_footer_zero_container_purity_and_semantic_order() -> None:
    import random

    from document_ocr.synthesis.flow_v6.planner_6a import PlannedElementSpec
    from document_ocr.synthesis.flow_v6.renderer_6c import (
        RealizedBox,
        _build_dynamic_legal_pool,
        _enforce_p0_semantic_order,
        _render_fact_refs_html,
    )

    rng = random.Random(19)
    # 1. Zero-container legal & freight purity (Step A invariant mirrored in Stage 6C)
    zero_ctr_target = {
        "documentType": "BILL_OF_LADING",
        "negotiability": "negotiable",
        "numberOfOriginals": 3,
        "transport": {"carrierName": None},
        "freight": {"paymentArrangement": "PREPAID", "paymentPlace": {"name": "MUMBAI"}},
        "placeOfIssue": {"name": "MUMBAI"},
        "issueDate": "2026-04-02",
        "shippedOnBoardDate": "2026-04-01",
        "containerInformation": [],
    }
    pool = _build_dynamic_legal_pool(zero_ctr_target, rng, None)
    assert all("CONTAINER" not in cl.upper() for cl in pool), "0-container legal pool leaked CONTAINER"

    def _mk_spec(
        node_type: str,
        *,
        parent_idx: int = -1,
        track_x_group: int = 0,
        row_band_group: int = 0,
        column_role: str = "other",
        border_style: str = "full_box",
        fact_group_refs: tuple[str, ...] = (),
        total_chars: int = 120,
    ) -> PlannedElementSpec:
        return PlannedElementSpec(
            node_type=node_type,
            parent_idx=parent_idx,
            track_x_group=track_x_group,
            row_band_group=row_band_group,
            column_role=column_role,
            border_style=border_style,
            demand=encode_text_demand(
                total_chars=total_chars,
                max_word_em=6.0,
                total_advance_em=float(total_chars) * 0.55,
                digit_chars=4,
            ),
            total_chars=total_chars,
            total_advance_em=float(total_chars) * 0.55,
            fact_group_refs=fact_group_refs,
        )

    # 2. Width-aware freight_block: wide -> 4-col table, narrow -> stacked lines (no 4-col squeeze)
    frt_el = _mk_spec("freight_block", row_band_group=10, fact_group_refs=("freight",))
    wide_frt = _render_fact_refs_html(
        frt_el,
        zero_ctr_target,
        rng=random.Random(1),
        legal_pool=pool,
        legal_cursor=[0],
        ids_in_box=True,
        ids_in_cargo=False,
        cargo_id_lines=[],
        emitted_cargo_ids=[False],
        box_w_frac=0.45,
    )
    narrow_frt = _render_fact_refs_html(
        frt_el,
        zero_ctr_target,
        rng=random.Random(1),
        legal_pool=pool,
        legal_cursor=[0],
        ids_in_box=True,
        ids_in_cargo=False,
        cargo_id_lines=[],
        emitted_cargo_ids=[False],
        box_w_frac=0.20,
    )
    assert "v6-mini-tbl" in wide_frt and "BASIS" in wide_frt
    assert "v6-mini-tbl" not in narrow_frt and "FREIGHT PREPAID" in narrow_frt
    assert "CONTAINER" not in wide_frt.upper() and "CONTAINER" not in narrow_frt.upper()

    # 3. Width-aware footer_exec + nowrap ISO dates (never splits 2026-04-02 across lines)
    ftr_el = _mk_spec(
        "footer_exec_block", track_x_group=4, row_band_group=12, fact_group_refs=("footer_exec",)
    )
    wide_ftr = _render_fact_refs_html(
        ftr_el,
        zero_ctr_target,
        rng=random.Random(1),
        legal_pool=pool,
        legal_cursor=[0],
        ids_in_box=True,
        ids_in_cargo=False,
        cargo_id_lines=[],
        emitted_cargo_ids=[False],
        box_w_frac=0.44,
    )
    narrow_ftr = _render_fact_refs_html(
        ftr_el,
        zero_ctr_target,
        rng=random.Random(1),
        legal_pool=pool,
        legal_cursor=[0],
        ids_in_box=True,
        ids_in_cargo=False,
        cargo_id_lines=[],
        emitted_cargo_ids=[False],
        box_w_frac=0.28,
    )
    assert "v6-exec-grid" in wide_ftr
    assert "v6-exec-grid" not in narrow_ftr
    assert "<span class='v6-nowrap'>2026-04-02</span>" in narrow_ftr
    assert "<span class='v6-nowrap'>2026-04-01</span>" in narrow_ftr

    # 4. Legal cursor draws strictly without replacement across multiple filler blocks
    leg_el = _mk_spec("legal_filler_block", row_band_group=11, border_style="none", total_chars=200)
    cursor = [0]
    c1 = _render_fact_refs_html(
        leg_el, zero_ctr_target, rng=random.Random(1), legal_pool=pool, legal_cursor=cursor,
        ids_in_box=True, ids_in_cargo=False, cargo_id_lines=[], emitted_cargo_ids=[False],
    )
    c2 = _render_fact_refs_html(
        leg_el, zero_ctr_target, rng=random.Random(1), legal_pool=pool, legal_cursor=cursor,
        ids_in_box=True, ids_in_cargo=False, cargo_id_lines=[], emitted_cargo_ids=[False],
    )
    assert c1 != c2

    # 5. carrierName=None contradiction guard: must not invent fake carrier name
    hdr_el = _mk_spec("header_banner", border_style="none", fact_group_refs=("header_banner",))
    hdr_html = _render_fact_refs_html(
        hdr_el, zero_ctr_target, rng=random.Random(1), legal_pool=pool, legal_cursor=[0],
        ids_in_box=True, ids_in_cargo=False, cargo_id_lines=[], emitted_cargo_ids=[False],
    )
    assert "OCEAN CARRIER" not in hdr_html.upper()
    assert "BILL OF LADING" in hdr_html

    # 6. Paired inline container + seals on exact container block + valid joint size/type (no 40'DV OT!)
    ctr_el = _mk_spec(
        "cargo_col_body",
        parent_idx=0,
        row_band_group=6,
        column_role="container_id",
        fact_group_refs=("containers", "seals"),
    )
    ctr_tgt = {
        "containerInformation": [
            {
                "equipmentIdentifier": "MSCU1234567",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "SL001", "sealingParty": "CARRIER"}],
            },
            {
                "equipmentIdentifier": "TRHU3924183",
                "sizeCategory": "FORTY_FOOT_STANDARD_HEIGHT",
                "typeCategory": "OPEN_TOP",
                "seals": [{"sealNumber": "SL002", "sealingParty": "CUSTOMS"}],
            },
        ],
        "goodsItemDetails": [],
    }
    # Narrow column -> stacked v6-ctr-blk per container, zero contradictory "DV OT" / "GP OT"
    ctr_html_narrow = _render_fact_refs_html(
        ctr_el, ctr_tgt, rng=random.Random(2), legal_pool=pool, legal_cursor=[0],
        ids_in_box=True, ids_in_cargo=False, cargo_id_lines=[], emitted_cargo_ids=[False],
        box_w_frac=0.18,
    )
    blocks = re.findall(r"<div class='v6-ctr-blk'>(.*?)</div>", ctr_html_narrow)
    assert len(blocks) == 2
    assert "MSCU1234567" in blocks[0] and "SL001" in blocks[0] and "SL002" not in blocks[0]
    assert "TRHU3924183" in blocks[1] and "SL002" in blocks[1] and "SL001" not in blocks[1]
    for s_seed in range(30):
        probe_html = _render_fact_refs_html(
            ctr_el, ctr_tgt, rng=random.Random(s_seed), legal_pool=pool, legal_cursor=[0],
            ids_in_box=True, ids_in_cargo=False, cargo_id_lines=[], emitted_cargo_ids=[False],
            box_w_frac=0.45,
        )
        assert "DV OT" not in probe_html and "GP OT" not in probe_html, probe_html
        assert any(tok in probe_html for tok in ("40&#x27;OT", "40&#x27; OPEN TOP", "42U1")), probe_html

    # 6b. Multi-HS code document consistency: NEVER mixes different HS labels on the same document!
    desc_el = _mk_spec(
        "cargo_col_body",
        parent_idx=0,
        row_band_group=6,
        column_role="description",
        fact_group_refs=("cargo_description",),
    )
    hs_tgt = {
        "goodsItemDetails": [
            {
                "description": "RUBBER SYNCHRONOUS BELTS",
                "hsCodes": ["401035", "40112001", "400931", "40151201", "400610"],
            }
        ]
    }
    for s_seed in range(20):
        d_html = _render_fact_refs_html(
            desc_el, hs_tgt, rng=random.Random(s_seed), legal_pool=pool, legal_cursor=[0],
            ids_in_box=True, ids_in_cargo=False, cargo_id_lines=[], emitted_cargo_ids=[False],
            hs_label="H.S. CODE:", hs_style="plain",
        )
        assert "H.S. CODE:" in d_html
        assert "HS CODE:" not in d_html and "HS:" not in d_html
        for code in ("401035", "40112001", "400931", "40151201", "400610"):
            assert code in d_html

    # 7. _enforce_p0_semantic_order restores shipper-above-consignee & route-above-cargo
    specs = [
        _mk_spec("party_shipper", row_band_group=2),
        _mk_spec("party_consignee", row_band_group=1),
        _mk_spec("route_cell", row_band_group=7),
        _mk_spec("cargo_table", row_band_group=5),
    ]
    inverted = [
        RealizedBox(0.0, 0.25, 0.45, 0.35, 7.5, 1.15, 2.0, "left"),
        RealizedBox(0.0, 0.12, 0.45, 0.22, 7.5, 1.15, 2.0, "left"),
        RealizedBox(0.0, 0.72, 0.45, 0.78, 7.5, 1.15, 2.0, "left"),
        RealizedBox(0.0, 0.42, 0.95, 0.70, 7.5, 1.15, 2.0, "left"),
    ]
    fixed = _enforce_p0_semantic_order(inverted, specs)
    assert fixed[0].y1 < fixed[1].y1  # shipper above consignee
    assert fixed[2].y1 < fixed[3].y1  # route above cargo_table

