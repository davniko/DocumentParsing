"""Unit tests for Stage 6A EmpiricalPresentationPlanner6A and end-to-end 6A -> 6B wiring."""

from __future__ import annotations

from pathlib import Path

from document_ocr.synthesis.flow_v6.flow_dit import (
    FlowV6DiT,
    FlowV6DiTConfig,
    collate_flow_v6_pages,
    sample_flow_v6_heun,
)
from document_ocr.synthesis.flow_v6.planner_6a import (
    EmpiricalPresentationPlanner6A,
    extract_shipment_fact_demands,
)
from document_ocr.synthesis.flow_v6.schema import (
    FlowV6DocumentRecord,
    FlowV6Element,
    FlowV6PageRecord,
    PageGlobalFrame,
    StyleContext,
    encode_text_demand,
)


def _make_train_doc(
    pdf_id: str, *, n_pages: int, n_eq: int, has_table: bool
) -> FlowV6DocumentRecord:
    style = StyleContext(form_style="ruled_grid", carrier_tier="major_liner")
    frame = PageGlobalFrame(
        aspect_norm=0.26,
        frame_x1=0.04,
        frame_y1=0.04,
        frame_x2=0.96,
        frame_y2=0.96,
        gutter_x=0.50,
        seam_y=0.42,
        footer_y=0.80,
        col_gap_norm=0.20,
        rule_density_norm=0.50,
        base_font_norm=0.30,
        vertical_fill_ratio=0.75,
    )
    pages = []
    for p in range(n_pages):
        elems = [
            FlowV6Element(
                node_type="cargo_table" if has_table else "cargo_inline_block",
                parent_idx=-1,
                track_x_group=0,
                row_band_group=6,
                column_role="description",
                border_style="full_box",
                demand=encode_text_demand(
                    total_chars=200, max_word_em=7.0, total_advance_em=110.0, digit_chars=12
                ),
                cx=0.5,
                cy=0.6,
                w=0.9,
                h=0.3,
                font_pt_norm=0.3,
                line_height_norm=0.3,
                pad_norm=0.1,
                align_left=0.9,
                align_center=0.05,
                align_right=0.05,
            ),
            FlowV6Element(
                node_type="legal_filler_block",
                parent_idx=-1,
                track_x_group=0,
                row_band_group=11,
                column_role="none",
                border_style="open",
                demand=encode_text_demand(
                    total_chars=300, max_word_em=6.0, total_advance_em=160.0, digit_chars=2
                ),
                cx=0.5,
                cy=0.88,
                w=0.9,
                h=0.08,
                font_pt_norm=0.2,
                line_height_norm=0.25,
                pad_norm=0.05,
                align_left=0.9,
                align_center=0.05,
                align_right=0.05,
            ),
        ]
        pages.append(
            FlowV6PageRecord(
                page_index=p,
                total_pages=n_pages,
                raster_sha256="c" * 64,
                width_px=1654,
                height_px=2339,
                effective_dpi=200.0,
                page_functions=("cover_header", "parties", "cargo_table", "legal_terms")
                if p == 0
                else ("cargo_table", "equipment_schedule", "legal_terms"),
                global_frame=frame,
                elements=tuple(elems),
                n_regions_total=50,
                n_tracks=4,
                n_rules=10,
                has_pdf_anchors=True,
                has_tatr_table=has_table,
            )
        )
    return FlowV6DocumentRecord(
        schema_version=1,
        pdf_id=pdf_id,
        source_document_id=f"doc_{pdf_id}",
        family_group_id=f"grp_{pdf_id}",
        split="train",
        source_cohort="train",
        label_source="gold_real",
        style=style,
        demand_summary={"n_pages": n_pages, "n_distinct_equipment": n_eq},
        pages=tuple(pages),
    )


def test_stage_6a_referential_completeness_and_6b_handoff(tmp_path: Path) -> None:
    train_docs = [
        _make_train_doc("p1", n_pages=1, n_eq=1, has_table=True),
        _make_train_doc("p2", n_pages=2, n_eq=6, has_table=True),
        _make_train_doc("p3", n_pages=2, n_eq=0, has_table=False),
    ]
    planner = EmpiricalPresentationPlanner6A.fit(train_docs)
    save_p = tmp_path / "planner_6a.json"
    planner.save_json(save_p)
    reloaded = EmpiricalPresentationPlanner6A.load_json(save_p)
    eval_nll = reloaded.evaluate_heldout_nll(train_docs)
    assert eval_nll["val_page_count_nll"] >= 0.0

    sample_target = {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "MAEU123456789",
        "bookingNumber": "BK998877",
        "transport": {
            "carrierName": "OCEANIC LINE",
            "vesselName": "MV HORIZON",
            "voyageNumber": "204E",
        },
        "route": {
            "portOfLoading": {"name": "MUNDRA"},
            "portOfDischarge": {"name": "JEBEL ALI"},
        },
        "parties": {
            "shipper": {"name": "ACME EXPORTS LTD", "addressLine": "14 PORT RD, SURAT, INDIA"},
            "consignee": {"name": "GULF TRADING LLC", "addressLine": "P.O. BOX 4412, DUBAI, UAE"},
            "notifyParties": [{"name": "SAME AS CONSIGNEE"}],
            "deliveryAgent": {
                "name": "EMIRATES SHIPPING AGENCY",
                "addressLine": "PORT RASHID, DUBAI",
            },
            "forwardingAgent": {"name": "GLOBAL FORWARDERS PVT", "addressLine": "MUMBAI, INDIA"},
        },
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL ELECTRIC MOTORS HS 850152",
                "marksAndNumbers": ["GULF/DXB", "C/NO 1-120"],
                "numberAndTypeOfPackages": [{"packageQuantity": 120, "typeOfPackages": "CT"}],
                "grossWeight": {"value": 18400.0, "unit": "KGS"},
                "volume": {"value": 42.5, "unit": "CBM"},
            }
        ],
        "containerInformation": [
            {
                "equipmentIdentifier": f"MSCU10000{i}7",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "seals": [{"sealNumber": f"SL00{i}"}],
            }
            for i in range(6)
        ],
        "freight": {"paymentArrangement": "PREPAID", "paymentPlace": {"name": "MUMBAI"}},
        "placeOfIssue": {"name": "MUMBAI"},
        "issueDate": "2026-03-14",
    }

    style = StyleContext(form_style="ruled_grid", carrier_tier="major_liner")
    plan = reloaded.plan_document(target=sample_target, style=style, seed=42)
    expected_refs = set(extract_shipment_fact_demands(sample_target).keys())
    assert plan.covered_fact_refs() == expected_refs
    assert len(plan.pages) >= 2  # 6 containers requires multi-page plan

    # Direct Stage 6A -> Stage 6B handoff!
    model = FlowV6DiT(FlowV6DiTConfig(d_model=64, n_heads=4, n_layers=2))
    batch = collate_flow_v6_pages(
        [(plan.style, pg.to_placeholder_page_record()) for pg in plan.pages]
    )
    g_out, e_out = sample_flow_v6_heun(model, batch, n_steps=4, cfg_scale=1.1, seed=5)
    assert g_out.shape[0] == len(plan.pages)
    assert e_out.shape[0] == len(plan.pages)
