"""Unit tests for Stage 2 14-Slot Continuation Flow, PageSequencePrior & Compositional Realizer."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from document_ocr.spatial_inputs.paddle import pages_from_record
from document_ocr.synthesis.direct_layout.macro_layout.continuation_extractor import (
    extract_document_continuation_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_realizer import (
    ContinuationDistractorPool,
    _page_is_zero_gt_safe,
    warp_continuation_page_to_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_CONDITION_DIM,
    CONT_DIT_FLOW_DIM,
    CONT_SLOT_NAMES,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
    Page0StyleSummary,
    PageSequencePrior,
    PrevPageSummary,
    compute_cont_slot_overlap_area,
    project_continuation_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import extract_macro_blueprint
from document_ocr.synthesis.direct_layout.macro_layout.realizer import RealizationConfig
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroZoneBox


def _make_regions(
    raw_lines: list[tuple[str, float, float, float, float]], pw: float, ph: float
) -> list[dict[str, Any]]:
    return [
        {
            "index": i,
            "text": txt,
            "box": [round(x1 * pw, 1), round(y1 * ph, 1), round(x2 * pw, 1), round(y2 * ph, 1)],
        }
        for i, (txt, x1, y1, x2, y2) in enumerate(raw_lines)
    ]


def _multipage_sample_record(doc_id: str = "mp_test_001") -> dict[str, Any]:
    """Realistic 3-page B/L: Page 0 cover + Page 1 2-column legal terms + Page 2 container rider."""
    pw, ph = 1654.0, 2339.0
    p0_lines = [
        ("BILL OF LADING", 0.04, 0.02, 0.34, 0.045),
        ("B/L NO. HBL202699001", 0.60, 0.025, 0.94, 0.048),
        ("SHIPPER", 0.04, 0.075, 0.16, 0.090),
        ("ACME EXPORTS GMBH", 0.04, 0.095, 0.36, 0.112),
        ("HAMBURG STREET 12, GERMANY", 0.04, 0.115, 0.40, 0.132),
        ("CONSIGNEE", 0.04, 0.165, 0.18, 0.180),
        ("DELTA IMPORTS LLC", 0.04, 0.185, 0.34, 0.202),
        ("DUBAI, UNITED ARAB EMIRATES", 0.04, 0.205, 0.42, 0.222),
        ("NOTIFY PARTY", 0.04, 0.255, 0.20, 0.270),
        ("SAME AS CONSIGNEE", 0.04, 0.275, 0.30, 0.292),
        ("OCEAN VESSEL: MV HORIZON STAR", 0.04, 0.340, 0.44, 0.358),
        ("VOYAGE NO: 402E", 0.54, 0.340, 0.78, 0.358),
        ("PORT OF LOADING: HAMBURG", 0.04, 0.368, 0.42, 0.386),
        ("PORT OF DISCHARGE: JEBEL ALI", 0.54, 0.368, 0.92, 0.386),
        ("PARTICULARS FURNISHED BY SHIPPER", 0.04, 0.435, 0.50, 0.452),
        ("MARKS & NOS", 0.04, 0.458, 0.18, 0.472),
        ("NO. OF PKGS", 0.24, 0.458, 0.34, 0.472),
        ("DESCRIPTION OF GOODS", 0.38, 0.458, 0.64, 0.472),
        ("GROSS WEIGHT", 0.74, 0.458, 0.85, 0.472),
        ("MEASUREMENT", 0.87, 0.458, 0.96, 0.472),
        ("MSCU1234567", 0.04, 0.500, 0.20, 0.518),
        ("SEAL: SL998877", 0.04, 0.522, 0.20, 0.540),
        ("120 CARTONS", 0.24, 0.500, 0.35, 0.518),
        ("INDUSTRIAL PUMPS AND VALVES", 0.38, 0.500, 0.68, 0.518),
        ("14500.00 KGS", 0.74, 0.500, 0.85, 0.518),
        ("28.50 CBM", 0.87, 0.500, 0.96, 0.518),
        ("FREIGHT PREPAID", 0.04, 0.790, 0.26, 0.806),
        ("TOTAL PACKAGES: 120 CARTONS", 0.38, 0.790, 0.68, 0.806),
        ("PLACE AND DATE OF ISSUE: HAMBURG 2026-09-14", 0.04, 0.835, 0.56, 0.852),
        ("SIGNED FOR THE CARRIER AS AGENT", 0.58, 0.875, 0.94, 0.892),
    ]

    # Page 1: Pure 2-column legal terms & conditions (zero GT entities!)
    p1_lines: list[tuple[str, float, float, float, float]] = [
        ("TERMS AND CONDITIONS OF CARRIAGE", 0.22, 0.025, 0.76, 0.045),
        ("PAGE 2 OF 3", 0.82, 0.025, 0.95, 0.042),
    ]
    legal_left = [
        "1. DEFINITIONS: CARRIER SHALL NOT BE LIABLE FOR DELAY.",
        "2. CLAUSE PARAMOUNT AND HAGUE-VISBY RULES APPLICATION.",
        "3. CARRIER'S RESPONSIBILITY FOR MULTIMODAL CARRIAGE.",
        "4. SUB-CONTRACTING AND HIMALAYA CLAUSE PROTECTIONS.",
        "5. LIMITATION OF LIABILITY PER PACKAGE OR UNIT.",
        "6. MERCHANT'S RESPONSIBILITY FOR PACKING AND MARKS.",
        "7. DANGEROUS GOODS CLAUSE AND HAZARDOUS MATERIALS.",
        "8. DECK CARGO AND PERISHABLE COMMODITY LIABILITY.",
        "9. GENERAL AVERAGE ADJUSTED UNDER YORK-ANTWERP RULES.",
        "10. BOTH-TO-BLAME COLLISION CLAUSE AND INDEMNITY.",
    ]
    legal_right = [
        "11. NEW JASON CLAUSE IN EVENT OF ACCIDENT OR DANGER.",
        "12. MATTERS AFFECTING PERFORMANCE AND LIBERTIES.",
        "13. FREIGHT AND CHARGES CLAUSE EARNED ON RECEIPT.",
        "14. LIEN ON GOODS AND DOCUMENTS FOR UNPAID SUMS.",
        "15. NOTIFICATION AND DELIVERY AT PORT OF DISCHARGE.",
        "16. INSPECTION OF GOODS BY AUTHORITIES AND CUSTOMS.",
        "17. TIME BAR FOR CLAIMS WITHIN ONE YEAR OF DELIVERY.",
        "18. JURISDICTION AND ARBITRATION OF MARITIME DISPUTES.",
        "19. VARIATION OF CONTRACT ONLY IN WRITING SIGNED.",
        "20. PARTIAL INVALIDITY DOES NOT AFFECT OTHER CLAUSES.",
    ]
    for i, txt in enumerate(legal_left):
        y = 0.08 + i * 0.075
        p1_lines.append((txt, 0.04, y, 0.46, y + 0.016))
    for i, txt in enumerate(legal_right):
        y = 0.08 + i * 0.075
        p1_lines.append((txt, 0.53, y, 0.95, y + 0.016))

    # Page 2: Tabular container + cargo continuation rider
    p2_lines = [
        ("BILL OF LADING CONTINUATION SHEET", 0.04, 0.025, 0.45, 0.045),
        ("B/L NO. HBL202699001", 0.55, 0.025, 0.82, 0.043),
        ("PAGE 3 OF 3", 0.84, 0.025, 0.96, 0.043),
        ("VESSEL: MV HORIZON STAR / VOYAGE 402E", 0.04, 0.065, 0.52, 0.082),
        ("MARKS & NOS", 0.04, 0.115, 0.18, 0.130),
        ("NO. OF PKGS", 0.24, 0.115, 0.34, 0.130),
        ("DESCRIPTION OF GOODS", 0.38, 0.115, 0.64, 0.130),
        ("GROSS WEIGHT", 0.74, 0.115, 0.85, 0.130),
        ("MEASUREMENT", 0.87, 0.115, 0.96, 0.130),
        ("MSCU1234567", 0.04, 0.160, 0.20, 0.176),
        ("40 CARTONS", 0.24, 0.160, 0.35, 0.176),
        ("HYDRAULIC PUMP ASSEMBLIES", 0.38, 0.160, 0.68, 0.176),
        ("4800.00 KGS", 0.74, 0.160, 0.85, 0.176),
        ("9.50 CBM", 0.87, 0.160, 0.96, 0.176),
        ("MSCU7654321", 0.04, 0.200, 0.20, 0.216),
        ("40 CARTONS", 0.24, 0.200, 0.35, 0.216),
        ("STAINLESS STEEL VALVES", 0.38, 0.200, 0.68, 0.216),
        ("4900.00 KGS", 0.74, 0.200, 0.85, 0.216),
        ("9.50 CBM", 0.87, 0.200, 0.96, 0.216),
        ("MSCU9988776", 0.04, 0.240, 0.20, 0.256),
        ("40 CARTONS", 0.24, 0.240, 0.35, 0.256),
        ("PRESSURE GAUGES AND SEALS", 0.38, 0.240, 0.68, 0.256),
        ("4800.00 KGS", 0.74, 0.240, 0.85, 0.256),
        ("9.50 CBM", 0.87, 0.240, 0.96, 0.256),
        ("END OF ATTACHMENT", 0.04, 0.780, 0.32, 0.798),
        ("PLACE AND DATE OF ISSUE: HAMBURG 2026-09-14", 0.04, 0.835, 0.56, 0.852),
        ("SIGNED FOR THE CARRIER AS AGENT", 0.58, 0.875, 0.94, 0.892),
    ]

    all_pages = [
        {"index": 0, "width": pw, "height": ph, "regions": _make_regions(p0_lines, pw, ph)},
        {"index": 1, "width": pw, "height": ph, "regions": _make_regions(p1_lines, pw, ph)},
        {"index": 2, "width": pw, "height": ph, "regions": _make_regions(p2_lines, pw, ph)},
    ]
    joined = "\n".join(
        r["text"] for pg in all_pages for r in pg["regions"]
    )
    return {
        "documentId": doc_id,
        "pages": all_pages,
        "joinedRawText": joined,
        "target": {
            "billOfLadingNumber": "HBL202699001",
            "negotiability": "non_negotiable",
            "parties": {
                "shipper": {"name": "ACME EXPORTS GMBH", "address": "HAMBURG STREET 12, GERMANY"},
                "consignee": {
                    "name": "DELTA IMPORTS LLC",
                    "address": "DUBAI, UNITED ARAB EMIRATES",
                },
                "notifyParties": [{"sameAs": "consignee"}],
            },
            "transport": {"vesselName": "MV HORIZON STAR", "voyageNumber": "402E"},
            "route": {
                "portOfLoading": {"name": "HAMBURG"},
                "portOfDischarge": {"name": "JEBEL ALI"},
            },
            "containerInformation": [
                {"equipmentIdentifier": "MSCU1234567", "sealNumbers": ["SL998877"]},
                {"equipmentIdentifier": "MSCU7654321"},
                {"equipmentIdentifier": "MSCU9988776"},
            ],
            "goodsItemDetails": [
                {"description": "INDUSTRIAL PUMPS AND VALVES", "grossWeight": {"value": 14500.0}}
            ],
            "placeOfIssue": {"name": "HAMBURG"},
            "issueDate": "2026-09-14",
        },
    }


def test_continuation_extract_archetypes_roundtrip_and_zero_overlap() -> None:
    rec = _multipage_sample_record()
    p0 = extract_macro_blueprint(rec, label_source="gold_real")
    conts = extract_document_continuation_blueprints(rec, p0, label_source="gold_real")

    assert len(conts) == 2
    p1_bp, p2_bp = conts

    # Page 1 must be classified as 2-column legal_terms with both legal columns populated.
    assert p1_bp.condition.archetype == "legal_terms"
    assert p1_bp.is_two_column is True
    assert p1_bp.slots["legal_clauses_col1"].present
    assert p1_bp.slots["legal_clauses_col2"].present
    assert p1_bp.slots["legal_clauses_col1"].x2 < p1_bp.slots["legal_clauses_col2"].x1

    # Page 2 must be classified as tabular_ctr_cargo conditioned on prev_archetype == legal_terms.
    assert p2_bp.condition.archetype == "tabular_ctr_cargo"
    assert p2_bp.condition.prev_summary.prev_archetype == "legal_terms"
    assert p2_bp.slots["cargo_col_headers"].present
    assert p2_bp.slots["container_list_block"].present
    assert p2_bp.slots["totals_or_end_marker"].present

    # Vector codec + projection roundtrip.
    for cbp in conts:
        cvec = cbp.condition.to_vector()
        xvec = cbp.to_dit_flow_vector()
        assert cvec.shape == (CONT_CONDITION_DIM,)
        assert xvec.shape == (CONT_DIT_FLOW_DIM,)
        assert np.all(np.isfinite(cvec)) and np.all(np.isfinite(xvec))
        decoded = ContinuationPageBlueprint.from_dit_flow_vector(
            xvec,
            blueprint_id=f"dec_{cbp.blueprint_id}",
            condition=cbp.condition,
        )
        assert compute_cont_slot_overlap_area(decoded.slots) < 1e-6
        assert abs(decoded.page_aspect_ratio - p0.page_aspect_ratio) < 1e-6


def test_project_continuation_blueprint_eliminates_deliberate_collisions() -> None:
    rec = _multipage_sample_record()
    p0 = extract_macro_blueprint(rec, label_source="gold_real")
    cond = ContinuationPageCondition(
        doc_condition=p0.condition,
        archetype="legal_terms",
        page_index=1,
        total_pages=3,
        p0_style=Page0StyleSummary.from_page0_blueprint(p0),
        prev_summary=PrevPageSummary.from_page0_blueprint(p0),
    )
    colliding = {
        sname: MacroZoneBox(
            present=True,
            x1=0.06,
            y1=0.10,
            x2=0.88,
            y2=0.75,
            font_height_norm=0.011,
            line_pitch_norm=0.015,
            align="left",
            n_lines_est=6,
        )
        for sname in CONT_SLOT_NAMES
    }
    raw = ContinuationPageBlueprint(
        blueprint_id="colliding_cont",
        source_document_id="colliding_cont",
        page_index=1,
        total_pages=3,
        label_source="generated_dit_flow",
        page_aspect_ratio=p0.page_aspect_ratio,
        condition=cond,
        slots=colliding,
    )
    assert compute_cont_slot_overlap_area(raw.slots) > 0.5
    proj = project_continuation_blueprint(raw)
    assert compute_cont_slot_overlap_area(proj.slots) < 1e-6
    assert proj.slots["legal_clauses_col1"].x2 <= proj.slots["legal_clauses_col2"].x1 + 1e-5


def test_page_sequence_prior_fit_roundtrip_and_override(tmp_path: Path) -> None:
    rec = _multipage_sample_record()
    p0 = extract_macro_blueprint(rec, label_source="gold_real")
    conts = extract_document_continuation_blueprints(rec, p0, label_source="gold_real")

    prior = PageSequencePrior.fit([p0], conts)
    out_json = tmp_path / "seq_prior.json"
    prior.save_json(out_json)
    reloaded = PageSequencePrior.load_json(out_json)

    rng = random.Random(42)
    n_pages, seq = reloaded.sample_plan(p0.condition, rng, empirical_seq_prob=1.0)
    assert n_pages == 3
    assert seq == ("legal_terms", "tabular_ctr_cargo")

    # Explicit recipe override for curriculum targeting.
    n_ov, seq_ov = reloaded.sample_plan(
        p0.condition,
        rng,
        explicit_archetypes=("legal_terms", "freight_schedule", "goods_desc_cont"),
    )
    assert n_ov == 4
    assert seq_ov == ("legal_terms", "freight_schedule", "goods_desc_cont")


def test_distractor_pool_zero_gt_guard_and_warp() -> None:
    rec = _multipage_sample_record("dist_src_01")
    pages = pages_from_record(rec)
    # Page 1 (legal_terms) has zero containers/weights/party leaks -> safe!
    assert _page_is_zero_gt_safe(pages[1], rec["target"]) is True
    # Page 2 (tabular_ctr_cargo) carries ISO container IDs and weights -> REJECTED!
    assert _page_is_zero_gt_safe(pages[2], rec["target"]) is False

    pool = ContinuationDistractorPool.from_records([rec])
    assert len(pool) == 1
    assert pool.entries[0].archetype == "legal_terms"
    assert pool.entries[0].is_two_column is True

    # Deduplication collapses identical legal pages and max_box_height_norm rejects giant artifacts.
    rec_dup = _multipage_sample_record("dist_src_02")
    dedup_pool = ContinuationDistractorPool.from_records(
        [rec, rec_dup], deduplicate_text=True, max_box_height_norm=0.045
    )
    assert len(dedup_pool) == 1
    strict_pool = ContinuationDistractorPool.from_records([rec], max_box_height_norm=0.010)
    assert len(strict_pool) == 0

    # Warp onto a different target aspect ratio (US Letter 1700x2200) and verify exact canvas match.
    p0 = extract_macro_blueprint(rec, label_source="gold_real")
    conts = extract_document_continuation_blueprints(rec, p0, label_source="gold_real")
    warped = warp_continuation_page_to_blueprint(
        pages[1],
        conts[0],
        page_index=1,
        target_w=1700.0,
        target_h=2200.0,
        cfg=RealizationConfig(),
    )
    assert warped is not None
    assert warped.width == 1700.0 and warped.height == 2200.0
    assert len(warped.regions) == len(pages[1].regions)


def test_continuation_dit_flow_and_two_stage_multipage_smoke_if_torch_available(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
        ContinuationDiTConfig,
        inpaint_continuation_blueprints,
        load_continuation_dit_checkpoint,
        sample_continuation_blueprints,
        sample_multipage_document_blueprints,
        save_continuation_dit_checkpoint,
        train_continuation_dit_flow,
    )
    from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
        MacroLayoutDiTConfig,
        train_macro_dit_flow,
    )

    base_rec = _multipage_sample_record("smoke_doc_0")
    base_p0 = extract_macro_blueprint(base_rec, label_source="gold_real")
    base_conts = extract_document_continuation_blueprints(
        base_rec, base_p0, label_source="gold_real"
    )
    rng = random.Random(17)

    p0_bps = []
    cont_bps = []
    for i in range(12):
        v0 = base_p0.to_dit_flow_vector().copy()
        v0 = np.clip(v0 + rng.uniform(-0.015, 0.015), 0.01, 0.99)
        p0_i = type(base_p0).from_dit_flow_vector(
            v0,
            blueprint_id=f"p0_{i}",
            source_document_id=f"doc_{i}",
            condition=base_p0.condition,
            label_source="gold_real" if i < 6 else "silver_r33",
        )
        p0_bps.append(p0_i)
        for base_c in base_conts:
            vc = base_c.to_dit_flow_vector().copy()
            vc = np.clip(vc + rng.uniform(-0.015, 0.015), 0.01, 0.99)
            c_i = ContinuationPageBlueprint.from_dit_flow_vector(
                vc,
                blueprint_id=f"c_{i}_p{base_c.page_index}",
                source_document_id=f"doc_{i}",
                condition=base_c.condition,
                label_source=p0_i.label_source,
            )
            cont_bps.append(c_i)

    prior = PageSequencePrior.fit(p0_bps, cont_bps)
    p0_model, _ = train_macro_dit_flow(
        p0_bps,
        config=MacroLayoutDiTConfig(
            d_model=48, n_heads=4, n_layers=2, epochs=8, batch_size=6, seed=19
        ),
        device="cpu",
    )
    cont_model, cont_rep = train_continuation_dit_flow(
        cont_bps,
        config=ContinuationDiTConfig(
            d_model=48, n_heads=4, n_layers=2, epochs=10, batch_size=8, seed=23
        ),
        device="cpu",
    )
    assert torch.isfinite(torch.tensor(cont_rep["best_val_vel_mse"]))
    assert cont_rep["history"][-1]["train_loss"] < cont_rep["history"][0]["train_loss"]

    ckpt = save_continuation_dit_checkpoint(cont_model, cont_rep, tmp_path / "cont_ckpt")
    reloaded = load_continuation_dit_checkpoint(ckpt, device="cpu")

    # Standalone sampling & inpainting.
    direct = sample_continuation_blueprints(
        reloaded, [base_conts[0].condition, base_conts[1].condition], n_steps=6, seed=29
    )
    assert len(direct) == 2
    assert all(compute_cont_slot_overlap_area(b.slots) < 1e-6 for b in direct)

    inpainted = inpaint_continuation_blueprints(
        reloaded,
        [base_conts[0]],
        pinned_slots=("legal_clauses_col1",),
        n_per_seed=2,
        n_steps=6,
        seed=31,
    )
    assert len(inpainted) == 2

    # Full Two-Stage autoregressive multi-page sampling.
    mp_docs = sample_multipage_document_blueprints(
        p0_model,
        reloaded,
        prior,
        [base_p0.condition] * 3,
        explicit_archetypes_per_doc=[
            ("legal_terms", "tabular_ctr_cargo"),
            ("goods_desc_cont",),
            (),
        ],
        n_steps=6,
        seed=37,
    )
    assert [d.n_pages for d in mp_docs] == [3, 2, 1]
    assert mp_docs[0].archetype_sequence == ("legal_terms", "tabular_ctr_cargo")
    assert all(
        abs(c.page_aspect_ratio - mp_docs[0].page0.page_aspect_ratio) < 1e-6
        for c in mp_docs[0].continuation_pages
    )
