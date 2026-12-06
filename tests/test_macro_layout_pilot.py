"""Unit tests for Track 3 Macro-Layout Schema, Visual Cell Extractor, Realizer, and CVAE."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from document_ocr.synthesis.direct_layout.macro_layout.extractor import (
    _extract_cargo_columns,
    detect_ruled_form_cells,
    extract_macro_blueprint,
    load_paddlex_layout_boxes,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (
    RealizationConfig,
    _align_rider_page_to_page0,
    _choose_balanced_donor,
    _merge_canonical_target,
    _pick_donor_record,
    _pick_lower_donor,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    CONDITION_DIM,
    DIT_FLOW_DIM,
    FINE_SLOT_NAMES,
    FLOW_VECTOR_DIM,
    LAYOUT_VECTOR_DIM,
    MACRO_ZONE_NAMES,
    AuxLayoutSlots,
    CargoColumnSubGrid,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    RowSharingHints,
    compute_fine_slot_overlap_area,
    compute_zone_overlap_area,
    project_blueprint,
)


def _sample_record() -> dict[str, Any]:
    """Minimal realistic 1-page B/L OCR record covering all 10 semantic macro zones."""
    pw, ph = 1654.0, 2339.0
    raw_lines = [
        ("BILL OF LADING", 0.04, 0.02, 0.34, 0.045),
        ("B/L NO. HBL202600123", 0.60, 0.025, 0.94, 0.048),
        ("SHIPPER", 0.04, 0.075, 0.16, 0.090),
        ("ACME EXPORTS GMBH", 0.04, 0.095, 0.36, 0.112),
        ("HAMBURG STREET 12, GERMANY", 0.04, 0.115, 0.40, 0.132),
        ("CONSIGNEE", 0.04, 0.165, 0.18, 0.180),
        ("DELTA IMPORTS LLC", 0.04, 0.185, 0.34, 0.202),
        ("DUBAI, UNITED ARAB EMIRATES", 0.04, 0.205, 0.42, 0.222),
        ("NOTIFY PARTY", 0.04, 0.255, 0.20, 0.270),
        ("SAME AS CONSIGNEE", 0.04, 0.275, 0.30, 0.292),
        ("FOR DELIVERY APPLY TO", 0.56, 0.185, 0.86, 0.200),
        ("GULF PORT AGENTS LLC", 0.56, 0.205, 0.88, 0.222),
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
        ("PLACE AND DATE OF ISSUE: HAMBURG 2026-09-14", 0.04, 0.830, 0.56, 0.848),
        ("SHIPPED ON BOARD 2026-09-14", 0.04, 0.858, 0.42, 0.876),
    ]
    regions = [
        {
            "index": i,
            "text": txt,
            "box": [round(x1 * pw, 1), round(y1 * ph, 1), round(x2 * pw, 1), round(y2 * ph, 1)],
        }
        for i, (txt, x1, y1, x2, y2) in enumerate(raw_lines)
    ]
    return {
        "documentId": "test_bl_001",
        "pages": [{"index": 0, "width": pw, "height": ph, "regions": regions}],
        "joinedRawText": "\n".join(txt for txt, *_ in raw_lines),
        "target": {
            "billOfLadingNumber": "HBL202600123",
            "negotiability": "non_negotiable",
            "parties": {
                "shipper": {"name": "ACME EXPORTS GMBH", "address": "HAMBURG STREET 12, GERMANY"},
                "consignee": {
                    "name": "DELTA IMPORTS LLC",
                    "address": "DUBAI, UNITED ARAB EMIRATES",
                },
                "notifyParties": [{"sameAs": "consignee"}],
                "deliveryAgent": {"name": "GULF PORT AGENTS LLC"},
            },
            "transport": {"vesselName": "MV HORIZON STAR", "voyageNumber": "402E"},
            "route": {
                "portOfLoading": {"name": "HAMBURG"},
                "portOfDischarge": {"name": "JEBEL ALI"},
            },
            "containerInformation": [
                {"equipmentIdentifier": "MSCU1234567", "sealNumbers": ["SL998877"]}
            ],
            "goodsItemDetails": [
                {"description": "INDUSTRIAL PUMPS AND VALVES", "grossWeight": {"value": 14500.0}}
            ],
            "placeOfIssue": "HAMBURG",
            "dateOfIssue": "2026-09-14",
        },
    }


def test_macro_blueprint_extract_vector_roundtrip_and_zero_overlap() -> None:
    rec = _sample_record()
    bp = extract_macro_blueprint(rec, label_source="gold_real")

    assert bp.condition.to_vector().shape == (CONDITION_DIM,)
    vec = bp.to_feature_vector()
    assert vec.shape == (LAYOUT_VECTOR_DIM,)
    assert np.all(np.isfinite(vec))

    assert bp.zones["shipper"].present
    assert bp.zones["consignee"].present
    assert bp.zones["bl_number"].present
    assert bp.zones["route_vessel"].present
    assert bp.zones["cargo_body"].present
    assert bp.zones["footer_issue"].present
    assert bp.condition.corridor == "uae"
    assert bp.condition.container_bucket == "1_ctr"

    decoded = MacroLayoutBlueprint.from_feature_vector(
        vec,
        blueprint_id="decoded_test",
        condition=bp.condition,
    )
    assert compute_zone_overlap_area(decoded.zones) < 1e-6
    cc = decoded.cargo_columns
    assert cc.marks_x1 < cc.marks_x2 <= cc.pkgs_x2 <= cc.desc_x2 <= cc.weight_x2 <= cc.volume_x2


def test_project_blueprint_eliminates_deliberate_collisions() -> None:
    overlapping_zones = {
        name: MacroZoneBox(
            present=True,
            x1=0.05,
            y1=0.10,
            x2=0.80,
            y2=0.45,
            font_height_norm=0.012,
            line_pitch_norm=0.016,
            align="left",
            n_lines_est=4,
        )
        for name in MACRO_ZONE_NAMES
    }
    raw = MacroLayoutBlueprint(
        blueprint_id="colliding",
        source_document_id="colliding",
        label_source="generated_cvae",
        condition=LayoutCondition(),
        zones=overlapping_zones,
        cargo_columns=CargoColumnSubGrid(),
        aux_slots=AuxLayoutSlots(),
        row_hints=RowSharingHints(gutter_x=0.50, seam_y=0.44, footer_y=0.82),
    )
    assert compute_zone_overlap_area(raw.zones) > 0.1
    projected = project_blueprint(raw)
    assert compute_zone_overlap_area(projected.zones) < 1e-6
    # Verify vertical hierarchy holds after projection.
    assert projected.zones["shipper"].y2 <= projected.zones["consignee"].y1 + 1e-5
    assert projected.zones["route_vessel"].y2 <= projected.zones["cargo_header"].y1 + 1e-5
    assert projected.zones["cargo_body"].y2 <= projected.zones["footer_issue"].y1 + 1e-5


def test_detect_ruled_form_cells_and_paddlex_loader(tmp_path: Path) -> None:
    # Synthesize a crisp 800x1100 ruled form page with gridlines, top-left logo, bottom-right stamp.
    w, h = 800, 1100
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    h_ys = [60, 180, 300, 420, 520, 860, 1020]
    for y in h_ys:
        draw.line([(30, y), (770, y)], fill=(0, 0, 0), width=2)
    v_xs = [30, 400, 770]
    for x in v_xs:
        draw.line([(x, 60), (x, 1020)], fill=(0, 0, 0), width=2)
    # Cargo vertical columns inside [420, 860]
    for x in (180, 300, 580, 680):
        draw.line([(x, 420), (x, 860)], fill=(0, 0, 0), width=2)
    # Dense logo block in top-left and stamp block in bottom-right
    draw.rectangle([45, 12, 165, 52], fill=(20, 20, 20))
    draw.rectangle([560, 885, 730, 990], fill=(35, 35, 35))

    png_path = tmp_path / "ruled_form.png"
    img.save(png_path)

    vis = detect_ruled_form_cells(png_path)
    assert vis.form_style == "ruled_grid"
    assert len(vis.horizontal_lines) >= 6
    assert len(vis.vertical_lines) >= 3
    assert len(vis.cells) >= 8
    assert vis.logo_rect is not None
    assert vis.stamp_rect is not None

    # Test PaddleX PP-DocLayout loader
    px_json = tmp_path / "paddlex.json"
    px_json.write_text(
        json.dumps(
            {
                "boxes": [
                    {"label": "table", "coordinate": [30, 420, 770, 860], "score": 0.92},
                    {"label": "seal", "coordinate": [560, 885, 730, 990], "score": 0.88},
                    {"label": "text", "coordinate": [40, 80, 380, 160], "score": 0.15},
                ]
            }
        ),
        encoding="utf-8",
    )
    boxes = load_paddlex_layout_boxes(px_json, page_w=w, page_h=h, min_score=0.35)
    assert len(boxes) == 2
    assert {b.label for b in boxes} == {"table", "seal"}

    # Fail-loud on missing file
    with pytest.raises(FileNotFoundError):
        detect_ruled_form_cells(tmp_path / "does_not_exist.png")


def test_extract_cargo_columns_narrow_right_margin_stays_monotonic() -> None:
    # Regression guard: narrow scanned page right edge (x_right=0.869) with weight column near 0.81
    # must never invert volume_x1 > volume_x2.
    headers = [
        ((0.1045, 0.45, 0.20, 0.47), "MARKS & NOS"),
        ((0.23, 0.45, 0.31, 0.47), "NO. OF PKGS"),
        ((0.36, 0.45, 0.56, 0.47), "DESCRIPTION OF GOODS"),
        ((0.805, 0.45, 0.869, 0.47), "GROSS WEIGHT"),
    ]
    body = [((0.80, 0.52, 0.869, 0.54), "12500.00 KGS")]
    grid = _extract_cargo_columns(headers, body, visual_form=None)
    assert grid.marks_x1 < grid.marks_x2 <= grid.pkgs_x1 < grid.pkgs_x2
    assert grid.desc_x1 < grid.desc_x2 <= grid.weight_x1 < grid.weight_x2
    assert grid.volume_x1 < grid.volume_x2 <= 0.875


def test_macro_layout_cvae_smoke_if_torch_available(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from document_ocr.synthesis.direct_layout.macro_layout.model import (
        MacroLayoutTrainConfig,
        load_macro_layout_checkpoint,
        sample_macro_blueprints,
        save_macro_layout_checkpoint,
        train_macro_layout_cvae,
    )

    base_bp = extract_macro_blueprint(_sample_record(), label_source="gold_real")
    rng = random.Random(7)
    # Build 16 slightly varied blueprints for fast CPU CVAE forward/backward/save/load/sample check.
    bps: list[MacroLayoutBlueprint] = []
    for i in range(16):
        vec = base_bp.to_feature_vector().copy()
        vec[10:70] = np.clip(vec[10:70] + rng.uniform(-0.02, 0.02), 0.01, 0.99)
        bps.append(
            MacroLayoutBlueprint.from_feature_vector(
                vec,
                blueprint_id=f"synth_bp_{i}",
                condition=base_bp.condition,
                label_source="gold_real" if i < 10 else "silver_r33",
            )
        )

    cfg = MacroLayoutTrainConfig(epochs=16, batch_size=8, hidden_dim=64, latent_dim=12, seed=11)
    model, report = train_macro_layout_cvae(bps, config=cfg, device="cpu")
    assert report["history"][-1]["train_loss"] < report["history"][0]["train_loss"]

    ckpt = save_macro_layout_checkpoint(model, report, tmp_path / "ckpt")
    reloaded = load_macro_layout_checkpoint(ckpt, device="cpu")
    samples = sample_macro_blueprints(
        reloaded,
        [base_bp.condition] * 4,
        temperature=1.0,
        seed=23,
        device="cpu",
    )
    assert len(samples) == 4
    assert all(compute_zone_overlap_area(s.zones) < 1e-6 for s in samples)
    assert torch.isfinite(torch.tensor(report["best_val_recon"]))


def test_merge_canonical_target_preserves_r33_freight_and_dates_from_lower_donor() -> None:
    from document_ocr.training.tasks import get_training_task

    target_a = {
        "billOfLadingNumber": "AAA111",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "SHIPPER A LTD"},
            "consignee": {"name": "CONSIGNEE A LLC"},
            "notifyParties": [{"sameAs": None, "name": "NOTIFY A LLC"}],
        },
        "transport": {"vesselName": "MV ALPHA", "voyageNumber": "101E"},
        "route": {
            "portOfLoading": {"name": "HAMBURG"},
            "portOfDischarge": {"name": "JEBEL ALI"},
        },
        "freight": {"paymentArrangement": "collect"},
        "placeOfIssue": {"name": "HAMBURG"},
        "issueDate": "2024-01-01",
    }
    target_b = {"billOfLadingNumber": "BBB222", "negotiability": "non_negotiable"}
    target_c = {
        "containerInformation": [
            {
                "equipmentIdentifier": "VMLU7391823",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            }
        ],
        "goodsItemDetails": [
            {
                "description": "STEEL COILS",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 10, "typeCategory": "PACKAGE_PACKAGE"}
                ],
                "grossWeight": {"value": 12500.0, "unit": "kilogram"},
            }
        ],
        "freight": {"paymentArrangement": "prepaid", "paymentPlace": {"name": "SHANGHAI"}},
        "placeOfIssue": {"name": "SHANGHAI"},
        "issueDate": "2026-03-14",
        "shippedOnBoardDate": "2026-03-12",
    }
    merged = _merge_canonical_target(
        target_a,
        target_b,
        target_c,
        {"deliveryAgent": None},
        donor_svc_inputs=[],
        donor_orig_inputs=[],
        header_text="BILL OF LADING",
        kept_c="FREIGHT PREPAID SHANGHAI",
        full_c="FREIGHT PREPAID SHANGHAI",
    )
    assert merged is not None
    task = get_training_task("bill_of_lading_extraction_r33_reduced_direct")
    assert task.canonicalize(merged) == merged
    assert merged["billOfLadingNumber"] == "BBB222"
    assert merged["parties"]["shipper"]["name"] == "SHIPPER A LTD"
    assert merged["parties"]["notifyParties"][0]["sameAs"] is None
    assert merged["freight"]["paymentArrangement"] == "prepaid"
    assert merged["issueDate"] == "2026-03-14"
    assert merged["shippedOnBoardDate"] == "2026-03-12"
    assert merged["placeOfIssue"]["name"] == "SHANGHAI"


def test_flow_feature_vector_roundtrip_preserves_aspect_topology_and_density() -> None:
    base_bp = extract_macro_blueprint(_sample_record(), label_source="gold_real").model_copy(
        update={
            "page_aspect_ratio": 0.773,
            "upper_topology": "unified_upper",
            "p0_region_count": 94,
        }
    )
    vec = base_bp.to_flow_feature_vector()
    assert vec.shape == (FLOW_VECTOR_DIM,)
    assert np.all(np.isfinite(vec))

    decoded = MacroLayoutBlueprint.from_flow_feature_vector(
        vec,
        blueprint_id="flow_rt",
        condition=base_bp.condition,
    )
    assert abs(decoded.page_aspect_ratio - 0.773) < 1e-3
    assert decoded.upper_topology == "unified_upper"
    assert abs(decoded.p0_region_count - 94) <= 1
    assert compute_zone_overlap_area(decoded.zones) < 1e-6


def test_macro_layout_flow_smoke_if_torch_available(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
        MacroLayoutFlowConfig,
        load_macro_flow_checkpoint,
        sample_flow_blueprints,
        save_macro_flow_checkpoint,
        train_macro_layout_flow,
    )

    base_bp = extract_macro_blueprint(_sample_record(), label_source="gold_real")
    rng = random.Random(19)
    bps: list[MacroLayoutBlueprint] = []
    for i in range(16):
        vec = base_bp.to_flow_feature_vector().copy()
        vec[10:70] = np.clip(vec[10:70] + rng.uniform(-0.02, 0.02), 0.01, 0.99)
        vec[LAYOUT_VECTOR_DIM] = 0.35 if i % 2 == 0 else 0.58
        vec[LAYOUT_VECTOR_DIM + 1] = 0.0 if i % 2 == 0 else 1.0
        bps.append(
            MacroLayoutBlueprint.from_flow_feature_vector(
                vec,
                blueprint_id=f"flow_synth_{i}",
                condition=base_bp.condition,
                label_source="gold_real" if i < 10 else "silver_r33",
            )
        )

    cfg = MacroLayoutFlowConfig(
        hidden_dim=64,
        time_embed_dim=16,
        cond_embed_dim=16,
        n_blocks=2,
        epochs=18,
        batch_size=8,
        seed=29,
    )
    model, report = train_macro_layout_flow(bps, config=cfg, device="cpu")
    assert report["history"][-1]["train_vel_mse"] < report["history"][0]["train_vel_mse"]

    ckpt = save_macro_flow_checkpoint(model, report, tmp_path / "flow_ckpt")
    reloaded = load_macro_flow_checkpoint(ckpt, device="cpu")
    samples = sample_flow_blueprints(
        reloaded,
        [base_bp.condition] * 4,
        n_steps=8,
        cfg_scale=1.25,
        seed=31,
        device="cpu",
    )
    assert len(samples) == 4
    assert all(s.label_source == "generated_flow" for s in samples)
    assert all(compute_zone_overlap_area(s.zones) < 1e-6 for s in samples)
    assert torch.isfinite(torch.tensor(report["best_val_vel_mse"]))


def test_fine_slots_21_extraction_page_buckets_and_unlabeled_inference() -> None:
    rec = _sample_record()
    bp = extract_macro_blueprint(rec, label_source="gold_real")

    assert CONDITION_DIM == 20
    assert bp.condition.page_bucket == "1_page"
    assert set(bp.fine_slots.keys()) == set(FINE_SLOT_NAMES)
    assert bp.fine_slots["vessel_voyage"].present
    assert bp.fine_slots["port_of_loading"].present
    assert bp.fine_slots["port_of_discharge"].present
    assert bp.fine_slots["place_of_issue"].present
    assert bp.fine_slots["issue_sob_date"].present

    dit_vec = bp.to_dit_flow_vector()
    assert dit_vec.shape == (DIT_FLOW_DIM,)
    assert np.all(np.isfinite(dit_vec))

    decoded = MacroLayoutBlueprint.from_dit_flow_vector(
        dit_vec,
        blueprint_id="dit_rt",
        condition=bp.condition,
    )
    assert compute_zone_overlap_area(decoded.zones) < 1e-6
    assert compute_fine_slot_overlap_area(decoded.fine_slots) < 1e-6

    # Verify 2_page and 3plus_page buckets + unlabeled visual+caption inference (target={}).
    p0 = rec["pages"][0]
    rec_2p = {**rec, "pages": [p0, {**p0, "index": 1}]}
    rec_3p = {**rec, "pages": [p0, {**p0, "index": 1}, {**p0, "index": 2}], "target": {}}
    bp_2p = extract_macro_blueprint(rec_2p, label_source="gold_real")
    bp_3p_unlabeled = extract_macro_blueprint(rec_3p, label_source="visual_caption_unlabeled")
    assert bp_2p.condition.page_bucket == "2_page"
    assert bp_3p_unlabeled.condition.page_bucket == "3plus_page"
    assert bp_3p_unlabeled.condition.container_bucket == "1_ctr"
    assert bp_3p_unlabeled.fine_slots["vessel_voyage"].present


def test_macro_dit_flow_inpainting_and_flowedit_augmentation_smoke(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
        MacroLayoutDiTConfig,
        augment_around_blueprints,
        inpaint_dit_flow_blueprints,
        load_macro_dit_flow_checkpoint,
        sample_dit_flow_blueprints,
        save_macro_dit_flow_checkpoint,
        train_macro_dit_flow,
    )

    base_bp = extract_macro_blueprint(_sample_record(), label_source="gold_real")
    rng = random.Random(41)
    bps: list[MacroLayoutBlueprint] = []
    for i in range(16):
        vec = base_bp.to_dit_flow_vector().copy()
        # Slightly perturb slot geometry & global topology across synthetic training examples.
        for s_idx in range(len(FINE_SLOT_NAMES)):
            off = s_idx * 10
            if vec[off] > 0.5:
                vec[off + 1 : off + 5] = np.clip(
                    vec[off + 1 : off + 5] + rng.uniform(-0.02, 0.02), 0.02, 0.96
                )
        bps.append(
            MacroLayoutBlueprint.from_dit_flow_vector(
                vec,
                blueprint_id=f"dit_tr_{i}",
                condition=base_bp.condition,
                label_source=(
                    "gold_real"
                    if i < 8
                    else ("silver_r33" if i < 12 else "visual_caption_unlabeled")
                ),
            )
        )

    cfg = MacroLayoutDiTConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        time_embed_dim=16,
        cond_embed_dim=16,
        epochs=16,
        batch_size=8,
        seed=43,
    )
    model, report = train_macro_dit_flow(bps, config=cfg, device="cpu")
    assert report["history"][-1]["train_vel_mse"] < report["history"][0]["train_vel_mse"]
    assert torch.isfinite(torch.tensor(report["best_val_vel_mse"]))

    ckpt = save_macro_dit_flow_checkpoint(model, report, tmp_path / "dit_ckpt")
    reloaded = load_macro_dit_flow_checkpoint(ckpt, device="cpu")

    # 1. Conditional sampling smoke
    samples = sample_dit_flow_blueprints(
        reloaded,
        [base_bp.condition] * 4,
        n_steps=8,
        cfg_scale=1.25,
        seed=47,
        device="cpu",
    )
    assert len(samples) == 4
    assert all(s.label_source == "generated_dit_flow" for s in samples)
    assert all(compute_zone_overlap_area(s.zones) < 1e-6 for s in samples)
    assert all(compute_fine_slot_overlap_area(s.fine_slots) < 1e-6 for s in samples)

    # 2. Proposal #2A: Exact OT Flow Inpainting — pinned slots stay locked!
    pinned = ["shipper", "port_of_loading", "place_of_issue"]
    inpainted = inpaint_dit_flow_blueprints(
        reloaded,
        [bps[0]],
        pinned,
        n_per_seed=3,
        n_steps=8,
        cfg_scale=1.2,
        seed=53,
        device="cpu",
        project=True,
    )
    assert len(inpainted) == 3
    for out_bp in inpainted:
        for ps in pinned:
            a = bps[0].fine_slots[ps]
            b = out_bp.fine_slots[ps]
            assert b.present == a.present
            err = max(abs(a.x1 - b.x1), abs(a.y1 - b.y1), abs(a.x2 - b.x2), abs(a.y2 - b.y2))
            assert err < 1e-3, f"Pinned slot {ps} drifted by {err}"

    with pytest.raises(ValueError, match="Unknown fine slot"):
        inpaint_dit_flow_blueprints(reloaded, [bps[0]], ["nonexistent_slot"])

    # 3. Proposal #2B: FlowEdit partial-noise failure-mode targeted augmentation!
    aug_bps, aug_stats = augment_around_blueprints(
        reloaded,
        [bps[0], bps[1]],
        t_start=0.5,
        n_per_seed=3,
        seed=59,
        device="cpu",
    )
    assert len(aug_bps) == 6
    assert aug_stats["n_generated"] == 6
    assert aug_stats["seed_l1_dist_p50"] > 0.0
    assert all(compute_zone_overlap_area(b.zones) < 1e-6 for b in aug_bps)

    with pytest.raises(ValueError, match="t_start"):
        augment_around_blueprints(reloaded, [bps[0]], t_start=0.99)


def test_balanced_donor_picker_enforces_hard_cap() -> None:
    from types import SimpleNamespace

    cands = [
        SimpleNamespace(
            template_id="d1", carrier_brand="NON_MAJOR_FWD", carrier_tier="forwarder_hbl"
        ),
        SimpleNamespace(
            template_id="d2", carrier_brand="NON_MAJOR_FWD", carrier_tier="forwarder_hbl"
        ),
    ]
    uses = {"d1": 3, "d2": 1}
    picked = _choose_balanced_donor(
        cands,  # type: ignore[arg-type]
        random.Random(7),
        uses,
        max_donor_uses=3,
    )
    assert picked is not None and picked.template_id == "d2"
    exhausted = _choose_balanced_donor(
        cands,  # type: ignore[arg-type]
        random.Random(7),
        {"d1": 3, "d2": 3},
        max_donor_uses=3,
    )
    assert exhausted is None


def test_align_rider_page_to_page0_eliminates_aspect_mismatch_and_keeps_bounds() -> None:
    from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, validate

    # Donor C rider page has US Letter aspect (0.773), while Page 0 is portrait A4 (0.707).
    rider = PaddlePage(
        1,
        1700.0,
        2200.0,
        (
            PaddleRegion(0, "BILL OF LADING CONTINUATION", (110.0, 55.0, 720.0, 90.0)),
            PaddleRegion(1, "MSCU1234567 SEAL 998877", (110.0, 220.0, 680.0, 255.0)),
            PaddleRegion(2, "14,500.00 KGS", (1300.0, 220.0, 1580.0, 255.0)),
        ),
    )
    target_w, target_h = 1654.0, 2339.4
    aligned = _align_rider_page_to_page0(
        rider,
        page_index=1,
        target_w=target_w,
        target_h=target_h,
        target_left_margin=0.032,
        cfg=RealizationConfig(),
    )
    assert aligned is not None
    assert aligned.width == target_w and aligned.height == target_h
    assert abs((aligned.width / aligned.height) - (target_w / target_h)) < 1e-6
    # Left margin nudged smoothly from 110/1700=0.0647 toward 0.032 without inflating widths.
    new_x1_norm = aligned.regions[0].box[0] / target_w
    assert 0.035 <= new_x1_norm <= 0.060
    old_w_norm = (720.0 - 110.0) / 1700.0
    new_w_norm = (aligned.regions[0].box[2] - aligned.regions[0].box[0]) / target_w
    assert new_w_norm <= old_w_norm + 1e-3
    validate((PaddlePage(0, target_w, target_h, ()), aligned))


def test_pick_lower_donor_respects_negotiability_and_unlocks_4page_donors() -> None:
    from types import SimpleNamespace

    bp_neg = extract_macro_blueprint(_sample_record(), label_source="gold_real")
    bp_neg = bp_neg.model_copy(
        update={
            "condition": bp_neg.condition.model_copy(
                update={"negotiability": "negotiable", "page_bucket": "3plus_page"}
            )
        }
    )
    bp_nonneg = bp_neg.model_copy(
        update={
            "condition": bp_neg.condition.model_copy(update={"negotiability": "non_negotiable"})
        }
    )

    donors = [
        SimpleNamespace(
            template_id="d_4p_nonneg",
            container_bucket="1_ctr",
            page_bucket="3plus_page",
            lower_span_y=0.65,
            negotiability="non_negotiable",
            lower_c_eligible=True,
            carrier_brand="NON_MAJOR_FWD",
            carrier_tier="forwarder_hbl",
        ),
        SimpleNamespace(
            template_id="d_3p_neg",
            container_bucket="1_ctr",
            page_bucket="3plus_page",
            lower_span_y=0.50,
            negotiability="negotiable",
            lower_c_eligible=True,
            carrier_brand="NON_MAJOR_FWD",
            carrier_tier="forwarder_hbl",
        ),
        SimpleNamespace(
            template_id="d_3p_neg_ineligible",
            container_bucket="1_ctr",
            page_bucket="3plus_page",
            lower_span_y=0.45,
            negotiability="negotiable",
            lower_c_eligible=False,
            carrier_brand="NON_MAJOR_FWD",
            carrier_tier="forwarder_hbl",
        ),
    ]
    picked_neg = _pick_lower_donor(bp_neg, donors, random.Random(11))  # type: ignore[arg-type]
    assert picked_neg is not None and picked_neg.template_id == "d_3p_neg"

    picked_nonneg = _pick_lower_donor(
        bp_nonneg, donors, random.Random(11)  # type: ignore[arg-type]
    )
    assert picked_nonneg is not None and picked_nonneg.template_id == "d_4p_nonneg"


def test_single_record_donor_cap_and_fresh_descendant_record_cycling() -> None:
    from types import SimpleNamespace

    single_donor = SimpleNamespace(
        template_id="real_single",
        records=[{"documentId": "real_0"}],
        carrier_brand="NON_MAJOR_FWD",
        carrier_tier="forwarder_hbl",
    )
    multi_donor = SimpleNamespace(
        template_id="synth_multi",
        records=[{"documentId": f"desc_{i}"} for i in range(4)],
        carrier_brand="NON_MAJOR_FWD",
        carrier_tier="forwarder_hbl",
    )
    # Single-record donor at cap=2 must be skipped while multi-record donor stays eligible up to 8.
    picked = _choose_balanced_donor(
        [single_donor, multi_donor],  # type: ignore[arg-type]
        random.Random(13),
        {"real_single": 2, "synth_multi": 2},
        max_donor_uses=8,
        max_single_record_donor_uses=2,
    )
    assert picked is not None and picked.template_id == "synth_multi"

    # Fresh descendant cycling draws all 4 distinct records without replacement before repeating.
    used: set[str] = set()
    rng = random.Random(29)
    drawn = []
    for _ in range(4):
        rec = _pick_donor_record(multi_donor, rng, used)  # type: ignore[arg-type]
        drawn.append(rec["documentId"])
        used.add(rec["documentId"])
    assert len(set(drawn)) == 4
    # Once all 4 are exhausted, cleanly falls back to sampling from full record pool.
    fifth = _pick_donor_record(multi_donor, rng, used)  # type: ignore[arg-type]
    assert fifth["documentId"] in used
