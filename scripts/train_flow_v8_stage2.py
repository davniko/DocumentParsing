"""Stage 2 GPU Training, Controlled Ablations, Paired CRN, PP-OCRv6 Gate 2 & 20-Page Gallery.

Executes EVERY requirement in Stage 2 of the approved Master Plan:
1. Controlled baselines on all 91 unseen validation covers:
   - Equal Shares (`1/C`)
   - Conditional Medians (per parent axis + role)
2. Controlled geometry ablation:
   - `strict_geom` covers (`max_coord_disp <= 0.008`) vs.
   - `full_multipage` (ALL 3,130 training pages across all 4 page roles: covers + riders + legal!)
3. Multi-seed held-out geometry + certified V2 discrete head evaluation (`all_leaf_iou`,
   `core3_iou`, `coord_l1`, Directed Contact F1 `core / core_to_other / other_to_other / overall`,
   border acc, kind acc, placement acc, chrome acc, divider acc, table cut L1).
4. Exact Paired Common-Random-Number (CRN) control toggles on the same 91 held-out covers +
   same Gaussian noise seeds (`form_style`: `semi_ruled_horiz` <-> `full_ruled`,
   `has_freight_grid`: `False` <-> `True`).
5. End-to-end Gate 2 Local PP-OCRv6 Survival on 78 generated covers (39 Mode A TreeTopologyLM +
   39 Mode B Compositional 4-Band) in BOTH digital AND simulated photocopy, PLUS realistic
   4-8 line party-block stress test!
6. Renders a 20-page visual gallery (covers + riders + legal, blank + filled) for visual audit.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image

from document_ocr.synthesis.flow_v8.compiler import DEFAULT_OUTPUT_DIR, load_compiled_v8_split
from document_ocr.synthesis.flow_v8.compositional import Compositional4BandGenerator
from document_ocr.synthesis.flow_v8.evaluate import (
    evaluate_group_paired_auc,
    extract_16d_geometry_features,
    extract_18d_layout_features,
    score_ocr_survival_against_traces,
    summarize_paired_crn_control,
)
from document_ocr.synthesis.flow_v8.flow_model import (
    GLOBAL_FLOW_DIM,
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    sample_flow_v8_heun,
)
from document_ocr.synthesis.flow_v8.grammar import DecodedTopology
from document_ocr.synthesis.flow_v8.renderer import (
    build_packet_document_spec,
    render_v8_page,
    sample_carrier_identity,
    sample_synthetic_shipment,
)
from document_ocr.synthesis.flow_v8.schema import (
    FORM_STYLE_TO_ID,
    KIND_TO_ID,
    ROLE_TO_ID,
    TABLE_SLOTS,
)
from document_ocr.synthesis.flow_v8.topo_lm import load_tree_topology_lm, sample_topology_lm
from document_ocr.synthesis.flow_v8.trainer import (
    FlowV8GpuDataset,
    blueprint_from_flow_sample,
    evaluate_conditional_median_baseline,
    evaluate_equal_shares_baseline,
    evaluate_model_on_val_dataset,
    pack_records_to_gpu_dataset,
    pack_topologies_to_inference_batch,
    train_subtree_flow_dit,
)
from document_ocr.synthesis.vector_pdf.renderer import render_vector_document_pdf_bytes
from document_ocr.synthesis.vector_pdf.scan_profiles import apply_calibrated_scan_profile
from document_ocr.synthesis.vector_pdf.schema import ScanDegradationSpec


def _rasterize_pdf_page(pdf_bytes: bytes, dpi: int = 200) -> Image.Image:
    doc = pdfium.PdfDocument(io.BytesIO(pdf_bytes))
    try:
        page = doc[0]
        bitmap = page.render(scale=dpi / 72.0)
        return bitmap.to_pil().convert("RGB")
    finally:
        doc.close()


def _init_ppocrv6() -> Any:
    from paddleocr import PaddleOCR

    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
    )


def _run_ppocr_text(ocr_engine: Any, pil_img: Image.Image) -> str:
    arr = np.asarray(pil_img)
    results = ocr_engine.predict(arr)
    texts: list[str] = []
    for res in results:
        if isinstance(res, dict) and "rec_texts" in res:
            texts.extend(str(t) for t in res["rec_texts"])
        elif hasattr(res, "rec_texts"):
            texts.extend(str(t) for t in res.rec_texts)
    return " ".join(texts)


def _run_paired_crn_control_tests(
    model: SubtreeGuillotineFlowDiT,
    val_covers_ds: FlowV8GpuDataset,
    *,
    steps: int = 24,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run exact Common-Random-Number (CRN) paired toggles on the 91 unseen validation covers."""
    base = val_covers_ds.slice_batch(list(range(len(val_covers_ds))))
    bsz, n_nodes = base["node_kind"].shape
    device = base["node_kind"].device

    gen = torch.Generator(device=device).manual_seed(seed)
    z_fixed = {
        "z_global": torch.randn((bsz, GLOBAL_FLOW_DIM), device=device, generator=gen),
        "z_node": torch.randn((bsz, n_nodes), device=device, generator=gen),
        "z_cargo": torch.randn((bsz, TABLE_SLOTS + 1), device=device, generator=gen),
        "z_freight": torch.randn((bsz, TABLE_SLOTS + 1), device=device, generator=gen),
    }

    # Test 1: Toggle ONLY `form_style` (`semi_ruled_horiz` vs `full_ruled`) under identical noise!
    b_semi = {
        **base,
        "form_style_id": torch.full_like(
            base["form_style_id"], FORM_STYLE_TO_ID["semi_ruled_horiz"]
        ),
    }
    b_full = {
        **base,
        "form_style_id": torch.full_like(base["form_style_id"], FORM_STYLE_TO_ID["full_ruled"]),
    }
    out_semi = sample_flow_v8_heun(model, b_semi, steps=steps, z_override=z_fixed)
    out_full = sample_flow_v8_heun(model, b_full, steps=steps, z_override=z_fixed)

    leaf_m = base["leaf_node_mask"]
    vert_semi: list[float] = []
    vert_full: list[float] = []
    for b in range(bsz):
        lm = leaf_m[b]
        # Vertical borders = left (0) and right (2)
        vs = out_semi["border_probs"][b, lm][:, [0, 2]].mean().item()
        vf = out_full["border_probs"][b, lm][:, [0, 2]].mean().item()
        vert_semi.append(float(vs))
        vert_full.append(float(vf))
    crn_style = summarize_paired_crn_control(vert_semi, vert_full, expected_b_minus_a_positive=True)

    # Test 2: Toggle ONLY `has_freight_grid` on covers containing `freight_charges`.
    b_nofr = {**base, "freight_ctrl_id": torch.full_like(base["freight_ctrl_id"], 1)}
    b_fr = {**base, "freight_ctrl_id": torch.full_like(base["freight_ctrl_id"], 2)}
    out_nofr = sample_flow_v8_heun(model, b_nofr, steps=steps, z_override=z_fixed)
    out_fr = sample_flow_v8_heun(model, b_fr, steps=steps, z_override=z_fixed)

    fr_role_id = ROLE_TO_ID["freight_charges"]
    fr_tbl_id = KIND_TO_ID["freight_table"]
    p_tbl_nofr: list[float] = []
    p_tbl_fr: list[float] = []
    for b in range(bsz):
        fr_nodes = leaf_m[b] & (base["node_role"][b] == fr_role_id)
        if not bool(fr_nodes.any().item()):
            continue
        p0 = torch.softmax(out_nofr["kind_logits"][b, fr_nodes], dim=-1)[:, fr_tbl_id].mean().item()
        p1 = torch.softmax(out_fr["kind_logits"][b, fr_nodes], dim=-1)[:, fr_tbl_id].mean().item()
        p_tbl_nofr.append(float(p0))
        p_tbl_fr.append(float(p1))

    crn_freight = (
        summarize_paired_crn_control(p_tbl_nofr, p_tbl_fr, expected_b_minus_a_positive=True)
        if p_tbl_nofr
        else {"n_pairs": 0}
    )
    return {
        "form_style_semi_to_full_vert_border": crn_style,
        "freight_ctrl_false_to_true_table_kind_prob": crn_freight,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Flow V8 Stage 2 SubtreeGuillotineFlowDiT")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--stage1-ckpt", type=Path, default=Path("artifacts/flow_v8/stage1_topo_lm/best_topo_lm.pt")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/flow_v8/stage2_flow_dit"))
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=Path("artifacts/flow_v8/stage2_flow_dit/gallery"),
    )
    parser.add_argument("--strict-steps", type=int, default=4000)
    parser.add_argument("--full-steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument(
        "--ocr-bundle-dir",
        type=Path,
        default=Path("artifacts/flow_v8/stage2_flow_dit/ocr_bundle_78"),
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_recs = load_compiled_v8_split(args.dataset_dir, "train")
    val_recs = load_compiled_v8_split(args.dataset_dir, "val")
    train_covers = [r for r in train_recs if r.staged_role == "F"]
    val_covers = [r for r in val_recs if r.staged_role == "F"]
    strict_train_covers = [r for r in train_covers if r.max_coord_disp <= 0.008]

    print(
        f"[Stage 2 Data] train_all={len(train_recs)} (covers={len(train_covers)}, "
        f"strict={len(strict_train_covers)}) | val_all={len(val_recs)} (covers={len(val_covers)})"
    )

    # 1. Controlled Non-Neural Baselines on ALL 91 unseen validation covers!
    eq_base = evaluate_equal_shares_baseline(train_covers, val_covers)
    cm_base = evaluate_conditional_median_baseline(train_covers, val_covers)
    print(f"[Baseline Equal-Shares]       {eq_base}")
    print(f"[Baseline Conditional-Median] {cm_base}")

    # Pack GPU datasets once (zero Python loops during training!)
    val_covers_ds = pack_records_to_gpu_dataset(val_covers, device=args.device)
    val_all_ds = pack_records_to_gpu_dataset(val_recs, device=args.device)
    strict_ds = pack_records_to_gpu_dataset(strict_train_covers, device=args.device)
    full_ds = pack_records_to_gpu_dataset(train_recs, device=args.device)

    cfg = SubtreeFlowDiTConfig()

    def _load_ckpt(path: Path) -> tuple[SubtreeGuillotineFlowDiT, dict[str, Any]]:
        ckpt = torch.load(path, map_location=args.device, weights_only=False)
        m_cfg = SubtreeFlowDiTConfig(**ckpt["config"])
        m = SubtreeGuillotineFlowDiT(m_cfg).to(args.device)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        return m, ckpt.get("summary", {})

    strict_ckpt = args.out_dir / "best_flow_strict_covers.pt"
    full_ckpt = args.out_dir / "best_flow_full_multipage.pt"

    # 2. Ablation Run A: Strict-Geometry Covers (`max_coord_disp <= 0.008`)
    if args.eval_only and strict_ckpt.exists():
        print(f"\n[Stage 2 Run A] Loading saved checkpoint {strict_ckpt} ...")
        strict_model, strict_summary = _load_ckpt(strict_ckpt)
    else:
        print(
            f"\n[Stage 2 Run A] Training strict_covers "
            f"({len(strict_train_covers)} covers, {args.strict_steps} steps)..."
        )
        strict_model, strict_summary = train_subtree_flow_dit(
            strict_ds,
            val_covers_ds,
            cfg,
            max_steps=args.strict_steps,
            batch_size=args.batch_size,
            eval_every=400,
            patience_evals=5,
            seed=20261224,
            checkpoint_path=strict_ckpt,
        )
    strict_eval_3seed = evaluate_model_on_val_dataset(
        strict_model, val_covers_ds, steps=24, seeds=(0, 1, 2)
    )
    print(f"[Stage 2 Run A 3-Seed Val Covers] {strict_eval_3seed}")

    # 3. Main Run B: Full Multi-Page Corpus (ALL 3,130 train pages: covers + riders + legal!)
    if args.eval_only and full_ckpt.exists():
        print(f"\n[Stage 2 Run B] Loading saved checkpoint {full_ckpt} ...")
        full_model, full_summary = _load_ckpt(full_ckpt)
    else:
        print(
            f"\n[Stage 2 Run B] Training full_multipage "
            f"({len(train_recs)} pages, {args.full_steps} steps)..."
        )
        full_model, full_summary = train_subtree_flow_dit(
            full_ds,
            val_covers_ds,
            cfg,
            max_steps=args.full_steps,
            batch_size=args.batch_size,
            eval_every=400,
            patience_evals=7,
            seed=20261225,
            checkpoint_path=full_ckpt,
        )
    full_eval_covers_3seed = evaluate_model_on_val_dataset(
        full_model, val_covers_ds, steps=24, seeds=(0, 1, 2)
    )
    full_eval_all_3seed = evaluate_model_on_val_dataset(
        full_model, val_all_ds, steps=24, seeds=(0, 1, 2)
    )
    print(f"[Stage 2 Run B 3-Seed Val Covers] {full_eval_covers_3seed}")
    print(f"[Stage 2 Run B 3-Seed Val ALL]    {full_eval_all_3seed}")

    # Pick best model for downstream CRN, PP-OCRv6 & gallery (always full_model for multi-page!)
    crn_report = _run_paired_crn_control_tests(full_model, val_covers_ds, steps=24)
    print(f"[Stage 2 Paired CRN Controls] {json.dumps(crn_report, indent=2)}")

    # 4. End-to-End 78-Cover Generation (39 Mode A + 39 Mode B) + 4-8 Line Stress + 20-Page Gallery!
    topo_lm, _ = load_tree_topology_lm(args.stage1_ckpt, device=args.device)
    comp_gen = Compositional4BandGenerator(train_recs)

    gen_topos: list[tuple[str, DecodedTopology]] = []
    styles_cycle = ("full_ruled", "full_ruled", "semi_ruled_horiz", "full_ruled")
    for i in range(39):
        st = styles_cycle[i % len(styles_cycle)]
        has_fr = (i % 2) == 0
        res = sample_topology_lm(
            topo_lm,
            page_role="cover_bl",
            form_style=st,
            has_freight_grid=has_fr,
            density_bucket="medium" if i % 3 != 0 else "sparse",
            temperature=0.95,
            top_p=0.95,
            seed=40000 + i,
        )
        gen_topos.append(("mode_a_lm", res.topology))
    for i in range(39):
        st = styles_cycle[i % len(styles_cycle)]
        has_fr = (i % 2) == 0
        topo = comp_gen.sample(form_style=st, has_freight_grid=has_fr, seed=50000 + i)
        gen_topos.append(("mode_b_comp", topo))

    # Also generate 6 secondary pages (2 continuation, 2 hybrid, 2 legal) for the 20-page gallery!
    gallery_extra_topos: list[tuple[str, DecodedTopology]] = []
    for role in ("continuation_rider", "hybrid_rider", "legal_terms"):
        for j in range(2):
            res = sample_topology_lm(
                topo_lm,
                page_role=role,
                form_style="full_ruled",
                has_freight_grid=False,
                density_bucket="medium",
                temperature=0.95,
                top_p=0.95,
                seed=60000 + j + len(gallery_extra_topos) * 10,
            )
            gallery_extra_topos.append((f"mode_a_{role}", res.topology))

    all_gen_topos = [t for _, t in gen_topos] + [t for _, t in gallery_extra_topos]
    inf_batch, inf_flats = pack_topologies_to_inference_batch(all_gen_topos, device=args.device)
    inf_out = sample_flow_v8_heun(full_model, inf_batch, steps=24, seed=777)

    # Render all 78 generated covers (normal AND 4-8 line stress!) + 6 secondary pages
    args.gallery_dir.mkdir(parents=True, exist_ok=True)
    gen_geom_fails = 0
    gen_carrier_contra = 0
    gen_atomic_fails = 0
    stress_party_populated = 0
    stress_party_total = 0

    synth_feats_18d: list[np.ndarray] = []
    dig_imgs: list[Image.Image] = []
    photo_imgs: list[Image.Image] = []
    cover_traces: list[Any] = []

    for idx in range(78):
        arm, topo = gen_topos[idx]
        bp = blueprint_from_flow_sample(
            topo, inf_flats[idx], inf_out, idx, page_id=f"gen_{idx:02d}"
        )
        carrier = sample_carrier_identity(idx)
        shipment = sample_synthetic_shipment(idx, carrier, party_stress_mode=False)
        try:
            bundle = render_v8_page(bp, carrier, shipment, validate=True)
        except Exception as exc:
            gen_geom_fails += 1
            print(f"[ERROR] Generated cover {idx} ({arm}) failed render/validation: {exc}")
            continue
        gen_carrier_contra += bundle.carrier_contradictions
        gen_atomic_fails += bundle.atomic_token_failures

        pdf_bytes = render_vector_document_pdf_bytes(
            build_packet_document_spec([bundle], f"gen_{idx:02d}", filled=True), validate=True
        )
        img_dig = _rasterize_pdf_page(pdf_bytes, dpi=200)
        img_photo, _ = apply_calibrated_scan_profile(
            img_dig, ScanDegradationSpec(profile="photocopy", dpi=200, seed=idx + 200)
        )
        dig_imgs.append(img_dig)
        photo_imgs.append(img_photo)
        cover_traces.append(bundle.field_traces)
        synth_feats_18d.append(
            extract_18d_layout_features(
                [r.box for r in bp.regions], [r.borders for r in bp.regions], bp.aspect_ratio
            )
        )

        # Save 7 Mode A + 7 Mode B covers to gallery (14 covers + 6 secondary = 20 pages).
        if idx < 7 or (39 <= idx < 46):
            blank_pdf = render_vector_document_pdf_bytes(
                build_packet_document_spec([bundle], f"gen_blank_{idx:02d}", filled=False),
                validate=True,
            )
            img_blank = _rasterize_pdf_page(blank_pdf, dpi=150)
            img_f150 = _rasterize_pdf_page(pdf_bytes, dpi=150)
            # Side-by-side blank | filled gallery PNG
            comb = Image.new(
                "RGB",
                (img_blank.width + img_f150.width + 16, max(img_blank.height, img_f150.height)),
                (235, 235, 235),
            )
            comb.paste(img_blank, (0, 0))
            comb.paste(img_f150, (img_blank.width + 16, 0))
            tag = f"{idx:02d}_{arm}_{bp.form_style}_fr{int(bp.has_freight_grid)}.png"
            comb.save(args.gallery_dir / tag)

        # Realistic 4-8 line party stress test on all 78 generated covers!
        stress_ship = sample_synthetic_shipment(idx, carrier, party_stress_mode=True)
        s_bundle = render_v8_page(bp, carrier, stress_ship, validate=True)
        for tr in s_bundle.field_traces:
            if tr.role in ("shipper", "consignee", "notify"):
                stress_party_total += 1
                if tr.fit_result is not None and tr.fit_result.fit_ok:
                    stress_party_populated += 1

    # Save 6 secondary pages (riders + legal) to complete 20-page multi-page gallery!
    for j in range(6):
        idx = 78 + j
        arm, topo = gallery_extra_topos[j]
        bp = blueprint_from_flow_sample(
            topo, inf_flats[idx], inf_out, idx, page_id=f"sec_{j:02d}", page_number=2, total_pages=3
        )
        carrier = sample_carrier_identity(j)
        shipment = sample_synthetic_shipment(j, carrier, party_stress_mode=False)
        bundle = render_v8_page(bp, carrier, shipment, validate=True)
        blank_pdf = render_vector_document_pdf_bytes(
            build_packet_document_spec([bundle], f"sec_b_{j}", filled=False), validate=True
        )
        fill_pdf = render_vector_document_pdf_bytes(
            build_packet_document_spec([bundle], f"sec_f_{j}", filled=True), validate=True
        )
        ib, ifill = _rasterize_pdf_page(blank_pdf, dpi=150), _rasterize_pdf_page(fill_pdf, dpi=150)
        comb = Image.new(
            "RGB", (ib.width + ifill.width + 16, max(ib.height, ifill.height)), (235, 235, 235)
        )
        comb.paste(ib, (0, 0))
        comb.paste(ifill, (ib.width + 16, 0))
        comb.save(args.gallery_dir / f"sec_{j:02d}_{arm}.png")

    # Calibrated group-stratified 16-D pure geometry AUC (zero border-mask leakage!) AND 18-D AUC
    real_feats_16d = np.vstack(
        [
            extract_16d_geometry_features([leaf.box for leaf in r.leaves], r.aspect_ratio)
            for r in val_covers
        ]
    )
    synth_feats_16d = np.vstack([f[:16] for f in synth_feats_18d])
    unpaired_16d_geom_auc = evaluate_group_paired_auc(
        real_feats_16d,
        [r.isolation_group_id for r in val_covers],
        synth_feats_16d,
        paired=False,
    )
    real_feats_18d = np.vstack(
        [
            extract_18d_layout_features(
                [leaf.box for leaf in r.leaves],
                [
                    tuple(
                        bool(leaf.borders[s])
                        if leaf.v2_border_mask[s]
                        else (
                            bool(leaf.proposal_borders[s])
                            if leaf.proposal_borders[s] is not None
                            else None
                        )
                        for s in range(4)
                    )
                    for leaf in r.leaves
                ],
                r.aspect_ratio,
            )
            for r in val_covers
        ]
    )
    unpaired_18d_auc = evaluate_group_paired_auc(
        real_feats_18d,
        [r.isolation_group_id for r in val_covers],
        np.vstack(synth_feats_18d),
        paired=False,
    )

    gen_eval: dict[str, Any] = {
        "covers_tested": 78,
        "geometry_validation_failures": gen_geom_fails,
        "carrier_contradictions": gen_carrier_contra,
        "atomic_token_failures": gen_atomic_fails,
        "party_4_to_8_line_stress_fit_rate": round(
            stress_party_populated / max(1, stress_party_total), 4
        ),
        "party_4_to_8_line_stress_counts": f"{stress_party_populated}/{stress_party_total}",
        "unpaired_16d_geom_auc_vs_val_covers": unpaired_16d_geom_auc,
        "unpaired_18d_auc_vs_val_covers": unpaired_18d_auc,
        "gallery_dir": str(args.gallery_dir),
    }

    # Persist the 78 digital + photocopy rasters and expected traces for isolated PP-OCRv6.
    args.ocr_bundle_dir.mkdir(parents=True, exist_ok=True)
    trace_payload: list[list[dict[str, Any]]] = []
    for i, (im_d, im_p, trs) in enumerate(zip(dig_imgs, photo_imgs, cover_traces, strict=True)):
        im_d.save(args.ocr_bundle_dir / f"dig_{i:02d}.png")
        im_p.save(args.ocr_bundle_dir / f"photo_{i:02d}.png")
        trace_payload.append(
            [
                {
                    "region_id": tr.region_id,
                    "role": tr.role,
                    "expected_caption": tr.expected_caption,
                    "expected_value": tr.expected_value,
                    "rendered_lines": list(tr.rendered_lines),
                    "is_equipment_id": tr.is_equipment_id,
                    "is_bl_number": tr.is_bl_number,
                }
                for tr in trs
            ]
        )
    (args.ocr_bundle_dir / "traces.json").write_text(
        json.dumps(trace_payload, indent=2) + "\n", encoding="utf-8"
    )

    if not args.skip_ocr:
        print("[Stage 2 Gate 2] Running PP-OCRv6 on 78 generated covers (digital + photocopy)...")
        ocr = _init_ppocrv6()
        dig_texts = [_run_ppocr_text(ocr, im) for im in dig_imgs]
        photo_texts = [_run_ppocr_text(ocr, im) for im in photo_imgs]
        dig_m = score_ocr_survival_against_traces(dig_texts, cover_traces)
        photo_m = score_ocr_survival_against_traces(photo_texts, cover_traces)
        gen_eval["ppocrv6_digital"] = dig_m.to_dict()
        gen_eval["ppocrv6_photocopy"] = photo_m.to_dict()
        print(
            f"[Stage 2 PP-OCRv6 Digital] ord={dig_m.ordinary_rate:.4f} "
            f"bl={dig_m.bl_number_rate:.4f} eq={dig_m.equipment_id_rate:.4f} "
            f"cap={dig_m.caption_rate:.4f}"
        )
        print(
            f"[Stage 2 PP-OCRv6 Photocopy] ord={photo_m.ordinary_rate:.4f} "
            f"bl={photo_m.bl_number_rate:.4f} eq={photo_m.equipment_id_rate:.4f} "
            f"cap={photo_m.caption_rate:.4f}"
        )

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baselines_val_covers": {
            "equal_shares": eq_base,
            "conditional_median": cm_base,
        },
        "ablation_strict_covers": {
            "best_step": strict_summary["best_step"],
            "eval_3seed_val_covers": strict_eval_3seed,
        },
        "main_full_multipage": {
            "n_params": full_summary["n_params"],
            "best_step": full_summary["best_step"],
            "eval_3seed_val_covers": full_eval_covers_3seed,
            "eval_3seed_val_all_pages": full_eval_all_3seed,
        },
        "paired_crn_controls": crn_report,
        "generated_78_covers_gate2": gen_eval,
    }
    report_path = args.out_dir / "stage2_gate_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Stage 2 complete gate report to {report_path}")

    # Hard Exit Gate 2 Assertions!
    assert full_eval_covers_3seed["valid_rate"] == 1.0
    assert full_eval_covers_3seed["total_overlap_pairs_across_seeds"] == 0
    assert full_eval_covers_3seed["all_leaf_iou"] > cm_base["all_leaf_iou"], (
        f"Flow IoU {full_eval_covers_3seed['all_leaf_iou']} <= CM {cm_base['all_leaf_iou']}"
    )
    assert full_eval_covers_3seed["core3_iou"] > cm_base["core3_iou"], (
        f"Flow core3_iou {full_eval_covers_3seed['core3_iou']} <= CM {cm_base['core3_iou']}"
    )
    assert full_eval_covers_3seed["coord_l1"] < cm_base["coord_l1"], (
        f"Flow L1 {full_eval_covers_3seed['coord_l1']} >= CM {cm_base['coord_l1']}"
    )
    assert gen_geom_fails == 0
    assert gen_carrier_contra == 0
    assert crn_report["form_style_semi_to_full_vert_border"]["pct_right_direction"] >= 0.90
    if not args.skip_ocr:
        assert gen_eval["ppocrv6_digital"]["ordinary_rate"] >= 0.95
        assert gen_eval["ppocrv6_digital"]["bl_number_rate"] >= 0.95
        assert gen_eval["ppocrv6_digital"]["equipment_id_rate"] >= 0.98
        assert gen_eval["ppocrv6_photocopy"]["ordinary_rate"] >= 0.95
        assert gen_eval["ppocrv6_photocopy"]["bl_number_rate"] >= 0.95
        assert gen_eval["ppocrv6_photocopy"]["equipment_id_rate"] >= 0.98
    print("[ALL STAGE 2 HARD GATES PASSED!]")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[STAGE 2 GATE FAILURE] {exc}", file=sys.stderr)
        raise
