"""Gate A (CPU Geometry/Novelty) & Gate B (120-Doc Chromium + PP-OCRv6) Certification for ClerkGPT.

Phases:
  1. `--phase gate_a`: Runs instant CPU geometry, completeness, diversity, and train-memorization
     audits comparing ClerkGPT on BOTH (A1) Held-Out Real Val Forms AND (A2) Flow v6.1 DiT Forms
     against Real-149 (`Val-60 + Ext-89`), sweeping decoding temperatures cleanly.
  2. `--phase generate`: Samples `N=120` paired R35 shipments (`base_seed=9850000`) through
     Stage 1 (Flow v6.1 DiT, 48 steps) -> Stage 2 (ClerkGPT) -> Stage 3 (Dumb Absolute-Canvas Realizer).
  3. `--phase ocr`: Renders via Chromium CDP + `CLERK_FREE_AUTOFIT_JS` -> `pypdfium2` -> scan profile -> GPU PP-OCRv6.
  4. `--phase audit`: Full Gate-0 (`Policy.CURRENT` + verbatim) & Gate-1 (`26-D`, `174-D`, `Footer`, `Div`) vs Real-149 & Option B.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def _fmt_date_style(iso_s: Any, style: str) -> str:
    from document_ocr.synthesis.flow_v6.clerk_canvas_renderer import _fmt_date

    return _fmt_date(iso_s, style)


def _is_v2_ckpt(ckpt_path: Path) -> bool:
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return str(ck.get("version", "")) == "clerk_gpt_v2"


def run_phase_gate_a(
    *,
    clerk_ckpt: Path,
    dit_ckpt: Path,
    out_dir: Path,
    n_docs: int = 120,
    seed: int = 3401,
) -> None:
    """Evaluate ClerkGPT v1/v2 on (A1) Held-Out Real Val Forms vs (A2) Flow v6.1 Forms (zero OCR)."""
    import torch

    from document_ocr.synthesis.direct_layout.realism_audit import extract_spatial_audit_features
    from document_ocr.synthesis.flow_v6.clerk_gpt_decode import (
        evaluate_gate_a_cpu,
        sample_clerk_pages_batched,
    )
    from document_ocr.synthesis.flow_v6.clerk_gpt_model import load_clerk_gpt_checkpoint
    from document_ocr.synthesis.flow_v6.clerk_gpt_schema import InventorySlot
    from document_ocr.synthesis.flow_v6.clerk_gpt_v2_decode import (
        evaluate_gate_a_v2,
        sample_clerk_v2_pages_batched,
    )
    from document_ocr.synthesis.flow_v6.clerk_gpt_v2_model import load_clerk_gpt_v2_checkpoint
    from document_ocr.synthesis.flow_v6.flow_dit_v61 import (
        collate_guillotine_pages,
        load_flow_v61_checkpoint,
        sample_flow_v61_heun,
    )
    from document_ocr.synthesis.flow_v6.guillotine_schema import GuillotineDocumentRecord

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from certify_flow_v61 import _apply_flow_outputs_to_page

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    is_v2 = _is_v2_ckpt(clerk_ckpt)
    clerk: Any = load_clerk_gpt_v2_checkpoint(clerk_ckpt, device=device) if is_v2 else load_clerk_gpt_checkpoint(clerk_ckpt, device=device)

    val_docs = [
        GuillotineDocumentRecord.from_dict(d)
        for d in _load_jsonl(REPO_ROOT / "artifacts/flow-v61-guillotine-data/flow_v61_val_docs.jsonl")
    ]
    val_pages_path = (
        REPO_ROOT / "artifacts/flow-v61-clerk-v2-data/clerk_gpt_v2_val_pages.jsonl"
        if is_v2
        else REPO_ROOT / "artifacts/flow-v61-clerk-data/clerk_gpt_val_pages.jsonl"
    )
    val_pages = _load_jsonl(val_pages_path)
    g_by_pdf = {d.pdf_id: d for d in val_docs}

    # Build paired real Val Form + Inventory inputs
    real_items: list[tuple[Any, Any, list[InventorySlot]]] = []
    for rec in val_pages:
        if rec["page_index"] != 0:
            continue
        gd = g_by_pdf.get(rec["pdf_id"])
        if gd is None:
            continue
        inv = [
            InventorySlot(
                slot_idx=int(s["slot_idx"]),
                atom_type=str(s["atom_type"]),
                instance_idx=int(s["instance_idx"]),
                total_chars=int(s["total_chars"]),
                digit_frac=float(s["digit_frac"]),
                est_width_norm=float(s["est_width_norm"]),
                est_lines=int(s["est_lines"]),
                required=bool(s.get("required", 1)),
            )
            for s in rec["inventory"]
        ]
        real_items.append((gd.pages[0], gd.style, inv))
        if len(real_items) >= n_docs:
            break

    # Generate matched Flow v6.1 DiT Blank Forms (48 steps, cfg=1.15) on the EXACT SAME val topologies
    dit = load_flow_v61_checkpoint(dit_ckpt, device=device)
    dit.eval()
    flow_items: list[tuple[Any, Any, list[InventorySlot]]] = []
    for s in range(0, len(real_items), 48):
        chunk = real_items[s : s + 48]
        fb = collate_guillotine_pages([(st, pg) for pg, st, _ in chunk]).to(device)
        g_out, x_out = sample_flow_v61_heun(dit, fb, n_steps=48, cfg_scale=1.15, seed=seed + s)
        g_np, x_np = g_out.cpu().numpy(), x_out.cpu().numpy()
        for bi, (pg, st, inv) in enumerate(chunk):
            f_pg = _apply_flow_outputs_to_page(pg, g_np[bi], x_np[bi, : len(pg.nodes)])
            flow_items.append((f_pg, st, inv))

    val60 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl")
    ext89 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl")
    real149 = val60 + ext89

    # Train fingerprint matrix for memorization audit
    pw, ph = 1654, 2339
    train_seq_path = (
        REPO_ROOT / "artifacts/flow-v61-clerk-v2-data/clerk_atom_sequences_v2_train.jsonl"
        if is_v2
        else REPO_ROOT / "artifacts/flow-v61-clerk-data/clerk_atom_sequences_train.jsonl"
    )
    train_fps_l = []
    for cd in _load_jsonl(train_seq_path):
        if not cd.get("pages"):
            continue
        regs = [
            {"text": "A" * max(1, int(ev.get("chars") or 8)), "box": [ev["box"][0] * pw, ev["box"][1] * ph, ev["box"][2] * pw, ev["box"][3] * ph]}
            for ev in cd["pages"][0].get("events") or []
        ]
        if regs:
            _, fp = extract_spatial_audit_features({"pages": [{"width": pw, "height": ph, "regions": regs}], "target": {}})
            train_fps_l.append(fp)
    train_fps = np.vstack(train_fps_l)

    report: dict[str, Any] = {"ckpt": str(clerk_ckpt), "is_v2": is_v2, "results": {}}
    print(f"\n=== GATE A CPU AUDIT ({'v2' if is_v2 else 'v1'} {clerk_ckpt.name}, N={len(real_items)}) ===")
    for arm_name, items in [("A1_RealValForms", real_items), ("A2_FlowV61Forms", flow_items)]:
        for tl, tc, pt in [(1.00, 0.95, 1.0), (0.90, 0.85, 1.0), (0.85, 0.80, 1.0)]:
            tag = f"{arm_name}_tl{tl}_tc{tc}_pt{pt}"
            t0 = time.perf_counter()
            gen_pages = []
            for s in range(0, len(items), 32):
                if is_v2:
                    gen_pages.extend(
                        sample_clerk_v2_pages_batched(
                            clerk,
                            items[s : s + 32],
                            temp_layer=tl,
                            temp_coord=tc,
                            top_p=0.92,
                            prior_temp=pt,
                            enforce_completeness=True,
                            enforce_same_row_x_order=True,
                            evict_colliding_filler=False,
                            structured_target_layout=False,
                            seed=seed + s,
                        )
                    )
                else:
                    gen_pages.extend(
                        sample_clerk_pages_batched(
                            clerk,
                            items[s : s + 32],
                            temp_layer=tl,
                            temp_coord=tc,
                            top_p=0.92,
                            prior_temp=pt,
                            enforce_completeness=True,
                            seed=seed + s,
                        )
                    )
            res = (
                evaluate_gate_a_v2(gen_pages=gen_pages, real149_records=real149, train_fp_matrix=train_fps, seed=seed)
                if is_v2
                else evaluate_gate_a_cpu(gen_pages=gen_pages, real149_records=real149, train_fp_matrix=train_fps, seed=seed)
            )
            res["decode_sec"] = round(time.perf_counter() - t0, 2)
            report["results"][tag] = res
            col_s = f" | Col={100.0 * res['collision']['colliding_line_rate']:4.1f}%" if "collision" in res else ""
            print(
                f"  {tag:36s} | 21D={res['pure_geom_21d_auc']:.4f} | 174D={res['layout_fp_174d_auc']:.4f} "
                f"| Ftr={res['footer_only_auc']:.4f} | Div={res['within_diversity']:.4f} "
                f"| P0={res['p0_regions_mean']:5.1f}{col_s} | Comp={res['slot_completeness_pct']:5.1f}% "
                f"| Dist={res.get('pct_distinct_from_train_lt_085', 0):5.1f}% ({res['decode_sec']:.1f}s)"
            )
    (out_dir / "gate_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_phase_generate(
    *,
    clerk_ckpt: Path,
    dit_ckpt: Path,
    planner_path: Path,
    out_dir: Path,
    n_docs: int = 120,
    base_seed: int = 9850000,
    temp_layer: float = 0.90,
    temp_coord: float = 0.85,
    prior_temp: float = 1.0,
    realistic_form_style: bool = False,
) -> None:
    """Generate `N` synthetic multi-page B/Ls via Flow v6.1 -> ClerkGPT v1/v2 -> Dumb Absolute-Canvas Realizer."""
    import torch

    from document_ocr.synthesis.direct_layout.html_realizer import load_carrier_phrase_bank
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
    from document_ocr.synthesis.flow_v6.clerk_free_canvas_realizer import (
        render_clerk_free_canvas_html,
    )
    from document_ocr.synthesis.flow_v6.clerk_gpt_decode import sample_clerk_pages_batched
    from document_ocr.synthesis.flow_v6.clerk_gpt_model import load_clerk_gpt_checkpoint
    from document_ocr.synthesis.flow_v6.clerk_gpt_schema import build_inventory_from_r35_target
    from document_ocr.synthesis.flow_v6.clerk_gpt_v2_decode import (
        compute_page_collision_stats,
        sample_clerk_v2_pages_batched,
    )
    from document_ocr.synthesis.flow_v6.clerk_gpt_v2_model import load_clerk_gpt_v2_checkpoint
    from document_ocr.synthesis.flow_v6.flow_dit_v61 import (
        collate_guillotine_pages,
        load_flow_v61_checkpoint,
        sample_flow_v61_heun,
    )
    from document_ocr.synthesis.flow_v6.planner_6a_v61 import (
        CompositionalGuillotinePlanner6A,
        PlannedGuillotineDocument,
    )
    from document_ocr.synthesis.flow_v6.schema import StyleContext
    from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile
    from document_ocr.training.tasks import get_training_task

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from certify_flow_v61 import _apply_flow_outputs_to_page

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    html_dir = out_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    planner = CompositionalGuillotinePlanner6A.load(planner_path)
    pb = load_carrier_phrase_bank()
    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    scan_rng = random.Random(base_seed + 999)
    dt_map = {
        "BILL_OF_LADING": "BILL_OF_LADING",
        "SEA_WAYBILL": "SEA_WAYBILL",
        "HOUSE_BILL_OF_LADING": "HBL",
        "MASTER_BILL_OF_LADING": "MBL",
        "MULTIMODAL_TRANSPORT_DOCUMENT": "MULTIMODAL",
    }

    planned_docs: list[dict[str, Any]] = []
    all_flow_inputs: list[tuple[StyleContext, Any]] = []
    doc_slices: list[tuple[int, int]] = []

    for idx in range(n_docs):
        doc_seed = base_seed + idx * 17
        cond, scenario, render_meta = sample_r35_document_spec(seed=doc_seed, phrase_bank=pb)
        target = r35_task.canonicalize(scenario["target"])
        raw_dt = str(target.get("documentType") or "BILL_OF_LADING")
        f_style = cond.form_style
        if realistic_form_style:
            f_style = random.Random(doc_seed + 777).choices(
                ["ruled_grid", "semi_ruled", "open_text"],
                weights=[0.85, 0.10, 0.05],
                k=1,
            )[0]
        style = StyleContext(
            form_style=f_style,
            carrier_tier=cond.carrier_tier,
            document_type=dt_map[raw_dt],
            negotiability=cond.negotiability,
            has_logo=bool((target.get("transport") or {}).get("carrierName")),
            has_stamp=bool(idx % 2 == 0),
        )
        plan = planner.plan_document(target=target, style=style, seed=doc_seed, compositional_prob=0.70)
        sp = len(all_flow_inputs)
        for pg in plan.pages:
            all_flow_inputs.append((plan.style, pg))
        ep = len(all_flow_inputs)
        doc_slices.append((sp, ep))
        scan_profile = scan_rng.choices(
            ["digital", "scan", "photocopy", "noisy_scan_fax"],
            weights=[0.50, 0.25, 0.15, 0.10],
            k=1,
        )[0]
        dpi = scan_rng.choice([175, 190, 200, 210]) if scan_profile != "digital" else 200
        planned_docs.append(
            {
                "idx": idx,
                "seed": doc_seed,
                "target": target,
                "plan": plan,
                "render_meta": {**render_meta, "scan_profile": scan_profile, "dpi": dpi},
            }
        )

    # Stage 1: Flow v6.1 DiT (48 steps, cfg=1.15)
    dit = load_flow_v61_checkpoint(dit_ckpt, device=device)
    dit.eval()
    flowed_pages: list[Any] = []
    for s in range(0, len(all_flow_inputs), 48):
        chunk = all_flow_inputs[s : s + 48]
        fb = collate_guillotine_pages(chunk).to(device)
        g_out, x_out = sample_flow_v61_heun(dit, fb, n_steps=48, cfg_scale=1.15, seed=base_seed + s)
        g_np, x_np = g_out.cpu().numpy(), x_out.cpu().numpy()
        for bi, (_st, pg_rec) in enumerate(chunk):
            flowed_pages.append(_apply_flow_outputs_to_page(pg_rec, g_np[bi], x_np[bi, : len(pg_rec.nodes)]))
    del dit
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Build Shipment Inventories per page (using DocSurfaceProfile per document)
    clerk_inputs: list[tuple[Any, StyleContext, list[Any]]] = []
    final_plans: list[PlannedGuillotineDocument] = []
    doc_surfs: list[DocSurfaceProfile] = []
    for dinfo, (sp, ep) in zip(planned_docs, doc_slices, strict=True):
        p_orig: PlannedGuillotineDocument = dinfo["plan"]
        f_plan = PlannedGuillotineDocument(
            style=p_orig.style,
            pages=tuple(flowed_pages[sp:ep]),
            container_presentation=p_orig.container_presentation,
            n_ctrs_on_p0=p_orig.n_ctrs_on_p0,
            has_legal_sheet=p_orig.has_legal_sheet,
            compositional_mix=p_orig.compositional_mix,
        )
        final_plans.append(f_plan)
        doc_rng = random.Random(dinfo["seed"])
        surf = DocSurfaceProfile.sample(doc_rng)
        doc_surfs.append(surf)
        date_style = doc_rng.choice(("iso", "dmy_slash", "dmy_dot", "d_mon_y", "mon_d_y", "d_mon_short"))
        tgt = dinfo["target"]
        all_ctrs = [c for c in (tgt.get("containerInformation") or []) if isinstance(c, dict)]
        rider_pgs = [pg.page_index for pg in f_plan.pages[1:] if pg.page_archetype in ("rider_table", "rider_inline")]
        n_p0 = len(all_ctrs) if not rider_pgs else min(len(all_ctrs), f_plan.n_ctrs_on_p0)
        p0_ctrs = all_ctrs[:n_p0]
        rem_ctrs = all_ctrs[n_p0:]
        for pg in f_plan.pages:
            if pg.page_index == 0:
                pg_ctrs = p0_ctrs
            elif pg.page_index in rider_pgs and rem_ctrs:
                rpos = rider_pgs.index(pg.page_index)
                per = (len(rem_ctrs) + len(rider_pgs) - 1) // len(rider_pgs)
                pg_ctrs = rem_ctrs[rpos * per : (rpos + 1) * per]
            else:
                pg_ctrs = []
            inv = build_inventory_from_r35_target(
                target=tgt,
                surf=surf,
                page_index=pg.page_index,
                page_archetype=pg.page_archetype,
                page_ctrs=pg_ctrs,
                date_fmt_fn=lambda iso, ds=date_style: _fmt_date_style(iso, ds),
                rng=doc_rng,
            )
            clerk_inputs.append((pg, f_plan.style, inv))

    # Stage 2: ClerkGPT v1/v2 batched line-level decoding
    is_v2 = _is_v2_ckpt(clerk_ckpt)
    clerk: Any = load_clerk_gpt_v2_checkpoint(clerk_ckpt, device=device) if is_v2 else load_clerk_gpt_checkpoint(clerk_ckpt, device=device)
    clerk_pages_all = []
    for s in range(0, len(clerk_inputs), 32):
        if is_v2:
            clerk_pages_all.extend(
                sample_clerk_v2_pages_batched(
                    clerk,
                    clerk_inputs[s : s + 32],
                    temp_layer=temp_layer,
                    temp_coord=temp_coord,
                    top_p=0.92,
                    prior_temp=prior_temp,
                    enforce_completeness=True,
                    enforce_same_row_x_order=True,
                    evict_colliding_filler=False,
                    structured_target_layout=True,
                    seed=base_seed + 500 + s,
                )
            )
        else:
            clerk_pages_all.extend(
                sample_clerk_pages_batched(
                    clerk,
                    clerk_inputs[s : s + 32],
                    temp_layer=temp_layer,
                    temp_coord=temp_coord,
                    top_p=0.92,
                    prior_temp=prior_temp,
                    enforce_completeness=True,
                    seed=base_seed + 500 + s,
                )
            )
    col_stats = compute_page_collision_stats(clerk_pages_all)
    print(
        f"[Stage 2 {'ClerkGPT v2' if is_v2 else 'ClerkGPT v1'}] pages={len(clerk_pages_all)} "
        f"| raw_collision_rate={100.0 * col_stats['colliding_line_rate']:.2f}% "
        f"({col_stats['colliding_pairs_per_page']:.2f} pairs/pg)",
        flush=True,
    )

    # Stage 3: Dumb Absolute-Canvas Realizer
    manifest_docs: list[dict[str, Any]] = []
    req_tot_all = req_hit_all = 0
    for dinfo, f_plan, (sp, ep) in zip(planned_docs, final_plans, doc_slices, strict=True):
        idx = dinfo["idx"]
        doc_c_pages = clerk_pages_all[sp:ep]
        for cp in doc_c_pages:
            req_tot_all += cp.required_slots_total
            req_hit_all += cp.required_slots_placed
        html_str, c_meta = render_clerk_free_canvas_html(
            plan=f_plan,
            clerk_pages=doc_c_pages,
            target=dinfo["target"],
            seed=dinfo["seed"],
            blank_only=False,
        )
        doc_id = f"CGPT_{idx + 1:04d}_{f_plan.style.form_style}_{len(f_plan.pages)}p_{dinfo['render_meta']['scan_profile']}"
        (html_dir / f"{doc_id}.html").write_text(html_str, encoding="utf-8")
        blank_rel: str | None = None
        if idx < 24:
            b_html, _ = render_clerk_free_canvas_html(
                plan=f_plan,
                clerk_pages=doc_c_pages,
                target=dinfo["target"],
                seed=dinfo["seed"],
                blank_only=True,
            )
            blank_rel = f"html/{doc_id}_blank.html"
            (out_dir / blank_rel).write_text(b_html, encoding="utf-8")
        manifest_docs.append(
            {
                "documentId": doc_id,
                "seed": dinfo["seed"],
                "html_rel": f"html/{doc_id}.html",
                "blank_html_rel": blank_rel,
                "expected_pages": len(f_plan.pages),
                "target": dinfo["target"],
                "render_meta": {**dinfo["render_meta"], **c_meta},
            }
        )

    (out_dir / "batch_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "engine": "flow_v61_clerk_gpt",
                "mode": "clerk_gpt",
                "n_docs": n_docs,
                "total_pages": len(clerk_pages_all),
                "base_seed": base_seed,
                "slot_completeness_pct": round(100.0 * req_hit_all / max(1, req_tot_all), 2),
                "documents": manifest_docs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[ClerkGPT Generate DONE in {time.perf_counter()-t0:.1f}s] docs={n_docs} pages={len(clerk_pages_all)} "
        f"| slot_completeness={100.0 * req_hit_all / max(1, req_tot_all):.2f}% -> {out_dir}"
    )


def run_phase_ocr(*, out_dir: Path, device: str = "gpu:0", n_previews: int = 16) -> None:
    """Render ClerkGPT Free-Canvas HTML -> Chromium PDF + CLERK_FREE_AUTOFIT_JS -> Scan -> GPU PP-OCRv6."""
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    if device.startswith("gpu:"):
        os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
        os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.05")
        os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
        os.environ.setdefault("FLAGS_fast_eager_deletion_mode", "1")
        os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "7500")

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import pypdfium2 as pdfium
    from run_pillar1_validation_batch import (
        _apply_scan_profile,
        _build_paddle_settings,
        _draw_overlay,
        _PersistentChromiumCDP,
    )

    from document_ocr.hashing import sha256_file
    from document_ocr.paddle_ocr.backend import PaddleBackend, normalize_result
    from document_ocr.synthesis.evidence import lineage
    from document_ocr.synthesis.flow_v6.clerk_autofit_js import CLERK_FREE_AUTOFIT_JS

    manifest = json.loads((out_dir / "batch_manifest.json").read_text(encoding="utf-8"))
    docs = manifest["documents"]
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "batch_records.jsonl"

    t0 = time.perf_counter()
    print(f"[ClerkGPT OCR] Chromium CDP + GPU PP-OCRv6 ({device}) on {len(docs)} docs...")
    pdf_overflow_docs = 0
    total_pages_ocr = 0
    total_expanded = total_scaled = 0
    backend = PaddleBackend(_build_paddle_settings(device=device, cpu_threads=4))

    with tempfile.TemporaryDirectory(prefix="clerk_gpt_ocr_") as td:
        tmp_dir = Path(td)
        cdp = _PersistentChromiumCDP(0, tmp_dir)
        try:
            with records_path.open("w", encoding="utf-8") as rec_fh:
                for idx, doc in enumerate(docs):
                    doc_id = doc["documentId"]
                    html_str = (out_dir / doc["html_rel"]).read_text(encoding="utf-8")
                    pdf_path = tmp_dir / f"{doc_id}.pdf"
                    cdp.load_print_document(html_str)
                    fit_stat = cdp.evaluate_print_layout(CLERK_FREE_AUTOFIT_JS) or {}
                    total_expanded += int(fit_stat.get("expanded", 0))
                    total_scaled += int(fit_stat.get("scaled", 0))
                    cdp.print_loaded_pdf(pdf_path)

                    pdf_doc = pdfium.PdfDocument(str(pdf_path))
                    try:
                        n_pdf = len(pdf_doc)
                        if n_pdf > int(doc["expected_pages"]):
                            pdf_overflow_docs += 1
                        ocr_pages = []
                        dpi = int(doc["render_meta"]["dpi"])
                        scan_profile = str(doc["render_meta"]["scan_profile"])
                        for pi in range(n_pdf):
                            pil = pdf_doc[pi].render(scale=dpi / 72.0).to_pil().convert("RGB")
                            pil = _apply_scan_profile(pil, profile=scan_profile, seed=int(doc["seed"]) + pi * 31)
                            img_p = tmp_dir / f"{doc_id}_p{pi}.png"
                            pil.save(img_p, format="PNG", compress_level=1)
                            raster_sha = sha256_file(img_p)

                            it = iter(backend.engine.predict_iter(str(img_p)))
                            res_obj = next(it, None)
                            if res_obj is None or "error" in res_obj:
                                raise RuntimeError(f"PP-OCRv6 failed on {doc_id} p{pi}: {res_obj}")
                            native = res_obj.json["res"]
                            coord_arr = res_obj["doc_preprocessor_res"]["output_img"]
                            h_img, w_img = coord_arr.shape[:2]
                            res = normalize_result(native, w_img, h_img)
                            pg_dict, _obs = lineage.observe_page(res, pi, raster_sha)
                            ocr_pages.append(pg_dict)
                            total_pages_ocr += 1
                            if idx < n_previews and pi < 2:
                                _draw_overlay(
                                    img_p,
                                    pg_dict["regions"],
                                    preview_dir / f"{doc_id}_p{pi}_ocr.png",
                                )
                            img_p.unlink(missing_ok=True)
                    finally:
                        pdf_doc.close()
                        pdf_path.unlink(missing_ok=True)

                    rec = {
                        "documentId": doc_id,
                        "sourceDocumentId": doc_id,
                        "target": doc["target"],
                        "pages": ocr_pages,
                        "metadata": {**doc["render_meta"]},
                    }
                    rec_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if (idx + 1) % 20 == 0 or idx + 1 == len(docs):
                        el = time.perf_counter() - t0
                        print(
                            f"  [{idx + 1:3d}/{len(docs)}] pages={total_pages_ocr} pdf_ovf={pdf_overflow_docs} "
                            f"exp={total_expanded} scl={total_scaled} | {el:.1f}s ({el/max(1,total_pages_ocr):.3f}s/pg)",
                            flush=True,
                        )
        finally:
            cdp.close()
            backend.close()

    fit_summary = {
        "n_docs": len(docs),
        "total_pages_ocr": total_pages_ocr,
        "pdf_overflow_docs": pdf_overflow_docs,
        "lines_right_expanded": total_expanded,
        "lines_font_scaled": total_scaled,
    }
    (out_dir / "ocr_fit_summary.json").write_text(json.dumps(fit_summary, indent=2), encoding="utf-8")
    print(f"[ClerkGPT OCR DONE in {time.perf_counter()-t0:.1f}s]\n{json.dumps(fit_summary, indent=2)}")


def run_phase_audit(*, out_dir: Path) -> None:
    """Run full Gate-0 (Policy.CURRENT + verbatim) & Gate-1 (26-D, 174-D, Footer, Div) vs Real-149 & Option B."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from build_r35_donor_free_dataset import _normalize_clean_r35_record
    from r37_acceptance import Policy

    from document_ocr.spatial_inputs.paddle import pages_from_record
    from document_ocr.synthesis.direct_layout.post_ocr_align import (
        audit_r35_verbatim_and_contradictions,
    )
    from document_ocr.synthesis.direct_layout.realism_audit import (
        run_gate1_discriminator_and_novelty,
    )
    from document_ocr.training.tasks import get_training_task

    records = _load_jsonl(out_dir / "batch_records.jsonl")
    fit_summary = json.loads((out_dir / "ocr_fit_summary.json").read_text(encoding="utf-8"))
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")

    gate0_clean = verbatim_clean = 0
    policy_rejects: collections.Counter[str] = collections.Counter()
    verbatim_fails: collections.Counter[str] = collections.Counter()

    for rec in records:
        pages_obj = pages_from_record(rec)
        v_fails = audit_r35_verbatim_and_contradictions(rec["target"], pages_obj)
        if not v_fails:
            verbatim_clean += 1
        else:
            for vf in v_fails:
                verbatim_fails[vf.split("[")[0]] += 1
        clean_rec, rsn = _normalize_clean_r35_record(
            rec,
            split="train",
            shard_name="flow_v61_clerk_gpt",
            r35_task=task,
            policy=Policy.CURRENT,
            provenance="flow_v61_clerk_gpt_cert",
        )
        if clean_rec is not None:
            gate0_clean += 1
        else:
            policy_rejects[str(rsn)] += 1

    val60 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl")
    ext89 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl")
    real149 = val60 + ext89
    g1_cgpt = run_gate1_discriminator_and_novelty(real_records=real149, candidate_records=records, seed=3401)

    optb_all = _load_jsonl(REPO_ROOT / "artifacts/r37-option-b-v51-gate-1500/train-1488.jsonl")
    optb_s = random.Random(3401).sample(optb_all, k=min(len(records), len(optb_all)))
    g1_optb = run_gate1_discriminator_and_novelty(real_records=real149, candidate_records=optb_s, seed=3401)

    report = {
        "n_docs": len(records),
        "avg_pages_per_doc": round(fit_summary["total_pages_ocr"] / max(1, len(records)), 3),
        "physical_fit": fit_summary,
        "gate0": {
            "verbatim_clean_docs": verbatim_clean,
            "verbatim_clean_pct": round(100.0 * verbatim_clean / max(1, len(records)), 2),
            "policy_current_clean_docs": gate0_clean,
            "policy_current_clean_pct": round(100.0 * gate0_clean / max(1, len(records)), 2),
            "top_policy_rejects": dict(policy_rejects.most_common(15)),
            "top_verbatim_fails": dict(verbatim_fails.most_common(15)),
        },
        "gate1_clerk_gpt_vs_real149": g1_cgpt,
        "gate1_option_b_ctrl_vs_real149": g1_optb,
    }
    (out_dir / "certification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["gate_a", "generate", "ocr", "audit"], required=True)
    ap.add_argument("--clerk-ckpt", type=Path, default=REPO_ROOT / "artifacts/flow-v61-models/clerk-gpt-v1/clerk_gpt_best_gate_a.pt")
    ap.add_argument("--dit-ckpt", type=Path, default=REPO_ROOT / "artifacts/flow-v61-models/stage6b-partition-dit-v2-1500ep/flow_v61_dit.pt")
    ap.add_argument("--planner", type=Path, default=REPO_ROOT / "artifacts/flow-v61-models/stage6a-compositional-v1/planner_6a_v61.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v61-clerk-gpt-cert-120")
    ap.add_argument("--n-docs", type=int, default=120)
    ap.add_argument("--base-seed", type=int, default=9850000)
    ap.add_argument("--temp-layer", type=float, default=0.85)
    ap.add_argument("--temp-coord", type=float, default=0.80)
    ap.add_argument("--prior-temp", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="gpu:0")
    ap.add_argument("--n-previews", type=int, default=16)
    ap.add_argument("--realistic-form-style", action="store_true")
    args = ap.parse_args()

    if args.phase == "gate_a":
        run_phase_gate_a(clerk_ckpt=args.clerk_ckpt, dit_ckpt=args.dit_ckpt, out_dir=args.out_dir, n_docs=args.n_docs)
    elif args.phase == "generate":
        run_phase_generate(
            clerk_ckpt=args.clerk_ckpt,
            dit_ckpt=args.dit_ckpt,
            planner_path=args.planner,
            out_dir=args.out_dir,
            n_docs=args.n_docs,
            base_seed=args.base_seed,
            temp_layer=args.temp_layer,
            temp_coord=args.temp_coord,
            prior_temp=args.prior_temp,
            realistic_form_style=args.realistic_form_style,
        )
    elif args.phase == "ocr":
        run_phase_ocr(out_dir=args.out_dir, device=args.device, n_previews=args.n_previews)
    elif args.phase == "audit":
        run_phase_audit(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
