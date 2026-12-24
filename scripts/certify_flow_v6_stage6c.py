"""End-to-End 120-Doc Certification Gate for Flow v6 (Stages 6A -> 6B -> 6C -> Chromium -> PP-OCRv6).

Two clean phases matching our separate PyTorch vs. PaddleOCR environments:
  1. `--phase generate`: Sample `N` diverse R35 shipments -> Stage 6A Empirical Planner ->
     Stage 6B `FlowV6DiT` (24-step Heun RK2) -> Stage 6C Obedient HTML Renderer.
     Emits `batch_manifest.json` and `html/*.html`.
  2. `--phase ocr_and_audit`: Render all HTMLs via persistent headless Chromium CDP while
     evaluating `FLOW_V6_FIT_JS` directly on the print DOM -> measure exact PDF page
     overflow & DOM clip rates -> rasterize via `pypdfium2` with realistic DPI + digital /
     scan / photocopy profiles -> run pinned production GPU PP-OCRv6 -> save annotated PNG
     previews -> run Gate-0 (`audit_r35_verbatim_and_contradictions` + `Policy.CURRENT`)
     and Gate-1 (26-D + 174-D spatial realism discriminator vs real Val-60 + Ext-89 AND
     side-by-side vs Option B `train-1488`).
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
for p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_PLANNER = (
    REPO_ROOT / "artifacts" / "flow-v6-models" / "stage6a-empirical-v1" / "planner_6a.json"
)
DEFAULT_DIT_CKPT = (
    REPO_ROOT / "artifacts" / "flow-v6-models" / "stage6b-dit-v1" / "flow_v6_dit.pt"
)
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "flow-v6-stage6c-cert-120"


def run_phase_generate(
    *,
    out_dir: Path,
    n_docs: int,
    base_seed: int,
    planner_path: Path,
    dit_ckpt_path: Path,
    n_steps: int = 24,
    cfg_scale: float = 1.15,
    device: str = "auto",
) -> None:
    import torch

    from document_ocr.synthesis.direct_layout.html_realizer import load_carrier_phrase_bank
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
    from document_ocr.synthesis.flow_v6.flow_dit import (
        collate_flow_v6_pages,
        load_flow_v6_checkpoint,
        sample_flow_v6_heun,
    )
    from document_ocr.synthesis.flow_v6.planner_6a import EmpiricalPresentationPlanner6A
    from document_ocr.synthesis.flow_v6.renderer_6c import render_flow_v6_document_html
    from document_ocr.synthesis.flow_v6.schema import StyleContext
    from document_ocr.training.tasks import get_training_task

    t0 = time.perf_counter()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    print(f"[Flow v6 Cert Phase 1] device={dev} n_docs={n_docs} steps={n_steps} cfg={cfg_scale}")

    planner = EmpiricalPresentationPlanner6A.load_json(planner_path)
    model = load_flow_v6_checkpoint(dit_ckpt_path, device=dev)
    model.eval()
    pb = load_carrier_phrase_bank()
    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")

    html_dir = out_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    # Sample scenarios and Stage 6A plans
    planned_docs: list[dict[str, Any]] = []
    all_page_inputs: list[tuple[StyleContext, Any]] = []
    doc_page_slices: list[tuple[int, int]] = []
    scan_rng = random.Random(base_seed + 999)

    for idx in range(n_docs):
        doc_seed = base_seed + idx * 17
        cond, scenario, render_meta = sample_r35_document_spec(seed=doc_seed, phrase_bank=pb)
        target = r35_task.canonicalize(scenario["target"])

        raw_dt = str(target.get("documentType") or "BILL_OF_LADING")
        dt_map = {
            "BILL_OF_LADING": "BILL_OF_LADING",
            "SEA_WAYBILL": "SEA_WAYBILL",
            "HOUSE_BILL_OF_LADING": "HBL",
            "MASTER_BILL_OF_LADING": "MBL",
            "MULTIMODAL_TRANSPORT_DOCUMENT": "MULTIMODAL",
        }
        style = StyleContext(
            form_style=cond.form_style,
            carrier_tier=cond.carrier_tier,
            document_type=dt_map[raw_dt],
            negotiability=cond.negotiability,
            has_logo=bool((target.get("transport") or {}).get("carrierName")),
            has_stamp=bool(idx % 2 == 0),
        )
        plan = planner.plan_document(target=target, style=style, seed=doc_seed)
        start_p = len(all_page_inputs)
        for pg in plan.pages:
            all_page_inputs.append((plan.style, pg.to_placeholder_page_record()))
        end_p = len(all_page_inputs)
        doc_page_slices.append((start_p, end_p))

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
                "cond": cond,
                "target": target,
                "plan": plan,
                "render_meta": {
                    **render_meta,
                    "scan_profile": scan_profile,
                    "dpi": dpi,
                },
            }
        )

    # Batched Stage 6B FlowV6DiT Heun RK2 ODE sampling across all pages
    total_pages = len(all_page_inputs)
    print(f"[Flow v6 Cert Phase 1] Sampling {total_pages} pages across {n_docs} docs via FlowV6DiT...")
    all_g: list[np.ndarray] = []
    all_e: list[np.ndarray] = []
    bsz = 48
    for s in range(0, total_pages, bsz):
        chunk = all_page_inputs[s : s + bsz]
        batch = collate_flow_v6_pages(chunk).to(dev)
        g_out, e_out = sample_flow_v6_heun(
            model, batch, n_steps=n_steps, cfg_scale=cfg_scale, seed=base_seed + s
        )
        g_np = g_out.cpu().numpy()
        e_np = e_out.cpu().numpy()
        for bi, (_st, pg_rec) in enumerate(chunk):
            all_g.append(g_np[bi])
            all_e.append(e_np[bi, : len(pg_rec.elements)])

    # Stage 6C obedient HTML rendering
    manifest_docs: list[dict[str, Any]] = []
    style_counts = collections.Counter()
    ctr_mode_counts = collections.Counter()
    page_counts = collections.Counter()
    for doc_info, (s_p, e_p) in zip(planned_docs, doc_page_slices, strict=True):
        idx = doc_info["idx"]
        plan = doc_info["plan"]
        target = doc_info["target"]
        html_str, v6_meta = render_flow_v6_document_html(
            plan=plan,
            page_globals=all_g[s_p:e_p],
            page_elements=all_e[s_p:e_p],
            target=target,
            seed=doc_info["seed"],
        )
        doc_id = (
            f"V6_{idx + 1:04d}_{plan.style.form_style}_{v6_meta['theme_name']}_"
            f"{len(plan.pages)}p_{doc_info['render_meta']['scan_profile']}"
        )
        html_path = html_dir / f"{doc_id}.html"
        html_path.write_text(html_str, encoding="utf-8")
        style_counts[plan.style.form_style] += 1
        ctr_mode_counts[plan.container_presentation] += 1
        page_counts[len(plan.pages)] += 1
        manifest_docs.append(
            {
                "documentId": doc_id,
                "seed": doc_info["seed"],
                "html_rel": f"html/{doc_id}.html",
                "expected_pages": len(plan.pages),
                "target": target,
                "render_meta": {
                    **doc_info["render_meta"],
                    **v6_meta,
                },
            }
        )

    manifest = {
        "schema_version": 1,
        "engine": "flow_v6_stage6c",
        "n_docs": n_docs,
        "total_pages": total_pages,
        "base_seed": base_seed,
        "n_steps": n_steps,
        "cfg_scale": cfg_scale,
        "documents": manifest_docs,
    }
    (out_dir / "batch_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dt = time.perf_counter() - t0
    print(
        f"[Flow v6 Cert Phase 1 DONE in {dt:.1f}s] docs={n_docs} pages={total_pages} | "
        f"styles={dict(style_counts)} | ctr_modes={dict(ctr_mode_counts)} | pages={dict(sorted(page_counts.items()))}"
    )


def run_phase_ocr(
    *,
    out_dir: Path,
    device: str = "gpu:0",
    n_previews: int = 24,
) -> None:
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    if device.startswith("gpu:"):
        os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
        os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.05")
        os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
        os.environ.setdefault("FLAGS_fast_eager_deletion_mode", "1")
        os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "7500")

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
    from document_ocr.synthesis.flow_v6.bounds import FLOW_V6_AUTOFIT_JS, FLOW_V6_FIT_JS

    manifest = json.loads((out_dir / "batch_manifest.json").read_text(encoding="utf-8"))
    docs = manifest["documents"]
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "batch_records.jsonl"

    t0 = time.perf_counter()
    print(f"[Flow v6 Cert Phase 2] Chromium CDP + GPU PP-OCRv6 ({device}) on {len(docs)} docs...")

    fit_docs_clean = 0
    fit_boxes_checked = 0
    fit_boxes_failed = 0
    fit_fail_by_node: collections.Counter[str] = collections.Counter()
    pdf_overflow_docs = 0
    total_pages_ocr = 0
    records: list[dict[str, Any]] = []

    preview_stride = max(1, len(docs) // max(1, n_previews))
    backend = PaddleBackend(_build_paddle_settings(device=device, cpu_threads=4))
    with tempfile.TemporaryDirectory(prefix="v6_cert_cdp_") as tmp_s:
        tmp_dir = Path(tmp_s)
        cdp = _PersistentChromiumCDP(0, tmp_dir)
        try:
            for d_idx, doc in enumerate(docs):
                did = doc["documentId"]
                html_str = (out_dir / doc["html_rel"]).read_text(encoding="utf-8")
                pdf_path = tmp_dir / f"{did}.pdf"

                cdp.load_print_document(html_str)
                cdp.evaluate_print_layout(FLOW_V6_AUTOFIT_JS)
                fit_rep = cdp.evaluate_print_layout(FLOW_V6_FIT_JS)
                fit_boxes_checked += int(fit_rep["checked"])
                fit_boxes_failed += int(fit_rep["failed"])
                if int(fit_rep["failed"]) == 0:
                    fit_docs_clean += 1
                else:
                    for f_item in fit_rep.get("failures") or []:
                        key = f"{f_item.get('node', '')}:{f_item.get('col', '')}".rstrip(":")
                        fit_fail_by_node[key] += 1
                cdp.print_loaded_pdf(pdf_path)

                pdf = pdfium.PdfDocument(str(pdf_path))
                n_pdf_pages = len(pdf)
                if n_pdf_pages != int(doc["expected_pages"]):
                    pdf_overflow_docs += 1

                rmeta = doc["render_meta"]
                dpi = int(rmeta.get("dpi", 200))
                profile = str(rmeta.get("scan_profile", "digital"))
                scale = dpi / 72.0
                save_prev = (d_idx % preview_stride == 0) and (d_idx // preview_stride < n_previews)

                pages_out: list[dict[str, Any]] = []
                try:
                    for p_i in range(n_pdf_pages):
                        pil_img = pdf[p_i].render(scale=scale).to_pil().convert("RGB")
                        pil_img = _apply_scan_profile(
                            pil_img, profile=profile, seed=int(doc["seed"]) + p_i * 31
                        )
                        img_p = tmp_dir / f"{did}_p{p_i}.png"
                        pil_img.save(img_p, format="PNG", compress_level=1)
                        raster_sha = sha256_file(img_p)

                        it = iter(backend.engine.predict_iter(str(img_p)))
                        res_obj = next(it, None)
                        if res_obj is None or "error" in res_obj:
                            raise RuntimeError(f"PP-OCRv6 failed on {did} p{p_i}: {res_obj}")
                        native = res_obj.json["res"]
                        coord_arr = res_obj["doc_preprocessor_res"]["output_img"]
                        h_img, w_img = coord_arr.shape[:2]
                        res = normalize_result(native, w_img, h_img)
                        page_dict, _obs = lineage.observe_page(res, p_i, raster_sha)
                        pages_out.append(page_dict)
                        total_pages_ocr += 1
                        if save_prev and p_i < 2:
                            _draw_overlay(
                                img_p, page_dict["regions"], preview_dir / f"{did}_p{p_i}_ocr.png"
                            )
                        img_p.unlink(missing_ok=True)
                finally:
                    pdf.close()
                    pdf_path.unlink(missing_ok=True)

                rec = {
                    "documentId": did,
                    "pages": pages_out,
                    "target": doc["target"],
                    "render_meta": {
                        **rmeta,
                        "dom_fit_checked": int(fit_rep["checked"]),
                        "dom_fit_failed": int(fit_rep["failed"]),
                        "pdf_pages": n_pdf_pages,
                    },
                }
                records.append(rec)
                if (d_idx + 1) % 20 == 0 or (d_idx + 1) == len(docs):
                    el = time.perf_counter() - t0
                    print(
                        f"  [{d_idx + 1:3d}/{len(docs)}] pages={total_pages_ocr} "
                        f"dom_clean={fit_docs_clean}/{d_idx + 1} "
                        f"pdf_ovf={pdf_overflow_docs} | {el:.1f}s ({el / max(1, total_pages_ocr):.3f}s/pg)",
                        flush=True,
                    )
        finally:
            cdp.close()
            backend.close()

    with records_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fit_summary = {
        "n_docs": len(records),
        "total_pages_ocr": total_pages_ocr,
        "pdf_overflow_docs": pdf_overflow_docs,
        "dom_fit_clean_docs": fit_docs_clean,
        "dom_fit_clean_pct": round(100.0 * fit_docs_clean / max(1, len(records)), 2),
        "dom_boxes_checked": fit_boxes_checked,
        "dom_boxes_failed": fit_boxes_failed,
        "dom_box_clip_pct": round(100.0 * fit_boxes_failed / max(1, fit_boxes_checked), 2),
        "top_dom_clip_nodes": dict(fit_fail_by_node.most_common(12)),
    }
    (out_dir / "ocr_fit_summary.json").write_text(json.dumps(fit_summary, indent=2), encoding="utf-8")
    print(f"[Flow v6 Cert Phase 2 OCR DONE in {time.perf_counter() - t0:.1f}s]")
    print(json.dumps(fit_summary, indent=2))


def run_phase_audit(*, out_dir: Path) -> None:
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

    records = [
        json.loads(line)
        for line in (out_dir / "batch_records.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    fit_summary = json.loads((out_dir / "ocr_fit_summary.json").read_text(encoding="utf-8"))

    # --- Gate-0 Audit (Verbatim Leaf Survival + Policy.CURRENT) ---
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    gate0_clean = 0
    verbatim_clean = 0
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
            shard_name="flow_v6_cert120",
            r35_task=task,
            policy=Policy.CURRENT,
            provenance="flow_v6_stage6c_cert",
        )
        if clean_rec is not None:
            gate0_clean += 1
        else:
            policy_rejects[str(rsn)] += 1

    # --- Gate-1 Spatial Discriminator & Diversity vs Real-149 (and Option B control!) ---
    val60 = [
        json.loads(line)
        for line in (
            REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl"
        ).open(encoding="utf-8")
        if line.strip()
    ]
    ext89 = [
        json.loads(line)
        for line in (
            REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl"
        ).open(encoding="utf-8")
        if line.strip()
    ]
    real_149 = val60 + ext89
    gate1_v6 = run_gate1_discriminator_and_novelty(
        real_records=real_149,
        candidate_records=records,
        seed=3401,
    )

    optb_path = REPO_ROOT / "artifacts/r37-option-b-v51-gate-1500/train-1488.jsonl"
    gate1_optb: dict[str, Any] | None = None
    if optb_path.exists():
        optb_all = [json.loads(line) for line in optb_path.open(encoding="utf-8") if line.strip()]
        rng_ctrl = random.Random(3401)
        optb_sample = rng_ctrl.sample(optb_all, k=min(len(records), len(optb_all)))
        gate1_optb = run_gate1_discriminator_and_novelty(
            real_records=real_149,
            candidate_records=optb_sample,
            seed=3401,
        )

    report = {
        "n_docs": len(records),
        "total_pages_ocr": fit_summary["total_pages_ocr"],
        "physical_fit": {
            k: v for k, v in fit_summary.items() if k not in ("n_docs", "total_pages_ocr")
        },
        "gate0": {
            "verbatim_clean_docs": verbatim_clean,
            "verbatim_clean_pct": round(100.0 * verbatim_clean / max(1, len(records)), 2),
            "policy_current_clean_docs": gate0_clean,
            "policy_current_clean_pct": round(100.0 * gate0_clean / max(1, len(records)), 2),
            "top_policy_rejects": dict(policy_rejects.most_common(15)),
            "top_verbatim_fails": dict(verbatim_fails.most_common(15)),
        },
        "gate1_flow_v6_vs_real149": gate1_v6,
        "gate1_option_b_ctrl_vs_real149": gate1_optb,
    }
    rep_path = out_dir / "certification_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 80)
    print(f"[Flow v6 Stage 6C 120-Doc Certification Report] -> {rep_path}")
    print("=" * 80)
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["generate", "ocr", "audit"], required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-docs", type=int, default=120)
    ap.add_argument("--base-seed", type=int, default=9600000)
    ap.add_argument("--planner", type=Path, default=DEFAULT_PLANNER)
    ap.add_argument("--dit-ckpt", type=Path, default=DEFAULT_DIT_CKPT)
    ap.add_argument("--n-steps", type=int, default=24)
    ap.add_argument("--cfg-scale", type=float, default=1.15)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--n-previews", type=int, default=24)
    args = ap.parse_args()

    if args.phase == "generate":
        run_phase_generate(
            out_dir=args.out_dir,
            n_docs=args.n_docs,
            base_seed=args.base_seed,
            planner_path=args.planner,
            dit_ckpt_path=args.dit_ckpt,
            n_steps=args.n_steps,
            cfg_scale=args.cfg_scale,
            device=args.device,
        )
    elif args.phase == "ocr":
        run_phase_ocr(
            out_dir=args.out_dir,
            device=args.device if args.device != "auto" else "gpu:0",
            n_previews=args.n_previews,
        )
    else:
        run_phase_audit(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
