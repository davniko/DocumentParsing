"""Stage 2.3: 4-Arm Controlled Certification & Visual Gallery for Layer 2 Reverse-KIE Clerk.

Compares on identical blanks & shipments:
  - Arm 0: Historical `Clerk v5` (matched-supply reference from `layer1c_cert_150_v5`)
  - Arm 1: Upgraded `Empirical 2B ($0)` (`build_empirical_clerk_plan` -> `execute_clerk_plan`)
  - Arm 2: `Zero-Shot DeepSeek (high)` (`INITIAL_CLERK_INSTRUCTIONS` + self-repair -> `execute_clerk_plan`)
  - Arm 3: `DSPy-GEPA DeepSeek (high)` (`evolved_instructions` + self-repair -> `execute_clerk_plan`)

Two independent tracks:
  - `--track real`: Held-out unseen real blanks (`test_unseen_carriers`, N=40 distinct carrier groups)
  - `--track synthetic`: Fresh synthetic Flow V8.3 + Layer 1C blanks (N=48, zero real brands allowed!)
    + live GPU PP-OCRv6 + Gate-0 v4 + frozen `view.py` + side-by-side PNG comparison gallery!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import dspy
import numpy as np
from PIL import Image, ImageDraw

from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
    complete_r35_linguistics_batch,
)
from document_ocr.synthesis.flow_v8.clerk_v2.auditor import audit_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.dspy_clerk import (
    INITIAL_CLERK_INSTRUCTIONS,
    LAYER1C_RUNTIME_ADDENDUM,
    ReverseKIEClerkModule,
    build_clerk_gepa_metric,
    run_clerk_with_self_repair,
)
from document_ocr.synthesis.flow_v8.clerk_v2.empirical_clerk import (
    build_empirical_clerk_plan,
    sample_calibrated_persona,
)
from document_ocr.synthesis.flow_v8.clerk_v2.executor import execute_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.openrouter_engine import (
    DEFAULT_CLERK_MODEL,
    OpenRouterZeroRetentionEngine,
    SpendLedger,
)
from document_ocr.synthesis.flow_v8.clerk_v2.real_projector import BlankPageGeometry
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    BlankFormSummary,
    ClerkExecutionPlan,
    ClerkPersona,
)
from document_ocr.synthesis.flow_v8.clerk_v2.synthetic_adapter import (
    build_synthetic_blank_from_layer1c,
    build_synthetic_blank_from_packet,
)
from document_ocr.synthesis.vector_pdf.renderer import (
    normalize_target_winansi,
    render_vector_document_pdf_bytes,
)
from document_ocr.synthesis.vector_pdf.scan_profiles import apply_calibrated_scan_profile
from document_ocr.synthesis.vector_pdf.schema import ScanDegradationSpec
from scripts.clerk_v2_stage20_build_dataset import deserialize_blank_geom

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data/corpora/clerk_v2_reverse_kie_260"
DEFAULT_GEPA_JSON = REPO_ROOT / "artifacts/flow_v8/clerk_v2/gepa_compiled_clerk_v1.json"
DEFAULT_CERT_DIR = REPO_ROOT / "artifacts/flow_v8/clerk_v2/cert_stage23"
DEFAULT_BANK_PATH = REPO_ROOT / "artifacts/flow_v8/layer1c_stationery_bank_v1_certified.jsonl"
DEFAULT_LAYER1C_V2_BANK = REPO_ROOT / "artifacts/flow_v8/layer1c_stationery_bank_v2/revised.jsonl"
DEFAULT_LAYER1C_EVIDENCE = REPO_ROOT / "artifacts/flow_v8/r38_stage_ab_20261227/reference.npz"
DEFAULT_STAGE_B_DATASET = REPO_ROOT / "artifacts/flow_v8/dataset_r38_stage_b"
DEFAULT_TOPO_V83 = REPO_ROOT / "artifacts/flow_v8/stage1_topo_lm_v8_3/best_topo_lm.pt"
DEFAULT_FLOW_V83 = REPO_ROOT / "artifacts/flow_v8/stage2_flow_dit_v8_3/best_flow_full_multipage.pt"


def _rasterize_doc(
    doc_id: str,
    pdf_bytes: bytes,
    png_dir: Path,
    *,
    scan_profile: str,
    seed: int,
    dpi: int = 200,
) -> list[dict[str, Any]]:
    import pypdfium2 as pdfium

    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_doc = pdfium.PdfDocument(pdf_bytes)
    scale = dpi / 72.0
    infos: list[dict[str, Any]] = []
    try:
        for p_idx in range(len(pdf_doc)):
            page = pdf_doc[p_idx]
            try:
                pil_raw = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                page.close()
            img, _ = apply_calibrated_scan_profile(
                pil_raw,
                ScanDegradationSpec(profile=scan_profile, dpi=dpi, seed=seed + p_idx * 97),  # type: ignore[arg-type]
            )
            out_png = png_dir / f"{doc_id}_p{p_idx}.png"
            img.save(out_png, format="PNG")
            infos.append(
                {
                    "page_index": p_idx,
                    "png_path": str(out_png),
                    "png_sha256": hashlib.sha256(out_png.read_bytes()).hexdigest(),
                    "width": img.width,
                    "height": img.height,
                    "scan_profile": scan_profile,
                }
            )
    finally:
        pdf_doc.close()
    return infos


def _run_arms_on_cases(
    cases: list[dict[str, Any]],
    *,
    out_root: Path,
    gepa_instructions: str,
    allow_real_brands: bool,
    private_terms: set[str],
    budget_usd: float,
    workers: int,
    seed: int,
    save_gallery_dir: Path | None = None,
    selected_arms: tuple[str, ...] = ("empirical_2b", "zero_shot_deepseek", "gepa_deepseek"),
) -> dict[str, Any]:
    """Run Empirical 2B, Zero-Shot DeepSeek, and DSPy-GEPA DeepSeek across identical cases."""
    ledger = SpendLedger(budget_usd=budget_usd)
    engine = OpenRouterZeroRetentionEngine(
        reasoning_effort="high",
        reasoning_max_tokens=10000,
        default_max_tokens=24576,
        force_json_object_mode=False,
        ledger=ledger,
    )
    lm = dspy.LM(
        model=f"openrouter/{DEFAULT_CLERK_MODEL}",
        engine=engine,
        temperature=0.35,
        max_tokens=24576,
        cache=True,
    )

    zs_mod = ReverseKIEClerkModule(INITIAL_CLERK_INSTRUCTIONS)
    gepa_mod = ReverseKIEClerkModule(gepa_instructions)
    all_arms = [
        ("empirical_2b", None),
        ("zero_shot_deepseek", zs_mod),
        ("gepa_deepseek", gepa_mod),
    ]
    arm_specs = [(n, m) for n, m in all_arms if n in selected_arms]
    metric_fn = build_clerk_gepa_metric(allow_real_brands=allow_real_brands)
    scan_profiles = ["digital", "scan", "photocopy", "noisy_scan_fax"]
    scan_weights = [0.35, 0.35, 0.20, 0.10]

    arm_summaries: dict[str, Any] = {}
    gallery_p0_by_case: dict[str, dict[str, Path]] = {}

    # Optional matched Layer 1C Polished + Clerk v5 control arm on the EXACT same blanks & shipments!
    if "layer1c_clerk_v5" in selected_arms and any(c.get("layer1c_filled_doc") is not None for c in cases):
        t0_v5 = time.perf_counter()
        v5_dir = out_root / "layer1c_clerk_v5"
        v5_png = v5_dir / "png"
        v5_png.mkdir(parents=True, exist_ok=True)
        v5_manifest: list[dict[str, Any]] = []
        v5_1p = 0
        for idx, case in enumerate(cases):
            fdoc = case.get("layer1c_filled_doc")
            if fdoc is None:
                continue
            cid = str(case["case_id"])
            if len(fdoc.pages) == 1:
                v5_1p += 1
            pdf_bytes = render_vector_document_pdf_bytes(fdoc)
            rng_sc = random.Random(seed ^ (idx * 131))
            scan_prof = rng_sc.choices(scan_profiles, weights=scan_weights, k=1)[0]
            p_infos = _rasterize_doc(
                f"layer1c_clerk_v5_{cid}",
                pdf_bytes,
                v5_png,
                scan_profile=scan_prof,
                seed=case["seed"],
            )
            if save_gallery_dir is not None and idx < 12 and p_infos:
                gallery_p0_by_case.setdefault(cid, {})["layer1c_clerk_v5"] = Path(p_infos[0]["png_path"])
            if save_gallery_dir is not None and len(p_infos) >= 2:
                v5_rider_idx = next(
                    (
                        pi
                        for pi, pg in enumerate(fdoc.pages)
                        if pi > 0 and pg.page_role != "legal_terms"
                    ),
                    None,
                )
                if v5_rider_idx is not None and v5_rider_idx < len(p_infos):
                    r_dir = save_gallery_dir / "riders"
                    r_dir.mkdir(parents=True, exist_ok=True)
                    if len(list(r_dir.glob("layer1c_clerk_v5_*.png"))) < 8:
                        Image.open(p_infos[v5_rider_idx]["png_path"]).convert("RGB").save(
                            r_dir / f"layer1c_clerk_v5_{cid}_p{v5_rider_idx}.png",
                            format="PNG",
                        )
            v5_manifest.append(
                {
                    "documentId": f"layer1c_clerk_v5_{cid}",
                    "case_id": cid,
                    "audit_passed": True,
                    "rendered_pages": p_infos,
                    "target": case["r35_target"],
                }
            )
        (v5_dir / "generated_manifest.jsonl").write_text(
            "\n".join(json.dumps(m) for m in v5_manifest) + "\n",
            encoding="utf-8",
        )
        arm_summaries["layer1c_clerk_v5"] = {
            "n_cases": len(cases),
            "n_rendered": len(v5_manifest),
            "exec_1p_rate": round(v5_1p / max(1, len(v5_manifest)), 4),
            "elapsed_sec": round(time.perf_counter() - t0_v5, 1),
        }
        print(f"[CERT ARM layer1c_clerk_v5] {json.dumps(arm_summaries['layer1c_clerk_v5'])}", flush=True)

    try:
        dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
        for arm_name, mod in arm_specs:
            t0 = time.perf_counter()
            arm_dir = out_root / arm_name
            png_dir = arm_dir / "png"
            png_dir.mkdir(parents=True, exist_ok=True)
            cache_plans = arm_dir / "plans_cache.jsonl"
            arm_instr_str = (
                "empirical_2b"
                if mod is None
                else (INITIAL_CLERK_INSTRUCTIONS if arm_name == "zero_shot_deepseek" else gepa_instructions)
            )
            arm_instr_sha = hashlib.sha256(arm_instr_str.encode("utf-8")).hexdigest()[:16]
            cached: dict[str, dict[str, Any]] = {}
            if cache_plans.is_file():
                for ln in cache_plans.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        rec = json.loads(ln)
                        c_key_rec = str(rec.get("cache_key") or "")
                        if c_key_rec:
                            cached[c_key_rec] = rec

            def _case_cache_key(
                case: dict[str, Any],
                instr_sha: str = arm_instr_sha,
            ) -> str:
                payload = {
                    "case_id": str(case["case_id"]),
                    "instr_sha": instr_sha,
                    "allow_real_brands": bool(allow_real_brands),
                    "target": case["r35_target"],
                    "blank": case["blank_summary"].model_dump(mode="json"),
                    "persona": case["persona"].model_dump(mode="json"),
                }
                return hashlib.sha256(
                    json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()[:24]

            def _solve_one(
                case: dict[str, Any],
                arm: str = arm_name,
                module: Any = mod,
                cache_map: dict[str, dict[str, Any]] = cached,
            ) -> dict[str, Any]:
                cid = str(case["case_id"])
                ckey = _case_cache_key(case)
                if ckey in cache_map:
                    return cache_map[ckey]
                blank: BlankFormSummary = case["blank_summary"]
                persona: ClerkPersona = case["persona"]
                target: dict[str, Any] = case["r35_target"]
                if module is None:
                    plan = build_empirical_clerk_plan(blank, target, persona, seed=case["seed"])
                    rep = audit_clerk_plan(
                        plan,
                        blank,
                        target,
                        allow_real_brands=allow_real_brands,
                        private_terms=private_terms if not allow_real_brands else None,
                        persona=persona,
                    )
                    attempts = 1
                else:
                    plan, rep, attempts = run_clerk_with_self_repair(
                        module,
                        blank_form=blank,
                        persona=persona,
                        r35_target=target,
                        max_attempts=4,
                        allow_real_brands=allow_real_brands,
                        private_terms=private_terms if not allow_real_brands else None,
                    )
                gepa_sc = None
                if case.get("gold_plan") is not None:
                    ex = dspy.Example(
                        blank_form=blank,
                        persona=persona,
                        r35_target_json=json.dumps(target, separators=(",", ":")),
                        gold_plan=case["gold_plan"],
                        cover_geometry=case["cover_geometry"],
                        gold_n_pages=int(case.get("gold_n_pages") or 1),
                    ).with_inputs("blank_form", "persona", "r35_target_json")
                    gepa_sc = float(metric_fn(ex, dspy.Prediction(plan=plan)).score)
                return {
                    "case_id": cid,
                    "cache_key": ckey,
                    "plan": plan.model_dump(),
                    "audit_passed": rep.passed,
                    "fact_recall": rep.fact_recall,
                    "error_count": rep.error_count,
                    "warning_count": rep.warning_count,
                    "attempts": attempts,
                    "gepa_score": gepa_sc,
                }

            results_by_cid: dict[str, dict[str, Any]] = {}
            with cache_plans.open("a", encoding="utf-8") as cfh:
                max_w = 4 if mod is None else max(1, workers)
                with ThreadPoolExecutor(max_workers=max_w) as pool:
                    futs = {pool.submit(_solve_one, c): str(c["case_id"]) for c in cases}
                    for fut in as_completed(futs):
                        cid = futs[fut]
                        try:
                            rec = fut.result()
                            results_by_cid[cid] = rec
                            ckey_r = str(rec.get("cache_key") or "")
                            if ckey_r and ckey_r not in cached:
                                cfh.write(json.dumps(rec) + "\n")
                                cfh.flush()
                        except Exception as exc:
                            results_by_cid[cid] = {
                                "case_id": cid,
                                "plan": None,
                                "audit_passed": False,
                                "fact_recall": 0.0,
                                "error_count": 99,
                                "warning_count": 0,
                                "attempts": 4,
                                "gepa_score": 0.0,
                                "runtime_error": str(exc)[:240],
                            }

            # Render PDFs + PNGs + write generated_manifest.jsonl for live GPU PP-OCRv6
            manifest_rows: list[dict[str, Any]] = []
            n_1p = 0
            n_bp = 0
            for idx, case in enumerate(cases):
                cid = str(case["case_id"])
                rec = results_by_cid[cid]
                if not rec.get("plan"):
                    continue
                plan = ClerkExecutionPlan.model_validate(rec["plan"])
                geom: BlankPageGeometry = case["cover_geometry"]
                exec_res = execute_clerk_plan(
                    geom,
                    plan,
                    case["r35_target"],
                    document_id=f"{arm_name}_{cid}",
                    seed=case["seed"],
                    sanitize_non_winansi=allow_real_brands,
                )
                if exec_res.page_count == 1:
                    n_1p += 1
                if exec_res.bottom_pinned_placed > 0:
                    n_bp += 1
                pdf_bytes = render_vector_document_pdf_bytes(exec_res.doc_spec)
                rng_sc = random.Random(seed ^ (idx * 131))
                scan_prof = rng_sc.choices(scan_profiles, weights=scan_weights, k=1)[0]
                p_infos = _rasterize_doc(
                    f"{arm_name}_{cid}",
                    pdf_bytes,
                    png_dir,
                    scan_profile=scan_prof,
                    seed=case["seed"],
                )
                if save_gallery_dir is not None and idx < 12 and p_infos:
                    gallery_p0_by_case.setdefault(cid, {})[arm_name] = Path(p_infos[0]["png_path"])
                if save_gallery_dir is not None and len(p_infos) >= 2:
                    # Save up to 8 multi-page rider/manifest Page 2 PNGs per arm for direct visual inspection!
                    rider_idx = next(
                        (
                            pi
                            for pi, pg in enumerate(exec_res.doc_spec.pages)
                            if pi > 0 and pg.page_role != "legal_terms"
                        ),
                        None,
                    )
                    if rider_idx is not None and rider_idx < len(p_infos):
                        r_dir = save_gallery_dir / "riders"
                        r_dir.mkdir(parents=True, exist_ok=True)
                        existing_r = list(r_dir.glob(f"{arm_name}_*.png"))
                        if len(existing_r) < 8:
                            Image.open(p_infos[rider_idx]["png_path"]).convert("RGB").save(
                                r_dir / f"{arm_name}_{cid}_p{rider_idx}.png",
                                format="PNG",
                            )
                manifest_rows.append(
                    {
                        "documentId": f"{arm_name}_{cid}",
                        "case_id": cid,
                        "audit_passed": bool(rec.get("audit_passed", False)),
                        "rendered_pages": p_infos,
                        "target": case["r35_target"],
                    }
                )

            (arm_dir / "generated_manifest.jsonl").write_text(
                "\n".join(json.dumps(m) for m in manifest_rows) + "\n",
                encoding="utf-8",
            )
            vals = list(results_by_cid.values())
            gepa_scs = [v["gepa_score"] for v in vals if v.get("gepa_score") is not None]
            arm_summaries[arm_name] = {
                "n_cases": len(cases),
                "n_rendered": len(manifest_rows),
                "pre_render_audit_pass_rate": round(sum(1 for v in vals if v["audit_passed"]) / max(1, len(vals)), 4),
                "mean_fact_recall": round(sum(float(v["fact_recall"]) for v in vals) / max(1, len(vals)), 4),
                "mean_attempts": round(sum(int(v["attempts"]) for v in vals) / max(1, len(vals)), 2),
                "mean_gepa_score": round(sum(gepa_scs) / len(gepa_scs), 4) if gepa_scs else None,
                "exec_1p_rate": round(n_1p / max(1, len(manifest_rows)), 4),
                "exec_bottom_pinned_rate": round(n_bp / max(1, len(manifest_rows)), 4),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            print(f"[CERT ARM {arm_name}] {json.dumps(arm_summaries[arm_name])} spend={json.dumps(ledger.snapshot())}", flush=True)

        # Build side-by-side 3-arm comparison PNGs for synthetic visual audit!
        if save_gallery_dir is not None and gallery_p0_by_case:
            save_gallery_dir.mkdir(parents=True, exist_ok=True)
            for idx, (cid, arm_paths) in enumerate(sorted(gallery_p0_by_case.items())[:12]):
                imgs: list[tuple[str, Image.Image]] = []
                for aname in ("layer1c_clerk_v5", "empirical_2b", "zero_shot_deepseek", "gepa_deepseek"):
                    p = arm_paths.get(aname)
                    if p and p.is_file():
                        im = Image.open(p).convert("RGB")
                        im.thumbnail((900, 1300))
                        imgs.append((aname, im))
                if len(imgs) >= 2:
                    pad = 16
                    hdr_h = 36
                    tot_w = sum(im.width for _, im in imgs) + pad * (len(imgs) + 1)
                    max_h = max(im.height for _, im in imgs) + hdr_h + pad * 2
                    canvas = Image.new("RGB", (tot_w, max_h), (242, 242, 245))
                    draw = ImageDraw.Draw(canvas)
                    cx = pad
                    for aname, im in imgs:
                        draw.text((cx + 8, 10), f"{cid} :: {aname.upper()}", fill=(20, 20, 25))
                        canvas.paste(im, (cx, hdr_h))
                        cx += im.width + pad
                    canvas.save(save_gallery_dir / f"triptych_{idx:02d}_{cid}.png", format="PNG")
    finally:
        engine.close()

    return {"arms": arm_summaries, "spend": ledger.snapshot()}


def _build_synthetic_cases(
    n_docs: int,
    seed: int,
    *,
    layer1c_polished: bool = False,
    registry_path: Path | None = None,
    linguistics_model: str = DEFAULT_CLERK_MODEL,
    linguistics_reasoning: str = "medium",
    linguistics_cache: Path | None = None,
    linguistics_summary_path: Path | None = None,
    linguistics_concurrency: int = 16,
    linguistics_max_attempts: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Sample N fresh synthetic Flow V8.3 + Layer 1C blanks and R35 targets.

    When `linguistics_model` is enabled (not `"none"`), runs Layer 0 coupled LLM linguistic
    enrichment (`r35_llm_linguistics.complete_r35_linguistics_batch`) BEFORE Flow packet
    assembly and Layer 1C blank selection so enriched commercial goods descriptions, native
    party names/addresses/contacts, substantive marks, handling instructions, and branded
    carrier names flow identically into Layer 1C (`layer1c_clerk_v5`), `empirical_2b`, and
    `gepa_deepseek`.

    When `layer1c_polished=True`, uses the full Layer 1C Stage A/B polished blank pipeline
    (`dataset_r38_stage_b`, `layer1c_stationery_bank_v2/revised.jsonl`, `select_stationery_batch`
    with verified `reference.npz`, `clerk_fill_r35_packet(..., measured_print=True)` -> verbatim
    `blank_document_spec.pages[0]`, plus exact paired `layer1c_clerk_v5` filled control!).
    """
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
        load_carrier_phrase_bank,
        sample_r35_document_spec,
    )
    from document_ocr.synthesis.flow_v8.clerk import clerk_fill_r35_packet
    from document_ocr.synthesis.flow_v8.packets import (
        FlowV8PacketGenerator,
        build_packet_request_from_r35,
    )
    from document_ocr.synthesis.flow_v8.repro import resolve_pinned_flow_bundle
    from document_ocr.synthesis.flow_v8.stationery import (
        load_stationery_bank,
        sample_from_stationery_bank,
    )
    from document_ocr.synthesis.flow_v8.stationery_selector import select_stationery_batch

    if layer1c_polished:
        bundle = resolve_pinned_flow_bundle(
            bundle_version=None,
            topo_lm_path=DEFAULT_TOPO_V83,
            flow_dit_path=DEFAULT_FLOW_V83,
            dataset_dir=DEFAULT_STAGE_B_DATASET,
        )
        bank = load_stationery_bank(DEFAULT_LAYER1C_V2_BANK)
    else:
        bundle = resolve_pinned_flow_bundle(bundle_version="v8.3")
        bank = load_stationery_bank(DEFAULT_BANK_PATH) if DEFAULT_BANK_PATH.is_file() else None

    pb = load_carrier_phrase_bank()
    sampled: list[tuple[str, int, Any, dict[str, Any], dict[str, Any]]] = []
    for idx in range(int(n_docs * 1.25)):
        sd = seed + idx * 19
        did = f"syn23_{idx:03d}"
        cond, scen, rmeta = sample_r35_document_spec(seed=sd, phrase_bank=pb)
        sampled.append((did, sd, cond, scen, rmeta))

    ling_stats_dict: dict[str, Any] | None = None
    if linguistics_model and linguistics_model.strip().lower() not in ("none", "off", "disabled", "false"):
        ling_specs = [(sd, scen, rmeta) for (_did, sd, _cond, scen, rmeta) in sampled]
        enriched_scens, ling_stats = complete_r35_linguistics_batch(
            ling_specs,
            model=linguistics_model.strip(),
            reasoning_effort=linguistics_reasoning.strip(),
            concurrency=max(1, linguistics_concurrency),
            temperature=0.85,
            max_tokens=3600,
            max_attempts=max(1, linguistics_max_attempts),
            use_strict_schema=True,
            cache_path=linguistics_cache,
            summary_path=linguistics_summary_path,
        )
        ling_stats_dict = ling_stats.to_summary_dict()
        sampled = [
            (did, sd, cond, esc, rmeta)
            for (did, sd, cond, _old_sc, rmeta), esc in zip(sampled, enriched_scens, strict=True)
        ]
        print(f"[LAYER 0 LINGUISTICS] {json.dumps(ling_stats_dict)}", flush=True)

    pkt_gen = FlowV8PacketGenerator(
        bundle=bundle,
        device="cuda",
        load_compositional=True,
        snap_spines=True,
        use_physical_contract=True,
        fit_prior_from_train=True,
    )
    raw = []
    reqs = []
    for did, sd, cond, scen, rmeta in sampled:
        req = build_packet_request_from_r35(
            packet_id=did,
            condition=cond,
            target=scen["target"],
            render_options=scen["render_options"],
            render_meta=rmeta,
            seed=sd,
            mode_a_ratio=0.85,
        )
        raw.append((did, sd, scen, rmeta))
        reqs.append(req)

    pkts, _trace = pkt_gen.assemble_packets_with_trace(reqs, steps=24, batch_size=64, fail_on_exhaustion=False)

    chosen_profs: dict[str, Any] = {}
    if layer1c_polished:
        assert bank is not None
        reg_p = registry_path or (REPO_ROOT / "artifacts/flow_v8/clerk_v2/cert_l1c_issuers.sqlite3")
        if reg_p.exists():
            reg_p.unlink()
        valid_reqs = [
            (did, sd, pkt, str(scen["target"]["documentType"]))
            for (did, sd, scen, _rmeta), pkt in zip(raw, pkts, strict=True)
            if pkt is not None
        ]
        chosen_profs, _sel_receipt = select_stationery_batch(
            bank,
            evidence_path=DEFAULT_LAYER1C_EVIDENCE,
            registry_path=reg_p,
            requests=valid_reqs,
        )

    def _extra_rider_cb(pkt: Any, sd: int) -> Any:
        return pkt_gen.sample_extra_rider(packet=pkt, rider_role="continuation_rider", seed=sd, steps=24)

    cases: list[dict[str, Any]] = []
    for (did, sd, scen, rmeta), pkt in zip(raw, pkts, strict=True):
        if pkt is None or len(cases) >= n_docs:
            continue
        target = normalize_target_winansi(scen["target"])
        doc_type = str(target.get("documentType") or "BILL_OF_LADING")
        if layer1c_polished:
            stat_prof = chosen_profs[did]
            try:
                l1c_bundle = clerk_fill_r35_packet(
                    pkt,
                    scen["target"],
                    scen["render_options"],
                    rmeta,
                    document_id=f"layer1c_clerk_v5_{did}",
                    seed=sd,
                    extra_rider_factory=_extra_rider_cb,
                    validate=True,
                    use_single_owner_strokes=True,
                    stationery_profile=stat_prof,
                    measured_print=True,
                )
            except Exception:
                continue
            blank_page = l1c_bundle.blank_document_spec.pages[0]
            l1c_legal_pages = tuple(
                pg for pg in l1c_bundle.blank_document_spec.pages[1:] if pg.page_role == "legal_terms"
            )
            l1c_rider_pages = tuple(
                (bp, bsp)
                for bp, bsp in zip(
                    l1c_bundle.packet.all_pages(),
                    l1c_bundle.blank_document_spec.pages,
                    strict=True,
                )
                if bp.page_role in ("continuation_rider", "hybrid_rider")
            )
            geom, summary = build_synthetic_blank_from_layer1c(
                pkt,
                blank_page,
                doc_type=doc_type,
                legal_pages=l1c_legal_pages,
                rider_pages=l1c_rider_pages,
            )
            filled_doc = l1c_bundle.document_spec
        else:
            stat_prof = (
                sample_from_stationery_bank(
                    bank,
                    sd,
                    carrier=pkt.carrier,
                    form_style=pkt.form_style,
                    is_sea_waybill=(doc_type == "SEA_WAYBILL"),
                )
                if bank is not None
                else None
            )
            geom, summary = build_synthetic_blank_from_packet(pkt, doc_type=doc_type, stationery=stat_prof)
            filled_doc = None

        persona = sample_calibrated_persona(
            target,
            seed=sd,
            has_freight_grid=(len(summary.freight_columns) >= 3),
        )
        cases.append(
            {
                "case_id": did,
                "seed": sd,
                "cover_geometry": geom,
                "blank_summary": summary,
                "persona": persona,
                "r35_target": target,
                "layer1c_filled_doc": filled_doc,
            }
        )
    return cases, ling_stats_dict


def _score_arms_after_ocr(out_root: Path, *, include_gate0: bool) -> dict[str, Any]:
    """Score live GPU PP-OCRv6 outputs for all arms via frozen `view.py` (and Gate-0 v4 on synthetic)."""
    sys.path.insert(0, "/mnt/c/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch")
    from certify_layer1c_full_audit import _cv_logreg_auc, _encode_view, _load_view_encoder, _rows

    real_149 = _rows(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl") + _rows(
        REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl"
    )
    v5_rows = _rows(REPO_ROOT / "artifacts/flow_v8/layer1c_cert_150_v5/flow_v8_r35_train.jsonl")
    tk, cfg, ss = _load_view_encoder()
    enc_r149 = _encode_view(real_149, tk, cfg, ss)
    enc_v5 = _encode_view(v5_rows, tk, cfg, ss)

    arms_data: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    for arm_name in ("layer1c_clerk_v5", "empirical_2b", "zero_shot_deepseek", "gepa_deepseek"):
        ocr_p = out_root / arm_name / "raw_ocr_pages.jsonl"
        man_p = out_root / arm_name / "generated_manifest.jsonl"
        if not ocr_p.is_file():
            continue
        targets_by_did = {
            str(r["documentId"]): r.get("target") or {}
            for r in _rows(man_p)
        } if man_p.is_file() else {}
        by_did: dict[str, list[dict[str, Any]]] = {}
        for row in _rows(ocr_p):
            by_did.setdefault(str(row["doc_id"]), []).append(row["page"])
        recs = []
        for did, pgs in sorted(by_did.items()):
            pgs.sort(key=lambda p: int(p["index"]))
            recs.append({"documentId": did, "pages": pgs, "target": targets_by_did.get(did, {})})
        if recs:
            arms_data[arm_name] = (recs, _encode_view(recs, tk, cfg, ss))

    if not arms_data:
        raise FileNotFoundError(f"No raw_ocr_pages.jsonl found under {out_root}")

    n_supply = min(min(len(v[0]) for v in arms_data.values()), len(v5_rows))
    slices = {
        "cover_geom": slice(0, 416),
        "cover_pos": slice(0, 128),
        "cover_wh": slice(128, 416),
        "cover_order": slice(416, 620),
        "cover_shape": slice(620, 1004),
    }

    def _matched_cov(ref_m: np.ndarray, cand_m: np.ndarray) -> float:
        xx = ref_m.astype(np.float64)
        xx /= np.maximum(1e-9, np.linalg.norm(xx, axis=1, keepdims=True))
        cut = np.partition(xx @ xx.T, -4, axis=1)[:, -4]
        cc = cand_m.astype(np.float64)
        cc /= np.maximum(1e-9, np.linalg.norm(cc, axis=1, keepdims=True))
        sim = xx @ cc.T
        rng_m = np.random.default_rng(20261227)
        k = min(n_supply, len(cc))
        return round(
            100.0 * float(np.mean([(sim[:, rng_m.choice(len(cc), k, replace=False)] > cut[:, None]).any(axis=1).mean() for _ in range(100)])),
            2,
        )

    def _sp_auc(ref_m: np.ndarray, cand_m: np.ndarray) -> float:
        x0 = ref_m.astype(np.float64)
        x1 = cand_m.astype(np.float64)
        x0 /= np.maximum(1e-9, np.linalg.norm(x0, axis=1, keepdims=True))
        x1 /= np.maximum(1e-9, np.linalg.norm(x1, axis=1, keepdims=True))
        if len(x1) > n_supply:
            x1 = x1[np.random.default_rng(20261227).choice(len(x1), n_supply, replace=False)]
        X = np.vstack([x0, x1])
        y = np.concatenate([np.zeros(len(x0), dtype=int), np.ones(len(x1), dtype=int)])
        auc, _ = _cv_logreg_auc(X, y, reg_c=2.0)
        return round(float(auc), 4)

    def _diag_recs(recs: list[dict[str, Any]], enc: dict[str, Any]) -> dict[str, Any]:
        p = (enc["cover"].astype(np.float64) ** 2) * 2.0
        h12 = p[:, 128:272].mean(axis=0).reshape(12, 12).sum(axis=0)
        n_1p = sum(1 for r in recs if len(r["pages"]) == 1)
        n_no = 0
        rls = []
        for r in recs:
            txt = " ".join(str(x.get("text") or "") for pg in r["pages"] for x in (pg.get("regions") or []))
            if re.search(r"\bNO\.:", txt, re.I):
                n_no += 1
            p0 = r["pages"][0]
            pw = max(1.0, float(p0.get("width") or 1.0))
            ph = max(1.0, float(p0.get("height") or 1.0))
            rc = lc = 0
            for reg in p0.get("regions") or []:
                x0, y0, x1, y1 = [float(v) for v in reg["box"]]
                if max(x1, y1) > 1.5:
                    x0 /= pw
                    x1 /= pw
                    y0 /= ph
                    y1 /= ph
                if 0.12 <= 0.5 * (y0 + y1) <= 0.44:
                    if 0.5 * (x0 + x1) >= 0.50:
                        rc += len(str(reg.get("text") or ""))
                    else:
                        lc += len(str(reg.get("text") or ""))
            if lc > 20:
                rls.append(rc / lc)
        gate0_rate = None
        gate0_top_fails: list[tuple[str, int]] = []
        if include_gate0:
            from collections import Counter

            from document_ocr.synthesis.flow_v8.evidence_gate import audit_r35_post_ocr_evidence

            g_ok = 0
            fail_cnt: Counter[str] = Counter()
            for r in recs:
                tgt = r.get("target")
                if tgt:
                    fails = audit_r35_post_ocr_evidence(tgt, r["pages"])
                    if not fails:
                        g_ok += 1
                    else:
                        for fcode in fails:
                            fail_cnt[fcode.split(":")[0]] += 1
            gate0_rate = round(g_ok / max(1, len(recs)), 4)
            gate0_top_fails = fail_cnt.most_common(6)

        return {
            "n_docs": len(recs),
            "1p_rate": round(n_1p / max(1, len(recs)), 3),
            "no_dot_colon_rate": round(n_no / max(1, len(recs)), 3),
            "upper_RL_median": round(float(np.median(rls)) if rls else 0.0, 3),
            "h02": round(float(h12[2]) * 100, 2),
            "h03": round(float(h12[3]) * 100, 2),
            "h04": round(float(h12[4]) * 100, 2),
            "gate0_pass_rate": gate0_rate,
            "gate0_top_fails": gate0_top_fails,
            "view_matched_pct": {sn: _matched_cov(enc_r149["cover"][:, sl], enc["cover"][:, sl]) for sn, sl in slices.items()},
            "cover_1436d_auc": _sp_auc(enc_r149["cover"], enc["cover"]),
        }

    report: dict[str, Any] = {
        "matched_supply_n": n_supply,
        "Real-149_heights": {
            "h02": round(float(((enc_r149["cover"].astype(np.float64) ** 2) * 2.0)[:, 128:272].mean(axis=0).reshape(12, 12).sum(axis=0)[2]) * 100, 2),
            "h03": round(float(((enc_r149["cover"].astype(np.float64) ** 2) * 2.0)[:, 128:272].mean(axis=0).reshape(12, 12).sum(axis=0)[3]) * 100, 2),
            "h04": round(float(((enc_r149["cover"].astype(np.float64) ** 2) * 2.0)[:, 128:272].mean(axis=0).reshape(12, 12).sum(axis=0)[4]) * 100, 2),
        },
        "arms": {
            "clerk_v5_reference": _diag_recs(v5_rows, enc_v5),
        },
    }
    for aname, (recs, enc) in arms_data.items():
        report["arms"][aname] = _diag_recs(recs, enc)

    (out_root / "stage23_view_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== STAGE 2.3 4-ARM CONTROLLED CERTIFICATION REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.3: 4-Arm Controlled Certification for Layer 2 Clerk")
    parser.add_argument("--mode", choices=("generate", "score"), required=True)
    parser.add_argument("--track", choices=("real", "synthetic"), required=True)
    parser.add_argument("--n-docs", type=int, default=40)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--gepa-json", type=Path, default=DEFAULT_GEPA_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CERT_DIR)
    parser.add_argument("--gallery-dir", type=Path, default=None)
    parser.add_argument("--budget-usd", type=float, default=1.10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--arms", type=str, default="empirical_2b,zero_shot_deepseek,gepa_deepseek")
    parser.add_argument("--layer1c-polished", action="store_true")
    parser.add_argument(
        "--linguistics-model",
        type=str,
        default=DEFAULT_CLERK_MODEL,
        help="OpenRouter model for Layer 0 coupled linguistic enrichment ('none' disables).",
    )
    parser.add_argument("--linguistics-reasoning", type=str, default="medium")
    parser.add_argument("--linguistics-cache", type=Path, default=None)
    parser.add_argument("--linguistics-concurrency", type=int, default=16)
    parser.add_argument("--linguistics-max-attempts", type=int, default=8)
    args = parser.parse_args()
    selected_arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())

    track_root = args.out_dir / args.track
    track_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "score":
        _score_arms_after_ocr(track_root, include_gate0=(args.track == "synthetic"))
        return

    gepa_data = json.loads(args.gepa_json.read_text(encoding="utf-8"))
    gepa_instr = str(gepa_data["evolved_instructions"])
    if args.layer1c_polished:
        gepa_instr = gepa_instr.rstrip() + "\n" + LAYER1C_RUNTIME_ADDENDUM.strip()
    fw_path = args.data_dir / "private_entity_firewall.json"
    private_terms = set(json.loads(fw_path.read_text(encoding="utf-8")).get("terms") or []) if fw_path.is_file() else set()

    if args.track == "real":
        ds_path = args.data_dir / "reverse_kie_dataset_260.jsonl"
        rows = [
            json.loads(ln)
            for ln in ds_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        test_rows = [
            r
            for r in rows
            if r["split"] == "test_unseen_carriers"
            and float((r.get("gold_vs_r35_audit") or {}).get("fact_recall") or 0.0) >= 0.85
        ][: args.n_docs]
        cases = [
            {
                "case_id": f"real_{i:03d}",
                "seed": args.seed + i * 29,
                "cover_geometry": deserialize_blank_geom(r["cover_geometry"]),
                "blank_summary": BlankFormSummary.model_validate(r["blank_summary"]),
                "persona": ClerkPersona.model_validate(r["inferred_persona"]),
                "r35_target": r["r35_target"],
                "gold_plan": ClerkExecutionPlan.model_validate(r["gold_plan"]),
                "gold_n_pages": int(r["n_pages"]),
            }
            for i, r in enumerate(test_rows)
        ]
        summary = _run_arms_on_cases(
            cases,
            out_root=track_root,
            gepa_instructions=gepa_instr,
            allow_real_brands=True,
            private_terms=private_terms,
            budget_usd=args.budget_usd,
            workers=args.workers,
            seed=args.seed,
            save_gallery_dir=None,
            selected_arms=selected_arms,
        )
    else:
        ling_cache = args.linguistics_cache or (track_root / "llm_linguistics_cache.jsonl")
        cases, ling_stats_dict = _build_synthetic_cases(
            args.n_docs,
            args.seed,
            layer1c_polished=args.layer1c_polished,
            registry_path=(track_root / "issuers.sqlite3"),
            linguistics_model=args.linguistics_model,
            linguistics_reasoning=args.linguistics_reasoning,
            linguistics_cache=ling_cache,
            linguistics_summary_path=(track_root / "llm_linguistics_summary.json"),
            linguistics_concurrency=args.linguistics_concurrency,
            linguistics_max_attempts=args.linguistics_max_attempts,
        )
        summary = _run_arms_on_cases(
            cases,
            out_root=track_root,
            gepa_instructions=gepa_instr,
            allow_real_brands=False,
            private_terms=private_terms,
            budget_usd=args.budget_usd,
            workers=args.workers,
            seed=args.seed,
            save_gallery_dir=args.gallery_dir,
            selected_arms=selected_arms,
        )
        summary["linguistics"] = ling_stats_dict

    (track_root / "stage23_generate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[STAGE 2.3 GENERATE {args.track} DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
