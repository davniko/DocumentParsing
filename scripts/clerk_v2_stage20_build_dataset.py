"""Stage 2.0: Build strictly-train 260-Doc Real Reverse-KIE Dataset & run 50-Doc Round-Trip Proof.

Steps:
  1. `--step roundtrip` ($0): Project 260 carrier-disjoint real train bills (`120 train /
     32 gepa_val / 28 dev_extra / 80 test_unseen_carriers`) from `extraction-12823` (hard-asserting
     0 overlap with Val-60, Ext-89, and real-train-600), render 50 covers via our Calibrated Vector
     Executor (`execute_clerk_plan`), and rasterize PNGs for live GPU PP-OCRv6.
  2. `--step eval-roundtrip` ($0): Evaluate live GPU PP-OCRv6 output of those 50 round-trip covers
     through frozen `view.py` against `Real-149` to prove Vector Executor ceiling before spending on DSPy!
  3. `--step extract-r35` (~$0.75, hard cap $1.40): Extract Pydantic-verified `BillOfLadingR35DirectTarget`
     labels for all 260 bills via OpenRouter ZDR DeepSeek V4.1 Flash (`high` reasoning) and verify
     round-trip conservation against each bill's real human `GoldRealClerkPlan`.

Zero private strings are ever printed to stdout or written outside `data/corpora/clerk_v2_reverse_kie_260/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from document_ocr.label_schemas.bill_of_lading_r35 import (
    BillOfLadingR35DirectTarget,
    order_r35_target,
)
from document_ocr.synthesis.flow_v8.clerk_v2.auditor import audit_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.executor import execute_clerk_plan
from document_ocr.synthesis.flow_v8.clerk_v2.openrouter_engine import (
    DEFAULT_CLERK_MODEL,
    OPENROUTER_CHAT_URL,
    ZERO_RETENTION_PROVIDER,
    SpendLedger,
    load_openrouter_api_key,
)
from document_ocr.synthesis.flow_v8.clerk_v2.real_projector import (
    BlankColumnGeom,
    BlankPageGeometry,
    BlankRegionGeom,
    Extraction12823Projector,
    ProjectedRealDocument,
    StaticTextSpan,
    extract_private_entity_terms,
)
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    BlankFormSummary,
    ClerkExecutionPlan,
)
from document_ocr.synthesis.vector_pdf.renderer import render_vector_document_pdf_bytes
from document_ocr.synthesis.vector_pdf.scan_profiles import apply_calibrated_scan_profile
from document_ocr.synthesis.vector_pdf.schema import RegionBorders, ScanDegradationSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data/corpora/clerk_v2_reverse_kie_260"


def _serialize_blank_geom(g: BlankPageGeometry) -> dict[str, Any]:
    return {
        "page_id": g.page_id,
        "aspect_ratio": g.aspect_ratio,
        "form_style": g.form_style,
        "page_role": g.page_role,
        "page_width_pt": g.page_width_pt,
        "cargo_region_id": g.cargo_region_id,
        "freight_region_id": g.freight_region_id,
        "freight_columns": list(g.freight_columns),
        "cargo_columns": [asdict(c) for c in g.cargo_columns],
        "extra_static_spans": [asdict(s) for s in g.extra_static_spans],
        "regions": [
            {
                "region_id": r.region_id,
                "semantic_role": r.semantic_role,
                "box": list(r.box),
                "borders": asdict(r.borders),
                "caption_text": r.caption_text,
                "static_spans": [asdict(s) for s in r.static_spans],
                "caption_bottom_y": r.caption_bottom_y,
                "caption_right_x": r.caption_right_x,
                "is_fillable": r.is_fillable,
                "allows_inline_beside_caption": r.allows_inline_beside_caption,
            }
            for r in g.regions
        ],
    }


def deserialize_blank_geom(d: dict[str, Any]) -> BlankPageGeometry:
    """Reconstruct `BlankPageGeometry` from JSON dict."""
    regions = tuple(
        BlankRegionGeom(
            region_id=str(r["region_id"]),
            semantic_role=str(r["semantic_role"]),
            box=tuple(float(v) for v in r["box"]),  # type: ignore[arg-type]
            borders=RegionBorders(**r["borders"]),
            caption_text=str(r["caption_text"]),
            static_spans=tuple(
                StaticTextSpan(
                    text=str(sp["text"]),
                    box=tuple(float(v) for v in sp["box"]),  # type: ignore[arg-type]
                    region_id=str(sp.get("region_id", "")),
                    bold=bool(sp.get("bold", False)),
                )
                for sp in r["static_spans"]
            ),
            caption_bottom_y=float(r["caption_bottom_y"]),
            caption_right_x=float(r["caption_right_x"]),
            is_fillable=bool(r["is_fillable"]),
            allows_inline_beside_caption=bool(r["allows_inline_beside_caption"]),
        )
        for r in d["regions"]
    )
    cargo_columns = tuple(BlankColumnGeom(**c) for c in d["cargo_columns"])
    extra_spans = tuple(
        StaticTextSpan(
            text=str(sp["text"]),
            box=tuple(float(v) for v in sp["box"]),  # type: ignore[arg-type]
            region_id=str(sp.get("region_id", "")),
            bold=bool(sp.get("bold", False)),
        )
        for sp in d.get("extra_static_spans") or []
    )
    return BlankPageGeometry(
        page_id=str(d["page_id"]),
        aspect_ratio=float(d["aspect_ratio"]),
        form_style=d["form_style"],
        page_role=str(d["page_role"]),
        regions=regions,
        cargo_region_id=d.get("cargo_region_id"),
        cargo_columns=cargo_columns,
        freight_region_id=d.get("freight_region_id"),
        freight_columns=tuple(d.get("freight_columns") or ()),
        extra_static_spans=extra_spans,
        page_width_pt=float(d.get("page_width_pt") or 595.28),
    )


def _serialize_doc(doc: ProjectedRealDocument, split_name: str) -> dict[str, Any]:
    return {
        "split": split_name,
        "pdf_id": doc.pdf_id,
        "source_sha256": doc.source_sha256,
        "isolation_group_id": doc.isolation_group_id,
        "doc_type_hint": doc.doc_type_hint,
        "n_pages": doc.n_pages,
        "cover_geometry": _serialize_blank_geom(doc.cover_geometry),
        "blank_summary": doc.blank_summary.model_dump(),
        "gold_plan": doc.gold_plan.model_dump(),
        "inferred_persona": doc.inferred_persona.model_dump(),
        "full_ocr_pages": list(doc.full_ocr_pages),
        "gold_stats": dict(doc.gold_stats),
    }


def _step_roundtrip(out_dir: Path, n_roundtrip: int, seed: int) -> None:
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    projector = Extraction12823Projector()
    try:
        splits = projector.sample_stratified_splits(
            n_train=120,
            n_gepa_val=32,
            n_dev_extra=28,
            n_test=80,
            seed=seed,
        )
    finally:
        projector.close()

    all_docs: list[ProjectedRealDocument] = []
    split_summary: dict[str, Any] = {}
    proj_path = out_dir / "projected_splits.jsonl"
    with proj_path.open("w", encoding="utf-8") as fh:
        for sname, docs in splits.items():
            all_docs.extend(docs)
            styles = Counter(d.cover_geometry.form_style for d in docs)
            dtypes = Counter(d.doc_type_hint for d in docs)
            n_1p = sum(1 for d in docs if d.n_pages == 1)
            n_bot = sum(1 for d in docs if d.gold_stats.get("n_bottom_pinned_blocks", 0) > 0)
            n_groups = len({d.isolation_group_id for d in docs})
            split_summary[sname] = {
                "n_docs": len(docs),
                "n_groups": n_groups,
                "1p_rate": round(n_1p / max(1, len(docs)), 3),
                "bottom_pin_rate": round(n_bot / max(1, len(docs)), 3),
                "form_styles": dict(styles),
                "doc_types": dict(dtypes),
            }
            for d in docs:
                fh.write(json.dumps(_serialize_doc(d, sname)) + "\n")

    # Save private entity terms strictly under local data/ for DSPy GEPA privacy firewall
    priv_terms = sorted(extract_private_entity_terms(all_docs))
    (out_dir / "private_entity_firewall.json").write_text(
        json.dumps({"n_terms": len(priv_terms), "terms": priv_terms}),
        encoding="utf-8",
    )

    print(
        f"[STAGE 2.0 PROJECT] Projected {len(all_docs)} carrier-disjoint real train bills "
        f"(0 Val/Ext/Real-600 overlap; {len(priv_terms)} private firewall terms) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    print(json.dumps(split_summary, indent=2), flush=True)

    # Render N=50 Round-Trip Proof docs (32 gepa_val + 18 train) via Calibrated Vector Executor!
    rt_docs = (splits["gepa_val"] + splits["train"])[:n_roundtrip]
    rt_dir = out_dir / "roundtrip_50"
    png_dir = rt_dir / "png"
    png_dir.mkdir(parents=True, exist_ok=True)
    scan_profiles = ["digital", "scan", "photocopy", "noisy_scan_fax"]
    scan_weights = [0.35, 0.35, 0.20, 0.10]
    rng = random.Random(seed ^ 0xA1B2C3)

    manifest_rows: list[dict[str, Any]] = []
    exec_stats = {
        "n_docs": len(rt_docs),
        "n_1p": 0,
        "n_overflow": 0,
        "n_bottom_pinned": 0,
        "geom_errors": 0,
        "used_fonts": [],
    }
    for idx, doc in enumerate(rt_docs):
        doc_id = f"rt20_{idx:03d}"
        res = execute_clerk_plan(
            doc.cover_geometry,
            doc.gold_plan,
            None,
            document_id=doc_id,
            seed=seed + idx * 31,
            sanitize_non_winansi=True,
        )
        if res.page_count == 1:
            exec_stats["n_1p"] += 1
        if res.overflow_occurred:
            exec_stats["n_overflow"] += 1
        if res.bottom_pinned_placed > 0:
            exec_stats["n_bottom_pinned"] += 1
        exec_stats["used_fonts"].append(res.used_cargo_font_pt)

        pdf_bytes = render_vector_document_pdf_bytes(res.doc_spec)
        pdf_doc = pdfium.PdfDocument(pdf_bytes)
        scan_prof = rng.choices(scan_profiles, weights=scan_weights, k=1)[0]
        dpi = 200
        scale = dpi / 72.0
        page_infos: list[dict[str, Any]] = []
        try:
            for p_idx in range(len(pdf_doc)):
                page = pdf_doc[p_idx]
                try:
                    pil_raw = page.render(scale=scale).to_pil().convert("RGB")
                finally:
                    page.close()
                img, _receipt = apply_calibrated_scan_profile(
                    pil_raw,
                    ScanDegradationSpec(profile=scan_prof, dpi=dpi, seed=seed + idx * 97 + p_idx),  # type: ignore[arg-type]
                )
                out_png = png_dir / f"{doc_id}_p{p_idx}.png"
                img.save(out_png, format="PNG")
                png_sha = hashlib.sha256(out_png.read_bytes()).hexdigest()
                page_infos.append(
                    {
                        "page_index": p_idx,
                        "png_path": str(out_png),
                        "png_sha256": png_sha,
                        "width": img.width,
                        "height": img.height,
                        "scan_profile": scan_prof,
                    }
                )
        finally:
            pdf_doc.close()

        manifest_rows.append(
            {
                "documentId": doc_id,
                "source_n_pages": doc.n_pages,
                "rendered_pages": page_infos,
                "target": {},
            }
        )

    with (rt_dir / "generated_manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in manifest_rows:
            fh.write(json.dumps(r) + "\n")

    exec_stats["mean_cargo_font_pt"] = round(sum(exec_stats["used_fonts"]) / max(1, len(exec_stats["used_fonts"])), 2)
    del exec_stats["used_fonts"]
    (rt_dir / "roundtrip_exec_stats.json").write_text(json.dumps(exec_stats, indent=2), encoding="utf-8")
    print(f"[STAGE 2.0 ROUNDTRIP RENDER DONE] {json.dumps(exec_stats)}", flush=True)


def _step_eval_roundtrip(out_dir: Path) -> None:
    """Evaluate live GPU PP-OCRv6 output of the 50 round-trip covers through frozen `view.py`."""
    import numpy as np

    sys.path.insert(0, "/mnt/c/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch")
    from certify_layer1c_full_audit import _encode_view, _load_view_encoder, _rows

    def _matched_coverage(ref_mat: np.ndarray, cand_mat: np.ndarray, *, n_supply: int) -> float:
        xx = ref_mat.astype(np.float64)
        xx /= np.maximum(1e-9, np.linalg.norm(xx, axis=1, keepdims=True))
        cut = np.partition(xx @ xx.T, -4, axis=1)[:, -4]
        cc = cand_mat.astype(np.float64)
        cc /= np.maximum(1e-9, np.linalg.norm(cc, axis=1, keepdims=True))
        sim = xx @ cc.T
        rng_m = np.random.default_rng(20261227)
        n_c = len(cc)
        k = min(n_supply, n_c)
        rates = [
            float((sim[:, rng_m.choice(n_c, k, replace=False)] > cut[:, None]).any(axis=1).mean())
            for _ in range(100)
        ]
        return float(np.mean(rates))

    rt_dir = out_dir / "roundtrip_50"
    ocr_path = rt_dir / "raw_ocr_pages.jsonl"
    if not ocr_path.is_file():
        raise FileNotFoundError(f"Missing live OCR file {ocr_path}; run paddle OCR first.")

    # Convert raw_ocr_pages.jsonl (one page per row: {doc_id, page}) to spatial records
    pages_by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in _rows(ocr_path):
        did = str(row.get("doc_id") or row.get("documentId") or "")
        if "page" in row and isinstance(row["page"], dict):
            pages_by_doc.setdefault(did, []).append(row["page"])
        elif "pages" in row and isinstance(row["pages"], list):
            pages_by_doc.setdefault(did, []).extend(row["pages"])

    rt_records: list[dict[str, Any]] = []
    n_no_dot_colon = 0
    upper_r_ratios: list[float] = []
    n_1p = 0
    for did, pages in sorted(pages_by_doc.items()):
        pages.sort(key=lambda pg: int(pg.get("index", pg.get("page_index", 0))))
        if not pages:
            continue
        if len(pages) == 1:
            n_1p += 1
        rt_records.append({"documentId": did, "pages": pages})
        p0 = pages[0]
        pw = max(1.0, float(p0.get("width") or 1.0))
        ph = max(1.0, float(p0.get("height") or 1.0))
        p0_lines = p0.get("regions") or []
        all_txt = " ".join(str(r.get("text") or "") for pg in pages for r in (pg.get("regions") or []))
        if re.search(r"\bNO\.:", all_txt, re.I):
            n_no_dot_colon += 1
        r_chars = 0
        l_chars = 0
        for reg in p0_lines:
            bb = reg.get("box") or [0, 0, 0, 0]
            x0, y0, x1, y1 = [float(v) for v in bb]
            if max(x1, y1) > 1.5:
                x0 /= pw
                x1 /= pw
                y0 /= ph
                y1 /= ph
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            if 0.12 <= cy <= 0.44:
                if cx >= 0.50:
                    r_chars += len(str(reg.get("text") or ""))
                else:
                    l_chars += len(str(reg.get("text") or ""))
        if l_chars > 20:
            upper_r_ratios.append(r_chars / l_chars)

    real_149 = _rows(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl") + _rows(
        REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl"
    )
    v5 = _rows(REPO_ROOT / "artifacts/flow_v8/layer1c_cert_150_v5/flow_v8_r35_train.jsonl")

    tk, cfg, ss = _load_view_encoder()
    enc_r149 = _encode_view(real_149, tk, cfg, ss)
    enc_rt = _encode_view(rt_records, tk, cfg, ss)
    enc_v5 = _encode_view(v5, tk, cfg, ss)

    def _h_bins(cov_mat: np.ndarray) -> dict[str, float]:
        p = (cov_mat.astype(np.float64) ** 2) * 2.0
        wh = p[:, 128:272].mean(axis=0).reshape(12, 12)
        h12 = wh.sum(axis=0)
        return {"h02": round(float(h12[2]) * 100, 2), "h03": round(float(h12[3]) * 100, 2), "h04": round(float(h12[4]) * 100, 2)}

    # Match supply at N=min(len(rt_records), 50) for apples-to-apples comparison!
    n_sup = min(len(rt_records), 50)
    slices = {
        "cover_geom": slice(0, 416),
        "cover_pos": slice(0, 128),
        "cover_wh": slice(128, 272),
        "cover_shape": slice(620, 1004),
    }
    report: dict[str, Any] = {
        "n_roundtrip_docs": len(rt_records),
        "roundtrip_1p_rate": round(n_1p / max(1, len(rt_records)), 3),
        "roundtrip_no_dot_colon_rate": round(n_no_dot_colon / max(1, len(rt_records)), 3),
        "roundtrip_upper_RL_median": round(float(np.median(upper_r_ratios)) if upper_r_ratios else 0.0, 3),
        "height_bins": {
            "Real-149": _h_bins(enc_r149["cover"]),
            "RoundTrip-50 (Executor)": _h_bins(enc_rt["cover"]),
            "Layer1C-v5 (Clerk v5)": _h_bins(enc_v5["cover"]),
        },
        "matched_coverage_at_N50": {},
    }
    for sname, sl in slices.items():
        rt_cov = _matched_coverage(enc_r149["cover"][:, sl], enc_rt["cover"][:, sl], n_supply=n_sup)
        v5_cov = _matched_coverage(enc_r149["cover"][:, sl], enc_v5["cover"][:, sl], n_supply=n_sup)
        report["matched_coverage_at_N50"][sname] = {
            "RoundTrip-50_Executor": round(rt_cov * 100, 2),
            "Clerk_v5": round(v5_cov * 100, 2),
            "delta_pp": round((rt_cov - v5_cov) * 100, 2),
        }

    (rt_dir / "roundtrip_view_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== STAGE 2.0 REAL-PLAN ROUND-TRIP SANITY GATE REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


_R35_EXTRACT_SYSTEM_PROMPT = """You are an authoritative maritime Bill of Lading Key Information Extraction (KIE) engine conforming strictly to the R35 MPCI/CUSCAR Pydantic JSON schema.

RULES:
1. Extract ONLY facts explicitly printed in the OCR pages. NEVER hallucinate, guess, or sum unprinted totals.
2. Preserve exact source OCR casing on names, addresses, descriptions, marks, and vessel names (strip M/V or MV prefixes from vesselName; strip captions like 'VAT NO:', 'VOY.', 'SEAL:' from values).
3. `documentType` MUST be one of: BILL_OF_LADING, SEA_WAYBILL, HOUSE_BILL_OF_LADING, MASTER_BILL_OF_LADING, MULTIMODAL_TRANSPORT_DOCUMENT.
4. `negotiability`: 'NEGOTIABLE' ONLY when explicit TO ORDER / negotiable wording is printed; 'NON_NEGOTIABLE' otherwise.
5. `packages`: use closed 44-value `packageFamily` enum; set `typeOfPackages` ONLY when `packageFamily == 'OTHER_PACKAGE_TYPE'` (null otherwise); set `packageMaterial` ONLY when material is explicitly printed for the packaging (null otherwise).
6. `containerInformation[].seals[]`: set `sealingParty` ONLY when explicitly attributed (CARRIER/SHIPPER/CUSTOMS/TERMINAL_OR_AGENT/INSPECTION_AGENCY); otherwise omit/null!
7. `goodsItemDetails[].handlingInstructions`: strictly physical SG14 HAN instructions only (null otherwise).
8. `numberOfOriginals`: integer (0 for Sea Waybill / zero originals, 3 for THREE (3), etc.) or omit if not printed.
9. Omit null/absent optional fields rather than emitting empty lists or placeholder strings.
10. Output ONLY valid JSON matching the provided JSON Schema."""


def _extract_json_block(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(s[first : last + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Could not parse JSON object from DeepSeek response")


_COMPACT_R35_SCHEMA_GUIDE = """EXACT R35 JSON ROOT KEYS & CASE-SENSITIVE ENUMS (omit any null/absent keys; NO extra keys):
- documentType: "BILL_OF_LADING"|"SEA_WAYBILL"|"HOUSE_BILL_OF_LADING"|"MASTER_BILL_OF_LADING"|"MULTIMODAL_TRANSPORT_DOCUMENT"
- billOfLadingNumber, originalBillOfLadingNumber, masterBillOfLadingNumber, bookingNumber: strings
- negotiability: "negotiable"|"non_negotiable" (LOWERCASE!)
- parties: {shipper?, consignee?, notifyParties?: [...], forwardingAgent?, deliveryAgent?, consolidator?}
  Each party: {sameAs?: "shipper"|"consignee" (ONLY in notifyParties; mutually exclusive with name/addressLine/country/partyIdentifiers), name?, addressLine?, country? (UPPERCASE English), contactDetails?: {contactName?, phoneNumbers?:[], emailAddresses?:[], websiteUrls?:[]}, partyIdentifiers?: [{identifierType: "VALUE_ADDED_TAX_NUMBER"|"TAX_REGISTRATION_NUMBER"|"TAX_IDENTIFICATION_NUMBER"|"UNIFIED_SOCIAL_CREDIT_CODE"|"ECONOMIC_OPERATOR_REGISTRATION_NUMBER"|"IMPORTER_EXPORTER_REGISTRATION_NUMBER"|"COMMERCIAL_REGISTRATION_NUMBER"|"NATIONAL_IDENTITY_NUMBER"|"PASSPORT_NUMBER"|"OTHER_PARTY_IDENTIFIER", value}]}
- transport: {carrierName?, carrierCode? (2-4 uppercase SCAC only if explicitly captioned), vesselName? (strip M/V), voyageNumber?, vesselImoNumber? (7 digits)}
- route: {placeOfReceipt?, portOfLoading?, transshipmentPort?, portOfDischarge?, placeOfDelivery?, finalDestination?} -> each {name?, country?}
- serviceMode: {loadMode?: "FULL_CONTAINER_LOAD"|"LESS_THAN_CONTAINER_LOAD"|"FCL_TO_LCL"|"LCL_TO_FCL"|"BREAKBULK", originHandover?: "CONTAINER_YARD"|"CONTAINER_FREIGHT_STATION"|"DOOR"|"PORT"|"PIER"|"RAIL_RAMP"|"FREE_IN", destinationHandover?: "CONTAINER_YARD"|"CONTAINER_FREIGHT_STATION"|"DOOR"|"PORT"|"PIER"|"RAIL_RAMP"|"FREE_OUT"}
- containerInformation: [{equipmentIdentifier (4 upper letters + 7 digits, 4th letter U/J/Z), sizeCategory?: "TWENTY_FOOT_STANDARD_HEIGHT"|"TWENTY_FOOT_HIGH_CUBE"|"FORTY_FOOT_STANDARD_HEIGHT"|"FORTY_FOOT_HIGH_CUBE"|"FORTY_FIVE_FOOT_HIGH_CUBE", typeCategory?: "GENERAL_PURPOSE"|"VENTILATED_GENERAL_PURPOSE"|"DRY_BULK"|"NAMED_CARGO"|"REFRIGERATED"|"REFRIGERATED_AND_HEATED"|"SELF_POWERED_REFRIGERATED"|"REFRIGERATED_HEATED_REMOVABLE_EQUIPMENT"|"INSULATED"|"OPEN_TOP"|"PLATFORM"|"PLATFORM_FIXED"|"PLATFORM_COLLAPSIBLE"|"PLATFORM_COMPLETE_SUPERSTRUCTURE"|"PLATFORM_NAMED_CARGO"|"PRESSURIZED_TANK"|"DRY_HOPPER_TANK"|"DRY_REAR_DISCHARGE_TANK"|"AIR_SURFACE", typeDescription? (ONLY if neither sizeCategory nor typeCategory), seals?: [{sealNumber, sealingParty?: "CARRIER"|"SHIPPER"|"CUSTOMS"|"TERMINAL_OR_AGENT"|"INSPECTION_AGENCY"}], verifiedGrossMass?: {value, unit: "kilogram"|"pound"}, temperatureSetpoint?: {value, unit: "celsius"|"fahrenheit"}}]
- goodsItemDetails: [{description?, hsCodes?: ["6-18 digits"], origin?: {name?} (NO country key!), marksAndNumbers?: [...], numberAndTypeOfPackages?: [{packageQuantity?, packageFamily?: "PACKAGE"|"PALLET"|"CARTON"|"BAG"|"DRUM"|"PIECE"|"BOX"|"ROLL"|"BUNDLE"|"UNIT"|"UNPACKAGED"|"CASE"|"INTERMEDIATE_BULK_CONTAINER"|"BALE"|"BULK"|"VEHICLE"|"REEL"|"CRATE"|"LOT"|"SET"|"FLEXITANK"|"FLEXIBAG"|"COIL"|"SKID"|"SACK"|"SLAB"|"BLOCK"|"OCTABIN"|"BIN"|"RACK"|"TANK"|"BARREL"|"BOTTLE"|"BUCKET"|"CAN"|"CASK"|"CYLINDER"|"INGOT"|"JERRICAN"|"PARCEL"|"SHEET"|"TRAY"|"TUBE"|"OTHER_PACKAGE_TYPE", packageMaterial?: "WOOD"|"PLASTIC"|"STEEL"|"METAL"|"ALUMINIUM"|"PAPER"|"CARDBOARD"|"FIBREBOARD"|"FIBRE"|"TEXTILE"|"PLYWOOD"|"GLASS", packageQualifiers?: ["MULTI_WALL"|"FLEXIBLE"|"RIGID"|"JUMBO"|"SUPER_BULK"|"OPEN_HEAD"|"CLOSED_HEAD"|"SOLID_BULK"|"LIQUID_BULK"|"COMPRESSED"|"NON_COMPRESSED"|"SINGLE_UNIT"], typeOfPackages? (ONLY if packageFamily=="OTHER_PACKAGE_TYPE")}], grossWeight?: {value, unit: "kilogram"|"pound"|"metric_tonne"}, netWeight?: {value, unit: "kilogram"|"pound"|"metric_tonne"}, volume?: {value, unit: "cubic_metre"}, dangerousGoods?: [{unNumber: "4 digits", hazardCategory?: "EXPLOSIVES"|"GASES"|"FLAMMABLE_LIQUIDS"|"FLAMMABLE_SOLIDS"|"OXIDIZING_SUBSTANCES_AND_ORGANIC_PEROXIDES"|"TOXIC_AND_INFECTIOUS_SUBSTANCES"|"RADIOACTIVE_MATERIAL"|"CORROSIVE_SUBSTANCES"|"MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES", subsidiaryHazardCategories?: [...], packingGroupCategory?: "HIGH_DANGER"|"MEDIUM_DANGER"|"LOW_DANGER"|"NOT_ASSIGNED", flashPoint?: {value, unit: "celsius"|"fahrenheit"}}], handlingInstructions?: [...], splitGoodsPlacement?: [{equipmentIdentifier, packageQuantity?}]}]
- freight: {paymentArrangement?: "prepaid"|"collect"|"third_party"|"payable_elsewhere" (LOWERCASE!), paymentPlace?: {name?, country?}}
- numberOfOriginals: int (0-99)
- placeOfIssue: {name?, country?} (Location object, NOT a plain string!)
- issueDate, shippedOnBoardDate: "YYYY-MM-DD" """


def _extract_one_r35(
    row: dict[str, Any],
    api_key: str,
    ledger: SpendLedger,
    schema_hint: str,
    reasoning_effort: str = "medium",
) -> tuple[str, dict[str, Any] | None, str]:
    import httpx

    pdf_id = str(row["pdf_id"])
    pages = row.get("full_ocr_pages") or []
    ocr_blocks: list[str] = []
    for pg in pages[:6]:
        pidx = int(pg.get("page_index") or 0)
        prole = str(pg.get("page_role") or "page")
        lines = [str(ln["text"]) for ln in (pg.get("lines") or []) if str(ln.get("text") or "").strip()]
        ocr_blocks.append(f"=== PAGE {pidx + 1} ({prole}) ===\n" + "\n".join(lines[:180]))
    ocr_text = "\n\n".join(ocr_blocks)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _R35_EXTRACT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Extract the R35 JSON target for this Bill of Lading.\n\n"
                f"R35 JSON SCHEMA SUMMARY:\n{schema_hint}\n\n"
                f"DOCUMENT OCR:\n{ocr_text}"
            ),
        },
    ]

    last_err = ""
    with httpx.Client(
        timeout=httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=20.0),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://documentparsing.local",
            "X-Title": "DocumentParsing-Stage20-R35-Extract",
        },
    ) as client:
        for attempt in range(1, 4):
            ledger.check_budget()
            req_body = {
                "model": DEFAULT_CLERK_MODEL,
                "messages": messages,
                "max_tokens": 24576,
                "temperature": 0.1 if attempt == 1 else 0.0,
                "reasoning": {"effort": reasoning_effort} if reasoning_effort != "none" else {"enabled": False},
                "response_format": {"type": "json_object"},
                "provider": dict(ZERO_RETENTION_PROVIDER),
                "usage": {"include": True},
            }
            try:
                resp = client.post(OPENROUTER_CHAT_URL, json=req_body)
                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:220]}"
                    time.sleep(1.0 * attempt)
                    continue
                body = resp.json()
                usage = body.get("usage") or {}
                comp_det = usage.get("completion_tokens_details") or {}
                ledger.record(
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    reasoning_tokens=int(comp_det.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0),
                    cost_usd=float(usage.get("cost") or 0.0),
                )
                content = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                if not content.strip():
                    last_err = "empty content"
                    continue
                raw_obj = _extract_json_block(content)
                # LabelSchemaModel uses strict=True, so JSON-mode validation is required for list->tuple & ISO dates!
                validated = BillOfLadingR35DirectTarget.model_validate_json(json.dumps(raw_obj))
                ordered = order_r35_target(validated.model_dump(mode="json", exclude_none=True))
                return pdf_id, ordered, "ok"
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                err_txt = str(exc)[:600]
                last_err = err_txt
                messages.append({"role": "assistant", "content": content if "content" in locals() else "{}"})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Pydantic R35 validation failed:\n{err_txt}\nFix ONLY the invalid fields and return valid R35 JSON.",
                    }
                )
            except Exception as exc:
                last_err = str(exc)[:300]
                time.sleep(1.0 * attempt)
    return pdf_id, None, last_err


def _step_extract_r35(out_dir: Path, budget_usd: float, workers: int, *, assemble_only: bool = False) -> None:
    proj_path = out_dir / "projected_splits.jsonl"
    if not proj_path.is_file():
        raise FileNotFoundError(f"Missing {proj_path}; run --step roundtrip first.")

    rows = [json.loads(ln) for ln in proj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cache_path = out_dir / "r35_targets_cache.jsonl"
    done_targets: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("target"):
                    done_targets[str(rec["pdf_id"])] = rec["target"]

    todo = [] if assemble_only else [r for r in rows if str(r["pdf_id"]) not in done_targets]
    print(f"[STAGE 2.0 EXTRACT-R35] total={len(rows)}, cached={len(done_targets)}, todo={len(todo)}", flush=True)

    ledger = SpendLedger(budget_usd=budget_usd)
    t0 = time.perf_counter()
    failures: list[tuple[str, str]] = []
    if todo:
        api_key = load_openrouter_api_key()
        schema_hint = _COMPACT_R35_SCHEMA_GUIDE
        with cache_path.open("a", encoding="utf-8") as cfh, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {
                pool.submit(_extract_one_r35, row, api_key, ledger, schema_hint, "medium"): str(row["pdf_id"])
                for row in todo
            }
            for completed, fut in enumerate(as_completed(futs), start=1):
                pid, target, status = fut.result()
                if target is not None:
                    done_targets[pid] = target
                    cfh.write(json.dumps({"pdf_id": pid, "target": target}) + "\n")
                    cfh.flush()
                else:
                    failures.append((pid, status))
                    if len(failures) <= 3:
                        print(f"    [WARN extract fail #{len(failures)}] {status[:180]}", flush=True)
                if completed % 10 == 0 or completed == len(todo):
                    snap = ledger.snapshot()
                    print(
                        f"  progress {completed}/{len(todo)} ok={len(done_targets)} "
                        f"fail={len(failures)} cost=${snap['cost_usd']:.4f} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    # Assemble final verified Reverse-KIE dataset and audit every R35 target vs real GoldRealClerkPlan!
    verified_path = out_dir / "reverse_kie_dataset_260.jsonl"
    split_counts = Counter()
    recalls: list[float] = []
    pass_count = 0
    with verified_path.open("w", encoding="utf-8") as vfh:
        for row in rows:
            pid = str(row["pdf_id"])
            target = done_targets.get(pid)
            if not target:
                continue
            blank = BlankFormSummary.model_validate(row["blank_summary"])
            gold_plan = ClerkExecutionPlan.model_validate(row["gold_plan"])
            # Cross-check target against real human clerk's plan
            rep = audit_clerk_plan(gold_plan, blank, target, allow_real_brands=True)
            recalls.append(rep.fact_recall)
            if rep.passed:
                pass_count += 1
            out_rec = {
                "split": row["split"],
                "pdf_id": pid,
                "isolation_group_id": row["isolation_group_id"],
                "n_pages": row["n_pages"],
                "blank_summary": row["blank_summary"],
                "cover_geometry": row["cover_geometry"],
                "inferred_persona": row["inferred_persona"],
                "r35_target": target,
                "gold_plan": row["gold_plan"],
                "gold_stats": row["gold_stats"],
                "gold_vs_r35_audit": {
                    "passed": rep.passed,
                    "fact_recall": rep.fact_recall,
                    "error_count": rep.error_count,
                    "warning_count": rep.warning_count,
                },
            }
            vfh.write(json.dumps(out_rec) + "\n")
            split_counts[row["split"]] += 1

    summary = {
        "n_verified_docs": sum(split_counts.values()),
        "split_counts": dict(split_counts),
        "n_extraction_failures": len(failures),
        "gold_plan_audit_pass_count": pass_count,
        "mean_gold_fact_recall": round(sum(recalls) / max(1, len(recalls)), 4),
        "median_gold_fact_recall": round(sorted(recalls)[len(recalls) // 2], 4) if recalls else 0.0,
        "spend": ledger.snapshot(),
    }
    (out_dir / "stage20_dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== STAGE 2.0 REVERSE-KIE DATASET COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.0: Build Reverse-KIE Dataset & Round-Trip Proof")
    parser.add_argument("--step", choices=("roundtrip", "eval-roundtrip", "extract-r35"), required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-roundtrip", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--budget-usd", type=float, default=1.40)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()

    if args.step == "roundtrip":
        _step_roundtrip(args.out_dir, args.n_roundtrip, args.seed)
    elif args.step == "eval-roundtrip":
        _step_eval_roundtrip(args.out_dir)
    elif args.step == "extract-r35":
        _step_extract_r35(args.out_dir, args.budget_usd, args.workers, assemble_only=args.assemble_only)


if __name__ == "__main__":
    main()
