"""Per-Batch Quality & Distribution Audit for 100% Donor-Free R35 SFT Shards.

Audits completed shards (`<shard_dir>/batch_records.jsonl`) on CPU.
  1. Strict `BillOfLadingR35DirectTarget` Pydantic canonicalization + Paddle geometry validation.
  2. Assembly eligibility, leaf survival among rows reaching that check, and reasons.
  3. Gate-B forensic purity (brand, country, corridor, negotiability, rider B/L, collisions).
  4. Production import mix (UAE 60-70% commercial ports / Egypt 15-20% / Global Other 15-20%).
  5. Complete rare & core R35 feature floors (transshipment, DG + classes, reefer C/F, container
     counts 0/1/2-4/5-9/10+, unsealed, pound/MT, all 5 docTypes, booking==BL, parties,
     partyIdentifiers, sealingParty, marksAndNumbers, handlingInstructions, 3-axis packages,
     themes, pages 1-5).
  6. Filler-text entropy check & zero overlap against `validation-r35.jsonl`.
  7. Writes `<shard_dir>/batch_audit_report.json` and exits non-zero on hard gate violations.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from r37_acceptance import InvalidPages, Policy, assess_record, eligibility_receipt  # noqa: E402
from run_pillar1_validation_batch import _adapt_r35  # noqa: E402

from document_ocr.atomic import atomic_write_json  # noqa: E402
from document_ocr.hashing import sha256_bytes  # noqa: E402
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize  # noqa: E402
from document_ocr.synthesis.direct_layout.pretrain_validation import (  # noqa: E402
    run_forensic_purity_audit,
)
from document_ocr.training.tasks import get_training_task  # noqa: E402

DEFAULT_VAL_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-r35.jsonl"
)
DEFAULT_EXT_VAL_PATH = (
    REPO_ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1" / "validation-ext-r35.jsonl"
)
R35_TASK_NAME = "bill_of_lading_extraction_r35_reduced_direct"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def audit_shard(
    shard_dir: Path,
    *,
    val_path: Path = DEFAULT_VAL_PATH,
    extra_val_paths: list[Path] | None = None,
) -> dict[str, Any]:
    records_path = shard_dir / "batch_records.jsonl"
    if not records_path.is_file():
        raise FileNotFoundError(f"Shard records not found: {records_path}")

    r35_task = get_training_task(R35_TASK_NAME)
    raw_rows = _load_jsonl(records_path)
    val_paths = [val_path]
    if extra_val_paths is None:
        if DEFAULT_EXT_VAL_PATH.is_file() and val_path != DEFAULT_EXT_VAL_PATH:
            val_paths.append(DEFAULT_EXT_VAL_PATH)
    else:
        val_paths.extend(p for p in extra_val_paths if p != val_path)
    val_rows: list[dict[str, Any]] = []
    for vp in val_paths:
        val_rows.extend(_load_jsonl(vp))
    val_shas = {
        str(r.get("joinedRawTextSha256") or "") for r in val_rows if r.get("joinedRawTextSha256")
    }
    val_bls = {
        str((r.get("target") or {}).get("billOfLadingNumber") or "").strip().upper()
        for r in val_rows
        if (r.get("target") or {}).get("billOfLadingNumber")
    }

    schema_errors: list[str] = []
    paddle_errors: list[str] = []
    tot_leaves = 0
    passed_leaves = 0
    clean_rows: list[dict[str, Any]] = []
    miss_by_field: collections.Counter[str] = collections.Counter()
    miss_examples: list[dict[str, Any]] = []
    val_overlaps = 0
    confs_all: list[float] = []
    p0_reg_counts: list[int] = []

    decisions = []
    before_leaves = 0
    for rec in raw_rows:
        did = rec["documentId"]
        entry: dict[str, Any] = {"documentId": did}
        decisions.append(entry)
        try:
            decision = assess_record(rec, r35_task)
        except InvalidPages as exc:
            paddle_errors.append(f"{did}: {exc}")
            entry.update(error_type=type(exc).__name__, reason=str(exc))
            continue
        except ValidationError as exc:
            schema_errors.append(f"{did}: {exc}")
            entry.update(
                error_type=type(exc).__name__,
                errors=exc.errors(include_context=False, include_input=False, include_url=False),
            )
            continue
        outcome = decision.record
        leaves = decision.leaf_checks
        entry["eligibility"] = eligibility_receipt(outcome, decision.reason)
        sha = (
            outcome["joinedRawTextSha256"]
            if outcome
            else sha256_bytes(serialize(pages_from_record(rec), geometry="none").encode())
        )
        bl_u = str(rec["target"].get("billOfLadingNumber") or "").strip().upper()
        if sha in val_shas or (bl_u and bl_u in val_bls):
            val_overlaps += 1
        for pg in rec["pages"]:
            for rg in pg["regions"]:
                confs_all.append(float(rg["score"]))
        p0_reg_counts.append(len(rec["pages"][0]["regions"]))

        if leaves is not None:
            tot_leaves += leaves["total"]
            passed_leaves += leaves["passed"]
            misses = leaves["missed"]
        else:
            before_leaves += 1
            misses = [(decision.reason, "")]
        if outcome is not None:
            clean_rows.append(outcome)
        else:
            for field_p, _val in misses:
                miss_by_field[field_p.split("[")[0]] += 1
            if len(miss_examples) < 10:
                miss_examples.append(
                    {
                        "documentId": did,
                        "scan": (rec.get("render_meta") or {}).get("scan_profile"),
                        "dpi": (rec.get("render_meta") or {}).get("dpi"),
                        "missed": misses[:4],
                    }
                )

    # Gate-B Forensic Purity on the clean subset
    adapted_clean = [_adapt_r35(r) for r in clean_rows]
    gate_b = run_forensic_purity_audit(adapted_clean) if adapted_clean else {}

    # Distribution & Feature Audit on the clean subset
    n_raw = len(raw_rows)
    n_clean = len(clean_rows)
    dest_cc_cnt: collections.Counter[str] = collections.Counter()
    uae_ports: collections.Counter[str] = collections.Counter()
    oil_terminals = 0
    eg_oil_terminals = 0
    themes: collections.Counter[str] = collections.Counter()
    engines: collections.Counter[str] = collections.Counter()
    jinja_templates: collections.Counter[str] = collections.Counter()
    pages_cnt: collections.Counter[int] = collections.Counter()
    scans_cnt: collections.Counter[str] = collections.Counter()
    doc_types: collections.Counter[str] = collections.Counter()
    ctr_buckets: collections.Counter[str] = collections.Counter()
    ctr_types: collections.Counter[str] = collections.Counter()
    carriers: set[str] = set()
    bl_set: set[str] = set()
    witness_sigs: set[str] = set()

    unsealed = transship = dg_docs = reefer_docs = reefer_f = pound_docs = mt_docs = 0
    vgm_docs = imo_docs = bk_eq_bl = mbl_docs = fwd_docs = da_docs = cons_docs = two_notify = 0
    pid_docs = sp_docs = marks_docs = nm_docs = han_docs = 0
    pid_parties_tot = pid_parties_multi = 0
    dg_classes: collections.Counter[str] = collections.Counter()
    pkg_fams: collections.Counter[str] = collections.Counter()
    pkg_mats: collections.Counter[str] = collections.Counter()
    pkg_quals: collections.Counter[str] = collections.Counter()
    sp_enums: collections.Counter[str] = collections.Counter()
    pid_enums: collections.Counter[str] = collections.Counter()

    for rec in clean_rows:
        rm = rec.get("render_meta") or {}
        hm = rec.get("html_meta") or {}
        t = rec["target"]
        d_cc = str(rm.get("dest_cc") or "UNKNOWN").upper()
        dest_cc_cnt[d_cc] += 1
        pod_obj = (t.get("route") or {}).get("portOfDischarge") or {}
        pod_name = str(pod_obj.get("name") or "").upper()
        if d_cc == "AE":
            uae_ports[pod_name] += 1
            if "OIL TERMINAL" in pod_name or "OFFSHORE" in pod_name:
                oil_terminals += 1
        elif d_cc == "EG":
            if "OIL TERMINAL" in pod_name or "OFFSHORE" in pod_name or "ZEIT BAY" in pod_name:
                eg_oil_terminals += 1
        themes[str(hm.get("theme") or "unknown")] += 1
        engines[str(hm.get("structural_engine") or "flow_boxed_liner")] += 1
        jt_id = hm.get("jinja_template_id")
        if jt_id:
            jinja_templates[str(jt_id)] += 1
        pages_cnt[len(rec["pages"])] += 1
        scans_cnt[str(rm.get("scan_profile") or "unknown")] += 1
        doc_types[str(t.get("documentType"))] += 1
        if t.get("masterBillOfLadingNumber"):
            mbl_docs += 1
        bl_n = str(t.get("billOfLadingNumber") or "").strip().upper()
        if bl_n:
            bl_set.add(bl_n)
            if str(t.get("bookingNumber") or "").strip().upper() == bl_n:
                bk_eq_bl += 1
        tr = t.get("transport") or {}
        if tr.get("carrierName"):
            carriers.add(str(tr["carrierName"]).strip().upper())
        if tr.get("vesselImoNumber"):
            imo_docs += 1
        if (t.get("route") or {}).get("transshipmentPort"):
            transship += 1

        pts = t.get("parties") or {}
        if pts.get("forwardingAgent"):
            fwd_docs += 1
        if pts.get("deliveryAgent"):
            da_docs += 1
        if pts.get("consolidator"):
            cons_docs += 1
        if len(pts.get("notifyParties") or []) >= 2:
            two_notify += 1
        doc_has_pid = False
        for rk in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            if isinstance(pts.get(rk), dict):
                rk_pids = pts[rk].get("partyIdentifiers") or []
                if rk_pids:
                    pid_parties_tot += 1
                    if len(rk_pids) >= 2:
                        pid_parties_multi += 1
                for pid in rk_pids:
                    doc_has_pid = True
                    pid_enums[str(pid["identifierType"])] += 1
        for np_p in pts.get("notifyParties") or []:
            np_pids = np_p.get("partyIdentifiers") or []
            if np_pids:
                pid_parties_tot += 1
                if len(np_pids) >= 2:
                    pid_parties_multi += 1
            for pid in np_pids:
                doc_has_pid = True
                pid_enums[str(pid["identifierType"])] += 1
        if doc_has_pid:
            pid_docs += 1

        ctrs = t.get("containerInformation") or []
        nc = len(ctrs)
        b_key = (
            "0"
            if nc == 0
            else ("1" if nc == 1 else ("2-4" if nc <= 4 else ("5-9" if nc <= 9 else "10+")))
        )
        ctr_buckets[b_key] += 1
        h_uns = h_reef = h_f = h_vgm = h_sp = False
        for c in ctrs:
            ctr_types[str(c.get("typeCategory"))] += 1
            if not c.get("seals"):
                h_uns = True
            for s in c.get("seals") or []:
                if s.get("sealingParty"):
                    h_sp = True
                    sp_enums[str(s["sealingParty"])] += 1
            if c.get("temperatureSetpoint"):
                h_reef = True
                if c["temperatureSetpoint"].get("unit") == "fahrenheit":
                    h_f = True
            if c.get("verifiedGrossMass"):
                h_vgm = True
        unsealed += int(h_uns)
        reefer_docs += int(h_reef)
        reefer_f += int(h_f)
        vgm_docs += int(h_vgm)
        sp_docs += int(h_sp)

        g0 = (t.get("goodsItemDetails") or [{}])[0]
        gw_u = (g0.get("grossWeight") or {}).get("unit")
        if gw_u == "pound":
            pound_docs += 1
        elif gw_u == "metric_tonne":
            mt_docs += 1
        dgs = g0.get("dangerousGoods") or []
        if dgs:
            dg_docs += 1
            for dg in dgs:
                dg_classes[str(dg.get("hazardCategory"))] += 1
        for pk in g0.get("numberAndTypeOfPackages") or []:
            pkg_fams[str(pk.get("packageFamily"))] += 1
            if pk.get("packageMaterial"):
                pkg_mats[str(pk["packageMaterial"])] += 1
            for q in pk.get("packageQualifiers") or []:
                pkg_quals[str(q)] += 1
        mks = g0.get("marksAndNumbers") or []
        if mks:
            marks_docs += 1
            nm_tokens = {"N/M", "N.M.", "NO MARKS", "NO MARKS AND NUMBERS", "NA"}
            if all(str(m).upper() in nm_tokens for m in mks):
                nm_docs += 1
        if g0.get("handlingInstructions"):
            han_docs += 1

        # Filler entropy proxy: collect long lower-half Page-0 disclaimer/witness text lines
        p0_h = max(1.0, float(rec["pages"][0].get("height") or 1.0))
        p0_long = [
            str(rg["text"]).strip()
            for rg in rec["pages"][0]["regions"]
            if len(str(rg.get("text") or "")) >= 55 and (float(rg["box"][1]) / p0_h) >= 0.55
        ]
        if p0_long:
            witness_sigs.add(" | ".join(p0_long[:2])[:140])

    denom = max(1, n_clean)
    uae_pct = 100.0 * dest_cc_cnt["AE"] / denom
    eg_pct = 100.0 * dest_cc_cnt["EG"] / denom
    oth_pct = 100.0 * (n_clean - dest_cc_cnt["AE"] - dest_cc_cnt["EG"]) / denom
    leaf_pct = 100.0 * passed_leaves / max(1, tot_leaves)
    clean_pct = 100.0 * n_clean / max(1, n_raw)

    gb_rates = gate_b.get("violation_rates_pct") or {}
    hard_failures: list[str] = []
    warnings: list[str] = []

    if schema_errors:
        hard_failures.append(f"schema_errors={len(schema_errors)}")
    if paddle_errors:
        hard_failures.append(f"paddle_errors={len(paddle_errors)}")
    if val_overlaps > 0:
        hard_failures.append(f"val_overlaps={val_overlaps}")
    if oil_terminals > 0:
        hard_failures.append(f"uae_oil_terminals={oil_terminals}")
    if eg_oil_terminals > 0:
        hard_failures.append(f"eg_oil_terminals={eg_oil_terminals}")
    if leaf_pct < 99.0:
        hard_failures.append(f"gate0_leaf_survival={leaf_pct:.2f}% < 99.0%")
    if clean_pct < 85.0:
        hard_failures.append(f"gate0_clean_yield={clean_pct:.1f}% < 85.0%")
    for gb_k in (
        "brand_conflict",
        "exporter_country_conflict",
        "consignee_country_conflict",
        "corridor_conflict",
        "negotiability_conflict",
        "rider_bl_conflict",
    ):
        v_pct = float(gb_rates.get(gb_k, 0.0))
        if v_pct > 0.5:
            hard_failures.append(f"gate_b:{gb_k}={v_pct:.2f}%")
        elif v_pct > 0.0:
            warnings.append(f"gate_b:{gb_k}={v_pct:.2f}%")
    if not (58.0 <= uae_pct <= 72.0):
        warnings.append(f"uae_share={uae_pct:.1f}% outside [58,72]%")
    if not (12.0 <= eg_pct <= 23.0):
        warnings.append(f"egypt_share={eg_pct:.1f}% outside [12,23]%")
    if len(themes) < 24:
        warnings.append(f"themes_covered={len(themes)}/24")

    report = {
        "shard_dir": str(shard_dir),
        "assembly_policy": Policy.CURRENT.value,
        "decisions": decisions,
        "verdict": "FAIL" if hard_failures else ("WARN" if warnings else "PASS"),
        "hard_failures": hard_failures,
        "warnings": warnings,
        "counts": {
            "raw_docs": n_raw,
            "clean_docs": n_clean,
            "clean_yield_pct": round(clean_pct, 2),
            "rejected_before_leaf_checks": before_leaves,
            "gate0_leaf_passed": passed_leaves,
            "gate0_leaf_total": tot_leaves,
            "gate0_leaf_survival_pct": round(leaf_pct, 3),
            "schema_errors": len(schema_errors),
            "paddle_errors": len(paddle_errors),
            "val_overlaps": val_overlaps,
            "unique_bl_numbers": len(bl_set),
            "unique_carriers": len(carriers),
            "unique_p0_filler_sigs": len(witness_sigs),
        },
        "ocr_health": {
            "mean_conf": round(float(np.mean(confs_all)) if confs_all else 0.0, 4),
            "p10_conf": round(float(np.percentile(confs_all, 10)) if confs_all else 0.0, 4),
            "p0_regs_median": round(float(np.median(p0_reg_counts)) if p0_reg_counts else 0.0, 1),
            "pages_distribution": {str(k): v for k, v in sorted(pages_cnt.items())},
            "themes_covered": len(themes),
            "engines": dict(engines),
            "jinja_templates_covered": len(jinja_templates),
            "scan_profiles": dict(scans_cnt),
        },
        "gate0_miss_by_field": dict(miss_by_field.most_common(12)),
        "gate0_miss_examples": miss_examples,
        "gate_b_rates_pct": gb_rates,
        "gate_b_examples": gate_b.get("sample_examples") or {},
        "import_mix": {
            "uae_pct": round(uae_pct, 2),
            "egypt_pct": round(eg_pct, 2),
            "other_pct": round(oth_pct, 2),
            "uae_ports": dict(uae_ports.most_common()),
            "uae_oil_terminals": oil_terminals,
            "eg_oil_terminals": eg_oil_terminals,
            "unique_dest_countries": len(dest_cc_cnt),
            "val_docs_checked": len(val_rows),
        },
        "feature_coverage": {
            "document_types": dict(doc_types),
            "container_buckets": dict(ctr_buckets),
            "container_types_covered": len([k for k in ctr_types if k != "None"]),
            "unsealed_docs": unsealed,
            "transshipment_docs": transship,
            "dg_docs": dg_docs,
            "dg_classes_covered": len(dg_classes),
            "dg_classes": dict(dg_classes.most_common()),
            "reefer_docs": reefer_docs,
            "reefer_fahrenheit_docs": reefer_f,
            "pound_weight_docs": pound_docs,
            "metric_tonne_docs": mt_docs,
            "vgm_docs": vgm_docs,
            "imo_docs": imo_docs,
            "booking_eq_bl_docs": bk_eq_bl,
            "master_bl_docs": mbl_docs,
            "forwarding_agent_docs": fwd_docs,
            "delivery_agent_docs": da_docs,
            "consolidator_docs": cons_docs,
            "two_notify_docs": two_notify,
            "party_identifiers_docs": pid_docs,
            "multi_pid_party_pct": round(100.0 * pid_parties_multi / max(1, pid_parties_tot), 2),
            "party_identifier_types_covered": len(pid_enums),
            "sealing_party_docs": sp_docs,
            "sealing_party_types_covered": len(sp_enums),
            "marks_docs": marks_docs,
            "no_marks_docs": nm_docs,
            "handling_instructions_docs": han_docs,
            "pkg_families_covered": len(pkg_fams),
            "pkg_materials_covered": len(pkg_mats),
            "pkg_qualifiers_covered": len(pkg_quals),
        },
    }

    report_path = shard_dir / "batch_audit_report.json"
    atomic_write_json(report_path, report)

    # Compact console summary
    ocr_h = report["ocr_health"]
    print("=" * 96)
    print(f"[BATCH AUDIT] {shard_dir.name} | VERDICT={report['verdict']}")
    print("=" * 96)
    print(
        f"  Yield     : {n_clean}/{n_raw} clean ({clean_pct:.1f}%) | "
        f"Gate-0 leaves: {passed_leaves}/{tot_leaves} ({leaf_pct:.2f}%) | "
        f"SchemaErr={len(schema_errors)} PaddleErr={len(paddle_errors)} "
        f"ValOverlap={val_overlaps}/{len(val_rows)}"
    )
    print(
        f"  Import Mix: UAE={uae_pct:.1f}% ({len(uae_ports)} ports, oil={oil_terminals}) | "
        f"Egypt={eg_pct:.1f}% (oil={eg_oil_terminals}) | "
        f"Other={oth_pct:.1f}% ({len(dest_cc_cnt)} dest CCs)"
    )
    print(
        f"  OCR/Layout: conf={ocr_h['mean_conf']:.4f} (p10={ocr_h['p10_conf']:.4f}) | "
        f"p0_regs_med={ocr_h['p0_regs_median']} | "
        f"themes={len(themes)}/24 | jinja_tpls={len(jinja_templates)} | "
        f"pages={ocr_h['pages_distribution']}"
    )
    print(
        f"  Gate-B (%): brand={gb_rates.get('brand_conflict', 0):.2f} "
        f"expCty={gb_rates.get('exporter_country_conflict', 0):.2f} "
        f"cngCty={gb_rates.get('consignee_country_conflict', 0):.2f} "
        f"corr={gb_rates.get('corridor_conflict', 0):.2f} "
        f"neg={gb_rates.get('negotiability_conflict', 0):.2f} "
        f"riderBL={gb_rates.get('rider_bl_conflict', 0):.2f} "
        f"dupHdr={gb_rates.get('duplicate_cargo_header', 0):.2f} "
        f"coll={gb_rates.get('severe_box_collision', 0):.2f}"
    )
    print(
        f"  Features  : ctrs={dict(ctr_buckets)} | unsealed={unsealed} transship={transship} "
        f"DG={dg_docs}({len(dg_classes)}/9 cls) reefer={reefer_docs}(F={reefer_f}) "
        f"lb={pound_docs} mt={mt_docs} bk==bl={bk_eq_bl} mbl={mbl_docs}"
    )
    print(
        f"  R35 New   : pid={pid_docs}({len(pid_enums)}/10, "
        f"multi={report['feature_coverage']['multi_pid_party_pct']:.1f}%) "
        f"sp={sp_docs}({len(sp_enums)}/5) "
        f"marks={marks_docs}(NM={nm_docs}) han={han_docs} | "
        f"pkg={len(pkg_fams)}/44 fam, {len(pkg_mats)}/12 mat, {len(pkg_quals)}/12 qual"
    )
    print(
        f"  Diversity : carriers={len(carriers)}/{n_clean} | "
        f"unique_BL={len(bl_set)}/{n_clean} | unique_filler_sigs={len(witness_sigs)}"
    )
    if miss_by_field:
        print(f"  Gate-0 misses: {dict(miss_by_field.most_common(8))}")
    if hard_failures:
        print(f"  HARD FAILURES: {hard_failures}")
    if warnings:
        print(f"  WARNINGS     : {warnings}")
    print(f"  Report saved -> {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-batch quality audit for R35 SFT shards")
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--validation-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument(
        "--extra-val-paths",
        type=Path,
        nargs="*",
        default=None,
        help="Additional validation files checked for overlap (defaults to Val-Ext-89).",
    )
    args = parser.parse_args()
    rep = audit_shard(
        args.shard_dir,
        val_path=args.validation_path,
        extra_val_paths=args.extra_val_paths,
    )
    if rep["verdict"] == "FAIL":
        sys.exit(2)


if __name__ == "__main__":
    main()
