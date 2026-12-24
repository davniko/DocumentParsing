"""Zero-training pre-training validation harness (Gates A, B, and C) on CPU.

Complements Gate 1 (`realism_audit.py`) so template generators and descendant batches can be
audited rigorously for unseen-layout coverage, forensic purity, and zero-shot extraction
transferability BEFORE committing 16-hour GPU training runs:

  - Gate A (`compute_unseen_layout_coverage`): Measures nearest-neighbor layout-space coverage of
    strictly unseen real B/Ls (e.g., the 150-doc Gate-2 boutique-forwarder panel) before vs. after
    adding candidate generated templates.
  - Gate B (`run_forensic_purity_audit`): Codifies the exact visual/semantic failure modes caught
    in manual PNG audits (severe box collisions, duplicate cargo headers, cross-seam carrier brand
    conflicts, Exporter/Consignee country contradictions, Egypt ACID corridor leaks, negotiability
    contradictions, stale rider-page B/L IDs, grounding failures, and paired-descendant diversity).
  - Gate C (`run_tstr_unseen_transfer_benchmark`): Fast pure-NumPy Train-on-Synth -> Test-on-Real
    (`TSTR`) surrogate transfer benchmark. Trains a 2-layer ReLU spatial+structural-cue classifier
    on synthetic documents ONLY and evaluates zero-shot 9-role extraction Macro-F1 on strictly
    unseen-layout labeled real B/Ls (zero sklearn/PyTorch dependency).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

from document_ocr.synthesis.country_presentations import Registry
from document_ocr.synthesis.direct_layout.blueprint import verify_target_grounding
from document_ocr.synthesis.direct_layout.realism_audit import extract_spatial_audit_features
from document_ocr.synthesis.direct_layout.zone_mix import (
    _CARGO_HDR_DUP_RE,
    _CONSIGNEE_VAT_COUNTRY_RE,
    _EGYPT_CORRIDOR_RE,
    _EXPLICIT_NEG_FOOTER_RE,
    _EXPORTER_COUNTRY_CODE_RE,
    _EXPORTER_COUNTRY_NAME_RE,
    _NON_NEG_FOOTER_RE,
    _PROJECT_ROOT,
    _STALE_BL_LABEL_RE,
    _box_iou,
    _detect_brands,
    _norm_alnum,
    _resolve_party_country,
    _upper_destination_corridor,
)

_ISO_CTR_RE = re.compile(r"\b[A-Z]{4}\s?\d{7}\b")
_DATE_SHAPE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}[- ][A-Z]{3,9}[- ]\d{2,4})\b",
    re.I,
)
_WEIGHT_UNIT_RE = re.compile(r"\b(?:KGS?|MT|LBS?|POUNDS?|CBM|M3)\b", re.I)

_CAPTION_CLASSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cap_bl", re.compile(r"\b(?:B/L|BILL\s+OF\s+LADING|WAYBILL)\s*(?:NO|NUM|#)", re.I)),
    ("cap_shipper", re.compile(r"\bSHIPPER\b|\bEXPORTER\b", re.I)),
    ("cap_consignee", re.compile(r"\bCONSIGNEE\b", re.I)),
    ("cap_notify", re.compile(r"\bNOTIFY\b", re.I)),
    ("cap_vessel", re.compile(r"\bVESSEL\b|\bVOYAGE\b", re.I)),
    ("cap_port", re.compile(r"\bPORT\s+OF\b|\bPLACE\s+OF\s+(?:RECEIPT|DELIVERY)\b", re.I)),
    (
        "cap_cargo",
        re.compile(r"MARKS\s*(?:&|AND)|DESCRIPTION\s+OF\s+(?:GOODS|PACKAGES)|CONTAINER", re.I),
    ),
    ("cap_date", re.compile(r"PLACE\s+AND\s+DATE|DATE\s+OF\s+ISSUE|SHIPPED\s+ON\s+BOARD", re.I)),
)

ROLE_NAMES: tuple[str, ...] = (
    "background",
    "bl_no",
    "shipper",
    "consignee",
    "notify",
    "route",
    "vessel_voyage",
    "containers",
    "goods",
    "dates_issue",
)


def _normalized_fps(records: list[dict[str, Any]]) -> np.ndarray:
    rows: list[np.ndarray] = []
    for rec in records:
        _, fp = extract_spatial_audit_features(rec)
        norm = float(np.linalg.norm(fp))
        rows.append(fp / max(norm, 1e-8))
    return np.vstack(rows) if rows else np.zeros((0, 174), dtype=np.float32)


def compute_unseen_layout_coverage(
    *,
    unseen_records: list[dict[str, Any]],
    base_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Gate A: Measure nearest-neighbor layout-space coverage of unseen real B/Ls."""

    if not unseen_records or not base_records:
        raise ValueError("unseen_records and base_records must both be non-empty")

    fp_unseen = _normalized_fps(unseen_records)
    fp_base = _normalized_fps(base_records)
    base_max = (fp_unseen @ fp_base.T).max(axis=1)

    def _summarize(sims: np.ndarray) -> dict[str, float]:
        return {
            "mean_max_sim": round(float(np.mean(sims)), 4),
            "p25_max_sim": round(float(np.percentile(sims, 25)), 4),
            "p50_max_sim": round(float(np.median(sims)), 4),
            "p75_max_sim": round(float(np.percentile(sims, 75)), 4),
            "pct_well_covered_ge_075": round(float(np.mean(sims >= 0.75) * 100.0), 1),
            "pct_uncovered_lt_065": round(float(np.mean(sims < 0.65) * 100.0), 1),
        }

    out: dict[str, Any] = {
        "n_unseen": len(unseen_records),
        "n_base": len(base_records),
        "base_only": _summarize(base_max),
    }
    if candidate_records:
        fp_cand = _normalized_fps(candidate_records)
        cand_only_max = (fp_unseen @ fp_cand.T).max(axis=1)
        combined_max = np.maximum(base_max, cand_only_max)
        out["n_candidate"] = len(candidate_records)
        out["candidate_only"] = _summarize(cand_only_max)
        out["base_plus_candidate"] = _summarize(combined_max)
        out["delta_mean_max_sim"] = round(float(np.mean(combined_max - base_max)), 4)
        out["delta_uncovered_lt_065_pp"] = round(
            float((np.mean(combined_max < 0.65) - np.mean(base_max < 0.65)) * 100.0), 2
        )
        out["pct_unseen_improved"] = round(
            float(np.mean(combined_max > base_max + 1e-4) * 100.0), 1
        )
    return out


def run_forensic_purity_audit(
    records: list[dict[str, Any]],
    *,
    paired_descendants: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Gate B: Automated forensic audit catching visual, cross-seam, and semantic defects."""

    if not records:
        raise ValueError("records must be non-empty")

    registry = Registry.load(_PROJECT_ROOT)
    counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}

    def _flag(key: str, doc_id: str, detail: str) -> None:
        counts[key] += 1
        bucket = examples.setdefault(key, [])
        if len(bucket) < 5:
            bucket.append(f"{doc_id}: {detail}")

    for rec in records:
        doc_id = str(rec.get("documentId") or "unknown")
        target = rec.get("target") or {}
        if "documentPatch" in target:
            target = target["documentPatch"]
        pages = rec.get("pages") or []
        if not pages:
            _flag("empty_pages", doc_id, "no pages")
            continue

        # 1. Severe inter-region box collisions on Page 0 (`IoU > 0.30` among non-trivial text).
        p0 = pages[0]
        pw, ph = float(p0["width"]), float(p0["height"])
        p0_boxes = [
            (
                (r["box"][0] / pw, r["box"][1] / ph, r["box"][2] / pw, r["box"][3] / ph),
                str(r.get("text") or "").strip(),
            )
            for r in p0.get("regions") or []
            if len(str(r.get("text") or "").strip()) >= 3
        ]
        # Sort by y1 and only compare vertically overlapping pairs for O(N) speed.
        p0_boxes.sort(key=lambda item: item[0][1])
        has_collision = False
        for i in range(len(p0_boxes)):
            bi, ti = p0_boxes[i]
            for j in range(i + 1, len(p0_boxes)):
                bj, tj = p0_boxes[j]
                if bj[1] >= bi[3]:
                    break
                if _box_iou(bi, bj) > 0.30:
                    _flag("severe_box_collision", doc_id, f"{ti[:24]!r} vs {tj[:24]!r}")
                    has_collision = True
                    break
            if has_collision:
                break

        # 2. Duplicate cargo table headers vertically separated on Page 0 (`dy > 0.045`).
        cargo_hdr_ys: list[float] = []
        for b, txt in p0_boxes:
            if 0.22 <= b[1] <= 0.68 and _CARGO_HDR_DUP_RE.search(txt):
                cargo_hdr_ys.append(b[1])
        if cargo_hdr_ys and (max(cargo_hdr_ys) - min(cargo_hdr_ys)) > 0.045:
            # Exclude normal top-row + sub-header within 0.045; flag true duplicated banners.
            _flag(
                "duplicate_cargo_header",
                doc_id,
                f"y_min={min(cargo_hdr_ys):.3f} vs y_max={max(cargo_hdr_ys):.3f}",
            )

        # 3. Carrier/NVOCC brand contradiction across the document (excluding vesselName).
        all_text = " ".join(str(r.get("text") or "") for p in pages for r in p.get("regions") or [])
        vessel = str((target.get("transport") or {}).get("vesselName") or "")
        brands = _detect_brands(all_text, exclude_vessel=vessel)
        if len(brands) >= 2:
            _flag("brand_conflict", doc_id, str(sorted(brands)))

        # 4. Exporter-country & Consignee-VAT-country coherence against target parties.
        ship_name, ship_iso2 = _resolve_party_country(target, "shipper", registry=registry)
        cons_name, cons_iso2 = _resolve_party_country(target, "consignee", registry=registry)
        exp_conflict = False
        cons_conflict = False
        for p in pages:
            for r in p.get("regions") or []:
                txt = str(r.get("text") or "")
                m_code = _EXPORTER_COUNTRY_CODE_RE.search(txt)
                if m_code and ship_iso2:
                    found_c = m_code.group(2).upper()
                    try:
                        found_iso = registry.resolve(found_c)
                    except ValueError:
                        found_iso = found_c
                    if found_iso != ship_iso2:
                        exp_conflict = True
                        _flag("exporter_country_conflict", doc_id, f"{txt[:48]!r} vs {ship_iso2}")
                        break
                m_name = _EXPORTER_COUNTRY_NAME_RE.search(txt)
                if m_name and ship_iso2:
                    raw_val = m_name.group(2).strip()
                    if raw_val.upper() not in ("NOT SPECIFIED", "N/A", "NONE", "UNKNOWN"):
                        try:
                            found_iso = registry.resolve(raw_val)
                            if found_iso != ship_iso2:
                                exp_conflict = True
                                _flag(
                                    "exporter_country_conflict",
                                    doc_id,
                                    f"{txt[:48]!r} vs {ship_name}/{ship_iso2}",
                                )
                                break
                        except ValueError:
                            pass
                m_cons = _CONSIGNEE_VAT_COUNTRY_RE.search(txt)
                if m_cons and cons_iso2:
                    found_iso = m_cons.group(4).upper()
                    if found_iso != cons_iso2:
                        cons_conflict = True
                        _flag(
                            "consignee_country_conflict",
                            doc_id,
                            f"{txt[:52]!r} vs {cons_name}/{cons_iso2}",
                        )
                        break
            if exp_conflict or cons_conflict:
                break

        # 5. Egypt ACID corridor conflict on non-Egypt destination document.
        # Join with newlines so adjacent OCR boxes (e.g. `KHALIFA PORT` + `SAID TO CONTAIN`)
        # never fuse into `PORT SAID`, and strip `vesselName` (e.g. `MV ANGLO ALEXANDRIA`).
        corridor = _upper_destination_corridor(target)
        corridor_text = "\n".join(
            str(r.get("text") or "") for p in pages for r in p.get("regions") or []
        )
        if vessel and len(vessel) >= 4:
            corridor_text = re.sub(re.escape(vessel), " ", corridor_text, flags=re.I)
        # Strip Carrier Head Office / Registered Office corporate lines (e.g. Transmar HQ in Cairo, Egypt
        # on a legitimate UAE Jebel Ali shipment is NOT an Egypt destination corridor conflict!).
        corridor_text = re.sub(
            r"(?:Head|Registered)\s+Office\s*:[^\n]*?Cairo,\s*Egypt", " ", corridor_text, flags=re.I
        )
        if corridor != "egypt" and _EGYPT_CORRIDOR_RE.search(corridor_text):
            _flag("corridor_conflict", doc_id, f"corridor={corridor} but Egypt/ACID cue found")

        # 6. Negotiability conflict.
        neg = str(target.get("negotiability") or "")
        has_non_neg = bool(_NON_NEG_FOOTER_RE.search(all_text))
        has_exp_neg = bool(_EXPLICIT_NEG_FOOTER_RE.search(all_text))
        if neg == "negotiable" and has_non_neg:
            _flag("negotiability_conflict", doc_id, "negotiable target with waybill/non-neg text")
        elif neg == "non_negotiable" and has_exp_neg and not has_non_neg:
            _flag("negotiability_conflict", doc_id, "non_negotiable target with negotiable bill")

        # 7. Stale rider-page `B/L:` mismatch.
        host_bl = str(target.get("billOfLadingNumber") or "")
        if host_bl and len(pages) >= 2:
            host_norm = _norm_alnum(host_bl)
            for rp in pages[1:]:
                for r in rp.get("regions") or []:
                    m_bl = _STALE_BL_LABEL_RE.search(str(r.get("text") or ""))
                    if m_bl and _norm_alnum(m_bl.group(1)) != host_norm:
                        _flag("rider_bl_conflict", doc_id, f"{m_bl.group(0)!r} != {host_bl!r}")
                        break

        # 8. Strict target-to-OCR grounding (column-wrap aware when page boxes are present).
        raw_text = str(rec.get("joinedRawText") or all_text)
        missing = verify_target_grounding(raw_text, target, pages=pages)
        if missing:
            _flag("grounding_failure", doc_id, ", ".join(missing[:3]))

    n = len(records)
    rates = {
        k: round(counts[k] / n * 100.0, 2)
        for k in (
            "severe_box_collision",
            "duplicate_cargo_header",
            "brand_conflict",
            "exporter_country_conflict",
            "consignee_country_conflict",
            "corridor_conflict",
            "negotiability_conflict",
            "rider_bl_conflict",
            "grounding_failure",
        )
    }
    report: dict[str, Any] = {
        "n_audited": n,
        "violation_rates_pct": rates,
        "violation_counts": {k: counts[k] for k in rates},
        "total_clean_docs_pct": round(
            max(0.0, 100.0 - sum(rates.values())), 2
        ),  # Conservative lower bound on 0-defect docs.
        "sample_examples": examples,
    }

    if paired_descendants:
        bl_diff = ship_diff = ctr_diff = goods_diff = 0
        for d1, d2 in paired_descendants:
            t1, t2 = d1["target"], d2["target"]
            if t1.get("billOfLadingNumber") != t2.get("billOfLadingNumber"):
                bl_diff += 1
            p1, p2 = t1.get("parties") or {}, t2.get("parties") or {}
            if (p1.get("shipper") or {}).get("name") != (p2.get("shipper") or {}).get("name"):
                ship_diff += 1
            c1 = [c.get("equipmentIdentifier") for c in (t1.get("containerInformation") or [])]
            c2 = [c.get("equipmentIdentifier") for c in (t2.get("containerInformation") or [])]
            if c1 != c2 or (not c1 and not c2):
                ctr_diff += 1
            g1 = [g.get("description") for g in (t1.get("goodsItemDetails") or [])]
            g2 = [g.get("description") for g in (t2.get("goodsItemDetails") or [])]
            if g1 != g2:
                goods_diff += 1
        npairs = len(paired_descendants)
        report["descendant_variation_pct"] = {
            "n_pairs": npairs,
            "bl_changed": round(bl_diff / npairs * 100.0, 1),
            "shipper_changed": round(ship_diff / npairs * 100.0, 1),
            "containers_changed_or_zero": round(ctr_diff / npairs * 100.0, 1),
            "goods_changed": round(goods_diff / npairs * 100.0, 1),
        }
    return report


def _build_role_needles(target: dict[str, Any]) -> list[tuple[int, str]]:
    if "documentPatch" in target:
        target = target["documentPatch"]
    needles: list[tuple[int, str]] = []
    if target.get("billOfLadingNumber"):
        n = _norm_alnum(str(target["billOfLadingNumber"]))
        if len(n) >= 4:
            needles.append((1, n))
    parties = target.get("parties") or {}
    for role_id, key in ((2, "shipper"), (3, "consignee")):
        p = parties.get(key)
        if isinstance(p, dict) and p.get("name"):
            n = _norm_alnum(str(p["name"]))
            if len(n) >= 4:
                needles.append((role_id, n))
    for nparty in parties.get("notifyParties") or []:
        if isinstance(nparty, dict) and nparty.get("name"):
            n = _norm_alnum(str(nparty["name"]))
            if len(n) >= 4:
                needles.append((4, n))
    route = target.get("route") or {}
    for rk in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery"):
        loc = route.get(rk)
        if isinstance(loc, dict) and loc.get("name"):
            n = _norm_alnum(str(loc["name"]))
            if len(n) >= 4:
                needles.append((5, n))
    tr = target.get("transport") or {}
    for tk in ("vesselName", "voyageNumber"):
        if tr.get(tk):
            n = _norm_alnum(str(tr[tk]))
            if len(n) >= 4:
                needles.append((6, n))
    for ctr in target.get("containerInformation") or []:
        if ctr.get("equipmentIdentifier"):
            needles.append((7, _norm_alnum(str(ctr["equipmentIdentifier"]))))
        for seal in ctr.get("sealNumbers") or []:
            n = _norm_alnum(str(seal))
            if len(n) >= 4:
                needles.append((7, n))
    for g in target.get("goodsItemDetails") or []:
        if g.get("description"):
            n = _norm_alnum(str(g["description"])[:24])
            if len(n) >= 5:
                needles.append((8, n))
    for dk in ("issueDate", "shippedOnBoardDate", "placeOfIssue"):
        if target.get(dk):
            n = _norm_alnum(str(target[dk]))
            if len(n) >= 4:
                needles.append((9, n))
    return needles


def extract_region_role_dataset(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Extract purely structural+spatial region features (36-D) and 10-class role labels.

    Intentionally excludes entity-name bag-of-words so the surrogate classifier can ONLY succeed
    by learning generalizable spatial layout, neighborhood geometry, and boilerplate-caption cues.
    """

    feats_list: list[list[float]] = []
    labels_list: list[int] = []
    n_caps = len(_CAPTION_CLASSES)

    for rec in records:
        needles = _build_role_needles(rec.get("target") or {})
        pages = rec.get("pages") or []
        for p_idx, page in enumerate(pages):
            pw, ph = float(page["width"]), float(page["height"])
            regs = page.get("regions") or []
            if not regs:
                continue
            boxes = [
                (
                    float(r["box"][0]) / pw,
                    float(r["box"][1]) / ph,
                    float(r["box"][2]) / pw,
                    float(r["box"][3]) / ph,
                )
                for r in regs
            ]
            texts = [str(r.get("text") or "") for r in regs]

            # Precompute caption-class coordinates on this page for nearest-caption cues.
            cap_coords: list[tuple[int, float, float]] = []
            for b, txt in zip(boxes, texts, strict=True):
                for ci, (_, pat) in enumerate(_CAPTION_CLASSES):
                    if pat.search(txt):
                        cap_coords.append((ci, b[0], b[1]))

            n_regs = len(regs)
            for idx, (b, txt) in enumerate(zip(boxes, texts, strict=True)):
                x1, y1, x2, y2 = b
                w, h = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

                if idx > 0:
                    pb = boxes[idx - 1]
                    dx_prev, dy_prev = x1 - pb[0], y1 - pb[1]
                    same_prev = 1.0 if abs(cy - 0.5 * (pb[1] + pb[3])) < max(h, 0.008) else 0.0
                else:
                    dx_prev, dy_prev, same_prev = 0.0, 0.0, 0.0

                if idx + 1 < n_regs:
                    nb = boxes[idx + 1]
                    dx_next, dy_next = nb[0] - x1, nb[1] - y1
                    same_next = 1.0 if abs(cy - 0.5 * (nb[1] + nb[3])) < max(h, 0.008) else 0.0
                else:
                    dx_next, dy_next, same_next = 0.0, 0.0, 0.0

                # Surface shape descriptors (NO lexical company/port/goods strings!).
                stripped = txt.strip()
                tlen = max(len(stripped), 1)
                digit_ratio = sum(ch.isdigit() for ch in stripped) / tlen
                upper_ratio = sum(ch.isupper() for ch in stripped) / tlen
                word_cnt = min(len(stripped.split()), 20) / 20.0
                has_ctr = 1.0 if _ISO_CTR_RE.search(stripped) else 0.0
                has_date = 1.0 if _DATE_SHAPE_RE.search(stripped) else 0.0
                has_wt = 1.0 if _WEIGHT_UNIT_RE.search(stripped) else 0.0

                # Nearest caption ABOVE/LEFT per caption class (inverse distance in [0, 1]).
                cap_above = [0.0] * n_caps
                cap_left = [0.0] * n_caps
                for ci, kx, ky in cap_coords:
                    dy = y1 - ky
                    dx = x1 - kx
                    if 0.001 <= dy <= 0.14 and abs(dx) <= 0.18:
                        score = 1.0 / (1.0 + 15.0 * (dy + 0.5 * abs(dx)))
                        if score > cap_above[ci]:
                            cap_above[ci] = score
                    if abs(dy) <= 0.015 and 0.005 <= dx <= 0.30:
                        score = 1.0 / (1.0 + 12.0 * dx)
                        if score > cap_left[ci]:
                            cap_left[ci] = score

                row = [
                    x1,
                    y1,
                    x2,
                    y2,
                    w,
                    h,
                    cx,
                    cy,
                    min(float(p_idx), 3.0) / 3.0,
                    idx / max(n_regs - 1, 1),
                    dx_prev,
                    dy_prev,
                    same_prev,
                    dx_next,
                    dy_next,
                    same_next,
                    min(tlen, 80) / 80.0,
                    digit_ratio,
                    upper_ratio,
                    word_cnt,
                    has_ctr,
                    has_date,
                    has_wt,
                    *cap_above,
                    *cap_left,
                ]
                feats_list.append(row)

                na = _norm_alnum(txt)
                role_label = 0
                if len(na) >= 4:
                    for rid, nd in needles:
                        if nd in na:
                            role_label = rid
                            break
                labels_list.append(role_label)

    return np.asarray(feats_list, dtype=np.float32), np.asarray(labels_list, dtype=np.int64)


def _train_numpy_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_classes: int,
    hidden_dim: int = 64,
    epochs: int = 24,
    batch_size: int = 512,
    lr: float = 4e-3,
    weight_decay: float = 1e-4,
    seed: int = 3401,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy 2-layer ReLU MLP trained with class-balanced AdamW (CPU fast, zero deps)."""

    rng = np.random.default_rng(seed)
    mu = x_train.mean(axis=0, keepdims=True)
    sd = np.maximum(x_train.std(axis=0, keepdims=True), 1e-5)
    xn = ((x_train - mu) / sd).astype(np.float32)

    n, d = xn.shape
    # Inverse-sqrt class weighting so rare target roles (bl_no, dates, vessel) get clean gradients.
    cls_counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    cls_weights = np.where(
        cls_counts > 0, (n / (n_classes * np.maximum(cls_counts, 1.0))) ** 0.5, 0.0
    )
    cls_weights = np.minimum(cls_weights, 6.0).astype(np.float32)

    w1 = (rng.standard_normal((d, hidden_dim)) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = (rng.standard_normal((hidden_dim, n_classes)) * np.sqrt(1.0 / hidden_dim)).astype(
        np.float32
    )
    b2 = np.zeros(n_classes, dtype=np.float32)

    params = [w1, b1, w2, b2]
    m_state = [np.zeros_like(p) for p in params]
    v_state = [np.zeros_like(p) for p in params]
    step = 0

    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = xn[idx]
            yb = y_train[idx]
            wb = cls_weights[yb]
            bsz = float(np.maximum(wb.sum(), 1.0))

            h_pre = xb @ w1 + b1
            h = np.maximum(h_pre, 0.0)
            logits = h @ w2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            dlogits = probs
            dlogits[np.arange(len(yb)), yb] -= 1.0
            dlogits *= (wb / bsz)[:, None]

            gw2 = h.T @ dlogits + weight_decay * w2
            gb2 = dlogits.sum(axis=0)
            dh = dlogits @ w2.T
            dh[h_pre <= 0.0] = 0.0
            gw1 = xb.T @ dh + weight_decay * w1
            gb1 = dh.sum(axis=0)

            step += 1
            b1_corr = 1.0 - 0.9**step
            b2_corr = 1.0 - 0.999**step
            for p, g, ms, vs in zip(params, (gw1, gb1, gw2, gb2), m_state, v_state, strict=True):
                ms[:] = 0.9 * ms + 0.1 * g
                vs[:] = 0.999 * vs + 0.001 * (g * g)
                p -= lr * (ms / b1_corr) / (np.sqrt(vs / b2_corr) + 1e-8)

    return mu, sd, w1, b1, w2, b2


def run_tstr_unseen_transfer_benchmark(
    *,
    train_records: list[dict[str, Any]],
    unseen_real_records: list[dict[str, Any]],
    seed: int = 3401,
    epochs: int = 24,
) -> dict[str, Any]:
    """Gate C: Train-on-Synth -> Test-on-Unseen-Real 9-role structural transfer benchmark."""

    if not train_records or not unseen_real_records:
        raise ValueError("train_records and unseen_real_records must be non-empty")

    x_tr, y_tr = extract_region_role_dataset(train_records)
    x_te, y_te = extract_region_role_dataset(unseen_real_records)
    n_classes = len(ROLE_NAMES)

    mu, sd, w1, b1, w2, b2 = _train_numpy_mlp(
        x_tr, y_tr, n_classes=n_classes, epochs=epochs, seed=seed
    )
    xn_te = ((x_te - mu) / sd).astype(np.float32)
    h_te = np.maximum(xn_te @ w1 + b1, 0.0)
    preds = np.argmax(h_te @ w2 + b2, axis=1)

    per_role_f1: dict[str, float] = {}
    target_f1s: list[float] = []
    for cid, name in enumerate(ROLE_NAMES):
        if cid == 0:
            continue
        tp = int(np.sum((preds == cid) & (y_te == cid)))
        fp = int(np.sum((preds == cid) & (y_te != cid)))
        fn = int(np.sum((preds != cid) & (y_te == cid)))
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        per_role_f1[name] = round(f1, 4)
        if tp + fn > 0:
            target_f1s.append(f1)

    return {
        "n_train_docs": len(train_records),
        "n_train_regions": len(y_tr),
        "n_test_docs": len(unseen_real_records),
        "n_test_regions": len(y_te),
        "unseen_real_macro_f1_9roles": round(float(np.mean(target_f1s)), 4),
        "per_role_f1": per_role_f1,
    }
