"""Compile the audited leak-free real B/L corpus into Flow v6 structural supervision.

Fuses:
  1. `artifacts/r37-structure-20261220/ledger/groups.json` + `dataset/private.json`
     (strictly excludes all 13 control-overlapping docs and all 164 held-out
     calibration/diagnostic/reserved docs, and drops quarantined duplicate pages).
  2. `artifacts/r37-structure-20261220/ledger/observations/**/*.json.gz`
     (real OCR boxes, RAQM demand profiles, semantic `graph.by_path` spans,
     `topology.tracks`/`rows`, native PDF `physical.anchors` & `rules`, `sequence`).
  3. `artifacts/r37-structure-20261220/detections/pages.jsonl` (PP-DocLayoutV3 + Heron).
  4. `artifacts/r37-structure-20261220/tables/pages.jsonl` (TATR table rows/columns).
  5. `artifacts/macro-layout-flow-v5/page0-blueprints-v4.jsonl` (`StyleContext` +
     fallback Page-0 zone labels for the 472 unlabeled silver records).

All outputs are strictly corridor-free and contain zero customer text strings.
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import random
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.schema import (
    CARRIER_TIERS,
    DOCUMENT_TYPES,
    FORM_STYLES,
    MAX_ELEMENTS_PER_PAGE,
    MAX_ROW_BANDS,
    MAX_TRACK_GROUPS,
    NEGOTIABILITY_VALUES,
    FlowV6DocumentRecord,
    FlowV6Element,
    FlowV6PageRecord,
    PageGlobalFrame,
    StyleContext,
    encode_text_demand,
    normalize_aspect,
    normalize_font_pt,
    normalize_line_height,
)

HELD_OUT_SPLITS: frozenset[str] = frozenset({"calibration", "diagnostic", "reserved"})
HARD_CONTROL_REASONS: frozenset[str] = frozenset({"protected_equipment", "protected_raster"})
HARD_CLOSURE_EDGE_REASONS: frozenset[str] = frozenset({"equipment", "same_face_raster"})

# Semantic path prefix -> (node_type, column_role)
_PATH_RULES: tuple[tuple[str, str, str], ...] = (
    ("parties.shipper", "party_shipper", "none"),
    ("parties.consignee", "party_consignee", "none"),
    ("parties.notifyParties", "party_notify", "none"),
    ("parties.deliveryAgent", "party_delivery_agent", "none"),
    ("parties.forwardingAgent", "party_forwarding_agent", "none"),
    ("parties.consolidator", "party_other", "none"),
    ("parties.carrier", "header_banner", "none"),
    ("billOfLadingNumber", "id_refs_cell", "none"),
    ("bookingNumber", "id_refs_cell", "none"),
    ("masterBillOfLadingNumber", "id_refs_cell", "none"),
    ("originalBillOfLadingNumber", "id_refs_cell", "none"),
    ("forwardingAndExportReferences", "id_refs_cell", "none"),
    ("transport.carrier", "header_banner", "none"),
    ("transport.", "transport_cell", "none"),
    ("route.", "route_cell", "none"),
    ("freight.", "freight_block", "none"),
    ("placeOfIssue", "footer_exec_block", "none"),
    ("issueDate", "footer_exec_block", "none"),
    ("shippedOnBoardDate", "footer_exec_block", "none"),
    ("numberOfOriginals", "footer_exec_block", "none"),
    ("negotiability", "footer_exec_block", "none"),
    ("documentType", "header_banner", "none"),
    ("serviceMode", "footer_exec_block", "none"),
    ("marksAndNumbers", "cargo_inline_block", "marks"),
    ("numberAndTypeOfPackages", "cargo_inline_block", "packages"),
    ("packageQuantity", "cargo_inline_block", "packages"),
    ("description", "cargo_inline_block", "description"),
    ("hsCodes", "cargo_inline_block", "description"),
    ("harmonized", "cargo_inline_block", "description"),
    ("handlingInstructions", "cargo_inline_block", "description"),
    ("grossWeight", "cargo_inline_block", "weight"),
    ("netWeight", "cargo_inline_block", "weight"),
    ("verifiedGrossMass", "cargo_inline_block", "weight"),
    ("volume", "cargo_inline_block", "measurement"),
    ("measurement", "cargo_inline_block", "measurement"),
    ("sealNumbers", "equipment_alloc_strip", "seal"),
    ("seals", "equipment_alloc_strip", "seal"),
    ("containerNumber", "equipment_alloc_strip", "container_id"),
    ("equipmentIdentifier", "equipment_alloc_strip", "container_id"),
    ("containerInformation", "equipment_alloc_strip", "container_id"),
    ("containers", "equipment_alloc_strip", "container_id"),
    ("cargoAllocationGroups", "equipment_alloc_strip", "container_id"),
    ("splitGoodsPlacement", "equipment_alloc_strip", "container_id"),
    ("goodsItems", "cargo_inline_block", "description"),
    ("goodsItemDetails", "cargo_inline_block", "description"),
)

_V5_FINE_TO_V6_NODE: dict[str, str] = {
    "header_banner": "header_banner",
    "bl_number": "id_refs_cell",
    "booking_export_ref": "id_refs_cell",
    "shipper": "party_shipper",
    "consignee": "party_consignee",
    "notify": "party_notify",
    "delivery_agent": "party_delivery_agent",
    "forwarding_agent": "party_forwarding_agent",
    "pre_carriage": "transport_cell",
    "vessel_voyage": "transport_cell",
    "place_of_receipt": "route_cell",
    "port_of_loading": "route_cell",
    "port_of_discharge": "route_cell",
    "place_of_delivery": "route_cell",
    "cargo_header": "cargo_inline_block",
    "cargo_body": "cargo_inline_block",
    "declared_totals": "cargo_inline_block",
    "freight_terms": "freight_block",
    "place_of_issue": "footer_exec_block",
    "issue_sob_date": "footer_exec_block",
    "signature_stamp": "footer_exec_block",
}


@dataclass(frozen=True)
class CleanSplitPlan:
    """Leak-free document inclusion and train/val assignment plan."""

    doc_to_split: dict[str, str]
    doc_to_group: dict[str, str]
    doc_to_cohort: dict[str, str]
    doc_quarantined_pages: dict[str, frozenset[int]]
    hard_excluded_docs: frozenset[str]
    held_out_docs: frozenset[str]
    summary: dict[str, Any]


def build_leak_free_split_plan(
    groups_data: Mapping[str, Any],
    private_rows: Iterable[Mapping[str, Any]],
    *,
    val_fraction: float = 0.10,
    seed: int = 4206,
) -> CleanSplitPlan:
    """Build exact leak-free Flow v6 train/val split from `groups.json` + `private.json`.

    Hard-excludes:
      - All 164 sacred held-out docs (`calibration`, `diagnostic`, `reserved`).
      - All docs directly linked to Val/Ext/controls via `protected_equipment` or
        `protected_raster`, plus their transitive closure across `equipment` and
        `same_face_raster` edges (13 docs).
    Retains distinct non-Val/Ext bills from protected major-carrier form components
    (giving ~3.7x more structural diversity) and partitions train/val strictly by
    disjoint `family_group_id` so zero layout family leaks across train and val.
    """
    docs_meta: Mapping[str, Mapping[str, Any]] = groups_data["documents"]
    edges: Iterable[Mapping[str, Any]] = groups_data["edges"]

    # 1. Build hard control-overlap closure (equipment + same_face_raster only)
    hard_adj: dict[str, set[str]] = collections.defaultdict(set)
    for edge in edges:
        reasons = set(edge.get("reasons") or ())
        if reasons & HARD_CLOSURE_EDGE_REASONS:
            u, v = edge["sources"]
            hard_adj[u].add(v)
            hard_adj[v].add(u)

    hard_seeds = {
        pdf_id
        for pdf_id, meta in docs_meta.items()
        if set(meta.get("reasons") or ()) & HARD_CONTROL_REASONS
    }
    hard_excluded: set[str] = set(hard_seeds)
    queue: collections.deque[str] = collections.deque(hard_seeds)
    while queue:
        cur = queue.popleft()
        for nxt in hard_adj.get(cur, ()):
            if nxt not in hard_excluded:
                hard_excluded.add(nxt)
                queue.append(nxt)
    hard_excluded &= set(docs_meta.keys())

    # 2. Identify held-out sacred splits and eligible clean docs
    held_out: set[str] = set()
    eligible_by_group: dict[str, list[str]] = collections.defaultdict(list)
    doc_to_group: dict[str, str] = {}
    doc_to_cohort: dict[str, str] = {}
    doc_quarantined: dict[str, frozenset[int]] = {}

    for row in private_rows:
        pdf_id = str(row["source"])
        cohort = str(row["split"])
        group_id = str(row["group"])
        if cohort in HELD_OUT_SPLITS:
            held_out.add(pdf_id)
            continue
        if pdf_id in hard_excluded:
            continue
        eligible_by_group[group_id].append(pdf_id)
        doc_to_group[pdf_id] = group_id
        doc_to_cohort[pdf_id] = cohort
        q_pages = docs_meta.get(pdf_id, {}).get("quarantined_pages") or []
        doc_quarantined[pdf_id] = frozenset(int(p) for p in q_pages)

    # 3. Assign entire disjoint proxy families to train vs val
    # Keep very large carrier megacomponents (>25 docs) in train so val covers broad
    # distinct layout families (~50+ unseen families, ~10% of docs) without one mega-carrier
    # dominating val loss!
    all_eligible_count = sum(len(v) for v in eligible_by_group.values())
    target_val_docs = max(1, round(all_eligible_count * val_fraction))
    rng = random.Random(seed)
    val_candidates = [gid for gid, members in eligible_by_group.items() if len(members) <= 25]
    rng.shuffle(val_candidates)

    val_groups: set[str] = set()
    val_doc_count = 0
    for gid in val_candidates:
        if val_doc_count >= target_val_docs:
            break
        val_groups.add(gid)
        val_doc_count += len(eligible_by_group[gid])

    doc_to_split: dict[str, str] = {}
    for gid, members in eligible_by_group.items():
        sp = "val" if gid in val_groups else "train"
        for pdf_id in members:
            doc_to_split[pdf_id] = sp

    # Fail-closed leakage assertions
    train_groups = {doc_to_group[d] for d, s in doc_to_split.items() if s == "train"}
    val_groups_final = {doc_to_group[d] for d, s in doc_to_split.items() if s == "val"}
    if train_groups & val_groups_final:
        raise AssertionError("Proxy group overlap detected between Flow v6 train and val!")
    if set(doc_to_split.keys()) & (hard_excluded | held_out):
        raise AssertionError("Excluded or held-out document leaked into Flow v6 split!")

    summary = {
        "total_corpus_docs": len(docs_meta),
        "held_out_docs": len(held_out),
        "hard_excluded_docs": len(hard_excluded),
        "eligible_clean_docs": all_eligible_count,
        "train_docs": sum(1 for s in doc_to_split.values() if s == "train"),
        "val_docs": sum(1 for s in doc_to_split.values() if s == "val"),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups_final),
        "cohort_counts": dict(collections.Counter(doc_to_cohort.values())),
    }
    return CleanSplitPlan(
        doc_to_split=doc_to_split,
        doc_to_group=doc_to_group,
        doc_to_cohort=doc_to_cohort,
        doc_quarantined_pages=doc_quarantined,
        hard_excluded_docs=frozenset(hard_excluded),
        held_out_docs=frozenset(held_out),
        summary=summary,
    )


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _map_semantic_path(raw_path: str) -> tuple[str, str]:
    clean = re.sub(r"\[\d+\]", "", raw_path)
    if clean.startswith("documentPatch."):
        clean = clean[len("documentPatch.") :]
    for token, node_type, col_role in _PATH_RULES:
        if token in clean:
            return node_type, col_role
    return "footer_exec_block", "none"


def _bbox_union(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _box_to_rel_cxcywh(
    box: tuple[float, float, float, float],
    frame: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    fx1, fy1, fx2, fy2 = frame
    fw = max(fx2 - fx1, 1e-4)
    fh = max(fy2 - fy1, 1e-4)
    x1 = _clamp01((box[0] - fx1) / fw)
    y1 = _clamp01((box[1] - fy1) / fh)
    x2 = _clamp01((box[2] - fx1) / fw)
    y2 = _clamp01((box[3] - fy1) / fh)
    w = max(0.004, x2 - x1)
    h = max(0.004, y2 - y1)
    cx = _clamp01(0.5 * (x1 + x2))
    cy = _clamp01(0.5 * (y1 + y2))
    return cx, cy, min(1.0, w), min(1.0, h)


def _estimate_region_demand(
    reg: Mapping[str, Any],
    piece_demands: Mapping[int, list[Mapping[str, Any]]],
    reg_idx: int,
) -> tuple[int, int, float, float]:
    """Return `(chars, digits, total_advance_em, max_word_em)` for one OCR region."""
    chars = max(0, int(reg.get("chars") or 0))
    digits = max(0, int(reg.get("digits") or 0))
    pieces = piece_demands.get(reg_idx)
    if pieces:
        adv_sum = 0.0
        max_w = 0.0
        for dm in pieces:
            adv_vec = dm.get("advance_em") or []
            first_adv = next(
                (float(x) for x in adv_vec if isinstance(x, (int, float)) and math.isfinite(x)), 0.0
            )
            adv_sum += first_adv
            for run in dm.get("nonspace_runs") or []:
                run_vals = run[2] if len(run) >= 3 and isinstance(run[2], list) else []
                run_adv = next(
                    (
                        float(x)
                        for x in run_vals
                        if isinstance(x, (int, float)) and math.isfinite(x)
                    ),
                    0.0,
                )
                if run_adv > max_w:
                    max_w = run_adv
        if adv_sum > 0.0:
            return chars, digits, adv_sum, max_w
    # Calibrated sans-serif advance fallback when region lies outside labeled pieces
    upper = int(reg.get("upper") or 0)
    other = max(0, chars - upper)
    adv_est = upper * 0.64 + other * 0.52
    word_est = min(adv_est, max(3.5, adv_est / max(1.0, chars / 8.0)))
    return chars, digits, adv_est, word_est


def _estimate_block_typography(
    reg_indices: list[int],
    regions: list[Mapping[str, Any]],
    anchor_em_by_reg: Mapping[int, float],
    *,
    width_px: float,
    height_px: float,
    effective_dpi: float,
    block_box_px: tuple[float, float, float, float],
) -> tuple[float, float, float, tuple[float, float, float]]:
    """Compute `(font_pt_norm, line_height_norm, pad_norm, (align_l, align_c, align_r))`."""
    ems: list[float] = []
    line_heights_px: list[float] = []
    ys: list[tuple[float, float]] = []
    for ridx in reg_indices:
        reg = regions[ridx]
        bx = reg["box"]
        h_px = max(1.0, float(bx[3]) - float(bx[1]))
        line_heights_px.append(h_px)
        ys.append((float(bx[1]), float(bx[3])))
        if ridx in anchor_em_by_reg and anchor_em_by_reg[ridx] > 1.0:
            ems.append(anchor_em_by_reg[ridx])
        else:
            # Calibrated cap+descender OCR box height -> font pt
            ems.append((h_px / max(effective_dpi, 72.0)) * 72.0 * 0.78)
    med_pt = float(np.median(ems)) if ems else 8.0
    font_norm = normalize_font_pt(med_pt)

    # Line height from vertical center-to-center steps of stacked lines
    ys.sort()
    gaps: list[float] = []
    med_h_px = float(np.median(line_heights_px)) if line_heights_px else 20.0
    for i in range(1, len(ys)):
        step = (0.5 * (ys[i][0] + ys[i][1])) - (0.5 * (ys[i - 1][0] + ys[i - 1][1]))
        if 0.65 * med_h_px <= step <= 2.4 * med_h_px:
            gaps.append(step / max(med_h_px, 1.0))
    lh_val = float(np.median(gaps)) if gaps else 1.22
    lh_norm = normalize_line_height(lh_val)

    # Alignment simplex from horizontal offsets inside block box
    bx1, _by1, bx2, _by2 = block_box_px
    bw = max(bx2 - bx1, 1.0)
    left_d: list[float] = []
    center_d: list[float] = []
    right_d: list[float] = []
    for ridx in reg_indices:
        rx1, _, rx2, _ = regions[ridx]["box"]
        left_d.append(abs(float(rx1) - bx1) / bw)
        right_d.append(abs(bx2 - float(rx2)) / bw)
        center_d.append(abs(0.5 * (float(rx1) + float(rx2)) - 0.5 * (bx1 + bx2)) / bw)
    dl = float(np.mean(left_d)) if left_d else 0.0
    dc = float(np.mean(center_d)) if center_d else 0.5
    dr = float(np.mean(right_d)) if right_d else 0.5
    if len(reg_indices) <= 1 or (dl <= dc and dl <= dr):
        align = (0.90, 0.05, 0.05)
    elif dr < dl and dr <= dc:
        align = (0.05, 0.05, 0.90)
    else:
        align = (0.10, 0.80, 0.10)

    # Normalized internal padding proxy from whitespace fraction
    pad_norm = _clamp01(min(left_d) * 2.5) if left_d else 0.15
    return font_norm, lh_norm, pad_norm, align


def _infer_border_style(
    box_px: tuple[float, float, float, float],
    rules: list[Mapping[str, Any]],
    form_style: str,
) -> str:
    if not rules:
        if form_style == "ruled_grid":
            return "full_box"
        if form_style == "semi_ruled":
            return "top_bottom"
        return "open"
    x1, y1, x2, y2 = box_px
    tol_x = max(12.0, 0.04 * (x2 - x1))
    tol_y = max(12.0, 0.08 * (y2 - y1))
    has_h = False
    has_v = False
    for r in rules:
        rx1, ry1, rx2, ry2 = r["box"]
        if (
            r.get("axis") == "h"
            and rx2 >= x1 - tol_x
            and rx1 <= x2 + tol_x
            and (abs(ry1 - y1) <= tol_y or abs(ry1 - y2) <= tol_y)
        ):
            has_h = True
        elif (
            r.get("axis") == "v"
            and ry2 >= y1 - tol_y
            and ry1 <= y2 + tol_y
            and (abs(rx1 - x1) <= tol_x or abs(rx1 - x2) <= tol_x)
        ):
            has_v = True
    if has_h and has_v:
        return "full_box"
    if has_h:
        return "top_bottom"
    if has_v:
        return "left_rule"
    return "open"


def _assign_track_and_band(
    box_norm: tuple[float, float, float, float],
    track_centers_x: list[float],
    band_centers_y: list[float],
) -> tuple[int, int]:
    x1 = box_norm[0]
    y1 = box_norm[1]
    if track_centers_x:
        track_id = int(np.argmin([abs(tx - x1) for tx in track_centers_x]))
    else:
        track_id = min(MAX_TRACK_GROUPS - 1, int(x1 * MAX_TRACK_GROUPS))
    if band_centers_y:
        band_id = int(np.argmin([abs(by - y1) for by in band_centers_y]))
    else:
        band_id = min(MAX_ROW_BANDS - 1, int(y1 * MAX_ROW_BANDS))
    return min(track_id, MAX_TRACK_GROUPS - 1), min(band_id, MAX_ROW_BANDS - 1)


def _cluster_regions_spatially(
    reg_indices: list[int],
    regions: list[Mapping[str, Any]],
    *,
    width_px: float,
    height_px: float,
    max_dx: float = 0.22,
    max_dy: float = 0.055,
) -> list[list[int]]:
    """Split spatially distant occurrences of the same role into distinct physical blocks."""
    if len(reg_indices) <= 1:
        return [reg_indices] if reg_indices else []
    norm_boxes = {
        idx: (
            float(regions[idx]["box"][0]) / width_px,
            float(regions[idx]["box"][1]) / height_px,
            float(regions[idx]["box"][2]) / width_px,
            float(regions[idx]["box"][3]) / height_px,
        )
        for idx in reg_indices
    }
    visited: set[int] = set()
    clusters: list[list[int]] = []
    for seed in reg_indices:
        if seed in visited:
            continue
        comp: list[int] = []
        q: collections.deque[int] = collections.deque([seed])
        visited.add(seed)
        while q:
            cur = q.popleft()
            comp.append(cur)
            ax1, ay1, ax2, ay2 = norm_boxes[cur]
            for cand in reg_indices:
                if cand in visited:
                    continue
                bx1, by1, bx2, by2 = norm_boxes[cand]
                dx = max(0.0, max(ax1 - bx2, bx1 - ax2))
                dy = max(0.0, max(ay1 - by2, by1 - ay2))
                if dx <= max_dx and dy <= max_dy:
                    visited.add(cand)
                    q.append(cand)
        clusters.append(sorted(comp))
    return clusters


def _extract_style_context(
    v5_p0: Mapping[str, Any] | None,
    det_p0: Mapping[str, Any] | None,
) -> StyleContext:
    cond = (v5_p0 or {}).get("condition") or {}
    form_style = str(cond.get("form_style") or "semi_ruled")
    if form_style not in FORM_STYLES:
        form_style = "semi_ruled"
    carrier_tier = str(cond.get("carrier_tier") or "unknown")
    if carrier_tier not in CARRIER_TIERS:
        carrier_tier = "unknown"
    doc_type = str(cond.get("document_type") or "BILL_OF_LADING")
    if doc_type not in DOCUMENT_TYPES:
        doc_type = "BILL_OF_LADING"
    neg = str(cond.get("negotiability") or "unknown")
    if neg not in NEGOTIABILITY_VALUES:
        neg = "unknown"

    pp_boxes = ((det_p0 or {}).get("detectors") or {}).get("pp", {}).get("boxes") or []
    has_logo = any(
        b.get("label") == "image" and float(b.get("score") or 0.0) >= 0.5 for b in pp_boxes
    )
    has_stamp = any(
        b.get("label") == "seal" and float(b.get("score") or 0.0) >= 0.5 for b in pp_boxes
    )
    return StyleContext(
        form_style=form_style,
        carrier_tier=carrier_tier,
        document_type=doc_type,
        negotiability=neg,
        has_logo=has_logo,
        has_stamp=has_stamp,
    )


def _merge_x_intervals(
    cols: list[tuple[float, float, list[int], float]],
) -> list[tuple[float, float, list[int]]]:
    """Deduplicate overlapping TATR table-column proposals cleanly by x-IoU."""
    if not cols:
        return []
    ordered = sorted(cols, key=lambda c: -c[3])  # highest confidence first
    kept: list[tuple[float, float, set[int]]] = []
    for x1, x2, idxs, _score in ordered:
        w = max(x2 - x1, 1e-4)
        merged = False
        for i, (kx1, kx2, kset) in enumerate(kept):
            inter = max(0.0, min(x2, kx2) - max(x1, kx1))
            union = max(x2, kx2) - min(x1, kx1)
            if union > 0.0 and (inter / union >= 0.45 or inter / min(w, kx2 - kx1) >= 0.65):
                kept[i] = (min(kx1, x1), max(kx2, x2), kset | set(idxs))
                merged = True
                break
        if not merged:
            kept.append((x1, x2, set(idxs)))
    kept.sort(key=lambda c: c[0])
    return [(x1, x2, sorted(idxs)) for x1, x2, idxs in kept]


def compile_real_page(
    *,
    obs_doc: Mapping[str, Any],
    page_index: int,
    total_pages: int,
    style: StyleContext,
    det_page: Mapping[str, Any] | None,
    tbl_page: Mapping[str, Any] | None,
    v5_p0: Mapping[str, Any] | None,
) -> FlowV6PageRecord | None:
    """Compile one real B/L page into a hierarchical `FlowV6PageRecord` (`M <= 64`)."""
    pg = obs_doc["pages"][page_index]
    frame_info = pg["frame"]
    width_px = float(frame_info["width"])
    height_px = float(frame_info["height"])
    eff_dpi = float(frame_info.get("effective_dpi") or 200.0)
    regions: list[Mapping[str, Any]] = pg.get("regions") or []
    nonblank_idxs = [i for i, r in enumerate(regions) if not r.get("blank")]
    if not nonblank_idxs or width_px <= 1.0 or height_px <= 1.0:
        return None

    # Build lookup tables: PDF anchor font sizes, semantic role per region, piece demands
    anchor_em_by_reg: dict[int, float] = {}
    for anc in pg.get("physical", {}).get("anchors") or []:
        r_idx = anc.get("region")
        em_val = anc.get("em")
        if isinstance(r_idx, int) and isinstance(em_val, (int, float)) and em_val > 1.0:
            anchor_em_by_reg[r_idx] = float(em_val)

    graph = obs_doc.get("graph") or {}
    pieces = graph.get("pieces") or []
    occurrences = graph.get("occurrences") or []
    by_path = graph.get("by_path") or {}

    piece_demands_by_reg: dict[int, list[Mapping[str, Any]]] = collections.defaultdict(list)
    reg_roles: dict[int, collections.Counter[tuple[str, str]]] = collections.defaultdict(
        collections.Counter
    )
    for raw_path, occ_ids in by_path.items():
        node_type, col_role = _map_semantic_path(raw_path)
        for oid in occ_ids:
            if not (0 <= oid < len(occurrences)):
                continue
            occ = occurrences[oid]
            for pid in occ.get("pieces") or []:
                if not (0 <= pid < len(pieces)):
                    continue
                pc = pieces[pid]
                sp = pc.get("span")
                if not sp or len(sp) < 2 or int(sp[0]) != page_index:
                    continue
                ridx = int(sp[1])
                if 0 <= ridx < len(regions):
                    reg_roles[ridx][(node_type, col_role)] += 1
                    if pc.get("demand"):
                        piece_demands_by_reg[ridx].append(pc["demand"])

    # Augment any region lacking a verbatim `graph.by_path` span on Page 0 using
    # `v5_p0.fine_slots` (strictly subordinate to `graph.by_path`!). This recovers
    # parties/IDs/routes on silver docs where e.g. "TO ORDER" missed verbatim matching.
    if page_index == 0 and v5_p0 is not None:
        fine_slots = v5_p0.get("fine_slots") or {}
        for slot_name, slot_data in fine_slots.items():
            if not isinstance(slot_data, dict) or not slot_data.get("present"):
                continue
            mapped_type = _V5_FINE_TO_V6_NODE.get(slot_name)
            if not mapped_type:
                continue
            sx1, sy1, sx2, sy2 = (
                float(slot_data["x1"]),
                float(slot_data["y1"]),
                float(slot_data["x2"]),
                float(slot_data["y2"]),
            )
            for ridx in nonblank_idxs:
                if ridx in reg_roles:
                    continue
                rx1, ry1, rx2, ry2 = regions[ridx]["box"]
                rcx = 0.5 * (rx1 + rx2) / width_px
                rcy = 0.5 * (ry1 + ry2) / height_px
                if sx1 <= rcx <= sx2 and sy1 <= rcy <= sy2:
                    reg_roles[ridx][(mapped_type, "none")] += 1

    # Explicit ink frame from all non-blank regions
    all_norm_boxes = [
        (
            _clamp01(float(regions[i]["box"][0]) / width_px),
            _clamp01(float(regions[i]["box"][1]) / height_px),
            _clamp01(float(regions[i]["box"][2]) / width_px),
            _clamp01(float(regions[i]["box"][3]) / height_px),
        )
        for i in nonblank_idxs
    ]
    ink_x1, ink_y1, ink_x2, ink_y2 = _bbox_union(all_norm_boxes)
    ink_x1 = max(0.0, ink_x1 - 0.004)
    ink_y1 = max(0.0, ink_y1 - 0.004)
    ink_x2 = min(1.0, ink_x2 + 0.004)
    ink_y2 = min(1.0, ink_y2 + 0.004)
    if ink_x2 <= ink_x1 + 0.02 or ink_y2 <= ink_y1 + 0.02:
        return None
    page_frame_norm = (ink_x1, ink_y1, ink_x2, ink_y2)

    # Tracks & row bands from topology
    raw_tracks = pg.get("topology", {}).get("tracks") or []
    track_centers_x = sorted(
        {
            round(_clamp01(float(t["box"][0]) / width_px), 3)
            for t in raw_tracks
            if len(t.get("regions") or []) >= 2
        }
    )[:MAX_TRACK_GROUPS]
    raw_rows = pg.get("topology", {}).get("rows") or []
    band_centers_y = sorted({round(_clamp01(float(r["box"][1]) / height_px), 3) for r in raw_rows})
    if len(band_centers_y) > MAX_ROW_BANDS:
        idxs = np.linspace(0, len(band_centers_y) - 1, MAX_ROW_BANDS).astype(int)
        band_centers_y = [band_centers_y[i] for i in idxs]

    rules = pg.get("physical", {}).get("rules") or []
    used_regions: set[int] = set()
    # Store candidate top-level blocks + attached table children cleanly
    top_blocks: list[
        tuple[tuple[float, float, float, float], FlowV6Element, list[FlowV6Element]]
    ] = []

    def _build_element(
        node_type: str,
        col_role: str,
        member_idxs: list[int],
        box_norm: tuple[float, float, float, float],
        rel_frame: tuple[float, float, float, float],
        parent_idx: int,
        source_kind: str,
        override_track: int | None = None,
    ) -> FlowV6Element:
        valid_idxs = [
            i for i in member_idxs if 0 <= i < len(regions) and not regions[i].get("blank")
        ]
        tot_chars = 0
        tot_digits = 0
        tot_adv = 0.0
        max_word = 0.0
        for ri in valid_idxs:
            c, dg, adv, mw = _estimate_region_demand(regions[ri], piece_demands_by_reg, ri)
            tot_chars += c
            tot_digits += dg
            tot_adv += adv
            if mw > max_word:
                max_word = mw
        demand_vec = encode_text_demand(
            total_chars=tot_chars,
            max_word_em=max_word,
            total_advance_em=tot_adv,
            digit_chars=tot_digits,
        )
        box_px = (
            box_norm[0] * width_px,
            box_norm[1] * height_px,
            box_norm[2] * width_px,
            box_norm[3] * height_px,
        )
        font_n, lh_n, pad_n, (al, ac, ar) = _estimate_block_typography(
            valid_idxs,
            regions,
            anchor_em_by_reg,
            width_px=width_px,
            height_px=height_px,
            effective_dpi=eff_dpi,
            block_box_px=box_px,
        )
        cx, cy, w, h = _box_to_rel_cxcywh(box_norm, rel_frame)
        track_id, band_id = _assign_track_and_band(box_norm, track_centers_x, band_centers_y)
        if override_track is not None:
            track_id = min(MAX_TRACK_GROUPS - 1, max(0, override_track))
        b_style = _infer_border_style(box_px, rules, style.form_style)
        return FlowV6Element(
            node_type=node_type,
            parent_idx=parent_idx,
            track_x_group=track_id,
            row_band_group=band_id,
            column_role=col_role,
            border_style=b_style,
            demand=demand_vec,
            cx=cx,
            cy=cy,
            w=w,
            h=h,
            font_pt_norm=font_n,
            line_height_norm=lh_n,
            pad_norm=pad_n,
            align_left=al,
            align_center=ac,
            align_right=ar,
            n_regions=len(valid_idxs),
            total_chars=tot_chars,
            total_advance_em=tot_adv,
            source_kind=source_kind,
        )

    # --- STEP 1: Extract scoped TATR cargo tables (keep Page-0 parties/IDs/footer separate) ---
    _NON_CARGO_TABLE_ROLES: frozenset[str] = frozenset(
        {
            "header_banner",
            "id_refs_cell",
            "party_shipper",
            "party_consignee",
            "party_notify",
            "party_delivery_agent",
            "party_forwarding_agent",
            "party_other",
            "transport_cell",
            "route_cell",
            "freight_block",
            "footer_exec_block",
        }
    )

    def _region_top_role(ridx: int) -> str | None:
        if ridx not in reg_roles:
            return None
        return reg_roles[ridx].most_common(1)[0][0][0]

    # Compute Page-0 upper-zone floor and footer ceiling from semantic non-cargo regions so a
    # full-page ruled UNLK form table is trimmed strictly to its cargo/equipment band!
    p0_cargo_y_min = 0.0
    p0_cargo_y_max = 1.0
    if page_index == 0:
        upper_y2s = [
            float(regions[i]["box"][3]) / height_px
            for i in nonblank_idxs
            if _region_top_role(i)
            in ("party_shipper", "party_consignee", "party_notify", "route_cell", "transport_cell")
            and float(regions[i]["box"][3]) / height_px < 0.62
        ]
        if upper_y2s:
            p0_cargo_y_min = max(0.22, float(np.percentile(upper_y2s, 85)) - 0.015)
        elif v5_p0 and isinstance((v5_p0.get("fine_slots") or {}).get("cargo_header"), dict):
            ct = v5_p0["fine_slots"]["cargo_header"]
            if ct.get("present"):
                p0_cargo_y_min = max(0.20, float(ct["y1"]) - 0.02)
        lower_y1s = [
            float(regions[i]["box"][1]) / height_px
            for i in nonblank_idxs
            if _region_top_role(i) in ("freight_block", "footer_exec_block")
            and float(regions[i]["box"][1]) / height_px > 0.58
        ]
        if lower_y1s:
            p0_cargo_y_max = min(0.95, float(np.percentile(lower_y1s, 15)) + 0.015)

    has_tatr_table = False
    if tbl_page and tbl_page.get("crops"):
        crop_candidates: list[
            tuple[int, dict[str, Any], tuple[float, float, float, float], list[int]]
        ] = []
        for crop in tbl_page["crops"]:
            c_boxes = crop.get("boxes") or []
            row_idxs: set[int] = set()
            for r_obj in crop.get("rows") or []:
                row_idxs.update(int(i) for i in r_obj.get("native_indices") or [])
            hdr_idxs = {int(i) for i in crop.get("header") or []}
            raw_members = sorted((row_idxs | hdr_idxs) & set(nonblank_idxs))
            # Filter out non-cargo blocks and keep Page-0 cargo inside [y_min, y_max]
            member_all: list[int] = []
            for ri in raw_members:
                r_role = _region_top_role(ri)
                if r_role in _NON_CARGO_TABLE_ROLES:
                    continue
                rcy = (
                    0.5 * (float(regions[ri]["box"][1]) + float(regions[ri]["box"][3])) / height_px
                )
                if page_index == 0 and not (p0_cargo_y_min <= rcy <= p0_cargo_y_max):
                    continue
                member_all.append(ri)
            if len(member_all) < 3:
                continue
            tb_norm = _bbox_union(
                [
                    (
                        _clamp01(float(regions[i]["box"][0]) / width_px),
                        _clamp01(float(regions[i]["box"][1]) / height_px),
                        _clamp01(float(regions[i]["box"][2]) / width_px),
                        _clamp01(float(regions[i]["box"][3]) / height_px),
                    )
                    for i in member_all
                ]
            )
            tb_w = tb_norm[2] - tb_norm[0]
            tb_h = tb_norm[3] - tb_norm[1]
            if tb_w < 0.30 * (ink_x2 - ink_x1) or tb_h < 0.05 * (ink_y2 - ink_y1):
                continue
            crop_candidates.append((len(member_all), crop, tb_norm, member_all))

        # Keep up to 2 non-overlapping highest-coverage tables per page
        crop_candidates.sort(key=lambda item: -item[0])
        accepted_tables: list[
            tuple[dict[str, Any], tuple[float, float, float, float], list[int]]
        ] = []
        for _cnt, crop, tb_norm, members in crop_candidates:
            overlap_too_high = False
            for _ec, eb, _em in accepted_tables:
                ix = max(0.0, min(tb_norm[2], eb[2]) - max(tb_norm[0], eb[0]))
                iy = max(0.0, min(tb_norm[3], eb[3]) - max(tb_norm[1], eb[1]))
                area = max((tb_norm[2] - tb_norm[0]) * (tb_norm[3] - tb_norm[1]), 1e-5)
                if (ix * iy) / area >= 0.35:
                    overlap_too_high = True
                    break
            if overlap_too_high:
                continue
            accepted_tables.append((crop, tb_norm, members))
            if len(accepted_tables) >= 2:
                break

        for crop, tb_norm, members in accepted_tables:
            has_tatr_table = True
            parent_el = _build_element(
                "cargo_table",
                "none",
                members,
                tb_norm,
                page_frame_norm,
                parent_idx=-1,
                source_kind="tatr_table",
            )
            c_boxes = crop.get("boxes") or []
            member_set = set(members)
            hdr_boxes = [
                b
                for b in c_boxes
                if b.get("label") == "table column header" and float(b.get("score") or 0.0) >= 0.45
            ]
            # Find column header regions strictly inside this scoped cargo table
            hdr_reg_set = {int(i) for i in crop.get("header") or []} & member_set
            for hb in hdr_boxes:
                hdr_reg_set |= {int(i) for i in hb.get("native_indices") or []} & member_set
            # If TATR's header sat above the trimmed Page-0 cargo band, identify the top header row
            # of the trimmed cargo table from its topmost row band (<= tb_norm[1] + 0.045)
            if not hdr_reg_set:
                top_band_regs = [
                    ri
                    for ri in members
                    if (float(regions[ri]["box"][1]) / height_px) <= tb_norm[1] + 0.032
                    and _region_top_role(ri) is None
                ]
                if len(top_band_regs) >= 2:
                    hdr_reg_set = set(top_band_regs)
            hdr_y2 = (
                max(float(regions[ri]["box"][3]) / height_px for ri in hdr_reg_set)
                if hdr_reg_set
                else tb_norm[1]
            )
            hdr_y2 = min(tb_norm[3] - 0.01, max(tb_norm[1], hdr_y2))

            raw_cols: list[tuple[float, float, list[int], float]] = []
            for b in c_boxes:
                if b.get("label") == "table column" and float(b.get("score") or 0.0) >= 0.45:
                    cx1 = max(tb_norm[0], _clamp01(float(b["box"][0]) / width_px))
                    cx2 = min(tb_norm[2], _clamp01(float(b["box"][2]) / width_px))
                    if cx2 - cx1 >= 0.03:
                        raw_cols.append(
                            (
                                cx1,
                                cx2,
                                [
                                    int(i)
                                    for i in b.get("native_indices") or []
                                    if int(i) in member_set
                                ],
                                float(b["score"]),
                            )
                        )
            merged_cols = _merge_x_intervals(raw_cols)[:8]
            children: list[FlowV6Element] = []
            for col_i, (cx1, cx2, col_regs) in enumerate(merged_cols):
                if not col_regs:
                    continue
                # Vote column_role from semantic tags inside this column
                role_votes: collections.Counter[str] = collections.Counter()
                for ri in col_regs:
                    for _nt, cr in reg_roles.get(ri, ()):
                        if cr != "none":
                            role_votes[cr] += 1
                col_role = role_votes.most_common(1)[0][0] if role_votes else "other"
                col_hdr_regs = [ri for ri in col_regs if ri in hdr_reg_set]
                col_body_regs = [ri for ri in col_regs if ri not in hdr_reg_set]
                col_track = min(MAX_TRACK_GROUPS - 1, col_i)
                if hdr_y2 > tb_norm[1] + 0.008 and col_hdr_regs:
                    hdr_box = (cx1, tb_norm[1], cx2, hdr_y2)
                    children.append(
                        _build_element(
                            "cargo_col_header",
                            col_role,
                            col_hdr_regs,
                            hdr_box,
                            tb_norm,
                            parent_idx=0,  # placeholder resolved after ordering
                            source_kind="tatr_col_header",
                            override_track=col_track,
                        )
                    )
                body_y1 = (
                    hdr_y2
                    if (hdr_y2 > tb_norm[1] + 0.008 and hdr_y2 < tb_norm[3] - 0.01)
                    else tb_norm[1]
                )
                if col_body_regs:
                    body_box = (cx1, body_y1, cx2, tb_norm[3])
                    children.append(
                        _build_element(
                            "cargo_col_body",
                            col_role,
                            col_body_regs,
                            body_box,
                            tb_norm,
                            parent_idx=0,  # placeholder resolved after ordering
                            source_kind="tatr_col_body",
                            override_track=col_track,
                        )
                    )
            top_blocks.append((tb_norm, parent_el, children))
            used_regions.update(members)

    # --- STEP 2: Extract semantic blocks for all remaining labeled regions ---
    regs_by_semantic_type: dict[str, list[int]] = collections.defaultdict(list)
    for ridx in nonblank_idxs:
        if ridx in used_regions:
            continue
        if ridx in reg_roles:
            top_type, _top_col = reg_roles[ridx].most_common(1)[0][0]
            regs_by_semantic_type[top_type].append(ridx)

    for node_type, rlist in sorted(regs_by_semantic_type.items()):
        # Tighter clustering for small atomic cells (IDs/routes/transport), wider for parties/cargo
        is_atomic = node_type in (
            "id_refs_cell",
            "route_cell",
            "transport_cell",
            "footer_exec_block",
        )
        clusters = _cluster_regions_spatially(
            rlist,
            regions,
            width_px=width_px,
            height_px=height_px,
            max_dx=0.12 if is_atomic else 0.24,
            max_dy=0.035 if is_atomic else 0.065,
        )
        for comp in clusters:
            box_norm = _bbox_union(
                [
                    (
                        _clamp01(float(regions[i]["box"][0]) / width_px),
                        _clamp01(float(regions[i]["box"][1]) / height_px),
                        _clamp01(float(regions[i]["box"][2]) / width_px),
                        _clamp01(float(regions[i]["box"][3]) / height_px),
                    )
                    for i in comp
                ]
            )
            col_votes = collections.Counter(
                cr for ri in comp for _nt, cr in reg_roles.get(ri, ()) if cr != "none"
            )
            col_role = col_votes.most_common(1)[0][0] if col_votes else "none"
            el = _build_element(
                node_type,
                col_role,
                comp,
                box_norm,
                page_frame_norm,
                parent_idx=-1,
                source_kind="semantic",
            )
            top_blocks.append((box_norm, el, []))
            used_regions.update(comp)

    # --- STEP 3: Capture visual/filler blocks (masthead, legal clauses, footer, stamps) ---
    remaining = [i for i in nonblank_idxs if i not in used_regions]
    pp_boxes = ((det_page or {}).get("detectors") or {}).get("pp", {}).get("boxes") or []
    pp_active = [b for b in pp_boxes if float(b.get("score") or 0.0) >= 0.5]
    # Map uncovered regions into active PP-DocLayoutV3 boxes first
    for pb in sorted(pp_active, key=lambda b: (float(b["box"][1]), float(b["box"][0]))):
        cand_idxs = [
            int(i)
            for i in pb.get("native_indices") or []
            if int(i) in remaining and int(i) not in used_regions
        ]
        if not cand_idxs:
            continue
        lbl = str(pb.get("label") or "text")
        b_norm = _bbox_union(
            [
                (
                    _clamp01(float(regions[i]["box"][0]) / width_px),
                    _clamp01(float(regions[i]["box"][1]) / height_px),
                    _clamp01(float(regions[i]["box"][2]) / width_px),
                    _clamp01(float(regions[i]["box"][3]) / height_px),
                )
                for i in cand_idxs
            ]
        )
        cy_mid = 0.5 * (b_norm[1] + b_norm[3])
        if lbl in ("header", "doc_title", "image") or (page_index == 0 and cy_mid < 0.14):
            ntype = "header_banner"
        elif lbl in ("footer", "seal") or cy_mid > 0.86:
            ntype = "footer_exec_block"
        elif lbl == "table":
            ntype = "cargo_inline_block"
        else:
            ntype = "legal_filler_block"
        el = _build_element(
            ntype,
            "none",
            cand_idxs,
            b_norm,
            page_frame_norm,
            parent_idx=-1,
            source_kind=f"pp_{lbl}",
        )
        top_blocks.append((b_norm, el, []))
        used_regions.update(cand_idxs)

    # Cluster any leftover uncovered regions cleanly so zero page ink is dropped
    leftover = [i for i in nonblank_idxs if i not in used_regions]
    if leftover:
        for comp in _cluster_regions_spatially(
            leftover, regions, width_px=width_px, height_px=height_px, max_dx=0.18, max_dy=0.05
        ):
            b_norm = _bbox_union(
                [
                    (
                        _clamp01(float(regions[i]["box"][0]) / width_px),
                        _clamp01(float(regions[i]["box"][1]) / height_px),
                        _clamp01(float(regions[i]["box"][2]) / width_px),
                        _clamp01(float(regions[i]["box"][3]) / height_px),
                    )
                    for i in comp
                ]
            )
            cy_mid = 0.5 * (b_norm[1] + b_norm[3])
            if cy_mid < 0.14:
                ntype = "header_banner"
            elif cy_mid > 0.86:
                ntype = "footer_exec_block"
            else:
                ntype = "legal_filler_block"
            el = _build_element(
                ntype,
                "none",
                comp,
                b_norm,
                page_frame_norm,
                parent_idx=-1,
                source_kind="residual_cluster",
            )
            top_blocks.append((b_norm, el, []))

    if not top_blocks:
        return None

    # --- STEP 4: Canonical (y1, x1) reading order & cap to MAX_ELEMENTS_PER_PAGE (64) ---
    top_blocks.sort(key=lambda item: (round(item[0][1], 3), round(item[0][0], 3)))

    def _flatten(
        blocks: list[tuple[tuple[float, float, float, float], FlowV6Element, list[FlowV6Element]]],
    ) -> list[FlowV6Element]:
        out: list[FlowV6Element] = []
        for _box, parent_el, children in blocks:
            p_idx = len(out)
            out.append(parent_el)
            for ch in children:
                out.append(
                    FlowV6Element(
                        node_type=ch.node_type,
                        parent_idx=p_idx,
                        track_x_group=ch.track_x_group,
                        row_band_group=ch.row_band_group,
                        column_role=ch.column_role,
                        border_style=ch.border_style,
                        demand=ch.demand,
                        cx=ch.cx,
                        cy=ch.cy,
                        w=ch.w,
                        h=ch.h,
                        font_pt_norm=ch.font_pt_norm,
                        line_height_norm=ch.line_height_norm,
                        pad_norm=ch.pad_norm,
                        align_left=ch.align_left,
                        align_center=ch.align_center,
                        align_right=ch.align_right,
                        n_regions=ch.n_regions,
                        total_chars=ch.total_chars,
                        total_advance_em=ch.total_advance_em,
                        source_kind=ch.source_kind,
                    )
                )
        return out

    flat_elements = _flatten(top_blocks)
    if len(flat_elements) > MAX_ELEMENTS_PER_PAGE:
        # Drop smallest lowest-priority non-semantic filler clusters first until <= 64
        indexed = list(enumerate(top_blocks))
        filler_ids = sorted(
            [
                i
                for i, (_b, el, ch) in indexed
                if not ch
                and el.source_kind
                in (
                    "residual_cluster",
                    "pp_text",
                    "pp_paragraph_title",
                    "pp_aside_text",
                    "pp_number",
                    "pp_vision_footnote",
                )
            ],
            key=lambda i: (top_blocks[i][1].n_regions, top_blocks[i][1].total_chars),
        )
        drop_set: set[int] = set()
        cur_total = len(flat_elements)
        for fid in filler_ids:
            if cur_total <= MAX_ELEMENTS_PER_PAGE:
                break
            drop_set.add(fid)
            cur_total -= 1
        trimmed_blocks = [b for i, b in enumerate(top_blocks) if i not in drop_set]
        flat_elements = _flatten(trimmed_blocks)
        if len(flat_elements) > MAX_ELEMENTS_PER_PAGE:
            # Trim remaining lowest-region top-level non-table blocks
            non_tbl = sorted(
                [i for i, (_b, _el, ch) in enumerate(trimmed_blocks) if not ch],
                key=lambda i: (trimmed_blocks[i][1].n_regions, trimmed_blocks[i][1].total_chars),
            )
            drop2: set[int] = set()
            cur_total = len(flat_elements)
            for nid in non_tbl:
                if cur_total <= MAX_ELEMENTS_PER_PAGE:
                    break
                drop2.add(nid)
                cur_total -= 1
            trimmed_blocks = [b for i, b in enumerate(trimmed_blocks) if i not in drop2]
            flat_elements = _flatten(trimmed_blocks)[:MAX_ELEMENTS_PER_PAGE]

    # --- STEP 5: Compute PageGlobalFrame & Multi-Label Page Functions ---
    interior_tracks = [tx for tx in track_centers_x if 0.30 <= tx <= 0.72]
    gutter_x = float(interior_tracks[len(interior_tracks) // 2]) if interior_tracks else 0.50

    cargo_y1s = [
        b[1]
        for b, el, _ch in top_blocks
        if el.node_type in ("cargo_table", "cargo_inline_block", "equipment_alloc_strip")
    ]
    seam_y = _clamp01(min(cargo_y1s)) if cargo_y1s else (0.42 if page_index == 0 else 0.14)
    footer_y1s = [
        b[1]
        for b, el, _ch in top_blocks
        if el.node_type in ("freight_block", "footer_exec_block") and b[1] >= 0.55
    ]
    footer_y = _clamp01(min(footer_y1s)) if footer_y1s else 0.80

    # Vertical ink coverage inside page frame
    y_intervals = sorted((b[1], b[3]) for b in all_norm_boxes)
    covered_y = 0.0
    cur_s, cur_e = y_intervals[0]
    for s, e in y_intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            covered_y += cur_e - cur_s
            cur_s, cur_e = s, e
    covered_y += cur_e - cur_s
    v_fill = _clamp01(covered_y / max(ink_y2 - ink_y1, 1e-4))

    col_gaps = [
        track_centers_x[i + 1] - track_centers_x[i]
        for i in range(len(track_centers_x) - 1)
        if 0.01 <= track_centers_x[i + 1] - track_centers_x[i] <= 0.40
    ]
    col_gap_norm = _clamp01((float(np.median(col_gaps)) if col_gaps else 0.08) / 0.30)
    rule_density_norm = _clamp01(math.log1p(len(rules)) / math.log1p(120.0))
    base_font_norm = float(np.median([el.font_pt_norm for el in flat_elements]))

    global_frame = PageGlobalFrame(
        aspect_norm=normalize_aspect(width_px / height_px),
        frame_x1=ink_x1,
        frame_y1=ink_y1,
        frame_x2=ink_x2,
        frame_y2=ink_y2,
        gutter_x=_clamp01(gutter_x),
        seam_y=seam_y,
        footer_y=footer_y,
        col_gap_norm=col_gap_norm,
        rule_density_norm=rule_density_norm,
        base_font_norm=_clamp01(base_font_norm),
        vertical_fill_ratio=v_fill,
    )

    present_types = {el.node_type for el in flat_elements}
    seq_pages = (obs_doc.get("sequence") or {}).get("pages") or []
    seq_acts = (
        (seq_pages[page_index].get("activities") or {}) if page_index < len(seq_pages) else {}
    )

    page_fns: list[str] = []
    if page_index == 0 or "header_banner" in present_types:
        page_fns.append("cover_header")
    if present_types & {
        "party_shipper",
        "party_consignee",
        "party_notify",
        "party_delivery_agent",
        "party_forwarding_agent",
    } or bool((seq_acts.get("party") or {}).get("mentions")):
        page_fns.append("parties")
    if (
        "route_cell" in present_types
        or "transport_cell" in present_types
        or bool((seq_acts.get("route") or {}).get("mentions"))
    ):
        page_fns.append("route")
    if "cargo_table" in present_types:
        page_fns.append("cargo_table")
    if "cargo_inline_block" in present_types or bool((seq_acts.get("cargo") or {}).get("mentions")):
        page_fns.append("cargo_inline")
    if "equipment_alloc_strip" in present_types or bool(
        (seq_acts.get("equipment") or {}).get("mentions")
    ):
        page_fns.append("equipment_schedule")
    if "freight_block" in present_types or bool((seq_acts.get("freight") or {}).get("mentions")):
        page_fns.append("freight")
    if "legal_filler_block" in present_types:
        page_fns.append("legal_terms")
    if "footer_exec_block" in present_types:
        page_fns.append("signature")
    if not page_fns:
        page_fns.append("legal_terms")

    return FlowV6PageRecord(
        page_index=page_index,
        total_pages=total_pages,
        raster_sha256=str(frame_info["raster_sha256"]),
        width_px=int(width_px),
        height_px=int(height_px),
        effective_dpi=eff_dpi,
        page_functions=tuple(page_fns),
        global_frame=global_frame,
        elements=tuple(flat_elements),
        n_regions_total=len(nonblank_idxs),
        n_tracks=len(track_centers_x),
        n_rules=len(rules),
        has_pdf_anchors=bool(anchor_em_by_reg),
        has_tatr_table=has_tatr_table,
    )


def _summarize_doc_demand(
    obs_doc: Mapping[str, Any],
    pages: list[FlowV6PageRecord],
) -> dict[str, Any]:
    """Build document-level demand summary for Stage 6A pagination & presentation planning."""
    seq_pages = (obs_doc.get("sequence") or {}).get("pages") or []
    total_distinct_eq = sum(
        int((sp.get("equipment") or {}).get("distinct") or 0) for sp in seq_pages
    )
    by_path = (obs_doc.get("graph") or {}).get("by_path") or {}
    has_da = any("deliveryAgent" in k for k in by_path)
    has_fwd = any("forwardingAgent" in k for k in by_path)
    has_notify = any("notifyParties" in k for k in by_path)
    has_freight = any(k.startswith("documentPatch.freight.") for k in by_path)
    total_chars = sum(el.total_chars for pg in pages for el in pg.elements)
    total_adv = sum(el.total_advance_em for pg in pages for el in pg.elements)
    cargo_chars = sum(
        el.total_chars
        for pg in pages
        for el in pg.elements
        if el.node_type in ("cargo_table", "cargo_inline_block", "equipment_alloc_strip")
    )
    party_chars = sum(
        el.total_chars for pg in pages for el in pg.elements if el.node_type.startswith("party_")
    )
    return {
        "n_pages": len(pages),
        "n_distinct_equipment": total_distinct_eq,
        "has_delivery_agent": has_da,
        "has_forwarding_agent": has_fwd,
        "has_notify": has_notify,
        "has_freight": has_freight,
        "total_chars": total_chars,
        "total_advance_em": round(total_adv, 2),
        "cargo_chars": cargo_chars,
        "party_chars": party_chars,
        "has_semantic_graph": bool(by_path),
    }


def compile_flow_v6_corpus(
    *,
    structure_root: Path,
    generator_data_root: Path,
    v5_p0_blueprints_path: Path,
    out_dir: Path,
    val_fraction: float = 0.10,
    seed: int = 4206,
) -> dict[str, Any]:
    """Compile all audited clean real B/Ls into Flow v6 train/val JSONL shards + manifest."""
    groups_data = json.loads((structure_root / "ledger/groups.json").read_text(encoding="utf-8"))
    private_rows = json.loads(
        (generator_data_root / "dataset/private.json").read_text(encoding="utf-8")
    )
    split_plan = build_leak_free_split_plan(
        groups_data, private_rows, val_fraction=val_fraction, seed=seed
    )

    v5_p0_by_did: dict[str, dict[str, Any]] = {}
    with v5_p0_blueprints_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                v5_p0_by_did[row["source_document_id"]] = row

    # Index detections & tables strictly by (pdf_id, page_index) -> 100% join via staged_pdf_id!
    det_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    with (structure_root / "detections/pages.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                det_by_key[(r["pdf_id"], int(r["page_index"]))] = r

    tbl_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    with (structure_root / "tables/pages.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                tbl_by_key[(r["pdf_id"], int(r["page_index"]))] = r

    obs_dir = structure_root / "ledger/observations"
    obs_files = sorted(obs_dir.rglob("*.json.gz"))

    seen_rasters: set[str] = set()
    train_docs: list[FlowV6DocumentRecord] = []
    val_docs: list[FlowV6DocumentRecord] = []
    stats: collections.Counter[str] = collections.Counter()
    node_type_counts: collections.Counter[str] = collections.Counter()
    page_fn_counts: collections.Counter[str] = collections.Counter()
    elems_per_page: list[int] = []

    for fp in obs_files:
        with gzip.open(fp, "rt", encoding="utf-8") as gz_fh:
            obs_doc = json.load(gz_fh)
        lin = obs_doc["lineage"]
        orig_pdf_id = str(lin["original_pdf_id"])
        staged_pdf_id = str(lin["staged_pdf_id"])
        if orig_pdf_id not in split_plan.doc_to_split:
            stats["skipped_excluded_or_heldout"] += 1
            continue

        split_name = split_plan.doc_to_split[orig_pdf_id]
        src_did = str(lin["source_document_id"])
        v5_p0 = v5_p0_by_did.get(src_did)
        quarantined = split_plan.doc_quarantined_pages.get(orig_pdf_id, frozenset())

        det_p0 = det_by_key.get((staged_pdf_id, 0)) or det_by_key.get((orig_pdf_id, 0))
        style = _extract_style_context(v5_p0, det_p0)

        obs_pages = obs_doc.get("pages") or []
        kept_pages: list[FlowV6PageRecord] = []
        raw_total_pages = len(obs_pages)
        for p_idx in range(raw_total_pages):
            if p_idx in quarantined:
                stats["dropped_quarantined_page"] += 1
                continue
            r_sha = str(obs_pages[p_idx]["frame"]["raster_sha256"])
            if r_sha in seen_rasters:
                stats["dropped_duplicate_raster_page"] += 1
                continue
            det_pg = det_by_key.get((staged_pdf_id, p_idx)) or det_by_key.get((orig_pdf_id, p_idx))
            tbl_pg = tbl_by_key.get((staged_pdf_id, p_idx)) or tbl_by_key.get((orig_pdf_id, p_idx))
            compiled_pg = compile_real_page(
                obs_doc=obs_doc,
                page_index=p_idx,
                total_pages=raw_total_pages,
                style=style,
                det_page=det_pg,
                tbl_page=tbl_pg,
                v5_p0=v5_p0 if p_idx == 0 else None,
            )
            if compiled_pg is None:
                stats["dropped_empty_page"] += 1
                continue
            seen_rasters.add(r_sha)
            kept_pages.append(compiled_pg)

        if not kept_pages:
            stats["dropped_empty_doc"] += 1
            continue

        # Re-index surviving pages cleanly 0..K-1 so total_pages matches len(kept_pages)
        n_kept = len(kept_pages)
        final_pages = tuple(
            FlowV6PageRecord(
                page_index=new_i,
                total_pages=n_kept,
                raster_sha256=pg.raster_sha256,
                width_px=pg.width_px,
                height_px=pg.height_px,
                effective_dpi=pg.effective_dpi,
                page_functions=pg.page_functions,
                global_frame=pg.global_frame,
                elements=pg.elements,
                n_regions_total=pg.n_regions_total,
                n_tracks=pg.n_tracks,
                n_rules=pg.n_rules,
                has_pdf_anchors=pg.has_pdf_anchors,
                has_tatr_table=pg.has_tatr_table,
            )
            for new_i, pg in enumerate(kept_pages)
        )
        doc_rec = FlowV6DocumentRecord(
            schema_version=1,
            pdf_id=orig_pdf_id,
            source_document_id=src_did,
            family_group_id=split_plan.doc_to_group[orig_pdf_id],
            split=split_name,
            source_cohort=split_plan.doc_to_cohort[orig_pdf_id],
            label_source=str(lin.get("label_source") or "unknown"),
            style=style,
            demand_summary=_summarize_doc_demand(obs_doc, list(final_pages)),
            pages=final_pages,
        )
        if split_name == "train":
            train_docs.append(doc_rec)
        else:
            val_docs.append(doc_rec)

        for pg in final_pages:
            stats[f"{split_name}_pages"] += 1
            elems_per_page.append(len(pg.elements))
            for fn in pg.page_functions:
                page_fn_counts[fn] += 1
            for el in pg.elements:
                node_type_counts[el.node_type] += 1
                if el.parent_idx >= 0:
                    stats["child_table_elements"] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, docs_list in (
        ("flow_v6_train_docs.jsonl", train_docs),
        ("flow_v6_val_docs.jsonl", val_docs),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for drec in docs_list:
                fh.write(json.dumps(drec.to_dict(), ensure_ascii=False) + "\n")

    # Also write flat page-level JSONLs for direct Stage 6B FlowV6DiT loading
    for fname, docs_list in (
        ("flow_v6_train_pages.jsonl", train_docs),
        ("flow_v6_val_pages.jsonl", val_docs),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for drec in docs_list:
                for pg in drec.pages:
                    row = {
                        "pdf_id": drec.pdf_id,
                        "family_group_id": drec.family_group_id,
                        "split": drec.split,
                        "label_source": drec.label_source,
                        "style": drec.style.to_dict(),
                        "page": pg.to_dict(),
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "schema_version": 1,
        "corridor_free": True,
        "split_plan": split_plan.summary,
        "compiled_docs": {
            "train": len(train_docs),
            "val": len(val_docs),
            "total": len(train_docs) + len(val_docs),
        },
        "compiled_pages": {
            "train": stats["train_pages"],
            "val": stats["val_pages"],
            "total": stats["train_pages"] + stats["val_pages"],
        },
        "elements_per_page": {
            "p10": round(float(np.percentile(elems_per_page, 10)), 1) if elems_per_page else 0.0,
            "median": round(float(np.median(elems_per_page)), 1) if elems_per_page else 0.0,
            "mean": round(float(np.mean(elems_per_page)), 2) if elems_per_page else 0.0,
            "p90": round(float(np.percentile(elems_per_page, 90)), 1) if elems_per_page else 0.0,
            "max": int(max(elems_per_page)) if elems_per_page else 0,
        },
        "child_table_elements": stats["child_table_elements"],
        "dropped_quarantined_pages": stats["dropped_quarantined_page"],
        "dropped_duplicate_raster_pages": stats["dropped_duplicate_raster_page"],
        "node_type_counts": dict(node_type_counts.most_common()),
        "page_function_counts": dict(page_fn_counts.most_common()),
    }
    (out_dir / "flow_v6_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
