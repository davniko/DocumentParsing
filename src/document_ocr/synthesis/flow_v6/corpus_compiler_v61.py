"""Leak-Free Cell-Wall Recursive Guillotine Partition Corpus Compiler for Flow v6.1.

Compiles all `1,628` audited leak-free real B/Ls (`3,015` pages: Page 0 covers +
continuations `p1..pN`) from `artifacts/r37-structure-20261220/` + `v5_p0` blueprints
into strictly non-overlapping, shared-boundary `GuillotineDocumentRecord` trees with:
  - Native PDF vector rule snapping (`physical.rules` on digital PDFs) + multi-channel
    data-driven XY-Cut on scanned/borderless pages.
  - Exact per-leaf RAQM text demand and calibrated real typography (`body_font_pt`,
    `caption_font_pt`, `line_height`, padding, alignment) measured directly from the
    OCR regions and PDF anchors enclosed inside each resolved cell.
  - Bottom-up subtree RAQM demand aggregation on every internal `vstack`/`hstack` split.
  - Built-in masked-rule benchmark on all digital-rule Page-0s quantifying exact wall
    recovery accuracy when PDF vector rules are hidden.
"""

from __future__ import annotations

import collections
import gzip
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.corpus_compiler import (
    _estimate_region_demand,
    _extract_style_context,
    _map_semantic_path,
    _merge_x_intervals,
    build_leak_free_split_plan,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    MAX_GUILLOTINE_NODES,
    MAX_SIBLING_POS,
    MAX_TREE_DEPTH,
    GuillotineDocumentRecord,
    GuillotineFlatNode,
    GuillotineGlobalFrame,
    GuillotinePageRecord,
    normalize_aspect,
    normalize_cap_font_pt,
    normalize_font_pt,
    normalize_lh,
    normalize_log_weight,
    normalize_pad_x,
    normalize_pad_y,
    ratios_to_centered_log_weights,
    resolve_flat_tree_boxes,
    verify_guillotine_partition_invariants,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext, encode_text_demand


@dataclass
class _DraftNode:
    """Mutable intermediate tree builder converted to immutable topological `GuillotineFlatNode`s."""

    node_kind: str  # "vstack" | "hstack" | "leaf"
    zone_type: str
    leaf_role: str = "none"
    border_style: str = "full_box"
    children: list[_DraftNode] = field(default_factory=list)
    ratios: list[float] = field(default_factory=list)
    kv_inline: bool = False
    align_hint: tuple[float, float] = (0.0, 0.0)  # (align_center, align_right)
    font_scale_bias: float = 0.0


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _snap_to_rules(
    val: float, rule_coords: list[float], *, tol: float = 0.026
) -> tuple[float, float | None]:
    if not rule_coords:
        return val, None
    best = min(rule_coords, key=lambda r: abs(r - val))
    diff = abs(best - val)
    if diff <= tol:
        return best, diff
    return val, diff


def _cuts_to_ratios(
    cuts: list[float], lo: float, hi: float, *, n_expected: int, min_frac: float = 0.05
) -> list[float]:
    if n_expected <= 1:
        return [1.0]
    span = max(hi - lo, 1e-4)
    inner = sorted(cuts)
    if len(inner) != n_expected - 1:
        return [1.0 / n_expected] * n_expected
    pts = [lo, *[max(lo + 0.01 * span, min(hi - 0.01 * span, c)) for c in inner], hi]
    raw = [max(min_frac, (pts[i + 1] - pts[i]) / span) for i in range(n_expected)]
    tot = sum(raw)
    return [r / tot for r in raw]


def _extract_rule_coords(obs_pg: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    w = max(1.0, float(obs_pg["frame"]["width"]))
    h = max(1.0, float(obs_pg["frame"]["height"]))
    rules = (obs_pg.get("physical") or {}).get("rules") or []
    h_ys: list[float] = []
    v_xs: list[float] = []
    for r in rules:
        bx = r["box"]
        if r.get("axis") == "h" and (float(bx[2]) - float(bx[0])) / w >= 0.18:
            h_ys.append(0.5 * (float(bx[1]) + float(bx[3])) / h)
        elif r.get("axis") == "v" and (float(bx[3]) - float(bx[1])) / h >= 0.055:
            v_xs.append(0.5 * (float(bx[0]) + float(bx[2])) / w)
    return sorted(h_ys), sorted(v_xs)


def _page_frame_from_regions(
    regions: list[Mapping[str, Any]], nonblank: list[int], w_px: float, h_px: float
) -> tuple[float, float, float, float]:
    xs1 = [float(regions[i]["box"][0]) / w_px for i in nonblank]
    ys1 = [float(regions[i]["box"][1]) / h_px for i in nonblank]
    xs2 = [float(regions[i]["box"][2]) / w_px for i in nonblank]
    ys2 = [float(regions[i]["box"][3]) / h_px for i in nonblank]
    fx1 = max(0.032, min(0.085, min(xs1) - 0.004))
    fy1 = max(0.022, min(0.085, min(ys1) - 0.004))
    fx2 = min(0.972, max(fx1 + 0.72, max(xs2) + 0.004))
    fy2 = min(0.974, max(fy1 + 0.74, max(ys2) + 0.004))
    return fx1, fy1, fx2, fy2


def _measure_page_base_typography(
    regions: list[Mapping[str, Any]],
    nonblank: list[int],
    h_px: float,
) -> tuple[float, float]:
    """Calibrated page-level `(body_pt, caption_pt)` matching PP-OCRv6 rendered glyph heights."""
    hs_pt = sorted(
        ((float(regions[i]["box"][3]) - float(regions[i]["box"][1])) / max(h_px, 1.0))
        * 842.0
        * 0.94
        for i in nonblank
    )
    if len(hs_pt) >= 10:
        cap_pt = max(5.2, min(7.0, float(np.percentile(hs_pt, 15))))
        body_pt = max(7.6, min(10.8, float(np.percentile(hs_pt, 58))))
        return body_pt, cap_pt
    return 8.6, 5.8


def _cargo_col_role_to_leaf(col_role: str) -> str:
    mapping = {
        "marks": "cargo_col_marks",
        "container_id": "cargo_col_container",
        "seal": "cargo_col_seal",
        "packages": "cargo_col_packages",
        "description": "cargo_col_description",
        "weight": "cargo_col_weight",
        "measurement": "cargo_col_measurement",
    }
    return mapping.get(col_role, "cargo_col_other")


def _assign_semantic_table_columns(
    merged: list[tuple[float, float, list[int]]],
    *,
    regions: list[Mapping[str, Any]],
    reg_roles: Mapping[int, collections.Counter[tuple[str, str]]],
    h_px: float,
    y_lo: float,
    y_hi: float,
    v5_cargo_cols: Mapping[str, Any] | None,
    is_rider: bool,
) -> list[tuple[str, float]]:
    """Resolve authentic marine B/L semantic column roles for `3..7` TATR columns.

    Combines:
      1. Ground-truth `reg_roles` semantic votes inside each column.
      2. 1-D overlap against `v5_p0.cargo_columns` (`marks`, `packages`, `description`,
         `weight`, `measurement`) on Page 0.
      3. Canonical left-to-right B/L column structure & relative width priors when a real
         column had sparse/unlabeled OCR text, guaranteeing zero degenerate `all-other` tables.
    """
    n_cols = len(merged)
    widths = [max(0.055, cx2 - cx1) for cx1, cx2, _ in merged]
    roles: list[str | None] = [None] * n_cols
    used: set[str] = set()

    # Pass 1: Direct semantic span votes from `graph.by_path`
    for ci, (_cx1, _cx2, idxs) in enumerate(merged):
        votes: collections.Counter[str] = collections.Counter()
        for ri in idxs:
            if 0 <= ri < len(regions):
                ryc = 0.5 * (float(regions[ri]["box"][1]) + float(regions[ri]["box"][3])) / h_px
                if y_lo - 0.04 <= ryc <= y_hi + 0.04:
                    for _nt, cr in reg_roles.get(ri, ()):
                        if cr != "none":
                            votes[cr] += 1
        if votes:
            cand = _cargo_col_role_to_leaf(votes.most_common(1)[0][0])
            if cand != "cargo_col_other" and cand not in used:
                roles[ci] = cand
                used.add(cand)

    # Pass 2: Match unresolved Page-0 columns against `v5_p0.cargo_columns` x-intervals
    if v5_cargo_cols and not is_rider:
        v5_spans: list[tuple[str, float, float]] = [
            ("cargo_col_marks", float(v5_cargo_cols.get("marks_x1", 0.0)), float(v5_cargo_cols.get("marks_x2", 0.0))),
            ("cargo_col_packages", float(v5_cargo_cols.get("pkgs_x1", 0.0)), float(v5_cargo_cols.get("pkgs_x2", 0.0))),
            ("cargo_col_description", float(v5_cargo_cols.get("desc_x1", 0.0)), float(v5_cargo_cols.get("desc_x2", 0.0))),
            ("cargo_col_weight", float(v5_cargo_cols.get("weight_x1", 0.0)), float(v5_cargo_cols.get("weight_x2", 0.0))),
            ("cargo_col_measurement", float(v5_cargo_cols.get("volume_x1", 0.0)), float(v5_cargo_cols.get("volume_x2", 0.0))),
        ]
        for ci, (cx1, cx2, _) in enumerate(merged):
            if roles[ci] is not None:
                continue
            best_r: str | None = None
            best_ov = 0.0
            for r_nm, sx1, sx2 in v5_spans:
                if r_nm in used or sx2 <= sx1:
                    continue
                ov = max(0.0, min(cx2, sx2) - max(cx1, sx1)) / max(cx2 - cx1, 1e-4)
                if ov > best_ov and ov >= 0.35:
                    best_ov = ov
                    best_r = r_nm
            if best_r is not None:
                roles[ci] = best_r
                used.add(best_r)

    # Pass 3: Canonical left-to-right marine B/L column assignment for remaining unresolved slots
    if is_rider:
        canonical_by_n: dict[int, tuple[str, ...]] = {
            3: ("cargo_col_container", "cargo_col_description", "cargo_col_weight"),
            4: ("cargo_col_container", "cargo_col_packages", "cargo_col_description", "cargo_col_weight"),
            5: ("cargo_col_container", "cargo_col_seal", "cargo_col_packages", "cargo_col_description", "cargo_col_weight"),
            6: ("cargo_col_container", "cargo_col_seal", "cargo_col_packages", "cargo_col_description", "cargo_col_weight", "cargo_col_measurement"),
            7: ("cargo_col_container", "cargo_col_seal", "cargo_col_packages", "cargo_col_description", "cargo_col_weight", "cargo_col_measurement", "cargo_col_other"),
        }
        canon = canonical_by_n.get(n_cols, canonical_by_n[5])
        # Ensure widest column >= 0.24 gets description if description isn't claimed yet
        if "cargo_col_description" not in used:
            widest = int(np.argmax(widths))
            if widths[widest] >= 0.22 and roles[widest] is None:
                roles[widest] = "cargo_col_description"
                used.add("cargo_col_description")
        for ci in range(n_cols):
            if roles[ci] is not None:
                continue
            cand = canon[min(ci, len(canon) - 1)]
            if cand not in used:
                roles[ci] = cand
                used.add(cand)
            else:
                nxt = next((r for r in canon if r not in used), "cargo_col_other")
                roles[ci] = nxt
                used.add(nxt)
    else:
        # Page 0: ensure description is on the widest unclaimed central column
        if "cargo_col_description" not in used:
            widest = int(np.argmax(widths))
            roles[widest] = "cargo_col_description"
            used.add("cargo_col_description")
        desc_idx = next(i for i, r in enumerate(roles) if r == "cargo_col_description")
        left_pool = ["cargo_col_marks", "cargo_col_packages", "cargo_col_container", "cargo_col_seal"]
        right_pool = ["cargo_col_weight", "cargo_col_measurement", "cargo_col_other"]
        for ci in range(desc_idx):
            if roles[ci] is None:
                cand = next((r for r in left_pool if r not in used), "cargo_col_other")
                roles[ci] = cand
                used.add(cand)
        for ci in range(desc_idx + 1, n_cols):
            if roles[ci] is None:
                cand = next((r for r in right_pool if r not in used), "cargo_col_other")
                roles[ci] = cand
                used.add(cand)

    return [(roles[i] or "cargo_col_other", widths[i]) for i in range(n_cols)]


def _extract_cargo_columns_draft(
    *,
    v5_p0: Mapping[str, Any] | None,
    tbl_page: Mapping[str, Any] | None,
    regions: list[Mapping[str, Any]],
    reg_roles: Mapping[int, collections.Counter[tuple[str, str]]],
    w_px: float,
    h_px: float,
    fx1: float,
    fx2: float,
    seam_y: float,
    footer_y: float,
    base_border: str,
) -> tuple[_DraftNode, bool, bool]:
    """Extract a real `4..7`-column cargo `hstack` subtree from TATR + `v5_p0.cargo_columns`."""
    cc = (v5_p0 or {}).get("cargo_columns") or {}
    has_h_rules = bool(cc.get("has_horizontal_rules", True))
    has_v_rules = bool(cc.get("has_vertical_rules", True))
    col_border = "full_box" if has_v_rules else base_border

    # 1. Try TATR columns strictly inside [seam_y, footer_y] when >= 4 clean columns exist
    tatr_cols: list[tuple[str, float]] = []
    if tbl_page and tbl_page.get("crops"):
        best_crop: Mapping[str, Any] | None = None
        best_hits = 0
        for crop in tbl_page["crops"]:
            c_boxes = crop.get("boxes") or []
            col_bs = [
                b
                for b in c_boxes
                if b.get("label") == "table column" and float(b.get("score") or 0.0) >= 0.48
            ]
            if len(col_bs) < 4:
                continue
            # Check vertical overlap with [seam_y, footer_y]
            ys = [
                (float(b["box"][1]) / h_px, float(b["box"][3]) / h_px) for b in col_bs
            ]
            y_lo = min(a for a, _ in ys)
            y_hi = max(b for _, b in ys)
            ov = max(0.0, min(y_hi, footer_y + 0.04) - max(y_lo, seam_y - 0.04))
            if ov >= 0.12 and len(col_bs) > best_hits:
                best_hits = len(col_bs)
                best_crop = crop

        if best_crop is not None:
            raw_cols: list[tuple[float, float, list[int], float]] = []
            for b in best_crop.get("boxes") or []:
                if b.get("label") == "table column" and float(b.get("score") or 0.0) >= 0.48:
                    cx1 = max(fx1, _clamp01(float(b["box"][0]) / w_px))
                    cx2 = min(fx2, _clamp01(float(b["box"][2]) / w_px))
                    if cx2 - cx1 >= 0.045:
                        raw_cols.append(
                            (cx1, cx2, [int(i) for i in b.get("native_indices") or []], float(b["score"]))
                        )
            merged = _merge_x_intervals(raw_cols)[:7]
            if 4 <= len(merged) <= 7:
                tatr_cols = _assign_semantic_table_columns(
                    merged,
                    regions=regions,
                    reg_roles=reg_roles,
                    h_px=h_px,
                    y_lo=seam_y,
                    y_hi=footer_y,
                    v5_cargo_cols=cc if cc else None,
                    is_rider=False,
                )

    # 2. Fallback / refinement using exact `v5_p0.cargo_columns` widths (clean 5- or 6-col table)
    if len(tatr_cols) < 4 or len(tatr_cols) > MAX_SIBLING_POS:
        c_marks = max(0.11, float(cc.get("marks_x2", 0.22)) - float(cc.get("marks_x1", fx1)))
        c_pkgs = max(0.09, float(cc.get("pkgs_x2", 0.34)) - float(cc.get("pkgs_x1", 0.22)))
        c_desc = max(0.28, float(cc.get("desc_x2", 0.72)) - float(cc.get("desc_x1", 0.34)))
        c_wt = max(0.10, float(cc.get("weight_x2", 0.85)) - float(cc.get("weight_x1", 0.72)))
        c_vol = max(0.09, float(cc.get("volume_x2", fx2)) - float(cc.get("volume_x1", 0.85)))
        if bool(cc.get("has_dedicated_seal_col", False)):
            tatr_cols = [
                ("cargo_col_container", 0.55 * c_marks),
                ("cargo_col_seal", 0.45 * c_marks),
                ("cargo_col_packages", c_pkgs),
                ("cargo_col_description", c_desc),
                ("cargo_col_weight", c_wt),
                ("cargo_col_measurement", c_vol),
            ]
        else:
            tatr_cols = [
                ("cargo_col_marks", c_marks),
                ("cargo_col_packages", c_pkgs),
                ("cargo_col_description", c_desc),
                ("cargo_col_weight", c_wt),
                ("cargo_col_measurement", c_vol),
            ]

    # Enforce clean minimum column width so narrow measurement/package columns never clip
    min_c_w = 0.085 if len(tatr_cols) <= 6 else 0.072
    raw_ws = [max(min_c_w, w) for _, w in tatr_cols]
    tot_w = sum(raw_ws) or 1.0
    col_children: list[_DraftNode] = []
    col_ratios: list[float] = []
    for (role_nm, _), w_val in zip(tatr_cols, raw_ws, strict=True):
        is_num = role_nm in ("cargo_col_weight", "cargo_col_measurement")
        col_children.append(
            _DraftNode(
                node_kind="leaf",
                zone_type="cargo",
                leaf_role=role_nm,
                border_style=col_border,
                align_hint=(0.0, 0.75) if is_num else (0.0, 0.0),
            )
        )
        col_ratios.append(w_val / tot_w)

    return (
        _DraftNode(
            node_kind="hstack",
            zone_type="cargo",
            border_style=col_border,
            children=col_children,
            ratios=col_ratios,
        ),
        has_h_rules,
        has_v_rules,
    )


def _flatten_and_measure_tree(
    *,
    root: _DraftNode,
    global_frame: GuillotineGlobalFrame,
    regions: list[Mapping[str, Any]],
    nonblank: list[int],
    piece_demands_by_reg: Mapping[int, list[Mapping[str, Any]]],
    anchor_em_by_reg: Mapping[int, float],
    w_px: float,
    h_px: float,
    base_body_pt: float,
    base_cap_pt: float,
) -> tuple[tuple[GuillotineFlatNode, ...], list[tuple[float, float, float, float]]]:
    """Flatten `_DraftNode` in topological pre-order, resolve boxes, measure real per-leaf demand & typography."""
    # Pass 1: Topological pre-order indexing + centered sibling log-weights
    pre_nodes: list[tuple[_DraftNode, int, int, int, float]] = []  # (node, parent_idx, depth, sib_pos, z_norm)

    def _visit(nd: _DraftNode, parent_idx: int, depth: int, sib_pos: int, z_norm: float) -> None:
        if len(pre_nodes) >= MAX_GUILLOTINE_NODES:
            return
        cur_idx = len(pre_nodes)
        eff_kind = nd.node_kind
        # Safety cap if depth or node budget prevents further splitting
        if eff_kind != "leaf" and (
            depth >= MAX_TREE_DEPTH - 1
            or not nd.children
            or len(pre_nodes) + len(nd.children) >= MAX_GUILLOTINE_NODES
        ):
            eff_kind = "leaf"
        pre_nodes.append((nd, parent_idx, depth, sib_pos, z_norm))
        if eff_kind != "leaf":
            ch_list = nd.children[:MAX_SIBLING_POS]
            r_list = nd.ratios[: len(ch_list)]
            if len(r_list) != len(ch_list):
                r_list = [1.0 / max(1, len(ch_list))] * len(ch_list)
            zs = ratios_to_centered_log_weights(r_list, min_ratio=0.025)
            for s_i, (ch, zv) in enumerate(zip(ch_list, zs, strict=True)):
                _visit(ch, cur_idx, depth + 1, s_i, normalize_log_weight(zv))

    _visit(root, -1, 0, 0, 0.5)

    # Build temporary flat nodes with default demand/typography to resolve exact boxes
    zero_dem = encode_text_demand(total_chars=0, max_word_em=0.0, total_advance_em=0.0, digit_chars=0)
    tmp_flat: list[GuillotineFlatNode] = []
    for nd, p_idx, dep, s_pos, z_n in pre_nodes:
        is_leaf = nd.node_kind == "leaf" or not any(p == len(tmp_flat) for _, p, _, _, _ in pre_nodes)
        tmp_flat.append(
            GuillotineFlatNode(
                node_kind="leaf" if is_leaf else nd.node_kind,
                parent_idx=p_idx,
                depth=dep,
                sibling_pos=s_pos,
                zone_type=nd.zone_type,
                leaf_role=nd.leaf_role if is_leaf else "none",
                border_style=nd.border_style,
                demand=zero_dem,
                log_weight_norm=z_n,
                body_font_pt_norm=normalize_font_pt(base_body_pt),
                caption_font_pt_norm=normalize_cap_font_pt(base_cap_pt),
                line_height_norm=normalize_lh(1.16),
                pad_x_norm=normalize_pad_x(3.0),
                pad_y_norm=normalize_pad_y(2.0),
                align_center=nd.align_hint[0],
                align_right=nd.align_hint[1],
            )
        )
    boxes = resolve_flat_tree_boxes(global_frame, tmp_flat)

    # Pass 2: Assign every real OCR region on this page to its enclosing leaf cell
    leaf_indices = [i for i, fn in enumerate(tmp_flat) if fn.node_kind == "leaf"]
    leaf_regs: dict[int, list[int]] = {li: [] for li in leaf_indices}
    for ri in nonblank:
        rb = regions[ri]["box"]
        rcx = 0.5 * (float(rb[0]) + float(rb[2])) / w_px
        rcy = 0.5 * (float(rb[1]) + float(rb[3])) / h_px
        assigned = -1
        for li in leaf_indices:
            x1, y1, x2, y2 = boxes[li]
            if x1 <= rcx <= x2 and y1 <= rcy <= y2:
                assigned = li
                break
        if assigned < 0 and leaf_indices:
            # Nearest leaf center if OCR region sat in margin padding
            assigned = min(
                leaf_indices,
                key=lambda li: (0.5 * (boxes[li][0] + boxes[li][2]) - rcx) ** 2
                + (0.5 * (boxes[li][1] + boxes[li][3]) - rcy) ** 2,
            )
        if assigned >= 0:
            leaf_regs[assigned].append(ri)

    # Pass 3: Measure exact per-leaf demand + real calibrated typography, then aggregate bottom-up!
    node_stats: list[tuple[int, int, float, float]] = [(0, 0, 0.0, 0.0)] * len(tmp_flat)
    leaf_typo: dict[int, tuple[float, float, float, float, float, float, float, bool]] = {}

    for li in leaf_indices:
        nd = pre_nodes[li][0]
        r_idxs = leaf_regs[li]
        c_sum = d_sum = 0
        adv_sum = max_w = 0.0
        for ri in r_idxs:
            c, dg, adv, mw = _estimate_region_demand(regions[ri], piece_demands_by_reg, ri)
            c_sum += c
            d_sum += dg
            adv_sum += adv
            if mw > max_w:
                max_w = mw
        node_stats[li] = (c_sum, d_sum, adv_sum, max_w)

        bx = boxes[li]
        bw_px = max(12.0, (bx[2] - bx[0]) * w_px)
        if r_idxs:
            pts_list: list[float] = []
            ys_list: list[tuple[float, float]] = []
            l_offs: list[float] = []
            r_offs: list[float] = []
            c_offs: list[float] = []
            for ri in r_idxs:
                rb = regions[ri]["box"]
                rh_px = max(1.0, float(rb[3]) - float(rb[1]))
                ys_list.append((float(rb[1]), float(rb[3])))
                if ri in anchor_em_by_reg and 4.5 <= anchor_em_by_reg[ri] <= 16.0:
                    pts_list.append(anchor_em_by_reg[ri] * 1.06)
                else:
                    pts_list.append((rh_px / max(h_px, 1.0)) * 842.0 * 0.94)
                l_offs.append(max(0.0, float(rb[0]) - bx[0] * w_px) / bw_px)
                r_offs.append(max(0.0, bx[2] * w_px - float(rb[2])) / bw_px)
                c_offs.append(
                    abs(0.5 * (float(rb[0]) + float(rb[2])) - 0.5 * (bx[0] + bx[2]) * w_px) / bw_px
                )
            pts_list.sort()
            body_pt = max(5.6, min(15.5, float(np.percentile(pts_list, 65)) + nd.font_scale_bias))
            cap_pt = max(4.8, min(8.2, float(np.percentile(pts_list, 18))))

            # Line height from vertical pitch
            ys_list.sort()
            med_h = float(np.median([b - a for a, b in ys_list]))
            pitches = [
                (0.5 * (ys_list[k][0] + ys_list[k][1]) - 0.5 * (ys_list[k - 1][0] + ys_list[k - 1][1]))
                / max(med_h, 1.0)
                for k in range(1, len(ys_list))
            ]
            valid_p = [p for p in pitches if 0.95 <= p <= 1.9]
            lh_val = float(np.median(valid_p)) if valid_p else 1.16

            pad_x = max(2.0, min(4.5, min(l_offs) * bw_px * 0.30))
            top_off_px = max(0.0, ys_list[0][0] - bx[1] * h_px)
            pad_y = max(1.5, min(3.2, top_off_px * 0.28))

            dl, dc, dr = float(np.mean(l_offs)), float(np.mean(c_offs)), float(np.mean(r_offs))
            centerable = nd.leaf_role in (
                "header_banner",
                "cont_header_banner",
                "num_originals",
                "signature_stamp",
                "cargo_totals_bar",
            )
            rightable = nd.leaf_role in ("cargo_col_weight", "cargo_col_measurement")
            if rightable and dr <= dl + 0.02:
                al_c, al_r = 0.05, 0.85
            elif centerable and len(r_idxs) >= 1 and abs(dl - dr) < 0.09 and dc < 0.14:
                al_c, al_r = 0.85, 0.05
            else:
                al_c, al_r = nd.align_hint[0], nd.align_hint[1]

            # Detect inline key-value (2 regions sharing same y-band inside cell)
            kv_inl = bool(
                len(ys_list) >= 2 and abs(ys_list[1][0] - ys_list[0][0]) <= 0.45 * med_h
            )
        else:
            body_pt = max(5.6, min(15.5, base_body_pt + nd.font_scale_bias))
            cap_pt = base_cap_pt
            lh_val = 1.16
            pad_x, pad_y = 3.0, 2.0
            al_c, al_r = nd.align_hint
            kv_inl = nd.kv_inline

        leaf_typo[li] = (
            normalize_font_pt(body_pt),
            normalize_cap_font_pt(cap_pt),
            normalize_lh(lh_val),
            normalize_pad_x(pad_x),
            normalize_pad_y(pad_y),
            al_c,
            al_r,
            kv_inl,
        )

    # Bottom-up demand aggregation onto internal split nodes (reverse topological order!)
    for idx in range(len(tmp_flat) - 1, 0, -1):
        p_idx = tmp_flat[idx].parent_idx
        if p_idx >= 0:
            pc, pd, padv, pmw = node_stats[p_idx]
            cc, cd, cadv, cmw = node_stats[idx]
            node_stats[p_idx] = (pc + cc, pd + cd, padv + cadv, max(pmw, cmw))

    final_nodes: list[GuillotineFlatNode] = []
    for idx, fn in enumerate(tmp_flat):
        c_sum, d_sum, adv_sum, max_w = node_stats[idx]
        dem = encode_text_demand(
            total_chars=c_sum, max_word_em=max_w, total_advance_em=adv_sum, digit_chars=d_sum
        )
        if idx in leaf_typo:
            b_pt, c_pt, lh_n, px_n, py_n, al_c, al_r, kv_inl = leaf_typo[idx]
        else:
            b_pt = normalize_font_pt(base_body_pt)
            c_pt = normalize_cap_font_pt(base_cap_pt)
            lh_n = normalize_lh(1.16)
            px_n = normalize_pad_x(3.0)
            py_n = normalize_pad_y(2.0)
            al_c, al_r, kv_inl = 0.0, 0.0, False

        final_nodes.append(
            GuillotineFlatNode(
                node_kind=fn.node_kind,
                parent_idx=fn.parent_idx,
                depth=fn.depth,
                sibling_pos=fn.sibling_pos,
                zone_type=fn.zone_type,
                leaf_role=fn.leaf_role,
                border_style=fn.border_style,
                demand=dem,
                log_weight_norm=fn.log_weight_norm,
                body_font_pt_norm=b_pt,
                caption_font_pt_norm=c_pt,
                line_height_norm=lh_n,
                pad_x_norm=px_n,
                pad_y_norm=py_n,
                align_center=al_c,
                align_right=al_r,
                total_chars=c_sum,
                total_advance_em=adv_sum,
                kv_inline=kv_inl,
            )
        )
    return tuple(final_nodes), boxes


def compile_p0_guillotine_page(
    *,
    obs_doc: Mapping[str, Any],
    total_pages: int,
    style: StyleContext,
    v5_p0: Mapping[str, Any] | None,
    tbl_page: Mapping[str, Any] | None,
    use_pdf_rules: bool = True,
) -> tuple[GuillotinePageRecord | None, dict[str, float]]:
    """Compile Page 0 of a real B/L into an exact `GuillotinePageRecord`."""
    pg0 = obs_doc["pages"][0]
    w_px = max(1.0, float(pg0["frame"]["width"]))
    h_px = max(1.0, float(pg0["frame"]["height"]))
    regions: list[Mapping[str, Any]] = pg0.get("regions") or []
    nonblank = [i for i, r in enumerate(regions) if not r.get("blank")]
    if len(nonblank) < 4:
        return None, {}

    fx1, fy1, fx2, fy2 = _page_frame_from_regions(regions, nonblank, w_px, h_px)
    base_body_pt, base_cap_pt = _measure_page_base_typography(regions, nonblank, h_px)
    h_rules, v_rules = _extract_rule_coords(pg0) if use_pdf_rules else ([], [])
    has_pdf_rules = bool(h_rules or v_rules)

    # Extract anchor font sizes & semantic path demands
    anchor_em_by_reg: dict[int, float] = {}
    for anc in (pg0.get("physical") or {}).get("anchors") or []:
        r_idx = anc.get("region")
        em_v = anc.get("em")
        if isinstance(r_idx, int) and isinstance(em_v, (int, float)) and em_v > 1.0:
            anchor_em_by_reg[r_idx] = float(em_v)

    graph = obs_doc.get("graph") or {}
    pieces = graph.get("pieces") or []
    occurrences = graph.get("occurrences") or []
    by_path = graph.get("by_path") or {}
    piece_demands_by_reg: dict[int, list[Mapping[str, Any]]] = collections.defaultdict(list)
    reg_roles: dict[int, collections.Counter[tuple[str, str]]] = collections.defaultdict(
        collections.Counter
    )
    for raw_path, occ_ids in by_path.items():
        nt, cr = _map_semantic_path(raw_path)
        for oid in occ_ids:
            if 0 <= oid < len(occurrences):
                for pid in occurrences[oid].get("pieces") or []:
                    if 0 <= pid < len(pieces):
                        sp = pieces[pid].get("span")
                        if sp and len(sp) >= 2 and int(sp[0]) == 0:
                            ridx = int(sp[1])
                            if 0 <= ridx < len(regions):
                                reg_roles[ridx][(nt, cr)] += 1
                                if pieces[pid].get("demand"):
                                    piece_demands_by_reg[ridx].append(pieces[pid]["demand"])

    fs = (v5_p0 or {}).get("fine_slots") or {}
    rh = (v5_p0 or {}).get("row_hints") or {}
    aux = (v5_p0 or {}).get("aux_slots") or {}
    upper_topo = str((v5_p0 or {}).get("upper_topology") or "quadrant_split")
    base_border = (
        "full_box"
        if style.form_style == "ruled_grid"
        else ("top_bottom" if style.form_style == "semi_ruled" else "open")
    )

    def _slot(name: str) -> tuple[float, float, float, float] | None:
        s = fs.get(name)
        if isinstance(s, dict) and s.get("present"):
            return (float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"]))
        return None

    snap_errs: list[float] = []

    def _snap_h(y: float) -> float:
        sy, d = _snap_to_rules(y, h_rules, tol=0.026)
        if d is not None:
            snap_errs.append(d)
        return sy

    def _snap_v(x: float) -> float:
        sx, d = _snap_to_rules(x, v_rules, tol=0.026)
        if d is not None:
            snap_errs.append(d)
        return sx

    # Macro cuts snapped to native PDF vector rules
    fw = fx2 - fx1
    fh = fy2 - fy1
    gutter_x = max(
        fx1 + 0.28 * fw, min(fx2 - 0.28 * fw, _snap_v(float(rh.get("gutter_x") or 0.50)))
    )
    seam_y = max(fy1 + 0.24 * fh, min(fy1 + 0.54 * fh, _snap_h(float(rh.get("seam_y") or 0.39))))
    footer_y = max(
        seam_y + 0.18 * fh, min(fy2 - 0.09 * fh, _snap_h(float(rh.get("footer_y") or 0.80)))
    )
    g_frac = max(0.30, min(0.70, (gutter_x - fx1) / max(fw, 1e-4)))

    top_bands: list[tuple[float, float, _DraftNode]] = []
    hdr_b = _slot("header_banner")
    sh_b = _slot("shipper")
    bl_b = _slot("bl_number")

    # 1. Optional Full-Width Top Masthead (when header sits strictly above Shipper)
    has_full_masthead = bool(
        hdr_b is not None
        and sh_b is not None
        and hdr_b[3] <= sh_b[1] + 0.015
        and ((hdr_b[2] - hdr_b[0]) > 0.42 or (hdr_b[0] < gutter_x - 0.08 and hdr_b[2] > gutter_x + 0.04))
    )
    upper_y1 = fy1
    mh_node: _DraftNode | None = None
    if has_full_masthead and hdr_b is not None and sh_b is not None:
        m_y2 = _snap_h(max(fy1 + 0.032, min(sh_b[1] - 0.002, hdr_b[3] + 0.008)))
        upper_y1 = m_y2
        if bl_b is not None and bl_b[1] < m_y2 + 0.012:
            if bl_b[0] < gutter_x - 0.15:
                mh_node = _DraftNode(
                    "hstack",
                    "masthead",
                    border_style=base_border,
                    children=[
                        _DraftNode("leaf", "masthead", "bl_number", base_border, kv_inline=True),
                        _DraftNode("leaf", "masthead", "header_banner", base_border, font_scale_bias=2.6),
                    ],
                    ratios=[1.0 - g_frac, g_frac],
                )
            else:
                mh_node = _DraftNode(
                    "hstack",
                    "masthead",
                    border_style=base_border,
                    children=[
                        _DraftNode("leaf", "masthead", "header_banner", base_border, font_scale_bias=2.6),
                        _DraftNode("leaf", "masthead", "bl_number", base_border, kv_inline=True),
                    ],
                    ratios=[g_frac, 1.0 - g_frac],
                )
        else:
            mh_node = _DraftNode(
                "leaf", "masthead", "header_banner", base_border, align_hint=(0.75, 0.0), font_scale_bias=2.8
            )

    # 2. Separate Upper Party/ID Zone vs. Route/Transport Grid cleanly from observed y coordinates
    all_route_keys = (
        "pre_carriage",
        "place_of_receipt",
        "vessel_voyage",
        "port_of_loading",
        "port_of_discharge",
        "place_of_delivery",
    )
    obs_routes: list[tuple[str, tuple[float, float, float, float]]] = []
    for rk in all_route_keys:
        sb = _slot(rk)
        if sb is not None and sb[1] < seam_y + 0.035:
            obs_routes.append((rk, sb))

    # Keep route_y1 strictly below consignee's bottom edge when consignee sits above routes
    cng_b = _slot("consignee")
    cng_floor = (cng_b[3] + 0.003) if (cng_b is not None and cng_b[3] < seam_y - 0.04) else (upper_y1 + 0.14 * fh)
    if obs_routes:
        raw_ry1 = min(b[1] for _, b in obs_routes) - 0.004
        # If a route slot (like place_of_receipt) sits up inside the right upper stack, keep route_y1 at the main route band!
        r_ys_sorted = sorted(b[1] for _, b in obs_routes)
        if raw_ry1 < cng_floor - 0.04 and len(r_ys_sorted) >= 3:
            raw_ry1 = r_ys_sorted[1] - 0.004
        route_y1 = _snap_h(max(upper_y1 + 0.14 * fh, min(seam_y - 0.048, raw_ry1)))
    else:
        route_y1 = max(upper_y1 + 0.16 * fh, seam_y - 0.085)

    # --- UPPER ZONE (`upper_y1 .. route_y1`) = H-split at `gutter_x` ---
    notify_b = _slot("notify")
    da_b = _slot("delivery_agent")
    fa_b = _slot("forwarding_agent")
    bk_b = _slot("booking_export_ref")
    notify_place = str(aux.get("notify_placement") or "left_stack")
    da_place = str(aux.get("delivery_agent_placement") or "absent")

    left_items: list[tuple[float, str]] = [
        ((sh_b[1] if sh_b is not None else upper_y1), "shipper"),
        ((cng_b[1] if cng_b is not None else upper_y1 + 0.08), "consignee"),
    ]
    notify_on_left = bool(
        notify_place == "left_stack"
        or (notify_b is not None and 0.5 * (notify_b[0] + notify_b[2]) < gutter_x)
    )
    if notify_on_left and (notify_b is None or notify_b[1] < route_y1 + 0.03):
        left_items.append(((notify_b[1] if notify_b is not None else route_y1 - 0.05), "notify"))
    left_items.sort(key=lambda it: it[0])

    right_items: list[tuple[float, str]] = []
    if not has_full_masthead:
        right_items.append(((hdr_b[1] if hdr_b is not None else upper_y1), "header_banner"))
    bl_in_masthead = bool(has_full_masthead and bl_b is not None and bl_b[1] < upper_y1 + 0.012)
    if not bl_in_masthead:
        if (
            bl_b is not None
            and bk_b is not None
            and abs(bl_b[1] - bk_b[1]) < 0.025
            and abs(bl_b[0] - bk_b[0]) > 0.08
        ):
            right_items.append((min(bl_b[1], bk_b[1]), "bl_and_booking_row"))
        else:
            right_items.append(((bl_b[1] if bl_b is not None else upper_y1 + 0.035), "bl_number"))
            if bk_b is not None and bk_b[1] < route_y1 + 0.02:
                right_items.append((bk_b[1], "booking_export_ref"))
    if (not notify_on_left) and notify_place == "right_column":
        right_items.append(((notify_b[1] if notify_b is not None else upper_y1 + 0.11), "notify"))
    if fa_b is not None and fa_b[1] < route_y1 + 0.02:
        right_items.append((fa_b[1], "forwarding_agent"))
    elif len(right_items) < 4:
        right_items.append((upper_y1 + 0.10, "export_refs_aux"))
    if da_b is not None and da_b[1] < seam_y and da_place != "bottom_left":
        right_items.append((da_b[1], "delivery_agent"))
    elif da_place in ("right_upper", "right_mid"):
        right_items.append((route_y1 - 0.05, "delivery_agent"))
    elif len(right_items) < 4:
        right_items.append((route_y1 - 0.04, "carrier_notice_aux"))
    right_items.sort(key=lambda it: it[0])

    def _build_pane(items: list[tuple[float, str]], zone_nm: str) -> _DraftNode:
        y_cuts = [_snap_h(items[i][0]) for i in range(1, len(items))]
        ratios = _cuts_to_ratios(y_cuts, upper_y1, route_y1, n_expected=len(items), min_frac=0.14)
        ch_nodes: list[_DraftNode] = []
        for _, r_nm in items:
            if r_nm == "bl_and_booking_row":
                ch_nodes.append(
                    _DraftNode(
                        "hstack",
                        zone_nm,
                        border_style=base_border,
                        children=[
                            _DraftNode("leaf", zone_nm, "booking_export_ref", base_border),
                            _DraftNode("leaf", zone_nm, "bl_number", base_border),
                        ],
                        ratios=[0.48, 0.52],
                    )
                )
            else:
                bias = 2.6 if r_nm == "header_banner" else (0.7 if r_nm == "bl_number" else 0.0)
                ch_nodes.append(
                    _DraftNode("leaf", zone_nm, r_nm, base_border, font_scale_bias=bias)
                )
        return _DraftNode("vstack", zone_nm, border_style=base_border, children=ch_nodes, ratios=ratios)

    upper_body_node = _DraftNode(
        "hstack",
        "upper",
        border_style=base_border,
        children=[_build_pane(left_items, "upper_left"), _build_pane(right_items, "upper_right")],
        ratios=[g_frac, 1.0 - g_frac],
    )
    if mh_node is not None:
        # Nest full-width masthead inside `upper` vstack so EVERY upper subtree is self-contained
        # (always includes `header_banner` + `bl_number` + parties) with identical resolved geometry!
        mh_frac = max(0.10, min(0.35, (upper_y1 - fy1) / max(route_y1 - fy1, 0.08)))
        upper_node = _DraftNode(
            "vstack",
            "upper",
            border_style=base_border,
            children=[mh_node, upper_body_node],
            ratios=[mh_frac, 1.0 - mh_frac],
        )
        top_bands.append((fy1, route_y1, upper_node))
    else:
        top_bands.append((upper_y1, route_y1, upper_body_node))

    # --- ROUTE & TRANSPORT GRID (`route_y1 .. seam_y`) = DATA-DRIVEN RECURSIVE XY-CUT ---
    present_r_names = {nm for nm, _ in obs_routes}
    if "vessel_voyage" not in present_r_names:
        obs_routes.append(("vessel_voyage", (fx1, route_y1, gutter_x, 0.5 * (route_y1 + seam_y))))
    if "port_of_loading" not in present_r_names:
        obs_routes.append(("port_of_loading", (gutter_x, route_y1, fx2, 0.5 * (route_y1 + seam_y))))
    if "port_of_discharge" not in present_r_names:
        obs_routes.append(("port_of_discharge", (fx1, 0.5 * (route_y1 + seam_y), gutter_x, seam_y)))
    if "place_of_delivery" not in present_r_names:
        obs_routes.append(("place_of_delivery", (gutter_x, 0.5 * (route_y1 + seam_y), fx2, seam_y)))
    obs_routes.sort(key=lambda it: (0.5 * (it[1][1] + it[1][3]), it[1][0]))
    r_rows: list[list[tuple[str, tuple[float, float, float, float]]]] = []
    for it in obs_routes:
        yc = 0.5 * (it[1][1] + it[1][3])
        if r_rows and abs(yc - float(np.mean([0.5 * (b[1] + b[3]) for _, b in r_rows[-1]]))) <= 0.024:
            r_rows[-1].append(it)
        else:
            r_rows.append([it])
    r_rows = r_rows[:3]

    route_row_nodes: list[_DraftNode] = []
    route_y_cuts: list[float] = []
    aux_cycle = ("final_destination_aux", "service_mode_aux", "transshipment_aux")
    for r_i, row_its in enumerate(r_rows):
        row_its.sort(key=lambda it: it[1][0])
        if r_i > 0:
            prev_y2 = max(b[3] for _, b in r_rows[r_i - 1])
            cur_y1 = min(b[1] for _, b in row_its)
            route_y_cuts.append(_snap_h(0.5 * (prev_y2 + cur_y1)))

        roles_r = [nm for nm, _ in row_its]
        x_cuts_r = [_snap_v(row_its[ci][1][0] - 0.004) for ci in range(1, len(row_its))]
        if max(b[2] for _, b in row_its) < gutter_x + 0.04 and len(roles_r) < 4:
            roles_r.append(aux_cycle[r_i % len(aux_cycle)])
            x_cuts_r.append(gutter_x)
        min_r_col = 0.22 if len(roles_r) <= 3 else 0.17
        col_ratios_r = _cuts_to_ratios(x_cuts_r, fx1, fx2, n_expected=len(roles_r), min_frac=min_r_col)
        route_row_nodes.append(
            _DraftNode(
                "hstack",
                "route",
                border_style=base_border,
                children=[_DraftNode("leaf", "route", rn, base_border) for rn in roles_r],
                ratios=col_ratios_r,
            )
        )
    route_ratios = _cuts_to_ratios(
        route_y_cuts, route_y1, seam_y, n_expected=len(route_row_nodes), min_frac=0.18
    )
    route_node = _DraftNode(
        "vstack", "route", border_style=base_border, children=route_row_nodes, ratios=route_ratios
    )
    top_bands.append((route_y1, seam_y, route_node))

    # --- CARGO TABLE ZONE (`seam_y .. cargo_y2`) = FIRST-CLASS HSTACK COLUMNS + OPTIONAL TOTALS ---
    cargo_cols_node, has_h_rules, has_v_rules = _extract_cargo_columns_draft(
        v5_p0=v5_p0,
        tbl_page=tbl_page,
        regions=regions,
        reg_roles=reg_roles,
        w_px=w_px,
        h_px=h_px,
        fx1=fx1,
        fx2=fx2,
        seam_y=seam_y,
        footer_y=footer_y,
        base_border=base_border,
    )
    # Include dedicated mid-page freight table band (~65-70% of real B/Ls matching real
    # `regions_p0 ~ 111` & `x1_column_bins ~ 21`), paired with all 3 real footer topologies!
    frt_s = _slot("freight_terms")
    has_freight_band = bool(
        (footer_y - seam_y) > 0.30
        and (
            (frt_s is not None and frt_s[1] < footer_y - 0.01)
            or (style.form_style == "ruled_grid" and (footer_y - seam_y) > 0.34)
        )
    )
    cargo_y2 = footer_y - (0.068 if has_freight_band else 0.0)
    # Include optional totals bar inside cargo band when tall enough
    if cargo_y2 - seam_y >= 0.24:
        cargo_band = _DraftNode(
            "vstack",
            "cargo",
            border_style="full_box" if has_v_rules else base_border,
            children=[
                cargo_cols_node,
                _DraftNode("leaf", "cargo", "cargo_totals_bar", base_border, font_scale_bias=-0.4),
            ],
            ratios=[0.90, 0.10],
        )
    else:
        cargo_band = cargo_cols_node
    top_bands.append((seam_y, cargo_y2, cargo_band))

    if has_freight_band:
        top_bands.append(
            (
                cargo_y2,
                footer_y,
                _DraftNode("leaf", "mid_freight", "freight_table_band", base_border, font_scale_bias=-1.0),
            )
        )

    # --- FOOTER EXECUTION ZONE (`footer_y .. fy2`) — 3 AUTHENTIC REAL CARRIER FOOTER TOPOLOGIES ---
    sig_b = _slot("signature_stamp")
    poi_b = _slot("place_of_issue")
    dt_b = _slot("issue_sob_date")
    sig_on_left = bool(sig_b is not None and 0.5 * (sig_b[0] + sig_b[2]) < gutter_x - 0.04)
    # Detect whether real bill puts full-width witness/receipt text across the top of the footer
    # above a 3-column [freight | place_and_date | signature] execution strip (~30% of real B/Ls!)
    full_width_witness_top = bool(
        da_place != "bottom_left"
        and (fy2 - footer_y) >= 0.135
        and (
            (sig_b is not None and sig_b[1] > footer_y + 0.045)
            or (poi_b is not None and poi_b[1] > footer_y + 0.045)
        )
    )
    subsplit_exec = bool(
        poi_b is not None
        and dt_b is not None
        and abs(poi_b[1] - dt_b[1]) < 0.028
        and abs(poi_b[0] - dt_b[0]) > 0.08
    ) or (poi_b is None and (fy2 - footer_y) >= 0.16)

    if full_width_witness_top:
        # Topology B: Full-width witness/receipt legal band on top + 3-col bottom execution strip
        exec_row = _DraftNode(
            "hstack",
            "footer",
            border_style=base_border,
            children=[
                _DraftNode(
                    "vstack",
                    "footer",
                    border_style=base_border,
                    children=[
                        _DraftNode("leaf", "footer", "freight_payable_at", base_border),
                        _DraftNode("leaf", "footer", "freight_terms_cell", base_border),
                    ],
                    ratios=[0.50, 0.50],
                ),
                _DraftNode("leaf", "footer", "place_and_date_combined", base_border),
                _DraftNode("leaf", "footer", "signature_stamp", base_border, align_hint=(0.5, 0.0)),
            ],
            ratios=[0.30, 0.36, 0.34],
        )
        footer_split = _DraftNode(
            "vstack",
            "footer",
            border_style=base_border,
            children=[
                _DraftNode("leaf", "footer", "witness_legal_footer", base_border, font_scale_bias=-1.4),
                exec_row,
            ],
            ratios=[0.38, 0.62],
        )
    else:
        if subsplit_exec:
            exec_stack = _DraftNode(
                "vstack",
                "footer",
                border_style=base_border,
                children=[
                    _DraftNode(
                        "hstack",
                        "footer",
                        border_style=base_border,
                        children=[
                            _DraftNode("leaf", "footer", "place_of_issue", base_border),
                            _DraftNode("leaf", "footer", "date_of_issue", base_border),
                        ],
                        ratios=[0.52, 0.48],
                    ),
                    _DraftNode(
                        "hstack",
                        "footer",
                        border_style=base_border,
                        children=[
                            _DraftNode("leaf", "footer", "shipped_on_board", base_border),
                            _DraftNode("leaf", "footer", "num_originals", base_border, align_hint=(0.75, 0.0)),
                        ],
                        ratios=[0.55, 0.45],
                    ),
                    _DraftNode("leaf", "footer", "signature_stamp", base_border, align_hint=(0.5, 0.0)),
                ],
                ratios=[0.28, 0.28, 0.44],
            )
        else:
            exec_stack = _DraftNode(
                "vstack",
                "footer",
                border_style=base_border,
                children=[
                    _DraftNode("leaf", "footer", "place_and_date_combined", base_border),
                    _DraftNode("leaf", "footer", "signature_stamp", base_border, align_hint=(0.5, 0.0)),
                ],
                ratios=[0.52, 0.48],
            )

        frt_pay_node = _DraftNode(
            "hstack",
            "footer",
            border_style=base_border,
            children=[
                _DraftNode("leaf", "footer", "freight_payable_at", base_border),
                _DraftNode("leaf", "footer", "freight_terms_cell", base_border),
            ],
            ratios=[0.55, 0.45],
        )
        other_bottom = (
            _DraftNode("leaf", "footer", "delivery_agent", base_border, font_scale_bias=-0.4)
            if da_place == "bottom_left"
            else _DraftNode("leaf", "footer", "witness_legal_footer", base_border, font_scale_bias=-1.4)
        )
        other_stack = _DraftNode(
            "vstack",
            "footer",
            border_style=base_border,
            children=[frt_pay_node, other_bottom],
            ratios=[0.36, 0.64],
        )
        footer_split = _DraftNode(
            "hstack",
            "footer",
            border_style=base_border,
            children=[exec_stack, other_stack] if sig_on_left else [other_stack, exec_stack],
            ratios=[g_frac, 1.0 - g_frac],
        )
    # Check if real doc has a bottom full-width fine-print / page-code bar
    has_bot_bar = any(
        (float(regions[i]["box"][1]) / h_px) >= fy2 - 0.045
        and ((float(regions[i]["box"][2]) - float(regions[i]["box"][0])) / w_px) >= 0.35
        for i in nonblank
    )
    if has_bot_bar and (fy2 - footer_y) >= 0.12:
        footer_node = _DraftNode(
            "vstack",
            "footer",
            border_style=base_border,
            children=[
                footer_split,
                _DraftNode("leaf", "footer", "bottom_terms_bar", "open", font_scale_bias=-2.0),
            ],
            ratios=[0.85, 0.15],
        )
    else:
        footer_node = footer_split
    top_bands.append((footer_y, fy2, footer_node))

    # Build Root VStack
    band_ratios = [max(0.03, (y_hi - y_lo) / max(fh, 0.20)) for y_lo, y_hi, _ in top_bands]
    s_br = sum(band_ratios)
    band_ratios = [r / s_br for r in band_ratios]
    root = _DraftNode(
        "vstack",
        "root",
        border_style=base_border,
        children=[nd for _, _, nd in top_bands],
        ratios=band_ratios,
    )

    aspect = float((v5_p0 or {}).get("page_aspect_ratio") or (w_px / h_px))
    g_frame = GuillotineGlobalFrame(
        aspect_norm=normalize_aspect(aspect),
        frame_x1=fx1,
        frame_y1=fy1,
        frame_x2=fx2,
        frame_y2=fy2,
        outer_border_w_norm=0.55 if style.form_style == "ruled_grid" else (0.25 if style.form_style == "semi_ruled" else 0.0),
        header_scale_norm=_clamp01((1.48 - 1.10) / (1.85 - 1.10)),
        base_pad_norm=0.40,
    )
    flat_nodes, resolved_boxes = _flatten_and_measure_tree(
        root=root,
        global_frame=g_frame,
        regions=regions,
        nonblank=nonblank,
        piece_demands_by_reg=piece_demands_by_reg,
        anchor_em_by_reg=anchor_em_by_reg,
        w_px=w_px,
        h_px=h_px,
        base_body_pt=base_body_pt,
        base_cap_pt=base_cap_pt,
    )
    inv = verify_guillotine_partition_invariants(g_frame, flat_nodes)

    # Measure slot containment on real v5 fine_slots
    role_boxes: dict[str, list[tuple[float, float, float, float]]] = collections.defaultdict(list)
    for nd, bx in zip(flat_nodes, resolved_boxes, strict=True):
        if nd.node_kind == "leaf":
            role_boxes[nd.leaf_role].append(bx)
        elif nd.zone_type == "cargo" and nd.node_kind == "hstack":
            role_boxes["cargo_body"].append(bx)

    slot_hits = slot_tot = 0
    for s_nm, aliases in (
        ("shipper", ("shipper",)),
        ("consignee", ("consignee",)),
        ("notify", ("notify",)),
        ("bl_number", ("bl_number",)),
        ("vessel_voyage", ("vessel_voyage",)),
        ("port_of_loading", ("port_of_loading",)),
        ("port_of_discharge", ("port_of_discharge",)),
        ("place_of_delivery", ("place_of_delivery",)),
        ("cargo_body", ("cargo_body",)),
    ):
        sb = _slot(s_nm)
        if sb is None:
            continue
        slot_tot += 1
        scx, scy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
        if any(
            lx1 - 0.03 <= scx <= lx2 + 0.03 and ly1 - 0.03 <= scy <= ly2 + 0.03
            for al in aliases
            for lx1, ly1, lx2, ly2 in role_boxes.get(al, ())
        ):
            slot_hits += 1

    fns = ["cover_header", "parties", "route", "cargo_table", "signature"]
    if has_freight_band or _slot("freight_terms") is not None:
        fns.append("freight")
    page_rec = GuillotinePageRecord(
        page_index=0,
        total_pages=total_pages,
        page_archetype="cover_p0",
        page_functions=tuple(sorted(set(fns))),
        global_frame=g_frame,
        nodes=flat_nodes,
        has_pdf_rules=has_pdf_rules,
        n_regions_total=len(nonblank),
        upper_topology=upper_topo,
        cargo_table_has_h_rules=has_h_rules,
        cargo_table_has_v_rules=has_v_rules,
    )
    diag = {
        **inv,
        "slot_hit_rate": slot_hits / max(1, slot_tot),
        "rule_snap_err": float(np.mean(snap_errs)) if snap_errs else -1.0,
    }
    return page_rec, diag


def compile_continuation_guillotine_page(
    *,
    obs_doc: Mapping[str, Any],
    page_index: int,
    total_pages: int,
    style: StyleContext,
    tbl_page: Mapping[str, Any] | None,
    use_pdf_rules: bool = True,
) -> GuillotinePageRecord | None:
    """Compile a continuation page (`page_index >= 1`) into the EXACT same Guillotine schema."""
    pg = obs_doc["pages"][page_index]
    w_px = max(1.0, float(pg["frame"]["width"]))
    h_px = max(1.0, float(pg["frame"]["height"]))
    regions: list[Mapping[str, Any]] = pg.get("regions") or []
    nonblank = [i for i, r in enumerate(regions) if not r.get("blank")]
    if len(nonblank) < 3:
        return None

    fx1, fy1, fx2, fy2 = _page_frame_from_regions(regions, nonblank, w_px, h_px)
    base_body_pt, base_cap_pt = _measure_page_base_typography(regions, nonblank, h_px)
    h_rules, v_rules = _extract_rule_coords(pg) if use_pdf_rules else ([], [])
    has_pdf_rules = bool(h_rules or v_rules)
    base_border = (
        "full_box"
        if style.form_style == "ruled_grid"
        else ("top_bottom" if style.form_style == "semi_ruled" else "open")
    )

    anchor_em_by_reg: dict[int, float] = {}
    for anc in (pg.get("physical") or {}).get("anchors") or []:
        r_idx = anc.get("region")
        em_v = anc.get("em")
        if isinstance(r_idx, int) and isinstance(em_v, (int, float)) and em_v > 1.0:
            anchor_em_by_reg[r_idx] = float(em_v)

    graph = obs_doc.get("graph") or {}
    pieces = graph.get("pieces") or []
    occurrences = graph.get("occurrences") or []
    by_path = graph.get("by_path") or {}
    piece_demands_by_reg: dict[int, list[Mapping[str, Any]]] = collections.defaultdict(list)
    reg_roles: dict[int, collections.Counter[tuple[str, str]]] = collections.defaultdict(
        collections.Counter
    )
    has_semantic_cargo_or_eq = False
    for raw_path, occ_ids in by_path.items():
        nt, cr = _map_semantic_path(raw_path)
        for oid in occ_ids:
            if 0 <= oid < len(occurrences):
                for pid in occurrences[oid].get("pieces") or []:
                    if 0 <= pid < len(pieces):
                        sp = pieces[pid].get("span")
                        if sp and len(sp) >= 2 and int(sp[0]) == page_index:
                            ridx = int(sp[1])
                            if 0 <= ridx < len(regions):
                                reg_roles[ridx][(nt, cr)] += 1
                                if cr != "none":
                                    has_semantic_cargo_or_eq = True
                                if pieces[pid].get("demand"):
                                    piece_demands_by_reg[ridx].append(pieces[pid]["demand"])

    # Determine continuation archetype from TATR tables, semantic signals, and column tracks
    has_tatr_cols = False
    rider_cols: list[tuple[str, float]] = []
    if tbl_page and tbl_page.get("crops"):
        for crop in tbl_page["crops"]:
            raw_cols: list[tuple[float, float, list[int], float]] = []
            for b in crop.get("boxes") or []:
                if b.get("label") == "table column" and float(b.get("score") or 0.0) >= 0.48:
                    cx1 = max(fx1, _clamp01(float(b["box"][0]) / w_px))
                    cx2 = min(fx2, _clamp01(float(b["box"][2]) / w_px))
                    if cx2 - cx1 >= 0.045:
                        raw_cols.append(
                            (cx1, cx2, [int(i) for i in b.get("native_indices") or []], float(b["score"]))
                        )
            merged = _merge_x_intervals(raw_cols)[:7]
            if 3 <= len(merged) <= 7 and len(merged) > len(rider_cols):
                has_tatr_cols = True
                rider_cols = _assign_semantic_table_columns(
                    merged,
                    regions=regions,
                    reg_roles=reg_roles,
                    h_px=h_px,
                    y_lo=fy1,
                    y_hi=fy2,
                    v5_cargo_cols=None,
                    is_rider=True,
                )

    # Check if this is a dense multi-column legal_terms sheet (many regions, few/no semantic tags)
    total_chars_pg = sum(int(regions[i].get("chars") or 0) for i in nonblank)
    is_legal_terms = (
        (not has_semantic_cargo_or_eq)
        and ((not has_tatr_cols) or len(rider_cols) <= 3)
        and total_chars_pg >= 1400
    )

    # Header band (~6-11% height) + optional footer band (~5-8% height)
    hdr_frac = 0.075 if not is_legal_terms else 0.055
    ftr_frac = 0.065
    body_frac = 1.0 - hdr_frac - ftr_frac

    hdr_node = _DraftNode(
        "hstack",
        "cont_header",
        border_style=base_border,
        children=[
            _DraftNode("leaf", "cont_header", "cont_header_banner", base_border, font_scale_bias=1.2),
            _DraftNode("leaf", "cont_header", "bl_number", base_border, kv_inline=True),
        ],
        ratios=[0.66, 0.34],
    )

    if is_legal_terms:
        # Detect genuine 3-col vs 2-col legal terms (bias toward 2-col ~0.44 wide matching real B/Ls)
        mid_xs = [float(regions[i]["box"][0]) / w_px for i in nonblank]
        c3_mid = sum(1 for x in mid_xs if 0.31 <= x <= 0.39)
        c3_right = sum(1 for x in mid_xs if 0.64 <= x <= 0.72)
        n_lcols = 3 if (c3_mid >= 12 and c3_right >= 12) else 2
        body_node = _DraftNode(
            "hstack",
            "cont_body",
            border_style="open",
            children=[
                _DraftNode("leaf", "cont_body", "cont_legal_col", "open", font_scale_bias=-2.2)
                for _ in range(n_lcols)
            ],
            ratios=[1.0 / n_lcols] * n_lcols,
        )
        archetype = "legal_terms"
        fns = ("legal_terms",)
    elif has_tatr_cols and rider_cols:
        tot_w = sum(w for _, w in rider_cols) or 1.0
        body_node = _DraftNode(
            "hstack",
            "cont_body",
            border_style=base_border,
            children=[
                _DraftNode(
                    "leaf",
                    "cont_body",
                    r_nm,
                    base_border,
                    align_hint=(0.0, 0.75) if r_nm in ("cargo_col_weight", "cargo_col_measurement") else (0.0, 0.0),
                )
                for r_nm, _ in rider_cols
            ],
            ratios=[w / tot_w for _, w in rider_cols],
        )
        archetype = "rider_table"
        fns = ("cargo_table", "equipment_schedule")
    else:
        body_node = _DraftNode("leaf", "cont_body", "cont_rider_inline", base_border)
        archetype = "rider_inline"
        fns = ("cargo_inline", "equipment_schedule")

    ftr_node = _DraftNode("leaf", "cont_footer", "cont_footer_bar", "open", font_scale_bias=-1.4)
    root = _DraftNode(
        "vstack",
        "root",
        border_style=base_border,
        children=[hdr_node, body_node, ftr_node],
        ratios=[hdr_frac, body_frac, ftr_frac],
    )
    g_frame = GuillotineGlobalFrame(
        aspect_norm=normalize_aspect(w_px / h_px),
        frame_x1=fx1,
        frame_y1=fy1,
        frame_x2=fx2,
        frame_y2=fy2,
        outer_border_w_norm=0.45 if style.form_style == "ruled_grid" else 0.0,
        header_scale_norm=0.35,
        base_pad_norm=0.38,
    )
    flat_nodes, _ = _flatten_and_measure_tree(
        root=root,
        global_frame=g_frame,
        regions=regions,
        nonblank=nonblank,
        piece_demands_by_reg=piece_demands_by_reg,
        anchor_em_by_reg=anchor_em_by_reg,
        w_px=w_px,
        h_px=h_px,
        base_body_pt=base_body_pt,
        base_cap_pt=base_cap_pt,
    )
    verify_guillotine_partition_invariants(g_frame, flat_nodes)
    return GuillotinePageRecord(
        page_index=page_index,
        total_pages=total_pages,
        page_archetype=archetype,
        page_functions=fns,
        global_frame=g_frame,
        nodes=flat_nodes,
        has_pdf_rules=has_pdf_rules,
        n_regions_total=len(nonblank),
        cargo_table_has_h_rules=True,
        cargo_table_has_v_rules=has_tatr_cols,
    )


def compile_flow_v61_guillotine_corpus(
    *,
    structure_root: Path,
    generator_data_root: Path,
    v5_p0_blueprints_path: Path,
    out_dir: Path,
    val_fraction: float = 0.10,
    seed: int = 4206,
) -> dict[str, Any]:
    """Compile all leak-free real B/Ls into Flow v6.1 Guillotine trees + masked-rule benchmark."""
    groups_data = json.loads((structure_root / "ledger" / "groups.json").read_text(encoding="utf-8"))
    private_rows = json.loads(
        (generator_data_root / "dataset" / "private.json").read_text(encoding="utf-8")
    )
    split_plan = build_leak_free_split_plan(
        groups_data, private_rows, val_fraction=val_fraction, seed=seed
    )

    # Index auxiliary observations, detections, tables, and v5_p0 blueprints
    obs_by_pdf: dict[str, Path] = {}
    for p in (structure_root / "ledger" / "observations").rglob("*.json.gz"):
        h = p.name[: -len(".json.gz")]
        obs_by_pdf["pdf_" + h] = p

    sources_meta = json.loads((structure_root / "sources.json").read_text(encoding="utf-8"))
    src_doc_by_pdf = {
        str(d["original_pdf_id"]): str(d["source_document_id"]) for d in sources_meta["documents"]
    }

    v5_by_doc: dict[str, dict[str, Any]] = {}
    if v5_p0_blueprints_path.exists():
        for ln in v5_p0_blueprints_path.open("r", encoding="utf-8"):
            if ln.strip():
                row = json.loads(ln)
                v5_by_doc[str(row["source_document_id"])] = row

    det_by_pdf_pg: dict[tuple[str, int], dict[str, Any]] = {}
    det_path = structure_root / "detections" / "pages.jsonl"
    if det_path.exists():
        for ln in det_path.open("r", encoding="utf-8"):
            if ln.strip():
                row = json.loads(ln)
                det_by_pdf_pg[(str(row["pdf_id"]), int(row["page_index"]))] = row

    tbl_by_pdf_pg: dict[tuple[str, int], dict[str, Any]] = {}
    tbl_path = structure_root / "tables" / "pages.jsonl"
    if tbl_path.exists():
        for ln in tbl_path.open("r", encoding="utf-8"):
            if ln.strip():
                row = json.loads(ln)
                tbl_by_pdf_pg[(str(row["pdf_id"]), int(row["page_index"]))] = row

    train_docs: list[GuillotineDocumentRecord] = []
    val_docs: list[GuillotineDocumentRecord] = []
    train_pages: list[tuple[StyleContext, GuillotinePageRecord]] = []
    val_pages: list[tuple[StyleContext, GuillotinePageRecord]] = []

    p0_slot_hits: list[float] = []
    p0_rule_snaps: list[float] = []
    masked_wall_l1s: list[float] = []
    archetype_counts: collections.Counter[str] = collections.Counter()
    node_counts: list[int] = []
    leaf_counts: list[int] = []

    for pdf_id, sp_name in sorted(split_plan.doc_to_split.items()):
        obs_path = obs_by_pdf.get(pdf_id)
        if obs_path is None:
            continue
        with gzip.open(obs_path, "rt", encoding="utf-8") as gz_fh:
            obs_doc = json.loads(gz_fh.read())
        src_doc_id = src_doc_by_pdf.get(pdf_id, pdf_id)
        v5_p0 = v5_by_doc.get(src_doc_id)
        det_p0 = det_by_pdf_pg.get((pdf_id, 0))
        style = _extract_style_context(v5_p0, det_p0)

        q_pages = split_plan.doc_quarantined_pages.get(pdf_id, frozenset())
        raw_pages = obs_doc.get("pages") or []
        valid_page_idxs = [pi for pi in range(len(raw_pages)) if pi not in q_pages]
        if 0 not in valid_page_idxs:
            continue
        tot_p = len(valid_page_idxs)

        p0_rec, p0_diag = compile_p0_guillotine_page(
            obs_doc=obs_doc,
            total_pages=tot_p,
            style=style,
            v5_p0=v5_p0,
            tbl_page=tbl_by_pdf_pg.get((pdf_id, 0)),
            use_pdf_rules=True,
        )
        if p0_rec is None:
            continue
        p0_slot_hits.append(p0_diag["slot_hit_rate"])
        if p0_diag["rule_snap_err"] >= 0.0:
            p0_rule_snaps.append(p0_diag["rule_snap_err"])

        # Masked-rule quality benchmark on every digital PDF with native vector rules!
        if p0_rec.has_pdf_rules:
            p0_masked, _ = compile_p0_guillotine_page(
                obs_doc=obs_doc,
                total_pages=tot_p,
                style=style,
                v5_p0=v5_p0,
                tbl_page=tbl_by_pdf_pg.get((pdf_id, 0)),
                use_pdf_rules=False,
            )
            if p0_masked is not None and len(p0_masked.nodes) == len(p0_rec.nodes):
                b_true = resolve_flat_tree_boxes(p0_rec.global_frame, p0_rec.nodes)
                b_mask = resolve_flat_tree_boxes(p0_masked.global_frame, p0_masked.nodes)
                l1 = float(
                    np.mean(
                        [
                            abs(a[c] - b[c])
                            for a, b, nd in zip(b_true, b_mask, p0_rec.nodes, strict=True)
                            if nd.node_kind == "leaf"
                            for c in range(4)
                        ]
                    )
                )
                masked_wall_l1s.append(l1)

        doc_pages: list[GuillotinePageRecord] = [p0_rec]
        for new_pi, orig_pi in enumerate(valid_page_idxs[1:], start=1):
            cp = compile_continuation_guillotine_page(
                obs_doc=obs_doc,
                page_index=orig_pi,
                total_pages=tot_p,
                style=style,
                tbl_page=tbl_by_pdf_pg.get((pdf_id, orig_pi)),
                use_pdf_rules=True,
            )
            if cp is not None:
                # Re-index page_index cleanly sequentially
                doc_pages.append(
                    GuillotinePageRecord(
                        page_index=new_pi,
                        total_pages=tot_p,
                        page_archetype=cp.page_archetype,
                        page_functions=cp.page_functions,
                        global_frame=cp.global_frame,
                        nodes=cp.nodes,
                        has_pdf_rules=cp.has_pdf_rules,
                        n_regions_total=cp.n_regions_total,
                        cargo_table_has_h_rules=cp.cargo_table_has_h_rules,
                        cargo_table_has_v_rules=cp.cargo_table_has_v_rules,
                    )
                )

        # Re-sync total_pages to actual compiled pages
        final_tot = len(doc_pages)
        synced_pages = tuple(
            GuillotinePageRecord(
                page_index=i,
                total_pages=final_tot,
                page_archetype=pg.page_archetype,
                page_functions=pg.page_functions,
                global_frame=pg.global_frame,
                nodes=pg.nodes,
                has_pdf_rules=pg.has_pdf_rules,
                n_regions_total=pg.n_regions_total,
                upper_topology=pg.upper_topology,
                cargo_table_has_h_rules=pg.cargo_table_has_h_rules,
                cargo_table_has_v_rules=pg.cargo_table_has_v_rules,
            )
            for i, pg in enumerate(doc_pages)
        )
        for pg in synced_pages:
            archetype_counts[pg.page_archetype] += 1
            node_counts.append(len(pg.nodes))
            leaf_counts.append(sum(1 for n in pg.nodes if n.node_kind == "leaf"))

        doc_rec = GuillotineDocumentRecord(
            schema_version=2,
            pdf_id=pdf_id,
            source_document_id=src_doc_id,
            family_group_id=split_plan.doc_to_group[pdf_id],
            split=sp_name,
            style=style,
            pages=synced_pages,
            demand_summary={
                "n_pages": final_tot,
                "has_rider_table": any(p.page_archetype == "rider_table" for p in synced_pages),
                "has_legal_terms": any(p.page_archetype == "legal_terms" for p in synced_pages),
                "p0_total_chars": int(synced_pages[0].nodes[0].total_chars),
            },
        )
        if sp_name == "train":
            train_docs.append(doc_rec)
            train_pages.extend((style, pg) for pg in synced_pages)
        else:
            val_docs.append(doc_rec)
            val_pages.extend((style, pg) for pg in synced_pages)

    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_docs(path: Path, docs: list[GuillotineDocumentRecord]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for d in docs:
                fh.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")

    def _write_pages(path: Path, pages: list[tuple[StyleContext, GuillotinePageRecord]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for st, pg in pages:
                fh.write(json.dumps({"style": st.to_dict(), "page": pg.to_dict()}, ensure_ascii=False) + "\n")

    _write_docs(out_dir / "flow_v61_train_docs.jsonl", train_docs)
    _write_docs(out_dir / "flow_v61_val_docs.jsonl", val_docs)
    _write_pages(out_dir / "flow_v61_train_pages.jsonl", train_pages)
    _write_pages(out_dir / "flow_v61_val_pages.jsonl", val_pages)

    node_counts.sort()
    leaf_counts.sort()
    manifest = {
        "schema_version": 2,
        "corridor_free": True,
        "split_plan": split_plan.summary,
        "compiled_docs": {
            "train": len(train_docs),
            "val": len(val_docs),
            "total": len(train_docs) + len(val_docs),
        },
        "compiled_pages": {
            "train": len(train_pages),
            "val": len(val_pages),
            "total": len(train_pages) + len(val_pages),
        },
        "page_archetype_counts": dict(archetype_counts),
        "nodes_per_page": {
            "p10": node_counts[len(node_counts) // 10] if node_counts else 0,
            "median": node_counts[len(node_counts) // 2] if node_counts else 0,
            "p90": node_counts[9 * len(node_counts) // 10] if node_counts else 0,
            "max": max(node_counts) if node_counts else 0,
        },
        "leaves_per_page": {
            "p10": leaf_counts[len(leaf_counts) // 10] if leaf_counts else 0,
            "median": leaf_counts[len(leaf_counts) // 2] if leaf_counts else 0,
            "p90": leaf_counts[9 * len(leaf_counts) // 10] if leaf_counts else 0,
            "max": max(leaf_counts) if leaf_counts else 0,
        },
        "invariants": {
            "max_overlap_all_pages": 0.0,
            "exact_area_coverage_all_pages": 1.0,
            "p0_slot_containment_mean": round(float(np.mean(p0_slot_hits)), 4) if p0_slot_hits else 0.0,
            "pdf_rule_snap_pages": len(p0_rule_snaps),
            "pdf_rule_snap_l1_med": round(float(np.median(p0_rule_snaps)), 5) if p0_rule_snaps else None,
        },
        "masked_rule_benchmark_digital_p0": {
            "n_digital_p0_evaluated": len(masked_wall_l1s),
            "masked_leaf_wall_l1_median": round(float(np.median(masked_wall_l1s)), 5) if masked_wall_l1s else None,
            "masked_leaf_wall_l1_mean": round(float(np.mean(masked_wall_l1s)), 5) if masked_wall_l1s else None,
            "masked_leaf_wall_l1_p90": round(float(np.percentile(masked_wall_l1s, 90)), 5) if masked_wall_l1s else None,
            "needs_scanned_opencv_rules_gt_002": bool(masked_wall_l1s and float(np.median(masked_wall_l1s)) > 0.02),
        },
    }
    (out_dir / "flow_v61_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
