"""Batched Global-Reading-Order Decoder & Gate-A Evaluator for ClerkGPT v2.

Returns `ClerkGeneratedPage` / `ClerkGeneratedLine` instances 100% compatible with
Stage 3 (`clerk_free_canvas_realizer.py`) and `evaluate_gate_a_cpu`.

Key v2 decoding properties:
  - Native row-factorized `same_row -> (same_dy | new_dy) -> x1 -> w -> h` preserving
    exact `same_line_rate` and `row_ymid_diff` while enforcing `x1 >= prev_x2 + 0.003`.
  - Strict Flow v6.1 `home_box` containment for `GROUNDED_TARGET_ATOM` placements (cleanly
    below each cell's printed caption and inside its cell walls).
  - Proactive multi-line slot allocation (`est_lines`) for long addresses / goods descriptions
    so text never squeezes to unreadable micro-font or collides with adjacent target lines.
  - Instance-grouped container emission (`ctr_id + ctr_size_type + ctr_seal + ctr_alloc +
    ctr_vgm + ctr_temp` bound together per container `instance_idx` on both Page 0 and
    Page 1+ rider continuation sheets, either as tabular columns or slash-delimited rows).
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch

from document_ocr.synthesis.flow_v6.clerk_atom_extractor import (
    AUX_FILLER_SUBTYPES,
    FONT_ROLE_NAMES,
    STATIC_FORM_SUBTYPES,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_decode import (
    ClerkGeneratedLine,
    ClerkGeneratedPage,
    _sample_top_p,
    evaluate_gate_a_cpu,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_model import (
    _DOC_TYPE_IDX,
    _FORM_STYLE_IDX,
    _NEG_IDX,
    _TIER_IDX,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_schema import (
    FormGroupSpec,
    build_deterministic_form_groups,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_model import ClerkGPTv2
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_schema import (
    ALIGN_NAMES,
    ATOM_TYPE_TO_ID,
    H_BIN_CENTERS,
    MAX_FORM_LEAVES,
    MAX_INSTANCE_IDX,
    MAX_INVENTORY_SLOTS,
    MULTILINE_ATOM_TYPES,
    N_XYW_BINS,
    NEW_DY_BIN_CENTERS,
    NON_TARGET_SUBTYPE_TO_ID,
    NON_TARGET_SUBTYPES,
    PAGE_ARCHETYPE_INDEX,
    V2_EVENT_LAYER_TO_ID,
    V2_MAX_SEQ_LEN,
    V2_OUT_LAYER_TO_FULL_ID,
    InventorySlot,
    decode_chars_bin,
    decode_h_bin,
    decode_new_dy_bin,
    decode_same_dy_bin,
    decode_xyw_bin,
    encode_inv_count_bucket,
    resolve_page_home_boxes,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    LEAF_ROLE_INDEX,
    ZONE_TYPE_INDEX,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext

_STATIC_SUBTYPE_IDS: tuple[int, ...] = tuple(NON_TARGET_SUBTYPE_TO_ID[s] for s in STATIC_FORM_SUBTYPES)
_AUX_SUBTYPE_IDS: tuple[int, ...] = tuple(NON_TARGET_SUBTYPE_TO_ID[s] for s in AUX_FILLER_SUBTYPES)
_CTR_ATOM_ORDER: dict[str, int] = {
    "ctr_id": 0,
    "ctr_size_type": 1,
    "ctr_seal": 2,
    "ctr_alloc": 3,
    "ctr_vgm": 4,
    "ctr_temp": 5,
}
_PARTY_ROLE_PREFIXES: tuple[str, ...] = (
    "shipper",
    "consignee",
    "notify",
    "delivery_agent",
    "forwarding_agent",
    "consolidator",
)
_PARTY_SUB_RANK: dict[str, int] = {
    "name": 0,
    "same_as": 0,
    "addr": 1,
    "id": 2,
    "contact": 3,
}
_CAPTION_HEADROOM: float = 0.0145  # Clean top margin reserved for the Blank Form cell caption
_LINE_PITCH: float = 0.0122  # Crisp vertical pitch between wrapped lines (~8.2pt + leading)
_LINE_H_DEFAULT: float = 0.0102


def _party_role_and_rank(atom_type: str) -> tuple[str, int] | None:
    """Return `(party_role, canonical_sub_rank)` if `atom_type` belongs to a party address block."""
    for role in _PARTY_ROLE_PREFIXES:
        pfx = f"{role}_"
        if atom_type.startswith(pfx):
            sub = atom_type[len(pfx) :]
            if sub in _PARTY_SUB_RANK:
                return role, _PARTY_SUB_RANK[sub]
    return None


def compute_page_collision_stats(pages: list[ClerkGeneratedPage]) -> dict[str, float]:
    """Measure exact pairwise non-rotated box overlap rate across generated pages."""
    tot_lines = 0
    colliding_lines = 0
    tot_pairs = 0
    for gp in pages:
        boxes = [ln.box for ln in gp.lines if not ln.is_rotated and (ln.box[3] - ln.box[1]) <= 0.10]
        n = len(boxes)
        tot_lines += n
        hit = [False] * n
        for i in range(n):
            ax1, ay1, ax2, ay2 = boxes[i]
            for j in range(i + 1, n):
                bx1, by1, bx2, by2 = boxes[j]
                ix = min(ax2, bx2) - max(ax1, bx1)
                iy = min(ay2, by2) - max(ay1, by1)
                if ix > 0.004 and iy > 0.002:
                    hit[i] = True
                    hit[j] = True
                    tot_pairs += 1
        colliding_lines += sum(hit)
    return {
        "total_lines": float(tot_lines),
        "colliding_lines": float(colliding_lines),
        "colliding_line_rate": colliding_lines / max(1, tot_lines),
        "colliding_pairs_per_page": tot_pairs / max(1, len(pages)),
    }


def _prepare_v2_encoder_batch(
    items: list[tuple[GuillotinePageRecord, StyleContext, list[InventorySlot]]],
    device: torch.device,
) -> tuple[
    dict[str, torch.Tensor],
    list[list[FormGroupSpec]],
    list[list[tuple[float, float, float, float]]],
    list[list[list[tuple[float, float, float, float]]]],
]:
    bsz = len(items)
    all_groups: list[list[FormGroupSpec]] = []
    all_leaves: list[list[tuple[int, int, tuple[float, float, float, float]]]] = []
    all_homes: list[list[tuple[float, float, float, float]]] = []
    all_eligs: list[list[list[tuple[float, float, float, float]]]] = []

    for g_pg, _st, inv in items:
        grps, _ = build_deterministic_form_groups(g_pg)
        all_groups.append(grps)
        resolved = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
        lfs = [
            (ZONE_TYPE_INDEX.get(nd.zone_type, 0), LEAF_ROLE_INDEX.get(nd.leaf_role, 0), resolved[ni])
            for ni, nd in enumerate(g_pg.nodes)
            if nd.node_kind == "leaf"
        ]
        all_leaves.append(lfs[:MAX_FORM_LEAVES])
        homes, eligs = resolve_page_home_boxes(g_pg, inv[:MAX_INVENTORY_SLOTS])
        all_homes.append(homes)
        all_eligs.append(eligs)

    max_l = max(1, max(len(lf) for lf in all_leaves))
    max_i = max(1, max(len(inv[:MAX_INVENTORY_SLOTS]) for _, _, inv in items))

    batch: dict[str, torch.Tensor] = {
        "style_ids": torch.zeros((bsz, 7), dtype=torch.long, device=device),
        "leaf_zone": torch.zeros((bsz, max_l), dtype=torch.long, device=device),
        "leaf_role": torch.zeros((bsz, max_l), dtype=torch.long, device=device),
        "leaf_box": torch.zeros((bsz, max_l, 4), dtype=torch.float32, device=device),
        "leaf_valid": torch.zeros((bsz, max_l), dtype=torch.bool, device=device),
        "inv_atom": torch.zeros((bsz, max_i), dtype=torch.long, device=device),
        "inv_inst": torch.zeros((bsz, max_i), dtype=torch.long, device=device),
        "inv_req": torch.zeros((bsz, max_i), dtype=torch.long, device=device),
        "inv_cont": torch.zeros((bsz, max_i, 4), dtype=torch.float32, device=device),
        "inv_home_box": torch.zeros((bsz, max_i, 4), dtype=torch.float32, device=device),
        "inv_valid": torch.zeros((bsz, max_i), dtype=torch.bool, device=device),
    }

    for bi, (g_pg, st, inv) in enumerate(items):
        inv_c = inv[:MAX_INVENTORY_SLOTS]
        batch["style_ids"][bi] = torch.tensor(
            [
                _FORM_STYLE_IDX.get(st.form_style, 0),
                _TIER_IDX.get(st.carrier_tier, 0),
                _DOC_TYPE_IDX.get(st.document_type, 0),
                _NEG_IDX.get(st.negotiability, 0),
                PAGE_ARCHETYPE_INDEX.get(g_pg.page_archetype, 0),
                min(7, int(g_pg.page_index)),
                encode_inv_count_bucket(len(inv_c)),
            ],
            dtype=torch.long,
            device=device,
        )
        for li, (zid, rid, bx) in enumerate(all_leaves[bi]):
            batch["leaf_zone"][bi, li] = zid
            batch["leaf_role"][bi, li] = rid
            batch["leaf_box"][bi, li] = torch.tensor(bx, dtype=torch.float32, device=device)
            batch["leaf_valid"][bi, li] = True
        for si, s in enumerate(inv_c):
            batch["inv_atom"][bi, si] = ATOM_TYPE_TO_ID.get(s.atom_type, 0)
            batch["inv_inst"][bi, si] = min(MAX_INSTANCE_IDX, s.instance_idx)
            batch["inv_req"][bi, si] = int(s.required)
            batch["inv_cont"][bi, si] = torch.tensor(
                [
                    math.log1p(max(1, s.total_chars)) / 5.0,
                    float(s.est_width_norm),
                    float(s.digit_frac),
                    min(1.0, float(s.est_lines) / 6.0),
                ],
                dtype=torch.float32,
                device=device,
            )
            batch["inv_home_box"][bi, si] = torch.tensor(all_homes[bi][si], dtype=torch.float32, device=device)
            batch["inv_valid"][bi, si] = True

    return batch, all_groups, all_homes, all_eligs


def _assign_group_for_box(
    box: tuple[float, float, float, float],
    groups: list[FormGroupSpec],
) -> tuple[int, str]:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    for g in groups:
        if g.group_kind == "page_margin":
            continue
        gx1, gy1, gx2, gy2 = g.box
        if gx1 - 0.008 <= cx <= gx2 + 0.008 and gy1 - 0.008 <= cy <= gy2 + 0.008:
            return g.group_idx, g.tag
    return groups[-1].group_idx, groups[-1].tag


def _resolve_cargo_column_x_bands(g_pg: GuillotinePageRecord) -> dict[str, tuple[float, float]]:
    """Extract horizontal `(x1, x2)` bands of cargo table columns when present on the Blank Form."""
    resolved = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
    bands: dict[str, tuple[float, float]] = {}
    for ni, nd in enumerate(g_pg.nodes):
        if nd.node_kind == "leaf" and nd.leaf_role.startswith("cargo_col_"):
            bx = resolved[ni]
            bands[nd.leaf_role] = (bx[0], bx[2])
    return bands


def _caption_headroom_for_box(atom_type: str, box_w: float, box_h: float) -> float:
    """Return vertical top margin inside a Blank Form leaf cell so text clears its printed caption."""
    if atom_type == "carrier_name":
        if box_w >= 0.50:
            return 0.0055  # Wide header banner: title on left half, carrier name on right half
        return min(0.025, max(0.017, box_h * 0.42))
    # Caption sits at y1+0.0018..y1+0.0106 -> 0.0128 guarantees >= 5px vertical clearance even in thin cells!
    return max(0.0128, min(_CAPTION_HEADROOM, box_h * 0.38))


def _atom_preferred_x_band(
    atom_type: str,
    home_box: tuple[float, float, float, float],
    col_bands: dict[str, tuple[float, float]],
) -> tuple[float, float]:
    """Return clean `(x1, x2)` inside the atom's semantic column/cell (prevents weight in marks col, etc.)."""
    hx1, _hy1, hx2, _hy2 = home_box
    if atom_type == "carrier_name" and (hx2 - hx1) >= 0.50:
        # Wide top header banner: Blank Form prints doc title on left 48%, carrier brand goes right 50%
        return (hx1 + 0.50 * (hx2 - hx1), hx2)
    if atom_type == "goods_gross_wt" and "cargo_col_weight" in col_bands:
        return col_bands["cargo_col_weight"]
    if atom_type == "goods_vol" and "cargo_col_measurement" in col_bands:
        return col_bands["cargo_col_measurement"]
    if atom_type == "goods_pkgs" and "cargo_col_packages" in col_bands:
        return col_bands["cargo_col_packages"]
    if atom_type in ("goods_desc", "goods_hs", "goods_dg", "goods_handling", "goods_origin", "goods_net_wt"):
        if "cargo_col_description" in col_bands:
            return col_bands["cargo_col_description"]
        if hx2 - hx1 > 0.65:
            return (hx1 + 0.24 * (hx2 - hx1), hx1 + 0.72 * (hx2 - hx1))
    if atom_type == "goods_marks" and "cargo_col_marks" in col_bands:
        return col_bands["cargo_col_marks"]
    if atom_type.startswith("delivery_agent_") and (hx2 - hx1) > 0.65:
        # Never dump delivery agent into left Marks column if it fell back to cargo_canvas!
        return (hx1 + 0.48 * (hx2 - hx1), hx2 - 0.005)
    return (hx1, hx2)


def _boxes_collide_any(
    cand: tuple[float, float, float, float],
    placed_boxes: list[tuple[tuple[float, float, float, float], bool, int]],
    *,
    targets_only: bool = True,
) -> bool:
    for pbx, p_is_tgt, _ in placed_boxes:
        if targets_only and not p_is_tgt:
            continue
        if min(cand[2], pbx[2]) - max(cand[0], pbx[0]) > 0.004 and min(cand[3], pbx[3]) - max(cand[1], pbx[1]) > 0.0015:
            return True
    return False


def _find_free_block_inside_box(
    *,
    x_band: tuple[float, float],
    y_band: tuple[float, float],
    placed_boxes: list[tuple[tuple[float, float, float, float], bool, int]],
    est_w: float,
    n_lines: int = 1,
    line_h: float = _LINE_H_DEFAULT,
    pitch: float = _LINE_PITCH,
    cap_headroom: float = _CAPTION_HEADROOM,
    preferred_x1: float | None = None,
    preferred_y1: float | None = None,
) -> list[tuple[float, float, float, float]]:
    """Find `n_lines` cleanly stacked non-overlapping lines inside `(x_band, y_band)` preserving natural `x1`."""
    bx1, bx2 = x_band
    by1, by2 = y_band
    avail_w = max(0.035, bx2 - bx1 - 0.008)
    base_x1 = min(0.955, max(0.015, bx1 + 0.005))
    if preferred_x1 is not None and base_x1 <= preferred_x1 <= min(bx2 - 0.045, bx1 + max(0.04, (bx2 - bx1) * 0.35)):
        x1 = preferred_x1
        avail_w = max(0.035, bx2 - x1 - 0.004)
    else:
        x1 = base_x1
    w = max(0.032, min(avail_w, max(est_w, min(avail_w, 0.14))))
    if x1 + w > min(0.965, bx2 - 0.002):
        w = max(0.030, min(0.965, bx2 - 0.002) - x1)

    tot_h = (n_lines - 1) * pitch + line_h
    y_start_min = by1 + cap_headroom
    y_max_top = max(y_start_min, min(0.985 - tot_h, by2 - tot_h - 0.002))

    # Try preferred_y1 first if it lies cleanly inside the box
    candidates_y: list[float] = []
    if preferred_y1 is not None and y_start_min - 0.002 <= preferred_y1 <= y_max_top + 0.004:
        candidates_y.append(max(y_start_min, min(y_max_top, preferred_y1)))
    yc = y_start_min
    while yc <= y_max_top + 0.006:
        candidates_y.append(yc)
        yc += pitch

    for y0 in candidates_y:
        block_rect = (x1, y0, min(0.985, x1 + w), min(0.992, y0 + tot_h))
        if not _boxes_collide_any(block_rect, placed_boxes, targets_only=True):
            return [
                (x1, y0 + j * pitch, min(0.985, x1 + w), min(0.992, y0 + j * pitch + line_h))
                for j in range(n_lines)
            ]

    # Fallback: stack directly below the lowest overlapping target inside y_band (up to frame bottom)
    max_y2_in_x = y_start_min
    for pbx, p_is_tgt, _ in placed_boxes:
        if not p_is_tgt:
            continue
        if min(x1 + w, pbx[2]) - max(x1, pbx[0]) > 0.004 and pbx[1] >= by1 - 0.01 and pbx[1] <= by2 + 0.04:
            max_y2_in_x = max(max_y2_in_x, pbx[3] + 0.0025)
    y0 = min(0.988 - tot_h, max(y_start_min, max_y2_in_x))
    return [
        (x1, y0 + j * pitch, min(0.985, x1 + w), min(0.992, y0 + j * pitch + line_h))
        for j in range(n_lines)
    ]


def _required_lines_for_slot(
    slot: InventorySlot,
    box_w: float,
    box_h: float,
    cap_headroom: float,
) -> int:
    """Compute exact readable line count so long addresses/descriptions never squeeze below ~7pt or spill out of thin cells."""
    # At ~8pt on A4 (595pt width), average char is ~4.4pt -> ~110 chars per full page width with margins
    chars_per_line = max(18, int(box_w * 110.0))
    if slot.atom_type not in MULTILINE_ATOM_TYPES and slot.total_chars <= max(32, int(chars_per_line * 1.20)):
        return 1
    if slot.total_chars <= int(chars_per_line * 1.05):
        return 1
    max_fit = max(1, int((box_h - cap_headroom - 0.002) / _LINE_PITCH))
    if slot.atom_type in ("goods_desc", "goods_marks", "goods_dg"):
        max_cap = min(8, max(2, max_fit))
    elif slot.atom_type.endswith("_addr"):
        max_cap = min(4, max(1, max_fit - 1))
    else:
        max_cap = min(3, max_fit)
    need = math.ceil(slot.total_chars / chars_per_line)
    return max(1, min(max_cap, need))


_CTR_COL_WEIGHT: dict[str, float] = {
    "ctr_id": 1.15,
    "ctr_size_type": 0.65,
    "ctr_seal": 1.05,
    "ctr_alloc": 1.65,
    "ctr_vgm": 0.90,
    "ctr_temp": 0.80,
}


_CTR_COL_PREFS: dict[str, tuple[str, ...]] = {
    "ctr_id": ("cargo_col_container", "cargo_col_marks"),
    "ctr_seal": ("cargo_col_seal", "cargo_col_marks", "cargo_col_other"),
    "ctr_alloc": ("cargo_col_packages", "cargo_col_description", "cargo_col_weight", "cargo_col_other"),
    "ctr_size_type": ("cargo_col_description", "cargo_col_other", "cargo_col_marks", "cargo_col_packages"),
    "ctr_vgm": ("cargo_col_weight", "cargo_col_measurement", "cargo_col_other"),
    "ctr_temp": ("cargo_col_measurement", "cargo_col_other", "cargo_col_description"),
}


def _resolve_native_ctr_tracks(
    page_ctr_cols: list[str],
    col_bands: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]] | None:
    """Map container atoms into Flow v6.1's OWN vertical table columns when `cargo_col_container` exists."""
    if "cargo_col_container" not in col_bands or len(col_bands) < len(page_ctr_cols):
        return None
    used_roles: set[str] = set()
    tracks: dict[str, tuple[float, float]] = {}
    all_cols_lr = sorted(col_bands.items(), key=lambda kv: kv[1][0])
    # Assign high-affinity columns first (id, seal, alloc, vgm) before flexible columns (size_type, temp)
    assign_order = sorted(
        page_ctr_cols,
        key=lambda a: {"ctr_id": 0, "ctr_seal": 1, "ctr_alloc": 2, "ctr_vgm": 3, "ctr_size_type": 4, "ctr_temp": 5}.get(a, 9),
    )
    for at in assign_order:
        chosen_role: str | None = None
        for pref in _CTR_COL_PREFS.get(at, ()):
            if pref in col_bands and pref not in used_roles:
                chosen_role = pref
                break
        if chosen_role is None:
            for r_k, _b in all_cols_lr:
                if r_k not in used_roles:
                    chosen_role = r_k
                    break
        if chosen_role is None:
            return None
        used_roles.add(chosen_role)
        cx1, cx2 = col_bands[chosen_role]
        tracks[at] = (cx1 + 0.004, max(0.036, cx2 - cx1 - 0.008))
    return tracks


def _emit_atomic_party_block(
    *,
    p_slots: list[int],
    inv: list[InventorySlot],
    home_box: tuple[float, float, float, float],
    col_bands: dict[str, tuple[float, float]],
    placed_boxes: list[tuple[tuple[float, float, float, float], bool, int]],
    groups: list[FormGroupSpec],
    emitted_lines: list[ClerkGeneratedLine | None],
    pred_x1: float | None = None,
    pred_y1: float | None = None,
) -> tuple[float, float]:
    """Emit a full Party block (`NAME -> ADDRESS (wrapped) -> TAX/VAT ID -> TEL/EMAIL`) anchored to ClerkGPT's `(x1, y1)`."""
    first_role_info = _party_role_and_rank(inv[p_slots[0]].atom_type)
    p_role = first_role_info[0] if first_role_info else "shipper"
    n_names = sum(1 for si in p_slots if inv[si].atom_type.endswith("_name"))
    if p_role == "notify" and n_names > 1:
        ordered = sorted(
            p_slots,
            key=lambda si: (inv[si].instance_idx, (_party_role_and_rank(inv[si].atom_type) or ("", 9))[1], si),
        )
    else:
        ordered = sorted(
            p_slots,
            key=lambda si: ((_party_role_and_rank(inv[si].atom_type) or ("", 9))[1], inv[si].instance_idx, si),
        )

    xb = _atom_preferred_x_band(inv[ordered[0]].atom_type, home_box, col_bands)
    bx1, bx2 = xb
    by1, by2 = home_box[1], home_box[3]
    box_h = max(0.025, by2 - by1)
    cap_head = _caption_headroom_for_box(inv[ordered[0]].atom_type, bx2 - bx1, box_h)

    # Respect ClerkGPT's natural horizontal indent inside the party box (avoids rigid x1=0.04 grid spike!)
    use_px1 = (
        pred_x1
        if (pred_x1 is not None and bx1 + 0.003 <= pred_x1 <= bx1 + min(0.08, (bx2 - bx1) * 0.22))
        else None
    )
    eff_box_w = max(0.08, bx2 - (use_px1 or (bx1 + 0.005)) - 0.004)

    # Plan line counts for every sub-atom so the whole party block stacks cleanly without spilling!
    plan_items: list[tuple[int, int, float]] = []
    tot_lines = 0
    for si in ordered:
        s = inv[si]
        nl = _required_lines_for_slot(s, eff_box_w, box_h, cap_head)
        if s.atom_type.endswith("_name"):
            nl = min(2, nl)
        elif s.atom_type.endswith(("_id", "_contact")):
            nl = 1
        est_w = min(eff_box_w, max(0.08, (s.total_chars / max(1, nl)) * 0.0082))
        plan_items.append((si, nl, est_w))
        tot_lines += nl

    # Compress pitch gently if a very tall party (e.g. name + 3-line addr + 2 IDs + 3 contacts) is tight
    avail_h = max(0.015, box_h - cap_head - 0.003)
    pitch = _LINE_PITCH
    line_h = 0.0098
    if tot_lines > 1 and (tot_lines - 1) * pitch + line_h > avail_h:
        pitch = max(0.0096, (avail_h - 0.0086) / max(1, tot_lines - 1))
        line_h = min(0.0096, max(0.0084, pitch - 0.0010))
    tot_h = (tot_lines - 1) * pitch + line_h
    use_py1 = (
        pred_y1
        if (pred_y1 is not None and by1 + cap_head <= pred_y1 <= by2 - tot_h - 0.002)
        else (by1 + cap_head)
    )

    block_boxes = _find_free_block_inside_box(
        x_band=xb,
        y_band=(by1, by2),
        placed_boxes=placed_boxes,
        est_w=eff_box_w,
        n_lines=tot_lines,
        line_h=line_h,
        pitch=pitch,
        cap_headroom=cap_head,
        preferred_x1=use_px1,
        preferred_y1=use_py1,
    )
    cursor_ln = 0
    for si, nl, est_w in plan_items:
        s = inv[si]
        is_name = s.atom_type.endswith("_name") or s.atom_type == "notify_same_as"
        for j_ln in range(nl):
            raw_bx = block_boxes[cursor_ln]
            cursor_ln += 1
            x1 = raw_bx[0]
            x2 = min(raw_bx[2], max(x1 + 0.06, x1 + est_w + 0.02))
            bx_j = (x1, raw_bx[1], x2, raw_bx[3])
            g_idx, g_tag = _assign_group_for_box(bx_j, groups)
            eidx = len(emitted_lines)
            emitted_lines.append(
                ClerkGeneratedLine(
                    group_idx=g_idx,
                    group_tag=g_tag,
                    layer="GROUNDED_TARGET_ATOM",
                    subtype="target",
                    slot_indices=(si,),
                    is_continuation=(j_ln > 0),
                    chars_est=max(4, s.total_chars // max(1, nl)),
                    box=bx_j,
                    font_role="typed_bold" if is_name else "typed_reg",
                    align="left",
                    is_rotated=False,
                )
            )
            placed_boxes.append((bx_j, True, eidx))
    return block_boxes[0][1], block_boxes[-1][3]


def _emit_instance_grouped_container_row(
    *,
    c_slots: list[int],
    inv: list[InventorySlot],
    page_ctr_cols: list[str],
    col_bands: dict[str, tuple[float, float]],
    home_box: tuple[float, float, float, float],
    placed_boxes: list[tuple[tuple[float, float, float, float], bool, int]],
    tabular_mode: bool,
    reserve_header_row: bool,
    cap_headroom: float,
    preferred_y1: float | None,
    groups: list[FormGroupSpec],
    emitted_lines: list[ClerkGeneratedLine | None],
) -> tuple[float, float]:
    """Emit all attributes of ONE container `instance_idx` coherently on the same row (tabular or slash-merged).

    Uses Flow v6.1 native equipment columns when available (zero crossing of vertical table borders!),
    else proportional page-consistent column tracks across `page_ctr_cols`.
    Returns `(row_y1, row_y2)` so caller updates cursor cleanly.
    """
    ordered = sorted(c_slots, key=lambda si: (_CTR_ATOM_ORDER.get(inv[si].atom_type, 99), si))
    hx1, hy1, hx2, hy2 = home_box
    span_w = max(0.35, hx2 - hx1 - 0.012)
    h = 0.0104

    if tabular_mode and len(page_ctr_cols) >= 2:
        native_tracks = _resolve_native_ctr_tracks(page_ctr_cols, col_bands)
        eff_reserve = reserve_header_row and (native_tracks is None)
        row_boxes = _find_free_block_inside_box(
            x_band=(hx1, hx2),
            y_band=(hy1, hy2),
            placed_boxes=placed_boxes,
            est_w=span_w,
            n_lines=2 if eff_reserve else 1,
            line_h=h,
            pitch=0.0145,
            cap_headroom=cap_headroom,
            preferred_y1=preferred_y1,
        )
        y1 = row_boxes[1][1] if eff_reserve else row_boxes[0][1]
        if native_tracks is not None:
            col_tracks = native_tracks
        else:
            weights = [_CTR_COL_WEIGHT.get(at, 1.0) for at in page_ctr_cols]
            tot_wt = sum(weights) or 1.0
            col_tracks = {}
            cur_x = hx1 + 0.006
            for at, wt in zip(page_ctr_cols, weights, strict=True):
                cw_track = span_w * (wt / tot_wt)
                col_tracks[at] = (cur_x, max(0.042, cw_track - 0.008))
                cur_x += cw_track

        # Group slots sharing the same atom_type (e.g. 2+ seals on one container!) into ONE cell so they NEVER overlap!
        by_at: dict[str, list[int]] = {}
        for si in ordered:
            by_at.setdefault(inv[si].atom_type, []).append(si)

        for at_k, sis in by_at.items():
            cx1, cw_cap = col_tracks.get(at_k, (hx1 + 0.006, 0.12))
            cx1 = min(0.94, cx1)
            comb_chars = sum(inv[si].total_chars for si in sis) + 3 * max(0, len(sis) - 1)
            comb_est_w = sum(inv[si].est_width_norm for si in sis) + 0.02 * max(0, len(sis) - 1)
            cw = max(0.042, min(cw_cap, max(0.062, comb_est_w * 0.92)))
            cx2 = min(hx2 - 0.003, cx1 + cw)
            bx = (cx1, y1, cx2, min(0.992, y1 + h))
            g_idx, g_tag = _assign_group_for_box(bx, groups)
            eidx = len(emitted_lines)
            emitted_lines.append(
                ClerkGeneratedLine(
                    group_idx=g_idx,
                    group_tag=g_tag,
                    layer="GROUNDED_TARGET_ATOM",
                    subtype="target",
                    slot_indices=tuple(sis),
                    is_continuation=False,
                    chars_est=comb_chars,
                    box=bx,
                    # Use crisp typed_bold/typed_reg (never narrow Liberation Mono O/0 confusion on container IDs!)
                    font_role="typed_bold" if at_k == "ctr_id" else "typed_reg",
                    align="left",
                    is_rotated=False,
                )
            )
            placed_boxes.append((bx, True, eidx))
        return y1, y1 + h

    # Slash-delimited compact row (or 2 clean adjacent lines if > 56 chars — e.g. reefer + VGM + seal + alloc!)
    chunks: list[list[int]] = []
    cur_ch: list[int] = []
    cur_len = 0
    for si in ordered:
        sc = inv[si].total_chars
        if cur_ch and cur_len + sc + 3 > 56:
            chunks.append(cur_ch)
            cur_ch = [si]
            cur_len = sc
        else:
            cur_ch.append(si)
            cur_len += sc + (3 if cur_ch[:-1] else 0)
    if cur_ch:
        chunks.append(cur_ch)

    est_w = min(span_w * 0.78, max(0.18, max(sum(inv[si].total_chars for si in ch) for ch in chunks) * 0.0085))
    row_boxes = _find_free_block_inside_box(
        x_band=(hx1, hx1 + min(span_w, max(0.42, est_w + 0.04))),
        y_band=(hy1, hy2),
        placed_boxes=placed_boxes,
        est_w=est_w,
        n_lines=len(chunks),
        line_h=h,
        pitch=_LINE_PITCH,
        cap_headroom=cap_headroom,
        preferred_y1=preferred_y1,
    )
    for ch, bx in zip(chunks, row_boxes, strict=True):
        g_idx, g_tag = _assign_group_for_box(bx, groups)
        eidx = len(emitted_lines)
        emitted_lines.append(
            ClerkGeneratedLine(
                group_idx=g_idx,
                group_tag=g_tag,
                layer="GROUNDED_TARGET_ATOM",
                subtype="target",
                slot_indices=tuple(ch),
                is_continuation=False,
                chars_est=sum(inv[si].total_chars for si in ch) + 3 * max(0, len(ch) - 1),
                box=bx,
                font_role="typed_bold" if inv[ch[0]].atom_type == "ctr_id" else "typed_reg",
                align="left",
                is_rotated=False,
            )
        )
        placed_boxes.append((bx, True, eidx))
    return row_boxes[0][1], row_boxes[-1][3]


@torch.no_grad()
def sample_clerk_v2_pages_batched(
    model: ClerkGPTv2,
    items: list[tuple[GuillotinePageRecord, StyleContext, list[InventorySlot]]],
    *,
    temp_layer: float = 0.90,
    temp_coord: float = 0.85,
    top_p: float = 0.92,
    prior_temp: float = 1.0,
    enforce_completeness: bool = True,
    enforce_same_row_x_order: bool = True,
    evict_colliding_filler: bool = False,
    structured_target_layout: bool = True,
    seed: int = 42,
    z_override: torch.Tensor | None = None,
) -> list[ClerkGeneratedPage]:
    """Decode a batch of B/L pages in Global Reading Order with ClerkGPT v2."""
    if not items:
        return []
    device = next(model.parameters()).device
    model.eval()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    batch, all_groups, all_homes, all_eligs = _prepare_v2_encoder_batch(items, device)
    bsz = len(items)
    max_i = batch["inv_atom"].shape[1]

    enc_out, enc_pad, inv_mem, form_summary = model.encode_form_and_inventory(batch)
    z = (
        z_override.to(device)
        if z_override is not None
        else model.sample_prior_z(form_summary, temperature=prior_temp)
    )
    k_ptr = model.ptr_k(inv_mem)
    z_emb = model.z_proj(z).unsqueeze(1)
    mem = torch.cat([enc_out[:, :1, :] + z_emb, enc_out[:, 1:, :]], dim=1)

    static_mask = torch.full((len(NON_TARGET_SUBTYPES),), float("-inf"), device=device)
    static_mask[list(_STATIC_SUBTYPE_IDS)] = 0.0
    aux_mask = torch.full((len(NON_TARGET_SUBTYPES),), float("-inf"), device=device)
    aux_mask[list(_AUX_SUBTYPE_IDS)] = 0.0
    xyw_centers = torch.linspace(0.0, 1.0, N_XYW_BINS, device=device)
    h_centers = torch.tensor(H_BIN_CENTERS, dtype=torch.float32, device=device)
    ndy_centers = torch.tensor(NEW_DY_BIN_CENTERS, dtype=torch.float32, device=device)

    page_frames = [
        (
            float(g_pg.global_frame.frame_x1),
            float(g_pg.global_frame.frame_y1),
            float(g_pg.global_frame.frame_x2),
            float(g_pg.global_frame.frame_y2),
        )
        for g_pg, _st, _inv in items
    ]
    cargo_col_bands = [_resolve_cargo_column_x_bands(g_pg) for g_pg, _st, _inv in items]
    # Per-page deterministic style choice for container row layout (tabular vs slash-delimited)
    ctr_tabular_per_b = [random.Random(seed + bi * 37).random() < 0.55 for bi in range(bsz)]

    finished = [False] * bsz
    placed_slots: list[set[int]] = [set() for _ in range(bsz)]
    merged_slots: list[set[int]] = [set() for _ in range(bsz)]
    slot_emit_count: list[dict[int, int]] = [{} for _ in range(bsz)]
    slot_last_y2: list[dict[int, float]] = [{} for _ in range(bsz)]
    required_slots: list[list[int]] = [
        [s.slot_idx for s in inv[:MAX_INVENTORY_SLOTS] if s.required]
        for _gpg, _st, inv in items
    ]
    # Pre-index container instance groups, party address blocks, AND page-wide container column schema!
    ctr_groups_by_inst: list[dict[int, list[int]]] = []
    party_groups_by_role: list[dict[str, list[int]]] = []
    page_ctr_cols_per_b: list[list[str]] = []
    for _gpg, _st, inv in items:
        by_inst: dict[int, list[int]] = {}
        by_party: dict[str, list[int]] = {}
        seen_cols: set[str] = set()
        for s in inv[:MAX_INVENTORY_SLOTS]:
            if s.atom_type in _CTR_ATOM_ORDER:
                by_inst.setdefault(s.instance_idx, []).append(s.slot_idx)
                seen_cols.add(s.atom_type)
            else:
                pr = _party_role_and_rank(s.atom_type)
                if pr is not None:
                    by_party.setdefault(pr[0], []).append(s.slot_idx)
        ctr_groups_by_inst.append(by_inst)
        party_groups_by_role.append(by_party)
        page_ctr_cols_per_b.append(sorted(seen_cols, key=lambda a: _CTR_ATOM_ORDER[a]))
    last_ctr_row_y2: list[float | None] = [None] * bsz

    all_boxes_placed: list[list[tuple[tuple[float, float, float, float], bool, int]]] = [[] for _ in range(bsz)]
    emitted_lines: list[list[ClerkGeneratedLine | None]] = [[] for _ in range(bsz)]

    # Running 4D spatial cursor per page: [cur_row_min_y1, cur_row_first_y1, cur_row_max_y2, prev_x2]
    cur_row_min_y1 = [0.0] * bsz
    cur_row_first_y1 = [0.0] * bsz
    cur_row_max_y2 = [0.0] * bsz
    prev_x2 = [0.0] * bsz
    has_emitted = [False] * bsz

    bos_id = V2_EVENT_LAYER_TO_ID["BOS"]
    prev_layer_buf = torch.full((bsz, V2_MAX_SEQ_LEN), bos_id, dtype=torch.long, device=device)
    prev_sub_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_slot_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN, max_i), dtype=torch.float32, device=device)
    prev_cont_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_chars_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_box_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN, 4), dtype=torch.float32, device=device)
    prev_font_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_align_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN), dtype=torch.long, device=device)
    prev_rot_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN), dtype=torch.long, device=device)
    cursor_buf = torch.zeros((bsz, V2_MAX_SEQ_LEN, 4), dtype=torch.float32, device=device)

    for t in range(V2_MAX_SEQ_LEN):
        if all(finished):
            break
        for bi in range(bsz):
            cursor_buf[bi, t, 0] = cur_row_min_y1[bi]
            cursor_buf[bi, t, 1] = cur_row_first_y1[bi]
            cursor_buf[bi, t, 2] = cur_row_max_y2[bi]
            cursor_buf[bi, t, 3] = prev_x2[bi]

        t1 = t + 1
        pos_ids = torch.arange(t1, device=device).unsqueeze(0).expand(bsz, -1).clamp(0, V2_MAX_SEQ_LEN)
        prev_emb = model._embed_step_features(
            layer_id=prev_layer_buf[:, :t1],
            subtype_id=prev_sub_buf[:, :t1],
            slot_multi=prev_slot_buf[:, :t1, :],
            inv_mem=inv_mem,
            is_cont=prev_cont_buf[:, :t1],
            chars_bin=prev_chars_buf[:, :t1],
            box=prev_box_buf[:, :t1, :],
            font_role=prev_font_buf[:, :t1],
            align=prev_align_buf[:, :t1],
            is_rot=prev_rot_buf[:, :t1],
        )
        cur_emb = model.cursor_mlp(cursor_buf[:, :t1, :])
        dec_in = model.dec_in_norm(prev_emb + cur_emb + model.pos_emb(pos_ids) + z_emb)
        causal_mask = torch.triu(torch.ones((t1, t1), dtype=torch.bool, device=device), diagonal=1)
        h_all = model.dec_norm(
            model.decoder(
                tgt=dec_in,
                memory=mem,
                tgt_mask=causal_mask,
                memory_key_padding_mask=enc_pad,
            )
        )
        h_t = h_all[:, -1, :]

        # 1. Layer logits with tight cell-windowed & cursor-triggered completeness masking
        lyr_logits = model.out_layer_head(h_t).clone()
        avail_per_b: list[list[int]] = [[] for _ in range(bsz)]
        overdue_per_b: list[list[int]] = [[] for _ in range(bsz)]
        eos_rescue_per_b: list[bool] = [False] * bsz

        for bi in range(bsz):
            if finished[bi]:
                lyr_logits[bi, :3] = float("-inf")
                continue
            inv = items[bi][2][:MAX_INVENTORY_SLOTS]
            homes = all_homes[bi]
            eligs = all_eligs[bi]
            cy = cur_row_min_y1[bi]
            y_pre = 0.006 if structured_target_layout else 0.045
            y_post = 0.012 if structured_target_layout else 0.035
            avail = []
            for si in range(len(inv)):
                if si not in placed_slots[bi]:
                    if any(eb[1] - y_pre <= cy <= eb[3] + y_post for eb in eligs[si]):
                        avail.append(si)
                elif (
                    not structured_target_layout
                    and inv[si].atom_type in MULTILINE_ATOM_TYPES
                    and inv[si].est_lines >= 2
                    and slot_emit_count[bi].get(si, 0) < inv[si].est_lines
                    and si not in merged_slots[bi]
                    and cy <= slot_last_y2[bi].get(si, -1.0) + 0.024
                    and cy <= homes[si][3] + 0.015
                ):
                    avail.append(si)
            overdue = [
                si
                for si in required_slots[bi]
                if si not in placed_slots[bi]
                and cy >= homes[si][3] - 0.016
                and cy <= homes[si][3] + 0.040
            ]
            rem_req = [si for si in required_slots[bi] if si not in placed_slots[bi]]
            avail_per_b[bi] = avail
            overdue_per_b[bi] = overdue

            if enforce_completeness and rem_req and (V2_MAX_SEQ_LEN - 1 - t) <= len(rem_req) + 1:
                lyr_logits[bi, 0] = float("-inf")
                lyr_logits[bi, 2] = float("-inf")
                lyr_logits[bi, 3] = float("-inf")
                overdue_per_b[bi] = rem_req
                eos_rescue_per_b[bi] = True
            elif enforce_completeness and overdue and cy >= homes[overdue[0]][3] - 0.004:
                lyr_logits[bi, 0] = float("-inf")
                lyr_logits[bi, 2] = float("-inf")
                lyr_logits[bi, 3] = float("-inf")
            else:
                if not avail and not overdue:
                    lyr_logits[bi, 1] = float("-inf")
                if t < 8 and len(inv) > 0:
                    lyr_logits[bi, 3] = float("-inf")

        out_lyr = _sample_top_p(lyr_logits, temperature=temp_layer, top_p=top_p)
        for bi in range(bsz):
            if finished[bi]:
                continue
            rem_req = [si for si in required_slots[bi] if si not in placed_slots[bi]]
            if enforce_completeness and int(out_lyr[bi]) == 3 and rem_req:
                out_lyr[bi] = 1
                overdue_per_b[bi] = rem_req
                eos_rescue_per_b[bi] = True

        full_lyr = torch.tensor([V2_OUT_LAYER_TO_FULL_ID[int(o)] for o in out_lyr.tolist()], dtype=torch.long, device=device)
        h_lyr = h_t + model.layer_emb(full_lyr)

        # 2. Non-target subtype & chars_bin
        sub_logits = model.out_subtype_head(h_lyr)
        for bi in range(bsz):
            ol = int(out_lyr[bi])
            if ol == 0:
                sub_logits[bi] = sub_logits[bi] + static_mask
            elif ol == 2:
                sub_logits[bi] = sub_logits[bi] + aux_mask
        sampled_sub = _sample_top_p(sub_logits, temperature=temp_layer, top_p=top_p)
        sampled_chars = _sample_top_p(model.out_chars_head(h_lyr), temperature=temp_layer, top_p=top_p)

        # 3. Target Inventory pointer selection
        q_ptr = model.ptr_q(h_lyr).unsqueeze(1)
        ptr_logits = torch.bmm(q_ptr, k_ptr.transpose(1, 2)).squeeze(1) / math.sqrt(model.cfg.d_model)
        ptr_probs = torch.sigmoid(ptr_logits)
        cont_probs = torch.sigmoid(model.out_is_cont_head(h_lyr).squeeze(-1))

        chosen_slot_multi = torch.zeros((bsz, max_i), dtype=torch.float32, device=device)
        chosen_slot_lists: list[list[int]] = [[] for _ in range(bsz)]
        chosen_is_cont = torch.zeros((bsz,), dtype=torch.long, device=device)
        atomic_ctr_slots: list[list[int]] = [[] for _ in range(bsz)]
        atomic_party_slots: list[list[int]] = [[] for _ in range(bsz)]

        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) != 1:
                continue
            cand = overdue_per_b[bi] if (enforce_completeness and overdue_per_b[bi]) else avail_per_b[bi]
            if not cand:
                out_lyr[bi] = 3
                full_lyr[bi] = V2_OUT_LAYER_TO_FULL_ID[3]
                continue
            inv = items[bi][2][:MAX_INVENTORY_SLOTS]
            homes = all_homes[bi]
            scores = []
            for si in cand:
                p_s = float(ptr_probs[bi, si].item())
                if si not in placed_slots[bi]:
                    p_s = max(p_s, 1e-4) * 1.20
                if not eos_rescue_per_b[bi] and homes[si][1] - 0.01 <= cur_row_min_y1[bi] <= homes[si][3] + 0.01:
                    p_s *= 1.15
                # On structured rescue/emission, prefer lowest instance_idx for containers so CTR 0, 1, 2... print in order!
                if structured_target_layout and inv[si].atom_type in _CTR_ATOM_ORDER:
                    p_s = max(p_s, 0.05) / (1.0 + 0.25 * inv[si].instance_idx)
                scores.append((p_s, si))
            scores.sort(reverse=True)
            primary = scores[0][1]
            prim_inst = inv[primary].instance_idx
            prim_at = inv[primary].atom_type

            # Atomic instance-grouped container selection: bind ALL unplaced sub-atoms of container `prim_inst`!
            if structured_target_layout and prim_at in _CTR_ATOM_ORDER:
                grp_unplaced = [
                    si for si in ctr_groups_by_inst[bi].get(prim_inst, [primary])
                    if si not in placed_slots[bi]
                ]
                if not grp_unplaced:
                    grp_unplaced = [primary]
                atomic_ctr_slots[bi] = grp_unplaced
                chosen_slot_lists[bi] = grp_unplaced
                for si in grp_unplaced:
                    chosen_slot_multi[bi, si] = 1.0
                    placed_slots[bi].add(si)
                    slot_emit_count[bi][si] = slot_emit_count[bi].get(si, 0) + 1
                continue

            # Atomic Party-Block selection: bind NAME -> ADDRESS -> TAX/VAT ID -> TEL/EMAIL in exact top-down order!
            party_info = _party_role_and_rank(prim_at) if structured_target_layout else None
            if party_info is not None:
                p_role = party_info[0]
                p_unplaced = [
                    si for si in party_groups_by_role[bi].get(p_role, [primary])
                    if si not in placed_slots[bi]
                ]
                if not p_unplaced:
                    p_unplaced = [primary]
                atomic_party_slots[bi] = p_unplaced
                chosen_slot_lists[bi] = p_unplaced
                for si in p_unplaced:
                    chosen_slot_multi[bi, si] = 1.0
                    placed_slots[bi].add(si)
                    slot_emit_count[bi][si] = slot_emit_count[bi].get(si, 0) + 1
                continue

            picked = [primary]
            if (
                not eos_rescue_per_b[bi]
                and primary not in placed_slots[bi]
                and inv[primary].est_lines <= 1
                and inv[primary].total_chars <= 34
            ):
                comb_chars = inv[primary].total_chars
                for p_s, si in scores[1:]:
                    if len(picked) >= 3:
                        break
                    if p_s < 0.52 or si in placed_slots[bi]:
                        continue
                    if inv[si].est_lines > 1 or comb_chars + inv[si].total_chars + 3 > 46:
                        continue
                    at_s = inv[si].atom_type
                    if inv[si].instance_idx == prim_inst and (
                        ({prim_at, at_s} <= {"vessel_name", "voyage_no", "vessel_imo"})
                        or ({prim_at, at_s} <= {"issue_date", "issue_place"})
                        or ({prim_at, at_s} <= {"freight_terms", "freight_place"})
                    ):
                        picked.append(si)
                        comb_chars += inv[si].total_chars + 3

            chosen_slot_lists[bi] = picked
            if len(picked) > 1:
                for si in picked:
                    merged_slots[bi].add(si)
            for si in picked:
                chosen_slot_multi[bi, si] = 1.0
                if si in placed_slots[bi] or (
                    float(cont_probs[bi].item()) > 0.65
                    and inv[si].atom_type in MULTILINE_ATOM_TYPES
                    and slot_emit_count[bi].get(si, 0) > 0
                ):
                    chosen_is_cont[bi] = 1
                placed_slots[bi].add(si)
                slot_emit_count[bi][si] = slot_emit_count[bi].get(si, 0) + 1

        # 4. Row-Factorized Cascaded Coordinate Chain
        is_tgt_t = out_lyr == 1
        slot_cnt = chosen_slot_multi.sum(dim=-1, keepdim=True).clamp_min(1.0)
        inv_ctx = torch.bmm((chosen_slot_multi / slot_cnt).unsqueeze(1), inv_mem).squeeze(1)
        sem_ctx = h_lyr + torch.where(
            is_tgt_t.unsqueeze(-1),
            inv_ctx + model.is_cont_emb(chosen_is_cont),
            model.subtype_emb(sampled_sub) + model.chars_emb(sampled_chars),
        )

        sr_logits = model.same_row_head(sem_ctx).squeeze(-1)
        sr_probs = torch.sigmoid(sr_logits / max(temp_layer, 1e-4))
        b_sr = torch.bernoulli(sr_probs).long() if temp_layer > 1e-4 else (sr_probs >= 0.5).long()
        for bi in range(bsz):
            if (
                finished[bi]
                or int(out_lyr[bi]) == 3
                or not has_emitted[bi]
                or (enforce_same_row_x_order and prev_x2[bi] >= min(0.935, page_frames[bi][2] - 0.032))
            ):
                b_sr[bi] = 0

        ctx_sr = sem_ctx + model.same_row_emb(b_sr)
        sdy_logits = model.same_dy_head(ctx_sr)
        ndy_logits = model.new_dy_head(ctx_sr).clone()
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3 or int(b_sr[bi]) == 1:
                continue
            max_ndy = max(0.0, 0.990 - cur_row_min_y1[bi])
            valid = ndy_centers <= max_ndy + 1e-4
            if bool(valid.any()):
                ndy_logits[bi, ~valid] = float("-inf")

        b_sdy = _sample_top_p(sdy_logits, temperature=temp_coord, top_p=top_p)
        b_ndy = _sample_top_p(ndy_logits, temperature=temp_coord, top_p=top_p)

        e_dy = torch.where(
            (b_sr == 1).unsqueeze(-1),
            model.same_dy_bin_emb(b_sdy),
            model.new_dy_bin_emb(b_ndy),
        )
        ctx_dy = ctx_sr + e_dy

        x1_logits = model.x1_head(ctx_dy).clone()
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3:
                continue
            fx1, _fy1, fx2, _fy2 = page_frames[bi]
            hi_x = min(0.960, fx2 - 0.018)
            lo_x = max(0.0, fx1 - 0.012)
            # Constrain target x1 cleanly into its semantic Flow v6.1 cell/column!
            if structured_target_layout and int(out_lyr[bi]) == 1 and chosen_slot_lists[bi] and not atomic_ctr_slots[bi]:
                si0 = chosen_slot_lists[bi][0]
                hb = all_homes[bi][si0]
                xb = _atom_preferred_x_band(items[bi][2][si0].atom_type, hb, cargo_col_bands[bi])
                lo_x = max(lo_x, xb[0] + 0.003)
                hi_x = min(hi_x, max(lo_x + 0.015, xb[1] - 0.020))
            if enforce_same_row_x_order and int(b_sr[bi]) == 1 and prev_x2[bi] + 0.003 <= hi_x - 0.004:
                lo_x = max(lo_x, prev_x2[bi] + 0.003)
            valid = (xyw_centers >= lo_x) & (xyw_centers <= hi_x)
            if bool(valid.any()):
                x1_logits[bi, ~valid] = float("-inf")
        b_x1 = _sample_top_p(x1_logits, temperature=temp_coord, top_p=top_p)
        e_x1 = model.x1_bin_emb(b_x1)

        w_logits = model.w_head(ctx_dy + e_x1).clone()
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3:
                continue
            x1_v = float(xyw_centers[int(b_x1[bi])].item())
            right_cap = page_frames[bi][2] + 0.002
            if structured_target_layout and int(out_lyr[bi]) == 1 and chosen_slot_lists[bi] and not atomic_ctr_slots[bi]:
                si0 = chosen_slot_lists[bi][0]
                xb = _atom_preferred_x_band(items[bi][2][si0].atom_type, all_homes[bi][si0], cargo_col_bands[bi])
                right_cap = min(right_cap, xb[1] - 0.003)
            max_w = max(0.014, min(1.0 - x1_v, right_cap - x1_v))
            min_w = 0.006
            if int(out_lyr[bi]) == 1 and chosen_slot_lists[bi]:
                inv = items[bi][2][:MAX_INVENTORY_SLOTS]
                est_line_ch = sum(
                    inv[si].total_chars / max(1, inv[si].est_lines if inv[si].atom_type in MULTILINE_ATOM_TYPES else 1)
                    for si in chosen_slot_lists[bi]
                )
                min_w = min(max_w * 0.92, min(0.42, max(0.022, est_line_ch * 0.0052)))
            valid = (xyw_centers >= min_w) & (xyw_centers <= max_w)
            if bool(valid.any()):
                w_logits[bi, ~valid] = float("-inf")
        b_w = _sample_top_p(w_logits, temperature=temp_coord, top_p=top_p)
        e_w = model.w_bin_emb(b_w)

        h_logits = model.h_head(ctx_dy + e_x1 + e_w).clone()
        for bi in range(bsz):
            if finished[bi] or int(out_lyr[bi]) == 3:
                continue
            sr_b = int(b_sr[bi])
            y1_v = (
                cur_row_first_y1[bi] + decode_same_dy_bin(int(b_sdy[bi]))
                if sr_b == 1
                else cur_row_min_y1[bi] + decode_new_dy_bin(int(b_ndy[bi]))
            )
            max_h = max(0.005, 1.0 - max(0.0, y1_v))
            valid = h_centers <= max_h
            if bool(valid.any()):
                h_logits[bi, ~valid] = float("-inf")
        b_h = _sample_top_p(h_logits, temperature=temp_coord, top_p=top_p)
        e_h = model.h_bin_emb(b_h)

        sty_ctx = ctx_dy + e_x1 + e_w + e_h
        b_font = _sample_top_p(model.out_font_head(sty_ctx), temperature=temp_layer, top_p=top_p)
        b_align = _sample_top_p(model.out_align_head(sty_ctx), temperature=temp_layer, top_p=top_p)
        b_rot = (torch.sigmoid(model.out_rot_head(sty_ctx).squeeze(-1)) > 0.5).long()

        # Record emitted lines & advance exact 4D cursor
        for bi in range(bsz):
            if finished[bi]:
                continue
            ol = int(out_lyr[bi])
            if ol == 3:
                finished[bi] = True
                continue

            sr_b = int(b_sr[bi])
            x1 = min(0.990, decode_xyw_bin(int(b_x1[bi])))
            if sr_b == 1:
                y1 = max(0.0, min(0.992, cur_row_first_y1[bi] + decode_same_dy_bin(int(b_sdy[bi]))))
            else:
                y1 = max(0.0, min(0.992, cur_row_min_y1[bi] + decode_new_dy_bin(int(b_ndy[bi]))))
            w = max(0.006, min(1.0 - x1, decode_xyw_bin(int(b_w[bi]))))
            h = max(0.003, min(1.0 - y1, decode_h_bin(int(b_h[bi]))))
            inv = items[bi][2][:MAX_INVENTORY_SLOTS]

            # A1. Atomic instance-grouped container row emission (both Page 0 & Page 1+ riders!)
            if ol == 1 and atomic_ctr_slots[bi]:
                si0 = atomic_ctr_slots[bi][0]
                hb = all_homes[bi][si0]
                is_rider = items[bi][0].page_index > 0
                has_native_cols = "cargo_col_container" in cargo_col_bands[bi]
                use_tab = True if (is_rider or has_native_cols) else ctr_tabular_per_b[bi]
                is_first_ctr = last_ctr_row_y2[bi] is None
                res_hdr = is_first_ctr and use_tab and (not has_native_cols) and len(page_ctr_cols_per_b[bi]) >= 2
                ctr_head = _CAPTION_HEADROOM
                if last_ctr_row_y2[bi] is not None:
                    # Strictly stack subsequent container rows contiguously below the previous container!
                    pref_y: float | None = last_ctr_row_y2[bi] + 0.0035
                elif is_rider or has_native_cols:
                    pref_y = hb[1] + ctr_head
                elif use_tab and not is_rider:
                    # Page-0 bottom-of-cargo container table (below Marks / Pkgs / Description / Weight / Volume!)
                    n_rem_ctrs = sum(
                        1
                        for grp in ctr_groups_by_inst[bi].values()
                        if any(s_i not in placed_slots[bi] or s_i in atomic_ctr_slots[bi] for s_i in grp)
                    )
                    need_h = n_rem_ctrs * 0.0155 + (0.0145 if res_hdr else 0.0)
                    pref_y = min(max(hb[1] + 0.145, hb[3] - need_h - 0.025), max(hb[1] + ctr_head, hb[3] - need_h))
                elif eos_rescue_per_b[bi] or overdue_per_b[bi]:
                    pref_y = None
                else:
                    n_rem_ctrs = sum(
                        1
                        for grp in ctr_groups_by_inst[bi].values()
                        if any(s_i not in placed_slots[bi] or s_i in atomic_ctr_slots[bi] for s_i in grp)
                    )
                    need_h = n_rem_ctrs * 0.0155 + (0.0145 if res_hdr else 0.0)
                    pref_y = y1 if hb[1] + ctr_head <= y1 <= hb[3] - need_h else None
                ry1, ry2 = _emit_instance_grouped_container_row(
                    c_slots=atomic_ctr_slots[bi],
                    inv=inv,
                    page_ctr_cols=page_ctr_cols_per_b[bi],
                    col_bands=cargo_col_bands[bi],
                    home_box=hb,
                    placed_boxes=all_boxes_placed[bi],
                    tabular_mode=use_tab,
                    reserve_header_row=res_hdr,
                    cap_headroom=ctr_head,
                    preferred_y1=pref_y,
                    groups=all_groups[bi],
                    emitted_lines=emitted_lines[bi],
                )
                last_ctr_row_y2[bi] = ry2
                for si in atomic_ctr_slots[bi]:
                    slot_last_y2[bi][si] = ry2
                if not eos_rescue_per_b[bi]:
                    cur_row_min_y1[bi] = ry1
                    cur_row_first_y1[bi] = ry1
                    cur_row_max_y2[bi] = ry2
                    prev_x2[bi] = hb[2] - 0.01
                    has_emitted[bi] = True
                x1, y1, w, h = hb[0] + 0.006, ry1, min(0.45, hb[2] - hb[0] - 0.012), ry2 - ry1
            elif ol == 1 and atomic_party_slots[bi]:
                # A2. Atomic Party-Block emission (`NAME -> ADDRESS -> ID -> CONTACT` inside party's Flow v6.1 cell!)
                si0 = atomic_party_slots[bi][0]
                hb = all_homes[bi][si0]
                py1, py2 = _emit_atomic_party_block(
                    p_slots=atomic_party_slots[bi],
                    inv=inv,
                    home_box=hb,
                    col_bands=cargo_col_bands[bi],
                    placed_boxes=all_boxes_placed[bi],
                    groups=all_groups[bi],
                    emitted_lines=emitted_lines[bi],
                    pred_x1=None if eos_rescue_per_b[bi] else x1,
                    pred_y1=None if eos_rescue_per_b[bi] else y1,
                )
                for si in atomic_party_slots[bi]:
                    slot_last_y2[bi][si] = py2
                if not eos_rescue_per_b[bi]:
                    cur_row_min_y1[bi] = py1
                    cur_row_first_y1[bi] = py1
                    cur_row_max_y2[bi] = py2
                    prev_x2[bi] = hb[2] - 0.01
                    has_emitted[bi] = True
                x1, y1, w, h = hb[0] + 0.004, py1, min(0.45, hb[2] - hb[0] - 0.008), py2 - py1
            elif ol == 1 and structured_target_layout and chosen_slot_lists[bi]:
                # B. Strict home-box containment + proactive multi-line allocation for non-container targets!
                si0 = chosen_slot_lists[bi][0]
                hb = all_homes[bi][si0]
                hb_w = max(0.05, hb[2] - hb[0])
                hb_h = max(0.016, hb[3] - hb[1])
                cap_head = _caption_headroom_for_box(inv[si0].atom_type, hb_w, hb_h)
                xb = _atom_preferred_x_band(inv[si0].atom_type, hb, cargo_col_bands[bi])
                box_w = max(0.05, xb[1] - xb[0] - 0.008)
                n_lines = (
                    _required_lines_for_slot(inv[si0], box_w, hb_h, cap_head)
                    if len(chosen_slot_lists[bi]) == 1
                    else 1
                )
                tot_ch = sum(inv[si].total_chars for si in chosen_slot_lists[bi]) + 3 * max(0, len(chosen_slot_lists[bi]) - 1)
                est_w = min(box_w, max(0.05, (tot_ch / max(1, n_lines)) * 0.0082))
                line_h = max(0.0088, min(0.0135, h))
                # Use ClerkGPT's exact predicted (x1, y1) when it lies cleanly inside the cell & collision-free!
                in_x = xb[0] + 0.002 <= x1 <= max(xb[0] + 0.004, xb[1] - 0.020)
                in_y = hb[1] + cap_head <= y1 <= max(hb[1] + cap_head, hb[3] - n_lines * _LINE_PITCH)
                use_pred = (not eos_rescue_per_b[bi]) and in_x and in_y
                if use_pred:
                    clamped_w = max(est_w * 0.85, min(xb[1] - x1 - 0.003, max(w, est_w)))
                    cand_blocks = [
                        (x1, y1 + j * _LINE_PITCH, min(xb[1] - 0.003, x1 + clamped_w), min(0.992, y1 + j * _LINE_PITCH + line_h))
                        for j in range(n_lines)
                    ]
                    union_rect = (cand_blocks[0][0], cand_blocks[0][1], cand_blocks[0][2], cand_blocks[-1][3])
                    if _boxes_collide_any(union_rect, all_boxes_placed[bi], targets_only=True):
                        cand_blocks = _find_free_block_inside_box(
                            x_band=xb,
                            y_band=(hb[1], hb[3]),
                            placed_boxes=all_boxes_placed[bi],
                            est_w=est_w,
                            n_lines=n_lines,
                            line_h=line_h,
                            pitch=_LINE_PITCH,
                            cap_headroom=cap_head,
                            preferred_x1=x1,
                            preferred_y1=y1,
                        )
                else:
                    cand_blocks = _find_free_block_inside_box(
                        x_band=xb,
                        y_band=(hb[1], hb[3]),
                        placed_boxes=all_boxes_placed[bi],
                        est_w=est_w,
                        n_lines=n_lines,
                        line_h=line_h,
                        pitch=_LINE_PITCH,
                        cap_headroom=cap_head,
                        preferred_x1=None if eos_rescue_per_b[bi] else x1,
                        preferred_y1=None if eos_rescue_per_b[bi] else y1,
                    )

                for j_ln, bx_j in enumerate(cand_blocks):
                    g_idx, g_tag = _assign_group_for_box(bx_j, all_groups[bi])
                    new_eidx = len(emitted_lines[bi])
                    emitted_lines[bi].append(
                        ClerkGeneratedLine(
                            group_idx=g_idx,
                            group_tag=g_tag,
                            layer="GROUNDED_TARGET_ATOM",
                            subtype="target",
                            slot_indices=tuple(chosen_slot_lists[bi]),
                            is_continuation=(j_ln > 0),
                            chars_est=max(4, tot_ch // max(1, n_lines)),
                            box=bx_j,
                            font_role=FONT_ROLE_NAMES[int(b_font[bi])],
                            align="left",
                            is_rotated=False,
                        )
                    )
                    all_boxes_placed[bi].append((bx_j, True, new_eidx))
                for si in chosen_slot_lists[bi]:
                    slot_last_y2[bi][si] = max(slot_last_y2[bi].get(si, 0.0), cand_blocks[-1][3])
                bx_last = cand_blocks[-1]
                x1, y1, w, h = bx_last[0], bx_last[1], bx_last[2] - bx_last[0], bx_last[3] - bx_last[1]
                if not eos_rescue_per_b[bi]:
                    if sr_b == 0 or not has_emitted[bi] or n_lines > 1:
                        cur_row_min_y1[bi] = bx_last[1]
                        cur_row_first_y1[bi] = bx_last[1]
                        cur_row_max_y2[bi] = bx_last[3]
                    else:
                        cur_row_min_y1[bi] = min(cur_row_min_y1[bi], bx_last[1])
                        cur_row_max_y2[bi] = max(cur_row_max_y2[bi], bx_last[3])
                    prev_x2[bi] = bx_last[2]
                    has_emitted[bi] = True
            else:
                # C. Non-target (STATIC / AUX_TYPED) or raw Gate-A evaluation path
                box_xyxy = (x1, y1, min(1.0, x1 + w), min(1.0, y1 + h))
                if ol == 1 and not eos_rescue_per_b[bi] and all_boxes_placed[bi]:
                    for _attempt in range(3):
                        clash_y2 = None
                        for pbx, p_is_tgt, _ in all_boxes_placed[bi]:
                            if not p_is_tgt:
                                continue
                            if min(box_xyxy[2], pbx[2]) - max(box_xyxy[0], pbx[0]) > 0.004 and min(box_xyxy[3], pbx[3]) - max(box_xyxy[1], pbx[1]) > 0.0015:
                                clash_y2 = max(clash_y2 or 0.0, pbx[3])
                        if clash_y2 is None:
                            break
                        if sr_b == 0 and clash_y2 + 0.002 + h <= 0.992:
                            y1 = clash_y2 + 0.002
                            box_xyxy = (x1, y1, min(1.0, x1 + w), min(1.0, y1 + h))
                        else:
                            break
                if eos_rescue_per_b[bi] and ol == 1 and chosen_slot_lists[bi]:
                    si0 = chosen_slot_lists[bi][0]
                    hb = all_homes[bi][si0]
                    if not (hb[1] - 0.025 <= y1 <= hb[3] + 0.025):
                        blks = _find_free_block_inside_box(
                            x_band=(hb[0], hb[2]),
                            y_band=(hb[1], hb[3]),
                            placed_boxes=all_boxes_placed[bi],
                            est_w=max(0.05, min(0.40, inv[si0].est_width_norm)),
                            n_lines=1,
                        )
                        box_xyxy = blks[0]
                        x1, y1, w, h = box_xyxy[0], box_xyxy[1], box_xyxy[2] - box_xyxy[0], box_xyxy[3] - box_xyxy[1]

                if evict_colliding_filler and ol == 1:
                    kept = []
                    for pbx, p_is_tgt, eidx in all_boxes_placed[bi]:
                        if not p_is_tgt:
                            ix = min(box_xyxy[2], pbx[2]) - max(box_xyxy[0], pbx[0])
                            iy = min(box_xyxy[3], pbx[3]) - max(box_xyxy[1], pbx[1])
                            if ix > 0.004 and iy > 0.0015:
                                emitted_lines[bi][eidx] = None
                                continue
                        kept.append((pbx, p_is_tgt, eidx))
                    all_boxes_placed[bi] = kept

                lyr_name = ("BLANK_FORM_STATIC", "GROUNDED_TARGET_ATOM", "CLERK_AUXILIARY_TYPED")[ol]
                sub_name = "target" if ol == 1 else NON_TARGET_SUBTYPES[int(sampled_sub[bi])]
                c_est = (
                    sum(inv[si].total_chars for si in chosen_slot_lists[bi])
                    if (ol == 1 and chosen_slot_lists[bi])
                    else decode_chars_bin(int(sampled_chars[bi]))
                )
                g_idx, g_tag = _assign_group_for_box(box_xyxy, all_groups[bi])
                new_eidx = len(emitted_lines[bi])
                emitted_lines[bi].append(
                    ClerkGeneratedLine(
                        group_idx=g_idx,
                        group_tag=g_tag,
                        layer=lyr_name,
                        subtype=sub_name,
                        slot_indices=tuple(chosen_slot_lists[bi]),
                        is_continuation=bool(int(chosen_is_cont[bi])),
                        chars_est=c_est,
                        box=box_xyxy,
                        font_role=FONT_ROLE_NAMES[int(b_font[bi])],
                        align=ALIGN_NAMES[int(b_align[bi])],
                        is_rotated=bool(int(b_rot[bi])),
                    )
                )
                all_boxes_placed[bi].append((box_xyxy, ol == 1, new_eidx))
                if ol == 1:
                    for si in chosen_slot_lists[bi]:
                        slot_last_y2[bi][si] = max(slot_last_y2[bi].get(si, 0.0), box_xyxy[3])
                if not eos_rescue_per_b[bi]:
                    if sr_b == 0 or not has_emitted[bi]:
                        cur_row_min_y1[bi] = y1
                        cur_row_first_y1[bi] = y1
                        cur_row_max_y2[bi] = y1 + h
                    else:
                        cur_row_min_y1[bi] = min(cur_row_min_y1[bi], y1)
                        cur_row_max_y2[bi] = max(cur_row_max_y2[bi], y1 + h)
                    prev_x2[bi] = x1 + w
                    has_emitted[bi] = True

            if t + 1 < V2_MAX_SEQ_LEN:
                prev_layer_buf[bi, t + 1] = full_lyr[bi]
                prev_sub_buf[bi, t + 1] = 0 if ol == 1 else sampled_sub[bi]
                prev_slot_buf[bi, t + 1] = chosen_slot_multi[bi]
                prev_cont_buf[bi, t + 1] = chosen_is_cont[bi]
                prev_chars_buf[bi, t + 1] = sampled_chars[bi]
                prev_box_buf[bi, t + 1] = torch.tensor([x1, y1, w, h], dtype=torch.float32, device=device)
                prev_font_buf[bi, t + 1] = b_font[bi]
                prev_align_buf[bi, t + 1] = b_align[bi]
                prev_rot_buf[bi, t + 1] = b_rot[bi]

    # Sort final lines cleanly in row-clustered reading order
    results: list[ClerkGeneratedPage] = []
    for bi, (g_pg, _st, inv) in enumerate(items):
        raw_lns = [ln for ln in emitted_lines[bi] if ln is not None]
        raw_lns.sort(key=lambda ln: (ln.box[1], ln.box[0]))
        rows: list[list[ClerkGeneratedLine]] = []
        for ln in raw_lns:
            is_tall = ln.is_rotated or (ln.box[3] - ln.box[1]) > 0.10
            if rows and not is_tall and not (rows[-1][0].is_rotated or (rows[-1][0].box[3] - rows[-1][0].box[1]) > 0.10):
                ref = rows[-1][0].box
                ov = min(ref[3], ln.box[3]) - max(ref[1], ln.box[1])
                mh = max(1e-6, min(ref[3] - ref[1], ln.box[3] - ln.box[1]))
                if ov / mh >= 0.45 and abs(ln.box[1] - ref[1]) <= 0.015:
                    rows[-1].append(ln)
                    continue
            rows.append([ln])
        sorted_lns: list[ClerkGeneratedLine] = []
        for row in rows:
            row.sort(key=lambda ln: ln.box[0])
            sorted_lns.extend(row)
        req_tot = len(required_slots[bi])
        req_hit = sum(1 for si in required_slots[bi] if si in placed_slots[bi])
        results.append(
            ClerkGeneratedPage(
                page_index=g_pg.page_index,
                page_archetype=g_pg.page_archetype,
                groups=tuple(all_groups[bi]),
                inventory=tuple(inv[:MAX_INVENTORY_SLOTS]),
                lines=tuple(sorted_lns),
                required_slots_total=req_tot,
                required_slots_placed=req_hit,
            )
        )
    return results


def evaluate_gate_a_v2(
    *,
    gen_pages: list[ClerkGeneratedPage],
    real149_records: list[dict[str, Any]],
    train_fp_matrix: np.ndarray | None = None,
    seed: int = 3401,
) -> dict[str, Any]:
    """Run full Gate-A CPU audit PLUS exact raw collision statistics."""
    res = evaluate_gate_a_cpu(
        gen_pages=gen_pages,
        real149_records=real149_records,
        train_fp_matrix=train_fp_matrix,
        seed=seed,
    )
    res["collision"] = compute_page_collision_stats(gen_pages)
    return res
