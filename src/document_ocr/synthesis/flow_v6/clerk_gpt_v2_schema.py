"""ClerkGPT v2 Schema: Global Reading Order, Row-Factorized `dy`, and Per-Slot Home Boxes.

Fixes the two structural root causes diagnosed in ClerkGPT v1:
  1. Replaces Leaf-Grouped + absolute `y1` with Paddle-exact **Global Reading Order**
     (top-to-bottom row clustering, left-to-right within rows) and **Row-Factorized
     `(same_row, same_dy | new_dy)`** coordinates (`1.17px` resolution at 200 DPI),
     keeping exact `same_line_rate` and `row_ymid_diff` natively without collisions.
  2. Attaches every Shipment Inventory slot's exact Flow v6.1 `home_box` directly onto
     its encoder token so global-order decoding stays anchored to the Blank Form geometry.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.clerk_gpt_schema import (
    ALIGN_NAMES,
    ALIGN_TO_ID,
    ATOM_TYPE_TO_ID,
    ATOM_TYPES,
    CHARS_BIN_CENTERS,
    ELIGIBLE_GROUP_TAGS_BY_ATOM,
    FONT_ROLE_NAMES,
    FONT_ROLE_TO_ID,
    H_BIN_CENTERS,
    MAX_FORM_LEAVES,
    MAX_INSTANCE_IDX,
    MAX_INVENTORY_SLOTS,
    MULTILINE_ATOM_TYPES,
    N_CHARS_BINS,
    N_H_BINS,
    N_XYW_BINS,
    NON_TARGET_SUBTYPE_TO_ID,
    NON_TARGET_SUBTYPES,
    PAGE_ARCHETYPE_INDEX,
    PAGE_ARCHETYPE_NAMES,
    XYW_BIN_CENTERS,
    InventorySlot,
    build_inventory_from_r35_target,
    build_inventory_from_real_events,
    decode_chars_bin,
    decode_h_bin,
    decode_xyw_bin,
    encode_chars_bin,
    encode_h_bin,
    encode_xyw_bin,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    LEAF_ROLE_INDEX,
    ZONE_TYPE_INDEX,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext

__all__ = [
    "ALIGN_NAMES",
    "ALIGN_TO_ID",
    "ATOM_TYPES",
    "ATOM_TYPE_TO_ID",
    "CHARS_BIN_CENTERS",
    "ELIGIBLE_GROUP_TAGS_BY_ATOM",
    "FONT_ROLE_NAMES",
    "FONT_ROLE_TO_ID",
    "H_BIN_CENTERS",
    "MAX_FORM_LEAVES",
    "MAX_INSTANCE_IDX",
    "MAX_INVENTORY_SLOTS",
    "MULTILINE_ATOM_TYPES",
    "NEW_DY_BIN_CENTERS",
    "NON_TARGET_SUBTYPES",
    "NON_TARGET_SUBTYPE_TO_ID",
    "N_CHARS_BINS",
    "N_H_BINS",
    "N_INV_COUNT_BUCKETS",
    "N_NEW_DY_BINS",
    "N_SAME_DY_BINS",
    "N_XYW_BINS",
    "PAGE_ARCHETYPE_INDEX",
    "PAGE_ARCHETYPE_NAMES",
    "SAME_DY_BIN_CENTERS",
    "V2_EVENT_LAYERS",
    "V2_EVENT_LAYER_TO_ID",
    "V2_FULL_ID_TO_OUT_LAYER",
    "V2_MAX_SEQ_LEN",
    "V2_N_OUT_LAYERS",
    "V2_OUT_LAYER_TO_FULL_ID",
    "XYW_BIN_CENTERS",
    "InventorySlot",
    "build_inventory_from_r35_target",
    "build_inventory_from_real_events",
    "cluster_rows_global_reading_order",
    "compile_clerk_v2_training_page",
    "decode_chars_bin",
    "decode_h_bin",
    "decode_new_dy_bin",
    "decode_same_dy_bin",
    "decode_xyw_bin",
    "encode_chars_bin",
    "encode_h_bin",
    "encode_inv_count_bucket",
    "encode_new_dy_bin",
    "encode_same_dy_bin",
    "encode_xyw_bin",
    "resolve_page_home_boxes",
]

# ---------------------------------------------------------------------------
# ClerkGPT v2 Event Layers (Global Reading Order: NO END_GROUP tokens!)
# ---------------------------------------------------------------------------

V2_EVENT_LAYERS: tuple[str, ...] = (
    "PAD",
    "BOS",
    "BLANK_FORM_STATIC",
    "GROUNDED_TARGET_ATOM",
    "CLERK_AUXILIARY_TYPED",
    "EOS",
)
V2_EVENT_LAYER_TO_ID: dict[str, int] = {k: i for i, k in enumerate(V2_EVENT_LAYERS)}

# Active decoder output layer IDs: 0=STATIC, 1=TARGET, 2=AUX, 3=EOS
V2_OUT_LAYER_TO_FULL_ID: tuple[int, ...] = (
    V2_EVENT_LAYER_TO_ID["BLANK_FORM_STATIC"],
    V2_EVENT_LAYER_TO_ID["GROUNDED_TARGET_ATOM"],
    V2_EVENT_LAYER_TO_ID["CLERK_AUXILIARY_TYPED"],
    V2_EVENT_LAYER_TO_ID["EOS"],
)
V2_FULL_ID_TO_OUT_LAYER: dict[int, int] = {fid: oid for oid, fid in enumerate(V2_OUT_LAYER_TO_FULL_ID)}
V2_N_OUT_LAYERS: int = len(V2_OUT_LAYER_TO_FULL_ID)

V2_MAX_SEQ_LEN: int = 240
N_INV_COUNT_BUCKETS: int = 8

# ---------------------------------------------------------------------------
# Row-Factorized Relative-Y Grids (`1.17px` resolution at 200 DPI!)
# ---------------------------------------------------------------------------

N_SAME_DY_BINS: int = 65
SAME_DY_BIN_CENTERS: np.ndarray = np.linspace(-0.0160, 0.0160, N_SAME_DY_BINS, dtype=np.float64)

N_NEW_DY_BINS: int = 160


def _build_new_dy_bin_centers() -> np.ndarray:
    """Piecewise-focused 160-bin monotonic grid for `new_dy = y1 - prev_row_min_y1 >= 0`:
      - Bins   0..87  (88 bins): linear over [0.0000, 0.0435] -> 0.0005/bin (~1.17px at 200 DPI!)
      - Bins  88..127 (40 bins): linear over [0.0485, 0.2435] -> 0.0050/bin (section/box jumps)
      - Bins 128..159 (32 bins): linear over [0.2600, 0.8800] -> 0.0200/bin (large blank cargo jumps)
    """
    b0 = np.linspace(0.0000, 0.0435, 88, dtype=np.float64)
    b1 = np.linspace(0.0485, 0.2435, 40, dtype=np.float64)
    b2 = np.linspace(0.2600, 0.8800, 32, dtype=np.float64)
    return np.concatenate([b0, b1, b2])


NEW_DY_BIN_CENTERS: np.ndarray = _build_new_dy_bin_centers()


def encode_same_dy_bin(dy: float) -> int:
    v = max(-0.0160, min(0.0160, float(dy)))
    return round(((v + 0.0160) / 0.0320) * (N_SAME_DY_BINS - 1))


def decode_same_dy_bin(bin_idx: int) -> float:
    b = max(0, min(N_SAME_DY_BINS - 1, int(bin_idx)))
    return float(SAME_DY_BIN_CENTERS[b])


def encode_new_dy_bin(dy: float) -> int:
    v = max(0.0, min(0.8500, float(dy)))
    idx = int(np.searchsorted(NEW_DY_BIN_CENTERS, v))
    if idx <= 0:
        return 0
    if idx >= N_NEW_DY_BINS:
        return N_NEW_DY_BINS - 1
    if abs(NEW_DY_BIN_CENTERS[idx] - v) < abs(NEW_DY_BIN_CENTERS[idx - 1] - v):
        return idx
    return idx - 1


def decode_new_dy_bin(bin_idx: int) -> float:
    b = max(0, min(N_NEW_DY_BINS - 1, int(bin_idx)))
    return float(NEW_DY_BIN_CENTERS[b])


def encode_inv_count_bucket(n_slots: int) -> int:
    """Bucket page inventory slot count into `0..7` for global density conditioning."""
    n = max(0, int(n_slots))
    if n == 0:
        return 0
    for b_idx, upper in enumerate((8, 16, 24, 34, 46, 64), start=1):
        if n <= upper:
            return b_idx
    return 7


# ---------------------------------------------------------------------------
# Per-Slot Flow v6.1 Home Box Resolution (Shared Train & Inference!)
# ---------------------------------------------------------------------------

_HOME_BOX_PRIORITY_OVERRIDES: dict[str, tuple[str, ...]] = {
    "freight_terms": ("freight_terms_cell", "freight_table_band", "freight_payable_at", "cargo_canvas", "signature_stamp"),
    "sob_date": ("shipped_on_board", "cargo_canvas", "place_and_date_combined", "signature_stamp"),
    "service_mode": ("service_mode_aux", "cargo_canvas", "vessel_voyage"),
}


def resolve_page_home_boxes(
    g_page: GuillotinePageRecord,
    inv_slots: list[InventorySlot],
) -> tuple[list[tuple[float, float, float, float]], list[list[tuple[float, float, float, float]]]]:
    """Resolve each inventory slot's primary Flow v6.1 `home_box` and all eligible leaf boxes.

    Returns `(primary_home_boxes, eligible_boxes_per_slot)` aligned 1:1 with `inv_slots`.
    """
    resolved = resolve_flat_tree_boxes(g_page.global_frame, g_page.nodes)
    by_tag: dict[str, list[tuple[float, float, float, float]]] = {}
    cargo_boxes: list[tuple[float, float, float, float]] = []
    rider_boxes: list[tuple[float, float, float, float]] = []
    is_rider_pg = g_page.page_index > 0 and g_page.page_archetype in ("rider_table", "rider_inline", "mixed_cont")

    for ni, nd in enumerate(g_page.nodes):
        if nd.node_kind != "leaf":
            continue
        bx = resolved[ni]
        by_tag.setdefault(nd.leaf_role, []).append(bx)
        if g_page.page_index == 0 and nd.zone_type == "cargo" and nd.leaf_role.startswith("cargo_col_"):
            cargo_boxes.append(bx)
        elif is_rider_pg and (nd.zone_type == "cont_body" or nd.leaf_role in ("cont_rider_inline", "cargo_col_description")):
            rider_boxes.append(bx)

    if cargo_boxes:
        by_tag["cargo_canvas"] = [
            (
                min(b[0] for b in cargo_boxes),
                min(b[1] for b in cargo_boxes),
                max(b[2] for b in cargo_boxes),
                max(b[3] for b in cargo_boxes),
            )
        ]
    if rider_boxes:
        by_tag["rider_canvas"] = [
            (
                min(b[0] for b in rider_boxes),
                min(b[1] for b in rider_boxes),
                max(b[2] for b in rider_boxes),
                max(b[3] for b in rider_boxes),
            )
        ]

    frame_box = (
        float(g_page.global_frame.frame_x1),
        float(g_page.global_frame.frame_y1),
        float(g_page.global_frame.frame_x2),
        float(g_page.global_frame.frame_y2),
    )

    primary_homes: list[tuple[float, float, float, float]] = []
    eligible_all: list[list[tuple[float, float, float, float]]] = []
    for s in inv_slots:
        tags = _HOME_BOX_PRIORITY_OVERRIDES.get(
            s.atom_type,
            ELIGIBLE_GROUP_TAGS_BY_ATOM.get(s.atom_type, ("cargo_canvas", "rider_canvas")),
        )
        all_hits: list[tuple[float, float, float, float]] = []
        prim: tuple[float, float, float, float] | None = None
        for tag in tags:
            bxs = by_tag.get(tag)
            if bxs:
                if prim is None:
                    prim = bxs[0]
                all_hits.extend(bxs)
        if prim is None:
            fallback = by_tag.get("cargo_canvas") or by_tag.get("rider_canvas") or [frame_box]
            prim = fallback[0]
            all_hits = list(fallback)
        primary_homes.append(prim)
        eligible_all.append(all_hits)
    return primary_homes, eligible_all


# ---------------------------------------------------------------------------
# Exact Paddle-Like Global Reading Order Clustering
# ---------------------------------------------------------------------------


def cluster_rows_global_reading_order(
    raw_events: list[Mapping[str, Any]],
    *,
    overlap_thresh: float = 0.45,
    max_row_dy: float = 0.015,
    tall_thresh: float = 0.10,
) -> list[tuple[dict[str, Any], int]]:
    """Order page events in exact Global Reading Order (row-by-row, left-to-right within rows).

    Guarantees two strict geometric invariants:
      1. Every `same_row == 0` step has `y1 >= prev_row_min_y1` (exact monotonic `new_dy >= 0`).
      2. Every `same_row == 1` step has `abs(y1 - cur_row_first_y1) <= 0.016` and `x1 >= prev_x1`.

    Rotated or ultra-tall margin boxes (`is_rotated` or `h > tall_thresh`) always occupy their
    own singleton row so they never drag unrelated horizontal lines into the same row.

    Returns `list[(event_dict, same_row_flag)]`.
    """
    valid: list[dict[str, Any]] = []
    for ev in raw_events:
        if ev.get("layer") == "UNCLASSIFIED_RESIDUAL":
            continue
        bx = ev.get("box")
        if not bx or len(bx) != 4:
            continue
        x1 = max(0.0, min(0.998, float(bx[0])))
        y1 = max(0.0, min(0.998, float(bx[1])))
        x2 = max(x1 + 0.002, min(1.0, float(bx[2])))
        y2 = max(y1 + 0.002, min(1.0, float(bx[3])))
        e_copy = dict(ev)
        e_copy["box"] = [x1, y1, x2, y2]
        valid.append(e_copy)

    # Sort globally by (y1, x1) first so row_min_y1 is strictly non-decreasing across rows!
    valid.sort(key=lambda e: (e["box"][1], e["box"][0]))

    rows: list[dict[str, Any]] = []
    for ev in valid:
        bx = ev["box"]
        y1, y2 = bx[1], bx[3]
        h = y2 - y1
        is_rot_or_tall = bool(ev.get("is_rotated", False)) or h > tall_thresh

        if rows and not is_rot_or_tall and not rows[-1]["is_rot_row"]:
            ref = rows[-1]["members"][0]["box"]
            ov = min(ref[3], y2) - max(ref[1], y1)
            mh = max(1e-6, min(ref[3] - ref[1], h))
            if (ov / mh) >= overlap_thresh and abs(y1 - rows[-1]["min_y1"]) <= max_row_dy:
                rows[-1]["members"].append(ev)
                continue
        rows.append({"members": [ev], "min_y1": y1, "is_rot_row": is_rot_or_tall})

    ordered: list[tuple[dict[str, Any], int]] = []
    for row in rows:
        members = row["members"]
        members.sort(key=lambda e: e["box"][0])
        # Verify leftmost element doesn't push any right neighbor past ±0.0155 from row_first_y1
        first_y1 = members[0]["box"][1]
        for j, ev in enumerate(members):
            sr = 1 if (j > 0 and abs(ev["box"][1] - first_y1) <= 0.0155) else 0
            if sr == 0:
                first_y1 = ev["box"][1]
            ordered.append((ev, sr))
    return ordered


# ---------------------------------------------------------------------------
# Global-Reading-Order Training Page Compiler
# ---------------------------------------------------------------------------


def compile_clerk_v2_training_page(
    *,
    g_page: GuillotinePageRecord,
    style: StyleContext,
    raw_events: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compile one real B/L page into a Global-Reading-Order ClerkGPT v2 training record."""
    inv_slots, key_to_slot = build_inventory_from_real_events(raw_events)
    home_boxes, _ = resolve_page_home_boxes(g_page, inv_slots)
    clustered = cluster_rows_global_reading_order(raw_events)

    ordered_steps: list[dict[str, Any]] = []
    seen_slots: set[int] = set()

    cur_row_min_y1 = 0.0
    cur_row_first_y1 = 0.0
    cur_row_max_y2 = 0.0
    prev_x2 = 0.0

    for ev, sr in clustered:
        if len(ordered_steps) >= V2_MAX_SEQ_LEN - 1:
            break
        lyr = str(ev["layer"])
        bx = ev["box"]
        x1 = max(0.0, min(0.998, float(bx[0])))
        y1 = max(0.0, min(0.998, float(bx[1])))
        w = max(0.002, min(1.0 - x1, float(bx[2]) - x1))
        h = max(0.002, min(1.0 - y1, float(bx[3]) - y1))

        # Guard: if a rare non-monotonic edge happens after splitting, ensure clean same_row/new_dy
        if sr == 0 and y1 < cur_row_min_y1 - 1e-6:
            if abs(y1 - cur_row_first_y1) <= 0.0155 and len(ordered_steps) > 0:
                sr = 1
            else:
                y1 = cur_row_min_y1

        if sr == 1:
            same_dy = y1 - cur_row_first_y1
            new_dy = 0.0
        else:
            same_dy = 0.0
            new_dy = max(0.0, y1 - cur_row_min_y1)

        slot_ids: list[int] = []
        is_cont = False
        if lyr == "GROUNDED_TARGET_ATOM":
            pairs = ev.get("atom_instances") or [[a, 0] for a in (ev.get("atoms") or [])]
            for a_t, a_i in pairs:
                k = (str(a_t), min(MAX_INSTANCE_IDX, max(0, int(a_i))))
                if k in key_to_slot:
                    sid = key_to_slot[k]
                    if sid not in slot_ids:
                        slot_ids.append(sid)
                    if sid in seen_slots:
                        is_cont = True
                    seen_slots.add(sid)
            if not slot_ids:
                lyr = "CLERK_AUXILIARY_TYPED"

        sub_id = (
            NON_TARGET_SUBTYPE_TO_ID.get(str(ev.get("sub_kind") or "none"), 0)
            if lyr != "GROUNDED_TARGET_ATOM"
            else 0
        )

        ordered_steps.append(
            {
                "layer_id": V2_EVENT_LAYER_TO_ID[lyr],
                "subtype_id": sub_id,
                "slot_ids": slot_ids[:4],
                "is_cont": int(is_cont),
                "chars_bin": encode_chars_bin(int(ev.get("chars") or 8)),
                "same_row": int(sr),
                "same_dy_bin": encode_same_dy_bin(same_dy),
                "new_dy_bin": encode_new_dy_bin(new_dy),
                "box": [round(x1, 5), round(y1, 5), round(w, 5), round(h, 5)],
                "cursor_in": [
                    round(cur_row_min_y1, 5),
                    round(cur_row_first_y1, 5),
                    round(cur_row_max_y2, 5),
                    round(prev_x2, 5),
                ],
                "font_role_id": FONT_ROLE_TO_ID.get(str(ev.get("font_role") or "typed_reg"), 1),
                "align_id": ALIGN_TO_ID.get(str(ev.get("align") or "left"), 0),
                "is_rotated": int(bool(ev.get("is_rotated", False))),
            }
        )

        # Advance 4D cursor state identically to inference!
        if sr == 0:
            cur_row_min_y1 = y1
            cur_row_first_y1 = y1
            cur_row_max_y2 = y1 + h
        else:
            cur_row_min_y1 = min(cur_row_min_y1, y1)
            cur_row_max_y2 = max(cur_row_max_y2, y1 + h)
        prev_x2 = x1 + w

    # Append single explicit EOS step at end of page
    ordered_steps.append(
        {
            "layer_id": V2_EVENT_LAYER_TO_ID["EOS"],
            "subtype_id": 0,
            "slot_ids": [],
            "is_cont": 0,
            "chars_bin": 0,
            "same_row": 0,
            "same_dy_bin": encode_same_dy_bin(0.0),
            "new_dy_bin": 0,
            "box": [0.0, round(cur_row_max_y2, 5), 0.0, 0.0],
            "cursor_in": [
                round(cur_row_min_y1, 5),
                round(cur_row_first_y1, 5),
                round(cur_row_max_y2, 5),
                round(prev_x2, 5),
            ],
            "font_role_id": 0,
            "align_id": 0,
            "is_rotated": 0,
        }
    )

    resolved = resolve_flat_tree_boxes(g_page.global_frame, g_page.nodes)
    form_leaves = []
    for ni, nd in enumerate(g_page.nodes):
        if nd.node_kind != "leaf":
            continue
        bx = resolved[ni]
        form_leaves.append(
            {
                "leaf_index": ni,
                "zone_id": ZONE_TYPE_INDEX.get(nd.zone_type, 0),
                "role_id": LEAF_ROLE_INDEX.get(nd.leaf_role, 0),
                "box": [round(bx[0], 5), round(bx[1], 5), round(bx[2], 5), round(bx[3], 5)],
            }
        )
    form_leaves = form_leaves[:MAX_FORM_LEAVES]

    return {
        "page_index": int(g_page.page_index),
        "page_arch_id": PAGE_ARCHETYPE_INDEX.get(g_page.page_archetype, 0),
        "style": style.to_dict(),
        "frame": [
            round(float(g_page.global_frame.frame_x1), 5),
            round(float(g_page.global_frame.frame_y1), 5),
            round(float(g_page.global_frame.frame_x2), 5),
            round(float(g_page.global_frame.frame_y2), 5),
        ],
        "form_leaves": form_leaves,
        "inventory": [
            {
                "slot_idx": s.slot_idx,
                "atom_type_id": ATOM_TYPE_TO_ID.get(s.atom_type, 0),
                "atom_type": s.atom_type,
                "instance_idx": s.instance_idx,
                "total_chars": s.total_chars,
                "digit_frac": s.digit_frac,
                "est_width_norm": s.est_width_norm,
                "est_lines": s.est_lines,
                "required": int(s.required),
                "home_box": [round(v, 5) for v in home_boxes[i]],
            }
            for i, s in enumerate(inv_slots)
        ],
        "steps": ordered_steps[:V2_MAX_SEQ_LEN],
    }
