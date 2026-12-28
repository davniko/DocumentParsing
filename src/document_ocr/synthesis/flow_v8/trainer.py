"""Stage 2 GPU Dataset Packer, Controlled Baselines, EMA Trainer & Blueprint Decoder.

Implements:
1. Pre-tensorized GPU dataset (`FlowV8GpuDataset`) holding all 3,130 train / 169 val pages
   directly in contiguous VRAM (~85 MB) with zero Python per-step overhead.
2. Exact 12-D bottom-up subtree structural descriptors and strictly masked own-page V2 targets.
3. Exact Equal-Shares and Conditional-Median baselines evaluated on identical held-out trees.
4. Cluster-balanced EMA trainer with unseen-validation Heun ODE checkpoint selection.
5. `blueprint_from_flow_sample` translating neural geometry + certified V2 discrete heads into
   renderer-ready `RenderPageBlueprint`s (zero hardcoded `KIND_MAP` or style rules!).
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from document_ocr.synthesis.flow_v8.caption_anchor import (
    CONFIRMED_ANCHOR_SOURCES,
    INFERRED_ANCHOR_SOURCES,
)
from document_ocr.synthesis.flow_v8.evaluate import compute_directed_contact_f1
from document_ocr.synthesis.flow_v8.flow_model import (
    GLOBAL_FLOW_DIM,
    SUBTREE_FEAT_DIM,
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    build_tree_relation_matrix,
    compute_flow_v8_losses,
    sample_flow_v8_heun,
)
from document_ocr.synthesis.flow_v8.grammar import (
    CountCondition,
    DecodedTopology,
    resolve_record_conditions,
)
from document_ocr.synthesis.flow_v8.physical_form import (
    PhysicalFormPrior,
    build_freight_table_plan_v2,
    primary_cargo_region,
    repair_starved_vertical_bands,
    solve_shared_x_boundaries,
)
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    build_unified_table_column_plan,
    freight_grid_owner,
)
from document_ocr.synthesis.flow_v8.schema import (
    CAPTION_PLACEMENTS,
    CHROME_TO_ID,
    CORE_COVER_ROLES,
    FORM_STYLE_TO_ID,
    KIND_TO_ID,
    PAGE_ROLE_TO_ID,
    PLACEMENT_TO_ID,
    REGION_KINDS,
    ROLE_TO_ID,
    STATIC_CHROME_KINDS,
    TABLE_SLOTS,
    BoxTuple,
    CompiledPageRecord,
    OverlayItem,
    RegionEvidence,
    TableTrackEvidence,
    encode_aspect_ratio,
)
from document_ocr.synthesis.flow_v8.table_codec import (
    encode_column_widths_clr,
    interior_cuts_rel_to_widths,
    table_path_bounds,
)
from document_ocr.synthesis.flow_v8.table_delivery import fit_cargo_columns
from document_ocr.synthesis.flow_v8.tree_codec import (
    NODE_KIND_H,
    NODE_KIND_LEAF,
    NODE_KIND_SPACER,
    NODE_KIND_V,
    FlattenedTreeArrays,
    canonicalize_tree,
    flatten_tree_unbounded,
    resolve_tree_boxes,
    snap_guillotine_spines,
    vectorized_guillotine_walk,
)

_PARTY_SET = frozenset(
    {"shipper", "consignee", "notify", "also_notify", "forwarding_agent", "delivery_agent"}
)
_ROUTE_SET = frozenset(
    {
        "vessel_voyage",
        "vessel_only",
        "voyage_only",
        "port_loading",
        "port_discharge",
        "place_receipt",
        "place_delivery",
        "pre_carriage",
        "final_dest",
    }
)
_CARGO_SET = frozenset({"cargo_header", "cargo_canvas"})
_FREIGHT_SET = frozenset({"freight_charges", "freight_payable", "freight_totals"})
_LEGAL_SET = frozenset({"legal_prose", "legal_col_1", "legal_col_2", "legal_col_3"})
_BRAND_SET = frozenset({"brand_logo", "document_title", "carrier_header_info"})


def compute_subtree_descriptors(
    flat: FlattenedTreeArrays,
    leaf_roles: Sequence[str],
) -> np.ndarray:
    """Compute bottom-up 12-D structural descriptors per node in `[N, 12]` float32."""
    n = len(flat.node_kind)
    total_leaves = max(1, sum(1 for k in flat.node_kind if k == NODE_KIND_LEAF))

    children_of: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        p = int(flat.node_parent[i])
        if p >= 0:
            children_of[p].append(i)

    leaf_cnt = np.zeros(n, dtype=np.float32)
    sub_h = np.zeros(n, dtype=np.float32)
    has_party = np.zeros(n, dtype=np.float32)
    has_route = np.zeros(n, dtype=np.float32)
    has_cargo = np.zeros(n, dtype=np.float32)
    has_freight = np.zeros(n, dtype=np.float32)
    has_legal = np.zeros(n, dtype=np.float32)
    has_brand = np.zeros(n, dtype=np.float32)

    # Reverse pre-order guarantees every child is processed before its parent!
    for i in range(n - 1, -1, -1):
        k = int(flat.node_kind[i])
        if k == NODE_KIND_LEAF:
            leaf_cnt[i] = 1.0
            sub_h[i] = 0.0
            li = int(flat.node_leaf_idx[i])
            role = leaf_roles[li] if 0 <= li < len(leaf_roles) else ""
            if role in _PARTY_SET:
                has_party[i] = 1.0
            if role in _ROUTE_SET:
                has_route[i] = 1.0
            if role in _CARGO_SET:
                has_cargo[i] = 1.0
            if role in _FREIGHT_SET:
                has_freight[i] = 1.0
            if role in _LEGAL_SET:
                has_legal[i] = 1.0
            if role in _BRAND_SET:
                has_brand[i] = 1.0
        elif k in (NODE_KIND_V, NODE_KIND_H):
            kids = children_of[i]
            leaf_cnt[i] = sum(leaf_cnt[c] for c in kids)
            sub_h[i] = 1.0 + max((sub_h[c] for c in kids), default=0.0)
            has_party[i] = float(any(has_party[c] > 0.5 for c in kids))
            has_route[i] = float(any(has_route[c] > 0.5 for c in kids))
            has_cargo[i] = float(any(has_cargo[c] > 0.5 for c in kids))
            has_freight[i] = float(any(has_freight[c] > 0.5 for c in kids))
            has_legal[i] = float(any(has_legal[c] > 0.5 for c in kids))
            has_brand[i] = float(any(has_brand[c] > 0.5 for c in kids))

    feats = np.zeros((n, SUBTREE_FEAT_DIM), dtype=np.float32)
    feats[:, 0] = np.log1p(leaf_cnt) / 4.0
    feats[:, 1] = leaf_cnt / float(total_leaves)
    feats[:, 2] = sub_h / 8.0
    feats[:, 3] = has_party
    feats[:, 4] = has_route
    feats[:, 5] = has_cargo
    feats[:, 6] = has_freight
    feats[:, 7] = has_legal
    feats[:, 8] = has_brand
    feats[:, 9] = (flat.node_kind == NODE_KIND_V).astype(np.float32)
    feats[:, 10] = (flat.node_kind == NODE_KIND_H).astype(np.float32)
    feats[:, 11] = (flat.node_kind == NODE_KIND_SPACER).astype(np.float32)
    return feats


def _column_control(count: int | None, col_mask: np.ndarray) -> int:
    """Encode the same nullable count in training and sampling. Only K >= 2 has cuts."""
    if count is None:
        return 0
    if type(count) is not int or not 0 <= count <= TABLE_SLOTS:
        raise ValueError(f"Unsupported column count {count!r}")
    if count >= 2:
        col_mask[:count] = True
    return count + 1


def _pack_table_supervision(track: TableTrackEvidence, condition: CountCondition) -> dict[str, Any]:
    """Pack reversible table column CLR, individual cuts, attr_agreed gaps, dividers, & counts."""
    col_mask = np.zeros((TABLE_SLOTS,), dtype=bool)
    track_target = np.zeros((TABLE_SLOTS + 1,), dtype=np.float32)
    clr_sup_mask = np.zeros((TABLE_SLOTS,), dtype=bool)
    cut_target = np.zeros((TABLE_SLOTS - 1,), dtype=np.float32)
    cut_mask = np.zeros((TABLE_SLOTS - 1,), dtype=bool)
    gap_lo = np.zeros((TABLE_SLOTS - 1,), dtype=np.float32)
    gap_hi = np.ones((TABLE_SLOTS - 1,), dtype=np.float32)
    gap_mask = np.zeros((TABLE_SLOTS - 1,), dtype=bool)
    div_target = np.zeros((TABLE_SLOTS - 1, 2), dtype=np.float32)
    div_mask = np.zeros((TABLE_SLOTS - 1, 2), dtype=bool)

    ctrl_id = _column_control(condition.count, col_mask)
    active_k = condition.count or 0
    exact_cnt = active_k if condition.constraint == 0 else -1
    lb_cnt = condition.lower_bound or -1

    # Individually observed own-page V2 interior cuts (even on partial tables!)
    for i in range(active_k - 1):
        if track.interior_cut_mask[i]:
            val = track.interior_cuts_rel[i]
            if val is None or not 0.0 < val < 1.0:
                raise ValueError(f"Invalid measured {track.name} cut {i + 1}: {val}")
            cut_target[i] = val
            cut_mask[i] = True

    # A complete prefix alone does not establish the final column width.
    if (
        active_k >= 2
        and active_k == track.supported_count
        and all(cut_mask[i] for i in range(active_k - 1))
    ):
        cuts = [float(cut_target[i]) for i in range(active_k - 1)]
        widths = interior_cuts_rel_to_widths(cuts)
        clr = encode_column_widths_clr(widths)
        track_target[:active_k] = clr.astype(np.float32)
        clr_sup_mask[:active_k] = True

    # First-column text inset (strictly separate from interior cuts!)
    inset_mask = track.first_col_inset_mask and active_k >= 2
    if inset_mask:
        if track.first_col_inset_rel is None or not 0.0 <= track.first_col_inset_rel < 1.0:
            raise ValueError(f"Invalid {track.name} text inset {track.first_col_inset_rel}")
        track_target[TABLE_SLOTS] = track.first_col_inset_rel

    # Verified `attr_agreed` heading gap intervals on unobserved cuts!
    for g in track.gap_intervals:
        idx = int(g.k) - 1
        if (
            g.attr_agreed
            and 0 <= idx < max(0, active_k - 1)
            and not cut_mask[idx]
            and g.owner_rel_lo is not None
            and g.owner_rel_hi is not None
        ):
            if gap_mask[idx]:
                raise ValueError(f"Duplicate {track.name} gap at cut {g.k}")
            gap_lo[idx] = float(g.owner_rel_lo)
            gap_hi[idx] = float(g.owner_rel_hi)
            gap_mask[idx] = True

    # Own-page certified V2 header & body divider flags (slots k=1..6 -> index 0..5)
    for k in range(1, active_k):
        if track.header_divider_mask[k] and track.header_dividers[k] is not None:
            div_target[k - 1, 0] = 1.0 if track.header_dividers[k] else 0.0
            div_mask[k - 1, 0] = True
        if track.body_divider_mask[k] and track.body_dividers[k] is not None:
            div_target[k - 1, 1] = 1.0 if track.body_dividers[k] else 0.0
            div_mask[k - 1, 1] = True

    return {
        "col_mask": col_mask,
        "track_target": track_target,
        "clr_sup_mask": clr_sup_mask,
        "cut_target": cut_target,
        "cut_mask": cut_mask,
        "gap_lo": gap_lo,
        "gap_hi": gap_hi,
        "gap_mask": gap_mask,
        "inset_mask": inset_mask,
        "exact_cnt": exact_cnt,
        "lb_cnt": lb_cnt,
        "div_target": div_target,
        "div_mask": div_mask,
        "ctrl_id": ctrl_id,
    }


@dataclass(slots=True)
class FlowV8GpuDataset:
    """Contiguous GPU tensor dataset for zero-overhead Stage-2 batch indexing."""

    tensors: dict[str, torch.Tensor]
    sampling_probs: np.ndarray
    records: list[CompiledPageRecord]
    max_nodes: int

    def __len__(self) -> int:
        return len(self.records)

    def slice_batch(
        self, indices: Sequence[int] | np.ndarray | torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if isinstance(indices, torch.Tensor):
            idx_t = indices.to(self.tensors["node_kind"].device)
        else:
            idx_t = torch.as_tensor(
                indices, dtype=torch.long, device=self.tensors["node_kind"].device
            )
        return {k: v.index_select(0, idx_t) for k, v in self.tensors.items()}


def pack_records_to_gpu_dataset(
    records: Sequence[CompiledPageRecord],
    *,
    device: torch.device | str = "cuda",
    max_nodes: int = 128,
) -> FlowV8GpuDataset:
    """Pre-pack `CompiledPageRecord`s into contiguous VRAM tensors with full V2 provenance masks."""
    n_rec = len(records)
    if n_rec == 0:
        raise ValueError("Cannot pack empty record list")

    # Determine actual max nodes across records (never truncating a real tree silently!)
    flats: list[FlattenedTreeArrays] = []
    resolved_by_page: list[dict[int, BoxTuple]] = []
    req_max = 0
    for rec in records:
        tree = canonicalize_tree(rec.tree)
        fl = flatten_tree_unbounded(tree)
        resolved_by_page.append(resolve_tree_boxes(tree, rec.frame))
        flats.append(fl)
        req_max = max(req_max, len(fl.node_kind))
    n_slots = max(max_nodes, req_max)

    node_kind = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_role = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_parent = np.full((n_rec, n_slots), -1, dtype=np.int64)
    node_sib_pos = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_depth = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_mask = np.zeros((n_rec, n_slots), dtype=bool)
    leaf_node_mask = np.zeros((n_rec, n_slots), dtype=bool)
    node_leaf_idx = np.full((n_rec, n_slots), -1, dtype=np.int64)
    subtree_feats = np.zeros((n_rec, n_slots, SUBTREE_FEAT_DIM), dtype=np.float32)

    global_target = np.zeros((n_rec, GLOBAL_FLOW_DIM), dtype=np.float32)
    node_clr_target = np.zeros((n_rec, n_slots), dtype=np.float32)
    node_box_target = np.zeros((n_rec, n_slots, 4), dtype=np.float32)

    page_role_id = np.zeros((n_rec,), dtype=np.int64)
    form_style_id = np.zeros((n_rec,), dtype=np.int64)
    freight_ctrl_id = np.zeros((n_rec,), dtype=np.int64)

    # Strictly masked certified V2 discrete targets
    v2_border_target = np.zeros((n_rec, n_slots, 4), dtype=np.float32)
    v2_border_mask = np.zeros((n_rec, n_slots, 4), dtype=bool)
    v2_kind_target = np.zeros((n_rec, n_slots), dtype=np.int64)
    v2_kind_mask = np.zeros((n_rec, n_slots), dtype=bool)
    v2_place_target = np.zeros((n_rec, n_slots), dtype=np.int64)
    v2_place_mask = np.zeros((n_rec, n_slots), dtype=bool)
    v2_chrome_target = np.zeros((n_rec, n_slots), dtype=np.int64)
    v2_chrome_mask = np.zeros((n_rec, n_slots), dtype=bool)
    v2_caph_target = np.zeros((n_rec, n_slots), dtype=np.float32)
    v2_caph_mask = np.zeros((n_rec, n_slots), dtype=bool)

    # Independent horizontal alignment evidence for future objectives.
    # True is center, false is left only under the matching provenance mask.
    confirmed_anchor_mask = np.zeros((n_rec, n_slots), dtype=bool)
    confirmed_anchor_target = np.zeros_like(confirmed_anchor_mask)
    inferred_anchor_mask = np.zeros_like(confirmed_anchor_mask)
    inferred_anchor_target = np.zeros_like(confirmed_anchor_mask)
    inferred_anchor_dissent = np.zeros_like(confirmed_anchor_mask)

    # Table targets (cargo + freight)
    cargo_col_mask = np.zeros((n_rec, TABLE_SLOTS), dtype=bool)
    cargo_track_target = np.zeros((n_rec, TABLE_SLOTS + 1), dtype=np.float32)
    cargo_clr_sup = np.zeros((n_rec, TABLE_SLOTS), dtype=bool)
    cargo_cut_target = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=np.float32)
    cargo_cut_mask = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=bool)
    cargo_gap_lo = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=np.float32)
    cargo_gap_hi = np.ones((n_rec, TABLE_SLOTS - 1), dtype=np.float32)
    cargo_gap_mask = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=bool)
    cargo_inset_mask = np.zeros((n_rec,), dtype=bool)
    cargo_exact_cnt = np.full((n_rec,), -1, dtype=np.int64)
    cargo_lb_cnt = np.full((n_rec,), -1, dtype=np.int64)
    cargo_div_target = np.zeros((n_rec, TABLE_SLOTS - 1, 2), dtype=np.float32)
    cargo_div_mask = np.zeros((n_rec, TABLE_SLOTS - 1, 2), dtype=bool)
    cargo_col_ctrl = np.zeros((n_rec,), dtype=np.int64)

    freight_col_mask = np.zeros((n_rec, TABLE_SLOTS), dtype=bool)
    freight_track_target = np.zeros((n_rec, TABLE_SLOTS + 1), dtype=np.float32)
    freight_clr_sup = np.zeros((n_rec, TABLE_SLOTS), dtype=bool)
    freight_cut_target = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=np.float32)
    freight_cut_mask = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=bool)
    freight_gap_lo = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=np.float32)
    freight_gap_hi = np.ones((n_rec, TABLE_SLOTS - 1), dtype=np.float32)
    freight_gap_mask = np.zeros((n_rec, TABLE_SLOTS - 1), dtype=bool)
    freight_inset_mask = np.zeros((n_rec,), dtype=bool)
    freight_exact_cnt = np.full((n_rec,), -1, dtype=np.int64)
    freight_lb_cnt = np.full((n_rec,), -1, dtype=np.int64)
    freight_div_target = np.zeros((n_rec, TABLE_SLOTS - 1, 2), dtype=np.float32)
    freight_div_mask = np.zeros((n_rec, TABLE_SLOTS - 1, 2), dtype=bool)
    freight_col_ctrl = np.zeros((n_rec,), dtype=np.int64)

    sidebar_side_target = np.zeros((n_rec,), dtype=np.int64)
    sidebar_yspan_target = np.zeros((n_rec, 2), dtype=np.float32)

    weights = np.zeros((n_rec,), dtype=np.float64)

    for b, (rec, fl, resolved) in enumerate(zip(records, flats, resolved_by_page, strict=True)):
        n = len(fl.node_kind)
        leaf_roles = [leaf.structural_role for leaf in rec.leaves]
        controls = resolve_record_conditions(rec)

        node_kind[b, :n] = fl.node_kind
        node_parent[b, :n] = fl.node_parent
        node_sib_pos[b, :n] = fl.node_sib_pos  # UNBOUNDED exact structural order!
        node_depth[b, :n] = fl.node_depth  # UNBOUNDED exact structural depth!
        node_mask[b, :n] = True
        node_leaf_idx[b, :n] = fl.node_leaf_idx
        node_clr_target[b, :n] = fl.node_clr_logit
        subtree_feats[b, :n] = compute_subtree_descriptors(fl, leaf_roles)

        global_target[b, 0] = encode_aspect_ratio(rec.aspect_ratio)
        global_target[b, 1:5] = rec.frame

        page_role_id[b] = PAGE_ROLE_TO_ID[rec.effective_page_role]
        # Match Stage 1's structural context. A proposal can condition the
        # geometry without being promoted to a certified target.
        st_val = controls.form_style
        form_style_id[b] = FORM_STYLE_TO_ID[st_val] if st_val is not None else 0
        fr_val = controls.has_freight_grid
        freight_ctrl_id[b] = 0 if fr_val is None else (2 if fr_val else 1)

        for i in range(n):
            if fl.node_kind[i] == NODE_KIND_LEAF:
                li = int(fl.node_leaf_idx[i])
                leaf = rec.leaves[li]
                leaf_node_mask[b, i] = True
                node_role[b, i] = ROLE_TO_ID.get(leaf.structural_role, 0)
                node_box_target[b, i] = resolved[li]

                # Strictly own-page V2 certified discrete supervision!
                for s in range(4):
                    if leaf.v2_border_mask[s] and leaf.borders[s] is not None:
                        v2_border_target[b, i, s] = 1.0 if leaf.borders[s] else 0.0
                        v2_border_mask[b, i, s] = True
                if leaf.v2_kind_granted and leaf.region_kind in KIND_TO_ID:
                    v2_kind_target[b, i] = KIND_TO_ID[leaf.region_kind]
                    v2_kind_mask[b, i] = True
                if leaf.v2_placement_granted and leaf.caption_placement in PLACEMENT_TO_ID:
                    v2_place_target[b, i] = PLACEMENT_TO_ID[leaf.caption_placement]
                    v2_place_mask[b, i] = True
                if leaf.v2_chrome_granted and leaf.static_chrome_kind in CHROME_TO_ID:
                    v2_chrome_target[b, i] = CHROME_TO_ID[leaf.static_chrome_kind]
                    v2_chrome_mask[b, i] = True
                if leaf.v2_caption_h_granted and leaf.caption_h_norm is not None:
                    v2_caph_target[b, i] = float(np.clip(leaf.caption_h_norm, 0.0, 0.10))
                    v2_caph_mask[b, i] = True
                source = leaf.caption_anchor_source
                anchor = leaf.caption_anchor
                if source in CONFIRMED_ANCHOR_SOURCES:
                    if anchor != CONFIRMED_ANCHOR_SOURCES[source]:
                        raise ValueError(f"Horizontal anchor {anchor!r} disagrees with {source}")
                    confirmed_anchor_mask[b, i] = True
                    confirmed_anchor_target[b, i] = anchor == "center"
                elif source in INFERRED_ANCHOR_SOURCES:
                    if anchor not in ("center", "left"):
                        raise ValueError(f"Missing or invalid inferred anchor for {source}")
                    inferred_anchor_mask[b, i] = True
                    inferred_anchor_target[b, i] = anchor == "center"
                    inferred_anchor_dissent[b, i] = source == "paired_geometry_dissent"
                elif anchor is not None:
                    raise ValueError(f"Unexpected anchor for unsupported source {source!r}")

        # Cargo & freight tracks
        c_sup = _pack_table_supervision(rec.cargo_table, controls.cargo)
        cargo_col_mask[b] = c_sup["col_mask"]
        cargo_track_target[b] = c_sup["track_target"]
        cargo_clr_sup[b] = c_sup["clr_sup_mask"]
        cargo_cut_target[b] = c_sup["cut_target"]
        cargo_cut_mask[b] = c_sup["cut_mask"]
        cargo_gap_lo[b] = c_sup["gap_lo"]
        cargo_gap_hi[b] = c_sup["gap_hi"]
        cargo_gap_mask[b] = c_sup["gap_mask"]
        cargo_inset_mask[b] = c_sup["inset_mask"]
        cargo_exact_cnt[b] = c_sup["exact_cnt"]
        cargo_lb_cnt[b] = c_sup["lb_cnt"]
        cargo_div_target[b] = c_sup["div_target"]
        cargo_div_mask[b] = c_sup["div_mask"]
        cargo_col_ctrl[b] = c_sup["ctrl_id"]

        f_sup = _pack_table_supervision(rec.freight_table, controls.freight)
        freight_col_mask[b] = f_sup["col_mask"]
        freight_track_target[b] = f_sup["track_target"]
        freight_clr_sup[b] = f_sup["clr_sup_mask"]
        freight_cut_target[b] = f_sup["cut_target"]
        freight_cut_mask[b] = f_sup["cut_mask"]
        freight_gap_lo[b] = f_sup["gap_lo"]
        freight_gap_hi[b] = f_sup["gap_hi"]
        freight_gap_mask[b] = f_sup["gap_mask"]
        freight_inset_mask[b] = f_sup["inset_mask"]
        freight_exact_cnt[b] = f_sup["exact_cnt"]
        freight_lb_cnt[b] = f_sup["lb_cnt"]
        freight_div_target[b] = f_sup["div_target"]
        freight_div_mask[b] = f_sup["div_mask"]
        freight_col_ctrl[b] = f_sup["ctrl_id"]

        # Explicit margin sidebar overlay target
        sb = next((ov for ov in rec.overlays if ov.role == "margin_sidebar"), None)
        if sb is not None:
            sidebar_side_target[b] = 2 if sb.side == "right" else 1
            sidebar_yspan_target[b] = [sb.box[1], sb.box[3]]

        weights[b] = float(rec.cluster_sampling_weight)

    # Check feasibility once on CPU, before a batch can reach a training step.
    cargo_bounds = table_path_bounds(
        col_mask=cargo_col_mask,
        cut_target=cargo_cut_target,
        cut_mask=cargo_cut_mask,
        gap_lo=cargo_gap_lo,
        gap_hi=cargo_gap_hi,
        gap_mask=cargo_gap_mask,
        inset=cargo_track_target[:, TABLE_SLOTS],
        inset_mask=cargo_inset_mask,
    )
    freight_bounds = table_path_bounds(
        col_mask=freight_col_mask,
        cut_target=freight_cut_target,
        cut_mask=freight_cut_mask,
        gap_lo=freight_gap_lo,
        gap_hi=freight_gap_hi,
        gap_mask=freight_gap_mask,
        inset=freight_track_target[:, TABLE_SLOTS],
        inset_mask=freight_inset_mask,
    )
    dev = torch.device(device)
    t_parent = torch.from_numpy(node_parent).to(dev)
    t_sib = torch.from_numpy(node_sib_pos).to(dev)
    t_depth = torch.from_numpy(node_depth).to(dev)
    t_mask = torch.from_numpy(node_mask).to(dev)
    t_rel = build_tree_relation_matrix(t_parent, t_sib, t_depth, t_mask)

    tensors = {
        "node_kind": torch.from_numpy(node_kind).to(dev),
        "node_role": torch.from_numpy(node_role).to(dev),
        "node_parent": t_parent,
        "node_sib_pos": t_sib,
        "node_depth": t_depth,
        "node_mask": t_mask,
        "leaf_node_mask": torch.from_numpy(leaf_node_mask).to(dev),
        "node_leaf_idx": torch.from_numpy(node_leaf_idx).to(dev),
        "subtree_feats": torch.from_numpy(subtree_feats).to(dev),
        "rel_ids": t_rel,
        "global_target": torch.from_numpy(global_target).to(dev),
        "node_clr_target": torch.from_numpy(node_clr_target).to(dev),
        "node_box_target": torch.from_numpy(node_box_target).to(dev),
        "page_role_id": torch.from_numpy(page_role_id).to(dev),
        "form_style_id": torch.from_numpy(form_style_id).to(dev),
        "freight_ctrl_id": torch.from_numpy(freight_ctrl_id).to(dev),
        "v2_border_target": torch.from_numpy(v2_border_target).to(dev),
        "v2_border_mask": torch.from_numpy(v2_border_mask).to(dev),
        "v2_kind_target": torch.from_numpy(v2_kind_target).to(dev),
        "v2_kind_mask": torch.from_numpy(v2_kind_mask).to(dev),
        "v2_placement_target": torch.from_numpy(v2_place_target).to(dev),
        "v2_placement_mask": torch.from_numpy(v2_place_mask).to(dev),
        "v2_chrome_target": torch.from_numpy(v2_chrome_target).to(dev),
        "v2_chrome_mask": torch.from_numpy(v2_chrome_mask).to(dev),
        "v2_caption_h_target": torch.from_numpy(v2_caph_target).to(dev),
        "v2_caption_h_mask": torch.from_numpy(v2_caph_mask).to(dev),
        "confirmed_anchor_mask": torch.from_numpy(confirmed_anchor_mask).to(dev),
        "confirmed_anchor_target": torch.from_numpy(confirmed_anchor_target).to(dev),
        "inferred_anchor_mask": torch.from_numpy(inferred_anchor_mask).to(dev),
        "inferred_anchor_target": torch.from_numpy(inferred_anchor_target).to(dev),
        "inferred_anchor_dissent": torch.from_numpy(inferred_anchor_dissent).to(dev),
        "cargo_col_mask": torch.from_numpy(cargo_col_mask).to(dev),
        "cargo_path_bounds": torch.from_numpy(cargo_bounds).to(dev),
        "cargo_track_target": torch.from_numpy(cargo_track_target).to(dev),
        "cargo_clr_supervise_mask": torch.from_numpy(cargo_clr_sup).to(dev),
        "cargo_cut_target": torch.from_numpy(cargo_cut_target).to(dev),
        "cargo_cut_mask": torch.from_numpy(cargo_cut_mask).to(dev),
        "cargo_gap_lo": torch.from_numpy(cargo_gap_lo).to(dev),
        "cargo_gap_hi": torch.from_numpy(cargo_gap_hi).to(dev),
        "cargo_gap_mask": torch.from_numpy(cargo_gap_mask).to(dev),
        "cargo_inset_mask": torch.from_numpy(cargo_inset_mask).to(dev),
        "cargo_exact_count": torch.from_numpy(cargo_exact_cnt).to(dev),
        "cargo_lb_count": torch.from_numpy(cargo_lb_cnt).to(dev),
        "cargo_div_target": torch.from_numpy(cargo_div_target).to(dev),
        "cargo_div_mask": torch.from_numpy(cargo_div_mask).to(dev),
        "cargo_col_ctrl_id": torch.from_numpy(cargo_col_ctrl).to(dev),
        "freight_col_mask": torch.from_numpy(freight_col_mask).to(dev),
        "freight_path_bounds": torch.from_numpy(freight_bounds).to(dev),
        "freight_track_target": torch.from_numpy(freight_track_target).to(dev),
        "freight_clr_supervise_mask": torch.from_numpy(freight_clr_sup).to(dev),
        "freight_cut_target": torch.from_numpy(freight_cut_target).to(dev),
        "freight_cut_mask": torch.from_numpy(freight_cut_mask).to(dev),
        "freight_gap_lo": torch.from_numpy(freight_gap_lo).to(dev),
        "freight_gap_hi": torch.from_numpy(freight_gap_hi).to(dev),
        "freight_gap_mask": torch.from_numpy(freight_gap_mask).to(dev),
        "freight_inset_mask": torch.from_numpy(freight_inset_mask).to(dev),
        "freight_exact_count": torch.from_numpy(freight_exact_cnt).to(dev),
        "freight_lb_count": torch.from_numpy(freight_lb_cnt).to(dev),
        "freight_div_target": torch.from_numpy(freight_div_target).to(dev),
        "freight_div_mask": torch.from_numpy(freight_div_mask).to(dev),
        "freight_col_ctrl_id": torch.from_numpy(freight_col_ctrl).to(dev),
        "sidebar_side_target": torch.from_numpy(sidebar_side_target).to(dev),
        "sidebar_yspan_target": torch.from_numpy(sidebar_yspan_target).to(dev),
    }
    probs = weights / float(weights.sum())
    return FlowV8GpuDataset(
        tensors=tensors, sampling_probs=probs, records=list(records), max_nodes=n_slots
    )


def pack_topologies_to_inference_batch(
    topologies: Sequence[DecodedTopology],
    *,
    device: torch.device | str = "cuda",
) -> tuple[dict[str, torch.Tensor], list[FlattenedTreeArrays]]:
    """Pack Stage-1 generated `DecodedTopology` objects into a batched Stage-2 inference dict."""
    flats = [flatten_tree_unbounded(canonicalize_tree(t.tree)) for t in topologies]
    n_rec = len(topologies)
    n_slots = max(len(fl.node_kind) for fl in flats)

    node_kind = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_role = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_parent = np.full((n_rec, n_slots), -1, dtype=np.int64)
    node_sib_pos = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_depth = np.zeros((n_rec, n_slots), dtype=np.int64)
    node_mask = np.zeros((n_rec, n_slots), dtype=bool)
    subtree_feats = np.zeros((n_rec, n_slots, SUBTREE_FEAT_DIM), dtype=np.float32)

    page_role_id = np.zeros((n_rec,), dtype=np.int64)
    form_style_id = np.zeros((n_rec,), dtype=np.int64)
    freight_ctrl_id = np.zeros((n_rec,), dtype=np.int64)
    cargo_col_mask = np.zeros((n_rec, TABLE_SLOTS), dtype=bool)
    freight_col_mask = np.zeros((n_rec, TABLE_SLOTS), dtype=bool)
    cargo_col_ctrl = np.zeros((n_rec,), dtype=np.int64)
    freight_col_ctrl = np.zeros((n_rec,), dtype=np.int64)

    for b, (topo, fl) in enumerate(zip(topologies, flats, strict=True)):
        n = len(fl.node_kind)
        node_kind[b, :n] = fl.node_kind
        node_parent[b, :n] = fl.node_parent
        node_sib_pos[b, :n] = fl.node_sib_pos
        node_depth[b, :n] = fl.node_depth
        node_mask[b, :n] = True
        subtree_feats[b, :n] = compute_subtree_descriptors(fl, topo.leaf_roles)
        for i in range(n):
            if fl.node_kind[i] == NODE_KIND_LEAF:
                li = int(fl.node_leaf_idx[i])
                node_role[b, i] = ROLE_TO_ID.get(topo.leaf_roles[li], 0)

        page_role_id[b] = PAGE_ROLE_TO_ID[topo.page_role]
        form_style_id[b] = FORM_STYLE_TO_ID[topo.form_style] if topo.form_style is not None else 0
        freight_ctrl_id[b] = (
            0 if topo.has_freight_grid is None else (2 if topo.has_freight_grid else 1)
        )
        if topo.has_freight_grid is False and topo.freight_cols:
            raise ValueError("Positive freight count conflicts with explicit grid absence")
        cargo_col_ctrl[b] = _column_control(topo.cargo_cols, cargo_col_mask[b])
        freight_col_ctrl[b] = _column_control(topo.freight_cols, freight_col_mask[b])

    dev = torch.device(device)
    t_parent = torch.from_numpy(node_parent).to(dev)
    t_sib = torch.from_numpy(node_sib_pos).to(dev)
    t_depth = torch.from_numpy(node_depth).to(dev)
    t_mask = torch.from_numpy(node_mask).to(dev)
    t_rel = build_tree_relation_matrix(t_parent, t_sib, t_depth, t_mask)

    batch = {
        "node_kind": torch.from_numpy(node_kind).to(dev),
        "node_role": torch.from_numpy(node_role).to(dev),
        "node_parent": t_parent,
        "node_sib_pos": t_sib,
        "node_depth": t_depth,
        "node_mask": t_mask,
        "subtree_feats": torch.from_numpy(subtree_feats).to(dev),
        "rel_ids": t_rel,
        "page_role_id": torch.from_numpy(page_role_id).to(dev),
        "form_style_id": torch.from_numpy(form_style_id).to(dev),
        "freight_ctrl_id": torch.from_numpy(freight_ctrl_id).to(dev),
        "cargo_col_mask": torch.from_numpy(cargo_col_mask).to(dev),
        "freight_col_mask": torch.from_numpy(freight_col_mask).to(dev),
        "cargo_col_ctrl_id": torch.from_numpy(cargo_col_ctrl).to(dev),
        "freight_col_ctrl_id": torch.from_numpy(freight_col_ctrl).to(dev),
    }
    return batch, flats


def _box_iou_np(a: BoxTuple, b: BoxTuple) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-9, ua + ub - inter)


def _count_box_overlaps(boxes: Sequence[BoxTuple], tol: float = 0.003) -> int:
    overlaps = 0
    for i in range(len(boxes)):
        ax1, ay1, ax2, ay2 = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx1, by1, bx2, by2 = boxes[j]
            ox = min(ax2, bx2) - max(ax1, bx1)
            oy = min(ay2, by2) - max(ay1, by1)
            if ox > tol and oy > tol:
                overlaps += 1
    return overlaps


def evaluate_predicted_boxes_against_records(
    pred_boxes_per_page: Sequence[list[BoxTuple]],
    records: Sequence[CompiledPageRecord],
) -> dict[str, Any]:
    """Compute exact held-out geometry metrics: validity, overlaps, IoU, L1, Directed Contact F1."""
    valid_pages = 0
    total_overlaps = 0
    page_ious: list[float] = []
    core3_ious: list[float] = []
    page_l1s: list[float] = []
    cf1_buckets: dict[str, list[float]] = defaultdict(list)

    for pred_boxes, rec in zip(pred_boxes_per_page, records, strict=True):
        gt_resolved = resolve_tree_boxes(canonicalize_tree(rec.tree), rec.frame)
        gt_boxes = [gt_resolved[i] for i in range(len(rec.leaves))]
        roles = [leaf.structural_role for leaf in rec.leaves]

        ov = _count_box_overlaps(pred_boxes)
        oob = any(
            b[0] < -0.005
            or b[1] < -0.005
            or b[2] > 1.005
            or b[3] > 1.005
            or b[2] <= b[0]
            or b[3] <= b[1]
            for b in pred_boxes
        )
        total_overlaps += ov
        if ov == 0 and not oob:
            valid_pages += 1

        ious = [_box_iou_np(p, g) for p, g in zip(pred_boxes, gt_boxes, strict=True)]
        l1s = [
            float(np.mean([abs(a - b) for a, b in zip(p, g, strict=True)]))
            for p, g in zip(pred_boxes, gt_boxes, strict=True)
        ]
        page_ious.append(float(np.mean(ious)))
        page_l1s.append(float(np.mean(l1s)))

        c3 = [iou for iou, role in zip(ious, roles, strict=True) if role in CORE_COVER_ROLES]
        if c3:
            core3_ious.append(float(np.mean(c3)))

        cf1 = compute_directed_contact_f1(pred_boxes, roles, gt_boxes, roles)
        for k, v in cf1.items():
            cf1_buckets[k].append(v)

    return {
        "n_pages": len(records),
        "valid_pages": valid_pages,
        "valid_rate": round(valid_pages / max(1, len(records)), 5),
        "overlap_pairs": total_overlaps,
        "all_leaf_iou": round(float(np.mean(page_ious)), 5),
        "core3_iou": round(float(np.mean(core3_ious)) if core3_ious else 0.0, 5),
        "coord_l1": round(float(np.mean(page_l1s)), 5),
        "contact_f1_overall": round(float(np.mean(cf1_buckets["overall"])), 5),
        "contact_f1_core": round(float(np.mean(cf1_buckets["core"])), 5),
        "contact_f1_core_to_other": round(float(np.mean(cf1_buckets["core_to_other"])), 5),
        "contact_f1_other_to_other": round(float(np.mean(cf1_buckets["other_to_other"])), 5),
    }


def evaluate_equal_shares_baseline(
    train_records: Sequence[CompiledPageRecord],
    val_records: Sequence[CompiledPageRecord],
) -> dict[str, Any]:
    """Controlled Baseline 1: Equal sibling shares (`1/C`) + training median outer frame."""
    mean_frame = tuple(float(np.median([r.frame[c] for r in train_records])) for c in range(4))
    preds: list[list[BoxTuple]] = []
    for rec in val_records:
        fl = flatten_tree_unbounded(canonicalize_tree(rec.tree))
        n = len(fl.node_kind)
        boxes = vectorized_guillotine_walk(
            torch.from_numpy(fl.node_kind).unsqueeze(0),
            torch.from_numpy(fl.node_parent).unsqueeze(0),
            torch.from_numpy(fl.node_sib_pos).unsqueeze(0),
            torch.from_numpy(fl.node_depth).unsqueeze(0),
            torch.ones((1, n), dtype=torch.bool),
            torch.zeros((1, n), dtype=torch.float32),
            torch.tensor([mean_frame], dtype=torch.float32),
        )[0].numpy()
        leaf_map = {
            int(fl.node_leaf_idx[i]): tuple(float(v) for v in boxes[i])
            for i in range(n)
            if fl.node_kind[i] == NODE_KIND_LEAF
        }
        preds.append([leaf_map[i] for i in range(len(rec.leaves))])  # type: ignore[misc]
    return evaluate_predicted_boxes_against_records(preds, val_records)


def evaluate_conditional_median_baseline(
    train_records: Sequence[CompiledPageRecord],
    val_records: Sequence[CompiledPageRecord],
) -> dict[str, Any]:
    """Controlled Baseline 2: Conditional-Median per-(parent_axis, child_signature/role) shares."""
    frame_by_role: dict[str, list[BoxTuple]] = defaultdict(list)
    clr_by_key: dict[tuple[int, int, str], list[float]] = defaultdict(list)
    clr_by_kind_axis: dict[tuple[int, int], list[float]] = defaultdict(list)

    for rec in train_records:
        frame_by_role[rec.effective_page_role].append(rec.frame)
        fl = flatten_tree_unbounded(canonicalize_tree(rec.tree))
        roles = [leaf.structural_role for leaf in rec.leaves]
        for i in range(len(fl.node_kind)):
            p = int(fl.node_parent[i])
            if p < 0:
                continue
            p_axis = int(fl.node_kind[p])
            k_i = int(fl.node_kind[i])
            r_tag = (
                roles[int(fl.node_leaf_idx[i])]
                if k_i == NODE_KIND_LEAF
                else ("SPACER" if k_i == NODE_KIND_SPACER else f"SPLIT_{k_i}")
            )
            clr_by_key[(p_axis, k_i, r_tag)].append(float(fl.node_clr_logit[i]))
            clr_by_kind_axis[(p_axis, k_i)].append(float(fl.node_clr_logit[i]))

    med_frame_all = tuple(float(np.median([r.frame[c] for r in train_records])) for c in range(4))
    med_frame_by_role = {
        pr: tuple(float(np.median([f[c] for f in fs])) for c in range(4))
        for pr, fs in frame_by_role.items()
    }
    med_key = {k: float(np.median(v)) for k, v in clr_by_key.items()}
    med_ka = {k: float(np.median(v)) for k, v in clr_by_kind_axis.items()}

    preds: list[list[BoxTuple]] = []
    for rec in val_records:
        fl = flatten_tree_unbounded(canonicalize_tree(rec.tree))
        roles = [leaf.structural_role for leaf in rec.leaves]
        n = len(fl.node_kind)
        logits = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            p = int(fl.node_parent[i])
            if p < 0:
                continue
            p_axis = int(fl.node_kind[p])
            k_i = int(fl.node_kind[i])
            r_tag = (
                roles[int(fl.node_leaf_idx[i])]
                if k_i == NODE_KIND_LEAF
                else ("SPACER" if k_i == NODE_KIND_SPACER else f"SPLIT_{k_i}")
            )
            logits[i] = med_key.get((p_axis, k_i, r_tag), med_ka.get((p_axis, k_i), 0.0))

        fr = med_frame_by_role.get(rec.effective_page_role, med_frame_all)
        boxes = vectorized_guillotine_walk(
            torch.from_numpy(fl.node_kind).unsqueeze(0),
            torch.from_numpy(fl.node_parent).unsqueeze(0),
            torch.from_numpy(fl.node_sib_pos).unsqueeze(0),
            torch.from_numpy(fl.node_depth).unsqueeze(0),
            torch.ones((1, n), dtype=torch.bool),
            torch.from_numpy(logits).unsqueeze(0),
            torch.tensor([fr], dtype=torch.float32),
        )[0].numpy()
        leaf_map = {
            int(fl.node_leaf_idx[i]): tuple(float(v) for v in boxes[i])
            for i in range(n)
            if fl.node_kind[i] == NODE_KIND_LEAF
        }
        preds.append([leaf_map[i] for i in range(len(rec.leaves))])  # type: ignore[misc]
    return evaluate_predicted_boxes_against_records(preds, val_records)


def evaluate_model_on_val_dataset(
    model: SubtreeGuillotineFlowDiT,
    val_ds: FlowV8GpuDataset,
    *,
    steps: int = 24,
    seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Evaluate `SubtreeGuillotineFlowDiT` across multiple noise seeds on held-out records."""
    batch = val_ds.slice_batch(list(range(len(val_ds))))
    n_rec = len(val_ds)
    seed_geo_metrics: list[dict[str, Any]] = []

    # Discrete certified V2 head accuracy aggregated across first seed (geometry-conditioned!)
    v2_border_correct = v2_border_total = 0
    v2_kind_correct = v2_kind_total = 0
    v2_place_correct = v2_place_total = 0
    v2_chrome_correct = v2_chrome_total = 0
    v2_div_correct = v2_div_total = 0
    cut_l1_errs: list[float] = []

    for s_idx, seed in enumerate(seeds):
        sample = sample_flow_v8_heun(model, batch, steps=steps, seed=seed)
        boxes_np = sample["boxes"].detach().cpu().numpy()
        nk_np = batch["node_kind"].detach().cpu().numpy()
        nli_np = batch["node_leaf_idx"].detach().cpu().numpy()

        pred_per_page: list[list[BoxTuple]] = []
        for b, rec in enumerate(val_ds.records):
            lmap: dict[int, BoxTuple] = {}
            for i in range(nk_np.shape[1]):
                if nk_np[b, i] == NODE_KIND_LEAF:
                    lmap[int(nli_np[b, i])] = tuple(float(v) for v in boxes_np[b, i])  # type: ignore[assignment]
            pred_per_page.append([lmap[li] for li in range(len(rec.leaves))])
        seed_geo_metrics.append(
            evaluate_predicted_boxes_against_records(pred_per_page, val_ds.records)
        )

        if s_idx == 0:
            bm = batch["v2_border_mask"]
            if bool(bm.any().item()):
                bp = (sample["border_probs"] >= 0.5).float()
                v2_border_correct = int(((bp == batch["v2_border_target"]) & bm).sum().item())
                v2_border_total = int(bm.sum().item())

            km = batch["v2_kind_mask"]
            if bool(km.any().item()):
                kp = sample["kind_logits"].argmax(dim=-1)
                v2_kind_correct = int(((kp == batch["v2_kind_target"]) & km).sum().item())
                v2_kind_total = int(km.sum().item())

            pm = batch["v2_placement_mask"]
            if bool(pm.any().item()):
                pp = sample["placement_logits"].argmax(dim=-1)
                v2_place_correct = int(((pp == batch["v2_placement_target"]) & pm).sum().item())
                v2_place_total = int(pm.sum().item())

            cm = batch["v2_chrome_mask"]
            if bool(cm.any().item()):
                cp = sample["chrome_logits"].argmax(dim=-1)
                v2_chrome_correct = int(((cp == batch["v2_chrome_target"]) & cm).sum().item())
                v2_chrome_total = int(cm.sum().item())

            for prefix in ("cargo", "freight"):
                dm = batch[f"{prefix}_div_mask"]
                if bool(dm.any().item()):
                    dp = (sample[f"{prefix}_div_probs"] >= 0.5).float()
                    v2_div_correct += int(((dp == batch[f"{prefix}_div_target"]) & dm).sum().item())
                    v2_div_total += int(dm.sum().item())
                cm_cut = batch[f"{prefix}_cut_mask"]
                if bool(cm_cut.any().item()):
                    err = (sample[f"{prefix}_cuts_rel"] - batch[f"{prefix}_cut_target"]).abs()
                    cut_l1_errs.extend(err[cm_cut].detach().cpu().tolist())

    agg_keys = (
        "valid_rate",
        "all_leaf_iou",
        "core3_iou",
        "coord_l1",
        "contact_f1_overall",
        "contact_f1_core",
        "contact_f1_core_to_other",
        "contact_f1_other_to_other",
    )
    summary: dict[str, Any] = {
        "n_pages": n_rec,
        "n_seeds": len(seeds),
        "total_overlap_pairs_across_seeds": sum(m["overlap_pairs"] for m in seed_geo_metrics),
        "v2_border_acc": round(v2_border_correct / max(1, v2_border_total), 5),
        "v2_border_n": v2_border_total,
        "v2_kind_acc": round(v2_kind_correct / max(1, v2_kind_total), 5),
        "v2_kind_n": v2_kind_total,
        "v2_placement_acc": round(v2_place_correct / max(1, v2_place_total), 5),
        "v2_chrome_acc": round(v2_chrome_correct / max(1, v2_chrome_total), 5),
        "v2_divider_acc": round(v2_div_correct / max(1, v2_div_total), 5),
        "table_cut_l1": round(float(np.mean(cut_l1_errs)) if cut_l1_errs else 0.0, 5),
        "table_cut_n": len(cut_l1_errs),
    }
    for key in agg_keys:
        vals = [float(m[key]) for m in seed_geo_metrics]
        summary[key] = round(float(np.mean(vals)), 5)
    return summary


def train_subtree_flow_dit(
    train_ds: FlowV8GpuDataset,
    val_eval_ds: FlowV8GpuDataset,
    cfg: SubtreeFlowDiTConfig,
    *,
    max_steps: int = 8000,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    ema_decay: float = 0.995,
    eval_every: int = 400,
    patience_evals: int = 6,
    seed: int = 20261224,
    checkpoint_path: Path | None = None,
    initial_state: dict[str, torch.Tensor] | None = None,
) -> tuple[SubtreeGuillotineFlowDiT, dict[str, Any]]:
    """Train with EMA and held-out Heun stopping, optionally from pretrained weights.

    Construct the model under the same seed in every arm. Loading weights does
    not advance the dropout stream. Both optimizer and EMA start at this boundary.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = train_ds.tensors["node_kind"].device

    model = SubtreeGuillotineFlowDiT(cfg).to(device)
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98)
    )

    def _lr_lambda(step: int) -> float:
        warmup = min(400, max(50, max_steps // 15))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, max_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    rng = np.random.default_rng(seed)
    torch_rng = torch.Generator(device=device)
    torch_rng.manual_seed(seed + 7)
    n_train = len(train_ds)

    best_score = -1.0
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    no_improve = 0
    history: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        model.train()
        idx = rng.choice(n_train, size=batch_size, replace=True, p=train_ds.sampling_probs)
        batch = train_ds.slice_batch(idx)

        optimizer.zero_grad(set_to_none=True)
        loss, step_m = compute_flow_v8_losses(model, batch, rng_generator=torch_rng)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite Flow V8 loss at step {step}: {step_m}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # EMA update
        with torch.no_grad():
            decay = min(ema_decay, (1.0 + step) / (10.0 + step))
            for ep, mp in zip(ema_model.parameters(), model.parameters(), strict=True):
                ep.mul_(decay).add_(mp, alpha=1.0 - decay)

        if step % eval_every == 0 or step == max_steps:
            val_m = evaluate_model_on_val_dataset(ema_model, val_eval_ds, steps=24, seeds=(0,))
            # Combined selection score: all-leaf IoU + 0.5 * core3 IoU + 0.3 * core Contact F1
            score = (
                val_m["all_leaf_iou"]
                + 0.5 * val_m["core3_iou"]
                + 0.3 * val_m["contact_f1_core"]
                - 0.5 * val_m["coord_l1"]
            )
            entry = {
                "step": step,
                "train_total": round(step_m["total"], 4),
                "train_box_l1": round(step_m["box_l1"], 5),
                "val_all_iou": val_m["all_leaf_iou"],
                "val_core3_iou": val_m["core3_iou"],
                "val_l1": val_m["coord_l1"],
                "val_cf1_core": val_m["contact_f1_core"],
                "val_border_acc": val_m["v2_border_acc"],
                "val_kind_acc": val_m["v2_kind_acc"],
                "score": round(score, 5),
            }
            history.append(entry)
            print(
                f"  [step {step:5d}] loss={step_m['total']:.3f} boxL1={step_m['box_l1']:.4f} | "
                f"val IoU={val_m['all_leaf_iou']:.4f} core3={val_m['core3_iou']:.4f} "
                f"L1={val_m['coord_l1']:.4f} cF1={val_m['contact_f1_core']:.4f} "
                f"bAcc={val_m['v2_border_acc']:.3f} kAcc={val_m['v2_kind_acc']:.3f}",
                flush=True,
            )

            if score > best_score + 1e-4:
                best_score = score
                best_step = step
                best_val_metrics = val_m
                best_state = {
                    k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience_evals:
                    break

    if best_state is None:
        raise RuntimeError("No valid Stage-2 checkpoint captured")
    ema_model.load_state_dict(best_state)
    ema_model.eval()

    summary: dict[str, Any] = {
        "n_params": n_params,
        "n_train": n_train,
        "n_val": len(val_eval_ds),
        "best_step": best_step,
        "best_score": round(best_score, 5),
        "best_val_metrics": best_val_metrics,
        "stopped_step": history[-1]["step"] if history else 0,
        "history": history,
        "config": asdict(cfg),
    }
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": best_state, "config": asdict(cfg), "summary": summary},
            checkpoint_path,
        )
    return ema_model, summary


def blueprint_from_flow_sample(
    topo: DecodedTopology,
    flat: FlattenedTreeArrays,
    sample_out: dict[str, torch.Tensor],
    batch_idx: int,
    *,
    page_id: str,
    page_number: int = 1,
    total_pages: int = 1,
    snap_spines: bool = True,
    spine_tol_x: float = 0.028,
    use_physical_contract: bool = True,
    physical_prior: PhysicalFormPrior | None = None,
    freight_schema_variant: int = 0,
) -> RenderPageBlueprint:
    """Convert one `sample_flow_v8_heun` prediction into a renderer-ready `RenderPageBlueprint`."""
    aspect = float(sample_out["aspect_ratio"][batch_idx].item())
    frame = tuple(float(v) for v in sample_out["frame"][batch_idx].detach().cpu().tolist())
    boxes = sample_out["boxes"][batch_idx].detach().cpu().numpy()
    b_probs = sample_out["border_probs"][batch_idx].detach().cpu().numpy()
    k_logits = sample_out["kind_logits"][batch_idx].detach().cpu().numpy()
    p_logits = sample_out["placement_logits"][batch_idx].detach().cpu().numpy()
    c_logits = sample_out["chrome_logits"][batch_idx].detach().cpu().numpy()
    cap_hs = sample_out["caption_h"][batch_idx].detach().cpu().numpy()

    form_style = topo.form_style or "full_ruled"
    has_fr = bool(topo.has_freight_grid)

    if use_physical_contract:
        boxes = solve_shared_x_boundaries(
            flat,
            boxes,
            topo.leaf_roles,
            b_probs,
            form_style=form_style,
            prior=physical_prior,
        )
        boxes = repair_starved_vertical_bands(
            flat,
            boxes,
            topo.leaf_roles,
            page_role=topo.page_role,
            has_freight_grid=has_fr,
            prior=physical_prior,
        )
    elif snap_spines and spine_tol_x > 0.0:
        boxes = snap_guillotine_spines(flat, boxes, tol_x=spine_tol_x, tol_y=0.0)

    regions: list[RenderRegionSpec] = []
    for i in range(len(flat.node_kind)):
        if flat.node_kind[i] != NODE_KIND_LEAF:
            continue
        li = int(flat.node_leaf_idx[i])
        role = topo.leaf_roles[li]
        box: BoxTuple = tuple(float(v) for v in boxes[i])  # type: ignore[assignment]

        # Decode certified V2 heads (ignoring index 0=[UNK] for kind!)
        kind_id = int(np.argmax(k_logits[i, 1:])) + 1
        pred_kind = REGION_KINDS[kind_id - 1]
        # Respect explicit `has_freight_grid == False` by never labeling a non-grid as freight_table
        if role == "freight_charges" and not has_fr and pred_kind == "freight_table":
            pred_kind = "freight_panel"

        place_id = int(np.argmax(p_logits[i]))
        pred_place = CAPTION_PLACEMENTS[place_id]
        if pred_place == "rotated_sidebar":
            pred_place = "above"

        chrome_id = int(np.argmax(c_logits[i]))
        pred_chrome = STATIC_CHROME_KINDS[chrome_id]

        if form_style == "borderless_overlay":
            borders = (False, False, False, False)
        else:
            borders = tuple(bool(b_probs[i, s] >= 0.5) for s in range(4))  # type: ignore[assignment]

        regions.append(
            RenderRegionSpec(
                region_id=f"R{li + 1:02d}",
                role=role,
                region_kind=pred_kind,
                box=box,
                borders=borders,
                caption_placement=pred_place,
                static_chrome_kind=pred_chrome,
                caption_h_norm=float(np.clip(cap_hs[i], 0.008, 0.04)),
                orientation="horizontal",
            )
        )

    # Build unified TableColumnPlans from predicted reversible CLR interior cuts & dividers!
    order_prior = (
        physical_prior.table_orders
        if use_physical_contract and physical_prior is not None
        else None
    )
    cargo_plan = None
    c_cols = topo.cargo_cols or 0
    c_owner = primary_cargo_region(regions) or next(
        (r for r in regions if r.role == "cargo_header"), None
    )
    if c_owner is not None and c_cols >= 2:
        k_use = min(TABLE_SLOTS, c_cols)
        cuts = sample_out["cargo_cuts_rel"][batch_idx, : k_use - 1].detach().cpu().tolist()
        inset = float(sample_out["cargo_inset_rel"][batch_idx].item())
        c_divs = sample_out["cargo_div_probs"][batch_idx, : k_use - 1].detach().cpu().numpy()
        cargo_plan = build_unified_table_column_plan(
            "cargo",
            c_owner.box[0],
            c_owner.box[2],
            cuts,
            first_col_inset_rel=inset,
            order_prior=order_prior,
            header_dividers=[bool(c_divs[j, 0] >= 0.5) for j in range(k_use - 1)],
            body_dividers=[bool(c_divs[j, 1] >= 0.5) for j in range(k_use - 1)],
        )

        if use_physical_contract:
            cargo_plan = fit_cargo_columns(cargo_plan)

    freight_plan = None
    f_cols = topo.freight_cols or 0
    f_owner = freight_grid_owner(regions, physical_contract=use_physical_contract)
    if has_fr and f_owner is not None and f_cols >= 2:
        k_use = min(TABLE_SLOTS, f_cols)
        cuts = sample_out["freight_cuts_rel"][batch_idx, : k_use - 1].detach().cpu().tolist()
        inset = float(sample_out["freight_inset_rel"][batch_idx].item())
        f_divs = sample_out["freight_div_probs"][batch_idx, : k_use - 1].detach().cpu().numpy()
        if use_physical_contract:
            freight_plan = build_freight_table_plan_v2(
                f_owner.box[0],
                f_owner.box[2],
                cuts,
                first_col_inset_rel=inset,
                header_dividers=[bool(f_divs[j, 0] >= 0.5) for j in range(k_use - 1)],
                body_dividers=[bool(f_divs[j, 1] >= 0.5) for j in range(k_use - 1)],
                schema_variant=freight_schema_variant,
                order_prior=order_prior,
            )
        else:
            freight_plan = build_unified_table_column_plan(
                "freight",
                f_owner.box[0],
                f_owner.box[2],
                cuts,
                first_col_inset_rel=inset,
                header_dividers=[bool(f_divs[j, 0] >= 0.5) for j in range(k_use - 1)],
                body_dividers=[bool(f_divs[j, 1] >= 0.5) for j in range(k_use - 1)],
            )

    # Optional predicted margin sidebar overlay strictly outside base partition!
    overlays: list[OverlayItem] = []
    sb_side_id = int(torch.argmax(sample_out["sidebar_side_logits"][batch_idx]).item())
    if sb_side_id in (1, 2):
        ys = sample_out["sidebar_yspan"][batch_idx].detach().cpu().tolist()
        y1_s = max(0.06, min(0.50, min(ys)))
        y2_s = max(y1_s + 0.30, min(0.94, max(ys)))
        side_str = "left" if sb_side_id == 1 else "right"
        sb_box = (0.005, y1_s, 0.025, y2_s) if sb_side_id == 1 else (0.975, y1_s, 0.995, y2_s)
        dummy_ev = RegionEvidence(
            region_id="OV_SB",
            box=sb_box,
            proposal_box=sb_box,
            semantic_role="margin_sidebar",
            proposal_role="margin_sidebar",
            role_family=None,
            region_kind="margin_sidebar",
            proposal_kind="margin_sidebar",
            kind_family=None,
            caption_placement="rotated_sidebar",
            static_chrome_kind="rotated_legal",
            n_static_lines_bucket="1",
            orientation="rotated_ccw_90",
            caption_h_norm=None,
            print_present=True,
            borders=(False, False, False, False),
            proposal_borders=(False, False, False, False),
            v2_box_mask=(False, False, False, False),
            v2_allocated_mask=(False, False, False, False),
            v2_border_mask=(False, False, False, False),
            v2_role_granted=False,
            v2_kind_granted=False,
            v2_chrome_granted=False,
            v2_placement_granted=False,
            v2_caption_h_granted=False,
            v2_line_bucket_granted=False,
            v2_orientation_granted=False,
            v2_print_present_granted=False,
            reader_pair_role_agreed=False,
            reader_pair_kind_agreed=False,
            reader_explicit_role_conflict=False,
            reader_explicit_kind_conflict=False,
            reader_adverse_instance=False,
            attr_adverse_basis=False,
        )
        overlays.append(
            OverlayItem("OV_SB", "margin_sidebar", sb_box, "rotated_ccw_90", side_str, dummy_ev)
        )

    return RenderPageBlueprint(
        page_id=page_id,
        page_role=topo.page_role,
        form_style=form_style,
        has_freight_grid=has_fr and freight_plan is not None,
        aspect_ratio=aspect,
        frame=frame,  # type: ignore[arg-type]
        regions=tuple(regions),
        overlays=tuple(overlays),
        cargo_plan=cargo_plan,
        freight_plan=freight_plan,
        page_number=page_number,
        total_pages=total_pages,
    )


__all__ = [
    "FlowV8GpuDataset",
    "blueprint_from_flow_sample",
    "compute_subtree_descriptors",
    "evaluate_conditional_median_baseline",
    "evaluate_equal_shares_baseline",
    "evaluate_model_on_val_dataset",
    "evaluate_predicted_boxes_against_records",
    "pack_records_to_gpu_dataset",
    "pack_topologies_to_inference_batch",
    "train_subtree_flow_dit",
]
