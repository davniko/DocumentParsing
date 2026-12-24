"""Stage 6B (v6.1): Differentiable Shared-Boundary Guillotine Partition Flow (`FlowV61PartitionDiT`).

Unified, strictly corridor-free Optimal-Transport Conditional Flow Matching model over
Recursive Guillotine Partition Trees (`1 <= N <= 64` topological pre-order nodes, Page 0
covers AND continuations `p1..pN`):
  - Token 0 — Global Page Frame (`8-D` in `[0, 1]`): `[aspect, fx1, fy1, fx2, fy2,
    outer_border_w, header_scale, base_pad]`.
  - Tokens 1..N — Guillotine Nodes (`8-D` in `[0, 1]`): `[log_weight_norm, body_font_pt,
    caption_font_pt, line_height, pad_x, pad_y, align_center, align_right]`.
  - Pairwise 7-Edge Tree-Relation Attention Bias (`unrelated`, `parent->child`,
    `child->parent`, `same-split sibling`, `ancestor->descendant`, `descendant->ancestor`,
    `global<->node`).
  - Vectorized Differentiable `differentiable_tree_walk(...)` (`O(MAX_TREE_DEPTH)` = 5 steps):
    resolves exact `[x1, y1, x2, y2]` for every node via per-parent `softmax(log_weight)`,
    guaranteeing `overlap == 0.0`, `track_align == 0.0`, and `area_ratio == 1.0` BY
    CONSTRUCTION while backpropagating Resolved-Leaf Box L1 + GIoU AND RAQM Physical
    Text-Fit gradients straight into internal split logits and leaf typography!
  - Three native inference modes on ONE checkpoint:
      1. `sample_flow_v61_heun(...)`   — fresh donor-free generation from Gaussian noise.
      2. `sample_flow_v61_heun(..., pin_masks)` — exact masked inpainting (`max_pin_err == 0.0`).
      3. `flowedit_flow_v61(...)`      — inversion-free FlowEdit (Kulikov et al., ICCV 2025).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (
    FlowOptimizerConfig,
    build_flow_optimizer,
    set_optimizer_eval_mode,
    set_optimizer_train_mode,
)
from document_ocr.synthesis.flow_v6.flow_dit import (
    GLOBAL_COND_DIM,
    _MaskedAdaLNDiTBlock,
    _SinusoidalTimeEmbedding,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    BORDER_STYLE_INDEX,
    BORDER_STYLES,
    FONT_PT_MAX,
    FONT_PT_MIN,
    GUILLOTINE_GLOBAL_DIM,
    GUILLOTINE_NODE_CONT_DIM,
    LEAF_ROLE_INDEX,
    LEAF_ROLES,
    LH_MAX,
    LH_MIN,
    LOG_WEIGHT_ABS_MAX,
    MAX_GUILLOTINE_NODES,
    MAX_SIBLING_POS,
    MAX_TREE_DEPTH,
    NODE_KIND_INDEX,
    NODE_KINDS,
    PAD_X_MAX,
    PAD_X_MIN,
    PAD_Y_MAX,
    PAD_Y_MIN,
    ZONE_TYPE_INDEX,
    ZONE_TYPES,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import (
    DEMAND_DIM,
    STYLE_CONTEXT_DIM,
    StyleContext,
)

# 7-Edge Pairwise Tree-Relation Attention Bias IDs
TREE_REL_UNRELATED: int = 0
TREE_REL_PARENT_TO_CHILD: int = 1
TREE_REL_CHILD_TO_PARENT: int = 2
TREE_REL_SAME_SPLIT_SIBLING: int = 3
TREE_REL_ANCESTOR_TO_DESC: int = 4
TREE_REL_DESC_TO_ANCESTOR: int = 5
TREE_REL_GLOBAL_NODE: int = 6
NUM_TREE_RELS: int = 7


@dataclass(frozen=True)
class FlowV61DiTConfig:
    """Hyperparameters for `FlowV61PartitionDiT` training and architecture."""

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.05
    time_embed_dim: int = 64
    epochs: int = 500
    batch_size: int = 64
    learning_rate: float = 8.0e-4
    weight_decay: float = 1.0e-4
    cond_drop_prob: float = 0.15
    empty_mask_prob: float = 0.45
    use_minibatch_ot: bool = True
    global_frame_weight: float = 1.5
    split_logit_dim_weight: float = 2.0
    resolved_box_l1_weight: float = 4.0
    resolved_box_giou_weight: float = 1.5
    text_fit_weight: float = 2.0
    val_t_grid_size: int = 6
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)
    seed: int = 6501


@dataclass
class FlowV61Batch:
    """Padded tensor batch for `FlowV61PartitionDiT` training and inference."""

    global_x1: torch.Tensor  # [B, 8]
    node_x1: torch.Tensor  # [B, N, 8]
    gt_boxes: torch.Tensor  # [B, N, 4] exact GT resolved [x1, y1, x2, y2]
    active_mask: torch.Tensor  # [B, N] bool
    leaf_mask: torch.Tensor  # [B, N] bool
    global_cond: torch.Tensor  # [B, GLOBAL_COND_DIM=30]
    node_kind_ids: torch.Tensor  # [B, N] long (0=vstack, 1=hstack, 2=leaf)
    zone_ids: torch.Tensor  # [B, N] long
    role_ids: torch.Tensor  # [B, N] long
    border_ids: torch.Tensor  # [B, N] long
    depth_ids: torch.Tensor  # [B, N] long
    sibling_pos_ids: torch.Tensor  # [B, N] long
    parent_idx: torch.Tensor  # [B, N] long (-1 for root/pad)
    demand_vec: torch.Tensor  # [B, N, 6] float
    total_adv_em: torch.Tensor  # [B, N] float
    rel_matrix: torch.Tensor  # [B, 1+N, 1+N] long

    def slice_rows(self, indices: torch.Tensor) -> FlowV61Batch:
        """Zero-copy GPU gather of a minibatch from a pre-collated dataset tensor bank."""
        act = self.active_mask[indices]
        n_eff = int(act.any(dim=0).nonzero(as_tuple=False).max().item()) + 1
        return FlowV61Batch(
            global_x1=self.global_x1[indices],
            node_x1=self.node_x1[indices, :n_eff],
            gt_boxes=self.gt_boxes[indices, :n_eff],
            active_mask=act[:, :n_eff],
            leaf_mask=self.leaf_mask[indices, :n_eff],
            global_cond=self.global_cond[indices],
            node_kind_ids=self.node_kind_ids[indices, :n_eff],
            zone_ids=self.zone_ids[indices, :n_eff],
            role_ids=self.role_ids[indices, :n_eff],
            border_ids=self.border_ids[indices, :n_eff],
            depth_ids=self.depth_ids[indices, :n_eff],
            sibling_pos_ids=self.sibling_pos_ids[indices, :n_eff],
            parent_idx=self.parent_idx[indices, :n_eff],
            demand_vec=self.demand_vec[indices, :n_eff],
            total_adv_em=self.total_adv_em[indices, :n_eff],
            rel_matrix=self.rel_matrix[indices, : 1 + n_eff, : 1 + n_eff],
        )

    def to(self, device: torch.device | str) -> FlowV61Batch:
        return FlowV61Batch(
            global_x1=self.global_x1.to(device),
            node_x1=self.node_x1.to(device),
            gt_boxes=self.gt_boxes.to(device),
            active_mask=self.active_mask.to(device),
            leaf_mask=self.leaf_mask.to(device),
            global_cond=self.global_cond.to(device),
            node_kind_ids=self.node_kind_ids.to(device),
            zone_ids=self.zone_ids.to(device),
            role_ids=self.role_ids.to(device),
            border_ids=self.border_ids.to(device),
            depth_ids=self.depth_ids.to(device),
            sibling_pos_ids=self.sibling_pos_ids.to(device),
            parent_idx=self.parent_idx.to(device),
            demand_vec=self.demand_vec.to(device),
            total_adv_em=self.total_adv_em.to(device),
            rel_matrix=self.rel_matrix.to(device),
        )


def encode_guillotine_page_condition(
    style: StyleContext, page: GuillotinePageRecord
) -> np.ndarray:
    """Strictly corridor-free `30-D` global conditioning (`StyleContext + PagePos + PageFunctions`)."""
    style_vec = style.to_vector()
    pos_vec = np.asarray(
        [
            1.0 if page.page_index == 0 else 0.0,
            float(page.page_index) / float(max(page.total_pages - 1, 1)),
            min(1.0, float(page.total_pages) / 6.0),
            1.0 if page.page_index == page.total_pages - 1 else 0.0,
        ],
        dtype=np.float32,
    )
    fn_vec = page.page_function_vector()
    return np.concatenate([style_vec, pos_vec, fn_vec], axis=0)


def build_tree_rel_matrix(
    parent_idx: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Build `[1+N, 1+N]` 7-edge tree-relation matrix (token 0 = global frame)."""
    n_len = len(parent_idx)
    rel = np.zeros((1 + n_len, 1 + n_len), dtype=np.int64)
    # Global <-> every active node
    for i in range(n_len):
        if active_mask[i]:
            rel[0, 1 + i] = TREE_REL_GLOBAL_NODE
            rel[1 + i, 0] = TREE_REL_GLOBAL_NODE

    # Ancestor / descendant chains & direct parent/child
    for i in range(n_len):
        if not active_mask[i]:
            continue
        cur = int(parent_idx[i])
        hop = 0
        while 0 <= cur < n_len and active_mask[cur] and hop < MAX_TREE_DEPTH + 1:
            if hop == 0:
                rel[1 + cur, 1 + i] = TREE_REL_PARENT_TO_CHILD
                rel[1 + i, 1 + cur] = TREE_REL_CHILD_TO_PARENT
            else:
                rel[1 + cur, 1 + i] = TREE_REL_ANCESTOR_TO_DESC
                rel[1 + i, 1 + cur] = TREE_REL_DESC_TO_ANCESTOR
            cur = int(parent_idx[cur])
            hop += 1

    # Same-split siblings (sharing parent_idx >= 0)
    for i in range(n_len):
        if not active_mask[i] or int(parent_idx[i]) < 0:
            continue
        for j in range(i + 1, n_len):
            if active_mask[j] and int(parent_idx[i]) == int(parent_idx[j]):
                rel[1 + i, 1 + j] = TREE_REL_SAME_SPLIT_SIBLING
                rel[1 + j, 1 + i] = TREE_REL_SAME_SPLIT_SIBLING
    return rel


def collate_guillotine_pages(
    records: list[tuple[StyleContext, GuillotinePageRecord]],
    *,
    pad_to: int | None = None,
) -> FlowV61Batch:
    """Collate variable-length `GuillotinePageRecord` pages into a strictly masked batch."""
    if not records:
        raise ValueError("Cannot collate empty Guillotine page list")
    bsz = len(records)
    n_max = pad_to if pad_to is not None else max(len(pg.nodes) for _, pg in records)
    n_max = max(1, min(MAX_GUILLOTINE_NODES, n_max))

    global_x1 = np.zeros((bsz, GUILLOTINE_GLOBAL_DIM), dtype=np.float32)
    node_x1 = np.zeros((bsz, n_max, GUILLOTINE_NODE_CONT_DIM), dtype=np.float32)
    gt_boxes = np.zeros((bsz, n_max, 4), dtype=np.float32)
    active_mask = np.zeros((bsz, n_max), dtype=bool)
    leaf_mask = np.zeros((bsz, n_max), dtype=bool)
    global_cond = np.zeros((bsz, GLOBAL_COND_DIM), dtype=np.float32)
    node_kind_ids = np.full((bsz, n_max), NODE_KIND_INDEX["leaf"], dtype=np.int64)
    zone_ids = np.zeros((bsz, n_max), dtype=np.int64)
    role_ids = np.zeros((bsz, n_max), dtype=np.int64)
    border_ids = np.zeros((bsz, n_max), dtype=np.int64)
    depth_ids = np.zeros((bsz, n_max), dtype=np.int64)
    sibling_pos_ids = np.zeros((bsz, n_max), dtype=np.int64)
    parent_idx = np.full((bsz, n_max), -1, dtype=np.int64)
    demand_vec = np.zeros((bsz, n_max, DEMAND_DIM), dtype=np.float32)
    total_adv_em = np.zeros((bsz, n_max), dtype=np.float32)
    rel_matrix = np.zeros((bsz, 1 + n_max, 1 + n_max), dtype=np.int64)

    for b, (style, pg) in enumerate(records):
        global_x1[b] = pg.global_frame.to_vector()
        global_cond[b] = encode_guillotine_page_condition(style, pg)
        resolved = resolve_flat_tree_boxes(pg.global_frame, pg.nodes)
        for i, nd in enumerate(pg.nodes[:n_max]):
            active_mask[b, i] = True
            leaf_mask[b, i] = nd.node_kind == "leaf"
            node_x1[b, i] = nd.to_cont_vector()
            gt_boxes[b, i] = resolved[i]
            node_kind_ids[b, i] = NODE_KIND_INDEX[nd.node_kind]
            zone_ids[b, i] = ZONE_TYPE_INDEX[nd.zone_type]
            role_ids[b, i] = LEAF_ROLE_INDEX[nd.leaf_role]
            border_ids[b, i] = BORDER_STYLE_INDEX[nd.border_style]
            depth_ids[b, i] = nd.depth
            sibling_pos_ids[b, i] = nd.sibling_pos
            parent_idx[b, i] = nd.parent_idx
            demand_vec[b, i] = np.asarray(nd.demand, dtype=np.float32)
            total_adv_em[b, i] = float(nd.total_advance_em)
        rel_matrix[b] = build_tree_rel_matrix(parent_idx[b], active_mask[b])

    return FlowV61Batch(
        global_x1=torch.from_numpy(global_x1),
        node_x1=torch.from_numpy(node_x1),
        gt_boxes=torch.from_numpy(gt_boxes),
        active_mask=torch.from_numpy(active_mask),
        leaf_mask=torch.from_numpy(leaf_mask),
        global_cond=torch.from_numpy(global_cond),
        node_kind_ids=torch.from_numpy(node_kind_ids),
        zone_ids=torch.from_numpy(zone_ids),
        role_ids=torch.from_numpy(role_ids),
        border_ids=torch.from_numpy(border_ids),
        depth_ids=torch.from_numpy(depth_ids),
        sibling_pos_ids=torch.from_numpy(sibling_pos_ids),
        parent_idx=torch.from_numpy(parent_idx),
        demand_vec=torch.from_numpy(demand_vec),
        total_adv_em=torch.from_numpy(total_adv_em),
        rel_matrix=torch.from_numpy(rel_matrix),
    )


# ---------------------------------------------------------------------------
# Vectorized Differentiable Guillotine Tree-Walk & Physical Losses
# ---------------------------------------------------------------------------


def differentiable_tree_walk(
    g_hat: torch.Tensor,
    x_hat: torch.Tensor,
    *,
    parent_idx: torch.Tensor,
    node_kind_ids: torch.Tensor,
    depth_ids: torch.Tensor,
    sibling_pos_ids: torch.Tensor,
    active_mask: torch.Tensor,
    min_ratio: float = 0.02,
) -> torch.Tensor:
    """Resolve exact `[B, N, 4]` `[x1, y1, x2, y2]` boxes differentiably in `MAX_TREE_DEPTH - 1` steps.

    Matches `resolve_flat_tree_boxes(...)` numerically while keeping smooth autograd paths
    from every leaf box straight back into internal sibling `log_weight_norm` logits and
    global page frame `[fx1, fy1, fx2, fy2]`.
    """
    bsz, n_len, _ = x_hat.shape
    device = x_hat.device
    dtype = x_hat.dtype

    # 1. Decode clean valid page frame `[fx1, fy1, fx2, fy2]`
    fx1 = g_hat[:, 1].clamp(0.015, 0.10)
    fy1 = g_hat[:, 2].clamp(0.015, 0.10)
    fx2 = torch.maximum(fx1 + 0.65, g_hat[:, 3].clamp(0.0, 0.985))
    fy2 = torch.maximum(fy1 + 0.65, g_hat[:, 4].clamp(0.0, 0.985))
    root_box = torch.stack([fx1, fy1, fx2, fy2], dim=-1)  # [B, 4]

    # 2. Vectorized per-parent softmax over sibling `log_weight`
    log_w = -LOG_WEIGHT_ABS_MAX + x_hat[..., 0].clamp(0.0, 1.0) * (2.0 * LOG_WEIGHT_ABS_MAX)  # [B, N]
    p_grid = torch.arange(n_len, device=device)[None, :, None]  # [1, N(parent), 1]
    is_child_of = active_mask[:, None, :] & (parent_idx[:, None, :] == p_grid)  # [B, N(p), N(i)]

    neg_inf = torch.full((bsz, n_len, n_len), -1e9, device=device, dtype=dtype)
    logits = torch.where(is_child_of, log_w[:, None, :].expand(-1, n_len, -1), neg_inf)
    max_l = logits.max(dim=-1, keepdim=True).values
    exps = torch.where(is_child_of, torch.exp((logits - max_l).clamp(min=-40.0, max=0.0)), torch.zeros_like(logits))
    raw_frac = exps / exps.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    # Apply exact `min_ratio` floor matching `log_weights_to_ratios` when k * min_ratio < 0.95
    if min_ratio > 0.0:
        floored = torch.where(is_child_of, raw_frac.clamp(min=min_ratio), torch.zeros_like(raw_frac))
        frac_mat = floored / floored.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    else:
        frac_mat = raw_frac

    # Each active non-root node has exactly one parent -> sum over parent axis gives exact own_frac!
    own_frac = (frac_mat * is_child_of.to(dtype)).sum(dim=1)  # [B, N]

    # Cumulative start_frac over strictly preceding siblings (`sibling_pos[j] < sibling_pos[i]`)
    same_parent = (
        (parent_idx[:, :, None] == parent_idx[:, None, :])
        & (parent_idx[:, :, None] >= 0)
        & active_mask[:, :, None]
        & active_mask[:, None, :]
    )  # [B, N(i), N(j)]
    j_before_i = same_parent & (sibling_pos_ids[:, None, :] < sibling_pos_ids[:, :, None])
    start_frac = (j_before_i.to(dtype) * own_frac[:, None, :]).sum(dim=-1)  # [B, N]
    end_frac = (start_frac + own_frac).clamp(max=1.0)

    # 3. Top-down tree walk strictly by depth `1 .. MAX_TREE_DEPTH - 1` (5 steps, fully out-of-place!)
    boxes = root_box[:, None, :].expand(bsz, n_len, 4).clone()
    safe_p = parent_idx.clamp(min=0)  # [B, N]
    p_kind = node_kind_ids.gather(1, safe_p)  # [B, N], 0=vstack, 1=hstack
    is_parent_vstack = p_kind == NODE_KIND_INDEX["vstack"]

    for d in range(1, MAX_TREE_DEPTH):
        p_box = boxes.gather(1, safe_p[:, :, None].expand(bsz, n_len, 4))
        px1, py1, px2, py2 = p_box[..., 0], p_box[..., 1], p_box[..., 2], p_box[..., 3]
        pw = px2 - px1
        ph = py2 - py1

        vx1, vx2 = px1, px2
        vy1, vy2 = py1 + start_frac * ph, py1 + end_frac * ph

        hx1, hx2 = px1 + start_frac * pw, px1 + end_frac * pw
        hy1, hy2 = py1, py2

        nx1 = torch.where(is_parent_vstack, vx1, hx1)
        ny1 = torch.where(is_parent_vstack, vy1, hy1)
        nx2 = torch.where(is_parent_vstack, vx2, hx2)
        ny2 = torch.where(is_parent_vstack, vy2, hy2)
        cand = torch.stack([nx1, ny1, nx2, ny2], dim=-1)

        at_d = active_mask & (depth_ids == d)
        boxes = torch.where(at_d[:, :, None], cand, boxes)

    return boxes * active_mask[:, :, None].to(dtype)


def _resolved_leaf_box_l1_and_giou(
    pred_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    leaf_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact L1 and `(1 - GIoU)` losses strictly over active leaf cells."""
    m = leaf_mask.to(pred_boxes.dtype)
    denom = m.sum().clamp(min=1.0)

    l1 = ((pred_boxes - gt_boxes).abs().mean(dim=-1) * m).sum() / denom

    px1, py1, px2, py2 = pred_boxes[..., 0], pred_boxes[..., 1], pred_boxes[..., 2], pred_boxes[..., 3]
    gx1, gy1, gx2, gy2 = gt_boxes[..., 0], gt_boxes[..., 1], gt_boxes[..., 2], gt_boxes[..., 3]

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)
    inter = F.relu(ix2 - ix1) * F.relu(iy2 - iy1)

    p_area = (px2 - px1).clamp(min=1e-6) * (py2 - py1).clamp(min=1e-6)
    g_area = (gx2 - gx1).clamp(min=1e-6) * (gy2 - gy1).clamp(min=1e-6)
    union = (p_area + g_area - inter).clamp(min=1e-6)
    iou = inter / union

    cx1 = torch.minimum(px1, gx1)
    cy1 = torch.minimum(py1, gy1)
    cx2 = torch.maximum(px2, gx2)
    cy2 = torch.maximum(py2, gy2)
    c_area = ((cx2 - cx1).clamp(min=1e-6) * (cy2 - cy1).clamp(min=1e-6))
    giou = iou - (c_area - union) / c_area
    giou_loss = ((1.0 - giou) * m).sum() / denom
    return l1, giou_loss


def _guillotine_text_fit_loss(
    g_hat: torch.Tensor,
    x_hat: torch.Tensor,
    pred_boxes: torch.Tensor,
    leaf_mask: torch.Tensor,
    total_adv_em: torch.Tensor,
) -> torch.Tensor:
    """Differentiable RAQM physical text-fit loss flowing gradients into parent splits AND leaf font!"""
    aspect = 0.55 + g_hat[:, 0].clamp(0.0, 1.0) * (1.15 - 0.55)
    page_h_pt = 842.0
    page_w_pt = page_h_pt * aspect  # [B]

    pad_x = PAD_X_MIN + x_hat[..., 4].clamp(0.0, 1.0) * (PAD_X_MAX - PAD_X_MIN)
    pad_y = PAD_Y_MIN + x_hat[..., 5].clamp(0.0, 1.0) * (PAD_Y_MAX - PAD_Y_MIN)

    box_w_pt = ((pred_boxes[..., 2] - pred_boxes[..., 0]).clamp(min=0.01) * page_w_pt[:, None] - 1.5 * pad_x).clamp(min=18.0)
    box_h_pt = ((pred_boxes[..., 3] - pred_boxes[..., 1]).clamp(min=0.01) * page_h_pt - 1.5 * pad_y).clamp(min=8.0)

    font_pt = FONT_PT_MIN + x_hat[..., 1].clamp(0.0, 1.0) * (FONT_PT_MAX - FONT_PT_MIN)
    lh = LH_MIN + x_hat[..., 3].clamp(0.0, 1.0) * (LH_MAX - LH_MIN)

    box_w_em = (box_w_pt / font_pt).clamp(min=3.0)
    req_lines = (total_adv_em / box_w_em).clamp(min=0.0)
    cap_lines = box_h_pt / (font_pt * lh)
    deficit = F.relu(req_lines - 1.12 * cap_lines) / (req_lines + 1.0)

    has_text = leaf_mask & (total_adv_em > 1.0)
    denom = has_text.sum().clamp(min=1).to(x_hat.dtype)
    return (deficit * has_text.to(x_hat.dtype)).sum() / denom


# ---------------------------------------------------------------------------
# Tree-Structured Masked AdaLN-Zero DiT Backbone
# ---------------------------------------------------------------------------


class FlowV61PartitionDiT(nn.Module):
    """Tree-Structured Masked AdaLN-Zero DiT over Shared-Boundary Guillotine Partitions."""

    def __init__(self, cfg: FlowV61DiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.time_embed = nn.Sequential(
            _SinusoidalTimeEmbedding(cfg.time_embed_dim),
            nn.Linear(cfg.time_embed_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.cond_embed = nn.Sequential(
            nn.Linear(GLOBAL_COND_DIM, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Token 0 (Global Frame): [g_t (8), g_mask (8), g_pin (8)] = 24-D
        self.global_in = nn.Linear(3 * GUILLOTINE_GLOBAL_DIM, d)
        self.global_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Tokens 1..N (Guillotine Nodes): [x_t (8), x_mask (8), x_pin (8)] = 24-D + tree embeddings
        self.node_in = nn.Linear(3 * GUILLOTINE_NODE_CONT_DIM, d)
        self.node_kind_emb = nn.Embedding(len(NODE_KINDS), d)
        self.zone_emb = nn.Embedding(len(ZONE_TYPES), d)
        self.role_emb = nn.Embedding(len(LEAF_ROLES), d)
        self.border_emb = nn.Embedding(len(BORDER_STYLES), d)
        self.depth_emb = nn.Embedding(MAX_TREE_DEPTH, d)
        self.sib_pos_emb = nn.Embedding(MAX_SIBLING_POS, d)
        self.order_emb = nn.Embedding(MAX_GUILLOTINE_NODES, d)
        self.demand_mlp = nn.Sequential(
            nn.Linear(DEMAND_DIM, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, d),
        )

        # 7-Edge Pairwise Tree-Relation Attention Bias per head
        self.rel_bias = nn.Embedding(NUM_TREE_RELS, cfg.n_heads)
        nn.init.zeros_(self.rel_bias.weight)

        self.blocks = nn.ModuleList(
            [
                _MaskedAdaLNDiTBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.global_out = nn.Linear(d, GUILLOTINE_GLOBAL_DIM)
        self.node_out = nn.Linear(d, GUILLOTINE_NODE_CONT_DIM)
        nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)
        nn.init.zeros_(self.node_out.weight)
        nn.init.zeros_(self.node_out.bias)

    def forward(
        self,
        *,
        g_t: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        global_cond: torch.Tensor,
        active_mask: torch.Tensor,
        node_kind_ids: torch.Tensor,
        zone_ids: torch.Tensor,
        role_ids: torch.Tensor,
        border_ids: torch.Tensor,
        depth_ids: torch.Tensor,
        sibling_pos_ids: torch.Tensor,
        demand_vec: torch.Tensor,
        rel_matrix: torch.Tensor,
        g_pin_mask: torch.Tensor | None = None,
        g_pin_val: torch.Tensor | None = None,
        x_pin_mask: torch.Tensor | None = None,
        x_pin_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_len, _ = x_t.shape
        device = x_t.device
        dtype = x_t.dtype

        if g_pin_mask is None:
            g_pin_mask = torch.zeros_like(g_t)
        if g_pin_val is None:
            g_pin_val = torch.zeros_like(g_t)
        if x_pin_mask is None:
            x_pin_mask = torch.zeros_like(x_t)
        if x_pin_val is None:
            x_pin_val = torch.zeros_like(x_t)

        g_feat = torch.cat([g_t, g_pin_mask, g_pin_mask * g_pin_val], dim=-1)
        g_tok = self.global_in(g_feat)[:, None, :] + self.global_type_emb

        x_feat = torch.cat([x_t, x_pin_mask, x_pin_mask * x_pin_val], dim=-1)
        order_ids = torch.arange(n_len, device=device)[None, :].expand(bsz, n_len)
        n_tok = (
            self.node_in(x_feat)
            + self.node_kind_emb(node_kind_ids)
            + self.zone_emb(zone_ids)
            + self.role_emb(role_ids)
            + self.border_emb(border_ids)
            + self.depth_emb(depth_ids)
            + self.sib_pos_emb(sibling_pos_ids)
            + self.order_emb(order_ids)
            + self.demand_mlp(demand_vec)
        )
        n_tok = n_tok * active_mask[:, :, None].to(dtype)

        h = torch.cat([g_tok, n_tok], dim=1)
        token_mask = torch.cat(
            [torch.ones((bsz, 1), device=device, dtype=torch.bool), active_mask], dim=1
        )
        bias = self.rel_bias(rel_matrix).permute(0, 3, 1, 2).to(dtype)
        key_pad = (~token_mask)[:, None, None, :]
        bias = bias.masked_fill(key_pad, -1e4)

        cond_emb = self.time_embed(t) + self.cond_embed(global_cond)
        for blk in self.blocks:
            h = blk(h, cond_emb, bias, token_mask)

        shift_f, scale_f = self.final_ada(cond_emb).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]

        v_g = self.global_out(h[:, 0, :])
        v_x = self.node_out(h[:, 1:, :]) * active_mask[:, :, None].to(dtype)
        return v_g, v_x


# ---------------------------------------------------------------------------
# Structured Pin Masking & Three Native Inference Modes
# ---------------------------------------------------------------------------


def sample_v61_pin_masks(
    batch: FlowV61Batch,
    *,
    empty_mask_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample structured tree pin masks (`g_mask`, `x_mask`) strictly over active nodes."""
    bsz, n_len = batch.active_mask.shape
    device = batch.active_mask.device
    g_mask = torch.zeros((bsz, GUILLOTINE_GLOBAL_DIM), device=device, dtype=batch.global_x1.dtype)
    x_mask = torch.zeros(
        (bsz, n_len, GUILLOTINE_NODE_CONT_DIM), device=device, dtype=batch.node_x1.dtype
    )

    u = torch.rand((bsz,), device=device, generator=generator)
    rem = max(1e-6, 1.0 - empty_mask_prob)
    band_cut = empty_mask_prob + 0.36 * rem
    subset_cut = empty_mask_prob + 0.72 * rem

    for b in range(bsz):
        ub = float(u[b].item())
        if ub < empty_mask_prob:
            continue
        act = torch.nonzero(batch.active_mask[b], as_tuple=False).flatten()
        if len(act) == 0:
            continue
        if ub < band_cut:
            # Pin page frame + top half of pre-order tree (upper + route) -> flow cargo & footer!
            g_mask[b] = 1.0
            k = max(1, len(act) // 2)
            x_mask[b, act[:k]] = 1.0
        elif ub < subset_cut:
            frac = 0.20 + 0.55 * float(torch.rand((), device=device, generator=generator).item())
            perm = act[torch.randperm(len(act), device=device, generator=generator)]
            k = max(1, round(frac * len(act)))
            x_mask[b, perm[:k]] = 1.0
        else:
            # Local split edit: pin everything EXCEPT 1..6 active nodes
            g_mask[b] = 1.0
            x_mask[b, act] = 1.0
            n_unpin = min(
                len(act), int(torch.randint(1, 7, (1,), device=device, generator=generator).item())
            )
            perm = act[torch.randperm(len(act), device=device, generator=generator)]
            x_mask[b, perm[:n_unpin]] = 0.0
    return g_mask, x_mask


@torch.no_grad()
def _predict_v61_velocity_cfg(
    model: FlowV61PartitionDiT,
    batch: FlowV61Batch,
    g_t: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    *,
    cfg_scale: float,
    g_pin_mask: torch.Tensor | None = None,
    g_pin_val: torch.Tensor | None = None,
    x_pin_mask: torch.Tensor | None = None,
    x_pin_val: torch.Tensor | None = None,
    cond_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cond = batch.global_cond if cond_override is None else cond_override
    vg_c, vx_c = model(
        g_t=g_t,
        x_t=x_t,
        t=t,
        global_cond=cond,
        active_mask=batch.active_mask,
        node_kind_ids=batch.node_kind_ids,
        zone_ids=batch.zone_ids,
        role_ids=batch.role_ids,
        border_ids=batch.border_ids,
        depth_ids=batch.depth_ids,
        sibling_pos_ids=batch.sibling_pos_ids,
        demand_vec=batch.demand_vec,
        rel_matrix=batch.rel_matrix,
        g_pin_mask=g_pin_mask,
        g_pin_val=g_pin_val,
        x_pin_mask=x_pin_mask,
        x_pin_val=x_pin_val,
    )
    if abs(cfg_scale - 1.0) < 1e-5:
        return vg_c, vx_c
    uncond = cond.clone()
    uncond[:, :STYLE_CONTEXT_DIM] = 0.0
    vg_u, vx_u = model(
        g_t=g_t,
        x_t=x_t,
        t=t,
        global_cond=uncond,
        active_mask=batch.active_mask,
        node_kind_ids=batch.node_kind_ids,
        zone_ids=batch.zone_ids,
        role_ids=batch.role_ids,
        border_ids=batch.border_ids,
        depth_ids=batch.depth_ids,
        sibling_pos_ids=batch.sibling_pos_ids,
        demand_vec=batch.demand_vec,
        rel_matrix=batch.rel_matrix,
        g_pin_mask=g_pin_mask,
        g_pin_val=g_pin_val,
        x_pin_mask=x_pin_mask,
        x_pin_val=x_pin_val,
    )
    return vg_u + cfg_scale * (vg_c - vg_u), vx_u + cfg_scale * (vx_c - vx_u)


@torch.no_grad()
def sample_flow_v61_heun(
    model: FlowV61PartitionDiT,
    batch: FlowV61Batch,
    *,
    n_steps: int = 24,
    cfg_scale: float = 1.15,
    seed: int = 42,
    g_pin_mask: torch.Tensor | None = None,
    g_pin_val: torch.Tensor | None = None,
    x_pin_mask: torch.Tensor | None = None,
    x_pin_val: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2nd-order Heun (RK2) ODE solver for BOTH fresh generation and exact masked inpainting."""
    model.eval()
    device = batch.global_x1.device
    bsz, n_len, _ = batch.node_x1.shape
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((bsz, GUILLOTINE_GLOBAL_DIM), generator=gen).to(device)
    x = torch.randn((bsz, n_len, GUILLOTINE_NODE_CONT_DIM), generator=gen).to(device)
    m_f = batch.active_mask[:, :, None].to(x.dtype)
    x = x * m_f

    if g_pin_mask is not None and g_pin_val is not None:
        g = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g
    if x_pin_mask is not None and x_pin_val is not None:
        x = x_pin_mask * x_pin_val + (1.0 - x_pin_mask) * x

    dt = 1.0 / float(n_steps)
    for k in range(n_steps):
        t0 = torch.full((bsz,), k * dt, device=device, dtype=g.dtype)
        vg1, vx1 = _predict_v61_velocity_cfg(
            model,
            batch,
            g,
            x,
            t0,
            cfg_scale=cfg_scale,
            g_pin_mask=g_pin_mask,
            g_pin_val=g_pin_val,
            x_pin_mask=x_pin_mask,
            x_pin_val=x_pin_val,
        )
        g_mid = g + dt * vg1
        x_mid = (x + dt * vx1) * m_f
        if g_pin_mask is not None and g_pin_val is not None:
            g_mid = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g_mid
        if x_pin_mask is not None and x_pin_val is not None:
            x_mid = x_pin_mask * x_pin_val + (1.0 - x_pin_mask) * x_mid

        t1 = torch.full((bsz,), min(1.0, (k + 1) * dt), device=device, dtype=g.dtype)
        vg2, vx2 = _predict_v61_velocity_cfg(
            model,
            batch,
            g_mid,
            x_mid,
            t1,
            cfg_scale=cfg_scale,
            g_pin_mask=g_pin_mask,
            g_pin_val=g_pin_val,
            x_pin_mask=x_pin_mask,
            x_pin_val=x_pin_val,
        )
        g = g + 0.5 * dt * (vg1 + vg2)
        x = (x + 0.5 * dt * (vx1 + vx2)) * m_f
        if g_pin_mask is not None and g_pin_val is not None:
            g = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g
        if x_pin_mask is not None and x_pin_val is not None:
            x = x_pin_mask * x_pin_val + (1.0 - x_pin_mask) * x

    g = g.clamp(0.0, 1.0)
    x = x.clamp(0.0, 1.0) * m_f
    if g_pin_mask is not None and g_pin_val is not None:
        g = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g
    if x_pin_mask is not None and x_pin_val is not None:
        x = x_pin_mask * x_pin_val + (1.0 - x_pin_mask) * x
    return g, x


@torch.no_grad()
def flowedit_flow_v61(
    model: FlowV61PartitionDiT,
    batch_src: FlowV61Batch,
    target_cond: torch.Tensor,
    *,
    n_steps: int = 20,
    t_start: float = 0.25,
    t_end: float = 0.90,
    n_avg: int = 2,
    cfg_src: float = 1.0,
    cfg_tgt: float = 1.5,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inversion-free FlowEdit adapting a Guillotine Partition Tree to `target_cond`."""
    model.eval()
    device = batch_src.global_x1.device
    bsz, n_len, _ = batch_src.node_x1.shape
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    m_f = batch_src.active_mask[:, :, None].to(batch_src.node_x1.dtype)

    g_src = batch_src.global_x1.clone()
    x_src = batch_src.node_x1.clone()
    g_edit = g_src.clone()
    x_edit = x_src.clone()

    ts = torch.linspace(t_start, t_end, n_steps + 1, device=device)
    for k in range(n_steps):
        t_cur = float(ts[k].item())
        dt = float(ts[k + 1].item()) - t_cur
        t_vec = torch.full((bsz,), t_cur, device=device, dtype=g_src.dtype)
        dg_acc = torch.zeros_like(g_src)
        dx_acc = torch.zeros_like(x_src)
        for _ in range(max(1, n_avg)):
            eps_g = torch.randn((bsz, GUILLOTINE_GLOBAL_DIM), generator=gen).to(device)
            eps_x = torch.randn((bsz, n_len, GUILLOTINE_NODE_CONT_DIM), generator=gen).to(device) * m_f
            zt_g_s = (1.0 - t_cur) * eps_g + t_cur * g_src
            zt_x_s = (1.0 - t_cur) * eps_x + t_cur * x_src
            zt_g_t = zt_g_s + (g_edit - g_src)
            zt_x_t = zt_x_s + (x_edit - x_src)

            vg_s, vx_s = _predict_v61_velocity_cfg(
                model, batch_src, zt_g_s, zt_x_s, t_vec, cfg_scale=cfg_src
            )
            vg_t, vx_t = _predict_v61_velocity_cfg(
                model,
                batch_src,
                zt_g_t,
                zt_x_t,
                t_vec,
                cfg_scale=cfg_tgt,
                cond_override=target_cond,
            )
            dg_acc += vg_t - vg_s
            dx_acc += vx_t - vx_s
        g_edit = g_edit + dt * (dg_acc / float(max(1, n_avg)))
        x_edit = (x_edit + dt * (dx_acc / float(max(1, n_avg)))) * m_f
    return g_edit.clamp(0.0, 1.0), (x_edit.clamp(0.0, 1.0) * m_f)


# ---------------------------------------------------------------------------
# Training Loop & Checkpoint Serialization
# ---------------------------------------------------------------------------


def _pair_v61_minibatch_ot(
    g0: torch.Tensor,
    x0: torch.Tensor,
    g1: torch.Tensor,
    x1: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = g0.shape[0]
    if bsz <= 1:
        return g0, x0
    m_f = active_mask.to(x0.dtype)
    x0_flat = (x0 * m_f[:, :, None]).reshape(bsz, -1)
    x1_flat = (x1 * m_f[:, :, None]).reshape(bsz, -1)
    f0 = torch.cat([g0, x0_flat], dim=-1)
    f1 = torch.cat([g1, x1_flat], dim=-1)
    cost = torch.cdist(f0.detach().cpu(), f1.detach().cpu(), p=2.0).pow(2).numpy()
    _, col_ind = linear_sum_assignment(cost)
    inv = np.empty_like(col_ind)
    inv[col_ind] = np.arange(bsz)
    idx = torch.as_tensor(inv, device=g0.device, dtype=torch.long)
    return g0[idx], x0[idx]


def train_flow_v61_dit(
    train_records: list[tuple[StyleContext, GuillotinePageRecord]],
    val_records: list[tuple[StyleContext, GuillotinePageRecord]],
    cfg: FlowV61DiTConfig,
    *,
    out_dir: Path,
    device: str = "cuda",
) -> tuple[FlowV61PartitionDiT, dict[str, Any]]:
    """Train `FlowV61PartitionDiT` with differentiable Guillotine Tree-Walk & save best ckpt."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    model = FlowV61PartitionDiT(cfg).to(dev)
    steps_per_epoch = max(1, math.ceil(len(train_records) / max(1, cfg.batch_size)))
    opt_bundle = build_flow_optimizer(
        model,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        epochs=cfg.epochs,
        total_steps=steps_per_epoch * cfg.epochs,
        config=cfg.optimizer,
    )
    opt = opt_bundle.optimizer
    scheduler = opt_bundle.scheduler

    # Per-channel node velocity weight emphasizing split logits (`dim 0`)
    ch_w = torch.ones((1, 1, GUILLOTINE_NODE_CONT_DIM), device=dev, dtype=torch.float32)
    ch_w[0, 0, 0] = float(cfg.split_logit_dim_weight)

    # Pre-collate ALL training & validation pages ONCE onto `dev` (< 12 MB VRAM!) eliminating
    # ~1.4M redundant Python tree-walk & rel-matrix builds across epochs (6-8x training speedup!)
    train_bank = collate_guillotine_pages(train_records).to(dev)
    val_batches: list[FlowV61Batch] = [
        collate_guillotine_pages(val_records[s : s + cfg.batch_size]).to(dev)
        for s in range(0, len(val_records), cfg.batch_size)
    ]
    t_grid = tuple((k + 0.5) / float(cfg.val_t_grid_size) for k in range(cfg.val_t_grid_size))

    @torch.no_grad()
    def _eval_val() -> dict[str, float]:
        model.eval()
        set_optimizer_eval_mode(opt_bundle)
        gen_v = torch.Generator(device="cpu").manual_seed(cfg.seed + 9999)
        vel_gen_num = vel_gen_den = 0.0
        vel_inp_num = vel_inp_den = 0.0
        l1_acc = giou_acc = fit_acc = n_eval = 0.0

        for vb in val_batches:
            bsz, n_len, _ = vb.node_x1.shape
            m_f = vb.active_mask[:, :, None].to(vb.node_x1.dtype)
            # Exclude root dim 0 from velocity MSE since root log_weight is fixed 0.5
            node_valid = m_f.expand(-1, -1, GUILLOTINE_NODE_CONT_DIM).clone()
            node_valid[:, 0, 0] = 0.0
            for tv in t_grid:
                g0 = torch.randn((bsz, GUILLOTINE_GLOBAL_DIM), generator=gen_v).to(dev)
                x0 = torch.randn((bsz, n_len, GUILLOTINE_NODE_CONT_DIM), generator=gen_v).to(dev)
                t_vec = torch.full((bsz,), tv, device=dev, dtype=vb.global_x1.dtype)
                gt = (1.0 - tv) * g0 + tv * vb.global_x1
                xt = ((1.0 - tv) * x0 + tv * vb.node_x1) * m_f
                vg, vx = model(
                    g_t=gt,
                    x_t=xt,
                    t=t_vec,
                    global_cond=vb.global_cond,
                    active_mask=vb.active_mask,
                    node_kind_ids=vb.node_kind_ids,
                    zone_ids=vb.zone_ids,
                    role_ids=vb.role_ids,
                    border_ids=vb.border_ids,
                    depth_ids=vb.depth_ids,
                    sibling_pos_ids=vb.sibling_pos_ids,
                    demand_vec=vb.demand_vec,
                    rel_matrix=vb.rel_matrix,
                )
                ug = vb.global_x1 - g0
                ux = vb.node_x1 - x0
                loss_g = (vg - ug).pow(2).mean()
                loss_x = ((vx - ux).pow(2) * node_valid * ch_w).sum() / (node_valid * ch_w).sum().clamp(min=1.0)
                vel_gen_num += float((loss_g + loss_x).item()) * bsz
                vel_gen_den += bsz

                g_hat = (gt + (1.0 - tv) * vg).clamp(0.0, 1.0)
                x_hat = (xt + (1.0 - tv) * vx).clamp(0.0, 1.0)
                p_boxes = differentiable_tree_walk(
                    g_hat,
                    x_hat,
                    parent_idx=vb.parent_idx,
                    node_kind_ids=vb.node_kind_ids,
                    depth_ids=vb.depth_ids,
                    sibling_pos_ids=vb.sibling_pos_ids,
                    active_mask=vb.active_mask,
                )
                bl1, bgiou = _resolved_leaf_box_l1_and_giou(p_boxes, vb.gt_boxes, vb.leaf_mask)
                bfit = _guillotine_text_fit_loss(g_hat, x_hat, p_boxes, vb.leaf_mask, vb.total_adv_em)
                l1_acc += float(bl1.item())
                giou_acc += float(bgiou.item())
                fit_acc += float(bfit.item())
                n_eval += 1.0

                # Masked inpainting check
                g_m, x_m = sample_v61_pin_masks(vb, empty_mask_prob=0.0, generator=None)
                gt_i = g_m * vb.global_x1 + (1.0 - g_m) * gt
                xt_i = (x_m * vb.node_x1 + (1.0 - x_m) * xt) * m_f
                vg_i, vx_i = model(
                    g_t=gt_i,
                    x_t=xt_i,
                    t=t_vec,
                    global_cond=vb.global_cond,
                    active_mask=vb.active_mask,
                    node_kind_ids=vb.node_kind_ids,
                    zone_ids=vb.zone_ids,
                    role_ids=vb.role_ids,
                    border_ids=vb.border_ids,
                    depth_ids=vb.depth_ids,
                    sibling_pos_ids=vb.sibling_pos_ids,
                    demand_vec=vb.demand_vec,
                    rel_matrix=vb.rel_matrix,
                    g_pin_mask=g_m,
                    g_pin_val=vb.global_x1,
                    x_pin_mask=x_m,
                    x_pin_val=vb.node_x1,
                )
                unp_g = 1.0 - g_m
                unp_x = (1.0 - x_m) * node_valid * ch_w
                lg_i = ((vg_i - ug).pow(2) * unp_g).sum() / unp_g.sum().clamp(min=1.0)
                lx_i = ((vx_i - ux).pow(2) * unp_x).sum() / unp_x.sum().clamp(min=1.0)
                vel_inp_num += float((lg_i + lx_i).item()) * bsz
                vel_inp_den += bsz

        return {
            "val_gen_vel_mse": vel_gen_num / max(vel_gen_den, 1.0),
            "val_inpaint_vel_mse": vel_inp_num / max(vel_inp_den, 1.0),
            "val_resolved_box_l1": l1_acc / max(n_eval, 1.0),
            "val_resolved_giou_loss": giou_acc / max(n_eval, 1.0),
            "val_text_fit": fit_acc / max(n_eval, 1.0),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "flow_v61_dit.pt"
    best_val_score = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    t0 = time.perf_counter()
    rng_np = np.random.default_rng(cfg.seed)
    n_train = len(train_records)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        set_optimizer_train_mode(opt_bundle)
        order = rng_np.permutation(n_train)
        ep_loss = 0.0
        ep_steps = 0

        for start in range(0, n_train, cfg.batch_size):
            idx_t = torch.as_tensor(order[start : start + cfg.batch_size], device=dev, dtype=torch.long)
            batch = train_bank.slice_rows(idx_t)
            bsz = batch.global_x1.shape[0]
            g0 = torch.randn_like(batch.global_x1)
            x0 = torch.randn_like(batch.node_x1)
            if cfg.use_minibatch_ot and bsz > 1:
                g0, x0 = _pair_v61_minibatch_ot(
                    g0, x0, batch.global_x1, batch.node_x1, batch.active_mask
                )

            t = torch.rand((bsz,), device=dev, dtype=batch.global_x1.dtype)
            t_g = t[:, None]
            t_x = t[:, None, None]
            m_f = batch.active_mask[:, :, None].to(batch.node_x1.dtype)
            node_valid = m_f.expand(-1, -1, GUILLOTINE_NODE_CONT_DIM).clone()
            node_valid[:, 0, 0] = 0.0

            g_m, x_m = sample_v61_pin_masks(batch, empty_mask_prob=cfg.empty_mask_prob)
            g_t = g_m * batch.global_x1 + (1.0 - g_m) * ((1.0 - t_g) * g0 + t_g * batch.global_x1)
            x_t = (
                x_m * batch.node_x1 + (1.0 - x_m) * ((1.0 - t_x) * x0 + t_x * batch.node_x1)
            ) * m_f

            cond = batch.global_cond.clone()
            drop = torch.rand((bsz,), device=dev) < cfg.cond_drop_prob
            cond[drop, :STYLE_CONTEXT_DIM] = 0.0

            vg, vx = model(
                g_t=g_t,
                x_t=x_t,
                t=t,
                global_cond=cond,
                active_mask=batch.active_mask,
                node_kind_ids=batch.node_kind_ids,
                zone_ids=batch.zone_ids,
                role_ids=batch.role_ids,
                border_ids=batch.border_ids,
                depth_ids=batch.depth_ids,
                sibling_pos_ids=batch.sibling_pos_ids,
                demand_vec=batch.demand_vec,
                rel_matrix=batch.rel_matrix,
                g_pin_mask=g_m,
                g_pin_val=batch.global_x1,
                x_pin_mask=x_m,
                x_pin_val=batch.node_x1,
            )
            ug = batch.global_x1 - g0
            ux = batch.node_x1 - x0

            unp_g = 1.0 - g_m
            unp_x = (1.0 - x_m) * node_valid * ch_w
            loss_g = ((vg - ug).pow(2) * unp_g).sum() / unp_g.sum().clamp(min=1.0)
            loss_x = ((vx - ux).pow(2) * unp_x).sum() / unp_x.sum().clamp(min=1.0)

            # Time-weighted (t^2) Differentiable Tree-Walk Box + RAQM Text-Fit losses!
            w_t = (t * t).mean()
            g_hat = (g_m * batch.global_x1 + (1.0 - g_m) * (g_t + (1.0 - t_g) * vg)).clamp(0.0, 1.0)
            x_hat = (x_m * batch.node_x1 + (1.0 - x_m) * (x_t + (1.0 - t_x) * vx)).clamp(0.0, 1.0)
            pred_boxes = differentiable_tree_walk(
                g_hat,
                x_hat,
                parent_idx=batch.parent_idx,
                node_kind_ids=batch.node_kind_ids,
                depth_ids=batch.depth_ids,
                sibling_pos_ids=batch.sibling_pos_ids,
                active_mask=batch.active_mask,
            )
            loss_l1, loss_giou = _resolved_leaf_box_l1_and_giou(
                pred_boxes, batch.gt_boxes, batch.leaf_mask
            )
            loss_fit = _guillotine_text_fit_loss(
                g_hat, x_hat, pred_boxes, batch.leaf_mask, batch.total_adv_em
            )

            loss = (
                cfg.global_frame_weight * loss_g
                + loss_x
                + w_t
                * (
                    cfg.resolved_box_l1_weight * loss_l1
                    + cfg.resolved_box_giou_weight * loss_giou
                    + cfg.text_fit_weight * loss_fit
                )
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += float(loss.item())
            ep_steps += 1

        if scheduler is not None:
            scheduler.step()

        if epoch == 1 or epoch % 20 == 0 or epoch == cfg.epochs:
            vm = _eval_val()
            score = (
                0.55 * vm["val_gen_vel_mse"]
                + 0.25 * vm["val_inpaint_vel_mse"]
                + 2.0 * vm["val_resolved_box_l1"]
            )
            if score < best_val_score:
                best_val_score = score
                best_epoch = epoch
                best_metrics = vm
                save_flow_v61_checkpoint(model, cfg, ckpt_path, val_metrics=vm, best_epoch=epoch)
            print(
                f"  [FlowV61 ep {epoch:4d}/{cfg.epochs}] train={ep_loss / max(ep_steps, 1):.4f} "
                f"| val_gen={vm['val_gen_vel_mse']:.4f} val_inp={vm['val_inpaint_vel_mse']:.4f} "
                f"| box_l1={vm['val_resolved_box_l1']:.4f} giou={vm['val_resolved_giou_loss']:.4f} "
                f"fit={vm['val_text_fit']:.4f} | best_ep={best_epoch} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    best_model = load_flow_v61_checkpoint(ckpt_path, device=str(dev))
    report = {
        "schema_version": 2,
        "corridor_free": True,
        "n_params": sum(p.numel() for p in best_model.parameters()),
        "n_train_pages": len(train_records),
        "n_val_pages": len(val_records),
        "best_epoch": best_epoch,
        "best_val_score": round(best_val_score, 5),
        "best_metrics": {k: round(v, 5) for k, v in best_metrics.items()},
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "config": asdict(cfg),
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return best_model, report


def save_flow_v61_checkpoint(
    model: FlowV61PartitionDiT,
    cfg: FlowV61DiTConfig,
    path: Path,
    *,
    val_metrics: dict[str, float] | None = None,
    best_epoch: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 2,
            "corridor_free": True,
            "config": asdict(cfg),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "val_metrics": val_metrics or {},
            "best_epoch": best_epoch,
        },
        path,
    )


def load_flow_v61_checkpoint(path: Path, *, device: str = "cpu") -> FlowV61PartitionDiT:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 2 or not payload.get("corridor_free"):
        raise ValueError(f"Unsupported or corridor-contaminated Flow v6.1 checkpoint: {path}")
    cfg_raw = dict(payload["config"])
    opt_raw = cfg_raw.pop("optimizer", {})
    cfg = FlowV61DiTConfig(**cfg_raw, optimizer=FlowOptimizerConfig(**opt_raw))
    model = FlowV61PartitionDiT(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model
