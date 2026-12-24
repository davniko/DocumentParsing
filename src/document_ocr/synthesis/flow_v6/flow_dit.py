"""Stage 6B: Variable-Element Masked AdaLN-Zero DiT Flow (`FlowV6DiT`).

Unified, strictly corridor-free Optimal-Transport Conditional Flow Matching model
handling BOTH Page 0 and Continuation pages (`1 <= M <= 64` variable elements per page):
  - Token 0: Explicit Page Global Frame (`12-D`: aspect, ink frame [x1,y1,x2,y2],
    gutter_x, seam_y, footer_y, col_gap, rule_density, base_font, vertical_fill).
  - Tokens 1..M: Variable active semantic/structural blocks and table columns (`10-D`
    parent-relative geometry + typography), strictly masked so padded slots never
    leak into attention, loss, or velocity predictions.
  - Pairwise Structural Relative Attention Bias (`5` edge types: unrelated, parent->child,
    child->parent, same-parent sibling, shared `track_x_group`).
  - Time-weighted (`t^2`) differentiable physical losses on the 1-step clean estimate:
      1. Sibling non-overlap penalty (same parent only).
      2. Shared-track & table-header/body alignment penalty.
      3. Demand-aware physical text-fit penalty using exact RAQM `total_advance_em`.
  - Three native inference modes on ONE checkpoint:
      1. `sample_heun(...)`   — fresh donor-free generation from Gaussian noise.
      2. `inpaint_heun(...)`  — exact masked inpainting (`max_pin_err == 0.0`).
      3. `flowedit_heun(...)` — inversion-free FlowEdit (Kulikov et al., ICCV 2025).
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
from document_ocr.synthesis.flow_v6.schema import (
    BORDER_STYLE_INDEX,
    BORDER_STYLES,
    COLUMN_ROLE_INDEX,
    COLUMN_ROLES,
    DEMAND_DIM,
    ELEMENT_CONT_DIM,
    FONT_PT_MAX,
    FONT_PT_MIN,
    GLOBAL_FRAME_DIM,
    LINE_HEIGHT_MAX,
    LINE_HEIGHT_MIN,
    MAX_ELEMENTS_PER_PAGE,
    MAX_ROW_BANDS,
    MAX_TRACK_GROUPS,
    NODE_TYPE_INDEX,
    NODE_TYPES,
    PAGE_FUNCTION_NAMES,
    STYLE_CONTEXT_DIM,
    FlowV6PageRecord,
    StyleContext,
)

# Global conditioning: StyleContext (17) + PagePos (4) + PageFunctions (9) = 30-D (no corridor)
PAGE_POS_DIM: int = 4
PAGE_FN_DIM: int = len(PAGE_FUNCTION_NAMES)
GLOBAL_COND_DIM: int = STYLE_CONTEXT_DIM + PAGE_POS_DIM + PAGE_FN_DIM

# Pairwise structural relation IDs for attention bias
REL_UNRELATED: int = 0
REL_PARENT_TO_CHILD: int = 1
REL_CHILD_TO_PARENT: int = 2
REL_SAME_PARENT_SIBLING: int = 3
REL_SAME_TRACK_X: int = 4
NUM_STRUCT_RELS: int = 5


@dataclass(frozen=True)
class FlowV6DiTConfig:
    """Hyperparameters for `FlowV6DiT` training and architecture."""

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
    overlap_weight: float = 2.0
    track_align_weight: float = 2.5
    text_fit_weight: float = 1.5
    global_frame_weight: float = 1.5
    val_t_grid_size: int = 6
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)
    seed: int = 6401


@dataclass
class FlowV6Batch:
    """Padded tensor batch for variable-element `FlowV6DiT` training and inference."""

    global_x1: torch.Tensor  # [B, GLOBAL_FRAME_DIM]
    elem_x1: torch.Tensor  # [B, M, ELEMENT_CONT_DIM]
    active_mask: torch.Tensor  # [B, M] bool
    global_cond: torch.Tensor  # [B, GLOBAL_COND_DIM]
    node_type_ids: torch.Tensor  # [B, M] long
    col_role_ids: torch.Tensor  # [B, M] long
    border_ids: torch.Tensor  # [B, M] long
    track_ids: torch.Tensor  # [B, M] long
    band_ids: torch.Tensor  # [B, M] long
    parent_idx: torch.Tensor  # [B, M] long (-1 for top-level)
    demand_vec: torch.Tensor  # [B, M, DEMAND_DIM] float
    total_adv_em: torch.Tensor  # [B, M] float (raw RAQM advance_em for text-fit loss)
    rel_matrix: torch.Tensor  # [B, 1+M, 1+M] long

    def to(self, device: torch.device | str) -> FlowV6Batch:
        return FlowV6Batch(
            global_x1=self.global_x1.to(device),
            elem_x1=self.elem_x1.to(device),
            active_mask=self.active_mask.to(device),
            global_cond=self.global_cond.to(device),
            node_type_ids=self.node_type_ids.to(device),
            col_role_ids=self.col_role_ids.to(device),
            border_ids=self.border_ids.to(device),
            track_ids=self.track_ids.to(device),
            band_ids=self.band_ids.to(device),
            parent_idx=self.parent_idx.to(device),
            demand_vec=self.demand_vec.to(device),
            total_adv_em=self.total_adv_em.to(device),
            rel_matrix=self.rel_matrix.to(device),
        )


def encode_page_condition(style: StyleContext, page: FlowV6PageRecord) -> np.ndarray:
    """Build the strictly corridor-free `30-D` page conditioning vector."""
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


def build_structural_rel_matrix(
    parent_idx: np.ndarray,
    track_ids: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Build `[1+M, 1+M]` pairwise structural edge matrix (token 0 = global frame)."""
    m_len = len(parent_idx)
    rel = np.zeros((1 + m_len, 1 + m_len), dtype=np.int64)
    for i in range(m_len):
        if not active_mask[i]:
            continue
        pi = int(parent_idx[i])
        if 0 <= pi < m_len and active_mask[pi]:
            rel[1 + pi, 1 + i] = REL_PARENT_TO_CHILD
            rel[1 + i, 1 + pi] = REL_CHILD_TO_PARENT
        for j in range(i + 1, m_len):
            if not active_mask[j]:
                continue
            if int(parent_idx[i]) == int(parent_idx[j]):
                if int(track_ids[i]) == int(track_ids[j]):
                    rel[1 + i, 1 + j] = REL_SAME_TRACK_X
                    rel[1 + j, 1 + i] = REL_SAME_TRACK_X
                elif int(parent_idx[i]) >= 0:
                    rel[1 + i, 1 + j] = REL_SAME_PARENT_SIBLING
                    rel[1 + j, 1 + i] = REL_SAME_PARENT_SIBLING
    return rel


def collate_flow_v6_pages(
    records: list[tuple[StyleContext, FlowV6PageRecord]],
    *,
    pad_to: int | None = None,
) -> FlowV6Batch:
    """Collate variable-length `FlowV6PageRecord` items into a strictly masked batch."""
    if not records:
        raise ValueError("Cannot collate empty Flow v6 page list")
    bsz = len(records)
    m_max = pad_to if pad_to is not None else max(len(pg.elements) for _, pg in records)
    m_max = max(1, min(MAX_ELEMENTS_PER_PAGE, m_max))

    global_x1 = np.zeros((bsz, GLOBAL_FRAME_DIM), dtype=np.float32)
    elem_x1 = np.zeros((bsz, m_max, ELEMENT_CONT_DIM), dtype=np.float32)
    active_mask = np.zeros((bsz, m_max), dtype=bool)
    global_cond = np.zeros((bsz, GLOBAL_COND_DIM), dtype=np.float32)
    node_type_ids = np.zeros((bsz, m_max), dtype=np.int64)
    col_role_ids = np.zeros((bsz, m_max), dtype=np.int64)
    border_ids = np.zeros((bsz, m_max), dtype=np.int64)
    track_ids = np.zeros((bsz, m_max), dtype=np.int64)
    band_ids = np.zeros((bsz, m_max), dtype=np.int64)
    parent_idx = np.full((bsz, m_max), -1, dtype=np.int64)
    demand_vec = np.zeros((bsz, m_max, DEMAND_DIM), dtype=np.float32)
    total_adv_em = np.zeros((bsz, m_max), dtype=np.float32)
    rel_matrix = np.zeros((bsz, 1 + m_max, 1 + m_max), dtype=np.int64)

    for b, (style, pg) in enumerate(records):
        global_x1[b] = pg.global_frame.to_vector()
        global_cond[b] = encode_page_condition(style, pg)
        for i, el in enumerate(pg.elements[:m_max]):
            active_mask[b, i] = True
            elem_x1[b, i] = el.to_cont_vector()
            node_type_ids[b, i] = NODE_TYPE_INDEX[el.node_type]
            col_role_ids[b, i] = COLUMN_ROLE_INDEX[el.column_role]
            border_ids[b, i] = BORDER_STYLE_INDEX[el.border_style]
            track_ids[b, i] = el.track_x_group
            band_ids[b, i] = el.row_band_group
            parent_idx[b, i] = el.parent_idx
            demand_vec[b, i] = np.asarray(el.demand, dtype=np.float32)
            total_adv_em[b, i] = float(el.total_advance_em)
        rel_matrix[b] = build_structural_rel_matrix(parent_idx[b], track_ids[b], active_mask[b])

    return FlowV6Batch(
        global_x1=torch.from_numpy(global_x1),
        elem_x1=torch.from_numpy(elem_x1),
        active_mask=torch.from_numpy(active_mask),
        global_cond=torch.from_numpy(global_cond),
        node_type_ids=torch.from_numpy(node_type_ids),
        col_role_ids=torch.from_numpy(col_role_ids),
        border_ids=torch.from_numpy(border_ids),
        track_ids=torch.from_numpy(track_ids),
        band_ids=torch.from_numpy(band_ids),
        parent_idx=torch.from_numpy(parent_idx),
        demand_vec=torch.from_numpy(demand_vec),
        total_adv_em=torch.from_numpy(total_adv_em),
        rel_matrix=torch.from_numpy(rel_matrix),
    )


class _SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class _MaskedAdaLNDiTBlock(nn.Module):
    """AdaLN-Zero DiT transformer block with pairwise structural bias and strict padding mask."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = dropout

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        # 6 AdaLN-Zero parameters: (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada_lin[1].weight)
        nn.init.zeros_(self.ada_lin[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_emb: torch.Tensor,
        attn_bias: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, L, D], cond_emb: [B, D], attn_bias: [B, H, L, L], token_mask: [B, L] bool
        bsz, seq_len, _ = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_lin(cond_emb).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1[:, None, :]) + shift1[:, None, :]
        qkv = (
            self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + gate1[:, None, :] * self.proj(attn_out)

        h2 = self.norm2(x) * (1.0 + scale2[:, None, :]) + shift2[:, None, :]
        x = x + gate2[:, None, :] * self.mlp(h2)
        # Zero inactive padded tokens so they never accumulate residual drift
        return x * token_mask[:, :, None].to(x.dtype)


class FlowV6DiT(nn.Module):
    """Variable-element masked AdaLN-Zero DiT velocity network for Flow v6."""

    def __init__(self, cfg: FlowV6DiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Global conditioning: time + corridor-free StyleContext/PagePos/PageFunctions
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

        # Token 0 (Global Page Frame): [g_t (12), g_mask (12), g_pin (12)] = 36-D
        self.global_in = nn.Linear(3 * GLOBAL_FRAME_DIM, d)
        self.global_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Tokens 1..M (Elements): [x_t (10), e_mask (10), e_pin (10)] = 30-D + structural embeddings
        self.elem_in = nn.Linear(3 * ELEMENT_CONT_DIM, d)
        self.node_type_emb = nn.Embedding(len(NODE_TYPES), d)
        self.col_role_emb = nn.Embedding(len(COLUMN_ROLES), d)
        self.border_emb = nn.Embedding(len(BORDER_STYLES), d)
        self.track_emb = nn.Embedding(MAX_TRACK_GROUPS, d)
        self.band_emb = nn.Embedding(MAX_ROW_BANDS, d)
        self.is_child_emb = nn.Embedding(2, d)
        self.order_emb = nn.Embedding(MAX_ELEMENTS_PER_PAGE, d)
        self.demand_mlp = nn.Sequential(
            nn.Linear(DEMAND_DIM, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, d),
        )

        # Pairwise structural attention bias per head
        self.rel_bias = nn.Embedding(NUM_STRUCT_RELS, cfg.n_heads)
        nn.init.zeros_(self.rel_bias.weight)

        self.blocks = nn.ModuleList(
            [
                _MaskedAdaLNDiTBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )

        # Output heads (zero-initialized final projections for stable initial velocity)
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.global_out = nn.Linear(d, GLOBAL_FRAME_DIM)
        self.elem_out = nn.Linear(d, ELEMENT_CONT_DIM)
        nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)
        nn.init.zeros_(self.elem_out.weight)
        nn.init.zeros_(self.elem_out.bias)

    def forward(
        self,
        *,
        g_t: torch.Tensor,
        e_t: torch.Tensor,
        t: torch.Tensor,
        global_cond: torch.Tensor,
        active_mask: torch.Tensor,
        node_type_ids: torch.Tensor,
        col_role_ids: torch.Tensor,
        border_ids: torch.Tensor,
        track_ids: torch.Tensor,
        band_ids: torch.Tensor,
        parent_idx: torch.Tensor,
        demand_vec: torch.Tensor,
        rel_matrix: torch.Tensor,
        g_pin_mask: torch.Tensor | None = None,
        g_pin_val: torch.Tensor | None = None,
        e_pin_mask: torch.Tensor | None = None,
        e_pin_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, m_len, _ = e_t.shape
        device = e_t.device
        dtype = e_t.dtype

        if g_pin_mask is None:
            g_pin_mask = torch.zeros_like(g_t)
        if g_pin_val is None:
            g_pin_val = torch.zeros_like(g_t)
        if e_pin_mask is None:
            e_pin_mask = torch.zeros_like(e_t)
        if e_pin_val is None:
            e_pin_val = torch.zeros_like(e_t)

        # Embed Token 0 (global frame)
        g_feat = torch.cat([g_t, g_pin_mask, g_pin_mask * g_pin_val], dim=-1)
        g_tok = self.global_in(g_feat)[:, None, :] + self.global_type_emb

        # Embed Tokens 1..M (elements)
        e_feat = torch.cat([e_t, e_pin_mask, e_pin_mask * e_pin_val], dim=-1)
        order_ids = torch.arange(m_len, device=device)[None, :].expand(bsz, m_len)
        is_child = (parent_idx >= 0).long()
        e_tok = (
            self.elem_in(e_feat)
            + self.node_type_emb(node_type_ids)
            + self.col_role_emb(col_role_ids)
            + self.border_emb(border_ids)
            + self.track_emb(track_ids)
            + self.band_emb(band_ids)
            + self.is_child_emb(is_child)
            + self.order_emb(order_ids)
            + self.demand_mlp(demand_vec)
        )
        e_tok = e_tok * active_mask[:, :, None].to(dtype)

        x = torch.cat([g_tok, e_tok], dim=1)  # [B, 1+M, D]
        token_mask = torch.cat(
            [torch.ones((bsz, 1), device=device, dtype=torch.bool), active_mask], dim=1
        )  # [B, 1+M]

        # Build additive attention bias: structural bias + -inf on padded keys
        bias = self.rel_bias(rel_matrix).permute(0, 3, 1, 2).to(dtype)  # [B, H, L, L]
        key_pad = (~token_mask)[:, None, None, :]  # [B, 1, 1, L]
        bias = bias.masked_fill(key_pad, -1e4)

        cond_emb = self.time_embed(t) + self.cond_embed(global_cond)
        for blk in self.blocks:
            x = blk(x, cond_emb, bias, token_mask)

        shift_f, scale_f = self.final_ada(cond_emb).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]

        v_g = self.global_out(x[:, 0, :])
        v_e = self.elem_out(x[:, 1:, :]) * active_mask[:, :, None].to(dtype)
        return v_g, v_e


# ---------------------------------------------------------------------------
# Differentiable Physical & LACE Losses on 1-step clean estimate x1_hat
# ---------------------------------------------------------------------------


def _sibling_overlap_loss(
    e_hat: torch.Tensor,
    active_mask: torch.Tensor,
    parent_idx: torch.Tensor,
) -> torch.Tensor:
    """Penalize pairwise bounding-box IoU strictly among active siblings sharing a parent."""
    cx, cy, w, h = e_hat[..., 0], e_hat[..., 1], e_hat[..., 2], e_hat[..., 3]
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h

    ix1 = torch.maximum(x1[:, :, None], x1[:, None, :])
    iy1 = torch.maximum(y1[:, :, None], y1[:, None, :])
    ix2 = torch.minimum(x2[:, :, None], x2[:, None, :])
    iy2 = torch.minimum(y2[:, :, None], y2[:, None, :])
    inter = F.relu(ix2 - ix1) * F.relu(iy2 - iy1)
    area = (w * h).clamp(min=1e-5)
    min_area = torch.minimum(area[:, :, None], area[:, None, :])
    overlap_ratio = inter / min_area

    m_len = e_hat.shape[1]
    eye = torch.eye(m_len, device=e_hat.device, dtype=torch.bool)[None, :, :]
    both_active = active_mask[:, :, None] & active_mask[:, None, :]
    same_parent = parent_idx[:, :, None] == parent_idx[:, None, :]
    pair_mask = both_active & same_parent & (~eye)
    denom = pair_mask.sum().clamp(min=1).to(e_hat.dtype)
    return (overlap_ratio * pair_mask.to(e_hat.dtype)).sum() / denom


def _shared_track_alignment_loss(
    e_hat: torch.Tensor,
    active_mask: torch.Tensor,
    parent_idx: torch.Tensor,
    track_ids: torch.Tensor,
) -> torch.Tensor:
    """Encourage same-parent elements sharing `track_x_group` to align left/right edges cleanly."""
    x1 = e_hat[..., 0] - 0.5 * e_hat[..., 2]
    x2 = e_hat[..., 0] + 0.5 * e_hat[..., 2]
    dx1 = (x1[:, :, None] - x1[:, None, :]).abs()
    dx2 = (x2[:, :, None] - x2[:, None, :]).abs()

    m_len = e_hat.shape[1]
    eye = torch.eye(m_len, device=e_hat.device, dtype=torch.bool)[None, :, :]
    both_active = active_mask[:, :, None] & active_mask[:, None, :]
    same_parent = parent_idx[:, :, None] == parent_idx[:, None, :]
    same_track = track_ids[:, :, None] == track_ids[:, None, :]
    pair_mask = both_active & same_parent & same_track & (~eye)
    is_child_pair = (parent_idx[:, :, None] >= 0) & pair_mask
    # Top-level same-track blocks share left rail x1; table header+body pairs share BOTH x1 & x2!
    err = torch.where(is_child_pair, 0.5 * (dx1 + dx2), dx1)
    denom = pair_mask.sum().clamp(min=1).to(e_hat.dtype)
    return (err * pair_mask.to(e_hat.dtype)).sum() / denom


def _physical_text_fit_loss(
    g_hat: torch.Tensor,
    e_hat: torch.Tensor,
    active_mask: torch.Tensor,
    parent_idx: torch.Tensor,
    total_adv_em: torch.Tensor,
) -> torch.Tensor:
    """Penalize predicted boxes whose physical line capacity falls below measured RAQM text demand.

    Uses A4 physical reference height (842 pt) scaled by predicted aspect ratio and explicit
    printable ink frame `[frame_x1, frame_y1, frame_x2, frame_y2]`. Child table columns resolve
    their physical size through their parent `cargo_table`'s predicted `(w, h)`.
    """
    frame_w = (g_hat[:, 3] - g_hat[:, 1]).clamp(min=0.10)  # [B]
    frame_h = (g_hat[:, 4] - g_hat[:, 2]).clamp(min=0.10)  # [B]
    aspect = 0.55 + g_hat[:, 0].clamp(0.0, 1.0) * (1.15 - 0.55)  # [B]
    page_h_pt = 842.0
    page_w_pt = page_h_pt * aspect  # [B]

    w_rel = e_hat[..., 2].clamp(min=0.004)  # [B, M]
    h_rel = e_hat[..., 3].clamp(min=0.004)  # [B, M]
    # Resolve parent box scale for table children
    safe_p = parent_idx.clamp(min=0)
    parent_w = torch.gather(w_rel, 1, safe_p)
    parent_h = torch.gather(h_rel, 1, safe_p)
    is_child = parent_idx >= 0
    eff_w = torch.where(is_child, w_rel * parent_w, w_rel)
    eff_h = torch.where(is_child, h_rel * parent_h, h_rel)

    box_w_pt = eff_w * frame_w[:, None] * page_w_pt[:, None]
    box_h_pt = eff_h * frame_h[:, None] * page_h_pt

    font_pt = FONT_PT_MIN + e_hat[..., 4].clamp(0.0, 1.0) * (FONT_PT_MAX - FONT_PT_MIN)
    lh = LINE_HEIGHT_MIN + e_hat[..., 5].clamp(0.0, 1.0) * (LINE_HEIGHT_MAX - LINE_HEIGHT_MIN)

    box_w_em = (box_w_pt / font_pt).clamp(min=3.0)
    req_lines = (total_adv_em / box_w_em).clamp(min=0.0)
    cap_lines = box_h_pt / (font_pt * lh)
    # Soft 15% breathing margin before penalizing under-capacity
    deficit = F.relu(req_lines - 1.15 * cap_lines) / (req_lines + 1.0)

    has_text = active_mask & (total_adv_em > 1.0)
    denom = has_text.sum().clamp(min=1).to(e_hat.dtype)
    return (deficit * has_text.to(e_hat.dtype)).sum() / denom


def sample_structured_pin_masks(
    batch: FlowV6Batch,
    *,
    empty_mask_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample structured inpainting pin masks (`g_mask`, `e_mask`) strictly over active elements."""
    bsz, m_len = batch.active_mask.shape
    device = batch.active_mask.device
    g_mask = torch.zeros((bsz, GLOBAL_FRAME_DIM), device=device, dtype=batch.global_x1.dtype)
    e_mask = torch.zeros((bsz, m_len, ELEMENT_CONT_DIM), device=device, dtype=batch.elem_x1.dtype)

    u = torch.rand((bsz,), device=device, generator=generator)
    rem = max(1e-6, 1.0 - empty_mask_prob)
    band_cut = empty_mask_prob + 0.36 * rem
    subset_cut = empty_mask_prob + 0.72 * rem

    for b in range(bsz):
        ub = float(u[b].item())
        if ub < empty_mask_prob:
            continue
        act_idxs = torch.nonzero(batch.active_mask[b], as_tuple=False).flatten()
        if len(act_idxs) == 0:
            continue
        if ub < band_cut:
            # Pin page frame + top half of blocks -> flow cargo/footer
            g_mask[b] = 1.0
            k = max(1, len(act_idxs) // 2)
            e_mask[b, act_idxs[:k]] = 1.0
        elif ub < subset_cut:
            # Random 20%..75% subset of active elements pinned
            frac = 0.20 + 0.55 * float(torch.rand((), device=device, generator=generator).item())
            perm = act_idxs[torch.randperm(len(act_idxs), device=device, generator=generator)]
            k = max(1, round(frac * len(act_idxs)))
            e_mask[b, perm[:k]] = 1.0
        else:
            # Local edit: pin everything EXCEPT 1..4 active elements (e.g. DA or cargo table)
            g_mask[b] = 1.0
            e_mask[b, act_idxs] = 1.0
            n_unpin = min(
                len(act_idxs),
                int(torch.randint(1, 5, (1,), device=device, generator=generator).item()),
            )
            perm = act_idxs[torch.randperm(len(act_idxs), device=device, generator=generator)]
            e_mask[b, perm[:n_unpin]] = 0.0
    return g_mask, e_mask


# ---------------------------------------------------------------------------
# Three Native Inference Modes: Fresh Sample, Masked Inpaint, Inversion-Free FlowEdit
# ---------------------------------------------------------------------------


@torch.no_grad()
def _predict_velocity_cfg(
    model: FlowV6DiT,
    batch: FlowV6Batch,
    g_t: torch.Tensor,
    e_t: torch.Tensor,
    t: torch.Tensor,
    *,
    cfg_scale: float,
    g_pin_mask: torch.Tensor | None = None,
    g_pin_val: torch.Tensor | None = None,
    e_pin_mask: torch.Tensor | None = None,
    e_pin_val: torch.Tensor | None = None,
    cond_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cond = batch.global_cond if cond_override is None else cond_override
    vg_c, ve_c = model(
        g_t=g_t,
        e_t=e_t,
        t=t,
        global_cond=cond,
        active_mask=batch.active_mask,
        node_type_ids=batch.node_type_ids,
        col_role_ids=batch.col_role_ids,
        border_ids=batch.border_ids,
        track_ids=batch.track_ids,
        band_ids=batch.band_ids,
        parent_idx=batch.parent_idx,
        demand_vec=batch.demand_vec,
        rel_matrix=batch.rel_matrix,
        g_pin_mask=g_pin_mask,
        g_pin_val=g_pin_val,
        e_pin_mask=e_pin_mask,
        e_pin_val=e_pin_val,
    )
    if abs(cfg_scale - 1.0) < 1e-5:
        return vg_c, ve_c
    # Drop only StyleContext (first STYLE_CONTEXT_DIM dims) for unconditional branch
    uncond = cond.clone()
    uncond[:, :STYLE_CONTEXT_DIM] = 0.0
    vg_u, ve_u = model(
        g_t=g_t,
        e_t=e_t,
        t=t,
        global_cond=uncond,
        active_mask=batch.active_mask,
        node_type_ids=batch.node_type_ids,
        col_role_ids=batch.col_role_ids,
        border_ids=batch.border_ids,
        track_ids=batch.track_ids,
        band_ids=batch.band_ids,
        parent_idx=batch.parent_idx,
        demand_vec=batch.demand_vec,
        rel_matrix=batch.rel_matrix,
        g_pin_mask=g_pin_mask,
        g_pin_val=g_pin_val,
        e_pin_mask=e_pin_mask,
        e_pin_val=e_pin_val,
    )
    return vg_u + cfg_scale * (vg_c - vg_u), ve_u + cfg_scale * (ve_c - ve_u)


@torch.no_grad()
def sample_flow_v6_heun(
    model: FlowV6DiT,
    batch: FlowV6Batch,
    *,
    n_steps: int = 24,
    cfg_scale: float = 1.2,
    seed: int = 42,
    g_pin_mask: torch.Tensor | None = None,
    g_pin_val: torch.Tensor | None = None,
    e_pin_mask: torch.Tensor | None = None,
    e_pin_val: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Second-order Heun (RK2) ODE solver for BOTH fresh generation and exact masked inpainting."""
    model.eval()
    device = batch.global_x1.device
    bsz, m_len, _ = batch.elem_x1.shape
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((bsz, GLOBAL_FRAME_DIM), generator=gen).to(device)
    e = torch.randn((bsz, m_len, ELEMENT_CONT_DIM), generator=gen).to(device)
    e = e * batch.active_mask[:, :, None].to(e.dtype)

    if g_pin_mask is not None and g_pin_val is not None:
        g = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g
    if e_pin_mask is not None and e_pin_val is not None:
        e = e_pin_mask * e_pin_val + (1.0 - e_pin_mask) * e

    dt = 1.0 / float(n_steps)
    for k in range(n_steps):
        t0 = torch.full((bsz,), k * dt, device=device, dtype=g.dtype)
        vg1, ve1 = _predict_velocity_cfg(
            model,
            batch,
            g,
            e,
            t0,
            cfg_scale=cfg_scale,
            g_pin_mask=g_pin_mask,
            g_pin_val=g_pin_val,
            e_pin_mask=e_pin_mask,
            e_pin_val=e_pin_val,
        )
        g_mid = g + dt * vg1
        e_mid = (e + dt * ve1) * batch.active_mask[:, :, None].to(e.dtype)
        if g_pin_mask is not None and g_pin_val is not None:
            g_mid = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g_mid
        if e_pin_mask is not None and e_pin_val is not None:
            e_mid = e_pin_mask * e_pin_val + (1.0 - e_pin_mask) * e_mid

        t1 = torch.full((bsz,), min(1.0, (k + 1) * dt), device=device, dtype=g.dtype)
        vg2, ve2 = _predict_velocity_cfg(
            model,
            batch,
            g_mid,
            e_mid,
            t1,
            cfg_scale=cfg_scale,
            g_pin_mask=g_pin_mask,
            g_pin_val=g_pin_val,
            e_pin_mask=e_pin_mask,
            e_pin_val=e_pin_val,
        )
        g = g + 0.5 * dt * (vg1 + vg2)
        e = (e + 0.5 * dt * (ve1 + ve2)) * batch.active_mask[:, :, None].to(e.dtype)
        if g_pin_mask is not None and g_pin_val is not None:
            g = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g
        if e_pin_mask is not None and e_pin_val is not None:
            e = e_pin_mask * e_pin_val + (1.0 - e_pin_mask) * e

    g = g.clamp(0.0, 1.0)
    e = e.clamp(0.0, 1.0) * batch.active_mask[:, :, None].to(e.dtype)
    if g_pin_mask is not None and g_pin_val is not None:
        g = g_pin_mask * g_pin_val + (1.0 - g_pin_mask) * g
    if e_pin_mask is not None and e_pin_val is not None:
        e = e_pin_mask * e_pin_val + (1.0 - e_pin_mask) * e
    return g, e


@torch.no_grad()
def flowedit_flow_v6(
    model: FlowV6DiT,
    batch_src: FlowV6Batch,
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
    """Inversion-free FlowEdit (Kulikov et al., ICCV 2025) adapting `batch_src` to `target_cond`."""
    model.eval()
    device = batch_src.global_x1.device
    bsz, m_len, _ = batch_src.elem_x1.shape
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    g_src = batch_src.global_x1.clone()
    e_src = batch_src.elem_x1.clone()
    g_edit = g_src.clone()
    e_edit = e_src.clone()

    ts = torch.linspace(t_start, t_end, n_steps + 1, device=device)
    for k in range(n_steps):
        t_cur = float(ts[k].item())
        dt = float(ts[k + 1].item()) - t_cur
        t_vec = torch.full((bsz,), t_cur, device=device, dtype=g_src.dtype)
        dg_acc = torch.zeros_like(g_src)
        de_acc = torch.zeros_like(e_src)
        for _ in range(max(1, n_avg)):
            eps_g = torch.randn((bsz, GLOBAL_FRAME_DIM), generator=gen).to(device)
            eps_e = torch.randn((bsz, m_len, ELEMENT_CONT_DIM), generator=gen).to(device)
            eps_e = eps_e * batch_src.active_mask[:, :, None].to(eps_e.dtype)
            zt_g_src = (1.0 - t_cur) * eps_g + t_cur * g_src
            zt_e_src = (1.0 - t_cur) * eps_e + t_cur * e_src
            zt_g_tgt = zt_g_src + (g_edit - g_src)
            zt_e_tgt = zt_e_src + (e_edit - e_src)

            vg_s, ve_s = _predict_velocity_cfg(
                model, batch_src, zt_g_src, zt_e_src, t_vec, cfg_scale=cfg_src
            )
            vg_t, ve_t = _predict_velocity_cfg(
                model,
                batch_src,
                zt_g_tgt,
                zt_e_tgt,
                t_vec,
                cfg_scale=cfg_tgt,
                cond_override=target_cond,
            )
            dg_acc += vg_t - vg_s
            de_acc += ve_t - ve_s
        g_edit = g_edit + dt * (dg_acc / float(max(1, n_avg)))
        e_edit = (e_edit + dt * (de_acc / float(max(1, n_avg)))) * batch_src.active_mask[
            :, :, None
        ].to(e_edit.dtype)
    return g_edit.clamp(0.0, 1.0), (
        e_edit.clamp(0.0, 1.0) * batch_src.active_mask[:, :, None].to(e_edit.dtype)
    )


# ---------------------------------------------------------------------------
# Training Loop & Checkpoint Serialization
# ---------------------------------------------------------------------------


def _pair_minibatch_ot(
    g0: torch.Tensor,
    e0: torch.Tensor,
    g1: torch.Tensor,
    e1: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact minibatch OT pairing over global frame + active element summary."""
    bsz = g0.shape[0]
    if bsz <= 1:
        return g0, e0
    mask_f = active_mask.to(e0.dtype)
    e0_flat = (e0 * mask_f[:, :, None]).reshape(bsz, -1)
    e1_flat = (e1 * mask_f[:, :, None]).reshape(bsz, -1)
    f0 = torch.cat([g0, e0_flat], dim=-1)
    f1 = torch.cat([g1, e1_flat], dim=-1)
    cost = torch.cdist(f0.detach().cpu(), f1.detach().cpu(), p=2.0).pow(2).numpy()
    _, col_ind = linear_sum_assignment(cost)
    # col_ind[i] is target matched to noise i -> invert so noise matches fixed batch order
    inv = np.empty_like(col_ind)
    inv[col_ind] = np.arange(bsz)
    idx = torch.as_tensor(inv, device=g0.device, dtype=torch.long)
    return g0[idx], e0[idx]


def train_flow_v6_dit(
    train_records: list[tuple[StyleContext, FlowV6PageRecord]],
    val_records: list[tuple[StyleContext, FlowV6PageRecord]],
    cfg: FlowV6DiTConfig,
    *,
    out_dir: Path,
    device: str = "cuda",
) -> tuple[FlowV6DiT, dict[str, Any]]:
    """Train `FlowV6DiT` with fixed stratified validation grid and save best checkpoint."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    model = FlowV6DiT(cfg).to(dev)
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

    # Pre-collate fixed validation batches + deterministic (x0, t, mask) grid
    val_batches: list[FlowV6Batch] = []
    for start in range(0, len(val_records), cfg.batch_size):
        val_batches.append(
            collate_flow_v6_pages(val_records[start : start + cfg.batch_size]).to(dev)
        )
    t_grid = tuple((k + 0.5) / float(cfg.val_t_grid_size) for k in range(cfg.val_t_grid_size))

    @torch.no_grad()
    def _eval_val() -> dict[str, float]:
        model.eval()
        set_optimizer_eval_mode(opt_bundle)
        gen_v = torch.Generator(device="cpu").manual_seed(cfg.seed + 9999)
        vel_gen_num = vel_gen_den = 0.0
        vel_inp_num = vel_inp_den = 0.0
        ov_acc = trk_acc = fit_acc = n_eval = 0.0

        for vb in val_batches:
            bsz, m_len, _ = vb.elem_x1.shape
            for tv in t_grid:
                g0 = torch.randn((bsz, GLOBAL_FRAME_DIM), generator=gen_v).to(dev)
                e0 = torch.randn((bsz, m_len, ELEMENT_CONT_DIM), generator=gen_v).to(dev)
                t_vec = torch.full((bsz,), tv, device=dev, dtype=vb.global_x1.dtype)
                # 1. Pure generation (m = 0)
                gt = (1.0 - tv) * g0 + tv * vb.global_x1
                et = ((1.0 - tv) * e0 + tv * vb.elem_x1) * vb.active_mask[:, :, None].to(e0.dtype)
                vg, ve = model(
                    g_t=gt,
                    e_t=et,
                    t=t_vec,
                    global_cond=vb.global_cond,
                    active_mask=vb.active_mask,
                    node_type_ids=vb.node_type_ids,
                    col_role_ids=vb.col_role_ids,
                    border_ids=vb.border_ids,
                    track_ids=vb.track_ids,
                    band_ids=vb.band_ids,
                    parent_idx=vb.parent_idx,
                    demand_vec=vb.demand_vec,
                    rel_matrix=vb.rel_matrix,
                )
                ug = vb.global_x1 - g0
                ue = vb.elem_x1 - e0
                m_f = vb.active_mask[:, :, None].to(ve.dtype)
                loss_g = (vg - ug).pow(2).mean()
                loss_e = ((ve - ue).pow(2) * m_f).sum() / (m_f.sum() * ELEMENT_CONT_DIM).clamp(
                    min=1.0
                )
                vel_gen_num += float((loss_g + loss_e).item()) * bsz
                vel_gen_den += bsz

                g_hat = (gt + (1.0 - tv) * vg).clamp(0.0, 1.0)
                e_hat = (et + (1.0 - tv) * ve).clamp(0.0, 1.0)
                ov_acc += float(_sibling_overlap_loss(e_hat, vb.active_mask, vb.parent_idx).item())
                trk_acc += float(
                    _shared_track_alignment_loss(
                        e_hat, vb.active_mask, vb.parent_idx, vb.track_ids
                    ).item()
                )
                fit_acc += float(
                    _physical_text_fit_loss(
                        g_hat, e_hat, vb.active_mask, vb.parent_idx, vb.total_adv_em
                    ).item()
                )
                n_eval += 1.0

                # 2. Masked inpainting (50% band/subset pin)
                g_m, e_m = sample_structured_pin_masks(vb, empty_mask_prob=0.0, generator=None)
                gt_i = g_m * vb.global_x1 + (1.0 - g_m) * gt
                et_i = (e_m * vb.elem_x1 + (1.0 - e_m) * et) * m_f
                vg_i, ve_i = model(
                    g_t=gt_i,
                    e_t=et_i,
                    t=t_vec,
                    global_cond=vb.global_cond,
                    active_mask=vb.active_mask,
                    node_type_ids=vb.node_type_ids,
                    col_role_ids=vb.col_role_ids,
                    border_ids=vb.border_ids,
                    track_ids=vb.track_ids,
                    band_ids=vb.band_ids,
                    parent_idx=vb.parent_idx,
                    demand_vec=vb.demand_vec,
                    rel_matrix=vb.rel_matrix,
                    g_pin_mask=g_m,
                    g_pin_val=vb.global_x1,
                    e_pin_mask=e_m,
                    e_pin_val=vb.elem_x1,
                )
                unp_g = 1.0 - g_m
                unp_e = (1.0 - e_m) * m_f
                lg_i = ((vg_i - ug).pow(2) * unp_g).sum() / unp_g.sum().clamp(min=1.0)
                le_i = ((ve_i - ue).pow(2) * unp_e).sum() / unp_e.sum().clamp(min=1.0)
                vel_inp_num += float((lg_i + le_i).item()) * bsz
                vel_inp_den += bsz

        return {
            "val_gen_vel_mse": vel_gen_num / max(vel_gen_den, 1.0),
            "val_inpaint_vel_mse": vel_inp_num / max(vel_inp_den, 1.0),
            "val_overlap": ov_acc / max(n_eval, 1.0),
            "val_track_align": trk_acc / max(n_eval, 1.0),
            "val_text_fit": fit_acc / max(n_eval, 1.0),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "flow_v6_dit.pt"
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
            idxs = order[start : start + cfg.batch_size]
            batch = collate_flow_v6_pages([train_records[int(i)] for i in idxs]).to(dev)
            bsz, _m_len, _ = batch.elem_x1.shape
            g0 = torch.randn_like(batch.global_x1)
            e0 = torch.randn_like(batch.elem_x1)
            if cfg.use_minibatch_ot and bsz > 1:
                g0, e0 = _pair_minibatch_ot(
                    g0, e0, batch.global_x1, batch.elem_x1, batch.active_mask
                )

            # Logit-normal / uniform mixed t sampling emphasizing mid-trajectory velocities
            t = torch.rand((bsz,), device=dev, dtype=batch.global_x1.dtype)
            t_g = t[:, None]
            t_e = t[:, None, None]
            m_f = batch.active_mask[:, :, None].to(batch.elem_x1.dtype)

            g_m, e_m = sample_structured_pin_masks(batch, empty_mask_prob=cfg.empty_mask_prob)
            g_t = g_m * batch.global_x1 + (1.0 - g_m) * ((1.0 - t_g) * g0 + t_g * batch.global_x1)
            e_t = (
                e_m * batch.elem_x1 + (1.0 - e_m) * ((1.0 - t_e) * e0 + t_e * batch.elem_x1)
            ) * m_f

            # CFG dropout strictly on StyleContext (keep page_pos & page_functions intact)
            cond = batch.global_cond.clone()
            drop = torch.rand((bsz,), device=dev) < cfg.cond_drop_prob
            cond[drop, :STYLE_CONTEXT_DIM] = 0.0

            vg, ve = model(
                g_t=g_t,
                e_t=e_t,
                t=t,
                global_cond=cond,
                active_mask=batch.active_mask,
                node_type_ids=batch.node_type_ids,
                col_role_ids=batch.col_role_ids,
                border_ids=batch.border_ids,
                track_ids=batch.track_ids,
                band_ids=batch.band_ids,
                parent_idx=batch.parent_idx,
                demand_vec=batch.demand_vec,
                rel_matrix=batch.rel_matrix,
                g_pin_mask=g_m,
                g_pin_val=batch.global_x1,
                e_pin_mask=e_m,
                e_pin_val=batch.elem_x1,
            )
            ug = batch.global_x1 - g0
            ue = batch.elem_x1 - e0

            unp_g = 1.0 - g_m
            unp_e = (1.0 - e_m) * m_f
            loss_g = ((vg - ug).pow(2) * unp_g).sum() / unp_g.sum().clamp(min=1.0)
            loss_e = ((ve - ue).pow(2) * unp_e).sum() / unp_e.sum().clamp(min=1.0)

            # Time-weighted (t^2) physical LACE + text-fit regularization on 1-step x1_hat
            w_t = (t * t).mean()
            g_hat = (g_m * batch.global_x1 + (1.0 - g_m) * (g_t + (1.0 - t_g) * vg)).clamp(0.0, 1.0)
            e_hat = (e_m * batch.elem_x1 + (1.0 - e_m) * (e_t + (1.0 - t_e) * ve)).clamp(0.0, 1.0)
            loss_ov = _sibling_overlap_loss(e_hat, batch.active_mask, batch.parent_idx)
            loss_trk = _shared_track_alignment_loss(
                e_hat, batch.active_mask, batch.parent_idx, batch.track_ids
            )
            loss_fit = _physical_text_fit_loss(
                g_hat, e_hat, batch.active_mask, batch.parent_idx, batch.total_adv_em
            )

            loss = (
                cfg.global_frame_weight * loss_g
                + loss_e
                + w_t
                * (
                    cfg.overlap_weight * loss_ov
                    + cfg.track_align_weight * loss_trk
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
            # Combined selection objective balancing pure generation + masked inpainting
            score = 0.65 * vm["val_gen_vel_mse"] + 0.35 * vm["val_inpaint_vel_mse"]
            if score < best_val_score:
                best_val_score = score
                best_epoch = epoch
                best_metrics = vm
                save_flow_v6_checkpoint(model, cfg, ckpt_path, val_metrics=vm, best_epoch=epoch)
            print(
                f"  [FlowV6 ep {epoch:4d}/{cfg.epochs}] train={ep_loss / max(ep_steps, 1):.4f} "
                f"| val_gen={vm['val_gen_vel_mse']:.4f} val_inp={vm['val_inpaint_vel_mse']:.4f} "
                f"| ov={vm['val_overlap']:.4f} trk={vm['val_track_align']:.4f} "
                f"fit={vm['val_text_fit']:.4f} "
                f"| best_ep={best_epoch} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    best_model = load_flow_v6_checkpoint(ckpt_path, device=str(dev))
    report = {
        "schema_version": 1,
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


def save_flow_v6_checkpoint(
    model: FlowV6DiT,
    cfg: FlowV6DiTConfig,
    path: Path,
    *,
    val_metrics: dict[str, float] | None = None,
    best_epoch: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 1,
            "corridor_free": True,
            "config": asdict(cfg),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "val_metrics": val_metrics or {},
            "best_epoch": best_epoch,
        },
        path,
    )


def load_flow_v6_checkpoint(path: Path, *, device: str = "cpu") -> FlowV6DiT:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 1 or not payload.get("corridor_free"):
        raise ValueError(f"Unsupported or corridor-contaminated Flow v6 checkpoint: {path}")
    cfg_raw = dict(payload["config"])
    opt_raw = cfg_raw.pop("optimizer", {})
    cfg = FlowV6DiTConfig(**cfg_raw, optimizer=FlowOptimizerConfig(**opt_raw))
    model = FlowV6DiT(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model
