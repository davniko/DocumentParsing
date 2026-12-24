"""Stage 1B: `BlankFormFurnitureFlow` — Joint OT-CFM DiT for Blank-Form Static Furniture.

Given ANY Stage 1A Flow v6.1 Guillotine page (`GuillotinePageRecord`) and corridor-free
`StyleContext`, generates the COMPLETE static Blank-Form furniture jointly via Optimal-Transport
Conditional Flow Matching:
  1. `LeafCaptionBlock` for every Stage 1A Guillotine leaf (`0 .. N_leaf-1`) in strictly
     leaf-local coordinates `(dx_rel, dy_rel, w_rel, font_h, pitch_ratio, n_lines)` + discrete
     `exists`, `caption_style`, `align` (so captions NEVER float outside their enclosing box).
  2. `MacroStaticBlock` for all 13 canonical Blank-Form roles (`header_title`, `carrier_brand_hq`,
     `upper_right_legal`, `bottom_left_legal`, `bottom_right_legal`, `mid_full_receipt_strip`,
     `freight_header_block`, `signature_furniture`, `bottom_terms_bar`, `rotated_margin`,
     `cont_legal_col_0..2`) in normalized page coordinates `(x1, y1, w, h, font_h, pitch_ratio,
     n_lines)` + discrete `exists`, `align`.

Joint bidirectional attention lets every macro legal/freight/signature slot coordinate its
existence and exact quadrant with all sibling macro slots AND all Stage 1A leaf boxes, naturally
reproducing the real corpus's ~50/50 left/right footer balance, upper-right receipts, numbered
captions, and rotated margins — zero hardcoded overrides!
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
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
from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    ALIGN_CHOICE_TO_ID,
    ALIGN_CHOICES,
    LEAF_CAPTION_STYLE_TO_ID,
    LEAF_CAPTION_STYLES,
    MACRO_STATIC_ROLE_TO_ID,
    MACRO_STATIC_ROLES,
    LeafCaptionBlock,
    MacroStaticBlock,
    clamp01,
    denorm_font_h,
    denorm_pitch_ratio,
    norm_font_h,
    norm_pitch_ratio,
)
from document_ocr.synthesis.flow_v6.flow_dit import (
    GLOBAL_COND_DIM,
    _MaskedAdaLNDiTBlock,
    _SinusoidalTimeEmbedding,
)
from document_ocr.synthesis.flow_v6.flow_dit_v61 import encode_guillotine_page_condition
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    BORDER_STYLE_INDEX,
    BORDER_STYLES,
    GUILLOTINE_GLOBAL_DIM,
    LEAF_ROLE_INDEX,
    LEAF_ROLES,
    ZONE_TYPE_INDEX,
    ZONE_TYPES,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext

BLANK_TOKEN_CONT_DIM: int = 8
MAX_BLANK_TOKENS: int = 72  # up to 55 leaves + 17 macro static slots
PAGE_ARCHETYPES: tuple[str, ...] = (
    "cover_p0",
    "p0_standard",
    "rider_table",
    "rider_inline",
    "mixed_cont",
    "legal_terms",
)
PAGE_ARCHETYPE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(PAGE_ARCHETYPES)}

# Pairwise attention relation IDs: 0=leaf-leaf, 1=leaf-macro, 2=macro-leaf, 3=macro-macro, 4=same-zone leaf-leaf
NUM_BLANK_RELS: int = 5


@dataclass(frozen=True)
class BlankFormFlowConfig:
    """Hyperparameters for Stage 1B `BlankFormFurnitureFlow` DiT (regularized for ~3k pages)."""

    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 5
    mlp_ratio: float = 4.0
    dropout: float = 0.15
    time_embed_dim: int = 64
    epochs: int = 500
    batch_size: int = 64
    learning_rate: float = 6.0e-4
    weight_decay: float = 3.0e-3
    cond_drop_prob: float = 0.15
    box_jitter_std: float = 0.008
    use_minibatch_ot: bool = True
    exists_dim_weight: float = 2.0
    macro_geom_weight: float = 1.8
    geom_l1_weight: float = 0.0
    margin_bounds_weight: float = 0.4
    aux_exists_bce_weight: float = 0.8
    aux_style_ce_weight: float = 0.5
    aux_align_ce_weight: float = 0.35
    macro_overlap_weight: float = 1.0
    ema_decay: float = 0.994
    early_stop_patience: int = 150
    val_t_grid_size: int = 6
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)
    seed: int = 6601


@dataclass
class BlankFormBatch:
    """Padded tensor batch for Stage 1B `BlankFormFurnitureFlow`."""

    x1: torch.Tensor  # [B, L, 8] continuous target in [0, 1]
    token_mask: torch.Tensor  # [B, L] bool (valid leaf + 13 macro slots)
    is_macro: torch.Tensor  # [B, L] bool (False=leaf caption, True=macro static)
    exists_gt: torch.Tensor  # [B, L] float (0.0 or 1.0)
    style_gt: torch.Tensor  # [B, L] long (LEAF_CAPTION_STYLES id, 0 for macro)
    align_gt: torch.Tensor  # [B, L] long (ALIGN_CHOICES id)
    is_rotated_slot: torch.Tensor  # [B, L] bool (True only for rotated_margin)
    global_cond: torch.Tensor  # [B, GLOBAL_COND_DIM + GUILLOTINE_GLOBAL_DIM = 38]
    role_ids: torch.Tensor  # [B, L] long (leaf_role_id for leaves; len(LEAF_ROLES)+macro_id for macro)
    zone_ids: torch.Tensor  # [B, L] long (zone_type_id for leaves; 0 for macro)
    border_ids: torch.Tensor  # [B, L] long (border_style_id for leaves; 0 for macro)
    arch_ids: torch.Tensor  # [B, L] long (page_archetype id)
    box_cond: torch.Tensor  # [B, L, 8] float ([x1,y1,x2,y2,w,h,cx,cy] of leaf or page frame)
    rel_matrix: torch.Tensor  # [B, L, L] long
    leaf_indices: list[list[int]]  # original Guillotine node indices per leaf token

    def slice_rows(self, indices: torch.Tensor) -> BlankFormBatch:
        act = self.token_mask[indices]
        l_eff = int(act.any(dim=0).nonzero(as_tuple=False).max().item()) + 1
        idx_l = indices.tolist()
        return BlankFormBatch(
            x1=self.x1[indices, :l_eff],
            token_mask=act[:, :l_eff],
            is_macro=self.is_macro[indices, :l_eff],
            exists_gt=self.exists_gt[indices, :l_eff],
            style_gt=self.style_gt[indices, :l_eff],
            align_gt=self.align_gt[indices, :l_eff],
            is_rotated_slot=self.is_rotated_slot[indices, :l_eff],
            global_cond=self.global_cond[indices],
            role_ids=self.role_ids[indices, :l_eff],
            zone_ids=self.zone_ids[indices, :l_eff],
            border_ids=self.border_ids[indices, :l_eff],
            arch_ids=self.arch_ids[indices, :l_eff],
            box_cond=self.box_cond[indices, :l_eff],
            rel_matrix=self.rel_matrix[indices, :l_eff, :l_eff],
            leaf_indices=[self.leaf_indices[i] for i in idx_l],
        )

    def to(self, device: torch.device | str) -> BlankFormBatch:
        return BlankFormBatch(
            x1=self.x1.to(device),
            token_mask=self.token_mask.to(device),
            is_macro=self.is_macro.to(device),
            exists_gt=self.exists_gt.to(device),
            style_gt=self.style_gt.to(device),
            align_gt=self.align_gt.to(device),
            is_rotated_slot=self.is_rotated_slot.to(device),
            global_cond=self.global_cond.to(device),
            role_ids=self.role_ids.to(device),
            zone_ids=self.zone_ids.to(device),
            border_ids=self.border_ids.to(device),
            arch_ids=self.arch_ids.to(device),
            box_cond=self.box_cond.to(device),
            rel_matrix=self.rel_matrix.to(device),
            leaf_indices=self.leaf_indices,
        )


def _box_feat8(bx: tuple[float, float, float, float]) -> list[float]:
    x1, y1, x2, y2 = bx
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return [x1, y1, x2, y2, w, h, 0.5 * (x1 + x2), 0.5 * (y1 + y2)]


def collate_blank_form_pages(
    items: Sequence[
        tuple[
            StyleContext,
            GuillotinePageRecord,
            Sequence[LeafCaptionBlock] | None,
            Sequence[MacroStaticBlock] | None,
        ]
    ],
) -> BlankFormBatch:
    """Collate variable-leaf Stage 1A Guillotine pages + optional Stage 1B GT into a padded tensor batch."""
    bsz = len(items)
    n_macro = len(MACRO_STATIC_ROLES)
    max_leaves = max(
        1,
        max(
            sum(1 for nd in pg.nodes if nd.node_kind == "leaf")
            for _, pg, _, _ in items
        ),
    )
    max_leaves = min(max_leaves, MAX_BLANK_TOKENS - n_macro)
    seq_len = max_leaves + n_macro

    x1 = np.full((bsz, seq_len, BLANK_TOKEN_CONT_DIM), 0.5, dtype=np.float32)
    token_mask = np.zeros((bsz, seq_len), dtype=bool)
    is_macro = np.zeros((bsz, seq_len), dtype=bool)
    exists_gt = np.zeros((bsz, seq_len), dtype=np.float32)
    style_gt = np.zeros((bsz, seq_len), dtype=np.int64)
    align_gt = np.zeros((bsz, seq_len), dtype=np.int64)
    is_rot = np.zeros((bsz, seq_len), dtype=bool)
    gcond = np.zeros((bsz, GLOBAL_COND_DIM + GUILLOTINE_GLOBAL_DIM), dtype=np.float32)
    role_ids = np.zeros((bsz, seq_len), dtype=np.int64)
    zone_ids = np.zeros((bsz, seq_len), dtype=np.int64)
    border_ids = np.zeros((bsz, seq_len), dtype=np.int64)
    arch_ids = np.zeros((bsz, seq_len), dtype=np.int64)
    box_cond = np.zeros((bsz, seq_len, 8), dtype=np.float32)
    rel_mat = np.zeros((bsz, seq_len, seq_len), dtype=np.int64)
    leaf_indices_all: list[list[int]] = []

    log_max_lines = math.log1p(60.0)
    n_leaf_roles = len(LEAF_ROLES)

    for bi, (style, g_pg, lcaps, mblks) in enumerate(items):
        gc_vec = encode_guillotine_page_condition(style, g_pg)
        gf_vec = g_pg.global_frame.to_vector()
        gcond[bi] = np.concatenate([gc_vec, gf_vec], axis=0)
        arch_id = PAGE_ARCHETYPE_TO_ID.get(g_pg.page_archetype, 0)
        resolved = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
        frame_bx = (
            float(g_pg.global_frame.frame_x1),
            float(g_pg.global_frame.frame_y1),
            float(g_pg.global_frame.frame_x2),
            float(g_pg.global_frame.frame_y2),
        )

        cap_by_leaf = {c.leaf_idx: c for c in (lcaps or ())}
        macro_by_role = {m.role: m for m in (mblks or ())}

        leaves_cur = [
            (ni, nd, resolved[ni])
            for ni, nd in enumerate(g_pg.nodes)
            if nd.node_kind == "leaf"
        ][:max_leaves]
        leaf_indices_all.append([ni for ni, _, _ in leaves_cur])
        n_lf = len(leaves_cur)

        # 1. Populate Leaf-Caption tokens [0 .. n_lf-1]
        for li, (ni, nd, lbx) in enumerate(leaves_cur):
            token_mask[bi, li] = True
            is_macro[bi, li] = False
            role_ids[bi, li] = LEAF_ROLE_INDEX.get(nd.leaf_role, 0)
            zone_ids[bi, li] = ZONE_TYPE_INDEX.get(nd.zone_type, 0)
            border_ids[bi, li] = BORDER_STYLE_INDEX.get(nd.border_style, 0)
            arch_ids[bi, li] = arch_id
            box_cond[bi, li] = _box_feat8(lbx)

            cap = cap_by_leaf.get(ni)
            if cap is not None and cap.exists:
                exists_gt[bi, li] = 1.0
                style_gt[bi, li] = LEAF_CAPTION_STYLE_TO_ID.get(cap.caption_style, 1)
                align_gt[bi, li] = ALIGN_CHOICE_TO_ID.get(cap.align, 0)
                x1[bi, li] = [
                    1.0,
                    clamp01(cap.dx_rel),
                    clamp01(cap.dy_rel),
                    clamp01(cap.w_rel),
                    norm_font_h(cap.font_h),
                    norm_pitch_ratio(cap.pitch_ratio),
                    clamp01(cap.n_lines / 3.0),
                    1.0 if cap.caption_style == "numbered_prefix" else 0.0,
                ]
            else:
                exists_gt[bi, li] = 0.0
                style_gt[bi, li] = 0
                align_gt[bi, li] = 0
                x1[bi, li] = [0.0, 0.04, 0.05, 0.50, 0.14, 0.19, 0.33, 0.0]

        # 2. Populate 13 Macro-Static tokens [n_lf .. n_lf+12]
        for mi, mrole in enumerate(MACRO_STATIC_ROLES):
            ti = n_lf + mi
            token_mask[bi, ti] = True
            is_macro[bi, ti] = True
            is_rot[bi, ti] = mrole == "rotated_margin"
            role_ids[bi, ti] = n_leaf_roles + MACRO_STATIC_ROLE_TO_ID[mrole]
            zone_ids[bi, ti] = 0
            border_ids[bi, ti] = 0
            arch_ids[bi, ti] = arch_id
            box_cond[bi, ti] = _box_feat8(frame_bx)

            mb = macro_by_role.get(mrole)
            if mb is not None and mb.exists:
                exists_gt[bi, ti] = 1.0
                align_gt[bi, ti] = ALIGN_CHOICE_TO_ID.get(mb.align, 0)
                x1[bi, ti] = [
                    1.0,
                    clamp01(mb.x1),
                    clamp01(mb.y1),
                    clamp01(mb.w),
                    clamp01(mb.h),
                    norm_font_h(mb.font_h),
                    norm_pitch_ratio(mb.pitch_ratio),
                    clamp01(math.log1p(max(1, mb.n_lines)) / log_max_lines),
                ]
            else:
                exists_gt[bi, ti] = 0.0
                align_gt[bi, ti] = 0
                x1[bi, ti] = [0.0, 0.50, 0.50, 0.25, 0.05, 0.15, 0.20, 0.15]

        # 3. Pairwise relation matrix (leaf-leaf, same-zone leaf-leaf, leaf-macro, macro-leaf, macro-macro)
        n_tot = n_lf + n_macro
        for i in range(n_tot):
            for j in range(n_tot):
                if i < n_lf and j < n_lf:
                    rel_mat[bi, i, j] = 4 if zone_ids[bi, i] == zone_ids[bi, j] else 0
                elif i < n_lf and j >= n_lf:
                    rel_mat[bi, i, j] = 1
                elif i >= n_lf and j < n_lf:
                    rel_mat[bi, i, j] = 2
                else:
                    rel_mat[bi, i, j] = 3

    return BlankFormBatch(
        x1=torch.from_numpy(x1),
        token_mask=torch.from_numpy(token_mask),
        is_macro=torch.from_numpy(is_macro),
        exists_gt=torch.from_numpy(exists_gt),
        style_gt=torch.from_numpy(style_gt),
        align_gt=torch.from_numpy(align_gt),
        is_rotated_slot=torch.from_numpy(is_rot),
        global_cond=torch.from_numpy(gcond),
        role_ids=torch.from_numpy(role_ids),
        zone_ids=torch.from_numpy(zone_ids),
        border_ids=torch.from_numpy(border_ids),
        arch_ids=torch.from_numpy(arch_ids),
        box_cond=torch.from_numpy(box_cond),
        rel_matrix=torch.from_numpy(rel_mat),
        leaf_indices=leaf_indices_all,
    )


class BlankFormFurnitureFlow(nn.Module):
    """Bidirectional AdaLN-Zero OT-CFM DiT generating Leaf Captions + 13 Macro Static Furniture blocks."""

    def __init__(self, cfg: BlankFormFlowConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.time_emb = _SinusoidalTimeEmbedding(cfg.time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_embed_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.global_cond_proj = nn.Sequential(
            nn.Linear(GLOBAL_COND_DIM + GUILLOTINE_GLOBAL_DIM, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.null_cond = nn.Parameter(torch.zeros(d))

        self.x_in_proj = nn.Linear(BLANK_TOKEN_CONT_DIM, d)
        self.is_macro_emb = nn.Embedding(2, d)
        self.role_emb = nn.Embedding(len(LEAF_ROLES) + len(MACRO_STATIC_ROLES), d)
        self.zone_emb = nn.Embedding(len(ZONE_TYPES), d)
        self.border_emb = nn.Embedding(len(BORDER_STYLES), d)
        self.arch_emb = nn.Embedding(len(PAGE_ARCHETYPES), d)
        self.box_cond_proj = nn.Sequential(
            nn.Linear(8, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.rel_bias = nn.Embedding(NUM_BLANK_RELS, cfg.n_heads)

        self.blocks = nn.ModuleList(
            [_MaskedAdaLNDiTBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)

        self.vel_head = nn.Linear(d, BLANK_TOKEN_CONT_DIM)
        self.exists_head = nn.Linear(d, 1)
        self.style_head = nn.Linear(d, len(LEAF_CAPTION_STYLES))
        self.align_head = nn.Linear(d, len(ALIGN_CHOICES))

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        batch: BlankFormBatch,
        *,
        cond_drop_mask: torch.Tensor | None = None,
        box_cond_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict `(v_pred, exists_logits, style_logits, align_logits)` for every active token."""
        c_global = self.global_cond_proj(batch.global_cond)
        if cond_drop_mask is not None:
            c_global = torch.where(cond_drop_mask[:, None], self.null_cond[None, :], c_global)
        cond_emb = self.time_mlp(self.time_emb(t)) + c_global

        bc = batch.box_cond if box_cond_override is None else box_cond_override
        h = (
            self.x_in_proj(x_t)
            + self.is_macro_emb(batch.is_macro.long())
            + self.role_emb(batch.role_ids)
            + self.zone_emb(batch.zone_ids)
            + self.border_emb(batch.border_ids)
            + self.arch_emb(batch.arch_ids)
            + self.box_cond_proj(bc)
        )
        # Pairwise attention bias + strict padding key mask
        bias = self.rel_bias(batch.rel_matrix).permute(0, 3, 1, 2)  # [B, H, L, L]
        pad_mask = ~batch.token_mask  # [B, L]
        bias = bias.masked_fill(pad_mask[:, None, None, :], -1e9)

        for blk in self.blocks:
            h = blk(h, cond_emb, bias, batch.token_mask)

        shift_f, scale_f = self.final_ada(cond_emb).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
        h = h * batch.token_mask[:, :, None].to(h.dtype)

        v_pred = self.vel_head(h)
        exists_logits = self.exists_head(h).squeeze(-1)
        style_logits = self.style_head(h)
        align_logits = self.align_head(h)
        return v_pred, exists_logits, style_logits, align_logits


def _macro_non_overlap_loss(
    x1_hat: torch.Tensor,
    batch: BlankFormBatch,
    t_weight: torch.Tensor,
) -> torch.Tensor:
    """Differentiable pairwise non-overlap penalty among active non-rotated Macro-Static blocks."""
    # Active non-rotated macro slots where GT exists == 1
    act = batch.token_mask & batch.is_macro & (~batch.is_rotated_slot) & (batch.exists_gt > 0.5)
    bx1 = x1_hat[:, :, 1].clamp(0.0, 0.98)
    by1 = x1_hat[:, :, 2].clamp(0.0, 0.98)
    bw = x1_hat[:, :, 3].clamp(0.01, 0.98)
    bh = x1_hat[:, :, 4].clamp(0.005, 0.95)
    bx2 = (bx1 + bw).clamp(0.0, 1.0)
    by2 = (by1 + bh).clamp(0.0, 1.0)

    # Pairwise intersection [B, L, L]
    ix1 = torch.maximum(bx1[:, :, None], bx1[:, None, :])
    iy1 = torch.maximum(by1[:, :, None], by1[:, None, :])
    ix2 = torch.minimum(bx2[:, :, None], bx2[:, None, :])
    iy2 = torch.minimum(by2[:, :, None], by2[:, None, :])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    _bsz, seq_len = act.shape
    eye = torch.eye(seq_len, device=x1_hat.device, dtype=torch.bool)[None, :, :]
    pair_mask = act[:, :, None] & act[:, None, :] & (~eye)
    weighted = inter * pair_mask.to(inter.dtype) * t_weight[:, None, None]
    denom = pair_mask.to(inter.dtype).sum().clamp(min=1.0)
    return weighted.sum() / denom


def compute_blank_form_flow_loss(
    model: BlankFormFurnitureFlow,
    batch: BlankFormBatch,
    *,
    t_fixed: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute full masked OT-CFM velocity + discrete head + macro non-overlap loss."""
    cfg = model.cfg
    bsz, seq_len, dim = batch.x1.shape
    dev = batch.x1.device

    if t_fixed is not None:
        t = t_fixed
    else:
        # Logit-normal time sampling (Esser et al., SD3) concentrates precision near transitions & t->1
        u = torch.randn((bsz,), device=dev, generator=generator) * 0.85
        t = torch.sigmoid(u).clamp(1e-3, 1.0 - 1e-3)

    x0 = torch.randn((bsz, seq_len, dim), device=dev, generator=generator)
    if cfg.use_minibatch_ot and model.training and bsz >= 4:
        with torch.no_grad():
            m_f = batch.token_mask.to(x0.dtype)[:, :, None]
            a_flat = (x0 * m_f).reshape(bsz, -1)
            b_flat = (batch.x1 * m_f).reshape(bsz, -1)
            cost = torch.cdist(a_flat, b_flat, p=2).pow(2).cpu().numpy()
            _, col_ind = linear_sum_assignment(cost)
            inv_perm = np.argsort(col_ind)
            x0 = x0[torch.from_numpy(inv_perm).to(dev)]

    x_t = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * batch.x1
    v_target = batch.x1 - x0

    cond_drop = None
    box_jit = None
    if model.training:
        if cfg.cond_drop_prob > 0.0:
            cond_drop = torch.rand((bsz,), device=dev, generator=generator) < cfg.cond_drop_prob
        if cfg.box_jitter_std > 0.0:
            box_jit = (batch.box_cond + torch.randn_like(batch.box_cond) * cfg.box_jitter_std).clamp(0.0, 1.0)

    v_pred, exists_logits, style_logits, align_logits = model(
        x_t, t, batch, cond_drop_mask=cond_drop, box_cond_override=box_jit
    )

    # Channel weights: exists_cont trained on ALL valid tokens; geometry strongly weighted on existing tokens!
    sq_err = (v_pred - v_target).pow(2)
    ch_w = torch.ones((bsz, seq_len, dim), device=dev, dtype=sq_err.dtype)
    ch_w[:, :, 0] = cfg.exists_dim_weight
    # Downweight dummy geometry on absent slots so absent slots never bias real box geometry
    geom_presence = torch.where(batch.exists_gt > 0.5, torch.ones_like(batch.exists_gt), torch.full_like(batch.exists_gt, 0.05))
    ch_w[:, :, 1:] = geom_presence[:, :, None] * torch.where(
        batch.is_macro[:, :, None],
        torch.full((1, 1, 1), cfg.macro_geom_weight, device=dev),
        torch.ones((1, 1, 1), device=dev),
    )
    tok_m = batch.token_mask[:, :, None].to(sq_err.dtype)
    vel_loss = (sq_err * ch_w * tok_m).sum() / (ch_w * tok_m).sum().clamp(min=1.0)

    # Clean-estimate discrete heads (t^2 weighted + slight label smoothing to prevent Val BCE blow-up!)
    t2 = t.pow(2)
    ex_smooth = batch.exists_gt * 0.96 + 0.02
    bce_raw = F.binary_cross_entropy_with_logits(exists_logits, ex_smooth, reduction="none")
    bce_m = batch.token_mask.to(bce_raw.dtype) * t2[:, None]
    exists_bce = (bce_raw * bce_m).sum() / bce_m.sum().clamp(min=1.0)

    leaf_exist_m = (batch.token_mask & (~batch.is_macro) & (batch.exists_gt > 0.5)).to(sq_err.dtype) * t2[:, None]
    style_ce_raw = F.cross_entropy(style_logits.transpose(1, 2), batch.style_gt, reduction="none", label_smoothing=0.04)
    style_ce = (style_ce_raw * leaf_exist_m).sum() / leaf_exist_m.sum().clamp(min=1.0)

    any_exist_m = (batch.token_mask & (batch.exists_gt > 0.5)).to(sq_err.dtype) * t2[:, None]
    align_ce_raw = F.cross_entropy(align_logits.transpose(1, 2), batch.align_gt, reduction="none", label_smoothing=0.04)
    align_ce = (align_ce_raw * any_exist_m).sum() / any_exist_m.sum().clamp(min=1.0)

    x1_hat = x_t + (1.0 - t[:, None, None]) * v_pred
    # Direct geometry Smooth-L1 on active existing tokens (eliminates positive-tail clamping bias!)
    geom_l1_raw = F.smooth_l1_loss(x1_hat[:, :, 1:], batch.x1[:, :, 1:], beta=0.02, reduction="none").mean(dim=-1)
    geom_l1 = (geom_l1_raw * any_exist_m).sum() / any_exist_m.sum().clamp(min=1.0)

    # Margin containment penalty: keep macro blocks inside frame & leaf captions strictly inside leaf bounds!
    macro_ex_m = (batch.token_mask & batch.is_macro & (~batch.is_rotated_slot) & (batch.exists_gt > 0.5)).to(sq_err.dtype) * t2[:, None]
    m_ov = F.relu(x1_hat[:, :, 1] + x1_hat[:, :, 3] - 0.965) + F.relu(0.015 - x1_hat[:, :, 1]) + F.relu(x1_hat[:, :, 2] + x1_hat[:, :, 4] - 0.985)
    l_ov = F.relu(x1_hat[:, :, 1] + x1_hat[:, :, 3] - 1.0) + F.relu(-x1_hat[:, :, 1]) + F.relu(-x1_hat[:, :, 2])
    bounds_pen = ((m_ov * macro_ex_m).sum() + (l_ov * leaf_exist_m).sum()) / (macro_ex_m.sum() + leaf_exist_m.sum()).clamp(min=1.0)

    ovl_loss = _macro_non_overlap_loss(x1_hat, batch, t2)

    total = (
        vel_loss
        + cfg.geom_l1_weight * geom_l1
        + cfg.margin_bounds_weight * bounds_pen
        + cfg.aux_exists_bce_weight * exists_bce
        + cfg.aux_style_ce_weight * style_ce
        + cfg.aux_align_ce_weight * align_ce
        + cfg.macro_overlap_weight * ovl_loss
    )
    return total, {
        "total": float(total.item()),
        "vel": float(vel_loss.item()),
        "l1": float(geom_l1.item()),
        "exists_bce": float(exists_bce.item()),
        "style_ce": float(style_ce.item()),
        "align_ce": float(align_ce.item()),
        "ovl": float(ovl_loss.item()),
    }


@torch.no_grad()
def sample_blank_form_heun(
    model: BlankFormFurnitureFlow,
    items: Sequence[tuple[StyleContext, GuillotinePageRecord]],
    *,
    n_steps: int = 40,
    cfg_scale: float = 1.15,
    exists_threshold: float = 0.48,
    leaf_exists_threshold: float = 0.24,
    rotated_exists_threshold: float = 0.78,
    seed: int = 42,
    pin_x1: torch.Tensor | None = None,
    pin_mask: torch.Tensor | None = None,
) -> list[tuple[list[LeafCaptionBlock], list[MacroStaticBlock]]]:
    """Sample complete Blank-Form furniture (`LeafCaptionBlock[]`, `MacroStaticBlock[]`) via Heun ODE."""
    dev = next(model.parameters()).device
    batch = collate_blank_form_pages([(st, pg, None, None) for st, pg in items]).to(dev)
    bsz, seq_len, dim = batch.x1.shape
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    x = torch.randn((bsz, seq_len, dim), device=dev, generator=gen)
    x0_fixed = x.clone()

    def _velocity(x_cur: torch.Tensor, t_val: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t_vec = torch.full((bsz,), t_val, device=dev, dtype=x_cur.dtype)
        v_c, ex_l, st_l, al_l = model(x_cur, t_vec, batch, cond_drop_mask=None)
        if abs(cfg_scale - 1.0) > 1e-4:
            drop_all = torch.ones((bsz,), device=dev, dtype=torch.bool)
            v_u, _, _, _ = model(x_cur, t_vec, batch, cond_drop_mask=drop_all)
            v_c = v_u + cfg_scale * (v_c - v_u)
        return v_c, ex_l, st_l, al_l

    ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)
    last_ex = last_st = last_al = None
    for si in range(n_steps):
        t0_f = float(ts[si].item())
        t1_f = float(ts[si + 1].item())
        dt = t1_f - t0_f
        if pin_x1 is not None and pin_mask is not None:
            x_pin = (1.0 - t0_f) * x0_fixed + t0_f * pin_x1
            x = torch.where(pin_mask[:, :, None], x_pin, x)
        v1, _, _, _ = _velocity(x, t0_f)
        x_euler = x + dt * v1
        if si < n_steps - 1:
            v2, _, _, _ = _velocity(x_euler, t1_f)
            x = x + 0.5 * dt * (v1 + v2)
        else:
            v2, last_ex, last_st, last_al = _velocity(x_euler, t1_f)
            x = x + 0.5 * dt * (v1 + v2)

    if pin_x1 is not None and pin_mask is not None:
        x = torch.where(pin_mask[:, :, None], pin_x1, x)
    # Final discrete read at t=1.0 on clean x
    _, last_ex, last_st, last_al = _velocity(x, 1.0)

    x_np = x.clamp(0.0, 1.0).cpu().numpy()
    ex_prob = torch.sigmoid(last_ex).cpu().numpy()
    st_id = last_st.argmax(dim=-1).cpu().numpy()
    al_id = last_al.argmax(dim=-1).cpu().numpy()
    log_max_lines = math.log1p(60.0)

    results: list[tuple[list[LeafCaptionBlock], list[MacroStaticBlock]]] = []
    for bi, (_st, g_pg) in enumerate(items):
        leaf_idxs = batch.leaf_indices[bi]
        n_lf = len(leaf_idxs)

        # Leaf captions (assign clean sequential box numbers if document chooses numbered captions!)
        lcaps: list[LeafCaptionBlock] = []
        raw_numbered = 0
        raw_exists = 0
        for li in range(n_lf):
            p_ex = 0.5 * (float(x_np[bi, li, 0]) + float(ex_prob[bi, li]))
            if p_ex >= leaf_exists_threshold:
                raw_exists += 1
                if st_id[bi, li] == LEAF_CAPTION_STYLE_TO_ID["numbered_prefix"] or float(x_np[bi, li, 7]) >= 0.5:
                    raw_numbered += 1
        use_numbered_doc = raw_exists >= 4 and (raw_numbered / max(1, raw_exists)) >= 0.35

        _core_ruled_caption_roles = frozenset(
            {
                "shipper", "consignee", "notify", "bl_number", "booking_export_ref",
                "export_refs_aux", "forwarding_agent", "delivery_agent", "pre_carriage",
                "place_of_receipt", "vessel_voyage", "port_of_loading", "port_of_discharge",
                "place_of_delivery", "final_destination_aux", "cargo_col_marks",
                "cargo_col_packages", "cargo_col_description", "cargo_col_weight",
                "cargo_col_measurement", "cargo_col_container", "cargo_col_seal",
                "freight_payable_at", "place_and_date_combined", "signature_stamp",
            }
        )
        is_ruled_p0 = g_pg.page_index == 0 and _st.form_style != "open_text"

        box_num = 1
        for li, orig_ni in enumerate(leaf_idxs):
            nd = g_pg.nodes[orig_ni]
            v = x_np[bi, li]
            p_ex = 0.5 * (float(v[0]) + float(ex_prob[bi, li]))
            # Ruled/semi-ruled Page-0 B/L forms print captions on almost every named semantic box!
            ex = p_ex >= leaf_exists_threshold or (is_ruled_p0 and nd.leaf_role in _core_ruled_caption_roles)
            if not ex:
                lcaps.append(
                    LeafCaptionBlock(
                        leaf_idx=orig_ni,
                        leaf_role=nd.leaf_role,
                        exists=False,
                        dx_rel=0.02,
                        dy_rel=0.04,
                        w_rel=0.45,
                        font_h=0.007,
                        pitch_ratio=1.18,
                        n_lines=1,
                        caption_style="none",
                        align="left",
                        caption_number=0,
                    )
                )
                continue
            cs = LEAF_CAPTION_STYLES[int(st_id[bi, li])]
            if cs == "none":
                cs = "plain_title"
            cnum = 0
            if use_numbered_doc and not nd.leaf_role.startswith("cargo_col_") and g_pg.page_index == 0:
                cs = "numbered_prefix"
                cnum = box_num
                box_num += 1
            elif cs == "numbered_prefix" and not use_numbered_doc:
                cs = "plain_title"
            lcaps.append(
                LeafCaptionBlock(
                    leaf_idx=orig_ni,
                    leaf_role=nd.leaf_role,
                    exists=True,
                    dx_rel=min(0.65, clamp01(float(v[1]))),
                    dy_rel=min(0.30, clamp01(float(v[2]))),
                    w_rel=max(0.14, clamp01(float(v[3]))),
                    font_h=denorm_font_h(float(v[4])),
                    pitch_ratio=denorm_pitch_ratio(float(v[5])),
                    n_lines=max(1, min(3, round(float(v[6]) * 3.0))),
                    caption_style=cs,
                    align=ALIGN_CHOICES[int(al_id[bi, li])],
                    caption_number=cnum,
                )
            )

        # 17 Macro-Static furniture blocks (preserve full pure-OT-CFM multimodal variance; physical page bounds only!)
        mblks: list[MacroStaticBlock] = []
        for mi, mrole in enumerate(MACRO_STATIC_ROLES):
            ti = n_lf + mi
            v = x_np[bi, ti]
            p_ex = 0.5 * (float(v[0]) + float(ex_prob[bi, ti]))
            if mrole == "rotated_margin":
                thr = rotated_exists_threshold
            elif mrole in ("header_aux_meta", "bottom_right_legal", "bottom_terms_bar", "freight_header_block"):
                thr = 0.36
            else:
                thr = exists_threshold
            ex = p_ex >= thr
            # Keep continuation legal cols strictly on legal_terms pages
            if mrole.startswith("cont_legal_col_") and g_pg.page_archetype != "legal_terms":
                ex = False
            n_lns = max(1, min(60, round(math.expm1(float(v[7]) * log_max_lines))))
            if mrole == "rotated_margin":
                bx1 = max(0.008, min(0.95, float(v[1])))
                by1 = clamp01(float(v[2]))
                bw = max(0.008, min(0.04, float(v[3])))
                bh = max(0.05, min(0.98 - by1, float(v[4])))
            else:
                bx1 = max(0.015, min(0.88, float(v[1])))
                by1 = max(0.010, min(0.975, float(v[2])))
                bw = max(0.035, min(0.975 - bx1, float(v[3])))
                bh = max(0.008, min(0.988 - by1, float(v[4])))
            mblks.append(
                MacroStaticBlock(
                    role=mrole,
                    exists=ex,
                    x1=bx1,
                    y1=by1,
                    w=bw,
                    h=bh,
                    font_h=denorm_font_h(float(v[5])),
                    pitch_ratio=denorm_pitch_ratio(float(v[6])),
                    n_lines=n_lns,
                    align=ALIGN_CHOICES[int(al_id[bi, ti])],
                    is_rotated=(mrole == "rotated_margin"),
                )
            )
        results.append((lcaps, mblks))
    return results


def save_blank_form_flow_checkpoint(
    path: Path,
    model: BlankFormFurnitureFlow,
    *,
    ema_state: dict[str, torch.Tensor] | None = None,
    metrics: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "blank_form_furniture_flow_v1",
        "config": asdict(model.cfg),
        "state_dict": ema_state if ema_state is not None else model.state_dict(),
        "raw_state_dict": model.state_dict(),
        "metrics": metrics or {},
    }
    torch.save(payload, path)


def load_blank_form_flow_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> BlankFormFurnitureFlow:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg_d = dict(ck["config"])
    opt_d = cfg_d.pop("optimizer", None)
    opt_cfg = FlowOptimizerConfig(**opt_d) if isinstance(opt_d, dict) else FlowOptimizerConfig()
    cfg = BlankFormFlowConfig(**cfg_d, optimizer=opt_cfg)
    model = BlankFormFurnitureFlow(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def train_blank_form_flow(
    train_items: Sequence[tuple[StyleContext, GuillotinePageRecord, Sequence[LeafCaptionBlock], Sequence[MacroStaticBlock]]],
    val_items: Sequence[tuple[StyleContext, GuillotinePageRecord, Sequence[LeafCaptionBlock], Sequence[MacroStaticBlock]]],
    *,
    cfg: BlankFormFlowConfig,
    out_dir: Path,
    device: torch.device | str = "cuda",
) -> tuple[BlankFormFurnitureFlow, dict[str, Any]]:
    """Train Stage 1B `BlankFormFurnitureFlow` with EMA, Val-grid selection, and zero undercooking."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = BlankFormFurnitureFlow(cfg).to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    train_bank = collate_blank_form_pages(train_items).to(dev)
    val_bank = collate_blank_form_pages(val_items).to(dev)
    n_train = train_bank.x1.shape[0]
    n_val = val_bank.x1.shape[0]
    steps_per_ep = max(1, (n_train + cfg.batch_size - 1) // cfg.batch_size)
    built_opt = build_flow_optimizer(
        model,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        epochs=cfg.epochs,
        total_steps=cfg.epochs * steps_per_ep,
        config=cfg.optimizer,
    )
    opt = built_opt.optimizer
    sched = built_opt.scheduler
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[BlankFormFurnitureFlow] params={n_params/1e6:.2f}M | train_pages={n_train} val_pages={n_val} "
        f"| epochs={cfg.epochs} bs={cfg.batch_size} lr={cfg.learning_rate}",
        flush=True,
    )

    val_t_grid = torch.linspace(0.10, 0.92, cfg.val_t_grid_size, device=dev)
    best_val = float("inf")
    best_ep = 0
    best_ema_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        set_optimizer_train_mode(built_opt)
        perm = torch.randperm(n_train, device=dev)
        tr_tot = tr_vel = tr_bce = tr_ovl = 0.0
        n_steps = 0
        for s in range(0, n_train, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            if idx.numel() < 4:
                continue
            mb = train_bank.slice_rows(idx)
            opt.zero_grad(set_to_none=True)
            loss, parts = compute_blank_form_flow_loss(model, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            # Update EMA cleanly
            with torch.no_grad():
                dec = min(cfg.ema_decay, (1.0 + ep * 10.0) / (10.0 + ep * 10.0))
                for p_e, p_m in zip(ema_model.parameters(), model.parameters(), strict=True):
                    p_e.mul_(dec).add_(p_m, alpha=1.0 - dec)
            tr_tot += parts["total"]
            tr_vel += parts["vel"]
            tr_bce += parts["exists_bce"]
            tr_ovl += parts["ovl"]
            n_steps += 1
        if sched is not None:
            sched.step()

        if ep == 1 or ep % 25 == 0 or ep == cfg.epochs:
            ema_model.eval()
            set_optimizer_eval_mode(built_opt)
            val_tot = val_vel = val_bce = val_ovl = 0.0
            with torch.no_grad():
                vgen = torch.Generator(device=dev).manual_seed(cfg.seed + 777)
                for tv in val_t_grid:
                    t_vec = torch.full((n_val,), float(tv.item()), device=dev)
                    _, vp = compute_blank_form_flow_loss(ema_model, val_bank, t_fixed=t_vec, generator=vgen)
                    val_tot += vp["total"]
                    val_vel += vp["vel"]
                    val_bce += vp["exists_bce"]
                    val_ovl += vp["ovl"]
            g_n = len(val_t_grid)
            val_tot /= g_n
            val_vel /= g_n
            val_bce /= g_n
            val_ovl /= g_n
            improved = val_tot < best_val
            if improved:
                best_val = val_tot
                best_ep = ep
                best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                save_blank_form_flow_checkpoint(
                    out_dir / "blank_form_flow_v1.pt",
                    ema_model,
                    ema_state=best_ema_state,
                    metrics={"best_epoch": best_ep, "best_val_total": round(best_val, 5), "val_vel": round(val_vel, 5), "val_bce": round(val_bce, 5)},
                )
            row = {
                "epoch": ep,
                "train_total": round(tr_tot / max(1, n_steps), 5),
                "train_vel": round(tr_vel / max(1, n_steps), 5),
                "val_total": round(val_tot, 5),
                "val_vel": round(val_vel, 5),
                "val_bce": round(val_bce, 5),
                "val_ovl": round(val_ovl, 5),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            history.append(row)
            star = " *" if improved else ""
            print(
                f"  ep {ep:4d}/{cfg.epochs} | tr={row['train_total']:.4f} (vel={row['train_vel']:.4f}) "
                f"| val={val_tot:.4f} (vel={val_vel:.4f} bce={val_bce:.4f} ovl={val_ovl:.5f}) "
                f"| {row['elapsed_sec']:.1f}s{star}",
                flush=True,
            )
            if cfg.early_stop_patience > 0 and (ep - best_ep) >= cfg.early_stop_patience:
                print(f"  [Early stop] No Val improvement for {cfg.early_stop_patience} epochs (best ep={best_ep}).", flush=True)
                break

    if best_ema_state is not None:
        ema_model.load_state_dict(best_ema_state)
    summary = {
        "n_params": n_params,
        "train_pages": n_train,
        "val_pages": n_val,
        "best_epoch": best_ep,
        "best_val_total": round(best_val, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    return ema_model, summary
