"""Stage 2B: `BlockClerkFlow` — Set-to-Set OT-CFM DiT for Coherent Aligned Clerk Blocks.

Given ANY Blank Form (Stage 1A Guillotine leaves + Stage 1B `LeafCaptionBlock[]` + Stage 1B
`MacroStaticBlock[]`), a coherent document-wide `ClerkStylePlan` (Stage 2A), and the exact
set of active shipment `ClerkBlockSpec` demand tokens for a page (`M <= 32` blocks, guaranteeing
`100%` shipment completeness by construction — zero `EOS` dropout / rescue hacks!):

  - Concatenates fixed Blank-Form Context tokens (`K <= 64`: Leaf+Caption boxes + active Macro
    Static furniture boxes) with variable Flowed Clerk Block tokens (`M <= 32`) inside a
    Bidirectional AdaLN-Zero DiT (`8` layers, `d_model=256`, `8` heads, 7-edge pairwise structural
    relation bias).
  - Jointly flows `7-D` continuous geometry `(x1, y1, w, h, font_h, pitch_ratio, n_lines)` +
    discrete `align` (`left / center / right`) for all active Clerk blocks simultaneously.
  - Enforces clean, manual-clerk visual separation directly inside the neural velocity field via
    `t^2`-weighted differentiable losses on the 1-step clean estimate `x1_hat`:
      1. Weighted OT-CFM Velocity MSE (with Minibatch OT pairing across active blocks).
      2. Resolved Box L1 + Generalized IoU (GIoU) loss.
      3. Clerk-to-Clerk Pairwise Non-Overlap loss (with vertical breathing margin).
      4. Clerk-to-Blank-Form-Obstacle Non-Overlap loss (avoiding every active Leaf Caption AND
         every active Macro-Static legal/header/signature block!).
      5. Soft Page-Bounds containment penalty.
  - Supports native Heun ODE sampling with Classifier-Free Guidance AND exact Masked Inpainting.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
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
from document_ocr.synthesis.flow_v6.blank_form_flow_model import (
    PAGE_ARCHETYPE_TO_ID,
    PAGE_ARCHETYPES,
    _box_feat8,
)
from document_ocr.synthesis.flow_v6.clerk_style_planner import (
    TOTAL_STYLE_ONEHOT_DIM,
    encode_clerk_style_onehot,
)
from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    ALIGN_CHOICE_TO_ID,
    ALIGN_CHOICES,
    CELL_LOCKED_CLERK_ROLES,
    CLERK_BLOCK_ROLE_TO_ID,
    CLERK_BLOCK_ROLES,
    CORNER_ID_CLERK_ROLES,
    HOME_REL_MIN_H,
    HOME_REL_MIN_W,
    MACRO_STATIC_ROLE_TO_ID,
    MACRO_STATIC_ROLES,
    MAX_N_LINES_NORM,
    ClerkBlockSpec,
    ClerkStylePlan,
    LeafCaptionBlock,
    MacroStaticBlock,
    box_to_home_rel,
    clamp01,
    denorm_font_h,
    denorm_pitch_ratio,
    home_rel_to_box,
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
    GUILLOTINE_GLOBAL_DIM,
    LEAF_ROLE_INDEX,
    LEAF_ROLES,
    ZONE_TYPE_INDEX,
    ZONE_TYPES,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext

CLERK_BLOCK_CONT_DIM: int = 7  # [x1, y1, w, h, norm_font_h, norm_pitch_ratio, n_lines/24]
CLERK_DEMAND_DIM: int = 6  # [log1p(chars)/6, log1p(max_w)/4, est_l/24, log1p(nsub)/3.5, digit_frac, is_p0]
CLERK_GLOBAL_COND_DIM: int = GLOBAL_COND_DIM + GUILLOTINE_GLOBAL_DIM + TOTAL_STYLE_ONEHOT_DIM  # 30+8+23 = 61
MAX_CTX_TOKENS: int = 72  # up to 55 leaves + 17 active macro blocks
MAX_CLERK_BLOCKS: int = 36
MAX_OBSTACLE_RECTS: int = 72

# 7-Edge Pairwise Structural Relation IDs across `[Context | Clerk]`
REL_CTX_CTX: int = 0
REL_CLERK_CLERK: int = 1
REL_CLERK_SAME_HOME: int = 2
REL_CLERK_SAME_BAND: int = 3
REL_CLERK_OWN_LEAF: int = 4
REL_CLERK_OTHER_LEAF: int = 5
REL_CLERK_MACRO: int = 6
NUM_CLERK_RELS: int = 7

# Role-to-macro-band index for grouping sibling clerk blocks in attention
def _role_band_id(role: str) -> int:
    if role in ("bl_number", "booking_no", "alt_doc_ref", "carrier_name"):
        return 0
    if any(k in role for k in ("shipper", "consignee", "notify", "agent", "consolidator")):
        return 1
    if any(k in role for k in ("vessel", "voyage", "port_", "place_", "transshipment", "service_mode")):
        return 2
    if any(k in role for k in ("goods_", "container_", "cargo_remarks")):
        return 3
    return 4


@dataclass(frozen=True)
class BlockClerkFlowConfig:
    """Hyperparameters for Stage 2B `BlockClerkFlow` Set-to-Set OT-CFM DiT (regularized for ~2.5k pages)."""

    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.15
    time_embed_dim: int = 64
    epochs: int = 600
    batch_size: int = 64
    learning_rate: float = 6.0e-4
    weight_decay: float = 3.0e-3
    cond_drop_prob: float = 0.15
    ctx_jitter_std: float = 0.008
    use_minibatch_ot: bool = True
    box_l1_weight: float = 3.0
    box_giou_weight: float = 1.2
    clerk_overlap_weight: float = 6.0
    obstacle_overlap_weight: float = 4.0
    bounds_weight: float = 2.0
    align_ce_weight: float = 0.4
    ema_decay: float = 0.994
    early_stop_patience: int = 150
    val_t_grid_size: int = 6
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)
    seed: int = 6801


@dataclass
class BlockClerkBatch:
    """Padded tensor batch for Stage 2B `BlockClerkFlow`."""

    # Global conditioning [B, 61]
    global_cond: torch.Tensor
    # Fixed Blank-Form Context tokens [B, K, ...]
    ctx_mask: torch.Tensor  # [B, K] bool
    ctx_is_macro: torch.Tensor  # [B, K] bool
    ctx_role_ids: torch.Tensor  # [B, K] long
    ctx_zone_ids: torch.Tensor  # [B, K] long
    ctx_box_feat: torch.Tensor  # [B, K, 13] float (8-D box + 5-D occupied caption rect [cx1,cy1,cx2,cy2,ex])
    # Flowed Clerk Block tokens [B, M, ...]
    clerk_x1: torch.Tensor  # [B, M, 7] float in [0, 1]
    clerk_mask: torch.Tensor  # [B, M] bool
    clerk_role_ids: torch.Tensor  # [B, M] long
    clerk_arch_ids: torch.Tensor  # [B, M] long
    clerk_home_feat: torch.Tensor  # [B, M, 8] float
    clerk_demand: torch.Tensor  # [B, M, 6] float
    clerk_align_gt: torch.Tensor  # [B, M] long
    # Explicit Blank-Form Obstacle rects [B, O, 4] + mask [B, O] for differentiable non-overlap loss
    obs_rects: torch.Tensor  # [B, O, 4] (x1, y1, x2, y2)
    obs_mask: torch.Tensor  # [B, O] bool
    # Pairwise relation matrix over concatenated `[ctx (K) | clerk (M)]` -> [B, K+M, K+M]
    rel_matrix: torch.Tensor

    def slice_rows(self, indices: torch.Tensor) -> BlockClerkBatch:
        cm = self.ctx_mask[indices]
        km = self.clerk_mask[indices]
        om = self.obs_mask[indices]
        k_eff = int(cm.any(dim=0).nonzero(as_tuple=False).max().item()) + 1 if cm.any() else 1
        m_eff = int(km.any(dim=0).nonzero(as_tuple=False).max().item()) + 1 if km.any() else 1
        o_eff = int(om.any(dim=0).nonzero(as_tuple=False).max().item()) + 1 if om.any() else 1
        k_orig = self.ctx_mask.shape[1]
        # Gather exact `[0..k_eff-1, k_orig..k_orig+m_eff-1]` submatrix from rel_matrix
        keep_idx = torch.cat(
            [
                torch.arange(k_eff, device=indices.device),
                torch.arange(k_orig, k_orig + m_eff, device=indices.device),
            ],
            dim=0,
        )
        rel_sub = self.rel_matrix[indices][:, keep_idx][:, :, keep_idx]
        return BlockClerkBatch(
            global_cond=self.global_cond[indices],
            ctx_mask=cm[:, :k_eff],
            ctx_is_macro=self.ctx_is_macro[indices, :k_eff],
            ctx_role_ids=self.ctx_role_ids[indices, :k_eff],
            ctx_zone_ids=self.ctx_zone_ids[indices, :k_eff],
            ctx_box_feat=self.ctx_box_feat[indices, :k_eff],
            clerk_x1=self.clerk_x1[indices, :m_eff],
            clerk_mask=km[:, :m_eff],
            clerk_role_ids=self.clerk_role_ids[indices, :m_eff],
            clerk_arch_ids=self.clerk_arch_ids[indices, :m_eff],
            clerk_home_feat=self.clerk_home_feat[indices, :m_eff],
            clerk_demand=self.clerk_demand[indices, :m_eff],
            clerk_align_gt=self.clerk_align_gt[indices, :m_eff],
            obs_rects=self.obs_rects[indices, :o_eff],
            obs_mask=om[:, :o_eff],
            rel_matrix=rel_sub,
        )

    def to(self, device: torch.device | str) -> BlockClerkBatch:
        return BlockClerkBatch(
            global_cond=self.global_cond.to(device),
            ctx_mask=self.ctx_mask.to(device),
            ctx_is_macro=self.ctx_is_macro.to(device),
            ctx_role_ids=self.ctx_role_ids.to(device),
            ctx_zone_ids=self.ctx_zone_ids.to(device),
            ctx_box_feat=self.ctx_box_feat.to(device),
            clerk_x1=self.clerk_x1.to(device),
            clerk_mask=self.clerk_mask.to(device),
            clerk_role_ids=self.clerk_role_ids.to(device),
            clerk_arch_ids=self.clerk_arch_ids.to(device),
            clerk_home_feat=self.clerk_home_feat.to(device),
            clerk_demand=self.clerk_demand.to(device),
            clerk_align_gt=self.clerk_align_gt.to(device),
            obs_rects=self.obs_rects.to(device),
            obs_mask=self.obs_mask.to(device),
            rel_matrix=self.rel_matrix.to(device),
        )


def collate_block_clerk_pages(
    items: Sequence[
        tuple[
            StyleContext,
            GuillotinePageRecord,
            Sequence[LeafCaptionBlock],
            Sequence[MacroStaticBlock],
            ClerkStylePlan,
            Sequence[ClerkBlockSpec],
        ]
    ],
) -> BlockClerkBatch:
    """Collate Blank-Form Context + ClerkStylePlan + active ClerkBlockSpecs into a tensor batch."""
    bsz = len(items)
    n_leaf_roles = len(LEAF_ROLES)

    # Compute exact max K, M, O across batch
    k_lens, m_lens, o_lens = [], [], []
    for _, g_pg, lcaps, mblks, _, cblks in items:
        n_lf = sum(1 for nd in g_pg.nodes if nd.node_kind == "leaf")
        n_ma = sum(1 for m in mblks if m.exists)
        n_cap = sum(1 for c in lcaps if c.exists)
        n_ma_obs = sum(1 for m in mblks if m.exists and not m.is_rotated)
        k_lens.append(min(MAX_CTX_TOKENS, n_lf + n_ma))
        m_lens.append(min(MAX_CLERK_BLOCKS, max(1, len(cblks))))
        o_lens.append(min(MAX_OBSTACLE_RECTS, max(1, n_cap + n_ma_obs)))
    k_max = max(1, max(k_lens))
    m_max = max(1, max(m_lens))
    o_max = max(1, max(o_lens))

    gcond = np.zeros((bsz, CLERK_GLOBAL_COND_DIM), dtype=np.float32)
    ctx_mask = np.zeros((bsz, k_max), dtype=bool)
    ctx_is_macro = np.zeros((bsz, k_max), dtype=bool)
    ctx_role_ids = np.zeros((bsz, k_max), dtype=np.int64)
    ctx_zone_ids = np.zeros((bsz, k_max), dtype=np.int64)
    ctx_box_feat = np.zeros((bsz, k_max, 13), dtype=np.float32)

    clerk_x1 = np.zeros((bsz, m_max, CLERK_BLOCK_CONT_DIM), dtype=np.float32)
    clerk_mask = np.zeros((bsz, m_max), dtype=bool)
    clerk_role_ids = np.zeros((bsz, m_max), dtype=np.int64)
    clerk_arch_ids = np.zeros((bsz, m_max), dtype=np.int64)
    clerk_home_feat = np.zeros((bsz, m_max, 8), dtype=np.float32)
    clerk_demand = np.zeros((bsz, m_max, CLERK_DEMAND_DIM), dtype=np.float32)
    clerk_align_gt = np.zeros((bsz, m_max), dtype=np.int64)

    obs_rects = np.zeros((bsz, o_max, 4), dtype=np.float32)
    obs_mask = np.zeros((bsz, o_max), dtype=bool)
    rel_mat = np.zeros((bsz, k_max + m_max, k_max + m_max), dtype=np.int64)

    for bi, (style, g_pg, lcaps, mblks, cstyle, cblks) in enumerate(items):
        gcond[bi] = np.concatenate(
            [
                encode_guillotine_page_condition(style, g_pg),
                g_pg.global_frame.to_vector(),
                encode_clerk_style_onehot(cstyle),
            ],
            axis=0,
        )
        arch_id = PAGE_ARCHETYPE_TO_ID.get(g_pg.page_archetype, 0)
        resolved = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
        cap_by_leaf = {c.leaf_idx: c for c in lcaps}

        # 1. Context tokens: Leaves (+ occupied caption rects) followed by active Macro-Static blocks
        ctx_boxes_xyxy: list[tuple[float, float, float, float]] = []
        k_cur = 0
        o_cur = 0
        for ni, nd in enumerate(g_pg.nodes):
            if nd.node_kind != "leaf" or k_cur >= k_max:
                continue
            lbx = resolved[ni]
            lx1, ly1, lx2, ly2 = lbx
            lw, lh = max(0.01, lx2 - lx1), max(0.008, ly2 - ly1)
            cap = cap_by_leaf.get(ni)
            if cap is not None and cap.exists:
                cx1 = lx1 + cap.dx_rel * lw
                cy1 = ly1 + cap.dy_rel * lh
                cw = max(0.02, min(lx2 - cx1, cap.w_rel * lw))
                ch = min(lh * 0.50, cap.font_h * (1.0 + max(0, cap.n_lines - 1) * cap.pitch_ratio))
                cap_rect = [cx1, cy1, min(1.0, cx1 + cw), min(1.0, cy1 + ch), 1.0]
                if o_cur < o_max:
                    obs_rects[bi, o_cur] = cap_rect[:4]
                    obs_mask[bi, o_cur] = True
                    o_cur += 1
            else:
                cap_rect = [0.0, 0.0, 0.0, 0.0, 0.0]

            ctx_mask[bi, k_cur] = True
            ctx_is_macro[bi, k_cur] = False
            ctx_role_ids[bi, k_cur] = LEAF_ROLE_INDEX.get(nd.leaf_role, 0)
            ctx_zone_ids[bi, k_cur] = ZONE_TYPE_INDEX.get(nd.zone_type, 0)
            ctx_box_feat[bi, k_cur] = _box_feat8(lbx) + cap_rect
            ctx_boxes_xyxy.append(lbx)
            k_cur += 1

        n_ctx_leaves = k_cur
        for mb in mblks:
            if not mb.exists or k_cur >= k_max:
                continue
            mbx = mb.box_xyxy()
            ctx_mask[bi, k_cur] = True
            ctx_is_macro[bi, k_cur] = True
            ctx_role_ids[bi, k_cur] = n_leaf_roles + MACRO_STATIC_ROLE_TO_ID.get(mb.role, 0)
            ctx_zone_ids[bi, k_cur] = 0
            ctx_box_feat[bi, k_cur] = [*_box_feat8(mbx), mbx[0], mbx[1], mbx[2], mbx[3], 1.0]
            ctx_boxes_xyxy.append(mbx)
            k_cur += 1
            if not mb.is_rotated and o_cur < o_max:
                obs_rects[bi, o_cur] = [mbx[0], mbx[1], mbx[2], mbx[3]]
                obs_mask[bi, o_cur] = True
                o_cur += 1

        # 2. Flowed Clerk Block tokens
        blks_cur = list(cblks)[:m_max]
        is_p0_f = 1.0 if g_pg.page_index == 0 else 0.0
        for mi, blk in enumerate(blks_cur):
            clerk_mask[bi, mi] = True
            clerk_role_ids[bi, mi] = CLERK_BLOCK_ROLE_TO_ID.get(blk.role, 0)
            clerk_arch_ids[bi, mi] = arch_id
            clerk_home_feat[bi, mi] = _box_feat8(blk.home_box)
            clerk_demand[bi, mi] = [
                min(1.0, math.log1p(max(0, blk.total_chars)) / 6.5),
                min(1.0, math.log1p(max(0, blk.max_word_chars)) / 4.0),
                min(1.0, float(blk.est_lines_8pt) / MAX_N_LINES_NORM),
                min(1.0, math.log1p(max(0, blk.n_subitems)) / 3.5),
                clamp01(blk.digit_frac),
                is_p0_f,
            ]
            clerk_align_gt[bi, mi] = ALIGN_CHOICE_TO_ID.get(blk.align, 0)
            ux, uy, uw, uh = box_to_home_rel(blk.x1, blk.y1, blk.w, blk.h, blk.home_box)
            clerk_x1[bi, mi] = [
                ux,
                uy,
                uw,
                uh,
                norm_font_h(blk.font_h),
                norm_pitch_ratio(blk.pitch_ratio),
                clamp01(float(blk.n_lines) / MAX_N_LINES_NORM),
            ]

        # 3. Pairwise 7-edge structural relation matrix across `[0..k_cur-1 | k_max..k_max+m_cur-1]`
        m_cur = len(blks_cur)
        for mi in range(m_cur):
            ci_t = k_max + mi
            hb = blks_cur[mi].home_box
            band_i = _role_band_id(blks_cur[mi].role)
            # Clerk <-> Context relations
            for ki in range(k_cur):
                if ki >= n_ctx_leaves:
                    r_id = REL_CLERK_MACRO
                else:
                    lb = ctx_boxes_xyxy[ki]
                    # Check if this leaf matches or lies inside the block's soft home box
                    same_l = abs(lb[0] - hb[0]) + abs(lb[1] - hb[1]) + abs(lb[2] - hb[2]) + abs(lb[3] - hb[3]) <= 0.04
                    r_id = REL_CLERK_OWN_LEAF if same_l else REL_CLERK_OTHER_LEAF
                rel_mat[bi, ci_t, ki] = r_id
                rel_mat[bi, ki, ci_t] = r_id
            # Clerk <-> Clerk relations
            for mj in range(m_cur):
                cj_t = k_max + mj
                if mi == mj:
                    rel_mat[bi, ci_t, cj_t] = REL_CLERK_SAME_HOME
                else:
                    hb_j = blks_cur[mj].home_box
                    same_h = abs(hb[0] - hb_j[0]) + abs(hb[1] - hb_j[1]) + abs(hb[2] - hb_j[2]) + abs(hb[3] - hb_j[3]) <= 0.03
                    if same_h:
                        rel_mat[bi, ci_t, cj_t] = REL_CLERK_SAME_HOME
                    elif band_i == _role_band_id(blks_cur[mj].role):
                        rel_mat[bi, ci_t, cj_t] = REL_CLERK_SAME_BAND
                    else:
                        rel_mat[bi, ci_t, cj_t] = REL_CLERK_CLERK

    return BlockClerkBatch(
        global_cond=torch.from_numpy(gcond),
        ctx_mask=torch.from_numpy(ctx_mask),
        ctx_is_macro=torch.from_numpy(ctx_is_macro),
        ctx_role_ids=torch.from_numpy(ctx_role_ids),
        ctx_zone_ids=torch.from_numpy(ctx_zone_ids),
        ctx_box_feat=torch.from_numpy(ctx_box_feat),
        clerk_x1=torch.from_numpy(clerk_x1),
        clerk_mask=torch.from_numpy(clerk_mask),
        clerk_role_ids=torch.from_numpy(clerk_role_ids),
        clerk_arch_ids=torch.from_numpy(clerk_arch_ids),
        clerk_home_feat=torch.from_numpy(clerk_home_feat),
        clerk_demand=torch.from_numpy(clerk_demand),
        clerk_align_gt=torch.from_numpy(clerk_align_gt),
        obs_rects=torch.from_numpy(obs_rects),
        obs_mask=torch.from_numpy(obs_mask),
        rel_matrix=torch.from_numpy(rel_mat),
    )


class BlockClerkFlow(nn.Module):
    """Set-to-Set Bidirectional AdaLN-Zero OT-CFM DiT placing all Clerk blocks jointly on a Blank Form."""

    def __init__(self, cfg: BlockClerkFlowConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.time_emb = _SinusoidalTimeEmbedding(cfg.time_embed_dim)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.time_embed_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.global_cond_proj = nn.Sequential(nn.Linear(CLERK_GLOBAL_COND_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.null_cond = nn.Parameter(torch.zeros(d))

        # Blank-Form Context token encoders
        self.token_group_emb = nn.Embedding(2, d)  # 0=Blank-Form context, 1=Clerk block
        self.ctx_is_macro_emb = nn.Embedding(2, d)
        self.ctx_role_emb = nn.Embedding(len(LEAF_ROLES) + len(MACRO_STATIC_ROLES), d)
        self.ctx_zone_emb = nn.Embedding(len(ZONE_TYPES), d)
        self.ctx_box_proj = nn.Sequential(nn.Linear(13, d), nn.SiLU(), nn.Linear(d, d))

        # Flowed Clerk Block token encoders
        self.clerk_x_proj = nn.Linear(CLERK_BLOCK_CONT_DIM, d)
        self.clerk_role_emb = nn.Embedding(len(CLERK_BLOCK_ROLES), d)
        self.clerk_arch_emb = nn.Embedding(len(PAGE_ARCHETYPES), d)
        self.clerk_home_proj = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d))
        self.clerk_demand_proj = nn.Sequential(nn.Linear(CLERK_DEMAND_DIM, d), nn.SiLU(), nn.Linear(d, d))

        self.rel_bias = nn.Embedding(NUM_CLERK_RELS, cfg.n_heads)
        self.blocks = nn.ModuleList(
            [_MaskedAdaLNDiTBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)

        self.vel_head = nn.Linear(d, CLERK_BLOCK_CONT_DIM)
        self.align_head = nn.Linear(d, len(ALIGN_CHOICES))

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        batch: BlockClerkBatch,
        *,
        cond_drop_mask: torch.Tensor | None = None,
        ctx_box_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict `(v_pred [B, M, 7], align_logits [B, M, 3])` for every active Clerk block."""
        bsz, k_len = batch.ctx_mask.shape
        m_len = batch.clerk_mask.shape[1]
        dev = x_t.device

        c_glob = self.global_cond_proj(batch.global_cond)
        if cond_drop_mask is not None:
            c_glob = torch.where(cond_drop_mask[:, None], self.null_cond[None, :], c_glob)
        cond_emb = self.time_mlp(self.time_emb(t)) + c_glob

        ctx_feat = batch.ctx_box_feat if ctx_box_override is None else ctx_box_override
        h_ctx = (
            self.token_group_emb(torch.zeros((bsz, k_len), device=dev, dtype=torch.long))
            + self.ctx_is_macro_emb(batch.ctx_is_macro.long())
            + self.ctx_role_emb(batch.ctx_role_ids)
            + self.ctx_zone_emb(batch.ctx_zone_ids)
            + self.ctx_box_proj(ctx_feat)
        )
        h_clk = (
            self.token_group_emb(torch.ones((bsz, m_len), device=dev, dtype=torch.long))
            + self.clerk_x_proj(x_t)
            + self.clerk_role_emb(batch.clerk_role_ids)
            + self.clerk_arch_emb(batch.clerk_arch_ids)
            + self.clerk_home_proj(batch.clerk_home_feat)
            + self.clerk_demand_proj(batch.clerk_demand)
        )

        h = torch.cat([h_ctx, h_clk], dim=1)  # [B, K+M, D]
        full_mask = torch.cat([batch.ctx_mask, batch.clerk_mask], dim=1)  # [B, K+M]
        bias = self.rel_bias(batch.rel_matrix).permute(0, 3, 1, 2)  # [B, H, K+M, K+M]
        bias = bias.masked_fill((~full_mask)[:, None, None, :], -1e9)

        for blk in self.blocks:
            h = blk(h, cond_emb, bias, full_mask)

        shift_f, scale_f = self.final_ada(cond_emb).chunk(2, dim=-1)
        h_clk_out = h[:, k_len:]
        h_clk_out = self.final_norm(h_clk_out) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
        h_clk_out = h_clk_out * batch.clerk_mask[:, :, None].to(h_clk_out.dtype)

        return self.vel_head(h_clk_out), self.align_head(h_clk_out)


def _home_rel_to_page_xywh_tensor(u_xywh: torch.Tensor, home_feat: torch.Tensor) -> torch.Tensor:
    """Differentiably map home-box-relative `[ux, uy, uw, uh]` in `[0, 1]` -> page-space `[x1, y1, w, h]`."""
    hx1 = home_feat[..., 0]
    hy1 = home_feat[..., 1]
    hw = home_feat[..., 4].clamp(min=HOME_REL_MIN_W)
    hh = home_feat[..., 5].clamp(min=HOME_REL_MIN_H)
    px1 = hx1 + (u_xywh[..., 0] * 2.0 - 0.5) * hw
    py1 = hy1 + (u_xywh[..., 1] * 2.0 - 0.5) * hh
    pw = (u_xywh[..., 2] * 2.0 * hw).clamp(min=0.012)
    ph = (u_xywh[..., 3] * 2.0 * hh).clamp(min=0.006)
    return torch.stack([px1, py1, pw, ph], dim=-1)


def _giou_loss_xywh(pred_xywh: torch.Tensor, gt_xywh: torch.Tensor, mask_w: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Generalized IoU loss on `[x1, y1, w, h]` boxes."""
    px1, py1 = pred_xywh[..., 0].clamp(0.0, 0.99), pred_xywh[..., 1].clamp(0.0, 0.99)
    px2 = (px1 + pred_xywh[..., 2].clamp(min=0.005)).clamp(0.0, 1.0)
    py2 = (py1 + pred_xywh[..., 3].clamp(min=0.004)).clamp(0.0, 1.0)
    gx1, gy1 = gt_xywh[..., 0], gt_xywh[..., 1]
    gx2 = (gx1 + gt_xywh[..., 2].clamp(min=0.005)).clamp(0.0, 1.0)
    gy2 = (gy1 + gt_xywh[..., 3].clamp(min=0.004)).clamp(0.0, 1.0)

    ix1, iy1 = torch.maximum(px1, gx1), torch.maximum(py1, gy1)
    ix2, iy2 = torch.minimum(px2, gx2), torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    area_p = (px2 - px1).clamp(min=1e-6) * (py2 - py1).clamp(min=1e-6)
    area_g = (gx2 - gx1).clamp(min=1e-6) * (gy2 - gy1).clamp(min=1e-6)
    union = (area_p + area_g - inter).clamp(min=1e-6)
    iou = inter / union

    cx1, cy1 = torch.minimum(px1, gx1), torch.minimum(py1, gy1)
    cx2, cy2 = torch.maximum(px2, gx2), torch.maximum(py2, gy2)
    c_area = ((cx2 - cx1).clamp(min=1e-6) * (cy2 - cy1).clamp(min=1e-6)).clamp(min=1e-6)
    giou = iou - (c_area - union) / c_area
    return ((1.0 - giou) * mask_w).sum() / mask_w.sum().clamp(min=1.0)


def compute_block_clerk_flow_loss(
    model: BlockClerkFlow,
    batch: BlockClerkBatch,
    *,
    t_fixed: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute OT-CFM velocity + Resolved Box L1/GIoU + Clerk-Clerk & Clerk-Obstacle Non-Overlap losses."""
    cfg = model.cfg
    bsz, m_len, dim = batch.clerk_x1.shape
    dev = batch.clerk_x1.device

    if t_fixed is not None:
        t = t_fixed
    else:
        u = torch.randn((bsz,), device=dev, generator=generator) * 0.85
        t = torch.sigmoid(u).clamp(1e-3, 1.0 - 1e-3)

    x0 = torch.randn((bsz, m_len, dim), device=dev, generator=generator)
    if cfg.use_minibatch_ot and model.training and bsz >= 4:
        with torch.no_grad():
            mf = batch.clerk_mask.to(x0.dtype)[:, :, None]
            a_f = (x0 * mf).reshape(bsz, -1)
            b_f = (batch.clerk_x1 * mf).reshape(bsz, -1)
            cost = torch.cdist(a_f, b_f, p=2).pow(2).cpu().numpy()
            _, col_ind = linear_sum_assignment(cost)
            inv_perm = np.argsort(col_ind)
            x0 = x0[torch.from_numpy(inv_perm).to(dev)]

    x_t = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * batch.clerk_x1
    v_target = batch.clerk_x1 - x0

    cond_drop = None
    ctx_feat_use = None
    if model.training:
        if cfg.cond_drop_prob > 0.0:
            cond_drop = torch.rand((bsz,), device=dev, generator=generator) < cfg.cond_drop_prob
        if cfg.ctx_jitter_std > 0.0:
            # Tiny coordinate jitter on Blank-Form context bridges real GT forms -> Flow v6.1+1B forms!
            jit = torch.randn_like(batch.ctx_box_feat) * cfg.ctx_jitter_std
            jit[:, :, 12] = 0.0  # never jitter binary caption-exists flag
            ctx_feat_use = (batch.ctx_box_feat + jit).clamp(0.0, 1.0)

    v_pred, align_logits = model(x_t, t, batch, cond_drop_mask=cond_drop, ctx_box_override=ctx_feat_use)

    # 1. Weighted OT-CFM Velocity MSE (extra precision on x1, y1, w, h)
    ch_w = torch.tensor([1.8, 1.8, 1.4, 1.4, 1.2, 1.0, 1.0], device=dev, dtype=v_pred.dtype)[None, None, :]
    m_f = batch.clerk_mask.to(v_pred.dtype)
    vel_loss = ((v_pred - v_target).pow(2) * ch_w * m_f[:, :, None]).sum() / (ch_w * m_f[:, :, None]).sum().clamp(min=1.0)

    # 2. Clean 1-step estimate `x1_hat` -> exact page-space `[x1, y1, w, h]` physical losses (t^2-weighted!)
    t2 = t.pow(2)
    mw_t2 = m_f * t2[:, None]
    x1_hat = x_t + (1.0 - t[:, None, None]) * v_pred

    pred_page = _home_rel_to_page_xywh_tensor(x1_hat[:, :, :4], batch.clerk_home_feat)
    gt_page = _home_rel_to_page_xywh_tensor(batch.clerk_x1[:, :, :4], batch.clerk_home_feat)

    box_l1 = (F.smooth_l1_loss(pred_page, gt_page, beta=0.015, reduction="none").mean(dim=-1) * mw_t2).sum() / mw_t2.sum().clamp(min=1.0)
    box_giou = _giou_loss_xywh(pred_page, gt_page, mw_t2)

    # 3. Differentiable Clerk-to-Clerk Non-Overlap (with 0.003 vertical breathing pad)
    px1 = pred_page[:, :, 0].clamp(0.0, 0.99)
    py1 = pred_page[:, :, 1].clamp(0.0, 0.99)
    px2 = (px1 + pred_page[:, :, 2]).clamp(0.0, 1.0)
    py2 = (py1 + pred_page[:, :, 3]).clamp(0.0, 1.0)

    ix1 = torch.maximum(px1[:, :, None], px1[:, None, :])
    iy1 = torch.maximum(py1[:, :, None] - 0.0015, py1[:, None, :] - 0.0015)
    ix2 = torch.minimum(px2[:, :, None], px2[:, None, :])
    iy2 = torch.minimum(py2[:, :, None] + 0.0015, py2[:, None, :] + 0.0015)
    c_inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    eye = torch.eye(m_len, device=dev, dtype=torch.bool)[None, :, :]
    c_pairs = batch.clerk_mask[:, :, None] & batch.clerk_mask[:, None, :] & (~eye)
    clerk_ovl = (c_inter * c_pairs.to(c_inter.dtype) * t2[:, None, None]).sum() / c_pairs.to(c_inter.dtype).sum().clamp(min=1.0)

    # 4. Differentiable Clerk-to-Blank-Form-Obstacle Non-Overlap (Leaf Captions + Macro Legal/Headers!)
    ox1 = batch.obs_rects[:, :, 0]
    oy1 = batch.obs_rects[:, :, 1]
    ox2 = batch.obs_rects[:, :, 2]
    oy2 = batch.obs_rects[:, :, 3]
    o_ix1 = torch.maximum(px1[:, :, None], ox1[:, None, :])
    o_iy1 = torch.maximum(py1[:, :, None], oy1[:, None, :])
    o_ix2 = torch.minimum(px2[:, :, None], ox2[:, None, :])
    o_iy2 = torch.minimum(py2[:, :, None], oy2[:, None, :])
    o_inter = (o_ix2 - o_ix1).clamp(min=0.0) * (o_iy2 - o_iy1).clamp(min=0.0)
    o_pairs = batch.clerk_mask[:, :, None] & batch.obs_mask[:, None, :]
    obs_ovl = (o_inter * o_pairs.to(o_inter.dtype) * t2[:, None, None]).sum() / o_pairs.to(o_inter.dtype).sum().clamp(min=1.0)

    # 5. Soft Global-Frame Bounds Containment (uses exact page frame [fx1, fy1, fx2, fy2] from global_cond[:, 31:35]!)
    fx1 = batch.global_cond[:, 31:32]
    fy1 = batch.global_cond[:, 32:33]
    fx2 = batch.global_cond[:, 33:34]
    fy2 = batch.global_cond[:, 34:35]
    ov_r = F.relu(pred_page[:, :, 0] + pred_page[:, :, 2] - (fx2 - 0.002)) + F.relu(pred_page[:, :, 1] + pred_page[:, :, 3] - (fy2 + 0.005))
    ov_l = F.relu((fx1 + 0.002) - pred_page[:, :, 0]) + F.relu((fy1 - 0.005) - pred_page[:, :, 1])
    bounds_pen = ((ov_r + ov_l) * mw_t2).sum() / mw_t2.sum().clamp(min=1.0)

    align_ce_raw = F.cross_entropy(align_logits.transpose(1, 2), batch.clerk_align_gt, reduction="none")
    align_ce = (align_ce_raw * mw_t2).sum() / mw_t2.sum().clamp(min=1.0)

    total = (
        vel_loss
        + cfg.box_l1_weight * box_l1
        + cfg.box_giou_weight * box_giou
        + cfg.clerk_overlap_weight * clerk_ovl
        + cfg.obstacle_overlap_weight * obs_ovl
        + cfg.bounds_weight * bounds_pen
        + cfg.align_ce_weight * align_ce
    )
    return total, {
        "total": float(total.item()),
        "vel": float(vel_loss.item()),
        "l1": float(box_l1.item()),
        "giou": float(box_giou.item()),
        "c_ovl": float(clerk_ovl.item()),
        "o_ovl": float(obs_ovl.item()),
        "align": float(align_ce.item()),
    }


@torch.no_grad()
def sample_block_clerk_heun(
    model: BlockClerkFlow,
    items: Sequence[
        tuple[
            StyleContext,
            GuillotinePageRecord,
            Sequence[LeafCaptionBlock],
            Sequence[MacroStaticBlock],
            ClerkStylePlan,
            Sequence[ClerkBlockSpec],
        ]
    ],
    *,
    n_steps: int = 40,
    cfg_scale: float = 1.20,
    seed: int = 42,
    pin_x1: torch.Tensor | None = None,
    pin_mask: torch.Tensor | None = None,
) -> list[list[ClerkBlockSpec]]:
    """Sample complete placed `ClerkBlockSpec[]` for every page via Heun ODE (`100%` completeness!)."""
    dev = next(model.parameters()).device
    batch = collate_block_clerk_pages(items).to(dev)
    bsz, m_len, dim = batch.clerk_x1.shape
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    x = torch.randn((bsz, m_len, dim), device=dev, generator=gen)
    x0_fixed = x.clone()

    def _velocity(x_cur: torch.Tensor, t_val: float) -> tuple[torch.Tensor, torch.Tensor]:
        t_vec = torch.full((bsz,), t_val, device=dev, dtype=x_cur.dtype)
        v_c, al_l = model(x_cur, t_vec, batch, cond_drop_mask=None)
        if abs(cfg_scale - 1.0) > 1e-4:
            drop_all = torch.ones((bsz,), device=dev, dtype=torch.bool)
            v_u, _ = model(x_cur, t_vec, batch, cond_drop_mask=drop_all)
            v_c = v_u + cfg_scale * (v_c - v_u)
        return v_c, al_l

    ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)
    for si in range(n_steps):
        t0_f = float(ts[si].item())
        t1_f = float(ts[si + 1].item())
        dt = t1_f - t0_f
        if pin_x1 is not None and pin_mask is not None:
            x_pin = (1.0 - t0_f) * x0_fixed + t0_f * pin_x1
            x = torch.where(pin_mask[:, :, None], x_pin, x)
        v1, _ = _velocity(x, t0_f)
        x_eu = x + dt * v1
        v2, _ = _velocity(x_eu, t1_f)
        x = x + 0.5 * dt * (v1 + v2)

    if pin_x1 is not None and pin_mask is not None:
        x = torch.where(pin_mask[:, :, None], pin_x1, x)
    _, al_logits = _velocity(x, 1.0)

    x_np = x.clamp(0.0, 1.0).cpu().numpy()
    al_ids = al_logits.argmax(dim=-1).cpu().numpy()

    out_all: list[list[ClerkBlockSpec]] = []
    for bi, (_, g_pg, _, _, _, demand_blks) in enumerate(items):
        gf = g_pg.global_frame
        fx1_min = max(0.018, float(gf.frame_x1) + 0.004)
        fx2_max = min(0.985, float(gf.frame_x2) - 0.004)
        placed: list[ClerkBlockSpec] = []
        for mi, d_blk in enumerate(list(demand_blks)[:m_len]):
            v = x_np[bi, mi]
            hx1, hy1, hx2, hy2 = d_blk.home_box
            hw = max(0.04, hx2 - hx1)
            hh = max(0.02, hy2 - hy1)
            rx1, ry1, rw, rh = home_rel_to_box(float(v[0]), float(v[1]), float(v[2]), float(v[3]), d_blk.home_box)
            # Keep strictly cell-locked roles inside their own Stage 1A leaf cell (zero cross-divider leaks!)
            is_specific_leaf = hw < 0.78 and hh < 0.72
            if d_blk.role in CELL_LOCKED_CLERK_ROLES and is_specific_leaf:
                bx1 = max(fx1_min, max(hx1 + 0.003, min(hx2 - min(0.055, hw * 0.55), rx1)))
                by1 = max(0.012, max(hy1 + 0.003, min(hy2 - min(0.016, hh * 0.45), ry1)))
                bw = max(0.035, min(hx2 - bx1 - 0.004, max(rw, (hx2 - bx1 - 0.006) * 0.72)))
                bh = max(0.009, min(0.985 - by1, max(rh, min(hh * 0.85, 0.024))))
            elif d_blk.role in CORNER_ID_CLERK_ROLES and is_specific_leaf:
                bx1 = max(hx1 + 0.48 * hw, min(hx2 - 0.05, rx1))
                by1 = max(hy1 + 0.004, min(hy2 - 0.016, ry1))
                bw = max(0.045, min(hx2 - bx1 - 0.004, max(rw, 0.10)))
                bh = max(0.009, min(hy2 - by1, rh))
            else:
                bx1 = max(fx1_min, min(fx2_max - 0.03, rx1))
                by1 = max(0.012, min(0.96, ry1))
                bw = max(0.030, min(fx2_max - bx1, rw))
                bh = max(0.008, min(0.985 - by1, rh))
            fh = max(0.0065, min(0.020, denorm_font_h(float(v[4]))))
            pr = denorm_pitch_ratio(float(v[5]))
            nl = max(1, min(24, round(float(v[6]) * MAX_N_LINES_NORM)))
            placed.append(
                replace(
                    d_blk,
                    x1=bx1,
                    y1=by1,
                    w=bw,
                    h=bh,
                    font_h=fh,
                    pitch_ratio=pr,
                    n_lines=nl,
                    align=ALIGN_CHOICES[int(al_ids[bi, mi])],
                )
            )
        out_all.append(placed)
    return out_all


def save_block_clerk_flow_checkpoint(
    path: Path,
    model: BlockClerkFlow,
    *,
    ema_state: dict[str, torch.Tensor] | None = None,
    metrics: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "block_clerk_flow_v1",
            "config": asdict(model.cfg),
            "state_dict": ema_state if ema_state is not None else model.state_dict(),
            "raw_state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        path,
    )


def load_block_clerk_flow_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> BlockClerkFlow:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg_d = dict(ck["config"])
    opt_d = cfg_d.pop("optimizer", None)
    opt_cfg = FlowOptimizerConfig(**opt_d) if isinstance(opt_d, dict) else FlowOptimizerConfig()
    cfg = BlockClerkFlowConfig(**cfg_d, optimizer=opt_cfg)
    model = BlockClerkFlow(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def train_block_clerk_flow(
    train_items: Sequence[
        tuple[StyleContext, GuillotinePageRecord, Sequence[LeafCaptionBlock], Sequence[MacroStaticBlock], ClerkStylePlan, Sequence[ClerkBlockSpec]]
    ],
    val_items: Sequence[
        tuple[StyleContext, GuillotinePageRecord, Sequence[LeafCaptionBlock], Sequence[MacroStaticBlock], ClerkStylePlan, Sequence[ClerkBlockSpec]]
    ],
    *,
    cfg: BlockClerkFlowConfig,
    out_dir: Path,
    device: torch.device | str = "cuda",
) -> tuple[BlockClerkFlow, dict[str, Any]]:
    """Train Stage 2B `BlockClerkFlow` with EMA, Val-grid selection, and zero undercooking."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Filter pages with >= 1 active Clerk block (legal-only pages have 0 Clerk blocks)
    tr_clean = [it for it in train_items if len(it[5]) >= 1]
    va_clean = [it for it in val_items if len(it[5]) >= 1]

    model = BlockClerkFlow(cfg).to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    train_bank = collate_block_clerk_pages(tr_clean).to(dev)
    val_bank = collate_block_clerk_pages(va_clean).to(dev)
    n_train = train_bank.clerk_x1.shape[0]
    n_val = val_bank.clerk_x1.shape[0]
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
        f"[BlockClerkFlow] params={n_params/1e6:.2f}M | train_pages={n_train} val_pages={n_val} "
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
        tr_tot = tr_vel = tr_l1 = tr_covl = tr_oovl = 0.0
        n_st = 0
        for s in range(0, n_train, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            if idx.numel() < 4:
                continue
            mb = train_bank.slice_rows(idx)
            opt.zero_grad(set_to_none=True)
            loss, parts = compute_block_clerk_flow_loss(model, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            with torch.no_grad():
                dec = min(cfg.ema_decay, (1.0 + ep * 10.0) / (10.0 + ep * 10.0))
                for p_e, p_m in zip(ema_model.parameters(), model.parameters(), strict=True):
                    p_e.mul_(dec).add_(p_m, alpha=1.0 - dec)
            tr_tot += parts["total"]
            tr_vel += parts["vel"]
            tr_l1 += parts["l1"]
            tr_covl += parts["c_ovl"]
            tr_oovl += parts["o_ovl"]
            n_st += 1
        if sched is not None:
            sched.step()

        if ep == 1 or ep % 25 == 0 or ep == cfg.epochs:
            ema_model.eval()
            set_optimizer_eval_mode(built_opt)
            v_tot = v_vel = v_l1 = v_covl = v_oovl = 0.0
            with torch.no_grad():
                vgen = torch.Generator(device=dev).manual_seed(cfg.seed + 777)
                for tv in val_t_grid:
                    t_vec = torch.full((n_val,), float(tv.item()), device=dev)
                    _, vp = compute_block_clerk_flow_loss(ema_model, val_bank, t_fixed=t_vec, generator=vgen)
                    v_tot += vp["total"]
                    v_vel += vp["vel"]
                    v_l1 += vp["l1"]
                    v_covl += vp["c_ovl"]
                    v_oovl += vp["o_ovl"]
            gn = len(val_t_grid)
            v_tot /= gn
            v_vel /= gn
            v_l1 /= gn
            v_covl /= gn
            v_oovl /= gn
            improved = v_tot < best_val
            if improved:
                best_val = v_tot
                best_ep = ep
                best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                save_block_clerk_flow_checkpoint(
                    out_dir / "block_clerk_flow_v1.pt",
                    ema_model,
                    ema_state=best_ema_state,
                    metrics={
                        "best_epoch": best_ep,
                        "best_val_total": round(best_val, 5),
                        "val_vel": round(v_vel, 5),
                        "val_l1": round(v_l1, 5),
                        "val_c_ovl": round(v_covl, 6),
                        "val_o_ovl": round(v_oovl, 6),
                    },
                )
            row = {
                "epoch": ep,
                "train_total": round(tr_tot / max(1, n_st), 5),
                "train_vel": round(tr_vel / max(1, n_st), 5),
                "val_total": round(v_tot, 5),
                "val_vel": round(v_vel, 5),
                "val_l1": round(v_l1, 5),
                "val_c_ovl": round(v_covl, 6),
                "val_o_ovl": round(v_oovl, 6),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            history.append(row)
            star = " *" if improved else ""
            print(
                f"  [BlockClerk] ep {ep:4d}/{cfg.epochs} | tr={row['train_total']:.4f} (vel={row['train_vel']:.4f}) "
                f"| val={v_tot:.4f} (vel={v_vel:.4f} l1={v_l1:.4f} covl={v_covl:.5f} oovl={v_oovl:.5f}) "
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
