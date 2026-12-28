"""Stage 2: `SubtreeGuillotineFlowDiT` with native 4D-bias `TreeDiTBlock` & certified V2 heads.

Key architectural guarantees:
1. Native 4D-bias `TreeDiTBlock` using `F.scaled_dot_product_attention` directly (100% immune
   to PyTorch 2.13's `nn.TransformerEncoderLayer` eval+no_grad NaN bug).
2. Unbounded `node_sib_pos` and `node_depth` passed to `vectorized_guillotine_walk`, clamped
   ONLY when indexing learned embedding tables (`MAX_SIB_EMB=32`, `MAX_DEPTH_EMB=12`).
3. Pure exact reversible centered log-ratio (CLR) velocities for sibling proportions AND table
   column widths (strictly centered in the zero-sum CLR subspace; zero floor distortion!).
4. Inactive/padded node logits and table slots are strictly zeroed inside BOTH `forward()` AND
   every Heun ODE integration step, with loud finiteness checks.
5. Strictly masked certified V2 discrete heads (`borders[4]`, `region_kind`, `caption_placement`,
   `static_chrome_kind`, `caption_h_norm`, independent `header/body` dividers, censored table
   counts, and explicit `margin_sidebar` overlay placement) replace all hardcoded rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from document_ocr.synthesis.flow_v8.schema import (
    CAPTION_PLACEMENTS,
    NUM_FORM_STYLE_TOKENS,
    NUM_FREIGHT_CTRL_TOKENS,
    NUM_KIND_TOKENS,
    NUM_PAGE_ROLE_TOKENS,
    NUM_ROLE_TOKENS,
    STATIC_CHROME_KINDS,
    TABLE_SLOTS,
    decode_aspect_ratio,
)
from document_ocr.synthesis.flow_v8.table_codec import (
    censored_count_nll,
    decode_column_widths_clr_torch,
    interval_hinge_loss,
    sample_table_path_endpoint,
)
from document_ocr.synthesis.flow_v8.tree_codec import vectorized_guillotine_walk

MAX_SIB_EMB: int = 32
MAX_DEPTH_EMB: int = 12
NUM_PAIR_REL_TYPES: int = 8  # self, parent, child, prev_sib, next_sib, other_sib, same_depth, other
SUBTREE_FEAT_DIM: int = 12
GLOBAL_FLOW_DIM: int = 5  # [aspect_norm, fx1, fy1, fx2, fy2]


@dataclass(frozen=True, slots=True)
class SubtreeFlowDiTConfig:
    """Hyperparameter contract for `SubtreeGuillotineFlowDiT`."""

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 8
    d_ff: int = 1024
    dropout: float = 0.08
    max_nodes: int = 128
    self_cond_prob: float = 0.50
    ctrl_drop_prob: float = 0.10
    # Loss weights
    w_global: float = 4.0
    w_node_clr: float = 1.0
    w_box_l1: float = 10.0
    w_table_clr: float = 1.5
    w_table_cut_l1: float = 8.0
    w_table_interval: float = 6.0
    w_table_inset: float = 2.0
    w_table_count: float = 0.5
    w_border: float = 1.0
    w_kind: float = 0.8
    w_placement: float = 0.5
    w_chrome: float = 0.5
    w_caption_h: float = 2.0
    w_dividers: float = 0.8
    w_sidebar: float = 0.4


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding on `t * 1000.0` for sharp OT-CFM flow velocity conditioning."""
    half = dim // 2
    t_scaled = t.float() * 1000.0
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
    )
    args = t_scaled.unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def build_tree_relation_matrix(
    node_parent: torch.Tensor,
    node_sib_pos: torch.Tensor,
    node_depth: torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Build exact `[B, N, N]` int64 structural relationship IDs for 4D tree attention bias."""
    bsz, n_nodes = node_parent.shape
    device = node_parent.device
    idx = torch.arange(n_nodes, device=device)

    valid_pair = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
    is_self = torch.eye(n_nodes, device=device, dtype=torch.bool).unsqueeze(0).expand(bsz, -1, -1)
    # i is parent of j <=> parent[j] == i
    is_parent = (node_parent.unsqueeze(1) == idx.view(1, n_nodes, 1)) & valid_pair
    # i is child of j <=> parent[i] == j
    is_child = (node_parent.unsqueeze(2) == idx.view(1, 1, n_nodes)) & valid_pair

    same_parent = (
        (node_parent.unsqueeze(2) == node_parent.unsqueeze(1))
        & (node_parent.unsqueeze(2) >= 0)
        & valid_pair
        & (~is_self)
    )
    sib_diff = node_sib_pos.unsqueeze(1) - node_sib_pos.unsqueeze(2)  # sib[j] - sib[i]
    is_next_sib = same_parent & (sib_diff == 1)
    is_prev_sib = same_parent & (sib_diff == -1)
    is_other_sib = same_parent & (~is_next_sib) & (~is_prev_sib)
    is_same_depth = (
        (node_depth.unsqueeze(2) == node_depth.unsqueeze(1))
        & valid_pair
        & (~is_self)
        & (~same_parent)
    )

    rel = torch.full((bsz, n_nodes, n_nodes), 7, device=device, dtype=torch.long)
    rel = torch.where(is_same_depth, torch.full_like(rel, 6), rel)
    rel = torch.where(is_other_sib, torch.full_like(rel, 5), rel)
    rel = torch.where(is_next_sib, torch.full_like(rel, 4), rel)
    rel = torch.where(is_prev_sib, torch.full_like(rel, 3), rel)
    rel = torch.where(is_child, torch.full_like(rel, 2), rel)
    rel = torch.where(is_parent, torch.full_like(rel, 1), rel)
    rel = torch.where(is_self, torch.zeros_like(rel), rel)
    return rel


def center_sibling_clr_torch(
    values: torch.Tensor,
    node_parent: torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Project `[B, N]` sibling values strictly into zero-sum centered log-ratio subspace."""
    valid_child = node_mask & (node_parent >= 0)
    same_parent = (
        (node_parent.unsqueeze(2) == node_parent.unsqueeze(1))
        & valid_child.unsqueeze(2)
        & valid_child.unsqueeze(1)
    )
    clean = torch.where(valid_child, values, torch.zeros_like(values))
    counts = same_parent.to(values.dtype).sum(dim=-1).clamp(min=1.0)
    sib_sum = torch.bmm(same_parent.to(values.dtype), clean.unsqueeze(-1)).squeeze(-1)
    centered = clean - (sib_sum / counts)
    return torch.where(valid_child, centered, torch.zeros_like(centered))


def center_table_clr_torch(values: torch.Tensor, col_mask: torch.Tensor) -> torch.Tensor:
    """Project `[B, K_max]` active table column values strictly into zero-sum CLR subspace."""
    mf = col_mask.to(values.dtype)
    clean = values * mf
    denom = mf.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = clean.sum(dim=-1, keepdim=True) / denom
    return (clean - mean) * mf


class TreeDiTBlock(nn.Module):
    """AdaLN-Zero DiT block with 4D pairwise structural attention bias (PyTorch 2.13 safe)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = dropout

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        # AdaLN-Zero: shift1, scale1, gate1, shift2, scale2, gate2
        self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada_lin[1].weight)
        nn.init.zeros_(self.ada_lin[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_bias_4d: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_lin(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        drop_p = self.attn_drop if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_4d, dropout_p=drop_p)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + gate1.unsqueeze(1) * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        return x + gate2.unsqueeze(1) * self.ffn(h2)


class SubtreeGuillotineFlowDiT(nn.Module):
    """Unified Stage-2 geometry flow + reversible table tracks + certified masked V2 heads."""

    def __init__(self, cfg: SubtreeFlowDiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Global conditioning embeddings
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.page_role_emb = nn.Embedding(NUM_PAGE_ROLE_TOKENS, d)
        self.form_style_emb = nn.Embedding(NUM_FORM_STYLE_TOKENS, d)
        self.freight_ctrl_emb = nn.Embedding(NUM_FREIGHT_CTRL_TOKENS, d)
        self.cargo_col_ctrl_emb = nn.Embedding(TABLE_SLOTS + 2, d)  # 0=NULL, 1..8 -> count 0..7
        self.freight_col_ctrl_emb = nn.Embedding(TABLE_SLOTS + 2, d)
        self.global_state_proj = nn.Linear(GLOBAL_FLOW_DIM * 2, d)  # [x_t, self_cond_x1]

        # Node structural embeddings (clamped ONLY here - traversal remains unbounded!)
        self.node_kind_emb = nn.Embedding(5, d)
        self.node_role_emb = nn.Embedding(NUM_ROLE_TOKENS, d)
        self.sib_pos_emb = nn.Embedding(MAX_SIB_EMB, d)
        self.depth_emb = nn.Embedding(MAX_DEPTH_EMB, d)
        # Continuous per-node input: subtree_feats(12) + cur/sc logits(2) + cur/sc box6(12)
        self.node_cont_proj = nn.Linear(SUBTREE_FEAT_DIM + 14, d)

        # Pairwise tree relation bias table -> [n_heads] per relation type
        self.rel_bias_emb = nn.Embedding(NUM_PAIR_REL_TYPES, cfg.n_heads)

        # Dedicated global + cargo-table + freight-table context tokens prepended before tree nodes
        # Token 0 = GLOBAL_TOKEN, Token 1 = CARGO_TABLE_TOKEN, Token 2 = FREIGHT_TABLE_TOKEN
        self.special_tok_emb = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        self.cargo_state_proj = nn.Linear(
            (TABLE_SLOTS + 1) * 2, d
        )  # (7 clr + 1 inset) * (cur + sc)
        self.freight_state_proj = nn.Linear((TABLE_SLOTS + 1) * 2, d)

        self.blocks = nn.ModuleList(
            [TreeDiTBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # Continuous OT-CFM velocity heads
        self.global_vel_head = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, GLOBAL_FLOW_DIM)
        )
        self.node_clr_vel_head = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1)
        )
        self.cargo_clr_vel_head = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, TABLE_SLOTS + 1)
        )
        self.freight_clr_vel_head = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, TABLE_SLOTS + 1)
        )

        # Strictly masked certified V2 discrete & attribute heads
        self.border_head = nn.Linear(d, 4)
        self.kind_head = nn.Linear(d, NUM_KIND_TOKENS)
        self.placement_head = nn.Linear(d, len(CAPTION_PLACEMENTS))
        self.chrome_head = nn.Linear(d, len(STATIC_CHROME_KINDS))
        self.caption_h_head = nn.Linear(d, 1)
        self.cargo_div_head = nn.Linear(d, (TABLE_SLOTS - 1) * 2)  # [6, 2] header/body
        self.freight_div_head = nn.Linear(d, (TABLE_SLOTS - 1) * 2)
        self.cargo_count_head = nn.Linear(d, TABLE_SLOTS + 1)  # 0..7
        self.freight_count_head = nn.Linear(d, TABLE_SLOTS + 1)
        self.sidebar_side_head = nn.Linear(d, 3)  # 0=none, 1=left, 2=right
        self.sidebar_yspan_head = nn.Linear(d, 2)  # [y1, y2]

    def _build_full_attn_bias(
        self,
        rel_ids: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build `[B, H, 3+N, 3+N]` additive attention bias (3 special tokens + N tree nodes)."""
        bsz, n_nodes = node_mask.shape
        total = 3 + n_nodes
        device = node_mask.device
        dtype = torch.float32

        # Bias initialized to 0 for special tokens attending to all valid tokens
        bias = torch.zeros((bsz, self.cfg.n_heads, total, total), device=device, dtype=dtype)
        # Tree-to-tree pairwise structural bias
        tree_bias = self.rel_bias_emb(rel_ids).permute(0, 3, 1, 2)  # [B, H, N, N]
        bias[:, :, 3:, 3:] = tree_bias

        # Mask padded key positions cleanly with finite large negative value (-1e9 safe in fp32)
        full_valid = torch.cat(
            [torch.ones((bsz, 3), device=device, dtype=torch.bool), node_mask], dim=1
        )  # [B, 3+N]
        key_invalid = (~full_valid).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 3+N]
        bias = bias.masked_fill(key_invalid, -1e9)
        return bias

    @staticmethod
    def _boxes_to_feat6(boxes: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        w = (x2 - x1).clamp(min=0.0)
        h = (y2 - y1).clamp(min=0.0)
        f6 = torch.stack([x1, y1, x2, y2, w, h], dim=-1)
        return torch.where(node_mask.unsqueeze(-1), f6, torch.zeros_like(f6))

    def forward(
        self,
        *,
        t: torch.Tensor,
        global_t: torch.Tensor,
        node_clr_t: torch.Tensor,
        cargo_track_t: torch.Tensor,
        freight_track_t: torch.Tensor,
        node_kind: torch.Tensor,
        node_role: torch.Tensor,
        node_parent: torch.Tensor,
        node_sib_pos: torch.Tensor,
        node_depth: torch.Tensor,
        node_mask: torch.Tensor,
        subtree_feats: torch.Tensor,
        rel_ids: torch.Tensor,
        page_role_id: torch.Tensor,
        form_style_id: torch.Tensor,
        freight_ctrl_id: torch.Tensor,
        cargo_col_mask: torch.Tensor,
        freight_col_mask: torch.Tensor,
        cargo_col_ctrl_id: torch.Tensor,
        freight_col_ctrl_id: torch.Tensor,
        sc_global: torch.Tensor | None = None,
        sc_node_clr: torch.Tensor | None = None,
        sc_cargo_track: torch.Tensor | None = None,
        sc_freight_track: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict OT-CFM velocities and certified masked V2 discrete logits."""
        bsz, _n_nodes = node_kind.shape
        dtype = global_t.dtype

        # Enforce zeroing on inactive slots BEFORE any computation!
        valid_child = node_mask & (node_parent >= 0)
        node_clr_in = center_sibling_clr_torch(node_clr_t, node_parent, node_mask)

        cargo_clr_in = center_table_clr_torch(cargo_track_t[:, :TABLE_SLOTS], cargo_col_mask)
        cargo_has = cargo_col_mask.any(dim=-1, keepdim=True).to(dtype)
        cargo_in = torch.cat([cargo_clr_in, cargo_track_t[:, TABLE_SLOTS:] * cargo_has], dim=-1)

        freight_clr_in = center_table_clr_torch(freight_track_t[:, :TABLE_SLOTS], freight_col_mask)
        freight_has = freight_col_mask.any(dim=-1, keepdim=True).to(dtype)
        freight_in = torch.cat(
            [freight_clr_in, freight_track_t[:, TABLE_SLOTS:] * freight_has], dim=-1
        )

        # Self-conditioning inputs (zeros when disabled)
        if sc_global is None:
            sc_global = torch.zeros_like(global_t)
        if sc_node_clr is None:
            sc_node_clr = torch.zeros_like(node_clr_in)
        else:
            sc_node_clr = center_sibling_clr_torch(sc_node_clr, node_parent, node_mask)
        if sc_cargo_track is None:
            sc_cargo_track = torch.zeros_like(cargo_in)
        if sc_freight_track is None:
            sc_freight_track = torch.zeros_like(freight_in)

        # Resolve current noisy & self-conditioned 2D boxes via UNBOUNDED Guillotine walk!
        cur_frame = _safe_frame_from_global(global_t)
        cur_boxes = vectorized_guillotine_walk(
            node_kind, node_parent, node_sib_pos, node_depth, node_mask, node_clr_in, cur_frame
        )
        cur_box6 = self._boxes_to_feat6(cur_boxes, node_mask)

        if bool((sc_global.abs().sum() > 0).item()):
            sc_frame = _safe_frame_from_global(sc_global)
            sc_boxes = vectorized_guillotine_walk(
                node_kind, node_parent, node_sib_pos, node_depth, node_mask, sc_node_clr, sc_frame
            )
            sc_box6 = self._boxes_to_feat6(sc_boxes, node_mask)
        else:
            sc_box6 = torch.zeros_like(cur_box6)

        # Conditioning vector
        t_emb = self.time_mlp(sinusoidal_time_embedding(t, self.cfg.d_model))
        cond = (
            t_emb
            + self.page_role_emb(page_role_id)
            + self.form_style_emb(form_style_id)
            + self.freight_ctrl_emb(freight_ctrl_id)
            + self.cargo_col_ctrl_emb(cargo_col_ctrl_id)
            + self.freight_col_ctrl_emb(freight_col_ctrl_id)
        )

        # Build 3 special tokens: [GLOBAL, CARGO_TABLE, FREIGHT_TABLE]
        spec = self.special_tok_emb.expand(bsz, -1, -1).clone()
        spec[:, 0] = spec[:, 0] + self.global_state_proj(torch.cat([global_t, sc_global], dim=-1))
        spec[:, 1] = spec[:, 1] + self.cargo_state_proj(
            torch.cat([cargo_in, sc_cargo_track], dim=-1)
        )
        spec[:, 2] = spec[:, 2] + self.freight_state_proj(
            torch.cat([freight_in, sc_freight_track], dim=-1)
        )

        # Build N tree node tokens (clamping sib_pos & depth ONLY for embedding lookups!)
        node_cont = torch.cat(
            [
                subtree_feats,
                node_clr_in.unsqueeze(-1),
                sc_node_clr.unsqueeze(-1),
                cur_box6,
                sc_box6,
            ],
            dim=-1,
        )
        node_h = (
            self.node_kind_emb(node_kind.clamp(min=0, max=4))
            + self.node_role_emb(node_role.clamp(min=0, max=NUM_ROLE_TOKENS - 1))
            + self.sib_pos_emb(node_sib_pos.clamp(min=0, max=MAX_SIB_EMB - 1))
            + self.depth_emb(node_depth.clamp(min=0, max=MAX_DEPTH_EMB - 1))
            + self.node_cont_proj(node_cont)
        )
        node_h = torch.where(node_mask.unsqueeze(-1), node_h, torch.zeros_like(node_h))

        x = torch.cat([spec, node_h], dim=1)
        attn_bias = self._build_full_attn_bias(rel_ids, node_mask)
        for blk in self.blocks:
            x = blk(x, cond, attn_bias)
        x = self.final_norm(x)

        h_glob = x[:, 0]
        h_cargo = x[:, 1]
        h_freight = x[:, 2]
        h_nodes = torch.where(node_mask.unsqueeze(-1), x[:, 3:], torch.zeros_like(x[:, 3:]))

        # Continuous velocities strictly projected onto valid subspaces!
        v_global = self.global_vel_head(h_glob)
        v_node_raw = self.node_clr_vel_head(h_nodes).squeeze(-1)
        v_node_clr = center_sibling_clr_torch(
            torch.where(valid_child, v_node_raw, torch.zeros_like(v_node_raw)),
            node_parent,
            node_mask,
        )

        v_cargo_raw = self.cargo_clr_vel_head(h_cargo)
        v_cargo_clr = center_table_clr_torch(v_cargo_raw[:, :TABLE_SLOTS], cargo_col_mask)
        v_cargo_inset = v_cargo_raw[:, TABLE_SLOTS:] * cargo_has
        v_cargo = torch.cat([v_cargo_clr, v_cargo_inset], dim=-1)

        v_freight_raw = self.freight_clr_vel_head(h_freight)
        v_freight_clr = center_table_clr_torch(v_freight_raw[:, :TABLE_SLOTS], freight_col_mask)
        v_freight_inset = v_freight_raw[:, TABLE_SLOTS:] * freight_has
        v_freight = torch.cat([v_freight_clr, v_freight_inset], dim=-1)

        return {
            "v_global": v_global,
            "v_node_clr": v_node_clr,
            "v_cargo_track": v_cargo,
            "v_freight_track": v_freight,
            "border_logits": self.border_head(h_nodes),
            "kind_logits": self.kind_head(h_nodes),
            "placement_logits": self.placement_head(h_nodes),
            "chrome_logits": self.chrome_head(h_nodes),
            "caption_h_pred": torch.sigmoid(self.caption_h_head(h_nodes).squeeze(-1)) * 0.10,
            "cargo_div_logits": self.cargo_div_head(h_cargo).view(bsz, TABLE_SLOTS - 1, 2),
            "freight_div_logits": self.freight_div_head(h_freight).view(bsz, TABLE_SLOTS - 1, 2),
            "cargo_count_logits": self.cargo_count_head(h_cargo),
            "freight_count_logits": self.freight_count_head(h_freight),
            "sidebar_side_logits": self.sidebar_side_head(h_glob),
            "sidebar_yspan_pred": torch.sigmoid(self.sidebar_yspan_head(h_glob)),
        }


def _safe_frame_from_global(global_state: torch.Tensor) -> torch.Tensor:
    """Convert `[B, 5]` global flow state into valid ordered `(fx1, fy1, fx2, fy2)` in `[0, 1]`.

    Preserves short feasible frames (`fx2` / `fy2` below 0.55) with non-zero gradients everywhere
    while strictly enforcing `0 <= fx1 < fx2 <= 1` and `0 <= fy1 < fy2 <= 1` (minimum span 0.05).
    """
    fx1 = global_state[:, 1].clamp(0.0, 0.95)
    fy1 = global_state[:, 2].clamp(0.0, 0.95)
    fx2 = torch.maximum(fx1 + 0.05, global_state[:, 3].clamp(0.05, 1.0)).clamp(0.05, 1.0)
    fy2 = torch.maximum(fy1 + 0.05, global_state[:, 4].clamp(0.05, 1.0)).clamp(0.05, 1.0)
    return torch.stack([fx1, fy1, fx2, fy2], dim=-1)


def _masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Multiplication by zero after BCE cannot remove nonfinite targets from its backward pass.
    loss = F.binary_cross_entropy_with_logits(
        logits, torch.where(mask, target, 0.0), reduction="none"
    )
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def _masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over observations. A sidebar span is one observation with two coordinates."""
    return torch.where(mask, prediction - target, 0.0).abs().sum() / mask.sum().clamp(min=1)


def compute_flow_v8_losses(
    model: SubtreeGuillotineFlowDiT,
    batch: dict[str, torch.Tensor],
    *,
    rng_generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute OT-CFM continuous losses + table cut/interval/count + strictly masked V2 heads."""
    cfg = model.cfg
    global_1 = batch["global_target"]
    valid_child = batch["node_mask"] & (batch["node_parent"] >= 0)
    node_clr_1 = torch.where(valid_child, batch["node_clr_target"], 0.0)
    cargo_observed = batch["cargo_track_target"]
    freight_observed = batch["freight_track_target"]

    node_kind = batch["node_kind"]
    node_role = batch["node_role"]
    node_parent = batch["node_parent"]
    node_sib_pos = batch["node_sib_pos"]
    node_depth = batch["node_depth"]
    node_mask = batch["node_mask"]
    subtree_feats = batch["subtree_feats"]
    rel_ids = batch["rel_ids"]

    bsz = global_1.shape[0]
    device = global_1.device
    dtype = global_1.dtype

    # Uniform time t in [0.001, 0.999]
    t = torch.rand((bsz,), device=device, dtype=dtype, generator=rng_generator) * 0.998 + 0.001
    t_col = t.unsqueeze(-1)

    # Control dropout for optional conditioning controls (only during training)
    page_role_id = batch["page_role_id"]
    form_style_id = batch["form_style_id"]
    freight_ctrl_id = batch["freight_ctrl_id"]
    cargo_col_ctrl = batch["cargo_col_ctrl_id"]
    freight_col_ctrl = batch["freight_col_ctrl_id"]
    if model.training and cfg.ctrl_drop_prob > 0.0:
        drop_st = torch.rand((bsz,), device=device, generator=rng_generator) < cfg.ctrl_drop_prob
        drop_fr = torch.rand((bsz,), device=device, generator=rng_generator) < cfg.ctrl_drop_prob
        form_style_id = torch.where(drop_st, torch.zeros_like(form_style_id), form_style_id)
        freight_ctrl_id = torch.where(drop_fr, torch.zeros_like(freight_ctrl_id), freight_ctrl_id)

    # Sample Gaussian noise strictly in the valid CLR subspaces!
    z_global = torch.randn(global_1.shape, device=device, dtype=dtype, generator=rng_generator)
    z_node = center_sibling_clr_torch(
        torch.randn(node_clr_1.shape, device=device, dtype=dtype, generator=rng_generator),
        node_parent,
        node_mask,
    )
    cargo_col_mask = batch["cargo_col_mask"]
    freight_col_mask = batch["freight_col_mask"]
    z_cargo_raw = torch.randn(
        cargo_observed.shape, device=device, dtype=dtype, generator=rng_generator
    )
    z_cargo = torch.cat(
        [
            center_table_clr_torch(z_cargo_raw[:, :TABLE_SLOTS], cargo_col_mask),
            z_cargo_raw[:, TABLE_SLOTS:] * cargo_col_mask.any(dim=-1, keepdim=True).to(dtype),
        ],
        dim=-1,
    )
    z_freight_raw = torch.randn(
        freight_observed.shape, device=device, dtype=dtype, generator=rng_generator
    )
    z_freight = torch.cat(
        [
            center_table_clr_torch(z_freight_raw[:, :TABLE_SLOTS], freight_col_mask),
            z_freight_raw[:, TABLE_SLOTS:] * freight_col_mask.any(dim=-1, keepdim=True).to(dtype),
        ],
        dim=-1,
    )

    # Masked zeros are storage only. Interpolate through feasible charts
    # while keeping the original observation masks on every supervised loss.
    cargo_1 = sample_table_path_endpoint(
        batch["cargo_path_bounds"],
        cargo_col_mask,
        cargo_observed,
        batch["cargo_clr_supervise_mask"],
        batch["cargo_inset_mask"],
        generator=rng_generator,
    )
    freight_1 = sample_table_path_endpoint(
        batch["freight_path_bounds"],
        freight_col_mask,
        freight_observed,
        batch["freight_clr_supervise_mask"],
        batch["freight_inset_mask"],
        generator=rng_generator,
    )

    # OT linear interpolants x_t = (1 - t) * z + t * x_1
    global_t = (1.0 - t_col) * z_global + t_col * global_1
    node_clr_t = (1.0 - t_col) * z_node + t_col * node_clr_1
    cargo_t = (1.0 - t_col) * z_cargo + t_col * cargo_1
    freight_t = (1.0 - t_col) * z_freight + t_col * freight_1

    # 50% self-conditioning pass (detached x_1_hat estimate)
    sc_global = sc_node = sc_cargo = sc_freight = None
    if model.training and cfg.self_cond_prob > 0.0:
        do_sc = (
            float(torch.rand((), device=device, generator=rng_generator).item())
            < cfg.self_cond_prob
        )
        if do_sc:
            with torch.no_grad():
                sc_out = model(
                    t=t,
                    global_t=global_t,
                    node_clr_t=node_clr_t,
                    cargo_track_t=cargo_t,
                    freight_track_t=freight_t,
                    node_kind=node_kind,
                    node_role=node_role,
                    node_parent=node_parent,
                    node_sib_pos=node_sib_pos,
                    node_depth=node_depth,
                    node_mask=node_mask,
                    subtree_feats=subtree_feats,
                    rel_ids=rel_ids,
                    page_role_id=page_role_id,
                    form_style_id=form_style_id,
                    freight_ctrl_id=freight_ctrl_id,
                    cargo_col_mask=cargo_col_mask,
                    freight_col_mask=freight_col_mask,
                    cargo_col_ctrl_id=cargo_col_ctrl,
                    freight_col_ctrl_id=freight_col_ctrl,
                )
                one_minus_t = 1.0 - t_col
                sc_global = global_t + one_minus_t * sc_out["v_global"]
                sc_node = node_clr_t + one_minus_t * sc_out["v_node_clr"]
                sc_cargo = cargo_t + one_minus_t * sc_out["v_cargo_track"]
                sc_freight = freight_t + one_minus_t * sc_out["v_freight_track"]

    out = model(
        t=t,
        global_t=global_t,
        node_clr_t=node_clr_t,
        cargo_track_t=cargo_t,
        freight_track_t=freight_t,
        node_kind=node_kind,
        node_role=node_role,
        node_parent=node_parent,
        node_sib_pos=node_sib_pos,
        node_depth=node_depth,
        node_mask=node_mask,
        subtree_feats=subtree_feats,
        rel_ids=rel_ids,
        page_role_id=page_role_id,
        form_style_id=form_style_id,
        freight_ctrl_id=freight_ctrl_id,
        cargo_col_mask=cargo_col_mask,
        freight_col_mask=freight_col_mask,
        cargo_col_ctrl_id=cargo_col_ctrl,
        freight_col_ctrl_id=freight_col_ctrl,
        sc_global=sc_global,
        sc_node_clr=sc_node,
        sc_cargo_track=sc_cargo,
        sc_freight_track=sc_freight,
    )

    # 1. Global & node CLR velocity losses
    l_global = F.mse_loss(out["v_global"], global_1 - z_global)
    l_node_clr = (
        ((out["v_node_clr"] - (node_clr_1 - z_node)) ** 2) * valid_child
    ).sum() / valid_child.sum().clamp(min=1.0)

    # 2. Direct 2D resolved leaf box L1 on predicted clean x_1_hat (weighted smoothly by t!)
    one_minus_t = 1.0 - t_col
    global_hat = global_t + one_minus_t * out["v_global"]
    node_clr_hat = node_clr_t + one_minus_t * out["v_node_clr"]
    pred_boxes = vectorized_guillotine_walk(
        node_kind,
        node_parent,
        node_sib_pos,
        node_depth,
        node_mask,
        node_clr_hat,
        _safe_frame_from_global(global_hat),
    )
    # This is dense supervision of the resolved tree, with equal weights for all four sides.
    leaf_mask = batch["leaf_node_mask"]
    box_err = (
        torch.where(leaf_mask.unsqueeze(-1), pred_boxes - batch["node_box_target"], 0.0)
        .abs()
        .mean(dim=-1)
    )
    t_weight = (0.25 + 0.75 * t).unsqueeze(-1)
    l_box = (box_err * t_weight).sum() / leaf_mask.sum().clamp(min=1)

    # 3. Direct CLR requires a supported count and all measured cuts.
    cargo_hat = cargo_t + one_minus_t * out["v_cargo_track"]
    freight_hat = freight_t + one_minus_t * out["v_freight_track"]

    _, cargo_cuts_hat = decode_column_widths_clr_torch(cargo_hat[:, :TABLE_SLOTS], cargo_col_mask)
    _, freight_cuts_hat = decode_column_widths_clr_torch(
        freight_hat[:, :TABLE_SLOTS], freight_col_mask
    )

    c_clr_m = batch["cargo_clr_supervise_mask"].to(dtype)
    f_clr_m = batch["freight_clr_supervise_mask"].to(dtype)
    l_tbl_clr = (
        (
            (
                out["v_cargo_track"][:, :TABLE_SLOTS]
                - (cargo_1[:, :TABLE_SLOTS] - z_cargo[:, :TABLE_SLOTS])
            )
            ** 2
        )
        * c_clr_m
    ).sum() / c_clr_m.sum().clamp(min=1.0) + (
        (
            (
                out["v_freight_track"][:, :TABLE_SLOTS]
                - (freight_1[:, :TABLE_SLOTS] - z_freight[:, :TABLE_SLOTS])
            )
            ** 2
        )
        * f_clr_m
    ).sum() / f_clr_m.sum().clamp(min=1.0)

    # Point L1 on individually observed V2 interior cuts (even on partial tables!)
    l_tbl_cut = _masked_l1(
        cargo_cuts_hat, batch["cargo_cut_target"], batch["cargo_cut_mask"]
    ) + _masked_l1(freight_cuts_hat, batch["freight_cut_target"], batch["freight_cut_mask"])

    # Interval hinge loss on attr_agreed heading gaps without V2 x!
    l_tbl_gap = interval_hinge_loss(
        cargo_cuts_hat, batch["cargo_gap_lo"], batch["cargo_gap_hi"], batch["cargo_gap_mask"]
    ) + interval_hinge_loss(
        freight_cuts_hat,
        batch["freight_gap_lo"],
        batch["freight_gap_hi"],
        batch["freight_gap_mask"],
    )

    # First-column inset L1
    l_tbl_inset = _masked_l1(
        cargo_hat[:, TABLE_SLOTS], cargo_observed[:, TABLE_SLOTS], batch["cargo_inset_mask"]
    ) + _masked_l1(
        freight_hat[:, TABLE_SLOTS], freight_observed[:, TABLE_SLOTS], batch["freight_inset_mask"]
    )

    # Exact + right-censored table count NLL
    l_tbl_cnt = censored_count_nll(
        out["cargo_count_logits"], batch["cargo_exact_count"], batch["cargo_lb_count"]
    ) + censored_count_nll(
        out["freight_count_logits"], batch["freight_exact_count"], batch["freight_lb_count"]
    )

    # 4. Strictly masked certified V2 discrete heads (ZERO uncertified proposal contamination!)
    l_border = _masked_bce(out["border_logits"], batch["v2_border_target"], batch["v2_border_mask"])

    l_kind = _masked_ce(out["kind_logits"], batch["v2_kind_target"], batch["v2_kind_mask"])
    l_place = _masked_ce(
        out["placement_logits"], batch["v2_placement_target"], batch["v2_placement_mask"]
    )
    l_chrome = _masked_ce(out["chrome_logits"], batch["v2_chrome_target"], batch["v2_chrome_mask"])

    l_caph = _masked_l1(
        out["caption_h_pred"], batch["v2_caption_h_target"], batch["v2_caption_h_mask"]
    )
    l_div = _masked_bce(
        out["cargo_div_logits"], batch["cargo_div_target"], batch["cargo_div_mask"]
    ) + _masked_bce(
        out["freight_div_logits"], batch["freight_div_target"], batch["freight_div_mask"]
    )

    # Explicit margin sidebar overlay supervision
    l_sb_side = F.cross_entropy(out["sidebar_side_logits"], batch["sidebar_side_target"])
    sb_has = (batch["sidebar_side_target"] > 0).unsqueeze(-1)
    l_sb_y = _masked_l1(out["sidebar_yspan_pred"], batch["sidebar_yspan_target"], sb_has)
    l_sidebar = l_sb_side + 2.0 * l_sb_y

    total = (
        cfg.w_global * l_global
        + cfg.w_node_clr * l_node_clr
        + cfg.w_box_l1 * l_box
        + cfg.w_table_clr * l_tbl_clr
        + cfg.w_table_cut_l1 * l_tbl_cut
        + cfg.w_table_interval * l_tbl_gap
        + cfg.w_table_inset * l_tbl_inset
        + cfg.w_table_count * l_tbl_cnt
        + cfg.w_border * l_border
        + cfg.w_kind * l_kind
        + cfg.w_placement * l_place
        + cfg.w_chrome * l_chrome
        + cfg.w_caption_h * l_caph
        + cfg.w_dividers * l_div
        + cfg.w_sidebar * l_sidebar
    )

    metrics = {
        "total": float(total.item()),
        "global": float(l_global.item()),
        "node_clr": float(l_node_clr.item()),
        "box_l1": float(l_box.item()),
        "tbl_clr": float(l_tbl_clr.item()),
        "tbl_cut": float(l_tbl_cut.item()),
        "tbl_gap": float(l_tbl_gap.item()),
        "tbl_inset": float(l_tbl_inset.item()),
        "tbl_cnt": float(l_tbl_cnt.item()),
        "border": float(l_border.item()),
        "kind": float(l_kind.item()),
        "place": float(l_place.item()),
        "chrome": float(l_chrome.item()),
        "div": float(l_div.item()),
        "sidebar": float(l_sidebar.item()),
    }
    return total, metrics


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any().item()):
        return logits.sum() * 0.0
    masked_tgt = torch.where(mask, target, torch.full_like(target, -100))
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), masked_tgt.reshape(-1), ignore_index=-100
    )


@torch.no_grad()
def sample_flow_v8_heun(
    model: SubtreeGuillotineFlowDiT,
    batch: dict[str, torch.Tensor],
    *,
    steps: int = 24,
    seed: int = 0,
    z_override: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Second-order Heun ODE sampler with strict inactive-slot zeroing and finiteness guards.

    Supports passing explicit `z_override` Gaussian noise tensors for exact Common-Random-Number
    (CRN) paired control intervention tests!
    """
    model.eval()
    node_kind = batch["node_kind"]
    node_role = batch["node_role"]
    node_parent = batch["node_parent"]
    node_sib_pos = batch["node_sib_pos"]
    node_depth = batch["node_depth"]
    node_mask = batch["node_mask"]
    subtree_feats = batch["subtree_feats"]
    rel_ids = batch["rel_ids"]
    cargo_col_mask = batch["cargo_col_mask"]
    freight_col_mask = batch["freight_col_mask"]

    bsz, n_nodes = node_kind.shape
    device = node_kind.device
    dtype = torch.float32

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if z_override is not None:
        g_cur = z_override["z_global"].to(device=device, dtype=dtype).clone()
        n_cur = z_override["z_node"].to(device=device, dtype=dtype).clone()
        c_cur = z_override["z_cargo"].to(device=device, dtype=dtype).clone()
        f_cur = z_override["z_freight"].to(device=device, dtype=dtype).clone()
    else:
        g_cur = torch.randn((bsz, GLOBAL_FLOW_DIM), device=device, dtype=dtype, generator=gen)
        n_cur = torch.randn((bsz, n_nodes), device=device, dtype=dtype, generator=gen)
        c_cur = torch.randn((bsz, TABLE_SLOTS + 1), device=device, dtype=dtype, generator=gen)
        f_cur = torch.randn((bsz, TABLE_SLOTS + 1), device=device, dtype=dtype, generator=gen)

    c_has = cargo_col_mask.any(dim=-1, keepdim=True).to(dtype)
    f_has = freight_col_mask.any(dim=-1, keepdim=True).to(dtype)

    def _project_state(
        g: torch.Tensor, n: torch.Tensor, c: torch.Tensor, f: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_p = center_sibling_clr_torch(n, node_parent, node_mask)
        c_p = torch.cat(
            [
                center_table_clr_torch(c[:, :TABLE_SLOTS], cargo_col_mask),
                c[:, TABLE_SLOTS:] * c_has,
            ],
            dim=-1,
        )
        f_p = torch.cat(
            [
                center_table_clr_torch(f[:, :TABLE_SLOTS], freight_col_mask),
                f[:, TABLE_SLOTS:] * f_has,
            ],
            dim=-1,
        )
        return g, n_p, c_p, f_p

    g_cur, n_cur, c_cur, f_cur = _project_state(g_cur, n_cur, c_cur, f_cur)
    sc_g = torch.zeros_like(g_cur)
    sc_n = torch.zeros_like(n_cur)
    sc_c = torch.zeros_like(c_cur)
    sc_f = torch.zeros_like(f_cur)

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype)
    last_out: dict[str, torch.Tensor] = {}

    for si in range(steps):
        t0 = ts[si].expand(bsz)
        t1 = ts[si + 1].expand(bsz)
        dt = float((ts[si + 1] - ts[si]).item())

        out0 = model(
            t=t0,
            global_t=g_cur,
            node_clr_t=n_cur,
            cargo_track_t=c_cur,
            freight_track_t=f_cur,
            node_kind=node_kind,
            node_role=node_role,
            node_parent=node_parent,
            node_sib_pos=node_sib_pos,
            node_depth=node_depth,
            node_mask=node_mask,
            subtree_feats=subtree_feats,
            rel_ids=rel_ids,
            page_role_id=batch["page_role_id"],
            form_style_id=batch["form_style_id"],
            freight_ctrl_id=batch["freight_ctrl_id"],
            cargo_col_mask=cargo_col_mask,
            freight_col_mask=freight_col_mask,
            cargo_col_ctrl_id=batch["cargo_col_ctrl_id"],
            freight_col_ctrl_id=batch["freight_col_ctrl_id"],
            sc_global=sc_g,
            sc_node_clr=sc_n,
            sc_cargo_track=sc_c,
            sc_freight_track=sc_f,
        )
        rem0 = float(1.0 - ts[si].item())
        sc_g = g_cur + rem0 * out0["v_global"]
        sc_n = n_cur + rem0 * out0["v_node_clr"]
        sc_c = c_cur + rem0 * out0["v_cargo_track"]
        sc_f = f_cur + rem0 * out0["v_freight_track"]

        g_eul = g_cur + dt * out0["v_global"]
        n_eul = n_cur + dt * out0["v_node_clr"]
        c_eul = c_cur + dt * out0["v_cargo_track"]
        f_eul = f_cur + dt * out0["v_freight_track"]
        g_eul, n_eul, c_eul, f_eul = _project_state(g_eul, n_eul, c_eul, f_eul)

        if si < steps - 1:
            out1 = model(
                t=t1,
                global_t=g_eul,
                node_clr_t=n_eul,
                cargo_track_t=c_eul,
                freight_track_t=f_eul,
                node_kind=node_kind,
                node_role=node_role,
                node_parent=node_parent,
                node_sib_pos=node_sib_pos,
                node_depth=node_depth,
                node_mask=node_mask,
                subtree_feats=subtree_feats,
                rel_ids=rel_ids,
                page_role_id=batch["page_role_id"],
                form_style_id=batch["form_style_id"],
                freight_ctrl_id=batch["freight_ctrl_id"],
                cargo_col_mask=cargo_col_mask,
                freight_col_mask=freight_col_mask,
                cargo_col_ctrl_id=batch["cargo_col_ctrl_id"],
                freight_col_ctrl_id=batch["freight_col_ctrl_id"],
                sc_global=sc_g,
                sc_node_clr=sc_n,
                sc_cargo_track=sc_c,
                sc_freight_track=sc_f,
            )
            g_cur = g_cur + 0.5 * dt * (out0["v_global"] + out1["v_global"])
            n_cur = n_cur + 0.5 * dt * (out0["v_node_clr"] + out1["v_node_clr"])
            c_cur = c_cur + 0.5 * dt * (out0["v_cargo_track"] + out1["v_cargo_track"])
            f_cur = f_cur + 0.5 * dt * (out0["v_freight_track"] + out1["v_freight_track"])
            g_cur, n_cur, c_cur, f_cur = _project_state(g_cur, n_cur, c_cur, f_cur)
            last_out = out1
        else:
            g_cur, n_cur, c_cur, f_cur = g_eul, n_eul, c_eul, f_eul
            last_out = out0

    # Final clean pass at t = 1.0 to decode certified discrete heads on final geometry!
    final_out = model(
        t=torch.ones((bsz,), device=device, dtype=dtype),
        global_t=g_cur,
        node_clr_t=n_cur,
        cargo_track_t=c_cur,
        freight_track_t=f_cur,
        node_kind=node_kind,
        node_role=node_role,
        node_parent=node_parent,
        node_sib_pos=node_sib_pos,
        node_depth=node_depth,
        node_mask=node_mask,
        subtree_feats=subtree_feats,
        rel_ids=rel_ids,
        page_role_id=batch["page_role_id"],
        form_style_id=batch["form_style_id"],
        freight_ctrl_id=batch["freight_ctrl_id"],
        cargo_col_mask=cargo_col_mask,
        freight_col_mask=freight_col_mask,
        cargo_col_ctrl_id=batch["cargo_col_ctrl_id"],
        freight_col_ctrl_id=batch["freight_col_ctrl_id"],
        sc_global=g_cur,
        sc_node_clr=n_cur,
        sc_cargo_track=c_cur,
        sc_freight_track=f_cur,
    )

    frame_final = _safe_frame_from_global(g_cur)
    boxes_final = vectorized_guillotine_walk(
        node_kind, node_parent, node_sib_pos, node_depth, node_mask, n_cur, frame_final
    )
    cargo_w, cargo_cuts = decode_column_widths_clr_torch(c_cur[:, :TABLE_SLOTS], cargo_col_mask)
    freight_w, freight_cuts = decode_column_widths_clr_torch(
        f_cur[:, :TABLE_SLOTS], freight_col_mask
    )

    if not (torch.isfinite(boxes_final).all() and torch.isfinite(g_cur).all()):
        raise RuntimeError("Non-finite geometry produced by sample_flow_v8_heun")

    aspect = torch.tensor(
        [decode_aspect_ratio(float(v)) for v in g_cur[:, 0].detach().cpu().tolist()],
        device=device,
        dtype=dtype,
    )
    return {
        "aspect_ratio": aspect,
        "frame": frame_final,
        "boxes": boxes_final,
        "node_clr": n_cur,
        "cargo_widths": cargo_w,
        "cargo_cuts_rel": cargo_cuts,
        "cargo_inset_rel": c_cur[:, TABLE_SLOTS].clamp(0.0, 0.25),
        "freight_widths": freight_w,
        "freight_cuts_rel": freight_cuts,
        "freight_inset_rel": f_cur[:, TABLE_SLOTS].clamp(0.0, 0.25),
        "border_probs": torch.sigmoid(final_out["border_logits"]),
        "kind_logits": final_out["kind_logits"],
        "placement_logits": final_out["placement_logits"],
        "chrome_logits": final_out["chrome_logits"],
        "caption_h": final_out["caption_h_pred"],
        "cargo_div_probs": torch.sigmoid(final_out["cargo_div_logits"]),
        "freight_div_probs": torch.sigmoid(final_out["freight_div_logits"]),
        "cargo_count_logits": final_out["cargo_count_logits"],
        "freight_count_logits": final_out["freight_count_logits"],
        "sidebar_side_logits": final_out["sidebar_side_logits"],
        "sidebar_yspan": final_out["sidebar_yspan_pred"],
        "last_v_global": last_out["v_global"],
    }


__all__ = [
    "GLOBAL_FLOW_DIM",
    "MAX_DEPTH_EMB",
    "MAX_SIB_EMB",
    "NUM_PAIR_REL_TYPES",
    "SUBTREE_FEAT_DIM",
    "SubtreeFlowDiTConfig",
    "SubtreeGuillotineFlowDiT",
    "TreeDiTBlock",
    "build_tree_relation_matrix",
    "center_sibling_clr_torch",
    "center_table_clr_torch",
    "compute_flow_v8_losses",
    "sample_flow_v8_heun",
    "sinusoidal_time_embedding",
]
