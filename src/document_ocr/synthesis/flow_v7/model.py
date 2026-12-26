"""Role-Conditioned Masked AdaLN-Zero DiT (`RoleConditionedFlowV7DiT`) for R38 V2.

Design properties:
- Strictly permutation-equivariant over active region tokens (`1..M`): ZERO raw serialized
  slot-index embeddings (`R01..R52`), and batch padding is zeroed & masked out of self-attention.
- Masked continuous input encoding: unobserved coordinates pass `[0.0, obs_flag=0.0]` and never
  touch hidden storage (passes exact `NaN`-in-hidden-targets zero-gradient checks).
- Supports two clean experiment modes in one model:
    * `geometry_only` (Run 1): continuous OT-CFM on `(x1, y1, x2, y2)` + `aspect_ratio` with
      one-sided `bounds` hinge, order/frame hinge, and GT disjoint non-overlap penalty.
    * `full_v2` (Runs 2-3): adds `caption_h_norm`, binary `border_present` (with local wall
      self-conditioning), `static_chrome_kind`, coarse `caption_placement`, `n_static_lines_bucket`,
      `orientation`, and `cargo` + `freight` 7-slot column tracks (`used`, `x_start`, dividers).
- Native Heun 2nd-order ODE sampler (`sample_heun`) with Classifier-Free Guidance (CFG) on
  `(page_role, form_style, has_freight_table)` and exact masked inpainting (`pin_box_mask`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from document_ocr.synthesis.flow_v7.dataset import FlowV7Batch
from document_ocr.synthesis.flow_v7.schema import (
    CAPTION_PLACEMENTS,
    FORM_STYLES,
    MAX_ROLE_MULTIPLICITY,
    NUM_FORM_STYLE_TOKENS,
    NUM_FREIGHT_CTRL_TOKENS,
    NUM_KIND_TOKENS,
    NUM_PAGE_ROLE_TOKENS,
    NUM_ROLE_FAMILY_TOKENS,
    NUM_ROLE_TOKENS,
    ORIENTATIONS,
    PAGE_ROLES,
    REGION_KINDS,
    ROLE_ONLY_KIND_ROWS,
    SEMANTIC_ROLES,
    STATIC_CHROME_KINDS,
    STATIC_LINE_BUCKETS,
    TABLE_SLOTS,
    FlowV7Config,
    GeneratedBlankForm,
    GeneratedRegion,
    GeneratedTableTrack,
    decode_aspect_ratio,
    decode_caption_h,
)


class _SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal time embedding projected to `d_model`."""

    def __init__(self, embed_dim: int, d_model: int) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError(f"time_embed_dim must be even, got {embed_dim}")
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(1, half - 1)
        )
        angles = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.mlp(emb)


_PAIRWISE_GEO_RAW_DIM: int = 14


def _compute_pairwise_geo_features(
    bx_geo: torch.Tensor,  # [B, M, 4] in ~[0, 1]
    geo_valid: torch.Tensor,  # [B, M] bool
    role_ids: torch.Tensor,  # [B, M] long
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 14-D translation-invariant pairwise edge features & validity mask `[B, M, M]`.

    Strictly permutation-equivariant and 100% NaN-safe: pairs involving any masked/unobserved
    box or self-pairs (`i == j`) are strictly zeroed before entering any projection layer.
    """
    _, max_m, _ = bx_geo.shape
    dtype = bx_geo.dtype
    device = bx_geo.device

    bx = bx_geo.clamp(-0.25, 1.25)
    x1, y1, x2, y2 = bx.unbind(dim=-1)  # each [B, M]
    w = F.relu(x2 - x1)
    h = F.relu(y2 - y1)
    area = w * h

    dx1 = (x1[:, None, :] - x1[:, :, None]).clamp(-1.0, 1.0)
    dy1 = (y1[:, None, :] - y1[:, :, None]).clamp(-1.0, 1.0)
    dx2 = (x2[:, None, :] - x2[:, :, None]).clamp(-1.0, 1.0)
    dy2 = (y2[:, None, :] - y2[:, :, None]).clamp(-1.0, 1.0)

    gap_rl = (x1[:, None, :] - x2[:, :, None]).clamp(-1.0, 1.0)
    gap_lr = (x1[:, :, None] - x2[:, None, :]).clamp(-1.0, 1.0)
    gap_bt = (y1[:, None, :] - y2[:, :, None]).clamp(-1.0, 1.0)
    gap_tb = (y1[:, :, None] - y2[:, None, :]).clamp(-1.0, 1.0)

    inter_w = F.relu(
        torch.minimum(x2[:, :, None], x2[:, None, :])
        - torch.maximum(x1[:, :, None], x1[:, None, :])
    ).clamp(0.0, 1.0)
    inter_h = F.relu(
        torch.minimum(y2[:, :, None], y2[:, None, :])
        - torch.maximum(y1[:, :, None], y1[:, None, :])
    ).clamp(0.0, 1.0)
    inter = inter_w * inter_h
    ov_sym = (0.5 * (inter / (area[:, :, None] + 1e-4) + inter / (area[:, None, :] + 1e-4))).clamp(
        0.0, 1.0
    )

    min_x_d = torch.minimum(
        torch.minimum(dx1.abs(), dx2.abs()),
        torch.minimum(gap_rl.abs(), gap_lr.abs()),
    )
    min_y_d = torch.minimum(
        torch.minimum(dy1.abs(), dy2.abs()),
        torch.minimum(gap_bt.abs(), gap_tb.abs()),
    )
    near_x = torch.exp(-min_x_d / 0.025)
    near_y = torch.exp(-min_y_d / 0.025)
    same_role = ((role_ids[:, :, None] == role_ids[:, None, :]) & (role_ids[:, :, None] > 0)).to(
        dtype
    )

    diag = torch.eye(max_m, device=device, dtype=torch.bool).unsqueeze(0)
    pair_ok = geo_valid[:, :, None] & geo_valid[:, None, :] & (~diag)

    edge_raw = torch.stack(
        [
            dx1,
            dy1,
            dx2,
            dy2,
            gap_rl,
            gap_lr,
            gap_bt,
            gap_tb,
            inter_w,
            inter_h,
            ov_sym,
            near_x,
            near_y,
            same_role,
        ],
        dim=-1,
    )
    edge_raw = edge_raw * pair_ok.unsqueeze(-1).to(dtype)
    return edge_raw, pair_ok


class _AdaLNZeroBlock(nn.Module):
    """Strictly masked Multi-Head Self-Attention + FFN block with AdaLN-Zero conditioning."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float,
        dropout: float,
        geo_edge_dim: int = 0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.geo_edge_dim = geo_edge_dim
        self.edge_v_dim = 16

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        if geo_edge_dim > 0:
            self.edge_to_bias = nn.Linear(geo_edge_dim, n_heads)
            nn.init.zeros_(self.edge_to_bias.weight)
            nn.init.zeros_(self.edge_to_bias.bias)
            self.edge_to_val = nn.Linear(geo_edge_dim, n_heads * self.edge_v_dim)
            self.edge_msg_out = nn.Linear(n_heads * self.edge_v_dim, d_model)
            nn.init.zeros_(self.edge_msg_out.weight)
            nn.init.zeros_(self.edge_msg_out.bias)
        else:
            self.edge_to_bias = None
            self.edge_to_val = None
            self.edge_msg_out = None

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = round(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

        # AdaLN-Zero modulation: (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        edge_feat: torch.Tensor | None = None,
        pair_ok: torch.Tensor | None = None,
        n_reg: int = 0,
    ) -> torch.Tensor:
        """Apply masked self-attention (with optional pairwise geometric bias & messages) + FFN."""
        bsz, seq_len, dim = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        use_geo = (
            self.edge_to_bias is not None
            and self.edge_to_val is not None
            and self.edge_msg_out is not None
            and edge_feat is not None
            and pair_ok is not None
            and n_reg > 0
        )
        if use_geo:
            assert self.edge_to_bias is not None
            assert edge_feat is not None and pair_ok is not None
            bias_reg = (
                self.edge_to_bias(edge_feat) * pair_ok.unsqueeze(-1).to(scores.dtype)
            ).permute(0, 3, 1, 2)
            scores = scores.clone()
            scores[:, :, 1 : 1 + n_reg, 1 : 1 + n_reg] = (
                scores[:, :, 1 : 1 + n_reg, 1 : 1 + n_reg] + bias_reg
            )

        key_pad = (~valid_mask)[:, None, None, :]  # [B, 1, 1, L]
        scores = scores.masked_fill(key_pad, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        out = self.proj(out)

        if use_geo:
            assert self.edge_to_val is not None and self.edge_msg_out is not None
            assert edge_feat is not None and pair_ok is not None
            attn_reg = attn[:, :, 1 : 1 + n_reg, 1 : 1 + n_reg]  # [B, H, M, M]
            ev = self.edge_to_val(edge_feat).reshape(
                bsz, n_reg, n_reg, self.n_heads, self.edge_v_dim
            )
            ev = ev * pair_ok[:, :, :, None, None].to(ev.dtype)
            geo_agg = torch.einsum("bhij,bijhc->bihc", attn_reg, ev).reshape(
                bsz, n_reg, self.n_heads * self.edge_v_dim
            )
            geo_msg = self.edge_msg_out(geo_agg)  # [B, M, D]
            out = out.clone()
            out[:, 1 : 1 + n_reg, :] = out[:, 1 : 1 + n_reg, :] + geo_msg

        x = x + gate1.unsqueeze(1) * out

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.mlp(h2)
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


@dataclass
class FlowV7Outputs:
    """EDM-preconditioned clean-`x1` and exact `u`-velocity predictions from `FlowV7DiT`.

    Uses exact linear EDM preconditioning (`sigma_data = 0.55`) in centered `u = 2*x - 1` space:
      - `u1_hat = c_skip(t) * u_t + c_out(t) * F_theta(c_in(t) * u_t, t)`
      - `v_u    = ((t * sigma_d^2 - (1 - t)) / var_ut) * u_t + (sigma_d / sqrt(var_ut)) * F_theta`
    so `(u1_hat - u_t) / (1 - t) == v_u` identically with zero `1 / (1 - t)` singularity at `t->1`,
    zero nonlinear logit-clamp bias on thin boxes, and exact linear velocity-space CFG.
    """

    v_box: torch.Tensor  # [B, M, 4] clean box x1_hat = 0.5 * (u1_hat + 1)
    v_box_vel: torch.Tensor  # [B, M, 4] exact u-space velocity (u1_hat - u_t) / (1 - t)
    v_aspect: torch.Tensor  # [B, 1] clean aspect_norm_hat
    v_aspect_vel: torch.Tensor  # [B, 1] exact u-space aspect velocity
    v_cap_h: torch.Tensor  # [B, M] clean caption_h_scaled_hat
    v_cap_h_vel: torch.Tensor  # [B, M] exact u-space caption_h velocity
    border_logits: torch.Tensor  # [B, M, 4]
    chrome_logits: torch.Tensor  # [B, M, C_chrome]
    placement_logits: torch.Tensor  # [B, M, C_place]
    line_bucket_logits: torch.Tensor  # [B, M, C_bucket]
    orientation_logits: torch.Tensor  # [B, M, C_orient]
    table_used_logits: torch.Tensor  # [B, 2, 7]
    v_table_x: torch.Tensor  # [B, 2, 7] clean table x_start_hat
    v_table_x_vel: torch.Tensor  # [B, 2, 7] exact u-space table_x velocity
    table_hdr_div_logits: torch.Tensor  # [B, 2, 7]
    table_body_div_logits: torch.Tensor  # [B, 2, 7]


_EDM_SIGMA_DATA: float = 0.55


def _edm_rf_coeffs(
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact EDM preconditioning coefficients for Rectified Flow `u_t = (1 - t) * z + t * u_1`.

    Returns `(c_in, c_skip, c_out, c_skip_v, c_out_v)` shaped identically to `t`.
    """
    sd = _EDM_SIGMA_DATA
    sd2 = sd * sd
    one_m_t = 1.0 - t
    var_ut = one_m_t * one_m_t + (t * t) * sd2
    std_ut = torch.sqrt(var_ut.clamp(min=1e-8))
    c_in = 1.0 / std_ut
    c_skip = (t * sd2) / var_ut
    c_out = (one_m_t * sd) / std_ut
    c_skip_v = (t * sd2 - one_m_t) / var_ut
    c_out_v = sd / std_ut
    return c_in, c_skip, c_out, c_skip_v, c_out_v


def _apply_edm_head(
    f_raw: torch.Tensor,
    u_t: torch.Tensor,
    obs_flag: torch.Tensor,
    c_skip: torch.Tensor,
    c_out: torch.Tensor,
    c_skip_v: torch.Tensor,
    c_out_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(x1_hat, v_u)` from raw network residual `f_raw` (masked & singularity-free)."""
    u1_obs = c_skip * u_t + c_out * f_raw
    u1_unobs = _EDM_SIGMA_DATA * f_raw
    u1_hat = obs_flag * u1_obs + (1.0 - obs_flag) * u1_unobs
    v_u = obs_flag * (c_skip_v * u_t + c_out_v * f_raw) + (1.0 - obs_flag) * (c_out_v * f_raw)
    return 0.5 * (u1_hat + 1.0), v_u


def _generalized_box_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Elementwise differentiable Generalized IoU for `[..., 4]` `[x1, y1, x2, y2]` boxes."""
    inter_x1 = torch.maximum(pred[..., 0], target[..., 0])
    inter_y1 = torch.maximum(pred[..., 1], target[..., 1])
    inter_x2 = torch.minimum(pred[..., 2], target[..., 2])
    inter_y2 = torch.minimum(pred[..., 3], target[..., 3])
    inter = F.relu(inter_x2 - inter_x1) * F.relu(inter_y2 - inter_y1)

    area_p = F.relu(pred[..., 2] - pred[..., 0]) * F.relu(pred[..., 3] - pred[..., 1])
    area_t = F.relu(target[..., 2] - target[..., 0]) * F.relu(target[..., 3] - target[..., 1])
    union = area_p + area_t - inter + 1e-6
    iou = inter / union

    enc_x1 = torch.minimum(pred[..., 0], target[..., 0])
    enc_y1 = torch.minimum(pred[..., 1], target[..., 1])
    enc_x2 = torch.maximum(pred[..., 2], target[..., 2])
    enc_y2 = torch.maximum(pred[..., 3], target[..., 3])
    enc_area = F.relu(enc_x2 - enc_x1) * F.relu(enc_y2 - enc_y1) + 1e-6
    return iou - (enc_area - union) / enc_area


class RoleConditionedFlowV7DiT(nn.Module):
    """Permutation-equivariant Role-Conditioned Flow Matching DiT for R38 V2."""

    def __init__(self, config: FlowV7Config) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        # Global time & page-control embeddings
        self.time_embed = _SinusoidalTimeEmbedding(config.time_embed_dim, d)
        self.page_role_emb = nn.Embedding(NUM_PAGE_ROLE_TOKENS, d)
        self.form_style_emb = nn.Embedding(NUM_FORM_STYLE_TOKENS, d)
        self.freight_ctrl_emb = nn.Embedding(NUM_FREIGHT_CTRL_TOKENS, d)
        self.global_cond_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Token-type embeddings: 0=page_global, 1=region, 2=cargo_col, 3=freight_col
        self.token_type_emb = nn.Embedding(4, d)

        # Page global token input: [aspect_t, aspect_obs_flag]
        self.page_in_proj = nn.Linear(2, d)

        # Region token conditioning & masked continuous input
        self.role_emb = nn.Embedding(NUM_ROLE_TOKENS, d)
        self.role_family_emb = nn.Embedding(NUM_ROLE_FAMILY_TOKENS, d)
        kind_rows = NUM_KIND_TOKENS if config.use_region_kind_cond else ROLE_ONLY_KIND_ROWS
        self.kind_emb = nn.Embedding(kind_rows, d)
        self.mult_emb = nn.Embedding(MAX_ROLE_MULTIPLICITY + 1, d)
        # Continuous masked region input:
        #   box_t (4) + box_obs_flag (4) + cap_h_t (1) + cap_h_obs_flag (1)
        #   + border_self_cond (4) + border_self_cond_flag (4) [+ box_sc (4) + box_sc_flag (1)]
        self.use_box_sc = config.box_self_cond_prob > 0.0
        reg_in_dim = 23 if self.use_box_sc else 18
        self.region_in_proj = nn.Sequential(
            nn.Linear(reg_in_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Optional translation-invariant pairwise geometric edge encoder (shared across layers)
        geo_dim = config.geo_edge_dim if config.use_pairwise_geo_attn else 0
        if geo_dim > 0:
            self.geo_edge_enc = nn.Sequential(
                nn.Linear(_PAIRWISE_GEO_RAW_DIM, geo_dim),
                nn.SiLU(),
                nn.Linear(geo_dim, geo_dim),
                nn.LayerNorm(geo_dim),
            )
        else:
            self.geo_edge_enc = None

        # Table column tokens (2 tables x 7 ordinals):
        # input: [x_t, x_obs_flag, used_cond, used_obs_flag] = 4-D
        self.table_family_emb = nn.Embedding(2, d)
        self.table_slot_emb = nn.Embedding(TABLE_SLOTS, d)
        self.table_in_proj = nn.Sequential(
            nn.Linear(4, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.blocks = nn.ModuleList(
            [
                _AdaLNZeroBlock(
                    d,
                    config.n_heads,
                    config.mlp_ratio,
                    config.dropout,
                    geo_edge_dim=geo_dim,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)

        # Output heads
        self.head_v_aspect = nn.Linear(d, 1)
        self.head_v_box = nn.Linear(d, 4)
        self.head_v_cap_h = nn.Linear(d, 1)
        self.head_border = nn.Linear(d, 4)
        self.head_chrome = nn.Linear(d, len(STATIC_CHROME_KINDS))
        self.head_placement = nn.Linear(d, len(CAPTION_PLACEMENTS))
        self.head_line_bucket = nn.Linear(d, len(STATIC_LINE_BUCKETS))
        self.head_orientation = nn.Linear(d, len(ORIENTATIONS))
        self.head_table_used = nn.Linear(d, 1)
        self.head_v_table_x = nn.Linear(d, 1)
        self.head_table_hdr_div = nn.Linear(d, 1)
        self.head_table_body_div = nn.Linear(d, 1)

        # Zero-init velocity output heads for smooth initial ODE trajectories
        for vel_head in (
            self.head_v_aspect,
            self.head_v_box,
            self.head_v_cap_h,
            self.head_v_table_x,
        ):
            nn.init.zeros_(vel_head.weight)
            nn.init.zeros_(vel_head.bias)

    def forward(
        self,
        *,
        t: torch.Tensor,  # [B]
        active_mask: torch.Tensor,  # [B, M] bool
        role_ids: torch.Tensor,  # [B, M] long
        role_family_ids: torch.Tensor,  # [B, M] long
        kind_ids: torch.Tensor,  # [B, M] long
        role_mult: torch.Tensor,  # [B, M] long
        page_role_ids: torch.Tensor,  # [B] long
        form_style_ids: torch.Tensor,  # [B] long
        has_freight_ctrl_ids: torch.Tensor,  # [B] long
        box_t: torch.Tensor,  # [B, M, 4]
        box_obs_flag: torch.Tensor,  # [B, M, 4] float (0.0 or 1.0)
        aspect_t: torch.Tensor,  # [B, 1]
        aspect_obs_flag: torch.Tensor,  # [B, 1] float
        cap_h_t: torch.Tensor,  # [B, M]
        cap_h_obs_flag: torch.Tensor,  # [B, M] float
        border_sc: torch.Tensor,  # [B, M, 4] float
        border_sc_flag: torch.Tensor,  # [B, M, 4] float
        table_x_t: torch.Tensor,  # [B, 2, 7]
        table_x_obs_flag: torch.Tensor,  # [B, 2, 7] float
        table_used_cond: torch.Tensor,  # [B, 2, 7] float
        table_used_flag: torch.Tensor,  # [B, 2, 7] float
        box_sc: torch.Tensor | None = None,  # [B, M, 4] clean-box self-conditioning in [0, 1]
        box_sc_flag: torch.Tensor | None = None,  # [B, M, 1] float (0.0 or 1.0)
    ) -> FlowV7Outputs:
        bsz, max_m = active_mask.shape
        device = active_mask.device
        dtype = box_t.dtype

        # EDM preconditioning scalars (unit-variance input scaling & exact singularity-free skip)
        c_in, c_skip, c_out, c_skip_v, c_out_v = _edm_rf_coeffs(t)
        c_in_m = c_in.view(bsz, 1)
        c_in_b = c_in.view(bsz, 1, 1)

        # Global conditioning vector (time + CFG-droppable structural controls)
        cond = (
            self.time_embed(t)
            + self.page_role_emb(page_role_ids)
            + self.form_style_emb(form_style_ids)
            + self.freight_ctrl_emb(has_freight_ctrl_ids)
        )
        cond = self.global_cond_proj(cond)

        # Token 0: Page Global Token
        page_in = torch.cat([aspect_t * c_in_m * aspect_obs_flag, aspect_obs_flag], dim=-1)
        page_tok = self.page_in_proj(page_in).unsqueeze(1) + self.token_type_emb(
            torch.zeros((1, 1), device=device, dtype=torch.long)
        )

        # Tokens 1..M: Active Region Tokens (strictly permutation-equivariant — NO slot index!)
        reg_parts = [
            box_t * c_in_b * box_obs_flag,
            box_obs_flag,
            (cap_h_t * c_in_m * cap_h_obs_flag).unsqueeze(-1),
            cap_h_obs_flag.unsqueeze(-1),
            border_sc * border_sc_flag,
            border_sc_flag,
        ]
        if self.use_box_sc:
            bsc = (
                box_sc
                if box_sc is not None
                else torch.zeros((bsz, max_m, 4), device=device, dtype=dtype)
            )
            bsc_f = (
                box_sc_flag
                if box_sc_flag is not None
                else torch.zeros((bsz, max_m, 1), device=device, dtype=dtype)
            )
            reg_parts.extend([bsc * bsc_f, bsc_f])
        reg_cont = torch.cat(reg_parts, dim=-1)
        reg_tok = (
            self.region_in_proj(reg_cont)
            + self.role_emb(role_ids)
            + self.role_family_emb(role_family_ids)
            + self.mult_emb(role_mult.clamp(0, MAX_ROLE_MULTIPLICITY))
            + self.token_type_emb(torch.ones((1, 1), device=device, dtype=torch.long))
        )
        if self.config.use_region_kind_cond:
            reg_tok = reg_tok + self.kind_emb(kind_ids)
        reg_tok = reg_tok * active_mask.unsqueeze(-1).to(dtype)

        # Optional pairwise relative-geometry edge embeddings for region-to-region attention
        edge_feat: torch.Tensor | None = None
        pair_ok: torch.Tensor | None = None
        if self.geo_edge_enc is not None and max_m > 0:
            # Prefer clean self-conditioned boxes when active; otherwise EDM signal estimate
            bx_from_t = 0.5 * (c_skip.view(bsz, 1, 1) * box_t + 1.0)
            full_t_valid = (box_obs_flag > 0.5).all(dim=-1) & active_mask
            if box_sc is not None and box_sc_flag is not None:
                sc_on = (box_sc_flag.squeeze(-1) > 0.5) & active_mask
                bx_geo = torch.where(sc_on.unsqueeze(-1), box_sc, bx_from_t)
                geo_valid = sc_on | full_t_valid
            else:
                bx_geo = bx_from_t
                geo_valid = full_t_valid
            edge_raw, pair_ok = _compute_pairwise_geo_features(bx_geo, geo_valid, role_ids)
            edge_feat = self.geo_edge_enc(edge_raw) * pair_ok.unsqueeze(-1).to(dtype)

        # Tokens M+1..M+14: Table Column Tokens (7 cargo + 7 freight)
        include_tables = self.config.mode == "full_v2"
        if include_tables:
            tab_in = torch.stack(
                [
                    table_x_t * c_in_b * table_x_obs_flag,
                    table_x_obs_flag,
                    table_used_cond * table_used_flag,
                    table_used_flag,
                ],
                dim=-1,
            ).reshape(bsz, 2 * TABLE_SLOTS, 4)
            fam_idx = torch.tensor(
                [0] * TABLE_SLOTS + [1] * TABLE_SLOTS, device=device, dtype=torch.long
            ).unsqueeze(0)
            slot_idx = (
                torch.arange(TABLE_SLOTS, device=device, dtype=torch.long).repeat(2).unsqueeze(0)
            )
            ttype_idx = torch.tensor(
                [2] * TABLE_SLOTS + [3] * TABLE_SLOTS, device=device, dtype=torch.long
            ).unsqueeze(0)
            tab_tok = (
                self.table_in_proj(tab_in)
                + self.table_family_emb(fam_idx)
                + self.table_slot_emb(slot_idx)
                + self.token_type_emb(ttype_idx)
            )
            seq = torch.cat([page_tok, reg_tok, tab_tok], dim=1)
            valid_mask = torch.cat(
                [
                    torch.ones((bsz, 1), device=device, dtype=torch.bool),
                    active_mask,
                    torch.ones((bsz, 2 * TABLE_SLOTS), device=device, dtype=torch.bool),
                ],
                dim=1,
            )
        else:
            seq = torch.cat([page_tok, reg_tok], dim=1)
            valid_mask = torch.cat(
                [torch.ones((bsz, 1), device=device, dtype=torch.bool), active_mask],
                dim=1,
            )

        for block in self.blocks:
            seq = block(
                seq,
                cond,
                valid_mask,
                edge_feat=edge_feat,
                pair_ok=pair_ok,
                n_reg=max_m,
            )

        shift_f, scale_f = self.final_ada(cond).chunk(2, dim=-1)
        seq = self.final_norm(seq) * (1.0 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1)
        seq = seq * valid_mask.unsqueeze(-1).to(dtype)

        h_page = seq[:, 0]
        h_reg = seq[:, 1 : 1 + max_m]

        cs_m, co_m, csv_m, cov_m = (
            c_skip.view(bsz, 1),
            c_out.view(bsz, 1),
            c_skip_v.view(bsz, 1),
            c_out_v.view(bsz, 1),
        )
        cs_b, co_b, csv_b, cov_b = (
            c_skip.view(bsz, 1, 1),
            c_out.view(bsz, 1, 1),
            c_skip_v.view(bsz, 1, 1),
            c_out_v.view(bsz, 1, 1),
        )

        v_aspect, v_aspect_vel = _apply_edm_head(
            self.head_v_aspect(h_page), aspect_t, aspect_obs_flag, cs_m, co_m, csv_m, cov_m
        )
        v_box, v_box_vel = _apply_edm_head(
            self.head_v_box(h_reg), box_t, box_obs_flag, cs_b, co_b, csv_b, cov_b
        )
        v_cap_h, v_cap_h_vel = _apply_edm_head(
            self.head_v_cap_h(h_reg).squeeze(-1), cap_h_t, cap_h_obs_flag, cs_m, co_m, csv_m, cov_m
        )
        border_logits = self.head_border(h_reg)
        chrome_logits = self.head_chrome(h_reg)
        placement_logits = self.head_placement(h_reg)
        line_bucket_logits = self.head_line_bucket(h_reg)
        orientation_logits = self.head_orientation(h_reg)

        if include_tables:
            h_tab = seq[:, 1 + max_m :].reshape(bsz, 2, TABLE_SLOTS, -1)
            table_used_logits = self.head_table_used(h_tab).squeeze(-1)
            v_table_x, v_table_x_vel = _apply_edm_head(
                self.head_v_table_x(h_tab).squeeze(-1),
                table_x_t,
                table_x_obs_flag,
                cs_b,
                co_b,
                csv_b,
                cov_b,
            )
            table_hdr_div_logits = self.head_table_hdr_div(h_tab).squeeze(-1)
            table_body_div_logits = self.head_table_body_div(h_tab).squeeze(-1)
        else:
            zeros_tab = torch.zeros((bsz, 2, TABLE_SLOTS), device=device, dtype=dtype)
            table_used_logits = zeros_tab
            v_table_x = zeros_tab
            v_table_x_vel = zeros_tab
            table_hdr_div_logits = zeros_tab
            table_body_div_logits = zeros_tab

        return FlowV7Outputs(
            v_box=v_box,
            v_box_vel=v_box_vel,
            v_aspect=v_aspect,
            v_aspect_vel=v_aspect_vel,
            v_cap_h=v_cap_h,
            v_cap_h_vel=v_cap_h_vel,
            border_logits=border_logits,
            chrome_logits=chrome_logits,
            placement_logits=placement_logits,
            line_bucket_logits=line_bucket_logits,
            orientation_logits=orientation_logits,
            table_used_logits=table_used_logits,
            v_table_x=v_table_x,
            v_table_x_vel=v_table_x_vel,
            table_hdr_div_logits=table_hdr_div_logits,
            table_body_div_logits=table_body_div_logits,
        )


def _safe_masked_copy(target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Copy ONLY observed entries (`mask == True`) into a zero tensor — 100% NaN-gradient safe!"""
    out = torch.zeros_like(target)
    if mask.any():
        out[mask] = target[mask]
    return out


def compute_flow_v7_loss(
    model: RoleConditionedFlowV7DiT,
    batch: FlowV7Batch,
    *,
    t: torch.Tensor,  # [B] in (0, 1)
    z_box: torch.Tensor,  # [B, M, 4]
    z_aspect: torch.Tensor,  # [B, 1]
    z_cap_h: torch.Tensor,  # [B, M]
    z_table_x: torch.Tensor,  # [B, 2, 7]
    training: bool,
    generator: torch.Generator | None = None,
    sync_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute strictly masked OT-CFM + geometry + discrete V2 losses.

    Guarantees ZERO gradient into any `mask == False` target scalar or padded slot, even when
    hidden target storage contains `NaN`!
    """
    cfg = model.config
    bsz, max_m = batch.active_mask.shape
    device = batch.active_mask.device
    dtype = z_box.dtype

    # NaN-safe extraction of observed continuous targets
    box_m = batch.box_mask & batch.active_mask.unsqueeze(-1)
    box_x1_safe = _safe_masked_copy(batch.box_x1, box_m)
    aspect_m = batch.aspect_mask
    aspect_x1_safe = _safe_masked_copy(batch.aspect_x1, aspect_m)
    cap_h_m = batch.caption_h_mask & batch.active_mask
    cap_h_x1_safe = _safe_masked_copy(batch.caption_h_x1, cap_h_m)
    tab_x_m = batch.table_x_mask
    tab_x1_safe = _safe_masked_copy(batch.table_x1, tab_x_m)

    # Linear OT-CFM interpolation strictly on observed coordinates in centered u = 2*x1 - 1 space
    t_b = t.view(bsz, 1, 1)
    t_m = t.view(bsz, 1)
    box_t = torch.zeros_like(z_box)
    if box_m.any():
        u1_box = 2.0 * box_x1_safe - 1.0
        box_t_all = (1.0 - t_b) * z_box + t_b * u1_box
        box_t[box_m] = box_t_all[box_m]

    aspect_t = torch.zeros_like(z_aspect)
    if aspect_m.any():
        u1_asp = 2.0 * aspect_x1_safe - 1.0
        aspect_t_all = (1.0 - t_m) * z_aspect + t_m * u1_asp
        aspect_t[aspect_m] = aspect_t_all[aspect_m]

    cap_h_t = torch.zeros_like(z_cap_h)
    if cfg.mode == "full_v2" and cap_h_m.any():
        u1_cap = 2.0 * cap_h_x1_safe - 1.0
        cap_t_all = (1.0 - t_m) * z_cap_h + t_m * u1_cap
        cap_h_t[cap_h_m] = cap_t_all[cap_h_m]

    table_x_t = torch.zeros_like(z_table_x)
    if cfg.mode == "full_v2" and tab_x_m.any():
        u1_tab = 2.0 * tab_x1_safe - 1.0
        tab_t_all = (1.0 - t_b) * z_table_x + t_b * u1_tab
        table_x_t[tab_x_m] = tab_t_all[tab_x_m]

    # CFG dropout on page conditioning controls during training
    pr_ids = batch.page_role_ids
    fs_ids = batch.form_style_ids
    fc_ids = batch.has_freight_ctrl_ids
    if training and cfg.cond_drop_prob > 0.0:
        drop_pr = torch.rand((bsz,), device=device, generator=generator) < cfg.cond_drop_prob
        drop_fs = torch.rand((bsz,), device=device, generator=generator) < cfg.cond_drop_prob
        drop_fc = torch.rand((bsz,), device=device, generator=generator) < cfg.cond_drop_prob
        pr_ids = torch.where(drop_pr, torch.zeros_like(pr_ids), pr_ids)
        fs_ids = torch.where(drop_fs, torch.zeros_like(fs_ids), fs_ids)
        fc_ids = torch.where(drop_fc, torch.zeros_like(fc_ids), fc_ids)

    # Local border self-conditioning (50% random subset of observed borders revealed as context,
    # capturing local wall-sharing signal without leaking target into itself on those exact sides!)
    border_sc = torch.zeros((bsz, max_m, 4), device=device, dtype=dtype)
    border_sc_flag = torch.zeros((bsz, max_m, 4), device=device, dtype=dtype)
    border_loss_mask = batch.border_mask & batch.active_mask.unsqueeze(-1)
    if (
        cfg.mode == "full_v2"
        and training
        and cfg.border_self_cond_prob > 0.0
        and border_loss_mask.any()
    ):
        reveal_page = (
            torch.rand((bsz, 1, 1), device=device, generator=generator) < cfg.border_self_cond_prob
        )
        # Reveal 50% of observed sides as context and compute BCE on remaining hidden sides!
        reveal_side = (
            (torch.rand((bsz, max_m, 4), device=device, generator=generator) < 0.50)
            & reveal_page
            & border_loss_mask
        )
        # Keep loss strictly on unrevealed observed sides so self-conditioning cannot copy answers
        border_sc_flag = reveal_side.to(dtype)
        border_sc = _safe_masked_copy(batch.border_present, reveal_side)
        # Only mask out revealed sides when at least one unrevealed side remains on the batch
        candidate_loss_mask = border_loss_mask & (~reveal_side)
        if candidate_loss_mask.any():
            border_loss_mask = candidate_loss_mask

    # Table used conditioning (reveal 0.0/0.0 when unobserved; never leak target into itself)
    tab_used_cond = torch.zeros((bsz, 2, TABLE_SLOTS), device=device, dtype=dtype)
    tab_used_flag = torch.zeros((bsz, 2, TABLE_SLOTS), device=device, dtype=dtype)
    box_obs_f = box_m.to(dtype)
    asp_obs_f = aspect_m.to(dtype)
    cap_obs_f = cap_h_m.to(dtype) if cfg.mode == "full_v2" else torch.zeros_like(cap_h_t)
    tab_obs_f = tab_x_m.to(dtype) if cfg.mode == "full_v2" else torch.zeros_like(table_x_t)

    # Analog-Bits / LayoutFlow iterative box self-conditioning (50% of training rows):
    # First pass runs strictly under no_grad on masked inputs (zero hidden-target leakage!)
    # and feeds the model's own predicted (imperfect) boxes into pairwise geometric attention,
    # directly curing exposure bias on overlaps and shared-wall alignment!
    box_sc = torch.zeros((bsz, max_m, 4), device=device, dtype=dtype)
    box_sc_flag = torch.zeros((bsz, max_m, 1), device=device, dtype=dtype)
    if training and cfg.box_self_cond_prob > 0.0:
        use_sc = torch.rand((bsz,), device=device, generator=generator) < cfg.box_self_cond_prob
        if use_sc.any():
            sc_idx = use_sc.nonzero(as_tuple=False).squeeze(-1)
            with torch.no_grad():
                out_sc = model(
                    t=t[sc_idx],
                    active_mask=batch.active_mask[sc_idx],
                    role_ids=batch.role_ids[sc_idx],
                    role_family_ids=batch.role_family_ids[sc_idx],
                    kind_ids=batch.kind_ids[sc_idx],
                    role_mult=batch.role_mult[sc_idx],
                    page_role_ids=pr_ids[sc_idx],
                    form_style_ids=fs_ids[sc_idx],
                    has_freight_ctrl_ids=fc_ids[sc_idx],
                    box_t=box_t[sc_idx],
                    box_obs_flag=box_obs_f[sc_idx],
                    aspect_t=aspect_t[sc_idx],
                    aspect_obs_flag=asp_obs_f[sc_idx],
                    cap_h_t=cap_h_t[sc_idx],
                    cap_h_obs_flag=cap_obs_f[sc_idx],
                    border_sc=border_sc[sc_idx],
                    border_sc_flag=border_sc_flag[sc_idx],
                    table_x_t=table_x_t[sc_idx],
                    table_x_obs_flag=tab_obs_f[sc_idx],
                    table_used_cond=tab_used_cond[sc_idx],
                    table_used_flag=tab_used_flag[sc_idx],
                )
            box_sc[sc_idx] = out_sc.v_box.detach().clamp(-0.2, 1.2)
            box_sc_flag[sc_idx] = batch.active_mask[sc_idx].unsqueeze(-1).to(dtype)

    out = model(
        t=t,
        active_mask=batch.active_mask,
        role_ids=batch.role_ids,
        role_family_ids=batch.role_family_ids,
        kind_ids=batch.kind_ids,
        role_mult=batch.role_mult,
        page_role_ids=pr_ids,
        form_style_ids=fs_ids,
        has_freight_ctrl_ids=fc_ids,
        box_t=box_t,
        box_obs_flag=box_obs_f,
        aspect_t=aspect_t,
        aspect_obs_flag=asp_obs_f,
        cap_h_t=cap_h_t,
        cap_h_obs_flag=cap_obs_f,
        border_sc=border_sc,
        border_sc_flag=border_sc_flag,
        table_x_t=table_x_t,
        table_x_obs_flag=tab_obs_f,
        table_used_cond=tab_used_cond,
        table_used_flag=tab_used_flag,
        box_sc=box_sc if cfg.box_self_cond_prob > 0.0 else None,
        box_sc_flag=box_sc_flag if cfg.box_self_cond_prob > 0.0 else None,
    )

    zero = torch.zeros((), device=device, dtype=dtype)
    metrics_t: dict[str, torch.Tensor] = {}

    # Exact EDM unit-variance loss weight: w_edm(t) = ((1-t)^2 + t^2 * sd^2) / (1.35 * sd^2)
    # Cancels c_out_v(t)^2 = sd^2 / var_ut so F_theta gets exact unit weight across all t
    # instead of 3.6x over-weighting unlearnable high-t noise!
    if cfg.edm_unit_var_vel_weight:
        sd2 = _EDM_SIGMA_DATA * _EDM_SIGMA_DATA
        w_edm = (((1.0 - t) ** 2) + (t * t) * sd2) / (1.35 * sd2)  # [B], E[w_edm] ~ 1.0
    else:
        w_edm = torch.ones_like(t)
    w_edm_box = w_edm.view(bsz, 1, 1).expand(bsz, max_m, 4)
    w_edm_asp = w_edm.view(bsz, 1)
    w_edm_reg = w_edm.view(bsz, 1).expand(bsz, max_m)
    w_edm_tab = w_edm.view(bsz, 1, 1).expand(bsz, 2, TABLE_SLOTS)

    # Auxiliary geometry terms are gated by t^2 (near-zero at noisy low t, full strength near t=1).
    t_sq_reg = (t * t).view(bsz, 1).expand(bsz, max_m)

    # 1. Exact u-space velocity MSE on observed box coordinates (100% NaN-safe boolean indexing!)
    x1_hat = out.v_box
    if box_m.any():
        v_targ_box = (2.0 * batch.box_x1[box_m] - 1.0) - z_box[box_m]
        sq_box = (out.v_box_vel[box_m] - v_targ_box) ** 2
        loss_box_vel = (w_edm_box[box_m] * sq_box).mean()
    else:
        loss_box_vel = zero
    metrics_t["loss_box_vel"] = loss_box_vel.detach()

    # 1b. t^2-gated Scale-invariant GIoU + direct width/height L1 on full boxes
    full_box_m = box_m.all(dim=-1)  # [B, M]
    if full_box_m.any() and cfg.giou_weight > 0.0:
        giou_vals = _generalized_box_iou(x1_hat[full_box_m], batch.box_x1[full_box_m])
        loss_giou = (t_sq_reg[full_box_m] * (1.0 - giou_vals)).mean()
    else:
        loss_giou = zero
    metrics_t["loss_giou"] = loss_giou.detach()

    if full_box_m.any() and cfg.size_l1_weight > 0.0:
        p_full = x1_hat[full_box_m]
        g_full = batch.box_x1[full_box_m]
        gw = (g_full[:, 2] - g_full[:, 0]).clamp(min=0.01)
        gh = (g_full[:, 3] - g_full[:, 1]).clamp(min=0.01)
        dw = (p_full[:, 2] - p_full[:, 0] - gw).abs()
        dh = (p_full[:, 3] - p_full[:, 1] - gh).abs()
        if cfg.relative_size_loss:
            # Scale-invariant size protection so thin 0.03-tall boxes cannot be pancaked vertically!
            dw = dw / (gw + 0.03)
            dh = dh / (gh + 0.02)
        loss_size = (t_sq_reg[full_box_m] * (dw + dh)).mean()
    else:
        loss_size = zero
    metrics_t["loss_size"] = loss_size.detach()

    # 1c. t^2-gated Translation-invariant Shared-Wall & Grid-Alignment loss on observed real edges!
    # Teaches self-attention to snap column margins and touching seams flush (zero mode collapse,
    # directly closing the x_snap/y_snap gap and reducing shared-wall overlap collisions).
    if max_m >= 2 and cfg.align_weight > 0.0 and box_m.any():
        align_tol = 0.008
        triu = torch.triu(
            torch.ones((max_m, max_m), device=device, dtype=torch.bool), diagonal=1
        ).unsqueeze(0)
        with torch.no_grad():
            gt_s = box_x1_safe.detach()
            mx1, my1, mx2, my2 = (box_m[..., c] for c in range(4))
            # Vertical span overlap for touching-x seams; horizontal span for touching-y
            v_span_ok = (my1[:, :, None] & my2[:, :, None] & my1[:, None, :] & my2[:, None, :]) & (
                (
                    torch.minimum(gt_s[:, :, None, 3], gt_s[:, None, :, 3])
                    - torch.maximum(gt_s[:, :, None, 1], gt_s[:, None, :, 1])
                )
                > 0.01
            )
            h_span_ok = (mx1[:, :, None] & mx2[:, :, None] & mx1[:, None, :] & mx2[:, None, :]) & (
                (
                    torch.minimum(gt_s[:, :, None, 2], gt_s[:, None, :, 2])
                    - torch.maximum(gt_s[:, :, None, 0], gt_s[:, None, :, 0])
                )
                > 0.01
            )
            gx1, gy1, gx2, gy2 = (gt_s[..., c] for c in range(4))
            d_x1x1 = gx1[:, :, None] - gx1[:, None, :]
            d_x2x2 = gx2[:, :, None] - gx2[:, None, :]
            d_x2x1 = gx2[:, :, None] - gx1[:, None, :]
            d_x1x2 = gx1[:, :, None] - gx2[:, None, :]
            d_y1y1 = gy1[:, :, None] - gy1[:, None, :]
            d_y2y2 = gy2[:, :, None] - gy2[:, None, :]
            d_y2y1 = gy2[:, :, None] - gy1[:, None, :]
            d_y1y2 = gy1[:, :, None] - gy2[:, None, :]

            m_x1x1 = triu & mx1[:, :, None] & mx1[:, None, :] & (d_x1x1.abs() < align_tol)
            m_x2x2 = triu & mx2[:, :, None] & mx2[:, None, :] & (d_x2x2.abs() < align_tol)
            m_x2x1 = triu & v_span_ok & (d_x2x1.abs() < align_tol)
            m_x1x2 = triu & v_span_ok & (d_x1x2.abs() < align_tol)
            m_y1y1 = triu & my1[:, :, None] & my1[:, None, :] & (d_y1y1.abs() < align_tol)
            m_y2y2 = triu & my2[:, :, None] & my2[:, None, :] & (d_y2y2.abs() < align_tol)
            m_y2y1 = triu & h_span_ok & (d_y2y1.abs() < align_tol)
            m_y1y2 = triu & h_span_ok & (d_y1y2.abs() < align_tol)

        px1, py1, px2, py2 = (x1_hat[..., c] for c in range(4))
        t_sq_pair = (t * t).view(bsz, 1, 1)
        align_sum = zero
        align_cnt = zero
        for p_diff, g_diff, m_pair in (
            (px1[:, :, None] - px1[:, None, :], d_x1x1, m_x1x1),
            (px2[:, :, None] - px2[:, None, :], d_x2x2, m_x2x2),
            (px2[:, :, None] - px1[:, None, :], d_x2x1, m_x2x1),
            (px1[:, :, None] - px2[:, None, :], d_x1x2, m_x1x2),
            (py1[:, :, None] - py1[:, None, :], d_y1y1, m_y1y1),
            (py2[:, :, None] - py2[:, None, :], d_y2y2, m_y2y2),
            (py2[:, :, None] - py1[:, None, :], d_y2y1, m_y2y1),
            (py1[:, :, None] - py2[:, None, :], d_y1y2, m_y1y2),
        ):
            if m_pair.any():
                # Exact L1 (no quadratic dead-zone near 0) snaps shared walls flush within <0.003!
                err = (p_diff[m_pair] - g_diff[m_pair]).abs()
                w_p = t_sq_pair.expand_as(m_pair)[m_pair]
                align_sum = align_sum + (err * w_p).sum()
                align_cnt = align_cnt + w_p.new_tensor(float(err.numel()))
        loss_align = align_sum / align_cnt.clamp(min=1.0)
    else:
        loss_align = zero
    metrics_t["loss_align"] = loss_align.detach()

    # 2. Exact u-space velocity MSE on aspect ratio
    if aspect_m.any():
        v_targ_asp = (2.0 * batch.aspect_x1[aspect_m] - 1.0) - z_aspect[aspect_m]
        loss_aspect = (
            w_edm_asp[aspect_m] * ((out.v_aspect_vel[aspect_m] - v_targ_asp) ** 2)
        ).mean()
    else:
        loss_aspect = zero
    metrics_t["loss_aspect"] = loss_aspect.detach()

    # 3a. One-sided bounds inequality hinge directly on clean `x1_hat`!
    bnd_m = batch.bounds_mask & (~box_m) & batch.active_mask.unsqueeze(-1)
    if bnd_m.any() and cfg.bounds_hinge_weight > 0.0:
        sign = torch.tensor([1.0, 1.0, -1.0, -1.0], device=device, dtype=dtype).view(1, 1, 4)
        viol = F.relu(sign * (x1_hat - _safe_masked_copy(batch.bounds_val, bnd_m)))
        w_bnd = t_sq_reg.unsqueeze(-1).expand_as(viol)
        loss_bounds = (w_bnd[bnd_m] * viol[bnd_m]).mean()
    else:
        loss_bounds = zero
    metrics_t["loss_bounds"] = loss_bounds.detach()

    # 3b. Frame + minimum non-collapse hinge grounded in real V2 p005/p02 quantiles (0.024, 0.014)
    if batch.active_mask.any() and cfg.order_hinge_weight > 0.0:
        min_w = 0.024
        min_h = 0.014
        w_viol = F.relu(min_w - (x1_hat[..., 2] - x1_hat[..., 0]))
        h_viol = F.relu(min_h - (x1_hat[..., 3] - x1_hat[..., 1]))
        frame_viol = (
            F.relu(-x1_hat[..., 0])
            + F.relu(-x1_hat[..., 1])
            + F.relu(x1_hat[..., 2] - 1.0)
            + F.relu(x1_hat[..., 3] - 1.0)
        )
        ord_per_box = (w_viol + h_viol + frame_viol) * t_sq_reg
        loss_order = ord_per_box[batch.active_mask].mean()
    else:
        loss_order = zero
    metrics_t["loss_order"] = loss_order.detach()

    # 3c. t^3-gated per-box symmetric overlap loss (active only once layout mode resolves,
    # preventing noisy low-t box shrinkage while keeping shared-wall touching at exact 0.0!)
    pair_m = batch.disjoint_pair_mask  # [B, M, M]
    if pair_m.any() and cfg.overlap_weight > 0.0:
        ax1 = x1_hat[:, :, None, 0]
        ay1 = x1_hat[:, :, None, 1]
        ax2 = x1_hat[:, :, None, 2]
        ay2 = x1_hat[:, :, None, 3]
        bx1 = x1_hat[:, None, :, 0]
        by1 = x1_hat[:, None, :, 1]
        bx2 = x1_hat[:, None, :, 2]
        by2 = x1_hat[:, None, :, 3]
        inter_w = F.relu(torch.minimum(ax2, bx2) - torch.maximum(ax1, bx1))
        inter_h = F.relu(torch.minimum(ay2, by2) - torch.maximum(ay1, by1))
        inter_area = inter_w * inter_h
        area_a = F.relu(ax2 - ax1) * F.relu(ay2 - ay1) + 1e-4
        area_b = F.relu(bx2 - bx1) * F.relu(by2 - by1) + 1e-4
        if cfg.overlap_containment_mode:
            # GT-area normalized containment overlap: 10x stronger on small headers/totals inside
            # cargo_canvas without creating denominator-gaming collapse gradients!
            gt_w = F.relu(box_x1_safe[..., 2] - box_x1_safe[..., 0])
            gt_h = F.relu(box_x1_safe[..., 3] - box_x1_safe[..., 1])
            gt_area = (gt_w * gt_h).detach() + 1e-4
            ov_sym = (
                0.5 * (inter_area / gt_area[:, :, None] + inter_area / gt_area[:, None, :])
            ).clamp(max=1.5)
        else:
            ov_sym = inter_area / (area_a + area_b - inter_area + 1e-4)
        ov_term = ov_sym * pair_m.to(dtype)
        n_active_per_page = batch.active_mask.sum(dim=1).clamp(min=1).to(dtype)  # [B]
        has_pairs = pair_m.any(dim=(1, 2))  # [B]
        t_ov_gate = t.pow(int(cfg.overlap_t_power))
        per_page_ov = (ov_term.sum(dim=(1, 2)) / n_active_per_page) * t_ov_gate
        loss_overlap = per_page_ov[has_pairs].mean()
    else:
        loss_overlap = zero
    metrics_t["loss_overlap"] = loss_overlap.detach()

    total_loss = (
        cfg.box_vel_weight * loss_box_vel
        + cfg.giou_weight * loss_giou
        + cfg.size_l1_weight * loss_size
        + cfg.align_weight * loss_align
        + cfg.aspect_vel_weight * loss_aspect
        + cfg.bounds_hinge_weight * loss_bounds
        + cfg.order_hinge_weight * loss_order
        + cfg.overlap_weight * loss_overlap
    )

    # 4. Full V2 auxiliary heads (borders, chrome, placement, caption_h, buckets, orient, tables)
    # Discrete heads are gated by t^2 (they are queried at clean t=1.0 during sampling, never at
    # noisy low t) with 0.05 label smoothing to prevent logit explosion & preserve controls!
    if cfg.mode == "full_v2":
        t_sq_3d = (t * t).view(bsz, 1, 1)
        if cap_h_m.any():
            v_targ_cap = (2.0 * batch.caption_h_x1[cap_h_m] - 1.0) - z_cap_h[cap_h_m]
            loss_cap_h = (
                w_edm_reg[cap_h_m] * ((out.v_cap_h_vel[cap_h_m] - v_targ_cap) ** 2)
            ).mean()
        else:
            loss_cap_h = zero
        if border_loss_mask.any():
            b_targ = batch.border_present[border_loss_mask] * 0.95 + 0.025
            b_w = t_sq_3d.expand_as(border_loss_mask)[border_loss_mask]
            loss_border = (
                F.binary_cross_entropy_with_logits(
                    out.border_logits[border_loss_mask], b_targ, reduction="none"
                )
                * b_w
            ).mean()
        else:
            loss_border = zero

        ch_m = batch.chrome_mask & batch.active_mask
        loss_chrome = (
            (
                F.cross_entropy(
                    out.chrome_logits[ch_m],
                    batch.chrome_ids[ch_m],
                    label_smoothing=0.05,
                    reduction="none",
                )
                * t_sq_reg[ch_m]
            ).mean()
            if ch_m.any()
            else zero
        )
        pl_m = batch.placement_mask & batch.active_mask
        loss_place = (
            (
                F.cross_entropy(
                    out.placement_logits[pl_m],
                    batch.placement_ids[pl_m],
                    label_smoothing=0.05,
                    reduction="none",
                )
                * t_sq_reg[pl_m]
            ).mean()
            if pl_m.any()
            else zero
        )
        lb_m = batch.line_bucket_mask & batch.active_mask
        loss_lb = (
            (
                F.cross_entropy(
                    out.line_bucket_logits[lb_m],
                    batch.line_bucket_ids[lb_m],
                    label_smoothing=0.05,
                    reduction="none",
                )
                * t_sq_reg[lb_m]
            ).mean()
            if lb_m.any()
            else zero
        )
        or_m = batch.orientation_mask & batch.active_mask
        loss_or = (
            (
                F.cross_entropy(
                    out.orientation_logits[or_m],
                    batch.orientation_ids[or_m],
                    label_smoothing=0.05,
                    reduction="none",
                )
                * t_sq_reg[or_m]
            ).mean()
            if or_m.any()
            else zero
        )

        tu_m = batch.table_used_mask
        if tu_m.any():
            tu_targ = batch.table_used[tu_m] * 0.95 + 0.025
            tu_w = t_sq_3d.expand_as(tu_m)[tu_m]
            loss_tab_used = (
                F.binary_cross_entropy_with_logits(
                    out.table_used_logits[tu_m], tu_targ, reduction="none"
                )
                * tu_w
            ).mean()
        else:
            loss_tab_used = zero
        if tab_x_m.any():
            v_targ_tab = (2.0 * batch.table_x1[tab_x_m] - 1.0) - z_table_x[tab_x_m]
            loss_tab_x = (
                w_edm_tab[tab_x_m] * ((out.v_table_x_vel[tab_x_m] - v_targ_tab) ** 2)
            ).mean()
        else:
            loss_tab_x = zero

        th_m = batch.table_hdr_div_mask
        tb_m = batch.table_body_div_mask
        if th_m.any():
            th_targ = batch.table_hdr_div[th_m] * 0.95 + 0.025
            th_w = t_sq_3d.expand_as(th_m)[th_m]
            loss_tab_hdr = (
                F.binary_cross_entropy_with_logits(
                    out.table_hdr_div_logits[th_m], th_targ, reduction="none"
                )
                * th_w
            ).mean()
        else:
            loss_tab_hdr = zero
        if tb_m.any():
            tb_targ = batch.table_body_div[tb_m] * 0.95 + 0.025
            tb_w = t_sq_3d.expand_as(tb_m)[tb_m]
            loss_tab_body = (
                F.binary_cross_entropy_with_logits(
                    out.table_body_div_logits[tb_m], tb_targ, reduction="none"
                )
                * tb_w
            ).mean()
        else:
            loss_tab_body = zero
        loss_tab_div = 0.5 * (loss_tab_hdr + loss_tab_body)

        total_loss = (
            total_loss
            + cfg.caption_h_vel_weight * loss_cap_h
            + cfg.border_bce_weight * loss_border
            + cfg.chrome_ce_weight * loss_chrome
            + cfg.placement_ce_weight * loss_place
            + cfg.line_bucket_ce_weight * loss_lb
            + cfg.orientation_ce_weight * loss_or
            + cfg.table_used_bce_weight * loss_tab_used
            + cfg.table_x_vel_weight * loss_tab_x
            + cfg.table_div_bce_weight * loss_tab_div
        )
        metrics_t.update(
            {
                "loss_cap_h": loss_cap_h.detach(),
                "loss_border": loss_border.detach(),
                "loss_chrome": loss_chrome.detach(),
                "loss_place": loss_place.detach(),
                "loss_line_bucket": loss_lb.detach(),
                "loss_orientation": loss_or.detach(),
                "loss_tab_used": loss_tab_used.detach(),
                "loss_tab_x": loss_tab_x.detach(),
                "loss_tab_div": loss_tab_div.detach(),
            }
        )

    metrics_t["loss_total"] = total_loss.detach()
    if sync_metrics:
        return total_loss, {k: float(v.item()) for k, v in metrics_t.items()}
    return total_loss, metrics_t


def compute_raw_geometry_diagnostics(
    boxes: list[tuple[float, float, float, float]],
    is_sidebar: list[bool],
    *,
    overlap_thresh: float = 0.005,
    bounds_tol: float = 0.005,
) -> tuple[bool, int, float, int]:
    """Compute raw (pre-repair!) validity, overlap count, max overlap fraction, and OOB count."""
    n = len(boxes)
    oob = 0
    for x1, y1, x2, y2 in boxes:
        if (
            x2 <= x1 + 1e-4
            or y2 <= y1 + 1e-4
            or x1 < -bounds_tol
            or y1 < -bounds_tol
            or x2 > 1.0 + bounds_tol
            or y2 > 1.0 + bounds_tol
        ):
            oob += 1

    ov_pairs = 0
    max_ov = 0.0
    for i in range(n):
        if is_sidebar[i]:
            continue
        ax1, ay1, ax2, ay2 = boxes[i]
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        for j in range(i + 1, n):
            if is_sidebar[j]:
                continue
            bx1, by1, bx2, by2 = boxes[j]
            iw = min(ax2, bx2) - max(ax1, bx1)
            ih = min(ay2, by2) - max(ay1, by1)
            if iw > 0.0 and ih > 0.0:
                area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
                frac = (iw * ih) / min(area_a, area_b)
                if frac > max_ov:
                    max_ov = frac
                if frac > overlap_thresh:
                    ov_pairs += 1

    raw_valid = (oob == 0) and (ov_pairs == 0)
    return raw_valid, ov_pairs, max_ov, oob


@torch.no_grad()
def sample_flow_v7_heun(
    model: RoleConditionedFlowV7DiT,
    *,
    role_ids: torch.Tensor,  # [B, M] long
    role_family_ids: torch.Tensor,  # [B, M] long
    kind_ids: torch.Tensor,  # [B, M] long
    role_mult: torch.Tensor,  # [B, M] long
    active_mask: torch.Tensor,  # [B, M] bool
    page_role_ids: torch.Tensor,  # [B] long
    form_style_ids: torch.Tensor,  # [B] long
    has_freight_ctrl_ids: torch.Tensor,  # [B] long
    steps: int | None = None,
    cfg_scale: float | None = None,
    seed: int = 7001,
    init_noise: dict[str, torch.Tensor] | None = None,
    pin_box_mask: torch.Tensor | None = None,  # [B, M, 4] bool for exact masked inpainting
    pin_box_values: torch.Tensor | None = None,  # [B, M, 4] float
    form_id_prefix: str = "flow_v7",
) -> list[GeneratedBlankForm]:
    """Generate blank B/L forms via 2nd-order Heun ODE with CFG & optional inpainting."""
    model.eval()
    cfg = model.config
    n_steps = int(steps if steps is not None else cfg.ode_steps)
    guidance = float(cfg_scale if cfg_scale is not None else cfg.cfg_scale)
    bsz, max_m = active_mask.shape
    device = active_mask.device
    dtype = next(model.parameters()).dtype

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if init_noise is not None:
        x_box = init_noise["box"].to(device=device, dtype=dtype).clone()
        x_asp = init_noise["aspect"].to(device=device, dtype=dtype).clone()
        x_caph = init_noise["cap_h"].to(device=device, dtype=dtype).clone()
        x_tab = init_noise["table_x"].to(device=device, dtype=dtype).clone()
    else:
        x_box = torch.randn((bsz, max_m, 4), device=device, dtype=dtype, generator=gen)
        x_asp = torch.randn((bsz, 1), device=device, dtype=dtype, generator=gen)
        x_caph = torch.randn((bsz, max_m), device=device, dtype=dtype, generator=gen)
        x_tab = torch.randn((bsz, 2, TABLE_SLOTS), device=device, dtype=dtype, generator=gen)

    z0_box = x_box.clone()
    box_obs = active_mask.unsqueeze(-1).expand(-1, -1, 4).to(dtype)
    asp_obs = torch.ones((bsz, 1), device=device, dtype=dtype)
    caph_obs = active_mask.to(dtype) if cfg.mode == "full_v2" else torch.zeros_like(x_caph)
    tab_obs = (
        torch.ones((bsz, 2, TABLE_SLOTS), device=device, dtype=dtype)
        if cfg.mode == "full_v2"
        else torch.zeros_like(x_tab)
    )
    zero_sc = torch.zeros((bsz, max_m, 4), device=device, dtype=dtype)
    zero_tab = torch.zeros((bsz, 2, TABLE_SLOTS), device=device, dtype=dtype)

    has_cond = bool(
        (page_role_ids != 0).any()
        or (form_style_ids != 0).any()
        or (has_freight_ctrl_ids != 0).any()
    )
    use_cfg = guidance != 1.0 and has_cond

    u_pin_box = (2.0 * pin_box_values - 1.0) if pin_box_values is not None else None

    def _apply_pin_u(u_bx: torch.Tensor, t_val: float) -> torch.Tensor:
        if pin_box_mask is None or u_pin_box is None:
            return u_bx
        pinned_t = (1.0 - t_val) * z0_box + t_val * u_pin_box
        return torch.where(pin_box_mask, pinned_t, u_bx)

    def _predict_x1(
        t_val: float,
        u_bx: torch.Tensor,
        u_asp: torch.Tensor,
        u_ch: torch.Tensor,
        u_tx: torch.Tensor,
        b_sc: torch.Tensor = zero_sc,
        b_sc_f: torch.Tensor = zero_sc,
        bx_sc: torch.Tensor | None = None,
        bx_sc_f: torch.Tensor | None = None,
    ) -> FlowV7Outputs:
        t_vec = torch.full((bsz,), t_val, device=device, dtype=dtype)
        out_c = model(
            t=t_vec,
            active_mask=active_mask,
            role_ids=role_ids,
            role_family_ids=role_family_ids,
            kind_ids=kind_ids,
            role_mult=role_mult,
            page_role_ids=page_role_ids,
            form_style_ids=form_style_ids,
            has_freight_ctrl_ids=has_freight_ctrl_ids,
            box_t=u_bx,
            box_obs_flag=box_obs,
            aspect_t=u_asp,
            aspect_obs_flag=asp_obs,
            cap_h_t=u_ch,
            cap_h_obs_flag=caph_obs,
            border_sc=b_sc,
            border_sc_flag=b_sc_f,
            table_x_t=u_tx,
            table_x_obs_flag=tab_obs,
            table_used_cond=zero_tab,
            table_used_flag=zero_tab,
            box_sc=bx_sc,
            box_sc_flag=bx_sc_f,
        )
        if not use_cfg:
            return out_c
        out_u = model(
            t=t_vec,
            active_mask=active_mask,
            role_ids=role_ids,
            role_family_ids=role_family_ids,
            kind_ids=kind_ids,
            role_mult=role_mult,
            page_role_ids=torch.zeros_like(page_role_ids),
            form_style_ids=torch.zeros_like(form_style_ids),
            has_freight_ctrl_ids=torch.zeros_like(has_freight_ctrl_ids),
            box_t=u_bx,
            box_obs_flag=box_obs,
            aspect_t=u_asp,
            aspect_obs_flag=asp_obs,
            cap_h_t=u_ch,
            cap_h_obs_flag=caph_obs,
            border_sc=b_sc,
            border_sc_flag=b_sc_f,
            table_x_t=u_tx,
            table_x_obs_flag=tab_obs,
            table_used_cond=zero_tab,
            table_used_flag=zero_tab,
            box_sc=bx_sc,
            box_sc_flag=bx_sc_f,
        )
        # Exact linear velocity-space CFG (`c_skip_v * u_t` cancels cleanly in `out_c - out_u`!)
        return FlowV7Outputs(
            v_box=out_u.v_box + guidance * (out_c.v_box - out_u.v_box),
            v_box_vel=out_u.v_box_vel + guidance * (out_c.v_box_vel - out_u.v_box_vel),
            v_aspect=out_u.v_aspect + guidance * (out_c.v_aspect - out_u.v_aspect),
            v_aspect_vel=out_u.v_aspect_vel + guidance * (out_c.v_aspect_vel - out_u.v_aspect_vel),
            v_cap_h=out_u.v_cap_h + guidance * (out_c.v_cap_h - out_u.v_cap_h),
            v_cap_h_vel=out_u.v_cap_h_vel + guidance * (out_c.v_cap_h_vel - out_u.v_cap_h_vel),
            border_logits=out_u.border_logits
            + guidance * (out_c.border_logits - out_u.border_logits),
            chrome_logits=out_c.chrome_logits,
            placement_logits=out_c.placement_logits,
            line_bucket_logits=out_c.line_bucket_logits,
            orientation_logits=out_c.orientation_logits,
            table_used_logits=out_u.table_used_logits
            + guidance * (out_c.table_used_logits - out_u.table_used_logits),
            v_table_x=out_u.v_table_x + guidance * (out_c.v_table_x - out_u.v_table_x),
            v_table_x_vel=out_u.v_table_x_vel
            + guidance * (out_c.v_table_x_vel - out_u.v_table_x_vel),
            table_hdr_div_logits=out_u.table_hdr_div_logits
            + guidance * (out_c.table_hdr_div_logits - out_u.table_hdr_div_logits),
            table_body_div_logits=out_u.table_body_div_logits
            + guidance * (out_c.table_body_div_logits - out_u.table_body_div_logits),
        )

    t_stop = max(0.5, min(1.0, float(cfg.ode_t_stop)))
    dt = t_stop / max(1, n_steps)
    u_box, u_asp, u_caph, u_tab = x_box, x_asp, x_caph, x_tab
    use_box_sc = cfg.box_self_cond_prob > 0.0
    sc_box_cur: torch.Tensor | None = (
        torch.zeros((bsz, max_m, 4), device=device, dtype=dtype) if use_box_sc else None
    )
    sc_flag_cur: torch.Tensor | None = (
        torch.zeros((bsz, max_m, 1), device=device, dtype=dtype) if use_box_sc else None
    )
    sc_flag_on = active_mask.unsqueeze(-1).to(dtype)

    x_box_final: torch.Tensor | None = None
    x_asp_final: torch.Tensor | None = None
    x_caph_final: torch.Tensor | None = None
    x_tab_final: torch.Tensor | None = None

    for step in range(n_steps):
        t0 = step * dt
        t1 = min(t_stop, (step + 1) * dt)
        u_box = _apply_pin_u(u_box, t0)
        o1 = _predict_x1(t0, u_box, u_asp, u_caph, u_tab, bx_sc=sc_box_cur, bx_sc_f=sc_flag_cur)
        vb1, va1, vc1, vt1 = o1.v_box_vel, o1.v_aspect_vel, o1.v_cap_h_vel, o1.v_table_x_vel
        if step == n_steps - 1:
            if t_stop < 0.999:
                # Direct clean EDM denoised readout at t_stop (avoids t->1 noise amplification!)
                x_box_final = o1.v_box
                x_asp_final = o1.v_aspect
                x_caph_final = o1.v_cap_h
                x_tab_final = o1.v_table_x
            else:
                # EDM Algorithm 1: Euler on final step to t=1.0 (avoid querying untrained t=1.0)
                u_box = u_box + dt * vb1
                u_asp = u_asp + dt * va1
                u_caph = u_caph + dt * vc1
                u_tab = u_tab + dt * vt1
            break

        sc_box_mid = o1.v_box.clamp(-0.2, 1.2) if use_box_sc else None
        sc_flag_mid = sc_flag_on if use_box_sc else None
        pred_u_box = _apply_pin_u(u_box + dt * vb1, t1)
        pred_u_asp = u_asp + dt * va1
        pred_u_caph = u_caph + dt * vc1
        pred_u_tab = u_tab + dt * vt1
        o2 = _predict_x1(
            t1,
            pred_u_box,
            pred_u_asp,
            pred_u_caph,
            pred_u_tab,
            bx_sc=sc_box_mid,
            bx_sc_f=sc_flag_mid,
        )
        vb2, va2, vc2, vt2 = o2.v_box_vel, o2.v_aspect_vel, o2.v_cap_h_vel, o2.v_table_x_vel
        u_box = u_box + 0.5 * dt * (vb1 + vb2)
        u_asp = u_asp + 0.5 * dt * (va1 + va2)
        u_caph = u_caph + 0.5 * dt * (vc1 + vc2)
        u_tab = u_tab + 0.5 * dt * (vt1 + vt2)
        if use_box_sc:
            sc_box_cur = (0.5 * (o1.v_box + o2.v_box)).clamp(-0.2, 1.2)
            sc_flag_cur = sc_flag_on

    if x_box_final is not None:
        assert x_asp_final is not None and x_caph_final is not None and x_tab_final is not None
        x_box, x_asp, x_caph, x_tab = x_box_final, x_asp_final, x_caph_final, x_tab_final
    else:
        x_box = 0.5 * (u_box + 1.0)
        x_asp = 0.5 * (u_asp + 1.0)
        x_caph = 0.5 * (u_caph + 1.0)
        x_tab = 0.5 * (u_tab + 1.0)

    if pin_box_mask is not None and pin_box_values is not None:
        x_box = torch.where(pin_box_mask, pin_box_values, x_box)

    # Final clean pass at t=1.0 in u-space for discrete attributes (+ 1 wall-coherence step!)
    u_box_clean = 2.0 * x_box - 1.0
    u_asp_clean = 2.0 * x_asp - 1.0
    u_caph_clean = 2.0 * x_caph - 1.0
    u_tab_clean = 2.0 * x_tab - 1.0
    sc_box_fin = x_box.clamp(-0.2, 1.2) if use_box_sc else None
    sc_flag_fin = sc_flag_on if use_box_sc else None
    final_out = _predict_x1(
        1.0,
        u_box_clean,
        u_asp_clean,
        u_caph_clean,
        u_tab_clean,
        bx_sc=sc_box_fin,
        bx_sc_f=sc_flag_fin,
    )
    if cfg.mode == "full_v2":
        border_probs_1 = torch.sigmoid(final_out.border_logits)
        final_out = _predict_x1(
            1.0,
            u_box_clean,
            u_asp_clean,
            u_caph_clean,
            u_tab_clean,
            b_sc=border_probs_1,
            b_sc_f=box_obs,
            bx_sc=sc_box_fin,
            bx_sc_f=sc_flag_fin,
        )

    border_probs = torch.sigmoid(final_out.border_logits).cpu().numpy()
    chrome_pred = final_out.chrome_logits.argmax(dim=-1).cpu().numpy()
    place_pred = final_out.placement_logits.argmax(dim=-1).cpu().numpy()
    bucket_pred = final_out.line_bucket_logits.argmax(dim=-1).cpu().numpy()
    orient_pred = final_out.orientation_logits.argmax(dim=-1).cpu().numpy()
    tab_used_p = torch.sigmoid(final_out.table_used_logits).cpu().numpy()
    tab_hdr_p = torch.sigmoid(final_out.table_hdr_div_logits).cpu().numpy()
    tab_body_p = torch.sigmoid(final_out.table_body_div_logits).cpu().numpy()

    x_box_np = x_box.cpu().numpy()
    x_asp_np = x_asp.cpu().numpy()
    x_caph_np = x_caph.cpu().numpy()
    x_tab_np = x_tab.cpu().numpy()
    active_np = active_mask.cpu().numpy()
    role_np = role_ids.cpu().numpy()
    kind_np = kind_ids.cpu().numpy()
    pr_np = page_role_ids.cpu().numpy()
    fs_np = form_style_ids.cpu().numpy()
    fc_np = has_freight_ctrl_ids.cpu().numpy()

    results: list[GeneratedBlankForm] = []
    for b in range(bsz):
        raw_boxes: list[tuple[float, float, float, float]] = []
        raw_sidebars: list[bool] = []
        gen_regions: list[GeneratedRegion] = []
        for i in range(max_m):
            if not active_np[b, i]:
                continue
            bx = tuple(float(v) for v in x_box_np[b, i])
            rid_int = int(role_np[b, i])
            kid = int(kind_np[b, i])
            if not 0 <= kid <= len(REGION_KINDS):
                raise ValueError(f"Unknown kind id {kid}")
            role_name = SEMANTIC_ROLES[rid_int - 1] if rid_int > 0 else "other_static_box"
            raw_boxes.append(bx)
            raw_sidebars.append(role_name == "margin_sidebar")
            bp_tuple = tuple(float(border_probs[b, i, s]) for s in range(4))
            gen_regions.append(
                GeneratedRegion(
                    region_id=f"R{len(gen_regions) + 1:02d}",
                    semantic_role=role_name,
                    region_kind=REGION_KINDS[kid - 1] if kid else None,
                    box=bx,
                    border_present=tuple(p >= 0.5 for p in bp_tuple),
                    border_probs=bp_tuple,
                    static_chrome_kind=(
                        STATIC_CHROME_KINDS[int(chrome_pred[b, i])]
                        if cfg.mode == "full_v2"
                        else "caption_only"
                    ),
                    caption_placement=(
                        CAPTION_PLACEMENTS[int(place_pred[b, i])]
                        if cfg.mode == "full_v2"
                        else "above"
                    ),
                    n_static_lines_bucket=(
                        STATIC_LINE_BUCKETS[int(bucket_pred[b, i])]
                        if cfg.mode == "full_v2"
                        else "1"
                    ),
                    orientation=(
                        ORIENTATIONS[int(orient_pred[b, i])]
                        if cfg.mode == "full_v2"
                        else "horizontal"
                    ),
                    caption_h_norm=(
                        decode_caption_h(x_caph_np[b, i]) if cfg.mode == "full_v2" else 0.0085
                    ),
                )
            )

        raw_valid, ov_pairs, max_ov, oob = compute_raw_geometry_diagnostics(raw_boxes, raw_sidebars)

        tracks: list[GeneratedTableTrack] = []
        for ti, tname in enumerate(("cargo", "freight")):
            if cfg.mode != "full_v2":
                tracks.append(GeneratedTableTrack(tname, (), (), ()))
                continue
            xs_list: list[float] = []
            hdr_list: list[bool] = []
            body_list: list[bool] = []
            for s in range(TABLE_SLOTS):
                if tab_used_p[b, ti, s] < 0.5:
                    break
                x_val = max(0.0, min(0.99, float(x_tab_np[b, ti, s])))
                if xs_list and x_val <= xs_list[-1] + 0.015:
                    continue
                xs_list.append(x_val)
                if len(xs_list) > 1:
                    hdr_list.append(bool(tab_hdr_p[b, ti, s] >= 0.5))
                    body_list.append(bool(tab_body_p[b, ti, s] >= 0.5))
            tracks.append(
                GeneratedTableTrack(
                    table_name=tname,
                    x_starts=tuple(xs_list),
                    header_dividers=tuple(hdr_list),
                    body_dividers=tuple(body_list),
                )
            )

        pr_str = PAGE_ROLES[int(pr_np[b]) - 1] if int(pr_np[b]) > 0 else "cover_bl"
        fs_str = FORM_STYLES[int(fs_np[b]) - 1] if int(fs_np[b]) > 0 else None
        fc_val = None if int(fc_np[b]) == 0 else (int(fc_np[b]) == 2)
        results.append(
            GeneratedBlankForm(
                form_id=f"{form_id_prefix}_{b:03d}",
                aspect_ratio=decode_aspect_ratio(x_asp_np[b, 0]),
                page_role=pr_str,
                form_style=fs_str,
                has_freight_table=fc_val,
                regions=tuple(gen_regions),
                cargo_track=tracks[0],
                freight_track=tracks[1],
                raw_valid=raw_valid,
                raw_overlap_pairs=ov_pairs,
                raw_max_overlap_frac=max_ov,
                raw_out_of_bounds_count=oob,
            )
        )
    return results
