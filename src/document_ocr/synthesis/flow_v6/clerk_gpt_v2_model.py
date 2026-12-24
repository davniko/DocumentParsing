"""ClerkGPT v2 Model: Global-Reading-Order Row-Factorized Clerk Transformer + Differentiable Non-Overlap.

Architectural upgrades over ClerkGPT v1:
  1. Global Reading Order (no Leaf-Group walls / END_GROUP markers) with explicit 4D running
     cursor `[row_min_y1, row_first_y1, row_max_y2, prev_x2]` fed cleanly into every decoder step.
  2. Clean `prev_box` inputs (coherent form-wide affine jitter preserved; destructive per-step
     `prev_box` noise removed so same-row alignment and `row_ymid_diff` stay sharp).
  3. Per-inventory-slot Flow v6.1 `home_box` Fourier embedding directly on every inventory token.
  4. Row-Factorized Cascaded Coordinate Heads:
     `layer -> semantic -> same_row -> (same_dy | new_dy) -> x1 -> w -> h -> (font, align, rot)`
     with HL-Gauss (`sigma = 0.75`).
  5. Differentiable Non-Overlap Auxiliary Loss over predicted expected boxes `(x1_hat, y1_hat, w_hat, h_hat)`:
     penalizes both horizontal same-row overlap (`prev_x2 + 0.002 - x1_hat`) and vertical overlap
     against the causal window of the previous `K = 8` emitted boxes!
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from document_ocr.synthesis.flow_v6.clerk_gpt_model import (
    _DOC_TYPE_IDX,
    _FORM_STYLE_IDX,
    _NEG_IDX,
    _TIER_IDX,
    BoxFourierMLP,
    _affine_box_xywh,
    _affine_box_xyxy,
    hl_gauss_cross_entropy,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_schema import (
    ALIGN_NAMES,
    ATOM_TYPES,
    FONT_ROLE_NAMES,
    H_BIN_CENTERS,
    MAX_FORM_LEAVES,
    MAX_INSTANCE_IDX,
    MAX_INVENTORY_SLOTS,
    N_CHARS_BINS,
    N_H_BINS,
    N_INV_COUNT_BUCKETS,
    N_NEW_DY_BINS,
    N_SAME_DY_BINS,
    N_XYW_BINS,
    NEW_DY_BIN_CENTERS,
    NON_TARGET_SUBTYPES,
    PAGE_ARCHETYPE_NAMES,
    SAME_DY_BIN_CENTERS,
    V2_EVENT_LAYER_TO_ID,
    V2_EVENT_LAYERS,
    V2_FULL_ID_TO_OUT_LAYER,
    V2_MAX_SEQ_LEN,
    V2_N_OUT_LAYERS,
    XYW_BIN_CENTERS,
    encode_h_bin,
    encode_inv_count_bucket,
    encode_new_dy_bin,
    encode_same_dy_bin,
    encode_xyw_bin,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import LEAF_ROLES, ZONE_TYPES
from document_ocr.synthesis.flow_v6.schema import (
    CARRIER_TIERS,
    DOCUMENT_TYPES,
    FORM_STYLES,
    NEGOTIABILITY_VALUES,
)

OVERLAP_WINDOW_K: int = 8


@dataclass(frozen=True)
class ClerkGPTv2Config:
    """~11.8M-parameter architecture tuned for expanded ~3,200+ full-parity real B/L pages."""

    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 768
    enc_layers: int = 4
    dec_layers: int = 6
    vtn_layers: int = 2
    z_dim: int = 32
    dropout: float = 0.15
    hl_sigma: float = 0.75
    overlap_loss_weight: float = 2.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "enc_layers": self.enc_layers,
            "dec_layers": self.dec_layers,
            "vtn_layers": self.vtn_layers,
            "z_dim": self.z_dim,
            "dropout": self.dropout,
            "hl_sigma": self.hl_sigma,
            "overlap_loss_weight": self.overlap_loss_weight,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClerkGPTv2Config:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class ClerkGPTv2(nn.Module):
    """VTN-Conditioned Global-Reading-Order Row-Factorized Clerk Transformer."""

    def __init__(self, cfg: ClerkGPTv2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ClerkGPTv2Config()
        d = self.cfg.d_model
        drop = self.cfg.dropout

        # Register coordinate bin center buffers for differentiable expected-box overlap loss
        self.register_buffer("xyw_centers", torch.tensor(XYW_BIN_CENTERS, dtype=torch.float32), persistent=False)
        self.register_buffer("h_centers", torch.tensor(H_BIN_CENTERS, dtype=torch.float32), persistent=False)
        self.register_buffer("same_dy_centers", torch.tensor(SAME_DY_BIN_CENTERS, dtype=torch.float32), persistent=False)
        self.register_buffer("new_dy_centers", torch.tensor(NEW_DY_BIN_CENTERS, dtype=torch.float32), persistent=False)

        # Global style & page metadata embeddings
        self.form_style_emb = nn.Embedding(len(FORM_STYLES), d)
        self.carrier_tier_emb = nn.Embedding(len(CARRIER_TIERS), d)
        self.doc_type_emb = nn.Embedding(len(DOCUMENT_TYPES), d)
        self.neg_emb = nn.Embedding(len(NEGOTIABILITY_VALUES), d)
        self.page_arch_emb = nn.Embedding(len(PAGE_ARCHETYPE_NAMES), d)
        self.page_idx_emb = nn.Embedding(8, d)
        self.inv_bucket_emb = nn.Embedding(N_INV_COUNT_BUCKETS, d)
        self.tok_type_emb = nn.Embedding(3, d)  # 0=global, 1=leaf, 2=inventory

        # Form leaf embeddings
        self.zone_emb = nn.Embedding(len(ZONE_TYPES) + 2, d)
        self.role_emb = nn.Embedding(len(LEAF_ROLES) + 2, d)
        self.form_box_mlp = BoxFourierMLP(d)

        # Shipment Inventory embeddings (with Flow v6.1 home_box!)
        self.atom_type_emb = nn.Embedding(len(ATOM_TYPES) + 2, d)
        self.inst_idx_emb = nn.Embedding(MAX_INSTANCE_IDX + 2, d)
        self.req_emb = nn.Embedding(2, d)
        self.inv_cont_mlp = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.inv_home_box_mlp = BoxFourierMLP(d)

        # Bidirectional Encoder (Global + Form Leaves + Shipment Inventory)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_ff,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=self.cfg.enc_layers, enable_nested_tensor=False
        )
        self.enc_norm = nn.LayerNorm(d)

        # Conditional VAE (VTN-style) Prior p(z | form, inv) and Posterior q(z | seq, form, inv)
        self.z_proj = nn.Linear(self.cfg.z_dim, d)
        self.prior_net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * self.cfg.z_dim))
        vtn_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_ff,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.vtn_encoder = nn.TransformerEncoder(
            vtn_layer, num_layers=self.cfg.vtn_layers, enable_nested_tensor=False
        )
        self.post_net = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2 * self.cfg.z_dim))

        # Decoder input embeddings (clean prev_step + exact 4D running cursor!)
        self.layer_emb = nn.Embedding(len(V2_EVENT_LAYERS), d)
        self.subtype_emb = nn.Embedding(len(NON_TARGET_SUBTYPES), d)
        self.chars_emb = nn.Embedding(N_CHARS_BINS, d)
        self.font_role_emb = nn.Embedding(len(FONT_ROLE_NAMES), d)
        self.align_emb = nn.Embedding(len(ALIGN_NAMES), d)
        self.rot_emb = nn.Embedding(2, d)
        self.is_cont_emb = nn.Embedding(2, d)
        self.step_box_mlp = BoxFourierMLP(d)
        self.cursor_mlp = BoxFourierMLP(d)
        self.pos_emb = nn.Embedding(V2_MAX_SEQ_LEN + 2, d)
        self.dec_in_norm = nn.LayerNorm(d)

        # Causal Cross-Attention Decoder
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_ff,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=self.cfg.dec_layers)
        self.dec_norm = nn.LayerNorm(d)

        # Semantic Heads
        self.out_layer_head = nn.Linear(d, V2_N_OUT_LAYERS)
        self.out_subtype_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(NON_TARGET_SUBTYPES)))
        self.out_chars_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, N_CHARS_BINS))
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.out_is_cont_head = nn.Linear(d, 1)

        # Row-Factorized Cascaded Coordinate Heads:
        # sem_ctx -> same_row -> (same_dy | new_dy) -> x1 -> w -> h -> style
        self.same_row_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.same_row_emb = nn.Embedding(2, d)
        self.same_dy_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_SAME_DY_BINS))
        self.new_dy_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_NEW_DY_BINS))
        self.same_dy_bin_emb = nn.Embedding(N_SAME_DY_BINS, d)
        self.new_dy_bin_emb = nn.Embedding(N_NEW_DY_BINS, d)

        self.x1_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_XYW_BINS))
        self.x1_bin_emb = nn.Embedding(N_XYW_BINS, d)
        self.w_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_XYW_BINS))
        self.w_bin_emb = nn.Embedding(N_XYW_BINS, d)
        self.h_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_H_BINS))
        self.h_bin_emb = nn.Embedding(N_H_BINS, d)

        self.out_font_head = nn.Linear(d, len(FONT_ROLE_NAMES))
        self.out_align_head = nn.Linear(d, len(ALIGN_NAMES))
        self.out_rot_head = nn.Linear(d, 1)

    def encode_form_and_inventory(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode Global + Form Leaves + Home-Boxed Inventory -> `(enc_out, enc_pad, inv_mem, form_summary)`."""
        bsz = batch["style_ids"].shape[0]
        dev = batch["style_ids"].device

        st = batch["style_ids"]  # [B, 7]: form_style, tier, doc_type, neg, page_arch, page_idx, inv_bucket
        g_tok = (
            self.form_style_emb(st[:, 0])
            + self.carrier_tier_emb(st[:, 1])
            + self.doc_type_emb(st[:, 2])
            + self.neg_emb(st[:, 3])
            + self.page_arch_emb(st[:, 4])
            + self.page_idx_emb(st[:, 5].clamp(0, 7))
            + self.inv_bucket_emb(st[:, 6].clamp(0, N_INV_COUNT_BUCKETS - 1))
            + self.tok_type_emb(torch.zeros(bsz, dtype=torch.long, device=dev))
        ).unsqueeze(1)

        n_l = batch["leaf_box"].shape[1]
        leaf_tok = (
            self.zone_emb(batch["leaf_zone"])
            + self.role_emb(batch["leaf_role"])
            + self.form_box_mlp(batch["leaf_box"])
            + self.tok_type_emb(torch.full((bsz, n_l), 1, dtype=torch.long, device=dev))
        )

        n_i = batch["inv_atom"].shape[1]
        inv_tok = (
            self.atom_type_emb(batch["inv_atom"])
            + self.inst_idx_emb(batch["inv_inst"].clamp(0, MAX_INSTANCE_IDX))
            + self.req_emb(batch["inv_req"])
            + self.inv_cont_mlp(batch["inv_cont"])
            + self.inv_home_box_mlp(batch["inv_home_box"])
            + self.tok_type_emb(torch.full((bsz, n_i), 2, dtype=torch.long, device=dev))
        )

        enc_in = torch.cat([g_tok, leaf_tok, inv_tok], dim=1)
        g_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
        enc_pad = torch.cat([g_pad, ~batch["leaf_valid"], ~batch["inv_valid"]], dim=1)

        enc_out = self.enc_norm(self.encoder(enc_in, src_key_padding_mask=enc_pad))
        form_summary = enc_out[:, 0, :]
        inv_mem = enc_out[:, 1 + n_l :, :]
        return enc_out, enc_pad, inv_mem, form_summary

    def _embed_step_features(
        self,
        *,
        layer_id: torch.Tensor,
        subtype_id: torch.Tensor,
        slot_multi: torch.Tensor,
        inv_mem: torch.Tensor,
        is_cont: torch.Tensor,
        chars_bin: torch.Tensor,
        box: torch.Tensor,
        font_role: torch.Tensor,
        align: torch.Tensor,
        is_rot: torch.Tensor,
    ) -> torch.Tensor:
        slot_cnt = slot_multi.sum(dim=-1, keepdim=True).clamp_min(1.0)
        inv_pooled = torch.bmm(slot_multi / slot_cnt, inv_mem)
        has_slot = (slot_multi.sum(dim=-1, keepdim=True) > 0).to(inv_mem.dtype)
        return (
            self.layer_emb(layer_id)
            + self.subtype_emb(subtype_id)
            + inv_pooled * has_slot
            + self.is_cont_emb(is_cont)
            + self.chars_emb(chars_bin)
            + self.step_box_mlp(box)
            + self.font_role_emb(font_role)
            + self.align_emb(align)
            + self.rot_emb(is_rot)
        )

    def infer_vtn_posterior(
        self,
        batch: dict[str, torch.Tensor],
        inv_mem: torch.Tensor,
        form_summary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_emb = self._embed_step_features(
            layer_id=batch["tgt_layer_full"],
            subtype_id=batch["tgt_subtype"],
            slot_multi=batch["tgt_slot_multi"],
            inv_mem=inv_mem.detach(),
            is_cont=batch["tgt_is_cont"],
            chars_bin=batch["tgt_chars_bin"],
            box=batch["tgt_box"],
            font_role=batch["tgt_font"],
            align=batch["tgt_align"],
            is_rot=batch["tgt_rot"],
        )
        pad_mask = ~batch["step_valid"]
        h = self.vtn_encoder(seq_emb, src_key_padding_mask=pad_mask)
        w = batch["step_valid"].float().unsqueeze(-1)
        pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        stats = self.post_net(torch.cat([pooled, form_summary], dim=-1))
        mu, logvar = stats.chunk(2, dim=-1)
        return mu, logvar.clamp(-6.0, 2.0)

    def sample_prior_z(self, form_summary: torch.Tensor, *, temperature: float = 1.0) -> torch.Tensor:
        stats = self.prior_net(form_summary)
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = logvar.clamp(-6.0, 2.0)
        std = torch.exp(0.5 * logvar) * temperature
        return mu + std * torch.randn_like(std)

    def decode_hidden(
        self,
        *,
        enc_out: torch.Tensor,
        enc_pad: torch.Tensor,
        inv_mem: torch.Tensor,
        z: torch.Tensor,
        prev_layer_full: torch.Tensor,
        prev_subtype: torch.Tensor,
        prev_slot_multi: torch.Tensor,
        prev_is_cont: torch.Tensor,
        prev_chars_bin: torch.Tensor,
        prev_box: torch.Tensor,
        prev_font: torch.Tensor,
        prev_align: torch.Tensor,
        prev_rot: torch.Tensor,
        cursor_in: torch.Tensor,
        step_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, t_len = prev_layer_full.shape
        dev = prev_layer_full.device

        z_emb = self.z_proj(z).unsqueeze(1)
        mem = torch.cat([enc_out[:, :1, :] + z_emb, enc_out[:, 1:, :]], dim=1)
        pos_ids = torch.arange(t_len, device=dev).unsqueeze(0).expand(bsz, -1).clamp(0, V2_MAX_SEQ_LEN)

        prev_emb = self._embed_step_features(
            layer_id=prev_layer_full,
            subtype_id=prev_subtype,
            slot_multi=prev_slot_multi,
            inv_mem=inv_mem,
            is_cont=prev_is_cont,
            chars_bin=prev_chars_bin,
            box=prev_box,
            font_role=prev_font,
            align=prev_align,
            is_rot=prev_rot,
        )
        cur_emb = self.cursor_mlp(cursor_in)
        dec_in = self.dec_in_norm(prev_emb + cur_emb + self.pos_emb(pos_ids) + z_emb)

        causal_mask = torch.triu(
            torch.ones((t_len, t_len), dtype=torch.bool, device=dev), diagonal=1
        )
        tgt_pad = (~step_valid) if step_valid is not None else None
        h = self.decoder(
            tgt=dec_in,
            memory=mem,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=enc_pad,
        )
        return self.dec_norm(h)

    def _compute_differentiable_overlap_loss(
        self,
        *,
        same_dy_logits: torch.Tensor,
        new_dy_logits: torch.Tensor,
        x1_logits: torch.Tensor,
        w_logits: torch.Tensor,
        h_logits: torch.Tensor,
        tgt_same_row: torch.Tensor,
        cursor_in: torch.Tensor,
        tgt_box: torch.Tensor,
        is_box: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable expected-box non-overlap penalty (horizontal same-row + causal-window vertical)."""
        xyw_c = self.xyw_centers.to(dtype=x1_logits.dtype)
        h_c = self.h_centers.to(dtype=h_logits.dtype)
        sdy_c = self.same_dy_centers.to(dtype=same_dy_logits.dtype)
        ndy_c = self.new_dy_centers.to(dtype=new_dy_logits.dtype)

        x1_hat = torch.matmul(F.softmax(x1_logits, dim=-1), xyw_c)  # [B, T]
        w_hat = torch.matmul(F.softmax(w_logits, dim=-1), xyw_c)  # [B, T]
        h_hat = torch.matmul(F.softmax(h_logits, dim=-1), h_c)  # [B, T]
        sdy_hat = torch.matmul(F.softmax(same_dy_logits, dim=-1), sdy_c)
        ndy_hat = torch.matmul(F.softmax(new_dy_logits, dim=-1), ndy_c)

        is_sr = tgt_same_row == 1
        y1_hat = torch.where(is_sr, cursor_in[..., 1] + sdy_hat, cursor_in[..., 0] + ndy_hat)
        x2_hat = x1_hat + w_hat
        y2_hat = y1_hat + h_hat

        # 1. Same-row horizontal non-overlap: x1_hat >= prev_x2 + 0.002
        sr_mask = (is_box & is_sr).float()
        prev_x2 = cursor_in[..., 3]
        horiz_pen = F.relu(prev_x2 + 0.002 - x1_hat)
        loss_h_ov = (horiz_pen * sr_mask).sum() / sr_mask.sum().clamp_min(1.0)

        # 2. Causal-window 2D overlap against previous K=8 emitted boxes on this page
        _bsz, t_len = x1_hat.shape
        gt_x1 = tgt_box[..., 0]
        gt_y1 = tgt_box[..., 1]
        gt_x2 = gt_x1 + tgt_box[..., 2]
        gt_y2 = gt_y1 + tgt_box[..., 3]
        gt_is_nonrot = is_box & (tgt_box[..., 3] <= 0.10)

        pen_2d = torch.zeros_like(x1_hat)
        for lag in range(1, OVERLAP_WINDOW_K + 1):
            if lag >= t_len:
                break
            px1 = gt_x1[:, :-lag]
            py1 = gt_y1[:, :-lag]
            px2 = gt_x2[:, :-lag]
            py2 = gt_y2[:, :-lag]
            p_valid = gt_is_nonrot[:, :-lag]

            ov_x = F.relu(torch.minimum(x2_hat[:, lag:], px2) - torch.maximum(x1_hat[:, lag:], px1) - 0.002)
            ov_y = F.relu(torch.minimum(y2_hat[:, lag:], py2) - torch.maximum(y1_hat[:, lag:], py1) - 0.001)
            pair_pen = (ov_x * ov_y * 25.0) * p_valid.float()
            pen_2d[:, lag:] = pen_2d[:, lag:] + pair_pen

        box_mask = (is_box & (tgt_box[..., 3] <= 0.10)).float()
        loss_2d_ov = (pen_2d * box_mask).sum() / box_mask.sum().clamp_min(1.0)
        return loss_h_ov + loss_2d_ov

    def forward_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        kl_weight: float = 0.02,
        free_bits: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        enc_out, enc_pad, inv_mem, form_summary = self.encode_form_and_inventory(batch)

        prior_mu, prior_logvar = self.prior_net(form_summary).chunk(2, dim=-1)
        prior_logvar = prior_logvar.clamp(-6.0, 2.0)
        post_mu, post_logvar = self.infer_vtn_posterior(batch, inv_mem, form_summary)
        std = torch.exp(0.5 * post_logvar)
        z = post_mu + std * torch.randn_like(std) if self.training else post_mu

        kl_per_dim = 0.5 * (
            prior_logvar
            - post_logvar
            + (torch.exp(post_logvar) + (post_mu - prior_mu) ** 2) / torch.exp(prior_logvar).clamp_min(1e-6)
            - 1.0
        )
        kl_mean_dim = kl_per_dim.mean(dim=0)
        loss_kl = torch.clamp(kl_mean_dim, min=free_bits).sum()
        kl_raw = kl_mean_dim.sum().detach()

        h = self.decode_hidden(
            enc_out=enc_out,
            enc_pad=enc_pad,
            inv_mem=inv_mem,
            z=z,
            prev_layer_full=batch["prev_layer_full"],
            prev_subtype=batch["prev_subtype"],
            prev_slot_multi=batch["prev_slot_multi"],
            prev_is_cont=batch["prev_is_cont"],
            prev_chars_bin=batch["prev_chars_bin"],
            prev_box=batch["prev_box"],
            prev_font=batch["prev_font"],
            prev_align=batch["prev_align"],
            prev_rot=batch["prev_rot"],
            cursor_in=batch["cursor_in"],
            step_valid=batch["step_valid"],
        )

        valid = batch["step_valid"]
        tgt_out_lyr = batch["tgt_out_layer"]  # 0=STATIC, 1=TARGET, 2=AUX, 3=EOS
        is_box = valid & (tgt_out_lyr != 3)
        is_target = valid & (tgt_out_lyr == 1)
        is_nontarget = valid & ((tgt_out_lyr == 0) | (tgt_out_lyr == 2))

        # 1. Layer loss
        lyr_logits = self.out_layer_head(h)
        loss_layer = F.cross_entropy(lyr_logits[valid], tgt_out_lyr[valid]) if valid.any() else h.sum() * 0.0
        h_lyr = h + self.layer_emb(batch["tgt_layer_full"])

        # 2. Non-target subtype & chars_bin loss
        sub_logits = self.out_subtype_head(h_lyr)
        ch_logits = self.out_chars_head(h_lyr)
        if is_nontarget.any():
            loss_sub = F.cross_entropy(sub_logits[is_nontarget], batch["tgt_subtype"][is_nontarget])
            loss_chars = F.cross_entropy(ch_logits[is_nontarget], batch["tgt_chars_bin"][is_nontarget])
        else:
            loss_sub = loss_chars = h.sum() * 0.0

        # 3. Target inventory pointer + is_cont loss
        q_ptr = self.ptr_q(h_lyr)
        k_ptr = self.ptr_k(inv_mem)
        ptr_logits = torch.bmm(q_ptr, k_ptr.transpose(1, 2)) / math.sqrt(self.cfg.d_model)
        inv_valid_mask = batch["inv_valid"].unsqueeze(1).expand_as(ptr_logits)
        ptr_step_mask = is_target.unsqueeze(-1) & inv_valid_mask
        if ptr_step_mask.any():
            pos_w = torch.tensor(6.0, device=h.device, dtype=h.dtype)
            loss_ptr = F.binary_cross_entropy_with_logits(
                ptr_logits[ptr_step_mask],
                batch["tgt_slot_multi"][ptr_step_mask],
                pos_weight=pos_w,
            )
            cont_logits = self.out_is_cont_head(h_lyr).squeeze(-1)
            loss_cont = F.binary_cross_entropy_with_logits(
                cont_logits[is_target], batch["tgt_is_cont"][is_target].float()
            )
        else:
            loss_ptr = loss_cont = h.sum() * 0.0

        # 4. Row-Factorized Cascaded Coordinates: sem_ctx -> same_row -> (same_dy | new_dy) -> x1 -> w -> h
        slot_cnt = batch["tgt_slot_multi"].sum(dim=-1, keepdim=True).clamp_min(1.0)
        inv_ctx = torch.bmm(batch["tgt_slot_multi"] / slot_cnt, inv_mem)
        sem_ctx = h_lyr + torch.where(
            is_target.unsqueeze(-1),
            inv_ctx + self.is_cont_emb(batch["tgt_is_cont"]),
            self.subtype_emb(batch["tgt_subtype"]) + self.chars_emb(batch["tgt_chars_bin"]),
        )

        sr_logits = self.same_row_head(sem_ctx).squeeze(-1)
        tgt_sr = batch["tgt_same_row"]
        loss_sr = (
            F.binary_cross_entropy_with_logits(sr_logits[is_box], tgt_sr[is_box].float())
            if is_box.any()
            else h.sum() * 0.0
        )

        ctx_sr = sem_ctx + self.same_row_emb(tgt_sr)
        same_dy_logits = self.same_dy_head(ctx_sr)
        new_dy_logits = self.new_dy_head(ctx_sr)

        is_sr_box = is_box & (tgt_sr == 1)
        is_nr_box = is_box & (tgt_sr == 0)
        sig = self.cfg.hl_sigma
        loss_same_dy = hl_gauss_cross_entropy(same_dy_logits, batch["tgt_same_dy_bin"], is_sr_box, sigma=sig)
        loss_new_dy = hl_gauss_cross_entropy(new_dy_logits, batch["tgt_new_dy_bin"], is_nr_box, sigma=sig)

        e_dy = torch.where(
            (tgt_sr == 1).unsqueeze(-1),
            self.same_dy_bin_emb(batch["tgt_same_dy_bin"]),
            self.new_dy_bin_emb(batch["tgt_new_dy_bin"]),
        )
        ctx_dy = ctx_sr + e_dy
        x1_logits = self.x1_head(ctx_dy)
        e_x1 = self.x1_bin_emb(batch["tgt_x1_bin"])
        w_logits = self.w_head(ctx_dy + e_x1)
        e_w = self.w_bin_emb(batch["tgt_w_bin"])
        h_logits = self.h_head(ctx_dy + e_x1 + e_w)
        e_h = self.h_bin_emb(batch["tgt_h_bin"])

        loss_x1 = hl_gauss_cross_entropy(x1_logits, batch["tgt_x1_bin"], is_box, sigma=sig)
        loss_w = hl_gauss_cross_entropy(w_logits, batch["tgt_w_bin"], is_box, sigma=sig)
        loss_h = hl_gauss_cross_entropy(h_logits, batch["tgt_h_bin"], is_box, sigma=sig)

        # Differentiable non-overlap penalty
        loss_overlap = self._compute_differentiable_overlap_loss(
            same_dy_logits=same_dy_logits,
            new_dy_logits=new_dy_logits,
            x1_logits=x1_logits,
            w_logits=w_logits,
            h_logits=h_logits,
            tgt_same_row=tgt_sr,
            cursor_in=batch["cursor_in"],
            tgt_box=batch["tgt_box"],
            is_box=is_box,
        )

        # 5. Style heads
        sty_ctx = ctx_dy + e_x1 + e_w + e_h
        if is_box.any():
            loss_font = F.cross_entropy(self.out_font_head(sty_ctx)[is_box], batch["tgt_font"][is_box])
            loss_align = F.cross_entropy(self.out_align_head(sty_ctx)[is_box], batch["tgt_align"][is_box])
            loss_rot = F.binary_cross_entropy_with_logits(
                self.out_rot_head(sty_ctx).squeeze(-1)[is_box], batch["tgt_rot"][is_box].float()
            )
        else:
            loss_font = loss_align = loss_rot = h.sum() * 0.0

        loss_coord = loss_sr + loss_same_dy + loss_new_dy + loss_x1 + loss_w + loss_h
        loss_style = 0.5 * loss_font + 0.3 * loss_align + 0.3 * loss_rot
        total = (
            1.2 * loss_layer
            + 0.8 * loss_sub
            + 0.4 * loss_chars
            + 1.6 * loss_ptr
            + 0.3 * loss_cont
            + 1.0 * loss_coord
            + self.cfg.overlap_loss_weight * loss_overlap
            + loss_style
            + kl_weight * loss_kl
        )
        return {
            "loss": total,
            "loss_layer": loss_layer.detach(),
            "loss_sub": loss_sub.detach(),
            "loss_ptr": loss_ptr.detach(),
            "loss_sr": loss_sr.detach(),
            "loss_dy": (loss_same_dy + loss_new_dy).detach(),
            "loss_coord": loss_coord.detach(),
            "loss_overlap": loss_overlap.detach(),
            "loss_style": loss_style.detach(),
            "kl_raw": kl_raw,
        }


# ---------------------------------------------------------------------------
# Dataset & Augmentation (Coherent Form+Clerk Affine Jitter, ZERO prev_box Noise!)
# ---------------------------------------------------------------------------


class ClerkGPTv2PageDataset(Dataset[dict[str, Any]]):
    """In-memory PyTorch dataset for Global-Reading-Order ClerkGPT v2 pages."""

    def __init__(self, records: list[dict[str, Any]], *, augment: bool = False) -> None:
        self.records = [r for r in records if r.get("steps") and r.get("form_leaves")]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if self.augment:
            sx = random.uniform(0.95, 1.05)
            sy = random.uniform(0.95, 1.05)
            dx = random.uniform(-0.022, 0.022)
            dy = random.uniform(-0.022, 0.022)
            wall_jit = 0.008
        else:
            sx = sy = 1.0
            dx = dy = 0.0
            wall_jit = 0.0

        inv = rec["inventory"][:MAX_INVENTORY_SLOTS]
        st = rec["style"]
        style_ids = [
            _FORM_STYLE_IDX.get(str(st.get("form_style", "ruled_grid")), 0),
            _TIER_IDX.get(str(st.get("carrier_tier", "major_liner")), 0),
            _DOC_TYPE_IDX.get(str(st.get("document_type", "BILL_OF_LADING")), 0),
            _NEG_IDX.get(str(st.get("negotiability", "non_negotiable")), 0),
            int(rec["page_arch_id"]),
            min(7, int(rec["page_index"])),
            encode_inv_count_bucket(len(inv)),
        ]

        # Form leaves with coherent affine + gentle blank-form wall jitter
        leaves = rec["form_leaves"][:MAX_FORM_LEAVES]
        leaf_zone, leaf_role, leaf_box = [], [], []
        for lf in leaves:
            b = _affine_box_xyxy(lf["box"], sx, sy, dx, dy)
            if wall_jit > 0.0:
                b = [
                    max(0.0, min(0.99, b[0] + random.uniform(-wall_jit, wall_jit))),
                    max(0.0, min(0.99, b[1] + random.uniform(-wall_jit, wall_jit))),
                    max(0.01, min(1.0, b[2] + random.uniform(-wall_jit, wall_jit))),
                    max(0.01, min(1.0, b[3] + random.uniform(-wall_jit, wall_jit))),
                ]
                b[2] = max(b[0] + 0.008, b[2])
                b[3] = max(b[1] + 0.008, b[3])
            leaf_zone.append(int(lf["zone_id"]))
            leaf_role.append(int(lf["role_id"]))
            leaf_box.append(b)

        # Inventory with coherent affine-transformed home_box!
        inv_atom, inv_inst, inv_req, inv_cont, inv_home = [], [], [], [], []
        for s in inv:
            inv_atom.append(int(s["atom_type_id"]))
            inv_inst.append(min(MAX_INSTANCE_IDX, int(s["instance_idx"])))
            inv_req.append(int(s.get("required", 1)))
            inv_cont.append(
                [
                    math.log1p(max(1, int(s["total_chars"]))) / 5.0,
                    float(s["est_width_norm"]),
                    float(s["digit_frac"]),
                    min(1.0, float(s["est_lines"]) / 6.0),
                ]
            )
            hb = _affine_box_xyxy(s["home_box"], sx, sy, dx, dy)
            inv_home.append(hb)

        # Steps: transform boxes coherently and recompute exact relative dy & 4D cursor!
        steps = rec["steps"][:V2_MAX_SEQ_LEN]
        n_inv = max(1, len(inv))
        t_len = len(steps)

        tgt_layer_full, tgt_out_layer, tgt_sub, tgt_is_cont, tgt_chars = [], [], [], [], []
        tgt_sr, tgt_same_dy, tgt_new_dy = [], [], []
        tgt_box, tgt_x1, tgt_w, tgt_h = [], [], [], []
        tgt_font, tgt_align, tgt_rot = [], [], []
        cursor_in = []
        tgt_slot_multi = np.zeros((t_len, n_inv), dtype=np.float32)

        eos_fid = V2_EVENT_LAYER_TO_ID["EOS"]
        cur_row_min_y1 = 0.0
        cur_row_first_y1 = 0.0
        cur_row_max_y2 = 0.0
        prev_x2 = 0.0

        for ti, stp in enumerate(steps):
            fid = int(stp["layer_id"])
            tgt_layer_full.append(fid)
            tgt_out_layer.append(V2_FULL_ID_TO_OUT_LAYER.get(fid, 3))
            tgt_sub.append(int(stp["subtype_id"]))
            tgt_is_cont.append(int(stp["is_cont"]))
            tgt_chars.append(int(stp["chars_bin"]))
            cursor_in.append([cur_row_min_y1, cur_row_first_y1, cur_row_max_y2, prev_x2])

            if fid == eos_fid:
                tgt_sr.append(0)
                tgt_same_dy.append(encode_same_dy_bin(0.0))
                tgt_new_dy.append(0)
                tgt_box.append([0.0, cur_row_max_y2, 0.0, 0.0])
                tgt_x1.append(0)
                tgt_w.append(0)
                tgt_h.append(0)
                tgt_font.append(0)
                tgt_align.append(0)
                tgt_rot.append(0)
                continue

            bx = _affine_box_xywh(stp["box"], sx, sy, dx, dy)
            sr = int(stp["same_row"])
            if sr == 0 and bx[1] < cur_row_min_y1 - 1e-6:
                bx[1] = cur_row_min_y1
            if sr == 1:
                sdy = bx[1] - cur_row_first_y1
                if abs(sdy) > 0.016:
                    sr = 0
                    ndy = max(0.0, bx[1] - cur_row_min_y1)
                    sdy = 0.0
                else:
                    ndy = 0.0
            else:
                sdy = 0.0
                ndy = max(0.0, bx[1] - cur_row_min_y1)

            tgt_sr.append(sr)
            tgt_same_dy.append(encode_same_dy_bin(sdy))
            tgt_new_dy.append(encode_new_dy_bin(ndy))
            tgt_box.append(bx)
            tgt_x1.append(encode_xyw_bin(bx[0]))
            tgt_w.append(encode_xyw_bin(bx[2]))
            tgt_h.append(encode_h_bin(bx[3]))
            tgt_font.append(int(stp["font_role_id"]))
            tgt_align.append(int(stp["align_id"]))
            tgt_rot.append(int(stp["is_rotated"]))
            for sid in stp.get("slot_ids") or []:
                if 0 <= int(sid) < len(inv):
                    tgt_slot_multi[ti, int(sid)] = 1.0

            if sr == 0:
                cur_row_min_y1 = bx[1]
                cur_row_first_y1 = bx[1]
                cur_row_max_y2 = bx[1] + bx[3]
            else:
                cur_row_min_y1 = min(cur_row_min_y1, bx[1])
                cur_row_max_y2 = max(cur_row_max_y2, bx[1] + bx[3])
            prev_x2 = bx[0] + bx[2]

        # Clean shifted decoder inputs (ZERO prev_box noise — keeps row alignment razor sharp!)
        bos_id = V2_EVENT_LAYER_TO_ID["BOS"]
        prev_layer_full = [bos_id, *tgt_layer_full[:-1]]
        prev_sub = [0, *tgt_sub[:-1]]
        prev_is_cont = [0, *tgt_is_cont[:-1]]
        prev_chars = [0, *tgt_chars[:-1]]
        prev_font = [0, *tgt_font[:-1]]
        prev_align = [0, *tgt_align[:-1]]
        prev_rot = [0, *tgt_rot[:-1]]
        prev_box = [[0.0, 0.0, 0.0, 0.0]] + [list(b) for b in tgt_box[:-1]]
        prev_slot_multi = np.zeros_like(tgt_slot_multi)
        if t_len > 1:
            prev_slot_multi[1:] = tgt_slot_multi[:-1]

        return {
            "style_ids": style_ids,
            "leaf_zone": leaf_zone,
            "leaf_role": leaf_role,
            "leaf_box": leaf_box,
            "inv_atom": inv_atom,
            "inv_inst": inv_inst,
            "inv_req": inv_req,
            "inv_cont": inv_cont,
            "inv_home_box": inv_home,
            "n_inv_real": len(inv),
            "tgt_layer_full": tgt_layer_full,
            "tgt_out_layer": tgt_out_layer,
            "tgt_subtype": tgt_sub,
            "tgt_is_cont": tgt_is_cont,
            "tgt_chars_bin": tgt_chars,
            "tgt_same_row": tgt_sr,
            "tgt_same_dy_bin": tgt_same_dy,
            "tgt_new_dy_bin": tgt_new_dy,
            "tgt_box": tgt_box,
            "tgt_x1_bin": tgt_x1,
            "tgt_w_bin": tgt_w,
            "tgt_h_bin": tgt_h,
            "tgt_font": tgt_font,
            "tgt_align": tgt_align,
            "tgt_rot": tgt_rot,
            "tgt_slot_multi": tgt_slot_multi,
            "cursor_in": cursor_in,
            "prev_layer_full": prev_layer_full,
            "prev_subtype": prev_sub,
            "prev_is_cont": prev_is_cont,
            "prev_chars_bin": prev_chars,
            "prev_box": prev_box,
            "prev_font": prev_font,
            "prev_align": prev_align,
            "prev_rot": prev_rot,
            "prev_slot_multi": prev_slot_multi,
        }


def collate_clerk_gpt_v2_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length leaves, home-boxed inventory slots, and global-order sequences."""
    bsz = len(items)
    max_l = max(1, max(len(it["leaf_zone"]) for it in items))
    max_i = max(1, max(it["n_inv_real"] for it in items))
    max_t = max(len(it["tgt_layer_full"]) for it in items)

    out: dict[str, torch.Tensor] = {
        "style_ids": torch.tensor([it["style_ids"] for it in items], dtype=torch.long),
        "leaf_zone": torch.zeros((bsz, max_l), dtype=torch.long),
        "leaf_role": torch.zeros((bsz, max_l), dtype=torch.long),
        "leaf_box": torch.zeros((bsz, max_l, 4), dtype=torch.float32),
        "leaf_valid": torch.zeros((bsz, max_l), dtype=torch.bool),
        "inv_atom": torch.zeros((bsz, max_i), dtype=torch.long),
        "inv_inst": torch.zeros((bsz, max_i), dtype=torch.long),
        "inv_req": torch.zeros((bsz, max_i), dtype=torch.long),
        "inv_cont": torch.zeros((bsz, max_i, 4), dtype=torch.float32),
        "inv_home_box": torch.zeros((bsz, max_i, 4), dtype=torch.float32),
        "inv_valid": torch.zeros((bsz, max_i), dtype=torch.bool),
        "step_valid": torch.zeros((bsz, max_t), dtype=torch.bool),
        "tgt_layer_full": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_out_layer": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_subtype": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_is_cont": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_chars_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_same_row": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_same_dy_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_new_dy_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_box": torch.zeros((bsz, max_t, 4), dtype=torch.float32),
        "tgt_x1_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_w_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_h_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_font": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_align": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_rot": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_slot_multi": torch.zeros((bsz, max_t, max_i), dtype=torch.float32),
        "cursor_in": torch.zeros((bsz, max_t, 4), dtype=torch.float32),
        "prev_layer_full": torch.zeros((bsz, max_t), dtype=torch.long),
        "prev_subtype": torch.zeros((bsz, max_t), dtype=torch.long),
        "prev_is_cont": torch.zeros((bsz, max_t), dtype=torch.long),
        "prev_chars_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "prev_box": torch.zeros((bsz, max_t, 4), dtype=torch.float32),
        "prev_font": torch.zeros((bsz, max_t), dtype=torch.long),
        "prev_align": torch.zeros((bsz, max_t), dtype=torch.long),
        "prev_rot": torch.zeros((bsz, max_t), dtype=torch.long),
        "prev_slot_multi": torch.zeros((bsz, max_t, max_i), dtype=torch.float32),
    }

    for bi, it in enumerate(items):
        nl = len(it["leaf_zone"])
        if nl > 0:
            out["leaf_zone"][bi, :nl] = torch.tensor(it["leaf_zone"], dtype=torch.long)
            out["leaf_role"][bi, :nl] = torch.tensor(it["leaf_role"], dtype=torch.long)
            out["leaf_box"][bi, :nl] = torch.tensor(it["leaf_box"], dtype=torch.float32)
            out["leaf_valid"][bi, :nl] = True

        ni = it["n_inv_real"]
        if ni > 0:
            out["inv_atom"][bi, :ni] = torch.tensor(it["inv_atom"], dtype=torch.long)
            out["inv_inst"][bi, :ni] = torch.tensor(it["inv_inst"], dtype=torch.long)
            out["inv_req"][bi, :ni] = torch.tensor(it["inv_req"], dtype=torch.long)
            out["inv_cont"][bi, :ni] = torch.tensor(it["inv_cont"], dtype=torch.float32)
            out["inv_home_box"][bi, :ni] = torch.tensor(it["inv_home_box"], dtype=torch.float32)
            out["inv_valid"][bi, :ni] = True

        nt = len(it["tgt_layer_full"])
        out["step_valid"][bi, :nt] = True
        for k in (
            "tgt_layer_full",
            "tgt_out_layer",
            "tgt_subtype",
            "tgt_is_cont",
            "tgt_chars_bin",
            "tgt_same_row",
            "tgt_same_dy_bin",
            "tgt_new_dy_bin",
            "tgt_x1_bin",
            "tgt_w_bin",
            "tgt_h_bin",
            "tgt_font",
            "tgt_align",
            "tgt_rot",
            "prev_layer_full",
            "prev_subtype",
            "prev_is_cont",
            "prev_chars_bin",
            "prev_font",
            "prev_align",
            "prev_rot",
        ):
            out[k][bi, :nt] = torch.tensor(it[k], dtype=torch.long)
        out["tgt_box"][bi, :nt] = torch.tensor(it["tgt_box"], dtype=torch.float32)
        out["prev_box"][bi, :nt] = torch.tensor(it["prev_box"], dtype=torch.float32)
        out["cursor_in"][bi, :nt] = torch.tensor(it["cursor_in"], dtype=torch.float32)
        if ni > 0:
            out["tgt_slot_multi"][bi, :nt, :ni] = torch.from_numpy(it["tgt_slot_multi"][:, :ni])
            out["prev_slot_multi"][bi, :nt, :ni] = torch.from_numpy(it["prev_slot_multi"][:, :ni])

    return out


def save_clerk_gpt_v2_checkpoint(
    path: str | Any,
    model: ClerkGPTv2,
    *,
    epoch: int,
    val_loss: float,
    extra: dict[str, Any] | None = None,
) -> None:
    torch.save(
        {
            "version": "clerk_gpt_v2",
            "config": model.cfg.to_dict(),
            "state_dict": model.state_dict(),
            "epoch": int(epoch),
            "val_loss": float(val_loss),
            "h_bin_centers": H_BIN_CENTERS.tolist(),
            "same_dy_bin_centers": SAME_DY_BIN_CENTERS.tolist(),
            "new_dy_bin_centers": NEW_DY_BIN_CENTERS.tolist(),
            **(extra or {}),
        },
        path,
    )


def load_clerk_gpt_v2_checkpoint(path: str | Any, *, device: str | torch.device = "cpu") -> ClerkGPTv2:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ClerkGPTv2Config.from_dict(ckpt["config"])
    model = ClerkGPTv2(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
