"""ClerkGPT: VTN-Conditioned Cross-Attentive Encoder-Decoder for Line-Level B/L Placement.

Generates exact `(layer, semantic/inventory_ptrs, x1, y1, w, h, font_role, align, is_rotated)`
sequences in deterministic Leaf-Grouped + Unified-Cargo order conditioned on a Flow v6.1
Blank Form and Shipment Fact Inventory.

Key literature-backed design elements:
  - Leaf-Grouped + Unified-Cargo deterministic group schedule (resets vertical drift per box)
  - Conditional VAE (`VTN`-style) global clerk style latent `z in R^32` with free-bits KL
  - `Pix2Seq` noisy teacher-forcing history + coherent affine form+clerk jitter + leaf wall jitter
  - `HL-Gauss` Gaussian-smoothed coordinate cross-entropy over `512` `(x1, y1, w)` bins and
    `256` piecewise-focused `h` bins (`0.23px` precision inside `[0.002, 0.022]`)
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

from document_ocr.synthesis.flow_v6.clerk_gpt_schema import (
    ALIGN_NAMES,
    ATOM_TYPES,
    EVENT_LAYER_TO_ID,
    EVENT_LAYERS,
    FONT_ROLE_NAMES,
    GROUP_KINDS,
    H_BIN_CENTERS,
    MAX_FORM_LEAVES,
    MAX_GROUPS,
    MAX_INSTANCE_IDX,
    MAX_INVENTORY_SLOTS,
    MAX_SEQ_LEN,
    N_CHARS_BINS,
    N_H_BINS,
    N_XYW_BINS,
    NON_TARGET_SUBTYPES,
    PAGE_ARCHETYPE_NAMES,
    encode_h_bin,
    encode_xyw_bin,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import LEAF_ROLES, ZONE_TYPES
from document_ocr.synthesis.flow_v6.schema import (
    CARRIER_TIERS,
    DOCUMENT_TYPES,
    FORM_STYLES,
    NEGOTIABILITY_VALUES,
)

# Active output layer IDs: 0=BLANK_FORM_STATIC, 1=GROUNDED_TARGET_ATOM, 2=CLERK_AUXILIARY_TYPED, 3=END_GROUP
OUT_LAYER_TO_FULL_ID: tuple[int, ...] = (
    EVENT_LAYER_TO_ID["BLANK_FORM_STATIC"],
    EVENT_LAYER_TO_ID["GROUNDED_TARGET_ATOM"],
    EVENT_LAYER_TO_ID["CLERK_AUXILIARY_TYPED"],
    EVENT_LAYER_TO_ID["END_GROUP"],
)
FULL_ID_TO_OUT_LAYER: dict[int, int] = {fid: oid for oid, fid in enumerate(OUT_LAYER_TO_FULL_ID)}
N_OUT_LAYERS: int = len(OUT_LAYER_TO_FULL_ID)


@dataclass(frozen=True)
class ClerkGPTConfig:
    """Compact ~8M-parameter architecture tuned for N=1,468 leak-free real B/Ls (~283k events)."""

    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 768
    enc_layers: int = 4
    dec_layers: int = 5
    vtn_layers: int = 2
    z_dim: int = 32
    dropout: float = 0.18
    hl_sigma: float = 1.0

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
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClerkGPTConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


# ---------------------------------------------------------------------------
# HL-Gauss Soft Categorical Target Loss (Farebrother et al., ICML 2024)
# ---------------------------------------------------------------------------


def hl_gauss_cross_entropy(
    logits: torch.Tensor,
    target_bins: torch.Tensor,
    mask: torch.Tensor,
    *,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Gaussian-smoothed categorical cross-entropy over ordered discrete bins.

    Args:
        logits: `[..., B]` raw bin logits.
        target_bins: `[...]` integer target bin indices in `[0, B-1]`.
        mask: `[...]` float/bool validity mask (`1` where loss applies).
        sigma: Gaussian smoothing std in bin units (`1.0` = sharp local neighborhood).
    """
    n_bins = logits.shape[-1]
    flat_logits = logits.reshape(-1, n_bins)
    flat_tgt = target_bins.reshape(-1).clamp(0, n_bins - 1)
    flat_mask = mask.reshape(-1).float()
    denom = flat_mask.sum().clamp_min(1.0)

    centers = torch.arange(n_bins, device=logits.device, dtype=logits.dtype)
    diff = centers.unsqueeze(0) - flat_tgt.unsqueeze(1).to(logits.dtype)
    probs = torch.exp(-0.5 * (diff / max(sigma, 1e-3)) ** 2)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    log_p = F.log_softmax(flat_logits, dim=-1)
    per_tok = -(probs * log_p).sum(dim=-1)
    return (per_tok * flat_mask).sum() / denom


# ---------------------------------------------------------------------------
# Continuous 2D Box Fourier MLP Embedding
# ---------------------------------------------------------------------------


class BoxFourierMLP(nn.Module):
    """Encodes a 4-D box `[a, b, c, d]` in `[0, 1]` with multi-scale Fourier features."""

    def __init__(self, d_model: int, n_freqs: int = 6) -> None:
        super().__init__()
        freqs = torch.tensor([2.0**k * math.pi for k in range(n_freqs)], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = 4 + 4 * 2 * n_freqs
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, box: torch.Tensor) -> torch.Tensor:
        # box: [..., 4]
        ang = box.unsqueeze(-1) * self.freqs  # [..., 4, F]
        fourier = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)
        return self.net(torch.cat([box, fourier], dim=-1))


# ---------------------------------------------------------------------------
# ClerkGPT Model
# ---------------------------------------------------------------------------


class ClerkGPT(nn.Module):
    """VTN-Conditioned Cross-Attentive Encoder-Decoder for Line-Level Clerk Placement."""

    def __init__(self, cfg: ClerkGPTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ClerkGPTConfig()
        d = self.cfg.d_model
        drop = self.cfg.dropout

        # Global style & page metadata embeddings
        self.form_style_emb = nn.Embedding(len(FORM_STYLES), d)
        self.carrier_tier_emb = nn.Embedding(len(CARRIER_TIERS), d)
        self.doc_type_emb = nn.Embedding(len(DOCUMENT_TYPES), d)
        self.neg_emb = nn.Embedding(len(NEGOTIABILITY_VALUES), d)
        self.page_arch_emb = nn.Embedding(len(PAGE_ARCHETYPE_NAMES), d)
        self.page_idx_emb = nn.Embedding(8, d)
        self.tok_type_emb = nn.Embedding(4, d)  # 0=global, 1=group, 2=leaf, 3=inventory

        # Form group & leaf embeddings
        self.group_kind_emb = nn.Embedding(len(GROUP_KINDS), d)
        self.zone_emb = nn.Embedding(len(ZONE_TYPES) + 2, d)
        self.role_emb = nn.Embedding(len(LEAF_ROLES) + 2, d)
        self.group_id_emb = nn.Embedding(MAX_GROUPS + 2, d)
        self.form_box_mlp = BoxFourierMLP(d)

        # Shipment Inventory embeddings
        self.atom_type_emb = nn.Embedding(len(ATOM_TYPES) + 2, d)
        self.inst_idx_emb = nn.Embedding(MAX_INSTANCE_IDX + 2, d)
        self.req_emb = nn.Embedding(2, d)
        self.inv_cont_mlp = nn.Sequential(
            nn.Linear(4, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Bidirectional Encoder (Form Groups + Form Leaves + Shipment Inventory)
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

        # Conditional VAE (VTN-style) Prior p(z | form) and Posterior q(z | seq, form)
        self.z_proj = nn.Linear(self.cfg.z_dim, d)
        self.prior_net = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 2 * self.cfg.z_dim),
        )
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
        self.post_net = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 2 * self.cfg.z_dim),
        )

        # Decoder input embeddings
        self.layer_emb = nn.Embedding(len(EVENT_LAYERS), d)
        self.subtype_emb = nn.Embedding(len(NON_TARGET_SUBTYPES), d)
        self.chars_emb = nn.Embedding(N_CHARS_BINS, d)
        self.font_role_emb = nn.Embedding(len(FONT_ROLE_NAMES), d)
        self.align_emb = nn.Embedding(len(ALIGN_NAMES), d)
        self.rot_emb = nn.Embedding(2, d)
        self.is_cont_emb = nn.Embedding(2, d)
        self.step_box_mlp = BoxFourierMLP(d)
        self.pos_emb = nn.Embedding(MAX_SEQ_LEN + 2, d)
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

        # Factorized Intra-Step Prediction Heads
        self.out_layer_head = nn.Linear(d, N_OUT_LAYERS)
        self.out_subtype_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(NON_TARGET_SUBTYPES)))
        self.out_chars_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, N_CHARS_BINS))

        # Inventory Pointer Attention (supports multi-atom lines via sigmoid BCE!)
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.out_is_cont_head = nn.Linear(d, 1)

        # Cascaded HL-Gauss Coordinate Chain: sem_ctx -> x1 -> y1 -> w -> h -> style
        self.x1_bin_emb = nn.Embedding(N_XYW_BINS, d)
        self.y1_bin_emb = nn.Embedding(N_XYW_BINS, d)
        self.w_bin_emb = nn.Embedding(N_XYW_BINS, d)
        self.h_bin_emb = nn.Embedding(N_H_BINS, d)

        self.x1_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_XYW_BINS))
        self.y1_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_XYW_BINS))
        self.w_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_XYW_BINS))
        self.h_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_H_BINS))

        self.out_font_head = nn.Linear(d, len(FONT_ROLE_NAMES))
        self.out_align_head = nn.Linear(d, len(ALIGN_NAMES))
        self.out_rot_head = nn.Linear(d, 1)

    def encode_form_and_inventory(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode Blank Form + Shipment Inventory -> `(enc_out, enc_pad_mask, grp_mem, inv_mem, form_summary)`."""
        bsz = batch["style_ids"].shape[0]
        dev = batch["style_ids"].device

        # 1. Global token [B, 1, D]
        st = batch["style_ids"]  # [B, 6]: form_style, tier, doc_type, neg, page_arch, page_idx
        g_tok = (
            self.form_style_emb(st[:, 0])
            + self.carrier_tier_emb(st[:, 1])
            + self.doc_type_emb(st[:, 2])
            + self.neg_emb(st[:, 3])
            + self.page_arch_emb(st[:, 4])
            + self.page_idx_emb(st[:, 5].clamp(0, 7))
            + self.tok_type_emb(torch.zeros(bsz, dtype=torch.long, device=dev))
        ).unsqueeze(1)

        # 2. Form Group tokens [B, G, D]
        n_g = batch["grp_box"].shape[1]
        g_idx = torch.arange(n_g, device=dev).unsqueeze(0).expand(bsz, -1).clamp(0, MAX_GROUPS)
        grp_tok = (
            self.group_kind_emb(batch["grp_kind"])
            + self.zone_emb(batch["grp_zone"])
            + self.role_emb(batch["grp_role"])
            + self.group_id_emb(g_idx)
            + self.form_box_mlp(batch["grp_box"])
            + self.tok_type_emb(torch.full((bsz, n_g), 1, dtype=torch.long, device=dev))
        )

        # 3. Form Leaf tokens [B, L, D]
        n_l = batch["leaf_box"].shape[1]
        leaf_tok = (
            self.zone_emb(batch["leaf_zone"])
            + self.role_emb(batch["leaf_role"])
            + self.group_id_emb(batch["leaf_grp"].clamp(0, MAX_GROUPS))
            + self.form_box_mlp(batch["leaf_box"])
            + self.tok_type_emb(torch.full((bsz, n_l), 2, dtype=torch.long, device=dev))
        )

        # 4. Shipment Inventory tokens [B, I, D]
        n_i = batch["inv_atom"].shape[1]
        inv_tok = (
            self.atom_type_emb(batch["inv_atom"])
            + self.inst_idx_emb(batch["inv_inst"].clamp(0, MAX_INSTANCE_IDX))
            + self.req_emb(batch["inv_req"])
            + self.inv_cont_mlp(batch["inv_cont"])
            + self.tok_type_emb(torch.full((bsz, n_i), 3, dtype=torch.long, device=dev))
        )

        enc_in = torch.cat([g_tok, grp_tok, leaf_tok, inv_tok], dim=1)
        g_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
        enc_pad = torch.cat([g_pad, ~batch["grp_valid"], ~batch["leaf_valid"], ~batch["inv_valid"]], dim=1)

        enc_out = self.enc_norm(self.encoder(enc_in, src_key_padding_mask=enc_pad))
        form_summary = enc_out[:, 0, :]  # [B, D]
        grp_mem = enc_out[:, 1 : 1 + n_g, :]  # [B, G, D]
        inv_mem = enc_out[:, 1 + n_g + n_l :, :]  # [B, I, D]
        return enc_out, enc_pad, grp_mem, inv_mem, form_summary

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
        """Embed a sequence of step events `[B, T]` -> `[B, T, D]`."""
        # Pool inventory embeddings for slots active on each step: slot_multi [B, T, I]
        slot_cnt = slot_multi.sum(dim=-1, keepdim=True).clamp_min(1.0)
        inv_pooled = torch.bmm(slot_multi / slot_cnt, inv_mem)  # [B, T, D]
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
        """Compute posterior `(post_mu, post_logvar)` of the global clerk style latent `z`."""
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
        """Sample global clerk style latent `z ~ p(z | form)` at inference (100% donor-free)."""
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
        grp_mem: torch.Tensor,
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
        cur_group_idx: torch.Tensor,
        step_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run causal cross-attention decoder -> hidden states `h_t: [B, T, D]`."""
        bsz, t_len = prev_layer_full.shape
        dev = prev_layer_full.device

        # Inject global clerk style latent `z` into memory's global slot (non-mutating copy)
        z_emb = self.z_proj(z).unsqueeze(1)  # [B, 1, D]
        mem = torch.cat([enc_out[:, :1, :] + z_emb, enc_out[:, 1:, :]], dim=1)

        # Gather deterministic current group context for each step t
        g_clamped = cur_group_idx.clamp(0, grp_mem.shape[1] - 1)
        cur_grp_ctx = torch.gather(
            grp_mem, 1, g_clamped.unsqueeze(-1).expand(-1, -1, grp_mem.shape[-1])
        )
        pos_ids = torch.arange(t_len, device=dev).unsqueeze(0).expand(bsz, -1).clamp(0, MAX_SEQ_LEN)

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
        dec_in = self.dec_in_norm(prev_emb + cur_grp_ctx + self.pos_emb(pos_ids) + z_emb)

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

    def forward_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        kl_weight: float = 0.02,
        free_bits: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        """Compute full training loss with VTN KL, multi-label inventory pointer, and HL-Gauss coords."""
        enc_out, enc_pad, grp_mem, inv_mem, form_summary = self.encode_form_and_inventory(batch)

        # Conditional VAE prior & posterior
        prior_mu, prior_logvar = self.prior_net(form_summary).chunk(2, dim=-1)
        prior_logvar = prior_logvar.clamp(-6.0, 2.0)
        post_mu, post_logvar = self.infer_vtn_posterior(batch, inv_mem, form_summary)
        std = torch.exp(0.5 * post_logvar)
        z = post_mu + std * torch.randn_like(std) if self.training else post_mu

        # KL(q(z|seq,form) || p(z|form)) with free-bits floor per latent dimension
        kl_per_dim = 0.5 * (
            prior_logvar
            - post_logvar
            + (torch.exp(post_logvar) + (post_mu - prior_mu) ** 2) / torch.exp(prior_logvar).clamp_min(1e-6)
            - 1.0
        )  # [B, Z]
        kl_mean_dim = kl_per_dim.mean(dim=0)
        loss_kl = torch.clamp(kl_mean_dim, min=free_bits).sum()
        kl_raw = kl_mean_dim.sum().detach()

        h = self.decode_hidden(
            enc_out=enc_out,
            enc_pad=enc_pad,
            grp_mem=grp_mem,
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
            cur_group_idx=batch["cur_group_idx"],
            step_valid=batch["step_valid"],
        )

        valid = batch["step_valid"]  # [B, T]
        tgt_out_lyr = batch["tgt_out_layer"]  # [B, T] in 0..3
        is_box = valid & (tgt_out_lyr != 3)  # STATIC | TARGET | AUX_TYPED
        is_target = valid & (tgt_out_lyr == 1)
        is_nontarget = valid & ((tgt_out_lyr == 0) | (tgt_out_lyr == 2))

        # 1. Layer classification loss
        lyr_logits = self.out_layer_head(h)
        loss_layer = F.cross_entropy(
            lyr_logits[valid], tgt_out_lyr[valid]
        ) if valid.any() else h.sum() * 0.0

        # Condition semantic heads on ground-truth layer embedding during training
        h_lyr = h + self.layer_emb(batch["tgt_layer_full"])

        # 2. Non-target subtype & chars_bin loss
        sub_logits = self.out_subtype_head(h_lyr)
        ch_logits = self.out_chars_head(h_lyr)
        if is_nontarget.any():
            loss_sub = F.cross_entropy(sub_logits[is_nontarget], batch["tgt_subtype"][is_nontarget])
            loss_chars = F.cross_entropy(ch_logits[is_nontarget], batch["tgt_chars_bin"][is_nontarget])
        else:
            loss_sub = loss_chars = h.sum() * 0.0

        # 3. Target Inventory multi-label pointer attention + is_cont loss
        q_ptr = self.ptr_q(h_lyr)  # [B, T, D]
        k_ptr = self.ptr_k(inv_mem)  # [B, I, D]
        ptr_logits = torch.bmm(q_ptr, k_ptr.transpose(1, 2)) / math.sqrt(self.cfg.d_model)
        inv_valid_mask = batch["inv_valid"].unsqueeze(1).expand_as(ptr_logits)  # [B, T, I]
        ptr_step_mask = is_target.unsqueeze(-1) & inv_valid_mask
        if ptr_step_mask.any():
            pos_w = torch.tensor(4.0, device=h.device, dtype=h.dtype)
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

        # 4. Cascaded HL-Gauss Coordinate Chain conditioned on ground-truth semantic choice
        slot_cnt = batch["tgt_slot_multi"].sum(dim=-1, keepdim=True).clamp_min(1.0)
        inv_ctx = torch.bmm(batch["tgt_slot_multi"] / slot_cnt, inv_mem)
        sem_ctx = h_lyr + torch.where(
            is_target.unsqueeze(-1),
            inv_ctx + self.is_cont_emb(batch["tgt_is_cont"]),
            self.subtype_emb(batch["tgt_subtype"]) + self.chars_emb(batch["tgt_chars_bin"]),
        )

        x1_logits = self.x1_head(sem_ctx)
        e_x1 = self.x1_bin_emb(batch["tgt_x1_bin"])
        y1_logits = self.y1_head(sem_ctx + e_x1)
        e_y1 = self.y1_bin_emb(batch["tgt_y1_bin"])
        w_logits = self.w_head(sem_ctx + e_x1 + e_y1)
        e_w = self.w_bin_emb(batch["tgt_w_bin"])
        h_logits = self.h_head(sem_ctx + e_x1 + e_y1 + e_w)
        e_h = self.h_bin_emb(batch["tgt_h_bin"])

        sig = self.cfg.hl_sigma
        loss_x1 = hl_gauss_cross_entropy(x1_logits, batch["tgt_x1_bin"], is_box, sigma=sig)
        loss_y1 = hl_gauss_cross_entropy(y1_logits, batch["tgt_y1_bin"], is_box, sigma=sig)
        loss_w = hl_gauss_cross_entropy(w_logits, batch["tgt_w_bin"], is_box, sigma=sig)
        loss_h = hl_gauss_cross_entropy(h_logits, batch["tgt_h_bin"], is_box, sigma=sig)

        # 5. Style heads (font_role, align, is_rotated)
        sty_ctx = sem_ctx + e_x1 + e_y1 + e_w + e_h
        if is_box.any():
            loss_font = F.cross_entropy(self.out_font_head(sty_ctx)[is_box], batch["tgt_font"][is_box])
            loss_align = F.cross_entropy(self.out_align_head(sty_ctx)[is_box], batch["tgt_align"][is_box])
            loss_rot = F.binary_cross_entropy_with_logits(
                self.out_rot_head(sty_ctx).squeeze(-1)[is_box], batch["tgt_rot"][is_box].float()
            )
        else:
            loss_font = loss_align = loss_rot = h.sum() * 0.0

        loss_coord = loss_x1 + loss_y1 + loss_w + loss_h
        loss_style = 0.5 * loss_font + 0.3 * loss_align + 0.3 * loss_rot
        total = (
            1.2 * loss_layer
            + 0.8 * loss_sub
            + 0.4 * loss_chars
            + 1.5 * loss_ptr
            + 0.3 * loss_cont
            + 1.0 * loss_coord
            + loss_style
            + kl_weight * loss_kl
        )
        return {
            "loss": total,
            "loss_layer": loss_layer.detach(),
            "loss_sub": loss_sub.detach(),
            "loss_ptr": loss_ptr.detach(),
            "loss_coord": loss_coord.detach(),
            "loss_x1": loss_x1.detach(),
            "loss_y1": loss_y1.detach(),
            "loss_w": loss_w.detach(),
            "loss_h": loss_h.detach(),
            "loss_style": loss_style.detach(),
            "kl_raw": kl_raw,
        }


# ---------------------------------------------------------------------------
# Dataset & Augmentation (Affine Form+Clerk Jitter + Pix2Seq History Noise)
# ---------------------------------------------------------------------------

_FORM_STYLE_IDX = {k: i for i, k in enumerate(FORM_STYLES)}
_TIER_IDX = {k: i for i, k in enumerate(CARRIER_TIERS)}
_DOC_TYPE_IDX = {k: i for i, k in enumerate(DOCUMENT_TYPES)}
_NEG_IDX = {k: i for i, k in enumerate(NEGOTIABILITY_VALUES)}


def _affine_box_xyxy(b: list[float], sx: float, sy: float, dx: float, dy: float) -> list[float]:
    x1 = max(0.0, min(0.995, b[0] * sx + dx))
    y1 = max(0.0, min(0.995, b[1] * sy + dy))
    x2 = max(x1 + 0.002, min(1.0, b[2] * sx + dx))
    y2 = max(y1 + 0.002, min(1.0, b[3] * sy + dy))
    return [x1, y1, x2, y2]


def _affine_box_xywh(b: list[float], sx: float, sy: float, dx: float, dy: float) -> list[float]:
    if b[2] <= 0.0 and b[3] <= 0.0:
        return [max(0.0, min(1.0, b[0] * sx + dx)), max(0.0, min(1.0, b[1] * sy + dy)), 0.0, 0.0]
    x1 = max(0.0, min(0.995, b[0] * sx + dx))
    y1 = max(0.0, min(0.995, b[1] * sy + dy))
    x2 = max(x1 + 0.002, min(1.0, (b[0] + b[2]) * sx + dx))
    y2 = max(y1 + 0.002, min(1.0, (b[1] + b[3]) * sy + dy))
    return [x1, y1, max(0.002, x2 - x1), max(0.002, y2 - y1)]


class ClerkGPTPageDataset(Dataset[dict[str, Any]]):
    """In-memory PyTorch dataset for leaf-grouped ClerkGPT page sequences."""

    def __init__(self, records: list[dict[str, Any]], *, augment: bool = False) -> None:
        self.records = [r for r in records if r.get("steps") and r.get("groups")]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if self.augment:
            sx = random.uniform(0.94, 1.06)
            sy = random.uniform(0.94, 1.06)
            dx = random.uniform(-0.025, 0.025)
            dy = random.uniform(-0.025, 0.025)
            wall_jit = 0.012
        else:
            sx = sy = 1.0
            dx = dy = 0.0
            wall_jit = 0.0

        st = rec["style"]
        style_ids = [
            _FORM_STYLE_IDX.get(str(st.get("form_style", "ruled_grid")), 0),
            _TIER_IDX.get(str(st.get("carrier_tier", "major_liner")), 0),
            _DOC_TYPE_IDX.get(str(st.get("document_type", "BILL_OF_LADING")), 0),
            _NEG_IDX.get(str(st.get("negotiability", "non_negotiable")), 0),
            int(rec["page_arch_id"]),
            min(7, int(rec["page_index"])),
        ]

        # Groups (with coherent affine + optional mild blank-form wall jitter!)
        groups = rec["groups"][:MAX_GROUPS]
        grp_kind, grp_zone, grp_role, grp_box = [], [], [], []
        for g in groups:
            b = _affine_box_xyxy(g["box"], sx, sy, dx, dy)
            if wall_jit > 0.0 and g["tag"] != "page_margin":
                b = [
                    max(0.0, min(0.99, b[0] + random.uniform(-wall_jit, wall_jit))),
                    max(0.0, min(0.99, b[1] + random.uniform(-wall_jit, wall_jit))),
                    max(0.01, min(1.0, b[2] + random.uniform(-wall_jit, wall_jit))),
                    max(0.01, min(1.0, b[3] + random.uniform(-wall_jit, wall_jit))),
                ]
                b[2] = max(b[0] + 0.01, b[2])
                b[3] = max(b[1] + 0.01, b[3])
            grp_kind.append(int(g["group_kind_id"]))
            grp_zone.append(int(g["zone_id"]))
            grp_role.append(int(g["role_id"]))
            grp_box.append(b)

        # Leaves
        leaves = rec["form_leaves"][:MAX_FORM_LEAVES]
        leaf_zone, leaf_role, leaf_grp, leaf_box = [], [], [], []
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
            leaf_grp.append(int(lf["group_idx"]))
            leaf_box.append(b)

        # Inventory
        inv = rec["inventory"][:MAX_INVENTORY_SLOTS]
        inv_atom, inv_inst, inv_req, inv_cont = [], [], [], []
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

        # Steps (targets clean; decoder inputs shifted by 1 with Pix2Seq history noise!)
        steps = rec["steps"][:MAX_SEQ_LEN]
        n_inv = max(1, len(inv))
        t_len = len(steps)

        cur_grp = []
        tgt_layer_full, tgt_out_layer, tgt_sub, tgt_is_cont, tgt_chars = [], [], [], [], []
        tgt_box, tgt_x1, tgt_y1, tgt_w, tgt_h = [], [], [], [], []
        tgt_font, tgt_align, tgt_rot = [], [], []
        tgt_slot_multi = np.zeros((t_len, n_inv), dtype=np.float32)

        for ti, stp in enumerate(steps):
            cur_grp.append(int(stp["group_idx"]))
            fid = int(stp["layer_id"])
            tgt_layer_full.append(fid)
            tgt_out_layer.append(FULL_ID_TO_OUT_LAYER.get(fid, 3))
            tgt_sub.append(int(stp["subtype_id"]))
            tgt_is_cont.append(int(stp["is_cont"]))
            tgt_chars.append(int(stp["chars_bin"]))
            bx = _affine_box_xywh(stp["box"], sx, sy, dx, dy)
            tgt_box.append(bx)
            tgt_x1.append(encode_xyw_bin(bx[0]))
            tgt_y1.append(encode_xyw_bin(bx[1]))
            tgt_w.append(encode_xyw_bin(bx[2]))
            tgt_h.append(encode_h_bin(bx[3]) if bx[3] > 0.0 else 0)
            tgt_font.append(int(stp["font_role_id"]))
            tgt_align.append(int(stp["align_id"]))
            tgt_rot.append(int(stp["is_rotated"]))
            for sid in stp.get("slot_ids") or []:
                if 0 <= int(sid) < len(inv):
                    tgt_slot_multi[ti, int(sid)] = 1.0

        # Build decoder inputs (BOS at t=0, noisy prev step at t>=1)
        bos_id = EVENT_LAYER_TO_ID["BOS"]
        prev_layer_full = [bos_id, *tgt_layer_full[:-1]]
        prev_sub = [0, *tgt_sub[:-1]]
        prev_is_cont = [0, *tgt_is_cont[:-1]]
        prev_chars = [0, *tgt_chars[:-1]]
        prev_font = [0, *tgt_font[:-1]]
        prev_align = [0, *tgt_align[:-1]]
        prev_rot = [0, *tgt_rot[:-1]]
        prev_slot_multi = np.zeros_like(tgt_slot_multi)
        if t_len > 1:
            prev_slot_multi[1:] = tgt_slot_multi[:-1]

        prev_box = [[0.0, 0.0, 0.0, 0.0]] + [list(b) for b in tgt_box[:-1]]
        if self.augment:
            # Pix2Seq noisy teacher-forcing history (only on decoder inputs, targets untouched!)
            for ti in range(1, t_len):
                if random.random() < 0.05:
                    prev_sub[ti] = 0
                    prev_box[ti] = [0.0, 0.0, 0.0, 0.0]
                elif prev_box[ti][2] > 0.0:
                    prev_box[ti] = [
                        max(0.0, min(1.0, prev_box[ti][0] + random.gauss(0.0, 0.0025))),
                        max(0.0, min(1.0, prev_box[ti][1] + random.gauss(0.0, 0.0025))),
                        max(0.002, min(1.0, prev_box[ti][2] + random.gauss(0.0, 0.0030))),
                        max(0.002, min(0.45, prev_box[ti][3] + random.gauss(0.0, 0.0005))),
                    ]

        return {
            "style_ids": style_ids,
            "grp_kind": grp_kind,
            "grp_zone": grp_zone,
            "grp_role": grp_role,
            "grp_box": grp_box,
            "leaf_zone": leaf_zone,
            "leaf_role": leaf_role,
            "leaf_grp": leaf_grp,
            "leaf_box": leaf_box,
            "inv_atom": inv_atom,
            "inv_inst": inv_inst,
            "inv_req": inv_req,
            "inv_cont": inv_cont,
            "n_inv_real": len(inv),
            "cur_group_idx": cur_grp,
            "tgt_layer_full": tgt_layer_full,
            "tgt_out_layer": tgt_out_layer,
            "tgt_subtype": tgt_sub,
            "tgt_is_cont": tgt_is_cont,
            "tgt_chars_bin": tgt_chars,
            "tgt_box": tgt_box,
            "tgt_x1_bin": tgt_x1,
            "tgt_y1_bin": tgt_y1,
            "tgt_w_bin": tgt_w,
            "tgt_h_bin": tgt_h,
            "tgt_font": tgt_font,
            "tgt_align": tgt_align,
            "tgt_rot": tgt_rot,
            "tgt_slot_multi": tgt_slot_multi,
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


def collate_clerk_gpt_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length Form Groups, Form Leaves, Inventory Slots, and Step Sequences cleanly."""
    bsz = len(items)
    max_g = max(len(it["grp_kind"]) for it in items)
    max_l = max(1, max(len(it["leaf_zone"]) for it in items))
    max_i = max(1, max(it["n_inv_real"] for it in items))
    max_t = max(len(it["tgt_layer_full"]) for it in items)

    out: dict[str, torch.Tensor] = {
        "style_ids": torch.tensor([it["style_ids"] for it in items], dtype=torch.long),
        "grp_kind": torch.zeros((bsz, max_g), dtype=torch.long),
        "grp_zone": torch.zeros((bsz, max_g), dtype=torch.long),
        "grp_role": torch.zeros((bsz, max_g), dtype=torch.long),
        "grp_box": torch.zeros((bsz, max_g, 4), dtype=torch.float32),
        "grp_valid": torch.zeros((bsz, max_g), dtype=torch.bool),
        "leaf_zone": torch.zeros((bsz, max_l), dtype=torch.long),
        "leaf_role": torch.zeros((bsz, max_l), dtype=torch.long),
        "leaf_grp": torch.zeros((bsz, max_l), dtype=torch.long),
        "leaf_box": torch.zeros((bsz, max_l, 4), dtype=torch.float32),
        "leaf_valid": torch.zeros((bsz, max_l), dtype=torch.bool),
        "inv_atom": torch.zeros((bsz, max_i), dtype=torch.long),
        "inv_inst": torch.zeros((bsz, max_i), dtype=torch.long),
        "inv_req": torch.zeros((bsz, max_i), dtype=torch.long),
        "inv_cont": torch.zeros((bsz, max_i, 4), dtype=torch.float32),
        "inv_valid": torch.zeros((bsz, max_i), dtype=torch.bool),
        "cur_group_idx": torch.zeros((bsz, max_t), dtype=torch.long),
        "step_valid": torch.zeros((bsz, max_t), dtype=torch.bool),
        "tgt_layer_full": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_out_layer": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_subtype": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_is_cont": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_chars_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_box": torch.zeros((bsz, max_t, 4), dtype=torch.float32),
        "tgt_x1_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_y1_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_w_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_h_bin": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_font": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_align": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_rot": torch.zeros((bsz, max_t), dtype=torch.long),
        "tgt_slot_multi": torch.zeros((bsz, max_t, max_i), dtype=torch.float32),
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
        ng = len(it["grp_kind"])
        out["grp_kind"][bi, :ng] = torch.tensor(it["grp_kind"], dtype=torch.long)
        out["grp_zone"][bi, :ng] = torch.tensor(it["grp_zone"], dtype=torch.long)
        out["grp_role"][bi, :ng] = torch.tensor(it["grp_role"], dtype=torch.long)
        out["grp_box"][bi, :ng] = torch.tensor(it["grp_box"], dtype=torch.float32)
        out["grp_valid"][bi, :ng] = True

        nl = len(it["leaf_zone"])
        if nl > 0:
            out["leaf_zone"][bi, :nl] = torch.tensor(it["leaf_zone"], dtype=torch.long)
            out["leaf_role"][bi, :nl] = torch.tensor(it["leaf_role"], dtype=torch.long)
            out["leaf_grp"][bi, :nl] = torch.tensor(it["leaf_grp"], dtype=torch.long)
            out["leaf_box"][bi, :nl] = torch.tensor(it["leaf_box"], dtype=torch.float32)
            out["leaf_valid"][bi, :nl] = True

        ni = it["n_inv_real"]
        if ni > 0:
            out["inv_atom"][bi, :ni] = torch.tensor(it["inv_atom"], dtype=torch.long)
            out["inv_inst"][bi, :ni] = torch.tensor(it["inv_inst"], dtype=torch.long)
            out["inv_req"][bi, :ni] = torch.tensor(it["inv_req"], dtype=torch.long)
            out["inv_cont"][bi, :ni] = torch.tensor(it["inv_cont"], dtype=torch.float32)
            out["inv_valid"][bi, :ni] = True

        nt = len(it["tgt_layer_full"])
        out["step_valid"][bi, :nt] = True
        for k in (
            "cur_group_idx",
            "tgt_layer_full",
            "tgt_out_layer",
            "tgt_subtype",
            "tgt_is_cont",
            "tgt_chars_bin",
            "tgt_x1_bin",
            "tgt_y1_bin",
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
        if ni > 0:
            out["tgt_slot_multi"][bi, :nt, :ni] = torch.from_numpy(it["tgt_slot_multi"][:, :ni])
            out["prev_slot_multi"][bi, :nt, :ni] = torch.from_numpy(it["prev_slot_multi"][:, :ni])

    return out


def save_clerk_gpt_checkpoint(
    path: str | Any,
    model: ClerkGPT,
    *,
    epoch: int,
    val_loss: float,
    extra: dict[str, Any] | None = None,
) -> None:
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "state_dict": model.state_dict(),
            "epoch": int(epoch),
            "val_loss": float(val_loss),
            "h_bin_centers": H_BIN_CENTERS.tolist(),
            **(extra or {}),
        },
        path,
    )


def load_clerk_gpt_checkpoint(path: str | Any, *, device: str | torch.device = "cpu") -> ClerkGPT:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ClerkGPTConfig.from_dict(ckpt["config"])
    model = ClerkGPT(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
