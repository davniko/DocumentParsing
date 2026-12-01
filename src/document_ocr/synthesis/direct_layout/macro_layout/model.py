"""Track 3 PyTorch Conditional Macro-Layout CVAE (`MacroLayoutCVAE`).

Learns the conditional joint distribution `p(macro_layout | condition)` over 145-D normalized
`MacroLayoutBlueprint` vectors conditioned on 19-D `LayoutCondition` vectors:
  - Learned conditional Gaussian prior `p(z | c)` + posterior `q(z | x, c)`.
  - Structured multi-head decoder predicting zone presence, geometry + per-zone typography,
    alignment, 5-column cargo sub-grid, placement/logo/stamp slots, and row-sharing hints.
  - Differentiable geometric regularization penalties during training:
      * pairwise inter-zone overlap penalty,
      * monotonic 5-column cargo table ordering penalty,
      * vertical structural hierarchy penalty (parties -> route -> cargo -> footer).
  - Cyclical KL annealing to preserve multi-modal structural diversity without posterior collapse.
  - Novelty-filtered conditional sampler + deterministic `project_blueprint()` zero-overlap guard.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    CONDITION_DIM,
    LAYOUT_VECTOR_DIM,
    MACRO_ZONE_NAMES,
    ZONE_INDEX,
    LayoutCondition,
    MacroLayoutBlueprint,
)

# Slices into the 145-D layout feature vector (must stay exact with `schema.py`).
_SL_PRESENT = slice(0, 10)
_SL_GEOM_TYPO = slice(10, 70)
_SL_ALIGN = slice(70, 100)
_SL_CARGO_SPANS = slice(100, 110)
_SL_CARGO_FLAGS = slice(110, 113)
_SL_NOTIFY_P = slice(113, 117)
_SL_DELIV_P = slice(117, 121)
_SL_BL_P = slice(121, 125)
_SL_AUX_FLAGS = slice(125, 136)
_SL_HINTS_CONT = slice(136, 139)
_SL_HINTS_PAIRS = slice(139, 145)


@dataclass(frozen=True)
class MacroLayoutTrainConfig:
    """Hyperparameters for fast, stable `MacroLayoutCVAE` training."""

    latent_dim: int = 32
    hidden_dim: int = 256
    cond_embed_dim: int = 64
    dropout: float = 0.10
    epochs: int = 160
    batch_size: int = 64
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-4
    kl_max_weight: float = 0.08
    kl_free_bits_per_dim: float = 0.15
    overlap_weight: float = 4.0
    hierarchy_weight: float = 2.0
    col_order_weight: float = 3.0
    gold_sample_weight: float = 1.0
    silver_sample_weight: float = 1.0
    seed: int = 3541


class _ResBlock(nn.Module):
    """Pre-norm residual MLP block with SiLU activation and dropout."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MacroLayoutCVAE(nn.Module):
    """Conditional Variational Autoencoder with learned prior over B/L macro-layouts."""

    def __init__(
        self,
        *,
        layout_dim: int = LAYOUT_VECTOR_DIM,
        cond_dim: int = CONDITION_DIM,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        cond_embed_dim: int = 64,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.layout_dim = layout_dim
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.cond_embed_dim = cond_embed_dim

        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_dim, cond_embed_dim),
            nn.LayerNorm(cond_embed_dim),
            nn.SiLU(),
            nn.Linear(cond_embed_dim, cond_embed_dim),
            nn.SiLU(),
        )

        # Conditional prior p(z | c)
        self.prior_net = nn.Sequential(
            nn.Linear(cond_embed_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, latent_dim * 2),
        )

        # Recognition network q(z | x, c)
        self.enc_in = nn.Linear(layout_dim + cond_embed_dim, hidden_dim)
        self.enc_blocks = nn.Sequential(
            _ResBlock(hidden_dim, dropout),
            _ResBlock(hidden_dim, dropout),
        )
        self.enc_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )

        # Decoder p(x | z, c)
        self.dec_in = nn.Linear(latent_dim + cond_embed_dim, hidden_dim)
        self.dec_blocks = nn.Sequential(
            _ResBlock(hidden_dim, dropout),
            _ResBlock(hidden_dim, dropout),
            _ResBlock(hidden_dim, dropout),
        )
        self.dec_norm = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU())

        # Dedicated structured output heads
        self.head_present = nn.Linear(hidden_dim, 10)
        self.head_geom_typo = nn.Linear(hidden_dim, 60)
        self.head_align = nn.Linear(hidden_dim, 30)
        self.head_cargo_spans = nn.Linear(hidden_dim, 10)
        self.head_cargo_flags = nn.Linear(hidden_dim, 3)
        self.head_notify_p = nn.Linear(hidden_dim, 4)
        self.head_deliv_p = nn.Linear(hidden_dim, 4)
        self.head_bl_p = nn.Linear(hidden_dim, 4)
        self.head_aux_flags = nn.Linear(hidden_dim, 3)  # logo_present, stamp_present, has_rider
        self.head_aux_rects = nn.Linear(hidden_dim, 8)  # logo(4) + stamp(4)
        self.head_hints_cont = nn.Linear(hidden_dim, 3)  # gutter_x, seam_y, footer_y
        self.head_hints_pairs = nn.Linear(hidden_dim, 6)

    def encode_prior(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ce = self.cond_encoder(cond)
        mu, logvar = self.prior_net(ce).chunk(2, dim=-1)
        return mu, torch.clamp(logvar, -5.0, 2.0)

    def encode_posterior(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ce = self.cond_encoder(cond)
        h = self.enc_blocks(self.enc_in(torch.cat([x, ce], dim=-1)))
        mu, logvar = self.enc_out(h).chunk(2, dim=-1)
        return mu, torch.clamp(logvar, -6.0, 2.0)

    def decode(self, z: torch.Tensor, cond: torch.Tensor) -> dict[str, torch.Tensor]:
        ce = self.cond_encoder(cond)
        h = self.dec_norm(self.dec_blocks(self.dec_in(torch.cat([z, ce], dim=-1))))
        return {
            "present_logits": self.head_present(h),
            "geom_typo": torch.sigmoid(self.head_geom_typo(h)).view(-1, 10, 6),
            "align_logits": self.head_align(h).view(-1, 10, 3),
            "cargo_spans": torch.sigmoid(self.head_cargo_spans(h)),
            "cargo_flag_logits": self.head_cargo_flags(h),
            "notify_logits": self.head_notify_p(h),
            "deliv_logits": self.head_deliv_p(h),
            "bl_logits": self.head_bl_p(h),
            "aux_flag_logits": self.head_aux_flags(h),
            "aux_rects": torch.sigmoid(self.head_aux_rects(h)),
            "hints_cont": torch.sigmoid(self.head_hints_cont(h)),
            "hints_pair_logits": self.head_hints_pairs(h),
        }

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_p, logvar_p = self.encode_prior(cond)
        mu_q, logvar_q = self.encode_posterior(x, cond)
        std_q = torch.exp(0.5 * logvar_q)
        z = mu_q + std_q * torch.randn_like(std_q)
        preds = self.decode(z, cond)
        return preds, mu_q, logvar_q, mu_p, logvar_p

    @torch.inference_mode()
    def preds_to_vector(self, preds: dict[str, torch.Tensor]) -> np.ndarray:
        """Pack structured decoder outputs into `[B, 145]` feature vectors for decoding."""
        present = torch.sigmoid(preds["present_logits"])
        geom_typo = preds["geom_typo"].reshape(-1, 60)
        align_probs = F.softmax(preds["align_logits"], dim=-1).reshape(-1, 30)
        cargo_spans = preds["cargo_spans"]
        cargo_flags = torch.sigmoid(preds["cargo_flag_logits"])
        notify_p = F.softmax(preds["notify_logits"], dim=-1)
        deliv_p = F.softmax(preds["deliv_logits"], dim=-1)
        bl_p = F.softmax(preds["bl_logits"], dim=-1)
        aux_flags = torch.sigmoid(preds["aux_flag_logits"])
        aux_rects = preds["aux_rects"]
        aux_packed = torch.cat(
            [
                aux_flags[:, 0:1],
                aux_rects[:, 0:4],
                aux_flags[:, 1:2],
                aux_rects[:, 4:8],
                aux_flags[:, 2:3],
            ],
            dim=-1,
        )
        hints_cont = preds["hints_cont"]
        hints_pairs = torch.sigmoid(preds["hints_pair_logits"])
        packed = torch.cat(
            [
                present,
                geom_typo,
                align_probs,
                cargo_spans,
                cargo_flags,
                notify_p,
                deliv_p,
                bl_p,
                aux_packed,
                hints_cont,
                hints_pairs,
            ],
            dim=-1,
        )
        return packed.detach().cpu().numpy().astype(np.float32)


def _differentiable_overlap_penalty(
    geom_typo: torch.Tensor, present_mask: torch.Tensor
) -> torch.Tensor:
    """Mean pairwise box overlap area among present semantic macro zones."""
    cx, cy, w, h = (
        geom_typo[:, :, 0],
        geom_typo[:, :, 1],
        geom_typo[:, :, 2],
        geom_typo[:, :, 3],
    )
    x1, y1 = cx - 0.5 * w, cy - 0.5 * h
    x2, y2 = cx + 0.5 * w, cy + 0.5 * h

    # Broadcast [B, 10, 1] vs [B, 1, 10]
    ix1 = torch.maximum(x1.unsqueeze(2), x1.unsqueeze(1))
    iy1 = torch.maximum(y1.unsqueeze(2), y1.unsqueeze(1))
    ix2 = torch.minimum(x2.unsqueeze(2), x2.unsqueeze(1))
    iy2 = torch.minimum(y2.unsqueeze(2), y2.unsqueeze(1))
    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)

    pair_mask = present_mask.unsqueeze(2) * present_mask.unsqueeze(1)
    triu = torch.triu(torch.ones(10, 10, device=geom_typo.device), diagonal=1).unsqueeze(0)
    masked_inter = inter * pair_mask * triu
    return masked_inter.sum(dim=(1, 2)) / torch.clamp((pair_mask * triu).sum(dim=(1, 2)), min=1.0)


def _hierarchy_penalty(geom_typo: torch.Tensor, present_mask: torch.Tensor) -> torch.Tensor:
    """Penalize inversions of canonical vertical B/L hierarchy (parties->route->cargo->footer)."""
    cy = geom_typo[:, :, 1]
    ordered_pairs = (
        (ZONE_INDEX["header_banner"], ZONE_INDEX["shipper"]),
        (ZONE_INDEX["shipper"], ZONE_INDEX["consignee"]),
        (ZONE_INDEX["consignee"], ZONE_INDEX["route_vessel"]),
        (ZONE_INDEX["route_vessel"], ZONE_INDEX["cargo_header"]),
        (ZONE_INDEX["cargo_header"], ZONE_INDEX["cargo_body"]),
        (ZONE_INDEX["cargo_body"], ZONE_INDEX["footer_issue"]),
    )
    pen = torch.zeros(geom_typo.shape[0], device=geom_typo.device)
    for top_i, bot_i in ordered_pairs:
        both = present_mask[:, top_i] * present_mask[:, bot_i]
        # Require bot_cy >= top_cy + 0.02
        pen = pen + both * F.relu((cy[:, top_i] + 0.02) - cy[:, bot_i])
    return pen / float(len(ordered_pairs))


def _cargo_col_order_penalty(cargo_spans: torch.Tensor) -> torch.Tensor:
    """Penalize non-monotonic 5-column cargo table boundaries (`x1 < x2 <= next_x1`)."""
    pen = torch.zeros(cargo_spans.shape[0], device=cargo_spans.device)
    # Within each column: x2 >= x1 + 0.06
    for i in range(5):
        pen = pen + F.relu((cargo_spans[:, 2 * i] + 0.06) - cargo_spans[:, 2 * i + 1])
    # Across adjacent columns: next_x1 >= prev_x1 + 0.06
    for i in range(4):
        pen = pen + F.relu((cargo_spans[:, 2 * i] + 0.06) - cargo_spans[:, 2 * (i + 1)])
    return pen / 9.0


def compute_cvae_loss(
    x: torch.Tensor,
    preds: dict[str, torch.Tensor],
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: torch.Tensor,
    logvar_p: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    kl_weight: float,
    kl_free_bits_per_dim: float = 0.15,
    overlap_weight: float,
    hierarchy_weight: float,
    col_order_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted structured CVAE reconstruction + KL + geometric regularization loss."""
    gt_present = x[:, _SL_PRESENT]
    gt_geom_typo = x[:, _SL_GEOM_TYPO].view(-1, 10, 6)
    gt_align_idx = x[:, _SL_ALIGN].view(-1, 10, 3).argmax(dim=-1)
    gt_cargo_spans = x[:, _SL_CARGO_SPANS]
    gt_cargo_flags = x[:, _SL_CARGO_FLAGS]
    gt_notify_idx = x[:, _SL_NOTIFY_P].argmax(dim=-1)
    gt_deliv_idx = x[:, _SL_DELIV_P].argmax(dim=-1)
    gt_bl_idx = x[:, _SL_BL_P].argmax(dim=-1)
    gt_aux_packed = x[:, _SL_AUX_FLAGS]
    gt_aux_flags = torch.stack(
        [gt_aux_packed[:, 0], gt_aux_packed[:, 5], gt_aux_packed[:, 10]], dim=-1
    )
    gt_aux_rects = torch.cat([gt_aux_packed[:, 1:5], gt_aux_packed[:, 6:10]], dim=-1)
    gt_hints_cont = x[:, _SL_HINTS_CONT]
    gt_hints_pairs = x[:, _SL_HINTS_PAIRS]

    l_present = F.binary_cross_entropy_with_logits(
        preds["present_logits"], gt_present, reduction="none"
    ).mean(dim=-1)

    mask_sum = torch.clamp(gt_present.sum(dim=-1), min=1.0)
    l_geom = (
        F.smooth_l1_loss(preds["geom_typo"], gt_geom_typo, beta=0.05, reduction="none").mean(dim=-1)
        * gt_present
    ).sum(dim=-1) / mask_sum

    l_align = (
        F.cross_entropy(
            preds["align_logits"].reshape(-1, 3), gt_align_idx.reshape(-1), reduction="none"
        ).view(-1, 10)
        * gt_present
    ).sum(dim=-1) / mask_sum

    l_cargo = F.smooth_l1_loss(
        preds["cargo_spans"], gt_cargo_spans, beta=0.04, reduction="none"
    ).mean(dim=-1) + 0.35 * F.binary_cross_entropy_with_logits(
        preds["cargo_flag_logits"], gt_cargo_flags, reduction="none"
    ).mean(dim=-1)

    l_place = (
        F.cross_entropy(preds["notify_logits"], gt_notify_idx, reduction="none")
        + F.cross_entropy(preds["deliv_logits"], gt_deliv_idx, reduction="none")
        + F.cross_entropy(preds["bl_logits"], gt_bl_idx, reduction="none")
    ) / 3.0

    l_aux_f = F.binary_cross_entropy_with_logits(
        preds["aux_flag_logits"], gt_aux_flags, reduction="none"
    ).mean(dim=-1)
    logo_m = gt_aux_flags[:, 0:1]
    stamp_m = gt_aux_flags[:, 1:2]
    rect_m = torch.cat([logo_m.expand(-1, 4), stamp_m.expand(-1, 4)], dim=-1)
    l_aux_r = (
        F.smooth_l1_loss(preds["aux_rects"], gt_aux_rects, beta=0.05, reduction="none") * rect_m
    ).sum(dim=-1) / torch.clamp(rect_m.sum(dim=-1), min=1.0)

    l_hints = F.smooth_l1_loss(
        preds["hints_cont"], gt_hints_cont, beta=0.04, reduction="none"
    ).mean(dim=-1) + 0.4 * F.binary_cross_entropy_with_logits(
        preds["hints_pair_logits"], gt_hints_pairs, reduction="none"
    ).mean(dim=-1)

    recon_per_doc = (
        1.5 * l_present
        + 18.0 * l_geom
        + 0.45 * l_align
        + 6.0 * l_cargo
        + 0.65 * l_place
        + 0.45 * l_aux_f
        + 1.5 * l_aux_r
        + 4.0 * l_hints
    )

    # Analytical KL(q(z|x,c) || p(z|c)) with per-dimension free-bits floor to prevent collapse.
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    kl_per_dim = 0.5 * (
        logvar_p - logvar_q + (var_q + (mu_q - mu_p).pow(2)) / torch.clamp(var_p, min=1e-6) - 1.0
    )
    kl_raw_per_doc = kl_per_dim.sum(dim=-1)
    kl_floored_per_doc = torch.clamp(kl_per_dim, min=kl_free_bits_per_dim).sum(dim=-1)

    l_ov = _differentiable_overlap_penalty(preds["geom_typo"], gt_present)
    l_hier = _hierarchy_penalty(preds["geom_typo"], gt_present)
    l_col = _cargo_col_order_penalty(preds["cargo_spans"])

    total_per_doc = (
        recon_per_doc
        + kl_weight * kl_floored_per_doc
        + overlap_weight * l_ov
        + hierarchy_weight * l_hier
        + col_order_weight * l_col
    )
    w_norm = sample_weights / torch.clamp(sample_weights.mean(), min=1e-6)
    loss = (total_per_doc * w_norm).mean()

    metrics = {
        "loss": float(loss.detach().cpu()),
        "recon": float(recon_per_doc.mean().detach().cpu()),
        "kl": float(kl_raw_per_doc.mean().detach().cpu()),
        "overlap": float(l_ov.mean().detach().cpu()),
        "geom": float(l_geom.mean().detach().cpu()),
    }
    return loss, metrics


def train_macro_layout_cvae(
    blueprints: list[MacroLayoutBlueprint],
    *,
    config: MacroLayoutTrainConfig | None = None,
    device: str = "cpu",
) -> tuple[MacroLayoutCVAE, dict[str, Any]]:
    """Train `MacroLayoutCVAE` on extracted gold (and optional silver) `MacroLayoutBlueprint`s."""
    if len(blueprints) < 8:
        raise ValueError(f"Need at least 8 blueprints to train CVAE, got {len(blueprints)}")
    cfg = config or MacroLayoutTrainConfig()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(device)

    x_np = np.stack([bp.to_feature_vector() for bp in blueprints], axis=0)
    c_np = np.stack([bp.condition.to_vector() for bp in blueprints], axis=0)
    w_np = np.asarray(
        [
            cfg.gold_sample_weight if bp.label_source == "gold_real" else cfg.silver_sample_weight
            for bp in blueprints
        ],
        dtype=np.float32,
    )

    # 90 / 10 deterministic train/val split for monitoring overfitting.
    n = len(blueprints)
    perm = np.random.default_rng(cfg.seed).permutation(n)
    n_val = max(2, min(100, round(0.10 * n)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    x_tr = torch.from_numpy(x_np[tr_idx]).to(dev)
    c_tr = torch.from_numpy(c_np[tr_idx]).to(dev)
    w_tr = torch.from_numpy(w_np[tr_idx]).to(dev)
    x_va = torch.from_numpy(x_np[val_idx]).to(dev)
    c_va = torch.from_numpy(c_np[val_idx]).to(dev)
    w_va = torch.from_numpy(w_np[val_idx]).to(dev)

    model = MacroLayoutCVAE(
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        cond_embed_dim=cfg.cond_embed_dim,
        dropout=cfg.dropout,
    ).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    t0 = time.perf_counter()
    n_tr = x_tr.shape[0]
    bs = min(cfg.batch_size, n_tr)
    history: list[dict[str, float]] = []
    best_val_recon = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        # 2-cycle KL annealing prevents posterior collapse while keeping sharp geometry.
        cycle_len = max(1, cfg.epochs // 2)
        cycle_pos = ((epoch - 1) % cycle_len) / max(1, cycle_len - 1)
        kl_w = cfg.kl_max_weight * min(1.0, cycle_pos * 1.4)

        order = torch.randperm(n_tr, device=dev)
        tr_metrics_accum: dict[str, float] = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "overlap": 0.0}
        n_batches = 0
        for start in range(0, n_tr, bs):
            idx = order[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            preds, mu_q, logvar_q, mu_p, logvar_p = model(x_tr[idx], c_tr[idx])
            loss, m = compute_cvae_loss(
                x_tr[idx],
                preds,
                mu_q,
                logvar_q,
                mu_p,
                logvar_p,
                w_tr[idx],
                kl_weight=kl_w,
                kl_free_bits_per_dim=cfg.kl_free_bits_per_dim,
                overlap_weight=cfg.overlap_weight,
                hierarchy_weight=cfg.hierarchy_weight,
                col_order_weight=cfg.col_order_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            for k in tr_metrics_accum:
                tr_metrics_accum[k] += m[k]
            n_batches += 1
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            va_preds, va_mu_q, va_lv_q, va_mu_p, va_lv_p = model(x_va, c_va)
            _, va_m = compute_cvae_loss(
                x_va,
                va_preds,
                va_mu_q,
                va_lv_q,
                va_mu_p,
                va_lv_p,
                w_va,
                kl_weight=kl_w,
                kl_free_bits_per_dim=cfg.kl_free_bits_per_dim,
                overlap_weight=cfg.overlap_weight,
                hierarchy_weight=cfg.hierarchy_weight,
                col_order_weight=cfg.col_order_weight,
            )

        if epoch >= max(5, cfg.epochs // 4) and va_m["recon"] < best_val_recon:
            best_val_recon = va_m["recon"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, cfg.epochs) or epoch % max(1, cfg.epochs // 8) == 0:
            history.append(
                {
                    "epoch": float(epoch),
                    "kl_weight": round(kl_w, 4),
                    "train_loss": round(tr_metrics_accum["loss"] / max(n_batches, 1), 4),
                    "train_recon": round(tr_metrics_accum["recon"] / max(n_batches, 1), 4),
                    "train_overlap": round(tr_metrics_accum["overlap"] / max(n_batches, 1), 6),
                    "val_recon": round(va_m["recon"], 4),
                    "val_kl": round(va_m["kl"], 4),
                    "val_overlap": round(va_m["overlap"], 6),
                }
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    elapsed = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    report = {
        "n_blueprints_total": len(blueprints),
        "n_gold": sum(1 for bp in blueprints if bp.label_source == "gold_real"),
        "n_silver": sum(1 for bp in blueprints if bp.label_source == "silver_r33"),
        "n_train": int(n_tr),
        "n_val": int(n_val),
        "n_params": int(n_params),
        "device": str(dev),
        "elapsed_seconds": round(elapsed, 2),
        "best_val_recon": round(best_val_recon, 4),
        "config": asdict(cfg),
        "history": history,
    }
    return model, report


def save_macro_layout_checkpoint(
    model: MacroLayoutCVAE,
    report: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Persist CVAE weights, architecture metadata, and training report cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "macro_layout_cvae.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": {
                "layout_dim": model.layout_dim,
                "cond_dim": model.cond_dim,
                "latent_dim": model.latent_dim,
                "hidden_dim": model.hidden_dim,
                "cond_embed_dim": model.cond_embed_dim,
            },
        },
        ckpt_path,
    )
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return ckpt_path


def load_macro_layout_checkpoint(ckpt_path: Path, *, device: str = "cpu") -> MacroLayoutCVAE:
    """Load a saved `MacroLayoutCVAE` checkpoint."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"MacroLayoutCVAE checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = payload["arch"]
    model = MacroLayoutCVAE(
        layout_dim=int(arch["layout_dim"]),
        cond_dim=int(arch["cond_dim"]),
        latent_dim=int(arch["latent_dim"]),
        hidden_dim=int(arch["hidden_dim"]),
        cond_embed_dim=int(arch["cond_embed_dim"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def sample_macro_blueprints(
    model: MacroLayoutCVAE,
    conditions: list[LayoutCondition],
    *,
    temperature: float = 1.0,
    seed: int = 3551,
    device: str = "cpu",
    reference_blueprints: list[MacroLayoutBlueprint] | None = None,
    min_l1_novelty: float = 0.0,
    max_oversample_factor: int = 4,
    id_prefix: str = "cvae_bp",
) -> list[MacroLayoutBlueprint]:
    """Sample valid, non-overlapping `MacroLayoutBlueprint`s from the learned conditional prior."""
    if not conditions:
        raise ValueError("conditions must be non-empty")
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    ref_geom: np.ndarray | None = None
    if reference_blueprints and min_l1_novelty > 0.0:
        ref_geom = np.stack(
            [bp.to_feature_vector()[_SL_GEOM_TYPO] for bp in reference_blueprints], axis=0
        )

    out: list[tuple[int, MacroLayoutBlueprint]] = []
    n_target = len(conditions)
    c_mat = np.stack([c.to_vector() for c in conditions], axis=0)

    # Oversample if novelty filtering is requested so we still hit `n_target` cleanly.
    total_rounds = max(1, max_oversample_factor) if ref_geom is not None else 1
    needed_indices = list(range(n_target))

    for round_idx in range(total_rounds):
        if not needed_indices:
            break
        cond_t = torch.from_numpy(c_mat[needed_indices]).to(dev)
        mu_p, logvar_p = model.encode_prior(cond_t)
        std_p = torch.exp(0.5 * logvar_p) * float(temperature)
        eps = torch.randn(mu_p.shape, generator=gen, dtype=mu_p.dtype).to(dev)
        z = mu_p + std_p * eps
        vecs = model.preds_to_vector(model.decode(z, cond_t))

        next_needed: list[int] = []
        for local_i, orig_i in enumerate(needed_indices):
            vec = vecs[local_i]
            if ref_geom is not None and round_idx + 1 < total_rounds:
                g_vec = vec[_SL_GEOM_TYPO]
                min_dist = float(np.abs(ref_geom - g_vec).mean(axis=1).min())
                if min_dist < min_l1_novelty:
                    next_needed.append(orig_i)
                    continue
            bp = MacroLayoutBlueprint.from_feature_vector(
                vec,
                blueprint_id=f"{id_prefix}_{orig_i:05d}",
                condition=conditions[orig_i],
                source_document_id=f"{id_prefix}_{orig_i:05d}",
                label_source="generated_cvae",
            )
            out.append((orig_i, bp))
        needed_indices = next_needed

    out.sort(key=lambda item: item[0])
    return [bp for _, bp in out]


def summarize_macro_zone_names() -> tuple[str, ...]:
    """Expose canonical zone order for downstream reporting."""
    return MACRO_ZONE_NAMES
