"""Stage 2b: 14-Slot AdaLN-Zero DiT Conditional Flow Matching for Subsequent Pages (`p2..p5`).

Models `p_phi(L_k | s(L_0), L_{k-1}, a_k, k/N, c)` over the 162-D continuation layout space
(`14` fine-grained continuation slots x `10`-D tokens + `22`-D global page/cargo-grid token)
conditioned on the 57-D `ContinuationPageCondition`:
  - Reuses the exact AdaLN-Zero DiT backbone (`MacroLayoutDiTFlow`), presence-masked minibatch OT
    pairing, vectorized pairwise slot-overlap penalty, and Heun RK2 CFG ODE solver from
    `flow_model.py` (DRY, zero duplicated neural machinery).
  - Adds continuation-specific `t^2`-weighted LACE geometric constraints:
      1. 14-slot pairwise overlap penalty,
      2. Vertical band hierarchy (repeat headers -> cargo col headers -> body -> footer),
      3. Two-column legal-terms separation (`legal_clauses_col1.x2 <= legal_clauses_col2.x1`),
      4. Monotonic 5-column continuation cargo grid ordering (active when cargo/container body is
         present).
  - Provides full end-to-end Two-Stage generation (`sample_multipage_document_blueprints`):
      Stage 1 (`MacroLayoutDiTFlow`) -> Stage 2a (`PageSequencePrior`) -> Stage 2b autoregressive
      `ContinuationPageDiTFlow` loop `k = 1 .. N - 1`, plus Flow Inpainting & `FlowEdit` support.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_BODY_SLOTS,
    CONT_CONDITION_DIM,
    CONT_CONDITION_DIM_NO_CORRIDOR,
    CONT_DIT_FLOW_DIM,
    CONT_FOOTER_SLOTS,
    CONT_GLOBAL_DIM,
    CONT_HEADER_SLOTS,
    CONT_SLOT_INDEX,
    CONT_SLOT_NAMES,
    CONT_SLOT_TOKEN_DIM,
    NUM_CONT_SLOTS,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
    Page0StyleSummary,
    PageSequencePrior,
    PrevPageSummary,
    RiderArchetype,
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
    InpaintMaskConfig,
    MacroLayoutDiTFlow,
    _differentiable_fine_overlap_penalty,
    _integrate_heun_cfg_range,
    _minibatch_ot_pair_masked,
    _resolve_band_index_groups,
    build_fixed_inpaint_val_grid,
    build_fixed_val_grid,
    sample_dit_flow_blueprints,
    sample_inpaint_pin_masks,
    warm_start_inpaint_dit_from_base,
)
from document_ocr.synthesis.direct_layout.macro_layout.model import _cargo_col_order_penalty
from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (
    FlowOptimizerConfig,
    build_flow_optimizer,
    set_optimizer_eval_mode,
    set_optimizer_train_mode,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    LayoutCondition,
    MacroLayoutBlueprint,
)

_CONT_SLOT_FLAT_DIM: int = NUM_CONT_SLOTS * CONT_SLOT_TOKEN_DIM  # 140

# Semantic continuation-page band presets for mask-conditioned Stage 2b inpainting.
CONT_INPAINT_BAND_GROUPS: tuple[tuple[str, ...], ...] = (
    # Repeat header band pinned -> vary continuation body & footer
    CONT_HEADER_SLOTS,
    # Header + footer frame pinned -> vary interior cargo / container / legal body
    (*CONT_HEADER_SLOTS, *CONT_FOOTER_SLOTS),
    # Body pinned -> vary repeat header & footer placement
    CONT_BODY_SLOTS,
    # Two-column legal page: pin left column + header -> vary right column & footer
    (*CONT_HEADER_SLOTS, "legal_clauses_col1"),
)

_CONT_GLOBAL_GROUP_SLICES: tuple[slice, ...] = (
    slice(0, 13),  # continuation cargo column spans + rules flags
    slice(13, 22),  # margins, typography, two-column structure
    slice(0, CONT_GLOBAL_DIM),  # full 22-D global token
)


@dataclass(frozen=True)
class ContinuationDiTConfig:
    """Hyperparameters for Stage 2b `ContinuationPageDiTFlow` OT-CFM & Inpainting training."""

    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    mlp_ratio: float = 2.5
    time_embed_dim: int = 64
    cond_embed_dim: int = 96
    dropout: float = 0.05
    epochs: int = 450
    batch_size: int = 64
    learning_rate: float = 8.0e-4
    weight_decay: float = 1.0e-4
    cond_drop_prob: float = 0.15
    use_minibatch_ot: bool = True
    overlap_weight: float = 0.0
    hierarchy_weight: float = 0.0
    two_col_weight: float = 0.5
    col_order_weight: float = 0.5
    gold_sample_weight: float = 1.0
    silver_sample_weight: float = 1.0
    unlabeled_sample_weight: float = 1.0
    val_t_grid_size: int = 8
    inpaint_conditioning: bool = False
    inpaint_mask: InpaintMaskConfig = field(
        default_factory=lambda: InpaintMaskConfig(min_local_unpinned=1, max_local_unpinned=2)
    )
    include_corridor: bool = True
    warm_start_checkpoint: str | None = None
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)
    seed: int = 3811


@dataclass(frozen=True)
class MultiPageDocumentBlueprint:
    """Complete coherent multi-page B/L layout (`Page 0` + `0..4` continuation pages)."""

    document_id: str
    page0: MacroLayoutBlueprint
    continuation_pages: tuple[ContinuationPageBlueprint, ...] = ()

    @property
    def n_pages(self) -> int:
        return 1 + len(self.continuation_pages)

    @property
    def archetype_sequence(self) -> tuple[RiderArchetype, ...]:
        return tuple(cbp.condition.archetype for cbp in self.continuation_pages)


class ContinuationPageDiTFlow(MacroLayoutDiTFlow):
    """AdaLN-Zero DiT OT-CFM velocity network over 14 continuation slots + 1 global token."""

    def __init__(
        self,
        *,
        n_slots: int = NUM_CONT_SLOTS,
        slot_dim: int = CONT_SLOT_TOKEN_DIM,
        global_dim: int = CONT_GLOBAL_DIM,
        cond_dim: int = CONT_CONDITION_DIM,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        mlp_ratio: float = 2.5,
        time_embed_dim: int = 64,
        cond_embed_dim: int = 96,
        dropout: float = 0.05,
        inpaint_conditioning: bool = False,
        include_corridor: bool | None = None,
    ) -> None:
        super().__init__(
            n_slots=n_slots,
            slot_dim=slot_dim,
            global_dim=global_dim,
            cond_dim=cond_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            mlp_ratio=mlp_ratio,
            time_embed_dim=time_embed_dim,
            cond_embed_dim=cond_embed_dim,
            dropout=dropout,
            inpaint_conditioning=inpaint_conditioning,
            include_corridor=(
                include_corridor
                if include_corridor is not None
                else (cond_dim != CONT_CONDITION_DIM_NO_CORRIDOR)
            ),
        )


def _build_cont_global_weights(device: torch.device) -> torch.Tensor:
    """Feature weights for the 22-D global continuation page/cargo-grid token."""
    w = torch.ones(CONT_GLOBAL_DIM, device=device, dtype=torch.float32)
    w[0:10] = 1.8  # continuation cargo column spans
    w[10:13] = 0.9  # seal/rules flags
    w[13:17] = 3.2  # left, right, top, bottom page margins (tightly coupled to Page 0)
    w[17:19] = 2.4  # median font_h, median line_pitch
    w[19:22] = 2.8  # n_regions_norm, is_two_column, gutter_x
    return w


def _build_cont_sample_dim_mask(
    x1: torch.Tensor,
    global_weights: torch.Tensor,
) -> torch.Tensor:
    """Build `[B, 162]` presence-masked velocity weights so absent slots never bias geometry."""
    bs = x1.shape[0]
    dev = x1.device
    slots = x1[:, :_CONT_SLOT_FLAT_DIM].view(bs, NUM_CONT_SLOTS, CONT_SLOT_TOKEN_DIM)
    gt_pres = (slots[:, :, 0] > 0.5).to(x1.dtype)  # [B, 14]

    slot_w = torch.zeros_like(slots)
    slot_w[:, :, 0] = 2.2  # presence bit ALWAYS supervised
    slot_w[:, :, 1:5] = 3.2 * gt_pres.unsqueeze(-1)  # cx, cy, w, h masked by presence
    slot_w[:, :, 5:7] = 1.8 * gt_pres.unsqueeze(-1)  # font_h, line_pitch masked by presence
    slot_w[:, :, 7:10] = 1.0 * gt_pres.unsqueeze(-1)  # align one-hot masked by presence

    # Mask continuation cargo-column spans when the page has no cargo/container body at all
    # (e.g., pure legal_terms or freight_schedule pages).
    has_cargo = (
        (gt_pres[:, CONT_SLOT_INDEX["cargo_col_headers"]] > 0.5)
        | (gt_pres[:, CONT_SLOT_INDEX["cargo_goods_body"]] > 0.5)
        | (gt_pres[:, CONT_SLOT_INDEX["container_list_block"]] > 0.5)
    ).to(x1.dtype)
    glob_w = global_weights.unsqueeze(0).expand(bs, -1).clone()
    glob_w[:, 0:10] = glob_w[:, 0:10] * (0.15 + 0.85 * has_cargo.unsqueeze(-1))

    return torch.cat([slot_w.reshape(bs, _CONT_SLOT_FLAT_DIM), glob_w], dim=-1).to(dev)


def _continuation_hierarchy_penalty(
    slot_tokens_hat: torch.Tensor,
    gt_present: torch.Tensor,
) -> torch.Tensor:
    """Penalize vertical band inversions (repeat headers -> cargo headers -> body -> footer)."""
    cy = slot_tokens_hat[:, :, 2]
    h = torch.clamp(slot_tokens_hat[:, :, 4], min=0.008)
    y1 = cy - 0.5 * h
    y2 = cy + 0.5 * h

    ordered_pairs: list[tuple[str, str]] = []
    for h_slot in CONT_HEADER_SLOTS:
        if h_slot == "page_num_indicator":
            # Page numbers can legitimately sit either at top header or bottom footer.
            continue
        for b_slot in CONT_BODY_SLOTS:
            ordered_pairs.append((h_slot, b_slot))
    for below_c in ("cargo_goods_body", "container_list_block"):
        ordered_pairs.append(("cargo_col_headers", below_c))
    for b_slot in CONT_BODY_SLOTS:
        for f_slot in CONT_FOOTER_SLOTS:
            ordered_pairs.append((b_slot, f_slot))

    pen = torch.zeros(slot_tokens_hat.shape[0], device=cy.device, dtype=cy.dtype)
    for above, below in ordered_pairs:
        ia, ib = CONT_SLOT_INDEX[above], CONT_SLOT_INDEX[below]
        both = gt_present[:, ia] * gt_present[:, ib]
        pen = pen + both * F.relu(y2[:, ia] - y1[:, ib] + 0.004)
    return pen / float(len(ordered_pairs))


def _two_column_separation_penalty(
    slot_tokens_hat: torch.Tensor,
    gt_present: torch.Tensor,
) -> torch.Tensor:
    """Penalize horizontal crossing between `legal_clauses_col1` and `legal_clauses_col2`."""
    i1 = CONT_SLOT_INDEX["legal_clauses_col1"]
    i2 = CONT_SLOT_INDEX["legal_clauses_col2"]
    both = gt_present[:, i1] * gt_present[:, i2]
    c1_x2 = slot_tokens_hat[:, i1, 1] + 0.5 * torch.clamp(slot_tokens_hat[:, i1, 3], min=0.01)
    c2_x1 = slot_tokens_hat[:, i2, 1] - 0.5 * torch.clamp(slot_tokens_hat[:, i2, 3], min=0.01)
    return both * F.relu(c1_x2 - c2_x1 + 0.006)


def compute_continuation_dit_loss(
    model: ContinuationPageDiTFlow,
    x1: torch.Tensor,
    cond: torch.Tensor,
    sample_weights: torch.Tensor,
    global_weights: torch.Tensor,
    *,
    cond_drop_prob: float,
    use_minibatch_ot: bool,
    overlap_weight: float,
    hierarchy_weight: float,
    two_col_weight: float,
    col_order_weight: float,
    training: bool,
    fixed_x0: torch.Tensor | None = None,
    fixed_t: torch.Tensor | None = None,
    pin_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Presence-masked OT-CFM velocity MSE + `t^2`-weighted 14-slot continuation LACE penalties.

    When `pin_mask` is supplied (`[B, 162]`), pinned slots stay clean at `x1`, velocity MSE is
    masked strictly to unpinned active dimensions, and LACE geometric penalties run on the
    composite layout `pin_mask * x1 + (1 - pin_mask) * x1_hat`.
    """
    bs = x1.shape[0]
    dev = x1.device
    dim_mask = _build_cont_sample_dim_mask(x1, global_weights)
    ot_mask = dim_mask * (1.0 - pin_mask) if pin_mask is not None else dim_mask

    if fixed_x0 is not None:
        x0 = fixed_x0
    else:
        x0 = 0.5 + 0.35 * torch.randn_like(x1)
        if use_minibatch_ot and bs >= 2:
            x0 = _minibatch_ot_pair_masked(x0, x1, ot_mask)

    t = fixed_t if fixed_t is not None else torch.rand(bs, device=dev, dtype=x1.dtype)
    t_col = t.unsqueeze(-1)
    x_t_ot = (1.0 - t_col) * x0 + t_col * x1
    u_t = x1 - x0

    cond_mask: torch.Tensor | None = None
    if training and cond_drop_prob > 0.0:
        cond_mask = (torch.rand(bs, device=dev) >= cond_drop_prob).to(x1.dtype)

    slot_pin_mask: torch.Tensor | None = None
    if pin_mask is not None:
        x_t = pin_mask * x1 + (1.0 - pin_mask) * x_t_ot
        v_pred = model(x_t, t, cond, cond_mask=cond_mask, pin_mask=pin_mask, x1_context=x1)
        eff_dim_mask = dim_mask * (1.0 - pin_mask)
        x1_hat_raw = torch.clamp(x_t_ot + (1.0 - t_col) * v_pred, 0.0, 1.0)
        x1_hat = pin_mask * x1 + (1.0 - pin_mask) * x1_hat_raw
        slot_pin_mask = pin_mask[:, :_CONT_SLOT_FLAT_DIM].view(
            bs, NUM_CONT_SLOTS, CONT_SLOT_TOKEN_DIM
        )[:, :, 0]
    else:
        x_t = x_t_ot
        v_pred = model(x_t, t, cond, cond_mask=cond_mask)
        eff_dim_mask = dim_mask
        x1_hat = torch.clamp(x_t + (1.0 - t_col) * v_pred, 0.0, 1.0)

    vel_num = ((v_pred - u_t).pow(2) * eff_dim_mask).sum(dim=-1)
    vel_mse_per_doc = vel_num / torch.clamp(eff_dim_mask.sum(dim=-1), min=1.0)

    slots_hat = x1_hat[:, :_CONT_SLOT_FLAT_DIM].view(bs, NUM_CONT_SLOTS, CONT_SLOT_TOKEN_DIM)
    gt_present = (
        x1[:, :_CONT_SLOT_FLAT_DIM].view(bs, NUM_CONT_SLOTS, CONT_SLOT_TOKEN_DIM)[:, :, 0] > 0.5
    ).to(x1.dtype)
    cargo_hat = x1_hat[:, _CONT_SLOT_FLAT_DIM : _CONT_SLOT_FLAT_DIM + 10]
    has_cargo = (
        (gt_present[:, CONT_SLOT_INDEX["cargo_col_headers"]] > 0.5)
        | (gt_present[:, CONT_SLOT_INDEX["cargo_goods_body"]] > 0.5)
        | (gt_present[:, CONT_SLOT_INDEX["container_list_block"]] > 0.5)
    ).to(x1.dtype)

    t_weight = t.pow(2)
    l_ov = _differentiable_fine_overlap_penalty(slots_hat, gt_present, slot_pin_mask=slot_pin_mask)
    l_hier = _continuation_hierarchy_penalty(slots_hat, gt_present)
    l_twocol = _two_column_separation_penalty(slots_hat, gt_present)
    l_col = has_cargo * _cargo_col_order_penalty(cargo_hat)

    geom_reg = t_weight * (
        overlap_weight * l_ov
        + hierarchy_weight * l_hier
        + two_col_weight * l_twocol
        + col_order_weight * l_col
    )

    total_per_doc = vel_mse_per_doc + geom_reg
    w_norm = sample_weights / torch.clamp(sample_weights.mean(), min=1e-6)
    loss = (total_per_doc * w_norm).mean()

    metrics = {
        "loss": float(loss.detach().cpu()),
        "vel_mse": float(vel_mse_per_doc.mean().detach().cpu()),
        "overlap": float(l_ov.mean().detach().cpu()),
        "two_col": float(l_twocol.mean().detach().cpu()),
        "geom_reg": float(geom_reg.mean().detach().cpu()),
    }
    return loss, metrics


def train_continuation_dit_flow(
    blueprints: Sequence[ContinuationPageBlueprint],
    *,
    config: ContinuationDiTConfig | None = None,
    device: str = "cpu",
    val_doc_ids: frozenset[str] | None = None,
) -> tuple[ContinuationPageDiTFlow, dict[str, Any]]:
    """Train `ContinuationPageDiTFlow` (base OT-CFM or warm-started mask-conditioned Inpainting)."""
    if len(blueprints) < 8:
        raise ValueError(
            f"Need at least 8 continuation blueprints to train, got {len(blueprints)}"
        )
    cfg = config or ContinuationDiTConfig()
    if cfg.warm_start_checkpoint and not cfg.inpaint_conditioning:
        raise ValueError(
            "warm_start_checkpoint requires inpaint_conditioning=True; set inpaint_conditioning"
        )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(device)

    x_np = np.stack([bp.to_dit_flow_vector() for bp in blueprints], axis=0)
    c_np = np.stack(
        [bp.condition.to_vector(include_corridor=cfg.include_corridor) for bp in blueprints],
        axis=0,
    )
    eff_cond_dim = CONT_CONDITION_DIM if cfg.include_corridor else CONT_CONDITION_DIM_NO_CORRIDOR
    if c_np.shape[1] != eff_cond_dim:
        raise ValueError(f"Condition dim mismatch: got {c_np.shape[1]}, expected {eff_cond_dim}")
    source_w = {
        "gold_real": cfg.gold_sample_weight,
        "silver_r33": cfg.silver_sample_weight,
        "silver_r33_relaxed": cfg.silver_sample_weight,
        "llm_layout_tagged": cfg.silver_sample_weight,
        "visual_caption_unlabeled": cfg.unlabeled_sample_weight,
    }
    w_np = np.asarray(
        [source_w.get(bp.label_source, cfg.silver_sample_weight) for bp in blueprints],
        dtype=np.float32,
    )

    # Split strictly by `source_document_id` so pages from the same PDF never straddle train/val.
    unique_docs = sorted({bp.source_document_id for bp in blueprints})
    rng = np.random.default_rng(cfg.seed)
    if val_doc_ids is not None:
        val_idx = np.asarray(
            [i for i, bp in enumerate(blueprints) if bp.source_document_id in val_doc_ids],
            dtype=np.int64,
        )
        tr_idx = np.asarray(
            [i for i, bp in enumerate(blueprints) if bp.source_document_id not in val_doc_ids],
            dtype=np.int64,
        )
        if len(val_idx) < 2 or len(tr_idx) < 4:
            raise ValueError(
                f"val_doc_ids split invalid for Continuation blueprints: tr={len(tr_idx)}, val={len(val_idx)}"
            )
    elif len(unique_docs) >= 4:
        perm_docs = list(rng.permutation(unique_docs))
        n_val_docs = max(1, min(120, round(0.10 * len(unique_docs))))
        val_doc_set = set(perm_docs[:n_val_docs])
        val_idx = np.asarray(
            [i for i, bp in enumerate(blueprints) if bp.source_document_id in val_doc_set],
            dtype=np.int64,
        )
        tr_idx = np.asarray(
            [i for i, bp in enumerate(blueprints) if bp.source_document_id not in val_doc_set],
            dtype=np.int64,
        )
    else:
        perm = rng.permutation(len(blueprints))
        n_val = max(2, round(0.15 * len(blueprints)))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

    x_tr = torch.from_numpy(x_np[tr_idx]).to(dev)
    c_tr = torch.from_numpy(c_np[tr_idx]).to(dev)
    w_tr = torch.from_numpy(w_np[tr_idx]).to(dev)
    x_va = torch.from_numpy(x_np[val_idx]).to(dev)
    c_va = torch.from_numpy(c_np[val_idx]).to(dev)
    w_va = torch.from_numpy(w_np[val_idx]).to(dev)
    global_w = _build_cont_global_weights(dev)

    if cfg.warm_start_checkpoint:
        base_model = load_continuation_dit_checkpoint(
            Path(cfg.warm_start_checkpoint).resolve(), device="cpu"
        )
        if base_model.cond_dim != eff_cond_dim:
            raise ValueError(
                f"Warm-start cond_dim ({base_model.cond_dim}) != target ({eff_cond_dim})"
            )
        model = warm_start_inpaint_dit_from_base(base_model, dropout=cfg.dropout).to(dev)
    else:
        model = ContinuationPageDiTFlow(
            n_slots=NUM_CONT_SLOTS,
            slot_dim=CONT_SLOT_TOKEN_DIM,
            global_dim=CONT_GLOBAL_DIM,
            cond_dim=eff_cond_dim,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            mlp_ratio=cfg.mlp_ratio,
            time_embed_dim=cfg.time_embed_dim,
            cond_embed_dim=cfg.cond_embed_dim,
            dropout=cfg.dropout,
            inpaint_conditioning=cfg.inpaint_conditioning,
            include_corridor=cfg.include_corridor,
        ).to(dev)

    t0 = time.perf_counter()
    n_tr = x_tr.shape[0]
    bs = min(cfg.batch_size, n_tr)
    batches_per_epoch = (n_tr + bs - 1) // bs
    built_opt = build_flow_optimizer(
        model,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        epochs=cfg.epochs,
        total_steps=cfg.epochs * batches_per_epoch,
        config=cfg.optimizer,
    )
    optimizer = built_opt.optimizer
    scheduler = built_opt.scheduler

    cont_band_groups = _resolve_band_index_groups(CONT_INPAINT_BAND_GROUPS, CONT_SLOT_INDEX)
    val_pin_masks: torch.Tensor | None = None
    val_mask_modes: tuple[str, ...] = ()
    if cfg.inpaint_conditioning:
        val_x0_grid, val_t_grid, val_pin_masks, val_mask_modes = build_fixed_inpaint_val_grid(
            x_va,
            n_t_steps=cfg.val_t_grid_size,
            seed=cfg.seed + 9973,
            n_slots=NUM_CONT_SLOTS,
            slot_dim=CONT_SLOT_TOKEN_DIM,
            global_dim=CONT_GLOBAL_DIM,
            band_index_groups=cont_band_groups,
            global_group_slices=_CONT_GLOBAL_GROUP_SLICES,
            mask_cfg=cfg.inpaint_mask,
        )
    else:
        val_x0_grid, val_t_grid = build_fixed_val_grid(
            x_va,
            n_t_steps=cfg.val_t_grid_size,
            seed=cfg.seed + 9973,
        )
    val_t_tensors = [
        torch.full((x_va.shape[0],), tv, device=dev, dtype=x_va.dtype) for tv in val_t_grid
    ]
    train_mask_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 4219)

    history: list[dict[str, float]] = []
    best_val_mse = float("inf")
    best_val_overlap = float("inf")
    best_val_base_mse = float("inf")
    best_val_inpaint_mse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    warmup_steps_val = int(built_opt.resolved_summary.get("warmup_steps") or 0)
    warmup_epochs = max(1, (warmup_steps_val + batches_per_epoch - 1) // max(batches_per_epoch, 1))
    best_start_epoch = (
        min(cfg.epochs, max(2, warmup_epochs + 5))
        if cfg.warm_start_checkpoint
        else min(cfg.epochs, max(5, cfg.epochs // 4))
    )
    last_va_m: dict[str, float] = {
        "vel_mse": float("inf"),
        "overlap": float("inf"),
        "base_vel_mse": float("inf"),
        "inpaint_vel_mse": float("inf"),
    }

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        set_optimizer_train_mode(built_opt)
        order = torch.randperm(n_tr, device=dev)
        tr_accum = {"loss": 0.0, "vel_mse": 0.0, "overlap": 0.0, "two_col": 0.0}
        n_batches = 0
        for start in range(0, n_tr, bs):
            idx = order[start : start + bs]
            batch_x1 = x_tr[idx]
            batch_pin_mask: torch.Tensor | None = None
            if cfg.inpaint_conditioning:
                batch_pin_mask = sample_inpaint_pin_masks(
                    batch_x1,
                    n_slots=NUM_CONT_SLOTS,
                    slot_dim=CONT_SLOT_TOKEN_DIM,
                    global_dim=CONT_GLOBAL_DIM,
                    band_index_groups=cont_band_groups,
                    global_group_slices=_CONT_GLOBAL_GROUP_SLICES,
                    mask_cfg=cfg.inpaint_mask,
                    generator=train_mask_gen,
                )
            optimizer.zero_grad(set_to_none=True)
            loss, m = compute_continuation_dit_loss(
                model,
                batch_x1,
                c_tr[idx],
                w_tr[idx],
                global_w,
                cond_drop_prob=cfg.cond_drop_prob,
                use_minibatch_ot=cfg.use_minibatch_ot,
                overlap_weight=cfg.overlap_weight,
                hierarchy_weight=cfg.hierarchy_weight,
                two_col_weight=cfg.two_col_weight,
                col_order_weight=cfg.col_order_weight,
                training=True,
                pin_mask=batch_pin_mask,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            for k in tr_accum:
                tr_accum[k] += m[k]
            n_batches += 1
        if scheduler is not None:
            scheduler.step()

        model.eval()
        set_optimizer_eval_mode(built_opt)
        va_accum: dict[str, float] = {
            "loss": 0.0,
            "vel_mse": 0.0,
            "overlap": 0.0,
            "two_col": 0.0,
            "geom_reg": 0.0,
        }
        base_mses: list[float] = []
        inpaint_mses: list[float] = []
        with torch.inference_mode():
            for k_idx in range(len(val_t_grid)):
                pm_k = val_pin_masks[k_idx] if val_pin_masks is not None else None
                _, m_k = compute_continuation_dit_loss(
                    model,
                    x_va,
                    c_va,
                    w_va,
                    global_w,
                    cond_drop_prob=0.0,
                    use_minibatch_ot=False,
                    overlap_weight=cfg.overlap_weight,
                    hierarchy_weight=cfg.hierarchy_weight,
                    two_col_weight=cfg.two_col_weight,
                    col_order_weight=cfg.col_order_weight,
                    training=False,
                    fixed_x0=val_x0_grid[k_idx],
                    fixed_t=val_t_tensors[k_idx],
                    pin_mask=pm_k,
                )
                for k in va_accum:
                    va_accum[k] += m_k[k]
                if val_mask_modes:
                    if val_mask_modes[k_idx] == "empty":
                        base_mses.append(m_k["vel_mse"])
                    else:
                        inpaint_mses.append(m_k["vel_mse"])
        va_m = {k: v / float(len(val_t_grid)) for k, v in va_accum.items()}
        va_m["base_vel_mse"] = float(np.mean(base_mses)) if base_mses else va_m["vel_mse"]
        va_m["inpaint_vel_mse"] = float(np.mean(inpaint_mses)) if inpaint_mses else va_m["vel_mse"]
        last_va_m = va_m

        if epoch >= best_start_epoch and va_m["vel_mse"] < best_val_mse:
            best_val_mse = va_m["vel_mse"]
            best_val_overlap = va_m["overlap"]
            best_val_base_mse = va_m["base_vel_mse"]
            best_val_inpaint_mse = va_m["inpaint_vel_mse"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, cfg.epochs) or epoch % max(1, cfg.epochs // 10) == 0:
            row: dict[str, float] = {
                "epoch": float(epoch),
                "train_loss": round(tr_accum["loss"] / max(n_batches, 1), 5),
                "train_vel_mse": round(tr_accum["vel_mse"] / max(n_batches, 1), 5),
                "train_overlap": round(tr_accum["overlap"] / max(n_batches, 1), 6),
                "val_vel_mse": round(va_m["vel_mse"], 5),
                "val_overlap": round(va_m["overlap"], 6),
            }
            if cfg.inpaint_conditioning:
                row["val_base_vel_mse"] = round(va_m["base_vel_mse"], 5)
                row["val_inpaint_vel_mse"] = round(va_m["inpaint_vel_mse"], 5)
            history.append(row)

    set_optimizer_eval_mode(built_opt)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    elapsed = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    report: dict[str, Any] = {
        "model_family": (
            "ContinuationPageDiTFlow_14Slots_Inpaint_OT_CFM"
            if cfg.inpaint_conditioning
            else "ContinuationPageDiTFlow_14Slots_OT_CFM"
        ),
        "inpaint_conditioning": cfg.inpaint_conditioning,
        "include_corridor": cfg.include_corridor,
        "cond_dim": int(model.cond_dim),
        "warm_start_checkpoint": cfg.warm_start_checkpoint,
        "n_pages_total": len(blueprints),
        "n_unique_documents": len(unique_docs),
        "n_gold": sum(1 for bp in blueprints if bp.label_source == "gold_real"),
        "n_silver": sum(1 for bp in blueprints if bp.label_source == "silver_r33"),
        "n_silver_relaxed": sum(
            1 for bp in blueprints if bp.label_source == "silver_r33_relaxed"
        ),
        "n_llm_layout_tagged": sum(
            1 for bp in blueprints if bp.label_source == "llm_layout_tagged"
        ),
        "n_unlabeled": sum(
            1 for bp in blueprints if bp.label_source == "visual_caption_unlabeled"
        ),
        "n_train": int(n_tr),
        "n_val": len(val_idx),
        "n_params": int(n_params),
        "device": str(dev),
        "elapsed_seconds": round(elapsed, 2),
        "best_epoch": int(best_epoch),
        "best_val_vel_mse": round(best_val_mse, 5),
        "best_val_overlap": round(best_val_overlap, 6),
        "final_val_vel_mse": round(last_va_m["vel_mse"], 5),
        "final_val_overlap": round(last_va_m["overlap"], 6),
        "val_grid": {
            "n_t_steps": len(val_t_grid),
            "t_values": [round(tv, 4) for tv in val_t_grid],
            "mask_modes": list(val_mask_modes),
            "seed": cfg.seed + 9973,
        },
        "optimizer": built_opt.resolved_summary,
        "config": asdict(cfg),
        "history": history,
    }
    if cfg.inpaint_conditioning:
        report["best_val_base_vel_mse"] = round(best_val_base_mse, 5)
        report["best_val_inpaint_vel_mse"] = round(best_val_inpaint_mse, 5)
    return model, report


def save_continuation_dit_checkpoint(
    model: ContinuationPageDiTFlow,
    report: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Persist `ContinuationPageDiTFlow` weights, architecture metadata, and training report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "continuation_page_dit_flow.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": {
                "n_slots": model.n_slots,
                "slot_dim": model.slot_dim,
                "global_dim": model.global_dim,
                "cond_dim": model.cond_dim,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_layers": model.n_layers,
                "mlp_ratio": model.mlp_ratio,
                "time_embed_dim": model.time_embed_dim,
                "cond_embed_dim": model.cond_embed_dim,
                "inpaint_conditioning": model.inpaint_conditioning,
                "include_corridor": model.include_corridor,
            },
        },
        ckpt_path,
    )
    (out_dir / "continuation_train_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return ckpt_path


def load_continuation_dit_checkpoint(
    ckpt_path: Path, *, device: str = "cpu"
) -> ContinuationPageDiTFlow:
    """Load a saved `ContinuationPageDiTFlow` checkpoint (base or mask-conditioned inpaint)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"ContinuationPageDiTFlow checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = payload["arch"]
    model = ContinuationPageDiTFlow(
        n_slots=int(arch["n_slots"]),
        slot_dim=int(arch["slot_dim"]),
        global_dim=int(arch["global_dim"]),
        cond_dim=int(arch["cond_dim"]),
        d_model=int(arch["d_model"]),
        n_heads=int(arch["n_heads"]),
        n_layers=int(arch["n_layers"]),
        mlp_ratio=float(arch["mlp_ratio"]),
        time_embed_dim=int(arch["time_embed_dim"]),
        cond_embed_dim=int(arch["cond_embed_dim"]),
        inpaint_conditioning=bool(arch.get("inpaint_conditioning", False)),
        include_corridor=bool(
            arch.get("include_corridor", int(arch["cond_dim"]) == CONT_CONDITION_DIM)
        ),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def sample_continuation_blueprints(
    model: ContinuationPageDiTFlow,
    conditions: Sequence[ContinuationPageCondition],
    *,
    n_steps: int = 24,
    cfg_scale: float = 1.0,
    noise_scale: float = 1.0,
    seed: int = 3871,
    device: str = "cpu",
    id_prefix: str = "cont_dit",
    apply_projection: bool = True,
) -> list[ContinuationPageBlueprint]:
    """Sample 14-slot `ContinuationPageBlueprint`s via Heun RK2 ODE integration with CFG."""
    if not conditions:
        return []
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    inc_corr = bool(getattr(model, "include_corridor", model.cond_dim == CONT_CONDITION_DIM))
    c_mat = np.stack([c.to_vector(include_corridor=inc_corr) for c in conditions], axis=0)
    if c_mat.shape[1] != model.cond_dim:
        raise ValueError(
            f"Continuation cond_dim ({c_mat.shape[1]}) != model.cond_dim ({model.cond_dim})"
        )
    cond_t = torch.from_numpy(c_mat).to(dev)
    eps = torch.randn((len(conditions), CONT_DIT_FLOW_DIM), generator=gen, dtype=torch.float32).to(
        dev
    )
    x0 = 0.5 + (0.35 * float(noise_scale)) * eps

    x1 = _integrate_heun_cfg_range(
        model,
        x0,
        cond_t,
        t_start=0.0,
        t_end=1.0,
        n_steps=n_steps,
        cfg_scale=cfg_scale,
    )
    vecs = x1.detach().cpu().numpy().astype(np.float32)

    return [
        ContinuationPageBlueprint.from_dit_flow_vector(
            vec,
            blueprint_id=f"{id_prefix}_{idx:05d}_p{cond.page_index}",
            condition=cond,
            label_source="generated_dit_flow",
            apply_projection=apply_projection,
        )
        for idx, (vec, cond) in enumerate(zip(vecs, conditions, strict=True))
    ]


def build_continuation_pin_mask(
    pinned_slots: Sequence[str],
    *,
    pin_global: bool = False,
) -> np.ndarray:
    """Build a 162-D float32 binary mask (`1.0` = pinned, `0.0` = freely flowed)."""
    mask = np.zeros(CONT_DIT_FLOW_DIM, dtype=np.float32)
    for slot_name in pinned_slots:
        if slot_name not in CONT_SLOT_INDEX:
            raise ValueError(
                f"Unknown continuation slot {slot_name!r}; expected one of {CONT_SLOT_NAMES}"
            )
        base = CONT_SLOT_INDEX[slot_name] * CONT_SLOT_TOKEN_DIM
        mask[base : base + CONT_SLOT_TOKEN_DIM] = 1.0
    if pin_global:
        mask[_CONT_SLOT_FLAT_DIM:] = 1.0
    return mask


@torch.inference_mode()
def inpaint_continuation_blueprints(
    model: ContinuationPageDiTFlow,
    seed_blueprints: Sequence[ContinuationPageBlueprint],
    *,
    pinned_slots: Sequence[str],
    pin_global: bool = False,
    n_per_seed: int = 4,
    n_steps: int = 24,
    cfg_scale: float = 1.0,
    noise_scale: float = 1.0,
    seed: int = 3881,
    device: str = "cpu",
    id_prefix: str = "cont_inpaint",
) -> list[ContinuationPageBlueprint]:
    """Exact OT-path Flow Inpainting on continuation pages (e.g., pin header/margins, vary body)."""
    if not seed_blueprints:
        raise ValueError("seed_blueprints must be non-empty")
    if n_per_seed < 1:
        raise ValueError(f"n_per_seed must be >= 1, got {n_per_seed}")

    pin_mask_np = build_continuation_pin_mask(pinned_slots, pin_global=pin_global)
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    expanded = [bp for bp in seed_blueprints for _ in range(n_per_seed)]
    x1_seed = torch.from_numpy(
        np.stack([bp.to_dit_flow_vector() for bp in expanded], axis=0)
    ).to(dev)
    inc_corr = bool(getattr(model, "include_corridor", model.cond_dim == CONT_CONDITION_DIM))
    c_mat = np.stack([bp.condition.to_vector(include_corridor=inc_corr) for bp in expanded], axis=0)
    if c_mat.shape[1] != model.cond_dim:
        raise ValueError(
            f"Continuation cond_dim ({c_mat.shape[1]}) != model.cond_dim ({model.cond_dim})"
        )
    cond_t = torch.from_numpy(c_mat).to(dev)
    pin_mask = torch.from_numpy(pin_mask_np).unsqueeze(0).to(dev)

    eps = torch.randn(x1_seed.shape, generator=gen, dtype=torch.float32).to(dev)
    x0 = 0.5 + (0.35 * float(noise_scale)) * eps
    x1_out = _integrate_heun_cfg_range(
        model,
        x0,
        cond_t,
        t_start=0.0,
        t_end=1.0,
        n_steps=n_steps,
        cfg_scale=cfg_scale,
        pin_mask=pin_mask,
        x0_pin=x0,
        x1_pin=x1_seed,
    )
    vecs = x1_out.detach().cpu().numpy().astype(np.float32)

    pinned_set = frozenset(pinned_slots)
    return [
        ContinuationPageBlueprint.from_dit_flow_vector(
            vec,
            blueprint_id=f"{id_prefix}_{idx:05d}_p{seed_bp.page_index}",
            condition=seed_bp.condition,
            source_document_id=seed_bp.source_document_id,
            label_source="inpainted_dit_flow",
            pinned_slots=pinned_set,
        )
        for idx, (vec, seed_bp) in enumerate(zip(vecs, expanded, strict=True))
    ]


@torch.inference_mode()
def sample_multipage_document_blueprints(
    page0_model: MacroLayoutDiTFlow,
    cont_model: ContinuationPageDiTFlow,
    sequence_prior: PageSequencePrior,
    conditions: Sequence[LayoutCondition],
    *,
    page0_blueprints: Sequence[MacroLayoutBlueprint] | None = None,
    explicit_archetypes_per_doc: Sequence[Sequence[RiderArchetype] | None] | None = None,
    reference_p0_blueprints: Sequence[MacroLayoutBlueprint] | None = None,
    n_steps: int = 24,
    p0_cfg_scale: float = 1.0,
    cont_cfg_scale: float = 1.0,
    noise_scale: float = 1.0,
    min_p0_l1_novelty: float = 0.0,
    seed: int = 3901,
    device: str = "cpu",
    id_prefix: str = "mp_dit",
) -> list[MultiPageDocumentBlueprint]:
    """Full Two-Stage Conditional Multi-Page Flow sampler (`Stage 1 -> Stage 2a -> Stage 2b`).

    1. Stage 1: Sample Page-0 21-slot `MacroLayoutBlueprint`s via `page0_model` (or reuse caller-
       provided `page0_blueprints`).
    2. Stage 2a: Sample `(total_pages, archetype_seq)` for each document from `sequence_prior`
       (or apply explicit per-document archetype recipes).
    3. Stage 2b: Autoregressively batch-sample continuation pages `k = 1, 2, 3, 4` across all
       active documents requiring page `k`, conditioning each page on `Page0StyleSummary(L_0)`
       and `PrevPageSummary(L_{k-1})` for exact cross-page aspect, margin, and archetype coherence.
    """
    if not conditions:
        return []
    if explicit_archetypes_per_doc is not None and len(explicit_archetypes_per_doc) != len(
        conditions
    ):
        raise ValueError("explicit_archetypes_per_doc length must match conditions length")

    # Stage 1: Page 0
    if page0_blueprints is not None:
        if len(page0_blueprints) != len(conditions):
            raise ValueError("page0_blueprints length must match conditions length")
        p0_list = list(page0_blueprints)
    else:
        p0_list = sample_dit_flow_blueprints(
            page0_model,
            list(conditions),
            n_steps=n_steps,
            cfg_scale=p0_cfg_scale,
            noise_scale=noise_scale,
            reference_blueprints=reference_p0_blueprints,
            min_l1_novelty=min_p0_l1_novelty,
            seed=seed,
            device=device,
            id_prefix=f"{id_prefix}_p0",
        )

    # Stage 2a: Page-Plan Sequence Sampling
    rng = random.Random(seed + 101)
    plans: list[tuple[int, tuple[RiderArchetype, ...]]] = []
    for idx, p0 in enumerate(p0_list):
        exp_arch = (
            explicit_archetypes_per_doc[idx] if explicit_archetypes_per_doc is not None else None
        )
        n_pages, arch_seq = sequence_prior.sample_plan(
            p0.condition, rng, explicit_archetypes=exp_arch
        )
        plans.append((n_pages, arch_seq))

    # Stage 2b: Batched autoregressive continuation generation k = 1 .. max_k
    max_pages = max(n for n, _ in plans)
    p0_styles = [Page0StyleSummary.from_page0_blueprint(p0) for p0 in p0_list]
    prev_summaries = [PrevPageSummary.from_page0_blueprint(p0) for p0 in p0_list]
    cont_per_doc: list[list[ContinuationPageBlueprint]] = [[] for _ in p0_list]

    for p_idx in range(1, max_pages):
        active_indices = [i for i, (n, _) in enumerate(plans) if p_idx < n]
        if not active_indices:
            break
        batch_conds = [
            ContinuationPageCondition(
                doc_condition=p0_list[i].condition,
                archetype=plans[i][1][p_idx - 1],
                page_index=p_idx,
                total_pages=plans[i][0],
                p0_style=p0_styles[i],
                prev_summary=prev_summaries[i],
            )
            for i in active_indices
        ]
        sampled = sample_continuation_blueprints(
            cont_model,
            batch_conds,
            n_steps=n_steps,
            cfg_scale=cont_cfg_scale,
            noise_scale=noise_scale,
            seed=seed + 1000 * p_idx,
            device=device,
            id_prefix=f"{id_prefix}_p{p_idx}",
        )
        for doc_i, cbp in zip(active_indices, sampled, strict=True):
            # Bind continuation blueprint cleanly to its parent Page-0 document ID.
            bound = cbp.model_copy(update={"source_document_id": p0_list[doc_i].blueprint_id})
            cont_per_doc[doc_i].append(bound)
            prev_summaries[doc_i] = PrevPageSummary.from_continuation_blueprint(bound)

    docs: list[MultiPageDocumentBlueprint] = []
    for idx, (p0, conts) in enumerate(zip(p0_list, cont_per_doc, strict=True)):
        n_total = 1 + len(conts)
        synced_aux = p0.aux_slots.model_copy(
            update={"has_rider_pages": n_total > 1, "n_pages": n_total}
        )
        synced_p0 = p0.model_copy(update={"aux_slots": synced_aux})
        docs.append(
            MultiPageDocumentBlueprint(
                document_id=f"{id_prefix}_{idx:05d}",
                page0=synced_p0,
                continuation_pages=tuple(conts),
            )
        )
    return docs
