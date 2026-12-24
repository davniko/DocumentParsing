"""Upgrade A: Optimal-Transport Conditional Flow Matching (`MacroLayoutFlow`).

Replaces the diagonal-Gaussian CVAE bottleneck with a simulation-free Optimal-Transport Conditional
Flow Matching (OT-CFM) velocity network `v_theta(x_t, t, c)` over the extended 148-D blueprint
space (`145-D` base layout + `page_aspect_ratio`, `upper_topology`, `p0_region_count`):
  - Exact minibatch Optimal Transport pairing (`scipy.optimize.linear_sum_assignment`) straightens
    interpolation paths between Gaussian noise `x_0` and real layouts `x_1` (Tong et al., TMLR
    2024; Lipman et al., ICLR 2023; LayoutFlow, ECCV 2024).
  - AdaLN-modulated Pre-Norm Residual MLP predicts velocity conditioned on sinusoidal time `t` and
    19-D `LayoutCondition` with Classifier-Free Guidance (`cond_drop_prob = 0.15`).
  - Time-weighted LACE geometric regularization (`t^2` weight on the 1-step clean prediction
    `x_1_hat = clamp(x_t + (1 - t) * v_theta, 0, 1)`) penalizes pairwise zone overlap, vertical
    hierarchy inversions, and non-monotonic 5-column cargo boundaries (Chen et al., ICLR 2024).
  - Second-order Heun (RK2) ODE sampling (`24` steps, CFG) preserves sharp multi-modal real layout
    variance without CVAE mean-regression shrinkage, followed by L1 novelty filtering and
    deterministic `project_blueprint()` zero-overlap projection.
"""

from __future__ import annotations

import json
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

from document_ocr.synthesis.direct_layout.macro_layout.model import (
    _SL_CARGO_SPANS,
    _SL_GEOM_TYPO,
    _SL_HINTS_CONT,
    _SL_PRESENT,
    _cargo_col_order_penalty,
    _differentiable_overlap_penalty,
    _hierarchy_penalty,
)
from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (
    FlowOptimizerConfig,
    build_flow_optimizer,
    set_optimizer_eval_mode,
    set_optimizer_train_mode,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    CONDITION_DIM,
    CONDITION_DIM_NO_CORRIDOR,
    DIT_FLOW_DIM,
    FINE_FOOTER_SLOTS,
    FINE_ROUTE_SLOTS,
    FINE_SLOT_INDEX,
    FINE_SLOT_TOKEN_DIM,
    FLOW_VECTOR_DIM,
    GLOBAL_TOKEN_DIM,
    LAYOUT_VECTOR_DIM,
    NUM_FINE_SLOTS,
    LayoutCondition,
    MacroLayoutBlueprint,
)

_SL_FLOW_GLOBAL = slice(LAYOUT_VECTOR_DIM, FLOW_VECTOR_DIM)  # aspect, is_unified_upper, density


@dataclass(frozen=True)
class MacroLayoutFlowConfig:
    """Hyperparameters for `MacroLayoutFlow` OT-CFM training."""

    hidden_dim: int = 320
    time_embed_dim: int = 64
    cond_embed_dim: int = 64
    n_blocks: int = 4
    dropout: float = 0.05
    epochs: int = 300
    batch_size: int = 64
    learning_rate: float = 1.2e-3
    weight_decay: float = 1e-4
    cond_drop_prob: float = 0.15
    use_minibatch_ot: bool = True
    overlap_weight: float = 3.0
    hierarchy_weight: float = 1.5
    col_order_weight: float = 2.5
    gold_sample_weight: float = 1.0
    silver_sample_weight: float = 1.0
    val_t_grid_size: int = 8
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)
    seed: int = 3641


def build_fixed_val_grid(
    x_val: torch.Tensor,
    *,
    n_t_steps: int,
    seed: int,
) -> tuple[torch.Tensor, tuple[float, ...]]:
    """Build a deterministic stratified `(x0, t)` validation grid for variance-free selection.

    Draws prior noise on CPU with an isolated `torch.Generator` so validation never perturbs
    training RNG streams and produces identical grids on CPU and CUDA.
    """
    if n_t_steps < 1:
        raise ValueError(f"val_t_grid_size must be >= 1, got {n_t_steps}")
    t_values = tuple((k + 0.5) / float(n_t_steps) for k in range(n_t_steps))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(
        (n_t_steps, x_val.shape[0], x_val.shape[1]),
        generator=gen,
        dtype=x_val.dtype,
    )
    val_x0 = (0.5 + 0.35 * noise).to(x_val.device)
    return val_x0, t_values


class _SinusoidalTimeEmbedding(nn.Module):
    """Fourier sinusoidal embedding for scalar flow time `t in [0, 1]`."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"time_embed_dim must be even, got {dim}")
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class _AdaResBlock(nn.Module):
    """Pre-Norm residual block with AdaLN-style `(scale, shift)` conditioning from `(t, c)`."""

    def __init__(self, dim: int, mod_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(mod_dim, dim * 2),
        )
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mod_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.mod(mod_emb).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale) + shift
        h = self.drop(self.act(self.fc1(h)))
        h = self.fc2(self.act(self.norm2(h)))
        return x + h


class MacroLayoutFlow(nn.Module):
    """Conditional Flow Matching velocity network `v_theta(x_t, t, c)` over 148-D blueprints."""

    def __init__(
        self,
        *,
        flow_dim: int = FLOW_VECTOR_DIM,
        cond_dim: int = CONDITION_DIM,
        hidden_dim: int = 320,
        time_embed_dim: int = 64,
        cond_embed_dim: int = 64,
        n_blocks: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.flow_dim = flow_dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.cond_embed_dim = cond_embed_dim
        self.n_blocks = n_blocks

        self.time_embed = _SinusoidalTimeEmbedding(time_embed_dim)
        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_dim, cond_embed_dim),
            nn.LayerNorm(cond_embed_dim),
            nn.SiLU(),
            nn.Linear(cond_embed_dim, cond_embed_dim),
        )
        mod_dim = time_embed_dim + cond_embed_dim

        self.in_proj = nn.Linear(flow_dim + mod_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [_AdaResBlock(hidden_dim, mod_dim, dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, flow_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        *,
        cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity `v_theta(x_t, t, c)` of shape `[B, flow_dim]`."""
        t_emb = self.time_embed(t)
        c_emb = self.cond_encoder(cond)
        if cond_mask is not None:
            c_emb = c_emb * cond_mask.unsqueeze(-1)
        mod_emb = torch.cat([t_emb, c_emb], dim=-1)
        h = self.in_proj(torch.cat([x_t, mod_emb], dim=-1))
        for block in self.blocks:
            h = block(h, mod_emb)
        return self.out_proj(self.out_act(self.out_norm(h)))


def _build_dim_weights(device: torch.device) -> torch.Tensor:
    """Feature-group velocity weights emphasizing boxes, cargo columns, and global topology."""
    w = torch.ones(FLOW_VECTOR_DIM, device=device, dtype=torch.float32)
    w[_SL_PRESENT] = 1.5
    w[_SL_GEOM_TYPO] = 2.6
    w[_SL_CARGO_SPANS] = 2.2
    w[_SL_HINTS_CONT] = 2.5
    w[_SL_FLOW_GLOBAL] = 3.0  # page_aspect_ratio, is_unified_upper, p0_density
    return w / w.mean()


def _minibatch_ot_pair(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Reorder Gaussian noise `x0` to minimize squared Euclidean transport cost to `x1`."""
    with torch.no_grad():
        cost = torch.cdist(x1, x0, p=2.0).pow(2).detach().cpu().numpy()
        _, col_ind = linear_sum_assignment(cost)
    perm = torch.as_tensor(col_ind, dtype=torch.long, device=x0.device)
    return x0[perm]


def compute_flow_loss(
    model: MacroLayoutFlow,
    x1: torch.Tensor,
    cond: torch.Tensor,
    sample_weights: torch.Tensor,
    dim_weights: torch.Tensor,
    *,
    cond_drop_prob: float,
    use_minibatch_ot: bool,
    overlap_weight: float,
    hierarchy_weight: float,
    col_order_weight: float,
    training: bool,
    fixed_x0: torch.Tensor | None = None,
    fixed_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted OT-CFM velocity MSE + time-weighted (`t^2`) LACE geometric penalties."""
    bs = x1.shape[0]
    dev = x1.device

    # Sample prior noise centered on [0, 1] layout hypercube for short, straight OT trajectories.
    if fixed_x0 is not None:
        x0 = fixed_x0
    else:
        x0 = 0.5 + 0.35 * torch.randn_like(x1)
        if use_minibatch_ot and bs >= 2:
            x0 = _minibatch_ot_pair(x0, x1)

    t = fixed_t if fixed_t is not None else torch.rand(bs, device=dev, dtype=x1.dtype)
    t_col = t.unsqueeze(-1)
    x_t = (1.0 - t_col) * x0 + t_col * x1
    u_t = x1 - x0

    cond_mask: torch.Tensor | None = None
    if training and cond_drop_prob > 0.0:
        cond_mask = (torch.rand(bs, device=dev) >= cond_drop_prob).to(x1.dtype)

    v_pred = model(x_t, t, cond, cond_mask=cond_mask)
    vel_mse_per_doc = ((v_pred - u_t).pow(2) * dim_weights.unsqueeze(0)).mean(dim=-1)

    # Time-weighted LACE geometric constraints on 1-step clean estimate x1_hat = x_t + (1-t)*v_pred.
    x1_hat = torch.clamp(x_t + (1.0 - t_col) * v_pred, 0.0, 1.0)
    gt_present = x1[:, _SL_PRESENT]
    geom_hat = x1_hat[:, _SL_GEOM_TYPO].view(bs, 10, 6)
    cargo_hat = x1_hat[:, _SL_CARGO_SPANS]

    t_weight = t.pow(2)
    l_ov = _differentiable_overlap_penalty(geom_hat, gt_present)
    l_hier = _hierarchy_penalty(geom_hat, gt_present)
    l_col = _cargo_col_order_penalty(cargo_hat)
    geom_reg = t_weight * (
        overlap_weight * l_ov + hierarchy_weight * l_hier + col_order_weight * l_col
    )

    total_per_doc = vel_mse_per_doc + geom_reg
    w_norm = sample_weights / torch.clamp(sample_weights.mean(), min=1e-6)
    loss = (total_per_doc * w_norm).mean()

    metrics = {
        "loss": float(loss.detach().cpu()),
        "vel_mse": float(vel_mse_per_doc.mean().detach().cpu()),
        "overlap": float(l_ov.mean().detach().cpu()),
        "geom_reg": float(geom_reg.mean().detach().cpu()),
    }
    return loss, metrics


def train_macro_layout_flow(
    blueprints: list[MacroLayoutBlueprint],
    *,
    config: MacroLayoutFlowConfig | None = None,
    device: str = "cpu",
) -> tuple[MacroLayoutFlow, dict[str, Any]]:
    """Train `MacroLayoutFlow` on extracted gold + silver `MacroLayoutBlueprint`s."""
    if len(blueprints) < 8:
        raise ValueError(f"Need at least 8 blueprints to train Flow model, got {len(blueprints)}")
    cfg = config or MacroLayoutFlowConfig()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(device)

    x_np = np.stack([bp.to_flow_feature_vector() for bp in blueprints], axis=0)
    c_np = np.stack([bp.condition.to_vector() for bp in blueprints], axis=0)
    w_np = np.asarray(
        [
            cfg.gold_sample_weight if bp.label_source == "gold_real" else cfg.silver_sample_weight
            for bp in blueprints
        ],
        dtype=np.float32,
    )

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
    dim_w = _build_dim_weights(dev)

    model = MacroLayoutFlow(
        flow_dim=FLOW_VECTOR_DIM,
        cond_dim=CONDITION_DIM,
        hidden_dim=cfg.hidden_dim,
        time_embed_dim=cfg.time_embed_dim,
        cond_embed_dim=cfg.cond_embed_dim,
        n_blocks=cfg.n_blocks,
        dropout=cfg.dropout,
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

    val_x0_grid, val_t_grid = build_fixed_val_grid(
        x_va,
        n_t_steps=cfg.val_t_grid_size,
        seed=cfg.seed + 9973,
    )
    val_t_tensors = [
        torch.full((x_va.shape[0],), tv, device=dev, dtype=x_va.dtype) for tv in val_t_grid
    ]

    history: list[dict[str, float]] = []
    best_val_mse = float("inf")
    best_val_overlap = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_start_epoch = min(cfg.epochs, max(5, cfg.epochs // 4))
    last_va_m: dict[str, float] = {"vel_mse": float("inf"), "overlap": float("inf")}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        set_optimizer_train_mode(built_opt)
        order = torch.randperm(n_tr, device=dev)
        tr_accum: dict[str, float] = {"loss": 0.0, "vel_mse": 0.0, "overlap": 0.0}
        n_batches = 0
        for start in range(0, n_tr, bs):
            idx = order[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            loss, m = compute_flow_loss(
                model,
                x_tr[idx],
                c_tr[idx],
                w_tr[idx],
                dim_w,
                cond_drop_prob=cfg.cond_drop_prob,
                use_minibatch_ot=cfg.use_minibatch_ot,
                overlap_weight=cfg.overlap_weight,
                hierarchy_weight=cfg.hierarchy_weight,
                col_order_weight=cfg.col_order_weight,
                training=True,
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
        va_accum: dict[str, float] = {"loss": 0.0, "vel_mse": 0.0, "overlap": 0.0, "geom_reg": 0.0}
        with torch.inference_mode():
            for k_idx in range(len(val_t_grid)):
                _, m_k = compute_flow_loss(
                    model,
                    x_va,
                    c_va,
                    w_va,
                    dim_w,
                    cond_drop_prob=0.0,
                    use_minibatch_ot=False,
                    overlap_weight=cfg.overlap_weight,
                    hierarchy_weight=cfg.hierarchy_weight,
                    col_order_weight=cfg.col_order_weight,
                    training=False,
                    fixed_x0=val_x0_grid[k_idx],
                    fixed_t=val_t_tensors[k_idx],
                )
                for k in va_accum:
                    va_accum[k] += m_k[k]
        va_m = {k: v / float(len(val_t_grid)) for k, v in va_accum.items()}
        last_va_m = va_m

        if epoch >= best_start_epoch and va_m["vel_mse"] < best_val_mse:
            best_val_mse = va_m["vel_mse"]
            best_val_overlap = va_m["overlap"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, cfg.epochs) or epoch % max(1, cfg.epochs // 10) == 0:
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": round(tr_accum["loss"] / max(n_batches, 1), 5),
                    "train_vel_mse": round(tr_accum["vel_mse"] / max(n_batches, 1), 5),
                    "train_overlap": round(tr_accum["overlap"] / max(n_batches, 1), 6),
                    "val_vel_mse": round(va_m["vel_mse"], 5),
                    "val_overlap": round(va_m["overlap"], 6),
                }
            )

    # Ensure Schedule-Free optimizer stays in eval mode (averaged iterate x) before restoring
    # best_state or returning final weights so a later eval() cannot extrapolate stale z buffers.
    set_optimizer_eval_mode(built_opt)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    elapsed = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    report = {
        "model_family": "MacroLayoutFlow_OT_CFM",
        "n_blueprints_total": len(blueprints),
        "n_gold": sum(1 for bp in blueprints if bp.label_source == "gold_real"),
        "n_silver": sum(1 for bp in blueprints if bp.label_source == "silver_r33"),
        "n_train": int(n_tr),
        "n_val": int(n_val),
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
            "seed": cfg.seed + 9973,
        },
        "optimizer": built_opt.resolved_summary,
        "config": asdict(cfg),
        "history": history,
    }
    return model, report


def save_macro_flow_checkpoint(
    model: MacroLayoutFlow,
    report: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Persist `MacroLayoutFlow` weights, architecture metadata, and training report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "macro_layout_flow.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": {
                "flow_dim": model.flow_dim,
                "cond_dim": model.cond_dim,
                "hidden_dim": model.hidden_dim,
                "time_embed_dim": model.time_embed_dim,
                "cond_embed_dim": model.cond_embed_dim,
                "n_blocks": model.n_blocks,
            },
        },
        ckpt_path,
    )
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return ckpt_path


def load_macro_flow_checkpoint(ckpt_path: Path, *, device: str = "cpu") -> MacroLayoutFlow:
    """Load a saved `MacroLayoutFlow` checkpoint."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"MacroLayoutFlow checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = payload["arch"]
    model = MacroLayoutFlow(
        flow_dim=int(arch["flow_dim"]),
        cond_dim=int(arch["cond_dim"]),
        hidden_dim=int(arch["hidden_dim"]),
        time_embed_dim=int(arch["time_embed_dim"]),
        cond_embed_dim=int(arch["cond_embed_dim"]),
        n_blocks=int(arch["n_blocks"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def _integrate_heun_cfg(
    model: MacroLayoutFlow,
    x0: torch.Tensor,
    cond: torch.Tensor,
    *,
    n_steps: int,
    cfg_scale: float,
) -> torch.Tensor:
    """Integrate `dx/dt = v_cfg(x, t, c)` from `t=0` to `t=1` via 2nd-order Heun (RK2)."""
    bs = x0.shape[0]
    dev = x0.device
    dt = 1.0 / float(n_steps)
    x = x0
    ones = torch.ones(bs, device=dev, dtype=x0.dtype)
    zeros = torch.zeros(bs, device=dev, dtype=x0.dtype)

    def _guided_v(cur_x: torch.Tensor, t_scalar: float) -> torch.Tensor:
        t_vec = torch.full((bs,), t_scalar, device=dev, dtype=cur_x.dtype)
        v_cond = model(cur_x, t_vec, cond, cond_mask=ones)
        if abs(cfg_scale - 1.0) < 1e-4:
            return v_cond
        v_uncond = model(cur_x, t_vec, cond, cond_mask=zeros)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    for step in range(n_steps):
        t0 = step * dt
        t1 = min(1.0, (step + 1) * dt)
        v0 = _guided_v(x, t0)
        x_euler = x + dt * v0
        v1 = _guided_v(x_euler, t1)
        x = x + 0.5 * dt * (v0 + v1)

    return torch.clamp(x, 0.0, 1.0)


@torch.inference_mode()
def sample_flow_blueprints(
    model: MacroLayoutFlow,
    conditions: list[LayoutCondition],
    *,
    n_steps: int = 24,
    cfg_scale: float = 1.0,
    noise_scale: float = 1.0,
    seed: int = 3651,
    device: str = "cpu",
    reference_blueprints: list[MacroLayoutBlueprint] | None = None,
    min_l1_novelty: float = 0.0,
    max_oversample_factor: int = 4,
    id_prefix: str = "flow_bp",
) -> list[MacroLayoutBlueprint]:
    """Sample diverse, zero-overlap `MacroLayoutBlueprint`s via CFG Heun ODE integration."""
    if not conditions:
        raise ValueError("conditions must be non-empty")
    if n_steps < 2:
        raise ValueError(f"n_steps must be >= 2, got {n_steps}")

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
    inc_corr = bool(getattr(model, "include_corridor", model.cond_dim == CONDITION_DIM))
    c_mat = np.stack([c.to_vector(include_corridor=inc_corr) for c in conditions], axis=0)
    if c_mat.shape[1] != model.cond_dim:
        raise ValueError(
            f"Condition dim ({c_mat.shape[1]}) != model.cond_dim ({model.cond_dim})"
        )
    total_rounds = max(1, max_oversample_factor) if ref_geom is not None else 1
    needed_indices = list(range(n_target))

    for round_idx in range(total_rounds):
        if not needed_indices:
            break
        cond_t = torch.from_numpy(c_mat[needed_indices]).to(dev)
        eps = torch.randn(
            (len(needed_indices), model.flow_dim), generator=gen, dtype=torch.float32
        ).to(dev)
        x0 = 0.5 + (0.35 * float(noise_scale)) * eps
        x1 = _integrate_heun_cfg(model, x0, cond_t, n_steps=n_steps, cfg_scale=cfg_scale)
        vecs = x1.detach().cpu().numpy().astype(np.float32)

        next_needed: list[int] = []
        for local_i, orig_i in enumerate(needed_indices):
            vec = vecs[local_i]
            if ref_geom is not None and round_idx + 1 < total_rounds:
                g_vec = vec[_SL_GEOM_TYPO]
                min_dist = float(np.abs(ref_geom - g_vec).mean(axis=1).min())
                if min_dist < min_l1_novelty:
                    next_needed.append(orig_i)
                    continue
            bp = MacroLayoutBlueprint.from_flow_feature_vector(
                vec,
                blueprint_id=f"{id_prefix}_{orig_i:05d}",
                condition=conditions[orig_i],
                source_document_id=f"{id_prefix}_{orig_i:05d}",
                label_source="generated_flow",
            )
            out.append((orig_i, bp))
        needed_indices = next_needed

    out.sort(key=lambda item: item[0])
    return [bp for _, bp in out]


# ==============================================================================
# Proposal #1: Set-Transformer / DiT Velocity Backbone (`MacroLayoutDiTFlow`)
# + Proposal #2: Exact OT Flow Inpainting & Partial-Noise Failure Augmentation
# ==============================================================================

_DIT_SLOT_FLAT_DIM: int = NUM_FINE_SLOTS * FINE_SLOT_TOKEN_DIM  # 210
_DIT_GLOBAL_SL = slice(_DIT_SLOT_FLAT_DIM, DIT_FLOW_DIM)  # 48 dims

# Semantic Page-0 band presets for structured mask-conditioned inpainting training.
# Each tuple is a set of fine slots pinned together so the model learns realistic B/L layout edits
# (keeping header/parties fixed while varying cargo/footer, keeping carrier frame fixed, etc.).
PAGE0_INPAINT_BAND_GROUPS: tuple[tuple[str, ...], ...] = (
    # Upper header + party block pinned -> vary route, cargo table, and footer
    (
        "header_banner",
        "bl_number",
        "booking_export_ref",
        "shipper",
        "consignee",
        "notify",
        "delivery_agent",
        "forwarding_agent",
    ),
    # Cargo + footer pinned -> vary upper parties and route layout
    (
        "cargo_header",
        "cargo_body",
        "freight_terms",
        "declared_totals",
        "place_of_issue",
        "issue_sob_date",
        "signature_stamp",
    ),
    # Outer carrier frame (header + footer) pinned -> vary interior parties, route, and cargo
    (
        "header_banner",
        "bl_number",
        "booking_export_ref",
        "freight_terms",
        "declared_totals",
        "place_of_issue",
        "issue_sob_date",
        "signature_stamp",
    ),
    # Route + cargo pinned -> vary party block and footer placement
    (
        "pre_carriage",
        "place_of_receipt",
        "vessel_voyage",
        "port_of_loading",
        "port_of_discharge",
        "place_of_delivery",
        "cargo_header",
        "cargo_body",
    ),
    # Upper parties + route pinned -> vary cargo density and footer (rare DG / 0-ctr variations)
    (
        "header_banner",
        "bl_number",
        "booking_export_ref",
        "shipper",
        "consignee",
        "notify",
        "pre_carriage",
        "place_of_receipt",
        "vessel_voyage",
        "port_of_loading",
        "port_of_discharge",
        "place_of_delivery",
    ),
)

_PAGE0_GLOBAL_GROUP_SLICES: tuple[slice, ...] = (
    slice(0, 13),  # cargo_spans + cargo_flags
    slice(36, 48),  # structural boundaries, aspect_ratio, upper_topology, density
    slice(0, GLOBAL_TOKEN_DIM),  # full global page token
)


@dataclass(frozen=True)
class InpaintMaskConfig:
    """Dynamic structured mask curriculum for warm-started mask-conditioned Flow Inpainting."""

    empty_mask_prob: float = 0.20
    band_mask_prob: float = 0.30
    random_slot_prob: float = 0.30
    local_edit_prob: float = 0.20
    min_random_pin_ratio: float = 0.15
    max_random_pin_ratio: float = 0.75
    min_local_unpinned: int = 1
    max_local_unpinned: int = 3
    pin_global_prob: float = 0.35

    def __post_init__(self) -> None:
        probs = (
            self.empty_mask_prob,
            self.band_mask_prob,
            self.random_slot_prob,
            self.local_edit_prob,
        )
        if any(p < 0.0 for p in probs):
            raise ValueError(f"InpaintMaskConfig probabilities must be >= 0, got {probs}")
        if abs(sum(probs) - 1.0) > 1e-6:
            raise ValueError(
                f"InpaintMaskConfig probabilities must sum to 1.0, got {sum(probs):.6f}"
            )
        if not (0.0 < self.min_random_pin_ratio <= self.max_random_pin_ratio < 1.0):
            raise ValueError(
                "random pin ratios must satisfy 0 < min <= max < 1, "
                f"got ({self.min_random_pin_ratio}, {self.max_random_pin_ratio})"
            )
        if self.min_local_unpinned < 1 or self.max_local_unpinned < self.min_local_unpinned:
            raise ValueError(
                "local unpinned bounds must satisfy 1 <= min <= max, "
                f"got ({self.min_local_unpinned}, {self.max_local_unpinned})"
            )
        if not (0.0 <= self.pin_global_prob <= 1.0):
            raise ValueError(f"pin_global_prob must be in [0, 1], got {self.pin_global_prob}")


def _resolve_band_index_groups(
    band_slot_groups: Sequence[Sequence[str]],
    slot_index: dict[str, int],
) -> tuple[tuple[int, ...], ...]:
    resolved: list[tuple[int, ...]] = []
    for grp in band_slot_groups:
        idxs = tuple(slot_index[name] for name in grp)
        if not idxs:
            raise ValueError("band_slot_groups must not contain an empty group")
        resolved.append(idxs)
    if not resolved:
        raise ValueError("band_slot_groups must be non-empty")
    return tuple(resolved)


def sample_inpaint_pin_masks(
    x1: torch.Tensor,
    *,
    n_slots: int,
    slot_dim: int,
    global_dim: int,
    band_index_groups: Sequence[Sequence[int]],
    global_group_slices: Sequence[slice],
    mask_cfg: InpaintMaskConfig,
    forced_mode: str | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample `[B, flow_dim]` binary pin masks (`1.0` = pinned clean, `0.0` = flow target).

    Always leaves at least one slot unpinned on every sample so velocity MSE never degenerates.
    When `generator` is supplied (CPU `torch.Generator`), sampling is 100% deterministic across
    CPU and CUDA devices.
    """
    bs = x1.shape[0]
    slot_flat = n_slots * slot_dim
    flow_dim = slot_flat + global_dim
    slot_pres = (x1[:, :slot_flat].detach().cpu().view(bs, n_slots, slot_dim)[:, :, 0] > 0.5)

    mask_cpu = torch.zeros((bs, flow_dim), dtype=x1.dtype)
    p_empty = mask_cfg.empty_mask_prob
    p_band = p_empty + mask_cfg.band_mask_prob
    p_rand = p_band + mask_cfg.random_slot_prob

    def _u() -> float:
        return float(torch.rand((), generator=generator).item())

    def _randint(lo: int, hi_exclusive: int) -> int:
        return int(torch.randint(lo, hi_exclusive, (1,), generator=generator).item())

    for b in range(bs):
        if forced_mode is not None:
            mode = forced_mode
        else:
            u = _u()
            if u < p_empty:
                mode = "empty"
            elif u < p_band:
                mode = "band"
            elif u < p_rand:
                mode = "random"
            else:
                mode = "local"

        if mode == "empty":
            continue

        pinned = torch.zeros(n_slots, dtype=torch.bool)
        if mode == "band":
            grp = band_index_groups[_randint(0, len(band_index_groups))]
            for s_idx in grp:
                pinned[s_idx] = True
            # 50% chance to invert the band mask so the model learns both directions.
            if _u() < 0.5:
                pinned = ~pinned
        elif mode == "random":
            pin_p = mask_cfg.min_random_pin_ratio + _u() * (
                mask_cfg.max_random_pin_ratio - mask_cfg.min_random_pin_ratio
            )
            draws = torch.rand(n_slots, generator=generator)
            pinned = draws < pin_p
        elif mode == "local":
            pinned[:] = True
            present_idxs = torch.nonzero(slot_pres[b], as_tuple=False).flatten().tolist()
            pool = present_idxs if present_idxs else list(range(n_slots))
            max_k = min(mask_cfg.max_local_unpinned, len(pool))
            min_k = min(mask_cfg.min_local_unpinned, max_k)
            k_unpin = min_k if min_k == max_k else _randint(min_k, max_k + 1)
            perm = torch.randperm(len(pool), generator=generator).tolist()
            for idx_pos in perm[:k_unpin]:
                pinned[pool[idx_pos]] = False
        else:
            raise ValueError(f"Unsupported forced_mode: {mode!r}")

        # Guarantee at least one slot remains unpinned so unpinned velocity MSE is well-defined.
        if bool(pinned.all()):
            pinned[_randint(0, n_slots)] = False

        slot_mask = pinned.to(x1.dtype).unsqueeze(-1).expand(n_slots, slot_dim)
        mask_cpu[b, :slot_flat] = slot_mask.reshape(slot_flat)

        if global_group_slices and _u() < mask_cfg.pin_global_prob:
            g_sl = global_group_slices[_randint(0, len(global_group_slices))]
            mask_cpu[b, slot_flat + (g_sl.start or 0) : slot_flat + (g_sl.stop or global_dim)] = (
                1.0
            )

    return mask_cpu.to(device=x1.device, dtype=x1.dtype)


def build_fixed_inpaint_val_grid(
    x_val: torch.Tensor,
    *,
    n_t_steps: int,
    seed: int,
    n_slots: int,
    slot_dim: int,
    global_dim: int,
    band_index_groups: Sequence[Sequence[int]],
    global_group_slices: Sequence[slice],
    mask_cfg: InpaintMaskConfig,
) -> tuple[torch.Tensor, tuple[float, ...], torch.Tensor, tuple[str, ...]]:
    """Build deterministic `(x0, t, pin_mask, mode)` validation grid covering all 4 mask regimes.

    Uses palindromic mode ordering across symmetric pairs of `t` (e.g., for `n_t_steps=8`:
    `empty, band, random, local, local, random, band, empty`) so every mask mode has exact
    mean timestep `0.5` and `val_base_vel_mse` vs `val_inpaint_vel_mse` stay apples-to-apples.
    """
    val_x0, val_t = build_fixed_val_grid(x_val, n_t_steps=n_t_steps, seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 131)
    cycle = ("empty", "band", "random", "local")
    half = n_t_steps // 2
    if n_t_steps >= 8 and n_t_steps % 2 == 0:
        first_half = tuple(cycle[k % len(cycle)] for k in range(half))
        modes = first_half + tuple(reversed(first_half))
    else:
        modes = tuple(cycle[k % len(cycle)] for k in range(n_t_steps))
    masks = [
        sample_inpaint_pin_masks(
            x_val,
            n_slots=n_slots,
            slot_dim=slot_dim,
            global_dim=global_dim,
            band_index_groups=band_index_groups,
            global_group_slices=global_group_slices,
            mask_cfg=mask_cfg,
            forced_mode=mode,
            generator=gen,
        )
        for mode in modes
    ]
    return val_x0, val_t, torch.stack(masks, dim=0), modes


@dataclass(frozen=True)
class MacroLayoutDiTConfig:
    """Hyperparameters for `MacroLayoutDiTFlow` (Set-Transformer / DiT OT-CFM & Inpainting)."""

    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    mlp_ratio: float = 2.5
    time_embed_dim: int = 64
    cond_embed_dim: int = 64
    dropout: float = 0.05
    epochs: int = 260
    batch_size: int = 64
    learning_rate: float = 1.0e-3
    weight_decay: float = 1e-4
    cond_drop_prob: float = 0.15
    use_minibatch_ot: bool = True
    overlap_weight: float = 0.0
    hierarchy_weight: float = 0.0
    col_order_weight: float = 0.5
    gold_sample_weight: float = 1.0
    silver_sample_weight: float = 1.0
    unlabeled_sample_weight: float = 1.0
    val_t_grid_size: int = 8
    inpaint_conditioning: bool = False
    inpaint_mask: InpaintMaskConfig = field(default_factory=InpaintMaskConfig)
    include_corridor: bool = True
    warm_start_checkpoint: str | None = None
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)
    seed: int = 3741


class _DiTBlock(nn.Module):
    """Diffusion Transformer (DiT) block with AdaLN-Zero modulation & cross-slot self-attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mod_dim: int,
        *,
        mlp_ratio: float = 2.5,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        mlp_hidden = max(d_model, round(d_model * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model),
        )
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(mod_dim, 6 * d_model),
        )
        # AdaLN-Zero initialization: starts every DiT layer as an exact identity map.
        nn.init.zeros_(self.ada_ln[1].weight)
        nn.init.zeros_(self.ada_ln[1].bias)

    def forward(self, tokens: torch.Tensor, mod_emb: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.ada_ln(mod_emb).unsqueeze(1).chunk(6, dim=-1)
        )
        h1 = self.norm1(tokens) * (1.0 + scale_msa) + shift_msa
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        tokens = tokens + gate_msa * attn_out
        h2 = self.norm2(tokens) * (1.0 + scale_mlp) + shift_mlp
        tokens = tokens + gate_mlp * self.mlp(h2)
        return tokens


class MacroLayoutDiTFlow(nn.Module):
    """Set-Transformer / DiT OT-CFM velocity network over 21 fine slots + 1 global page token.

    When `inpaint_conditioning=True`, widens `slot_in_proj` (`[x_t, is_pinned, clean_pinned]`)
    and `global_in_proj` (`[x_t_glob, glob_mask, clean_pinned_glob]`) for native mask-conditioned
    Flow Inpainting while remaining exact bit-for-bit equivalent to the base model when `mask=0`
    under zero-initialized warm-start (`warm_start_inpaint_dit_from_base`).
    """

    def __init__(
        self,
        *,
        n_slots: int = NUM_FINE_SLOTS,
        slot_dim: int = FINE_SLOT_TOKEN_DIM,
        global_dim: int = GLOBAL_TOKEN_DIM,
        cond_dim: int = CONDITION_DIM,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        mlp_ratio: float = 2.5,
        time_embed_dim: int = 64,
        cond_embed_dim: int = 64,
        dropout: float = 0.05,
        inpaint_conditioning: bool = False,
        include_corridor: bool | None = None,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.slot_dim = slot_dim
        self.global_dim = global_dim
        self.flow_dim = n_slots * slot_dim + global_dim
        self.cond_dim = cond_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.mlp_ratio = mlp_ratio
        self.time_embed_dim = time_embed_dim
        self.cond_embed_dim = cond_embed_dim
        self.inpaint_conditioning = bool(inpaint_conditioning)
        self.include_corridor = (
            bool(include_corridor)
            if include_corridor is not None
            else (cond_dim != CONDITION_DIM_NO_CORRIDOR)
        )

        self.time_embed = _SinusoidalTimeEmbedding(time_embed_dim)
        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_dim, cond_embed_dim),
            nn.LayerNorm(cond_embed_dim),
            nn.SiLU(),
            nn.Linear(cond_embed_dim, cond_embed_dim),
        )
        mod_dim = time_embed_dim + cond_embed_dim

        slot_in_dim = (2 * slot_dim + 1) if self.inpaint_conditioning else slot_dim
        global_in_dim = (3 * global_dim) if self.inpaint_conditioning else global_dim
        self.slot_in_proj = nn.Linear(slot_in_dim, d_model)
        self.global_in_proj = nn.Linear(global_in_dim, d_model)
        self.slot_id_embed = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        self.global_id_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [
                _DiTBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mod_dim=mod_dim,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(mod_dim, 2 * d_model),
        )
        nn.init.zeros_(self.final_ada_ln[1].weight)
        nn.init.zeros_(self.final_ada_ln[1].bias)
        self.slot_out_proj = nn.Linear(d_model, slot_dim)
        self.global_out_proj = nn.Linear(d_model, global_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        *,
        cond_mask: torch.Tensor | None = None,
        pin_mask: torch.Tensor | None = None,
        x1_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity `v_theta(x_t, t, c [, m, m*x_1])` via cross-slot attention."""
        bs = x_t.shape[0]
        t_emb = self.time_embed(t)
        c_emb = self.cond_encoder(cond)
        if cond_mask is not None:
            c_emb = c_emb * cond_mask.unsqueeze(-1)
        mod_emb = torch.cat([t_emb, c_emb], dim=-1)

        slot_flat_dim = self.n_slots * self.slot_dim
        slot_x = x_t[:, :slot_flat_dim].view(bs, self.n_slots, self.slot_dim)
        glob_x = x_t[:, slot_flat_dim:]

        if self.inpaint_conditioning:
            if pin_mask is None:
                slot_m = torch.zeros(
                    (bs, self.n_slots, 1), device=x_t.device, dtype=x_t.dtype
                )
                slot_ctx = torch.zeros_like(slot_x)
                glob_m = torch.zeros_like(glob_x)
                glob_ctx = torch.zeros_like(glob_x)
            else:
                if x1_context is None:
                    raise ValueError(
                        "x1_context is required when pin_mask is passed to an inpaint DiT"
                    )
                pm = pin_mask.expand(bs, self.flow_dim) if pin_mask.shape[0] == 1 else pin_mask
                slot_m = pm[:, :slot_flat_dim].view(bs, self.n_slots, self.slot_dim)[:, :, :1]
                slot_ctx = slot_m * x1_context[:, :slot_flat_dim].view(
                    bs, self.n_slots, self.slot_dim
                )
                glob_m = pm[:, slot_flat_dim:]
                glob_ctx = glob_m * x1_context[:, slot_flat_dim:]
            slot_in = torch.cat([slot_x, slot_m, slot_ctx], dim=-1)
            glob_in = torch.cat([glob_x, glob_m, glob_ctx], dim=-1)
        else:
            slot_in = slot_x
            glob_in = glob_x

        slot_toks = self.slot_in_proj(slot_in) + self.slot_id_embed
        glob_tok = self.global_in_proj(glob_in).unsqueeze(1) + self.global_id_embed
        tokens = torch.cat([slot_toks, glob_tok], dim=1)

        for block in self.blocks:
            tokens = block(tokens, mod_emb)

        f_shift, f_scale = self.final_ada_ln(mod_emb).unsqueeze(1).chunk(2, dim=-1)
        tokens = self.final_norm(tokens) * (1.0 + f_scale) + f_shift

        v_slots = self.slot_out_proj(tokens[:, : self.n_slots, :]).reshape(bs, slot_flat_dim)
        v_glob = self.global_out_proj(tokens[:, self.n_slots, :])
        return torch.cat([v_slots, v_glob], dim=-1)


def warm_start_inpaint_dit_from_base[DiTModelT: MacroLayoutDiTFlow](
    base_model: DiTModelT,
    *,
    dropout: float | None = None,
) -> DiTModelT:
    """Create a mask-conditioned inpainting DiT warm-started from a pretrained base DiT.

    Copies all pretrained weights verbatim and zero-initializes the newly added mask & clean-
    context input projection columns (ControlNet / Flux-Fill zero-init pattern). When `pin_mask`
    is all zeros, the resulting model produces bit-for-bit identical velocities to `base_model`.
    """
    eff_dropout = 0.05 if dropout is None else float(dropout)
    inpaint_model = type(base_model)(
        n_slots=base_model.n_slots,
        slot_dim=base_model.slot_dim,
        global_dim=base_model.global_dim,
        cond_dim=base_model.cond_dim,
        d_model=base_model.d_model,
        n_heads=base_model.n_heads,
        n_layers=base_model.n_layers,
        mlp_ratio=base_model.mlp_ratio,
        time_embed_dim=base_model.time_embed_dim,
        cond_embed_dim=base_model.cond_embed_dim,
        dropout=eff_dropout,
        inpaint_conditioning=True,
        include_corridor=base_model.include_corridor,
    )
    base_sd = base_model.state_dict()
    if base_model.inpaint_conditioning:
        inpaint_model.load_state_dict(base_sd)
        return inpaint_model

    new_sd = inpaint_model.state_dict()
    for key, tensor in base_sd.items():
        if key == "slot_in_proj.weight":
            w = torch.zeros_like(new_sd[key])
            w[:, : base_model.slot_dim] = tensor
            new_sd[key] = w
        elif key == "global_in_proj.weight":
            w = torch.zeros_like(new_sd[key])
            w[:, : base_model.global_dim] = tensor
            new_sd[key] = w
        else:
            new_sd[key] = tensor.clone()
    inpaint_model.load_state_dict(new_sd)
    return inpaint_model


def _build_dit_global_weights(device: torch.device) -> torch.Tensor:
    """Feature weights for the 48-D global page/cargo-grid token."""
    w = torch.ones(GLOBAL_TOKEN_DIM, device=device, dtype=torch.float32)
    w[0:10] = 2.4  # cargo_spans
    w[10:13] = 1.0  # cargo_flags
    w[13:25] = 1.2  # placement one-hots
    w[25:36] = 1.2  # logo/stamp/rider aux
    w[36:39] = 2.6  # gutter_x, seam_y, footer_y
    w[39:45] = 1.0  # same-row pair flags
    w[45:48] = 3.0  # aspect_ratio, is_unified_upper, p0_density
    return w


def _build_dit_sample_dim_mask(
    x1: torch.Tensor,
    global_weights: torch.Tensor,
) -> torch.Tensor:
    """Build `[B, 258]` presence-masked velocity weights so absent slots never bias geometry."""
    bs = x1.shape[0]
    dev = x1.device
    slots = x1[:, :_DIT_SLOT_FLAT_DIM].view(bs, NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM)
    gt_pres = (slots[:, :, 0] > 0.5).to(x1.dtype)  # [B, 21]

    slot_w = torch.zeros_like(slots)
    slot_w[:, :, 0] = 2.0  # presence bit ALWAYS supervised
    slot_w[:, :, 1:5] = 3.0 * gt_pres.unsqueeze(-1)  # cx, cy, w, h masked by presence
    slot_w[:, :, 5:7] = 1.8 * gt_pres.unsqueeze(-1)  # font_h, line_pitch masked by presence
    slot_w[:, :, 7:10] = 1.0 * gt_pres.unsqueeze(-1)  # align one-hot masked by presence

    glob_w = global_weights.unsqueeze(0).expand(bs, -1)
    return torch.cat([slot_w.reshape(bs, _DIT_SLOT_FLAT_DIM), glob_w], dim=-1).to(dev)


def _minibatch_ot_pair_masked(
    x0: torch.Tensor,
    x1: torch.Tensor,
    dim_mask: torch.Tensor,
) -> torch.Tensor:
    """Pair `x0` and `x1` minimizing presence-masked squared transport cost."""
    with torch.no_grad():
        # Weight pairwise distance using per-target active mask so absent slots don't distort OT.
        diff = x1.unsqueeze(1) - x0.unsqueeze(0)  # [B, B, D]
        cost = (diff.pow(2) * dim_mask.unsqueeze(1)).sum(dim=-1).detach().cpu().numpy()
        _, col_ind = linear_sum_assignment(cost)
    perm = torch.as_tensor(col_ind, dtype=torch.long, device=x0.device)
    return x0[perm]


def _differentiable_fine_overlap_penalty(
    slot_tokens_hat: torch.Tensor,
    gt_present: torch.Tensor,
    *,
    slot_pin_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized pairwise intersection penalty across present fine-grained slots.

    When `slot_pin_mask` (`[B, N]`, `1` = pinned, `0` = unpinned) is provided, excludes constant
    pinned-vs-pinned pairs so logged overlap and loss reflect only active unpinned geometry while
    preserving all unpinned-vs-unpinned and unpinned-vs-pinned wall gradients.
    """
    cx = slot_tokens_hat[:, :, 1]
    cy = slot_tokens_hat[:, :, 2]
    w = torch.clamp(slot_tokens_hat[:, :, 3], min=0.01)
    h = torch.clamp(slot_tokens_hat[:, :, 4], min=0.008)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h

    ix1 = torch.maximum(x1.unsqueeze(2), x1.unsqueeze(1))
    iy1 = torch.maximum(y1.unsqueeze(2), y1.unsqueeze(1))
    ix2 = torch.minimum(x2.unsqueeze(2), x2.unsqueeze(1))
    iy2 = torch.minimum(y2.unsqueeze(2), y2.unsqueeze(1))
    inter = F.relu(ix2 - ix1) * F.relu(iy2 - iy1)

    n = slot_tokens_hat.shape[1]
    triu = torch.triu(torch.ones((n, n), device=x1.device, dtype=x1.dtype), diagonal=1)
    pair_mask = (gt_present.unsqueeze(2) * gt_present.unsqueeze(1)) * triu.unsqueeze(0)
    if slot_pin_mask is not None:
        both_pinned = slot_pin_mask.unsqueeze(2) * slot_pin_mask.unsqueeze(1)
        pair_mask = pair_mask * (1.0 - both_pinned)
    return (inter * pair_mask).sum(dim=(1, 2))


def _fine_hierarchy_penalty(
    slot_tokens_hat: torch.Tensor,
    gt_present: torch.Tensor,
) -> torch.Tensor:
    """Penalize only universal physical band inversions across Page-0 fine slots.

    Do NOT force `header_banner` above `shipper` (43.5% of real B/Ls place the carrier banner
    in the upper-right column alongside Shipper) or force route slots strictly below `consignee`
    (15% of real B/Ls place route fields beside Consignee/Notify). Enforce only the universal
    structural ordering: `cargo_header` above `cargo_body` and `cargo_body` above footer slots.
    """
    cy = slot_tokens_hat[:, :, 2]
    h = torch.clamp(slot_tokens_hat[:, :, 4], min=0.008)
    y1 = cy - 0.5 * h
    y2 = cy + 0.5 * h

    ordered_pairs: list[tuple[str, str]] = [("cargo_header", "cargo_body")]
    for f_slot in FINE_FOOTER_SLOTS:
        ordered_pairs.append(("cargo_body", f_slot))

    pen = torch.zeros(slot_tokens_hat.shape[0], device=cy.device, dtype=cy.dtype)
    for above, below in ordered_pairs:
        ia, ib = FINE_SLOT_INDEX[above], FINE_SLOT_INDEX[below]
        both = gt_present[:, ia] * gt_present[:, ib]
        pen = pen + both * F.relu(y2[:, ia] - y1[:, ib] + 0.003)
    return pen / float(len(ordered_pairs))


def compute_dit_flow_loss(
    model: MacroLayoutDiTFlow,
    x1: torch.Tensor,
    cond: torch.Tensor,
    sample_weights: torch.Tensor,
    global_weights: torch.Tensor,
    *,
    cond_drop_prob: float,
    use_minibatch_ot: bool,
    overlap_weight: float,
    hierarchy_weight: float,
    col_order_weight: float,
    training: bool,
    fixed_x0: torch.Tensor | None = None,
    fixed_t: torch.Tensor | None = None,
    pin_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Presence-masked OT-CFM velocity MSE + `t^2`-weighted 21-slot LACE penalties.

    When `pin_mask` is supplied (`[B, 258]`, `1` = clean pinned slot, `0` = flow target), pinned
    coordinates stay clean at `x1` across all `t`, velocity MSE is restricted strictly to unpinned
    active coordinates, and LACE geometric penalties run on the composite layout
    `pin_mask * x1 + (1 - pin_mask) * x1_hat` so unpinned slots never collide with pinned walls.
    """
    bs = x1.shape[0]
    dev = x1.device
    dim_mask = _build_dit_sample_dim_mask(x1, global_weights)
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
        slot_pin_mask = pin_mask[:, :_DIT_SLOT_FLAT_DIM].view(
            bs, NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM
        )[:, :, 0]
    else:
        x_t = x_t_ot
        v_pred = model(x_t, t, cond, cond_mask=cond_mask)
        eff_dim_mask = dim_mask
        x1_hat = torch.clamp(x_t + (1.0 - t_col) * v_pred, 0.0, 1.0)

    vel_num = ((v_pred - u_t).pow(2) * eff_dim_mask).sum(dim=-1)
    vel_mse_per_doc = vel_num / torch.clamp(eff_dim_mask.sum(dim=-1), min=1.0)

    slots_hat = x1_hat[:, :_DIT_SLOT_FLAT_DIM].view(bs, NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM)
    gt_present = (
        x1[:, :_DIT_SLOT_FLAT_DIM].view(bs, NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM)[:, :, 0] > 0.5
    ).to(x1.dtype)
    cargo_hat = x1_hat[:, _DIT_SLOT_FLAT_DIM : _DIT_SLOT_FLAT_DIM + 10]

    t_weight = t.pow(2)
    l_ov = _differentiable_fine_overlap_penalty(slots_hat, gt_present, slot_pin_mask=slot_pin_mask)
    l_hier = _fine_hierarchy_penalty(slots_hat, gt_present)
    l_col = _cargo_col_order_penalty(cargo_hat)
    geom_reg = t_weight * (
        overlap_weight * l_ov + hierarchy_weight * l_hier + col_order_weight * l_col
    )

    total_per_doc = vel_mse_per_doc + geom_reg
    w_norm = sample_weights / torch.clamp(sample_weights.mean(), min=1e-6)
    loss = (total_per_doc * w_norm).mean()

    metrics = {
        "loss": float(loss.detach().cpu()),
        "vel_mse": float(vel_mse_per_doc.mean().detach().cpu()),
        "overlap": float(l_ov.mean().detach().cpu()),
        "geom_reg": float(geom_reg.mean().detach().cpu()),
    }
    return loss, metrics


def train_macro_dit_flow(
    blueprints: list[MacroLayoutBlueprint],
    *,
    config: MacroLayoutDiTConfig | None = None,
    device: str = "cpu",
    val_doc_ids: frozenset[str] | None = None,
) -> tuple[MacroLayoutDiTFlow, dict[str, Any]]:
    """Train `MacroLayoutDiTFlow` (base OT-CFM or warm-started mask-conditioned Inpainting)."""
    if len(blueprints) < 8:
        raise ValueError(f"Need at least 8 blueprints to train DiT Flow, got {len(blueprints)}")
    cfg = config or MacroLayoutDiTConfig()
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
    eff_cond_dim = CONDITION_DIM if cfg.include_corridor else CONDITION_DIM_NO_CORRIDOR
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

    n = len(blueprints)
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
                f"val_doc_ids split invalid for Page-0 blueprints: tr={len(tr_idx)}, val={len(val_idx)}"
            )
        n_val = len(val_idx)
    else:
        perm = np.random.default_rng(cfg.seed).permutation(n)
        n_val = max(2, min(110, round(0.10 * n)))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

    x_tr = torch.from_numpy(x_np[tr_idx]).to(dev)
    c_tr = torch.from_numpy(c_np[tr_idx]).to(dev)
    w_tr = torch.from_numpy(w_np[tr_idx]).to(dev)
    x_va = torch.from_numpy(x_np[val_idx]).to(dev)
    c_va = torch.from_numpy(c_np[val_idx]).to(dev)
    w_va = torch.from_numpy(w_np[val_idx]).to(dev)
    global_w = _build_dit_global_weights(dev)

    if cfg.warm_start_checkpoint:
        base_model = load_macro_dit_flow_checkpoint(
            Path(cfg.warm_start_checkpoint).resolve(), device="cpu"
        )
        if base_model.cond_dim != eff_cond_dim:
            raise ValueError(
                f"Warm-start cond_dim ({base_model.cond_dim}) != target ({eff_cond_dim})"
            )
        model = warm_start_inpaint_dit_from_base(base_model, dropout=cfg.dropout).to(dev)
    else:
        model = MacroLayoutDiTFlow(
            n_slots=NUM_FINE_SLOTS,
            slot_dim=FINE_SLOT_TOKEN_DIM,
            global_dim=GLOBAL_TOKEN_DIM,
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

    p0_band_groups = _resolve_band_index_groups(PAGE0_INPAINT_BAND_GROUPS, FINE_SLOT_INDEX)
    val_pin_masks: torch.Tensor | None = None
    val_mask_modes: tuple[str, ...] = ()
    if cfg.inpaint_conditioning:
        val_x0_grid, val_t_grid, val_pin_masks, val_mask_modes = build_fixed_inpaint_val_grid(
            x_va,
            n_t_steps=cfg.val_t_grid_size,
            seed=cfg.seed + 9973,
            n_slots=NUM_FINE_SLOTS,
            slot_dim=FINE_SLOT_TOKEN_DIM,
            global_dim=GLOBAL_TOKEN_DIM,
            band_index_groups=p0_band_groups,
            global_group_slices=_PAGE0_GLOBAL_GROUP_SLICES,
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
        tr_accum: dict[str, float] = {"loss": 0.0, "vel_mse": 0.0, "overlap": 0.0}
        n_batches = 0
        for start in range(0, n_tr, bs):
            idx = order[start : start + bs]
            batch_x1 = x_tr[idx]
            batch_pin_mask: torch.Tensor | None = None
            if cfg.inpaint_conditioning:
                batch_pin_mask = sample_inpaint_pin_masks(
                    batch_x1,
                    n_slots=NUM_FINE_SLOTS,
                    slot_dim=FINE_SLOT_TOKEN_DIM,
                    global_dim=GLOBAL_TOKEN_DIM,
                    band_index_groups=p0_band_groups,
                    global_group_slices=_PAGE0_GLOBAL_GROUP_SLICES,
                    mask_cfg=cfg.inpaint_mask,
                    generator=train_mask_gen,
                )
            optimizer.zero_grad(set_to_none=True)
            loss, m = compute_dit_flow_loss(
                model,
                batch_x1,
                c_tr[idx],
                w_tr[idx],
                global_w,
                cond_drop_prob=cfg.cond_drop_prob,
                use_minibatch_ot=cfg.use_minibatch_ot,
                overlap_weight=cfg.overlap_weight,
                hierarchy_weight=cfg.hierarchy_weight,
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
        va_accum: dict[str, float] = {"loss": 0.0, "vel_mse": 0.0, "overlap": 0.0, "geom_reg": 0.0}
        base_mses: list[float] = []
        inpaint_mses: list[float] = []
        with torch.inference_mode():
            for k_idx in range(len(val_t_grid)):
                pm_k = val_pin_masks[k_idx] if val_pin_masks is not None else None
                _, m_k = compute_dit_flow_loss(
                    model,
                    x_va,
                    c_va,
                    w_va,
                    global_w,
                    cond_drop_prob=0.0,
                    use_minibatch_ot=False,
                    overlap_weight=cfg.overlap_weight,
                    hierarchy_weight=cfg.hierarchy_weight,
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
            "MacroLayoutDiTFlow_21Slot_Inpaint_OT_CFM"
            if cfg.inpaint_conditioning
            else "MacroLayoutDiTFlow_21Slot_OT_CFM"
        ),
        "inpaint_conditioning": cfg.inpaint_conditioning,
        "include_corridor": cfg.include_corridor,
        "cond_dim": int(model.cond_dim),
        "warm_start_checkpoint": cfg.warm_start_checkpoint,
        "n_blueprints_total": len(blueprints),
        "n_gold": sum(1 for bp in blueprints if bp.label_source == "gold_real"),
        "n_silver": sum(1 for bp in blueprints if bp.label_source == "silver_r33"),
        "n_silver_relaxed": sum(
            1 for bp in blueprints if bp.label_source == "silver_r33_relaxed"
        ),
        "n_llm_layout_tagged": sum(
            1 for bp in blueprints if bp.label_source == "llm_layout_tagged"
        ),
        "n_unlabeled_recovered": sum(
            1 for bp in blueprints if bp.label_source == "visual_caption_unlabeled"
        ),
        "n_train": int(n_tr),
        "n_val": int(n_val),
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


def save_macro_dit_flow_checkpoint(
    model: MacroLayoutDiTFlow,
    report: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Persist `MacroLayoutDiTFlow` weights, architecture metadata, and training report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "macro_layout_dit_flow.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": {
                "model_family": "MacroLayoutDiTFlow",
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
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return ckpt_path


def load_macro_dit_flow_checkpoint(ckpt_path: Path, *, device: str = "cpu") -> MacroLayoutDiTFlow:
    """Load a saved `MacroLayoutDiTFlow` checkpoint (base or mask-conditioned inpaint)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"MacroLayoutDiTFlow checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = payload["arch"]
    model = MacroLayoutDiTFlow(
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
            arch.get("include_corridor", int(arch["cond_dim"]) == CONDITION_DIM)
        ),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def _integrate_heun_cfg_range(
    model: nn.Module,
    x_init: torch.Tensor,
    cond: torch.Tensor,
    *,
    t_start: float,
    t_end: float,
    n_steps: int,
    cfg_scale: float,
    pin_mask: torch.Tensor | None = None,
    x0_pin: torch.Tensor | None = None,
    x1_pin: torch.Tensor | None = None,
) -> torch.Tensor:
    """Heun RK2 CFG ODE integration on `[t_start, t_end]` with native or OT-path pinning.

    When `model.inpaint_conditioning` is True and `pin_mask`/`x1_pin` are provided, pinned slots
    stay clean at `x1_pin` across all `t in [0, 1]` and are passed directly into the model's mask
    and clean-context channels (exact zero pin drift and learned collision avoidance).
    """
    bs = x_init.shape[0]
    dev = x_init.device
    dt = (t_end - t_start) / float(n_steps)
    x = x_init.clone()
    ones = torch.ones(bs, device=dev, dtype=x_init.dtype)
    zeros = torch.zeros(bs, device=dev, dtype=x_init.dtype)
    use_native_inpaint = (
        bool(getattr(model, "inpaint_conditioning", False))
        and pin_mask is not None
        and x1_pin is not None
    )

    def _apply_pin(cur_x: torch.Tensor, t_val: float) -> torch.Tensor:
        if pin_mask is None or x1_pin is None:
            return cur_x
        if use_native_inpaint:
            return pin_mask * x1_pin + (1.0 - pin_mask) * cur_x
        if x0_pin is None:
            return cur_x
        pinned_state = (1.0 - t_val) * x0_pin + t_val * x1_pin
        return pin_mask * pinned_state + (1.0 - pin_mask) * cur_x

    def _guided_v(cur_x: torch.Tensor, t_scalar: float) -> torch.Tensor:
        t_vec = torch.full((bs,), t_scalar, device=dev, dtype=cur_x.dtype)
        extra_kwargs: dict[str, Any] = (
            {"pin_mask": pin_mask, "x1_context": x1_pin} if use_native_inpaint else {}
        )
        v_cond = model(cur_x, t_vec, cond, cond_mask=ones, **extra_kwargs)
        if abs(cfg_scale - 1.0) < 1e-4:
            return v_cond
        v_uncond = model(cur_x, t_vec, cond, cond_mask=zeros, **extra_kwargs)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    for step in range(n_steps):
        t0 = t_start + step * dt
        t1 = min(t_end, t_start + (step + 1) * dt)
        x_in0 = _apply_pin(x, t0)
        v0 = _guided_v(x_in0, t0)
        x_euler = _apply_pin(x_in0 + dt * v0, t1)
        v1 = _guided_v(x_euler, t1)
        x = x_in0 + 0.5 * dt * (v0 + v1)

    x = _apply_pin(x, t_end)
    return torch.clamp(x, 0.0, 1.0)


def _dit_slot_geom_slice(vec: np.ndarray) -> np.ndarray:
    """Extract `[21 * 4]` normalized `(cx, cy, w, h)` geometry coordinates for novelty distance."""
    slots = vec[:_DIT_SLOT_FLAT_DIM].reshape(NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM)
    return slots[:, 1:5].reshape(-1)


@torch.inference_mode()
def sample_dit_flow_blueprints(
    model: MacroLayoutDiTFlow,
    conditions: list[LayoutCondition],
    *,
    n_steps: int = 24,
    cfg_scale: float = 1.0,
    noise_scale: float = 1.0,
    seed: int = 3751,
    device: str = "cpu",
    reference_blueprints: list[MacroLayoutBlueprint] | None = None,
    min_l1_novelty: float = 0.0,
    max_oversample_factor: int = 4,
    id_prefix: str = "dit_flow_bp",
) -> list[MacroLayoutBlueprint]:
    """Sample diverse, zero-overlap 21-slot blueprints from `MacroLayoutDiTFlow` via CFG Heun."""
    if not conditions:
        raise ValueError("conditions must be non-empty")
    if n_steps < 2:
        raise ValueError(f"n_steps must be >= 2, got {n_steps}")

    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    ref_geom: np.ndarray | None = None
    if reference_blueprints and min_l1_novelty > 0.0:
        ref_geom = np.stack(
            [_dit_slot_geom_slice(bp.to_dit_flow_vector()) for bp in reference_blueprints],
            axis=0,
        )

    out: list[tuple[int, MacroLayoutBlueprint]] = []
    n_target = len(conditions)
    inc_corr = bool(getattr(model, "include_corridor", model.cond_dim == CONDITION_DIM))
    c_mat = np.stack([c.to_vector(include_corridor=inc_corr) for c in conditions], axis=0)
    if c_mat.shape[1] != model.cond_dim:
        raise ValueError(
            f"Condition dim ({c_mat.shape[1]}) != model.cond_dim ({model.cond_dim})"
        )
    total_rounds = max(1, max_oversample_factor) if ref_geom is not None else 1
    needed_indices = list(range(n_target))

    for round_idx in range(total_rounds):
        if not needed_indices:
            break
        cond_t = torch.from_numpy(c_mat[needed_indices]).to(dev)
        eps = torch.randn(
            (len(needed_indices), model.flow_dim), generator=gen, dtype=torch.float32
        ).to(dev)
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

        next_needed: list[int] = []
        for local_i, orig_i in enumerate(needed_indices):
            vec = vecs[local_i]
            if ref_geom is not None and round_idx + 1 < total_rounds:
                g_vec = _dit_slot_geom_slice(vec)
                min_dist = float(np.abs(ref_geom - g_vec).mean(axis=1).min())
                if min_dist < min_l1_novelty:
                    next_needed.append(orig_i)
                    continue
            bp = MacroLayoutBlueprint.from_dit_flow_vector(
                vec,
                blueprint_id=f"{id_prefix}_{orig_i:05d}",
                condition=conditions[orig_i],
                source_document_id=f"{id_prefix}_{orig_i:05d}",
                label_source="generated_dit_flow",
            )
            out.append((orig_i, bp))
        needed_indices = next_needed

    out.sort(key=lambda item: item[0])
    return [bp for _, bp in out]


def build_dit_pin_mask(
    pinned_slots: Sequence[str],
    *,
    pin_global: bool = False,
    pin_cargo_columns: bool = False,
) -> np.ndarray:
    """Construct a binary `{0, 1}^{258}` pin mask for Flow Inpainting over named fine slots."""
    unknown = [s for s in pinned_slots if s not in FINE_SLOT_INDEX]
    if unknown:
        raise ValueError(
            f"Unknown fine slot name(s) in pinned_slots: {unknown}; "
            f"valid slots: {list(FINE_SLOT_INDEX.keys())}"
        )
    mask = np.zeros(DIT_FLOW_DIM, dtype=np.float32)
    for sname in pinned_slots:
        s_idx = FINE_SLOT_INDEX[sname]
        off = s_idx * FINE_SLOT_TOKEN_DIM
        mask[off : off + FINE_SLOT_TOKEN_DIM] = 1.0
    if pin_global:
        mask[_DIT_SLOT_FLAT_DIM:DIT_FLOW_DIM] = 1.0
    elif pin_cargo_columns:
        mask[_DIT_SLOT_FLAT_DIM : _DIT_SLOT_FLAT_DIM + 13] = 1.0
    return mask


@torch.inference_mode()
def inpaint_dit_flow_blueprints(
    model: MacroLayoutDiTFlow,
    seed_blueprints: Sequence[MacroLayoutBlueprint],
    pinned_slots: Sequence[str],
    *,
    conditions: Sequence[LayoutCondition] | None = None,
    n_per_seed: int = 1,
    pin_global: bool = False,
    pin_cargo_columns: bool = False,
    n_steps: int = 24,
    cfg_scale: float = 1.0,
    noise_scale: float = 1.0,
    seed: int = 3761,
    device: str = "cpu",
    project: bool = True,
    id_prefix: str = "dit_inpaint",
) -> list[MacroLayoutBlueprint]:
    """Proposal #2A: Exact OT-path Flow Inpainting pinning chosen slots while flowing the rest."""
    if not seed_blueprints:
        raise ValueError("seed_blueprints must be non-empty")
    if n_per_seed < 1:
        raise ValueError(f"n_per_seed must be >= 1, got {n_per_seed}")
    if conditions is not None and len(conditions) != len(seed_blueprints):
        raise ValueError(
            f"conditions length ({len(conditions)}) must match "
            f"seed_blueprints ({len(seed_blueprints)})"
        )
    pin_mask_np = build_dit_pin_mask(
        pinned_slots, pin_global=pin_global, pin_cargo_columns=pin_cargo_columns
    )
    pinned_set = frozenset(pinned_slots)

    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    expanded_seeds: list[MacroLayoutBlueprint] = []
    expanded_conds: list[LayoutCondition] = []
    for idx, bp in enumerate(seed_blueprints):
        cond = conditions[idx] if conditions is not None else bp.condition
        for _ in range(n_per_seed):
            expanded_seeds.append(bp)
            expanded_conds.append(cond)

    x1_seed = torch.from_numpy(
        np.stack([bp.to_dit_flow_vector() for bp in expanded_seeds], axis=0)
    ).to(dev)
    inc_corr = bool(getattr(model, "include_corridor", model.cond_dim == CONDITION_DIM))
    c_mat = np.stack([c.to_vector(include_corridor=inc_corr) for c in expanded_conds], axis=0)
    if c_mat.shape[1] != model.cond_dim:
        raise ValueError(
            f"Condition dim ({c_mat.shape[1]}) != model.cond_dim ({model.cond_dim})"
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

    out: list[MacroLayoutBlueprint] = []
    for i, (vec, seed_bp, cond) in enumerate(
        zip(vecs, expanded_seeds, expanded_conds, strict=True)
    ):
        bp = MacroLayoutBlueprint.from_dit_flow_vector(
            vec,
            blueprint_id=f"{id_prefix}_{i:05d}",
            condition=cond,
            source_document_id=seed_bp.source_document_id,
            label_source="inpainted_dit_flow",
            project=project,
            pinned_slots=pinned_set,
        )
        out.append(bp)
    return out


@torch.inference_mode()
def augment_around_blueprints(
    model: MacroLayoutDiTFlow,
    seed_blueprints: Sequence[MacroLayoutBlueprint],
    *,
    t_start: float = 0.45,
    n_per_seed: int = 8,
    conditions: Sequence[LayoutCondition] | None = None,
    n_steps: int | None = None,
    cfg_scale: float = 1.35,
    noise_scale: float = 1.0,
    min_l1_novelty: float = 0.008,
    max_l1_distance: float = 0.16,
    max_oversample_factor: int = 4,
    seed: int = 3771,
    device: str = "cpu",
    id_prefix: str = "dit_aug",
) -> tuple[list[MacroLayoutBlueprint], dict[str, Any]]:
    """Proposal #2B: FlowEdit partial-noise failure-mode neighborhood augmentation.

    Jumps partially backward along the OT path to `x_{t_start} = (1 - t_start) * x0 + t_start * x1`
    and integrates forward `t_start -> 1.0` via Heun RK2 CFG, synthesizing structurally faithful
    geometric neighbors around hard/failed real templates.
    """
    if not seed_blueprints:
        raise ValueError("seed_blueprints must be non-empty")
    if not (0.10 <= t_start <= 0.90):
        raise ValueError(f"t_start must be in [0.10, 0.90], got {t_start}")
    if n_per_seed < 1:
        raise ValueError(f"n_per_seed must be >= 1, got {n_per_seed}")
    if conditions is not None and len(conditions) != len(seed_blueprints):
        raise ValueError(
            f"conditions length ({len(conditions)}) must match "
            f"seed_blueprints ({len(seed_blueprints)})"
        )

    eff_steps = n_steps if n_steps is not None else max(8, round(24 * (1.0 - t_start)))
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    expanded_seeds: list[MacroLayoutBlueprint] = []
    expanded_conds: list[LayoutCondition] = []
    expanded_seed_vecs: list[np.ndarray] = []
    for idx, bp in enumerate(seed_blueprints):
        cond = conditions[idx] if conditions is not None else bp.condition
        s_vec = bp.to_dit_flow_vector()
        for _ in range(n_per_seed):
            expanded_seeds.append(bp)
            expanded_conds.append(cond)
            expanded_seed_vecs.append(s_vec)

    n_total = len(expanded_seeds)
    x1_all = np.stack(expanded_seed_vecs, axis=0)
    inc_corr = bool(getattr(model, "include_corridor", model.cond_dim == CONDITION_DIM))
    c_all = np.stack([c.to_vector(include_corridor=inc_corr) for c in expanded_conds], axis=0)
    if c_all.shape[1] != model.cond_dim:
        raise ValueError(
            f"Condition dim ({c_all.shape[1]}) != model.cond_dim ({model.cond_dim})"
        )
    seed_geoms = np.stack([_dit_slot_geom_slice(v) for v in x1_all], axis=0)

    out: list[tuple[int, MacroLayoutBlueprint, float]] = []
    needed = list(range(n_total))
    total_rounds = max(1, max_oversample_factor)

    for round_idx in range(total_rounds):
        if not needed:
            break
        x1_t = torch.from_numpy(x1_all[needed]).to(dev)
        cond_t = torch.from_numpy(c_all[needed]).to(dev)
        eps = torch.randn(x1_t.shape, generator=gen, dtype=torch.float32).to(dev)
        x0 = 0.5 + (0.35 * float(noise_scale)) * eps
        x_t_start = (1.0 - float(t_start)) * x0 + float(t_start) * x1_t

        x1_gen = _integrate_heun_cfg_range(
            model,
            x_t_start,
            cond_t,
            t_start=float(t_start),
            t_end=1.0,
            n_steps=eff_steps,
            cfg_scale=cfg_scale,
        )
        vecs = x1_gen.detach().cpu().numpy().astype(np.float32)

        next_needed: list[int] = []
        for local_i, orig_i in enumerate(needed):
            vec = vecs[local_i]
            dist = float(np.abs(_dit_slot_geom_slice(vec) - seed_geoms[orig_i]).mean())
            in_band = min_l1_novelty <= dist <= max_l1_distance
            if not in_band and round_idx + 1 < total_rounds:
                next_needed.append(orig_i)
                continue
            seed_bp = expanded_seeds[orig_i]
            bp = MacroLayoutBlueprint.from_dit_flow_vector(
                vec,
                blueprint_id=f"{id_prefix}_{orig_i:05d}",
                condition=expanded_conds[orig_i],
                source_document_id=seed_bp.source_document_id,
                label_source="flowedit_dit_flow",
            )
            out.append((orig_i, bp, dist))
        needed = next_needed

    out.sort(key=lambda item: item[0])
    dists = [d for _, _, d in out]
    stats = {
        "n_seeds": len(seed_blueprints),
        "n_per_seed": n_per_seed,
        "n_generated": len(out),
        "t_start": t_start,
        "n_ode_steps": eff_steps,
        "seed_l1_dist_min": round(float(min(dists)), 4),
        "seed_l1_dist_p50": round(float(np.median(dists)), 4),
        "seed_l1_dist_max": round(float(max(dists)), 4),
        "pct_in_target_band": round(
            100.0 * float(np.mean([min_l1_novelty <= d <= max_l1_distance for d in dists])), 1
        ),
    }
    return [bp for _, bp, _ in out], stats
