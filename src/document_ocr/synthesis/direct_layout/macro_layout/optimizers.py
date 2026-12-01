"""Configurable optimizer factory and Schedule-Free lifecycle helpers for Flow Matching trainers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
from schedulefree import AdamWScheduleFree

FlowOptimizerName = Literal["schedule_free_adamw", "adamw"]
VALID_FLOW_OPTIMIZERS: frozenset[str] = frozenset({"schedule_free_adamw", "adamw"})


@dataclass(frozen=True)
class FlowOptimizerConfig:
    """Typed optimizer configuration shared across all macro-layout Flow Matching trainers.

    Defaults to ``schedule_free_adamw`` (``schedulefree.AdamWScheduleFree``), which replaces
    external cosine LR decay with internal linear warmup plus primal-dual iterate averaging.
    Callers MUST bracket training steps with :func:`set_optimizer_train_mode` and validation /
    checkpointing with :func:`set_optimizer_eval_mode` so model weights hold the training iterate
    ``y`` during updates and the averaged iterate ``x`` during evaluation and saving.
    """

    name: FlowOptimizerName = "schedule_free_adamw"
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1.0e-8
    # Schedule-Free AdamW settings (active when name == "schedule_free_adamw"):
    warmup_steps: int | None = None
    warmup_fraction: float = 0.05
    r: float = 0.0
    weight_lr_power: float = 2.0
    foreach: bool = True


@dataclass(frozen=True)
class BuiltFlowOptimizer:
    """Initialized optimizer, optional external scheduler, and resolved metadata for reporting."""

    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler | None
    uses_train_eval_modes: bool
    resolved_summary: dict[str, Any]


def resolve_schedule_free_warmup_steps(
    *,
    warmup_steps: int | None,
    warmup_fraction: float,
    total_steps: int,
) -> int:
    """Resolve explicit or fractional linear warmup steps for ``AdamWScheduleFree``."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if warmup_steps is not None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        return int(warmup_steps)
    if not (0.0 <= warmup_fraction < 1.0):
        raise ValueError(f"warmup_fraction must be in [0.0, 1.0), got {warmup_fraction}")
    if warmup_fraction == 0.0 or total_steps < 2:
        return 0
    return min(total_steps - 1, max(1, round(warmup_fraction * total_steps)))


def validate_flow_optimizer_args(
    config: FlowOptimizerConfig,
    *,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    total_steps: int,
) -> None:
    """Fail loudly on invalid optimizer names, hyperparameters, or step counts."""
    if config.name not in VALID_FLOW_OPTIMIZERS:
        raise ValueError(
            f"Unsupported flow optimizer {config.name!r}; expected one of "
            f"{sorted(VALID_FLOW_OPTIMIZERS)}"
        )
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate}")
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay}")
    if not math.isfinite(config.eps) or config.eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {config.eps}")
    if len(config.betas) != 2:
        raise ValueError(f"betas must be a 2-tuple, got {config.betas!r}")
    beta1, beta2 = config.betas
    if not (0.0 < beta1 < 1.0 and 0.0 < beta2 < 1.0):
        raise ValueError(f"betas must both be in (0, 1), got {config.betas!r}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if not math.isfinite(config.r):
        raise ValueError(f"Schedule-Free r must be finite, got {config.r}")
    if not math.isfinite(config.weight_lr_power) or config.weight_lr_power < 0.0:
        raise ValueError(
            f"Schedule-Free weight_lr_power must be finite and >= 0, got {config.weight_lr_power}"
        )
    if config.warmup_steps is not None and config.warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {config.warmup_steps}")
    if not (0.0 <= config.warmup_fraction < 1.0):
        raise ValueError(f"warmup_fraction must be in [0.0, 1.0), got {config.warmup_fraction}")


def build_flow_optimizer(
    model: nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    total_steps: int,
    config: FlowOptimizerConfig | None = None,
) -> BuiltFlowOptimizer:
    """Build the configured Flow Matching optimizer and its matched scheduler contract."""
    cfg = config or FlowOptimizerConfig()
    validate_flow_optimizer_args(
        cfg,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        epochs=epochs,
        total_steps=total_steps,
    )

    if cfg.name == "schedule_free_adamw":
        resolved_warmup = resolve_schedule_free_warmup_steps(
            warmup_steps=cfg.warmup_steps,
            warmup_fraction=cfg.warmup_fraction,
            total_steps=total_steps,
        )
        foreach = cfg.foreach and hasattr(torch, "_foreach_mul_")
        optimizer: torch.optim.Optimizer = AdamWScheduleFree(
            model.parameters(),
            lr=learning_rate,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=weight_decay,
            warmup_steps=resolved_warmup,
            r=cfg.r,
            weight_lr_power=cfg.weight_lr_power,
            foreach=foreach,
        )
        return BuiltFlowOptimizer(
            optimizer=optimizer,
            scheduler=None,
            uses_train_eval_modes=True,
            resolved_summary={
                "name": cfg.name,
                "learning_rate": float(learning_rate),
                "weight_decay": float(weight_decay),
                "betas": [float(cfg.betas[0]), float(cfg.betas[1])],
                "eps": float(cfg.eps),
                "scheduler": "none",
                "warmup_steps": int(resolved_warmup),
                "warmup_fraction": float(cfg.warmup_fraction),
                "r": float(cfg.r),
                "weight_lr_power": float(cfg.weight_lr_power),
                "foreach": bool(foreach),
                "total_steps": int(total_steps),
            },
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return BuiltFlowOptimizer(
        optimizer=optimizer,
        scheduler=scheduler,
        uses_train_eval_modes=False,
        resolved_summary={
            "name": cfg.name,
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "betas": [float(cfg.betas[0]), float(cfg.betas[1])],
            "eps": float(cfg.eps),
            "scheduler": "cosine_annealing",
            "t_max_epochs": int(epochs),
            "total_steps": int(total_steps),
        },
    )


def set_optimizer_train_mode(built: BuiltFlowOptimizer) -> None:
    """Switch a schedule-free optimizer to training iterate ``y`` before gradient steps."""
    if not built.uses_train_eval_modes:
        return
    train_fn = getattr(built.optimizer, "train", None)
    if not callable(train_fn):
        raise RuntimeError(
            f"Optimizer {type(built.optimizer).__name__} requires train() mode switching "
            "but does not expose a callable train() method"
        )
    train_fn()


def set_optimizer_eval_mode(built: BuiltFlowOptimizer) -> None:
    """Switch a schedule-free optimizer to averaged iterate ``x`` before eval or saving."""
    if not built.uses_train_eval_modes:
        return
    eval_fn = getattr(built.optimizer, "eval", None)
    if not callable(eval_fn):
        raise RuntimeError(
            f"Optimizer {type(built.optimizer).__name__} requires eval() mode switching "
            "but does not expose a callable eval() method"
        )
    eval_fn()
