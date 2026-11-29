"""Training-only objectives for aligned encoder-decoder targets.

The model performs the decoder right shift; logits at position t already predict
label t. Keeping the intervention at the native loss hook preserves Trainer's
accumulated-token denominator and leaves prediction/evaluation on ordinary NLL.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import torch

FocalSmoothingMode = Literal["detached_confidence", "equilibrium_matched"]
_FOCAL_SMOOTHING_MODES: frozenset[str] = frozenset(
    ("detached_confidence", "equilibrium_matched")
)


def calibrated_focal_smoothing_weight(
    *,
    label_smoothing: float,
    focal_gamma: float,
    vocab_size: int,
) -> float:
    """Solve exact uniform weight alpha so focal(gold) + alpha*CE(unif) has equilibrium 1-eps.

    Without calibration, focal-weighting the gold term scales its gradient near p = 1 - eps
    by ~(1 - p)^gamma while the uniform term remains unweighted, shifting the equilibrium
    probability far below 1 - eps (for example, gamma=1, eps=0.01 collapses to p* = 0.9308).
    """

    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 2:
        raise ValueError("vocab_size must be an integer >= 2")
    if not math.isfinite(focal_gamma) or focal_gamma < 0:
        raise ValueError("focal_gamma must be finite and non-negative")
    if not math.isfinite(label_smoothing) or not (0.0 <= label_smoothing < 1.0):
        raise ValueError("label_smoothing must be finite and in [0, 1)")
    if label_smoothing == 0.0 or focal_gamma == 0.0:
        return label_smoothing
    p_star = 1.0 - label_smoothing
    if p_star <= 1.0 / vocab_size:
        raise ValueError(
            "label_smoothing must satisfy 1 - label_smoothing > 1 / vocab_size "
            f"(got label_smoothing={label_smoothing}, vocab_size={vocab_size})"
        )
    q_star = label_smoothing
    focal_slope = (q_star ** (focal_gamma - 1.0)) * (
        q_star / p_star - focal_gamma * math.log(p_star)
    )
    uniform_slope = (vocab_size - 1.0) / (vocab_size * q_star) - 1.0 / (vocab_size * p_star)
    return focal_slope / (focal_slope + uniform_slope)


def _training_loss(
    model: Any,
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = -100,
    *,
    native_loss: Callable[..., torch.Tensor],
    focal_gamma: float,
    label_smoothing: float,
    focal_smoothing_mode: FocalSmoothingMode,
    **kwargs: Any,
) -> torch.Tensor:
    if not model.training:
        return native_loss(
            logits, labels, vocab_size, num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index, **kwargs,
        )

    import torch
    from torch.nn import functional as F

    # Match ForMaskedLMLoss's fp32 normalization. Do not materialize a
    # vocabulary-wide probability target, one-hot matrix or softmax for p_gold.
    flat_logits = logits.float().reshape(-1, vocab_size)
    targets = labels.to(logits.device).reshape(-1)
    if label_smoothing and not focal_gamma:
        loss = F.cross_entropy(
            flat_logits, targets, ignore_index=ignore_index,
            reduction="mean" if num_items_in_batch is None else "sum",
            label_smoothing=label_smoothing,
        )
        return loss if num_items_in_batch is None else loss / num_items_in_batch

    ignore_mask = targets.eq(ignore_index)
    denominator = (
        targets.ne(ignore_index).sum() if num_items_in_batch is None else num_items_in_batch
    )

    if label_smoothing:
        log_probs = F.log_softmax(flat_logits, dim=-1)
        nll = F.nll_loss(log_probs, targets, reduction="none", ignore_index=ignore_index)
        uniform_ce = (-log_probs.mean(dim=-1)).masked_fill(ignore_mask, 0)
        if focal_smoothing_mode == "detached_confidence":
            # Decouple focal token weighting from the smoothed target distribution:
            # w = stop_grad(max(1 - p_gold, eps)^gamma) preserves exact equilibrium
            # p_gold = 1 - eps + eps/V for every gamma >= 0 and keeps restoring push
            # active on overconfident tokens (p_gold > 1 - eps).
            one_minus_p = (-torch.expm1(-nll)).detach()
            weights = one_minus_p.clamp(min=label_smoothing).pow(focal_gamma).masked_fill(
                ignore_mask, 0
            )
            smoothed_ce = (1.0 - label_smoothing) * nll + label_smoothing * uniform_ce
            return (weights * smoothed_ce).sum() / denominator

        alpha = calibrated_focal_smoothing_weight(
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
            vocab_size=vocab_size,
        )
        one_minus_p = -torch.expm1(-nll)
        if focal_gamma == 1:
            weights = one_minus_p
        elif focal_gamma < 1:
            zero = one_minus_p == 0
            weights = one_minus_p.masked_fill(zero, 1).pow(focal_gamma).masked_fill(zero, 0)
        else:
            weights = one_minus_p.pow(focal_gamma)
        focal = (nll * weights).sum()
        return ((1.0 - alpha) * focal + alpha * uniform_ce.sum()) / denominator

    nll = F.cross_entropy(flat_logits, targets, reduction="none", ignore_index=ignore_index)
    one_minus_p = -torch.expm1(-nll)
    if focal_gamma == 1:
        weights = one_minus_p
    elif focal_gamma < 1:
        # d(q**gamma)/dq is singular at zero; d(NLL*q**gamma)/dNLL
        # is zero there, including on padding. Avoid 0*inf in autograd.
        zero = one_minus_p == 0
        weights = one_minus_p.masked_fill(zero, 1).pow(focal_gamma).masked_fill(zero, 0)
    else:
        weights = one_minus_p.pow(focal_gamma)
    return (nll * weights).sum() / denominator


def install_training_objective(
    model: Any,
    *,
    focal_gamma: float = 0.0,
    label_smoothing: float = 0.0,
    focal_smoothing_mode: FocalSmoothingMode = "detached_confidence",
) -> None:
    """Install on the base model before PEFT wrapping; zero/zero is a true no-op."""
    if not math.isfinite(focal_gamma) or focal_gamma < 0:
        raise ValueError("focal_gamma must be finite and non-negative")
    if not math.isfinite(label_smoothing) or not (0 <= label_smoothing < 1):
        raise ValueError("label_smoothing must be finite and in [0, 1)")
    if focal_smoothing_mode not in _FOCAL_SMOOTHING_MODES:
        raise ValueError(f"unsupported focal_smoothing_mode: {focal_smoothing_mode!r}")
    if not (focal_gamma or label_smoothing):
        return

    from transformers.loss.loss_utils import ForMaskedLMLoss

    if not model.config.is_encoder_decoder or model.loss_function is not ForMaskedLMLoss:
        raise ValueError(
            "training objectives require native aligned encoder-decoder ForMaskedLMLoss"
        )
    # A bound method follows model.train()/eval() and also rebinds correctly
    # when the model is copied; it adds nothing to the adapter's state dict.
    model.loss_function = MethodType(
        partial(
            _training_loss,
            native_loss=ForMaskedLMLoss,
            focal_gamma=focal_gamma,
            label_smoothing=label_smoothing,
            focal_smoothing_mode=focal_smoothing_mode,
        ),
        model,
    )
