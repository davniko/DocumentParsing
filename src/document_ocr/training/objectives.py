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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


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

    if label_smoothing:
        # L = (1-epsilon)*focal(gold) + epsilon*CE(uniform, p).
        # Compute p_gold from the hard label. Focal-weighting the uniform term
        # as well would turn off smoothing precisely on the most confident tokens.
        log_probs = F.log_softmax(flat_logits, dim=-1)
        nll = F.nll_loss(log_probs, targets, reduction="none", ignore_index=ignore_index)
        uniform_ce = (-log_probs.mean(dim=-1)).masked_fill(targets.eq(ignore_index), 0)
    else:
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
    denominator = (
        targets.ne(ignore_index).sum() if num_items_in_batch is None else num_items_in_batch
    )
    focal = (nll * weights).sum()
    if label_smoothing:
        focal = (1 - label_smoothing) * focal + label_smoothing * uniform_ce.sum()
    return focal / denominator


def install_training_objective(
    model: Any, *, focal_gamma: float = 0.0, label_smoothing: float = 0.0,
) -> None:
    """Install on the base model before PEFT wrapping; zero/zero is a true no-op."""
    if not math.isfinite(focal_gamma) or focal_gamma < 0:
        raise ValueError("focal_gamma must be finite and non-negative")
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing must be in [0, 1)")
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
            _training_loss, native_loss=ForMaskedLMLoss,
            focal_gamma=focal_gamma, label_smoothing=label_smoothing,
        ),
        model,
    )
