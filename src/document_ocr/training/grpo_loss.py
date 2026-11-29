"""Dr. GRPO / DAPO policy-gradient loss and unbiased Schulman k3 KL for Encoder-Decoder RLVR.

Supports both sequence-level broadcast advantages and per-token Span-Dr.GRPO advantages
via a unified `[B, T]` advantage tensor, with exact length-bias-free Dr. GRPO constant
normalization and asymmetric DAPO clipping.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from document_ocr.training.grpo_config import GrpoLossConfig

_LOG_RATIO_CLAMP = 20.0


@dataclass(frozen=True, slots=True)
class DrGrpoLossOutput:
    """Loss tensor plus detached scalar diagnostics for RL telemetry."""

    loss: torch.Tensor
    policy_loss: float
    kl_div: float
    entropy: float
    clip_frac_low: float
    clip_frac_high: float
    mean_ratio: float
    approx_kl: float


def decoder_token_logprobs_and_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute aligned per-token log-probabilities, token entropy, and completion mask.

    Matches T5Gemma2's right-shifted decoder contract where `logits[:, t]` predicts `labels[:, t]`.
    Computed in fp32 for numerical stability across bf16/fp16 training.
    """

    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            f"expected logits [B, T, V] and labels [B, T], got {tuple(logits.shape)} "
            f"and {tuple(labels.shape)}"
        )
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            f"logits batch/length {tuple(logits.shape[:2])} disagrees with "
            f"labels {tuple(labels.shape)}"
        )

    mask = labels.ne(ignore_index)
    safe_labels = labels.masked_fill(~mask, 0)
    log_probs_vocab = F.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs_vocab.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs.masked_fill(~mask, 0.0)

    probs_vocab = log_probs_vocab.exp()
    token_entropy = -(probs_vocab * log_probs_vocab).sum(dim=-1)
    token_entropy = token_entropy.masked_fill(~mask, 0.0)
    return token_log_probs, token_entropy, mask


def compute_dr_grpo_loss(
    *,
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    token_advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    config: GrpoLossConfig,
    token_entropy: torch.Tensor | None = None,
    max_completion_tokens: int | None = None,
) -> DrGrpoLossOutput:
    """Compute clipped Dr. GRPO / DAPO surrogate loss with unbiased KL regularization."""

    if log_probs.ndim != 2:
        raise ValueError(f"expected 2D [B, T] log_probs, got shape {tuple(log_probs.shape)}")
    mask = completion_mask.to(dtype=torch.float32)
    valid_tokens = mask.sum()
    if float(valid_tokens.item()) <= 0.0:
        raise ValueError("Dr. GRPO loss received zero valid completion tokens")

    adv = token_advantages.detach().float()
    log_ratio = (log_probs.float() - old_log_probs.detach().float()).clamp(
        -_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP
    )
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - config.clip_eps_low, 1.0 + config.clip_eps_high)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_token_policy_loss = -torch.minimum(surr1, surr2) * mask

    # Unbiased Schulman k3 KL: exp(log_ref - log_cur) - (log_ref - log_cur) - 1 >= 0.
    ref_diff = (ref_log_probs.detach().float() - log_probs.float()).clamp(
        -_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP
    )
    if config.kl_estimator == "k3":
        per_token_kl = (torch.exp(ref_diff) - ref_diff - 1.0) * mask
    else:
        per_token_kl = (-ref_diff) * mask

    per_token_total = per_token_policy_loss + config.kl_beta * per_token_kl
    if config.entropy_bonus_coef > 0.0:
        if token_entropy is None:
            raise ValueError("token_entropy is required when entropy_bonus_coef > 0")
        per_token_total = per_token_total - config.entropy_bonus_coef * token_entropy.float() * mask

    batch_size = log_probs.shape[0]
    if config.normalization == "dr_grpo_constant":
        c_norm = (
            config.constant_normalizer_tokens
            if config.constant_normalizer_tokens is not None
            else (
                max_completion_tokens
                if max_completion_tokens is not None
                else log_probs.shape[1]
            )
        )
        denominator = float(max(batch_size * c_norm, 1))
        loss = per_token_total.sum() / denominator
        policy_loss_val = float((per_token_policy_loss.sum() / denominator).detach().item())
    elif config.normalization == "group_token_mean":
        loss = per_token_total.sum() / valid_tokens
        policy_loss_val = float((per_token_policy_loss.sum() / valid_tokens).detach().item())
    elif config.normalization == "sequence_mean":
        seq_lens = mask.sum(dim=-1).clamp(min=1.0)
        loss = (per_token_total.sum(dim=-1) / seq_lens).mean()
        policy_loss_val = float(
            (per_token_policy_loss.sum(dim=-1) / seq_lens).mean().detach().item()
        )
    else:
        raise ValueError(f"unsupported loss normalization: {config.normalization!r}")

    with torch.no_grad():
        kl_mean = float((per_token_kl.sum() / valid_tokens).item())
        ent_mean = (
            float(((token_entropy.float() * mask).sum() / valid_tokens).item())
            if token_entropy is not None
            else 0.0
        )
        clip_low = float(
            (((ratio < 1.0 - config.clip_eps_low) & (adv < 0.0)).float() * mask).sum().item()
            / valid_tokens.item()
        )
        clip_high = float(
            (((ratio > 1.0 + config.clip_eps_high) & (adv > 0.0)).float() * mask).sum().item()
            / valid_tokens.item()
        )
        mean_ratio = float(((ratio * mask).sum() / valid_tokens).item())
        approx_kl = float((((ratio - 1.0) - log_ratio) * mask).sum().item() / valid_tokens.item())

    return DrGrpoLossOutput(
        loss=loss,
        policy_loss=policy_loss_val,
        kl_div=kl_mean,
        entropy=ent_mean,
        clip_frac_low=clip_low,
        clip_frac_high=clip_high,
        mean_ratio=mean_ratio,
        approx_kl=approx_kl,
    )
