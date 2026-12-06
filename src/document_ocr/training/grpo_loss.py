"""Dr. GRPO / DAPO policy-gradient loss and unbiased Schulman k3 KL for Encoder-Decoder RLVR.

Supports both sequence-level broadcast advantages and per-token Span-Dr.GRPO advantages
via a unified `[B, T]` advantage tensor, with exact length-bias-free Dr. GRPO constant
normalization and asymmetric DAPO clipping.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from document_ocr.training.grpo_config import GrpoLossConfig

_LOG_RATIO_CLAMP = 20.0
_DEFAULT_LOGPROB_CHUNK_SIZE = 128
_DEFAULT_FULL_VOCAB_KL_CHUNK_SIZE = 64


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


def _chunk_token_logprobs(
    chunk_logits: torch.Tensor,
    chunk_labels: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    vocab_size = chunk_logits.shape[-1]
    return -F.cross_entropy(
        chunk_logits.float().reshape(-1, vocab_size),
        chunk_labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape(chunk_labels.shape)


def _chunk_token_logprobs_and_entropy(
    chunk_logits: torch.Tensor,
    chunk_labels: torch.Tensor,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = chunk_labels.ne(ignore_index)
    safe_labels = chunk_labels.masked_fill(~mask, 0)
    log_probs_vocab = F.log_softmax(chunk_logits.float(), dim=-1)
    token_log_probs = log_probs_vocab.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs.masked_fill(~mask, 0.0)
    probs_vocab = log_probs_vocab.exp()
    token_entropy = -(probs_vocab * log_probs_vocab).sum(dim=-1)
    token_entropy = token_entropy.masked_fill(~mask, 0.0)
    return token_log_probs, token_entropy


def _chunk_token_logprobs_entropy_and_full_kl(
    chunk_logits: torch.Tensor,
    chunk_labels: torch.Tensor,
    chunk_ref_hidden: torch.Tensor,
    project_ref_logits: Callable[[torch.Tensor], torch.Tensor],
    ignore_index: int,
    compute_entropy_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact token log-probs, entropy, and analytical full-vocab KL(p_cur || p_ref).

    Projects `chunk_ref_hidden` (`[B, C, H]`, tiny) on the fly under `torch.no_grad()` so
    gradient checkpointing only stores `[B, C, H]` rather than `[B, C, V]` float32 tensors.
    """

    mask = chunk_labels.ne(ignore_index)
    safe_labels = chunk_labels.masked_fill(~mask, 0)
    log_probs_vocab = F.log_softmax(chunk_logits.float(), dim=-1)
    token_log_probs = log_probs_vocab.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs.masked_fill(~mask, 0.0)
    probs_vocab = log_probs_vocab.exp()
    with torch.no_grad():
        ref_log_probs_vocab = F.log_softmax(project_ref_logits(chunk_ref_hidden).float(), dim=-1)
    kl_diff = log_probs_vocab - ref_log_probs_vocab
    del ref_log_probs_vocab
    token_full_kl = (probs_vocab * kl_diff).sum(dim=-1)
    del kl_diff
    token_full_kl = token_full_kl.masked_fill(~mask, 0.0)
    if compute_entropy_grad:
        token_entropy = -(probs_vocab * log_probs_vocab).sum(dim=-1)
        token_entropy = token_entropy.masked_fill(~mask, 0.0)
    else:
        with torch.no_grad():
            token_entropy = -(probs_vocab.detach() * log_probs_vocab.detach()).sum(dim=-1)
            token_entropy = token_entropy.masked_fill(~mask, 0.0)
    return token_log_probs, token_entropy, token_full_kl


def decoder_token_logprobs_and_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = _DEFAULT_LOGPROB_CHUNK_SIZE,
    compute_entropy: bool = True,
    compute_entropy_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute aligned per-token log-probabilities, token entropy, and completion mask.

    Matches T5Gemma2's right-shifted decoder contract where `logits[:, t]` predicts `labels[:, t]`.
    Chunks along sequence length `T` in fp32 (with activation checkpointing when gradients are
    active across multiple chunks) so large-vocab (256k) softmax/entropy intermediates stay
    bounded to one chunk instead of materializing multi-GB `[B, T, V]` float32 tensors.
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
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")

    mask = labels.ne(ignore_index)
    seq_len = labels.shape[1]
    if seq_len == 0:
        raise ValueError("labels sequence length must be positive")
    use_ckpt = logits.requires_grad and torch.is_grad_enabled() and seq_len > chunk_size

    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunk_logits = logits[:, start:end, :]
        chunk_labels = labels[:, start:end]
        chunk_mask = mask[:, start:end]

        if compute_entropy and compute_entropy_grad:
            if use_ckpt:
                chunk_lp, chunk_ent = _grad_checkpoint(
                    _chunk_token_logprobs_and_entropy,
                    chunk_logits,
                    chunk_labels,
                    ignore_index,
                    use_reentrant=False,
                )
            else:
                chunk_lp, chunk_ent = _chunk_token_logprobs_and_entropy(
                    chunk_logits, chunk_labels, ignore_index
                )
            lp_chunks.append(chunk_lp)
            ent_chunks.append(chunk_ent)
        else:
            if use_ckpt:
                chunk_lp = _grad_checkpoint(
                    _chunk_token_logprobs,
                    chunk_logits,
                    chunk_labels,
                    ignore_index,
                    use_reentrant=False,
                )
            else:
                chunk_lp = _chunk_token_logprobs(chunk_logits, chunk_labels, ignore_index)
            lp_chunks.append(chunk_lp)

            if compute_entropy:
                with torch.no_grad():
                    lp_vocab = F.log_softmax(chunk_logits.detach().float(), dim=-1)
                    chunk_ent = -(lp_vocab.exp() * lp_vocab).sum(dim=-1)
                    chunk_ent = chunk_ent.masked_fill(~chunk_mask, 0.0)
                ent_chunks.append(chunk_ent)

    token_log_probs = torch.cat(lp_chunks, dim=1) if len(lp_chunks) > 1 else lp_chunks[0]
    if compute_entropy:
        token_entropy = torch.cat(ent_chunks, dim=1) if len(ent_chunks) > 1 else ent_chunks[0]
    else:
        token_entropy = torch.zeros_like(token_log_probs)
    return token_log_probs, token_entropy, mask


def decoder_token_logprobs_entropy_and_full_kl(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ref_hidden_states: torch.Tensor,
    project_ref_logits: Callable[[torch.Tensor], torch.Tensor],
    ignore_index: int = -100,
    chunk_size: int = _DEFAULT_FULL_VOCAB_KL_CHUNK_SIZE,
    compute_entropy_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute aligned per-token log-probs, entropy, exact full-vocab KL, and mask in chunks.

    Replaces the high-variance 1-sample `k3` KL approximation with the exact analytical sum
    `sum_v p_cur(v) * (log p_cur(v) - log p_ref(v))` over the entire vocabulary (e.g. 256k),
    keeping memory bounded to one `[B, chunk_size, V]` slice via checkpointed chunking.
    """

    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            f"expected logits [B, T, V] and labels [B, T], got {tuple(logits.shape)} "
            f"and {tuple(labels.shape)}"
        )
    if logits.shape[:2] != labels.shape or ref_hidden_states.shape[:2] != labels.shape:
        raise ValueError(
            f"shape mismatch: logits={tuple(logits.shape[:2])}, "
            f"ref_hidden={tuple(ref_hidden_states.shape[:2])}, labels={tuple(labels.shape)}"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")

    mask = labels.ne(ignore_index)
    seq_len = labels.shape[1]
    if seq_len == 0:
        raise ValueError("labels sequence length must be positive")
    use_ckpt = logits.requires_grad and torch.is_grad_enabled() and seq_len > chunk_size

    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    kl_chunks: list[torch.Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        chunk_logits = logits[:, start:end, :]
        chunk_labels = labels[:, start:end]
        chunk_ref_h = ref_hidden_states[:, start:end, :]

        if use_ckpt:
            chunk_lp, chunk_ent, chunk_kl = _grad_checkpoint(
                _chunk_token_logprobs_entropy_and_full_kl,
                chunk_logits,
                chunk_labels,
                chunk_ref_h,
                project_ref_logits,
                ignore_index,
                compute_entropy_grad,
                use_reentrant=False,
            )
        else:
            chunk_lp, chunk_ent, chunk_kl = _chunk_token_logprobs_entropy_and_full_kl(
                chunk_logits,
                chunk_labels,
                chunk_ref_h,
                project_ref_logits,
                ignore_index,
                compute_entropy_grad,
            )
        lp_chunks.append(chunk_lp)
        ent_chunks.append(chunk_ent)
        kl_chunks.append(chunk_kl)

    token_log_probs = torch.cat(lp_chunks, dim=1) if len(lp_chunks) > 1 else lp_chunks[0]
    token_entropy = torch.cat(ent_chunks, dim=1) if len(ent_chunks) > 1 else ent_chunks[0]
    token_full_kl = torch.cat(kl_chunks, dim=1) if len(kl_chunks) > 1 else kl_chunks[0]
    return token_log_probs, token_entropy, token_full_kl, mask


def compute_dr_grpo_loss(
    *,
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor | None = None,
    token_advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    config: GrpoLossConfig,
    token_entropy: torch.Tensor | None = None,
    precomputed_token_kl: torch.Tensor | None = None,
    max_completion_tokens: int | None = None,
) -> DrGrpoLossOutput:
    """Compute clipped Dr. GRPO / DAPO surrogate loss with unbiased or exact full-vocab KL."""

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

    if config.kl_estimator == "full_vocab":
        if precomputed_token_kl is None:
            raise ValueError(
                "kl_estimator='full_vocab' requires precomputed_token_kl from "
                "decoder_token_logprobs_entropy_and_full_kl"
            )
        if precomputed_token_kl.shape != log_probs.shape:
            raise ValueError(
                f"precomputed_token_kl shape {tuple(precomputed_token_kl.shape)} "
                f"disagrees with log_probs {tuple(log_probs.shape)}"
            )
        per_token_kl = precomputed_token_kl.float() * mask
    else:
        if ref_log_probs is None:
            raise ValueError(f"kl_estimator={config.kl_estimator!r} requires ref_log_probs")
        # Unbiased Schulman k3 KL: exp(log_ref - log_cur) - (log_ref - log_cur) - 1 >= 0.
        ref_diff = (ref_log_probs.detach().float() - log_probs.float()).clamp(
            -_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP
        )
        if config.kl_estimator == "k3":
            per_token_kl = (torch.exp(ref_diff) - ref_diff - 1.0) * mask
        elif config.kl_estimator == "k1":
            per_token_kl = (-ref_diff) * mask
        else:
            raise ValueError(f"unsupported kl_estimator: {config.kl_estimator!r}")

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
        raw_kl_mean = float((per_token_kl.sum() / valid_tokens).item())
        kl_mean = (
            max(0.0, raw_kl_mean)
            if config.kl_estimator in ("full_vocab", "k3")
            else raw_kl_mean
        )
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
