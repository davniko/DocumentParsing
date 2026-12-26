"""Stage 0B: Mathematically reversible table column-width codec and censored/interval losses.

Fixes defect D3 for both cargo and freight tables:
1. Completely separates `first_col_inset_rel` (slot 0 text anchor inset inside the table owner)
   from the `K - 1` strictly increasing interior cut fractions in `(0, 1)`.
2. Uses exact centered log-ratios (`z = log(w) - mean(log(w))` <==> `w = softmax(z)`) with ZERO
   arbitrary `6%` floor distortion (preserving real `<6%` freight columns to float32 precision!).
3. Provides exact PyTorch loss primitives for:
   - Point L1 on measured interior cuts,
   - Zero-penalty interval hinge loss on the 596 cargo + 67 freight heading gap intervals,
   - Exact likelihood for verified terminal counts AND exact survival likelihood `P(K >= m)` for
     right-censored lower-bound counts (without ever forcing a stop at `m`!).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from document_ocr.synthesis.flow_v8.tree_codec import (
    decode_proportions_clr,
    encode_proportions_clr,
)


def interior_cuts_rel_to_widths(cuts_rel: Sequence[float]) -> np.ndarray:
    """Convert `K - 1` strictly increasing interior cuts in `(0, 1)` into `K` positive widths."""
    cuts = np.asarray(cuts_rel, dtype=np.float64)
    if cuts.ndim != 1:
        raise ValueError(f"Expected 1D interior cuts, got shape {cuts.shape}")
    if len(cuts) == 0:
        return np.array([1.0], dtype=np.float64)
    if not np.all(np.isfinite(cuts)):
        raise ValueError(f"Non-finite interior cuts: {cuts_rel}")
    if cuts[0] <= 0.0 or cuts[-1] >= 1.0 or np.any(np.diff(cuts) <= 0.0):
        raise ValueError(f"Interior cuts must be strictly increasing in (0, 1), got {cuts_rel}")
    edges = np.concatenate(([0.0], cuts, [1.0]))
    return np.diff(edges)


def widths_to_interior_cuts_rel(widths: Sequence[float]) -> np.ndarray:
    """Convert `K` positive widths summing to `1.0` into `K - 1` interior cuts in `(0, 1)`."""
    w = np.asarray(widths, dtype=np.float64)
    if w.ndim != 1 or len(w) == 0:
        raise ValueError(f"Expected non-empty 1D widths, got shape {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError(f"Column widths must be finite and strictly positive, got {widths}")
    w = w / float(w.sum())
    if len(w) == 1:
        return np.zeros((0,), dtype=np.float64)
    return np.cumsum(w)[:-1]


def encode_column_widths_clr(widths: Sequence[float]) -> np.ndarray:
    """Exact invertible centered log-ratio encoder for `K` positive column widths (zero floor!)."""
    return encode_proportions_clr(widths)


def decode_column_widths_clr(logits: np.ndarray) -> np.ndarray:
    """Exact inverse of `encode_column_widths_clr`: pure softmax over column widths."""
    return decode_proportions_clr(logits)


def decode_column_widths_clr_torch(
    logits: torch.Tensor,
    col_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched PyTorch exact masked softmax for variable-count `K` column widths.

    Args:
        logits: `[B, K_max]` float32 CLR logits for column widths.
        col_mask: `[B, K_max]` bool mask (`True` for active columns `0..K-1`).

    Returns:
        `(widths, interior_cuts_rel)` where `widths` sums to `1.0` over active columns and
        `interior_cuts_rel` holds cumulative sums `sum_{j<=k} widths[:, j]`.
    """
    if logits.shape != col_mask.shape or logits.ndim != 2:
        raise ValueError(
            f"Expected matching 2D [B, K_max] logits & mask, got {logits.shape} vs {col_mask.shape}"
        )
    dtype = logits.dtype
    has_any = col_mask.any(dim=-1, keepdim=True)
    # Guard all-False rows so softmax/backward never yields NaN.
    safe_mask = col_mask.clone()
    safe_mask[:, 0] = safe_mask[:, 0] | (~has_any.squeeze(-1))
    neg_inf = torch.finfo(dtype).min
    masked_logits = torch.where(safe_mask, logits, torch.full_like(logits, neg_inf))
    probs = torch.softmax(masked_logits, dim=-1)
    widths = torch.where(col_mask, probs, torch.zeros_like(probs))
    interior_cuts = torch.cumsum(widths, dim=-1)[:, :-1]
    return widths, interior_cuts


def absolute_starts_to_owner_relative(
    x_starts: Sequence[float],
    owner_x1: float,
    owner_x2: float,
) -> tuple[float, np.ndarray]:
    """Separate slot-0 text inset from `K - 1` interior cuts in `[0, 1]` owner-relative coords."""
    span = owner_x2 - owner_x1
    if span <= 1e-6:
        raise ValueError(f"Non-positive owner horizontal span: {owner_x1}..{owner_x2}")
    if not x_starts:
        raise ValueError("x_starts must contain at least slot 0")
    inset_rel = (float(x_starts[0]) - owner_x1) / span
    interior_rel = np.asarray(
        [(float(x) - owner_x1) / span for x in x_starts[1:]],
        dtype=np.float64,
    )
    return inset_rel, interior_rel


def owner_relative_to_absolute_cuts(
    interior_cuts_rel: Sequence[float],
    owner_x1: float,
    owner_x2: float,
) -> tuple[float, ...]:
    """Map owner-relative interior cuts in `(0, 1)` back to absolute normalized page x."""
    span = owner_x2 - owner_x1
    if span <= 1e-6:
        raise ValueError(f"Non-positive owner horizontal span: {owner_x1}..{owner_x2}")
    return tuple(owner_x1 + float(c) * span for c in interior_cuts_rel)


def interval_hinge_loss(
    pred_cuts_rel: torch.Tensor,
    interval_lo_rel: torch.Tensor,
    interval_hi_rel: torch.Tensor,
    interval_mask: torch.Tensor,
) -> torch.Tensor:
    """Zero-loss inside `[lo, hi]`, linear hinge outside, averaged strictly over masked gaps."""
    below = F.relu(interval_lo_rel - pred_cuts_rel)
    above = F.relu(pred_cuts_rel - interval_hi_rel)
    violation = below + above
    denom = interval_mask.to(pred_cuts_rel.dtype).sum().clamp(min=1.0)
    return (violation * interval_mask.to(pred_cuts_rel.dtype)).sum() / denom


def censored_count_nll(
    count_logits: torch.Tensor,
    exact_count: torch.Tensor,
    lower_bound_count: torch.Tensor,
) -> torch.Tensor:
    """Exact negative log-likelihood combining verified terminal counts and right-censored bounds.

    Args:
        count_logits: `[B, C]` logits over discrete counts `0..C-1` (`7` = `>=7`).
        exact_count: `[B]` int64 exact verified count in `0..C-1`, or `-1` if not exact.
        lower_bound_count: `[B]` int64 verified lower bound `m` (`count >= m`), or `-1` if none.

    Semantics:
        - When `exact_count[b] >= 0`: contributes `-log P(K == exact_count[b])`.
        - Else when `lower_bound_count[b] > 0`: contributes `-log P(K >= lower_bound_count[b])`
          computed stably via `logsumexp` over `{m, ..., C-1}` (NEVER forces a stop at `m`!).
        - Else: unobserved, zero loss and zero gradient!
    """
    if count_logits.ndim != 2:
        raise ValueError(f"Expected 2D count_logits [B, C], got {tuple(count_logits.shape)}")
    bsz, n_classes = count_logits.shape
    log_probs = F.log_softmax(count_logits, dim=-1)
    device = count_logits.device
    dtype = count_logits.dtype

    exact_mask = exact_count >= 0
    cens_mask = (~exact_mask) & (lower_bound_count > 0)

    losses = torch.zeros(bsz, device=device, dtype=dtype)
    if bool(exact_mask.any().item()):
        safe_exact = exact_count.clamp(min=0, max=n_classes - 1)
        exact_nll = -log_probs.gather(1, safe_exact.unsqueeze(1)).squeeze(1)
        losses = torch.where(exact_mask, exact_nll, losses)

    if bool(cens_mask.any().item()):
        class_idx = torch.arange(n_classes, device=device).unsqueeze(0)  # [1, C]
        safe_lb = lower_bound_count.clamp(min=0, max=n_classes - 1).unsqueeze(1)
        tail_mask = class_idx >= safe_lb  # Guaranteed >= 1 True per row because safe_lb <= C-1
        neg_inf = torch.finfo(dtype).min
        masked_lp = torch.where(tail_mask, log_probs, torch.full_like(log_probs, neg_inf))
        surv_log_p = torch.logsumexp(masked_lp, dim=-1)
        losses = torch.where(cens_mask, -surv_log_p, losses)

    active = exact_mask | cens_mask
    denom = active.to(dtype).sum().clamp(min=1.0)
    return (losses * active.to(dtype)).sum() / denom


def verify_table_roundtrip_single(
    cuts_rel: Sequence[float],
    *,
    atol: float = 1e-5,
) -> float:
    """Verify float32 roundtrip of `cuts_rel` through `encode_column_widths_clr` + torch decode."""
    widths = interior_cuts_rel_to_widths(cuts_rel)
    logits = encode_column_widths_clr(widths).astype(np.float32)
    k = len(widths)
    pred_w, pred_cuts = decode_column_widths_clr_torch(
        torch.from_numpy(logits).unsqueeze(0),
        torch.ones((1, k), dtype=torch.bool),
    )
    diff_w = float(np.max(np.abs(pred_w[0].numpy() - widths)))
    diff_c = float(np.max(np.abs(pred_cuts[0].numpy() - np.asarray(cuts_rel)))) if k > 1 else 0.0
    max_diff = max(diff_w, diff_c)
    if max_diff > atol:
        raise AssertionError(
            f"Table codec roundtrip drift {max_diff:.3e} exceeded tolerance {atol:.1e}"
        )
    return max_diff


__all__ = [
    "absolute_starts_to_owner_relative",
    "censored_count_nll",
    "decode_column_widths_clr",
    "decode_column_widths_clr_torch",
    "encode_column_widths_clr",
    "interior_cuts_rel_to_widths",
    "interval_hinge_loss",
    "owner_relative_to_absolute_cuts",
    "verify_table_roundtrip_single",
    "widths_to_interior_cuts_rel",
]
