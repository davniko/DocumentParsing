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


def table_path_bounds(
    *,
    col_mask: np.ndarray,
    cut_target: np.ndarray,
    cut_mask: np.ndarray,
    gap_lo: np.ndarray,
    gap_hi: np.ndarray,
    gap_mask: np.ndarray,
    inset: np.ndarray,
    inset_mask: np.ndarray,
) -> np.ndarray:
    """Pack feasible intervals for the training path, leaving observed labels intact.

    In shifted coordinates y[j] = cut[j] - (j+1)*eps, nondecreasing y gives
    strictly positive float32 widths. One unit of float32 precision at 1 is
    enough. A print-time width threshold here would discard real thin columns.
    Padded bounds are (1, 1) so they sort behind every active cut.
    """
    active = col_mask[:, 1:]
    if np.any(active & ~col_mask[:, :-1]):
        raise ValueError("Non-contiguous table columns")
    if np.any((cut_mask & gap_mask) | ((cut_mask | gap_mask) & ~active)):
        raise ValueError("Conflicting or inactive cut evidence")
    if np.any(inset_mask & (~col_mask[:, 0] | ~np.isfinite(inset) | (inset < 0))):
        raise ValueError("Invalid first column inset")
    if np.any(gap_mask & ((gap_lo < 0) | (gap_hi > 1) | (gap_hi <= gap_lo))):
        raise ValueError("Invalid heading interval")

    eps = np.finfo(np.float32).eps
    shift = np.arange(1, col_mask.shape[1], dtype=np.float32) * eps
    lo = np.where(cut_mask, cut_target, np.where(gap_mask, gap_lo, 0.0))
    hi = np.where(cut_mask, cut_target, np.where(gap_mask, gap_hi, 1.0))
    lo = np.maximum(0.0, lo - shift)
    lo[:, 0] = np.maximum(lo[:, 0], np.where(inset_mask, inset, 0.0))
    # Reserve one representable step for every column, including the last.
    ceiling = 1.0 - col_mask.sum(axis=1, keepdims=True).astype(np.float32) * eps
    hi = np.minimum(hi - shift, ceiling)
    lo = np.maximum.accumulate(np.where(active, lo, 1.0), axis=1)
    hi = np.minimum.accumulate(np.where(active, hi, 1.0)[:, ::-1], axis=1)[:, ::-1]
    invalid = ~np.isfinite(lo) | ~np.isfinite(hi) | (lo > hi)
    if np.any(invalid):
        row, slot = np.argwhere(invalid)[0]
        raise ValueError(f"No ordered table completion in row {row} at cut {slot + 1}")
    return np.stack((lo, hi), axis=1)


def sample_table_path_endpoint(
    bounds: torch.Tensor,
    col_mask: torch.Tensor,
    observed: torch.Tensor,
    clr_mask: torch.Tensor,
    inset_mask: torch.Tensor,
    *,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw a feasible latent endpoint for interpolation only, never for a hard label.

    Both interval endpoints are nondecreasing. Sorting independent draws
    therefore preserves each interval, including point observations. Without
    evidence this is the uniform-simplex construction up to float precision.
    With overlapping constraints this is a feasible proposal, not a posterior.
    """
    lo, hi = bounds.unbind(1)
    draws = torch.rand(col_mask.shape, device=lo.device, dtype=lo.dtype, generator=generator)
    shifted = torch.lerp(lo, hi, draws[:, 1:]).sort(dim=1).values
    shift = torch.arange(1, col_mask.shape[1], device=lo.device, dtype=lo.dtype)
    cuts = torch.where(col_mask[:, 1:], shifted + shift * torch.finfo(lo.dtype).eps, 1.0)
    widths = torch.diff(
        cuts, dim=1, prepend=torch.zeros_like(cuts[:, :1]), append=torch.ones_like(cuts[:, :1])
    )
    log_w = torch.where(col_mask, widths, 1.0).log()
    mean = log_w.sum(dim=1, keepdim=True) / col_mask.sum(dim=1, keepdim=True).clamp(min=1)
    clr = torch.where(col_mask, log_w - mean, 0.0)
    clr = torch.where(clr_mask, observed[:, :-1], clr)
    # Respect the sampler's inset range and the first cut on the same draw.
    sampled_inset = draws[:, 0] * cuts[:, 0].clamp(max=0.25)
    inset = torch.where(inset_mask, observed[:, -1], sampled_inset)
    return torch.cat((clr, torch.where(col_mask[:, 0], inset, 0.0).unsqueeze(1)), dim=1)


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
    violation = torch.where(interval_mask, below + above, 0.0)
    denom = interval_mask.to(pred_cuts_rel.dtype).sum().clamp(min=1.0)
    return violation.sum() / denom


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
    "sample_table_path_endpoint",
    "table_path_bounds",
    "verify_table_roundtrip_single",
    "widths_to_interior_cuts_rel",
]
