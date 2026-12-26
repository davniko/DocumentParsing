"""Stage 0C: Calibrated group-paired evaluator, Directed Contact F1 & PP-OCRv6 survival harness.

Fixes defect D7 permanently:
1. Within-fold group-stratified paired 18-D realism AUC: keeps paired real/synthetic rows in the
   SAME CV fold so identical datasets score `0.500 +/- 0.001` (fixing Flow V7's row-random
   leakage that scored identical copies at `0.129`!).
2. Directed Contact F1 stratified cleanly across `core`, `core_to_other`, `other_to_other`,
   and `overall` adjacency graphs.
3. Paired Common-Random-Number (CRN) control sensitivity helper.
4. Strict normalized value & caption survival scorer for local PP-OCRv6 digital + photocopy checks.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v8.renderer import ExpectedFieldTrace
from document_ocr.synthesis.flow_v8.schema import CORE_CONTACT_ROLES, BoxTuple

_ALNUM_RE = re.compile(r"[^A-Z0-9]+")


def normalize_ocr_token_string(text: str) -> str:
    """Strip punctuation/whitespace and uppercase for robust OCR value recovery comparison."""
    return _ALNUM_RE.sub("", text.upper())


def extract_18d_layout_features(
    boxes: Sequence[BoxTuple],
    borders: Sequence[tuple[bool | None, bool | None, bool | None, bool | None]] | None = None,
    aspect_ratio: float = 595.28 / 841.89,
) -> np.ndarray:
    """Extract canonical 18-D layout geometry & border statistics matching all prior audits."""
    n = len(boxes)
    if n == 0:
        return np.zeros((18,), dtype=np.float64)
    arr = np.asarray(boxes, dtype=np.float64)
    w = np.clip(arr[:, 2] - arr[:, 0], 1e-6, 1.0)
    h = np.clip(arr[:, 3] - arr[:, 1], 1e-6, 1.0)
    areas = w * h
    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    cy = 0.5 * (arr[:, 1] + arr[:, 3])

    fx1, fy1 = float(arr[:, 0].min()), float(arr[:, 1].min())
    fx2, fy2 = float(arr[:, 2].max()), float(arr[:, 3].max())
    frame_area = max(1e-6, (fx2 - fx1) * (fy2 - fy1))

    # Pairwise overlap & alignment summary
    overlaps = 0
    edge_align = 0
    pairs = max(1, n * (n - 1) // 2)
    for i in range(n):
        for j in range(i + 1, n):
            ox = min(arr[i, 2], arr[j, 2]) - max(arr[i, 0], arr[j, 0])
            oy = min(arr[i, 3], arr[j, 3]) - max(arr[i, 1], arr[j, 1])
            if ox > 0.005 and oy > 0.005:
                overlaps += 1
            if (
                abs(arr[i, 0] - arr[j, 0]) < 0.008
                or abs(arr[i, 2] - arr[j, 2]) < 0.008
                or abs(arr[i, 1] - arr[j, 1]) < 0.008
                or abs(arr[i, 3] - arr[j, 3]) < 0.008
            ):
                edge_align += 1

    if borders is not None and len(borders) == n:
        h_obs = [float(bool(b[s])) for b in borders for s in (1, 3) if b[s] is not None]
        v_obs = [float(bool(b[s])) for b in borders for s in (0, 2) if b[s] is not None]
        horiz_b = float(np.mean(h_obs)) if h_obs else 0.0
        vert_b = float(np.mean(v_obs)) if v_obs else 0.0
    else:
        horiz_b, vert_b = 0.0, 0.0

    return np.array(
        [
            float(n),
            float(aspect_ratio),
            fx1,
            fy1,
            fx2,
            fy2,
            float(areas.sum()),
            float(areas.sum() / frame_area),
            float(w.mean()),
            float(w.std()),
            float(h.mean()),
            float(h.std()),
            float(cx.std()),
            float(cy.std()),
            float(overlaps),
            float(edge_align / pairs),
            horiz_b,
            vert_b,
        ],
        dtype=np.float64,
    )


def extract_16d_geometry_features(
    boxes: Sequence[BoxTuple],
    aspect_ratio: float = 595.28 / 841.89,
) -> np.ndarray:
    """Extract pure 16-D layout geometry features (excludes partially-masked border flags)."""
    return extract_18d_layout_features(boxes, borders=None, aspect_ratio=aspect_ratio)[:16]


def _fit_predict_ridge_logistic(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    reg: float = 2.0,
    steps: int = 200,
    lr: float = 0.35,
) -> np.ndarray:
    """Zero-dependency deterministic L2-regularized logistic regression in float64."""
    mu = x_tr.mean(axis=0)
    sd = np.where(x_tr.std(axis=0) > 1e-8, x_tr.std(axis=0), 1.0)
    x_tr_n = (x_tr - mu) / sd
    x_va_n = (x_va - mu) / sd

    w = np.zeros(x_tr_n.shape[1], dtype=np.float64)
    b = 0.0
    n_tr = float(len(y_tr))
    for _ in range(steps):
        logits = np.clip(x_tr_n @ w + b, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        diff = p - y_tr
        gw = (x_tr_n.T @ diff) / n_tr + (reg / n_tr) * w
        gb = float(diff.mean())
        w -= lr * gw
        b -= lr * gb
    return 1.0 / (1.0 + np.exp(-np.clip(x_va_n @ w + b, -25.0, 25.0)))


def _exact_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC AUC with tie half-credit (identical scores => exact 0.500)."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = float(np.sum(pos[:, None] > neg[None, :])) + 0.5 * float(
        np.sum(pos[:, None] == neg[None, :])
    )
    return wins / float(len(pos) * len(neg))


def evaluate_group_paired_auc(
    real_feats: np.ndarray,
    real_groups: Sequence[str],
    synth_feats: np.ndarray,
    synth_groups: Sequence[str] | None = None,
    *,
    paired: bool = True,
    n_folds: int = 5,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Calibrated group-stratified (and paired-fold-preserving) 18-D logistic realism AUC.

    When `paired=True` (`len(real_feats) == len(synth_feats)`), row `i` of `real_feats` and
    row `i` of `synth_feats` ALWAYS share the same CV fold (`real_groups[i]`) - eliminating
    the within-pair negative-correlation artifact that scored identical arrays at `0.129` in V7.
    For identical real & synthetic arrays, this returns exact `0.500`.
    """
    real_x = np.asarray(real_feats, dtype=np.float64)
    synth_x = np.asarray(synth_feats, dtype=np.float64)
    if real_x.ndim != 2 or synth_x.ndim != 2 or real_x.shape[1] != synth_x.shape[1]:
        raise ValueError(f"Feature shape mismatch: {real_x.shape} vs {synth_x.shape}")
    if len(real_groups) != len(real_x):
        raise ValueError("real_groups length must match real_feats")

    rng = np.random.default_rng(seed)
    uniq_real_groups = sorted(set(real_groups))
    k_folds = min(n_folds, len(uniq_real_groups))
    if k_folds < 2:
        raise ValueError(f"Need >= 2 distinct real groups for CV, got {len(uniq_real_groups)}")

    perm_rg = list(rng.permutation(uniq_real_groups))
    r_group_to_fold = {g: i % k_folds for i, g in enumerate(perm_rg)}
    real_fold = np.array([r_group_to_fold[g] for g in real_groups], dtype=np.int64)

    if paired:
        if len(synth_x) != len(real_x):
            raise ValueError(
                f"paired=True requires equal counts, got {len(real_x)} vs {len(synth_x)}"
            )
        synth_fold = real_fold.copy()
    else:
        if synth_groups is not None and len(synth_groups) == len(synth_x):
            uniq_sg = sorted(set(synth_groups))
            perm_sg = list(rng.permutation(uniq_sg))
            s_group_to_fold = {g: i % k_folds for i, g in enumerate(perm_sg)}
            synth_fold = np.array([s_group_to_fold[g] for g in synth_groups], dtype=np.int64)
        else:
            synth_fold = rng.integers(0, k_folds, size=len(synth_x), dtype=np.int64)

    fold_aucs: list[float] = []
    oof_probs: list[float] = []
    oof_labels: list[int] = []

    for f in range(k_folds):
        r_tr = real_x[real_fold != f]
        s_tr = synth_x[synth_fold != f]
        r_va = real_x[real_fold == f]
        s_va = synth_x[synth_fold == f]
        if len(r_tr) == 0 or len(s_tr) == 0 or len(r_va) == 0 or len(s_va) == 0:
            continue

        x_tr = np.vstack([r_tr, s_tr])
        y_tr = np.concatenate(
            [np.zeros(len(r_tr), dtype=np.float64), np.ones(len(s_tr), dtype=np.float64)]
        )
        x_va = np.vstack([r_va, s_va])
        y_va = np.concatenate(
            [np.zeros(len(r_va), dtype=np.int64), np.ones(len(s_va), dtype=np.int64)]
        )

        probs = _fit_predict_ridge_logistic(x_tr, y_tr, x_va)
        fold_aucs.append(_exact_roc_auc(y_va, probs))
        oof_probs.extend(probs.tolist())
        oof_labels.extend(y_va.tolist())

    overall_auc = _exact_roc_auc(
        np.asarray(oof_labels, dtype=np.int64), np.asarray(oof_probs, dtype=np.float64)
    )
    return {
        "auc": round(overall_auc, 5),
        "fold_mean_auc": round(float(np.mean(fold_aucs)), 5),
        "fold_std_auc": round(float(np.std(fold_aucs)), 5),
        "n_folds": len(fold_aucs),
        "paired": paired,
        "n_real": len(real_x),
        "n_synth": len(synth_x),
    }


def _directed_contact_edges(
    boxes: Sequence[BoxTuple],
    roles: Sequence[str],
    *,
    tol: float = 0.025,
    min_shared_span: float = 0.015,
) -> set[tuple[str, str, str]]:
    """Extract directed `(role_a, relation, role_b)` adjacency contacts (`left_of`, `above`)."""
    edges: set[tuple[str, str, str]] = set()
    n = len(boxes)
    for i in range(n):
        ax1, ay1, ax2, ay2 = boxes[i]
        ra = roles[i]
        if ra == "[OCCUPIED_UNKNOWN]":
            continue
        for j in range(n):
            if i == j:
                continue
            bx1, by1, bx2, by2 = boxes[j]
            rb = roles[j]
            if rb == "[OCCUPIED_UNKNOWN]":
                continue
            # `i` immediately left of `j`
            shared_y = min(ay2, by2) - max(ay1, by1)
            if shared_y >= min_shared_span and -tol <= (bx1 - ax2) <= tol:
                edges.add((ra, "left_of", rb))
            # `i` immediately above `j`
            shared_x = min(ax2, bx2) - max(ax1, bx1)
            if shared_x >= min_shared_span and -tol <= (by1 - ay2) <= tol:
                edges.add((ra, "above", rb))
    return edges


def compute_directed_contact_f1(
    pred_boxes: Sequence[BoxTuple],
    pred_roles: Sequence[str],
    gt_boxes: Sequence[BoxTuple],
    gt_roles: Sequence[str],
    *,
    tol: float = 0.025,
) -> dict[str, float]:
    """Compute Directed Contact F1 across `core`, `core_to_other`, `other_to_other`, `overall`."""
    pred_e = _directed_contact_edges(pred_boxes, pred_roles, tol=tol)
    gt_e = _directed_contact_edges(gt_boxes, gt_roles, tol=tol)

    def _f1(p: set[tuple[str, str, str]], g: set[tuple[str, str, str]]) -> float:
        if not p and not g:
            return 1.0
        if not p or not g:
            return 0.0
        tp = len(p & g)
        return (2.0 * tp) / (len(p) + len(g))

    def _bucket(edge: tuple[str, str, str]) -> str:
        a_core = edge[0] in CORE_CONTACT_ROLES
        b_core = edge[2] in CORE_CONTACT_ROLES
        if a_core and b_core:
            return "core"
        if a_core or b_core:
            return "core_to_other"
        return "other_to_other"

    out = {"overall": _f1(pred_e, gt_e)}
    for name in ("core", "core_to_other", "other_to_other"):
        p_sub = {e for e in pred_e if _bucket(e) == name}
        g_sub = {e for e in gt_e if _bucket(e) == name}
        out[name] = _f1(p_sub, g_sub)
    return out


def summarize_paired_crn_control(
    metric_ctrl_a: Sequence[float],
    metric_ctrl_b: Sequence[float],
    *,
    expected_b_minus_a_positive: bool = True,
) -> dict[str, float]:
    """Summarize exact Common-Random-Number (CRN) paired control sensitivity."""
    a = np.asarray(metric_ctrl_a, dtype=np.float64)
    b = np.asarray(metric_ctrl_b, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError(f"Mismatched or empty CRN control arrays: {a.shape} vs {b.shape}")
    diff = b - a if expected_b_minus_a_positive else a - b
    return {
        "n_pairs": float(len(diff)),
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "mean_paired_delta": round(float((b - a).mean()), 5),
        "median_paired_delta": round(float(np.median(b - a)), 5),
        "pct_right_direction": round(float((diff > 1e-6).mean()), 5),
    }


@dataclass(frozen=True, slots=True)
class OcrSurvivalMetrics:
    """Aggregated PP-OCRv6 value & caption recovery metrics across a set of rendered pages."""

    ordinary_total: int
    ordinary_recovered: int
    bl_number_total: int
    bl_number_recovered: int
    equipment_id_total: int
    equipment_id_recovered: int
    caption_total: int
    caption_recovered: int
    per_role_recovery: dict[str, tuple[int, int]]

    @property
    def ordinary_rate(self) -> float:
        return self.ordinary_recovered / max(1, self.ordinary_total)

    @property
    def bl_number_rate(self) -> float:
        return self.bl_number_recovered / max(1, self.bl_number_total)

    @property
    def equipment_id_rate(self) -> float:
        return self.equipment_id_recovered / max(1, self.equipment_id_total)

    @property
    def caption_rate(self) -> float:
        return self.caption_recovered / max(1, self.caption_total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordinary_total": self.ordinary_total,
            "ordinary_recovered": self.ordinary_recovered,
            "ordinary_rate": round(self.ordinary_rate, 5),
            "bl_number_total": self.bl_number_total,
            "bl_number_recovered": self.bl_number_recovered,
            "bl_number_rate": round(self.bl_number_rate, 5),
            "equipment_id_total": self.equipment_id_total,
            "equipment_id_recovered": self.equipment_id_recovered,
            "equipment_id_rate": round(self.equipment_id_rate, 5),
            "caption_total": self.caption_total,
            "caption_recovered": self.caption_recovered,
            "caption_rate": round(self.caption_rate, 5),
            "per_role_recovery": {
                k: {"recovered": rec, "total": tot, "rate": round(rec / max(1, tot), 4)}
                for k, (rec, tot) in sorted(self.per_role_recovery.items())
            },
        }


def score_ocr_survival_against_traces(
    page_ocr_texts: Sequence[str],
    page_traces: Sequence[Sequence[ExpectedFieldTrace]],
) -> OcrSurvivalMetrics:
    """Score exact normalized token recovery against PP-OCRv6 page transcripts."""
    if len(page_ocr_texts) != len(page_traces):
        raise ValueError("page_ocr_texts and page_traces must have equal length")

    ord_tot = ord_rec = 0
    bl_tot = bl_rec = 0
    eq_tot = eq_rec = 0
    cap_tot = cap_rec = 0
    by_role: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for raw_transcript, traces in zip(page_ocr_texts, page_traces, strict=True):
        norm_page = normalize_ocr_token_string(raw_transcript)
        for tr in traces:
            if tr.expected_caption:
                cap_tot += 1
                norm_cap = normalize_ocr_token_string(tr.expected_caption)
                if norm_cap and norm_cap in norm_page:
                    cap_rec += 1

            if tr.expected_value is None:
                continue

            # Refused cells (empty `rendered_lines`) always score as misses.
            if not tr.rendered_lines:
                full_hit = False
                eq_hit = False
            else:
                # Check every wrapped rendered line so multi-column reading order does not
                # falsely penalize legitimately wrapped descriptions or weights.
                norm_lines = [
                    normalize_ocr_token_string(ln) for ln in tr.rendered_lines if ln.strip()
                ]
                norm_lines = [nl for nl in norm_lines if nl]
                full_hit = bool(norm_lines) and all(nl in norm_page for nl in norm_lines)
                eq_hit = bool(norm_lines) and (norm_lines[0] in norm_page)

            if tr.is_bl_number:
                bl_tot += 1
                if full_hit:
                    bl_rec += 1
            elif tr.is_equipment_id:
                eq_tot += 1
                if eq_hit:
                    eq_rec += 1
            else:
                ord_tot += 1
                if full_hit:
                    ord_rec += 1

            by_role[tr.role][1] += 1
            if full_hit:
                by_role[tr.role][0] += 1

    return OcrSurvivalMetrics(
        ordinary_total=ord_tot,
        ordinary_recovered=ord_rec,
        bl_number_total=bl_tot,
        bl_number_recovered=bl_rec,
        equipment_id_total=eq_tot,
        equipment_id_recovered=eq_rec,
        caption_total=cap_tot,
        caption_recovered=cap_rec,
        per_role_recovery={k: (v[0], v[1]) for k, v in by_role.items()},
    )


__all__ = [
    "OcrSurvivalMetrics",
    "compute_directed_contact_f1",
    "evaluate_group_paired_auc",
    "extract_16d_geometry_features",
    "extract_18d_layout_features",
    "normalize_ocr_token_string",
    "score_ocr_survival_against_traces",
    "summarize_paired_crn_control",
]
