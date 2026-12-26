"""Gates 1-4 Quantitative Evaluation Suite & 20-Form Blank + Fair-Clerked Visual Gallery.

Evaluates any saved `RoleConditionedFlowV7DiT` checkpoint without modifying training data:
- Gate 1: Raw first-draw physical validity & held-out accuracy (supplied-role val + donor-free).
- Gate 2: Paired same-noise control obedience (`form_style` and `has_freight_table` shifts).
- Gate 3: Distributional layout realism (quantiles + 2-sample structural AUC) & Fair-Clerking fit.
- Gate 4: Anti-memorization (Hungarian nearest-neighbor IoU vs train compared to real val-vs-train)
          and intra-blueprint generative diversity.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from document_ocr.synthesis.flow_v7.blueprint import (
    ALL_ARCHETYPES,
    RoleSetBlueprintSampler,
    blueprints_to_conditioning_tensors,
)
from document_ocr.synthesis.flow_v7.dataset import collate_flow_v7_pages
from document_ocr.synthesis.flow_v7.model import (
    RoleConditionedFlowV7DiT,
    sample_flow_v7_heun,
)
from document_ocr.synthesis.flow_v7.render_bridge import (
    ClerkRenderReport,
    blank_form_to_vector_page,
    render_form_triptych_png,
)
from document_ocr.synthesis.flow_v7.schema import (
    CAPTION_PLACEMENTS,
    CORE_COVER_ROLES,
    FORM_STYLE_TO_ID,
    KIND_TO_ID,
    ORIENTATIONS,
    SEMANTIC_ROLES,
    STATIC_CHROME_KINDS,
    STATIC_LINE_BUCKETS,
    TABLE_SLOTS,
    FlowV7Page,
    GeneratedBlankForm,
    decode_aspect_ratio,
    decode_caption_h,
)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, ua + ub - inter)


def _dominant_relation(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> str:
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    dx, dy = bcx - acx, bcy - acy
    if abs(dx) >= abs(dy):
        return "right" if dx >= 0.0 else "left"
    return "below" if dy >= 0.0 else "above"


def _shared_wall_consistency(form: GeneratedBlankForm, tol: float = 0.015) -> float | None:
    """Measure agreement on drawn/open state across adjacent touching region walls."""
    agree = 0
    total = 0
    regs = form.regions
    for i in range(len(regs)):
        ax1, ay1, ax2, ay2 = regs[i].box
        al, at, ar, ab = regs[i].border_present
        for j in range(i + 1, len(regs)):
            bx1, by1, bx2, by2 = regs[j].box
            bl, bt, br, bb = regs[j].border_present
            # Vertical shared wall (A right touches B left, overlapping vertically)
            v_ov = min(ay2, by2) - max(ay1, by1)
            if v_ov > 0.015:
                if abs(ax2 - bx1) <= tol:
                    total += 1
                    agree += int(ar == bl)
                elif abs(bx2 - ax1) <= tol:
                    total += 1
                    agree += int(al == br)
            # Horizontal shared wall (A bottom touches B top, overlapping horizontally)
            h_ov = min(ax2, bx2) - max(ax1, bx1)
            if h_ov > 0.015:
                if abs(ay2 - by1) <= tol:
                    total += 1
                    agree += int(ab == bt)
                elif abs(by2 - ay1) <= tol:
                    total += 1
                    agree += int(at == bb)
    return (agree / total) if total > 0 else None


def _role_matched_set_iou(
    boxes_a: list[tuple[str, tuple[float, float, float, float]]],
    boxes_b: list[tuple[str, tuple[float, float, float, float]]],
) -> float:
    """Compute Hungarian role-matched set IoU normalized by `max(|A|, |B|)`."""
    if not boxes_a or not boxes_b:
        return 0.0
    by_role_a: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    by_role_b: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r, bx in boxes_a:
        by_role_a[r].append(bx)
    for r, bx in boxes_b:
        by_role_b[r].append(bx)

    matched_iou_sum = 0.0
    for role in set(by_role_a) & set(by_role_b):
        la, lb = by_role_a[role], by_role_b[role]
        cost = np.zeros((len(la), len(lb)), dtype=np.float64)
        for i, ba in enumerate(la):
            for j, bb in enumerate(lb):
                cost[i, j] = -_box_iou(ba, bb)
        ri, ci = linear_sum_assignment(cost)
        matched_iou_sum += float(-cost[ri, ci].sum())
    return matched_iou_sum / float(max(len(boxes_a), len(boxes_b)))


def _layout_feature_vector(
    boxes: list[tuple[float, float, float, float]],
    aspect: float,
) -> np.ndarray:
    """Pure 18-D structural layout summary vector (zero private text!) for Gate 3 realism AUC."""
    if not boxes:
        return np.zeros(18, dtype=np.float64)
    arr = np.asarray(boxes, dtype=np.float64)
    ws = np.clip(arr[:, 2] - arr[:, 0], 0.0, 1.0)
    hs = np.clip(arr[:, 3] - arr[:, 1], 0.0, 1.0)
    xc = 0.5 * (arr[:, 0] + arr[:, 2])
    yc = 0.5 * (arr[:, 1] + arr[:, 3])
    areas = ws * hs

    # Grid alignment snap ratio: fraction of x1/y1 edges within 0.008 of another box edge
    x_edges = np.concatenate([arr[:, 0], arr[:, 2]])
    y_edges = np.concatenate([arr[:, 1], arr[:, 3]])
    x_snap = float(np.mean(np.sum(np.abs(x_edges[:, None] - x_edges[None, :]) < 0.008, axis=1) > 2))
    y_snap = float(np.mean(np.sum(np.abs(y_edges[:, None] - y_edges[None, :]) < 0.008, axis=1) > 2))

    return np.array(
        [
            float(len(boxes)) / 30.0,
            float(aspect),
            float(np.sum(areas)),
            float(np.mean(ws)),
            float(np.std(ws)),
            float(np.quantile(ws, 0.25)),
            float(np.quantile(ws, 0.75)),
            float(np.mean(hs)),
            float(np.std(hs)),
            float(np.quantile(hs, 0.25)),
            float(np.quantile(hs, 0.75)),
            float(np.mean(xc)),
            float(np.mean(yc)),
            float(np.min(arr[:, 0])),
            float(np.max(arr[:, 2])),
            float(np.max(arr[:, 3]) - np.min(arr[:, 1])),
            x_snap,
            y_snap,
        ],
        dtype=np.float64,
    )


def _two_sample_logistic_auc(
    x_real: np.ndarray,
    x_gen: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 7201,
) -> float | None:
    """5-fold ridge logistic regression 2-sample structural AUC (NumPy-only, zero external deps)."""
    if len(x_real) < 6 or len(x_gen) < 6:
        return None
    x = np.vstack([x_real, x_gen])
    y = np.concatenate(
        [np.ones(len(x_real), dtype=np.float64), np.zeros(len(x_gen), dtype=np.float64)]
    )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]

    oof = np.zeros(len(y), dtype=np.float64)
    folds = np.array_split(np.arange(len(y)), min(n_folds, len(x_real), len(x_gen)))
    for val_idx in folds:
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_idx] = False
        x_tr, y_tr = x[tr_mask], y[tr_mask]
        x_va = x[val_idx]
        mu = x_tr.mean(axis=0)
        sd = x_tr.std(axis=0) + 1e-6
        x_tr_n = (x_tr - mu) / sd
        x_va_n = (x_va - mu) / sd

        # L2-regularized Newton / GD logistic regression
        w = np.zeros(x_tr_n.shape[1], dtype=np.float64)
        b = 0.0
        reg = 1.0
        for _ in range(120):
            logits = np.clip(x_tr_n @ w + b, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            diff = p - y_tr
            gw = (x_tr_n.T @ diff) / len(y_tr) + (reg / len(y_tr)) * w
            gb = float(np.mean(diff))
            w -= 0.4 * gw
            b -= 0.4 * gb
        oof[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(x_va_n @ w + b, -20.0, 20.0)))

    # Mann-Whitney U exact ROC AUC
    pos = oof[y == 1.0]
    neg = oof[y == 0.0]
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(wins / max(1, len(pos) * len(neg)))


@torch.no_grad()
def _evaluate_gate1_heldout(
    model: RoleConditionedFlowV7DiT,
    val_pages: list[FlowV7Page],
    *,
    device: torch.device,
    batch_size: int,
    steps: int,
    seed: int,
) -> tuple[dict[str, Any], list[tuple[FlowV7Page, GeneratedBlankForm]]]:
    """Gate 1A: Supplied-role held-out unseen `development` val placement & attribute fidelity."""
    pairs: list[tuple[FlowV7Page, GeneratedBlankForm]] = []
    for start in range(0, len(val_pages), batch_size):
        chunk = val_pages[start : start + batch_size]
        batch = collate_flow_v7_pages(chunk).to(device)
        forms = sample_flow_v7_heun(
            model,
            role_ids=batch.role_ids,
            role_family_ids=batch.role_family_ids,
            kind_ids=batch.kind_ids,
            role_mult=batch.role_mult,
            active_mask=batch.active_mask,
            page_role_ids=batch.page_role_ids,
            form_style_ids=batch.form_style_ids,
            has_freight_ctrl_ids=batch.has_freight_ctrl_ids,
            steps=steps,
            seed=seed + start,
            form_id_prefix=f"val_{start:03d}",
        )
        pairs.extend(zip(chunk, forms, strict=True))

    valid_rate = float(np.mean([f.raw_valid for _, f in pairs]))
    mean_ov_pairs = float(np.mean([f.raw_overlap_pairs for _, f in pairs]))
    p95_max_ov = float(np.quantile([f.raw_max_overlap_frac for _, f in pairs], 0.95))
    oob_rate = float(np.mean([f.raw_out_of_bounds_count > 0 for _, f in pairs]))

    all_ious: list[float] = []
    core_ious: list[float] = []
    order_hits = 0
    order_total = 0
    asp_errs: list[float] = []
    wall_scores: list[float] = []

    b_tp = b_fp = b_tn = b_fn = 0
    ch_ok = ch_tot = 0
    pl_ok = pl_tot = 0
    lb_ok = lb_tot = 0
    or_ok = or_tot = 0
    caph_errs: list[float] = []

    tab_stats: dict[str, dict[str, Any]] = {
        "cargo": {"tp": 0, "fp": 0, "fn": 0, "x_errs": []},
        "freight": {"tp": 0, "fp": 0, "fn": 0, "x_errs": []},
    }

    for page, form in pairs:
        if page.aspect_mask:
            asp_errs.append(abs(form.aspect_ratio - decode_aspect_ratio(page.aspect_norm)))
        ws = _shared_wall_consistency(form)
        if ws is not None:
            wall_scores.append(ws)

        for gt_r, pr_r in zip(page.regions, form.regions, strict=True):
            if all(gt_r.box_mask):
                iou = _box_iou(gt_r.box, pr_r.box)
                all_ious.append(iou)
                if gt_r.role_id > 0 and SEMANTIC_ROLES[gt_r.role_id - 1] in CORE_COVER_ROLES:
                    core_ious.append(iou)
            for s in range(4):
                if gt_r.border_mask[s]:
                    gt_b = gt_r.border_present[s] >= 0.5
                    pr_b = pr_r.border_present[s]
                    if gt_b and pr_b:
                        b_tp += 1
                    elif not gt_b and pr_b:
                        b_fp += 1
                    elif not gt_b and not pr_b:
                        b_tn += 1
                    else:
                        b_fn += 1
            if gt_r.chrome_mask:
                ch_tot += 1
                ch_ok += int(pr_r.static_chrome_kind == STATIC_CHROME_KINDS[gt_r.chrome_id])
            if gt_r.placement_mask:
                pl_tot += 1
                pl_ok += int(pr_r.caption_placement == CAPTION_PLACEMENTS[gt_r.placement_id])
            if gt_r.line_bucket_mask:
                lb_tot += 1
                lb_ok += int(pr_r.n_static_lines_bucket == STATIC_LINE_BUCKETS[gt_r.line_bucket_id])
            if gt_r.orientation_mask:
                or_tot += 1
                or_ok += int(pr_r.orientation == ORIENTATIONS[gt_r.orientation_id])
            if gt_r.caption_h_mask:
                caph_errs.append(abs(pr_r.caption_h_norm - decode_caption_h(gt_r.caption_h_scaled)))

        for i, j in page.disjoint_pairs:
            order_total += 1
            if _dominant_relation(page.regions[i].box, page.regions[j].box) == _dominant_relation(
                form.regions[i].box, form.regions[j].box
            ):
                order_hits += 1

        for tname, gt_trk, pr_trk in (
            ("cargo", page.cargo_track, form.cargo_track),
            ("freight", page.freight_track, form.freight_track),
        ):
            st = tab_stats[tname]
            n_pred = len(pr_trk.x_starts)
            for s in range(TABLE_SLOTS):
                if gt_trk.used_mask[s]:
                    gt_u = gt_trk.used[s] >= 0.5
                    pr_u = s < n_pred
                    if gt_u and pr_u:
                        st["tp"] += 1
                    elif not gt_u and pr_u:
                        st["fp"] += 1
                    elif gt_u and not pr_u:
                        st["fn"] += 1
                if gt_trk.x_start_mask[s] and s < n_pred:
                    st["x_errs"].append(abs(pr_trk.x_starts[s] - gt_trk.x_start[s]))

    b_tot = b_tp + b_fp + b_tn + b_fn
    f1_pos = (2.0 * b_tp) / max(1, 2 * b_tp + b_fp + b_fn)
    f1_neg = (2.0 * b_tn) / max(1, 2 * b_tn + b_fp + b_fn)

    metrics: dict[str, Any] = {
        "n_val_pages": len(pairs),
        "raw_valid_rate": round(valid_rate, 4),
        "mean_overlap_pairs": round(mean_ov_pairs, 4),
        "p95_max_overlap_frac": round(p95_max_ov, 4),
        "oob_rate": round(oob_rate, 4),
        "mean_box_iou": round(float(np.mean(all_ious)) if all_ious else 0.0, 4),
        "core3_box_iou": round(float(np.mean(core_ious)) if core_ious else 0.0, 4),
        "pairwise_order_acc": round(order_hits / max(1, order_total), 4),
        "aspect_mae": round(float(np.mean(asp_errs)) if asp_errs else 0.0, 4),
        "shared_wall_consistency": round(float(np.mean(wall_scores)) if wall_scores else 0.0, 4),
    }
    if model.config.mode == "full_v2":
        metrics.update(
            {
                "border_acc": round((b_tp + b_tn) / max(1, b_tot), 4),
                "border_macro_f1": round(0.5 * (f1_pos + f1_neg), 4),
                "chrome_acc": round(ch_ok / max(1, ch_tot), 4),
                "placement_acc": round(pl_ok / max(1, pl_tot), 4),
                "line_bucket_acc": round(lb_ok / max(1, lb_tot), 4),
                "orientation_acc": round(or_ok / max(1, or_tot), 4),
                "caption_h_mae": round(float(np.mean(caph_errs)) if caph_errs else 0.0, 5),
            }
        )
        for tname in ("cargo", "freight"):
            st = tab_stats[tname]
            f1_t = (2.0 * st["tp"]) / max(1, 2 * st["tp"] + st["fp"] + st["fn"])
            metrics[f"{tname}_used_f1"] = round(f1_t, 4)
            metrics[f"{tname}_x_mae"] = round(
                float(np.mean(st["x_errs"])) if st["x_errs"] else 0.0, 4
            )
    return metrics, pairs


@torch.no_grad()
def _evaluate_gate2_control_obedience(
    model: RoleConditionedFlowV7DiT,
    sampler: RoleSetBlueprintSampler,
    *,
    device: torch.device,
    n_pairs: int = 16,
    steps: int = 30,
    seed: int = 7301,
) -> dict[str, float]:
    """Gate 2: Paired same-noise interventions on `form_style` and `has_freight_table`."""
    rng = np.random.default_rng(seed)
    bps = [
        sampler.sample_one("cover_full_ruled_freight", rng=rng, blueprint_id=f"ctrl_{k:02d}")
        for k in range(n_pairs)
    ]
    cond = blueprints_to_conditioning_tensors(bps, device=device)
    bsz, max_m = cond["active_mask"].shape
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    shared_noise = {
        "box": torch.randn((bsz, max_m, 4), device=device, generator=gen),
        "aspect": torch.randn((bsz, 1), device=device, generator=gen),
        "cap_h": torch.randn((bsz, max_m), device=device, generator=gen),
        "table_x": torch.randn((bsz, 2, TABLE_SLOTS), device=device, generator=gen),
    }

    # 1. Form style toggle: full_ruled vs semi_ruled_horiz (same noise, same roles!)
    fs_full = torch.full((bsz,), FORM_STYLE_TO_ID["full_ruled"], dtype=torch.long, device=device)
    fs_semi = torch.full(
        (bsz,), FORM_STYLE_TO_ID["semi_ruled_horiz"], dtype=torch.long, device=device
    )
    forms_full = sample_flow_v7_heun(
        model,
        **{**cond, "form_style_ids": fs_full},
        steps=steps,
        init_noise=shared_noise,
        form_id_prefix="g2_full",
    )
    forms_semi = sample_flow_v7_heun(
        model,
        **{**cond, "form_style_ids": fs_semi},
        steps=steps,
        init_noise=shared_noise,
        form_id_prefix="g2_semi",
    )

    def _mean_vh_probs(forms: list[GeneratedBlankForm]) -> tuple[float, float]:
        v_p, h_p = [], []
        for f in forms:
            for r in f.regions:
                # border_probs order: (left, top, right, bottom)
                v_p.extend([r.border_probs[0], r.border_probs[2]])
                h_p.extend([r.border_probs[1], r.border_probs[3]])
        return float(np.mean(v_p)), float(np.mean(h_p))

    v_full, h_full = _mean_vh_probs(forms_full)
    v_semi, h_semi = _mean_vh_probs(forms_semi)

    # 2. Freight toggle: has_freight_table True (2) vs False (1) (same noise!)
    # Do not simultaneously supply the answer through a fixed local grid kind.
    kind_ids = cond["kind_ids"]
    freight_cond = {
        **cond,
        "kind_ids": kind_ids.masked_fill(kind_ids == KIND_TO_ID["freight_table"], 0),
    }
    fc_yes = torch.full((bsz,), 2, dtype=torch.long, device=device)
    fc_no = torch.full((bsz,), 1, dtype=torch.long, device=device)
    forms_fy = sample_flow_v7_heun(
        model,
        **{**freight_cond, "has_freight_ctrl_ids": fc_yes},
        steps=steps,
        init_noise=shared_noise,
        form_id_prefix="g2_fyes",
    )
    forms_fn = sample_flow_v7_heun(
        model,
        **{**freight_cond, "has_freight_ctrl_ids": fc_no},
        steps=steps,
        init_noise=shared_noise,
        form_id_prefix="g2_fno",
    )
    cols_yes = float(np.mean([len(f.freight_track.x_starts) for f in forms_fy]))
    cols_no = float(np.mean([len(f.freight_track.x_starts) for f in forms_fn]))

    return {
        "n_paired_blueprints": float(n_pairs),
        "full_ruled_vert_border_prob": round(v_full, 4),
        "semi_ruled_vert_border_prob": round(v_semi, 4),
        "delta_vert_border_full_minus_semi": round(v_full - v_semi, 4),
        "full_ruled_horiz_border_prob": round(h_full, 4),
        "semi_ruled_horiz_border_prob": round(h_semi, 4),
        "freight_true_mean_cols": round(cols_yes, 4),
        "freight_false_mean_cols": round(cols_no, 4),
        "delta_freight_cols_true_minus_false": round(cols_yes - cols_no, 4),
    }


def _evaluate_gate4_memorization_and_diversity(
    model: RoleConditionedFlowV7DiT,
    donor_free_covers: list[GeneratedBlankForm],
    train_pages: list[FlowV7Page],
    val_pages: list[FlowV7Page],
    sampler: RoleSetBlueprintSampler,
    *,
    device: torch.device,
    steps: int,
    seed: int,
) -> dict[str, Any]:
    """Gate 4: Nearest-neighbor IoU vs training covers + intra-blueprint multi-seed diversity."""

    def _page_role_boxes(page: FlowV7Page) -> list[tuple[str, tuple[float, float, float, float]]]:
        return [
            (SEMANTIC_ROLES[r.role_id - 1], r.box)
            for r in page.regions
            if r.role_id > 0 and all(r.box_mask)
        ]

    train_cover_sets = [
        _page_role_boxes(p) for p in train_pages if p.logical_index == 0 and p.n_typed_boxed >= 8
    ]
    val_cover_sets = [
        _page_role_boxes(p) for p in val_pages if p.logical_index == 0 and p.n_typed_boxed >= 8
    ]
    gen_cover_sets = [[(r.semantic_role, r.box) for r in f.regions] for f in donor_free_covers]

    def _nn_ious(
        queries: list[list[tuple[str, tuple[float, float, float, float]]]],
        bank: list[list[tuple[str, tuple[float, float, float, float]]]],
    ) -> list[float]:
        if not queries or not bank:
            return []
        out = []
        for q in queries:
            best = max(_role_matched_set_iou(q, b) for b in bank)
            out.append(best)
        return out

    # Cap bank to 400 diverse covers (group-stratified) for fast O(1s) evaluation
    bank_subset = train_cover_sets[:400]
    gen_nn = _nn_ious(gen_cover_sets, bank_subset)
    val_nn = _nn_ious(val_cover_sets[:40], bank_subset)

    # Multi-seed intra-blueprint diversity (6 seeds on 4 distinct cover blueprints)
    rng = np.random.default_rng(seed)
    div_bps = [
        sampler.sample_one("cover_full_ruled_freight", rng=rng, blueprint_id=f"div_{k}")
        for k in range(4)
    ]
    div_cond = blueprints_to_conditioning_tensors(div_bps, device=device)
    draws_per_bp: list[list[list[tuple[str, tuple[float, float, float, float]]]]] = [
        [] for _ in div_bps
    ]
    for s_idx in range(6):
        forms = sample_flow_v7_heun(
            model,
            **div_cond,
            steps=min(25, steps),
            seed=seed + 100 * s_idx,
            form_id_prefix=f"div_s{s_idx}",
        )
        for bi, f in enumerate(forms):
            draws_per_bp[bi].append([(r.semantic_role, r.box) for r in f.regions])

    pair_ious: list[float] = []
    for draws in draws_per_bp:
        for i in range(len(draws)):
            for j in range(i + 1, len(draws)):
                pair_ious.append(_role_matched_set_iou(draws[i], draws[j]))

    return {
        "n_gen_covers_checked": len(gen_nn),
        "n_val_covers_baseline": len(val_nn),
        "gen_to_train_nn_iou_median": round(float(np.median(gen_nn)) if gen_nn else 0.0, 4),
        "gen_to_train_nn_iou_p95": round(float(np.quantile(gen_nn, 0.95)) if gen_nn else 0.0, 4),
        "gen_to_train_frac_gt_085": round(
            float(np.mean([v > 0.85 for v in gen_nn])) if gen_nn else 0.0, 4
        ),
        "real_val_to_train_nn_iou_median": round(float(np.median(val_nn)) if val_nn else 0.0, 4),
        "real_val_to_train_nn_iou_p95": round(
            float(np.quantile(val_nn, 0.95)) if val_nn else 0.0, 4
        ),
        "same_blueprint_pairwise_iou_mean": round(
            float(np.mean(pair_ious)) if pair_ious else 0.0, 4
        ),
    }


@torch.no_grad()
def evaluate_flow_v7_checkpoint(
    model: RoleConditionedFlowV7DiT,
    train_pages: list[FlowV7Page],
    val_pages: list[FlowV7Page],
    output_dir: Path,
    *,
    device: torch.device,
    n_donor_free: int = 40,
    n_gallery: int = 20,
    steps: int | None = None,
    seed: int = 7501,
    render_gallery: bool = True,
) -> dict[str, Any]:
    """Run Gates 1-4 validation suite and generate the 20-form triptych inspection gallery."""
    model.eval()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ode_steps = int(steps if steps is not None else model.config.ode_steps)

    sampler = RoleSetBlueprintSampler(train_pages)

    # Gate 1A: Held-out unseen development val fold
    gate1a, val_pairs = _evaluate_gate1_heldout(
        model,
        val_pages,
        device=device,
        batch_size=model.config.batch_size,
        steps=ode_steps,
        seed=seed,
    )

    # Gate 1B: Donor-free Stage-1 Blueprint suite across all 5 archetypes
    blueprints = sampler.sample_stratified_suite(n_total=n_donor_free, seed=seed + 31)
    df_forms: list[GeneratedBlankForm] = []
    bs = model.config.batch_size
    for start in range(0, len(blueprints), bs):
        chunk_bp = blueprints[start : start + bs]
        cond = blueprints_to_conditioning_tensors(chunk_bp, device=device)
        batch_forms = sample_flow_v7_heun(
            model,
            **cond,
            steps=ode_steps,
            seed=seed + 100 + start,
            form_id_prefix=f"df_{start:03d}",
        )
        for bp, f in zip(chunk_bp, batch_forms, strict=True):
            df_forms.append(
                GeneratedBlankForm(
                    form_id=bp.blueprint_id,
                    aspect_ratio=f.aspect_ratio,
                    page_role=f.page_role,
                    form_style=f.form_style,
                    has_freight_table=f.has_freight_table,
                    regions=f.regions,
                    cargo_track=f.cargo_track,
                    freight_track=f.freight_track,
                    raw_valid=f.raw_valid,
                    raw_overlap_pairs=f.raw_overlap_pairs,
                    raw_max_overlap_frac=f.raw_max_overlap_frac,
                    raw_out_of_bounds_count=f.raw_out_of_bounds_count,
                )
            )

    by_arch: dict[str, list[GeneratedBlankForm]] = {a: [] for a in ALL_ARCHETYPES}
    for bp, f in zip(blueprints, df_forms, strict=True):
        by_arch[bp.archetype].append(f)

    gate1b = {
        "n_donor_free_forms": len(df_forms),
        "raw_valid_rate": round(float(np.mean([f.raw_valid for f in df_forms])), 4),
        "mean_overlap_pairs": round(float(np.mean([f.raw_overlap_pairs for f in df_forms])), 4),
        "oob_rate": round(float(np.mean([f.raw_out_of_bounds_count > 0 for f in df_forms])), 4),
        "per_archetype_raw_valid": {
            a: round(float(np.mean([f.raw_valid for f in flist])), 4) if flist else None
            for a, flist in by_arch.items()
        },
        "blueprint_train_pool_sizes": sampler.pool_sizes,
    }

    # Gate 2: Control obedience
    gate2 = _evaluate_gate2_control_obedience(
        model, sampler, device=device, n_pairs=16, steps=min(30, ode_steps), seed=seed + 200
    )

    # Gate 3: Distributional structural realism (donor-free AND apples-to-apples matched-mask val)
    val_cover_pairs = [
        (p, f) for p, f in val_pairs if p.logical_index == 0 and p.n_fully_boxed >= 8
    ]
    real_cover_feats = np.array(
        [
            _layout_feature_vector(
                [r.box for r in p.regions if all(r.box_mask)],
                decode_aspect_ratio(p.aspect_norm) if p.aspect_mask else 0.7071,
            )
            for p, _ in val_cover_pairs
        ],
        dtype=np.float64,
    )
    matched_pred_feats = np.array(
        [
            _layout_feature_vector(
                [pr.box for gt, pr in zip(p.regions, f.regions, strict=True) if all(gt.box_mask)],
                f.aspect_ratio,
            )
            for p, f in val_cover_pairs
        ],
        dtype=np.float64,
    )
    df_covers = [f for f in df_forms if f.page_role == "cover_bl"]
    gen_cover_feats = np.array(
        [_layout_feature_vector([r.box for r in f.regions], f.aspect_ratio) for f in df_covers],
        dtype=np.float64,
    )
    struct_auc = (
        _two_sample_logistic_auc(real_cover_feats, gen_cover_feats, seed=seed + 300)
        if len(real_cover_feats) >= 6 and len(gen_cover_feats) >= 6
        else None
    )
    matched_auc = (
        _two_sample_logistic_auc(real_cover_feats, matched_pred_feats, seed=seed + 300)
        if len(real_cover_feats) >= 6 and len(matched_pred_feats) >= 6
        else None
    )

    # Fair-Clerking usability pass over ALL donor-free forms
    clerk_reports: list[ClerkRenderReport] = []
    for idx, f in enumerate(df_forms):
        _, rep = blank_form_to_vector_page(
            f, seed=seed + idx, include_clerk_entries=True, clerk_scenario_idx=idx
        )
        clerk_reports.append(rep)

    fit_rates = [
        r.fillable_regions_populated / max(1, r.fillable_regions_total)
        for r in clerk_reports
        if r.fillable_regions_total > 0
    ]
    cover_reports = [
        r for f, r in zip(df_forms, clerk_reports, strict=True) if f.page_role == "cover_bl"
    ]
    freight_reports = [r for r in cover_reports if r.freight_grid_requested]
    gate3 = {
        "structural_2sample_auc_real_vs_gen_covers": round(struct_auc, 4)
        if struct_auc is not None
        else None,
        "structural_2sample_auc_matched_heldout": round(matched_auc, 4)
        if matched_auc is not None
        else None,
        "real_val_mean_x_snap": round(float(real_cover_feats[:, 16].mean()), 4)
        if len(real_cover_feats)
        else None,
        "gen_df_mean_x_snap": round(float(gen_cover_feats[:, 16].mean()), 4)
        if len(gen_cover_feats)
        else None,
        "matched_pred_mean_x_snap": round(float(matched_pred_feats[:, 16].mean()), 4)
        if len(matched_pred_feats)
        else None,
        "real_val_mean_y_snap": round(float(real_cover_feats[:, 17].mean()), 4)
        if len(real_cover_feats)
        else None,
        "gen_df_mean_y_snap": round(float(gen_cover_feats[:, 17].mean()), 4)
        if len(gen_cover_feats)
        else None,
        "matched_pred_mean_y_snap": round(float(matched_pred_feats[:, 17].mean()), 4)
        if len(matched_pred_feats)
        else None,
        "n_real_val_covers_for_auc": len(real_cover_feats),
        "n_gen_covers_for_auc": len(gen_cover_feats),
        "blank_pdf_geometry_valid_rate": round(
            float(np.mean([r.blank_geometry_valid for r in clerk_reports])), 4
        ),
        "fair_clerk_pdf_geometry_valid_rate": round(
            float(np.mean([r.clerk_geometry_valid for r in clerk_reports])), 4
        ),
        "fair_clerk_mean_field_fit_rate": round(float(np.mean(fit_rates)) if fit_rates else 0.0, 4),
        "fair_clerk_mean_cells_too_small": round(
            float(np.mean([r.cells_too_small for r in clerk_reports])), 4
        ),
        "fair_clerk_mean_truncated_cells": round(
            float(np.mean([r.truncated_cells for r in clerk_reports])), 4
        ),
        "fair_clerk_cover_cargo_usable_rate": round(
            float(np.mean([r.cargo_columns_usable for r in cover_reports]))
            if cover_reports
            else 0.0,
            4,
        ),
        "n_cover_freight_grids_requested": len(freight_reports),
        "fair_clerk_cover_freight_usable_rate": round(
            float(np.mean([r.freight_columns_usable for r in freight_reports])), 4
        )
        if freight_reports
        else None,
    }

    # Gate 4: Anti-memorization & generative diversity
    gate4 = _evaluate_gate4_memorization_and_diversity(
        model,
        df_covers,
        train_pages,
        val_pages,
        sampler,
        device=device,
        steps=ode_steps,
        seed=seed + 400,
    )

    # Render stratified + worst-case 20-form triptych visual inspection gallery!
    gallery_manifest: list[dict[str, Any]] = []
    if render_gallery and n_gallery > 0:
        gallery_dir = out_dir / "gallery"
        gallery_dir.mkdir(parents=True, exist_ok=True)
        n_strat = max(1, n_gallery - 4)
        selected: list[tuple[str, GeneratedBlankForm]] = []
        # Round-robin across archetypes so every document type is showcased
        cursors = {a: 0 for a in ALL_ARCHETYPES}
        while len(selected) < n_strat:
            added = False
            for a in ALL_ARCHETYPES:
                if len(selected) >= n_strat:
                    break
                if cursors[a] < len(by_arch[a]):
                    selected.append((f"donor_free/{a}", by_arch[a][cursors[a]]))
                    cursors[a] += 1
                    added = True
            if not added:
                break

        # Add 2 clean unseen val supplied-role draws + 2 worst overlap draws (never hide failures!)
        val_sorted_ov = sorted(val_pairs, key=lambda pair: pair[1].raw_overlap_pairs, reverse=True)
        for k, (_, f) in enumerate(val_sorted_ov[:2]):
            selected.append((f"val_worst_overlap_{k + 1}", f))
        for k, (_, f) in enumerate(val_sorted_ov[-2:]):
            selected.append((f"val_clean_sample_{k + 1}", f))

        md_lines = [
            f"# Flow V7 Evaluation Gallery — `{model.config.experiment_name}`",
            "",
            (
                "Every image shows: **1. Raw Model + 3-State Borders & Tracks** | "
                "**2. Blank Vector PDF** | **3. Fair-Clerked Populated PDF**."
            ),
            "",
        ]
        for idx, (tag, form) in enumerate(selected[:n_gallery]):
            png_name = f"{idx + 1:02d}_{form.form_id}.png"
            png_path = gallery_dir / png_name
            rep = render_form_triptych_png(
                form, png_path, seed=seed + idx, clerk_scenario_idx=idx, dpi=140
            )
            gallery_manifest.append(
                {
                    "index": idx + 1,
                    "tag": tag,
                    "png": str(png_path),
                    "report": {k: v for k, v in asdict(rep).items() if k != "slot_capacities"},
                }
            )
            md_lines.append(
                f"## {idx + 1:02d}. `{form.form_id}` ({tag})\n"
                f"- `raw_valid={rep.raw_valid}`, `overlap_pairs={rep.raw_overlap_pairs}`, "
                f"`clerk_fit={rep.fillable_regions_populated}/{rep.fillable_regions_total}`, "
                f"`pdf_valid={rep.clerk_geometry_valid}`, `profile={rep.profile_name}`\n\n"
                f"![{form.form_id}](gallery/{png_name})\n"
            )
        (out_dir / "gallery.md").write_text("\n".join(md_lines), encoding="utf-8")

    report_payload = {
        "experiment_name": model.config.experiment_name,
        "mode": model.config.mode,
        "ot_mode": model.config.ot_mode,
        "lanes": list(model.config.lanes),
        "ode_steps": ode_steps,
        "gate1a_heldout_unseen_val": gate1a,
        "gate1b_donor_free_blueprints": gate1b,
        "gate2_control_obedience": gate2,
        "gate3_realism_and_fair_clerking": gate3,
        "gate4_anti_memorization_and_diversity": gate4,
        "gallery_count": len(gallery_manifest),
        "gallery": gallery_manifest,
    }
    (out_dir / "eval_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    return report_payload
