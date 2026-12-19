"""Gate 1 Spatial Feature Realism Discriminator & Layout Novelty Audit.

Computes document-level summaries of the exact 14-D Pillar-1 spatial features plus
OCR-region density, non-target boilerplate share, cross-zone merge incidence, and
2D layout occupancy vectors. Trains a 5-fold cross-validated linear/tree discriminator
between real B/Ls and candidate synthetic batches so any geometric giveaway is surfaced
quantitatively before spending GPU time.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

_ALNUM_RE = re.compile(r"[^a-z0-9]")

FEATURE_NAMES: tuple[str, ...] = (
    "n_pages",
    "regions_per_doc",
    "regions_p0",
    "box_w_p50",
    "box_w_p90",
    "box_h_p10",
    "box_h_p50",
    "box_h_p90",
    "box_h_iqr",
    "same_line_rate",
    "partial_v_rate",
    "row_ymid_diff",
    "x1_column_bins",
    "non_target_region_share",
    "cross_zone_merged_ratio",
    "stray_punct_rate",
    "dx1_prev_abs_mean",
    "dy1_prev_abs_mean",
    "dh_prev_abs_mean",
    "min_x1",
    "max_x2",
    "min_y1",
    "max_y2",
    "has_rot_vert",
    "non_ascii_frac",
    "max_pg_kchars",
)


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


def _extract_zone_needles(target: dict[str, Any]) -> list[tuple[str, str]]:
    if "documentPatch" in target:
        target = target["documentPatch"]
    needles: list[tuple[str, str]] = []
    if target.get("billOfLadingNumber"):
        n = _norm_alnum(str(target["billOfLadingNumber"]))
        if len(n) >= 4:
            needles.append(("bl", n))
    parties = target.get("parties") or {}
    for role in ("shipper", "consignee", "deliveryAgent"):
        p = parties.get(role)
        if isinstance(p, dict) and p.get("name"):
            n = _norm_alnum(str(p["name"]))
            if len(n) >= 4:
                needles.append((role, n))
    for np_item in parties.get("notifyParties") or []:
        if isinstance(np_item, dict) and np_item.get("name"):
            n = _norm_alnum(str(np_item["name"]))
            if len(n) >= 4:
                needles.append(("notify", n))
    route = target.get("route") or {}
    for rk in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery"):
        loc = route.get(rk)
        if isinstance(loc, dict) and loc.get("name"):
            n = _norm_alnum(str(loc["name"]))
            if len(n) >= 4:
                needles.append(("route", n))
    for ctr in target.get("containerInformation") or []:
        if ctr.get("equipmentIdentifier"):
            needles.append(("ctr", _norm_alnum(str(ctr["equipmentIdentifier"]))))
        for seal in ctr.get("sealNumbers") or []:
            n = _norm_alnum(str(seal))
            if len(n) >= 4:
                needles.append(("seal", n))
        for seal_obj in ctr.get("seals") or []:
            if isinstance(seal_obj, dict) and seal_obj.get("sealNumber"):
                n = _norm_alnum(str(seal_obj["sealNumber"]))
                if len(n) >= 4:
                    needles.append(("seal", n))
    for g in target.get("goodsItemDetails") or []:
        if g.get("description"):
            n = _norm_alnum(str(g["description"])[:28])
            if len(n) >= 4:
                needles.append(("goods", n))
    return needles


def extract_spatial_audit_features(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (26-D realism feature vector, 174-D normalized page-0 layout fingerprint)."""

    pages = rec.get("pages") or []
    needles = _extract_zone_needles(rec.get("target") or {})

    ws: list[float] = []
    hs: list[float] = []
    dx1s: list[float] = []
    dy1s: list[float] = []
    dhs: list[float] = []
    ymid_diffs: list[float] = []
    same_line = partial_v = trans = 0
    matched_regions = merged_regions = stray_regions = total_regions = 0
    x1_bins_p0: set[int] = set()
    regions_p0 = 0
    p0_xs1: list[float] = []
    p0_xs2: list[float] = []
    p0_ys1: list[float] = []
    p0_ys2: list[float] = []
    p0_rot_vert = 0
    p0_non_ascii = 0
    max_pg_chars = 0

    grid = np.zeros((12, 12), dtype=np.float32)
    x1_hist = np.zeros(20, dtype=np.float32)
    y1_hist = np.zeros(10, dtype=np.float32)

    for p_idx, page in enumerate(pages):
        pw, ph = max(float(page["width"]), 1.0), max(float(page["height"]), 1.0)
        regs = page.get("regions") or []
        pg_chars = sum(len(str(r.get("text", ""))) for r in regs)
        if pg_chars > max_pg_chars:
            max_pg_chars = pg_chars
        if p_idx == 0:
            regions_p0 = len(regs)
        prev = None
        for r in regs:
            total_regions += 1
            txt = str(r.get("text", ""))
            x1, y1, x2, y2 = (
                float(r["box"][0]) / pw,
                float(r["box"][1]) / ph,
                float(r["box"][2]) / pw,
                float(r["box"][3]) / ph,
            )
            w, h = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
            ws.append(w)
            hs.append(h)
            if re.fullmatch(r"[\W_]{1,4}", txt.strip()):
                stray_regions += 1
            if p_idx == 0:
                p0_xs1.append(x1)
                p0_xs2.append(x2)
                p0_ys1.append(y1)
                p0_ys2.append(y2)
                if h > 1.8 * max(w, 1e-6) and h >= 0.03:
                    p0_rot_vert += 1
                if any(ord(ch) > 127 for ch in txt):
                    p0_non_ascii += 1
                x1_bins_p0.add(round(x1 * 40))
                gx = min(11, max(0, int(((x1 + x2) * 0.5) * 12)))
                gy = min(11, max(0, int(((y1 + y2) * 0.5) * 12)))
                grid[gy, gx] += 1.0
                x1_hist[min(19, max(0, int(x1 * 20)))] += 1.0
                y1_hist[min(9, max(0, int(y1 * 10)))] += 1.0

            if prev is not None:
                px1, py1, py2, ph_b = prev
                trans += 1
                dx1s.append(abs(x1 - px1))
                dy1s.append(abs(y1 - py1))
                dhs.append(abs(h - ph_b))
                ov = min(y2, py2) - max(y1, py1)
                shorter = min(max(h, 1e-4), max(ph_b, 1e-4))
                if ov >= 0.5 * shorter:
                    same_line += 1
                elif ov > 0.0:
                    partial_v += 1
                if ov > 0.0:
                    ymid_diffs.append(abs(((y1 + y2) * 0.5) - ((py1 + py2) * 0.5)))
            prev = (x1, y1, y2, h)

            na = _norm_alnum(txt)
            hit_zones = {zn for zn, nd in needles if nd in na}
            if hit_zones:
                matched_regions += 1
                if len(hit_zones) >= 2:
                    merged_regions += 1

    ws_arr = np.array(ws or [0.0], dtype=np.float64)
    hs_arr = np.array(hs or [0.0], dtype=np.float64)
    h10, h50, h90 = (
        float(np.percentile(hs_arr, 10)),
        float(np.percentile(hs_arr, 50)),
        float(np.percentile(hs_arr, 90)),
    )
    feats = np.array(
        [
            float(len(pages)),
            float(total_regions),
            float(regions_p0),
            float(np.percentile(ws_arr, 50)),
            float(np.percentile(ws_arr, 90)),
            h10,
            h50,
            h90,
            h90 - h10,
            same_line / max(trans, 1),
            partial_v / max(trans, 1),
            float(np.mean(ymid_diffs)) if ymid_diffs else 0.0,
            float(len(x1_bins_p0)),
            1.0 - matched_regions / max(total_regions, 1),
            merged_regions / max(matched_regions, 1),
            stray_regions / max(total_regions, 1),
            float(np.mean(dx1s)) if dx1s else 0.0,
            float(np.mean(dy1s)) if dy1s else 0.0,
            float(np.mean(dhs)) if dhs else 0.0,
            min(p0_xs1) if p0_xs1 else 0.0,
            max(p0_xs2) if p0_xs2 else 1.0,
            min(p0_ys1) if p0_ys1 else 0.0,
            max(p0_ys2) if p0_ys2 else 1.0,
            float(p0_rot_vert > 0),
            float(p0_non_ascii) / max(regions_p0, 1),
            float(max_pg_chars) / 1000.0,
        ],
        dtype=np.float64,
    )

    g_flat = grid.ravel()
    if g_flat.sum() > 0:
        g_flat = g_flat / np.linalg.norm(g_flat)
    if x1_hist.sum() > 0:
        x1_hist = x1_hist / np.linalg.norm(x1_hist)
    if y1_hist.sum() > 0:
        y1_hist = y1_hist / np.linalg.norm(y1_hist)
    layout_fp = np.concatenate([g_flat * 0.65, x1_hist * 0.25, y1_hist * 0.10])
    ln = np.linalg.norm(layout_fp)
    if ln > 0:
        layout_fp = layout_fp / ln
    return feats, layout_fp


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = float(np.sum(y_sorted == 1))
    n_neg = float(np.sum(y_sorted == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((np.sum(ranks[y_sorted == 1]) - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _fit_l2_logreg(
    x: np.ndarray, y: np.ndarray, *, l2: float = 1.0, steps: int = 250
) -> np.ndarray:
    """Fast pure-NumPy L2 logistic regression via gradient descent (zero sklearn dep)."""

    n, d = x.shape
    w = np.zeros(d + 1, dtype=np.float64)
    xb = np.hstack([x, np.ones((n, 1), dtype=np.float64)])
    lr = 0.25
    for _ in range(steps):
        z = np.clip(xb @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (xb.T @ (p - y)) / n
        grad[:-1] += (l2 / n) * w[:-1]
        w -= lr * grad
    return w


def run_gate1_discriminator_and_novelty(
    *,
    real_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    existing_template_fps: np.ndarray | None = None,
    n_folds: int = 5,
    seed: int = 3401,
) -> dict[str, Any]:
    """Evaluate a candidate synthetic generator against real B/Ls on Gate 1 metrics.

    Reports:
      - 5-fold cross-validated L2 logistic discriminator ROC-AUC (0.50 = indistinguishable!)
      - Top standardized feature giveaways (signed z-gap + absolute weight)
      - Within-batch layout diversity (1 - mean pairwise cosine sim)
      - Nearest-neighbor novelty against existing templates (1 - max cosine sim to templates)
    """

    real_feats, real_fps = zip(
        *(extract_spatial_audit_features(r) for r in real_records), strict=True
    )
    cand_feats, cand_fps = zip(
        *(extract_spatial_audit_features(r) for r in candidate_records), strict=True
    )
    x_real = np.vstack(real_feats)
    x_cand = np.vstack(cand_feats)
    fp_real = np.vstack(real_fps)
    fp_cand = np.vstack(cand_fps)

    # Balanced subsampling for clean 50/50 ROC-AUC
    rng = np.random.default_rng(seed)
    m = min(len(x_real), len(x_cand))
    r_idx = rng.choice(len(x_real), size=m, replace=False)
    c_idx = rng.choice(len(x_cand), size=m, replace=False)
    x_all = np.vstack([x_real[r_idx], x_cand[c_idx]])
    y_all = np.concatenate([np.zeros(m, dtype=np.float64), np.ones(m, dtype=np.float64)])

    perm = rng.permutation(2 * m)
    x_all = x_all[perm]
    y_all = y_all[perm]

    aucs: list[float] = []
    fp_aucs: list[float] = []
    footer_aucs: list[float] = []
    weights_acc = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    fp_all = np.vstack([fp_real[r_idx], fp_cand[c_idx]])[perm]
    # Footer-band occupancy slice (rows 9..11 of 12x12 grid = dims 108..144 + y1_hist[7..9] = dims 171..174)
    footer_cols = list(range(108, 144)) + list(range(171, 174))
    fp_footer_all = fp_all[:, footer_cols]
    fold_size = len(y_all) // n_folds
    for f in range(n_folds):
        lo = f * fold_size
        hi = len(y_all) if f == n_folds - 1 else (f + 1) * fold_size
        val_mask = np.zeros(len(y_all), dtype=bool)
        val_mask[lo:hi] = True
        x_tr, y_tr = x_all[~val_mask], y_all[~val_mask]
        x_va, y_va = x_all[val_mask], y_all[val_mask]
        mu = x_tr.mean(axis=0)
        sd = np.maximum(x_tr.std(axis=0), 1e-6)
        w = _fit_l2_logreg((x_tr - mu) / sd, y_tr, l2=2.0)
        scores = np.hstack([(x_va - mu) / sd, np.ones((len(x_va), 1))]) @ w
        aucs.append(_roc_auc(y_va, scores))
        weights_acc += w[:-1] / n_folds

        # 174-D LayoutFP CV AUC
        fp_tr, fp_va = fp_all[~val_mask], fp_all[val_mask]
        fmu = fp_tr.mean(axis=0)
        fsd = np.maximum(fp_tr.std(axis=0), 1e-6)
        wf = _fit_l2_logreg((fp_tr - fmu) / fsd, y_tr, l2=4.0)
        fscores = np.hstack([(fp_va - fmu) / fsd, np.ones((len(fp_va), 1))]) @ wf
        fp_aucs.append(_roc_auc(y_va, fscores))

        # Footer-only CV AUC
        ft_tr, ft_va = fp_footer_all[~val_mask], fp_footer_all[val_mask]
        ftmu = ft_tr.mean(axis=0)
        ftsd = np.maximum(ft_tr.std(axis=0), 1e-6)
        wft = _fit_l2_logreg((ft_tr - ftmu) / ftsd, y_tr, l2=2.0)
        ftscores = np.hstack([(ft_va - ftmu) / ftsd, np.ones((len(ft_va), 1))]) @ wft
        footer_aucs.append(_roc_auc(y_va, ftscores))

    # Per-feature standardized mean shift (cand - real) / real_std
    real_mu = x_real.mean(axis=0)
    real_sd = np.maximum(x_real.std(axis=0), 1e-6)
    cand_mu = x_cand.mean(axis=0)
    giveaways = []
    for i, name in enumerate(FEATURE_NAMES):
        z_shift = float((cand_mu[i] - real_mu[i]) / real_sd[i])
        giveaways.append(
            {
                "feature": name,
                "real_mean": round(float(real_mu[i]), 4),
                "cand_mean": round(float(cand_mu[i]), 4),
                "z_shift": round(z_shift, 3),
                "logreg_weight": round(float(weights_acc[i]), 3),
            }
        )
    giveaways.sort(key=lambda d: abs(d["logreg_weight"]), reverse=True)

    # Diversity & Novelty on 2D page-0 layout fingerprints
    cand_pair_sim = fp_cand @ fp_cand.T
    tri = cand_pair_sim[np.triu_indices(len(fp_cand), k=1)]
    within_diversity = float(1.0 - np.mean(tri)) if len(tri) else 0.0

    real_pair_sim = fp_real @ fp_real.T
    real_tri = real_pair_sim[np.triu_indices(len(fp_real), k=1)]
    real_within_diversity = float(1.0 - np.mean(real_tri)) if len(real_tri) else 0.0

    ref_fps = existing_template_fps if existing_template_fps is not None else fp_real
    nn_sim = (fp_cand @ ref_fps.T).max(axis=1)
    novelty_p50 = float(1.0 - np.percentile(nn_sim, 50))
    novelty_mean = float(1.0 - np.mean(nn_sim))
    pct_novel_lt_085 = float(100.0 * np.mean(nn_sim < 0.85))

    return {
        "n_real": len(real_records),
        "n_cand": len(candidate_records),
        "discriminator_cv_auc_mean": round(float(np.mean(aucs)), 4),
        "discriminator_cv_auc_std": round(float(np.std(aucs)), 4),
        "layout_fp_174d_cv_auc_mean": round(float(np.mean(fp_aucs)), 4),
        "footer_only_cv_auc_mean": round(float(np.mean(footer_aucs)), 4),
        "within_layout_diversity": round(within_diversity, 4),
        "real_within_layout_diversity": round(real_within_diversity, 4),
        "nn_novelty_vs_ref_mean": round(novelty_mean, 4),
        "nn_novelty_vs_ref_p50": round(novelty_p50, 4),
        "pct_distinct_from_ref_sim_lt_085": round(pct_novel_lt_085, 1),
        "top8_giveaways": giveaways[:8],
    }
