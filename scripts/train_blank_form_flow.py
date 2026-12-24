"""Train & Certify Stage 1B `BlankFormFurnitureFlow` (Phase 1).

Trains `BlankFormFurnitureFlow` on all `2,975` compiled leak-free train pages (`1,557` docs)
and selects the best EMA checkpoint on the `253` untouched real val pages (`169` docs),
then runs Blank-Form-Only CPU structural certification (`174-D`, `Footer`, left/right balance,
macro presence parity vs real val) immediately after training finishes.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from document_ocr.synthesis.direct_layout.realism_audit import (
    _fit_l2_logreg,
    _roc_auc,
    extract_spatial_audit_features,
)
from document_ocr.synthesis.flow_v6.blank_form_flow_model import (
    BlankFormFlowConfig,
    load_blank_form_flow_checkpoint,
    sample_blank_form_heun,
    train_blank_form_flow,
)
from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    LeafCaptionBlock,
    MacroStaticBlock,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_decoupled_pages(
    path: Path,
) -> list[tuple[StyleContext, GuillotinePageRecord, list[LeafCaptionBlock], list[MacroStaticBlock]]]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            st = StyleContext.from_dict(r["style"])
            gp = GuillotinePageRecord.from_dict(r["guillotine_page"])
            lc = [LeafCaptionBlock.from_dict(c) for c in r["leaf_captions"]]
            mb = [MacroStaticBlock.from_dict(m) for m in r["macro_static_blocks"]]
            items.append((st, gp, lc, mb))
    return items


def _blank_form_to_pseudo_regions(
    g_pg: GuillotinePageRecord,
    lcaps: list[LeafCaptionBlock],
    mblks: list[MacroStaticBlock],
    pw: int = 1654,
    ph: int = 2339,
) -> list[dict[str, Any]]:
    """Expand Blank-Form blocks into synthetic OCR-like line boxes for Blank-Form-Only 174-D/Footer audit."""
    resolved = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
    regs: list[dict[str, Any]] = []
    for c in lcaps:
        if not c.exists or not (0 <= c.leaf_idx < len(resolved)):
            continue
        lx1, ly1, lx2, ly2 = resolved[c.leaf_idx]
        lw, lh = max(0.01, lx2 - lx1), max(0.008, ly2 - ly1)
        x1 = lx1 + c.dx_rel * lw
        y1 = ly1 + c.dy_rel * lh
        w = max(0.02, min(lx2 - x1, c.w_rel * lw))
        pitch = c.font_h * c.pitch_ratio
        for j in range(max(1, c.n_lines)):
            yj = y1 + j * pitch
            if yj + c.font_h > ly2 + 0.005:
                break
            regs.append({"text": "CAPTION TEXT", "box": [x1 * pw, yj * ph, (x1 + w) * pw, (yj + c.font_h) * ph]})

    for m in mblks:
        if not m.exists:
            continue
        if m.is_rotated:
            regs.append({"text": "ROTATED MARGIN", "box": [m.x1 * pw, m.y1 * ph, (m.x1 + m.w) * pw, (m.y1 + m.h) * ph]})
            continue
        if m.role in ("freight_header_block", "footer_aux_captions", "route_aux_captions", "header_aux_meta") and m.w >= 0.24:
            n_cols = 5 if m.role == "freight_header_block" else min(4, max(2, int(m.w / 0.16)))
            cw = m.w / n_cols
            for j in range(n_cols):
                cx1 = m.x1 + j * cw
                regs.append({"text": "HEADER", "box": [cx1 * pw, m.y1 * ph, (cx1 + max(0.03, cw - 0.006)) * pw, (m.y1 + m.font_h) * ph]})
            continue
        pitch = m.font_h * m.pitch_ratio
        n_fit = max(1, min(m.n_lines, int(max(m.h, m.font_h) / max(0.005, pitch)) + 1))
        for j in range(n_fit):
            yj = m.y1 + j * pitch
            if yj + m.font_h > min(0.995, m.y1 + m.h + 0.006):
                break
            regs.append({"text": "BLANK FORM LINE", "box": [m.x1 * pw, yj * ph, (m.x1 + m.w) * pw, (yj + m.font_h) * ph]})
    return regs


def _cv_auc(a: np.ndarray, b: np.ndarray, *, l2: float = 3.0, seed: int = 3401) -> float:
    rng = np.random.default_rng(seed)
    m = min(len(a), len(b))
    x = np.vstack([a[rng.choice(len(a), m, replace=False)], b[rng.choice(len(b), m, replace=False)]])
    y = np.concatenate([np.zeros(m), np.ones(m)])
    perm = rng.permutation(2 * m)
    x, y = x[perm], y[perm]
    fs = len(y) // 5
    aucs = []
    for f in range(5):
        va = np.arange(f * fs, (f + 1) * fs if f < 4 else len(y))
        tr = np.setdiff1d(np.arange(len(y)), va)
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        w = _fit_l2_logreg((x[tr] - mu) / sd, y[tr], l2=l2)
        sc = np.hstack([(x[va] - mu) / sd, np.ones((len(va), 1))]) @ w
        aucs.append(_roc_auc(y[va], sc))
    return float(np.mean(aucs))


def evaluate_blank_form_flow(
    model: Any,
    val_items: list[tuple[StyleContext, GuillotinePageRecord, list[LeafCaptionBlock], list[MacroStaticBlock]]],
    *,
    n_steps: int = 40,
    cfg_scale: float = 1.15,
    seed: int = 3401,
) -> dict[str, Any]:
    """Certify Stage 1B Blank Forms in isolation on all untouched P0 Val layouts (`174-D`, `Footer`, parity)."""
    p0_val = [(st, gp, lc, mb) for st, gp, lc, mb in val_items if gp.page_index == 0]
    sampled = sample_blank_form_heun(
        model,
        [(st, gp) for st, gp, _, _ in p0_val],
        n_steps=n_steps,
        cfg_scale=cfg_scale,
        seed=seed,
    )
    real_fps, gen_fps = [], []
    real_macro: collections.Counter[str] = collections.Counter()
    gen_macro: collections.Counter[str] = collections.Counter()
    real_caps, gen_caps = [], []
    real_lns, gen_lns = [], []
    for (_st, gp, r_lc, r_mb), (g_lc, g_mb) in zip(p0_val, sampled, strict=True):
        r_regs = _blank_form_to_pseudo_regions(gp, r_lc, r_mb)
        g_regs = _blank_form_to_pseudo_regions(gp, g_lc, g_mb)
        if not r_regs or not g_regs:
            continue
        _, rfp = extract_spatial_audit_features({"pages": [{"width": 1654, "height": 2339, "regions": r_regs}], "target": {}})
        _, gfp = extract_spatial_audit_features({"pages": [{"width": 1654, "height": 2339, "regions": g_regs}], "target": {}})
        real_fps.append(rfp)
        gen_fps.append(gfp)
        real_caps.append(sum(1 for c in r_lc if c.exists))
        gen_caps.append(sum(1 for c in g_lc if c.exists))
        real_lns.append(len(r_regs))
        gen_lns.append(len(g_regs))
        for m in r_mb:
            if m.exists:
                real_macro[m.role] += 1
        for m in g_mb:
            if m.exists:
                gen_macro[m.role] += 1

    rfp_a, gfp_a = np.vstack(real_fps), np.vstack(gen_fps)
    footer_cols = list(range(108, 144)) + list(range(171, 174))

    def _div(mat: np.ndarray) -> float:
        nrm = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
        sim = nrm @ nrm.T
        iu = np.triu_indices(len(mat), k=1)
        return float(1.0 - np.mean(sim[iu]))

    n = max(1, len(real_fps))
    return {
        "n_val_p0": len(real_fps),
        "cfg_scale": cfg_scale,
        "blank_form_174d_auc": round(_cv_auc(rfp_a, gfp_a, seed=seed), 4),
        "blank_form_footer_auc": round(_cv_auc(rfp_a[:, footer_cols], gfp_a[:, footer_cols], seed=seed), 4),
        "within_diversity_gen": round(_div(gfp_a), 4),
        "within_diversity_real": round(_div(rfp_a), 4),
        "active_leaf_captions_gen": round(float(np.mean(gen_caps)), 2),
        "active_leaf_captions_real": round(float(np.mean(real_caps)), 2),
        "blank_lines_gen": round(float(np.mean(gen_lns)), 2),
        "blank_lines_real": round(float(np.mean(real_lns)), 2),
        "macro_presence_pct": {
            r: {"real": round(100.0 * real_macro[r] / n, 1), "gen": round(100.0 * gen_macro[r] / n, 1)}
            for r in sorted(set(real_macro) | set(gen_macro))
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v62-decoupled-data")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v62-models/stage1b-blank-form-flow-v1")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_items = _load_decoupled_pages(args.data_dir / "decoupled_train_pages.jsonl")
    val_items = _load_decoupled_pages(args.data_dir / "decoupled_val_pages.jsonl")
    print(f"[Loaded] train={len(train_items)} pages | val={len(val_items)} pages | device={dev}", flush=True)

    if args.eval_only:
        model = load_blank_form_flow_checkpoint(args.out_dir / "blank_form_flow_v1.pt", device=dev)
        summary: dict[str, Any] = {}
    else:
        cfg = BlankFormFlowConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )
        model, summary = train_blank_form_flow(train_items, val_items, cfg=cfg, out_dir=args.out_dir, device=dev)

    t_ev = time.perf_counter()
    cert: dict[str, Any] = {}
    for cfg_s in (1.0, 1.15, 1.30):
        ev = evaluate_blank_form_flow(model, val_items, n_steps=40, cfg_scale=cfg_s)
        cert[f"cfg_{cfg_s:.2f}"] = ev
        print(
            f"[Stage 1B Blank-Form Cert cfg={cfg_s:.2f}] 174D={ev['blank_form_174d_auc']:.4f} "
            f"| Footer={ev['blank_form_footer_auc']:.4f} | Div={ev['within_diversity_gen']:.4f} (real {ev['within_diversity_real']:.4f}) "
            f"| Caps={ev['active_leaf_captions_gen']:.1f} (real {ev['active_leaf_captions_real']:.1f}) "
            f"| Lines={ev['blank_lines_gen']:.1f} (real {ev['blank_lines_real']:.1f})",
            flush=True,
        )
    summary["blank_form_cert"] = cert
    summary["eval_sec"] = round(time.perf_counter() - t_ev, 1)
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Saved Stage 1B Summary] -> {args.out_dir / 'train_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
