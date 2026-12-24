"""Train ClerkGPT v2 (Global Reading Order + Row-Factorized dy + Differentiable Non-Overlap + EMA).

Tracks held-out Val-169 NLL every epoch AND runs Gate-A CPU geometry + collision +
train-memorization audits every 20 epochs for BOTH raw and EMA (0.995) weights,
saving `clerk_gpt_v2_best_val.pt` and `clerk_gpt_v2_best_gate_a.pt` cleanly.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from document_ocr.synthesis.direct_layout.realism_audit import extract_spatial_audit_features
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_decode import (
    evaluate_gate_a_v2,
    sample_clerk_v2_pages_batched,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_model import (
    ClerkGPTv2,
    ClerkGPTv2Config,
    ClerkGPTv2PageDataset,
    collate_clerk_gpt_v2_batch,
    save_clerk_gpt_v2_checkpoint,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_v2_schema import InventorySlot
from document_ocr.synthesis.flow_v6.guillotine_schema import GuillotineDocumentRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def _build_train_fp_matrix(train_seq_path: Path) -> np.ndarray:
    fps: list[np.ndarray] = []
    pw, ph = 1654, 2339
    for ln in train_seq_path.open(encoding="utf-8"):
        if not ln.strip():
            continue
        cd = json.loads(ln)
        if not cd.get("pages"):
            continue
        regs = [
            {
                "text": "A" * max(1, int(ev.get("chars") or 8)),
                "box": [ev["box"][0] * pw, ev["box"][1] * ph, ev["box"][2] * pw, ev["box"][3] * ph],
            }
            for ev in cd["pages"][0].get("events") or []
        ]
        if regs:
            _, fp = extract_spatial_audit_features(
                {"pages": [{"width": pw, "height": ph, "regions": regs}], "target": {}}
            )
            fps.append(fp)
    return np.vstack(fps)


def _build_val_gate_a_inputs(
    val_pages_recs: list[dict[str, Any]],
    val_docs_path: Path,
    max_n: int = 120,
) -> list[tuple[Any, Any, list[InventorySlot]]]:
    gdocs = {
        d.pdf_id: d
        for d in (
            GuillotineDocumentRecord.from_dict(json.loads(ln))
            for ln in val_docs_path.open(encoding="utf-8")
            if ln.strip()
        )
    }
    items = []
    for rec in val_pages_recs:
        if rec["page_index"] != 0:
            continue
        gd = gdocs.get(rec["pdf_id"])
        if gd is None:
            continue
        inv = [
            InventorySlot(
                slot_idx=int(s["slot_idx"]),
                atom_type=str(s["atom_type"]),
                instance_idx=int(s["instance_idx"]),
                total_chars=int(s["total_chars"]),
                digit_frac=float(s["digit_frac"]),
                est_width_norm=float(s["est_width_norm"]),
                est_lines=int(s["est_lines"]),
                required=bool(s.get("required", 1)),
            )
            for s in rec["inventory"]
        ]
        items.append((gd.pages[0], gd.style, inv))
        if len(items) >= max_n:
            break
    return items


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v61-clerk-v2-data")
    ap.add_argument("--guillotine-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v61-guillotine-data")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v61-models/clerk-gpt-v2")
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--wd", type=float, default=0.03)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--kl-max", type=float, default=0.025)
    ap.add_argument("--kl-warmup-epochs", type=int, default=25)
    ap.add_argument("--overlap-weight", type=float, default=2.5)
    ap.add_argument("--gate-a-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_recs = _load_jsonl(args.data_dir / "clerk_gpt_v2_train_pages.jsonl")
    val_recs = _load_jsonl(args.data_dir / "clerk_gpt_v2_val_pages.jsonl")
    train_ds = ClerkGPTv2PageDataset(train_recs, augment=True)
    val_ds = ClerkGPTv2PageDataset(val_recs, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_clerk_gpt_v2_batch, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_clerk_gpt_v2_batch, num_workers=2
    )

    val60 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl")
    ext89 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl")
    real149 = val60 + ext89
    train_fps = _build_train_fp_matrix(args.data_dir / "clerk_atom_sequences_v2_train.jsonl")
    val_gate_a_items = _build_val_gate_a_inputs(val_recs, args.guillotine_dir / "flow_v61_val_docs.jsonl", max_n=120)

    cfg = ClerkGPTv2Config(dropout=args.dropout, overlap_loss_weight=args.overlap_weight)
    model = ClerkGPTv2(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[ClerkGPT v2 Train] device={device} | params={n_params:,} | "
        f"train_pages={len(train_ds)} | val_pages={len(val_ds)} | val_gate_a={len(val_gate_a_items)} | "
        f"epochs={args.epochs} | ema={args.ema_decay} | dropout={args.dropout} | wd={args.wd}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    total_steps = args.epochs * len(train_loader)
    warmup_steps = 6 * len(train_loader)

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, (step + 1) / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_val_loss = float("inf")
    best_gate_a_score = float("inf")
    history: list[dict[str, Any]] = []
    global_step = 0
    t_start = time.perf_counter()

    def _eval_val(m_eval: ClerkGPTv2) -> dict[str, float]:
        m_eval.eval()
        acc: dict[str, float] = {}
        n_b = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = m_eval.forward_loss(batch, kl_weight=args.kl_max)
                n_b += 1
                for k, v in out.items():
                    acc[k] = acc.get(k, 0.0) + float(v.item())
        return {k: v / max(1, n_b) for k, v in acc.items()}

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        kl_w = args.kl_max * min(1.0, epoch / max(1, args.kl_warmup_epochs))
        model.train()
        tr_acc: dict[str, float] = {}
        n_tr = 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            lr_now = args.lr * _lr_mult(global_step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model.forward_loss(batch, kl_weight=kl_w)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            # Warmup EMA decay cleanly during early steps so EMA tracks fast initially
            eff_decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
            _update_ema(ema_model, model, eff_decay)
            global_step += 1
            n_tr += 1
            for k, v in out.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + float(v.item())

        tr_m = {k: v / max(1, n_tr) for k, v in tr_acc.items()}
        va_raw = _eval_val(model)
        va_ema = _eval_val(ema_model) if epoch >= 10 else va_raw
        use_ema_best = va_ema["loss"] <= va_raw["loss"]
        va_m = va_ema if use_ema_best else va_raw
        best_m_obj = ema_model if use_ema_best else model

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": round(args.lr * _lr_mult(global_step), 6),
            "kl_w": round(kl_w, 5),
            "tr_loss": round(tr_m["loss"], 4),
            "va_raw": round(va_raw["loss"], 4),
            "va_ema": round(va_ema["loss"], 4),
            "va_loss": round(va_m["loss"], 4),
            "va_coord": round(va_m["loss_coord"], 4),
            "va_dy": round(va_m["loss_dy"], 4),
            "va_sr": round(va_m["loss_sr"], 4),
            "va_ptr": round(va_m["loss_ptr"], 4),
            "va_ov": round(va_m["loss_overlap"], 5),
            "va_kl": round(va_m["kl_raw"], 3),
            "ep_sec": round(time.perf_counter() - t_ep, 2),
        }

        saved_tag = ""
        if epoch >= 15 and va_m["loss"] < best_val_loss:
            best_val_loss = va_m["loss"]
            save_clerk_gpt_v2_checkpoint(
                args.out_dir / "clerk_gpt_v2_best_val.pt",
                best_m_obj,
                epoch=epoch,
                val_loss=best_val_loss,
                extra={"va_metrics": va_m, "weights_source": "ema" if use_ema_best else "raw"},
            )
            saved_tag = f" *BEST_VAL({'ema' if use_ema_best else 'raw'})*"

        if epoch % args.gate_a_every == 0 or epoch == args.epochs:
            t_ga = time.perf_counter()
            best_ep_tag = "ema"
            best_ep_ga: dict[str, Any] | None = None
            best_ep_combo = float("inf")
            best_ep_model = ema_model
            for tag_m, m_cand in (("raw", model), ("ema", ema_model)):
                gen_pages = []
                for s in range(0, len(val_gate_a_items), 32):
                    gen_pages.extend(
                        sample_clerk_v2_pages_batched(
                            m_cand,
                            val_gate_a_items[s : s + 32],
                            temp_layer=0.90,
                            temp_coord=0.85,
                            top_p=0.92,
                            prior_temp=1.0,
                            enforce_completeness=True,
                            enforce_same_row_x_order=True,
                            evict_colliding_filler=False,
                            seed=args.seed + epoch * 100 + s,
                        )
                    )
                ga = evaluate_gate_a_v2(
                    gen_pages=gen_pages,
                    real149_records=real149,
                    train_fp_matrix=train_fps,
                    seed=3401,
                )
                row[f"gate_a_{tag_m}"] = ga
                combo = 0.5 * ga["pure_geom_21d_auc"] + 0.5 * ga["layout_fp_174d_auc"]
                if combo < best_ep_combo:
                    best_ep_combo = combo
                    best_ep_ga = ga
                    best_ep_tag = tag_m
                    best_ep_model = m_cand

            assert best_ep_ga is not None
            if (
                best_ep_combo < best_gate_a_score
                and best_ep_ga.get("pct_distinct_from_train_lt_085", 100.0) >= 92.0
            ):
                best_gate_a_score = best_ep_combo
                save_clerk_gpt_v2_checkpoint(
                    args.out_dir / "clerk_gpt_v2_best_gate_a.pt",
                    best_ep_model,
                    epoch=epoch,
                    val_loss=va_m["loss"],
                    extra={"gate_a_val_forms": best_ep_ga, "weights_source": best_ep_tag},
                )
                saved_tag += f" *BEST_GATE_A({best_ep_tag})*"
            col_pct = 100.0 * best_ep_ga["collision"]["colliding_line_rate"]
            print(
                f"  [EP {epoch:3d}/{args.epochs}] tr={tr_m['loss']:.3f} va={va_raw['loss']:.3f}/ema={va_ema['loss']:.3f} "
                f"(coord={va_m['loss_coord']:.2f} dy={va_m['loss_dy']:.2f} sr={va_m['loss_sr']:.3f} ptr={va_m['loss_ptr']:.3f} ov={va_m['loss_overlap']:.4f}) | "
                f"GATE-A[{best_ep_tag}] ({time.perf_counter()-t_ga:.1f}s): 21D={best_ep_ga['pure_geom_21d_auc']:.4f} "
                f"174D={best_ep_ga['layout_fp_174d_auc']:.4f} Ftr={best_ep_ga['footer_only_auc']:.4f} "
                f"Div={best_ep_ga['within_diversity']:.4f} P0={best_ep_ga['p0_regions_mean']:.1f} "
                f"Col={col_pct:.1f}% Comp={best_ep_ga['slot_completeness_pct']:.1f}% Dist={best_ep_ga.get('pct_distinct_from_train_lt_085', 0):.1f}%{saved_tag}",
                flush=True,
            )
        elif epoch == 1 or epoch % 10 == 0:
            print(
                f"  [EP {epoch:3d}/{args.epochs}] tr={tr_m['loss']:.3f} va={va_raw['loss']:.3f}/ema={va_ema['loss']:.3f} "
                f"(lyr={va_m['loss_layer']:.2f} sub={va_m['loss_sub']:.2f} ptr={va_m['loss_ptr']:.3f} "
                f"sr={va_m['loss_sr']:.3f} dy={va_m['loss_dy']:.2f} ov={va_m['loss_overlap']:.4f} kl={va_m['kl_raw']:.1f}) "
                f"| {row['ep_sec']:.1f}s{saved_tag}",
                flush=True,
            )

        history.append(row)

    save_clerk_gpt_v2_checkpoint(
        args.out_dir / "clerk_gpt_v2_last_ema.pt",
        ema_model,
        epoch=args.epochs,
        val_loss=history[-1]["va_ema"],
        extra={"weights_source": "ema"},
    )
    (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"\n[ClerkGPT v2 Train DONE in {(time.perf_counter() - t_start)/60:.1f} min] "
        f"best_val={best_val_loss:.4f} | best_gate_a_combo={best_gate_a_score:.4f} -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
