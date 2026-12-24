"""Train ClerkGPT (~10M VTN-Conditioned Encoder-Decoder) on 1,468 leak-free real B/Ls.

Tracks held-out validation NLL every epoch AND runs fast Gate-A CPU geometry +
train-memorization audits every 20 epochs so both best-val-NLL and best-Gate-A
checkpoints are saved cleanly with zero overfitting.
"""

from __future__ import annotations

import argparse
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
from document_ocr.synthesis.flow_v6.clerk_gpt_decode import (
    evaluate_gate_a_cpu,
    sample_clerk_pages_batched,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_model import (
    ClerkGPT,
    ClerkGPTConfig,
    ClerkGPTPageDataset,
    collate_clerk_gpt_batch,
    save_clerk_gpt_checkpoint,
)
from document_ocr.synthesis.flow_v6.clerk_gpt_schema import InventorySlot
from document_ocr.synthesis.flow_v6.guillotine_schema import GuillotineDocumentRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def _build_train_fp_matrix(train_seq_path: Path) -> np.ndarray:
    """Build `[N_train_p0, 174]` layout fingerprint matrix for strict Gate-A memorization checks."""
    fps: list[np.ndarray] = []
    pw, ph = 1654, 2339
    for ln in train_seq_path.open(encoding="utf-8"):
        if not ln.strip():
            continue
        cd = json.loads(ln)
        if not cd.get("pages"):
            continue
        regs = [
            {"text": "A" * max(1, int(ev.get("chars") or 8)), "box": [ev["box"][0] * pw, ev["box"][1] * ph, ev["box"][2] * pw, ev["box"][3] * ph]}
            for ev in cd["pages"][0].get("events") or []
        ]
        if regs:
            _, fp = extract_spatial_audit_features({"pages": [{"width": pw, "height": ph, "regions": regs}], "target": {}})
            fps.append(fp)
    return np.vstack(fps)


def _build_val_gate_a_inputs(
    val_pages_recs: list[dict[str, Any]],
    val_docs_path: Path,
    max_n: int = 120,
) -> list[tuple[Any, Any, list[InventorySlot]]]:
    """Pair unseen held-out Val Page-0 blank forms with their real Shipment Inventories."""
    gdocs = {
        d.pdf_id: d
        for d in (GuillotineDocumentRecord.from_dict(json.loads(ln)) for ln in val_docs_path.open(encoding="utf-8") if ln.strip())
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v61-clerk-data")
    ap.add_argument("--guillotine-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v61-guillotine-data")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/flow-v61-models/clerk-gpt-v1")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--kl-max", type=float, default=0.025)
    ap.add_argument("--kl-warmup-epochs", type=int, default=25)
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

    train_recs = _load_jsonl(args.data_dir / "clerk_gpt_train_pages.jsonl")
    val_recs = _load_jsonl(args.data_dir / "clerk_gpt_val_pages.jsonl")
    train_ds = ClerkGPTPageDataset(train_recs, augment=True)
    val_ds = ClerkGPTPageDataset(val_recs, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_clerk_gpt_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_clerk_gpt_batch)

    # Preload Real-149 + Train-1468 fingerprint matrix for instant periodic Gate-A checks
    val60 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl")
    ext89 = _load_jsonl(REPO_ROOT / "data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl")
    real149 = val60 + ext89
    train_fps = _build_train_fp_matrix(args.data_dir / "clerk_atom_sequences_train.jsonl")
    val_gate_a_items = _build_val_gate_a_inputs(val_recs, args.guillotine_dir / "flow_v61_val_docs.jsonl", max_n=120)

    cfg = ClerkGPTConfig()
    model = ClerkGPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[ClerkGPT Train] device={device} | params={n_params:,} | "
        f"train_pages={len(train_ds)} | val_pages={len(val_ds)} | val_gate_a={len(val_gate_a_items)} | epochs={args.epochs}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    total_steps = args.epochs * len(train_loader)
    warmup_steps = 5 * len(train_loader)

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, (step + 1) / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_val_loss = float("inf")
    best_gate_a_score = float("inf")
    history: list[dict[str, Any]] = []
    global_step = 0
    t_start = time.perf_counter()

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
            global_step += 1
            n_tr += 1
            for k, v in out.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + float(v.item())

        # Validation pass (eval uses fixed kl_max so val_loss is comparable across epochs!)
        model.eval()
        va_acc: dict[str, float] = {}
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model.forward_loss(batch, kl_weight=args.kl_max)
                n_va += 1
                for k, v in out.items():
                    va_acc[k] = va_acc.get(k, 0.0) + float(v.item())

        tr_m = {k: v / max(1, n_tr) for k, v in tr_acc.items()}
        va_m = {k: v / max(1, n_va) for k, v in va_acc.items()}
        va_recon = va_m["loss"] - args.kl_max * va_m["kl_raw"]

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": round(args.lr * _lr_mult(global_step), 6),
            "kl_w": round(kl_w, 5),
            "tr_loss": round(tr_m["loss"], 4),
            "va_loss": round(va_m["loss"], 4),
            "va_recon": round(va_recon, 4),
            "va_coord": round(va_m["loss_coord"], 4),
            "va_h": round(va_m["loss_h"], 4),
            "va_ptr": round(va_m["loss_ptr"], 4),
            "va_kl": round(va_m["kl_raw"], 3),
            "ep_sec": round(time.perf_counter() - t_ep, 2),
        }

        saved_tag = ""
        if epoch >= 15 and va_m["loss"] < best_val_loss:
            best_val_loss = va_m["loss"]
            save_clerk_gpt_checkpoint(
                args.out_dir / "clerk_gpt_best_val.pt",
                model,
                epoch=epoch,
                val_loss=best_val_loss,
                extra={"va_metrics": va_m},
            )
            saved_tag = " *BEST_VAL*"

        # Periodic Gate-A CPU audit on held-out real Val forms!
        if epoch % args.gate_a_every == 0 or epoch == args.epochs:
            t_ga = time.perf_counter()
            gen_pages = []
            for s in range(0, len(val_gate_a_items), 32):
                gen_pages.extend(
                    sample_clerk_pages_batched(
                        model,
                        val_gate_a_items[s : s + 32],
                        temp_layer=0.85,
                        temp_coord=0.80,
                        top_p=0.92,
                        prior_temp=1.0,
                        enforce_completeness=True,
                        seed=args.seed + epoch * 100 + s,
                    )
                )
            ga = evaluate_gate_a_cpu(
                gen_pages=gen_pages,
                real149_records=real149,
                train_fp_matrix=train_fps,
                seed=3401,
            )
            row["gate_a_val_forms"] = ga
            ga_combo = 0.5 * ga["pure_geom_21d_auc"] + 0.5 * ga["layout_fp_174d_auc"]
            if ga_combo < best_gate_a_score and ga.get("pct_distinct_from_train_lt_085", 100.0) >= 92.0:
                best_gate_a_score = ga_combo
                save_clerk_gpt_checkpoint(
                    args.out_dir / "clerk_gpt_best_gate_a.pt",
                    model,
                    epoch=epoch,
                    val_loss=va_m["loss"],
                    extra={"gate_a_val_forms": ga},
                )
                saved_tag += " *BEST_GATE_A*"
            print(
                f"  [EP {epoch:3d}/{args.epochs}] tr={tr_m['loss']:.3f} va={va_m['loss']:.3f} "
                f"(coord={va_m['loss_coord']:.2f} h={va_m['loss_h']:.2f} ptr={va_m['loss_ptr']:.2f} kl={va_m['kl_raw']:.1f}) | "
                f"GATE-A ({time.perf_counter()-t_ga:.1f}s): 21D={ga['pure_geom_21d_auc']:.4f} 174D={ga['layout_fp_174d_auc']:.4f} "
                f"Ftr={ga['footer_only_auc']:.4f} Div={ga['within_diversity']:.4f} P0={ga['p0_regions_mean']:.1f} "
                f"Comp={ga['slot_completeness_pct']:.1f}% Dist={ga.get('pct_distinct_from_train_lt_085', 0):.1f}%{saved_tag}",
                flush=True,
            )
        elif epoch == 1 or epoch % 10 == 0:
            print(
                f"  [EP {epoch:3d}/{args.epochs}] tr={tr_m['loss']:.3f} va={va_m['loss']:.3f} "
                f"(lyr={va_m['loss_layer']:.2f} sub={va_m['loss_sub']:.2f} ptr={va_m['loss_ptr']:.2f} "
                f"coord={va_m['loss_coord']:.2f} [x1={va_m['loss_x1']:.2f} y1={va_m['loss_y1']:.2f} w={va_m['loss_w']:.2f} h={va_m['loss_h']:.2f}] "
                f"kl={va_m['kl_raw']:.1f}) | {row['ep_sec']:.1f}s{saved_tag}",
                flush=True,
            )

        history.append(row)

    save_clerk_gpt_checkpoint(
        args.out_dir / "clerk_gpt_last.pt",
        model,
        epoch=args.epochs,
        val_loss=history[-1]["va_loss"],
    )
    (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"\n[ClerkGPT Train DONE in {(time.perf_counter() - t_start)/60:.1f} min] "
        f"best_val_loss={best_val_loss:.4f} | best_gate_a_combo={best_gate_a_score:.4f} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
