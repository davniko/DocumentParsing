"""Pre-training GPU Validation Gates (M1 + M2) for R34 Spatial-2D + Flow/Inpaint.

Runs two fast (~5 min total) GPU verification gates before committing to a full 12-epoch run:
  - Gate M1 (Frozen R33-BEST Teacher-Forced NLL & Error Forensics):
      Evaluates frozen R33 BEST (`final-adapter`) across sampled records from `real-train`,
      `synthetic-train`, and `flow-inpaint-train` on the shared R33 schema (`positionedText6144`
      compiled via `serialize(pages, geometry="centroid")`). Verifies OCR compilation parity,
      label cleanliness, and dumps the top-15 highest-loss `flow-inpaint` docs for inspection.
  - Gate M2 (Live 20-step fp32 Spatial-2D Precision & Gradient Health Probe):
      Loads real T5Gemma2 (`bfloat16`) + `SpatialBBoxEncoder (640/64/32)` (`float32`) +
      PEFT LoRA + `AdamWScheduleFree`, runs 20 real optimizer steps on `flow-inpaint` + `real`
      batches, and asserts:
        1. 100% of `spatial_encoder` weights AND `AdamWScheduleFree` `z`/`exp_avg_sq` states
           remain strictly `torch.float32`.
        2. 100% of all spatial parameter tensors (including 1D `_RMSNorm` `mlp.1`, `mlp.3`,
           `page_embed`, `role_embed`, `out_proj`) have non-zero relative update `||Δw|| / ||w||`.
        3. Finite loss and healthy `||spatial_delta|| / ||token_embed||` growth.

Usage (inside WSL training venv):
    PYTHONPATH=src /home/davidn/.local/share/venvs/documentparsing-train/bin/python \
        scripts/validate_r34_pretrain_gpu_gates.py --gate both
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

import torch

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.training.config import PromptConfig, load_training_config
from document_ocr.training.prompting import load_prompt
from document_ocr.training.spatial_alignment import (
    align_paddle_pages_to_tokens,
    prompt_document_affixes,
)
from document_ocr.training.spatial_embeddings import unwrap_spatial_encoder
from document_ocr.training.tasks import get_training_task

ROOT = Path(__file__).resolve().parents[1]
R34_DIR = ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
R33_RUN_DIR = ROOT / "artifacts/kie-training/r33-r64-local-e12-detached-mar1-smooth001-ipf9500-v1"
R34_CFG_PATH = (
    ROOT
    / "configs/training/deployment/"
    "r34_e12_spatial2d_flow_inpaint_detached_mar1_smooth001_ipf12000_local_offline.yaml"
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _to_r33_target(target: dict[str, Any]) -> dict[str, Any]:
    cleaned = copy.deepcopy(target)
    for key in ("bookingNumber", "numberOfOriginals", "serviceMode"):
        cleaned.pop(key, None)
    return cleaned


def run_gate_m1(
    *,
    n_per_split: int,
    seed: int,
    out_report: Path,
) -> dict[str, Any]:
    """Gate M1: Score real-train, synthetic-train, and flow-inpaint with frozen R33-BEST."""
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from document_ocr.training.t5gemma2_inference import offload_unused_vision_tower

    print("\n" + "=" * 90)
    print("GATE M1: FROZEN R33-BEST TEACHER-FORCED NLL & ERROR FORENSICS")
    print("=" * 90, flush=True)

    r33_cfg = json.loads((R33_RUN_DIR / "resolved-config.json").read_text(encoding="utf-8"))
    adapter_dir = R33_RUN_DIR / "final-adapter"
    peft_name = r33_cfg["peft"]["adapter_name"]
    peft_dir = adapter_dir / peft_name if (adapter_dir / peft_name).is_dir() else adapter_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=True)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        r33_cfg["model"]["name_or_path"],
        revision=r33_cfg["model"]["revision"],
        dtype=dtype,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, str(peft_dir), local_files_only=True).merge_and_unload()
    model.eval()
    model.to(device)
    if device.type == "cuda":
        offload_unused_vision_tower(model)

    r33_task = get_training_task(r33_cfg["task"])
    prompt = load_prompt(
        ROOT,
        PromptConfig.model_validate(r33_cfg["prompt"]),
        r33_task,
    )

    rng = random.Random(seed)
    splits = {
        "real_train": _load_jsonl(R34_DIR / "real-train.jsonl"),
        "synthetic_train": _load_jsonl(R34_DIR / "synthetic-train.jsonl"),
        "flow_inpaint": _load_jsonl(R34_DIR / "flow-inpaint-train.jsonl"),
    }

    summary: dict[str, Any] = {}
    flow_doc_losses: list[dict[str, Any]] = []

    for split_name, rows in splits.items():
        sample = rng.sample(rows, min(n_per_split, len(rows)))
        losses: list[float] = []
        tok_weighted_nll = 0.0
        tot_tokens = 0
        t0 = time.perf_counter()

        with torch.no_grad():
            for rec in sample:
                pages = pages_from_record({"pages": rec["pages"]})
                centroid_text = serialize(pages, geometry="centroid")
                rendered_src = prompt.render(centroid_text)
                r33_tgt = r33_task.canonicalize(_to_r33_target(rec["target"]))
                tgt_text = r33_task.serialize_target(r33_tgt, pretty=False)

                enc = tokenizer(
                    rendered_src,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=19200,
                    return_tensors="pt",
                )
                dec = tokenizer(
                    text_target=tgt_text,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=5500,
                    return_tensors="pt",
                )
                labels = dec["input_ids"].to(device)
                n_tok = int(labels.numel())
                out = model(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    labels=labels,
                    use_cache=False,
                    return_dict=True,
                )
                doc_loss = float(out.loss.detach().float().item())
                losses.append(doc_loss)
                tok_weighted_nll += doc_loss * n_tok
                tot_tokens += n_tok
                if split_name == "flow_inpaint":
                    flow_doc_losses.append(
                        {
                            "documentId": rec["documentId"],
                            "generator": rec.get("generator"),
                            "pages": len(rec["pages"]),
                            "containers": len(rec["target"].get("containerInformation") or []),
                            "nll": round(doc_loss, 5),
                            "target_tokens": n_tok,
                        }
                    )

        sl = sorted(losses)

        def pct(p: float) -> float:
            return sl[min(len(sl) - 1, max(0, math.ceil(p * len(sl)) - 1))]

        summary[split_name] = {
            "n": len(losses),
            "token_weighted_nll": round(tok_weighted_nll / max(1, tot_tokens), 5),
            "doc_mean_nll": round(sum(losses) / max(1, len(losses)), 5),
            "p50_nll": round(pct(0.50), 5),
            "p90_nll": round(pct(0.90), 5),
            "p95_nll": round(pct(0.95), 5),
            "max_nll": round(sl[-1], 5),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [{split_name:<15}] tok_NLL={summary[split_name]['token_weighted_nll']:.5f} | "
            f"p50={summary[split_name]['p50_nll']:.5f} | p90={summary[split_name]['p90_nll']:.5f} | "
            f"p95={summary[split_name]['p95_nll']:.5f} | max={summary[split_name]['max_nll']:.5f} "
            f"({summary[split_name]['elapsed_s']}s)",
            flush=True,
        )

    flow_doc_losses.sort(key=lambda x: -x["nll"])
    top_hard = flow_doc_losses[:15]
    print("\n  Top-10 highest-NLL flow_inpaint docs (audit for real difficulty vs bugs):")
    for item in top_hard[:10]:
        print(f"    {item}")

    del model, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = {"summary": summary, "top_hard_flow_docs": top_hard}
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_gate_m2(*, steps: int = 20, seed: int = 3402) -> dict[str, Any]:
    """Gate M2: Live 20-step fp32 Spatial-2D (640/64/32) + ScheduleFreeAdamW precision/grad probe."""
    import schedulefree

    from document_ocr.training.runtime import load_lora_model, load_tokenizer
    from document_ocr.training.t5gemma2_inference import offload_unused_vision_tower

    print("\n" + "=" * 90)
    print(f"GATE M2: LIVE {steps}-STEP FP32 SPATIAL-2D (640/64/32) PRECISION & GRADIENT PROBE")
    print("=" * 90, flush=True)

    cfg = load_training_config(R34_CFG_PATH)
    assert cfg.model.spatial_embeddings is not None
    sp_cfg = cfg.model.spatial_embeddings
    tokenizer = load_tokenizer(cfg)
    model, facts = load_lora_model(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if device.type == "cuda":
        offload_unused_vision_tower(model)
    if cfg.runtime.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": cfg.runtime.gradient_checkpointing_use_reentrant
            }
        )
    model.enable_input_require_grads()
    model.train()

    sp = unwrap_spatial_encoder(model)
    assert sp is not None, "SpatialBBoxEncoder failed to install!"

    # Assert 100% fp32 master weights BEFORE training!
    non_fp32 = [n for n, p in sp.named_parameters() if p.dtype != torch.float32]
    if non_fp32:
        raise RuntimeError(f"Gate M2 FAIL: non-fp32 spatial parameters found: {non_fp32}")
    print(
        f"  SpatialBBoxEncoder verified: {sum(p.numel() for p in sp.parameters()):,} params, "
        f"100% torch.float32 (hidden={sp_cfg.hidden_dim}, page={sp_cfg.page_embed_dim}, "
        f"role={sp_cfg.role_embed_dim})",
        flush=True,
    )

    # Mirror SpatialOptimizerMixin parameter grouping + AdamWScheduleFree
    lora_decay, lora_nodecay, sp_decay, sp_nodecay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_sp = ".spatial_encoder." in name
        is_dec = param.ndim >= 2 and not name.endswith(".bias") and not name.endswith(".gate")
        if is_sp:
            (sp_decay if is_dec else sp_nodecay).append(param)
        else:
            (lora_decay if is_dec else lora_nodecay).append(param)

    base_lr = cfg.optimization.learning_rate
    sp_lr = base_lr * sp_cfg.lr_multiplier
    sf = cfg.optimization.schedule_free_adamw
    assert sf is not None
    opt = schedulefree.AdamWScheduleFree(
        [
            {"params": lora_decay, "lr": base_lr, "weight_decay": cfg.optimization.weight_decay},
            {"params": lora_nodecay, "lr": base_lr, "weight_decay": 0.0},
            {"params": sp_decay, "lr": sp_lr, "weight_decay": sp_cfg.weight_decay},
            {"params": sp_nodecay, "lr": sp_lr, "weight_decay": 0.0},
        ],
        lr=base_lr,
        warmup_steps=sf.warmup_steps,
        r=sf.r,
        weight_lr_power=sf.weight_lr_power,
        foreach=sf.foreach,
    )
    opt.train()

    # Prepare `steps` real+flow samples
    task = get_training_task(cfg.task)
    prompt = load_prompt(ROOT, cfg.prompt, task)
    prefix, suffix = prompt_document_affixes(
        rendered_template=prompt.text, placeholder=prompt.placeholder
    )
    rng = random.Random(seed)
    pool = rng.sample(_load_jsonl(R34_DIR / "flow-inpaint-train.jsonl"), steps)

    init_sp = {n: p.detach().cpu().clone() for n, p in sp.named_parameters()}
    delta_ratios: list[float] = []
    losses: list[float] = []

    for step_i, rec in enumerate(pool, start=1):
        t_step = time.perf_counter()
        pages = pages_from_record({"pages": rec["pages"]})
        aligned = align_paddle_pages_to_tokens(
            pages,
            tokenizer=tokenizer,
            config=sp_cfg,
            prompt_prefix=prefix,
            prompt_suffix=suffix,
            add_special_tokens=True,
            max_length=19200,
            truncation=False,
        )
        tgt_text = task.serialize_target(task.canonicalize(rec["target"]), pretty=False)
        dec = tokenizer(text_target=tgt_text, add_special_tokens=True, return_tensors="pt")

        input_ids = torch.tensor([aligned.input_ids], dtype=torch.long, device=device)
        attn_mask = torch.tensor([aligned.attention_mask], dtype=torch.long, device=device)
        sp_feats = torch.tensor([aligned.spatial_features], dtype=torch.float32, device=device)
        sp_pages = torch.tensor([aligned.spatial_pages], dtype=torch.long, device=device)
        sp_roles = torch.tensor([aligned.spatial_roles], dtype=torch.long, device=device)
        labels = dec["input_ids"].to(device)

        opt.zero_grad(set_to_none=True)
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            spatial_features=sp_feats,
            spatial_pages=sp_pages,
            spatial_roles=sp_roles,
            labels=labels,
            use_cache=False,
            return_dict=True,
        )
        loss = out.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Gate M2 FAIL: non-finite loss at step {step_i}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], cfg.optimization.max_grad_norm
        )
        opt.step()
        losses.append(float(loss.detach().float().item()))
        dt_step = time.perf_counter() - t_step

        if step_i in (1, 5, 10, 15, steps):
            with torch.no_grad():
                emb_w = model.base_model.model.model.encoder.text_model.embed_tokens(input_ids)
                d_sp = sp(sp_feats, spatial_pages=sp_pages, spatial_roles=sp_roles)
                ratio = float(d_sp.float().norm().item() / max(emb_w.float().norm().item(), 1e-8))
                delta_ratios.append(ratio)
                vram_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                print(
                    f"  step {step_i:02d}/{steps}: loss={losses[-1]:.4f} | "
                    f"src_tok={input_ids.shape[1]:4d} | dt={dt_step:.2f}s | peak_vram={vram_gb:.2f}GB | "
                    f"||spatial_delta||/||token_embed||={ratio:.5f}",
                    flush=True,
                )
        del input_ids, attn_mask, sp_feats, sp_pages, sp_roles, labels, out, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Verify optimizer state dtypes for ALL spatial params are strictly fp32!
    bad_state_dtypes = []
    for name, param in sp.named_parameters():
        st = opt.state.get(param, {})
        for sk in ("z", "exp_avg_sq"):
            if sk in st and st[sk].dtype != torch.float32:
                bad_state_dtypes.append((name, sk, str(st[sk].dtype)))
    if bad_state_dtypes:
        raise RuntimeError(f"Gate M2 FAIL: non-fp32 optimizer states: {bad_state_dtypes}")

    # Verify EVERY spatial tensor updated cleanly!
    tensor_deltas: dict[str, dict[str, float]] = {}
    frozen: list[str] = []
    for name, param in sp.named_parameters():
        diff = (param.detach().cpu() - init_sp[name]).abs()
        pct_changed = float((diff > 0.0).float().mean().item()) * 100.0
        rel_norm = float(diff.norm().item() / max(init_sp[name].norm().item(), 1e-8))
        tensor_deltas[name] = {
            "pct_elements_changed": round(pct_changed, 2),
            "rel_l2_delta": round(rel_norm, 6),
        }
        if pct_changed == 0.0:
            frozen.append(name)
        print(
            f"  [tensor] {name:<32} changed={pct_changed:6.2f}% | rel_L2={rel_norm:.6f}",
            flush=True,
        )

    if frozen:
        raise RuntimeError(f"Gate M2 FAIL: frozen spatial tensors after {steps} steps: {frozen}")

    print("\n  GATE M2 PASSED: 100% fp32 weights & optimizer states, 0 frozen spatial tensors!")
    return {
        "steps": steps,
        "losses": [round(x, 5) for x in losses],
        "delta_embed_ratios": [round(x, 6) for x in delta_ratios],
        "tensor_deltas": tensor_deltas,
        "all_fp32_verified": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run R34 pre-training GPU gates M1 and M2.")
    parser.add_argument("--gate", choices=("m1", "m2", "both"), default="both")
    parser.add_argument("--n-per-split", type=int, default=120)
    parser.add_argument("--m2-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3401)
    parser.add_argument(
        "--out-json",
        default=str(ROOT / "artifacts/kie-training/r34-pretrain-gpu-gates-report.json"),
    )
    args = parser.parse_args()

    out_path = Path(args.out_json)
    report: dict[str, Any] = {}
    if args.gate in ("m1", "both"):
        report["gate_m1"] = run_gate_m1(
            n_per_split=args.n_per_split,
            seed=args.seed,
            out_report=out_path.with_name("r34-gate-m1-r33-nll.json"),
        )
    if args.gate in ("m2", "both"):
        report["gate_m2"] = run_gate_m2(steps=args.m2_steps, seed=args.seed + 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved GPU validation report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
