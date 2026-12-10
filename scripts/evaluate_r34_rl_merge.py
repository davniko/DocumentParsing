"""Formalized SFT-anchored RL task-vector merge evaluator and fail-closed exporter.

Supports BOTH RL adapter regimes:
  1. Continued SFT LoRA (`init.merge_sft_adapter_into_reference=false`):
     Both parents share the SFT adapter rank/keys (`W_a - W_sft`, `W_b - W_sft`).
     Computes parameter-space geometry + exact `BA` cross-term error and exports a
     rank-preserved single PEFT adapter + `spatial-encoder/` sidecar.
  2. Fresh Residual RL LoRA (`init.merge_sft_adapter_into_reference=true`):
     Both parents are fresh lower-rank residual adapters (`s_rl * B_rl @ A_rl`) trained
     on top of merged SFT weights. Evaluates exact zero-cross-term-error full-matrix merges
     `alpha_a * (s_a B_a A_a) + alpha_b * (s_b B_b A_b)` on top of the merged SFT base,
     and exports a **bit-exact lossless fused single PEFT adapter** (`r = r_sft + r_a (+ r_b)`)
     + `spatial-encoder/` sidecar ready for unmodified base-model PEFT / vLLM serving.

Promotion Gate (fail-closed):
  `JSON == 1.0`, `Schema >= SFT`, and `CompF1 >= max(SFT, parent_a, parent_b) + min_gain`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from document_ocr.training.constrained_decoding import ConstrainedJsonDecoderFactory  # noqa: E402
from document_ocr.training.data import inspect_dataset  # noqa: E402
from document_ocr.training.grpo_config import load_grpo_training_config  # noqa: E402
from document_ocr.training.grpo_trainer import (  # noqa: E402
    LoraBaseWeightSnapshot,
    build_grpo_prompt_pool,
    capture_lora_base_snapshots,
    evaluate_grpo_checkpoint,
    load_grpo_policy_model,
)
from document_ocr.training.lora_merge import (  # noqa: E402
    TaskVectorGeometry,
    build_merged_tensors,
    compute_fresh_rl_task_vector_geometry,
    compute_slerp_coefficients,
    compute_task_vector_geometry,
    fuse_sft_and_fresh_rl_adapters,
    lora_scaling_from_config,
)
from document_ocr.training.prompting import load_prompt  # noqa: E402
from document_ocr.training.tasks import get_training_task  # noqa: E402


@dataclass(frozen=True, slots=True)
class MergeCandidate:
    """Named linear SFT-anchored task-vector merge specification."""

    name: str
    alpha_a: float
    alpha_b: float


def resolve_adapter_file(checkpoint_or_file: Path) -> Path:
    """Resolve `adapter_model.safetensors` from a checkpoint directory or direct file path."""

    path = checkpoint_or_file.resolve()
    if path.is_file() and path.name == "adapter_model.safetensors":
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Adapter checkpoint path does not exist: {path}")
    direct = path / "adapter_model.safetensors"
    if direct.is_file():
        return direct
    matches = sorted(path.rglob("adapter_model.safetensors"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 adapter_model.safetensors under {path}, found {len(matches)}"
        )
    return matches[0]


def load_adapter_config(adapter_file: Path) -> dict[str, Any]:
    """Load the sibling `adapter_config.json` next to `adapter_model.safetensors`."""

    cfg_path = adapter_file.parent / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json next to {adapter_file}")
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {cfg_path}")
    return payload


def load_safetensors_fp32(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.dtype]]:
    """Load safetensors in fp32 while recording original storage dtypes."""

    raw = load_file(str(path))
    tensors = {key: value.float() for key, value in raw.items()}
    dtypes = {key: value.dtype for key, value in raw.items()}
    return tensors, dtypes


def load_into_policy_model(
    model: torch.nn.Module,
    policy_adapter_name: str,
    merged_weights: dict[str, torch.Tensor],
) -> None:
    """Copy merged fp32 weights into the live PEFT policy adapter + spatial encoder."""

    matched = 0
    with torch.no_grad():
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            skey = pname.replace(f".{policy_adapter_name}.", ".").replace(".modules_to_save.", ".")
            if skey not in merged_weights:
                raise KeyError(f"Could not map live parameter {pname!r} -> {skey!r}")
            param.data.copy_(merged_weights[skey].to(device=param.device, dtype=param.dtype))
            matched += 1
    if matched == 0:
        raise RuntimeError("No trainable parameters matched when loading merged weights")


def _load_spatial_only_into_policy_model(
    model: torch.nn.Module,
    policy_adapter_name: str,
    spatial_weights: dict[str, torch.Tensor],
) -> None:
    """Update only live `spatial_encoder` weights in-place for fresh-RL candidate evaluation."""

    with torch.no_grad():
        for pname, param in model.named_parameters():
            if not param.requires_grad or ".spatial_encoder." not in pname:
                continue
            skey = pname.replace(f".{policy_adapter_name}.", ".").replace(".modules_to_save.", ".")
            if skey not in spatial_weights:
                raise KeyError(f"Could not map live spatial parameter {pname!r} -> {skey!r}")
            param.data.copy_(spatial_weights[skey].to(device=param.device, dtype=param.dtype))


@contextmanager
def _zero_drift_fresh_rl_delta_context(
    snapshots: Sequence[LoraBaseWeightSnapshot],
    *,
    weights_a: dict[str, torch.Tensor],
    scale_a: float,
    weights_b: dict[str, torch.Tensor],
    scale_b: float,
    alpha_a: float,
    alpha_b: float,
) -> Iterator[tuple[float]]:
    """Temporarily apply exact `alpha_a*(s_a B_a A_a) + alpha_b*(s_b B_b A_b)` on merged SFT base."""

    applied: list[LoraBaseWeightSnapshot] = []
    sq_norm = 0.0
    try:
        with torch.no_grad():
            for snap in snapshots:
                key_a = f"{snap.name}.lora_A.weight"
                key_b = f"{snap.name}.lora_B.weight"
                if key_a not in weights_a or key_b not in weights_a:
                    raise KeyError(
                        f"Snapshot module {snap.name!r} missing in fresh RL weights ({key_a!r})"
                    )
                delta = torch.zeros_like(snap.base_weight, dtype=torch.float32, device="cpu")
                if abs(alpha_a) > 1e-12:
                    delta = delta + (alpha_a * scale_a) * (weights_a[key_b] @ weights_a[key_a])
                if abs(alpha_b) > 1e-12:
                    delta = delta + (alpha_b * scale_b) * (weights_b[key_b] @ weights_b[key_a])
                sq_norm += float((delta * delta).sum().item())
                merged = (
                    snap.base_weight.float() + delta.to(device=snap.base_weight.device)
                ).to(dtype=snap.base_weight.dtype)
                snap.module.get_base_layer().weight.copy_(merged)
                snap.module.enable_adapters(False)
                applied.append(snap)
        yield (math.sqrt(sq_norm),)
    finally:
        with torch.no_grad():
            for snap in applied:
                snap.module.get_base_layer().weight.copy_(snap.base_weight)
                snap.module.enable_adapters(True)


def export_merged_checkpoint(
    *,
    output_dir: Path,
    merged_weights: dict[str, torch.Tensor],
    original_dtypes: dict[str, torch.dtype],
    adapter_config: dict[str, Any],
    sft_spatial_dir: Path | None,
    report: dict[str, Any],
) -> None:
    """Export standalone PEFT adapter + `spatial-encoder/` sidecar + provenance report."""

    output_dir.mkdir(parents=True, exist_ok=True)
    save_payload = {
        key: tensor.to(dtype=original_dtypes.get(key, torch.float32)).cpu().contiguous()
        for key, tensor in merged_weights.items()
    }
    save_file(save_payload, str(output_dir / "adapter_model.safetensors"))
    (output_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if sft_spatial_dir is not None and (sft_spatial_dir / "spatial_encoder_config.json").is_file():
        sp_out = output_dir / "spatial-encoder"
        sp_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            sft_spatial_dir / "spatial_encoder_config.json",
            sp_out / "spatial_encoder_config.json",
        )
        prefix = "base_model.model.model.encoder.text_model.spatial_encoder."
        sp_tensors = {
            key[len(prefix) :]: save_payload[key]
            for key in save_payload
            if key.startswith(prefix)
        }
        if not sp_tensors:
            raise RuntimeError("Expected spatial_encoder tensors in merged adapter payload")
        save_file(sp_tensors, str(sp_out / "spatial_encoder.safetensors"))

    (output_dir / "merge-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SFT-anchored RL task-vector merges and apply fail-closed export."
    )
    parser.add_argument(
        "--eval-config", type=Path, default=None, help="GRPO YAML config for eval."
    )
    parser.add_argument("--sft-adapter", type=Path, required=True, help="SFT anchor adapter dir.")
    parser.add_argument("--parent-a", type=Path, required=True, help="Parent A checkpoint dir.")
    parser.add_argument("--parent-b", type=Path, default=None, help="Parent B checkpoint dir.")
    parser.add_argument("--label-a", default="ParentA", help="Display label for parent A.")
    parser.add_argument("--label-b", default="ParentB", help="Display label for parent B.")
    parser.add_argument(
        "--fuse-single-arm",
        action="store_true",
        help="Skip eval and losslessly fuse SFT + single fresh RL parent-a into --export-best-dir.",
    )
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="Also evaluate asymmetric SLERP tilts (t=0.35, 0.65) alongside SLERP(0.5) & 0.7+0.7.",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0.0002,
        help="Minimum CompF1 gain over max(SFT, A, B) required for fail-closed promotion.",
    )
    parser.add_argument(
        "--export-best-dir",
        type=Path,
        default=None,
        help="Optional directory to export the winning merged (or single-fused) checkpoint.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional JSON path to write the full merge evaluation report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()

    sft_file = resolve_adapter_file(args.sft_adapter)
    parent_a_file = resolve_adapter_file(args.parent_a)
    sft_cfg = load_adapter_config(sft_file)
    cfg_a = load_adapter_config(parent_a_file)
    w_sft, dtypes = load_safetensors_fp32(sft_file)
    w_a, _ = load_safetensors_fp32(parent_a_file)

    if args.fuse_single_arm:
        if args.export_best_dir is None:
            raise ValueError("--fuse-single-arm requires --export-best-dir")
        fused_w, fused_cfg, norm_l, norm_s = fuse_sft_and_fresh_rl_adapters(
            sft_weights=w_sft,
            sft_config=sft_cfg,
            rl_components=[(1.0, w_a, cfg_a)],
        )
        sft_sp_dir = sft_file.parent.parent / "spatial-encoder"
        report = {
            "schema_version": 1,
            "mode": "lossless_single_arm_fusion",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "sft_adapter": str(sft_file),
            "rl_adapter": str(parent_a_file),
            "fused_rank": int(fused_cfg["r"]),
            "rl_delta_frobenius_norm": round(norm_l, 6),
            "spatial_drift_norm": round(norm_s, 6),
        }
        export_merged_checkpoint(
            output_dir=args.export_best_dir.resolve(),
            merged_weights=fused_w,
            original_dtypes=dtypes,
            adapter_config=fused_cfg,
            sft_spatial_dir=sft_sp_dir if sft_sp_dir.is_dir() else None,
            report=report,
        )
        print(
            f"[FUSED SINGLE ADAPTER] r={fused_cfg['r']} (||dW_rl||_F={norm_l:.5f}, "
            f"||dS||_2={norm_s:.5f}) -> {args.export_best_dir.resolve()}",
            flush=True,
        )
        return 0

    if args.eval_config is None or args.parent_b is None:
        raise ValueError("Merge evaluation requires both --eval-config and --parent-b")

    cfg = load_grpo_training_config(args.eval_config.resolve())
    if cfg.model.spatial_embeddings is not None and not cfg.init.train_spatial_encoder:
        cfg = cfg.model_copy(
            update={"init": cfg.init.model_copy(update={"train_spatial_encoder": True})}
        )

    parent_b_file = resolve_adapter_file(args.parent_b)
    cfg_b = load_adapter_config(parent_b_file)
    w_b, _ = load_safetensors_fp32(parent_b_file)
    fresh_rl_mode = bool(cfg.init.merge_sft_adapter_into_reference)

    if fresh_rl_mode:
        geom = compute_fresh_rl_task_vector_geometry(w_sft, w_a, cfg_a, w_b, cfg_b)
        scale_a = lora_scaling_from_config(cfg_a)
        scale_b = lora_scaling_from_config(cfg_b)
    else:
        if int(cfg_a["r"]) != int(sft_cfg["r"]) or int(cfg_b["r"]) != int(sft_cfg["r"]):
            raise ValueError(
                "Continued-SFT merge requires matching LoRA rank across SFT and both parents; "
                f"got sft={sft_cfg['r']}, a={cfg_a['r']}, b={cfg_b['r']}"
            )
        geom = compute_task_vector_geometry(w_sft, w_a, w_b)
        scale_a = scale_b = 0.0

    mode_tag = "FRESH-RL EXACT FULL-MATRIX" if fresh_rl_mode else "CONTINUED-SFT TASK-VECTOR"
    print("\n" + "=" * 102)
    print(f"[POST-RL MERGE AUDIT ({mode_tag})] {args.label_a}  +  {args.label_b}")
    print(
        f"  LoRA    : ||dA||={geom.lora_norm_a:.5f} ||dB||={geom.lora_norm_b:.5f} | "
        f"cos={geom.lora_cosine:+.4f} | sign_agree={100.0 * geom.lora_sign_agreement:.2f}% | "
        f"BA_cross_err={geom.cross_term_rel_error_pct:.4f}%"
    )
    print(
        f"  Spatial : ||dA||={geom.spatial_norm_a:.5f} ||dB||={geom.spatial_norm_b:.5f} | "
        f"cos={geom.spatial_cosine:+.4f}"
    )
    print("=" * 102, flush=True)

    a_50, b_50 = compute_slerp_coefficients(
        geom.lora_norm_a, geom.lora_norm_b, geom.lora_cosine, t=0.5
    )
    candidates: list[MergeCandidate] = [
        MergeCandidate("SFT Anchor (0.0 + 0.0)", 0.0, 0.0),
        MergeCandidate(f"{args.label_a} Only (1.0 + 0.0)", 1.0, 0.0),
        MergeCandidate(f"{args.label_b} Only (0.0 + 1.0)", 0.0, 1.0),
        MergeCandidate(f"SLERP(0.5) ({a_50:.3f} + {b_50:.3f})", a_50, b_50),
        MergeCandidate("Additive (0.700 + 0.700)", 0.7, 0.7),
    ]
    if args.full_grid:
        a_35, b_35 = compute_slerp_coefficients(
            geom.lora_norm_a, geom.lora_norm_b, geom.lora_cosine, t=0.35
        )
        a_65, b_65 = compute_slerp_coefficients(
            geom.lora_norm_a, geom.lora_norm_b, geom.lora_cosine, t=0.65
        )
        candidates.extend(
            [
                MergeCandidate(f"SLERP(0.35) ({a_35:.3f} + {b_35:.3f})", a_35, b_35),
                MergeCandidate(f"SLERP(0.65) ({a_65:.3f} + {b_65:.3f})", a_65, b_65),
            ]
        )

    task = get_training_task(cfg.task)
    prompt = load_prompt(PROJECT_ROOT, cfg.prompt, task)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.tokenizer_name_or_path,
        revision=cfg.model.tokenizer_revision,
        local_files_only=True,
        use_fast=True,
    )
    records, _ = inspect_dataset(project_root=PROJECT_ROOT, config=cfg, prompt=prompt, task=task)  # type: ignore[arg-type]
    eval_pool = build_grpo_prompt_pool(
        records=records["validation"],
        tokenizer=tokenizer,
        config=cfg,
        prompt=prompt,
        project_root=PROJECT_ROOT,
        apply_difficulty_filter=False,
    )
    model, _ = load_grpo_policy_model(project_root=PROJECT_ROOT, config=cfg, device=device)
    lora_snaps = capture_lora_base_snapshots(model)
    constrained_factory = ConstrainedJsonDecoderFactory(tokenizer=tokenizer, task=task)

    results: list[dict[str, Any]] = []
    print(
        f"  {'Candidate':34s} | {'||dL||':6s} | {'||dS||':6s} | {'CompF1':6s} | "
        f"{'FieldF1':7s} | {'RelF1':6s} | {'CatF1':6s} | {'ExEM':6s} | {'JSON':6s} | {'Schm':6s}",
        flush=True,
    )
    print("  " + "-" * 108, flush=True)

    for cand in candidates:
        t0 = time.perf_counter()
        if fresh_rl_mode:
            sp_merged, _, norm_s = build_merged_tensors(
                {k: v for k, v in w_sft.items() if "spatial_encoder" in k},
                w_a,
                w_b,
                alpha_a=cand.alpha_a,
                alpha_b=cand.alpha_b,
            )
            _load_spatial_only_into_policy_model(model, cfg.peft.adapter_name, sp_merged)
            with _zero_drift_fresh_rl_delta_context(
                lora_snaps,
                weights_a=w_a,
                scale_a=scale_a,
                weights_b=w_b,
                scale_b=scale_b,
                alpha_a=cand.alpha_a,
                alpha_b=cand.alpha_b,
            ) as (norm_l,):
                metrics = evaluate_grpo_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    examples=eval_pool,
                    task=task,
                    config=cfg,
                    device=device,
                    lora_snapshots=None,
                    predictions_output_path=None,
                    constrained_factory=constrained_factory,
                )
        else:
            merged_w, norm_l, norm_s = build_merged_tensors(
                w_sft, w_a, w_b, alpha_a=cand.alpha_a, alpha_b=cand.alpha_b
            )
            load_into_policy_model(model, cfg.peft.adapter_name, merged_w)
            metrics = evaluate_grpo_checkpoint(
                model=model,
                tokenizer=tokenizer,
                examples=eval_pool,
                task=task,
                config=cfg,
                device=device,
                lora_snapshots=lora_snaps,
                predictions_output_path=None,
                constrained_factory=constrained_factory,
            )
        dt = time.perf_counter() - t0
        row = {
            "name": cand.name,
            "alpha_a": round(cand.alpha_a, 6),
            "alpha_b": round(cand.alpha_b, 6),
            "lora_drift_norm": round(norm_l, 6),
            "spatial_drift_norm": round(norm_s, 6),
            "eval_seconds": round(dt, 2),
            "metrics": metrics,
        }
        results.append(row)
        print(
            f"  {cand.name[:34]:34s} | {norm_l:6.4f} | {norm_s:6.4f} | "
            f"{float(metrics['extraction_composite_f1']):6.4f} | "
            f"{float(metrics['field_value_f1']):7.4f} | "
            f"{float(metrics['cargo_relation_f1']):6.4f} | "
            f"{float(metrics['category_value_f1']):6.4f} | "
            f"{float(metrics['canonical_exact_match']):6.4f} | "
            f"{float(metrics['json_valid']):6.4f} | "
            f"{float(metrics['schema_valid']):6.4f}",
            flush=True,
        )

    sft_metrics = results[0]["metrics"]
    parent_best_comp = max(
        float(results[0]["metrics"]["extraction_composite_f1"]),
        float(results[1]["metrics"]["extraction_composite_f1"]),
        float(results[2]["metrics"]["extraction_composite_f1"]),
    )
    sft_schema = float(sft_metrics["schema_valid"])
    merge_rows = results[3:]
    qualifying = [
        row
        for row in merge_rows
        if float(row["metrics"]["json_valid"]) >= 1.0 - 1e-9
        and float(row["metrics"]["schema_valid"]) >= sft_schema - 1e-9
    ]
    winner: dict[str, Any] | None = None
    promoted = False
    if qualifying:
        winner = max(qualifying, key=lambda r: float(r["metrics"]["extraction_composite_f1"]))
        promoted = float(winner["metrics"]["extraction_composite_f1"]) >= (
            parent_best_comp + float(args.min_gain)
        )

    report = {
        "schema_version": 1,
        "merge_regime": "fresh_rl_exact_full_matrix" if fresh_rl_mode else "continued_sft_param",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "eval_config": str(args.eval_config.resolve()),
        "sft_adapter": str(sft_file),
        "parent_a": str(parent_a_file),
        "parent_b": str(parent_b_file),
        "label_a": args.label_a,
        "label_b": args.label_b,
        "geometry": {
            "lora_norm_a": round(geom.lora_norm_a, 6),
            "lora_norm_b": round(geom.lora_norm_b, 6),
            "lora_cosine": round(geom.lora_cosine, 6),
            "lora_sign_agreement": round(geom.lora_sign_agreement, 6),
            "spatial_norm_a": round(geom.spatial_norm_a, 6),
            "spatial_norm_b": round(geom.spatial_norm_b, 6),
            "spatial_cosine": round(geom.spatial_cosine, 6),
            "cross_term_rel_error_pct": round(geom.cross_term_rel_error_pct, 6),
        },
        "best_non_merge_comp_f1": round(parent_best_comp, 6),
        "min_gain_threshold": float(args.min_gain),
        "promoted_merge": winner["name"] if (promoted and winner is not None) else None,
        "gate_passed": promoted,
        "candidates": results,
        "total_seconds": round(time.perf_counter() - t_all, 2),
    }

    if promoted and winner is not None:
        win_comp = float(winner["metrics"]["extraction_composite_f1"])
        print(
            f"\n[MERGE GATE PASSED] {winner['name']} achieved CompF1={win_comp:.4f} "
            f"(+{win_comp - parent_best_comp:.4f} vs best single arm {parent_best_comp:.4f}).",
            flush=True,
        )
        if args.export_best_dir is not None:
            sft_sp_dir = sft_file.parent.parent / "spatial-encoder"
            if fresh_rl_mode:
                merged_w, export_cfg, _, _ = fuse_sft_and_fresh_rl_adapters(
                    sft_weights=w_sft,
                    sft_config=sft_cfg,
                    rl_components=[
                        (float(winner["alpha_a"]), w_a, cfg_a),
                        (float(winner["alpha_b"]), w_b, cfg_b),
                    ],
                )
            else:
                merged_w, _, _ = build_merged_tensors(
                    w_sft,
                    w_a,
                    w_b,
                    alpha_a=float(winner["alpha_a"]),
                    alpha_b=float(winner["alpha_b"]),
                )
                export_cfg = cfg_a
            export_merged_checkpoint(
                output_dir=args.export_best_dir.resolve(),
                merged_weights=merged_w,
                original_dtypes=dtypes,
                adapter_config=export_cfg,
                sft_spatial_dir=sft_sp_dir if sft_sp_dir.is_dir() else None,
                report=report,
            )
            print(
                f"  Exported winning lossless single adapter (r={export_cfg['r']}) to: "
                f"{args.export_best_dir.resolve()}",
                flush=True,
            )
    else:
        best_m = (
            float(winner["metrics"]["extraction_composite_f1"]) if winner is not None else 0.0
        )
        print(
            f"\n[MERGE GATE FAIL-CLOSED] Best merge CompF1={best_m:.4f} did not exceed "
            f"best single arm {parent_best_comp:.4f} + {args.min_gain:.4f}; keep best single arm.",
            flush=True,
        )

    if args.report_out is not None:
        out_path = args.report_out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"  Wrote merge report: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
