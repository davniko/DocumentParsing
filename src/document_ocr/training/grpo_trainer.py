"""Encoder-Decoder Dr. GRPO / Span-Dr.GRPO RLVR trainer and difficulty scorer.

Designed around T5Gemma 2's encoder-decoder advantage:
  1. Encodes each document prompt ONCE into `encoder_outputs` (with full support for
     both text-centroid inputs and Pillar-1 learned 2D spatial embeddings) and rolls
     out `G` completions over the lightweight 270M decoder only.
  2. Merges the SFT LoRA adapter into the frozen reference base and attaches a fresh
     RL LoRA so `model.disable_adapter()` yields the exact zero-VRAM reference policy.
  3. Supports optional vLLM rollout generation while ALWAYS recomputing exact PyTorch
     `old_log_probs` and `ref_log_probs` before PPO updates (zero off-policy drift).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json, atomic_write_bytes
from document_ocr.hashing import canonical_json_bytes, sha256_file
from document_ocr.spatial_inputs.paddle import pages_from_record
from document_ocr.training.config import resolve_config_path
from document_ocr.training.data import NormalizedRecord, inspect_dataset
from document_ocr.training.grpo_config import (
    GrpoRolloutConfig,
    GrpoSamplingConfig,
    GrpoTrainingConfig,
    parse_grpo_training_config,
)
from document_ocr.training.grpo_rewards import (
    GroupAdvantageResult,
    compute_group_advantages,
    score_rollout,
)
from document_ocr.training.metrics import structured_metrics
from document_ocr.training.prompting import PromptTemplate
from document_ocr.training.spatial_alignment import (
    SPATIAL_FEATURE_DIM,
    align_paddle_pages_to_tokens,
    prompt_document_affixes,
    validate_aligned_spatial_tokens,
)
from document_ocr.training.t5gemma2_inference import (
    build_repetition_loop_stopping_criteria,
    offload_unused_vision_tower,
    plan_token_budget_batches,
)
from document_ocr.training.tasks import TrainingTask

_PROHIBITED_ADAPTER_PATHS = ("vision_tower", "multi_modal_projector")
_SFT_REF_ADAPTER_NAME = "__grpo_sft_ref__"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _format_duration_compact(seconds: float) -> str:
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _format_grpo_step_log(
    *,
    step: int,
    max_steps: int,
    epoch: int,
    step_seconds: float,
    avg_step_seconds: float,
    elapsed_seconds: float,
    eta_seconds: float,
    payload: Mapping[str, Any],
) -> str:
    pct = 100.0 * step / max(max_steps, 1)
    signals = payload.get("signals")
    sig = signals if isinstance(signals, Mapping) else {}
    sig_parts = [
        f"{label}={float(sig[key]):.3f}"
        for key, label in (
            ("json_valid", "json"),
            ("schema_valid", "schm"),
            ("field_f1", "f1"),
            ("cargo_relation_f1", "rel"),
            ("category_f1", "cat"),
            ("hallucination_rate", "hall"),
        )
        if key in sig
    ]
    sig_suffix = (" | " + " ".join(sig_parts)) if sig_parts else ""
    return (
        f"[grpo step {step:3d}/{max_steps} ({pct:5.1f}%) | ep {epoch} | "
        f"{step_seconds:4.1f}s (avg {avg_step_seconds:4.1f}s) | "
        f"elap {_format_duration_compact(elapsed_seconds)} | "
        f"ETA {_format_duration_compact(eta_seconds)}] "
        f"lr={float(payload['lr']):.2e} "
        f"R={float(payload['reward_mean']):.4f} "
        f"loss={float(payload['policy_loss']):+.5f} "
        f"kl={float(payload['kl_div']):.5f} "
        f"H={float(payload['entropy']):.4f} "
        f"clip={float(payload['clip_frac_high']):.3f} "
        f"skip={int(payload['skipped_zero_var_groups'])} "
        f"loop={int(payload['loop_stopped_rollouts'])}"
        f"{sig_suffix}"
    )


def _format_grpo_eval_log(
    *,
    step: int,
    eval_seconds: float,
    metrics: Mapping[str, float],
    is_best: bool = False,
) -> str:
    best_tag = " *NEW BEST*" if is_best else ""
    return (
        f"[grpo eval step={step:3d} | {eval_seconds:5.1f}s] "
        f"CompF1={metrics.get('extraction_composite_f1', 0.0):.4f} "
        f"FieldF1={metrics.get('field_value_f1', 0.0):.4f} "
        f"RelF1={metrics.get('cargo_relation_f1', 0.0):.4f} "
        f"RelEM={metrics.get('cargo_relation_exact_match', 0.0):.4f} "
        f"CatF1={metrics.get('category_value_f1', 0.0):.4f} "
        f"JSON={metrics.get('json_valid', 0.0):.4f} "
        f"Schm={metrics.get('schema_valid', 0.0):.4f}"
        f"{best_tag}"
    )


def _emit_terminal_log(message: str, *, enabled: bool) -> None:
    if not enabled:
        return
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


@dataclass(frozen=True, slots=True)
class GrpoPromptExample:
    """One encoded RL prompt record ready for encoder-once rollout generation."""

    document_id: str
    raw_source_text: str
    input_text: str
    reference_text: str
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    spatial_features: tuple[tuple[float, ...], ...] | None = None
    spatial_pages: tuple[int, ...] | None = None
    spatial_roles: tuple[int, ...] | None = None
    sampling_weight: float = 1.0


@dataclass(frozen=True, slots=True)
class GeneratedGroupRollouts:
    """One prompt's G rollouts ready for reward evaluation and PPO updates."""

    completion_ids: list[list[int]]
    generated_texts: list[str]
    encoder_outputs: Any
    encoder_attention_mask: Any
    loop_stopped_count: int = 0


@dataclass(frozen=True, slots=True)
class LoraBaseWeightSnapshot:
    """Immutable snapshot of one LoRA linear layer's frozen base weight for zero-drift inference."""

    name: str
    module: Any
    adapter_name: str
    base_weight: Any


def build_grpo_prompt_pool(
    *,
    records: Sequence[NormalizedRecord],
    tokenizer: Any,
    config: GrpoTrainingConfig,
    prompt: PromptTemplate,
    project_root: Path,
    apply_difficulty_filter: bool = True,
) -> list[GrpoPromptExample]:
    """Filter, weight, and tokenize training prompts for Dr. GRPO RLVR."""

    sampling = config.sampling
    difficulty_map: dict[str, dict[str, Any]] = {}
    if apply_difficulty_filter and sampling.difficulty_manifest_path is not None:
        manifest_path = resolve_config_path(project_root, sampling.difficulty_manifest_path)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = payload.get("records", payload)
        if not isinstance(entries, Mapping):
            raise ValueError("difficulty manifest must map document IDs to score dictionaries")
        difficulty_map = {str(k): dict(v) for k, v in entries.items() if isinstance(v, Mapping)}

    spatial_cfg = config.model.spatial_embeddings
    prefix, suffix = prompt_document_affixes(
        rendered_template=prompt.text, placeholder=prompt.placeholder
    )
    prep = config.dataset.preprocessing
    examples: list[GrpoPromptExample] = []

    for rec in records:
        diff_info = difficulty_map.get(rec.document_id) if apply_difficulty_filter else None
        if apply_difficulty_filter and diff_info is not None and sampling.min_sft_error_rate > 0.0:
            sft_f1 = float(diff_info.get("composite_f1", diff_info.get("field_f1", 0.0)))
            if (1.0 - sft_f1) < sampling.min_sft_error_rate:
                continue

        is_real = rec.document_id.startswith(sampling.real_document_id_prefix)
        weight = sampling.real_doc_weight if is_real else sampling.synthetic_doc_weight
        if apply_difficulty_filter and diff_info is not None and "weight" in diff_info:
            weight *= max(0.0, float(diff_info["weight"]))
        if apply_difficulty_filter and weight <= 0.0:
            continue

        if apply_difficulty_filter and sampling.exclude_targets_exceeding_rollout_budget:
            # Exclude training targets that cannot even close valid JSON inside max_new_tokens;
            # otherwise every truthful rollout is truncated and only incomplete JSONs earn reward.
            target_ids = tokenizer(
                rec.target_text,
                add_special_tokens=False,
                padding=False,
                truncation=False,
            )["input_ids"]
            if len(target_ids) + 1 > config.rollout.max_new_tokens:
                continue

        raw_source_text = rec.input_text
        if raw_source_text.startswith(prefix) and (
            not suffix or raw_source_text.endswith(suffix)
        ):
            end_idx = len(raw_source_text) - len(suffix) if suffix else None
            raw_source_text = raw_source_text[len(prefix) : end_idx]

        if spatial_cfg is not None:
            if rec.pages_json is None:
                raise RuntimeError(f"missing spatial pages_json on record {rec.document_id!r}")
            pages_obj = pages_from_record({"pages": json.loads(rec.pages_json)})
            aligned = align_paddle_pages_to_tokens(
                pages_obj,
                tokenizer=tokenizer,
                config=spatial_cfg,
                prompt_prefix=prefix,
                prompt_suffix=suffix,
                add_special_tokens=prep.source_add_special_tokens,
                max_length=prep.max_source_length,
                truncation=prep.source_overflow == "truncate",
            )
            validate_aligned_spatial_tokens(aligned)
            examples.append(
                GrpoPromptExample(
                    document_id=rec.document_id,
                    raw_source_text=raw_source_text,
                    input_text=rec.input_text,
                    reference_text=rec.target_text,
                    input_ids=tuple(aligned.input_ids),
                    attention_mask=tuple(aligned.attention_mask),
                    spatial_features=tuple(tuple(row) for row in aligned.spatial_features),
                    spatial_pages=tuple(aligned.spatial_pages),
                    spatial_roles=tuple(aligned.spatial_roles),
                    sampling_weight=weight,
                )
            )
        else:
            encoded = tokenizer(
                rec.input_text,
                add_special_tokens=prep.source_add_special_tokens,
                padding=False,
                truncation=prep.source_overflow == "truncate",
                max_length=prep.max_source_length if prep.source_overflow == "truncate" else None,
                return_attention_mask=True,
            )
            ids = list(encoded["input_ids"])
            if len(ids) > prep.max_source_length:
                raise ValueError(
                    f"GRPO prompt {rec.document_id!r} exceeds max_source_length "
                    f"({len(ids)} > {prep.max_source_length})"
                )
            examples.append(
                GrpoPromptExample(
                    document_id=rec.document_id,
                    raw_source_text=raw_source_text,
                    input_text=rec.input_text,
                    reference_text=rec.target_text,
                    input_ids=tuple(ids),
                    attention_mask=tuple(encoded["attention_mask"]),
                    sampling_weight=weight,
                )
            )

    if not examples:
        raise ValueError("GRPO prompt pool is empty after difficulty filtering")
    return examples


def sample_epoch_prompt_order(
    examples: Sequence[GrpoPromptExample],
    *,
    epoch: int,
    sampling: GrpoSamplingConfig,
) -> list[GrpoPromptExample]:
    """Deterministic weighted prompt schedule for one RLVR epoch."""

    rng = random.Random(sampling.shuffle_seed + epoch * 1_000_003)
    target_count = (
        min(len(examples), sampling.max_prompts_per_epoch)
        if sampling.max_prompts_per_epoch is not None
        else len(examples)
    )
    # Weighted sampling without replacement via exponential-key (A-Res / Efraimidis-Spirakis).
    # Shuffle the selected subset afterward so higher-weight prompts are not front-loaded.
    scored: list[tuple[float, int]] = []
    for idx, ex in enumerate(examples):
        u = max(rng.random(), 1e-12)
        key = math.log(u) / max(ex.sampling_weight, 1e-6)
        scored.append((key, idx))
    scored.sort(reverse=True)
    selected = [examples[idx] for _, idx in scored[:target_count]]
    rng.shuffle(selected)
    return selected


def _resolve_sft_adapter_dir(project_root: Path, config: GrpoTrainingConfig) -> Path:
    path = resolve_config_path(project_root, config.init.sft_adapter_path).resolve(strict=True)
    if config.init.sft_adapter_name is not None and not (path / "adapter_config.json").is_file():
        candidate = path / config.init.sft_adapter_name
        if (candidate / "adapter_config.json").is_file():
            return candidate
    if not (path / "adapter_config.json").is_file():
        raise RuntimeError(f"SFT adapter_config.json not found at {path}")
    return path


def _validate_continued_sft_adapter_config(sft_dir: Path, config: GrpoTrainingConfig) -> None:
    """Fail closed if continued-LoRA GRPO config disagrees with the SFT adapter's shape."""

    cfg_path = sft_dir / "adapter_config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    checks = (
        ("r", int(raw.get("r", -1)), int(config.peft.rank)),
        ("lora_alpha", int(raw.get("lora_alpha", -1)), int(config.peft.alpha)),
        ("use_rslora", bool(raw.get("use_rslora", False)), bool(config.peft.use_rslora)),
        ("bias", str(raw.get("bias", "")), str(config.peft.bias)),
    )
    mismatches = [
        f"{field}: sft={actual!r} != config.peft={expected!r}"
        for field, actual, expected in checks
        if actual != expected
    ]
    if mismatches:
        raise ValueError(
            "merge_sft_adapter_into_reference=false requires config.peft to match the SFT "
            f"adapter_config.json at {cfg_path}: {'; '.join(mismatches)}"
        )


def _canonical_peft_module_name(name: str) -> str:
    prefix = "base_model.model."
    return name[len(prefix) :] if name.startswith(prefix) else name


def _find_spatial_encoder_holder(model: Any) -> Any | None:
    """Locate the raw `spatial_encoder` attribute (plain module or PEFT ModulesToSaveWrapper)."""

    from document_ocr.training.spatial_embeddings import SPATIAL_ENCODER_MODULE_NAME

    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    inner = getattr(base, "model", base)
    encoder = getattr(inner, "encoder", None)
    text_model = getattr(encoder, "text_model", encoder)
    return getattr(text_model, SPATIAL_ENCODER_MODULE_NAME, None)


def _set_spatial_module_dropout(module: Any, dropout_p: float) -> None:
    """Apply explicit dropout probability to all `nn.Dropout` layers on one spatial copy."""

    import torch.nn as nn

    from document_ocr.training.spatial_embeddings import SpatialBBoxEncoder

    p = float(dropout_p)
    for sub in module.modules():
        if isinstance(sub, nn.Dropout):
            sub.p = p
    if isinstance(module, SpatialBBoxEncoder):
        module.config = module.config.model_copy(update={"dropout": p})


def _configure_spatial_encoder_dropout(
    model: Any,
    *,
    policy_adapter_name: str,
    train_spatial_encoder: bool,
    spatial_dropout: float,
) -> None:
    """Enforce deterministic dropout=0 on frozen/ref spatial copies and config dropout on policy."""

    import torch.nn as nn

    holder = _find_spatial_encoder_holder(model)
    if holder is None:
        return
    policy_p = float(spatial_dropout) if train_spatial_encoder else 0.0
    modules_to_save = getattr(holder, "modules_to_save", None)
    if isinstance(modules_to_save, nn.ModuleDict):
        original = getattr(holder, "original_module", None)
        if original is not None:
            _set_spatial_module_dropout(original, 0.0)
        for adapter_key, spatial_copy in modules_to_save.items():
            _set_spatial_module_dropout(
                spatial_copy,
                policy_p if adapter_key == policy_adapter_name else 0.0,
            )
    else:
        _set_spatial_module_dropout(holder, policy_p)


def _apply_continued_adapter_trainability(
    policy_model: Any,
    *,
    policy_adapter_name: str,
    target_modules_regex: str,
    train_spatial_encoder: bool,
    lora_dropout: float,
    spatial_dropout: float = 0.0,
) -> set[str]:
    """Configure exact parameter trainability & dropout on a dual-adapter SFT-ref policy model.

    Freezes `_SFT_REF_ADAPTER_NAME` and base weights completely, sets `lora_dropout` on
    `policy_adapter_name` (disabling dropout when `lora_dropout == 0.0` so on-policy PPO
    `old_lp` matches `new_lp` at step 0), and unfreezes ONLY `policy_adapter_name` LoRA layers
    matching `target_modules_regex` (supporting both Decoder-only and Encoder+Decoder RL while
    keeping all SFT weights active and exported intact in the single output adapter).
    """

    import torch
    import torch.nn as nn
    from peft.tuners.lora.layer import LoraLayer

    target_pattern = re.compile(target_modules_regex)
    for param in policy_model.parameters():
        param.requires_grad_(False)

    matched_modules: set[str] = set()
    for full_name, module in policy_model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if policy_adapter_name in getattr(module, "lora_dropout", {}):
            if lora_dropout == 0.0:
                module.lora_dropout[policy_adapter_name] = nn.Identity()
            else:
                module.lora_dropout[policy_adapter_name] = nn.Dropout(p=lora_dropout)
        if _SFT_REF_ADAPTER_NAME in getattr(module, "lora_dropout", {}):
            # Reference adapter is strictly frozen inference-only; disable SFT dropout so
            # reference logits remain deterministic even if queried while `model.training` is True.
            module.lora_dropout[_SFT_REF_ADAPTER_NAME] = nn.Identity()
        canonical_name = _canonical_peft_module_name(full_name)
        if not target_pattern.fullmatch(canonical_name):
            continue
        if any(part in canonical_name for part in _PROHIBITED_ADAPTER_PATHS):
            raise RuntimeError(
                f"GRPO LoRA target regex reaches prohibited module: {canonical_name!r}"
            )
        matched_modules.add(canonical_name)
        for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
            holder = getattr(module, attr, None)
            if holder is not None and policy_adapter_name in holder:
                layer = holder[policy_adapter_name]
                if isinstance(layer, nn.Parameter):
                    layer.requires_grad_(True)
                else:
                    for param in layer.parameters():
                        param.requires_grad_(True)

    if not matched_modules:
        raise RuntimeError(
            "GRPO LoRA target_modules_regex matched zero LoRA layers on continued SFT adapter"
        )

    if hasattr(policy_model, "peft_config") and policy_adapter_name in policy_model.peft_config:
        policy_model.peft_config[policy_adapter_name].lora_dropout = float(lora_dropout)
        policy_model.peft_config[policy_adapter_name].inference_mode = False

    policy_spatial_tag = f".modules_to_save.{policy_adapter_name}."
    spatial_trainable_params = 0
    for name, param in policy_model.named_parameters():
        if ".spatial_encoder." not in name:
            continue
        if param.dtype != torch.float32:
            param.data = param.data.to(dtype=torch.float32)
        is_policy_spatial = train_spatial_encoder and policy_spatial_tag in name
        param.requires_grad_(is_policy_spatial)
        if is_policy_spatial:
            spatial_trainable_params += 1

    if (
        train_spatial_encoder
        and _find_spatial_encoder_holder(policy_model) is not None
        and spatial_trainable_params == 0
    ):
        raise RuntimeError(
            "init.train_spatial_encoder=true with merge_sft_adapter_into_reference=false "
            "requires the SFT adapter to include 'spatial_encoder' in modules_to_save so "
            "policy and reference spatial encoders stay isolated"
        )

    _configure_spatial_encoder_dropout(
        policy_model,
        policy_adapter_name=policy_adapter_name,
        train_spatial_encoder=train_spatial_encoder,
        spatial_dropout=spatial_dropout,
    )

    return matched_modules


@contextmanager
def _reference_policy_context(
    model: Any,
    *,
    merged_reference_base: bool,
    policy_adapter_name: str,
) -> Iterator[None]:
    """Temporarily activate the frozen SFT reference policy for exact KL evaluation."""

    import torch

    if merged_reference_base:
        with model.disable_adapter(), torch.no_grad():
            yield
        return

    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    try:
        model.set_adapter(_SFT_REF_ADAPTER_NAME, inference_mode=True)
        with torch.no_grad():
            yield
    finally:
        model.set_adapter(policy_adapter_name, inference_mode=True)
        for name, param in model.named_parameters():
            param.requires_grad_(name in trainable_names)


def _save_grpo_policy_checkpoint(
    model: Any,
    output_dir: Path,
    *,
    policy_adapter_name: str,
) -> None:
    """Save only the trained policy LoRA adapter (never `__grpo_sft_ref__`) + spatial sidecar."""

    from document_ocr.training.spatial_embeddings import export_spatial_encoder_sidecar

    if hasattr(model, "peft_config") and policy_adapter_name in model.peft_config:
        model.save_pretrained(str(output_dir), selected_adapters=[policy_adapter_name])
    else:
        model.save_pretrained(str(output_dir))
    export_spatial_encoder_sidecar(model, output_dir)


def load_grpo_policy_model(
    *,
    project_root: Path,
    config: GrpoTrainingConfig,
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    """Load base + SFT adapter (+ optional spatial encoder) and attach RL policy + SFT reference."""

    import torch
    from peft import LoraConfig as PeftLoraConfig
    from peft import PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForSeq2SeqLM

    if config.peft.adapter_name == _SFT_REF_ADAPTER_NAME:
        raise ValueError(f"peft.adapter_name cannot use reserved name {_SFT_REF_ADAPTER_NAME!r}")

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[config.model.dtype]
    token = os.environ.get(config.model.token_env) if config.model.token_env else None

    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        config.model.name_or_path,
        revision=config.model.revision,
        token=token,
        local_files_only=config.model.local_files_only,
        trust_remote_code=config.model.trust_remote_code,
        dtype=dtype,
        attn_implementation=config.model.attention_implementation,
        low_cpu_mem_usage=config.model.low_cpu_mem_usage,
        use_safetensors=True,
    )
    base_model.config.use_cache = config.model.use_cache
    for sub_cfg_name in ("encoder", "decoder"):
        sub_cfg = getattr(base_model.config, sub_cfg_name, None)
        if sub_cfg is not None:
            if hasattr(sub_cfg, "use_cache"):
                sub_cfg.use_cache = config.model.use_cache
            text_sub = getattr(sub_cfg, "text_config", None)
            if text_sub is not None and hasattr(text_sub, "use_cache"):
                text_sub.use_cache = config.model.use_cache

    if config.model.spatial_embeddings is not None:
        from document_ocr.training.spatial_embeddings import (
            SpatialBBoxEncoder,
            install_spatial_encoder,
        )

        assert config.init.spatial_encoder_path is not None
        spatial_dir = resolve_config_path(project_root, config.init.spatial_encoder_path).resolve(
            strict=True
        )
        # Keep spatial_encoder master weights in float32 (matching SFT and PEFT LoRA weights).
        loaded_spatial = SpatialBBoxEncoder.from_pretrained(spatial_dir, dtype=torch.float32)
        install_spatial_encoder(
            base_model,
            config.model.spatial_embeddings,
            pretrained=loaded_spatial,
        )

    sft_dir = _resolve_sft_adapter_dir(project_root, config)
    reference_adapter_name: str | None = None
    if config.init.merge_sft_adapter_into_reference:
        sft_model = PeftModel.from_pretrained(
            base_model,
            str(sft_dir),
            is_trainable=False,
            local_files_only=True,
        )
        merged_ref = sft_model.merge_and_unload()
        target_pattern = re.compile(config.peft.target_modules_regex)
        matched_modules = {
            name for name, _ in merged_ref.named_modules() if target_pattern.fullmatch(name)
        }
        if not matched_modules:
            raise RuntimeError("GRPO LoRA target regex matched no modules")
        prohibited = {
            name
            for name in matched_modules
            if any(part in name for part in _PROHIBITED_ADAPTER_PATHS)
        }
        if prohibited:
            raise RuntimeError(
                f"GRPO LoRA target regex reaches prohibited modules: {sorted(prohibited)}"
            )

        modules_to_save = list(config.peft.modules_to_save)
        if config.model.spatial_embeddings is not None and config.init.train_spatial_encoder:
            from document_ocr.training.spatial_embeddings import SPATIAL_ENCODER_MODULE_NAME

            if SPATIAL_ENCODER_MODULE_NAME not in modules_to_save:
                modules_to_save.append(SPATIAL_ENCODER_MODULE_NAME)

        rl_peft_cfg = PeftLoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=config.peft.rank,
            lora_alpha=config.peft.alpha,
            lora_dropout=config.peft.dropout,
            bias=config.peft.bias,
            use_rslora=config.peft.use_rslora,
            init_lora_weights=True,
            target_modules=config.peft.target_modules_regex,
            modules_to_save=modules_to_save or None,
            ensure_weight_tying=config.peft.ensure_weight_tying,
        )
        policy_model = get_peft_model(
            merged_ref, rl_peft_cfg, adapter_name=config.peft.adapter_name
        )
        _configure_spatial_encoder_dropout(
            policy_model,
            policy_adapter_name=config.peft.adapter_name,
            train_spatial_encoder=config.init.train_spatial_encoder,
            spatial_dropout=(
                config.model.spatial_embeddings.dropout
                if config.model.spatial_embeddings is not None
                else 0.0
            ),
        )
    else:
        _validate_continued_sft_adapter_config(sft_dir, config)
        policy_adapter = config.peft.adapter_name
        policy_model = PeftModel.from_pretrained(
            base_model,
            str(sft_dir),
            adapter_name=policy_adapter,
            is_trainable=True,
            local_files_only=True,
        )
        policy_model.load_adapter(
            str(sft_dir),
            adapter_name=_SFT_REF_ADAPTER_NAME,
            is_trainable=False,
            local_files_only=True,
        )
        policy_model.set_adapter(policy_adapter, inference_mode=True)
        matched_modules = _apply_continued_adapter_trainability(
            policy_model,
            policy_adapter_name=policy_adapter,
            target_modules_regex=config.peft.target_modules_regex,
            train_spatial_encoder=config.init.train_spatial_encoder,
            lora_dropout=config.peft.dropout,
            spatial_dropout=(
                config.model.spatial_embeddings.dropout
                if config.model.spatial_embeddings is not None
                else 0.0
            ),
        )
        reference_adapter_name = _SFT_REF_ADAPTER_NAME

    if config.runtime.gradient_checkpointing:
        policy_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": config.runtime.gradient_checkpointing_use_reentrant
            }
        )
        if hasattr(policy_model, "enable_input_require_grads"):
            policy_model.enable_input_require_grads()
    policy_model.to(device)
    if device.type == "cuda":
        offload_unused_vision_tower(policy_model)

    total_params = sum(p.numel() for p in policy_model.parameters())
    trainable_params = sum(p.numel() for p in policy_model.parameters() if p.requires_grad)
    facts = {
        "sft_adapter_dir": str(sft_dir),
        "merged_reference_base": config.init.merge_sft_adapter_into_reference,
        "adapter_name": config.peft.adapter_name,
        "reference_adapter_name": reference_adapter_name,
        "matched_trainable_lora_layers": len(matched_modules),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "spatial_embeddings_enabled": config.model.spatial_embeddings is not None,
        "train_spatial_encoder": config.init.train_spatial_encoder,
    }
    return policy_model, facts


def capture_lora_base_snapshots(model: Any) -> tuple[LoraBaseWeightSnapshot, ...]:
    """Capture immutable base-weight snapshots for all active vanilla LoRA linear layers.

    Used by `zero_drift_merged_inference` so rollout and greedy-eval passes can run native
    `nn.Linear` kernels (bypassing PEFT Python dispatch overhead) and then restore the exact
    pre-merge base weight tensor with zero cumulative bfloat16 rounding drift.
    """

    from peft.tuners.lora.layer import LoraLayer

    snapshots: list[LoraBaseWeightSnapshot] = []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if module.merged:
            raise RuntimeError(f"cannot snapshot already-merged LoRA layer {name!r}")
        active = list(module.active_adapters)
        if len(active) != 1:
            raise RuntimeError(
                f"zero-drift snapshot merge requires exactly 1 active adapter on {name!r}, "
                f"got {active!r}"
            )
        adapter_name = active[0]
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            raise RuntimeError(f"LoRA layer {name!r} is missing adapter {adapter_name!r}")
        if getattr(module, "lora_variant", None) and adapter_name in module.lora_variant:
            raise RuntimeError(
                f"zero-drift snapshot merge does not support non-vanilla LoRA variant on {name!r}"
            )
        if getattr(module.lora_B[adapter_name], "bias", None) is not None:
            raise RuntimeError(
                f"zero-drift snapshot merge does not support LoRA bias on {name!r}"
            )
        base_layer = module.get_base_layer()
        base_weight = getattr(base_layer, "weight", None)
        if base_weight is None:
            raise RuntimeError(f"LoRA layer {name!r} has no base weight tensor")
        snapshots.append(
            LoraBaseWeightSnapshot(
                name=name,
                module=module,
                adapter_name=adapter_name,
                base_weight=base_weight.detach().clone(),
            )
        )
    return tuple(snapshots)


@contextmanager
def zero_drift_merged_inference(
    snapshots: Sequence[LoraBaseWeightSnapshot] | None,
) -> Iterator[None]:
    """Temporarily merge current RL LoRA weights into base weights for native-speed inference.

    Only disables adapter dispatch on the exact merged `LoraLayer` modules (leaving any
    `ModulesToSaveWrapper` such as `spatial_encoder` active) and unconditionally restores
    every base weight from its immutable snapshot on exit (`max_abs_diff == 0.0`).
    """

    if not snapshots:
        yield
        return

    import torch

    applied: list[LoraBaseWeightSnapshot] = []
    try:
        with torch.no_grad():
            for snap in snapshots:
                delta = snap.module.get_delta_weight(snap.adapter_name)
                merged = (snap.base_weight.float() + delta.float()).to(
                    dtype=snap.base_weight.dtype
                )
                snap.module.get_base_layer().weight.copy_(merged)
                snap.module.enable_adapters(False)
                applied.append(snap)
        yield
    finally:
        with torch.no_grad():
            for snap in applied:
                snap.module.get_base_layer().weight.copy_(snap.base_weight)
                snap.module.enable_adapters(True)


def _pad_encoder_inputs_batch(
    examples: Sequence[GrpoPromptExample],
    *,
    pad_token_id: int,
    device: Any,
) -> dict[str, Any]:
    """Build padded encoder input tensors (+ optional 2D spatial tensors) for a prompt batch."""

    import torch

    batch_size = len(examples)
    max_len = max(len(ex.input_ids) for ex in examples)
    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    has_spatial = examples[0].spatial_features is not None
    spatial_features = (
        torch.zeros((batch_size, max_len, SPATIAL_FEATURE_DIM), dtype=torch.float32, device=device)
        if has_spatial
        else None
    )
    spatial_pages = (
        torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        if has_spatial
        else None
    )
    spatial_roles = (
        torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        if has_spatial
        else None
    )
    for idx, ex in enumerate(examples):
        seq_len = len(ex.input_ids)
        input_ids[idx, :seq_len] = torch.tensor(ex.input_ids, dtype=torch.long, device=device)
        attention_mask[idx, :seq_len] = torch.tensor(
            ex.attention_mask, dtype=torch.long, device=device
        )
        if (
            has_spatial
            and spatial_features is not None
            and spatial_pages is not None
            and spatial_roles is not None
        ):
            if ex.spatial_features is None:
                raise RuntimeError(
                    f"mixed spatial and non-spatial examples in batch at {ex.document_id!r}"
                )
            spatial_features[idx, :seq_len] = torch.tensor(
                ex.spatial_features, dtype=torch.float32, device=device
            )
            spatial_pages[idx, :seq_len] = torch.tensor(
                ex.spatial_pages, dtype=torch.long, device=device
            )
            spatial_roles[idx, :seq_len] = torch.tensor(
                ex.spatial_roles, dtype=torch.long, device=device
            )
    kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
    if has_spatial:
        kwargs["spatial_features"] = spatial_features
        kwargs["spatial_pages"] = spatial_pages
        kwargs["spatial_roles"] = spatial_roles
    return kwargs


def _encoder_inputs_for_example(example: GrpoPromptExample, device: Any) -> dict[str, Any]:
    return _pad_encoder_inputs_batch([example], pad_token_id=0, device=device)


def _order_epoch_prompts_with_local_length_bucketing(
    ordered_prompts: Sequence[GrpoPromptExample],
    *,
    batch_prompts: int,
) -> list[GrpoPromptExample]:
    """Length-sort within local windows to reduce rollout padding without hurting mixing."""

    if batch_prompts <= 1 or len(ordered_prompts) <= 1:
        return list(ordered_prompts)
    window_size = max(batch_prompts * 4, batch_prompts)
    bucketed: list[GrpoPromptExample] = []
    for start in range(0, len(ordered_prompts), window_size):
        window = list(ordered_prompts[start : start + window_size])
        window.sort(key=lambda ex: len(ex.input_ids), reverse=True)
        bucketed.extend(window)
    return bucketed


def _take_next_rollout_batch(
    ordered_prompts: Sequence[GrpoPromptExample],
    *,
    cursor: int,
    max_prompts: int,
    max_batch_encoder_tokens: int,
) -> tuple[list[GrpoPromptExample], int]:
    """Pop up to `max_prompts` prompts respecting the encoder token budget (`B * max_len`)."""

    batch: list[GrpoPromptExample] = []
    peak_len = 0
    total = len(ordered_prompts)
    while cursor < total and len(batch) < max_prompts:
        candidate = ordered_prompts[cursor]
        cand_peak = max(peak_len, len(candidate.input_ids))
        if batch and cand_peak * (len(batch) + 1) > max_batch_encoder_tokens:
            break
        batch.append(candidate)
        peak_len = cand_peak
        cursor += 1
    return batch, cursor


def _strip_decoder_prefix_and_trim_eos(
    sequences: Sequence[Sequence[int]],
    *,
    decoder_start_token_id: int | None,
    eos_token_id: int,
    pad_token_id: int,
) -> list[list[int]]:
    """Normalize generated sequences into exact decoder target label sequences `[..., eos]`."""

    cleaned: list[list[int]] = []
    for seq in sequences:
        tokens = list(seq)
        if tokens and decoder_start_token_id is not None and tokens[0] == decoder_start_token_id:
            tokens = tokens[1:]
        trimmed: list[int] = []
        for tok in tokens:
            if tok == pad_token_id:
                break
            trimmed.append(tok)
            if tok == eos_token_id:
                break
        if not trimmed:
            trimmed = [eos_token_id]
        cleaned.append(trimmed)
    return cleaned


def generate_batched_group_rollouts_encoder_once(
    *,
    model: Any,
    tokenizer: Any,
    examples: Sequence[GrpoPromptExample],
    rollout_cfg: GrpoRolloutConfig,
    device: Any,
) -> list[GeneratedGroupRollouts]:
    """Encode `B_p` prompts ONCE, tile x `G`, and sample `B_p * G` completions in one call."""

    if not examples:
        return []

    import torch
    from transformers import StoppingCriteriaList
    from transformers.modeling_outputs import BaseModelOutput

    was_training = model.training
    model.eval()
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    group_size = rollout_cfg.group_size
    num_prompts = len(examples)
    total_seqs = num_prompts * group_size
    enc_inputs = _pad_encoder_inputs_batch(examples, pad_token_id=pad_id, device=device)

    loop_criteria: Any = None
    with torch.no_grad():
        encoder = model.get_encoder()
        enc_out = encoder(**enc_inputs, return_dict=True)
        tiled_hidden = enc_out.last_hidden_state.repeat_interleave(group_size, dim=0)
        tiled_mask = enc_inputs["attention_mask"].repeat_interleave(group_size, dim=0)
        tiled_enc_outputs = BaseModelOutput(last_hidden_state=tiled_hidden)

        gen_kwargs: dict[str, Any] = {
            "encoder_outputs": tiled_enc_outputs,
            "attention_mask": tiled_mask,
            "do_sample": True,
            "temperature": rollout_cfg.temperature,
            "top_p": rollout_cfg.top_p,
            "max_new_tokens": rollout_cfg.max_new_tokens,
            "repetition_penalty": rollout_cfg.repetition_penalty,
            "use_cache": True,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
        }
        if rollout_cfg.top_k is not None:
            gen_kwargs["top_k"] = rollout_cfg.top_k
        if rollout_cfg.enable_repetition_loop_stopping:
            loop_criteria = build_repetition_loop_stopping_criteria(
                eos_token_ids=eos_id,
                pad_token_id=pad_id,
                batch_size=total_seqs,
            )
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_criteria])
        generated = model.generate(**gen_kwargs)

    if was_training:
        model.train()

    dec_start = getattr(model.config, "decoder_start_token_id", tokenizer.bos_token_id)
    all_completion_ids = _strip_decoder_prefix_and_trim_eos(
        generated.detach().cpu().tolist(),
        decoder_start_token_id=dec_start,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )
    all_generated_texts = tokenizer.batch_decode(all_completion_ids, skip_special_tokens=True)

    results: list[GeneratedGroupRollouts] = []
    enc_hidden_detached = enc_out.last_hidden_state.detach()
    enc_mask_detached = enc_inputs["attention_mask"].detach()
    loop_flags = (
        list(loop_criteria.loop_detected) if loop_criteria is not None else [False] * total_seqs
    )

    for idx, ex in enumerate(examples):
        row_start = idx * group_size
        row_end = row_start + group_size
        seq_len = len(ex.input_ids)
        # Slice each prompt back to its exact unpadded encoder length for zero-waste PPO steps.
        results.append(
            GeneratedGroupRollouts(
                completion_ids=all_completion_ids[row_start:row_end],
                generated_texts=all_generated_texts[row_start:row_end],
                encoder_outputs=enc_hidden_detached[idx : idx + 1, :seq_len, :].contiguous(),
                encoder_attention_mask=enc_mask_detached[idx : idx + 1, :seq_len].contiguous(),
                loop_stopped_count=sum(1 for hit in loop_flags[row_start:row_end] if hit),
            )
        )
    return results


def generate_group_rollouts_encoder_once(
    *,
    model: Any,
    tokenizer: Any,
    example: GrpoPromptExample,
    rollout_cfg: GrpoRolloutConfig,
    device: Any,
) -> GeneratedGroupRollouts:
    """Encode document ONCE, tile encoder_outputs x G, and sample G decoder completions."""

    return generate_batched_group_rollouts_encoder_once(
        model=model,
        tokenizer=tokenizer,
        examples=[example],
        rollout_cfg=rollout_cfg,
        device=device,
    )[0]


def generate_group_rollouts_vllm(
    *,
    model: Any,
    tokenizer: Any,
    example: GrpoPromptExample,
    rollout_cfg: GrpoRolloutConfig,
    device: Any,
) -> GeneratedGroupRollouts:
    """Query local vLLM endpoint for G rollouts, then encode prompt once locally for PyTorch PPO."""

    import httpx
    import torch

    if rollout_cfg.vllm_base_url is None:
        raise ValueError("vllm_server rollout backend requires rollout.vllm_base_url")
    if example.spatial_features is not None:
        raise ValueError(
            "vllm_server rollout backend only accepts plain-text prompts and cannot forward "
            "2D spatial_features; use rollout.backend='hf_encoder_once' for spatial models"
        )
    endpoint = rollout_cfg.vllm_base_url.rstrip("/") + "/v1/completions"
    payload: dict[str, Any] = {
        "prompt": example.input_text,
        "n": rollout_cfg.group_size,
        "temperature": rollout_cfg.temperature,
        "top_p": rollout_cfg.top_p,
        "max_tokens": rollout_cfg.max_new_tokens,
        "repetition_penalty": rollout_cfg.repetition_penalty,
    }
    if rollout_cfg.vllm_model_name is not None:
        payload["model"] = rollout_cfg.vllm_model_name
    if rollout_cfg.top_k is not None:
        payload["top_k"] = rollout_cfg.top_k

    with httpx.Client(timeout=rollout_cfg.vllm_timeout_seconds) as client:
        response = client.post(endpoint, json=payload)
        response.raise_for_status()
        body = response.json()

    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != rollout_cfg.group_size:
        raise RuntimeError(
            f"vLLM returned {0 if not isinstance(choices, list) else len(choices)} choices, "
            f"expected {rollout_cfg.group_size}"
        )
    generated_texts = [str(choice["text"]) for choice in choices]
    eos_id = int(tokenizer.eos_token_id)
    completion_ids = [
        [*tokenizer(text, add_special_tokens=False)["input_ids"], eos_id]
        for text in generated_texts
    ]

    # Compute local encoder hidden states once so PyTorch PPO computes exact log_probs & ref KL.
    was_training = model.training
    model.eval()
    enc_inputs = _encoder_inputs_for_example(example, device)
    with torch.no_grad():
        enc_out = model.get_encoder()(**enc_inputs, return_dict=True)
    if was_training:
        model.train()

    return GeneratedGroupRollouts(
        completion_ids=completion_ids,
        generated_texts=generated_texts,
        encoder_outputs=enc_out.last_hidden_state.detach(),
        encoder_attention_mask=enc_inputs["attention_mask"].detach(),
    )


def _pad_completion_batch(
    completion_ids: Sequence[Sequence[int]],
    token_advantages: Sequence[Sequence[float]],
    *,
    device: Any,
    ignore_index: int = -100,
) -> tuple[Any, Any]:
    import torch

    batch_size = len(completion_ids)
    max_len = max(len(seq) for seq in completion_ids)
    labels = torch.full((batch_size, max_len), ignore_index, dtype=torch.long, device=device)
    advs = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
    for row_idx, (seq, tok_adv) in enumerate(zip(completion_ids, token_advantages, strict=True)):
        seq_len = len(seq)
        if len(tok_adv) != seq_len:
            raise ValueError(
                f"token advantage length ({len(tok_adv)}) disagrees with completion ({seq_len})"
            )
        labels[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
        advs[row_idx, :seq_len] = torch.tensor(tok_adv, dtype=torch.float32, device=device)
    return labels, advs


def _resolve_prepare_decoder_input_ids_fn(model: Any) -> Any | None:
    """Resolve `prepare_decoder_input_ids_from_labels` through optional PEFT wrappers."""

    for candidate in (
        model,
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(model, "base_model", None),
    ):
        fn = getattr(candidate, "prepare_decoder_input_ids_from_labels", None)
        if callable(fn):
            return fn
    return None


def _resolve_decoder_lm_head_projector(model: Any) -> tuple[Any, Callable[[Any], Any]]:
    """Resolve inner seq2seq module and frozen `lm_head` (+ softcap) projector for full-vocab KL.

    Unwraps PEFT wrappers so the inner `model` (which still runs through active PEFT decoder LoRA
    layers) can produce compact `[B, T, H]` reference hidden states without materializing full
    `[B, T, V]` reference logits, and returns a stateless `project_ref_logits(hidden_chunk)`
    callable matching `T5Gemma2ForConditionalGeneration.forward` bit-for-bit.
    """

    import torch
    import torch.nn as nn

    for candidate in (
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(model, "base_model", None),
        model,
    ):
        if candidate is None:
            continue
        inner_model = getattr(candidate, "model", None)
        lm_head = getattr(candidate, "lm_head", None)
        if callable(inner_model) and callable(lm_head):
            if hasattr(lm_head, "lora_A") or (
                isinstance(lm_head, nn.Module)
                and any(param.requires_grad for param in lm_head.parameters())
            ):
                raise RuntimeError(
                    "kl_estimator='full_vocab' requires a frozen, non-LoRA `lm_head` so chunked "
                    "reference logit projection cannot drift from the reference policy"
                )
            cfg = getattr(candidate, "config", None)
            dec_cfg = getattr(cfg, "decoder", None)
            softcap = getattr(dec_cfg, "final_logit_softcapping", None)
            if softcap is None:
                softcap = getattr(cfg, "final_logit_softcapping", None)

            def _project_ref_logits(
                hidden_chunk: Any,
                _lm_head: Any = lm_head,
                _softcap: float | None = softcap,
            ) -> Any:
                with torch.no_grad():
                    logits = _lm_head(hidden_chunk)
                    if _softcap is not None:
                        logits = logits / _softcap
                        logits = torch.tanh(logits)
                        logits = logits * _softcap
                    return logits

            return inner_model, _project_ref_logits

    raise RuntimeError(
        "kl_estimator='full_vocab' requires a Seq2SeqLM exposing `.model` and `.lm_head` "
        "for chunked reference logit projection"
    )


def _forward_decoder_hidden_states(
    *,
    model: Any,
    encoder_hidden_states: Any,
    encoder_attention_mask: Any,
    labels: Any,
    micro_batch_size: int | None = None,
) -> Any:
    """Compute detached decoder `last_hidden_state` (`[B, T, H]`) for exact full-vocab KL."""

    import torch
    from transformers.modeling_outputs import BaseModelOutput

    batch_size = int(labels.shape[0])
    if micro_batch_size is not None:
        if micro_batch_size <= 0:
            raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
        if batch_size > micro_batch_size:
            parts: list[Any] = []
            for start in range(0, batch_size, micro_batch_size):
                end = min(start + micro_batch_size, batch_size)
                sub_enc = (
                    encoder_hidden_states
                    if encoder_hidden_states.shape[0] == 1
                    else encoder_hidden_states[start:end]
                )
                sub_mask = (
                    encoder_attention_mask
                    if encoder_attention_mask.shape[0] == 1
                    else encoder_attention_mask[start:end]
                )
                parts.append(
                    _forward_decoder_hidden_states(
                        model=model,
                        encoder_hidden_states=sub_enc,
                        encoder_attention_mask=sub_mask,
                        labels=labels[start:end],
                        micro_batch_size=None,
                    )
                )
            return torch.cat(parts, dim=0)

    if encoder_hidden_states.shape[0] == 1 and batch_size > 1:
        enc_hidden = encoder_hidden_states.expand(batch_size, -1, -1)
        enc_mask = encoder_attention_mask.expand(batch_size, -1)
    else:
        enc_hidden = encoder_hidden_states
        enc_mask = encoder_attention_mask

    inner_model, _ = _resolve_decoder_lm_head_projector(model)
    prepare_dec_ids = _resolve_prepare_decoder_input_ids_fn(model)
    if prepare_dec_ids is None:
        raise RuntimeError(
            "kl_estimator='full_vocab' requires prepare_decoder_input_ids_from_labels on model"
        )
    decoder_input_ids = prepare_dec_ids(labels=labels)
    with torch.no_grad():
        decoder_outputs = inner_model(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_hidden),
            attention_mask=enc_mask,
            decoder_input_ids=decoder_input_ids,
            use_cache=False,
            return_dict=True,
        )
        return decoder_outputs.last_hidden_state.detach()


def _forward_decoder_logprobs_with_full_kl(
    *,
    model: Any,
    encoder_hidden_states: Any,
    encoder_attention_mask: Any,
    labels: Any,
    ref_hidden_states: Any,
    project_ref_logits: Callable[[Any], Any],
    use_grad: bool,
    compute_entropy_grad: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """Compute policy log-probs, entropy, exact full-vocab KL, and completion mask in chunks."""

    import torch
    from transformers.modeling_outputs import BaseModelOutput

    from document_ocr.training.grpo_loss import decoder_token_logprobs_entropy_and_full_kl

    batch_size = int(labels.shape[0])
    if encoder_hidden_states.shape[0] == 1 and batch_size > 1:
        enc_hidden = encoder_hidden_states.expand(batch_size, -1, -1)
        enc_mask = encoder_attention_mask.expand(batch_size, -1)
    else:
        enc_hidden = encoder_hidden_states
        enc_mask = encoder_attention_mask

    prepare_dec_ids = _resolve_prepare_decoder_input_ids_fn(model)
    forward_kwargs: dict[str, Any] = {
        "encoder_outputs": BaseModelOutput(last_hidden_state=enc_hidden),
        "attention_mask": enc_mask,
        "use_cache": False,
        "return_dict": True,
    }
    if prepare_dec_ids is not None:
        forward_kwargs["decoder_input_ids"] = prepare_dec_ids(labels=labels)
    else:
        forward_kwargs["labels"] = labels

    ctx = torch.enable_grad() if use_grad else torch.no_grad()
    with ctx:
        outputs = model(**forward_kwargs)
        return decoder_token_logprobs_entropy_and_full_kl(
            outputs.logits,
            labels,
            ref_hidden_states=ref_hidden_states,
            project_ref_logits=project_ref_logits,
            compute_entropy_grad=compute_entropy_grad,
        )


def _forward_decoder_logprobs(
    *,
    model: Any,
    encoder_hidden_states: Any,
    encoder_attention_mask: Any,
    labels: Any,
    use_grad: bool,
    compute_entropy: bool = True,
    compute_entropy_grad: bool = False,
    micro_batch_size: int | None = None,
) -> tuple[Any, Any, Any]:
    import torch
    from transformers.modeling_outputs import BaseModelOutput

    from document_ocr.training.grpo_loss import decoder_token_logprobs_and_entropy

    batch_size = int(labels.shape[0])
    if micro_batch_size is not None:
        if micro_batch_size <= 0:
            raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
        if use_grad:
            raise ValueError("micro_batch_size is only supported when use_grad=False")
        if batch_size > micro_batch_size:
            lp_parts: list[Any] = []
            ent_parts: list[Any] = []
            mask_parts: list[Any] = []
            for start in range(0, batch_size, micro_batch_size):
                end = min(start + micro_batch_size, batch_size)
                sub_enc = (
                    encoder_hidden_states
                    if encoder_hidden_states.shape[0] == 1
                    else encoder_hidden_states[start:end]
                )
                sub_mask = (
                    encoder_attention_mask
                    if encoder_attention_mask.shape[0] == 1
                    else encoder_attention_mask[start:end]
                )
                lp_i, ent_i, mask_i = _forward_decoder_logprobs(
                    model=model,
                    encoder_hidden_states=sub_enc,
                    encoder_attention_mask=sub_mask,
                    labels=labels[start:end],
                    use_grad=False,
                    compute_entropy=compute_entropy,
                    compute_entropy_grad=False,
                    micro_batch_size=None,
                )
                lp_parts.append(lp_i)
                ent_parts.append(ent_i)
                mask_parts.append(mask_i)
            return (
                torch.cat(lp_parts, dim=0),
                torch.cat(ent_parts, dim=0),
                torch.cat(mask_parts, dim=0),
            )

    if encoder_hidden_states.shape[0] == 1 and batch_size > 1:
        enc_hidden = encoder_hidden_states.expand(batch_size, -1, -1)
        enc_mask = encoder_attention_mask.expand(batch_size, -1)
    else:
        enc_hidden = encoder_hidden_states
        enc_mask = encoder_attention_mask

    # Pass right-shifted `decoder_input_ids` instead of `labels` on HF seq2seq models so
    # `model.forward` skips computing and allocating an unused full-vocab cross-entropy loss.
    prepare_dec_ids = _resolve_prepare_decoder_input_ids_fn(model)
    forward_kwargs: dict[str, Any] = {
        "encoder_outputs": BaseModelOutput(last_hidden_state=enc_hidden),
        "attention_mask": enc_mask,
        "use_cache": False,
        "return_dict": True,
    }
    if prepare_dec_ids is not None:
        forward_kwargs["decoder_input_ids"] = prepare_dec_ids(labels=labels)
    else:
        forward_kwargs["labels"] = labels

    ctx = torch.enable_grad() if use_grad else torch.no_grad()
    with ctx:
        outputs = model(**forward_kwargs)
        return decoder_token_logprobs_and_entropy(
            outputs.logits,
            labels,
            compute_entropy=compute_entropy,
            compute_entropy_grad=compute_entropy_grad,
        )


def _generate_greedy_chunk(
    *,
    model: Any,
    tokenizer: Any,
    chunk: Sequence[GrpoPromptExample],
    max_length: int,
    device: Any,
    enable_repetition_loop_stopping: bool = True,
) -> list[str]:
    from transformers import StoppingCriteriaList

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    enc_inputs = _pad_encoder_inputs_batch(chunk, pad_token_id=pad_id, device=device)

    gen_kwargs: dict[str, Any] = {
        **enc_inputs,
        "do_sample": False,
        "num_beams": 1,
        "max_length": max_length,
        "use_cache": True,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }
    if enable_repetition_loop_stopping:
        criteria = build_repetition_loop_stopping_criteria(
            eos_token_ids=eos_id,
            pad_token_id=pad_id,
            batch_size=len(chunk),
        )
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([criteria])
    preds = model.generate(**gen_kwargs)
    return cast(list[str], tokenizer.batch_decode(preds, skip_special_tokens=True))


def evaluate_grpo_checkpoint(
    *,
    model: Any,
    tokenizer: Any,
    examples: Sequence[GrpoPromptExample],
    task: TrainingTask,
    config: GrpoTrainingConfig,
    device: Any,
    lora_snapshots: Sequence[LoraBaseWeightSnapshot] | None = None,
    predictions_output_path: Path | None = None,
) -> dict[str, float]:
    """Run deterministic length-bucketed greedy evaluation matching SFT structured_metrics."""

    import torch

    was_training = model.training
    model.eval()
    generated_texts: list[str] = [""] * len(examples)
    reference_texts = [ex.reference_text for ex in examples]
    if examples:
        plans = plan_token_budget_batches(
            [len(ex.input_ids) for ex in examples],
            max_batch_size=config.evaluation.per_device_batch_size,
            max_batch_tokens=config.evaluation.max_batch_tokens,
            min_long_batch_size=min(2, config.evaluation.per_device_batch_size),
            sort_descending=True,
        )
        with zero_drift_merged_inference(lora_snapshots), torch.no_grad():
            for plan in plans:
                chunk = [examples[idx] for idx in plan.indices]
                decoded = _generate_greedy_chunk(
                    model=model,
                    tokenizer=tokenizer,
                    chunk=chunk,
                    max_length=config.evaluation.generation_max_length,
                    device=device,
                    enable_repetition_loop_stopping=config.rollout.enable_repetition_loop_stopping,
                )
                for idx, text in zip(plan.indices, decoded, strict=True):
                    generated_texts[idx] = text

    if was_training:
        model.train()

    metrics, assessments = structured_metrics(
        generated_texts,
        reference_texts,
        task,
        case_sensitive=config.evaluation.case_sensitive,
    )
    if predictions_output_path is not None:
        lines = [
            canonical_json_bytes({"document_id": ex.document_id, **assessment.to_dict()})
            for ex, assessment in zip(examples, assessments, strict=True)
        ]
        payload = b"\n".join(lines) + (b"\n" if lines else b"")
        if os.name == "nt":
            predictions_output_path.parent.mkdir(parents=True, exist_ok=True)
            predictions_output_path.write_bytes(payload)
        else:
            atomic_write_bytes(predictions_output_path, payload)
    return metrics


def score_pool_difficulty(
    *,
    project_root: Path,
    config: GrpoTrainingConfig,
    prompt: PromptTemplate,
    task: TrainingTask,
    output_path: Path,
) -> dict[str, Any]:
    """Score every training record with the initial SFT checkpoint for RLVR difficulty filtering."""

    import torch
    from transformers import AutoTokenizer

    device = torch.device("cuda" if config.runtime.require_cuda else "cpu")
    token = os.environ.get(config.model.token_env) if config.model.token_env else None
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_name_or_path,
        revision=config.model.tokenizer_revision,
        token=token,
        local_files_only=config.model.local_files_only,
        trust_remote_code=config.model.trust_remote_code,
        use_fast=config.model.tokenizer_use_fast,
    )
    records_by_split, _ = inspect_dataset(
        project_root=project_root,
        config=cast(Any, config),
        prompt=prompt,
        task=task,
    )
    examples = build_grpo_prompt_pool(
        records=records_by_split["train"],
        tokenizer=tokenizer,
        config=config,
        prompt=prompt,
        project_root=project_root,
        apply_difficulty_filter=False,
    )
    model, _ = load_grpo_policy_model(project_root=project_root, config=config, device=device)
    model.eval()

    scored_records: dict[str, dict[str, Any]] = {}
    bs = config.evaluation.per_device_batch_size
    with torch.no_grad():
        for start in range(0, len(examples), bs):
            chunk = examples[start : start + bs]
            decoded = _generate_greedy_chunk(
                model=model,
                tokenizer=tokenizer,
                chunk=chunk,
                max_length=config.evaluation.generation_max_length,
                device=device,
            )
            for ex, text in zip(chunk, decoded, strict=True):
                sig = score_rollout(
                    generated_text=text,
                    reference_text=ex.reference_text,
                    raw_source_text=ex.raw_source_text,
                    task=task,
                    weights=config.rewards,
                )
                rel = 1.0 if sig.cargo_relation_f1 is None else sig.cargo_relation_f1
                cat = 1.0 if sig.category_f1 is None else sig.category_f1
                comp = (sig.field_f1 + rel + cat) / 3.0
                scored_records[ex.document_id] = {
                    "json_valid": sig.json_valid,
                    "schema_valid": sig.schema_valid,
                    "field_f1": round(sig.field_f1, 6),
                    "cargo_relation_f1": (
                        None if sig.cargo_relation_f1 is None else round(sig.cargo_relation_f1, 6)
                    ),
                    "category_f1": (
                        None if sig.category_f1 is None else round(sig.category_f1, 6)
                    ),
                    "composite_f1": round(comp, 6),
                    "hallucination_rate": round(sig.hallucination_rate, 6),
                    "exact_match": sig.exact_match,
                }

    payload = {
        "schema_version": 1,
        "created_at": _utc_now(),
        "sft_adapter_path": config.init.sft_adapter_path,
        "total_scored": len(scored_records),
        "records": scored_records,
    }
    atomic_publish_json(output_path, payload)
    return {
        "output_path": str(output_path),
        "sha256": sha256_file(output_path),
        "total_scored": len(scored_records),
        "imperfect_count": sum(1 for r in scored_records.values() if r["composite_f1"] < 0.9999),
    }


def _encoder_has_trainable_parameters(model: Any) -> bool:
    """Return True if any encoder parameter (LoRA or spatial_encoder) requires gradients."""

    encoder = model.get_encoder()
    return any(param.requires_grad for param in encoder.parameters())


def _build_grpo_optimizer(model: Any, config: GrpoTrainingConfig) -> tuple[Any, list[Any]]:
    """Build AdamW with decay/no-decay separation and optional spatial LR/WD groups."""

    import torch

    spatial_cfg = config.model.spatial_embeddings
    base_lr = config.optimization.learning_rate
    base_wd = config.optimization.weight_decay
    spatial_lr = (
        base_lr * spatial_cfg.lr_multiplier if spatial_cfg is not None else base_lr
    )
    spatial_wd = spatial_cfg.weight_decay if spatial_cfg is not None else base_wd

    lora_decay: list[Any] = []
    lora_nodecay: list[Any] = []
    spatial_decay: list[Any] = []
    spatial_nodecay: list[Any] = []
    trainable_params: list[Any] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        trainable_params.append(param)
        is_spatial = ".spatial_encoder." in name
        is_decay = (
            param.ndim >= 2
            and not name.endswith(".bias")
            and not name.endswith(".gate")
            and "norm" not in name.lower()
        )
        if is_spatial:
            (spatial_decay if is_decay else spatial_nodecay).append(param)
        else:
            (lora_decay if is_decay else lora_nodecay).append(param)

    if not trainable_params:
        raise RuntimeError("GRPO policy model has zero trainable parameters")

    param_groups = [
        group
        for group in (
            {"params": lora_decay, "lr": base_lr, "weight_decay": base_wd},
            {"params": lora_nodecay, "lr": base_lr, "weight_decay": 0.0},
            {"params": spatial_decay, "lr": spatial_lr, "weight_decay": spatial_wd},
            {"params": spatial_nodecay, "lr": spatial_lr, "weight_decay": 0.0},
        )
        if group["params"]
    ]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=base_lr,
        betas=(config.optimization.adam_beta1, config.optimization.adam_beta2),
        eps=config.optimization.adam_epsilon,
        weight_decay=base_wd,
    )
    return optimizer, trainable_params


def _backward_grpo_group_encoder_once(
    *,
    model: Any,
    enc_inputs: Mapping[str, Any],
    cached_encoder_hidden: Any,
    encoder_attention_mask: Any,
    labels: Any,
    advs: Any,
    old_lp: Any,
    ref_lp: Any | None = None,
    ref_hidden_states: Any | None = None,
    project_ref_logits: Callable[[Any], Any] | None = None,
    encoder_has_trainable: bool,
    micro_batch_rollouts: int,
    total_rollouts_in_step: int,
    loss_config: Any,
    max_completion_tokens: int,
) -> tuple[float, float, float, float]:
    """Run exact encoder-once backprop across micro-batched decoder rollouts for one prompt.

    When the encoder has trainable parameters (LoRA or SpatialBBoxEncoder), encodes the prompt
    once with gradients enabled, detaches an intermediate leaf `enc_leaf` for decoder micro-batch
    accumulation, and invokes a single `enc_out.backward(enc_leaf.grad)` at group end. This yields
    exact gradients identical to encoding each rollout independently while keeping O(1) encoder
    activation memory.
    """

    from document_ocr.training.grpo_loss import compute_dr_grpo_loss

    use_full_vocab_kl = loss_config.kl_estimator == "full_vocab"
    if use_full_vocab_kl and (ref_hidden_states is None or project_ref_logits is None):
        raise ValueError(
            "kl_estimator='full_vocab' requires ref_hidden_states and project_ref_logits"
        )

    enc_out: Any = None
    if encoder_has_trainable:
        enc_out = model.get_encoder()(**enc_inputs, return_dict=True).last_hidden_state
        enc_hidden = enc_out.detach().requires_grad_(True)
    else:
        enc_hidden = cached_encoder_hidden

    g_total = int(labels.shape[0])
    denom_rollouts = float(max(total_rollouts_in_step, 1))
    loss_acc = 0.0
    kl_acc = 0.0
    ent_acc = 0.0
    clip_hi_acc = 0.0

    for start in range(0, g_total, micro_batch_rollouts):
        end = min(start + micro_batch_rollouts, g_total)
        scale = float(end - start) / denom_rollouts
        if use_full_vocab_kl:
            assert ref_hidden_states is not None and project_ref_logits is not None
            cur_lp, cur_ent, cur_full_kl, cur_mask = _forward_decoder_logprobs_with_full_kl(
                model=model,
                encoder_hidden_states=enc_hidden,
                encoder_attention_mask=encoder_attention_mask,
                labels=labels[start:end],
                ref_hidden_states=ref_hidden_states[start:end],
                project_ref_logits=project_ref_logits,
                use_grad=True,
                compute_entropy_grad=loss_config.entropy_bonus_coef > 0.0,
            )
            loss_out = compute_dr_grpo_loss(
                log_probs=cur_lp,
                old_log_probs=old_lp[start:end],
                ref_log_probs=None,
                token_advantages=advs[start:end],
                completion_mask=cur_mask,
                config=loss_config,
                token_entropy=cur_ent,
                precomputed_token_kl=cur_full_kl,
                max_completion_tokens=max_completion_tokens,
            )
        else:
            assert ref_lp is not None
            cur_lp, cur_ent, cur_mask = _forward_decoder_logprobs(
                model=model,
                encoder_hidden_states=enc_hidden,
                encoder_attention_mask=encoder_attention_mask,
                labels=labels[start:end],
                use_grad=True,
                compute_entropy=True,
                compute_entropy_grad=loss_config.entropy_bonus_coef > 0.0,
            )
            loss_out = compute_dr_grpo_loss(
                log_probs=cur_lp,
                old_log_probs=old_lp[start:end],
                ref_log_probs=ref_lp[start:end],
                token_advantages=advs[start:end],
                completion_mask=cur_mask,
                config=loss_config,
                token_entropy=cur_ent,
                max_completion_tokens=max_completion_tokens,
            )
        (loss_out.loss * scale).backward()
        loss_acc += loss_out.policy_loss * scale
        kl_acc += loss_out.kl_div * scale
        ent_acc += loss_out.entropy * scale
        clip_hi_acc += loss_out.clip_frac_high * scale

    if enc_out is not None and enc_hidden.grad is not None:
        enc_out.backward(enc_hidden.grad)

    return loss_acc, kl_acc, ent_acc, clip_hi_acc


def _make_lr_scheduler(optimizer: Any, config: GrpoTrainingConfig) -> Any:
    import torch

    opt_cfg = config.optimization
    total = opt_cfg.max_steps
    warmup = opt_cfg.warmup_steps

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if opt_cfg.lr_scheduler_type == "constant":
            return 1.0
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
        floor = opt_cfg.min_lr_ratio
        if opt_cfg.lr_scheduler_type == "linear":
            return floor + (1.0 - floor) * max(0.0, 1.0 - progress)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_grpo_training(
    *,
    project_root: Path,
    config_path: Path,
    config: GrpoTrainingConfig,
    prompt: PromptTemplate,
    task: TrainingTask,
) -> dict[str, Any]:
    """Execute one Dr. GRPO / Span-Dr.GRPO RLVR post-training run with full provenance."""

    os.environ.setdefault("PYTORCH_ALLOC_CONF", config.runtime.cuda_allocator_conf)
    import torch
    from transformers import AutoTokenizer, set_seed

    from document_ocr.training.spatial_embeddings import unwrap_spatial_encoder

    config_payload = config_path.read_bytes()
    if parse_grpo_training_config(config_payload) != config:
        raise RuntimeError("GRPO configuration changed between validation and startup")

    output_root = resolve_config_path(project_root, config.run.output_dir).resolve()
    run_dir = output_root / config.run.run_id
    if run_dir.exists() or run_dir.is_symlink():
        raise RuntimeError(f"GRPO run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_publish_bytes(run_dir / "config.yaml", config_payload)
    atomic_publish_json(run_dir / "resolved-config.json", config.model_dump(mode="json"))
    atomic_publish_bytes(run_dir / "prompt.txt", prompt.encoded)
    atomic_write_bytes(
        run_dir / "status.json",
        canonical_json_bytes({"status": "running", "run_id": config.run.run_id, "at": _utc_now()})
        + b"\n",
    )

    device = torch.device("cuda" if config.runtime.require_cuda else "cpu")
    if config.runtime.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("runtime.require_cuda=true but CUDA is unavailable")
    if config.runtime.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    set_seed(config.optimization.seed)

    token = os.environ.get(config.model.token_env) if config.model.token_env else None
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.tokenizer_name_or_path,
        revision=config.model.tokenizer_revision,
        token=token,
        local_files_only=config.model.local_files_only,
        trust_remote_code=config.model.trust_remote_code,
        use_fast=config.model.tokenizer_use_fast,
    )
    records_by_split, inspection = inspect_dataset(
        project_root=project_root,
        config=cast(Any, config),
        prompt=prompt,
        task=task,
    )
    train_pool = build_grpo_prompt_pool(
        records=records_by_split["train"],
        tokenizer=tokenizer,
        config=config,
        prompt=prompt,
        project_root=project_root,
    )
    eval_split = config.evaluation.split
    eval_pool = (
        build_grpo_prompt_pool(
            records=records_by_split[eval_split],
            tokenizer=tokenizer,
            config=config,
            prompt=prompt,
            project_root=project_root,
            apply_difficulty_filter=False,
        )
        if records_by_split[eval_split]
        else []
    )
    model, model_facts = load_grpo_policy_model(
        project_root=project_root, config=config, device=device
    )

    encoder_has_trainable = _encoder_has_trainable_parameters(model)
    use_full_vocab_kl = config.loss.kl_estimator == "full_vocab"
    project_ref_logits: Callable[[Any], Any] | None = (
        _resolve_decoder_lm_head_projector(model)[1] if use_full_vocab_kl else None
    )
    lora_snapshots: tuple[LoraBaseWeightSnapshot, ...] | None = (
        capture_lora_base_snapshots(model) if config.rollout.zero_drift_merged_rollouts else None
    )
    optimizer, trainable_params = _build_grpo_optimizer(model, config)
    scheduler = _make_lr_scheduler(optimizer, config)

    events_path = run_dir / config.logging.structured_log
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events_stream = events_path.open("a", encoding="utf-8", buffering=1)

    def _log_event(payload: dict[str, Any]) -> None:
        line = canonical_json_bytes({"timestamp": _utc_now(), **payload}).decode("utf-8")
        events_stream.write(line + "\n")

    def _eval_pred_path(step_idx: int) -> Path | None:
        if not config.evaluation.save_predictions:
            return None
        return run_dir / "evaluations" / f"step-{step_idx}" / "predictions.jsonl"

    terminal_logs_enabled = config.logging.log_level != "error"
    rollout_batch_prompts = (
        config.rollout.batch_prompts
        if config.rollout.batch_prompts is not None
        else config.optimization.prompts_per_step
    )
    best_metric = -float("inf")
    best_checkpoint_dir: Path | None = None
    eval_history: list[dict[str, Any]] = []
    skipped_zero_var = 0
    loop_stopped_rollouts = 0
    total_rollouts = 0
    global_step = 0
    started_at = time.perf_counter()
    last_eval_seconds = 0.0

    _emit_terminal_log(
        f"[grpo start] run_id={config.run.run_id} | train_pool={len(train_pool)} "
        f"eval_pool={len(eval_pool)} | max_steps={config.optimization.max_steps} "
        f"prompts/step={config.optimization.prompts_per_step} G={config.rollout.group_size} "
        f"batch_prompts={rollout_batch_prompts} T={config.rollout.temperature} "
        f"kl={config.loss.kl_estimator}({config.loss.kl_beta:g}) | "
        f"trainable={model_facts['trainable_parameters']:,} "
        f"enc_trainable={encoder_has_trainable} "
        f"spatial_trainable={config.init.train_spatial_encoder} "
        f"merged_rollouts={bool(lora_snapshots)}",
        enabled=terminal_logs_enabled,
    )

    try:
        if config.evaluation.eval_on_start and eval_pool:
            _emit_terminal_log(
                f"[grpo eval step=  0] running initial validation on {len(eval_pool)} docs "
                f"(bs={config.evaluation.per_device_batch_size})...",
                enabled=terminal_logs_enabled,
            )
            eval_started = time.perf_counter()
            init_metrics = evaluate_grpo_checkpoint(
                model=model,
                tokenizer=tokenizer,
                examples=eval_pool,
                task=task,
                config=config,
                device=device,
                lora_snapshots=lora_snapshots,
                predictions_output_path=_eval_pred_path(0),
            )
            eval_elapsed = time.perf_counter() - eval_started
            last_eval_seconds = eval_elapsed
            _log_event({"event": "eval", "step": 0, "metrics": init_metrics})
            eval_history.append({"step": 0, "metrics": init_metrics})
            best_metric = float(init_metrics[config.evaluation.metric_for_best_model])
            _emit_terminal_log(
                _format_grpo_eval_log(
                    step=0, eval_seconds=eval_elapsed, metrics=init_metrics, is_best=False
                ),
                enabled=terminal_logs_enabled,
            )

        num_epochs_ceil = math.ceil(config.optimization.num_epochs)
        prompt_buffer: list[
            tuple[GrpoPromptExample, GeneratedGroupRollouts, GroupAdvantageResult]
        ] = []
        train_loop_started = time.perf_counter()
        step_started = train_loop_started

        for epoch in range(num_epochs_ceil):
            if global_step >= config.optimization.max_steps:
                break
            ordered_prompts = _order_epoch_prompts_with_local_length_bucketing(
                sample_epoch_prompt_order(train_pool, epoch=epoch, sampling=config.sampling),
                batch_prompts=(
                    rollout_batch_prompts if config.rollout.backend == "hf_encoder_once" else 1
                ),
            )
            cursor = 0
            while cursor < len(ordered_prompts) and global_step < config.optimization.max_steps:
                needed = config.optimization.prompts_per_step - len(prompt_buffer)
                if config.rollout.backend == "vllm_server":
                    batch_examples = [ordered_prompts[cursor]]
                    cursor += 1
                    batch_rollouts = [
                        generate_group_rollouts_vllm(
                            model=model,
                            tokenizer=tokenizer,
                            example=batch_examples[0],
                            rollout_cfg=config.rollout,
                            device=device,
                        )
                    ]
                else:
                    batch_examples, cursor = _take_next_rollout_batch(
                        ordered_prompts,
                        cursor=cursor,
                        max_prompts=min(needed, rollout_batch_prompts),
                        max_batch_encoder_tokens=config.rollout.max_batch_encoder_tokens,
                    )
                    with zero_drift_merged_inference(lora_snapshots):
                        batch_rollouts = generate_batched_group_rollouts_encoder_once(
                            model=model,
                            tokenizer=tokenizer,
                            examples=batch_examples,
                            rollout_cfg=config.rollout,
                            device=device,
                        )

                for example, rollouts in zip(batch_examples, batch_rollouts, strict=True):
                    total_rollouts += len(rollouts.generated_texts)
                    loop_stopped_rollouts += rollouts.loop_stopped_count
                    group_adv = compute_group_advantages(
                        generated_texts=rollouts.generated_texts,
                        completion_token_counts=[len(seq) for seq in rollouts.completion_ids],
                        reference_text=example.reference_text,
                        raw_source_text=example.raw_source_text,
                        task=task,
                        tokenizer=tokenizer,
                        reward_config=config.rewards,
                        span_config=config.span_credit,
                        advantage_config=config.advantage,
                    )
                    if group_adv.skipped_zero_variance:
                        skipped_zero_var += 1
                        continue
                    prompt_buffer.append((example, rollouts, group_adv))

                if len(prompt_buffer) < config.optimization.prompts_per_step:
                    continue

                # Precompute exact on-policy old_log_probs & frozen reference KL targets.
                prepared_groups: list[
                    tuple[
                        dict[str, Any],
                        Any,
                        Any,
                        Any,
                        Any,
                        Any,
                        Any | None,
                        Any | None,
                        GroupAdvantageResult,
                    ]
                ] = []
                model.eval()
                recompute_ref_encoder = encoder_has_trainable
                recompute_old_encoder = encoder_has_trainable and bool(lora_snapshots)
                micro_bs = config.optimization.micro_batch_rollouts
                for grp_example, grp_rollouts, grp_adv in prompt_buffer:
                    enc_inputs = _encoder_inputs_for_example(grp_example, device)
                    labels, advs = _pad_completion_batch(
                        grp_rollouts.completion_ids,
                        grp_adv.token_advantages,
                        device=device,
                    )
                    if recompute_old_encoder:
                        with torch.no_grad():
                            old_enc_h = model.get_encoder()(
                                **enc_inputs, return_dict=True
                            ).last_hidden_state.detach()
                    else:
                        old_enc_h = grp_rollouts.encoder_outputs
                    old_lp, _, _ = _forward_decoder_logprobs(
                        model=model,
                        encoder_hidden_states=old_enc_h,
                        encoder_attention_mask=grp_rollouts.encoder_attention_mask,
                        labels=labels,
                        use_grad=False,
                        compute_entropy=False,
                        micro_batch_size=micro_bs,
                    )
                    ref_lp: Any | None = None
                    ref_hidden: Any | None = None
                    with _reference_policy_context(
                        model,
                        merged_reference_base=config.init.merge_sft_adapter_into_reference,
                        policy_adapter_name=config.peft.adapter_name,
                    ):
                        if recompute_ref_encoder:
                            ref_enc_h = model.get_encoder()(
                                **enc_inputs, return_dict=True
                            ).last_hidden_state.detach()
                        else:
                            ref_enc_h = old_enc_h
                        if use_full_vocab_kl:
                            ref_hidden = _forward_decoder_hidden_states(
                                model=model,
                                encoder_hidden_states=ref_enc_h,
                                encoder_attention_mask=grp_rollouts.encoder_attention_mask,
                                labels=labels,
                                micro_batch_size=micro_bs,
                            )
                        else:
                            ref_lp, _, _ = _forward_decoder_logprobs(
                                model=model,
                                encoder_hidden_states=ref_enc_h,
                                encoder_attention_mask=grp_rollouts.encoder_attention_mask,
                                labels=labels,
                                use_grad=False,
                                compute_entropy=False,
                                micro_batch_size=micro_bs,
                            )
                    prepared_groups.append(
                        (
                            enc_inputs,
                            old_enc_h,
                            grp_rollouts.encoder_attention_mask,
                            labels,
                            advs,
                            old_lp.detach(),
                            ref_lp.detach() if ref_lp is not None else None,
                            ref_hidden.detach() if ref_hidden is not None else None,
                            grp_adv,
                        )
                    )

                # PPO epochs over buffered prompt groups with exact encoder-once backprop.
                model.train()
                if not config.init.train_spatial_encoder:
                    frozen_spatial = unwrap_spatial_encoder(model)
                    if frozen_spatial is not None:
                        frozen_spatial.eval()
                step_loss_acc = 0.0
                step_kl_acc = 0.0
                step_ent_acc = 0.0
                step_clip_hi_acc = 0.0
                total_rollouts_in_step = sum(int(item[3].shape[0]) for item in prepared_groups)
                for _ in range(config.optimization.ppo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    for (
                        enc_inputs,
                        enc_h,
                        enc_m,
                        labels,
                        advs,
                        old_lp,
                        ref_lp,
                        ref_hidden,
                        _,
                    ) in prepared_groups:
                        grp_loss, grp_kl, grp_ent, grp_clip_hi = (
                            _backward_grpo_group_encoder_once(
                                model=model,
                                enc_inputs=enc_inputs,
                                cached_encoder_hidden=enc_h,
                                encoder_attention_mask=enc_m,
                                labels=labels,
                                advs=advs,
                                old_lp=old_lp,
                                ref_lp=ref_lp,
                                ref_hidden_states=ref_hidden,
                                project_ref_logits=project_ref_logits,
                                encoder_has_trainable=encoder_has_trainable,
                                micro_batch_rollouts=micro_bs,
                                total_rollouts_in_step=total_rollouts_in_step,
                                loss_config=config.loss,
                                max_completion_tokens=config.rollout.max_new_tokens,
                            )
                        )
                        step_loss_acc += grp_loss
                        step_kl_acc += grp_kl
                        step_ent_acc += grp_ent
                        step_clip_hi_acc += grp_clip_hi

                    torch.nn.utils.clip_grad_norm_(
                        trainable_params, config.optimization.max_grad_norm
                    )
                    optimizer.step()

                step_lr = float(scheduler.get_last_lr()[0])
                scheduler.step()
                global_step += 1
                mean_reward = sum(g[8].reward_mean for g in prepared_groups) / len(prepared_groups)
                merged_signals: dict[str, float] = {}
                for sig_name in (
                    "json_valid",
                    "schema_valid",
                    "field_f1",
                    "cargo_relation_f1",
                    "category_f1",
                    "hallucination_rate",
                ):
                    vals = [
                        g[8].signal_means[sig_name]
                        for g in prepared_groups
                        if sig_name in g[8].signal_means
                    ]
                    if vals:
                        merged_signals[sig_name] = round(sum(vals) / len(vals), 5)

                step_payload = {
                    "event": "step",
                    "step": global_step,
                    "epoch": epoch,
                    "lr": step_lr,
                    "reward_mean": round(mean_reward, 5),
                    "policy_loss": round(step_loss_acc / config.optimization.ppo_epochs, 6),
                    "kl_div": round(step_kl_acc / config.optimization.ppo_epochs, 6),
                    "entropy": round(step_ent_acc / config.optimization.ppo_epochs, 5),
                    "clip_frac_high": round(
                        step_clip_hi_acc / config.optimization.ppo_epochs, 5
                    ),
                    "skipped_zero_var_groups": skipped_zero_var,
                    "loop_stopped_rollouts": loop_stopped_rollouts,
                    "signals": merged_signals,
                }
                _log_event(step_payload)
                now_ts = time.perf_counter()
                step_elapsed = now_ts - step_started
                avg_step_s = (now_ts - train_loop_started) / max(global_step, 1)
                remaining_steps = max(0, config.optimization.max_steps - global_step)
                remaining_evals = (
                    (config.optimization.max_steps // config.evaluation.eval_steps)
                    - (global_step // config.evaluation.eval_steps)
                    if eval_pool
                    else 0
                )
                eta_s = avg_step_s * remaining_steps + last_eval_seconds * max(0, remaining_evals)
                should_log_step = (
                    (global_step == 1 and config.logging.first_step)
                    or (global_step % config.logging.steps == 0)
                    or (global_step >= config.optimization.max_steps)
                )
                if should_log_step:
                    _emit_terminal_log(
                        _format_grpo_step_log(
                            step=global_step,
                            max_steps=config.optimization.max_steps,
                            epoch=epoch,
                            step_seconds=step_elapsed,
                            avg_step_seconds=avg_step_s,
                            elapsed_seconds=now_ts - started_at,
                            eta_seconds=eta_s,
                            payload=step_payload,
                        ),
                        enabled=terminal_logs_enabled,
                    )
                prompt_buffer.clear()

                if eval_pool and global_step % config.evaluation.eval_steps == 0:
                    eval_started = time.perf_counter()
                    metrics = evaluate_grpo_checkpoint(
                        model=model,
                        tokenizer=tokenizer,
                        examples=eval_pool,
                        task=task,
                        config=config,
                        device=device,
                        lora_snapshots=lora_snapshots,
                        predictions_output_path=_eval_pred_path(global_step),
                    )
                    eval_elapsed = time.perf_counter() - eval_started
                    last_eval_seconds = eval_elapsed
                    _log_event({"event": "eval", "step": global_step, "metrics": metrics})
                    eval_history.append({"step": global_step, "metrics": metrics})
                    score_val = float(metrics[config.evaluation.metric_for_best_model])
                    is_new_best = False
                    if global_step % config.evaluation.save_steps == 0:
                        ckpt_dir = run_dir / "checkpoints" / f"step-{global_step}"
                        _save_grpo_policy_checkpoint(
                            model, ckpt_dir, policy_adapter_name=config.peft.adapter_name
                        )
                        if score_val >= best_metric:
                            best_metric = score_val
                            best_checkpoint_dir = ckpt_dir
                            is_new_best = True
                    _emit_terminal_log(
                        _format_grpo_eval_log(
                            step=global_step,
                            eval_seconds=eval_elapsed,
                            metrics=metrics,
                            is_best=is_new_best,
                        ),
                        enabled=terminal_logs_enabled,
                    )
                    # Exclude eval time from train-step ETA average.
                    train_loop_started += time.perf_counter() - eval_started
                step_started = time.perf_counter()

        final_dir = run_dir / "final-adapter"
        _save_grpo_policy_checkpoint(
            model, final_dir, policy_adapter_name=config.peft.adapter_name
        )
        total_duration = round(time.perf_counter() - started_at, 2)
        _emit_terminal_log(
            f"[grpo complete] steps={global_step} rollouts={total_rollouts} "
            f"skipped_zero_var={skipped_zero_var} loop_stopped={loop_stopped_rollouts} "
            f"duration={_format_duration_compact(total_duration)} "
            f"best_{config.evaluation.metric_for_best_model}={best_metric:.4f} "
            f"best_ckpt={best_checkpoint_dir}",
            enabled=terminal_logs_enabled,
        )

        manifest = {
            "schema_version": 1,
            "status": "complete",
            "objective": config.objective,
            "run_id": config.run.run_id,
            "completed_at": _utc_now(),
            "duration_seconds": total_duration,
            "global_steps": global_step,
            "total_rollouts": total_rollouts,
            "skipped_zero_variance_groups": skipped_zero_var,
            "loop_stopped_rollouts": loop_stopped_rollouts,
            "best_metric_name": config.evaluation.metric_for_best_model,
            "best_metric_value": best_metric,
            "best_checkpoint": str(best_checkpoint_dir) if best_checkpoint_dir else None,
            "model": model_facts,
            "dataset": inspection.to_dict(),
            "eval_history": eval_history,
        }
        atomic_publish_json(run_dir / "manifest.json", manifest)
        atomic_write_bytes(
            run_dir / "status.json",
            canonical_json_bytes(
                {"status": "complete", "run_id": config.run.run_id, "at": _utc_now()}
            )
            + b"\n",
        )
        return manifest
    except BaseException as exc:
        atomic_write_bytes(
            run_dir / "status.json",
            canonical_json_bytes(
                {
                    "status": "failed",
                    "run_id": config.run.run_id,
                    "error_type": type(exc).__name__,
                    "at": _utc_now(),
                }
            )
            + b"\n",
        )
        raise
    finally:
        events_stream.flush()
        events_stream.close()
