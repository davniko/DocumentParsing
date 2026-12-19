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
from document_ocr.spatial_inputs.paddle import serialize as serialize_paddle
from document_ocr.spatial_inputs.page_budget import clip_paddle_pages_to_token_budget
from document_ocr.training.config import resolve_config_path
from document_ocr.training.data import NormalizedRecord, inspect_dataset
from document_ocr.training.grpo_config import (
    GrpoRolloutConfig,
    GrpoSamplingConfig,
    GrpoSpanDpoConfig,
    GrpoTrainingConfig,
    parse_grpo_training_config,
)
from document_ocr.training.grpo_rewards import (
    GroupAdvantageResult,
    RolloutSignalScores,
    TokenDiffDpoWeights,
    compute_group_advantages,
    compute_span_dpo_token_multipliers,
    compute_token_diff_dpo_weights,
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
    luffy_leaves = int(payload.get("luffy_guided_leaves", 0))
    luffy_suffix = (
        f" | luffy={luffy_leaves}L/{int(payload.get('luffy_active_tokens', 0))}T"
        f"(p={float(payload.get('luffy_mean_prob', 0.0)):.2f})"
        if luffy_leaves > 0
        else ""
    )
    gnorm_suffix = (
        f" gnorm={float(payload['grad_norm']):.3f}" if "grad_norm" in payload else ""
    )
    drift_suffix = (
        f" w_drift={float(payload['sft_weight_drift_l2']):.4f}"
        if "sft_weight_drift_l2" in payload
        else ""
    )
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
        f"clip={float(payload['clip_frac_high']):.3f}"
        f"{gnorm_suffix}"
        f"{drift_suffix} "
        f"skip={int(payload['skipped_zero_var_groups'])} "
        f"loop={int(payload['loop_stopped_rollouts'])}"
        f"{sig_suffix}"
        f"{luffy_suffix}"
    )


def _format_span_dpo_step_log(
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
        )
        if key in sig
    ]
    sig_suffix = (" | " + " ".join(sig_parts)) if sig_parts else ""
    drift_suffix = (
        f" w_drift={float(payload['sft_weight_drift_l2']):.4f}"
        if "sft_weight_drift_l2" in payload
        else ""
    )
    return (
        f"[dpo  step {step:3d}/{max_steps} ({pct:5.1f}%) | ep {epoch} | "
        f"{step_seconds:4.1f}s (avg {avg_step_seconds:4.1f}s) | "
        f"elap {_format_duration_compact(elapsed_seconds)} | "
        f"ETA {_format_duration_compact(eta_seconds)}] "
        f"lr={float(payload['lr']):.2e} "
        f"Rg={float(payload['reward_mean']):.4f} "
        f"dpo={float(payload['dpo_loss']):.4f} "
        f"marg={float(payload['margin']):+.3f} "
        f"kl={float(payload['kl_div']):.5f} "
        f"rpo={float(payload['rpo_nll']):.3f} "
        f"gnorm={float(payload['grad_norm']):.3f}"
        f"{drift_suffix} "
        f"hunks={int(payload['hunks'])} "
        f"src={int(payload['on_policy_pairs'])}onp/{int(payload['minimal_gt_pairs'])}gt "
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


def _is_better_grpo_eval_checkpoint(
    metrics: Mapping[str, float],
    *,
    metric_name: str,
    best_metric: float,
    best_json_valid: float | None,
) -> bool:
    """Return True iff `metrics` beats `best_metric` without regressing JSON validity.

    Prevents invalid-JSON regressions on 0-container documents from inflating micro-F1
    (by dropping false-positive relations/categories) and hijacking `*NEW BEST*` selection.
    """

    score_val = float(metrics[metric_name])
    if not math.isfinite(score_val):
        return False
    cur_json = metrics.get("json_valid")
    if (
        best_json_valid is not None
        and cur_json is not None
        and float(cur_json) < best_json_valid - 1e-9
    ):
        return False
    return score_val >= best_metric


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
    reference_token_ids: tuple[int, ...] | None = None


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


@dataclass(frozen=True, slots=True)
class SpanDpoSelectedPair:
    """One selected `(win, lose)` preference pair for Online Minimal-Edit Token-Diff Span-DPO."""

    example: GrpoPromptExample
    win_ids: list[int]
    lose_ids: list[int]
    weights: TokenDiffDpoWeights
    pair_source: str
    rpo_nll_weight: float
    greedy_reward: float
    win_reward: float
    greedy_signals: RolloutSignalScores
    encoder_outputs: Any
    encoder_attention_mask: Any


@dataclass(frozen=True, slots=True)
class _PreparedSpanDpoItem:
    """CPU-staged tensors for one Span-DPO pair so GPU VRAM stays O(1) across large batches."""

    cached_encoder_hidden: Any | None
    encoder_attention_mask: Any
    win_labels: Any
    lose_labels: Any
    win_weights: Any
    win_rpo_weights: Any
    lose_weights: Any
    ref_win_lp: Any
    ref_lose_lp: Any
    ref_lose_hidden: Any | None
    pair: SpanDpoSelectedPair


@dataclass(frozen=True, slots=True)
class _PreparedGrpoGroupItem:
    """CPU-staged tensors for one GRPO prompt group so GPU VRAM stays O(1) across large batches."""

    example: GrpoPromptExample
    cached_encoder_hidden: Any | None
    encoder_attention_mask: Any
    labels: Any
    advs: Any
    old_lp: Any
    ref_lp: Any | None
    ref_hidden: Any | None
    group_adv: GroupAdvantageResult
    off_labels: Any | None
    off_weights: Any | None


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

        need_ref_ids = (
            (apply_difficulty_filter and sampling.exclude_targets_exceeding_rollout_budget)
            or (apply_difficulty_filter and config.off_policy_guidance.enabled)
            or (
                apply_difficulty_filter
                and config.span_dpo.enabled
                and config.span_dpo.pair_source in ("minimal_gt", "hybrid")
            )
        )
        ref_token_ids: tuple[int, ...] | None = None
        if need_ref_ids:
            target_ids = tokenizer(
                rec.target_text,
                add_special_tokens=False,
                padding=False,
                truncation=False,
            )["input_ids"]
            if (
                apply_difficulty_filter
                and sampling.exclude_targets_exceeding_rollout_budget
                and len(target_ids) + 1 > config.rollout.max_new_tokens
            ):
                # Exclude targets that cannot close valid JSON within max_new_tokens;
                # otherwise truthful rollouts truncate and only incomplete JSONs earn reward.
                continue
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if eos_id is not None:
                ref_token_ids = tuple([int(t) for t in target_ids] + [int(eos_id)])
            else:
                ref_token_ids = tuple(int(t) for t in target_ids)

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
            input_text_for_example = rec.input_text
            if prep.max_page_tokens is not None:
                bounded_pages = clip_paddle_pages_to_token_budget(
                    pages_obj,
                    tokenizer=tokenizer,
                    max_page_tokens=prep.max_page_tokens,
                    add_special_tokens=prep.source_add_special_tokens,
                )
                pages_obj = bounded_pages.pages
                if bounded_pages.cuts:
                    raw_source_text = serialize_paddle(pages_obj, geometry="none")
                    input_text_for_example = f"{prefix}{raw_source_text}{suffix}"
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
                    input_text=input_text_for_example,
                    reference_text=rec.target_text,
                    input_ids=tuple(aligned.input_ids),
                    attention_mask=tuple(aligned.attention_mask),
                    spatial_features=tuple(tuple(row) for row in aligned.spatial_features),
                    spatial_pages=tuple(aligned.spatial_pages),
                    spatial_roles=tuple(aligned.spatial_roles),
                    sampling_weight=weight,
                    reference_token_ids=ref_token_ids,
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
                    reference_token_ids=ref_token_ids,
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
    """Deterministic prompt schedule for one RLVR epoch; fails loudly on silent weight no-ops."""

    if not examples:
        return []
    rng = random.Random(sampling.shuffle_seed + epoch * 1_000_003)
    target_count = (
        min(len(examples), sampling.max_prompts_per_epoch)
        if sampling.max_prompts_per_epoch is not None
        else len(examples)
    )
    weights = [max(float(ex.sampling_weight), 1e-6) for ex in examples]
    has_non_uniform_weights = (max(weights) - min(weights)) > 1e-9

    if not has_non_uniform_weights:
        selected = list(examples)
        rng.shuffle(selected)
        return selected[:target_count]

    if target_count >= len(examples):
        raise ValueError(
            f"Non-uniform prompt sampling weights (min={min(weights):.4g}, max={max(weights):.4g}) "
            f"would be silently discarded by without-replacement sampling because "
            f"target_count={target_count} >= pool_size={len(examples)}. "
            "Either set uniform weights (e.g. real_doc_weight=1.0, synthetic_doc_weight=1.0) "
            "or set sampling.max_prompts_per_epoch strictly below the active pool size."
        )

    # Weighted sampling without replacement via exponential-key (A-Res / Efraimidis-Spirakis).
    # Shuffle the selected subset afterward so higher-weight prompts are not front-loaded.
    scored: list[tuple[float, int]] = []
    for idx, w in enumerate(weights):
        u = max(rng.random(), 1e-12)
        key = math.log(u) / w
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
    max_window_size: int | None = None,
) -> list[GrpoPromptExample]:
    """Length-sort within local windows to reduce rollout padding without hurting mixing.

    When `max_window_size` is provided (e.g. `prompts_per_step`), caps the sorting window so
    rollout batches inside a step share tight lengths without inducing cross-step length bias.
    """

    if batch_prompts <= 1 or len(ordered_prompts) <= 1:
        return list(ordered_prompts)
    window_size = max(batch_prompts * 4, batch_prompts)
    if max_window_size is not None:
        window_size = max(batch_prompts, min(window_size, max_window_size))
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


class RowSelectiveGreedyLogitsProcessor:
    """Force exact greedy argmax on selected batch rows during a fused batched `generate()` pass.

    Runs after any constrained-decoding `LogitsProcessor` (so argmax is taken strictly over
    grammar-valid tokens) and before HuggingFace sampling warpers (`temperature`, `top_p`,
    `top_k`). Keeping only the single `argmax` token finite and masking all other vocab
    entries to `-inf` makes `softmax` strictly one-hot so `torch.multinomial` deterministically
    selects the exact greedy token on anchored rows while leaving sibling rows stochastic.
    """

    def __init__(self, greedy_row_indices: Sequence[int]) -> None:
        rows = tuple(int(r) for r in greedy_row_indices)
        if not rows:
            raise ValueError("greedy_row_indices must be non-empty")
        if any(r < 0 for r in rows):
            raise ValueError(f"greedy_row_indices must be non-negative, got {rows}")
        self.greedy_row_indices: tuple[int, ...] = rows
        self._row_idx_cache: Any = None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        del input_ids
        import torch

        if self._row_idx_cache is None or self._row_idx_cache.device != scores.device:
            self._row_idx_cache = torch.tensor(
                self.greedy_row_indices, dtype=torch.long, device=scores.device
            )
        row_idx = self._row_idx_cache
        greedy_scores = scores.index_select(0, row_idx)
        best_tokens = greedy_scores.argmax(dim=-1, keepdim=True)
        best_vals = greedy_scores.gather(dim=-1, index=best_tokens)
        finite_mask = torch.isfinite(best_vals)
        masked = torch.full_like(greedy_scores, float("-inf"))
        masked.scatter_(dim=-1, index=best_tokens, src=best_vals)
        updated = torch.where(finite_mask, masked, greedy_scores)
        scores.index_copy_(0, row_idx, updated)
        return scores


def generate_batched_group_rollouts_encoder_once(
    *,
    model: Any,
    tokenizer: Any,
    examples: Sequence[GrpoPromptExample],
    rollout_cfg: GrpoRolloutConfig,
    device: Any,
    constrained_factory: Any | None = None,
    greedy_only: bool = False,
) -> list[GeneratedGroupRollouts]:
    """Encode `B_p` prompts ONCE and generate greedy + sampled rollouts in ONE decoder pass.

    When `greedy_only=True` (or `include_greedy_rollout=True` with `group_size=1`), generates
    1 deterministic greedy rollout per prompt (`do_sample=False`).
    When `rollout_cfg.include_greedy_rollout=True` with `group_size > 1`, fuses the greedy
    anchor (slot `0` of every prompt) and the `group_size - 1` stochastic rollouts into a
    single `B_p * G` `model.generate()` pass via `RowSelectiveGreedyLogitsProcessor`,
    eliminating the sequential second decode pass (~1.85x faster on memory-bound decoders).
    """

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
    include_greedy = greedy_only or rollout_cfg.include_greedy_rollout
    run_greedy_only = greedy_only or (include_greedy and group_size == 1)
    seqs_per_prompt = 1 if run_greedy_only else group_size
    total_seqs = num_prompts * seqs_per_prompt
    enc_inputs = _pad_encoder_inputs_batch(examples, pad_token_id=pad_id, device=device)

    loop_criteria: Any = None
    with torch.no_grad():
        encoder = model.get_encoder()
        enc_out = encoder(**enc_inputs, return_dict=True)

        if run_greedy_only:
            gen_kwargs: dict[str, Any] = {
                "encoder_outputs": BaseModelOutput(last_hidden_state=enc_out.last_hidden_state),
                "attention_mask": enc_inputs["attention_mask"],
                "do_sample": False,
                "num_beams": 1,
                "max_new_tokens": rollout_cfg.max_new_tokens,
                "repetition_penalty": rollout_cfg.repetition_penalty,
                "use_cache": True,
                "pad_token_id": pad_id,
                "eos_token_id": eos_id,
            }
            if rollout_cfg.enable_repetition_loop_stopping:
                loop_criteria = build_repetition_loop_stopping_criteria(
                    eos_token_ids=eos_id,
                    pad_token_id=pad_id,
                    batch_size=total_seqs,
                )
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_criteria])
            if constrained_factory is not None:
                from transformers import LogitsProcessorList

                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [
                        constrained_factory.make_logits_processor(
                            batch_size=total_seqs, device=device
                        )
                    ]
                )
            generated = model.generate(**gen_kwargs)
        else:
            tiled_hidden = enc_out.last_hidden_state.repeat_interleave(group_size, dim=0)
            tiled_mask = enc_inputs["attention_mask"].repeat_interleave(group_size, dim=0)
            gen_kwargs = {
                "encoder_outputs": BaseModelOutput(last_hidden_state=tiled_hidden),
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
            processors: list[Any] = []
            if constrained_factory is not None:
                processors.append(
                    constrained_factory.make_logits_processor(
                        batch_size=total_seqs, device=device
                    )
                )
            if include_greedy:
                greedy_rows = [idx * group_size for idx in range(num_prompts)]
                processors.append(RowSelectiveGreedyLogitsProcessor(greedy_rows))
            if processors:
                from transformers import LogitsProcessorList

                gen_kwargs["logits_processor"] = LogitsProcessorList(processors)
            generated = model.generate(**gen_kwargs)

    if was_training:
        model.train()

    dec_start = getattr(model.config, "decoder_start_token_id", tokenizer.bos_token_id)
    seq_ids = _strip_decoder_prefix_and_trim_eos(
        generated.detach().cpu().tolist(),
        decoder_start_token_id=dec_start,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )
    seq_texts = tokenizer.batch_decode(seq_ids, skip_special_tokens=True)
    seq_loops = (
        list(loop_criteria.loop_detected) if loop_criteria is not None else [False] * total_seqs
    )

    results: list[GeneratedGroupRollouts] = []
    enc_hidden_detached = enc_out.last_hidden_state.detach()
    enc_mask_detached = enc_inputs["attention_mask"].detach()

    for idx, ex in enumerate(examples):
        seq_len = len(ex.input_ids)
        row_start = idx * seqs_per_prompt
        row_end = row_start + seqs_per_prompt
        comp_ids = seq_ids[row_start:row_end]
        gen_txts = seq_texts[row_start:row_end]
        loops_i = sum(1 for hit in seq_loops[row_start:row_end] if hit)

        # Slice each prompt back to its exact unpadded encoder length for zero-waste updates.
        results.append(
            GeneratedGroupRollouts(
                completion_ids=comp_ids,
                generated_texts=gen_txts,
                encoder_outputs=enc_hidden_detached[idx : idx + 1, :seq_len, :].contiguous(),
                encoder_attention_mask=enc_mask_detached[idx : idx + 1, :seq_len].contiguous(),
                loop_stopped_count=loops_i,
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
    constrained_factory: Any | None = None,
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
    if constrained_factory is not None:
        from transformers import LogitsProcessorList

        gen_kwargs["logits_processor"] = LogitsProcessorList(
            [constrained_factory.make_logits_processor(batch_size=len(chunk), device=device)]
        )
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
    constrained_factory: Any | None = None,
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
                    constrained_factory=constrained_factory,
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
    lora_snapshots = (
        capture_lora_base_snapshots(model) if config.rollout.zero_drift_merged_rollouts else None
    )
    constrained_factory: Any | None = None
    if config.evaluation.constrained_decoding:
        from document_ocr.training.constrained_decoding import ConstrainedJsonDecoderFactory

        constrained_factory = ConstrainedJsonDecoderFactory(tokenizer=tokenizer, task=task)

    scored_records: dict[str, dict[str, Any]] = {}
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
                constrained_factory=constrained_factory,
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


def _move_tensor_optional(tensor: Any | None, device: Any) -> Any | None:
    """Move an optional tensor to `device` only when needed (no-op on None or matching device)."""

    if tensor is None:
        return None
    return tensor if tensor.device == device else tensor.to(device)


def _resolve_sft_reference_param_name(param_name: str, *, policy_adapter_name: str) -> str | None:
    """Map a policy adapter parameter name to its frozen `_SFT_REF_ADAPTER_NAME` counterpart."""

    parts = param_name.split(".")
    holders = {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "modules_to_save"}
    for idx in range(len(parts) - 1):
        if parts[idx] in holders and parts[idx + 1] == policy_adapter_name:
            rebuilt = list(parts)
            rebuilt[idx + 1] = _SFT_REF_ADAPTER_NAME
            return ".".join(rebuilt)
    return None


def _capture_sft_anchor_refs(
    model: Any,
    *,
    policy_adapter_name: str,
    merged_reference_base: bool,
) -> dict[int, Any]:
    """Capture immutable SFT anchor tensors `{id(param): ref_tensor}` for all trainable params.

    In dual-adapter mode (`merged_reference_base=False`), aliases the already-loaded frozen
    `__grpo_sft_ref__` parameters directly with zero extra VRAM. In merged-reference mode,
    captures detached step-0 clones of the initial RL parameters.
    """

    anchor_refs: dict[int, Any] = {}
    if not merged_reference_base:
        params_by_name = dict(model.named_parameters())
        for name, param in params_by_name.items():
            if not param.requires_grad:
                continue
            ref_name = _resolve_sft_reference_param_name(
                name, policy_adapter_name=policy_adapter_name
            )
            ref_param = params_by_name.get(ref_name) if ref_name is not None else None
            if ref_param is None or tuple(ref_param.shape) != tuple(param.shape):
                raise RuntimeError(
                    f"Failed to resolve frozen SFT anchor parameter for trainable {name!r} "
                    f"(expected {ref_name!r})"
                )
            anchor_refs[id(param)] = ref_param.detach()
        return anchor_refs

    for _, param in model.named_parameters():
        if param.requires_grad:
            anchor_refs[id(param)] = param.detach().clone()
    return anchor_refs


def _apply_sft_l2_anchor_step(
    optimizer: Any,
    anchor_refs: Mapping[int, Any],
    *,
    sft_anchor_l2_weight: float,
) -> None:
    """Apply decoupled L2-SP proximal decay toward `W_sft` across all optimizer param groups.

    Matches AdamW's decoupled weight-decay step centered at `W_sft` rather than zero:
        `p <- (1 - alpha) * p + alpha * p_sft`, where `alpha = min(1.0, lr_group * weight)`.
    """

    if sft_anchor_l2_weight <= 0.0:
        return
    import torch

    with torch.no_grad():
        for group in optimizer.param_groups:
            step_alpha = min(1.0, float(group["lr"]) * float(sft_anchor_l2_weight))
            if step_alpha <= 0.0:
                continue
            for param in group["params"]:
                ref_tensor = anchor_refs.get(id(param))
                if ref_tensor is None:
                    raise RuntimeError(
                        "Missing SFT anchor reference tensor for trainable parameter in optimizer"
                    )
                target = (
                    ref_tensor
                    if ref_tensor.device == param.device and ref_tensor.dtype == param.dtype
                    else ref_tensor.to(device=param.device, dtype=param.dtype)
                )
                param.data.lerp_(target, step_alpha)


def _compute_sft_weight_drift_l2(
    trainable_params: Sequence[Any],
    anchor_refs: Mapping[int, Any],
) -> float:
    """Compute exact global L2 weight drift `||W - W_sft||_2` across all trainable parameters."""

    if not trainable_params:
        return 0.0
    import torch

    with torch.no_grad():
        sq_sum: Any | None = None
        for param in trainable_params:
            ref_tensor = anchor_refs.get(id(param))
            if ref_tensor is None:
                raise RuntimeError(
                    "Missing SFT anchor reference tensor while computing SFT weight drift"
                )
            target = (
                ref_tensor
                if ref_tensor.device == param.device and ref_tensor.dtype == param.dtype
                else ref_tensor.to(device=param.device, dtype=param.dtype)
            )
            diff = (param.detach() - target).float()
            term = (diff * diff).sum()
            sq_sum = term if sq_sum is None else (sq_sum + term)
        return math.sqrt(max(0.0, float(sq_sum.item()))) if sq_sum is not None else 0.0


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
    off_policy_labels: Any | None = None,
    off_policy_weights: Any | None = None,
    off_policy_config: Any | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Run exact encoder-once backprop across micro-batched decoder rollouts (+ optional LUFFY).

    When the encoder has trainable parameters (LoRA or SpatialBBoxEncoder), encodes the prompt
    once with gradients enabled, detaches an intermediate leaf `enc_leaf` for decoder micro-batch
    accumulation (and optional LUFFY off-policy GT leaf guidance), and invokes a single
    `enc_out.backward(enc_leaf.grad)` at group end. This yields exact gradients identical to
    encoding each rollout independently while keeping O(1) encoder activation memory.
    """

    from document_ocr.training.grpo_loss import compute_dr_grpo_loss, compute_luffy_off_policy_loss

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
    luffy_loss_acc = 0.0
    luffy_prob_val = 0.0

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

    if (
        off_policy_config is not None
        and off_policy_config.enabled
        and off_policy_labels is not None
        and off_policy_weights is not None
    ):
        gt_lp, _, gt_mask = _forward_decoder_logprobs(
            model=model,
            encoder_hidden_states=enc_hidden,
            encoder_attention_mask=encoder_attention_mask,
            labels=off_policy_labels,
            use_grad=True,
            compute_entropy=False,
            compute_entropy_grad=False,
        )
        luffy_out = compute_luffy_off_policy_loss(
            log_probs=gt_lp,
            token_weights=off_policy_weights,
            completion_mask=gt_mask,
            config=loss_config,
            shaping_gamma=off_policy_config.shaping_gamma,
            max_completion_tokens=max_completion_tokens,
        )
        luffy_scale = float(off_policy_config.weight) / denom_rollouts
        (luffy_out.loss * luffy_scale).backward()
        luffy_loss_acc = float(luffy_out.loss.detach().item()) * luffy_scale
        luffy_prob_val = luffy_out.mean_target_prob

    if enc_out is not None and enc_hidden.grad is not None:
        enc_out.backward(enc_hidden.grad)

    return loss_acc, kl_acc, ent_acc, clip_hi_acc, luffy_loss_acc, luffy_prob_val


def select_span_dpo_pair(
    *,
    example: GrpoPromptExample,
    rollouts: GeneratedGroupRollouts,
    task: TrainingTask,
    config: GrpoTrainingConfig,
    tokenizer: Any | None = None,
) -> SpanDpoSelectedPair | None:
    """Select one `(win, lose)` preference pair against the greedy rollout (`index 0`).

    - `pair_source="on_policy"`: prefers the highest-reward sampled rollout (`1..G-1`) strictly
      beating `y_greedy` by `min_on_policy_reward_margin`.
    - `pair_source="minimal_gt"`: pairs `reference_token_ids` against imperfect `y_greedy`.
    - `pair_source="hybrid"`: uses `"on_policy"` whenever a sampled rollout strictly beats
      `y_greedy`, and falls back to RPO-anchored `"minimal_gt"` strictly on zero-discovery prompts.
    """

    span_dpo = config.span_dpo
    if not rollouts.generated_texts or not rollouts.completion_ids:
        return None
    if span_dpo.route_composite_metrics and tokenizer is None:
        raise ValueError(
            "span_dpo.route_composite_metrics=true requires tokenizer in select_span_dpo_pair"
        )

    greedy_text = rollouts.generated_texts[0]
    greedy_ids = rollouts.completion_ids[0]
    greedy_sc = score_rollout(
        generated_text=greedy_text,
        reference_text=example.reference_text,
        raw_source_text=example.raw_source_text,
        task=task,
        weights=config.rewards,
    )
    if span_dpo.require_valid_greedy_json and greedy_sc.json_valid < 1.0:
        return None

    lose_mults: tuple[float, ...] | None = None
    if span_dpo.route_composite_metrics:
        lose_mults = compute_span_dpo_token_multipliers(
            greedy_ids,
            tokenizer=tokenizer,
            task=task,
            assessment=greedy_sc.assessment,
            reward_config=config.rewards,
            max_multiplier=span_dpo.composite_metric_max_multiplier,
        )

    if span_dpo.pair_source in ("on_policy", "hybrid") and len(rollouts.generated_texts) > 1:
        best_idx: int | None = None
        best_reward = greedy_sc.total_reward + span_dpo.min_on_policy_reward_margin
        for idx in range(1, len(rollouts.generated_texts)):
            cand_sc = score_rollout(
                generated_text=rollouts.generated_texts[idx],
                reference_text=example.reference_text,
                raw_source_text=example.raw_source_text,
                task=task,
                weights=config.rewards,
            )
            if cand_sc.total_reward > best_reward:
                best_reward = cand_sc.total_reward
                best_idx = idx
        if best_idx is not None:
            win_ids_onp = rollouts.completion_ids[best_idx]
            win_mults_onp = (
                compute_span_dpo_token_multipliers(
                    win_ids_onp,
                    tokenizer=tokenizer,
                    task=task,
                    assessment=greedy_sc.assessment,
                    reward_config=config.rewards,
                    max_multiplier=span_dpo.composite_metric_max_multiplier,
                )
                if span_dpo.route_composite_metrics
                else None
            )
            diff_w = compute_token_diff_dpo_weights(
                win_ids_onp,
                greedy_ids,
                boundary_weight=span_dpo.boundary_weight,
                max_hunks=span_dpo.max_diff_hunks,
                normalize_by_hunks=span_dpo.normalize_by_hunks,
                win_token_multipliers=win_mults_onp,
                lose_token_multipliers=lose_mults,
            )
            if diff_w is not None:
                return SpanDpoSelectedPair(
                    example=example,
                    win_ids=list(win_ids_onp),
                    lose_ids=list(greedy_ids),
                    weights=diff_w,
                    pair_source="on_policy",
                    rpo_nll_weight=0.0,
                    greedy_reward=greedy_sc.total_reward,
                    win_reward=best_reward,
                    greedy_signals=greedy_sc,
                    encoder_outputs=rollouts.encoder_outputs,
                    encoder_attention_mask=rollouts.encoder_attention_mask,
                )

    if span_dpo.pair_source in ("minimal_gt", "hybrid"):
        if greedy_sc.exact_match >= 1.0 or greedy_sc.total_reward >= 1.0 - 1e-6:
            return None
        if example.reference_token_ids is None:
            raise ValueError(
                f"Span-DPO pair_source={span_dpo.pair_source!r} requires reference_token_ids "
                f"on prompt {example.document_id!r}"
            )
        ref_ids = list(example.reference_token_ids)
        win_mults_gt = (
            compute_span_dpo_token_multipliers(
                ref_ids,
                tokenizer=tokenizer,
                task=task,
                assessment=greedy_sc.assessment,
                reward_config=config.rewards,
                max_multiplier=span_dpo.composite_metric_max_multiplier,
            )
            if span_dpo.route_composite_metrics
            else None
        )
        diff_w = compute_token_diff_dpo_weights(
            ref_ids,
            greedy_ids,
            boundary_weight=span_dpo.boundary_weight,
            max_hunks=span_dpo.max_diff_hunks,
            normalize_by_hunks=span_dpo.normalize_by_hunks,
            win_token_multipliers=win_mults_gt,
            lose_token_multipliers=lose_mults,
        )
        if diff_w is not None:
            return SpanDpoSelectedPair(
                example=example,
                win_ids=ref_ids,
                lose_ids=list(greedy_ids),
                weights=diff_w,
                pair_source="minimal_gt",
                rpo_nll_weight=span_dpo.rpo_nll_weight,
                greedy_reward=greedy_sc.total_reward,
                win_reward=1.0,
                greedy_signals=greedy_sc,
                encoder_outputs=rollouts.encoder_outputs,
                encoder_attention_mask=rollouts.encoder_attention_mask,
            )

    return None


def _backward_span_dpo_pair_encoder_once(
    *,
    model: Any,
    enc_inputs: Mapping[str, Any],
    cached_encoder_hidden: Any,
    encoder_attention_mask: Any,
    win_labels: Any,
    lose_labels: Any,
    win_weights: Any,
    lose_weights: Any,
    win_rpo_weights: Any | None = None,
    ref_win_lp: Any,
    ref_lose_lp: Any,
    ref_lose_hidden: Any | None,
    project_ref_logits: Callable[[Any], Any] | None,
    encoder_has_trainable: bool,
    span_dpo_config: GrpoSpanDpoConfig,
    rpo_nll_weight: float,
    loss_config: Any,
    max_completion_tokens: int,
    scale_prompt: float,
) -> tuple[float, float, float, float]:
    """Run exact encoder-once backprop for one Minimal-Edit Token-Diff Span-DPO pair."""

    from document_ocr.training.grpo_loss import compute_span_dpo_loss

    use_full_vocab_kl = loss_config.kl_estimator == "full_vocab"
    if use_full_vocab_kl and (ref_lose_hidden is None or project_ref_logits is None):
        raise ValueError(
            "kl_estimator='full_vocab' requires ref_lose_hidden and project_ref_logits"
        )

    enc_out: Any = None
    if encoder_has_trainable:
        enc_out = model.get_encoder()(**enc_inputs, return_dict=True).last_hidden_state
        enc_hidden = enc_out.detach().requires_grad_(True)
    else:
        enc_hidden = cached_encoder_hidden

    win_lp, _, win_mask = _forward_decoder_logprobs(
        model=model,
        encoder_hidden_states=enc_hidden,
        encoder_attention_mask=encoder_attention_mask,
        labels=win_labels,
        use_grad=True,
        compute_entropy=False,
        compute_entropy_grad=False,
    )
    if use_full_vocab_kl:
        assert ref_lose_hidden is not None and project_ref_logits is not None
        lose_lp, _, lose_full_kl, lose_mask = _forward_decoder_logprobs_with_full_kl(
            model=model,
            encoder_hidden_states=enc_hidden,
            encoder_attention_mask=encoder_attention_mask,
            labels=lose_labels,
            ref_hidden_states=ref_lose_hidden,
            project_ref_logits=project_ref_logits,
            use_grad=True,
            compute_entropy_grad=False,
        )
    else:
        lose_lp, _, lose_mask = _forward_decoder_logprobs(
            model=model,
            encoder_hidden_states=enc_hidden,
            encoder_attention_mask=encoder_attention_mask,
            labels=lose_labels,
            use_grad=True,
            compute_entropy=False,
            compute_entropy_grad=False,
        )
        lose_full_kl = None

    loss_out = compute_span_dpo_loss(
        win_log_probs=win_lp,
        lose_log_probs=lose_lp,
        ref_win_log_probs=ref_win_lp,
        ref_lose_log_probs=ref_lose_lp,
        win_weights=win_weights,
        lose_weights=lose_weights,
        win_rpo_weights=win_rpo_weights,
        win_mask=win_mask,
        lose_mask=lose_mask,
        beta_dpo=span_dpo_config.beta_dpo,
        dpop_lambda=span_dpo_config.dpop_lambda,
        rpo_nll_weight=rpo_nll_weight,
        rpo_damping_gamma=span_dpo_config.rpo_damping_gamma,
        loss_config=loss_config,
        precomputed_lose_kl=lose_full_kl,
        max_completion_tokens=max_completion_tokens,
    )
    (loss_out.loss * scale_prompt).backward()
    if enc_out is not None and enc_hidden.grad is not None:
        enc_out.backward(enc_hidden.grad)

    return loss_out.dpo_loss, loss_out.margin, loss_out.kl_div, loss_out.rpo_nll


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
    constrained_factory: Any | None = None
    if config.rollout.constrained_decoding or config.evaluation.constrained_decoding:
        from document_ocr.training.constrained_decoding import ConstrainedJsonDecoderFactory

        constrained_factory = ConstrainedJsonDecoderFactory(tokenizer=tokenizer, task=task)
    rollout_constrained_factory = (
        constrained_factory if config.rollout.constrained_decoding else None
    )
    eval_constrained_factory = (
        constrained_factory if config.evaluation.constrained_decoding else None
    )
    optimizer, trainable_params = _build_grpo_optimizer(model, config)
    scheduler = _make_lr_scheduler(optimizer, config)
    sft_anchor_refs = _capture_sft_anchor_refs(
        model,
        policy_adapter_name=config.peft.adapter_name,
        merged_reference_base=config.init.merge_sft_adapter_into_reference,
    )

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
    best_json_valid: float | None = None
    best_checkpoint_dir: Path | None = None
    eval_history: list[dict[str, Any]] = []
    skipped_zero_var = 0
    loop_stopped_rollouts = 0
    total_rollouts = 0
    global_step = 0
    started_at = time.perf_counter()
    last_eval_seconds = 0.0

    rpo_g_desc = (
        f",rpo_g={config.span_dpo.rpo_damping_gamma:g}"
        if config.span_dpo.rpo_damping_gamma is not None
        else ""
    )
    comp_w_desc = (
        f",comp_w={config.span_dpo.composite_metric_max_multiplier or 'inf'}"
        if config.span_dpo.route_composite_metrics
        else ""
    )
    span_dpo_desc = (
        f"True({config.span_dpo.pair_source},beta={config.span_dpo.beta_dpo:g},"
        f"dpop={config.span_dpo.dpop_lambda:g},rpo={config.span_dpo.rpo_nll_weight:g}"
        f"{rpo_g_desc},bnd={config.span_dpo.boundary_weight:g},"
        f"hunk_norm={config.span_dpo.normalize_by_hunks}{comp_w_desc})"
        if config.span_dpo.enabled
        else "False"
    )
    luffy_desc = (
        f"True(diff_g={config.off_policy_guidance.mask_shared_tokens_with_greedy},"
        f"gamma={config.off_policy_guidance.shaping_gamma})"
        if config.off_policy_guidance.enabled
        else "False"
    )
    _emit_terminal_log(
        f"[grpo start] run_id={config.run.run_id} | train_pool={len(train_pool)} "
        f"eval_pool={len(eval_pool)} | max_steps={config.optimization.max_steps} "
        f"prompts/step={config.optimization.prompts_per_step} G={config.rollout.group_size} "
        f"batch_prompts={rollout_batch_prompts} T={config.rollout.temperature} "
        f"kl={config.loss.kl_estimator}({config.loss.kl_beta:g}) "
        f"l2sp={config.optimization.sft_anchor_l2_weight:g} | "
        f"trainable={model_facts['trainable_parameters']:,} "
        f"enc_trainable={encoder_has_trainable} "
        f"spatial_trainable={config.init.train_spatial_encoder} "
        f"merged_rollouts={bool(lora_snapshots)} "
        f"constrained=({config.rollout.constrained_decoding}/"
        f"{config.evaluation.constrained_decoding}) "
        f"greedy_anchor={config.rollout.include_greedy_rollout}"
        f"(focus={config.span_credit.greedy_error_focus}) "
        f"set_mode={config.rewards.set_metric_mode} "
        f"factored_span={config.span_credit.factored_presence_value_credit}"
        f"(s1_w={config.span_credit.stage1_presence_weight:g},"
        f"sym_ex={config.span_credit.symmetric_extra_presence_credit},"
        f"pos_w={config.span_credit.span_positive_weight:g},"
        f"soft={config.span_credit.enable_soft_partial_spans}) "
        f"luffy={luffy_desc} "
        f"span_dpo={span_dpo_desc}",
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
                constrained_factory=eval_constrained_factory,
            )
            eval_elapsed = time.perf_counter() - eval_started
            last_eval_seconds = eval_elapsed
            _log_event({"event": "eval", "step": 0, "metrics": init_metrics})
            eval_history.append({"step": 0, "metrics": init_metrics})
            best_metric = float(init_metrics[config.evaluation.metric_for_best_model])
            best_json_valid = (
                float(init_metrics["json_valid"]) if "json_valid" in init_metrics else None
            )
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
        dpo_buffer: list[SpanDpoSelectedPair] = []
        use_span_dpo = config.span_dpo.enabled
        dpo_greedy_only = use_span_dpo and config.span_dpo.pair_source == "minimal_gt"
        effective_rollout_cfg = (
            config.rollout.model_copy(update={"include_greedy_rollout": True})
            if use_span_dpo
            else config.rollout
        )
        greedy_idx_for_grpo = 0 if config.rollout.include_greedy_rollout else None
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
                max_window_size=config.optimization.prompts_per_step,
            )
            cursor = 0
            while cursor < len(ordered_prompts) and global_step < config.optimization.max_steps:
                buf_len = len(dpo_buffer) if use_span_dpo else len(prompt_buffer)
                needed = config.optimization.prompts_per_step - buf_len
                if config.rollout.backend == "vllm_server":
                    batch_examples = [ordered_prompts[cursor]]
                    cursor += 1
                    batch_rollouts = [
                        generate_group_rollouts_vllm(
                            model=model,
                            tokenizer=tokenizer,
                            example=batch_examples[0],
                            rollout_cfg=effective_rollout_cfg,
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
                            rollout_cfg=effective_rollout_cfg,
                            device=device,
                            constrained_factory=rollout_constrained_factory,
                            greedy_only=dpo_greedy_only,
                        )

                if use_span_dpo:
                    for example, rollouts in zip(batch_examples, batch_rollouts, strict=True):
                        total_rollouts += len(rollouts.generated_texts)
                        loop_stopped_rollouts += rollouts.loop_stopped_count
                        selected = select_span_dpo_pair(
                            example=example,
                            rollouts=rollouts,
                            task=task,
                            config=config,
                            tokenizer=tokenizer,
                        )
                        if selected is None:
                            skipped_zero_var += 1
                            continue
                        # Stage buffered tensors off GPU so 64+ prompt accumulation stays O(1) VRAM.
                        staged_pair = SpanDpoSelectedPair(
                            example=selected.example,
                            win_ids=selected.win_ids,
                            lose_ids=selected.lose_ids,
                            weights=selected.weights,
                            pair_source=selected.pair_source,
                            rpo_nll_weight=selected.rpo_nll_weight,
                            greedy_reward=selected.greedy_reward,
                            win_reward=selected.win_reward,
                            greedy_signals=selected.greedy_signals,
                            encoder_outputs=(
                                selected.encoder_outputs.detach().cpu()
                                if (
                                    not encoder_has_trainable
                                    and selected.encoder_outputs is not None
                                )
                                else None
                            ),
                            encoder_attention_mask=(
                                selected.encoder_attention_mask.detach().cpu()
                                if selected.encoder_attention_mask is not None
                                else None
                            ),
                        )
                        dpo_buffer.append(staged_pair)
                    if len(dpo_buffer) < config.optimization.prompts_per_step:
                        continue

                    prepared_dpo: list[_PreparedSpanDpoItem] = []
                    model.eval()
                    recompute_ref_encoder = encoder_has_trainable
                    for pair in dpo_buffer:
                        enc_inputs = _encoder_inputs_for_example(pair.example, device)
                        enc_mask_dev = (
                            _move_tensor_optional(pair.encoder_attention_mask, device)
                            if pair.encoder_attention_mask is not None
                            else enc_inputs["attention_mask"]
                        )
                        win_labels, win_w = _pad_completion_batch(
                            [pair.win_ids], [pair.weights.win_weights], device=device
                        )
                        _, win_rpo_w = _pad_completion_batch(
                            [pair.win_ids], [pair.weights.win_rpo_weights], device=device
                        )
                        lose_labels, lose_w = _pad_completion_batch(
                            [pair.lose_ids], [pair.weights.lose_weights], device=device
                        )
                        cached_eh_dev: Any | None = (
                            None
                            if encoder_has_trainable
                            else _move_tensor_optional(pair.encoder_outputs, device)
                        )
                        ref_lose_hidden: Any | None = None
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
                                ref_enc_h = cached_eh_dev
                            ref_win_lp, _, _ = _forward_decoder_logprobs(
                                model=model,
                                encoder_hidden_states=ref_enc_h,
                                encoder_attention_mask=enc_mask_dev,
                                labels=win_labels,
                                use_grad=False,
                                compute_entropy=False,
                            )
                            ref_lose_lp, _, _ = _forward_decoder_logprobs(
                                model=model,
                                encoder_hidden_states=ref_enc_h,
                                encoder_attention_mask=enc_mask_dev,
                                labels=lose_labels,
                                use_grad=False,
                                compute_entropy=False,
                            )
                            if use_full_vocab_kl:
                                ref_lose_hidden = _forward_decoder_hidden_states(
                                    model=model,
                                    encoder_hidden_states=ref_enc_h,
                                    encoder_attention_mask=enc_mask_dev,
                                    labels=lose_labels,
                                )
                        prepared_dpo.append(
                            _PreparedSpanDpoItem(
                                cached_encoder_hidden=pair.encoder_outputs,
                                encoder_attention_mask=enc_mask_dev.detach().cpu(),
                                win_labels=win_labels.detach().cpu(),
                                lose_labels=lose_labels.detach().cpu(),
                                win_weights=win_w.detach().cpu(),
                                win_rpo_weights=win_rpo_w.detach().cpu(),
                                lose_weights=lose_w.detach().cpu(),
                                ref_win_lp=ref_win_lp.detach().cpu(),
                                ref_lose_lp=ref_lose_lp.detach().cpu(),
                                ref_lose_hidden=(
                                    ref_lose_hidden.detach().cpu()
                                    if ref_lose_hidden is not None
                                    else None
                                ),
                                pair=pair,
                            )
                        )
                    dpo_buffer.clear()

                    model.train()
                    if not config.init.train_spatial_encoder:
                        frozen_spatial = unwrap_spatial_encoder(model)
                        if frozen_spatial is not None:
                            frozen_spatial.eval()
                    step_dpo_acc = 0.0
                    step_marg_acc = 0.0
                    step_kl_acc = 0.0
                    step_rpo_acc = 0.0
                    step_gnorm = 0.0
                    inv_n = 1.0 / float(len(prepared_dpo))
                    for _ in range(config.optimization.ppo_epochs):
                        optimizer.zero_grad(set_to_none=True)
                        for item in prepared_dpo:
                            enc_inputs = _encoder_inputs_for_example(item.pair.example, device)
                            dl, mg, klv, rpo_v = _backward_span_dpo_pair_encoder_once(
                                model=model,
                                enc_inputs=enc_inputs,
                                cached_encoder_hidden=_move_tensor_optional(
                                    item.cached_encoder_hidden, device
                                ),
                                encoder_attention_mask=item.encoder_attention_mask.to(device),
                                win_labels=item.win_labels.to(device),
                                lose_labels=item.lose_labels.to(device),
                                win_weights=item.win_weights.to(device),
                                win_rpo_weights=item.win_rpo_weights.to(device),
                                lose_weights=item.lose_weights.to(device),
                                ref_win_lp=item.ref_win_lp.to(device),
                                ref_lose_lp=item.ref_lose_lp.to(device),
                                ref_lose_hidden=_move_tensor_optional(
                                    item.ref_lose_hidden, device
                                ),
                                project_ref_logits=project_ref_logits,
                                encoder_has_trainable=encoder_has_trainable,
                                span_dpo_config=config.span_dpo,
                                rpo_nll_weight=item.pair.rpo_nll_weight,
                                loss_config=config.loss,
                                max_completion_tokens=config.rollout.max_new_tokens,
                                scale_prompt=inv_n,
                            )
                            step_dpo_acc += dl * inv_n
                            step_marg_acc += mg * inv_n
                            step_kl_acc += klv * inv_n
                            step_rpo_acc += rpo_v * inv_n
                        step_gnorm = float(
                            torch.nn.utils.clip_grad_norm_(
                                trainable_params, config.optimization.max_grad_norm
                            ).item()
                        )
                        optimizer.step()
                        _apply_sft_l2_anchor_step(
                            optimizer,
                            sft_anchor_refs,
                            sft_anchor_l2_weight=config.optimization.sft_anchor_l2_weight,
                        )

                    step_lr = float(scheduler.get_last_lr()[0])
                    scheduler.step()
                    global_step += 1
                    w_drift_l2 = _compute_sft_weight_drift_l2(trainable_params, sft_anchor_refs)
                    mean_reward = sum(item.pair.greedy_reward for item in prepared_dpo) * inv_n
                    total_hunks = sum(item.pair.weights.num_hunks for item in prepared_dpo)
                    n_onp = sum(
                        1 for item in prepared_dpo if item.pair.pair_source == "on_policy"
                    )
                    n_mgt = sum(
                        1 for item in prepared_dpo if item.pair.pair_source == "minimal_gt"
                    )
                    dpo_signals: dict[str, float] = {
                        "json_valid": round(
                            sum(item.pair.greedy_signals.json_valid for item in prepared_dpo)
                            * inv_n,
                            5,
                        ),
                        "schema_valid": round(
                            sum(item.pair.greedy_signals.schema_valid for item in prepared_dpo)
                            * inv_n,
                            5,
                        ),
                        "field_f1": round(
                            sum(item.pair.greedy_signals.field_f1 for item in prepared_dpo)
                            * inv_n,
                            5,
                        ),
                    }
                    rel_dpo = [
                        item.pair.greedy_signals.cargo_relation_f1
                        for item in prepared_dpo
                        if item.pair.greedy_signals.cargo_relation_f1 is not None
                    ]
                    if rel_dpo:
                        dpo_signals["cargo_relation_f1"] = round(sum(rel_dpo) / len(rel_dpo), 5)
                    cat_dpo = [
                        item.pair.greedy_signals.category_f1
                        for item in prepared_dpo
                        if item.pair.greedy_signals.category_f1 is not None
                    ]
                    if cat_dpo:
                        dpo_signals["category_f1"] = round(sum(cat_dpo) / len(cat_dpo), 5)

                    step_payload = {
                        "event": "step",
                        "mode": "span_dpo",
                        "step": global_step,
                        "epoch": epoch,
                        "lr": step_lr,
                        "reward_mean": round(mean_reward, 5),
                        "dpo_loss": round(step_dpo_acc / config.optimization.ppo_epochs, 6),
                        "margin": round(step_marg_acc / config.optimization.ppo_epochs, 5),
                        "kl_div": round(step_kl_acc / config.optimization.ppo_epochs, 6),
                        "rpo_nll": round(step_rpo_acc / config.optimization.ppo_epochs, 5),
                        "grad_norm": round(step_gnorm, 4),
                        "sft_weight_drift_l2": round(w_drift_l2, 5),
                        "hunks": total_hunks,
                        "on_policy_pairs": n_onp,
                        "minimal_gt_pairs": n_mgt,
                        "skipped_zero_var_groups": skipped_zero_var,
                        "loop_stopped_rollouts": loop_stopped_rollouts,
                        "signals": dpo_signals,
                    }
                    prepared_dpo.clear()
                else:
                    recompute_old_encoder = encoder_has_trainable and bool(lora_snapshots)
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
                            completion_ids=rollouts.completion_ids,
                            off_policy_config=config.off_policy_guidance,
                            reference_token_ids=example.reference_token_ids,
                            greedy_idx=greedy_idx_for_grpo,
                        )
                        if group_adv.skipped_zero_variance:
                            skipped_zero_var += 1
                            continue
                        # Stage buffered rollout tensors off GPU so 64+ prompt steps stay O(1) VRAM.
                        staged_rollouts = GeneratedGroupRollouts(
                            completion_ids=rollouts.completion_ids,
                            generated_texts=rollouts.generated_texts,
                            encoder_outputs=(
                                rollouts.encoder_outputs.detach().cpu()
                                if (
                                    not recompute_old_encoder
                                    and rollouts.encoder_outputs is not None
                                )
                                else None
                            ),
                            encoder_attention_mask=(
                                rollouts.encoder_attention_mask.detach().cpu()
                                if rollouts.encoder_attention_mask is not None
                                else None
                            ),
                            loop_stopped_count=rollouts.loop_stopped_count,
                        )
                        prompt_buffer.append((example, staged_rollouts, group_adv))

                    if len(prompt_buffer) < config.optimization.prompts_per_step:
                        continue

                    # Precompute exact on-policy old_log_probs & frozen reference KL targets,
                    # staging all per-group tensors on CPU so peak GPU VRAM is O(1) in batch size.
                    prepared_groups: list[_PreparedGrpoGroupItem] = []
                    model.eval()
                    recompute_ref_encoder = encoder_has_trainable
                    micro_bs = config.optimization.micro_batch_rollouts
                    for grp_example, grp_rollouts, grp_adv in prompt_buffer:
                        enc_inputs = _encoder_inputs_for_example(grp_example, device)
                        enc_mask_dev = (
                            _move_tensor_optional(grp_rollouts.encoder_attention_mask, device)
                            if grp_rollouts.encoder_attention_mask is not None
                            else enc_inputs["attention_mask"]
                        )
                        labels, advs = _pad_completion_batch(
                            grp_rollouts.completion_ids,
                            grp_adv.token_advantages,
                            device=device,
                        )
                        off_labels: Any | None = None
                        off_weights: Any | None = None
                        if (
                            config.off_policy_guidance.enabled
                            and grp_adv.off_policy_targets is not None
                            and grp_adv.off_policy_targets.active_token_count > 0
                        ):
                            off_labels, off_weights = _pad_completion_batch(
                                [grp_adv.off_policy_targets.reference_token_ids],
                                [grp_adv.off_policy_targets.token_weights],
                                device=device,
                            )
                        if recompute_old_encoder:
                            with torch.no_grad():
                                old_enc_h = model.get_encoder()(
                                    **enc_inputs, return_dict=True
                                ).last_hidden_state.detach()
                        else:
                            old_enc_h = _move_tensor_optional(
                                grp_rollouts.encoder_outputs, device
                            )
                        old_lp, _, _ = _forward_decoder_logprobs(
                            model=model,
                            encoder_hidden_states=old_enc_h,
                            encoder_attention_mask=enc_mask_dev,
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
                                    encoder_attention_mask=enc_mask_dev,
                                    labels=labels,
                                    micro_batch_size=micro_bs,
                                )
                            else:
                                ref_lp, _, _ = _forward_decoder_logprobs(
                                    model=model,
                                    encoder_hidden_states=ref_enc_h,
                                    encoder_attention_mask=enc_mask_dev,
                                    labels=labels,
                                    use_grad=False,
                                    compute_entropy=False,
                                    micro_batch_size=micro_bs,
                                )
                        prepared_groups.append(
                            _PreparedGrpoGroupItem(
                                example=grp_example,
                                cached_encoder_hidden=(
                                    None
                                    if encoder_has_trainable
                                    else (
                                        old_enc_h.detach().cpu() if old_enc_h is not None else None
                                    )
                                ),
                                encoder_attention_mask=enc_mask_dev.detach().cpu(),
                                labels=labels.detach().cpu(),
                                advs=advs.detach().cpu(),
                                old_lp=old_lp.detach().cpu(),
                                ref_lp=ref_lp.detach().cpu() if ref_lp is not None else None,
                                ref_hidden=(
                                    ref_hidden.detach().cpu() if ref_hidden is not None else None
                                ),
                                group_adv=grp_adv,
                                off_labels=(
                                    off_labels.detach().cpu() if off_labels is not None else None
                                ),
                                off_weights=(
                                    off_weights.detach().cpu()
                                    if off_weights is not None
                                    else None
                                ),
                            )
                        )
                    prompt_buffer.clear()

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
                    step_luffy_loss_acc = 0.0
                    step_luffy_prob_sum = 0.0
                    step_luffy_groups = 0
                    step_gnorm = 0.0
                    total_rollouts_in_step = sum(
                        int(item.labels.shape[0]) for item in prepared_groups
                    )
                    for _ in range(config.optimization.ppo_epochs):
                        optimizer.zero_grad(set_to_none=True)
                        for item in prepared_groups:
                            enc_inputs = _encoder_inputs_for_example(item.example, device)
                            off_labels_dev = _move_tensor_optional(item.off_labels, device)
                            (
                                grp_loss,
                                grp_kl,
                                grp_ent,
                                grp_clip_hi,
                                grp_luffy_loss,
                                grp_luffy_prob,
                            ) = _backward_grpo_group_encoder_once(
                                model=model,
                                enc_inputs=enc_inputs,
                                cached_encoder_hidden=_move_tensor_optional(
                                    item.cached_encoder_hidden, device
                                ),
                                encoder_attention_mask=item.encoder_attention_mask.to(device),
                                labels=item.labels.to(device),
                                advs=item.advs.to(device),
                                old_lp=item.old_lp.to(device),
                                ref_lp=_move_tensor_optional(item.ref_lp, device),
                                ref_hidden_states=_move_tensor_optional(item.ref_hidden, device),
                                project_ref_logits=project_ref_logits,
                                encoder_has_trainable=encoder_has_trainable,
                                micro_batch_rollouts=micro_bs,
                                total_rollouts_in_step=total_rollouts_in_step,
                                loss_config=config.loss,
                                max_completion_tokens=config.rollout.max_new_tokens,
                                off_policy_labels=off_labels_dev,
                                off_policy_weights=_move_tensor_optional(
                                    item.off_weights, device
                                ),
                                off_policy_config=config.off_policy_guidance,
                            )
                            step_loss_acc += grp_loss
                            step_kl_acc += grp_kl
                            step_ent_acc += grp_ent
                            step_clip_hi_acc += grp_clip_hi
                            step_luffy_loss_acc += grp_luffy_loss
                            if off_labels_dev is not None:
                                step_luffy_prob_sum += grp_luffy_prob
                                step_luffy_groups += 1

                        step_gnorm = float(
                            torch.nn.utils.clip_grad_norm_(
                                trainable_params, config.optimization.max_grad_norm
                            ).item()
                        )
                        optimizer.step()
                        _apply_sft_l2_anchor_step(
                            optimizer,
                            sft_anchor_refs,
                            sft_anchor_l2_weight=config.optimization.sft_anchor_l2_weight,
                        )

                    step_lr = float(scheduler.get_last_lr()[0])
                    scheduler.step()
                    global_step += 1
                    w_drift_l2 = _compute_sft_weight_drift_l2(trainable_params, sft_anchor_refs)
                    mean_reward = sum(
                        item.group_adv.reward_mean for item in prepared_groups
                    ) / len(prepared_groups)
                    luffy_guided_leaves = sum(
                        len(item.group_adv.off_policy_targets.guided_paths)
                        for item in prepared_groups
                        if item.group_adv.off_policy_targets is not None
                    )
                    luffy_active_tokens = sum(
                        item.group_adv.off_policy_targets.active_token_count
                        for item in prepared_groups
                        if item.group_adv.off_policy_targets is not None
                    )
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
                            item.group_adv.signal_means[sig_name]
                            for item in prepared_groups
                            if sig_name in item.group_adv.signal_means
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
                        "grad_norm": round(step_gnorm, 4),
                        "sft_weight_drift_l2": round(w_drift_l2, 5),
                        "luffy_loss": round(
                            step_luffy_loss_acc / config.optimization.ppo_epochs, 6
                        ),
                        "luffy_guided_leaves": luffy_guided_leaves,
                        "luffy_active_tokens": luffy_active_tokens,
                        "luffy_mean_prob": round(
                            step_luffy_prob_sum / max(step_luffy_groups, 1), 4
                        ),
                        "skipped_zero_var_groups": skipped_zero_var,
                        "loop_stopped_rollouts": loop_stopped_rollouts,
                        "signals": merged_signals,
                    }
                    prepared_groups.clear()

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
                    formatter = _format_span_dpo_step_log if use_span_dpo else _format_grpo_step_log
                    _emit_terminal_log(
                        formatter(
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
                        constrained_factory=eval_constrained_factory,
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
                        if _is_better_grpo_eval_checkpoint(
                            metrics,
                            metric_name=config.evaluation.metric_for_best_model,
                            best_metric=best_metric,
                            best_json_valid=best_json_valid,
                        ):
                            best_metric = score_val
                            if "json_valid" in metrics:
                                best_json_valid = float(metrics["json_valid"])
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
        best_metric_json = best_metric if math.isfinite(best_metric) else None
        best_metric_str = f"{best_metric_json:.4f}" if best_metric_json is not None else "n/a"
        _emit_terminal_log(
            f"[grpo complete] steps={global_step} rollouts={total_rollouts} "
            f"skipped_zero_var={skipped_zero_var} loop_stopped={loop_stopped_rollouts} "
            f"duration={_format_duration_compact(total_duration)} "
            f"best_{config.evaluation.metric_for_best_model}={best_metric_str} "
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
            "best_metric_value": best_metric_json,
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
