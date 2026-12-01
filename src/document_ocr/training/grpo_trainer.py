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
import time
from collections.abc import Mapping, Sequence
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
from document_ocr.training.t5gemma2_inference import offload_unused_vision_tower
from document_ocr.training.tasks import TrainingTask

_PROHIBITED_ADAPTER_PATHS = ("vision_tower", "multi_modal_projector")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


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


def build_grpo_prompt_pool(
    *,
    records: Sequence[NormalizedRecord],
    tokenizer: Any,
    config: GrpoTrainingConfig,
    prompt: PromptTemplate,
    project_root: Path,
) -> list[GrpoPromptExample]:
    """Filter, weight, and tokenize training prompts for Dr. GRPO RLVR."""

    sampling = config.sampling
    difficulty_map: dict[str, dict[str, Any]] = {}
    if sampling.difficulty_manifest_path is not None:
        manifest_path = resolve_config_path(project_root, sampling.difficulty_manifest_path)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = payload.get("records", payload)
        if not isinstance(entries, Mapping):
            raise ValueError("difficulty manifest must map document IDs to score dictionaries")
        difficulty_map = {str(k): dict(v) for k, v in entries.items() if isinstance(v, Mapping)}

    spatial_cfg = config.model.spatial_embeddings
    prefix, suffix = (
        prompt_document_affixes(rendered_template=prompt.text, placeholder=prompt.placeholder)
        if spatial_cfg is not None
        else ("", "")
    )
    prep = config.dataset.preprocessing
    examples: list[GrpoPromptExample] = []

    for rec in records:
        diff_info = difficulty_map.get(rec.document_id)
        if diff_info is not None and sampling.min_sft_error_rate > 0.0:
            sft_f1 = float(diff_info.get("composite_f1", diff_info.get("field_f1", 0.0)))
            if (1.0 - sft_f1) < sampling.min_sft_error_rate:
                continue

        is_real = rec.document_id.startswith(sampling.real_document_id_prefix)
        weight = sampling.real_doc_weight if is_real else sampling.synthetic_doc_weight
        if diff_info is not None and "weight" in diff_info:
            weight *= max(0.0, float(diff_info["weight"]))
        if weight <= 0.0:
            continue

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
                    raw_source_text=rec.input_text,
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
                    raw_source_text=rec.input_text,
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
    scored: list[tuple[float, int]] = []
    for idx, ex in enumerate(examples):
        u = max(rng.random(), 1e-12)
        key = math.log(u) / max(ex.sampling_weight, 1e-6)
        scored.append((key, idx))
    scored.sort(reverse=True)
    return [examples[idx] for _, idx in scored[:target_count]]


def _resolve_sft_adapter_dir(project_root: Path, config: GrpoTrainingConfig) -> Path:
    path = resolve_config_path(project_root, config.init.sft_adapter_path).resolve(strict=True)
    if config.init.sft_adapter_name is not None and not (path / "adapter_config.json").is_file():
        candidate = path / config.init.sft_adapter_name
        if (candidate / "adapter_config.json").is_file():
            return candidate
    if not (path / "adapter_config.json").is_file():
        raise RuntimeError(f"SFT adapter_config.json not found at {path}")
    return path


def load_grpo_policy_model(
    *,
    project_root: Path,
    config: GrpoTrainingConfig,
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    """Load base + SFT adapter (+ optional spatial encoder), merge into ref, and attach RL LoRA."""

    import torch
    from peft import LoraConfig as PeftLoraConfig
    from peft import PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForSeq2SeqLM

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

    if config.model.spatial_embeddings is not None:
        from document_ocr.training.spatial_embeddings import (
            SpatialBBoxEncoder,
            install_spatial_encoder,
        )

        assert config.init.spatial_encoder_path is not None
        spatial_dir = resolve_config_path(project_root, config.init.spatial_encoder_path).resolve(
            strict=True
        )
        loaded_spatial = SpatialBBoxEncoder.from_pretrained(spatial_dir, dtype=dtype)
        install_spatial_encoder(
            base_model,
            config.model.spatial_embeddings,
            pretrained=loaded_spatial,
        )

    sft_dir = _resolve_sft_adapter_dir(project_root, config)
    sft_model = PeftModel.from_pretrained(
        base_model,
        str(sft_dir),
        is_trainable=not config.init.merge_sft_adapter_into_reference,
        local_files_only=True,
    )
    if config.init.merge_sft_adapter_into_reference:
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
    else:
        policy_model = sft_model

    if config.runtime.gradient_checkpointing:
        policy_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": config.runtime.gradient_checkpointing_use_reentrant
            }
        )
    policy_model.to(device)
    if device.type == "cuda":
        offload_unused_vision_tower(policy_model)

    total_params = sum(p.numel() for p in policy_model.parameters())
    trainable_params = sum(p.numel() for p in policy_model.parameters() if p.requires_grad)
    facts = {
        "sft_adapter_dir": str(sft_dir),
        "merged_reference_base": config.init.merge_sft_adapter_into_reference,
        "adapter_name": config.peft.adapter_name,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "spatial_embeddings_enabled": config.model.spatial_embeddings is not None,
        "train_spatial_encoder": config.init.train_spatial_encoder,
    }
    return policy_model, facts


def _encoder_inputs_for_example(example: GrpoPromptExample, device: Any) -> dict[str, Any]:
    import torch

    kwargs: dict[str, Any] = {
        "input_ids": torch.tensor([example.input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.tensor([example.attention_mask], dtype=torch.long, device=device),
    }
    if example.spatial_features is not None:
        kwargs["spatial_features"] = torch.tensor(
            [example.spatial_features], dtype=torch.float32, device=device
        )
        kwargs["spatial_pages"] = torch.tensor(
            [example.spatial_pages], dtype=torch.long, device=device
        )
        kwargs["spatial_roles"] = torch.tensor(
            [example.spatial_roles], dtype=torch.long, device=device
        )
    return kwargs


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


def generate_group_rollouts_encoder_once(
    *,
    model: Any,
    tokenizer: Any,
    example: GrpoPromptExample,
    rollout_cfg: GrpoRolloutConfig,
    device: Any,
) -> GeneratedGroupRollouts:
    """Encode document ONCE, tile encoder_outputs x G, and sample G decoder completions."""

    import torch
    from transformers.modeling_outputs import BaseModelOutput

    was_training = model.training
    model.eval()
    enc_inputs = _encoder_inputs_for_example(example, device)
    group_size = rollout_cfg.group_size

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
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if rollout_cfg.top_k is not None:
            gen_kwargs["top_k"] = rollout_cfg.top_k
        generated = model.generate(**gen_kwargs)

    if was_training:
        model.train()

    dec_start = getattr(model.config, "decoder_start_token_id", tokenizer.bos_token_id)
    completion_ids = _strip_decoder_prefix_and_trim_eos(
        generated.detach().cpu().tolist(),
        decoder_start_token_id=dec_start,
        eos_token_id=int(tokenizer.eos_token_id),
        pad_token_id=int(tokenizer.pad_token_id),
    )
    generated_texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    return GeneratedGroupRollouts(
        completion_ids=completion_ids,
        generated_texts=generated_texts,
        encoder_outputs=enc_out.last_hidden_state.detach(),
        encoder_attention_mask=enc_inputs["attention_mask"].detach(),
    )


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


def _forward_decoder_logprobs(
    *,
    model: Any,
    encoder_hidden_states: Any,
    encoder_attention_mask: Any,
    labels: Any,
    use_grad: bool,
) -> tuple[Any, Any, Any]:
    import torch
    from transformers.modeling_outputs import BaseModelOutput

    from document_ocr.training.grpo_loss import decoder_token_logprobs_and_entropy

    batch_size = labels.shape[0]
    if encoder_hidden_states.shape[0] == 1 and batch_size > 1:
        enc_hidden = encoder_hidden_states.expand(batch_size, -1, -1)
        enc_mask = encoder_attention_mask.expand(batch_size, -1)
    else:
        enc_hidden = encoder_hidden_states
        enc_mask = encoder_attention_mask

    ctx = torch.enable_grad() if use_grad else torch.no_grad()
    with ctx:
        outputs = model(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_hidden),
            attention_mask=enc_mask,
            labels=labels,
            use_cache=False,
            return_dict=True,
        )
        return decoder_token_logprobs_and_entropy(outputs.logits, labels)


def _generate_greedy_chunk(
    *,
    model: Any,
    tokenizer: Any,
    chunk: Sequence[GrpoPromptExample],
    max_length: int,
    device: Any,
) -> list[str]:
    import torch

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    max_len = max(len(ex.input_ids) for ex in chunk)
    input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
    has_spatial = chunk[0].spatial_features is not None
    spatial_features = (
        torch.zeros(
            (len(chunk), max_len, SPATIAL_FEATURE_DIM), dtype=torch.float32, device=device
        )
        if has_spatial
        else None
    )
    spatial_pages = (
        torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        if has_spatial
        else None
    )
    spatial_roles = (
        torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        if has_spatial
        else None
    )
    for idx, ex in enumerate(chunk):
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
            assert ex.spatial_features is not None
            spatial_features[idx, :seq_len] = torch.tensor(
                ex.spatial_features, dtype=torch.float32, device=device
            )
            spatial_pages[idx, :seq_len] = torch.tensor(
                ex.spatial_pages, dtype=torch.long, device=device
            )
            spatial_roles[idx, :seq_len] = torch.tensor(
                ex.spatial_roles, dtype=torch.long, device=device
            )

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "do_sample": False,
        "num_beams": 1,
        "max_length": max_length,
        "use_cache": True,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }
    if has_spatial:
        gen_kwargs["spatial_features"] = spatial_features
        gen_kwargs["spatial_pages"] = spatial_pages
        gen_kwargs["spatial_roles"] = spatial_roles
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
) -> dict[str, float]:
    """Run deterministic greedy evaluation matching SFT structured_metrics exactly."""

    import torch

    was_training = model.training
    model.eval()
    generated_texts: list[str] = []
    reference_texts = [ex.reference_text for ex in examples]
    bs = config.evaluation.per_device_batch_size

    with torch.no_grad():
        for start in range(0, len(examples), bs):
            chunk = examples[start : start + bs]
            generated_texts.extend(
                _generate_greedy_chunk(
                    model=model,
                    tokenizer=tokenizer,
                    chunk=chunk,
                    max_length=config.evaluation.generation_max_length,
                    device=device,
                )
            )

    if was_training:
        model.train()

    metrics, _ = structured_metrics(
        generated_texts,
        reference_texts,
        task,
        case_sensitive=config.evaluation.case_sensitive,
    )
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
        if opt_cfg.lr_scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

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

    from document_ocr.training.grpo_loss import compute_dr_grpo_loss
    from document_ocr.training.spatial_embeddings import export_spatial_encoder_sidecar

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
        )
        if records_by_split[eval_split]
        else []
    )
    model, model_facts = load_grpo_policy_model(
        project_root=project_root, config=config, device=device
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.optimization.learning_rate,
        betas=(config.optimization.adam_beta1, config.optimization.adam_beta2),
        eps=config.optimization.adam_epsilon,
        weight_decay=config.optimization.weight_decay,
    )
    scheduler = _make_lr_scheduler(optimizer, config)

    events_path = run_dir / config.logging.structured_log
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events_stream = events_path.open("a", encoding="utf-8", buffering=1)

    def _log_event(payload: dict[str, Any]) -> None:
        line = canonical_json_bytes({"timestamp": _utc_now(), **payload}).decode("utf-8")
        events_stream.write(line + "\n")

    rollout_fn = (
        generate_group_rollouts_vllm
        if config.rollout.backend == "vllm_server"
        else generate_group_rollouts_encoder_once
    )

    best_metric = -float("inf")
    best_checkpoint_dir: Path | None = None
    eval_history: list[dict[str, Any]] = []
    skipped_zero_var = 0
    total_rollouts = 0
    global_step = 0
    started_at = time.perf_counter()

    try:
        if config.evaluation.eval_on_start and eval_pool:
            init_metrics = evaluate_grpo_checkpoint(
                model=model,
                tokenizer=tokenizer,
                examples=eval_pool,
                task=task,
                config=config,
                device=device,
            )
            _log_event({"event": "eval", "step": 0, "metrics": init_metrics})
            eval_history.append({"step": 0, "metrics": init_metrics})
            best_metric = float(init_metrics[config.evaluation.metric_for_best_model])

        num_epochs_ceil = math.ceil(config.optimization.num_epochs)
        prompt_buffer: list[
            tuple[GrpoPromptExample, GeneratedGroupRollouts, GroupAdvantageResult]
        ] = []

        for epoch in range(num_epochs_ceil):
            if global_step >= config.optimization.max_steps:
                break
            ordered_prompts = sample_epoch_prompt_order(
                train_pool, epoch=epoch, sampling=config.sampling
            )
            for example in ordered_prompts:
                if global_step >= config.optimization.max_steps:
                    break
                rollouts = rollout_fn(
                    model=model,
                    tokenizer=tokenizer,
                    example=example,
                    rollout_cfg=config.rollout,
                    device=device,
                )
                total_rollouts += len(rollouts.generated_texts)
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

                # Precompute exact on-policy old_log_probs & frozen reference ref_log_probs.
                prepared_groups: list[
                    tuple[Any, Any, Any, Any, Any, Any, GroupAdvantageResult]
                ] = []
                model.eval()
                for _, grp_rollouts, grp_adv in prompt_buffer:
                    labels, advs = _pad_completion_batch(
                        grp_rollouts.completion_ids,
                        grp_adv.token_advantages,
                        device=device,
                    )
                    old_lp, _, _ = _forward_decoder_logprobs(
                        model=model,
                        encoder_hidden_states=grp_rollouts.encoder_outputs,
                        encoder_attention_mask=grp_rollouts.encoder_attention_mask,
                        labels=labels,
                        use_grad=False,
                    )
                    with model.disable_adapter():
                        ref_lp, _, _ = _forward_decoder_logprobs(
                            model=model,
                            encoder_hidden_states=grp_rollouts.encoder_outputs,
                            encoder_attention_mask=grp_rollouts.encoder_attention_mask,
                            labels=labels,
                            use_grad=False,
                        )
                    prepared_groups.append(
                        (
                            grp_rollouts.encoder_outputs,
                            grp_rollouts.encoder_attention_mask,
                            labels,
                            advs,
                            old_lp.detach(),
                            ref_lp.detach(),
                            grp_adv,
                        )
                    )

                # PPO epochs over buffered prompt groups with micro-batch accumulation.
                model.train()
                step_loss_acc = 0.0
                step_kl_acc = 0.0
                step_ent_acc = 0.0
                step_clip_hi_acc = 0.0
                micro_bs = config.optimization.micro_batch_rollouts
                total_micro_batches = sum(
                    math.ceil(item[2].shape[0] / micro_bs) for item in prepared_groups
                )
                for _ in range(config.optimization.ppo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    for enc_h, enc_m, labels, advs, old_lp, ref_lp, _ in prepared_groups:
                        g_total = labels.shape[0]
                        for start in range(0, g_total, micro_bs):
                            end = min(start + micro_bs, g_total)
                            cur_lp, cur_ent, cur_mask = _forward_decoder_logprobs(
                                model=model,
                                encoder_hidden_states=enc_h,
                                encoder_attention_mask=enc_m,
                                labels=labels[start:end],
                                use_grad=True,
                            )
                            loss_out = compute_dr_grpo_loss(
                                log_probs=cur_lp,
                                old_log_probs=old_lp[start:end],
                                ref_log_probs=ref_lp[start:end],
                                token_advantages=advs[start:end],
                                completion_mask=cur_mask,
                                config=config.loss,
                                token_entropy=cur_ent,
                                max_completion_tokens=config.rollout.max_new_tokens,
                            )
                            denom = max(total_micro_batches, 1)
                            (loss_out.loss / denom).backward()
                            step_loss_acc += loss_out.policy_loss / denom
                            step_kl_acc += loss_out.kl_div / denom
                            step_ent_acc += loss_out.entropy / denom
                            step_clip_hi_acc += loss_out.clip_frac_high / denom

                    torch.nn.utils.clip_grad_norm_(
                        trainable_params, config.optimization.max_grad_norm
                    )
                    optimizer.step()
                    scheduler.step()

                global_step += 1
                mean_reward = sum(g[6].reward_mean for g in prepared_groups) / len(prepared_groups)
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
                        g[6].signal_means[sig_name]
                        for g in prepared_groups
                        if sig_name in g[6].signal_means
                    ]
                    if vals:
                        merged_signals[sig_name] = round(sum(vals) / len(vals), 5)

                _log_event(
                    {
                        "event": "step",
                        "step": global_step,
                        "epoch": epoch,
                        "lr": scheduler.get_last_lr()[0],
                        "reward_mean": round(mean_reward, 5),
                        "policy_loss": round(step_loss_acc / config.optimization.ppo_epochs, 6),
                        "kl_div": round(step_kl_acc / config.optimization.ppo_epochs, 6),
                        "entropy": round(step_ent_acc / config.optimization.ppo_epochs, 5),
                        "clip_frac_high": round(
                            step_clip_hi_acc / config.optimization.ppo_epochs, 5
                        ),
                        "skipped_zero_var_groups": skipped_zero_var,
                        "signals": merged_signals,
                    }
                )
                prompt_buffer.clear()

                if eval_pool and global_step % config.evaluation.eval_steps == 0:
                    metrics = evaluate_grpo_checkpoint(
                        model=model,
                        tokenizer=tokenizer,
                        examples=eval_pool,
                        task=task,
                        config=config,
                        device=device,
                    )
                    _log_event({"event": "eval", "step": global_step, "metrics": metrics})
                    eval_history.append({"step": global_step, "metrics": metrics})
                    score_val = float(metrics[config.evaluation.metric_for_best_model])
                    if global_step % config.evaluation.save_steps == 0:
                        ckpt_dir = run_dir / "checkpoints" / f"step-{global_step}"
                        model.save_pretrained(str(ckpt_dir))
                        export_spatial_encoder_sidecar(model, ckpt_dir)
                        if score_val >= best_metric:
                            best_metric = score_val
                            best_checkpoint_dir = ckpt_dir

        final_dir = run_dir / "final-adapter"
        model.save_pretrained(str(final_dir))
        export_spatial_encoder_sidecar(model, final_dir)

        manifest = {
            "schema_version": 1,
            "status": "complete",
            "objective": config.objective,
            "run_id": config.run.run_id,
            "completed_at": _utc_now(),
            "duration_seconds": round(time.perf_counter() - started_at, 2),
            "global_steps": global_step,
            "total_rollouts": total_rollouts,
            "skipped_zero_variance_groups": skipped_zero_var,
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
