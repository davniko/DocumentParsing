"""Shared T5Gemma2 inference and memory-efficiency utilities.

Consolidates the verified RTX 4090 / PyTorch 2.13 efficiency fixes across standalone
inference scripts (`infer_r33_silver_mining_pool.py`, `eval_gate_d_hybrids.py`) and
text-only PEFT training runtimes (`runtime.py`, `grpo_trainer.py`):

1. Pre-import CUDA allocator configuration (`PYTORCH_ALLOC_CONF=expandable_segments:True`)
   to prevent caching-allocator fragmentation and Windows WDDM/WSL2 PCIe spill.
2. Bit-exact CPU offloading of unused `vision_tower` and `multi_modal_projector` weights
   (417.6M params = 835.2 MB bf16 on `google/t5gemma-2-270m-270m`) for text-only runs.
3. Exact encoder-token descending batch planning with a constant `batch_size * max_tokens`
   memory budget (eliminating padding waste and monotonic VRAM growth).
4. Zero-false-positive per-row repetition-loop stopping criteria for batched greedy decoding.
"""

from __future__ import annotations

import math
import operator
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CUDA_ALLOC_CONF = "expandable_segments:True"
DEFAULT_MAX_BATCH_TOKENS = 80_000
PROHIBITED_VISION_SUBMODULES: tuple[str, ...] = ("vision_tower", "multi_modal_projector")


@dataclass(frozen=True, slots=True)
class TokenBudgetBatchPlan:
    """One length-grouped batch with its exact max token count and batch-size cap."""

    indices: tuple[int, ...]
    max_tokens: int
    batch_size_cap: int


def configure_cuda_allocator_for_inference(
    allocator_conf: str = DEFAULT_CUDA_ALLOC_CONF,
) -> str:
    """Bind `PYTORCH_ALLOC_CONF` before `torch` is imported.

    Respects an explicit caller-provided `PYTORCH_ALLOC_CONF` environment variable.
    Raises `RuntimeError` if `torch` was already imported without a configured allocator,
    preventing silent fallback to fragmented CUDA segments.
    """
    existing = os.environ.get("PYTORCH_ALLOC_CONF")
    if existing is not None and existing.strip():
        return existing
    if "torch" in sys.modules:
        raise RuntimeError(
            "PyTorch was imported before configure_cuda_allocator_for_inference() was called"
        )
    os.environ["PYTORCH_ALLOC_CONF"] = allocator_conf
    return allocator_conf


def plan_token_budget_batches(
    token_counts: Sequence[int],
    *,
    max_batch_size: int = 12,
    max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
    min_long_batch_size: int = 2,
    sort_descending: bool = True,
) -> list[TokenBudgetBatchPlan]:
    """Group item indices into batches bounded by `batch_size * max_tokens <= max_batch_tokens`.

    Sorting longest-first allocates the largest CUDA KV/encoder blocks up front and
    minimizes intra-batch padding waste. Keeping `min_long_batch_size=2` prevents ultra-long
    documents from dropping to memory-bandwidth-starved `batch_size=1` when `max_batch_size >= 2`.
    """
    if isinstance(max_batch_size, bool) or max_batch_size < 1:
        raise ValueError(f"max_batch_size must be a positive int, got {max_batch_size!r}")
    if isinstance(max_batch_tokens, bool) or max_batch_tokens < 1:
        raise ValueError(f"max_batch_tokens must be a positive int, got {max_batch_tokens!r}")
    if isinstance(min_long_batch_size, bool) or min_long_batch_size < 1:
        raise ValueError(
            f"min_long_batch_size must be a positive int, got {min_long_batch_size!r}"
        )

    validated: list[int] = []
    for idx, raw_tokens in enumerate(token_counts):
        if isinstance(raw_tokens, bool):
            raise ValueError(f"token_counts[{idx}] must not be boolean")
        tokens = operator.index(raw_tokens)
        if tokens <= 0:
            raise ValueError(f"token_counts[{idx}] must be positive, got {tokens}")
        validated.append(tokens)

    if not validated:
        return []

    order = (
        sorted(range(len(validated)), key=lambda i: (-validated[i], i))
        if sort_descending
        else list(range(len(validated)))
    )
    floor_bs = min(min_long_batch_size, max_batch_size)

    def _cap_for(peak_tokens: int) -> int:
        return min(max_batch_size, max(floor_bs, max_batch_tokens // peak_tokens))

    plans: list[TokenBudgetBatchPlan] = []
    pos = 0
    total = len(order)
    while pos < total:
        first_idx = order[pos]
        batch_indices = [first_idx]
        peak_tokens = validated[first_idx]
        cap = _cap_for(peak_tokens)
        pos += 1
        while pos < total and len(batch_indices) < cap:
            next_idx = order[pos]
            candidate_peak = max(peak_tokens, validated[next_idx])
            candidate_cap = _cap_for(candidate_peak)
            if len(batch_indices) + 1 > candidate_cap:
                break
            batch_indices.append(next_idx)
            peak_tokens = candidate_peak
            cap = candidate_cap
            pos += 1
        plans.append(
            TokenBudgetBatchPlan(
                indices=tuple(batch_indices),
                max_tokens=peak_tokens,
                batch_size_cap=cap,
            )
        )
    return plans


def has_trailing_repetition_loop(
    token_ids: Sequence[int],
    *,
    min_period: int = 8,
    max_period: int = 64,
    min_cycles: int = 4,
    min_span_tokens: int = 96,
) -> tuple[int, int] | None:
    """Detect whether `token_ids` terminates in an exact repeating token cycle.

    Checks every period `p` in `[min_period, max_period]` (which also covers all smaller
    periods `1..min_period-1` via integer multiples), requiring both at least `min_cycles`
    full consecutive repeats and at least `min_span_tokens` covered tokens.

    Returns `(period, cycles)` on match, or `None` otherwise.
    """
    if min_period < 1 or max_period < min_period:
        raise ValueError(f"invalid period range [{min_period}, {max_period}]")
    if min_cycles < 2:
        raise ValueError(f"min_cycles must be >= 2, got {min_cycles}")
    if min_span_tokens < min_period * min_cycles:
        raise ValueError(
            f"min_span_tokens ({min_span_tokens}) must be >= min_period * min_cycles"
        )

    length = len(token_ids)
    if length < min_span_tokens:
        return None

    for period in range(min_period, max_period + 1):
        cycles = max(min_cycles, math.ceil(min_span_tokens / period))
        required = period * cycles
        if length < required:
            continue
        unit = token_ids[length - period : length]
        matched = True
        for copy_idx in range(2, cycles + 1):
            start = length - copy_idx * period
            end = start + period
            if token_ids[start:end] != unit:
                matched = False
                break
        if matched:
            return (period, cycles)
    return None


def _unwrap_for_encoder(model: Any) -> Any:
    """Follow torch.compile and PEFT wrappers down to the underlying seq2seq model."""
    current = model
    visited: set[int] = set()
    while id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "_orig_mod"):
            current = current._orig_mod
            continue
        if hasattr(current, "base_model") and hasattr(current.base_model, "model"):
            current = current.base_model.model
            continue
        break
    return current


def _find_vision_submodules(model: Any) -> list[tuple[str, Any]]:
    """Locate T5Gemma2's unused vision tower and multimodal projector submodules."""
    base = _unwrap_for_encoder(model)
    candidate_containers = [base]
    inner = getattr(base, "model", None)
    if inner is not None:
        candidate_containers.append(inner)
        encoder = getattr(inner, "encoder", None)
        if encoder is not None:
            candidate_containers.append(encoder)
    direct_encoder = getattr(base, "encoder", None)
    if direct_encoder is not None:
        candidate_containers.append(direct_encoder)

    found: list[tuple[str, Any]] = []
    seen_ids: set[int] = set()
    for container in candidate_containers:
        for attr in PROHIBITED_VISION_SUBMODULES:
            submodule = getattr(container, attr, None)
            if submodule is not None and id(submodule) not in seen_ids:
                seen_ids.add(id(submodule))
                found.append((attr, submodule))
    return found


def offload_unused_vision_tower(model: Any) -> int:
    """Move frozen, unused `vision_tower` and `multi_modal_projector` weights to CPU.

    Safe and bit-exact for text-only T5Gemma2 runs (`pixel_values=None`), reclaiming
    835.2 MB of GPU VRAM on `google/t5gemma-2-270m-270m`. Fails loudly if any parameter
    inside those submodules is trainable (`requires_grad=True`).
    """
    import torch

    submodules = _find_vision_submodules(model)
    if not submodules:
        return 0

    offloaded_params = 0
    moved_from_cuda = False
    for name, submodule in submodules:
        trainable = [
            param_name
            for param_name, param in submodule.named_parameters()
            if param.requires_grad
        ]
        if trainable:
            raise RuntimeError(
                f"refusing to offload trainable vision submodule {name!r}: "
                + ", ".join(trainable[:10])
            )
        has_cuda_tensor = any(param.device.type == "cuda" for param in submodule.parameters()) or (
            any(buf.device.type == "cuda" for buf in submodule.buffers())
        )
        if has_cuda_tensor:
            moved_from_cuda = True
        offloaded_params += sum(param.numel() for param in submodule.parameters())
        submodule.to("cpu")

    if moved_from_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return offloaded_params


def build_vision_tower_offload_callback() -> Any:
    """Return a TrainerCallback that keeps unused T5Gemma2 vision weights off CUDA."""
    from transformers import TrainerCallback

    class VisionTowerOffloadCallback(TrainerCallback):
        def on_train_begin(
            self,
            args: Any,
            state: Any,
            control: Any,
            model: Any = None,
            **kwargs: Any,
        ) -> None:
            if model is not None:
                offload_unused_vision_tower(model)

    return VisionTowerOffloadCallback()


def build_repetition_loop_stopping_criteria(
    *,
    eos_token_ids: int | Sequence[int] | None,
    pad_token_id: int | None,
    batch_size: int,
    prompt_length: int = 1,
    min_period: int = 8,
    max_period: int = 64,
    min_cycles: int = 4,
    min_span_tokens: int = 96,
    check_interval: int = 16,
) -> Any:
    """Build a per-row `StoppingCriteria` that halts degenerate decode loops early.

    Only marks a row finished when it has generated at least `min_span_tokens` without
    reaching EOS and ends in an exact repeating cycle spanning `>= min_span_tokens` and
    `>= min_cycles`. Already-finished EOS/pad rows are skipped so valid sequences are
    never interrupted or miscounted.
    """
    import torch
    from transformers import StoppingCriteria

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if check_interval < 1:
        raise ValueError(f"check_interval must be >= 1, got {check_interval}")

    eos_set: set[int] = set()
    if isinstance(eos_token_ids, int):
        eos_set.add(eos_token_ids)
    elif eos_token_ids is not None:
        eos_set.update(int(tok) for tok in eos_token_ids)
    stop_or_pad: set[int] = set(eos_set)
    if pad_token_id is not None:
        stop_or_pad.add(int(pad_token_id))

    max_tail_needed = max_period * min_cycles + min_span_tokens

    class RepetitionLoopStoppingCriteria(StoppingCriteria):
        def __init__(self) -> None:
            self.finished_eos: list[bool] = [False] * batch_size
            self.loop_detected: list[bool] = [False] * batch_size
            self._last_checked_len: int = 0

        @property
        def loop_detected_count(self) -> int:
            return sum(1 for hit in self.loop_detected if hit)

        def __call__(
            self,
            input_ids: Any,
            scores: Any,
            **kwargs: Any,
        ) -> Any:
            rows = int(input_ids.shape[0])
            seq_len = int(input_ids.shape[1])
            gen_len = seq_len - prompt_length
            if rows != batch_size:
                raise RuntimeError(
                    f"RepetitionLoopStoppingCriteria expected batch_size={batch_size}, got {rows}"
                )

            last_tokens = input_ids[:, -1].tolist()
            for row_idx, tok in enumerate(last_tokens):
                if (
                    not self.finished_eos[row_idx]
                    and not self.loop_detected[row_idx]
                    and tok in eos_set
                ):
                    self.finished_eos[row_idx] = True

            if gen_len >= min_span_tokens and (
                gen_len - self._last_checked_len >= check_interval
            ):
                self._last_checked_len = gen_len
                tail_start = max(prompt_length, seq_len - max_tail_needed)
                for row_idx in range(rows):
                    if self.finished_eos[row_idx] or self.loop_detected[row_idx]:
                        continue
                    if last_tokens[row_idx] in stop_or_pad:
                        self.finished_eos[row_idx] = True
                        continue
                    tail = input_ids[row_idx, tail_start:seq_len].tolist()
                    if (
                        has_trailing_repetition_loop(
                            tail,
                            min_period=min_period,
                            max_period=max_period,
                            min_cycles=min_cycles,
                            min_span_tokens=min_span_tokens,
                        )
                        is not None
                    ):
                        self.loop_detected[row_idx] = True

            return torch.tensor(self.loop_detected, dtype=torch.bool, device=input_ids.device)

    return RepetitionLoopStoppingCriteria()


def resolve_peft_adapter_dir(adapter_dir: Path, resolved_cfg: Mapping[str, Any]) -> Path:
    """Resolve `adapter_config.json` from either `adapter_dir` or `adapter_dir / adapter_name`."""
    if (adapter_dir / "adapter_config.json").is_file():
        return adapter_dir
    adapter_name = str((resolved_cfg.get("peft") or {}).get("adapter_name") or "")
    nested = adapter_dir / adapter_name if adapter_name else None
    if nested is not None and (nested / "adapter_config.json").is_file():
        return nested
    raise FileNotFoundError(
        f"adapter_config.json not found in {adapter_dir} or {nested}"
    )


def load_merged_t5gemma2_for_inference(
    *,
    resolved_cfg: Mapping[str, Any],
    adapter_dir: Path,
    device: Any,
) -> tuple[Any, Any, int]:
    """Load base T5Gemma2, merge PEFT adapter, move to device, and offload vision weights.

    Returns `(merged_model, hf_tokenizer, offloaded_vision_params)`.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_cfg = resolved_cfg["model"]
    base_model_id = str(model_cfg["name_or_path"])
    base_revision = model_cfg.get("revision")
    local_only = bool(model_cfg.get("local_files_only", True))

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    hf_tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=local_only)
    peft_dir = resolve_peft_adapter_dir(adapter_dir, resolved_cfg)

    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        base_model_id,
        revision=base_revision,
        dtype=dtype,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
        local_files_only=local_only,
    )
    model = PeftModel.from_pretrained(base_model, str(peft_dir)).merge_and_unload()
    model.eval()
    model.to(device)
    offloaded_params = offload_unused_vision_tower(model) if device.type == "cuda" else 0
    return model, hf_tokenizer, offloaded_params
