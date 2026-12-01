"""Unit tests for shared T5Gemma2 inference and VRAM-efficiency utilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_ocr.training.t5gemma2_inference import (
    DEFAULT_CUDA_ALLOC_CONF,
    configure_cuda_allocator_for_inference,
    has_trailing_repetition_loop,
    plan_token_budget_batches,
    resolve_peft_adapter_dir,
)


def test_configure_cuda_allocator_sets_default_and_respects_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert configure_cuda_allocator_for_inference() == DEFAULT_CUDA_ALLOC_CONF

    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
    assert configure_cuda_allocator_for_inference() == "backend:cudaMallocAsync"


def test_configure_cuda_allocator_fails_loudly_if_torch_already_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(RuntimeError, match="imported before"):
        configure_cuda_allocator_for_inference()


def test_plan_token_budget_batches_descending_respects_budget_and_floor() -> None:
    # Mix of short (1.5k), medium (7k), and ultra-long (19.2k) encoder token counts.
    tokens = [1500, 19200, 7000, 19100, 1600, 19000, 18900, 7200, 1400, 19200]
    plans = plan_token_budget_batches(
        tokens,
        max_batch_size=12,
        max_batch_tokens=80_000,
        min_long_batch_size=2,
        sort_descending=True,
    )

    covered = [idx for plan in plans for idx in plan.indices]
    assert sorted(covered) == list(range(len(tokens)))
    # Longest batch comes first with bs=4 (80_000 // 19_200 = 4), never collapsing to bs=1.
    assert plans[0].max_tokens == 19200
    assert plans[0].batch_size_cap == 4
    assert len(plans[0].indices) == 4
    assert [tokens[i] for i in plans[0].indices] == [19200, 19200, 19100, 19000]
    # Remaining 1 ultra-long + 2 medium + 3 short pack cleanly without exceeding budget.
    assert plans[1].max_tokens == 18900
    assert plans[1].batch_size_cap == 4
    assert plans[-1].max_tokens <= 7000


def test_plan_token_budget_batches_validates_inputs() -> None:
    assert plan_token_budget_batches([]) == []
    with pytest.raises(ValueError, match="positive"):
        plan_token_budget_batches([0, 100])
    with pytest.raises(ValueError, match="boolean"):
        plan_token_budget_batches([True])
    with pytest.raises(ValueError, match="max_batch_size"):
        plan_token_budget_batches([100], max_batch_size=0)


def test_has_trailing_repetition_loop_detects_all_periods_without_false_positives() -> None:
    # Realistic multi-container JSON-like token stream with 20 distinct containers.
    realistic: list[int] = []
    for idx in range(20):
        # Shared boilerplate tokens + unique container id/seal digits every 20 tokens.
        realistic.extend([101, 102, 103, 104, 105, 106, 107, 108, 200 + idx, 300 + idx])
        realistic.extend([109, 110, 111, 112, 113, 114, 115, 116, 400 + idx, 500 + idx])
    assert has_trailing_repetition_loop(realistic) is None

    # Prime-length 17-token degenerate loop repeated 6 times (102 tokens) must trigger.
    prime_loop = [1, 2, 3] + list(range(500, 517)) * 6
    hit = has_trailing_repetition_loop(prime_loop)
    assert hit == (17, 6)

    # Single-token degenerate loop repeated 100 times triggers via period multiple (p=8, 12x).
    single_tok_loop = [10, 20, 30] + [999] * 100
    hit_single = has_trailing_repetition_loop(single_tok_loop)
    assert hit_single is not None
    assert hit_single[0] * hit_single[1] >= 96

    # Period-32 loop repeated only 3 times (< min_cycles=4) must NOT trigger.
    three_cycles = list(range(100, 132)) * 3
    assert has_trailing_repetition_loop(three_cycles) is None
    four_cycles = list(range(100, 132)) * 4
    assert has_trailing_repetition_loop(four_cycles) == (32, 4)


def test_resolve_peft_adapter_dir_handles_flat_and_named_layouts(tmp_path: Path) -> None:
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    (flat_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert resolve_peft_adapter_dir(flat_dir, {}) == flat_dir

    nested_root = tmp_path / "nested"
    nested = nested_root / "rank48_adapter"
    nested.mkdir(parents=True)
    (nested / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert (
        resolve_peft_adapter_dir(nested_root, {"peft": {"adapter_name": "rank48_adapter"}})
        == nested
    )

    with pytest.raises(FileNotFoundError, match=r"adapter_config\.json"):
        resolve_peft_adapter_dir(tmp_path / "empty", {"peft": {"adapter_name": "missing"}})


def test_offload_unused_vision_tower_refuses_trainable_and_moves_frozen() -> None:
    torch = pytest.importorskip("torch")
    from document_ocr.training.t5gemma2_inference import offload_unused_vision_tower

    class _FakeEncoder(torch.nn.Module):
        def __init__(self, *, trainable_vision: bool) -> None:
            super().__init__()
            self.text_model = torch.nn.Linear(4, 4)
            self.vision_tower = torch.nn.Linear(4, 4)
            self.multi_modal_projector = torch.nn.Linear(4, 4)
            for mod in (self.vision_tower, self.multi_modal_projector):
                for param in mod.parameters():
                    param.requires_grad = trainable_vision

    class _FakeWrapper(torch.nn.Module):
        def __init__(self, *, trainable_vision: bool) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.encoder = _FakeEncoder(trainable_vision=trainable_vision)

    frozen_model = _FakeWrapper(trainable_vision=False)
    expected_params = sum(p.numel() for p in frozen_model.model.encoder.vision_tower.parameters())
    expected_params += sum(
        p.numel() for p in frozen_model.model.encoder.multi_modal_projector.parameters()
    )
    assert offload_unused_vision_tower(frozen_model) == expected_params

    trainable_model = _FakeWrapper(trainable_vision=True)
    with pytest.raises(RuntimeError, match="refusing to offload trainable vision submodule"):
        offload_unused_vision_tower(trainable_model)


def test_repetition_stopping_criteria_stops_only_looping_rows_and_skips_eos() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from document_ocr.training.t5gemma2_inference import (
        build_repetition_loop_stopping_criteria,
    )

    criteria = build_repetition_loop_stopping_criteria(
        eos_token_ids=1,
        pad_token_id=0,
        batch_size=3,
        prompt_length=1,
        check_interval=16,
    )

    # Row 0: finishes cleanly with EOS then pads (must NEVER be flagged as loop).
    row0 = [2] + list(range(10, 40)) + [1] + [0] * 120
    # Row 1: loops a 16-token span 7 times (112 tokens) without EOS (must stop!).
    row1 = [2] + list(range(10, 49)) + list(range(600, 616)) * 7
    # Row 2: unique non-looping valid tokens still decoding (must keep going!).
    row2 = [2, *range(1000, 1151)]
    assert len(row0) == len(row1) == len(row2) == 152

    # Feed exact EOS step (index 31 -> slice :32), then final length to verify row-level stopping.
    seq = torch.tensor([row0, row1, row2], dtype=torch.long)
    out_early = criteria(seq[:, :32], None)
    assert out_early.tolist() == [False, False, False]
    assert criteria.finished_eos == [True, False, False]

    out_final = criteria(seq, None)
    assert out_final.tolist() == [False, True, False]
    assert criteria.loop_detected_count == 1


def test_active_pages_trimming_in_silver_miner(tmp_path: Path) -> None:
    import importlib.util

    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "infer_r33_silver_mining_pool.py"
    )
    # Verify helper logic directly without requiring CUDA/transformers on pure-CPU Windows.
    pages_root = tmp_path / "pages"
    doc_dir = pages_root / "doc_triplicate"
    doc_dir.mkdir(parents=True)
    for page_idx in range(3):
        payload = {
            "result": {
                "width": 1000,
                "height": 1400,
                "lines": [{"text": f"PAGE_{page_idx}_LINE", "bbox": [10, 10, 200, 40]}],
            }
        }
        (doc_dir / f"page_{page_idx:03d}.json").write_text(json.dumps(payload), encoding="utf-8")

    # Only run script import test when transformers is installed (WSL train env).
    pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location("infer_silver_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pages_full, _, trimmed_full = mod._load_doc_from_ppocr_dir("doc_triplicate", pages_root)
    assert len(pages_full) == 3
    assert trimmed_full == 0

    pages_same, _, trimmed_same = mod._load_doc_from_ppocr_dir(
        "doc_triplicate", pages_root, active_pages=3
    )
    assert len(pages_same) == 3
    assert trimmed_same == 0

    pages_trimmed, raw_trimmed, trimmed_count = mod._load_doc_from_ppocr_dir(
        "doc_triplicate", pages_root, active_pages=1
    )
    assert len(pages_trimmed) == 1
    assert trimmed_count == 2
    assert "PAGE_0_LINE" in raw_trimmed
    assert "PAGE_1_LINE" not in raw_trimmed

    with pytest.raises(ValueError, match="Invalid active_pages"):
        mod._load_doc_from_ppocr_dir("doc_triplicate", pages_root, active_pages=4)
