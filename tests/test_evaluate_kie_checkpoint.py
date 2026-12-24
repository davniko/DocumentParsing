from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from document_ocr.training.config import load_training_config

_SPATIAL_CONFIG = (
    Path(__file__).parents[1]
    / "configs/training/experiments/r37_v2_prescale_gate_1500_fg0_local.yaml"
)


def _load_tool() -> ModuleType:
    path = Path(__file__).parents[1] / "tools" / "evaluate_kie_checkpoint.py"
    spec = importlib.util.spec_from_file_location("evaluate_kie_checkpoint", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load tool: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_TOOL = _load_tool()


def _checkpoint(tmp_path: Path, step: int = 900) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    checkpoint = run_dir / "checkpoints" / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": step}), encoding="utf-8"
    )
    return run_dir, checkpoint


def test_resolve_checkpoint_accepts_matching_direct_child(tmp_path: Path) -> None:
    run_dir, checkpoint = _checkpoint(tmp_path)

    resolved, step = _TOOL._resolve_checkpoint(run_dir, checkpoint)

    assert resolved == checkpoint.resolve()
    assert step == 900


def test_resolve_checkpoint_rejects_step_drift(tmp_path: Path) -> None:
    run_dir, checkpoint = _checkpoint(tmp_path)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 899}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="differs"):
        _TOOL._resolve_checkpoint(run_dir, checkpoint)


def test_resolve_checkpoint_rejects_path_outside_run(tmp_path: Path) -> None:
    run_dir, _ = _checkpoint(tmp_path)
    outside = tmp_path / "outside" / "checkpoint-900"
    outside.mkdir(parents=True)
    (outside / "trainer_state.json").write_text(json.dumps({"global_step": 900}), encoding="utf-8")

    with pytest.raises(ValueError, match="direct child"):
        _TOOL._resolve_checkpoint(run_dir, outside)


def test_recorded_adapter_matches_training_contract() -> None:
    project_root = Path(__file__).parents[1]
    config = load_training_config(
        project_root
        / "configs"
        / "training"
        / "t5gemma2_270m_lora.mpci_bl_combined1157_task_facing.yaml"
    )
    adapter_dir = (
        project_root
        / "artifacts"
        / "kie-training"
        / "t5gemma2-270m-lora-mpci-bl-combined1157-task-facing-v2"
        / "checkpoints"
        / "checkpoint-900"
        / config.peft.adapter_name
    )

    provenance = _TOOL._validate_adapter_contract(adapter_dir, config)

    assert provenance["adapter_weights_bytes"] == 60_825_184
    assert len(provenance["adapter_weights_sha256"]) == 64


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ([], ["spatial_encoder"]),
        (["other"], ["other", "spatial_encoder"]),
        (["spatial_encoder", "other"], ["spatial_encoder", "other"]),
    ],
)
def test_spatial_adapter_preserves_configured_modules(
    configured: list[str],
    expected: list[str],
) -> None:
    config = load_training_config(_SPATIAL_CONFIG)
    peft = config.peft.model_copy(update={"modules_to_save": configured.copy()})
    config = config.model_copy(update={"peft": peft})
    assert _TOOL._expected_adapter_config(config)["modules_to_save"] == expected
    assert config.peft.modules_to_save == configured


@pytest.mark.parametrize(
    "recorded", [None, [], ["other"], ["spatial_encoder", "other"], ["spatial_encoder"] * 2]
)
def test_spatial_adapter_rejects_missing_or_unexpected_modules(
    tmp_path: Path,
    recorded: list[str] | None,
) -> None:
    config = load_training_config(_SPATIAL_CONFIG)
    adapter = _TOOL._expected_adapter_config(config)
    adapter["modules_to_save"] = recorded
    (tmp_path / "adapter_config.json").write_text(json.dumps(adapter), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").touch()
    with pytest.raises(ValueError, match="modules_to_save"):
        _TOOL._validate_adapter_contract(tmp_path, config)


def test_spatial_checkpoint_reloads_active_encoder_and_reproduces_logits(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from safetensors.torch import load_file, save_file
    from test_training_model_contract import _tiny_t5gemma2

    from document_ocr.training.spatial_alignment import SPATIAL_FEATURE_DIM
    from document_ocr.training.spatial_embeddings import unwrap_spatial_encoder

    base = tmp_path / "base"
    _tiny_t5gemma2().save_pretrained(base)
    config = load_training_config(_SPATIAL_CONFIG)
    local_model = config.model.model_copy(update={"name_or_path": str(base), "dtype": "float32"})
    config = config.model_copy(update={"model": local_model})
    source, _ = _TOOL.load_lora_model(config)
    spatial = unwrap_spatial_encoder(source)
    assert spatial is not None
    # A fresh spatial projection is zero and could hide a dropped encoder.
    with torch.no_grad():
        spatial.out_proj.weight.normal_(std=0.1)
    source.eval()
    source.save_pretrained(tmp_path)
    directory = tmp_path / config.peft.adapter_name
    _TOOL._validate_adapter_contract(directory, config)

    restored, _ = _TOOL.load_lora_model(config)
    inputs = {
        "input_ids": torch.tensor([[2, 3, 7, 9, 1]]),
        "attention_mask": torch.ones((1, 5), dtype=torch.long),
        "decoder_input_ids": torch.tensor([[2, 3]]),
        "spatial_features": torch.randn(1, 5, SPATIAL_FEATURE_DIM),
        "spatial_pages": torch.tensor([[0, 1, 1, 1, 0]]),
        "spatial_roles": torch.tensor([[1, 2, 2, 2, 1]]),
    }
    with torch.no_grad():
        expected = source(**inputs).logits
        assert not torch.equal(restored.eval()(**inputs).logits, expected)
    _TOOL._load_checkpoint_weights(restored, directory, config.peft.adapter_name)
    with torch.no_grad():
        assert torch.equal(restored(**inputs).logits, expected)

    weights = directory / "adapter_model.safetensors"
    state = {key: value.clone() for key, value in load_file(str(weights)).items()}
    changed = next(key for key in state if ".spatial_encoder." in key)
    state[changed] = state[changed].to(torch.float16)
    save_file(state, str(weights))
    with pytest.raises(RuntimeError, match="tensor differs from checkpoint"):
        _TOOL._load_checkpoint_weights(restored, directory, config.peft.adapter_name)


@pytest.mark.parametrize("ordered", [["b", "a"], ["a", "b"]])
def test_recorded_evaluation_preserves_exact_order(ordered) -> None:
    assert _TOOL._evaluation_indices({"document_ids": ordered}, ["a", "b"]) == tuple(
        ["a", "b"].index(value) for value in ordered
    )


@pytest.mark.parametrize("ordered", [["a", "a"], ["a"], ["a", "c"], ["a", {}], ["a", True]])
def test_recorded_evaluation_rejects_incomplete_or_invalid_order(ordered) -> None:
    with pytest.raises(ValueError, match="complete source"):
        _TOOL._evaluation_indices({"document_ids": ordered}, ["a", "b"])


def test_replay_requires_exact_metrics() -> None:
    recorded = {"metrics": {"eval_loss": 0.125, "eval_field_value_f1": 0.9}}
    _TOOL._verify_recorded_metrics({**recorded["metrics"], "eval_runtime": 1.0}, recorded)
    with pytest.raises(RuntimeError, match="did not reproduce"):
        _TOOL._verify_recorded_metrics(
            {"eval_loss": 0.125, "eval_field_value_f1": 0.899999}, recorded
        )
    with pytest.raises(RuntimeError, match="did not reproduce"):
        _TOOL._verify_recorded_metrics({"eval_loss": 0.125}, recorded)
    with pytest.raises(ValueError, match="nonempty"):
        _TOOL._verify_recorded_metrics({"eval_loss": 0.125}, {"metrics": {}})
