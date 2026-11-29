from __future__ import annotations

import json
from pathlib import Path

import pytest

from document_ocr.atomic import json_artifact_bytes
from document_ocr.hashing import sha256_bytes
from document_ocr.training.config import TrainingConfig, load_training_config
from document_ocr.training.objective_fork import stage_objective_fork

ROOT = Path(__file__).resolve().parents[1]
SOURCE = next((ROOT / "configs/training/production").glob("*r31*runpod_schedulefree_v1.yaml"))


def _case(
    tmp: Path, state_override: dict | None = None, *, default_fp16: bool = False
) -> tuple[TrainingConfig, Path, Path]:
    parent = tmp / "original"
    child = tmp / "new"
    checkpoint = parent / "checkpoints/checkpoint-1120"
    child.mkdir()
    base = load_training_config(SOURCE).model_dump(mode="json")
    base["run"]["run_id"] = "original"
    if default_fp16:
        base["peft"].update(adapter_name="default", init_lora_weights=True, eva=None)
        base["runtime"].update(bf16=False, fp16=True)
        base["model"]["dtype"] = "float16"
        base["evaluation"].update(early_stopping_patience=2, early_stopping_threshold=0.0)
    state = {
        "global_step": 1120,
        "epoch": 5.0,
        "max_steps": 2240,
        "train_batch_size": 4,
        "num_input_tokens_seen": 123456,
        "best_metric": 0.93,
        "best_global_step": 560,
        "best_model_checkpoint": "/old/pod/560",
        "log_history": [{"step": 500, "loss": 1}],
        "stateful_callbacks": {"TrainerControl": {"args": {"should_save": True}}},
        **(state_override or {}),
    }
    adapter = base["peft"]["adapter_name"]
    prefix = "" if default_fp16 else f"{adapter}/"
    env = {
        "model": {"adapter_name": adapter},
        "packages": {"torch": "pin"},
        "platform": "old",
        "hardware": {"devices": [{"index": 0}], "world_size": 1},
    }
    data = {
        "cache_identity": "fixed",
        "inspection": {
            "prompt_path": "/old/prompt",
            "source_files": [
                {
                    "path": "/old/train",
                    "sha256": "fixed",
                    "split": "train",
                }
            ],
        },
    }
    entries = []
    files = {
        "resolved-config.json": json_artifact_bytes(base),
        "prompt.txt": b"prompt",
        "environment.json": json_artifact_bytes(env),
        "dataset-report.json": json_artifact_bytes(data),
        "checkpoints/checkpoint-1120/trainer_state.json": json_artifact_bytes(state),
    }
    if default_fp16:
        files["checkpoints/checkpoint-1120/scaler.pt"] = b"scaler"
    else:
        files["eva-initialization.json"] = b"source EVA"
    for name in [
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        f"{prefix}adapter_config.json",
        f"{prefix}adapter_model.safetensors",
    ]:
        files["checkpoints/checkpoint-1120/" + name] = name.encode()
    for name, payload in files.items():
        path = parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        entries.append({"path": name, "sha256": sha256_bytes(payload), "bytes": len(payload)})
    manifest = json_artifact_bytes(
        {
            "schema_version": 1,
            "status": "complete",
            "run_id": "original",
            "dataset_cache_identity": "fixed",
            "artifacts": entries,
        }
    )
    (parent / "manifest.json").write_bytes(manifest)
    (child / "prompt.txt").write_bytes(files["prompt.txt"])
    data["inspection"]["prompt_path"] = "/relocated/prompt"
    data["inspection"]["source_files"][0]["path"] = "/relocated/train"
    (child / "dataset-report.json").write_bytes(json_artifact_bytes(data))
    (child / "environment.json").write_bytes(json_artifact_bytes({**env, "platform": "new"}))
    base["checkpoint"]["fork_from_checkpoint"] = {
        "path": str(checkpoint.relative_to(tmp)),
        "manifest_sha256": sha256_bytes(manifest),
        "epoch": 5.0,
        "global_step": 1120,
    }
    base["run"]["run_id"] = "new"
    base["optimization"]["focal_gamma"] = 1.0
    return TrainingConfig.model_validate(base), child, checkpoint


def test_fork_authenticates_state_and_isolates_outputs(tmp_path: Path) -> None:
    config, child, checkpoint = _case(tmp_path)
    staged = stage_objective_fork(project_root=tmp_path, run_dir=child, config=config)
    assert staged == child / "fork-origin/checkpoint-1120"
    original = json.loads((checkpoint / "trainer_state.json").read_bytes())
    state = json.loads((staged / "trainer_state.json").read_bytes())
    assert original["log_history"] and state["log_history"] == []
    for key in ["global_step", "epoch", "num_input_tokens_seen", "max_steps"]:
        assert state[key] == original[key]
    for key in ["best_metric", "best_global_step", "best_model_checkpoint"]:
        assert state[key] is None
    assert not any(state["stateful_callbacks"]["TrainerControl"]["args"].values())
    for source in checkpoint.rglob("*"):
        if source.is_file() and source.name != "trainer_state.json":
            branch = staged / source.relative_to(checkpoint)
            assert source.read_bytes() == branch.read_bytes()
            assert not branch.samefile(source)
    assert (child / "eva-initialization.json").read_bytes() == b"source EVA"
    provenance = json.loads((child / "fork-provenance.json").read_bytes())
    assert provenance["environment_differences"] == ["platform"]
    assert provenance["had_evaluation"] is False
    assert provenance["branch_trainer_state_sha256"] == sha256_bytes(
        (staged / "trainer_state.json").read_bytes()
    )
    with pytest.raises(FileExistsError):
        stage_objective_fork(project_root=tmp_path, run_dir=child, config=config)


@pytest.mark.parametrize(
    "filename",
    [
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "../../resolved-config.json",
        "../../dataset-report.json",
        "../../eva-initialization.json",
        "../../environment.json",
        "../../prompt.txt",
        "../../manifest.json",
    ],
)
def test_integrity_failure_is_closed(tmp_path: Path, filename: str) -> None:
    config, child, checkpoint = _case(tmp_path)
    (checkpoint / filename).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        stage_objective_fork(project_root=tmp_path, run_dir=child, config=config)
    assert not (child / "fork-origin").exists()
    assert not (child / "fork-provenance.json").exists()
    assert not (child / "eva-initialization.json").exists()


@pytest.mark.parametrize(
    "difference", ["batch", "seed", "adapter", "dataset", "packages", "prompt"]
)
def test_protocol_drift_rejected(tmp_path: Path, difference: str) -> None:
    config, child, _ = _case(tmp_path)
    if difference == "dataset":
        path = child / "dataset-report.json"
        obj = json.loads(path.read_bytes())
        obj["inspection"]["source_files"][0]["sha256"] = "different"
        path.write_bytes(json_artifact_bytes(obj))
    elif difference == "packages":
        path = child / "environment.json"
        obj = json.loads(path.read_bytes())
        obj["packages"]["torch"] = "different"
        path.write_bytes(json_artifact_bytes(obj))
    elif difference == "prompt":
        (child / "prompt.txt").write_bytes(b"changed input")
    else:
        obj = config.model_dump(mode="json")
        if difference == "adapter":
            obj["peft"]["adapter_name"] = "new-name"
        elif difference == "seed":
            obj["optimization"]["data_seed"] += 1
        else:
            obj["optimization"]["gradient_accumulation_steps"] += 1
        config = TrainingConfig.model_validate(obj)
    with pytest.raises(ValueError, match="differ"):
        stage_objective_fork(project_root=tmp_path, run_dir=child, config=config)


@pytest.mark.parametrize(
    "override",
    [
        {"epoch": 4.0},
        {"global_step": 1680},
        {"max_steps": 1120},
        {"stateful_callbacks": {}},
    ],
)
def test_wrong_epoch_or_callback_rejected(tmp_path: Path, override: dict) -> None:
    config, child, _ = _case(tmp_path, override)
    with pytest.raises(ValueError, match=r"position|callback"):
        stage_objective_fork(project_root=tmp_path, run_dir=child, config=config)


def test_records_warmed_evaluation_loader_without_inheriting_history(tmp_path: Path) -> None:
    config, child, _ = _case(tmp_path, {"log_history": [{"eval_loss": 0.1, "step": 560}]})
    staged = stage_objective_fork(project_root=tmp_path, run_dir=child, config=config)
    assert json.loads((child / "fork-provenance.json").read_bytes())["had_evaluation"] is True
    assert json.loads((staged / "trainer_state.json").read_bytes())["log_history"] == []


def test_mid_epoch_grouped_fork_requires_unavailable_sampler_state(tmp_path: Path) -> None:
    config, child, _ = _case(tmp_path, {"epoch": 5.5})
    obj = config.model_dump(mode="json")
    obj["checkpoint"]["fork_from_checkpoint"]["epoch"] = 5.5
    with pytest.raises(ValueError, match="epoch-boundary"):
        stage_objective_fork(
            project_root=tmp_path, run_dir=child, config=TrainingConfig.model_validate(obj)
        )


def test_default_adapter_fp16_scaler_and_fresh_early_stopping(tmp_path: Path) -> None:
    config, child, _ = _case(
        tmp_path,
        {
            "stateful_callbacks": {
                "TrainerControl": {},
                "EarlyStoppingCallback": {
                    "attributes": {
                        "early_stopping_patience_counter": 1,
                    }
                },
            }
        },
        default_fp16=True,
    )
    staged = stage_objective_fork(project_root=tmp_path, run_dir=child, config=config)
    assert (staged / "scaler.pt").read_bytes() == b"scaler"
    assert (staged / "adapter_config.json").is_file()
    assert not (child / "eva-initialization.json").exists()
    state = json.loads((staged / "trainer_state.json").read_bytes())
    callback = state["stateful_callbacks"]["EarlyStoppingCallback"]
    assert callback["attributes"]["early_stopping_patience_counter"] == 0
    assert callback["args"] == {"early_stopping_patience": 2, "early_stopping_threshold": 0.0}


def test_local_fork_reexpresses_same_effective_batch_only(tmp_path: Path) -> None:
    config, child, _ = _case(tmp_path)
    data = config.model_dump(mode="json")
    data["optimization"].update(per_device_train_batch_size=1, gradient_accumulation_steps=48)
    data["logging"]["mlflow"]["tracking_uri"] = "http://127.0.0.1:5000"
    staged = stage_objective_fork(
        project_root=tmp_path, run_dir=child, config=TrainingConfig.model_validate(data)
    )
    state = json.loads((staged / "trainer_state.json").read_bytes())
    assert (state["train_batch_size"], state["global_step"], state["max_steps"]) == (1, 1120, 2240)
    assert json.loads((child / "fork-provenance.json").read_bytes())["training_batches"] == {
        "source_microbatch": 4,
        "source_accumulation": 12,
        "branch_microbatch": 1,
        "branch_accumulation": 48,
    }


def test_microbatch_reexpression_rejects_multiple_visible_gpus(tmp_path: Path) -> None:
    config, child, _ = _case(tmp_path)
    data = config.model_dump(mode="json")
    data["optimization"].update(per_device_train_batch_size=1, gradient_accumulation_steps=48)
    path = child / "environment.json"
    environment = json.loads(path.read_bytes())
    environment["hardware"]["devices"].append({"index": 1})
    path.write_bytes(json_artifact_bytes(environment))
    with pytest.raises(ValueError, match="one visible GPU"):
        stage_objective_fork(
            project_root=tmp_path, run_dir=child, config=TrainingConfig.model_validate(data)
        )


@pytest.mark.parametrize("arm,expected", [("mar1", (1.0, 0.0)), ("smooth001", (0.0, 0.01))])
def test_local_fork_config_preserves_parent_and_offline_path(arm, expected) -> None:
    configs = ROOT / "configs/training/deployment"
    source = load_training_config(configs / "r31_runpod_offline.yaml")
    local = load_training_config(configs / f"r31_e5_{arm}_local_offline.yaml")
    from document_ocr.training.objective_fork import _comparable_config

    assert _comparable_config(local) == _comparable_config(source)
    assert local.run.run_id == f"r31-r64-local-e5-{arm}-v1"
    assert local.run.output_dir == "artifacts/kie-training"
    assert Path(local.checkpoint.fork_from_checkpoint.path) == (
        Path(local.run.output_dir) / source.run.run_id / "checkpoints/checkpoint-1120"
    )
    assert local.logging.mlflow.tracking_uri == "http://127.0.0.1:5000"
    assert (local.optimization.focal_gamma, local.optimization.label_smoothing_factor) == expected
    assert local.model.local_files_only and local.model.token_env is None
    assert (
        local.optimization.per_device_train_batch_size,
        local.optimization.gradient_accumulation_steps,
    ) == (1, 48)
    assert (local.evaluation.steps, local.checkpoint.steps) == (560, 560)


def test_actual_trainer_sampler_preserves_update_groups_across_rebatching() -> None:
    torch = pytest.importorskip("torch")
    from itertools import batched
    from types import SimpleNamespace

    from datasets import Dataset
    from transformers import Trainer

    n = 10750
    ds = Dataset.from_dict({"input_length": [100 + i % 997 for i in range(n)]})

    def optimizer_groups(micro: int, accumulation: int) -> list[tuple[int, ...]]:
        trainer = Trainer.__new__(Trainer)
        trainer.train_dataset = ds
        trainer.processing_class = None
        trainer.args = SimpleNamespace(
            train_sampling_strategy="group_by_length",
            length_column_name="input_length",
            train_batch_size=micro,
            gradient_accumulation_steps=accumulation,
        )
        torch.manual_seed(424)
        sampler = trainer._get_train_sampler()
        return [
            tuple(i for minibatch in update for i in minibatch)
            for update in batched(batched(sampler, micro), accumulation)
        ]

    reference = optimizer_groups(4, 12)
    assert optimizer_groups(1, 48) == reference
    assert len(reference) == 224 and len(reference[-1]) == 46
