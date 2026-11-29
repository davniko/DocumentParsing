"""Start an isolated loss experiment from a completed run's full training state."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from document_ocr.atomic import (
    atomic_publish_bytes,
    atomic_publish_json,
    json_artifact_bytes,
    read_regular_file_bytes,
)
from document_ocr.hashing import sha256_bytes
from document_ocr.training.config import TrainingConfig, resolve_config_path


def _comparable_config(config: TrainingConfig) -> dict[str, Any]:
    contract = config.model_dump(mode="json")
    # Run identity/tracking, selection and the objective are branch-local. The
    # PEFT adapter name remains part of the optimizer parameter namespace.
    del contract["run"]["run_id"], contract["run"]["output_dir"]
    del (
        contract["checkpoint"]["fork_from_checkpoint"],
        contract["checkpoint"]["metric_for_best_model"],
    )
    del (
        contract["optimization"]["label_smoothing_factor"],
        contract["optimization"]["focal_gamma"],
        contract["optimization"]["focal_smoothing_mode"],
    )
    # A separately validated microbatch re-expression can keep the exact optimizer
    # update groups across different VRAM sizes; the effective batch must match.
    opt = contract["optimization"]
    opt["effective_batch"] = opt.pop("per_device_train_batch_size") * opt.pop(
        "gradient_accumulation_steps"
    )
    del contract["logging"]["mlflow"]["tags"], contract["logging"]["mlflow"]["tracking_uri"]
    return contract


def _dataset_contract(report: dict[str, Any]) -> dict[str, Any]:
    # Different checkouts can resolve the same project paths differently. Retain
    # ordered source hashes, lengths, split membership, tokenizer, and cache ID.
    inspection = report["inspection"]
    del inspection["prompt_path"]
    for row in inspection["source_files"]:
        del row["path"]
    return report


def _neutral_trainer_state(
    data: bytes, config: TrainingConfig, source_config: TrainingConfig
) -> tuple[bytes, bool]:
    from transformers import EarlyStoppingCallback, TrainerControl

    fork = config.checkpoint.fork_from_checkpoint
    assert fork is not None
    state = json.loads(data)
    if (
        state["global_step"] != fork.global_step
        or state["epoch"] != fork.epoch
        or state["max_steps"] <= fork.global_step
    ):
        raise ValueError("fork checkpoint does not match its declared training position")
    if (
        config.optimization.train_sampling_strategy in {"group_by_length", "bucketed_shuffled"}
        and not fork.epoch.is_integer()
    ):
        raise ValueError("length-grouped sampling requires an epoch-boundary external fork")
    if (
        source_config.optimization.per_device_train_batch_size
        != config.optimization.per_device_train_batch_size
    ):
        if not fork.epoch.is_integer() or config.dataloader.drop_last:
            raise ValueError("changing fork microbatch requires a complete no-drop epoch boundary")
        if state["train_batch_size"] != source_config.optimization.per_device_train_batch_size:
            raise ValueError("fork parent microbatch does not match its checkpoint state")
        state["train_batch_size"] = config.optimization.per_device_train_batch_size
    had_evaluation = any("eval_loss" in entry for entry in state["log_history"])
    # Pinned Trainer indexes these callback names on the *next* save; clearing
    # the entire dict would pass resume but fail 560 steps later. Construct the
    # actual fresh callback state, including early-stopping patience if enabled.
    callbacks = {"TrainerControl": TrainerControl().state()}
    if config.evaluation.early_stopping_patience is not None:
        callbacks["EarlyStoppingCallback"] = EarlyStoppingCallback(
            early_stopping_patience=config.evaluation.early_stopping_patience,
            early_stopping_threshold=config.evaluation.early_stopping_threshold,
        ).state()
    if set(state["stateful_callbacks"]) != set(callbacks):
        raise ValueError("fork checkpoint contains an incompatible stateful callback set")
    state.update(
        best_metric=None,
        best_global_step=None,
        best_model_checkpoint=None,
        log_history=[],
        stateful_callbacks=callbacks,
    )
    return json_artifact_bytes(state), had_evaluation


class _VerifiedRun:
    """Read only named manifest members of the hash-pinned parent run."""

    def __init__(self, root: Path, digest: str) -> None:
        self.root = root
        payload = read_regular_file_bytes(root / "manifest.json")
        if sha256_bytes(payload) != digest:
            raise ValueError("fork source manifest SHA-256 mismatch")
        self.manifest = json.loads(payload)
        if self.manifest["status"] != "complete" or self.manifest["schema_version"] != 1:
            raise ValueError("fork requires a complete parent run manifest")
        artifacts = self.manifest["artifacts"]
        self.entries = {row["path"]: row for row in artifacts}
        if len(self.entries) != len(artifacts):
            raise ValueError("duplicate paths in fork source manifest")

    def _entry(self, name: str) -> tuple[Path, dict[str, Any]]:
        if name not in self.entries:
            raise ValueError(f"fork source manifest missing required artifact: {name}")
        path = self.root / name
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError(f"fork source artifact is not a regular non-symlink file: {name}")
        return path, self.entries[name]

    @staticmethod
    def _verify(row: dict[str, Any], size: int, digest: str) -> None:
        if (row["bytes"], row["sha256"]) != (size, digest):
            raise ValueError(f"fork source artifact integrity mismatch: {row['path']}")

    def read(self, name: str) -> bytes:
        path, row = self._entry(name)
        data = read_regular_file_bytes(path)
        self._verify(row, len(data), sha256_bytes(data))
        return data

    def copy(self, name: str, destination: Path) -> None:
        path, row = self._entry(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        # Copy and authenticate in a single source pass; no 243 MB optimizer
        # allocation, shared inode, or network-volume second checksum pass.
        with path.open("rb") as source, destination.open("xb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
                digest.update(chunk)
            self._verify(row, target.tell(), digest.hexdigest())


def stage_objective_fork(*, project_root: Path, run_dir: Path, config: TrainingConfig) -> Path:
    """Stage just the resumable payload; parent history/MLflow never become branch outputs."""
    fork = config.checkpoint.fork_from_checkpoint
    if fork is None or config.checkpoint.resume_from_checkpoint is not None:
        raise ValueError("stage an objective fork only on a fresh branch")
    checkpoint = resolve_config_path(project_root, fork.path)
    if (
        checkpoint.name != f"checkpoint-{fork.global_step}"
        or checkpoint.parent.name != "checkpoints"
        or checkpoint.is_symlink()
        or checkpoint.parent.is_symlink()
    ):
        raise ValueError("fork source must name the declared checkpoint under checkpoints/")
    source_root = checkpoint.parent.parent.resolve(strict=True)
    run_dir = run_dir.resolve(strict=True)
    if run_dir.is_relative_to(source_root) or source_root.is_relative_to(run_dir):
        raise ValueError("fork cannot share or nest its output with the source run")
    origin = run_dir / "fork-origin"
    if origin.exists() or origin.is_symlink():
        raise FileExistsError(f"fork origin already exists: {origin}")
    parent = _VerifiedRun(source_root, fork.manifest_sha256)
    source_config = TrainingConfig.model_validate_json(parent.read("resolved-config.json"))
    if (
        source_config.run.run_id != parent.manifest["run_id"]
        or config.run.run_id == source_config.run.run_id
        or config.logging.mlflow.resume_run_id is not None
    ):
        raise ValueError("fork needs a distinct run identity and a fresh tracking run")
    if _comparable_config(source_config) != _comparable_config(config):
        raise ValueError("objective fork differs from its immutable parent training contract")
    if config.runtime.distributed_processes != 1 or config.checkpoint.save_only_model:
        raise ValueError("objective fork requires a full single-process checkpoint")
    if parent.read("prompt.txt") != read_regular_file_bytes(run_dir / "prompt.txt"):
        raise ValueError("objective fork prompt differs from its parent")
    old_data = _dataset_contract(json.loads(parent.read("dataset-report.json")))
    new_data = _dataset_contract(
        json.loads(read_regular_file_bytes(run_dir / "dataset-report.json"))
    )
    if (
        old_data != new_data
        or old_data["cache_identity"] != parent.manifest["dataset_cache_identity"]
    ):
        raise ValueError("objective fork dataset/tokenization differs from its parent")
    old_env = json.loads(parent.read("environment.json"))
    new_env = json.loads(read_regular_file_bytes(run_dir / "environment.json"))
    if any(old_env[key] != new_env[key] for key in ("model", "packages")):
        raise ValueError("objective fork model facts or package versions differ from its parent")
    # A single Trainer process can still see multiple CUDA devices. HF's
    # train_batch_size then exceeds per_device_train_batch_size, invalidating
    # the preserved optimizer grouping even though WORLD_SIZE remains one.
    if (
        source_config.optimization.per_device_train_batch_size
        != config.optimization.per_device_train_batch_size
        and any(
            env["hardware"]["world_size"] != 1 or len(env["hardware"]["devices"]) != 1
            for env in (old_env, new_env)
        )
    ):
        raise ValueError("changing fork microbatch requires exactly one visible GPU on both runs")
    eva = parent.read("eva-initialization.json") if config.peft.eva is not None else None
    prefix = f"checkpoints/{checkpoint.name}"
    adapter = config.peft.adapter_name
    if adapter in (".", "..") or Path(adapter).name != adapter:
        raise ValueError("objective fork requires a single-component adapter name")
    adapter_prefix = "" if adapter == "default" else f"{adapter}/"
    files = [
        f"{adapter_prefix}adapter_config.json",
        f"{adapter_prefix}adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
    ]
    if config.runtime.fp16:
        files.append("scaler.pt")
    state_key = f"{prefix}/trainer_state.json"
    state, had_evaluation = _neutral_trainer_state(parent.read(state_key), config, source_config)
    with TemporaryDirectory(prefix=".fork-staging-", dir=run_dir) as temporary:
        staged = Path(temporary) / "origin" / checkpoint.name
        for filename in files:
            parent.copy(f"{prefix}/{filename}", staged / filename)
        (staged / "trainer_state.json").write_bytes(state)
        if eva is not None:
            atomic_publish_bytes(run_dir / "eva-initialization.json", eva)
        atomic_publish_json(
            run_dir / "fork-provenance.json",
            {
                "source_run_id": source_config.run.run_id,
                "source_manifest_sha256": fork.manifest_sha256,
                "source_checkpoint": prefix,
                "global_step": fork.global_step,
                "epoch": fork.epoch,
                "had_evaluation": had_evaluation,
                "training_batches": {
                    "source_microbatch": source_config.optimization.per_device_train_batch_size,
                    "source_accumulation": source_config.optimization.gradient_accumulation_steps,
                    "branch_microbatch": config.optimization.per_device_train_batch_size,
                    "branch_accumulation": config.optimization.gradient_accumulation_steps,
                },
                "verified_resume_files": {
                    filename: parent.entries[f"{prefix}/{filename}"]["sha256"] for filename in files
                },
                "source_trainer_state_sha256": parent.entries[state_key]["sha256"],
                "branch_trainer_state_sha256": sha256_bytes(state),
                "reset": [
                    "best_metric",
                    "best_global_step",
                    "best_model_checkpoint",
                    "log_history",
                    "stateful_callbacks",
                ],
                # Both full reports are independently recorded. These key names make
                # differences in physical execution context explicit without rejecting
                # a different kernel/host or the intended objective implementation.
                "environment_differences": sorted(
                    k for k in old_env.keys() | new_env.keys() if old_env.get(k) != new_env.get(k)
                ),
            },
        )
        staged.parent.rename(origin)
    return origin / checkpoint.name
