"""RunPod config contract and pinned-Transformers full-state continuation controls."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_ocr.training.config import TrainingConfig, load_training_config
from document_ocr.training.fork_sampling import ForkSamplingMixin
from document_ocr.training.objectives import install_training_objective
from document_ocr.training.runtime import _cumulative_loss_callback, _fork_session_metrics_callback

CONFIGS = Path(__file__).resolve().parents[1] / "configs/training/deployment"


@pytest.mark.parametrize(
    ("arm", "epsilon", "gamma"), [("smooth001", 0.01, 0.0), ("mar1", 0.0, 1.0)]
)
def test_r31_arm_only_changes_intervention_and_publication(arm, epsilon, gamma):
    parent = load_training_config(CONFIGS / "r31_runpod_offline.yaml")
    child = load_training_config(CONFIGS / f"r31_e5_{arm}_runpod_offline.yaml")
    assert child.run.run_id == f"r31-r64-runpod-e5-{arm}-v1"
    assert child.run.output_dir == parent.run.output_dir
    assert (child.optimization.label_smoothing_factor, child.optimization.focal_gamma) == (
        epsilon,
        gamma,
    )
    assert child.checkpoint.metric_for_best_model == "extraction_composite_f1"
    fork = child.checkpoint.fork_from_checkpoint
    assert fork is not None and (fork.global_step, fork.epoch) == (1120, 5)
    assert Path(fork.path) == Path(
        parent.run.output_dir, parent.run.run_id, "checkpoints/checkpoint-1120"
    )
    assert child.checkpoint.resume_from_checkpoint is child.logging.mlflow.resume_run_id is None
    # All other experiment settings, including named adapter, data order and
    # precision, must match the frozen offline (not the local-machine) run.
    assert (
        child.model_copy(
            update={
                "run": parent.run,
                "optimization": child.optimization.model_copy(
                    update={
                        "focal_gamma": 0.0,
                        "label_smoothing_factor": 0.0,
                    }
                ),
                "checkpoint": child.checkpoint.model_copy(
                    update={
                        "metric_for_best_model": "field_value_f1",
                        "fork_from_checkpoint": None,
                    }
                ),
                "logging": child.logging.model_copy(
                    update={
                        "mlflow": child.logging.mlflow.model_copy(
                            update={"tags": parent.logging.mlflow.tags}
                        )
                    }
                ),
            }
        )
        == parent
    )
    raw = child.model_dump()
    raw["optimization"].update(focal_gamma=1.0, label_smoothing_factor=0.01)
    combined = TrainingConfig.model_validate(raw)
    assert (combined.optimization.focal_gamma, combined.optimization.label_smoothing_factor) == (1., .01)


def test_fork_loss_and_speed_do_not_credit_the_parent_steps():
    pytest.importorskip("torch")
    state = SimpleNamespace(
        global_step=12,
        log_history=[
            {"step": 10, "loss": 0.4},
            {"step": 12, "loss": 0.2},
        ],
    )
    logs = {"loss": 0.2}
    _cumulative_loss_callback(history_start_step=9).on_log(None, state, None, logs)
    assert logs["train_cumulative_loss"] == pytest.approx((0.4 + 2 * 0.2) / 3)
    callback = _fork_session_metrics_callback(7)
    args = SimpleNamespace(
        world_size=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        dataloader_drop_last=False,
    )
    callback.on_train_begin(args, SimpleNamespace(global_step=9), None)
    final = {"train_loss": 0.05, "train_runtime": 4.0}
    callback.on_log(args, state, None, final)
    assert final["train_loss"] == pytest.approx(0.2)
    assert final["train_steps_per_second"] == 0.75
    assert final["train_samples_per_second"] == 2.5


def test_native_and_forked_trajectories_on_grouped_persistent_loaders(tmp_path):
    """Uninterrupted CE is the oracle, including dropout, row order and partial-epoch saves."""
    torch = pytest.importorskip("torch")
    from test_training_best_checkpoint import _trainer, _weights

    name = "r31"
    data = [
        dict(input_ids=torch.tensor([2, 4 + i, 1]), labels=torch.tensor([7, 8 + i, 1]))
        for i in range(8)
    ]

    def make(path, arm=None, origin=None):
        trainer = _trainer(path, adapter=name, schedule_free=True)
        trainer.args.dataloader_num_workers = 1
        trainer.args.data_seed = 424
        trainer.args.dataloader_persistent_workers = True
        trainer.args.train_sampling_strategy = "group_by_length"
        trainer.args.gradient_accumulation_steps = 2
        trainer.args.max_steps = 12
        trainer.args.eval_steps = trainer.args.save_steps = 2
        trainer.train_dataset = trainer.eval_dataset = data
        base = trainer.model.get_base_model()
        for layer in base.modules():
            if hasattr(layer, "lora_dropout") and name in layer.lora_dropout:
                layer.lora_dropout[name] = torch.nn.Dropout(0.05)
        if origin is not None:
            trainer.__class__ = type("ForkTrainer", (ForkSamplingMixin, type(trainer)), {})
            trainer.configure_fork_sampling(origin, had_evaluation=True)
        install_training_objective(
            base,
            focal_gamma=1.0 if arm == "mar1" else 0.0,
            label_smoothing=0.01 if arm == "smooth001" else 0.0,
        )
        seen = []
        training_step = trainer.training_step

        def record(model, inputs, *args):
            seen.extend(inputs["input_ids"][:, 1].tolist())
            return training_step(model, inputs, *args)

        trainer.training_step = record
        trainer.train(resume_from_checkpoint=str(origin) if origin else None)
        return seen, trainer

    original = tmp_path / "original"
    all_rows, _ = make(original)
    origin = tmp_path / "fork-origin/checkpoint-4"
    shutil.copytree(original / "checkpoint-4", origin)
    # Applied here to the actual tiny HF state; archive/contract verification is
    # exercised separately by test_training_objective_fork.
    from document_ocr.training.objective_fork import _neutral_trainer_state

    cfg = load_training_config(CONFIGS / "r31_e5_mar1_runpod_offline.yaml")
    point = cfg.checkpoint.fork_from_checkpoint.model_copy(update={"global_step": 4, "epoch": 1.0})
    cfg = cfg.model_copy(
        update={"checkpoint": cfg.checkpoint.model_copy(update={"fork_from_checkpoint": point})}
    )
    state = origin / "trainer_state.json"
    parent_cfg = load_training_config(CONFIGS / "r31_runpod_offline.yaml")
    neutral, had_eval = _neutral_trainer_state(state.read_bytes(), cfg, parent_cfg)
    assert had_eval
    state.write_bytes(neutral)

    def path_weights(path):
        return _weights(path / "checkpoint-12", name)

    baseline = path_weights(original)
    for arm in ("ce", "smooth001", "mar1"):
        branch = tmp_path / arm
        rows, trainer = make(branch, arm, origin)
        assert rows == all_rows[8:]
        assert trainer.state.global_step == 12
        assert Path(trainer.state.best_model_checkpoint).parent == branch
        weights = path_weights(branch)
        assert all(torch.equal(baseline[k], weights[k]) for k in weights) == (arm == "ce")
        if arm == "mar1":
            interrupted = branch / "checkpoint-10"  # mid-epoch, 4 rows remain
            resumed = tmp_path / "resumed"
            end, _ = make(resumed, arm, interrupted)
            assert end == rows[-4:]
            resumed_weights = path_weights(resumed)
            assert all(torch.equal(t, resumed_weights[k]) for k, t in weights.items())
            plan = interrupted / "fork-epoch-order.json"
            broken = json.loads(plan.read_bytes())
            broken["indices"] = [0] * len(data)
            plan.write_text(json.dumps(broken))
            with pytest.raises(RuntimeError, match="invalid mid-epoch"):
                trainer.configure_fork_sampling(interrupted, had_evaluation=True)
