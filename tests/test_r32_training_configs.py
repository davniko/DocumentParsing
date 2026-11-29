"""Keep the two local runs matched and pinned to the released bounded input."""

import json
from math import ceil
from pathlib import Path

from document_ocr.hashing import sha256_file
from document_ocr.training.config import load_training_config
from document_ocr.training.tasks import load_training_task

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/training/deployment"
RELEASE = ROOT / "data/curated/mpci-bl-r32-paddle-centroids-v1"


def test_r32_local_arms():
    main, focal = [
        load_training_config(CONFIGS / f"r32_e10_{arm}_local_offline.yaml")
        for arm in ("smooth001", "mar1_smooth001")
    ]
    prior = load_training_config(CONFIGS / "r31_e10_smooth001_local_offline.yaml")
    assert main.run.run_id != focal.run.run_id
    values = main.model_dump()
    values["optimization"]["focal_gamma"] = 1.0
    values["run"]["run_id"] = focal.run.run_id
    values["logging"]["mlflow"]["tags"]["training_objective"] = (
        "focal-gold-gamma1-plus-uniform-smoothing-0.01"
    )
    assert focal.model_dump() == values
    assert (main.optimization.label_smoothing_factor, main.optimization.focal_gamma) == (0.01, 0.0)
    assert main.checkpoint.fork_from_checkpoint is main.checkpoint.resume_from_checkpoint is None
    assert main.logging.mlflow.resume_run_id is None
    assert main.peft.rank == 64 and main.peft.init_lora_weights == "eva"
    assert main.model == prior.model and main.runtime == prior.runtime
    assert main.evaluation == prior.evaluation.model_copy(update={"steps": 600})
    assert main.checkpoint == prior.checkpoint.model_copy(update={"steps": 600})
    assert main.checkpoint.metric_for_best_model == "extraction_composite_f1"
    assert main.dataset.preprocessing == prior.dataset.preprocessing
    assert main.optimization == prior.optimization.model_copy(
        update={
            "schedule_free_adamw": prior.optimization.schedule_free_adamw.model_copy(
                update={"warmup_steps": 120}
            ),
        }
    )
    view = json.loads((RELEASE / "dataset-view.json").read_bytes())
    assert main.dataset.fields.model_dump() == view["fields"]
    assert main.dataset.splits.model_dump(mode="json") == view["splits"]
    assert main.logging.mlflow.tags["dataset_manifest_sha256"] == sha256_file(
        RELEASE / "manifest.json"
    )
    assert load_training_task(ROOT, main).name == "bill_of_lading_extraction_r32_reduced_direct"
    n = sum(s.records for s in main.dataset.splits.train)
    batch = (
        main.optimization.per_device_train_batch_size
        * main.optimization.gradient_accumulation_steps
    )
    assert n == 11500 and batch == 48
    per_epoch = ceil(n / batch)
    assert main.checkpoint.steps == per_epoch * 2.5
    assert per_epoch * main.optimization.num_train_epochs == 2400
