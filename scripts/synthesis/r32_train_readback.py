"""Load the published bounded view through the actual trainer, without starting a run."""

from itertools import batched

from tokenizers import Tokenizer

from document_ocr.atomic import atomic_publish_json
from document_ocr.training.config import TrainingConfig, load_training_config
from document_ocr.training.data import inspect_dataset
from document_ocr.training.prompting import load_prompt
from document_ocr.training.tasks import load_training_task
from scripts.synthesis.finalize_r32 import DEST
from scripts.synthesis.r32_cohort_gate import TOK
from scripts.synthesis.r32_native_batch import pin
from scripts.synthesis.r32_pilot import ROOT, WORK, read


def readback():
    manifest = read(DEST / "manifest.json")
    data = read(DEST / "dataset-view.json")
    raw = load_training_config(
        ROOT / "configs/training/deployment/r31_e10_smooth001_local_offline.yaml"
    ).model_dump()
    raw["task"], raw["task_constraints"] = manifest["task"], manifest["taskConstraints"]
    raw["dataset"].update(fields=data["fields"], splits=data["splits"])
    cfg = TrainingConfig.model_validate(raw)
    task = load_training_task(ROOT, cfg)
    docs, report = inspect_dataset(
        project_root=ROOT, config=cfg, prompt=load_prompt(ROOT, cfg.prompt, task), task=task
    )
    if report.split_records != {"train": 11500, "validation": 60, "test": 0}:
        raise ValueError("trainer did not load the intended records")
    tok = Tokenizer.from_file(str(TOK))
    lengths = {}
    for k, rows in docs.items():
        if not rows:
            continue
        largest = (0, "")
        for group in batched(rows, 24):
            enc = tok.encode_batch_fast([r.input_text for r in group], add_special_tokens=True)
            for r, v in zip(group, enc, strict=True):
                if len(v) > cfg.dataset.preprocessing.max_source_length:
                    raise ValueError("trainer input exceeds document limit")
                largest = max(largest, (len(v), r.document_id))
        lengths[k] = largest
    result = {
        "dataset": pin(DEST / "manifest.json"),
        "inspection": report.to_dict(),
        "longestTrainerInputs": lengths,
    }
    atomic_publish_json(WORK / "trainer-readback.json", result)
    print(report.split_records, lengths)


if __name__ == "__main__":
    readback()
