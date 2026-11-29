"""Score immutable R31 generations against both contracts without repairing invalid output."""

import json
from collections import Counter

from document_ocr.atomic import atomic_publish_json
from document_ocr.label_schemas.bill_of_lading_r32 import decoder_hs
from document_ocr.training.metrics import structured_metrics
from document_ocr.training.tasks import (
    RelationExplicitTaskConstraints,
    canonical_json,
    get_training_task,
)
from scripts.synthesis.r32_native_batch import pin
from scripts.synthesis.r32_pilot import BASE, ROOT, WORK, read
from scripts.synthesis.r32_release_batch import STORE


def task(path):
    c = RelationExplicitTaskConstraints.model_validate_json(path.read_bytes())
    return get_training_task(c.task).bind_constraints(c)


def replay():
    run = ROOT / "artifacts/kie-training/r31-r64-local-e10-smooth001-v1"
    config = read(run / "resolved-config.json")
    old = task(ROOT / config["task_constraints"]["path"])
    new = task(STORE.parent / "base/task-constraints.json")
    oldrefs, newrefs = [
        {r["documentId"]: r["target"] for r in map(json.loads, f.open())}
        for f in (BASE / "validation.jsonl", STORE.parent / "base/validation.jsonl")
    ]
    if oldrefs.keys() != newrefs.keys():
        raise ValueError("validation membership changed")
    out = {}
    for step in [560, 1120, 1680, 2240]:
        (f,) = (run / "evaluations" / f"step-{step}").glob("*/predictions.jsonl")
        rows = list(map(json.loads, f.open()))
        ids = [r["document_id"] for r in rows]
        if set(ids) != newrefs.keys() or len(ids) != len(set(ids)):
            raise ValueError("incomplete validation predictions")
        pred = [r["generated_text"] for r in rows]
        counts = Counter()
        projected = []
        for raw in pred:
            try:
                obj = json.loads(raw)
            except ValueError:
                counts["malformedJSON"] += 1
                projected.append(raw)
                continue
            goods = obj.get("goodsItemDetails") if isinstance(obj, dict) else None
            for g in goods if isinstance(goods, list) else []:
                hs = g.get("hsCodes") if isinstance(g, dict) else None
                if not isinstance(hs, list):
                    continue
                for i, h in enumerate(hs):
                    try:
                        if not isinstance(h, str):
                            raise ValueError("not text")
                        normalized = decoder_hs(h)
                    except ValueError:
                        counts["invalidHSRetained"] += 1
                        continue
                    counts["HSChanged"] += h != normalized
                    hs[i] = normalized
            projected.append(canonical_json(obj))
        summary = {}
        for tag, preds, refs, adapter in (
            ("historical", pred, oldrefs, old),
            ("literalR32", pred, newrefs, new),
            ("projectedR32", projected, newrefs, new),
        ):
            metrics, _ = structured_metrics(
                preds, [canonical_json(refs[k]) for k in ids], adapter, case_sensitive=False
            )
            summary[tag] = {
                k: metrics[k]
                for k in (
                    "field_value_f1",
                    "category_value_f1",
                    "cargo_relation_f1",
                    "json_valid",
                    "schema_valid",
                )
            }
        out[str(step)] = {"predictions": pin(f), "counts": dict(counts), "scores": summary}
    atomic_publish_json(WORK / "historical-reference-replay.json", out)
    print(json.dumps(out["1680"]["scores"]))


if __name__ == "__main__":
    replay()
