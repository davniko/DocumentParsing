"""Assemble replayed older allocation exchanges; preserve all other staged R31 bytes."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from document_ocr.atomic import atomic_publish_json
from document_ocr.hashing import canonical_json_sha256, sha256_file
from document_ocr.label_schemas.bill_of_lading_r32 import project_printed_target
from document_ocr.synthesis.paddle_templates import PaddleTemplateCatalog
from document_ocr.training.tasks import RelationExplicitTaskConstraints, get_training_task

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "artifacts/synthesis-campaigns/r32-20261128"
STAGE = ROOT / "data/curated/staging/mpci-bl-r32-paddle-centroids-v1"


def pin(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}


def read(path):
    return json.loads(path.read_bytes())


def audit():
    first = WORK / "allocation-v2"
    rows = read(first / "screen-160.json")
    sel = {r["id"]: r for r in rows if r["status"] == "replayed"}
    catalog = pin(WORK / "catalog.json")
    renderer = PaddleTemplateCatalog(ROOT, catalog)
    base = STAGE / "base"
    stage = read(base / "stage.json")
    src = base / "synthetic-train.jsonl"
    if sha256_file(src) != stage["splits"]["synthetic-train"]["sha256"]:
        raise ValueError("inherited base changed")
    task = get_training_task(stage["task"]).bind_constraints(
        RelationExplicitTaskConstraints.model_validate_json(
            (base / "task-constraints.json").read_bytes()
        )
    )
    output = STAGE / "after-allocations"
    if output.exists():
        raise FileExistsError(output)
    result = {}
    near = Counter()
    batches = []
    batch = []
    with TemporaryDirectory(dir=STAGE) as tmp:
        folder = Path(tmp) / "stage"
        folder.mkdir()
        dest = folder / src.name
        with src.open("rb") as orig, dest.open("xb") as out:
            for line in orig:
                row = json.loads(line)
                identity = row["documentId"]
                original = row
                if identity in sel:
                    packet = first / "candidates" / identity
                    rec = read(first / "replacements" / (identity + ".json"))
                    exchange = read(packet / "exchange.json")
                    before = row["target"]
                    expected = json.loads(json.dumps(before))
                    expected["goodsItemDetails"][0]["splitGoodsPlacement"] = exchange[
                        "orderedPlacement"
                    ]
                    if rec["target"] != expected or identity != rec["documentId"]:
                        raise ValueError("out-of-scope target change")
                    path = packet / "candidate.json"
                    word = packet / "wording.json"
                    w = read(word) if word.exists() else None
                    native = renderer.render(path, wording_receipt=w)
                    if project_printed_target(native["target"]) != expected or any(
                        native[k] != rec[k]
                        for k in ("pages", "bboxText", "joinedRawText", "positionedText")
                    ):
                        raise ValueError("independent replay differs")
                    native_path = packet / "native-reviewed.json"
                    atomic_publish_json(native_path, native)
                    rec["evidence"] = {
                        "candidate": pin(path),
                        "catalog": catalog,
                        "rendered": pin(native_path),
                        "wording": pin(word) if w else None,
                        "review": pin(packet / "exchange.json"),
                        "r31Evidence": row["evidence"],
                        "r32BeforeRecordSha256": canonical_json_sha256(row),
                    }
                    task.canonicalize(rec["target"])
                    positions = [
                        x["packageQuantity"]
                        for x in before["goodsItemDetails"][0]["splitGoodsPlacement"]
                    ]
                    new = [
                        x["packageQuantity"]
                        for x in expected["goodsItemDetails"][0]["splitGoodsPlacement"]
                    ]
                    if (
                        sorted(positions) != sorted(new)
                        or positions[0] != max(positions)
                        or new[0] != min(new)
                    ):
                        raise ValueError("remainder exchange did not change first maximum")
                    batch.append(
                        {
                            "documentId": identity,
                            "parent": rec["sourceDocumentId"],
                            "exchange": rec["evidence"]["review"],
                            "firstBefore": positions[0],
                            "firstAfter": new[0],
                            "afterRecordSha256": canonical_json_sha256(rec),
                        }
                    )
                    result[identity] = [len(positions), len(exchange["regionDiff"])]
                    row = rec
                    line = (
                        json.dumps(
                            row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                        ).encode()
                        + b"\n"
                    )
                    if len(batch) == 100:
                        batches.append(batch)
                        batch = []
                out.write(line)
                for name, r in (("before", original), ("after", row)):
                    a = r["target"].get("goodsItemDetails", [{}])[0].get("splitGoodsPlacement", [])
                    q = [x.get("packageQuantity") for x in a]
                    if (
                        len(q) > 1
                        and None not in q
                        and len(q) == len(r["target"].get("containerInformation", []))
                        and max(q) - min(q) == 1
                    ):
                        near[name + "NearEqual"] += 1
                        near[name + "FirstMax"] += q[0] == max(q)
        if batch:
            batches.append(batch)
        if set(result) != set(sel):
            raise ValueError("partial replacement assembly")
        # This dataset is explicitly not a release; real and validation are unchanged
        # and are referenced by their owned pins rather than duplicated without need.
        for i, b in enumerate(batches, 1):
            atomic_publish_json(folder / f"replacement-batch-{i}.json", b)
        receipt = {
            "status": "inherited-base-with-reviewed-replacements-not-final-release",
            "source": pin(src),
            "syntheticRecords": stage["splits"]["synthetic-train"]["records"],
            "syntheticSha256": sha256_file(dest),
            "baseStage": pin(base / "stage.json"),
            "catalog": catalog,
            "replacements": len(result),
            "parents": len({r["parent"] for r in sel.values()}),
            "nativeRegionsChanged": sum(v[1] for v in result.values()),
            "batches": [len(b) for b in batches],
            "nearEqual": dict(near),
            "failClosed": dict(Counter(v["reason"] for v in rows if v["status"] != "replayed")),
        }
        atomic_publish_json(folder / "stage.json", receipt)
        folder.rename(output)
    print(json.dumps(receipt))


if __name__ == "__main__":
    audit()
