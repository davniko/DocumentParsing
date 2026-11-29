"""Copy the pinned aggregate release into R32 staging with a target-only HS projection."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from document_ocr.hashing import canonical_json_bytes, sha256_bytes, sha256_file
from document_ocr.label_schemas.bill_of_lading_r32 import project_printed_target
from document_ocr.training.tasks import RelationExplicitTaskConstraints, get_training_task

RELEASE = Path("data/curated/mpci-bl-r31-paddle-centroids-v1")
CONTRACT = Path("configs/training/production/contracts/mpci_bl_r30_paddle/task-constraints.json")
TASK = "bill_of_lading_extraction_r32_reduced_direct"


def stage(root: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((root / RELEASE / "manifest.json").read_bytes())
    old = RelationExplicitTaskConstraints.model_validate_json((root / CONTRACT).read_bytes())
    get_training_task(old.task).bind_constraints(old)
    task = get_training_task(TASK)
    schema = canonical_json_bytes(task.target_schema())
    contract = old.model_copy(
        update={
            "task": TASK,
            "targetSchemaSha256": sha256_bytes(schema),
            "basePromptSchemaSha256": task.base_prompt_schema_sha256(),
        }
    )
    task = task.bind_constraints(contract)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage_dir = Path(tmp) / "staged"
        stage_dir.mkdir()
        (stage_dir / "schema.json").write_bytes(schema + b"\n")
        (stage_dir / "task-constraints.json").write_bytes(
            canonical_json_bytes(contract.model_dump(mode="json")) + b"\n"
        )
        result = {}
        seen = set()
        with (stage_dir / "hs-receipts.jsonl").open("xb") as receipts:
            for split, ref in manifest["aggregateRecords"].items():
                count = changed = changed_codes = 0
                lengths = set()
                src = root / ref["path"]
                dst = stage_dir / src.name
                source_digest = hashlib.sha256()
                with src.open("rb") as original, dst.open("xb") as out:
                    for line in original:
                        source_digest.update(line)
                        row = json.loads(line)
                        identity = row["documentId"]
                        if identity in seen:
                            raise ValueError(f"duplicate document: {identity}")
                        seen.add(identity)
                        before = row["target"]
                        after = project_printed_target(before)
                        task.canonicalize(after)
                        count += 1
                        edits = []
                        for index, (a, b) in enumerate(
                            zip(
                                before.get("goodsItemDetails", []),
                                after.get("goodsItemDetails", []),
                                strict=True,
                            )
                        ):
                            old_codes, new_codes = a.get("hsCodes", []), b.get("hsCodes", [])
                            lengths.update(map(len, new_codes))
                            if old_codes != new_codes:
                                edits.append(
                                    {"goodsIndex": index, "before": old_codes, "after": new_codes}
                                )
                                changed_codes += sum(
                                    x != y for x, y in zip(old_codes, new_codes, strict=False)
                                ) + abs(len(old_codes) - len(new_codes))
                        if edits:
                            changed += 1
                            receipts.write(
                                canonical_json_bytes(
                                    {"split": split, "documentId": identity, "changes": edits}
                                )
                                + b"\n"
                            )
                            row["target"] = after
                            out.write(
                                json.dumps(
                                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                                ).encode()
                                + b"\n"
                            )
                        else:
                            out.write(line)
                if source_digest.hexdigest() != ref["sha256"]:
                    raise ValueError(f"R31 aggregate pin mismatch: {src}")
                result[split] = {
                    "source": ref,
                    "records": count,
                    "changedDocuments": changed,
                    "changedCodes": changed_codes,
                    "digitLengths": sorted(lengths),
                    "sha256": sha256_file(dst),
                }
        # Re-open both versions and compare whole records with exactly one allowed transformation.
        for item in result.values():
            src = root / item["source"]["path"]
            with src.open("rb") as original, (stage_dir / src.name).open("rb") as projected:
                for a, b in zip(original, projected, strict=True):
                    if a != b:
                        r = json.loads(a)
                        r["target"] = project_printed_target(r["target"])
                        if r != json.loads(b):
                            raise ValueError(f"non-HS readback difference: {r['documentId']}")
        info = {
            "status": "projected-base-only-not-a-training-release",
            "splits": result,
            "parentManifestSha256": sha256_file(root / RELEASE / "manifest.json"),
            "catalog": manifest["templateCatalog"],
            "task": TASK,
            "decoderContract": {
                f: sha256_file(stage_dir / f)
                for f in ["schema.json", "task-constraints.json", "hs-receipts.jsonl"]
            },
        }
        (stage_dir / "stage.json").write_bytes(canonical_json_bytes(info) + b"\n")
        stage_dir.rename(output)
        print(json.dumps(info))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    stage(args.root, args.output)
