"""Release R32 only after all eight reviewed cohorts and the exact clipping audit."""

import json
import shutil
import tempfile
from collections import Counter
from itertools import batched
from pathlib import Path

from tokenizers import Tokenizer

from document_ocr.atomic import atomic_publish_json
from document_ocr.hashing import sha256_file
from document_ocr.spatial_inputs.page_budget import PageBudget
from document_ocr.spatial_inputs.prepare_page_view import prepare
from document_ocr.training.config import (
    DatasetFileConfig,
    DatasetSplitsConfig,
    load_training_config,
)
from document_ocr.training.tasks import (
    RelationExplicitTaskConstraints,
    canonical_json,
    get_training_task,
)
from scripts.synthesis.r32_cohort_gate import TOK
from scripts.synthesis.r32_native_batch import pin
from scripts.synthesis.r32_pilot import BASE, ROOT, WORK, read
from scripts.synthesis.r32_release_batch import QUOTAS, STORE, checked

STAGE = STORE.parent
DEST = BASE.with_name("mpci-bl-r32-paddle-centroids-v1")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def cuts(report):
    return {
        (r["id"], c["page"]): (
            c["first_removed_region"],
            c["removed_regions"],
            c["removed_positioned_text_sha256"],
        )
        for s in report["shards"]
        for r in s["affected"]
        for c in r["cuts"]
    }


def finalize():
    if DEST.exists():
        raise FileExistsError(DEST)
    tok = Tokenizer.from_file(str(TOK))
    budget = PageBudget(tok)
    full = STAGE / "full-unbounded"
    refs = []
    cohorts = Counter()
    parents = Counter()
    seen_new = set()
    val_ids = {
        json.loads(line)["sourceDocumentId"] for line in (STAGE / "base/validation.jsonl").open()
    }
    cat = read(WORK / "catalog.json")["templates"]
    panel = set(read(WORK / "panel-reservation.json")["selection"])
    taskref = STAGE / "base/task-constraints.json"
    contract = RelationExplicitTaskConstraints.model_validate_json(taskref.read_bytes())
    task = get_training_task(contract.task).bind_constraints(contract)
    limits = {}
    counts = Counter()
    seen = set()
    all_coverage = {}
    parenthash = {}
    base_manifest = read(STAGE / "base/stage.json")
    for fname, digest in base_manifest["decoderContract"].items():
        require(sha256_file(STAGE / "base" / fname) == digest, "decoder contract pin: " + fname)
    require(
        base_manifest["parentManifestSha256"] == sha256_file(BASE / "manifest.json"),
        "R31 parent pin",
    )
    with tempfile.TemporaryDirectory(dir=STAGE) as tmp:
        d = Path(tmp) / "shards"
        d.mkdir()
        for split in ("real-train", "validation"):
            require(
                sha256_file(STAGE / "base" / (split + ".jsonl"))
                == base_manifest["splits"][split]["sha256"],
                "changed inherited " + split,
            )
            shutil.copyfile(STAGE / "base" / (split + ".jsonl"), d / (split + ".jsonl"))
        s = d / "synthetic-train.jsonl"
        inherited = STAGE / "after-allocations/synthetic-train.jsonl"
        require(
            sha256_file(inherited)
            == read(STAGE / "after-allocations/stage.json")["syntheticSha256"],
            "refreshed shard pin",
        )
        with s.open("xb") as out, inherited.open("rb") as old:
            shutil.copyfileobj(old, out)
            for i, quota in enumerate(QUOTAS, 1):
                folder = STORE / f"batch-{i:02d}"
                f = folder / "certificate.json"
                c = read(f)
                require(c["counts"] == quota and c["batch"] == i, "batch quota")
                path = folder / "synthetic.jsonl"
                require(sha256_file(path) == c["shardSha256"], "batch bytes changed")
                refs.append(pin(f))
                cohorts.update(c["counts"])
                with path.open("rb") as records:
                    for row, line in zip(c["selected"], records, strict=True):
                        n = json.loads(line)
                        sid = n["sourceDocumentId"]
                        identity = n["documentId"]
                        require(
                            identity == row["id"]
                            and sid == row["parent"]
                            and identity not in seen_new,
                            "duplicate/mismatch in additions",
                        )
                        require(
                            sid in cat and sid not in val_ids, "validation or unadmitted parent"
                        )
                        if sid not in parenthash:
                            template = read(checked(cat[sid]["template"]))
                            parenthash[sid] = read(checked(template["source"]))["source"][
                                "source_sha256"
                            ]
                        require(parenthash[sid] not in panel, "panel source in training")
                        seen_new.add(identity)
                        parents[sid] += 1
                        out.write(line)
        require(
            len(seen_new) == 750
            and dict(cohorts)
            == {"boundary": 350, "inventory": 150, "allocation": 150, "mixed": 100},
            "new cohort balance",
        )
        distribution_file = WORK / "release-distribution.json"
        require(
            read(distribution_file)["batchHashes"] == [r["sha256"] for r in refs],
            "independent duplicate/distribution readback did not cover final certificates",
        )
        for split in ("real-train", "synthetic-train", "validation"):
            best = (0, "")
            summary = Counter()
            with (d / (split + ".jsonl")).open() as source:
                for group in batched(map(json.loads, source), 32):
                    strings = []
                    for r in group:
                        ident = r["documentId"]
                        require(ident not in seen, "split leakage or duplicate")
                        seen.add(ident)
                        t = r["target"]
                        task.canonicalize(t)
                        strings.append(canonical_json(t))
                        eq = t.get("containerInformation", [])
                        items = t.get("goodsItemDetails", [])
                        parties = t.get("parties", {})
                        summary.update(
                            {
                                "thermal": int(any("temperatureSetpoint" in e for e in eq)),
                                "dg": int(any(g.get("dangerousGoods") for g in items)),
                                "forwarding": int(bool(parties.get("forwardingAgent"))),
                                "transshipment": int(
                                    bool(t.get("route", {}).get("transshipmentPort"))
                                ),
                                "multiContainer": int(len(eq) > 1),
                                "unsealed": int(
                                    bool(eq) and all(not e.get("sealNumbers") for e in eq)
                                ),
                                "multiPackage": int(
                                    any(
                                        len(g.get("numberAndTypeOfPackages", [])) > 1 for g in items
                                    )
                                ),
                            }
                        )
                    for r, enc in zip(
                        group, tok.encode_batch_fast(strings, add_special_tokens=False), strict=True
                    ):
                        length = len(enc) + 1
                        require(
                            length + 1 <= 3329 and length <= 5500,
                            "decoder overflow: " + r["documentId"],
                        )
                        counts[split] += 1
                        best = max(best, (length, r["documentId"]))
            limits[split] = best
            all_coverage[split] = dict(summary)
        require(
            dict(counts) == {"real-train": 600, "synthetic-train": 10900, "validation": 60},
            "split count",
        )
        if full.exists():
            # A stopped final scan can leave a completed intermediate, never
            # an approved release. Rebuild all its bytes and compare before reusing.
            require(
                {f.name: sha256_file(f) for f in d.iterdir()}
                == {f.name: sha256_file(f) for f in full.iterdir()},
                "stale full assembly",
            )
        else:
            d.rename(full)
    config = load_training_config(
        ROOT / "configs/training/deployment/r31_e10_smooth001_local_offline.yaml"
    )

    def spec(split):
        return DatasetFileConfig(**pin(full / (split + ".jsonl")), records=counts[split])

    splits = DatasetSplitsConfig(
        train=[spec("synthetic-train"), spec("real-train")],
        validation=[spec("validation")],
        test=[],
    )
    config = config.model_copy(
        update={
            "task": contract.task,
            "dataset": config.dataset.model_copy(update={"splits": splits}),
        }
    )
    plan = STAGE / "final-page-review.json"
    if plan.exists():
        with tempfile.TemporaryDirectory(dir=STAGE) as tmp:
            digest = prepare(config, ROOT, budget, Path(tmp) / "review.json")
        require(sha256_file(plan) == digest, "stale final page review")
    else:
        digest = prepare(config, ROOT, budget, plan)
    require(
        cuts(read(plan)) == cuts(read(WORK / "base-page-review.json")),
        "final clipping differs from reviewed tails: adjudicate before publishing",
    )
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        d = Path(tmp) / "view"
        prepare(config, ROOT, budget, d, approved_plan_sha256=digest)
        view = read(d / "dataset-view.json")
        aggregate = {}
        for files in view["splits"].values():
            for ref in files:
                name = Path(ref["path"]).name
                require(sha256_file(d / name) == ref["sha256"], "view content mismatch")
                ref["path"] = str((DEST / name).relative_to(ROOT))
                aggregate[Path(name).stem] = {"path": ref["path"], "sha256": ref["sha256"]}
        # The new view was assembled under a temporary name; pin only final paths.
        (d / "dataset-view.json").write_text(json.dumps(view, indent=2, sort_keys=True) + "\n")
        for name in ("schema.json", "task-constraints.json"):
            shutil.copyfile(STAGE / "base" / name, d / name)
        summary = {
            "dataset": DEST.name,
            "stage": "complete",
            "parent": pin(BASE / "manifest.json"),
            "aggregateRecords": aggregate,
            "counts": dict(counts),
            "newCohorts": dict(cohorts),
            "batches": refs,
            "templateCatalog": pin(WORK / "catalog.json"),
            "refresh": pin(STAGE / "after-allocations/stage.json"),
            "baseProjection": pin(STAGE / "base/stage.json"),
            "distributionAudit": pin(distribution_file),
            "coverage": all_coverage,
            "newParents": dict(parents),
            "longestTargetsIncludingEOS": limits,
            "task": contract.task,
            "clippingReviewSha256": digest,
            "fields": view["fields"],
            "schema": {
                "path": str((DEST / "schema.json").relative_to(ROOT)),
                "sha256": sha256_file(d / "schema.json"),
            },
            "taskConstraints": {
                "path": str((DEST / "task-constraints.json").relative_to(ROOT)),
                "sha256": sha256_file(d / "task-constraints.json"),
            },
        }
        atomic_publish_json(d / "manifest.json", summary)
        d.rename(DEST)
    return summary


if __name__ == "__main__":
    print(finalize()["counts"])
