"""Stage donor-free R32 pilot candidates. Sampling never publishes training records."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from pathlib import Path

from document_ocr.atomic import atomic_publish_json, atomic_write_json
from document_ocr.hashing import sha256_file
from document_ocr.synthesis.curated_campaign import create_campaign
from document_ocr.synthesis.independent_preparation import inventory_sources, prepare_campaign

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "artifacts/synthesis-campaigns/r32-20261128"
BASE = ROOT / "data/curated/mpci-bl-r31-paddle-centroids-v1"


def read(path):
    return json.loads(path.read_bytes())


def plan():
    cat = read(ROOT / read(BASE / "manifest.json")["templateCatalog"]["path"])["templates"]
    readiness = read(WORK / "readiness.json")
    cfg = read(ROOT / "configs/synthesis/mpci_bl_curated_v7_paddle.json")
    known = defaultdict(Counter)
    for line in (BASE / "synthetic-train.jsonl").open():
        r = json.loads(line)
        if r["sourceDocumentId"] not in cat:
            continue
        t = r["target"]
        g = t.get("goodsItemDetails", [{}])[0]
        equipment = t.get("containerInformation", [])
        loads = g.get("splitGoodsPlacement", [])
        ids = {x["equipmentIdentifier"] for x in equipment}
        counted = sum("packageQuantity" in x for x in loads)
        n = len(ids)
        if n != len(equipment):
            raise ValueError("duplicate inherited equipment ID")
        features = known[r["sourceDocumentId"]]
        features["records"] += 1
        features["maxEquipment"] = max(features["maxEquipment"], n)
        for k, yes in {
            "allSealsAbsent": n and all(not e.get("sealNumbers") for e in equipment),
            "explicitNoSeal": n and "NOSEAL" in r["joinedRawText"].upper(),
            "partialQuantity": n > 1 and 0 < counted < n,
            "noQuantity": n > 1 and counted == 0,
            "completeQuantity": n > 1 and counted == n,
            "multiRowMultiContainer": n > 1 and len(g.get("numberAndTypeOfPackages", [])) > 1,
            "thermal": any(e.get("temperatureSetpoint") for e in equipment),
            "dg": bool(g.get("dangerousGoods")),
        }.items():
            features[k] += int(bool(yes))
    for p in sorted(
        (ROOT / "artifacts/synthesis-campaigns/r31-boundaries-20261109").glob(
            "batch-*/native-review.json"
        )
    ):
        for r in read(p)["results"]:
            kinds = {o["kind"] for b in r["boundaries"] for o in b.get("occurrences", [])}
            for kind in kinds:
                known[r["source"]]["boundary_" + kind] += 1
    reviewed_source = {}
    for line in (BASE / "real-train.jsonl").open():
        r = json.loads(line)
        reviewed_source[r["sourceDocumentId"]] = r["target"]
    for sid in cfg["source_ids"]:
        t = read(ROOT / cfg["source_contracts"] / sid / "target.json")["documentPatch"]
        d = known[sid]
        e = t.get("containerInformation", [])
        d["samplingEquipment"] = len(e)
        d["incompleteSamplingEquipment"] = sum(
            not x.get("sizeCategory") or not x.get("typeCategory") for x in e
        )
        if sid in reviewed_source:
            eq = reviewed_source[sid].get("containerInformation", [])
            d["realEquipment"] = len(eq)
            d["realUnsealed"] = sum(not x.get("sealNumbers") for x in eq)
    matrix = {
        s: {
            "prior": dict(known[s]),
            "family": cfg["capabilities"][s]["family"],
            "prerequisite": readiness["inventory"][s]["status"],
        }
        for s in sorted(cat)
    }
    atomic_publish_json(WORK / "capability-matrix.json", matrix)
    eligible = [
        s
        for s, d in matrix.items()
        if d["prerequisite"] == "ready_source"
        and d["prior"].get("incompleteSamplingEquipment", 0) == 0
    ]
    used = Counter()
    assignments = []

    def choose(cohort, shape, number, predicate):
        choices = [s for s in eligible if predicate(known[s])]
        if not choices:
            raise ValueError(f"no eligible parents: {cohort}/{shape}")
        for _ in range(number):
            sid = min(choices, key=lambda s: (used[s], known[s]["records"], s))
            used[sid] += 1
            assignments.append(
                {"source": sid, "variant": used[sid], "cohort": cohort, "shape": shape}
            )

    choose("boundary", "continuation", 20, lambda d: d["boundary_continuation_shared"] > 0)
    choose(
        "boundary",
        "shared",
        14,
        lambda d: any(v for k, v in d.items() if k.startswith("boundary_") and "shared" in k),
    )
    choose("boundary", "clear", 6, lambda d: d["boundary_separate"] > 0)
    choose(
        "inventory",
        "short-unsealed",
        8,
        lambda d: d["allSealsAbsent"] and 0 < d["samplingEquipment"] <= 5,
    )
    choose(
        "inventory",
        "longer-sealed-control",
        12,
        lambda d: d["samplingEquipment"] >= 8 and not d["allSealsAbsent"],
    )
    choose(
        "allocation", "partial", 8, lambda d: d["partialQuantity"] and d["samplingEquipment"] > 1
    )
    choose(
        "allocation", "membership-only", 8, lambda d: d["noQuantity"] and d["samplingEquipment"] > 1
    )
    choose(
        "allocation", "complete", 9, lambda d: d["completeQuantity"] and d["samplingEquipment"] > 1
    )
    choose(
        "mixed",
        "public-groups",
        11,
        lambda d: d["multiRowMultiContainer"] and d["samplingEquipment"] > 1,
    )
    choose(
        "mixed",
        "single-group-control",
        4,
        lambda d: d["completeQuantity"] and d["samplingEquipment"] > 1,
    )
    directory = WORK / "pilot"
    directory.mkdir(exist_ok=True)
    source_ids = sorted(used)
    cfg.update(
        seed=2026112801,
        source_ids=source_ids,
        variants_per_source=max(used.values()),
        template_sampling={"samples": len(assignments), "source_counts": dict(used)},
        capabilities={s: cfg["capabilities"][s] for s in source_ids},
        concurrency=8,
        output=str((directory / "sampling").relative_to(ROOT)),
    )
    singles = {
        s for s, seq in cfg["declared_packages"]["source_group_counts"].items() if set(seq) == {1}
    }
    cfg["declared_packages"]["source_group_counts"] = {
        s: [2 if a["shape"] == "public-groups" else 1 for a in assignments if a["source"] == s]
        for s in source_ids
    }
    if any(
        max(cfg["declared_packages"]["source_group_counts"][s]) > 1
        for s in singles & set(source_ids)
    ):
        raise ValueError("single-row restriction")
    atomic_publish_json(directory / "slot-assignments.json", assignments)
    atomic_publish_json(directory / "requested-config.json", cfg)
    print(dict(Counter(a["cohort"] for a in assignments)), len(used))


async def generate(directory=None):
    directory = directory or WORK / "pilot"
    reservation = read(WORK / "panel-reservation.json")
    cfg = read(directory / "requested-config.json")
    if (
        set(cfg["source_ids"]) - set(read(WORK / "capability-matrix.json"))
        or not reservation["selection"]
    ):
        raise ValueError("pilot must use admitted parents and have an independent reservation")
    ready = inventory_sources(ROOT, cfg)
    if ready["readySlots"] != len(read(directory / "slot-assignments.json")):
        raise ValueError("pilot planning count/prerequisite mismatch")
    prep_path = directory / "preparation.json"
    if not prep_path.exists():
        prepared = await prepare_campaign(ROOT, cfg, **cfg["independent_preparation"])
        atomic_publish_json(prep_path, prepared)
    else:
        prepared = read(prep_path)
    if not prepared["preparedConfig"]:
        raise ValueError("no eligible physical plans")
    ref = prepared["preparedConfig"]
    if sha256_file(ROOT / ref["path"]) != ref["sha256"]:
        raise ValueError("prepared config hash mismatch")
    campaign = create_campaign(ROOT, read(ROOT / ref["path"]))
    generated = await campaign.generate_all()
    atomic_write_json(directory / "generation.json", generated)
    postal = await campaign.correct_postal_all()
    atomic_write_json(directory / "postal.json", postal)
    result = campaign.render_all()
    atomic_write_json(directory / "candidate-render.json", result)
    print("candidate render:", len(result["accepted"]), "errors:", len(result["errors"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "generate"])
    parser.add_argument("--directory", type=Path)
    a = parser.parse_args()
    if a.action == "plan":
        plan()
    else:
        asyncio.run(generate(a.directory))
