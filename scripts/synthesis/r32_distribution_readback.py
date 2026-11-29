"""Read the signed additions and actual targets, independently of booking quotas."""

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from decimal import Decimal

from document_ocr.atomic import atomic_write_json
from document_ocr.hashing import sha256_file
from scripts.synthesis.r32_pilot import BASE, ROOT, WORK, read
from scripts.synthesis.r32_release_batch import STORE


def features(t):
    e = t.get("containerInformation", [])
    g = t.get("goodsItemDetails") or [{}]
    q = [x.get("packageQuantity") for x in g[0].get("splitGoodsPlacement", [])]
    seals = sum(bool(x.get("sealNumbers")) for x in e)
    size = len(e)
    complete = size > 1 and len(q) == size and None not in q
    p = t.get("parties", {})
    pack = [x for item in g for x in item.get("numberAndTypeOfPackages", [])]
    return {
        "documents": True,
        "multiContainer": size > 1,
        "eightPlus": size >= 8,
        "twentyPlus": size >= 20,
        "twentyPlusUnsealed": size >= 20 and not seals,
        "allUnsealed": bool(size) and not seals,
        "partlySealed": 0 < seals < size,
        "partialAllocation": size > 1 and 0 < sum(x is not None for x in q) < size,
        "noCountsAllMembers": size > 1 and len(q) == size and all(x is None for x in q),
        "completeMulti": complete,
        "equalComplete": complete and max(q) == min(q),
        "multiplePackageRows": len(pack) > 1,
        "mixedEquipment": len(
            {
                (x.get("sizeCategory"), x.get("typeCategory"))
                for x in e
                if x.get("sizeCategory") and x.get("typeCategory")
            }
        )
        > 1,
        "dg": any(x.get("dangerousGoods") for x in g),
        "thermal": any(x.get("temperatureSetpoint") is not None for x in e),
        "forwarding": bool(p.get("forwardingAgent")),
        "transshipment": bool(t.get("route", {}).get("transshipmentPort")),
        "handling": any(x.get("handlingInstructions") for x in g),
    }, q if complete and max(q) - min(q) == 1 else []


def parent_stats(counts):
    return {
        "parents": len(counts),
        "median": statistics.median(counts.values()),
        "largest": max(counts.values()),
        "topTenShare": sum(sorted(counts.values(), reverse=True)[:10]) / sum(counts.values()),
    }


def native_layout_groups(parents, catalog):
    groups = []
    mapping = {}
    # Same threshold and caption/position features as the independent reservation screen.
    # This clusters broad first-page form design, not a proven count of independent layouts.
    for sid in sorted(parents):
        t = read(ROOT / catalog[sid]["template"]["path"])
        page = read(ROOT / t["source"]["path"])["pages"][0]
        sig = set()
        for r in page["regions"]:
            text = r["text"].upper()
            if not re.search(
                "SHIPPER|CONSIGN|NOTIFY|DELIVERY|FREIGHT|VESSEL|LOADING|DISCHARGE|MARKS", text
            ):
                continue
            cap = re.sub("[^A-Z]+", " ", text).strip()
            if 3 <= len(cap) <= 85:
                sig.add(
                    (
                        cap,
                        round(10 * r["box"][0] / page["width"]),
                        round(10 * r["box"][1] / page["height"]),
                    )
                )
        if len(sig) < 4:
            mapping[sid] = None
            continue
        ix = next(
            (k for k, rep in enumerate(groups) if len(sig & rep) / len(sig | rep) >= 0.65), None
        )
        if ix is None:
            ix = len(groups)
            groups.append(sig)
        mapping[sid] = ix
    return mapping


def audit(final):
    certs = sorted(STORE.glob("batch-*/certificate.json"))
    if final and len(certs) != 8:
        raise ValueError("not all eight signed batches exist")
    parent = defaultdict(Counter)
    packages = defaultdict(Counter)
    role_docs = defaultdict(Counter)
    counts = defaultdict(Counter)
    near = defaultdict(lambda: defaultdict(Counter))
    features_by_cohort = defaultdict(Counter)
    shape = defaultdict(Counter)
    dirs = defaultdict(Counter)
    contrast = defaultdict(Counter)
    long_ids = Counter()
    parties = Counter()
    seen = defaultdict(set)
    old = BASE / "synthetic-train.jsonl"

    def tally(split, r):
        f, q = features(r["target"])
        t = r["target"]
        packages[split].update(
            {
                row["typeCategory"]
                for item in t.get("goodsItemDetails", [])
                for row in item.get("numberAndTypeOfPackages", [])
                if row.get("typeCategory")
            }
        )
        role_docs[split].update(k for k, v in t.get("parties", {}).items() if v)
        counts[split].update({k: int(bool(v)) for k, v in f.items()})
        parent[split][r["sourceDocumentId"]] += 1
        if q:
            for k in ("all", str(len(q))):
                n = near[split][k]
                n["documents"] += 1
                n["firstMax"] += q[0] == max(q)
                n["lastMax"] += q[-1] == max(q)
                n["expectedExchangeable"] += q.count(max(q)) / len(q)
        return f

    def dedup(r, fresh):
        vals = {
            "input": hashlib.sha256(r["positionedText"].encode()).hexdigest(),
            "target": hashlib.sha256(
                json.dumps(
                    r["target"], sort_keys=True, ensure_ascii=False, separators=(",", ":")
                ).encode()
            ).hexdigest(),
        }
        b = r["target"].get("billOfLadingNumber")
        if b:
            vals["billOfLadingNumber"] = b
        for k, v in vals.items():
            if fresh and v in seen[k]:
                raise ValueError(f"new duplicate {k} in {r['documentId']}")
            seen[k].add(v)

    for historical, path in [
        (True, old),
        (False, STORE.parent / "after-allocations/synthetic-train.jsonl"),
    ]:
        with path.open() as source:
            for r in map(json.loads, source):
                tally("R31Synthetic" if historical else "R32Synthetic", r)
                if not historical:
                    dedup(r, False)
    for split in ["real-train", "validation"]:
        with (STORE.parent / "base" / (split + ".jsonl")).open() as source:
            for r in map(json.loads, source):
                dedup(r, False)
                tally(split, r)
    for c in certs:
        cert = read(c)
        with (c.parent / "synthetic.jsonl").open() as source:
            for r, dec in zip(map(json.loads, source), cert["selected"], strict=True):
                if r["documentId"] != dec["id"]:
                    raise ValueError("certificate mismatch")
                dedup(r, True)
                f = tally("R32Synthetic", r)
                tally("new", r)
                co = dec["cohort"]
                shape[co][dec["shape"]] += 1
                dirs[co][dec["parent"]] += 1
                features_by_cohort[co].update({k: int(bool(v)) for k, v in f.items()})
                if dec.get("contrastWitness"):
                    x = dec["contrast"]
                    contrast[x["word"]][x["side"]] += 1
                    parties[x["role"]] += 1
                if dec["shape"] == "long-unsealed-rider":
                    long_ids[dec["equipment"]] += 1
    catalog = read(WORK / "catalog.json")["templates"]
    grouping = native_layout_groups(parent["new"], catalog)
    layouts = {
        k: {
            "captionPositionClusters": len({grouping[s] for s in v} - {None}),
            "insufficientCaptionParents": sum(grouping[s] is None for s in v),
            **parent_stats(v),
        }
        for k, v in dirs.items()
    }
    out = {
        "batches": len(certs),
        "batchHashes": [sha256_file(f) for f in certs],
        "coverage": counts,
        "nearEqual": near,
        "shapes": shape,
        "parentStats": {k: parent_stats(v) for k, v in parent.items()},
        "layoutProxy": layouts,
        "cohortFeatures": features_by_cohort,
        "packageCategoryDocumentCounts": packages,
        "partyRoleDocumentCounts": role_docs,
        "contrast": contrast,
        "contrastRoles": parties,
        "longUnsealed": long_ids,
    }
    if final:
        # Costs here are recorded provider charges, including rejected proposals. Native
        # overlays have a separate receipt from the ordinary synthesis call ledger.
        charges = {}
        for d in sorted(WORK.iterdir()):
            if not (d / "sampling/calls").is_dir():
                continue
            fs = list(d.glob("sampling/calls/*.json"))
            native = d / "native-wording/campaign.json"
            usd = Decimal(0)
            unpriced = 0
            retries = 0
            for f in fs:
                rec = read(f)
                price = rec.get("costUsd")
                if price is None:
                    unpriced += 1
                else:
                    usd += Decimal(str(price))
                retries += int(rec.get("outputRetries") or 0)
            native_usd = (
                Decimal(str(read(native)["allAttemptCostUsd"])) if native.exists() else Decimal(0)
            )
            charges[d.name] = {
                "providerReceipts": len(fs),
                "recordedUsd": str(usd + native_usd),
                "unpriced": unpriced,
                "schemaRetries": retries,
                "ordinaryWordingSeconds": read(d / "generation.json")["seconds"]
                if (d / "generation.json").exists()
                else None,
                "elapsedToEligibilitySeconds": round(
                    (d / "eligibility-v2.json").stat().st_mtime
                    - (d / "requested-config.json").stat().st_mtime,
                    1,
                )
                if (d / "eligibility-v2.json").exists()
                else None,
                "booked": len(read(d / "slot-assignments.json"))
                if (d / "slot-assignments.json").exists()
                else None,
                "nativePass": len(read(d / "eligibility-v2.json")["records"])
                if (d / "eligibility-v2.json").exists()
                else None,
            }
        out["charges"] = charges
        atomic_write_json(WORK / "release-distribution.json", out)
    print(json.dumps(out, ensure_ascii=False, default=dict))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--final", action="store_true")
    audit(a.parse_args().final)
