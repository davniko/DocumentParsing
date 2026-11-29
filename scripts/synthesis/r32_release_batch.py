"""Assemble one disjoint reviewed R32 increment; immutable receipt and replay hashes."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from document_ocr.atomic import atomic_publish_json
from document_ocr.hashing import canonical_json_sha256, sha256_file
from document_ocr.label_schemas.bill_of_lading_r32 import project_printed_target
from document_ocr.spatial_inputs.paddle import text_view_digests
from scripts.synthesis.r32_native_batch import pin
from scripts.synthesis.r32_pilot import ROOT, WORK, read

STORE = ROOT / "data/curated/staging/mpci-bl-r32-paddle-centroids-v1/additions"
QUOTAS = (
    {"boundary": 40, "inventory": 20, "allocation": 25, "mixed": 15},
    *({"boundary": 48, "inventory": 20, "allocation": 19, "mixed": 13} for _ in range(6)),
    {"boundary": 22, "inventory": 10, "allocation": 11, "mixed": 7},
)


def checked(ref):
    p = ROOT / ref["path"]
    if sha256_file(p) != ref["sha256"]:
        raise ValueError("changed reviewed artifact: " + str(p))
    return p


def reserve_shipment_number(bills, target, identity):
    if bill := target.get("billOfLadingNumber"):
        if bill in bills:
            raise ValueError("repeated synthetic bill number in " + identity)
        bills.add(bill)


def pin_candidate(directory, eligibility, record):
    wording = directory / "reviewed-wording" / (record["id"] + ".json")
    return dict(
        record, reviewedWording=pin(wording) if wording.exists() else None, gate=pin(eligibility)
    )


def select(number, dirs, excluded, riders=(), nested=()):
    if not 1 <= number <= len(QUOTAS):
        raise ValueError("unplanned batch")
    used = set()
    old_parents = Counter()
    for i in range(1, number):
        cert = read(STORE / f"batch-{i:02d}" / "certificate.json")
        used.update(r["id"] for r in cert["selected"])
        used.update(r["underlyingShipment"] for r in cert["selected"] if "underlyingShipment" in r)
        old_parents.update(r["parent"] for r in cert["selected"])
    pool = []
    for d in dirs:
        e = d / "eligibility-v2.json"
        for r in read(e)["records"]:
            if r["id"] in used or any(r["id"].endswith(k) for k in excluded) or r["screen"]:
                continue
            if any(r["id"].endswith(k) for k in nested):
                if r["publicGroups"] != 1 or r["privatePackingRelation"] not in {
                    "SUPPORTS",
                    "CONTAINS",
                    "ON_SUPPORT",
                }:
                    raise ValueError("no private packing evidence for secondary assignment")
                r = dict(r, cohort="mixed", shape="nested-control")
            if r["cohort"] == "boundary" and not r.get("contrastWitness"):
                kinds = {o["kind"] for o in r["observedBoundaries"]}
                r = dict(
                    r,
                    shape=(
                        "continuation"
                        if "continuation_shared" in kinds
                        else "shared"
                        if "whole_name_shared" in kinds
                        else "clear"
                    ),
                )
            pool.append(pin_candidate(d, e, r))
    for d in riders:
        ref = read(d / "readback.json")
        n = read(checked(ref["record"]))
        ledger = read(checked(ref["ledger"]))
        underlying = ledger.get("underlyingShipment")
        if underlying in used:
            continue
        if underlying:
            pool = [p for p in pool if p["id"] != underlying]
            if any(p.get("underlyingShipment") == underlying for p in pool):
                raise ValueError("two rider variants from one underlying shipment")
        if n["documentId"] in used:
            continue
        pool.append(
            {
                "cohort": "inventory",
                "shape": "long-unsealed-rider",
                "parent": n["sourceDocumentId"],
                "id": n["documentId"],
                "rendered": ref["record"],
                "gate": pin(d / "readback.json"),
                "ledger": ref["ledger"],
                **({"underlyingShipment": underlying} if underlying else {}),
                "equipment": ref["rowsRead"],
                "sealed": 0,
                "quantified": ref["rowsRead"],
                "publicGroups": 1,
                "targetTokensIncludingEOS": ref["targetTokensIncludingEOS"],
                "positionedTokens": ref["positionedTokens"],
            }
        )
    if len({r["id"] for r in pool}) != len(pool):
        raise ValueError("duplicate candidate across batches")
    out = []
    parents = Counter()
    modes = Counter()
    for cohort, count in QUOTAS[number - 1].items():
        eligible = [v for v in pool if v["cohort"] == cohort]
        if len(eligible) < count:
            raise ValueError(f"{cohort}: {len(eligible)} eligible, {count} needed")
        for _ in range(count):

            def score(v, cohort=cohort):
                mode = v["shape"]
                suffix = v.get("contrast", {}).get("word", "")
                # Honor the rare proven modes and retain explicit control shapes.
                priority = (
                    0
                    if mode == "long-unsealed-rider"
                    or (v.get("contrastWitness") and not modes[mode, suffix, v["contrast"]["side"]])
                    else 1
                )
                return (
                    priority,
                    modes[cohort, mode],
                    parents[v["parent"]],
                    old_parents[v["parent"]],
                    v["id"],
                )

            r = min(eligible, key=score)
            eligible.remove(r)
            out.append(r)
            parents[r["parent"]] += 1
            modes[cohort, r["shape"]] += 1
            if r.get("contrastWitness"):
                modes[r["shape"], r["contrast"]["word"], r["contrast"]["side"]] += 1
    return out


def publish(number, rows):
    expected = QUOTAS[number - 1]
    by_cohort = Counter(r["cohort"] for r in rows)
    if by_cohort != expected:
        raise ValueError("wrong batch composition")
    destination = STORE / f"batch-{number:02d}"
    if destination.exists():
        raise FileExistsError(destination)
    STORE.mkdir(parents=True, exist_ok=True)
    # Short, source-shaped B/L serials can collide even with different random
    # seeds. Reserve nonempty numbers across *all* already staged new shipments.
    bills = set()
    for shard in sorted(STORE.glob("batch-*/synthetic.jsonl")):
        with shard.open() as source:
            for previous in map(json.loads, source):
                reserve_shipment_number(bills, previous["target"], previous["documentId"])
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        stage = Path(tmp) / "batch"
        stage.mkdir()
        f = stage / "synthetic.jsonl"
        with f.open("xb") as out:
            for r in rows:
                n = read(checked(r["rendered"]))
                for k in ("candidate", "reviewedWording", "gate", "ledger"):
                    if r.get(k):
                        checked(r[k])
                if (n["documentId"], n["sourceDocumentId"]) != (r["id"], r["parent"]):
                    raise ValueError("identity mismatch")
                reserve_shipment_number(bills, n["target"], r["id"])
                item = {
                    k: n[k]
                    for k in (
                        "documentId",
                        "sourceDocumentId",
                        "target",
                        "pages",
                        "joinedRawText",
                        "positionedText",
                        "bboxText",
                    )
                }
                item["target"] = project_printed_target(item["target"])
                item.update(text_view_digests(item))
                item["evidence"] = {
                    k: r[k]
                    for k in ("candidate", "rendered", "reviewedWording", "gate", "ledger")
                    if r.get(k)
                }
                item["evidence"]["catalog"] = pin(WORK / "catalog.json")
                item["evidence"]["r32PrimaryCohort"] = r["cohort"]
                out.write(
                    json.dumps(
                        item, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    ).encode()
                    + b"\n"
                )
        receipt = {
            "batch": number,
            "stage": "reviewed additions, not a full dataset release",
            "counts": dict(by_cohort),
            "parents": len({r["parent"] for r in rows}),
            "shardSha256": sha256_file(f),
            "selected": rows,
        }
        atomic_publish_json(stage / "certificate.json", receipt)
        stage.rename(destination)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("number", type=int)
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--rider", action="append", type=Path, default=[])
    p.add_argument("--nested", nargs="*", default=[])
    p.add_argument("--approve-digest")
    a = p.parse_args()
    rows = select(a.number, a.dirs, a.exclude, a.rider, a.nested)
    digest = canonical_json_sha256(rows)
    if a.approve_digest:
        if digest != a.approve_digest:
            raise ValueError("selected set changed after review")
        print(publish(a.number, rows)["counts"])
    else:
        print("selection", digest, dict(Counter((r["cohort"] + "/" + r["shape"]) for r in rows)))
