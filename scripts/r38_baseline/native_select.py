"""Allocate a reproducible native subset and reserve, preserving source diversity."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.r38_baseline.native_dates import review as date_review
from scripts.r38_baseline.native_dates import supports as paired_dates
from scripts.r38_baseline.native_long import bag_review
from scripts.r38_baseline.native_projection import compact, task
from scripts.r38_baseline.native_render import digest, rows, write
from scripts.r38_baseline.native_review import disposition
from scripts.r38_baseline.native_rider import mass_precision_hold
from scripts.run_pillar1_validation_batch import _audit_r35_leaf_matches


def _rank(value: str, seed: str):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def allocate(entries, quota, seed):
    """Cover as many donor families as possible, then take one additional child per pass."""
    if quota < 0:
        raise ValueError("negative quota")
    families = defaultdict(list)
    for entry in entries:
        families[entry["sourceDocumentId"]].append(entry)
    order = []
    for parent, children in families.items():
        children.sort(key=lambda c: _rank(c["documentId"], seed))
        for index, row in enumerate(children):
            order.append((index, _rank(parent, seed), row["documentId"]))
    ordered = [key for _, _, key in sorted(order)]
    if len(ordered) != len(set(ordered)):
        raise ValueError("duplicate eligible document")
    return ordered[:quota], ordered[quota:]


def _identity(doc):
    return (
        doc["documentId"],
        doc["joinedRawTextSha256"],
        compact(doc["target"]["billOfLadingNumber"]),
    )


def adjudicate(record, diagnostics, placement_override=None):
    """Recheck the current observation, including paired dates that match elsewhere on page."""
    remaining, proofs = disposition(record, diagnostics)
    if mass_precision_hold(record):
        remaining.append(["qualification", "unrounded_rider_mass"])
    bag_hold = bag_review(record)
    if bag_hold:
        remaining.append(["qualification", bag_hold])
    # A legacy one-unit NF surface paired with a count of many is a
    # realism ambiguity. Preserve its accurate transcription on the review
    # side rather than inferring the multiple-unit code from the count.
    for goods in record["target"]["goodsItemDetails"]:
        for package in goods.get("numberAndTypeOfPackages", []):
            quantity = package.get("packageQuantity")
            if (
                quantity is not None
                and quantity > 1
                and "SINGLE_UNIT" in package.get("packageQualifiers", [])
            ):
                remaining.append(["qualification", "single_unit_with_multiple_items"])
                break
    if placement_override and placement_override["decision"] == "retain":
        answer = record["target"]["goodsItemDetails"][0]["splitGoodsPlacement"]
        refs = placement_override["regions"]
        if (
            len(answer) != 1
            or len(record["target"]["containerInformation"]) != 1
            or answer[0]["packageQuantity"] != placement_override["qty"]
            or placement_override["sourceDocumentId"] != record["sourceDocumentId"]
            or not refs
        ):
            raise ValueError("reviewed allocation changed")
        for ref in refs:
            page = record["pages"][ref["page"]]
            region = page["regions"][ref["region"]]
            if (
                page["index"] != ref["page"]
                or region["index"] != ref["region"]
                or hashlib.sha256(region["text"].encode()).hexdigest() != ref["textSha256"]
            ):
                raise ValueError("reviewed allocation reference changed")
        error = f"container_qty_row_mismatch:container[0]:qty={answer[0]['packageQuantity']}"
        if ["evidence", error] in remaining:
            remaining.remove(["evidence", error])
            proofs.append(
                {
                    "group": "evidence",
                    "issue": error,
                    "rule": "reviewed_singleton_total",
                    "regions": refs,
                }
            )
    if not remaining:
        missed = {item[0] for item in _audit_r35_leaf_matches(record)["missed"]}
        date_paths = {"issueDate", "shippedOnBoardDate"}
        if paired_dates(record):
            missed.update(date_paths)
        for leaf in sorted(missed):
            receipt = date_review(record, leaf) if leaf in date_paths else None
            if receipt:
                proofs.append({"group": "leaf", "issue": leaf, **receipt})
            else:
                remaining.append(["leaf", leaf])
    return remaining, proofs


def select(source: Path, output: Path, quota: int, seed: str, exclude: set[str]):
    metadata = json.loads((source / "manifest.json").read_bytes())
    output.mkdir(mode=0o700)
    summary = Counter()
    issues = Counter()
    family = Counter()
    records = []
    indexes = {}
    seen = set()
    audit = []
    paths = sorted((source / "readbacks").glob("*.jsonl"))
    if not metadata["families"] or set(metadata["families"]) != {p.stem for p in paths}:
        raise ValueError("projection family coverage changed")
    for path in paths:
        for expected in (path, source / "candidates" / path.name):
            if digest(expected) != metadata["files"][expected.relative_to(source).as_posix()]:
                raise ValueError("projection digest changed")
        indexed = {r["documentId"]: r for r in rows(source / "candidates" / path.name)}
        if metadata["families"][path.stem] != len(indexed):
            raise ValueError("incomplete projection")
        for trace in rows(path):
            summary["replayed"] += 1
            if "hold" in trace:
                issues[trace["hold"]] += 1
                audit.append(trace)
                continue
            doc = trace["documentId"]
            record = indexed.pop(doc)
            if trace["sourceDocumentId"] != path.stem or record["sourceDocumentId"] != path.stem:
                raise ValueError("projection provenance changed")
            if (
                hashlib.sha256(task().serialize_target(record["target"]).encode()).hexdigest()
                != trace["targetSha256"]
                or hashlib.sha256(record["joinedRawText"].encode()).hexdigest()
                != trace["joinedRawTextSha256"]
            ):
                raise ValueError("projection digest changed")
            remaining, proofs = adjudicate(
                record, trace["diagnostics"], trace.get("placementReview")
            )
            if trace["reflowConflicts"]:
                remaining.append(["qualification", "overlapping_filled_fields"])
            if doc in exclude:
                remaining.append(["exclusion", "explicit"])
            keys = set(enumerate(_identity(record)))
            if keys & seen:
                remaining.append(["exclusion", "duplicate"])
            trace.update(remaining=remaining, receipts=proofs)
            audit.append(trace)
            if remaining:
                issues.update(
                    {str(group) + ":" + str(reason).split(":")[0] for group, reason in remaining}
                )
                continue
            seen.update(keys)
            family[path.stem] += 1
            records.append(dict(documentId=doc, sourceDocumentId=path.stem))
            indexes[doc] = trace
        if indexed:
            raise ValueError("candidate missing a disposition")
    chosen, reserve = allocate(records, quota, seed)
    selected = set(chosen)
    for i, doc in enumerate(chosen + reserve):
        indexes[doc].update(order=i + 1, allocation="native" if doc in selected else "reserve")
    with (output / "decisions.jsonl").open("x") as out:
        for trace in audit:
            write(out, trace)
    with (
        (output / "pool.jsonl").open("x") as pool,
        (output / "native.jsonl").open("x") as native,
        (output / "reserve.jsonl").open("x") as spare,
    ):
        for path in paths:
            for record in rows(source / "candidates" / path.name):
                doc = record["documentId"]
                if doc not in indexes:
                    continue
                write(pool, record)
                write(native if doc in selected else spare, record)
    summary.update(
        accepted=len(records),
        native=len(chosen),
        reserve=len(reserve),
        families=len(family),
        shortfall=quota - len(chosen),
    )
    manifest = dict(
        summary=summary,
        issues=issues,
        families=family,
        seed=seed,
        quota=quota,
        exclusions=sorted(exclude),
        projection=digest(source / "manifest.json"),
        files={p.name: digest(p) for p in output.glob("*.jsonl")},
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quota", type=int, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument(
        "--exclude", type=Path, help="File containing one historical child ID per line"
    )
    ns = parser.parse_args()
    blocked = set(ns.exclude.read_text().splitlines()) if ns.exclude else set()
    print(select(ns.source, ns.output, ns.quota, ns.seed, blocked))


if __name__ == "__main__":
    main()
