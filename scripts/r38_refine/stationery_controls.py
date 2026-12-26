"""Independent, read-only negative checks after a stationery receipt is frozen.

Run python -m scripts.r38_refine.stationery_controls RECEIPT. No imported
labels are available during stationery construction. Only previously
published train-side identifier locations are used as controls. These are
counterexamples to naive static assignment, not a representative gold set.
"""

from __future__ import annotations

import argparse
import json

from scripts.r38_refine import stationery
from scripts.r38_supervision import native, store
from scripts.r38_supervision.store import address, check

HISTORY = "3fabf5b0d3961e8981e822e51c2e2e94a56bebabbc9d0ccb06b898995f324d78"
MARKS = frozenset(
    {
        "COPY",
        "DRAFT",
        "SURRENDERED",
        "ORIGINAL",
        "NON-NEGOTIABLE",
        "NON NEGOTIABLE",
        "COPY NON NEGOTIABLE",
        "COPY NON-NEGOTIABLE",
    }
)
DEFAULTS = frozenset(
    {
        "PREPAID",
        "COLLECT",
        "FREIGHT PREPAID",
        "FREIGHT COLLECT",
        "SAME AS CONSIGNEE",
        "AS PER CONSIGNEE",
        "SAME AS ABOVE",
        "AS ABOVE",
        "SAID TO CONTAIN",
        "SHIPPED ON BOARD",
        "CY/CY",
        "FCL/FCL",
        "CLEAN ON BOARD",
    }
)


def _identifiers(eligible):
    parent = store.ROOT / "history"
    m = json.loads(store.read_checked(parent / "summary.json", HISTORY))
    raw = store.read_checked(parent / "identifiers.jsonl", m["files"]["identifiers.jsonl"])
    # The table is a location ledger. Never open target snapshots or any
    # historical page. Skip validation rows even before decoding their metadata.
    for line in raw.splitlines():
        if b'"split":"train"' not in line or b'"corroborated_control":true' not in line:
            continue
        r = json.loads(line)
        check(
            r["split"] == "train"
            and r["corroborated_control"] is True
            and r["r27_same_path"] == "agrees"
            and r["status"] == "proposal"
            and r["training_approved"] is False,
            "Unbound historical control",
        )
        for occ in r["occurrences"]:
            for span in occ["spans"]:
                k = (r["sha256"], span["page_index"])
                if k in eligible:
                    check(
                        eligible[k]["split"] == "train" and eligible[k]["owner"] == occ["owner"],
                        "Wrong control owner",
                    )
                    yield k, span["native_idx"]


def _negative_sets(pages, db):
    controls = {
        "identifier": set(_identifiers(pages)),
        "copy_or_status": set(),
        "common_phrase": set(),
    }
    for k, p in pages.items():
        check(
            p["annotation_eligible"] is True
            and p["split"] in ("train", "expansion")
            and p["use"] == "bill"
            and not p["shipment_boundaries"],
            "Unexpected control scope",
        )
        if not p["lines"] or p["collision_signals"] or len(p["shipment_splits"]) != 1:
            continue
        lines = db.get(k)["ocr_lines"]
        for r in p["lines"]:
            if not (
                {"repeated_print", "repeated_caption_candidate"} & r["peer_group_counts"].keys()
            ):
                continue
            i = r["native_idx"]
            printed = " ".join(lines[i]["text"].upper().split())
            if printed in MARKS:
                controls["copy_or_status"].add((k, i))
            if printed in DEFAULTS:
                controls["common_phrase"].add((k, i))
    return controls


def compare(rows, negative_sets):
    observed = {(address(r), fact["native_idx"]) for r in rows for fact in r["facts"]}
    on_page = {k for k, _ in observed}
    result = {}
    for name, ids in negative_sets.items():
        result[name] = dict(
            locations=len(ids),
            shared_pages=len(on_page & {k for k, _ in ids}),
            collisions=len(ids & observed),
        )
    return result


def run(receipt):
    m = json.loads(store.read_checked(stationery.OUT / "summary.json", receipt))
    check(
        m["parents"]["invariance_membership"] == stationery.EVIDENCE
        and m["training_approved"] is m["caption_cleared"] is False,
        "Invalid stationery receipt",
    )
    rows = store.table(stationery.OUT, "pages.jsonl", m["files"])
    root = stationery.inv.OUT
    parent = json.loads(store.read_checked(root / "summary.json", stationery.EVIDENCE))
    pages = {address(r): r for r in store.table(root, "pages.jsonl", parent["files"])}
    check(
        len(rows) == len(pages)
        and all(
            address(r) == k and r["native_record_sha256"] == pages[k]["native_record_sha256"]
            for r, k in zip(rows, pages, strict=True)
        ),
        "Detached control scope",
    )
    result = compare(rows, _negative_sets(pages, native.NativeIndex()))
    check(all(d["locations"] > 0 for d in result.values()), "Empty negative challenge")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt")
    report = run(parser.parse_args().receipt)
    print(json.dumps(report, sort_keys=True))
    check(not any(d["collisions"] for d in report.values()), "Positive locations overlap controls")
