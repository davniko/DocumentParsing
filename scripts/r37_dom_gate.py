"""Read pinned private DOM receipts and veto incomplete or clipped ordinary bills.

A passed geometric check only establishes the absence of the measured vetoes.
Transforms and masks still require separate review for confident ink ownership.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from document_ocr.hashing import canonical_json_sha256, sha256_bytes
from scripts.r37_dom_evidence import _ink

type Data = dict[str, Any]
_CLIP = {"clipped_x", "clipped_y", "no_area", "hidden", "outside_page", "cross_page"}


def read_verified(
    root: Path, summary_sha256: str, *, capture_code_sha256: str | None = None
) -> Iterator[Data]:
    """Require a separately pinned summary and its exact script and ordered receipt bytes."""
    summary_bytes = (root / "summary.json").read_bytes()
    if sha256_bytes(summary_bytes) != summary_sha256:
        raise ValueError("Unexpected DOM summary")
    summary = json.loads(summary_bytes)
    # The immutable summary pins its own capture source and receipt digest.
    # A caller auditing an archived implementation can also pin it separately.
    if (
        summary["schema_version"] != 1
        or not re.fullmatch(r"[a-f0-9]{64}", summary["code_sha256"])
        or (capture_code_sha256 is not None and summary["code_sha256"] != capture_code_sha256)
    ):
        raise ValueError("Changed DOM capture implementation")
    totals = summary["totals"]
    seen: set[str] = set()
    pages = verified = 0
    # The 1 MiB project hashing block also avoids small reads of large
    # per-bill lines across a Windows-mounted workspace.
    with (root / "receipts.jsonl").open("rb", buffering=1 << 20) as stream:
        initial = hashlib.sha256()
        while chunk := stream.read(1 << 20):
            initial.update(chunk)
        if initial.hexdigest() != summary["receipt_sha256"]:
            raise ValueError("Unexpected DOM receipt digest")
        stream.seek(0)
        digest = hashlib.sha256()
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if row["schema_version"] != 1 or row["documentId"] in seen or not row["pages"]:
                raise ValueError("Invalid or repeated DOM receipt")
            seen.add(row["documentId"])
            pages += len(row["pages"])
            verified += sum(p["verified"] is True for p in row["pages"])
            yield row
    if (
        digest.hexdigest() != summary["receipt_sha256"]
        or not seen
        or len(seen) != totals["bills"]
        or pages != totals["pages"]
        or verified != totals["verified_pages"]
    ):
        raise ValueError("Changed or incomplete DOM batch")


def _flags(page: Data) -> set[str]:
    """Recompute geometry from the pinned parent chain, including nested clips."""
    flags: set[str] = set()
    elements = {e["id"]: e for e in page["containers"]}
    nodes = {n["id"]: n for n in page["nodes"]}
    if len(elements) != len(page["containers"]) or len(nodes) != len(page["nodes"]):
        raise ValueError("Duplicate DOM nodes")
    boxed: set[int] = set()
    for j, line in enumerate(page["lines"]):
        node = nodes[line["node"]]
        start, end = line["start"], line["end"]
        if (
            line["key"] != f"{page['index']}.{j}"
            or node["parent"] != line["parent"]
            or not 0 <= start < end <= len(node["text"])
            or node["text"][start:end] != line["text"]
        ):
            raise ValueError("Invalid DOM text span")
        boxed.add(line["node"])
        chain = []
        parent = line["parent"]
        while parent is not None:
            e = elements[parent]
            if e["parent"] is not None and e["parent"] >= parent:
                raise ValueError("Invalid DOM ancestry")
            chain.append(e)
            parent = e["parent"]
        if not chain or "page" not in chain[-1]["classes"]:
            raise ValueError("Missing DOM page root")
        visible, expected = _ink(line["box"], chain, page)
        if node["raw"] != node["text"]:
            expected.append("changed_surface")
        if expected != line["flags"] or visible != line["visible_box"]:
            raise ValueError("Changed DOM geometry")
        flags.update(_CLIP.intersection(expected))
    for i, node in nodes.items():
        if node["unboxed"] is not (i not in boxed):
            raise ValueError("Incomplete DOM text inventory")
        if node["unboxed"]:
            flags.add("unboxed")
    return flags


def require_no_clip(grade: Data, record: Data, dom: Data) -> list[str]:
    """Bind one inspect_batch result, raw batch_records row and pinned DOM receipt."""
    meta = record["html_meta"]
    if (
        dom["schema_version"] != 1
        or not dom["pages"]
        or dom["documentId"] != record["documentId"]
        or dom["documentId"] != grade["documentId"]
        or dom["generation_sha256"] != grade["generation_sha256"]
        or dom["capture_sha256"] != grade["capture_sha256"]
        or dom["record_sha256"] != canonical_json_sha256(record)
        or dom["structural_engine"] != meta["structural_engine"]
        or dom["jinja_template_id"] != meta["jinja_template_id"]
    ):
        raise ValueError("DOM receipt does not match the graded capture")
    veto: set[str] = set()
    for i, (page, raw, role) in enumerate(
        zip(dom["pages"], record["pages"], ["cover", *meta["continuation_archetypes"]], strict=True)
    ):
        if (
            page["index"] != i
            or raw["index"] != i
            or page["archetype"] != role
            or page["page_sha256"] != canonical_json_sha256(raw)
            or page["frame"]["raster_size"] != [raw["width"], raw["height"]]
            or page["raster_match"] is not (page["raster_sha256"] == page["replay_raster_sha256"])
            or any(type(page[k]) is not bool for k in ("fit_match", "frame_match"))
            or page["verified"]
            is not (page["raster_match"] and page["fit_match"] and page["frame_match"])
        ):
            raise ValueError("Invalid DOM page binding")
        if not page["verified"]:
            veto.add("unverified")
        veto.update(_flags(page))
    return ["dom:" + k for k in sorted(veto)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--capture-code-sha256")
    args = parser.parse_args()
    counts: Counter[str] = Counter()
    for row in read_verified(
        args.root, args.summary_sha256, capture_code_sha256=args.capture_code_sha256
    ):
        counts["bills"] += 1
        counts["unverified"] += any(not p["verified"] for p in row["pages"])
        counts.update({f for p in row["pages"] for f in _flags(p)})
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
