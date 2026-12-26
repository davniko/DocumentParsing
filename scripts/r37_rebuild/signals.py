"""Nonsemantic retrieval features for identifying possible repeated shipment content.

Only links for review are derived from OCR. No inferred field or label is exported.
Reference receipts stay local. Keep their source identifiers and actual page numbers
even when the previous corpus compiler assigned different ordinals.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

from PIL import Image

from document_ocr.atomic import atomic_publish_bytes
from scripts.r37_rebuild.local import LEDGER, REVIEW, ROOT, UNTAPPED, lines, verified
from scripts.r37_rebuild.pages import pixels, rows


def signature(result):
    fragments = {}
    texts = []
    scores = []
    markers = {}
    # Literal discovery flags only. Samples of cargo and tests of goods are
    # legitimate. No hit can classify a source as fabricated or label a field.
    terms = ("sandbox", "specimen", "test", "dummy", "demo", "sample", "simulation")
    for line in result["lines"]:
        text = line["text"].casefold()
        if not text.strip():
            continue
        scores.append(line["recognition_score"])
        texts.append(text)
        words = {"".join(word) for alpha, word in groupby(text, key=str.isalpha) if alpha}
        for term in terms:
            if term in words:
                markers.setdefault(term, []).append(line["index"])
        for alnum, chunk in groupby(text, key=str.isalnum):
            if not alnum:
                continue
            token = "".join(chunk)
            digits = sum(c.isdigit() for c in token)
            # Keep long literal spans for overlap analysis, never assigning an
            # identifier type. Six preserves shorter spans for sensitivity tests.
            if len(token) >= 6 and digits:
                key = hashlib.sha256(token.encode()).hexdigest()
                fragments.setdefault(key, [len(token), digits, []])[2].append(line["index"])
    normalized = "".join(c for t in texts for c in t if c.isalnum())
    return dict(
        nonblank=len(texts),
        markers=markers,
        median_score=statistics.median(scores) if scores else None,
        characters=len(normalized),
        fragments=fragments,
        text_sha256=hashlib.sha256(normalized.encode()).hexdigest() if normalized else None,
    )


def old_receipts():
    base = ROOT / "baseline"
    summary = json.loads((base / "summary.json").read_bytes())
    original = json.loads((ROOT / "local/inputs.json").read_bytes())
    docs = rows(ROOT / "local/manifest.jsonl")
    allowed = {r["sha256"]: r["cohort"] for r in docs if r["cohort"] not in REVIEW}
    files = verified(base / "manifest.jsonl", summary["checksums"]["manifest.jsonl"])
    bills = {r["sha256"]: r for r in map(json.loads, files.splitlines())}
    if {k: v["split"] for k, v in bills.items()} != {
        k: v for k, v in allowed.items() if v in {"train", "val"}
    }:
        raise ValueError("Archived and local split mismatch")
    # The archived receipts are verified by the independent baseline verifier.
    for split in ("train", "val"):
        with zipfile.ZipFile(base / f"pages-{split}.zip") as archive:
            for sha, row in bills.items():
                if row["split"] != split:
                    continue
                for obs in row["observations_by_page"]:
                    receipt = json.loads(archive.read(obs["receipt"]))
                    index = obs["original_index"]
                    if index != receipt["page_index"]:
                        raise ValueError("Incorrect archived OCR ordinal")
                    yield dict(
                        sha256=sha,
                        page_index=index,
                        raster_sha256=obs["raster_sha256"],
                        **signature(receipt["result"]),
                    )
    # The other reference cohorts have no entry in the processed baseline.
    lineage = json.loads(verified(UNTAPPED, original[UNTAPPED]))
    stage = {d["original_sha256"]: d["staged_sha256"] for d in lineage["documents"]}
    groups = LEDGER + "/ledger/groups.json"
    hashes = json.loads(verified(groups, original[groups]))["inputs"]
    by_staged = {stage.get(sha, sha): sha for sha in set(allowed) - set(bills)}
    for directory in (
        "filtered-bl-swb-max5-1918-ppocr6-v1",
        "untapped-bl-swb-v4-clipped5-ppocr6-v1",
    ):
        root = Path("artifacts/paddle-ocr") / directory
        manifest = str(root / "manifest.json")
        catalog = json.loads(verified(manifest, hashes[manifest]))
        for entry in catalog["artifacts"]:
            key = Path(entry["path"])
            if key.parts[0] != "pages":
                continue
            sid = key.parent.name.removeprefix("pdf_")
            if sid not in by_staged:
                continue
            record = json.loads(verified(root / key, entry["sha256"]))
            if (
                record["source_sha256"] != sid
                or record["page_index"] != int(key.stem) - 1
                or record["pipeline_fingerprint"] != catalog["pipeline_fingerprint"]
            ):
                raise ValueError("Wrong OCR lineage for control")
            yield dict(
                sha256=by_staged[sid],
                page_index=record["page_index"],
                raster_sha256=record["result"]["coordinate_image_sha256"],
                **signature(record["result"]),
            )


def candidate(entry):
    data = json.loads(verified(entry["path"], entry["page_sha256"]))
    fields = (
        "sha256",
        "page_index",
        "source_path",
        "cohort",
        "raster_sha256",
        "pipeline_fingerprint",
        "native_sha256",
    )
    if any(entry[k] != data[k] for k in fields):
        raise ValueError("OCR index identity mismatch")
    result = data["result"]
    with Image.open(io.BytesIO(verified(data["raster_path"], entry["raster_sha256"]))) as im:
        if im.size != (result["width"], result["height"]):
            raise ValueError("OCR coordinate mismatch")
        return dict(
            sha256=data["sha256"],
            page_index=data["page_index"],
            width=im.width,
            height=im.height,
            pixel_sha256=pixels(im.convert("RGB")),
            raster_sha256=entry["raster_sha256"],
            **signature(result),
        )


def run(source, workers):
    if source == "reference":
        output = list(old_receipts())
        expected = {
            r["sha256"] for r in rows(ROOT / "local/manifest.jsonl") if r["cohort"] not in REVIEW
        }
        if expected != {r["sha256"] for r in output if r["page_index"] == 0}:
            raise ValueError("Missing or unexpected OCR reference covers")
    else:
        inputs = rows(ROOT / "observations/manifest.jsonl")
        with ProcessPoolExecutor(workers) as pool:
            output = list(pool.map(candidate, inputs, chunksize=4))
        expected = {
            (r["sha256"], i)
            for pool_name in ("local", "upstream")
            for r in rows(ROOT / pool_name / "manifest.jsonl")
            if r["cohort"] in REVIEW
            for i in range(r["pages"])
        }
        if expected != {(r["sha256"], r["page_index"]) for r in output}:
            raise ValueError("OCR coverage mismatch")
    output.sort(key=lambda r: (r["sha256"], r["page_index"]))
    if len(output) != len({(r["sha256"], r["page_index"]) for r in output}):
        raise ValueError("Repeated OCR address")
    atomic_publish_bytes(ROOT / "signals" / (source + ".jsonl"), lines(output))
    print(source, len(output))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("reference", "candidates"))
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    run(args.source, args.workers)
