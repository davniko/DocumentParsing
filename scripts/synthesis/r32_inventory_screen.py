"""Screen the wider Paddle pool without mistaking missing captions for absent seals."""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as parquet

from document_ocr.synthesis.generators import iso6346_check_digit


def inventory(root: Path) -> dict:
    pool = root / "artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1"
    release = root / "data/curated/mpci-bl-r31-paddle-centroids-v1/manifest.json"
    manifest = json.loads(release.read_bytes())

    def pinned(ref):
        path = root / ref["path"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != ref["sha256"]:
                raise ValueError(f"pin mismatch: {path}")
        return path

    for ref in manifest["aggregateRecords"].values():
        pinned(ref)
    catalog = json.loads(pinned(manifest["templateCatalog"]).read_bytes())
    originals = json.loads(
        (
            root / "docs/analysis/r27-validation-real-overlap-20261016/source-pdf-hashes.json"
        ).read_bytes()
    )
    for sid, entry in catalog["templates"].items():
        template = json.loads(pinned(entry["template"]).read_bytes())
        source = json.loads(pinned(template["source"]).read_bytes())["source"]
        if (
            sid != source["id"]
            or originals.setdefault(sid, source["source_sha256"]) != source["source_sha256"]
        ):
            raise ValueError(f"source identity mismatch: {sid}")
    exclude = set(originals.values())
    pdfs = {}
    for row in parquet.read_table(
        pool / "pages.parquet", columns=["document_id", "source_sha256"]
    ).to_pylist():
        if pdfs.setdefault(row["document_id"], row["source_sha256"]) != row["source_sha256"]:
            raise ValueError("mixed document hashes")
    pattern = re.compile(r"(?<![A-Z0-9])([A-Z]{3}[UJZ])[ .-]*(\d{6})[ .-]*(\d)(?![0-9])", re.ASCII)
    counts = collections.defaultdict(set)
    for batch in parquet.ParquetFile(pool / "lines.parquet").iter_batches(
        columns=["document_id", "text"]
    ):
        for row in batch.to_pylist():
            sha = pdfs[row["document_id"]]
            if sha in exclude:
                continue
            for prefix, serial, check in pattern.findall(row["text"].upper()):
                if iso6346_check_digit(prefix + serial) == check:
                    counts[sha].add(prefix + serial + check)
    return {
        "status": "screen_only_not_admission",
        "knownOriginalHashes": len(exclude),
        "poolOriginalHashes": len(set(pdfs.values())),
        "parentCatalog": manifest["templateCatalog"],
        "sourceShards": manifest["aggregateRecords"],
        "candidates": {k: len(v) for k, v in sorted(counts.items()) if len(v) >= 8},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = inventory(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
