"""Build or reproduce private native PDF artwork evidence for R38 primary pages.

Only the selected source page is opened. Preserve raster-only restrictions.
Each record is independently compressed for bounded random access. The original
PDF remains authoritative for clipping, compositing and text visibility.
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import batched, groupby
from pathlib import Path

import pypdfium2 as pdf
from PIL import Image

from . import store, vectors_native
from .store import address, check, encode, read_checked, sha
from .vectors_native import iter_fills, iter_rules

__all__ = ["OUT", "VectorIndex", "iter_fills", "iter_rules", "read_page", "run"]

OUT = store.ROOT / "vectors"
# Match the native stage's 64-page storage granularity. A single record can
# be read independently even for pages with large compound artwork paths.
CHUNK_PAGES = 64
IDENTITY_FIELDS = (
    "sha256",
    "page_index",
    "raster_sha256",
    "page_sha256",
    "original_raster_sha256",
    "clockwise_degrees",
    "raster_only",
    "split",
    "use",
    "owner",
    "role",
    "training_approved",
)


def _source_kind(row):
    if row["raster_only"]:
        check(row["source_path"] is None, "Raster-only page exposes a source")
        return "raster_only"
    ext = Path(row["source_path"]).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    check(ext in {".jpg", ".jpeg", ".tif", ".tiff", ".png"}, "Unexpected original format")
    return "image"


def _observe(row, kind, doc):
    raw = read_checked(row["raster_path"], row["raster_sha256"])
    with Image.open(io.BytesIO(raw)) as raster:
        width, height = raster.size
    clockwise = row["clockwise_degrees"]
    check(
        clockwise in (0, 90, 180, 270)
        and bool(clockwise) == (row["raster_sha256"] != row["original_raster_sha256"]),
        "Invalid upright selection",
    )
    if kind == "pdf":
        index = row["page_index"]
        check(0 <= index < len(doc), "Source page out of bounds")
        page = doc[index]
        try:
            native = vectors_native.observe_pdf(page, width, height, clockwise)
        finally:
            page.close()
        rotate = native["frame"]["pdf_rotate_meta"]
    else:
        native = dict(
            frame=None,
            objects=[],
            fonts=[],
            counts={},
            limitations=["image_source" if kind == "image" else "authorized_raster_only"],
            review_reasons=[],
        )
        rotate = None
    data = {
        **{k: row[k] for k in IDENTITY_FIELDS},
        "source_kind": kind,
        "width_raw": width,
        "height_raw": height,
        "pdf_rotate_meta": rotate,
        **native,
    }
    encoded = encode(data)
    compressed = zlib.compress(encoded, level=3)
    brief = {k: v for k, v in data.items() if k not in ("objects", "fonts", "frame")}
    brief["primitive_sha256"] = sha(encoded)
    return brief, compressed


def _source(group):
    first = group[0]
    kind = _source_kind(first)
    for row in group:
        check(
            row["sha256"] == first["sha256"]
            and row["source_path"] == first["source_path"]
            and _source_kind(row) == kind
            and row["training_approved"] is False
            and row["artwork"] == "primary",
            "Inconsistent source permissions",
        )
    if kind == "raster_only":
        return [_observe(row, kind, None) for row in group]
    data = read_checked(first["source_path"], first["sha256"])
    if kind == "image":
        return [_observe(row, kind, None) for row in group]
    doc = pdf.PdfDocument(data)
    try:
        return [_observe(row, kind, doc) for row in group]
    finally:
        doc.close()


def _records(pages, workers):
    groups = (list(g) for _, g in groupby(pages, lambda x: x["sha256"]))
    if workers == 1:
        for group in groups:
            yield from _source(group)
        return
    # PDFium is process-global. A spawned worker owns each document for its
    # lifetime. Bound pending output even when an early page is expensive.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for batch in batched(groups, workers * 8):
            for result in pool.map(_source, batch):
                yield from result


def _modules():
    return [sys.modules[__name__], vectors_native]


def run(mode, workers=4):
    check(mode in ("build", "verify") and workers > 0, "Invalid mode or worker count")
    pins = store.code(*_modules())
    pages = sorted(store.primary(), key=address)
    summaries, shards = [], {}
    kinds, counts, issues, limits = Counter(), Counter(), Counter(), Counter()
    for chunk in batched(_records(pages, workers), CHUNK_PAGES):
        name = f"primitives/{len(summaries):05d}.bin"
        buf = bytearray()
        for row, compressed in chunk:
            kinds[row["source_kind"]] += 1
            issues.update(row["review_reasons"])
            limits.update(row["limitations"])
            counts.update(row["counts"])
            counts["pdf_rotation"] += bool(row["pdf_rotate_meta"])
            counts["upright_correction"] += bool(row["clockwise_degrees"])
            row["primitive_ref"] = dict(
                file=name, offset=len(buf), length=len(compressed), sha256=sha(compressed)
            )
            buf.extend(compressed)
            summaries.append(row)
        shards[name] = store.save(mode, OUT / name, bytes(buf))
    check(
        all(
            all(a[k] == b[k] for k in IDENTITY_FIELDS)
            for a, b in zip(pages, summaries, strict=True)
        ),
        "Primitive ordering or identity changed",
    )
    check(store.code(*_modules()) == pins, "Vector implementation changed")
    counts["pages"] = len(summaries)
    digest = store.publish(
        mode,
        OUT,
        dict(pages=summaries),
        code=pins,
        counts=counts,
        source_kinds=kinds,
        limitations=limits,
        review_reasons=issues,
        shards=shards,
        pdfium=str(pdf.PDFIUM_INFO),
        pypdfium2=str(pdf.PYPDFIUM_INFO),
        compression="zlib",
        frame="selected_raster_pixel_edges",
    )
    print(json.dumps(dict(receipt=digest, counts=counts, source_kinds=kinds, issues=issues)))


def read_page(row, root=OUT):
    """Read a single indexed record, validating compressed and logical content."""
    ref = row["primitive_ref"]
    rel = Path(ref["file"])
    check(
        rel.parent == Path("primitives")
        and rel.suffix == ".bin"
        and rel.stem.isdigit()
        and ref["offset"] >= 0
        and ref["length"] > 0,
        "Invalid primitive address",
    )
    with (root / rel).open("rb") as f:
        f.seek(ref["offset"])
        compressed = f.read(ref["length"])
    check(
        len(compressed) == ref["length"] and sha(compressed) == ref["sha256"],
        "Corrupt primitive storage",
    )
    raw = zlib.decompress(compressed)
    check(sha(raw) == row["primitive_sha256"], "Corrupt primitive record")
    page = json.loads(raw)
    check(
        page["training_approved"] is False
        and all(
            page[k] == v for k, v in row.items() if k not in ("primitive_ref", "primitive_sha256")
        ),
        "Misaddressed primitive",
    )
    return page


class VectorIndex:
    def __init__(self):
        info = store.manifest(OUT, _modules())
        rows = store.table(OUT, "pages.jsonl", info["files"])
        pages = sorted(store.primary(), key=address)
        check(
            all(
                all(a[k] == b[k] for k in IDENTITY_FIELDS)
                and b["primitive_ref"]["file"] in info["shards"]
                for a, b in zip(pages, rows, strict=True)
            ),
            "Vector index mismatch",
        )
        self.pages = {address(r): r for r in rows}

    def get(self, key):
        return read_page(self.pages[key], OUT)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.workers)
