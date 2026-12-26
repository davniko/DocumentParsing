"""Reproduce the archived New297 OCR input bytes without invoking OCR.

Run from the repository root with python -m scripts.r37_rebuild.historical --workers 4.
Each receipt is bound to the exact original ordinal. An independent PNG level-6
control tests which differences against the current renderer survive decoding.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import pypdfium2 as pdfium
from PIL import Image, features
from PIL import __version__ as pillow_version

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from document_ocr.config import RasterConfig
from document_ocr.paddle_ocr.config import load_config
from document_ocr.renderer import _select_render_scale
from scripts.r37_rebuild import baseline, pages
from scripts.r37_rebuild.baseline import ROOT, Row, digest, file_digest, require, rows, unique

DATA = baseline.OUT.parent
LOCAL = DATA / "local"
LEGACY_SCRIPT = Path("scripts/ocr_and_firewall_new297.py")
ACTIVE_CONFIG = ROOT / "configs/paddle_ocr.all_originals.local.yaml"
# Exact historical settings, from the script checked against the audit pin.
HISTORICAL_SCALE = 200.0 / 72.0
HISTORICAL_EDGE = 2600
HISTORICAL_LEVEL = 1
# src/document_ocr/renderer.py::_write_image_atomic
REFERENCE_LEVEL = 6
pixels: Callable[[Image.Image], str] = pages.pixels


def prepare() -> tuple[list[Row], Row]:
    pins = json.loads(baseline.PINS.read_bytes())["repository_sha256"]
    script = file_digest(ROOT / LEGACY_SCRIPT)
    require(script == pins[LEGACY_SCRIPT.as_posix()], "New297 renderer recipe changed")
    archives = json.loads((baseline.OUT / "summary.json").read_bytes())["checksums"]
    for name in ("manifest.jsonl", "index.jsonl", "pages-train.zip"):
        require(file_digest(baseline.OUT / name) == archives[name], "Baseline archive changed")
    source_hash = file_digest(LOCAL / "manifest.jsonl")
    require(
        source_hash == json.loads((LOCAL / "pages.json").read_bytes())["manifest_sha256"],
        "Local source inventory changed",
    )
    reference = (LOCAL / "reference.jsonl").read_bytes()
    refs: dict[tuple[str, int], Row] = {}
    for raw in reference.splitlines():
        item = json.loads(raw)
        key = (item["sha256"], item["page_index"])
        require(key not in refs, "Repeated reference page")
        refs[key] = item
    sources = unique(list(rows(LOCAL / "manifest.jsonl")), "sha256")
    members = unique(list(rows(baseline.OUT / "index.jsonl")), "source")
    bills = list(rows(baseline.OUT / "manifest.jsonl"))
    baseline.check_population(bills)
    jobs = []
    with ZipFile(baseline.OUT / "pages-train.zip") as archive:
        for bill in bills:
            if bill["cohort"] != "new297":
                continue
            sha = bill["sha256"]
            source = sources[sha]
            require(
                source["format"] == "pdf"
                and source["cohort"] == bill["split"] == "train"
                and sha == bill["staged_sha256"]
                and not bill["quarantined"],
                "Unexpected New297 identity",
            )
            require(
                bill["pages"] == list(range(len(bill["observations_by_page"]))),
                "Incomplete or reordered receipt sequence",
            )
            observations = []
            for i, observation in enumerate(bill["observations_by_page"]):
                name = (
                    baseline.CACHES["new297"] / "pages" / f"pdf_{sha}" / f"{i + 1:06}.json"
                ).as_posix()
                require(
                    observation["receipt"] == name
                    and members[name]["location"] == "pages-train.zip",
                    "Unexpected receipt location",
                )
                payload = archive.read(name)
                receipt = json.loads(payload)
                require(
                    members[name]["sha256"] == digest(payload)
                    and receipt["page_index"] == i
                    and receipt["raster_sha256"] == observation["raster_sha256"],
                    "Historical receipt mismatch",
                )
                observations.append(
                    {
                        "receipt_sha256": members[name]["sha256"],
                        "raster_sha256": receipt["raster_sha256"],
                        "reference": refs[sha, i],
                    }
                )
            jobs.append(
                {k: source[k] for k in ("path", "sha256", "pages")} | {"observations": observations}
            )
    # This is the complete historical supplement to the archived training corpus.
    require(
        len(jobs) == 89 and sum(len(job["observations"]) for job in jobs) == 144,
        "New297 cohort changed",
    )
    return jobs, {
        "recipe_sha256": script,
        "config_sha256": file_digest(ACTIVE_CONFIG),
        "local_manifest_sha256": source_hash,
        "reference_sha256": digest(reference),
        "archive_sha256": archives,
    }


def render(page: pdfium.PdfPage, scale: float) -> Image.Image:
    bitmap = page.render(scale=scale)
    try:
        image: Image.Image = bitmap.to_pil()
        # RGB is copied out of PDFium by to_pil. A redundant convert("RGB")
        # on the largest historical source allocates a second 76 MP image.
        if image.mode == "RGB":
            return image
        with image:
            return image.convert("RGB")
    finally:
        bitmap.close()


def historical_png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    if max(image.size) > HISTORICAL_EDGE:
        sc = float(HISTORICAL_EDGE) / max(image.size)
        size = (int(image.width * sc), int(image.height * sc))
        with image.resize(size, Image.Resampling.LANCZOS) as scaled:
            scaled.save(stream, format="PNG", compress_level=HISTORICAL_LEVEL)
    else:
        image.save(stream, format="PNG", compress_level=HISTORICAL_LEVEL)
    return stream.getvalue()


def reference_control(image: Image.Image, ref: Row) -> bool:
    if list(image.size) != [ref["width"], ref["height"]] or pixels(image) != ref["pixel_sha256"]:
        return False
    stream = io.BytesIO()
    image.save(stream, format="PNG", optimize=False, compress_level=REFERENCE_LEVEL)
    expected: str = ref["raster_sha256"]
    return digest(stream.getvalue()) == expected


def compare(page: pdfium.PdfPage, item: Row, config: RasterConfig) -> Row:
    ref = item["reference"]
    with render(page, HISTORICAL_SCALE) as original:
        raw_size = list(original.size)
        png = historical_png(original)
    replayed = digest(png)
    with Image.open(io.BytesIO(png)) as image:
        require(image.mode == "RGB", "Historical PNG must be RGB")
        size = list(image.size)
        px = pixels(image)
        # Re-encode these very same pixels. This settles a pure compression
        # discrepancy without attributing differences to OCR or a new source.
        control = reference_control(image, ref)
    resized = size != raw_size
    if resized:
        # Keep the PDFium render options unchanged and switch only the size policy.
        width, height = page.get_size()
        scale = _select_render_scale(width, height, config)
        with render(page, scale) as bounded:
            control = reference_control(bounded, ref)
    same_pixels = px == ref["pixel_sha256"]
    if replayed != item["raster_sha256"]:
        status = "historical_receipt_mismatch"
    elif not control:
        status = "unexplained_reference"
    elif replayed == ref["raster_sha256"]:
        status = "identical"
    elif same_pixels:
        status = "compression_only"
    else:
        status = "size_policy_and_compression"
    return {
        "sha256": ref["sha256"],
        "page_index": ref["page_index"],
        "receipt_sha256": item["receipt_sha256"],
        "expected_sha256": item["raster_sha256"],
        "replay_sha256": replayed,
        "reference_sha256": ref["raster_sha256"],
        "raw_dimensions": raw_size,
        "historical_dimensions": size,
        "reference_dimensions": [ref["width"], ref["height"]],
        "historical_pixel_sha256": px,
        "reference_pixel_sha256": ref["pixel_sha256"],
        "resized": resized,
        "control_exact": control,
        "status": status,
    }


def replay(task: tuple[Row, RasterConfig]) -> list[Row]:
    source, config = task
    payload = (ROOT / source["path"]).read_bytes()
    require(digest(payload) == source["sha256"], "New297 original changed")
    records = []
    with pdfium.PdfDocument(payload) as doc:
        require(len(doc) == source["pages"], "Unexpected source page count")
        for i, item in enumerate(source["observations"]):
            ref = item["reference"]
            require(
                ref["sha256"] == source["sha256"] and ref["page_index"] == i,
                "Incorrect reference ordinal",
            )
            page = doc[i]
            try:
                records.append(compare(page, item, config))
            finally:
                page.close()
    return records


def run(workers: int) -> Row:
    jobs, inputs = prepare()
    config = load_config(ACTIVE_CONFIG).raster
    with ProcessPoolExecutor(workers) as pool:
        results = [r for group in pool.map(replay, ((job, config) for job in jobs)) for r in group]
    require(
        [(r["sha256"], r["page_index"]) for r in results]
        == [(job["sha256"], i) for job in jobs for i in range(len(job["observations"]))],
        "Unexpected replay coverage",
    )
    data = b"".join(baseline.encode(r) for r in results)
    summary = {
        "inputs": inputs,
        "new297_sha256": digest(data),
        "versions": {
            "pypdfium2": str(pdfium.PYPDFIUM_INFO),
            "pdfium": str(pdfium.PDFIUM_INFO),
            "pillow": pillow_version,
            "zlib": features.version("zlib"),
        },
        "documents": len(jobs),
        "pages": len(results),
        "exact_receipts": sum(r["expected_sha256"] == r["replay_sha256"] for r in results),
        "exact_reference_png": sum(r["expected_sha256"] == r["reference_sha256"] for r in results),
        "exact_reference_pixels": sum(
            r["historical_pixel_sha256"] == r["reference_pixel_sha256"] for r in results
        ),
        "exact_controls": sum(r["control_exact"] for r in results),
        "resized_documents": len({r["sha256"] for r in results if r["resized"]}),
        "statuses": dict(Counter(r["status"] for r in results)),
    }
    out = DATA / "parser"
    atomic_publish_bytes(out / "new297.jsonl", data)
    atomic_publish_json(out / "new297.json", summary)
    require(
        summary["exact_receipts"] == summary["exact_controls"] == len(results),
        "Unresolved raster differences. Inspect parser/new297.jsonl",
    )
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    print(json.dumps(run(parser.parse_args().workers), indent=2))
