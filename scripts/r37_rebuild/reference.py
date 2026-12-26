"""Measure reference-only pages with the production raster settings.

These sources are excluded from expansion OCR. Keep only the rendered identity
and page metadata, so the duplicate check can use the same basis as Paddle.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from document_ocr.atomic import atomic_publish_bytes
from document_ocr.paddle_ocr.config import load_config
from document_ocr.renderer import render_page
from scripts.r37_rebuild.local import REVIEW, ROOT, lines, verified
from scripts.r37_rebuild.pages import pixels
from scripts.r37_rebuild.screen import load


def reference_pages(work):
    row, raster = work
    if row["cohort"] in REVIEW or row["format"] != "pdf":
        raise ValueError("Reference must be an excluded PDF")
    source = Path(row["path"])
    verified(source, row["sha256"])
    bounds = raster.model_copy(
        update={"max_pages_per_document": row["pages"], "max_pdf_bytes": row["size"]}
    )
    result = []
    with TemporaryDirectory(prefix="r37-render-") as directory:
        for i in range(row["pages"]):
            target = Path(directory) / "page.png"
            rendered = render_page(source.absolute(), i, target, bounds)
            if rendered.document.page_count != row["pages"] or rendered.page.page_index != i:
                raise ValueError("Reference page mismatch")
            with Image.open(target) as im:
                result.append(
                    dict(
                        sha256=row["sha256"],
                        page_index=i,
                        raster_sha256=rendered.raster.raster_sha256,
                        pixel_sha256=pixels(im.convert("RGB")),
                        width=im.width,
                        height=im.height,
                        physical_page=asdict(rendered.page),
                    )
                )
            target.unlink()
    return result


def run(workers):
    config = load_config(Path("configs/paddle_ocr.all_originals.local.yaml"))
    docs, _ = load("local")
    with ProcessPoolExecutor(workers) as pool:
        tasks = (
            (row, config.raster)
            for row in sorted(docs, key=lambda d: -d["pages"])
            if row["cohort"] not in REVIEW
        )
        pages = [page for result in pool.map(reference_pages, tasks) for page in result]
    pages.sort(key=lambda p: (p["sha256"], p["page_index"]))
    atomic_publish_bytes(ROOT / "local/reference.jsonl", lines(pages))
    print(len(pages))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    run(parser.parse_args().workers)
