"""Measure physical page identity directly from originals, outside training compilers."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps, ImageSequence

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from scripts.r37_rebuild.local import REVIEW, ROOT, lines, verified

# Same rendering basis as the real PP-OCRv6 inputs. The visual index is independent
# of crop selection and always includes the original ordinal.
DPI = 200
MAX_EDGE = 3500


def pixels(image):
    return hashlib.sha256(
        f"{image.width},{image.height},RGB:".encode() + image.tobytes()
    ).hexdigest()


def measure(image, text, row, index, root):
    rgb = image.convert("RGB")
    small = rgb.convert("L")
    small.thumbnail((224, 224), Image.Resampling.LANCZOS)
    compact = "".join(c for c in text.casefold() if c.isalnum())
    total = small.width * small.height
    diff = small.resize((17, 16), Image.Resampling.LANCZOS).tobytes()
    bits = "".join(
        "1" if a > b else "0" for j, (a, b) in enumerate(itertools.pairwise(diff)) if j % 17 != 16
    )
    page = dict(
        sha256=row["sha256"],
        page_index=index,
        width=rgb.width,
        height=rgb.height,
        pixel_sha256=pixels(rgb),
        alnum=len(compact),
        dhash=f"{int(bits, 2):064x}",
        normalized_text_sha256=hashlib.sha256(compact.encode()).hexdigest() if compact else None,
        ink_below_220=sum(small.histogram()[:220]) / total,
    )
    if row["cohort"] in REVIEW:
        rgb.thumbnail((480, 580), Image.Resampling.LANCZOS)
        payload = io.BytesIO()
        rgb.save(payload, format="JPEG", quality=90)
        preview = root / "previews" / row["sha256"] / f"{index:04}.jpg"
        atomic_publish_bytes(preview, payload.getvalue())
        page.update(
            preview=str(preview), preview_sha256=hashlib.sha256(payload.getvalue()).hexdigest()
        )
    return page


def scan(task):
    row, root = task
    raw = verified(row["path"], row["sha256"])
    pages = []
    if row["format"] == "pdf":
        with pdfium.PdfDocument(raw) as doc:
            if len(doc) != row["pages"] or not len(doc):
                raise ValueError(f"Page count mismatch for {row['sha256']}")
            for index in range(len(doc)):
                source = doc[index]
                width, height = source.get_size()
                scale = min(DPI / 72, MAX_EDGE / max(width, height))
                bitmap = source.render(scale=scale)
                text = source.get_textpage()
                pages.append(measure(bitmap.to_pil(), text.get_text_bounded(), row, index, root))
                pages[-1].update(
                    points=[width, height], scale=scale, rotation=source.get_rotation()
                )
                text.close()
                bitmap.close()
                source.close()
    elif row["format"] == "image":
        with Image.open(io.BytesIO(raw)) as im:
            if sum(1 for _ in ImageSequence.Iterator(im)) != row["pages"]:
                raise ValueError("Frame count mismatch")
            for index in range(row["pages"]):
                im.seek(index)
                frame = ImageOps.exif_transpose(im).convert("RGBA")
                image = Image.new("RGB", frame.size, "white")
                image.paste(frame, mask=frame.getchannel("A"))
                pages.append(measure(image, "", row, index, root))
    elif row["format"] not in {"spreadsheet", "unreadable"} or row["pages"]:
        raise ValueError("Unaccounted source format or pages")
    return pages


def rows(filename):
    with Path(filename).open() as f:
        return [json.loads(line) for line in f]


def run(pool_name, workers):
    root = ROOT / pool_name
    manifest = root / "manifest.jsonl"
    content = manifest.read_bytes()
    inputs = [json.loads(line) for line in content.splitlines()]
    if len({r["sha256"] for r in inputs}) != len(inputs):
        raise ValueError("Repeated source")
    with ProcessPoolExecutor(workers) as pool:
        records = []
        # Largest bundles first to minimize the tail.
        tasks = ((row, root) for row in sorted(inputs, key=lambda x: -x["pages"]))
        for result in pool.map(scan, tasks):
            records.extend(result)
    records.sort(key=lambda r: (r["sha256"], r["page_index"]))
    data = lines(records)
    atomic_publish_bytes(root / "pages.jsonl", data)
    atomic_publish_json(
        root / "pages.json",
        dict(
            manifest_sha256=hashlib.sha256(content).hexdigest(),
            pages_sha256=hashlib.sha256(data).hexdigest(),
            dpi=DPI,
            max_edge=MAX_EDGE,
            pdfium=str(pdfium.PDFIUM_INFO),
            pypdfium2=str(pdfium.PYPDFIUM_INFO),
            pillow=Image.__version__,
            sources=len(inputs),
            pages=len(records),
            distinct_pixels=len({r["pixel_sha256"] for r in records}),
        ),
    )
    print(len(inputs), len(records))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", choices=("local", "upstream"))
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    run(args.pool, args.workers)
