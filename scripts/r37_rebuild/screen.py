"""Private, blinded contact sheets for reversible page-function screening."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

from document_ocr.atomic import atomic_publish_bytes
from scripts.r37_rebuild.local import REVIEW, ROOT, lines, verified

# F filled maritime face, R likely rider, L legal, O unrelated/other, B blank/test
# form, X empty/unreadable, U unresolved. No automatic label qualification.
CODES = frozenset("FRLOBXU")
SIDE = 4
TILE = (396, 496)


def load(pool):
    base = ROOT / pool
    config = json.loads((base / "pages.json").read_bytes())
    documents = verified(base / "manifest.jsonl", config["manifest_sha256"])
    pages = verified(base / "pages.jsonl", config["pages_sha256"])
    docs = [json.loads(line) for line in documents.splitlines()]
    records = [json.loads(line) for line in pages.splitlines()]
    addresses = {(r["sha256"], i) for r in docs for i in range(r["pages"])}
    if len(addresses) != len(records) or addresses != {
        (r["sha256"], r["page_index"]) for r in records
    }:
        raise ValueError(f"{pool} page identity or coverage failure")
    return docs, records


def render_sheet(batch):
    sheet_id, pages, directory = batch
    w, h = TILE
    canvas = Image.new("RGB", (SIDE * w, SIDE * h), "#cccccc")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    for i, p in enumerate(pages):
        with Image.open(io.BytesIO(verified(p["preview"], p["preview_sha256"]))) as image:
            image.thumbnail((w - 5, h - 24), Image.Resampling.LANCZOS)
            x, y = (i % SIDE) * w, (i // SIDE) * h
            canvas.paste(image, (x + (w - image.width) // 2, y + 22))
            draw.text((x + 4, y + 1), f"{sheet_id}  /  {i + 1}", fill="black", font=font)
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=94)
    atomic_publish_bytes(directory / f"{sheet_id}.jpg", buf.getvalue())
    return dict(
        sheet=sheet_id,
        sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
        pixels=[p["pixel_sha256"] for p in pages],
    )


def sheets(pool):
    directory = ROOT / "screen" / pool
    docs, pages = load(pool)
    candidates = {r["sha256"] for r in docs if r["cohort"] in REVIEW}
    distinct = {p["pixel_sha256"]: p for p in pages if p["sha256"] in candidates}
    # Digest ordering randomizes the review without using outcomes or filenames.
    ordered = [distinct[k] for k in sorted(distinct)]
    step = SIDE**2
    work = [
        (f"{i // step:03}", ordered[i : i + step], directory) for i in range(0, len(ordered), step)
    ]
    with ThreadPoolExecutor(6) as executor:
        manifest = list(executor.map(render_sheet, work))
    atomic_publish_bytes(directory / "sheets.jsonl", lines(manifest))
    print(len(manifest), len(ordered), len(manifest[-1]["pixels"]))


def votes(sheets, readings, codes=CODES):
    expected = {r["sheet"]: r["pixels"] for r in sheets}
    seen = set()
    decisions = {}
    for line in readings:
        sheet, *chunks = line.split()
        vote = "".join(chunks)
        if sheet in seen or sheet not in expected or set(vote) - codes:
            raise ValueError(f"Unknown, invalid or repeated reading for {sheet}")
        seen.add(sheet)
        for key, code in zip(expected[sheet], vote, strict=True):
            if key in decisions:
                raise ValueError("Repeated visual evidence")
            decisions[key] = code
    if seen != set(expected):
        raise ValueError(f"Missing sheets {sorted(set(expected) - seen)}")
    return decisions


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", choices=("local", "upstream"))
    sheets(parser.parse_args().pool)
