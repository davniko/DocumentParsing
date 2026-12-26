"""A higher-resolution, separately assigned check of agreements and disagreements."""

from __future__ import annotations

import hashlib
import io
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont, ImageOps

from document_ocr.atomic import atomic_publish_bytes
from scripts.r37_rebuild.local import ROOT, lines, verified
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.screen import load, votes

# Reader shifts are recorded at the sheet-group level, in actual dispatch order.
# IDs 0..4 denote visual_a, visual_b, delta_layout, delta_realizer, labels_quality.
READERS = {
    "local": ((0, 1, 2, 3, 4), (1, 4, 0, 2, 3)),
    "upstream": ((0, 1, 2, 3, 4), (1, 0, 3, 4, 2)),
}
OUTPUT = ROOT / "screen" / "challenge"


def readings(pool):
    directory = ROOT / "screen" / pool
    sheets = rows(directory / "sheets.jsonl")
    for sheet in sheets:
        verified(directory / (sheet["sheet"] + ".jpg"), sheet["sha256"])
    results = []
    for reader in ("a", "b"):
        records = [
            line
            for path in sorted(directory.glob(reader + "-*.txt"))
            for line in path.read_text().splitlines()
        ]
        results.append(votes(sheets, records))
    for sheet in sheets:
        i = int(sheet["sheet"])
        batch = max(i - 1, 0) // 30 if pool == "local" else i // 17
        readers = [r[batch] for r in READERS[pool]]
        for k in sheet["pixels"]:
            yield (
                k,
                dict(
                    votes="".join(r[k] for r in results),
                    readers=readers,
                    pool=pool,
                    sheet=sheet["sheet"],
                ),
            )


def assignment():
    images = {}
    paired = {}
    for pool in READERS:
        docs, pages = load(pool)
        sources = {d["sha256"]: d for d in docs}
        for p in pages:
            if "preview" in p:
                images[p["pixel_sha256"]] = (sources[p["sha256"]], p["page_index"])
        for k, entry in readings(pool):
            if k in paired:
                if entry["votes"] != paired[k]["votes"]:
                    raise ValueError("Conflicting visual readings for shared artwork")
                paired[k]["readers"].extend(entry["readers"])
            else:
                paired[k] = entry
    if set(images) != set(paired):
        raise ValueError("Incomplete review coverage")
    # Diagnostic sample, not a population precision estimate. Include all
    # disagreements, uncertainties and unreadable calls plus 20 per other pair.
    selected = defaultdict(list)
    counts = Counter()
    for k in sorted(paired, key=lambda v: hashlib.sha256(("audit:" + v).encode()).digest()):
        row = paired[k]
        pair = row["votes"]
        counts[pair] += 1
        if pair[0] == pair[1] and pair not in {"UU", "XX"} and counts[pair] > 20:
            continue
        choices = set(range(5)).difference(row["readers"])
        owner = min(choices, key=lambda r: (len(selected[r]), r))
        selected[owner].append((k, *images[k]))
    return selected


def make_sheet(work, directory=OUTPUT):
    tag, cards = work
    w, h = 802, 1024
    canvas = Image.new("RGB", (w * 2, h * 2), "#cccccc")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)
    for i, (_, doc, j) in enumerate(cards):
        raw = verified(doc["path"], doc["sha256"])
        if doc["format"] == "pdf":
            with pdfium.PdfDocument(raw) as pdf:
                if pdf.get_formtype():
                    pdf.init_forms()
                page = pdf[j]
                bitmap = page.render(scale=2000 / max(page.get_size()), draw_annots=True)
                im = bitmap.to_pil().convert("RGB")
                bitmap.close()
                page.close()
        else:
            with Image.open(io.BytesIO(raw)) as source:
                source.seek(j)
                frame = ImageOps.exif_transpose(source).convert("RGBA")
                im = Image.new("RGB", frame.size, "white")
                im.paste(frame, mask=frame.getchannel("A"))
        im.thumbnail((w - 6, h - 30), Image.Resampling.LANCZOS)
        x, y = (i % 2) * w, (i // 2) * h
        canvas.paste(im, (x + (w - im.width) // 2, y + 26))
        draw.text((x + 4, y + 1), f"{tag} / {i + 1}", fill="black", font=font)
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=95)
    atomic_publish_bytes(directory / (tag + ".jpg"), buf.getvalue())
    return dict(
        sheet=tag, sha256=hashlib.sha256(buf.getvalue()).hexdigest(), pixels=[v[0] for v in cards]
    )


if __name__ == "__main__":
    os.umask(0o077)
    groups = assignment()
    print({k: len(v) for k, v in groups.items()}, flush=True)
    jobs = [
        (f"{i}-{j // 4:02}", cards[j : j + 4])
        for i, cards in sorted(groups.items())
        for j in range(0, len(cards), 4)
    ]
    with ProcessPoolExecutor(5) as pool:
        atomic_publish_bytes(OUTPUT / "sheets.jsonl", lines(pool.map(make_sheet, jobs)))
