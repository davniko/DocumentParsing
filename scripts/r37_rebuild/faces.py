"""Audit every historically maritime first-page agreement at larger scale."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from document_ocr.atomic import atomic_publish_bytes
from scripts.r37_rebuild.challenge import OUTPUT, READERS, make_sheet, readings
from scripts.r37_rebuild.local import ROOT, lines
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.screen import load, votes

DIRECTORY = ROOT / "screen" / "faces"
# Q = populated, visually suitable maritime face; B = apparent blank, masking or test;
# O = wrong type; X = degraded; U = unresolved. Never authenticates the shipment.
CODES = frozenset("QBOXU")


def assign():
    options = defaultdict(lambda: set(range(5)))
    covers = {}
    for pool in READERS:
        metadata = dict(readings(pool))
        docs, pages = load(pool)
        target = {d["sha256"]: d for d in docs if d["cohort"] == "maritime"}
        for k, r in metadata.items():
            options[k].difference_update(r["readers"])
        for p in pages:
            k = p["pixel_sha256"]
            if p["page_index"] == 0 and p["sha256"] in target and metadata[k]["votes"] == "FF":
                covers[k] = target[p["sha256"]]
    for sheet in rows(OUTPUT / "sheets.jsonl"):
        for k in sheet["pixels"]:
            options[k].discard(int(sheet["sheet"][0]))
    groups = defaultdict(list)
    for k in sorted(covers, key=lambda v: hashlib.sha256(("face:" + v).encode()).digest()):
        reader = min(options[k], key=lambda i: (len(groups[i]), i))
        groups[reader].append((k, covers[k], 0))
    return [
        (f"{i}-{j // 4:02}", cards[j : j + 4])
        for i, cards in sorted(groups.items())
        for j in range(0, len(cards), 4)
    ]


def read_audit():
    manifest = rows(DIRECTORY / "sheets.jsonl")
    if [(r["sheet"], r["pixels"]) for r in manifest] != [
        (n, [c[0] for c in cards]) for n, cards in assign()
    ]:
        raise ValueError("Incorrect reviewer or image assignment")
    for item in manifest:
        if (
            hashlib.sha256((DIRECTORY / (item["sheet"] + ".jpg")).read_bytes()).hexdigest()
            != item["sha256"]
        ):
            raise ValueError("Audit sheet changed")
    return votes(
        manifest,
        [
            line
            for path in sorted(DIRECTORY.glob("f-*.txt"))
            for line in path.read_text().splitlines()
        ],
        CODES,
    )


if __name__ == "__main__":
    os.umask(0o077)
    jobs = assign()
    print(
        [(n, len(cards)) for n, cards in jobs if len(cards) < 4], jobs[-1][0], len(jobs), flush=True
    )
    with ProcessPoolExecutor(5) as pool:
        result = list(pool.map(partial(make_sheet, directory=DIRECTORY), jobs))
    atomic_publish_bytes(DIRECTORY / "sheets.jsonl", lines(result))
    for reader in range(5):
        group = [r for r in result if r["sheet"].startswith(str(reader) + "-")]
        print(reader, len(group), len(group[-1]["pixels"]))
