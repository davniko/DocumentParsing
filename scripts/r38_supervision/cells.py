"""Measure wired candidates on fixed contiguous batches in the verified upright frames."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import cv2

from . import deskew, frames, native, wired
from .store import ROOT, address, check, code, manifest, publish, sha, table

OUT = ROOT / "cells"


def modules():
    return [sys.modules[__name__], wired, frames, deskew, native]


def load_batch(batch):
    result = []
    for page, frame in batch:
        check(
            address(page) == address(frame) and page["raster_sha256"] == frame["raster_sha256"],
            "Mismatched wired frame",
        )
        result.append(deskew.rectify(frames.image(page), frame))
    return result


def detect(detector, pages, transforms):
    batches = batched(((p, transforms[k]) for k, p in pages.items()), wired.BATCH_SIZE)
    # Queue two batches to overlap disk reads and rotation with serial GPU inference.
    with ThreadPoolExecutor(2) as pool:
        pending = []
        for batch in batches:
            pending.append((batch, pool.submit(load_batch, batch)))
            if len(pending) > 1:
                group, job = pending.pop(0)
                yield from predict(detector, group, job.result())
        for group, job in pending:
            yield from predict(detector, group, job.result())


def predict(detector, batch, images):
    for (p, frame), cells in zip(batch, detector.predict(images), strict=True):
        wired.validate_proposals(cells)
        yield dict(
            sha256=p["sha256"],
            page_index=p["page_index"],
            raster_sha256=p["raster_sha256"],
            deskew_wh=frame["deskew_wh"],
            candidates=cells,
            training_approved=False,
        )


def records():
    info = manifest(OUT, modules())
    check(
        info["frames"] == sha((frames.OUT / "summary.json").read_bytes())
        and info["detector"] == wired.provenance(),
        "Changed detector or frames",
    )
    rows = table(OUT, "pages.jsonl", info["files"])
    transforms = frames.records()
    check(
        len(rows) == len(transforms) and [address(p) for p in rows] == list(transforms),
        "Wrong wired sequence",
    )
    for p in rows:
        wired.validate_proposals(p["candidates"])
        check(
            p["training_approved"] is False
            and all(p[k] == transforms[address(p)][k] for k in ("raster_sha256", "deskew_wh")),
            "Detached wired proposals",
        )
    return {address(p): p for p in rows}


def run(mode):
    cv2.setNumThreads(1)
    pins = code(*modules())
    ref = sha((frames.OUT / "summary.json").read_bytes())
    db = native.NativeIndex()
    transforms = frames.records()
    check(list(db.selected) == list(transforms), "Unexpected frame order or missing page")
    detector = wired.WiredDetector()
    start = time.monotonic()
    rows = []
    counts = Counter()
    for i, result in enumerate(detect(detector, db.selected, transforms), 1):
        rows.append(result)
        counts["pages"] += 1
        counts["candidates"] += len(result["candidates"])
        counts["empty"] += not result["candidates"]
        if i % 500 == 0:
            print(f"{i}/{len(transforms)} after {time.monotonic() - start:.1f} s", flush=True)
    check(
        counts["pages"] == len(transforms)
        and pins == code(*modules())
        and ref == sha((frames.OUT / "summary.json").read_bytes()),
        "Unexpected changes",
    )
    digest = publish(
        mode,
        OUT,
        dict(pages=rows),
        code=pins,
        frames=ref,
        counts=counts,
        detector=detector.provenance,
    )
    print(json.dumps(dict(receipt=digest, counts=counts), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    run(parser.parse_args().mode)
