"""Measure optical skew and preserve reversible native coordinates on primary pages."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import deskew, native
from .store import ROOT, address, check, code, manifest, publish, read_checked, sha, table

OUT = ROOT / "frames"


def image(p):
    raw = read_checked(p["raster_path"], p["raster_sha256"])
    bgr = cv2.imdecode(
        np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    check(bgr is not None, "Undecodable verified frame")
    return bgr


def projection(frame, lines):
    """Project all four corners. A rotated AABB alone is not invertible."""
    w, h = frame["width_raw"], frame["height_raw"]
    corners = np.array([line["box_raw"] for line in lines] + [[0, 0, w, h]], dtype=np.float64)
    xy = corners[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    fwd = np.array(frame["deskew_M_fwd"])
    inv = np.array(frame["deskew_M_inv"])
    mapped = xy @ fwd[:, :2].T + fwd[:, 2]
    restored = mapped @ inv[:, :2].T + inv[:, 2]
    error = float(np.abs(restored - xy).max())
    check(
        error < 1e-5
        and (mapped >= -1e-5).all()
        and (mapped <= np.array(frame["deskew_wh"]) + 1e-5).all(),
        "Nonreversible or cropped canvas",
    )
    aabb = np.concatenate((mapped[:-1].min(axis=1), mapped[:-1].max(axis=1)), axis=1)
    return error, mapped[:-1], aabb


def aligned(page, frame):
    check(
        (page["source_sha256"], page["source_page_index"]) == address(frame)
        and all(page[k] == frame[k] for k in ("raster_sha256", "width_raw", "height_raw")),
        "Detached native frame",
    )
    error, corners, boxes = projection(frame, page["ocr_lines"])
    check(abs(error - frame["inverse_error_px"]) < 1e-8, "Transform changed")
    lines = [
        dict(line, box_deskewed=box, raw_box_corners_deskewed=quad)
        for line, quad, box in zip(page["ocr_lines"], corners.tolist(), boxes.tolist(), strict=True)
    ]
    return {
        **page,
        **{k: v for k, v in frame.items() if k not in ("sha256", "page_index")},
        "ocr_lines": lines,
    }


def analyze(p):
    cv2.setNumThreads(1)
    data = deskew.analyze(image(p))
    return dict(
        data,
        sha256=p["sha256"],
        page_index=p["page_index"],
        raster_sha256=p["raster_sha256"],
        training_approved=False,
    )


def modules():
    return [sys.modules[__name__], native, deskew]


def records():
    info = manifest(OUT, modules())
    check(
        info["native"] == sha((native.OUT / "summary.json").read_bytes()), "Native release changed"
    )
    rows = table(OUT, "pages.jsonl", info["files"])
    result = {address(row): row for row in rows}
    check(len(result) == len(rows) == info["counts"]["pages"], "Duplicate or missing page")
    return result


def run(mode, workers):
    check(0 < workers <= len(os.sched_getaffinity(0)), "Invalid worker count")
    cv2.setNumThreads(1)
    pins = code(*modules())
    ref = sha((native.OUT / "summary.json").read_bytes())
    db = native.NativeIndex()
    begin = time.monotonic()
    pages = []
    review = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for i, (key, frame) in enumerate(
            zip(db.selected, pool.map(analyze, db.selected.values()), strict=True), 1
        ):
            check(address(frame) == key, "Worker misalignment")
            item = db.get(key)
            check(
                (item["width_raw"], item["height_raw"])
                == (frame["width_raw"], frame["height_raw"]),
                "Raster and observation differ",
            )
            frame["inverse_error_px"] = projection(frame, item["ocr_lines"])[0]
            pages.append(frame)
            review.update(frame["review_reasons"])
            if i % 250 == 0:
                print(f"{i}/{len(db.pages)} after {time.monotonic() - begin:.1f} s", flush=True)
    check(
        pins == code(*modules()) and ref == sha((native.OUT / "summary.json").read_bytes()),
        "Implementation or inputs changed during processing",
    )
    counts = dict(
        pages=len(pages),
        applied=sum(p["deskew_applied"] for p in pages),
        no_bow_measurement=sum(p["bow_curvature_norm"] is None for p in pages),
        review=sum(bool(p["review_reasons"]) for p in pages),
        reasons=review,
        max_inverse_error_px=max(p["inverse_error_px"] for p in pages),
    )
    digest = publish(
        mode,
        OUT,
        dict(pages=pages, review=[p for p in pages if p["review_reasons"]]),
        code=pins,
        native=ref,
        counts=counts,
        opencv=cv2.__version__,
        numpy=np.__version__,
    )
    print(json.dumps(dict(receipt=digest, counts=counts), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    run(args.mode, args.workers)
