"""Independent evidence on existing R38 rotations. This stage never changes a transform.

The locked estimator compares a projection peak to the median over a broad
search. On dense legal pages the winning angle can barely improve on identity
at 900 px and lose decisively at higher resolution. Compare those two hypotheses
directly. Independently estimate the inclination of printed glyphs on the raw
and replayed rasters, pairing observations by the original OCR line index.

These are review triggers. A clerk entry and its form can have different tilts.
Neither a glyph vote nor a PDF text matrix proves how to deskew a whole page.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import batched

import cv2
import numpy as np

from . import deskew, frames, native, store, vectors, vectors_native
from .store import address, check, sha

OUT = store.ROOT / "skew_audit"


def _modules():
    return [sys.modules[__name__], deskew, frames, native, vectors, vectors_native]


def _parents():
    return {
        stage.OUT.name: sha((stage.OUT / "summary.json").read_bytes())
        for stage in (native, frames, vectors)
    }


def _slope(x, y, width):
    """Median inclination across distant component pairs in one native text line."""
    # Eight marks permit two groups of four. Require at least six long chords
    # so a single narrow cluster or punctuation pair cannot define a baseline.
    if len(x) < 8:
        return None
    i, j = np.nonzero(x[:, None] - x[None, :] > 0.30 * width)
    if len(i) < 6:
        return None
    gradient = np.median((y[i] - y[j]) / (x[i] - x[j]))
    return float(np.degrees(np.arctan(gradient)))


def _glyphs(gray, indices, boxes):
    """Estimate printed slopes without using OCR polygon angles or recognized strings."""
    # At panel resolution, a local text-line-sized window separates ink from
    # shaded paper. Keep low-contrast absence explicit rather than extrapolating.
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 13
    )
    stats = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:, :4].astype(float)
    stats[:, :2] += stats[:, 2:] / 2
    stats = stats[stats[:, 1].argsort()]
    cy = stats[:, 1]
    slopes = {}
    for idx, (x1, y1, x2, y2) in zip(indices, boxes, strict=True):
        width, height = x2 - x1, y2 - y1
        # Use long horizontal lines. A one-pixel rise over 100 px is ~0.57
        # degrees. Shorter lines give a poor test of the 0.50 degree gate.
        if width < max(100, 5 * height):
            continue
        lo = cy.searchsorted(y1, side="right")
        hi = cy.searchsorted(y2)
        x, y, w, h = stats[lo:hi].T
        # Size bounds in line-height units exclude dots, walls and merged words.
        use = (
            (x > x1)
            & (x < x2)
            & (h > 0.30 * height)
            & (h <= 1.10 * height)
            & (w >= 0.03 * height)
            & (w <= 1.80 * height)
        )
        slope = _slope(x[use], y[use], width)
        if slope is not None:
            slopes[idx] = slope
    return slopes


def _stats(values):
    return dict(
        median_deg=float(np.median(values)),
        p90_abs_deg=float(np.percentile(np.abs(values), 90)),
    )


def _compare(raw, replay):
    ids = sorted(raw.keys() & replay.keys())
    if not ids:
        return None
    before = np.asarray([raw[i] for i in ids])
    after = np.asarray([replay[i] for i in ids])
    return dict(
        native_indices=ids,
        raw=_stats(before),
        rectified=_stats(after),
        improved=int((np.abs(after) < np.abs(before)).sum()),
        worsened=int((np.abs(after) > np.abs(before)).sum()),
    )


def _regressed(pair):
    """Require a majority plus concordant median and tail deterioration."""
    before, after = pair["raw"], pair["rectified"]
    return (
        pair["worsened"] * 2 > len(pair["native_indices"])
        and abs(after["median_deg"]) > max(deskew._ROTATE_ABOVE_DEG, abs(before["median_deg"]))
        and after["p90_abs_deg"] > before["p90_abs_deg"]
    )


def _strength(binary):
    w = binary.shape[1]
    result = 0
    for i in range(3):
        strip = binary[:, w * i // 3 : w * (i + 1) // 3]
        diff = np.diff(strip.sum(axis=1, dtype=np.int32)).astype(np.int64)
        result += int(diff @ diff)
    return result


def _scales(gray, angle):
    """Compare the *same* two angles at each available resolution. Never upscale."""
    rows = []
    # The original 900 px search, then 1200 px and 1700 px probes. A 0.30
    # degree tilt spans roughly 1, 1.5 and 2 pixels per portrait-page strip.
    for side in (900, 1200, 1700):
        small = deskew._reduce(gray, side)
        h, w = small.shape
        if rows and rows[-1]["wh"] == [w, h]:
            continue
        ink = cv2.subtract(cv2.medianBlur(small, 21), small)
        binary = cv2.threshold(ink, 22, 1, cv2.THRESH_BINARY)[1]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        rotated = cv2.warpAffine(binary, matrix, (w, h), flags=cv2.INTER_NEAREST)
        rows.append(dict(wh=[w, h], identity=_strength(binary), proposed=_strength(rotated)))
    check(rows[0]["proposed"] >= rows[0]["identity"], "Recorded Radon winner failed replay")
    return rows


def _upright_text(payload):
    """Count active, painting text objects with exactly horizontal displayed baselines."""
    total = upright = 0
    for obj in payload["objects"]:
        if obj["kind"] != "text" or not obj["active"] or obj["render_mode"] in (3, 7):
            continue
        matrix = vectors_native.compose(payload["frame"]["pdf_to_raster"], obj["ctm"])
        total += 1
        upright += matrix[0] != 0 and matrix[1] == 0
    return dict(active_text=total, horizontal=upright)


def _row(frame, evidence, reasons):
    return dict(
        sha256=frame["sha256"],
        page_index=frame["page_index"],
        raster_sha256=frame["raster_sha256"],
        review_reasons=sorted(set(frame["review_reasons"]) | set(reasons)),
        audit_reasons=sorted(reasons),
        evidence=evidence,
        training_approved=False,
    )


def _inspect(task):
    selected, frame, vector, lines = task
    image = frames.image(selected)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    check(gray.shape == (frame["height_raw"], frame["width_raw"]), "Detached raster size")
    indices = [line["native_idx"] for line in lines]
    raw = _glyphs(gray, indices, [line["box_raw"] for line in lines])
    evidence = dict(
        raw_glyph_lines=len(raw),
        raw_glyph_stats=_stats(list(raw.values())) if raw else None,
        rectified_glyph_lines=None,
        paired=None,
        projection_scores=None,
        image_free_pdf=None,
    )
    reasons = []
    if frame["deskew_applied"]:
        _, _, boxes = frames.projection(frame, lines)
        rectified = cv2.cvtColor(deskew.rectify(image, frame), cv2.COLOR_BGR2GRAY)
        replay = _glyphs(rectified, indices, boxes)
        pair = _compare(raw, replay)
        evidence.update(rectified_glyph_lines=len(replay), paired=pair)
        if pair and _regressed(pair):
            reasons.append("skew_paired_glyph_regression")
        if frame["skew_source"] == "radon":
            scores = _scales(gray, frame["optical_skew_deg"])
            evidence["projection_scores"] = scores
            if len(scores) > 1 and all(r["proposed"] < r["identity"] for r in scores[1:]):
                reasons.append("skew_projection_reversal")
            if not pair:
                reasons.append("skew_radon_no_paired_glyphs")
        counts = vector["counts"]
        if counts.get("text", 0) > counts.get("invisible_text", 0) and not counts.get("image"):
            text = _upright_text(vectors.read_page(vector))
            evidence["image_free_pdf"] = text
            if text["active_text"] and text["active_text"] == text["horizontal"]:
                reasons.append("skew_horizontal_pdf_text")
    return _row(frame, evidence, reasons)


def _tasks(db, transforms, vector_index):
    for key, frame in transforms.items():
        selected = db.selected[key]
        vector = vector_index.pages[key]
        check(
            selected["raster_sha256"] == vector["raster_sha256"] == frame["raster_sha256"]
            and frame["training_approved"] is False,
            "Skew audit input mismatch",
        )
        if frame["deskew_applied"] or frame["review_reasons"]:
            # Use only reasonably recognized lines for glyph evidence. Keep
            # their native positions across both measurements, including gaps.
            lines = [
                dict(native_idx=o["native_idx"], box_raw=o["box_raw"])
                for o in db.get(key)["ocr_lines"]
                if o["conf"] >= 0.5
            ]
            yield selected, frame, vector, lines


def _validate(rows, transforms):
    check([address(r) for r in rows] == list(transforms), "Changed skew audit order or coverage")
    for row in rows:
        frame = transforms[address(row)]
        check(
            row["training_approved"] is False
            and row["raster_sha256"] == frame["raster_sha256"]
            and row["review_reasons"] == sorted(set(frame["review_reasons"] + row["audit_reasons"]))
            and (row["evidence"] is not None)
            == (frame["deskew_applied"] or bool(frame["review_reasons"])),
            "Missing skew evidence or changed review scope",
        )


def records():
    meta = store.manifest(OUT, _modules())
    check(meta["parents"] == _parents(), "Stale skew audit")
    rows = store.table(OUT, "pages.jsonl", meta["files"])
    _validate(rows, frames.records())
    return {address(r): r for r in rows}


def run(mode, workers):
    check(0 < workers <= len(os.sched_getaffinity(0)), "Invalid worker count")
    cv2.setNumThreads(1)
    pins, parents = store.code(*_modules()), _parents()
    db, transforms, vector_index = native.NativeIndex(), frames.records(), vectors.VectorIndex()
    check(
        list(db.selected) == list(transforms) and vector_index.pages.keys() == transforms.keys(),
        "Mismatched skew audit population",
    )
    tested = {}
    with ProcessPoolExecutor(workers) as pool:
        for batch in batched(_tasks(db, transforms, vector_index), workers * 8):
            for task, row in zip(batch, pool.map(_inspect, batch), strict=True):
                check(address(row) == address(task[1]), "Unexpected measurement order")
                tested[address(row)] = row
    rows = [
        tested[key] if key in tested else _row(frame, None, []) for key, frame in transforms.items()
    ]
    _validate(rows, transforms)
    check(pins == store.code(*_modules()) and parents == _parents(), "Changed audit inputs")
    counts = dict(
        pages=len(rows),
        inspected=len(tested),
        rotations=sum(f["deskew_applied"] for f in transforms.values()),
        upstream_review=sum(bool(f["review_reasons"]) for f in transforms.values()),
        review=sum(bool(r["review_reasons"]) for r in rows),
        audit_reasons=Counter(reason for r in rows for reason in r["audit_reasons"]),
    )
    digest = store.publish(
        mode,
        OUT,
        dict(pages=rows),
        code=pins,
        parents=parents,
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
