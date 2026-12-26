"""Re-read candidate packets independently of the placement solver.

Check the physical observation itself. The neural proposal, intermediate boxes
and the solver's own notion of success cannot substitute for the printed result.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from scripts.r38_baseline.layout_sources import Bank, distinct, key_of, pinned_mentions
from scripts.r38_baseline.native_render import rows

# Tolerances only absorb floating-point arithmetic on measured OCR pixels.
_TOL = 1e-8


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _position_audit(before, after, anchors, pins):
    _check(
        (before["width"], before["height"], before["index"])
        == (after["width"], after["height"], after["index"]),
        "changed page frame",
    )
    old, new = before["regions"], after["regions"]
    _check(
        [(r["index"], r["text"]) for r in old] == [(r["index"], r["text"]) for r in new],
        "changed ordered OCR",
    )
    boxes = np.asarray([z["box"] for z in old], dtype=float)
    changed = np.asarray([z["box"] for z in new], dtype=float)
    delta = changed - boxes
    _check(np.abs(delta[:, :2] - delta[:, 2:]).max() < _TOL, "changed text size")
    # Check every ordered pair of regions. Overlapping rows must retain
    # their vertical offsets and any original left-to-right separation.
    i, j = np.triu_indices(len(old), 1)
    for axis in (1, 0):
        gap = np.maximum(boxes[i, axis], boxes[j, axis]) - np.minimum(
            boxes[i, axis + 2], boxes[j, axis + 2]
        )
        overlap = gap <= 0
        _check(
            np.all(np.abs(delta[i[overlap], axis] - delta[j[overlap], axis]) < _TOL),
            "formerly connected intervals moved apart",
        )
        first = boxes[i, axis] < boxes[j, axis]
        a = np.where(first, i, j)[~overlap]
        b = np.where(first, j, i)[~overlap]
        # Native reflow can leave a one-ulp gap (~1e-13 px). Subtracting
        # translated coordinates may round that gap to exact contact.
        remaining = changed[b, axis] - changed[a, axis + 2]
        _check(np.all(remaining >= 0), "reversed interval order")
        _check(np.all(remaining[gap[~overlap] > _TOL] > 0), "whitespace lost")
        i, j = i[overlap], j[overlap]
    height = np.median(boxes[:, 3] - boxes[:, 1])
    spread = np.ptp(delta[:, :2], axis=0)
    _check(spread[0] <= height + _TOL, "horizontal drift beyond one line")
    if before["index"] == 0:
        _check(spread.max() >= height - _TOL, "insufficient relative cover motion")
    mapped = {}
    pinned = 0
    for earlier, later in zip(old, new, strict=True):
        src, dst = tuple(earlier["box"]), tuple(later["box"])
        _check(mapped.setdefault(src, dst) == dst, "split identical source footprint")
        x = (src[0] + src[2]) / 2 / before["width"]
        y = (src[1] + src[3]) / 2 / before["height"]
        if any(
            anchors[k].present
            and anchors[k].x1 <= x <= anchors[k].x2
            and anchors[k].y1 <= y <= anchors[k].y2
            for k in pins
        ):
            _check(src == dst, "printed pin moved")
            pinned += 1
    _check(not pins or pinned, "no occupied pin")
    return mapped, {
        "pages": 1,
        "regions": len(old),
        "pinned": pinned,
        "touchingOrOverlappingPairs": len(i),
        "continuationsWithoutMotion": int(before["index"] > 0 and np.abs(delta).max() < _TOL),
    }


def audit_build(bank: Bank, donors: Path, folder: Path, masks: dict) -> dict:
    """Compare every selected region with the native record and every shared fill."""
    reserved = {}
    for item in rows(donors / "reserve.jsonl"):
        reserved[item["documentId"]] = item
    by_id = {}
    for item in rows(folder / "layouts.jsonl"):
        key = item["layoutId"]
        _check(key not in by_id, "duplicate layout")
        by_id[key] = item
    attempts = {a["layoutId"]: a for a in rows(folder / "attempts.jsonl") if a["hold"] is None}
    _check(by_id.keys() == attempts.keys(), "orphan layout or approval")
    seen = [set(), set(), set()]
    for item in rows(donors / "native.jsonl"):
        for bucket, key in zip(seen, key_of(item), strict=True):
            bucket.add(key)
    cohorts = defaultdict(list)
    for out in rows(folder / "layout.jsonl"):
        for bucket, key in zip(seen, key_of(out), strict=True):
            _check(key not in bucket, "repeated row, bill, or raw text")
            bucket.add(key)
        cohorts[out["layoutId"]].append(out)
    _check(by_id.keys() == cohorts.keys(), "orphan candidate")
    counts = Counter()
    plans = Counter()
    for layout_id, cohort in cohorts.items():
        proposal = by_id[layout_id]
        receipt = attempts[layout_id]
        parent = proposal["sourceDocumentId"]
        anchors = bank.covers[parent].fine_slots
        plan = proposal["pinPlan"]
        _check(len(cohort) == (2 if plan else 1), "partial or overfull cohort")
        _check([out["parentDocumentId"] for out in cohort] == receipt["members"], "broken lineage")
        if plan:
            _check(distinct(*cohort), "duplicate paired content")
            counts["inpaintPairs"] += 1
        plans[plan or proposal["layoutBranch"]] += 1
        first = {}
        for j, out in enumerate(cohort):
            for field in ("layoutBranch", "pinPlan", "sourceDocumentId"):
                _check(out[field] == proposal[field] == receipt[field], "inconsistent cohort")
            original = reserved.pop(out["parentDocumentId"])
            for field in ("sourceDocumentId", "target", "joinedRawText", "joinedRawTextSha256"):
                _check(out[field] == original[field], "changed replay identity or target")
            _check(
                serialize(pages_from_record(out), geometry="none") == out["joinedRawText"],
                "changed raw serialization",
            )
            _check(len(out["pages"]) == len(proposal["proposal"]), "changed page count")
            counts["rows"] += 1
            for old, new in zip(original["pages"], out["pages"], strict=True):
                pins = masks[plan] if plan and old["index"] == 0 else ()
                mapping, stats = _position_audit(old, new, anchors, pins)
                mentions = pinned_mentions(original, pins)
                counts["witnessedRegions"] += len(mentions)
                for index in mentions:
                    _check(old["regions"][index] == new["regions"][index], "literal anchor moved")
                counts.update(stats)
                i = old["index"]
                if j == 0:
                    first[i] = mapping
                else:
                    common = first[i].keys() & mapping.keys()
                    counts["sharedFootprints"] += len(common)
                    counts["pairPagesWithoutSharedFootprints"] += int(not common)
                    _check(
                        all(first[i][k] == mapping[k] for k in common), "shared geometry changed"
                    )
    return {**counts, "layoutCounts": dict(plans)}
