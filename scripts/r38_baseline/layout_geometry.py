"""Transfer Flow slot displacements onto intact replay geometry.

Only whitespace may move. Components sharing an occupied interval on an axis
move rigidly on that axis. A cut between columns is local to a complete band
of rows, so a heading spanning several columns does not split a body row.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import isotonic_regression

from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    ContinuationPageBlueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import RealizationConfig
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroLayoutBlueprint

Blueprint = MacroLayoutBlueprint | ContinuationPageBlueprint
_CFG = RealizationConfig()
# Less than a millionth of one OCR pixel. Only used for floating-point checks.
_EPS = 1e-8


@dataclass(frozen=True)
class Placement:
    page: dict
    audit: dict


def _fit_direction(values, low, high, gap):
    """Clip each shift to the interval reachable from both adjacent chains."""
    path = np.r_[0.0, np.cumsum(gap)]
    # At group i, all future requirements |d[j]-d[i]| <= path[j]-path[i]
    # bound the shift. A second constraint comes from the chosen predecessor.
    right_max = np.minimum.accumulate((high + path)[::-1])[::-1] - path
    right_min = np.maximum.accumulate((low - path)[::-1])[::-1] + path
    out = np.empty_like(values)
    for i, value in enumerate(values):
        a, b = right_min[i], right_max[i]
        if i:
            a = max(a, out[i - 1] - gap[i - 1])
            b = min(b, out[i - 1] + gap[i - 1])
        if a > b + _EPS:
            raise ValueError("disconnected feasible interval")
        out[i] = min(b, max(a, value))
    return out


def _groups(boxes, axis):
    order = np.argsort(boxes[:, axis], kind="stable")
    lo = boxes[order, axis]
    hi = np.maximum.accumulate(boxes[order, axis + 2])
    # Coordinates are normalized to [0, 1]. A single binary64 step at
    # full page scale is not usable whitespace. Separate translations can
    # reverse such a gap when they round back to physical pixels.
    cuts = np.r_[0, np.flatnonzero(lo[1:] - hi[:-1] > np.spacing(1.0)) + 1]
    count = np.diff(np.r_[cuts, len(order)])
    return order, cuts, count, lo[cuts], hi[cuts + count - 1]


def _pitch_request(wanted, count, delta, low, high):
    """Approximate the least-squares target before the exact feasibility pass."""
    # Dykstra projections. Adding cumulative travel converts one set of
    # difference bounds to an increasing sequence. Subtraction gives the
    # opposite bound. The third projection handles locked rows and margins.
    path = np.r_[0.0, np.cumsum(delta)]
    x = wanted.copy()
    a, b, c = np.zeros((3, len(x)))
    # 16 sweeps recovered the same number of covers as 24 through 96 on the
    # 200-row spacing pilot. Final correctness does not depend on convergence.
    for _ in range(16):
        y = isotonic_regression(x + a + path, weights=count).x - path
        a += x - y
        z = isotonic_regression(y + b - path, weights=count, increasing=False).x + path
        b += y - z
        x = np.clip(z + c, low, high)
        c += z - x
    return x


def _shifts(boxes, goals, held, axis, spacing):
    order, cuts, count, left, right = _groups(boxes, axis)
    wanted = np.add.reduceat(goals[order, axis], cuts) / count
    locked = np.logical_or.reduceat(held[order], cuts)
    # Keep both narrow gaps and adjacent row pitches. Margins and horizontal
    # gaps use whitespace bounds. Expansion is bounded symmetrically.
    flex = 1 - spacing
    gap = left[1:] - right[:-1]
    delta = flex * gap
    low = np.where(locked, 0.0, -flex * left)
    high = np.where(locked, 0.0, flex * (1 - right))
    values = wanted
    if axis == 1 and len(delta):
        centers = (boxes[order, 1] + boxes[order, 3]) / 2
        pitch = np.minimum.reduceat(centers, cuts)[1:] - np.maximum.reduceat(centers, cuts)[:-1]
        delta = np.minimum(flex * pitch, spacing * gap)
        values = _pitch_request(wanted, count, delta, low, high)
    forward = _fit_direction(values, low, high, delta)
    reverse = _fit_direction(values[::-1], low[::-1], high[::-1], delta[::-1])[::-1]
    # The feasible set is convex. Averaging avoids privileging the first end.
    shift = (forward + reverse) * 0.5
    # Subtracting nearly equal cumulative gaps can lose an ulp on an exact
    # page boundary. Enforce the group interval before moving any member.
    if np.any((shift < low - _EPS) | (shift > high + _EPS)):
        raise ValueError("shift outside feasible interval")
    shift = np.clip(shift, low, high)
    # Stay on the feasible ray if competing requests make it miss the target.
    power = np.dot(shift * count, shift)
    if power:
        shift *= np.clip(np.dot(shift * count, wanted) / power, 0, 1)
    if np.any(np.abs(np.diff(shift)) > delta + _EPS):
        raise ValueError("whitespace change exceeds bound")
    out = np.empty(len(order))
    out[order] = np.repeat(shift, count)
    return out, order, cuts


def _targets(boxes, source, proposal, pins):
    """Return displacement requests and a separate union of every pinned footprint."""
    if type(source) is not type(proposal):
        raise ValueError("page and blueprint types differ")
    if isinstance(source, MacroLayoutBlueprint):
        old, new = source.fine_slots, proposal.fine_slots
    else:
        old, new = source.slots, proposal.slots
    if set(old) != set(new) or not set(pins).issubset(old):
        raise ValueError("inconsistent layout slots")
    active = [k for k in old if old[k].present and (new[k].present or k in pins)]
    requests = np.zeros((len(boxes), 2))
    if not active:
        return requests, np.zeros(len(boxes), bool), np.zeros(len(boxes), bool)
    src = np.asarray([old[k].as_rect() for k in active])
    dst = np.asarray([(old[k] if k in pins else new[k]).as_rect() for k in active])
    if not np.all(np.isfinite([src, dst])):
        raise ValueError("nonfinite anchor")
    centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    inside = np.all(
        (centers[:, None] >= src[None, :, :2]) & (centers[:, None] <= src[None, :, 2:]),
        axis=2,
    )
    # A broad pinned area always wins over a narrower movable child. Otherwise
    # choose the most specific common footprint. This never changes ownership.
    locked = inside @ np.array([k in pins for k in active])
    covered = inside.any(axis=1)
    areas = np.prod(src[:, 2:] - src[:, :2], axis=1)
    choice = np.argmin(np.where(inside, areas, np.inf), axis=1)
    delta = dst - src
    requests[:] = ((delta[:, :2] + delta[:, 2:]) * 0.5)[choice]
    requests[locked | ~covered] = 0.0
    return requests, locked, covered


def _bands(source, boxes, order, cuts):
    # Keep content columns together across lines. Boundaries can only be placed
    # in measured whitespace, never through an existing physical row.
    if isinstance(source, MacroLayoutBlueprint):
        slots = source.fine_slots
        starts = [
            slots[k].y1
            for k in ("shipper", "consignee", "notify", "vessel_voyage")
            if slots[k].present
        ]
        starts.extend([source.row_hints.seam_y, source.row_hints.footer_y])
    else:
        # Continuation tables must keep the same columns across their full body.
        starts = []
    boundaries = {0, len(order)}
    for y in starts:
        boundaries.add(int(cuts[np.argmin(abs(boxes[order[cuts], 1] - y))]))
    boundaries = sorted(boundaries)
    for start, stop in pairwise(boundaries):
        yield order[start:stop]


def _intersections(boxes):
    """List physical intersecting pairs with their areas in square pixels."""
    a, b = np.triu_indices(len(boxes), k=1)
    size = np.minimum(boxes[a, 2:], boxes[b, 2:]) - np.maximum(boxes[a, :2], boxes[b, :2])
    return np.where(np.all(size > _EPS, axis=1), size[:, 0] * size[:, 1], 0.0)


def place(
    pages: tuple[dict, ...],
    source: Blueprint,
    proposal: Blueprint,
    pins: tuple[str, ...],
    literal_pins: tuple[set[int], ...],
) -> tuple[Placement, ...]:
    """Solve one geometry for all fills. No page text enters the joint solver."""
    if len(pages) not in (1, 2):
        raise ValueError("expected one fill or a pair")
    frame = np.array([pages[0]["width"], pages[0]["height"]], dtype=float)
    if not np.isfinite(frame).all() or (frame <= 0).any():
        raise ValueError("invalid page size")
    if any([p["width"], p["height"]] != frame.tolist() for p in pages[1:]):
        raise ValueError("paired fills have different page frames")
    inputs = [np.asarray([r["box"] for r in p["regions"]], dtype=float) for p in pages]
    if any(a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all() for a in inputs):
        raise ValueError("invalid page geometry")
    # A gap is usable only if BOTH fills permit it. This keeps repeated
    # captions and other shared rectangles at identical coordinates even
    # when one shipment needs extra wrapped lines.
    raw = np.concatenate(inputs)
    dims = raw[:, 2:] - raw[:, :2]
    if (dims <= 0).any() or (raw[:, :2] < 0).any() or (raw[:, 2:] > frame).any():
        raise ValueError("invalid source box")
    boxes = raw / np.tile(frame, 2)
    goal, lock, covered = _targets(boxes, source, proposal, pins)
    offset = 0
    for arr, indices in zip(inputs, literal_pins, strict=True):
        for index in indices:
            if not pins or not 0 <= index < len(arr):
                raise ValueError("invalid literal pin")
            lock[offset + index] = True
            goal[offset + index] = 0.0
        offset += len(arr)
    y, order, cuts = _shifts(boxes, goal, lock, 1, _CFG.min_spacing_y_scale)
    x = np.empty(len(y))
    for ix in _bands(source, boxes, order, cuts):
        x[ix] = _shifts(boxes[ix], goal[ix], lock[ix], 0, _CFG.min_x_scale)[0]
    # Prevent a heading and its column on opposite sides of a horizontal
    # band boundary from drifting apart by more than one printed line height.
    height = min(np.median(a[:, 3] - a[:, 1]) for a in inputs)
    flex = 1 - _CFG.min_x_scale
    common = (
        0.0
        if lock.any()
        else np.clip(goal[:, 0].mean(), -flex * boxes[:, 0].min(), flex * (1 - boxes[:, 2].max()))
    )
    half_line = height / (2 * frame[0])
    x = np.clip(x, common - half_line, common + half_line)
    change = np.column_stack((x, y)) * frame
    offsets = np.cumsum([0, *(len(a) for a in inputs)])
    result = []
    for i, page in enumerate(pages):
        ix = slice(offsets[i], offsets[i + 1])
        result.append(
            _materialize(page, frame, raw[ix], change[ix], goal[ix], lock[ix], covered[ix])
        )
    return tuple(result)


def _materialize(page, frame, raw, change, goal, lock, covered):
    dims = raw[:, 2:] - raw[:, :2]
    height = np.median(dims[:, 1])
    final = raw + np.tile(change, 2)
    if (final[:, :2] < 0).any() or (final[:, 2:] > frame).any():
        raise ValueError("placement left page")
    if np.any(change[lock] != 0):
        raise ValueError("broken pin")
    error = np.abs(final[:, 2:] - final[:, :2] - dims)
    if error.max() > _EPS:
        raise ValueError("text dimensions changed")
    old, new = _intersections(raw), _intersections(final)
    if not np.array_equal(old > 0, new > 0) or not np.allclose(old, new, rtol=0, atol=_EPS):
        raise ValueError("overlap pair or intersection changed")
    output = dict(
        page,
        regions=[
            dict(region, box=box.tolist())
            for region, box in zip(page["regions"], final, strict=True)
        ],
    )
    displacement = np.linalg.norm(change, axis=1) / height
    wanted = goal * frame
    scale = np.sqrt(len(raw)) * height
    audit = {
        "regions": len(raw),
        "pinned": int(lock.sum()),
        "covered": int(covered.sum()),
        "movedHalfLine": int((displacement >= 0.5).sum()),
        "movedAnchorsHalfLine": int(((displacement >= 0.5) & covered).sum()),
        "relativeSpreadLines": float(np.max(np.ptp(change, axis=0)) / height),
        "relativeXLines": float(np.ptp(change[:, 0]) / height),
        "relativeYLines": float(np.ptp(change[:, 1]) / height),
        "meanShiftLines": float(np.mean(displacement)),
        "initialRmsLines": float(np.linalg.norm(wanted) / scale),
        "remainingRmsLines": float(np.linalg.norm(change - wanted) / scale),
        "overlapPairs": int((old > 0).sum()),
        "newOverlapPairs": 0,
        "maxExtentErrorPx": float(error.max()),
        "brokenPins": 0,
    }
    return Placement(output, audit)


def cover_hold(audit: dict, pins: tuple[str, ...]) -> str | None:
    """Require a measurable intervention beyond translating a whole page."""
    if pins and not audit["pinned"]:
        return "missing_printed_pins"
    if audit["movedAnchorsHalfLine"] == 0:
        return "no_material_anchor_motion"
    if audit["relativeSpreadLines"] < 1:
        return "less_than_one_line_relative_motion"
    if audit["remainingRmsLines"] >= audit["initialRmsLines"]:
        return "no_anchor_improvement"
    return None
