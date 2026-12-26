"""Conditional allocation corrections on unruled sides of development proposals.

Return an overlay keyed to immutable canonical IDs. No observed rule, captured
stroke length, physical box, ownership, orientation or writable target changes.
An assignment envelope is allowed to end at a different location from a rule.
There is no claim of a unique physical boundary on blank paper.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from scripts.r38_supervision.store import check, encode, sha

from . import geometry_checks as checks
from . import ink, ink_layout
from .ink_layout import SIDES


def _strip(rect, slot, cut):
    strip = rect.copy()
    strip[slot % 2] = min(rect[slot], cut)
    strip[slot % 2 + 2] = max(rect[slot], cut)
    return strip


def _roi(rect):
    x, y, u, v = ink_layout._outer(rect)
    return np.s_[y:v, x:u]


def _projection(rect, axis, weak):
    x, y, u, v = ink_layout._outer(rect)
    return weak[:, x:u].any(axis=1) if axis else weak[y:v, :].any(axis=0)


def _local(view, x, y, u, v):
    left, top = view[1].start, view[0].start
    return np.s_[y - top : v - top, x - left : u - left]


def _extend(base, i, slot, weak, dark, points):
    """Minimum whole-pixel expansion through attributable ink to open air."""
    rect = base.rects[i]
    own = base.own[i]
    sign = 1 if slot >= 2 else -1
    minimum = int(sign * np.ceil(np.max(sign * base.boxes[own, slot])))
    # Both samples straddling a cut must be paper. Never walk through a
    # foreign cell, unassigned mark or a competing native envelope.
    projection = _projection(rect, slot % 2, weak)
    cuts = np.flatnonzero(~(projection[:-1] | projection[1:])) + 1
    feasible = cuts[cuts * sign >= minimum * sign]
    if not len(feasible):
        return "no_clear_cut"
    cut = int(feasible[0] if sign > 0 else feasible[-1])
    strip = _strip(rect, slot, cut)
    if checks.intersects(base.rects, strip).any():
        return "other_region"
    foreign = checks.intersects(base.boxes, strip)
    foreign[own] = False
    if foreign.any():
        return "other_detection"
    roi = _roi(strip)
    n, components = cv2.connectedComponents(weak[roi].view(np.uint8), connectivity=8)
    supported = np.zeros(n, bool)
    support = []
    for idx in own:
        # Count support only at actual owned polygon centers in this strip.
        # A rotated rectangle envelope alone does not establish attribution.
        xy = points[idx]
        pos, mask, _, _ = ink._samples(xy)
        x = max(pos[1].start, roi[1].start)
        y = max(pos[0].start, roi[0].start)
        u = min(pos[1].stop, roi[1].stop)
        v = min(pos[0].stop, roi[0].stop)
        if x >= u or y >= v:
            continue
        selected = mask[_local(pos, x, y, u, v)]
        supported[components[_local(roi, x, y, u, v)][selected]] = True
        if dark[y:v, x:u][selected].any():
            support.append(idx)
    if not support or not supported[1:].all():
        return "unattributed_mark"
    return dict(
        kind="extend_to_clear_cut",
        cells=[(i, slot)],
        cut_px=cut,
        minimum_px=minimum,
        dark_native_ids=support,
        linked_components=n - 1,
    )


def _separate(base, i, j, weak):
    """Resolve two overlapping open sides by removing paper only.

    Use the closest minimax integer cut in the original overlap. The overlap
    bounds, not the chosen point on a blank interval, are the observations.
    """
    alternatives = []
    for axis in (0, 1):
        a, b = sorted([i, j], key=lambda k: base.rects[k, axis])
        u, v = base.rects[a], base.rects[b]
        if not (u[axis] < v[axis] < u[axis + 2] < v[axis + 2]):
            continue
        if not (
            checks.available(base.regions[a], SIDES[axis + 2])
            and checks.available(base.regions[b], SIDES[axis])
        ):
            continue
        if base.boxes[base.own[a], axis + 2].max() >= base.boxes[base.own[b], axis].min():
            continue
        # Removing only empty strips gives a monotone test. Find the full
        # interval of integral, two-sided clear cuts without a fixed gap guess.
        low = int(np.ceil(v[axis]))
        high = int(np.floor(u[axis + 2]))
        if high < low:
            continue
        first = _projection(u, axis, weak)
        second = _projection(v, axis, weak)
        lo = first[low - 1 : int(np.ceil(u[axis + 2]))]
        hi = second[int(np.floor(v[axis])) : high + 1]
        cut_lo = low if not lo.any() else low + int(np.flatnonzero(lo)[-1]) + 1
        cut_hi = high if not hi.any() else int(np.floor(v[axis])) + int(np.flatnonzero(hi)[0]) - 1
        cut_lo = max(cut_lo, int(np.ceil(base.boxes[base.own[a], axis + 2].max())))
        cut_hi = min(cut_hi, int(np.floor(base.boxes[base.own[b], axis].min())))
        if cut_hi < cut_lo:
            continue
        midpoint = round((u[axis + 2] + v[axis]) / 2)
        cut = min(cut_hi, max(cut_lo, midpoint))
        cells = [(a, axis + 2), (b, axis)]
        if any(
            checks.intersects(base.boxes, _strip(base.rects[k], slot, cut)).any()
            for k, slot in cells
            if base.rects[k, slot] != cut
        ):
            continue
        if any(
            weak[_roi(_strip(base.rects[k], slot, cut))].any()
            for k, slot in cells
            if base.rects[k, slot] != cut
        ):
            continue
        check(
            not first[cut - 1 : cut + 1].any() and not second[cut - 1 : cut + 1].any(),
            "Separator lacks clearance",
        )
        alternatives.append(
            dict(kind="separate_on_paper", cells=cells, cut_px=cut, corridor_px=[cut_lo, cut_hi])
        )
    return alternatives[0] if len(alternatives) == 1 else "no_unique_clear_axis"


def _candidates(base, page, proposal, image, report):
    grouped = defaultdict(list)
    for line in report["lines"]:
        for side, s in line["sides"].items():
            grouped[base.index[line["region_id"]], SIDES.index(side)].append(s["status"])
    extensions = []
    for (i, slot), statuses in sorted(grouped.items()):
        if not checks.available(base.regions[i], SIDES[slot]):
            yield "not_open"
        elif not (set(statuses) & {"dark_beyond_boundary", "crossing_dark_component"}):
            yield "no_dark_overrun"
        else:
            extensions.append((i, slot))
    overlaps = [hit["regions"] for hit in report["overlaps"] if hit["above_gate"]]
    if not (extensions or overlaps):
        return
    weak, dark = ink._contrast(
        image, proposal["pixel_audit"]["page_bg_lab"], report["probe_height_px"]
    )
    if extensions:
        m = np.asarray(page["deskew_M_fwd"])
        points = [
            np.asarray(line["polygon_raw"]) @ m[:, :2].T + m[:, 2] for line in page["ocr_lines"]
        ]
        for i, slot in extensions:
            yield _extend(base, i, slot, weak, dark, points)
    for a, b in overlaps:
        yield _separate(base, base.index[a], base.index[b], weak)


def _groups(proposals):
    """Apply connected seams together, including one box facing two columns.

    A pair alone can temporarily exchange the sort order of tied column
    tops even when the complete cut preserves it. Assess the whole seam.
    """
    refs = defaultdict(list)
    for n, edit in enumerate(proposals):
        for i, _ in edit["cells"]:
            refs[i].append(n)
    seen = set()
    for n in range(len(proposals)):
        if n in seen:
            continue
        pending = [n]
        group = []
        while pending:
            k = pending.pop()
            if k not in seen:
                seen.add(k)
                group.append(k)
                for i, _ in proposals[k]["cells"]:
                    pending.extend(refs.pop(i, ()))
        yield [proposals[k] for k in sorted(group)]


def analyze(page, proposal, image, ink_result):
    """Propose independent side corrections. Preserve all prior review flags.

    Use the direct result from ink.analyze. validate() fully replays it on
    untrusted records. Caller runs scope.Inventory.guard before use. No input
    is altered. Values are pixel-edge coordinates on the deskewed canvas.
    """
    checks.bind(page, proposal, image, ink_result)
    base = checks.Baseline(page, proposal)
    held = Counter()
    proposals = []
    choices = defaultdict(set)
    for edit in _candidates(base, page, proposal, image, ink_result):
        if isinstance(edit, str):
            held[edit] += 1
            continue
        proposals.append(edit)
        for i, slot in edit["cells"]:
            choices[i].add((slot, edit["cut_px"]))
    # At most one displaced side per region. Never move an adjacent corner
    # based on evidence sampled before the first movement.
    accepted = []
    rects = base.rects.copy()
    for group in _groups(proposals):
        if any(len(choices[i]) > 1 for change in group for i, _ in change["cells"]):
            held["competing_motion"] += len(group)
            continue
        updated = rects.copy()
        for change in group:
            for i, slot in change["cells"]:
                updated[i, slot] = change["cut_px"]
        reason = base.guard(updated)
        if reason:
            held[reason] += len(group)
            continue
        rects = updated
        for change in group:
            detail = {k: v for k, v in change.items() if k != "cells"}
            detail["sides"] = [
                dict(
                    region_id=base.regions[i]["id"],
                    side=SIDES[slot],
                    original_px=base.rects[i, slot].item(),
                )
                for i, slot in change["cells"]
            ]
            accepted.append(detail)
    check(base.guard(rects) is None, "Interacting geometry adjustments")
    return dict(
        proposal_sha256=proposal["proposal_sha256"],
        ink_sha256=sha(encode(ink_result)),
        training_approved=False,
        scope="conditional_allocation_only",
        physical_strokes_changed=False,
        writable_area_claimed=False,
        before=base.summary(base.rects),
        after=base.summary(rects),
        changes=accepted,
        held_counts=dict(sorted(held.items())),
        allocation_px={
            r["id"]: rects[i].tolist()
            for i, r in enumerate(base.regions)
            if not np.array_equal(rects[i], base.rects[i])
        },
    )


def validate(page, proposal, image, ink_result, result):
    """Reject stale or altered evidence, including stale abstentions."""
    measured = ink.analyze(page, proposal, image)
    check(encode(ink_result) == encode(measured), "Changed ink evidence")
    expected = analyze(page, proposal, image, measured)
    check(encode(result) == encode(expected), "Changed geometry evidence")
