"""Private inverse checks of Flow V7 physical rule evidence.

analyze(page, proposal, image, vector, wired) expects the aligned page, current
hash-bound proposal, verified deskewed BGR, selected VectorIndex.get result and
wired candidate list in the same frame. The caller verifies the three original
assets, Inventory.guard permission and candidate order. No reader intent,
occupied-text mask or directional
CIELAB profile participates in the dark-run test.

All coordinates are continuous pixel edges on deskew_wh. Opposing centers give
stroke-center distances, never writable space. A four-sided detection can be
part of a larger cell, a graphic, a continuation or a misdetection. Overlap and
absence of native text imply neither membership nor blankness. An unconfirmed
side is not evidence that the side is open. Approval is always withheld.
"""

from __future__ import annotations

import math
from collections import Counter

import cv2
import numpy as np

from scripts.r38_supervision import extents
from scripts.r38_supervision import wired as detector
from scripts.r38_supervision.pixels_lines import stroke
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import check, encode, sha

_SIDES = ("left", "top", "right", "bottom")
# Query the V7 shared-wall tolerance in the dimension normal to each edge.
# Retain the actual offsets. This is a local audit, not a resnapper.
_RADIUS = 0.003
# The original long-edge probe trims at most 5% per end. Require one PDF
# declaration to span that interior. Near-axis drift and raster comparisons
# use the same two-pixel envelope as the vector evidence stage.
_OVERLAP = 0.90
_AGREEMENT_PX = 2
# Conservative dark-run screen, evaluated against PDF-supported edges and
# displaced strips. Each sample has to beat both flanks by >20 gray levels
# (about 8% of full scale). Allow interruptions over at most 1/5 of the run.
_DARK = 20
_SUPPORT = 0.80
# At normal offsets 3..7 on BOTH sides, require a contiguous bright triplet.
# The opening takes the largest minimum over the three possible triplets.
_TRIPLET = np.ones((3, 1), np.uint8)
_REACH = 7


def _profile(gray, axis, x, span, *, radius=_RADIUS, dark=_DARK, support=_SUPPORT):
    """Return one continuous dark band or abstain. A sample is one pixel column/row."""
    view = gray.T if axis == 0 else gray
    lo, hi = map(round, span)
    n = len(view)
    a = max(_REACH, math.ceil(x - n * radius - 0.5))
    b = min(n - _REACH, math.floor(x + n * radius - 0.5) + 1)
    result = dict(center_px=None, peak_samples=None, span_px=[lo, hi])
    # Eight pixels is the minimum short rule supported by our PDF index.
    if not 0 <= lo < hi <= view.shape[1] or hi - lo < 8 or b <= a:
        return dict(result, status="insufficient_support")
    roi = view[a - _REACH : b + _REACH, lo:hi]
    flanks = cv2.morphologyEx(roi, cv2.MORPH_OPEN, _TRIPLET)
    both = cv2.min(flanks[2 : 2 + b - a], flanks[12 : 12 + b - a])
    diff = cv2.subtract(both, roi[_REACH:-_REACH])
    counts = np.count_nonzero(diff > dark, axis=1)
    result["peak_samples"] = int(counts.max())
    active = np.flatnonzero(counts >= support * (hi - lo))
    if not len(active):
        return dict(result, status="weak_or_open")
    if active[-1] - active[0] + 1 != len(active):
        return dict(result, status="multiple_bands")
    start = int(active[0]) + a
    stop = int(active[-1]) + a + 1
    result.update(center_px=(start + stop) / 2, band_px=[start, stop])
    return dict(result, status="dark_band")


def _declarations(index):
    """Keep local visible-color candidates only. A declared hairline has no fixed px width."""
    eligible = ([], [])
    excluded = Counter()
    for axis, rules in enumerate(index.rules):
        for start, stop, x, obj in rules:
            rgba = obj["rgba"]
            if obj["clipped"]:
                excluded["clipped"] += 1
            elif obj["dashed"]:
                excluded["dashed"] += 1
            elif rgba is None or rgba[3] != 255 or min(rgba[:3]) >= 255 - _DARK:
                excluded["color"] += 1
            elif obj["width_px"] is not None and obj["width_px"] > 8:
                # The calibrated profile excludes blobs at least 9 pixels wide.
                excluded["broad_panel"] += 1
            else:
                eligible[axis].append((start, stop, x, obj))
    return eligible, dict(excluded)


def _paths(rules, size, x, span):
    lo, hi = span
    if hi - lo < 8:
        return []
    matches = {}
    for start, stop, center, obj in rules:
        if abs(center - x) > size * _RADIUS:
            continue
        overlap = min(stop, hi) - max(start, lo)
        if overlap < _OVERLAP * (hi - lo):
            continue
        key = (center, obj["width_px"], obj["width_pt"])
        if key not in matches:
            matches[key] = dict(
                center_px=center,
                width_px=obj["width_px"],
                width_pt=obj["width_pt"],
                weight=stroke(obj["width_pt"]),
                witnesses=[],
            )
        matches[key]["witnesses"].append(
            dict(
                object_id=list(obj["object_id"]),
                kind=obj["kind"],
                span_px=[start, stop],
                overlap=overlap / (hi - lo),
            )
        )
    return list(matches.values())


def _edge(gray, rules, axis, x, span):
    profile = _profile(gray, axis, x, span)
    normal = gray.shape[1 - axis]
    candidates = _paths(rules[axis], normal, x, profile["span_px"])
    center = profile["center_px"]
    if not candidates:
        status = "no_matching_declaration"
    elif len(candidates) > 1:
        status = "multiple_declarations"
    elif center is None:
        status = "no_unique_dark_band"
    elif abs(center - candidates[0]["center_px"]) > _AGREEMENT_PX:
        status = "displaced"
    else:
        # A zero-width PDF hairline requests a device-specific stroke.
        # Apply the same two-pixel tolerance as the first physical check.
        apparent = profile["band_px"][1] - profile["band_px"][0]
        width = candidates[0]["width_px"]
        difference = apparent if width is None else abs(apparent - width)
        status = "corroborated" if difference <= _AGREEMENT_PX else "width_conflict"
    return dict(profile, query_px=x, pdf_status=status, paths=candidates)


def _dimensions(edges):
    """Two independent opposite-edge tests. Never copy a reader dimension."""
    out = {}
    for i, label in enumerate(("width", "height")):
        a, b = edges[_SIDES[i]], edges[_SIDES[i + 2]]
        measured = a["center_px"] is not None and b["center_px"] is not None
        width = b["center_px"] - a["center_px"] if measured else None
        confirmed = a["pdf_status"] == b["pdf_status"] == "corroborated"
        pdf = b["paths"][0]["center_px"] - a["paths"][0]["center_px"] if confirmed else None
        if not measured:
            status = "unresolved"
        elif a["band_px"][1] >= b["band_px"][0] or (pdf is not None and pdf <= 0):
            status = "crossed_or_coincident"
            width = pdf = None
        else:
            status = "pdf_and_dark_bands" if confirmed else "dark_bands_only"
        out[label] = dict(status=status, dark_px=width, pdf_px=pdf)
    return out


def _region(r, gray, rules):
    audit = {}
    reasons = []
    rect = [v * n for v, n in zip(r["box_norm_canonical"], gray.shape[::-1] * 2, strict=True)]
    for i, name in enumerate(_SIDES):
        original = r["edge_details"][name]
        axis = i % 2
        # An ownership conflict prevents the original search. In that case
        # query the full proposed edge and mark it as a different interval.
        if original["status"] == "ownership_conflict":
            span = rect[1 - axis], rect[3 - axis]
            source = "proposed_interval"
        else:
            span = original["span_px"]
            source = "original_search"
        edge = _edge(gray, rules, axis, rect[i], span)
        center = edge["center_px"]
        weight = original["weight"]
        verdict = "no_independent_band"
        if center is not None:
            if weight == "none":
                verdict = "band_near_open_side"
            elif weight is None:
                verdict = "band_near_unresolved_side"
            elif abs(center - rect[i]) > _AGREEMENT_PX:
                verdict = "different_position"
            elif edge["pdf_status"] == "corroborated" and edge["paths"][0]["weight"] != weight:
                verdict = "different_weight"
            else:
                verdict = "position_supported"
        if verdict not in ("position_supported", "no_independent_band"):
            reasons.append(f"{name}:{verdict}")
        if edge["pdf_status"] in ("width_conflict", "multiple_declarations", "displaced"):
            reasons.append(f"{name}:{edge['pdf_status']}")
        audit[name] = dict(
            edge,
            span_source=source,
            source_status=original["status"],
            source_weight=weight,
            comparison=verdict,
        )
    return dict(id=r["id"], edges=audit, dimensions=_dimensions(audit), review_reasons=reasons)


def _detected(gray, rect):
    """Require a unique band at all four edges. Reject collapse and broad gaps."""
    edges = {}
    for i, side in enumerate(_SIDES):
        axis = i % 2
        hit = _profile(gray, axis, rect[i], (rect[1 - axis], rect[3 - axis]))
        if hit["center_px"] is None:
            return None, "incomplete_bands"
        edges[side] = hit
    # The supported strips must remain distinct. No positive interior can
    # be located between a wide stroke and another measurement of itself.
    if any(edges[_SIDES[i]]["band_px"][1] >= edges[_SIDES[i + 2]]["band_px"][0] for i in (0, 1)):
        return None, "overlapping_bands"
    return edges, "four_bands"


def _relations(rect, boxes, ids, polygons, centers):
    x, y, u, v = rect
    size = (u - x) * (v - y)
    inside = ((centers >= (x, y)) & (centers <= (u, v))).all(axis=1)
    touches = ((polygons[:, :2] < (u, v)) & (polygons[:, 2:] > (x, y))).all(axis=1)
    overlaps = []
    if len(boxes):
        dim = np.minimum(boxes[:, 2:], (u, v)) - np.maximum(boxes[:, :2], (x, y))
        area = np.maximum(dim, 0).prod(axis=1)
        for i in np.flatnonzero(area):
            a, b, c, d = boxes[i]
            overlap = float(area[i])
            overlaps.append(
                dict(
                    id=ids[i],
                    iou=overlap / (size + (c - a) * (d - b) - overlap),
                    fraction_of_detection=overlap / size,
                )
            )
    return dict(
        native_centers=np.flatnonzero(inside).tolist(),
        envelope_intersections=np.flatnonzero(touches).tolist(),
        region_overlaps=overlaps if len(boxes) else None,
    )


def _rectangles(wired, gray, rules, regions, polygons, centers):
    groups = {}
    statuses = Counter()
    extent = gray.shape[::-1] * 2
    for j, d in enumerate(wired):
        box = [n * x for n, x in zip(extent, d["box_norm"], strict=True)]
        edges, status = _detected(gray, box)
        if edges is None:
            statuses[status] += 1
            continue
        rect = tuple(e["center_px"] for e in edges.values())
        groups.setdefault(rect, []).append(j)
    boxes = np.asarray([r["box_norm_canonical"] for r in regions]).reshape(-1, 4) * extent
    ids = [r["id"] for r in regions]
    found = []
    for rect, refs in groups.items():
        # Recheck on the measured span. A proposal may only cover the
        # middle portion of a longer side or have crossed multiple tracks.
        edges = {
            side: _edge(gray, rules, i % 2, rect[i], (rect[1 - i % 2], rect[3 - i % 2]))
            for i, side in enumerate(_SIDES)
        }
        if tuple(e["center_px"] for e in edges.values()) != rect:
            statuses["unstable_rectangle"] += len(refs)
            continue
        dims = _dimensions(edges)
        if any(d["status"] == "crossed_or_coincident" for d in dims.values()):
            statuses["conflicting_pdf_extent"] += len(refs)
            continue
        statuses["stable_rectangle"] += len(refs)
        found.append(
            dict(
                wired_indices=refs,
                scores=[wired[i]["score"] for i in refs],
                box_px=list(rect),
                edges=edges,
                dimensions=dims,
                all_pdf_corroborated=all(e["pdf_status"] == "corroborated" for e in edges.values()),
                **_relations(rect, boxes, ids, polygons, centers),
            )
        )
    check(statuses.total() == len(wired), "Incomplete detection inventory")
    return found, dict(statuses)


def _validate(page, proposal, image, vector, wired):
    binding = proposal["split_binding"]
    key = page["source_sha256"], page["source_page_index"]
    check(
        all(o["training_approved"] is False for o in (page, proposal, vector, binding))
        and key
        == (binding["sha256"], binding["page_index"])
        == (vector["sha256"], vector["page_index"])
        and binding["disposition"] in ("development", "boundary_review", "sparse_review")
        and binding["development_eligible"] is (binding["disposition"] == "development")
        and (binding["development_eligible"] or page["raster_only"] is False)
        and page["split"] in ("train", "expansion")
        and page["role"] == binding["role"]
        and vector["owner"] == binding["owner"]
        and page["use"] == binding["use"] == "bill"
        and page["split"] == binding["split"]
        and all(
            page[k] == proposal[k]
            for k in (
                "source_sha256",
                "source_page_index",
                "page_index",
                "deskew_wh",
                "deskew_M_fwd",
                "deskew_M_inv",
                "inverse_error_px",
                "pdf_id",
                "ocr_pipeline",
                "aspect_ratio",
            )
        )
        and all(
            page[k] == proposal[k] == vector[k]
            for k in (
                "raster_sha256",
                "page_sha256",
                "width_raw",
                "height_raw",
                "clockwise_degrees",
                "split",
                "use",
                "role",
                "raster_only",
            )
        )
        and proposal["proposal_sha256"]
        == sha(encode({k: v for k, v in proposal.items() if k != "proposal_sha256"}))
        and page["aspect_ratio"] == page["width_raw"] / page["height_raw"],
        "Detached or restricted rule evidence",
    )
    check(
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3),
        "Expected aligned BGR",
    )
    detector.validate_proposals(wired)
    failed = bool(proposal["reader_errors"])
    check(
        proposal["stage_status"] in ("reader_failed", "needs_review", "checks_passed_pending_audit")
        and failed == (proposal["regions"] is None) == (proposal["stage_status"] == "reader_failed")
        and (
            proposal["pixel_audit"] is None
            if failed
            else bool(proposal["regions"]) and proposal["pixel_audit"]["wired_cells"] == len(wired)
        ),
        "Invalid rule audit status or detached detector",
    )


def analyze(page: dict, proposal: dict, image: np.ndarray, vector: dict, wired: list) -> dict:
    """Return physical observations for one in-scope bill page, never a loss mask.

    Reader failures still have independently auditable strokes. Their regions
    and comparison results are null, with no synthetic empty page or negatives.
    """
    _validate(page, proposal, image, vector, wired)
    _, polygons, centers = extents._geometry(page)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    index = Corroboration(page, vector, None)
    rules, excluded = _declarations(index)
    regions = proposal["regions"]
    observations = [_region(r, gray, rules) for r in regions] if regions else None
    rectangles, counts = _rectangles(wired, gray, rules, regions or [], polygons, centers[:, :2])
    reasons = []
    if observations is None:
        reasons.append("reader_failed")
    elif any(r["review_reasons"] for r in observations):
        reasons.append("rule_comparison")
    if regions and any(not r["region_overlaps"] for r in rectangles):
        reasons.append("disjoint_rectangle")
    w, h = page["deskew_wh"]
    return dict(
        proposal_sha256=proposal["proposal_sha256"],
        deskewed_bgr_sha256=sha(memoryview(np.ascontiguousarray(image))),
        wired_sha256=sha(encode(wired)),
        training_approved=False,
        disposition=proposal["split_binding"]["disposition"],
        raw_aspect_ratio=page["aspect_ratio"],
        canvas_aspect_ratio=w / h,
        source_kind=vector["source_kind"],
        eligible_paths=sum(map(len, rules)),
        excluded_paths=excluded,
        regions=observations,
        rectangles=rectangles,
        detector_counts=counts,
        review_reasons=reasons,
    )
