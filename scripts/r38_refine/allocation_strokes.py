"""Conditional V7 border classes at already supported physical centers.

Raster thickness does not identify a PDF stroke class. Reconstruct the native
stripe at its tested span. Admit contiguous pieces and coincident overdraw only
when every contributor has the same width, the union stays in that class and
the original raster corroborates a single stripe. Keep separated rails, clipped
footprints and scans without native evidence unlabelled.

The caller authenticates the original allocation, input records and position
decisions. No target, asset or position changes here.
"""

from __future__ import annotations

import math
import sys
from collections import Counter

from scripts.r38_supervision import pixels_lines, pixels_support, vectors_native
from scripts.r38_supervision.store import check

from . import allocation_ruled, allocation_support, drawn_edges, masks, rule_audit, verified_rules


def modules():
    return [
        sys.modules[__name__],
        allocation_ruled,
        allocation_support,
        drawn_edges,
        masks,
        pixels_lines,
        pixels_support,
        rule_audit,
        vectors_native,
        verified_rules,
    ]


def _plan(p, m, o, frame, data):
    check(
        p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        == m["rules"]["proposal_sha256"]
        and not frame.moved.intersection(frame.eligible),
        "Detached stroke inputs",
    )
    if p["raster_only"] or p["deskew_applied"] or p["form_style"] == "borderless_overlay":
        return
    order = data["region_order"]
    tokens = dict(zip(order, data["regions"][: len(order)], strict=True))
    check(
        tokens.keys() == frame.boxes.keys() and len(tokens) == len(order), "Wrong stroke inventory"
    )
    for r, b, local in zip(
        p["regions"], m["rules"]["regions"], o["local"]["rules"]["regions"], strict=True
    ):
        rid = r["id"]
        check(rid == b["id"] == local["id"], "Detached stroke region")
        if rid not in frame.eligible or not (
            frame.boxes[rid] == o["screen"]["boxes"][rid] == r["box_norm_canonical"]
        ):
            continue
        token = tokens[rid]
        for j, side in enumerate(masks.SIDES):
            if token["mask"]["border_" + side]:
                continue
            e = r["edge_details"][side]
            band = b["edges"][side]
            if (
                e["status"] != "observed"
                or "vector_conflict" in e
                or not (e.get("vector_matches") or band["paths"])
                or band["status"] not in ("weak_or_open", "dark_band")
            ):
                continue
            prior = local["edges"][side]
            missing = (rid, side) in frame.requested
            if missing:
                if r["vlm_borders"][side] is not True:
                    continue
            elif prior["status"] != "paired_raster":
                continue
            else:
                check(
                    prior["coordinate_mask"]
                    and not prior["weight_mask"]
                    and token["mask"][masks.XY[j]]
                    and token["values"][masks.XY[j]] == frame.boxes[rid][j],
                    "Detached paired position",
                )
            yield rid, j, e, band, missing


def needs_assets(p, m, o, frame, data):
    """Filter before loading original raster and vector assets."""
    return next(_plan(p, m, o, frame, data), None) is not None


def _clear(clips, inverse, key, axis, low, high, a, b):
    """Enclose the tested stripe (including antialias fringe) in each parent clip."""
    corners = [
        vectors_native.point(inverse, *((t, x) if axis else (x, t)))
        for x in (low, high)
        for t in (a, b)
    ]
    count = 0
    for level in range(1, len(key) + 1):
        obj = clips.objects[key[:level]]
        if not obj["active"] or (level < len(key) and obj["kind"] != "form"):
            return False
        if not obj.get("clips_parent"):
            continue
        points = corners
        if level > 1:
            parent = clips.objects[key[: level - 1]]["ctm"]
            if not vectors_native._det(parent):
                return False
            mapping = vectors_native._inverse(parent)
            points = [vectors_native.point(mapping, *p) for p in corners]
        xs, ys = zip(*points, strict=True)
        bbox = min(xs), min(ys), max(xs), max(ys)
        for clip in obj["clips_parent"]:
            if not drawn_edges._contains(clip, bbox):
                return False
            count += 1
    return count > 0


def _stripe(clips, inverse, axis, size, e):
    """Verify every indexed, parallel drawing over this span, including fragments."""
    lo, hi = e["span_px"]
    x = e["canonical_px"]
    intervals = []
    nominal = set()
    centers = []
    refs = []
    clipped = 0
    dashed = e["weight"] == "dashed"
    for start, stop, c, obj in clips.rules[axis]:
        a, b = max(start, lo), min(stop, hi)
        width = obj["width_px"]
        if a >= b or abs(c - x) > size * rule_audit._RADIUS:
            continue
        if width is not None and width > allocation_ruled._MAX_WIDTH:
            if obj["kind"] == "fill":
                continue
            return "broad_stroke", None
        key = tuple(obj["object_id"])
        path = clips.objects[key]
        rgba = obj["rgba"]
        if (
            obj["p1"][axis] != obj["p2"][axis]
            or obj["dashed"] != dashed
            or (path["stroked"] and path["fill_mode"])
            or rgba is None
            or rgba[3] != 255
            or min(rgba[:3]) >= 255 - rule_audit._DARK
        ):
            return "ambiguous_paint", None
        if obj["clipped"]:
            # Allow the full raster width tolerance, half at each edge.
            # A device hairline can cover as many as _WIDTH_PX pixels.
            radius = ((width or verified_rules._WIDTH_PX) + verified_rules._WIDTH_PX) / 2
            if not _clear(clips, inverse, key, axis, c - radius, c + radius, a, b):
                return "unconfirmed_clip", None
            clipped += 1
        intervals.append((a, b))
        centers.append(c)
        nominal.add((obj["width_pt"], width))
        refs.append(dict(object_id=list(key), kind=obj["kind"], center_px=c, span_px=[a, b]))
    if len(nominal) != 1:
        return "missing_or_mixed_width", None
    # A missing middle interval cannot be made up by either endpoint.
    intervals.sort()
    begin, end = intervals[0]
    for a, b in intervals[1:]:
        if a > end:
            return "disconnected_paths", None
        end = max(b, end)
    if end - begin < verified_rules._PATH_SPAN * (hi - lo):
        return "short_declaration", None
    points, width = nominal.pop()
    weight = pixels_lines.stroke(points)
    spread = max(centers) - min(centers)
    # A device hairline has no physical width for an envelope calculation.
    # Otherwise require a common interior and preserve the class at both
    # the individual and maximum combined thicknesses.
    if spread and (
        width is None
        or spread >= width
        or pixels_lines.stroke(points * (1 + spread / width)) != weight
    ):
        return "separate_or_wider_rails", None
    return "declared", dict(
        paths=refs,
        clipped_paths=clipped,
        width_pt=points,
        width_px=width,
        center_spread_px=spread,
        weight="dashed" if dashed else weight,
    )


def _side(page, image, clips, inverse, j, e, band):
    axis = j % 2
    n = page["deskew_wh"][axis]
    x = e["canonical_px"]
    lo, hi = e["span_px"]
    extent = hi - lo
    check(
        band["span_source"] == "original_search"
        and band["span_px"] == e["span_px"]
        and band["source_weight"] == e["weight"]
        and band["source_status"] == e["status"]
        and math.isclose(x, band["query_px"], abs_tol=math.ulp(float(n)), rel_tol=0),
        "Detached stroke extent",
    )
    reason, proof = _stripe(clips, inverse, axis, n, e)
    if proof is None:
        return reason, None
    centers = [x, e["measured_px"], *(w["center_px"] for w in proof["paths"])]
    widths = [e["width_px"], proof["width_px"] or 0]
    if band["status"] == "dark_band":
        centers.append(band["center_px"])
        widths.append(band["band_px"][1] - band["band_px"][0])
    if max(widths) - min(widths) > verified_rules._WIDTH_PX:
        return "width_conflict", None
    if "corroborated_pt" in e and (
        e["corroborated_pt"] != round(proof["width_pt"], 5) or e["weight"] != proof["weight"]
    ):
        return "prior_class_conflict", None
    signal, profile = allocation_ruled._profile(page, image, axis, x, e["span_px"])
    if proof["weight"] == "dashed":
        if signal != "periodic" or band["paths"]:
            return "dash_conflict", None
        reason = "periodic_path"
    else:
        if (
            signal != "continuous"
            or min(e["support_px"], profile["supported_px"]) < verified_rules._SUPPORT * extent
        ):
            return "insufficient_single_stripe", None
        centers.append(profile["profile_center_px"])
        reason = "single_path" if len(proof["paths"]) == 1 else "coherent_paths"
    centers.append(profile["run_center_px"])
    spread = max(centers) - min(centers)
    if spread > min(verified_rules._PIXEL, n * verified_rules._SHARED):
        return "center_conflict", None
    return reason, dict(proof, profile=profile, spread_px=spread, band=band["status"])


def analyze(p, m, o, page, image, *, frame, data, positions, vector):
    """Additional positive border weights only. No vote on any unsupported position."""
    allocation_support.bind_image(image, page, m)
    clips = drawn_edges._Clips(vector, page, p)
    counts = Counter()
    approved = []
    accepted = {}
    for pos in positions:
        key = pos["id"], pos["side"]
        check(
            key in frame.requested
            and key not in accepted
            and pos["source"] in ("ruled", "open")
            and pos["evidence"]["accepted"] is True,
            "Unbound stroke location",
        )
        accepted[key] = pos["source"]
    for rid, j, e, band, missing in _plan(p, m, o, frame, data):
        side = masks.SIDES[j]
        if missing and accepted.get((rid, side)) != "ruled":
            counts["no_supported_drawn_position"] += 1
            continue
        if not clips.allowed:
            counts["unverified_pdf"] += 1
            continue
        check(
            page["deskew_applied"] is False
            and page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
            and p["deskew_wh"] == page["deskew_wh"]
            and band["query_px"] == frame.boxes[rid][j] * p["deskew_wh"][j % 2],
            "Detached stroke center",
        )
        reason, proof = _side(page, image, clips, vector["frame"]["raster_to_pdf"], j, e, band)
        counts[reason] += 1
        if proof:
            approved.append(
                dict(
                    id=rid,
                    side=side,
                    reason=reason,
                    source="ruled" if missing else "paired_raster",
                    **proof,
                )
            )
    return dict(regions=approved, diagnostics=dict(counts))
