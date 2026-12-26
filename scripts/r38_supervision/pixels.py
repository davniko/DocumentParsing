"""Deskewed pixel evidence for Flow V7. No writes, semantic relabeling or OCR repair.

Coordinates stay in one frame. A reader proposes a directed edge, physical
evidence locates a rule, and only facing, coextensive *ink* can be shared.
Unlike the exploratory probe, an edge may never consume its opposite edge
or cross a native text centre. A null result is an abstention with review
reasons, distinct from a measured absence of ink.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import pairwise

import cv2
import numpy as np

from .pixels_lines import Direction
from .pixels_support import Corroboration

# Box order is always [left, top, right, bottom].
_SIDES = ("left", "top", "right", "bottom")
_TABLES = {
    "cargo": ("cargo_header", "cargo_canvas"),
    "container": ("container_header", "container_schedule_band"),
    "freight": ("freight_charges", None),
}
_OWNERSHIP = ("static_line_ids", "clerk_line_ids", "mixed_line_ids")


def _box(box, width, height):
    if len(box) != 4 or any(type(v) not in (int, float) for v in box):
        raise ValueError("Invalid bounding box")
    x, y, u, v = box
    if not (0 <= x < u <= width and 0 <= y < v <= height):
        raise ValueError("Out-of-range or degenerate bounding box")


def _validate(page, regions, w, h):
    if page["deskew_wh"] != [w, h]:
        raise ValueError("Deskewed frame mismatch")
    lines, native, owners = {}, set(), {}
    for line in page["ocr_lines"]:
        i = line["native_idx"]
        if type(i) is not int or i < 0 or i in native:
            raise ValueError("Invalid native index")
        native.add(i)
        box = line["box_deskewed"]
        _box(box, w, h)
        if line["text"].strip():
            lines[i] = box
    for r in regions:
        key = r["id"]
        if key in owners:
            raise ValueError("Duplicate region")
        _box(r["box_1000"], 1000, 1000)
        if set(r["borders"]) != set(_SIDES) or any(
            x is not None and type(x) is not bool for x in r["borders"].values()
        ):
            raise ValueError("Expected boolean or null border proposals")
        owned = [i for k in _OWNERSHIP for i in r[k]] + r.get("unresolved_line_ids", [])
        if any(type(i) is not int or i not in lines for i in owned):
            raise ValueError("Invalid ownership reference")
        owners[key] = owned
        grouped = [i for g in r["table_column_headers"] for i in g]
        if (
            any(not g for g in r["table_column_headers"])
            or any(type(i) is not int or i not in owned for i in grouped)
            or len(grouped) != len(set(grouped))
        ):
            raise ValueError("Invalid column references")
    if Counter(i for ids in owners.values() for i in ids) != Counter(lines.keys()):
        raise ValueError("Nonblank native lines must partition exactly once")
    return lines, owners


def _paper(samples, percentile):
    lab = samples.reshape(-1, 3)
    level = np.percentile(lab[:, 0], percentile)
    # Median of the brighter subset is robust to sparse text, including
    # completely unrecognized ink. OpenCV encodes L* on [0,255].
    light, a, b = np.median(lab[lab[:, 0] >= level], axis=0).tolist()
    return np.array([light * 100 / 255, a - 128, b - 128])


def _text_mask(page, lines, width, height):
    """Keep bounding boxes for containment, but mask the actual ink polygons.

    On tilted scans the deskewed enclosing rectangle can cover a rule on a
    different row. Older pilot inputs have only the enclosing rectangles.
    """
    polygons = {
        r["native_idx"]: r["polygon_raw"]
        for r in page["ocr_lines"]
        if r["native_idx"] in lines and "polygon_raw" in r
    }
    mask = np.zeros((height, width), np.uint8)
    if polygons:
        if polygons.keys() != lines.keys():
            raise ValueError("Partial polygon coverage")
        matrix = np.asarray(page["deskew_M_fwd"], dtype=float)
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            raise ValueError("Invalid text transform")
        for i, poly in polygons.items():
            points = np.asarray(poly, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                raise ValueError("Invalid OCR polygon")
            xy = points @ matrix[:, :2].T + matrix[:, 2]
            rect = lines[i]
            if not (
                np.all(xy >= np.array(rect[:2]) - 1e-5) and np.all(xy <= np.array(rect[2:]) + 1e-5)
            ):
                raise ValueError("Detached OCR polygon")
            cv2.fillPoly(mask, [np.rint(xy).astype(np.int32)], 1)
        # Exclude a 2px OCR margin where anti-aliased rules touch text.
        return cv2.erode(mask, np.ones((5, 5), np.uint8)), "native_polygons"
    for box in lines.values():
        x, y, u, v = map(round, box)
        if u - x > 4 and v - y > 4:
            mask[y + 2 : v - 2, x + 2 : u - 2] = 1
    return mask, "enclosing_boxes"


def _fill(lab, box, paper, region):
    # Exclude perimeter strokes. The inner area must support at least
    # 12 x 12 pixels per the calibration probe.
    x, y, u, v = map(round, box)
    if u - x < 24 or v - y < 24:
        return None, None
    local = _paper(lab[y + 6 : v - 6 : 2, x + 6 : u - 6 : 2], 45)
    de = float(np.linalg.norm(local - paper))
    header = region["region_kind"] in ("cargo_header", "brand_header") or region[
        "semantic_role"
    ] in ("cargo_header", "container_header")
    if de >= 7 and not header and region["region_kind"] is None:
        return None, round(de, 3)
    style = "none" if de < 7 else ("shaded_header" if header else "light_tint")
    return style, round(de, 3)


def _side(scan, rect, slot, intent, own, other):
    """Bound the inner search by both cell and owned text centres."""
    n = slot % 2
    sign = -1 if slot < 2 else 1
    edge = rect[slot]
    span = rect[1 - n], rect[3 - n]
    total = len(scan.contrast)
    inner = (rect[n] + rect[n + 2]) / 2
    # Centres outside the reader box will fail the independent coverage
    # check. Their positions do not justify inventing a larger measured box.
    for box in own:
        mid = (box[n] + box[n + 2]) / 2
        if sign * (mid - inner) > 0 and sign * (edge - mid) > 0:
            inner = mid
    far = total if sign > 0 else 0
    for box in other:
        if box[1 - n] >= span[1] - 6 or box[3 - n] <= span[0] + 6:
            continue
        near = box[n if sign > 0 else n + 2]
        mid = (box[n] + box[n + 2]) / 2
        # A foreign OCR rectangle may straddle a real boundary. If the
        # proposed edge already touches its box, forbid moving beyond
        # its centre. Otherwise stop at the nearer edge of the rectangle.
        if sign * (near - edge) < 0:
            near = mid
        if sign * (near - inner) > 0 and sign * (far - near) > 0:
            far = near
    radius = max(24, round(0.024 * total))
    low = edge - sign * min(radius, abs(edge - inner))
    high = edge + sign * min(radius, sign * (far - edge))
    if sign * (high - low) <= 0:
        return {"weight": None, "status": "ownership_conflict"}
    result = scan.scan(
        sorted([low, high]),
        span,
        mode="edge",
        centre=edge,
        threshold=0.32 if intent is True else 0.55,
    )
    # Search a tight-to-text right or bottom edge out to the next foreign
    # text only if the reader identified a drawn edge.
    if intent is True and slot >= 2 and result["weight"] == "none":
        limit = min(far, edge + total * (0.42 if n == 0 else 0.25))
        if limit > high:
            ray = scan.scan([high, limit], span, mode="ray", centre=edge, threshold=0.45)
            result["outward_search"] = ray
            if ray["status"] == "observed":
                result = {**ray, "initial_peak": result["peak_continuity"]}
    if result["status"] == "observed":
        if sign * (result["measured_px"] - inner) <= 0:
            return {**result, "weight": None, "status": "centre_conflict"}
        result["canonical_px"] = result["measured_px"]
        result["inner_limit_px"] = inner
        result["outer_limit_px"] = far
    return result


def _share(regions, axis, dimension):
    """Align opposing edges only when measured strokes share a physical interval.

    Intersect intervals for every member to avoid single-link chaining to a
    separate rule or merging the two sides of a narrow cell. Use a measured
    coordinate, never an arbitrary midpoint between disconnected ink runs.
    """
    refs = []
    for r in regions:
        for slot in (axis, axis + 2):
            edge = r["edge_details"][_SIDES[slot]]
            if edge["status"] == "observed":
                refs.append((edge["measured_px"], slot, r, edge))
    groups = []
    # Start with the longest stroke. A wide upper cell may share its
    # baseline with several disjoint cells in the row below.
    for x, slot, region, edge in sorted(refs, key=lambda a: (-a[3]["support_px"], a[0])):
        support = max(1.0, edge["width_px"] / 2)
        lo, hi = edge["span_px"]
        for group in groups:
            if not all(
                abs(x - y) <= min(support, max(1.0, other["width_px"] / 2))
                for y, _, _, other in group
            ):
                continue
            if any(region is other_region for _, _, other_region, _ in group):
                continue
            if not any(
                other_slot != slot and min(hi, other["span_px"][1]) > max(lo, other["span_px"][0])
                for _, other_slot, _, other in group
            ):
                continue
            group.append((x, slot, region, edge))
            break
        else:
            groups.append([(x, slot, region, edge)])

    gaps = []
    for group in groups:
        if len(group) < 2:
            continue
        positions = [item[0] for item in group]
        before = (max(positions) - min(positions)) / dimension
        for x in positions:
            if all(
                edge["outer_limit_px"] <= x < edge["inner_limit_px"]
                if slot < 2
                else edge["inner_limit_px"] < x <= edge["outer_limit_px"]
                for _, slot, _, edge in group
            ):
                for _, slot, region, edge in group:
                    edge["canonical_px"] = x
                    region["bounds_px"][slot] = x
                break
        applied = [region["bounds_px"][slot] for _, slot, region, _ in group]
        gaps.append((before, (max(applied) - min(applied)) / dimension))
    return gaps


def _coverage(owners, lines, regions, extent):
    spills, strict = [], []
    for r in regions:
        rect = r["bounds_px"]
        for i in owners[r["id"]]:
            box = lines[i]
            outside = max(
                (a - b) * sign / n
                for a, b, sign, n in zip(rect, box, (1, 1, -1, -1), extent, strict=True)
            )
            if outside > 0:
                strict.append(i)
            if outside > 0.012:
                spills.append(i)
    total = len(lines)
    return {
        "nonblank_lines": total,
        "strict_spills": strict,
        "strict_full_in_pct": 100 * (total - len(strict)) / total if total else None,
        "post_snap_spills": spills,
        "post_snap_full_in_pct": 100 * (total - len(spills)) / total if total else None,
        "tolerance_norm": 0.012,
    }


def _internal_rules(spans, scan):
    """Audit possible OCR merges, never split or guess additional columns.

    A strong vertical stroke well inside a header group, continuing beyond
    the glyphs by at least the minimum measurable tick length, is suspicious.
    Looking only through the group itself also detects guilloches on H05.
    """
    internal = []
    for k, (left, top, right, bottom) in enumerate(spans):
        x, y = round(left) + scan.shift, round(top)
        u, v = round(right) - scan.shift, round(bottom)
        if u <= x or v - y < 8 or v + 8 > scan.opened.shape[1]:
            continue
        body = scan.opened[x:u, y:v].mean(axis=1)
        tail = scan.thin[x:u, v : v + 8].mean(axis=1)
        # Require the ordinary 55% rule continuity and the strong-colour
        # threshold on both sides of the glyph boundary. On H05 decorative
        # security ink crosses a few groups but has median dE only 7-11.
        for i in np.flatnonzero((body >= 0.55) & (tail >= 0.55)):
            row = scan.contrast[x + i]
            if min(np.median(row[y:v]), np.median(row[v : v + 8])) > 14:
                internal.append(
                    {"k": k, "x_px": int(i) + x, "continuity": round(float(body[i]), 4)}
                )
    return internal


def _columns(header, body, lines, v, witnesses):
    """Independent header and body tests, including open semantic columns."""
    groups = header["table_column_headers"]
    if not groups:
        return [], [], []
    if len(groups) > 7:
        return None, [], []
    spans = []
    for group in groups:
        boxes = [lines[i] for i in group]
        spans.append([f(b[k] for b in boxes) for k, f in enumerate((min, min, max, max))])
    if any(a[0] >= b[0] for a, b in pairwise(spans)):
        return None, [], []
    combined = header["semantic_role"] == "freight_charges"
    # Probe the band occupied by the actual header OCR, excluding any
    # spanning title. Keep all body samples below this band.
    start = min(s[1] for s in spans) - 4
    end = max(s[3] for s in spans) + (8 if combined else 16)
    h = v.contrast.shape[1]
    band = max(0, start), min(h, end)
    if combined:
        lower = end, header["bounds_px"][3]
    elif body is not None:
        lower = max(end + 6, body["bounds_px"][1]), body["bounds_px"][3]
    else:
        lower = None
    width = len(v.contrast)
    cols = [
        dict(k=0, x_start=spans[0][0] / width, hdr_left_divider="none", body_left_divider="none")
    ]
    evidence = []
    for k in range(1, len(groups)):
        left, right = spans[k - 1][2], spans[k][0]
        if right <= left:
            tick = divider = {"status": "overlapping_header_text", "weight": None}
        else:
            # Search through the gap up to the exact OCR edge. Tight boxes
            # can touch a tick (G03/H01). The text mask excludes their ink.
            gap = [left - 2, right + 2]
            tick = v.scan(gap, band, mode="tick", threshold=0.58)
            if lower is None or lower[1] - lower[0] < v.kernel:
                divider = {"status": "insufficient_body", "weight": None}
            else:
                divider = v.scan(gap, lower, mode="body", threshold=0.55)
            witnesses.compare_rule(0, tick)
            witnesses.compare_rule(0, divider)
        x = right
        if tick["status"] == "observed":
            x = tick["measured_px"]
        elif divider["status"] == "observed":
            x = divider["measured_px"]
        if tick["status"] == divider["status"] == "observed":
            delta = abs(tick["measured_px"] - divider["measured_px"])
            if delta > max(tick["width_px"], divider["width_px"]) + 1:
                x = None  # The schema cannot encode two separate tracks.
        cols.append(
            dict(
                k=k,
                x_start=x / width if x is not None else None,
                hdr_left_divider=tick["weight"],
                body_left_divider=divider["weight"],
            )
        )
        evidence.append({"k": k, "header": tick, "body": divider})
    starts = [c["x_start"] for c in cols if c["x_start"] is not None]
    if any(a >= b for a, b in pairwise(starts)):
        return None, evidence, []
    return cols, evidence, _internal_rules(spans, v)


def measure_page(image_bgr, page, regions, *, dpi=None, vectors=None, wired=None):
    """Measure a deskewed BGR page without mutating its reader or OCR records.

    Pass actual effective raster dpi if known. Raster appearance is calibrated
    to the probe's normalized page width. Source DPI can reflect a scanner's
    oversized PDF canvas rather than physical paper. It is recorded separately.
    A vector payload must match the source, page, raster digest and raw frame.
    """
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or min(image_bgr.shape[:2]) < 2
    ):
        raise ValueError("Expected a nonempty uint8 BGR page")
    h, w = image_bgr.shape[:2]
    extent = [w, h, w, h]
    lines, owners = _validate(page, regions, w, h)
    if dpi is not None and (type(dpi) not in (int, float) or not math.isfinite(dpi) or dpi <= 0):
        raise ValueError("Invalid effective DPI")
    calibration = w / 8.27
    if 2 * max(7, round(9 * calibration / 200) | 1) >= min(w, h):
        raise ValueError("Raster too small for directional contrast samples")
    witnesses = Corroboration(page, vectors, wired)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    paper = _paper(lab[::4, ::4], 40)
    mask, mask_kind = _text_mask(page, lines, w, h)
    scans = [Direction.from_lab(lab, mask, calibration, vertical) for vertical in (True, False)]
    result, review = [], set()
    for r in regions:
        proposal = [v / 1000 for v in r["box_1000"]]
        rect = [v * n for v, n in zip(proposal, extent, strict=True)]
        own = {i: lines[i] for i in owners[r["id"]]}
        other = [b for i, b in lines.items() if i not in own]
        measured = []
        edges = {}
        for slot, side in enumerate(_SIDES):
            detail = _side(scans[slot % 2], rect, slot, r["borders"][side], own.values(), other)
            witnesses.compare_rule(slot % 2, detail)
            if detail["weight"] is None:
                review.add("pixel_border_unresolved")
            if "vector_conflict" in detail:
                review.add("pixel_vector_conflict")
            edges[side] = detail
            measured.append(detail.get("canonical_px", rect[slot]))
        _box(measured, w, h)
        result.append(
            {
                **r,
                "vlm_borders": r["borders"],
                "borders": {side: d["weight"] for side, d in edges.items()},
                "box_norm_raw_vlm": proposal,
                "bounds_px": measured,
                "edge_details": edges,
            }
        )
    gaps = _share(result, 0, w) + _share(result, 1, h)
    if any(after > 0 for _, after in gaps):
        review.add("pixel_shared_wall_conflict")
    audit = _coverage(owners, lines, result, extent)
    weights = Counter()
    for r in result:
        _box(r["bounds_px"], w, h)
        canonical = [v / n for v, n in zip(r["bounds_px"], extent, strict=True)]
        r["box_norm_canonical"] = canonical
        r["fill_style"], r["fill_de"] = _fill(lab, r["bounds_px"], paper, r)
        r["corroboration"] = witnesses.compare_region(canonical, extent)
        if r["fill_style"] is None:
            review.add("pixel_fill_unresolved")
        weights.update(r["borders"].values())
    output = {"regions": result}
    tables, unassigned = {}, {}
    for table, (hdr_role, body_role) in _TABLES.items():
        headers = [r for r in result if r["semantic_role"] == hdr_role]
        bodies = [r for r in result if body_role and r["semantic_role"] == body_role]
        evidence = []
        if not headers:
            columns = []
        elif (
            len(headers) > 1 or len(bodies) > 1 or headers[0].get("table_columns_resolved") is False
        ):
            columns = None
            review.add("pixel_table_unresolved")
        else:
            columns, evidence, internal = _columns(
                headers[0], bodies[0] if bodies else None, lines, scans[0], witnesses
            )
            if internal:
                unassigned[table] = internal
                review.add("pixel_header_internal_rule")
                columns = None
            if columns is None:
                review.add("pixel_table_unresolved")
            elif any(None in c.values() for c in columns):
                review.add("pixel_divider_unresolved")
            if any("vector_conflict" in e[s] for e in evidence for s in ("header", "body")):
                review.add("pixel_vector_conflict")
        output[f"{table}_columns"] = columns
        tables[table] = evidence

    drawn = {k: v for k, v in weights.items() if k not in (None, "none", "dashed")}
    modes = [k for k in drawn if drawn[k] == max(drawn.values())]
    if len(modes) == 1:
        weight = modes[0]
    elif result and set(weights) == {"none"}:
        weight = "none"
    else:
        weight = None
        review.add("pixel_default_weight_unresolved")
    margins = None
    if result:
        boxes = [r["box_norm_canonical"] for r in result]
        margins = [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            1 - max(b[2] for b in boxes),
            1 - max(b[3] for b in boxes),
        ]
    else:
        review.add("pixel_no_regions")
    for r in result:
        del r["bounds_px"]
    output.update(
        default_border_weight=weight,
        outer_margins_norm=margins,
        pixel_audit={
            **audit,
            "page_bg_lab": paper.tolist(),
            "text_support": mask_kind,
            "width_calibration": "normalized_8.27in",
            "calibration_dpi": calibration,
            "effective_dpi": dpi,
            "wired_cells": len(wired) if wired is not None else None,
            "vectors_supplied": vectors is not None,
            "shared_groups": len(gaps),
            "shared_wall_gap_before": max((b for b, _ in gaps), default=None),
            "shared_wall_gap_after": max((a for _, a in gaps), default=None),
            "border_weights": {k if k is not None else "unresolved": v for k, v in weights.items()},
            "table_evidence": tables,
            "internal_header_rules": unassigned,
        },
        review_reasons=sorted(review),
    )
    return output
