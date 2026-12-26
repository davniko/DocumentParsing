"""Private, conditional typography observations for a validated R38 reader proposal.

Call analyze(frames.aligned(native, frame), proposal, VectorIndex.get(key)) after
checking the immutable inputs. Recompute after changing any assignment. Output
"lines" has one row per nonblank native index. Its pieces use half-open Unicode
spans in that line. A PDF run points to a zero-based primitive object index,
not an inferred character box. No OCR string or reusable caption is exported.

Region measures describe detections contributing fixed text, not typeset rows.
Heights are perpendicular envelope extents on the deskewed canvas divided by
canvas height. OCR polygon and matched PDF object envelopes are different
observables and never pooled. Neither is an ink bound, typographic point size,
or proof of semantic ownership. A polygon can support an axis but not its sign.

"fixed" and "entered" describe declarations conditional on the reader's
partition. Unmatched, unsupported and unresolved characters count against a
majority. No decision identifies a rendered substitute or approves a target.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

import cv2
import numpy as np

from scripts.r38_supervision import extents, fonts, projection, reader
from scripts.r38_supervision.store import check

_HORIZONTAL = "horizontal"
_ROTATED = "rotated_ccw_90"


def _bind(page, proposal, vector):
    shared = (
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
    aligned = (
        "source_sha256",
        "source_page_index",
        "pdf_id",
        "page_index",
        "ocr_pipeline",
        "deskew_wh",
        "deskew_M_fwd",
        "deskew_M_inv",
        "inverse_error_px",
    )
    check(
        proposal["regions"]
        and not proposal["reader_errors"]
        and all(x["training_approved"] is False for x in (page, proposal, vector))
        and (page["source_sha256"], page["source_page_index"])
        == (vector["sha256"], vector["page_index"])
        and all(page[k] == proposal[k] == vector[k] for k in shared)
        and all(page[k] == proposal[k] for k in aligned)
        and len({r["id"] for r in proposal["regions"]}) == len(proposal["regions"]),
        "Invalid typography join or unresolved proposal",
    )


def _ownership(lines, regions):
    """Check all citations again, including conflicts masked after reader validation."""
    observations = {}
    for region in regions:
        orientation = region["orientation"]
        check(orientation in (_HORIZONTAL, _ROTATED, None), "Unsupported text orientation")
        mask = region["ownership_confidence_mask"]
        splits = region["mixed_line_splits"]
        mixed = {s["line_id"]: s for s in splits}
        check(
            len(mixed) == len(splits) and mixed.keys() == set(region["mixed_line_ids"]),
            "Detached mixed-line spans",
        )
        seen = set()
        for kind in ("static", "clerk", "mixed", "unresolved"):
            for i in region[kind + "_line_ids"]:
                check(
                    type(i) is int
                    and 0 <= i < len(lines)
                    and i not in observations
                    and mask.get(str(i)) in ("proposed", "unresolved")
                    and (kind != "unresolved" or mask[str(i)] == "unresolved"),
                    "Invalid ownership or mask",
                )
                seen.add(str(i))
                text = lines[i]["text"]
                if kind == "mixed":
                    s = mixed[i]
                    pair = reader._split_spans(text, s["static_text"], s["clerk_text"])
                    check(pair == (s["static_span"], s["clerk_span"]), "Inexact mixed spans")
                    parts = sorted([(pair[0], "fixed"), (pair[1], "entered")])
                else:
                    parts = [([0, len(text)], "fixed" if kind == "static" else "entered")]
                if mask[str(i)] == "unresolved":
                    parts = [([0, len(text)], "unresolved")]
                observations[i] = (region, parts)
        check(mask.keys() == seen, "Unknown ownership mask entries")
    check(
        observations.keys() == {i for i, line in enumerate(lines) if line["text"].strip()},
        "Incomplete native partition",
    )
    return observations


def _exclusion(obj):
    mode = obj["render_mode"]
    if not obj["active"] or mode in (3, 7):
        return "nonpainting"
    if mode not in (0, 1, 2) or obj["clipped"]:
        return "clipped_or_unknown_mode"
    fill = obj["fill_rgba"] if mode in (0, 2) else None
    stroke = obj["stroke_rgba"] if mode in (1, 2) else None
    if not ((fill and fill[3]) or (stroke and stroke[3])):
        return "transparent_or_unknown"
    if not isinstance(obj["text"], str):
        return "undecodable"
    if not obj["text"].strip():
        return "whitespace"
    a, b, c, d, *_ = obj["ctm"]
    if a * d == b * c or not obj["font_size"]:
        return "degenerate_text_transform"
    return None


def _candidates(lines, vector):
    """Associate each potentially visible run with at most one raw OCR polygon."""
    counts = Counter()
    groups = defaultdict(list)
    blocked = defaultdict(list)
    objects, centers = [], []
    for j, obj in enumerate(vector["objects"]):
        if obj["kind"] != "text":
            continue
        if reason := _exclusion(obj):
            counts[reason] += 1
            continue
        check(len(obj["quad_raster"]) == 4, "Expected four PDF text corners")
        x, y = zip(*obj["quad_raster"], strict=True)
        if (
            min(x) < 0
            or max(x) > vector["width_raw"]
            or min(y) < 0
            or max(y) > vector["height_raw"]
            or min(x) == max(x)
            or min(y) == max(y)
        ):
            counts["incomplete_quad"] += 1
            continue
        objects.append(j)
        centers.append((sum(x) / 4, sum(y) / 4))
    if centers:
        polygons = [np.asarray(line["polygon_raw"], np.float32) for line in lines]
        x, y = np.asarray(centers).T
        left, top, right, bottom = np.asarray([line["box_raw"] for line in lines]).T
        # Bound each temporary boolean comparison grid to 1 MiB. Only
        # candidate pairs require the more expensive polygon predicate.
        batch = max(1, (1 << 20) // len(lines))
        for start in range(0, len(objects), batch):
            cx, cy = x[start : start + batch, None], y[start : start + batch, None]
            possible = (left <= cx) & (top <= cy) & (right >= cx) & (bottom >= cy)
            matches = defaultdict(list)
            for k, i in zip(*np.nonzero(possible), strict=True):
                if cv2.pointPolygonTest(polygons[i], centers[start + k], False) >= 0:
                    matches[int(k)].append(int(i))
            counts["no_detection"] += len(possible) - len(matches)
            for k, hits in matches.items():
                if len(hits) != 1:
                    counts["ambiguous"] += 1
                    for i in hits:
                        blocked[i].append(objects[start + k])
                elif not lines[hits[0]]["text"].strip():
                    counts["blank_detection"] += 1
                else:
                    counts["candidate"] += 1
                    groups[hits[0]].append(objects[start + k])
    check(counts.total() == vector["counts"].get("text", 0), "Detached native run inventory")
    return groups, blocked, dict(+counts)


def _direction(vector, ids, transform):
    # The PDF object's text advance (+x in text space) includes all
    # parent, page and deskew transforms. Resolve independently of the
    # proposal, including signs the current schema cannot represent.
    a, b, c, d, *_ = vector["frame"]["pdf_to_raster"]
    display = transform[:, :2] @ [[a, c], [b, d]]
    objs = vector["objects"]
    starts = np.asarray([objs[j]["ctm"][:2] for j in ids])
    dx, dy = ((starts @ display.T) * np.asarray([objs[j]["font_size"] for j in ids])[:, None]).T
    if (dx > abs(dy)).all():
        return _HORIZONTAL
    if (-dy > abs(dx)).all():
        return _ROTATED
    if (dy > abs(dx)).all():
        return "rotated_cw_90"
    if (-dx > abs(dy)).all():
        return "rotated_180"
    return None


def _align(vector, ids, line, transform):
    """Match the entire spatially ordered sequence without estimating glyph positions."""
    if not ids:
        return "no_candidates", None, []
    objs = vector["objects"]
    quads = np.asarray([objs[j]["quad_raster"] for j in ids])
    # Require reciprocal spatial evidence. The detection center must be in the
    # aggregate envelope of those objects whose centers it contains.
    polygon = line["polygon_raw"]
    center = [sum(x) / len(x) for x in zip(*polygon, strict=True)]
    if (quads.min(axis=(0, 1)) > center).any() or (quads.max(axis=(0, 1)) < center).any():
        return "off_center", None, []
    direction = _direction(vector, ids, transform)
    if direction is None:
        return "inconsistent_advances", None, []
    placed = quads @ transform[:, :2].T + transform[:, 2]
    vertical = direction in (_ROTATED, "rotated_cw_90")
    order = placed[:, :, 1 if vertical else 0].mean(axis=1)
    if direction in (_ROTATED, "rotated_180"):
        order = -order
    if len(set(order)) != len(order):
        return "ambiguous_order", None, []
    sequence = np.argsort(order)
    text = line["text"]
    strings = ["".join(objs[ids[k]]["text"].split()) for k in sequence]
    if "".join(strings) != "".join(text.split()):
        return "text_disagrees", None, []
    offsets = [k for k, c in enumerate(text) if not c.isspace()]
    runs = []
    pos = 0
    bounds = np.column_stack((placed.min(axis=1), placed.max(axis=1))).tolist()
    for k, s in zip(sequence, strings, strict=True):
        start, end = offsets[pos], offsets[pos + len(s) - 1] + 1
        runs.append(dict(object_index=ids[k], span=[start, end], box_px=bounds[k]))
        pos += len(s)
    return "exact_sequence", direction, runs


def _pieces(text, parts, runs, orientation, vector):
    """A cross-boundary run declares one font but has no fragment geometry."""
    for span, kind in parts:
        a, b = span
        counts = {}
        boxes = []
        crossing = False
        for run in runs:
            u, v = run["span"]
            n = len("".join(text[max(a, u) : min(b, v)].split()))
            if not n:
                continue
            j = vector["objects"][run["object_index"]]["font_index"]
            check(type(j) is int and 0 <= j < len(vector["fonts"]), "Invalid native font index")
            counts[j] = counts.get(j, 0) + n
            if a <= u and v <= b:
                boxes.append(run["box_px"])
            else:
                crossing = True
        size = len("".join(text[a:b].split()))
        check(
            size > 0 and (not runs or sum(counts.values()) == size),
            "Detached character attribution",
        )
        box = height = None
        if boxes and not crossing:
            x, y, u, v = zip(*boxes, strict=True)
            box = [min(x), min(y), max(u), max(v)]
            height = (
                box[3] - box[1] if orientation in (_HORIZONTAL, "rotated_180") else box[2] - box[0]
            )
        yield dict(
            span=span,
            kind=kind,
            nonspace_chars=size,
            font_chars={str(j): n for j, n in counts.items()},
            pdf_box_px=box,
            pdf_h_px=height,
            pdf_box_status="cross_boundary_run" if crossing else "observed" if box else "unmatched",
        )


def _line(i, ownership, line, polygon, vector, candidates, blocked, transform):
    region, parts = ownership
    orientation = region["orientation"]
    status, direction, runs = (
        ("ambiguous_detection", None, [])
        if i in blocked
        else _align(vector, candidates, line, transform)
    )
    width, height = polygon[2] - polygon[0], polygon[3] - polygon[1]
    thickness = None
    if orientation is None:
        axis = "unknown_orientation"
    elif direction is not None:
        axis = "pdf_direction" if orientation == direction else "pdf_direction_conflict"
    elif status == "inconsistent_advances":
        axis = "inconsistent_advances"
    elif (orientation == _HORIZONTAL and width > height) or (
        orientation == _ROTATED and height > width
    ):
        axis = "polygon_axis_only"
    else:
        axis = "inconclusive_axis"
    if axis in ("polygon_axis_only", "pdf_direction"):
        thickness = height if orientation == _HORIZONTAL else width
    return dict(
        native_idx=i,
        id=region["id"],
        orientation=orientation,
        axis_status=axis,
        polygon_box_px=polygon,
        polygon_h_px=thickness,
        pdf_direction=direction,
        pdf_status=status,
        unaligned_objects=[] if runs else sorted(candidates + blocked.get(i, [])),
        runs=runs,
        pieces=list(_pieces(line["text"], parts, runs, direction, vector)),
    )


def _region(region, lines, height):
    ids = sorted(map(int, region["ownership_confidence_mask"]))
    fixed = [
        (lines[i], part) for i in ids for part in lines[i]["pieces"] if part["kind"] == "fixed"
    ]
    n = len(fixed)
    reasons = []
    if "unresolved" in region["ownership_confidence_mask"].values():
        reasons.append("unresolved_ownership")
    if n == 0 and (region["caption_placement"] != "none" or region["static_chrome_kind"] != "none"):
        reasons.append("missing_fixed_evidence")
    if n and region["static_chrome_kind"] == "none":
        reasons.append("fixed_without_chrome")
    bucket, h, h_pdf = None, None, None
    if reasons:
        count_status = h_status = pdf_status = "unresolved"
    elif n == 0:
        count_status = h_status = "proposed_absent"
        bucket, h = "0", 0.0
        # A proposed absence is not an observed PDF object.
        pdf_status = "not_applicable"
    else:
        bucket, count_status = projection._bucket(n), "observed_detections"
        if any(len(line["pieces"]) > 1 for line, _ in fixed):
            h_status = "mixed_detection"
            reasons.append("mixed_detection")
        elif any(line["polygon_h_px"] is None for line, _ in fixed):
            h_status = "unresolved_axis"
            reasons.append("unresolved_axis")
        else:
            h_status = "observed_polygon"
            h = median(line["polygon_h_px"] for line, _ in fixed) / height
        if all(part["pdf_h_px"] is not None for _, part in fixed):
            pdf_status = "observed_runs"
            h_pdf = median(part["pdf_h_px"] for _, part in fixed) / height
        else:
            pdf_status = "incomplete_run_geometry"
    if any(lines[i]["axis_status"] == "pdf_direction_conflict" for i in ids):
        reasons.append("pdf_direction_conflict")
    return dict(
        id=region["id"],
        fixed_detection_count=n,
        n_static_lines_bucket=bucket,
        n_static_lines_status=count_status,
        caption_h_norm=h,
        caption_h_status=h_status,
        pdf_caption_h_norm=h_pdf,
        pdf_caption_h_status=pdf_status,
        review_reasons=reasons,
    )


def _majority(counts, denominator):
    return next((name for name, n in counts.items() if 2 * n > denominator), None)


def _profile(kind, pieces, observed, unknown):
    counts, bases, families = Counter(), Counter(), Counter()
    total = 0
    for p in pieces:
        if p["kind"] == kind:
            total += p["nonspace_chars"]
            counts.update(p["font_chars"])
    for j, n in counts.items():
        font = observed[int(j)]
        if font["declared_base"]:
            bases[font["declared_base"]] += n
        if font["compatible_family"]:
            families[font["compatible_family"]] += n
    denominator = total + unknown
    base = _majority(bases, denominator)
    family = _majority(families, denominator)
    missing = (
        "no_attributed_text" if not total else "no_aligned_runs" if not counts else "no_majority"
    )
    return dict(
        nonspace_chars=total,
        unmatched_chars=total - counts.total(),
        uncertain_chars=unknown,
        font_chars=dict(counts),
        observed_base=base,
        declared_family=family,
        observed_base_status="declared_majority" if base else missing,
        declared_family_status=(
            "supported_majority" if family else "unsupported_base" if base else missing
        ),
    )


def analyze(page: dict, proposal: dict, vector: dict) -> dict:
    """Return evidence only. Caller verifies source and proposal digests before this join."""
    _bind(page, proposal, vector)
    _, polygons, _ = extents._geometry(page)
    source = page["ocr_lines"]
    owners = _ownership(source, proposal["regions"])
    groups, blocked, counts = _candidates(source, vector)
    transform = np.asarray(page["deskew_M_fwd"])
    lines = {
        i: _line(i, owners[i], line, box, vector, groups[i], blocked, transform)
        for i, (line, box) in enumerate(zip(source, polygons.tolist(), strict=True))
        if i in owners
    }
    observed = []
    for font in vector["fonts"]:
        info = fonts._font(None if font is None else font.copy())
        observed.append(
            {
                k: info[k]
                for k in (
                    "native",
                    "declared_base",
                    "compatible_family",
                    "substitute_family_signal",
                )
            }
        )
    pieces = [p for line in lines.values() for p in line["pieces"]]
    unknown = sum(p["nonspace_chars"] for p in pieces if p["kind"] == "unresolved")
    return dict(
        training_approved=False,
        ownership_status="conditional_on_proposal",
        pdf_source=vector["source_kind"],
        text_objects=counts,
        fonts=observed,
        fixed=_profile("fixed", pieces, observed, unknown),
        entered=_profile("entered", pieces, observed, unknown),
        lines=list(lines.values()),
        regions=[_region(r, lines, page["deskew_wh"][1]) for r in proposal["regions"]],
    )
