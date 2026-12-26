"""Additional positive background evidence in the unchanged allocated frame.

The raster test concerns a dark header with light text. It makes no claim
of a single exact RGB color. The PDF test requires actual opaque paint
under the cited glyphs. Both tests retain the previous interior, CIELAB
class, independent semantic readings and strip and square support tests.
They never issue a role, ownership label, usable space or blank-form claim.
"""

from __future__ import annotations

import math
import sys

import cv2
import numpy as np

from scripts.r38_supervision.store import check, encode, sha

from . import (
    allocation_captions,
    allocation_fill,
    allocation_support,
    allocation_tint,
    attribute_targets,
    fill_evidence,
    masks,
    open_edges,
    stationery_pdf,
    verified_fill,
)

_DELTA = verified_fill._DELTA
_MIN = verified_fill._MIN


def modules():
    return [
        sys.modules[__name__],
        allocation_support,
        *allocation_tint.modules(),
        *allocation_captions.modules(),
    ]


def _title(p, m, o, i, d):
    r = p["regions"][i]
    ids = r["static_line_ids"]
    if not ids or not d:
        return False
    a = d["regions"][i]
    cap = o["local"]["owners"]["captions"][i]
    spans = [z for z in o["local"]["owners"]["spans"] if z["region_id"] == r["id"]]
    return (
        r["fill_style"] == "shaded_header"
        and r["semantic_role"] in {"document_title", "cargo_header", "container_header"}
        and r["orientation"] == "horizontal"
        and not r["mixed_line_splits"]
        and r["ownership_confidence_mask"] == {str(j): "proposed" for j in ids}
        and not any(r[k + "_line_ids"] for k in ("mixed", "clerk", "unresolved"))
        and d["missing"] == []
        and a["basis"] == "fixed"
        and sorted(a["line_ids"]) == sorted(ids)
        and cap["region_id"] == r["id"]
        and not cap["reasons"]
        and sorted(cap["stationery_line_ids"]) == sorted(ids)
        and {z["native_idx"] for z in spans} == set(ids)
        and all(
            z["kind"] in {"fixed", "issuer"} and z["layout_supported"] and not z["reasons"]
            for z in spans
        )
        and m["semantic"]["regions"][i]["status"] == "matched_proposal"
    )


def _plans(args, frame, merged, decisions, partial):
    p, m, o, _, data, _, _, page = args
    fill = o["local"]["fill"]
    slots = allocation_fill._issued_slots(p, merged)
    before = allocation_fill._issued_slots(p, data)
    for i, (r, reading, prior) in enumerate(
        zip(p["regions"], m["semantic"]["regions"], fill["regions"], strict=True)
    ):
        rid = r["id"]
        v = slots[rid]["values"]
        if not (
            rid not in partial
            and rid in frame.eligible
            and rid in frame.centers
            and rid not in frame.moved
            and rid not in m["allocation"]["allocation_px"]
            and frame.boxes[rid] == r["box_norm_canonical"]
            and r["fill_style"] in allocation_tint._POSITIVE
            and v["fill_style"]
            is before[rid]["values"]["fill_style"]
            is prior["fill_style"]
            is None
            and v["semantic_role"]
            and v["region_kind"]
            and allocation_tint._agreed(r, reading, v, prior)
            and all(
                reading["fields"][k] == "matched_proposal" and v[k] == before[rid]["values"][k]
                for k in ("region_kind", "semantic_role")
            )
        ):
            continue
        check(
            prior["id"] == rid
            and not prior["mask"]
            and not slots[rid]["mask"]["fill_style"]
            and all(v[k] in (None, frame.boxes[rid][j]) for j, k in enumerate(masks.XY))
            and r["fill_de"] >= _DELTA,
            "Detached print background",
        )
        rect = fill_evidence._interior(r, page)
        if not rect or not open_edges._inside(page, *rect):
            continue
        if prior["reason"] == "no_opaque_panel" and _title(p, m, o, i, decisions):
            yield "reverse_header", i, rect
        if (
            prior["reason"] == "inconsistent_local_paint"
            and m["rules"]["source_kind"] == "pdf"
            and not page["clockwise_degrees"]
            and not page["deskew_applied"]
            and page["effective_dpi"]
            and prior["proof"]["pdf_objects"]
            and 2 * prior["proof"]["exact_pixels"] > prior["proof"]["interior_pixels"]
            and any(z["id"] == rid and z["runs"] for z in m["typography"]["lines"])
        ):
            yield "underprint", i, rect


def _reverse(panel, rect, page, r, paper):
    """Distinguish a textured background from bright letters and partial panels.

    The light/dark cut is the midpoint between observed local and paper
    lightness. Each endpoint must be separated from it by the full contrast
    threshold. Non-title paper, gradients and disconnected bright decorations
    veto the observation. No text pixels are removed for the spatial tests.
    """
    x, y, u, v = rect
    # The four background corner samples must have distinct origins.
    if min(panel.shape[:2]) <= _MIN:
        return None
    labels = np.zeros(panel.shape[:2], np.int32)
    ids = r["static_line_ids"]
    for line in page["ocr_lines"]:
        a, b, c, d = line["box_deskewed"]
        idx = line["native_idx"]
        if idx not in ids:
            if a < u and b < v and c > x and d > y:
                return None
            continue
        if not stationery_pdf.inside((a, b, c, d), rect):
            return None
        patch = labels[math.floor(b) - y : math.ceil(d) - y, math.floor(a) - x : math.ceil(c) - x]
        if patch.any():
            return None
        patch[:] = idx + 1
    free = labels == 0
    if not all(
        corner.all()
        for corner in (
            free[:_MIN, :_MIN],
            free[-_MIN:, :_MIN],
            free[:_MIN, -_MIN:],
            free[-_MIN:, -_MIN:],
        )
    ):
        return None
    scale = np.array([100 / 255, 1, 1])
    offset = np.array([0, 128, 128])
    lab = cv2.cvtColor(panel, cv2.COLOR_BGR2LAB)
    median = np.median(lab[free], axis=0) * scale - offset
    if paper[0] - median[0] < 2 * _DELTA:
        return None
    # Darkness alone is not a color witness. Require >50% of all pixels
    # to be closer than the calibrated class separation to one measured
    # background color, necessarily at least that far from the paper.
    near = int(np.count_nonzero(allocation_tint._distance2(lab, median) < _DELTA**2))
    if 2 * near <= free.size:
        return None
    cut = (median[0] + paper[0]) / 2
    dark = (lab[:, :, 0] * scale[0] <= cut).astype(np.uint8)
    ok, counts = allocation_tint._counts(dark)
    if not ok:
        return None
    # Each connected light component must belong predominantly to one
    # of the paired native title lines, allowing a cropped glyph fringe.
    bright = dark == 0
    if bright[[0, -1]].any() or bright[:, [0, -1]].any():
        return None
    n, components, stats, _ = cv2.connectedComponentsWithStats(
        bright.astype(np.uint8), connectivity=8
    )
    if n == 1:
        return None
    owners = labels[bright]
    parts = components[bright]
    pairs = np.column_stack((parts[owners > 0], owners[owners > 0]))
    unique, weight = np.unique(pairs, axis=0, return_counts=True)
    if (
        len(unique) != n - 1
        or not np.array_equal(unique[:, 0], np.arange(1, n))
        or set(unique[:, 1]) != {j + 1 for j in ids}
        or np.any(2 * weight <= stats[1:, cv2.CC_STAT_AREA])
    ):
        return None

    # Use the same minimum resolvable square as verified_fill, on every
    # translation wholly outside the citations. Compare *all* patch means,
    # including the extrema, to the unoccupied median color in CIELAB.
    def means(image):
        return cv2.boxFilter(image, cv2.CV_64F, (_MIN, _MIN), anchor=(0, 0))[
            : v - y - _MIN + 1, : u - x - _MIN + 1
        ]

    full = means((~free).astype(np.uint8)) == 0
    tiles = means(lab)[full] * scale - offset
    max_distance = float(np.linalg.norm(tiles - median, axis=1).max())
    if max_distance >= _DELTA:
        return None
    return dict(
        native_ids=sorted(ids),
        panel_lab=median.tolist(),
        panel_color_pixels=near,
        paper_l=float(paper[0]),
        threshold_l=float(cut),
        support=counts,
        components=n - 1,
        background_squares=len(tiles),
        max_distance=max_distance,
    )


def _declared(vector, page, image, off, rect, base, items, region):
    # Underlying paint must be observed in the original, in the object
    # inventory and again after exact in-memory suppression of text alone.
    x, y, u, v = rect
    panels = list(verified_fill._panels(page, vector))
    obs = fill_evidence._panel(rect, panels, off, base)
    if not obs or obs["clipped_objects"]:
        return None
    bgr = tuple(obs["bgr"])
    covered = np.zeros((v - y, u - x), np.uint8)
    for points, f in fill_evidence._overlap(rect, panels):
        if tuple(f["rgba"][2::-1]) == bgr:
            verified_fill._painted(covered, rect, points)
    exact = cv2.countNonZero(cv2.inRange(image[y:v, x:u], bgr, bgr))
    if not covered.all() or 2 * exact <= covered.size:
        return None
    changed = stationery_pdf.difference(image, off)
    span = stationery_pdf.bounds(changed)
    cell = [z * n for z, n in zip(region["box_norm_canonical"], page["deskew_wh"] * 2, strict=True)]
    if not span or not stationery_pdf.inside(span, cell):
        return None
    # A glyph can extend outside an OCR or PDF character envelope. Require the
    # actual change to stay entirely inside this cell. Every suppressed text
    # object must overlap a visible change, and every changed interior pixel
    # must expose precisely the declared paint.
    for _, _, (a, b, c, d) in items:
        if not stationery_pdf.inside((a, b, c, d), (0, 0, *page["deskew_wh"])):
            return None
        if not cv2.countNonZero(
            changed[math.floor(b) : math.ceil(d), math.floor(a) : math.ceil(c)]
        ):
            return None
    delta = changed[y:v, x:u]
    changed_count = cv2.countNonZero(delta)
    if not changed_count or obs["exact_pixels"] != exact + changed_count:
        return None
    return dict(
        panel=obs,
        visible_pixels=exact,
        covered_pixels=int(covered.size),
        changed_pixels=changed_count,
        delta_sha256=sha(memoryview(changed)),
        delta_px=list(span),
        object_indices=[j for _, j, _ in items],
        native_ids=sorted({i for i, _, _ in items}),
    )


def analyze(
    p, m, o, row, data, proof, review, page, *, frame, merged, image, vector, selected, tint
):
    """Use only the original signed assets, never another ML grant as evidence."""
    if (proof and "localized_objections" in proof["cells"]) or not any(
        r["fill_style"] in allocation_tint._POSITIVE for r in p["regions"]
    ):
        return {}
    fill = o["local"]["fill"]
    check(
        fill["proposal_sha256"] == p["proposal_sha256"]
        and fill["primitive_sha256"] == p["primitive_sha256"]
        and fill["training_approved"] is fill["reuse_approved"] is False,
        "Detached paint evidence",
    )
    if not fill["paper"]["supported"]:
        return {}
    d, _, _ = attribute_targets.decide(p, o, review)
    partial = {q["id"] for q in tint["partial_panels"]} if tint is not None else set()
    plans = list(_plans((p, m, o, row, data, proof, review, page), frame, merged, d, partial))
    if not plans:
        return {}
    # Rebind the signed local and allocated targets only for surviving plans.
    allocation_captions._issued(p, m, o, row, data, proof, page, review)
    if tint is not None:
        check(
            tint["proposal_sha256"] == p["proposal_sha256"]
            and tint["issued_sha256"] == sha(encode(allocation_support.paint_source(data, proof))),
            "Detached prior tint observation",
        )
    image = allocation_tint._bind(m, p, o, page, selected, image)
    paper, near = allocation_tint._reference(image, p, fill)
    if not near["supported"]:
        return {}
    reason = "interrupted_panel"
    active = [
        (source, i, rect)
        for source, i, rect in plans
        if allocation_tint._observe(p["regions"][i], page, image, paper, near)[0] == reason
    ]
    # Bind once per page and check for shared text objects across candidates.
    # Suppression remains separate per cell to attribute the difference.
    pdf = {p["regions"][i]["id"]: i for source, i, _ in active if source == "underprint"}
    if pdf:
        v = vector()
        allocation_fill._bind(m, p, o, page, selected, v, image, pdf)
        linked = allocation_fill._runs(m, p, page, v, pdf)
    out = {}
    for source, i, rect in active:
        r = p["regions"][i]
        rid = r["id"]
        if source == "reverse_header":
            flanks = allocation_tint._local_paper(image, page, rect, near)
            if sum(f["majority"] for f in flanks.values()) < 2:
                continue
            result = _reverse(stationery_pdf.crop(image, rect), rect, page, r, paper)
            if result:
                result.update(flanks=flanks, attribute_call_id=review["call_id"])
        else:
            runs = linked[rid]
            if not runs:
                continue
            failure, off = allocation_fill._render(
                selected, v, [k for _, k, _ in runs], page["effective_dpi"], image
            )
            if failure:
                continue
            result = _declared(v, page, image, off, rect, tuple(fill["paper"]["bgr"]), runs, r)
        if result:
            out[rid] = dict(
                source=source,
                fill_style=r["fill_style"],
                reason=reason,
                evidence=dict(
                    result,
                    region_index=i,
                    interior_px=list(rect),
                    prior_sha256=sha(encode(fill["regions"][i])),
                    reading_sha256=sha(encode(m["semantic"]["regions"][i])),
                ),
            )
    return out
