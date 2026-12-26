"""Additional conditional A5 fill witnesses for authenticated observations.

An unpainted background need not be bitwise uniform. Require the original
strict spatial support, now within an inscribed CIELAB cube around the page
reference. For positive paint retain exact RGB, including the intersection
with actual PDF quads. A clip flag is neither proof of visibility nor proof
of absence. This measures the *visible* color, never which object caused it.

The original shaded_header class concerns cargo/brand headers specifically.
Absent a second reading, support only a demonstrable row of column headings
or a single, fully identified non-header caption. Preserve unrelated role,
ownership and permission masks. No text is returned.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from itertools import pairwise

import cv2
import numpy as np

from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import check, encode

from . import distinct_groups, typography
from . import verified_fill as base


def modules():
    return [sys.modules[__name__], controls, frames, typography, *base.modules()]


# A strict half-radius at both ends leaves any two witnesses less than
# pixels._fill's 7 units apart, even on opposite sides of the reference.
_HALF = base._DELTA / 2
_MIN = base._MIN


def _limits(reference):
    center = np.asarray(reference, np.float64)
    check(center.shape == (3,) and np.isfinite(center).all(), "Invalid CIELAB paper")
    offset = np.array([0, 128, 128])
    scale = np.array([255 / 100, 1, 1])
    radius = _HALF / math.sqrt(3)
    # OpenCV has inclusive limits. Round *inward* and verify the farthest
    # corner in decoded units, including half-integer page medians.
    low = np.floor((center + offset - radius) * scale) + 1
    high = np.ceil((center + offset + radius) * scale) - 1
    check(
        ((center + offset) * scale >= 0).all()
        and ((center + offset) * scale <= 255).all()
        and np.linalg.norm(
            np.maximum(abs(low / scale - offset - center), abs(high / scale - offset - center))
        )
        < _HALF,
        "Unsafe paper interval",
    )
    return center, low, high


def _within(image, low, high):
    pixels = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), low, high)
    pixels &= 1
    return pixels


def _paper_pixels(image, reference, exact):
    center, low, high = _limits(reference)
    proof = dict(
        lab=center.tolist(),
        low_lab8=low.astype(int).tolist(),
        high_lab8=high.astype(int).tolist(),
        total=exact["total"],
    )
    if exact["supported"]:
        # The exact majority already equals the reference in Lab. Convert
        # only held interiors on such pages, not millions of unrelated pixels.
        return None, dict(proof, supported=True, minimum_near_pixels=exact["pixels"])
    pixels = _within(image, low, high)
    n = cv2.countNonZero(pixels)
    return pixels, dict(proof, near_pixels=n, supported=2 * n > pixels.size)


def _interior(region, page):
    a, b, c, d = region["box_norm_canonical"]
    check(0 <= a < c <= 1 and 0 <= b < d <= 1, "Invalid fill geometry")
    w, h = page["deskew_wh"]
    margin = base._INSET
    box = (
        round(a * w) + margin,
        round(b * h) + margin,
        round(c * w) - margin,
        round(d * h) - margin,
    )
    x, y, u, v = box
    if u - x < _MIN or v - y < _MIN or not base._inside(box, page):
        return None
    return box


def _overlap(box, panels):
    x, y, u, v = box
    for (a, b, c, d), quad, obj in panels:
        if min(u, c) - max(x, a) >= _MIN and min(v, d) - max(y, b) >= _MIN:
            yield quad, obj


def _neutral(box, panels, pixels, near, image):
    for _, obj in _overlap(box, panels):
        rgba = obj["rgba"]
        if not rgba or rgba[3] != 255 or math.dist(base._lab(rgba[2::-1]), near["lab"]) >= _HALF:
            return None
    x, y, u, v = box
    area = (
        pixels[y:v, x:u]
        if pixels is not None
        else _within(image[y:v, x:u], tuple(near["low_lab8"]), tuple(near["high_lab8"]))
    )
    ok, proof = base._support(area)
    if not ok:
        return None
    proof["near_pixels"] = proof.pop("exact_pixels")
    return dict(proof, interior_px=list(box))


def _panel(box, panels, image, paper):
    x, y, u, v = box
    color = None
    covered = np.zeros((v - y, u - x), bool)
    objects, clipped = [], []
    for quad, obj in _overlap(box, panels):
        rgba = obj["rgba"]
        if not rgba or rgba[3] != 255:
            return None
        bgr = tuple(rgba[2::-1])
        if bgr == paper:
            continue
        if color is not None and color != bgr:
            return None
        color = bgr
        base._painted(covered, box, quad)
        objects.append(list(obj["object_id"]))
        if obj["clipped"]:
            clipped.append(list(obj["object_id"]))
    if color is None:
        return None
    delta = math.dist(base._lab(paper), base._lab(color))
    if delta < base._DELTA:
        return None
    exact = cv2.inRange(image[y:v, x:u], color, color)
    exact &= covered
    supported, counts = base._support(exact)
    if not supported:
        return None
    return dict(
        counts,
        bgr=list(color),
        delta_e=delta,
        interior_px=list(box),
        pdf_objects=objects,
        clipped_objects=clipped,
    )


def _native(p, page, vector):
    check(
        controls._raw_hash(page) == p["native_ref"]["record_sha256"]
        and vector["source_kind"] == "pdf"
        and all(t["native_idx"] == j for j, t in enumerate(page["ocr_lines"])),
        "Detached printed captions",
    )
    _, _, bounds = frames.projection(page, page["ocr_lines"])
    groups, blocked, _ = typography._candidates(page["ocr_lines"], vector)
    return bounds, groups, blocked


def _ink(runs, image, vector, panel_lab, interior):
    """Require actual, contrasting glyph color inside a corresponding run."""
    for run in runs:
        obj = vector["objects"][run["object_index"]]
        if obj["render_mode"] not in (0, 2):
            continue
        rgba = obj["fill_rgba"]
        if not rgba or rgba[3] != 255:
            continue
        color = tuple(rgba[2::-1])
        if math.dist(base._lab(color), panel_lab) < base._DELTA:
            continue
        x, y, u, v = map(round, run["box_px"])
        a, b, c, d = interior
        x, y, u, v = max(a, x), max(b, y), min(c, u), min(d, v)
        if (
            0 <= x < u <= image.shape[1]
            and 0 <= y < v <= image.shape[0]
            and cv2.countNonZero(cv2.inRange(image[y:v, x:u], color, color))
        ):
            return True
    return False


# Complete field legends only. These are intrinsic form functions, not matches
# on words in a sentence. Each must also be the only detection in the interior,
# in the proposed non-header context, and agree exactly with visible PDF runs.
_LEGENDS = {
    "ADDITIONAL CLAUSES": ("legal_clause", {"legal_prose", "other_static_box"}),
    "EXPORT REFERENCES": ("ref_box", {"export_refs"}),
    "TOTAL CHARGES": ("freight_table", {"freight_totals"}),
    "PLACE AND DATE OF ISSUE": ("execution_box", {"issue_place_date"}),
}


def _caption_class(r, labels, bounds):
    groups = r["table_column_headers"]
    kind, role = r["region_kind"], r["semantic_role"]
    if not groups and len(labels) == 1:
        caption = next(iter(labels.values()))
        if caption in _LEGENDS:
            box, roles = _LEGENDS[caption]
            chrome = r["static_chrome_kind"]
            if (
                kind == box
                and role in roles
                and (
                    chrome == "caption_only" or (kind == "legal_clause" and chrome == "legal_prose")
                )
            ):
                return "light_tint"
        return None
    if not (
        kind == role == "cargo_header"
        and r["static_chrome_kind"] == "cargo_col_hdrs"
        and r["table_columns_resolved"]
        and len(groups) >= 2
        and all(groups)
        and Counter(j for g in groups for j in g) == Counter(labels.keys())
    ):
        return None
    # The observed columns do not overlap horizontally. Their top lines share
    # a real row, including two distinct, complete cargo measurement headings.
    if any(
        max(bounds[j][2] for j in a) >= min(bounds[j][0] for j in b) for a, b in pairwise(groups)
    ):
        return None
    top = [min(g, key=lambda j: bounds[j][1]) for g in groups]
    if max(bounds[j][1] for j in top) < min(bounds[j][3] for j in top) and {
        "GROSS WEIGHT",
        "MEASUREMENT",
    } <= {labels[j] for j in top}:
        return "shaded_header"
    return None


def _confirm(r, reading, panel, page, vector, image, native, *, group=None):
    style = r["fill_style"]
    first, second = reading["first"], reading["second"]
    check(
        all(first[k] == r[k] for k in ("region_kind", "semantic_role")),
        "Detached fill interpretation",
    )
    if group is not None:
        if not base._agree(reading, style, group):
            return None
        panel["distinct_group"] = group.proof()
        return "two_readings"
    if base._class(first) != style or reading["unresolved"] or reading["reasons"]:
        return None
    if second is not None:
        if base._agree(reading, style, group):
            return "two_readings"
        return None
    if (
        reading["status"] != "candidate"
        or r["orientation"] != "horizontal"
        or any(r[k + "_line_ids"] for k in ("clerk", "mixed", "unresolved"))
        or not r["static_line_ids"]
    ):
        return None
    bounds, groups, blocked = native
    x, y, u, v = panel["interior_px"]
    lines = page["ocr_lines"]
    ids = [
        i
        for i, (a, b, c, d) in enumerate(bounds)
        if lines[i]["text"].strip() and 2 * x <= a + c < 2 * u and 2 * y <= b + d < 2 * v
    ]
    if ids != sorted(r["static_line_ids"]):
        return None
    labels = {j: " ".join(lines[j]["text"].upper().split()) for j in ids}
    if _caption_class(r, labels, bounds) != style:
        return None
    transform = np.asarray(page["deskew_M_fwd"])
    panel_lab = base._lab(panel["bgr"])
    evidence = []
    for j in ids:
        if j in blocked:
            return None
        status, direction, runs = typography._align(vector, groups[j], lines[j], transform)
        if (
            status != "exact_sequence"
            or direction != "horizontal"
            or not _ink(runs, image, vector, panel_lab, panel["interior_px"])
        ):
            return None
        evidence.append(dict(native_idx=j, object_indices=[s["object_index"] for s in runs]))
    panel["caption_runs"] = evidence
    return "printed_columns" if style == "shaded_header" else "printed_field"


def analyze(m, p, page, image, *, vector, prior, groups=None):
    """Extend a pinned verified_fill row. Return new rows without mutating evidence."""
    original, updated = evaluate(m, p, page, image, vector=vector, groups=groups)
    check(encode(original) == encode(prior), "Detached original fill witness")
    return updated


def evaluate(m, p, page, image, *, vector, groups=None):
    """Measure once and return (original, updated). Unchanged evidence is shared read-only."""
    prior = base.analyze(m, p, page, image, vector=vector, groups=groups)
    members = distinct_groups.bound(groups, m, p)
    if prior["regions"] is None:
        return prior, dict(prior, near_paper=None)
    panels = list(base._panels(page, vector))
    near = pixels = native = None
    rows = []
    for r, s, old in zip(p["regions"], m["semantic"]["regions"], prior["regions"], strict=True):
        rows.append(old)
        style = r["fill_style"]
        if old["mask"] or style is None or r["id"] in m["allocation"]["allocation_px"]:
            continue
        box = _interior(r, page)
        if box is None or (r["fill_de"] < base._DELTA) != (style == "none"):
            continue
        if style == "none":
            if old["reason"] not in {"inconsistent_local_paint", "uncertain_page_paper"}:
                continue
            if near is None:
                pixels, near = _paper_pixels(image, p["pixel_audit"]["page_bg_lab"], prior["paper"])
            if not near["supported"]:
                continue
            proof = _neutral(box, panels, pixels, near, image)
            if proof is None:
                continue
            reason = "near_paper_dominates"
        else:
            if not prior["paper"]["supported"] or old["reason"] not in {
                "ambiguous_pdf_paint",
                "paint_confirmed_class_unresolved",
            }:
                continue
            proof = _panel(box, panels, image, tuple(prior["paper"]["bgr"]))
            if proof is None:
                continue
            if native is None:
                native = _native(p, page, vector)
            why = _confirm(r, s, proof, page, vector, image, native, group=members.get(r["id"]))
            if why is None:
                reason, style = "paint_confirmed_class_unresolved", None
            else:
                reason = "panel_and_" + why
        proof["prior_reason"] = old["reason"]
        rows[-1] = dict(
            id=r["id"], fill_style=style, mask=style is not None, reason=reason, proof=proof
        )
    return prior, dict(
        prior, near_paper=near, regions=rows, counts=dict(Counter(q["reason"] for q in rows))
    )
