"""Additional positive fill evidence on authenticated R38 allocations only.

A printed background can survive rasterization when there is no corresponding
opaque path. Require the projected CIELAB decision, independent spatial and
local paper tests, and agreement on the class by two readings. The caller
authenticates the original observations, targets, selection and any applied
alternate. Return immutable-by-value observations only. No raw image, text,
paths, ownership decisions or slot permissions are exported.
"""

from __future__ import annotations

import math
import sys
from collections import Counter

import cv2
import numpy as np

from scripts.r38_supervision import frames, pixels
from scripts.r38_supervision.store import address, check, encode, sha

from . import allocation_fill, fill_evidence, masks, open_edges, verified_fill, verified_rules

_POSITIVE = {"light_tint", "shaded_header"}
_PAINT = "paint_confirmed_class_unresolved"
_HELD = {
    _PAINT,
    "uncertain_page_paper",
    "inconsistent_local_paint",
    "no_opaque_panel",
    "ambiguous_pdf_paint",
}
_MIN = verified_fill._MIN
_DELTA = verified_fill._DELTA


def modules():
    return [
        sys.modules[__name__],
        pixels,
        frames.deskew,
        open_edges,
        fill_evidence,
        *allocation_fill.modules(),
    ]


def _agreed(region, reading, values, prior):
    """Only the header distinction is supervised. Preserve masked role disputes."""
    second = reading["second"]
    if not second or second["instance"] not in {"primary", "distinct", "repeat"}:
        return False
    kind = region["region_kind"]
    role = region["semantic_role"]
    check(
        reading["region_id"] == region["id"]
        and reading["first"]["region_kind"] == kind
        and reading["first"]["semantic_role"] == role,
        "Detached tint interpretation",
    )
    if not (
        kind
        and role
        and second["semantic_role"]
        and values["region_kind"] == second["region_kind"] == kind
        and verified_fill._class(region) == verified_fill._class(second) == region["fill_style"]
    ):
        return False
    # Without a previously confirmed physical panel require a complete,
    # already-issued role anchor as well. A painted panel may remain the
    # same class across a narrower dispute (e.g. two non-header roles).
    if values["semantic_role"] is None:
        return prior["reason"] == _PAINT
    return values["semantic_role"] == role == second["semantic_role"]


def _plan(m, p, o, page, issued, alternate):
    fill = o["local"]["fill"]
    check(
        address(m)
        == address(o)
        == address(p["split_binding"])
        == (page["source_sha256"], page["source_page_index"])
        and m["proposal_sha256"]
        == p["proposal_sha256"]
        == o["proposal_sha256"]
        == fill["proposal_sha256"]
        and p["primitive_sha256"] == fill["primitive_sha256"]
        and m["annotation_lane"] == o["annotation_lane"] in {"development", "known_form"}
        and all(z["training_approved"] is False for z in (p, m, o, fill, page, p["split_binding"]))
        and o["reuse_approved"] is fill["reuse_approved"] is False
        and page["split"] == p["split"] in {"train", "expansion"}
        and page["use"] == p["use"] == "bill"
        and page["raster_only"] is p["raster_only"] is False
        and p["stratum"] != "exposed"
        and p["regions"]
        and not p["reader_errors"],
        "Unbound or restricted tint",
    )
    if not any(r["fill_style"] in _POSITIVE for r in p["regions"]):
        return {}
    blocked = allocation_fill._changed(alternate, m, o) | set(m["allocation"]["allocation_px"])
    if o["alternate"] is not None and o["alternate"]["changes"]:
        check(alternate == o["alternate"], "Missing original tint alternate")
    slots = allocation_fill._issued_slots(p, issued)
    sem = m["semantic"]
    check(
        sem["training_approved"] is sem["reuse_approved"] is False
        and sem["refs"]["proposal_sha256"] == p["proposal_sha256"],
        "Detached tint slots",
    )
    candidates = {}
    for i, (region, reading, prior) in enumerate(
        zip(p["regions"], sem["regions"], fill["regions"], strict=True)
    ):
        rid = region["id"]
        slot = slots[rid]
        check(prior["id"] == rid, "Detached initial tint")
        if (
            rid in blocked
            or region["fill_style"] not in _POSITIVE
            or prior["reason"] not in _HELD
            or slot["mask"]["fill_style"]
            or not slot["mask"]["region_kind"]
        ):
            continue
        values = slot["values"]
        if not _agreed(region, reading, values, prior):
            continue
        box = region["box_norm_canonical"]
        check(
            prior["mask"] is False
            and prior["fill_style"] is values["fill_style"] is None
            and math.isfinite(region["fill_de"])
            and region["fill_de"] >= _DELTA
            and o["screen"]["boxes"][rid] == box
            and all(values[name] in (None, box[j]) for j, name in enumerate(masks.XY)),
            "Conflicting allocation or prior tint",
        )
        candidates[rid] = i, slot["mask"]["semantic_role"]
    return candidates


def needs_assets(m, p, o, page, issued, *, alternate):
    """Skip asset reads on pages without an eligible positive proposal."""
    return bool(_plan(m, p, o, page, issued, alternate))


def _bind(m, p, o, page, selected, image):
    verified_rules._bind(m, p, page)
    check(
        address(selected) == address(m)
        and selected["owner"] == p["split_binding"]["owner"]
        and selected["artwork"] == "primary"
        and selected["training_approved"] is selected["raster_only"] is False
        and all(
            selected[name] == page[name]
            for name in (
                "split",
                "role",
                "use",
                "clockwise_degrees",
                "page_sha256",
                "raster_sha256",
            )
        )
        and p["deskew_applied"] is page["deskew_applied"],
        "Detached tint source",
    )
    if image is None:
        raw = frames.image(selected)
        image = frames.deskew.rectify(raw, page) if page["deskew_applied"] else raw
    check(
        image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and sha(memoryview(np.ascontiguousarray(image)))
        == m["rules"]["deskewed_bgr_sha256"]
        == o["local"]["fill"]["deskewed_bgr_sha256"],
        "Detached tint raster",
    )
    return image


def _reference(image, p, prior):
    # Same sampling lattice and bright-subset median as pixels.measure_page.
    lab = cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2LAB)
    paper = pixels._paper(lab, 40)
    check(paper.tolist() == p["pixel_audit"]["page_bg_lab"], "Changed tint page reference")
    exact = verified_fill._paper(image, paper.tolist())
    check(exact == prior["paper"], "Detached tint paper evidence")
    _, near = fill_evidence._paper_pixels(image, paper, exact)
    return paper, near


def _distance2(crop, reference):
    distance2 = np.zeros(crop.shape[:2], np.float64)
    levels = np.arange(256, dtype=np.float64)
    for channel, values in enumerate((levels * 100 / 255, levels - 128, levels - 128)):
        distance2 += ((values - reference[channel]) ** 2)[crop[:, :, channel]]
    return distance2


def _support(crop, center, paper):
    """Approximate colors, exact contrast. Do not equate JPEG or palette drift with blankness."""
    _, low, high = fill_evidence._limits(center)
    support = cv2.inRange(crop, low, high)
    support &= 1
    # The inscribed cube ensures any two included pixels differ by <7.
    # Require each individual supporting pixel to differ from paper by
    # at least 7 as well, even for panels close to the class boundary.
    support &= _distance2(crop, paper) >= _DELTA**2
    return support


def _local_paper(image, page, box, near):
    # Measure four disjoint one-band flanks. From the interior edge to
    # the outer sample start are two validated insets, skipping the stroke.
    # A whole tinted scan on white backing can pass the page median test.
    x, y, u, v = box
    gap = 2 * verified_fill._INSET
    bands = (
        (x - gap - _MIN, y, x - gap, v),
        (x, y - gap - _MIN, u, y - gap),
        (u + gap, y, u + gap + _MIN, v),
        (x, v + gap, u, v + gap + _MIN),
    )
    out = {}
    for side, band in zip(masks.SIDES, bands, strict=True):
        if not open_edges._inside(page, *band):
            continue
        a, b, c, d = band
        match = fill_evidence._within(
            image[b:d, a:c], tuple(near["low_lab8"]), tuple(near["high_lab8"])
        )
        n = cv2.countNonZero(match)
        out[side] = dict(
            box_px=list(band), paper_pixels=n, pixels=match.size, majority=2 * n > match.size
        )
    return out


def _counts(mask):
    ok, counts = verified_fill._support(mask)
    counts["supporting_pixels"] = counts.pop("exact_pixels")
    return ok, counts


def _diameter(crop, center, paper):
    """Prove the same pairwise contrast bound for asymmetric color clouds.

    A dark printed panel can have nearly all its variation along L*. The
    fixed inscribed cube budgets equal spread on all three axes and can lose
    valid pixels. Take the entire open contrast ball around the original
    center, without picking the best subset. The enclosing box including
    that center must itself have diameter below threshold and stay separated
    from paper. Retain all spatial tests on the actual pixels in the ball.
    """
    support = (_distance2(crop, center) < _DELTA**2).astype(np.uint8)
    ok, counts = _counts(support)
    if not ok:
        return None
    endpoints = [cv2.minMaxLoc(crop[:, :, i], mask=support)[:2] for i in range(3)]
    low, high = (list(map(int, values)) for values in zip(*endpoints, strict=True))
    scale = np.array([100 / 255, 1, 1])
    offset = np.array([0, 128, 128])
    a = np.minimum(low * scale - offset, center)
    b = np.maximum(high * scale - offset, center)
    if np.linalg.norm(b - a) >= _DELTA or np.linalg.norm(np.clip(paper, a, b) - paper) < _DELTA:
        return None
    return counts, dict(low_lab8=low, high_lab8=high)


def _partial(mask, lab, box, near):
    """A clear two-tone split can explain a hold. Never issue it as a slot fill."""
    if 2 * cv2.countNonZero(mask) <= mask.size:
        return None
    rows = np.flatnonzero(2 * mask.sum(axis=1) > mask.shape[1])
    if not len(rows) or rows[0] != 0:
        return None
    end = int(rows[-1]) + 1
    if end < _MIN or end == len(mask):
        return None
    ok, counts = _counts(mask[:end])
    rest = cv2.inRange(lab[end:], tuple(near["low_lab8"]), tuple(near["high_lab8"]))
    n = cv2.countNonZero(rest)
    if not ok or 2 * n <= rest.size:
        return None
    x, y, u, _ = box
    return dict(
        panel_px=[x, y, u, y + end],
        panel=counts,
        remaining_pixels=rest.size,
        remaining_paper_pixels=n,
    )


def _observe(r, page, image, paper, near):
    box = fill_evidence._interior(r, page)
    if box is None or not open_edges._inside(page, *box):
        return "unsupported_interior", None
    x, y, u, v = box
    lab = cv2.cvtColor(image[y:v, x:u], cv2.COLOR_BGR2LAB)
    center = pixels._paper(lab[::2, ::2], 45)
    de = float(np.linalg.norm(center - paper))
    # A normalized half-pixel can round differently from the projection
    # before serialization. Do not adopt a new interior on that basis.
    if de < _DELTA or round(de, 3) != r["fill_de"]:
        return "contrast_not_reproduced", None
    support = _support(lab, center, paper)
    ok, counts = _counts(support)
    partial = None
    bounds = None
    if not ok:
        if r["fill_style"] == "shaded_header":
            partial = _partial(support, lab, box, near)
        if partial is None:
            direct = _diameter(lab, center, paper)
            if direct is None:
                return "interrupted_panel", None
            counts, bounds = direct
    flanks = _local_paper(image, page, box, near)
    if sum(f["majority"] for f in flanks.values()) < 2:
        return "insufficient_local_paper", None
    proof = dict(
        interior_px=list(box), panel_lab=center.tolist(), delta_e=de, support=counts, flanks=flanks
    )
    if partial:
        return "partial_header_panel", dict(proof, **partial)
    if bounds:
        proof["lab_bounds"] = bounds
    return "confirmed", proof


def analyze(m, p, o, page, issued, *, selected, alternate, image=None):
    """Return positive witnesses by ID. Index denotes the proposal position."""
    masks.validate(issued)
    candidates = _plan(m, p, o, page, issued, alternate)
    evidence = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        issued_sha256=sha(encode(issued)),
        raster_sha256=page["raster_sha256"],
        alternate_sha256=alternate["observation_sha256"] if alternate is not None else None,
        deskewed_bgr_sha256=m["rules"]["deskewed_bgr_sha256"],
        scope="conditional_fill_only",
        training_approved=False,
        reuse_approved=False,
        paper=None,
        regions=[],
        partial_panels=[],
    )
    counts = Counter(candidates=len(candidates))

    def result(status):
        output = dict(evidence, reason=status, counts=dict(counts))
        return dict(output, observation_sha256=sha(encode(output)))

    if not candidates:
        return result("no_eligible_cells")
    image = _bind(m, p, o, page, selected, image)
    fill = o["local"]["fill"]
    paper, near = _reference(image, p, fill)
    evidence["paper"] = near
    if not near["supported"]:
        counts["uncertain_page_paper"] = len(candidates)
        return result("uncertain_page_paper")
    for rid, (i, role_resolved) in candidates.items():
        r = p["regions"][i]
        reason, proof = _observe(r, page, image, paper, near)
        counts[reason] += 1
        if proof is None:
            continue
        prior = fill["regions"][i]
        semantic = m["semantic"]["regions"][i]
        ok = reason == "confirmed"
        evidence["regions" if ok else "partial_panels"].append(
            dict(
                id=rid,
                index=i,
                mask=ok,
                fill_style=r["fill_style"] if ok else None,
                prior_sha256=sha(encode(prior)),
                reading_sha256=sha(encode(semantic)),
                role_resolved=role_resolved,
                proof=proof,
            )
        )
    return result("confirmed" if evidence["regions"] else "no_complete_witness")
