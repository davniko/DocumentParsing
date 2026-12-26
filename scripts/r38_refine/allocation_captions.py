"""Image-supported horizontal placement of a single independently owned label.

Only for preauthenticated issued targets and allocation_support.prepare
frames. Call needs_image first. The consumer must bind the deskewed BGR to
its source with allocation_support.bind_image, once per page before analyze.
Both the OCR polygon and a separate raster footprint must support the same
placement. A contrary attribute reading always vetoes. No inferred role,
quantity, blank, caption text, chrome kind or training permission.
"""

from __future__ import annotations

import math
import sys

import cv2
import numpy as np

from scripts.r38_supervision.store import address, check, encode, sha

from . import attribute_targets, ink, local_controls, open_edges, verified_chrome

_PLACE = "caption_placement"
_CHROME = "static_chrome_kind"


def modules():
    return [
        sys.modules[__name__],
        ink,
        open_edges,
        verified_chrome,
        attribute_targets,
        *local_controls.modules(),
    ]


def _issued(p, m, o, row, data, proof, page, review):
    """The frame and the original labels must describe the same restricted source."""
    check(
        address(m)
        == address(o)
        == address(row)
        == address(p["native_ref"])
        == address(p["split_binding"])
        == (page["source_sha256"], page["source_page_index"])
        == (p["source_sha256"], p["source_page_index"])
        and p["split"] == row["split"] == page["split"] in ("train", "expansion")
        and p["use"] == row["use"] == page["use"] == "bill"
        and p["stratum"] != "exposed"
        and not row["annotation_holds"]
        and row["source_decision"] == "bill_measured"
        and not p["reader_errors"]
        and row["annotation_lane"]
        == o["annotation_lane"]
        == m["annotation_lane"]
        in ("development", "known_form")
        and row["proposal_sha256"]
        == p["proposal_sha256"]
        == o["proposal_sha256"]
        == m["proposal_sha256"]
        and row["attribute_call_id"] == (review["call_id"] if review else None)
        and all(
            row[name] == p["split_binding"][name]
            for name in ("role", "split", "split_group_id", "isolation_group_id")
        )
        and p["raster_sha256"] == page["raster_sha256"] == row["raster_sha256"]
        and row["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and p["raster_only"] is page["raster_only"] is row["transfer_approved"] is False
        and all(t["training_approved"] is False for t in (p, m, o, row, page, p["split_binding"]))
        and (
            row["route"] == "measurements" and not row["blocks"] and row["target"]
            if proof is None
            else row["route"] == "review"
            and row["blocks"]
            and not row["target"]
            and proof["target_sha256"] == sha(encode(data))
        ),
        "Unissued or detached placement source",
    )


def _classify(bounds, rect):
    """Compare distance to left alignment with distance to the cell axis.

    Use half of the observed row height as the vertical-axis alignment
    tolerance in either direction (one line-height-wide band). Separate
    the two candidate alignments by more than their combined pixel rounding.
    A full-width line does not indicate which alignment was intended.
    """
    x, _, u, _ = bounds
    a, b, c, d = rect
    half = (d - b) / 2
    left, right = a - x, u - c
    offset = (left - right) / 2
    if -offset > max(left + 1, half):
        return "top_left"
    if abs(offset) <= half and abs(offset) + 1 < min(left, right):
        return "top_center"
    return None


def _position(bounds, rect, entries):
    """Adjacent OCR boxes may overlap. Their midpoint rows may not."""
    x, y, u, v = bounds
    a, b, c, d = rect
    mid = (b + d) / 2
    if not (x <= a < c <= u and y <= b < d <= v and mid < (y + v) / 2):
        return None
    if not entries and b - y > (y + v) / 2 - mid:
        return None
    if any(mid >= z[1] or d >= (z[1] + z[3]) / 2 for z in entries):
        return None
    return _classify(bounds, rect)


def _line(image, page, paper, bounds, rect):
    """Measure ink throughout the central half of the printed row.

    Use the established strong local contrast on a full morphology halo.
    Exclude a pixel at each wall for independent edge rounding, full-height
    border pixels at the two margins and isolated single samples. Reject
    ink beyond the native row by more than one pixel, including a second
    omitted label. This is ordinal support only. No absence or text claim.
    """
    x, _, u, _ = bounds
    a, b, c, d = rect
    mid = (b + d) / 2
    height = round(d - b)
    sy = math.floor((b + mid) / 2)
    ey = math.ceil((d + mid) / 2)
    sx = math.ceil(x + 1)
    ex = math.floor(u - 1)
    if height < 1 or not open_edges._inside(page, sx, sy, ex, ey):
        return None
    pad = max(3, height | 1) - 1
    lx, ly = max(0, sx - pad), max(0, sy - pad)
    _, dark = ink._contrast(image[ly : ey + pad, lx : ex + pad], paper, height)
    roi = dark[sy - ly : ey - ly, sx - lx : ex - lx].view(np.uint8)
    supported = roi & (
        cv2.boxFilter(roi, cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) > 1
    )
    counts = supported.sum(axis=0)
    interior = np.flatnonzero(counts < len(roi))
    if not len(interior):
        return None
    counts[: interior[0]] = 0
    counts[interior[-1] + 1 :] = 0
    active = np.flatnonzero(counts)
    if not len(active):
        return None
    xs, xe = map(int, (sx + active[0], sx + active[-1] + 1))
    # A small central fragment cannot prove the alignment of the full
    # heading. Require both observed ends within the same half-height band
    # as the alignment decision and support on both sides of its midpoint.
    if xs < a - 1 or xe > c + 1 or max(xs - a, c - xe) > (d - b) / 2 or not xs < (a + c) / 2 < xe:
        return None
    return [xs, b, xe, d]


def _candidates(p, m, o, row, data, proof, review, page, frame, veto):
    """Keep caption evidence independent of packet uncertainty and unrelated cells."""
    _issued(p, m, o, row, data, proof, page, review)
    d, _, _ = attribute_targets.decide(p, o, review)
    if review and not d:
        return
    local = o["local"]
    tokens = dict(
        zip(data["region_order"], data["regions"][: len(data["region_order"])], strict=True)
    )
    provisional = []
    for i, r in enumerate(p["regions"]):
        rid = r["id"]
        v = tokens[rid]["values"]
        # attribute_chrome._location accepts any left bias beyond a
        # pixel if both readers say top_left. Audit just that marginal
        # extension, with paired ownership and *both* x sides measured.
        conflict = v[_PLACE] is not None
        if conflict and not (
            d
            and v[_PLACE] == r[_PLACE] == d["regions"][i][_PLACE] == "top_left"
            and v["x1"] is not None
            and v["x2"] is not None
        ):
            continue
        if veto is not None and veto != conflict:
            continue
        if not (
            rid in frame.eligible
            and rid in frame.centers
            and r["region_kind"] == v["region_kind"] in verified_chrome._FIELD_BOXES
            and r["semantic_role"] == v["semantic_role"] is not None
            and r[_PLACE] in ("top_left", "top_center")
            and v[_CHROME] == r[_CHROME] == "caption_only"
            and v["orientation"] == r["orientation"] == "horizontal"
            and len(r["static_line_ids"]) == 1
            and not r["mixed_line_ids"]
            and not r["unresolved_line_ids"]
        ):
            continue
        prior = local["chrome"]["regions"][i]
        j = r["static_line_ids"][0]
        if not (
            prior["id"] == rid
            and prior[_PLACE] is None
            and prior[_CHROME] == "caption_only"
            and prior["proof"]["kind_basis"] == "field_stationery"
            and prior["proof"]["stationery_line_ids"] == [j]
        ):
            continue
        if d:
            q = d["regions"][i]
            if not (
                q["id"] == rid
                and q[_CHROME] in (None, "caption_only")
                and q[_PLACE] in (None, r[_PLACE])
                and q["basis"] in (None, "mixed" if r["clerk_line_ids"] else "fixed")
                and (q["basis"] is None or j in q["line_ids"])
            ):
                continue
        provisional.append((r, j, prior["proof"], conflict))
    if not provisional:
        return
    erased = set(proof["erased"]) if proof else set()
    unsafe, _, clean = local_controls._dependencies(p, m, o, tokens, erased, None)
    uncertain = {z["native_idx"] for z in m["variation"]["flags"]}
    uncertain.update(z["native_idx"] for z in m["variation"]["evidence"] if z["counters"])
    typed = {z["native_idx"]: z for z in m["typography"]["lines"]}
    for r, j, witness, conflict in provisional:
        rid = r["id"]
        lines = [j, *r["clerk_line_ids"]]
        if rid in unsafe or not set(lines) <= clean - uncertain:
            continue
        bounds = witness["bounds_px"]
        check(
            all(
                math.isclose(x, y * n, rel_tol=0, abs_tol=1e-8)
                for x, y, n in zip(bounds, frame.boxes[rid], page["deskew_wh"] * 2, strict=True)
            )
            and all(typed[i]["id"] == rid for i in lines),
            "Detached caption frame",
        )
        rect = typed[j]["polygon_box_px"]
        entries = [typed[i]["polygon_box_px"] for i in lines[1:]]
        mode = _position(bounds, rect, entries)
        if conflict:
            if mode != "top_center":
                continue
            left, right = rect[0] - bounds[0], bounds[2] - rect[2]
            # Keep even a half-line perturbation plus independent rounding
            # from swapping the closer alignment for a tight caption.
            if min(left, right) <= abs(left - right) / 2 + (rect[3] - rect[1]) / 2 + 1:
                continue
        elif mode != r[_PLACE]:
            continue
        yield rid, j, r[_PLACE], bounds, rect


def needs_image(p, m, o, row, data, proof, review, page, *, frame):
    return next(_candidates(p, m, o, row, data, proof, review, page, frame, None), None) is not None


def _measure(p, m, o, row, data, proof, review, page, frame, image, veto):
    result = {}
    for rid, j, value, bounds, rect in _candidates(
        p, m, o, row, data, proof, review, page, frame, veto
    ):
        check(image is not None, "Missing source for caption measurement")
        observed = _line(image, page, p["pixel_audit"]["page_bg_lab"], bounds, rect)
        expected = "top_center" if veto else value
        if not observed or _classify(bounds, observed) != expected:
            continue
        # A long label nearly filling a cell cannot establish centering.
        # Require a full row height of visible breathing room beyond the
        # combined pixel-rounding tolerance on *both* sides.
        if (
            expected == "top_center"
            and min(observed[0] - bounds[0], bounds[2] - observed[2]) <= rect[3] - rect[1] + 1
        ):
            continue
        result[rid] = dict(
            value=value,
            reason="measured_margins_contradict_left"
            if veto
            else "paired_fixed_line_and_visible_ink",
            evidence=dict(
                native_idx=j,
                bounds_px=bounds,
                polygon_px=rect,
                stroke_interval_px=[observed[0], observed[2]],
            ),
        )
    return result


def analyze(p, m, o, row, data, proof, review, page, *, frame, image):
    return _measure(p, m, o, row, data, proof, review, page, frame, image, False)


def withhold(p, m, o, row, data, proof, review, page, *, frame, image):
    """Report marginal left assignments to mask. Never replace with another label."""
    if review is None:
        return {}
    return _measure(p, m, o, row, data, proof, review, page, frame, image, True)
