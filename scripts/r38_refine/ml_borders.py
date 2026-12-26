"""Conditional border evidence on unchanged, issued R38 allocation sides.

An additional physical cross-section gives binary presence only. For a
negative label require an existing open allocation, agreement on an open
side, an unobstructed native/neighbor check and an independent search over
the entire rendered strip. No reader rectangle establishes absence. No
unreleased side, moved cell, neighboring token or signed label is changed.

The caller supplies authenticated allocation inputs, merged targets and
trace. The negative describes this rendered side at the allocation scale.
It does not certify an unprinted source form or authorize use of the page.
"""

from __future__ import annotations

import math
import sys
from collections import Counter

import cv2
import numpy as np

from scripts.r38_supervision import pixels_support, vectors_native
from scripts.r38_supervision.store import check, encode, sha

from . import allocation_open, allocation_support, masks, open_edges, rule_audit, verified_rules

# Eight pixels are the shortest indexed rule. A quarter of a side is the
# minimum directional support of an interrupted border in the R38 checks.
_MIN_LENGTH = 8
_OCCUPANCY = open_edges._MIN_LINE


def modules():
    return [
        sys.modules[__name__],
        allocation_open,
        allocation_support,
        masks,
        open_edges,
        rule_audit,
        verified_rules,
        pixels_support,
        vectors_native,
    ]


def _plan(p, m, o, frame, merged, trace):
    check(
        p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        == m["rules"]["proposal_sha256"]
        and not frame.eligible.intersection(frame.moved),
        "Detached ML border observations",
    )
    order = merged["region_order"]
    tokens = dict(zip(order, merged["regions"][: len(order)], strict=True))
    check(
        tokens.keys() == frame.boxes.keys() and len(tokens) == len(order),
        "Wrong ML border inventory",
    )
    positions = {(z["id"], z["side"]): z for z in trace["positions"]}
    check(
        len(positions) == len(trace["positions"]) and positions.keys() <= frame.requested,
        "Unbound allocation positions",
    )
    local = o["local"]
    drawn = {}
    candidates = []
    for i, (r, a, prior, opened, extra) in enumerate(
        zip(
            p["regions"],
            m["rules"]["regions"],
            local["rules"]["regions"],
            local["opens"]["regions"],
            local["more"]["regions"],
            strict=True,
        )
    ):
        rid = r["id"]
        check(
            rid == a["id"] == prior["id"] == opened["id"] == extra["id"], "Detached border region"
        )
        if rid not in frame.eligible:
            continue
        token = tokens[rid]["values"]
        for j, s in enumerate(masks.SIDES):
            x = token[masks.XY[j]]
            if x is None or token["border_" + s] is not None or s in trace["drawn"].get(rid, {}):
                continue
            check(frame.boxes[rid][j] == x, "Detached allocation coordinate")
            extra_edge = extra["edges"][s]
            pos = positions.get((rid, s))
            if extra_edge["status"] == "cross_section":
                check(
                    pos is None
                    and extra_edge["coordinate_mask"] is True
                    and extra_edge["weight_mask"] is False
                    and extra_edge["weight"] is None
                    and extra_edge["reasons"] == ["physical_weight_unresolved"]
                    and math.isclose(x, extra_edge["coordinate_norm"], rel_tol=0, abs_tol=1e-12)
                    and r["edge_details"][s]["status"] == "observed",
                    "Detached cross-section evidence",
                )
                drawn.setdefault(rid, {})[s] = "cross_section"
                continue
            if r["vlm_borders"][s] is not False or frame.boxes[rid] != o["screen"]["boxes"][rid]:
                continue
            if pos is not None:
                if pos["source"] != "open":
                    continue
                evidence = pos["evidence"]
                check(
                    evidence["accepted"] is True
                    and evidence["reason"] == "bounded_whitespace"
                    and evidence["proof"]["reader_border"] is False,
                    "Detached whitespace decision",
                )
                source = "bounded_whitespace"
            else:
                cuts = [
                    z["edges"][s] for z in (prior, opened) if z["edges"][s]["status"] == "clear_cut"
                ]
                if not cuts:
                    continue
                check(
                    all(
                        z["coordinate_mask"]
                        and not z["weight_mask"]
                        and z["weight"] is None
                        and z["reasons"] == ["border_unresolved"]
                        and math.isclose(z["coordinate_norm"], x, rel_tol=0, abs_tol=1e-12)
                        for z in cuts
                    ),
                    "Detached clear cut",
                )
                source = "clear_cut"
            if allocation_open._inverse(r, s, a["edges"][s]) is None:
                candidates.append((i, j, source))
    return drawn, candidates


def needs_assets(p, m, o, frame, merged, trace):
    return bool(_plan(p, m, o, frame, merged, trace)[1])


def _obstacles(p, m, frame, merged, trace, drawn):
    """Include excluded and moved neighbors as possible walls, never as witnesses."""
    out = ([], [])
    tokens = dict(zip(merged["region_order"], merged["regions"], strict=False))
    for r, a in zip(p["regions"], m["rules"]["regions"], strict=True):
        rid = r["id"]
        for j, s in enumerate(masks.SIDES):
            e = r["edge_details"][s]
            b = a["edges"][s]
            if (
                e["status"] != "observed"
                and not b["paths"]
                and b["status"] not in ("multiple_bands", "dark_band")
                and tokens[rid]["values"]["border_" + s] in (None, "none")
                and s not in trace["drawn"].get(rid, {})
                and s not in drawn.get(rid, {})
            ):
                continue
            axis = j % 2
            for box in (frame.boxes[rid], r["box_norm_canonical"]):
                out[axis].append((box[j], box[1 - axis], box[3 - axis]))
    return out


def _repeating(rows):
    # As in pixels_lines._periodic, require three complete periods and
    # at most one-pixel error per endpoint. Include dots and one-pixel
    # gaps here: even marks too short to label a dash can veto absence.
    for row in rows:
        active = np.flatnonzero(row)
        if len(active) < 4:
            continue
        # Dust can split one regular gap into two irregular ones. Recheck
        # each observed spacing against all its expected positions without
        # penalizing extra marks off the grid. Four hits establish three
        # periods. Use the same support fraction as a corroborated rule.
        for period in np.unique(np.diff(active)):
            if period * 3 >= len(row):
                continue
            hits = np.bincount(active % period)
            phases = np.flatnonzero(hits >= 4)
            expected = 1 + (len(row) - 1 - phases) // period
            if np.any(hits[phases] >= verified_rules._SUPPORT * expected):
                return True
        if active[-1] + 1 - active[0] < len(row) * 0.75:
            continue
        jumps = np.flatnonzero(np.diff(active) > 1)
        if len(jumps) < 3:
            continue
        gaps = active[jumps + 1] - active[jumps] - 1
        widths = active[jumps[1:]] - active[jumps[:-1] + 1] + 1
        if np.ptp(gaps) <= 2 and np.ptp(widths) <= 2:
            return True
    return False


def _strip(bgr, weak):
    """Reject persistent contrast even when a rule is too pale for the Lab scan."""
    n = bgr.shape[1]
    occupied = weak.any(axis=0)
    count = int(occupied.sum())
    if count >= _OCCUPANCY * n:
        return "visible_strip_ink", None
    # Compare each sample with the local transversal median, separately by
    # color and polarity. A transverse crossing changes a few columns. An
    # aligned stripe has persistent signed contrast, even at one code value.
    center = np.median(bgr, axis=0)
    profiles = np.median(bgr, axis=1)
    if np.any(profiles != profiles[0]):
        return "offset_color_profile", None
    peak = 0
    for marks in (bgr < center, bgr > center):
        peak = max(peak, int(marks.sum(axis=1).max()))
        if peak >= _OCCUPANCY * n:
            return "longitudinal_contrast", None
    # Protect even subthreshold longitudinal runs. An isolated speck
    # or transverse stroke does not connect successive samples.
    marks = weak | np.any(bgr != center, axis=2)
    if marks.any():
        run = cv2.morphologyEx(
            marks.astype(np.uint8),
            cv2.MORPH_OPEN,
            np.ones((1, _MIN_LENGTH), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if run.any():
            return "short_rule", None
        if _repeating(marks):
            return "periodic_ink", None
    return "no_material_rule", dict(length_px=n, occupied_columns=count, peak_signed_samples=peak)


def _observe(page, p, m, image, axis, x, span):
    width = page["deskew_wh"][axis]
    cut = x * width
    radius = max(1, width * open_edges._RADIUS)
    a, b = math.floor(cut - radius), math.ceil(cut + radius)
    lo, hi = math.floor(span[0]), math.ceil(span[1])
    rect = (lo, a, hi, b) if axis else (a, lo, b, hi)
    if hi - lo < _MIN_LENGTH or not open_edges._inside(page, *rect):
        return "short_or_padded", None
    weak = open_edges._contrast(
        image, p["pixel_audit"]["page_bg_lab"], m["ink"]["probe_height_px"], *rect
    )
    view = image if axis else image.transpose(1, 0, 2)
    return _strip(view[a:b, lo:hi], weak if axis else weak.T)


def analyze(p, m, o, page, *, frame, merged, trace, image=None, vector=None):
    """Return additional binary positives and independent ML-calibrated none labels."""
    drawn, candidates = _plan(p, m, o, frame, merged, trace)
    absent = {}
    counts = Counter(cross_section=sum(map(len, drawn.values())), candidates=len(candidates))
    if candidates:
        check(
            image is not None and page["deskew_wh"] == p["deskew_wh"],
            "Missing or detached ML border assets",
        )
        allocation_support.bind_image(image, page, m)
        rules = None
        obstacles = _obstacles(p, m, frame, merged, trace, drawn)
        for i, j, source in candidates:
            rid = p["regions"][i]["id"]
            box = frame.boxes[rid]
            axis = j % 2
            x = box[j]
            u, v = box[1 - axis :: 2]
            w = page["deskew_wh"][axis]
            h = page["deskew_wh"][1 - axis]
            span = u * h, v * h
            if any(
                abs(x - c) <= open_edges._RADIUS and min(b, v) > max(a, u)
                for c, a, b in obstacles[axis]
            ):
                counts["competing_wall"] += 1
                continue
            reason, proof = _observe(page, p, m, image, axis, x, span)
            if not proof:
                counts[reason] += 1
                continue
            # The audit partitions the entire native index. Fetch and
            # recheck even rejected (dashed, clipped or pale) paths on
            # pages with any declarations. Never reload an empty index.
            if rules is None:
                rules = ([], [])
                audit = m["rules"]
                if audit["eligible_paths"] or audit["excluded_paths"]:
                    check(callable(vector), "Missing vector loader")
                    original = vector()
                    check(
                        original["training_approved"] is False
                        and sha(encode(original)) == p["primitive_sha256"],
                        "Detached border vector",
                    )
                    rules = pixels_support.Corroboration(page, original, None).rules
                    check(
                        sum(map(len, rules))
                        == audit["eligible_paths"] + sum(audit["excluded_paths"].values()),
                        "Changed physical path inventory",
                    )
            if any(
                abs(x * w - c) <= w * open_edges._RADIUS + (obj["width_px"] or 0) / 2
                and min(b, span[1]) > max(a, span[0])
                for a, b, c, obj in rules[axis]
            ):
                counts["native_mark"] += 1
                continue
            counts[reason] += 1
            absent.setdefault(rid, {})[masks.SIDES[j]] = dict(reason=reason, source=source, **proof)
    return dict(drawn=drawn, absent=absent, diagnostics=dict(counts))
