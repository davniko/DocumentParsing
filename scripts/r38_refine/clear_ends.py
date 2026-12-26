"""Additional local observations at unchanged, previously unresolved open cuts.

Two narrow cases are supported. A single missing semantic label need not
invalidate a fully occupied assignment and an entirely white corridor. A
perpendicular rule can explain ink at the end of a cut if both detectors agree
exactly and its cross section is identical on and beyond the cut. Every other
pixel of the full corridor must be pure white. Never extrapolate this local
visible-ink observation to a hidden stroke, an unfilled form, or another cut.

Use the original audited row and its sealed rules, open_edges and drawn_edges
observations, or their direct replay. The caller verifies scope and the audit.
Proof paths refer to row/, proposal/ and these same physical observations.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from scripts.r38_refine import geometry_checks, open_edges, rule_audit, verified_rules
from scripts.r38_refine.ink_layout import SIDES
from scripts.r38_supervision.store import check, sha


def _result(reason, proof, *, x=None, n=None, status="unresolved"):
    ok = x is not None
    return dict(
        status=status,
        mask=ok,
        coordinate_mask=ok,
        weight_mask=ok,
        weight="none" if ok else None,
        center_px=x,
        coordinate_norm=x / n if ok else None,
        proof=proof,
        reasons=[reason] if reason else [],
    )


def _disputed(row, base):
    """Veto disagreement in either direction, including incoming assignments."""
    conflicts = set()
    spans = row["semantic"]["spans"]
    for s in spans:
        first = s["first"]["region_id"]
        check(
            first in base.index and s["native_idx"] in base.own[base.index[first]],
            "Detached first placement",
        )
        other = s["second"]
        if other and other["region_id"] != first:
            conflicts.update((first, other["region_id"]))
    if row["targeted"]:
        for s in row["targeted"]["spans"]:
            prior = spans[s["span_index"]]
            check(s["native_idx"] == prior["native_idx"], "Detached targeted placement")
            first = prior["first"]["region_id"]
            focus = s["focus"]
            if not focus:
                conflicts.add(first)
            elif focus["region_id"] != first:
                conflicts.update((first, focus["region_id"]))
    return conflicts


def _semantic_only(r, side, band, proof):
    # Recheck the assignment and both original scans. The sole unavailable
    # fact must be a region label. No replacement label is ever assigned.
    labels = (r["region_kind"], r["semantic_role"])
    e = r["edge_details"][side]
    if not (
        labels.count(None) == 1
        and "margin_sidebar" not in labels
        and r["orientation"] == "horizontal"
        and r["ownership_confidence_mask"]
        and all(x == "proposed" for x in r["ownership_confidence_mask"].values())
        and r["vlm_borders"][side] is False
        and r["borders"][side] == "none"
        and "vector_conflict" not in e
    ):
        return "unconfirmed_open_assignment"
    proof["missing_label"] = "region_kind" if labels[0] is None else "semantic_role"
    check(
        band["span_source"] == "original_search" and e["span_px"] == band["span_px"],
        "Detached original search",
    )
    if band["status"] != "weak_or_open" or band["paths"]:
        return "contrary_or_missing_inverse_evidence"
    length = band["span_px"][1] - band["span_px"][0]
    if (
        band["peak_samples"] >= open_edges._MIN_LINE * length
        or e["peak_continuity"] >= open_edges._MIN_LINE
    ):
        return "possible_partial_line"
    return None


def _endpoints(page, view, axis, cut, span, r, audit, prior, proof):
    """Account for exact perpendicular footprints, never search for a white subinterval."""
    radius = max(1, page["deskew_wh"][axis] * open_edges._RADIUS)
    a, b = math.floor(cut - radius), math.ceil(cut + radius)
    lo, hi = math.floor(span[0]), math.ceil(span[1])
    original = hi - lo
    proof.update(original_span_px=[lo, hi], endpoints=[])
    # Compare against a whole disjoint corridor of the same size on each
    # flank. A stem, a corner or a change of weight fails exact equality.
    start, stop = a - (b - a), b + (b - a)
    for high, endpoint in enumerate(span):
        side = SIDES[1 - axis + 2 * high]
        witness = prior["edges"][side]
        if witness["status"] not in ("pdf_and_raster", "paired_raster"):
            continue
        band = audit["edges"][side]
        e = r["edge_details"][side]
        left, right = band["band_px"]
        if not (
            witness["coordinate_mask"]
            and r["vlm_borders"][side] is True
            and endpoint == witness["center_px"] == e["measured_px"] == band["center_px"]
            and e["width_px"] == right - left
        ):
            return "unconfirmed_transverse_footprint"
        box = (left, start, right, stop) if axis else (start, left, stop, right)
        if not open_edges._inside(page, *box):
            return "unobserved_flank"
        wall = view[start:stop, left:right]
        profile = wall[0, :, 0]
        # Require a neutral stroke with a black core, including every dark
        # antialias sample of the measured band. Check all three channels.
        if (
            profile.min() != 0
            or profile.max() >= 255 - rule_audit._DARK
            or not (wall == profile[None, :, None]).all()
        ):
            return "nonconstant_transverse_stroke"
        proof["endpoints"].append(
            dict(
                side=side,
                band_px=[left, right],
                flank_intervals_px=[[start, a], [b, stop]],
                source_status=witness["status"],
                exact_profile=True,
            )
        )
        if high:
            hi = left
        else:
            lo = right
    if not proof["endpoints"]:
        return "no_corroborated_endpoint"
    # Preserve the PDF index's minimum 8-pixel span and rule_audit coverage.
    if hi - lo < max(8, rule_audit._OVERLAP * original):
        return "insufficient_interior"
    return None


def _side(m, p, page, image, base, rects, disputed, i, slot, prior, opened, drawn):
    r = base.regions[i]
    side = SIDES[slot]
    axis = slot % 2
    old = opened["edges"][side]
    if any(
        v["edges"][side]["coordinate_mask"] or v["edges"][side]["weight_mask"]
        for v in (prior, opened, drawn)
    ):
        return _result("already_observed", {})
    if old["reasons"] not in (["nonpaper_cut"], ["unconfirmed_open_assignment"]):
        return _result("outside_scope", {})
    audit = m["rules"]["regions"][i]
    band = audit["edges"][side]
    proof = dict(
        source=f"proposal/regions/{i}/edge_details/{side}",
        band=f"row/rules/regions/{i}/edges/{side}",
        prior_reason=old["reasons"][0],
    )
    failure = open_edges._screen(i, r, slot, band, proof)
    crossing = old["reasons"] == ["nonpaper_cut"]
    check(failure == (None if crossing else "unconfirmed_open_assignment"), "Detached open screen")
    if not crossing:
        failure = _semantic_only(r, side, band, proof)
        if failure:
            return _result(failure, proof)
        proof["owner_mask"] = f"proposal/regions/{i}/ownership_confidence_mask"
    if r["id"] in disputed or r["unresolved_line_ids"]:
        return _result("unresolved_placement", proof)
    if (
        "vector_matches" in r["edge_details"][side]
        or band["pdf_status"] != "no_matching_declaration"
    ):
        return _result("contrary_declaration", proof)
    failure = open_edges._space(base, rects, i, slot, proof)
    if failure:
        return _result(failure, proof)
    cut = float(rects[i, slot])
    span = [float(rects[i, j]) for j in (1 - axis, 3 - axis)]
    view = image if axis else image.transpose(1, 0, 2)
    if crossing:
        failure = _endpoints(page, view, axis, cut, span, r, audit, prior, proof)
        if failure:
            return _result(failure, proof)
        check(proof["original_span_px"] == old["proof"]["span_px"], "Detached open interval")
        for end in proof["endpoints"]:
            if end["side"] == SIDES[1 - axis]:
                span[0] = end["band_px"][1]
            else:
                span[1] = end["band_px"][0]
    failure = open_edges._paper(
        page,
        image,
        p["pixel_audit"]["page_bg_lab"],
        m["ink"]["probe_height_px"],
        axis,
        cut,
        span,
        proof,
    )
    if failure:
        return _result(failure, proof)
    a, b = proof["corridor_px"]
    lo, hi = proof["span_px"]
    if not proof["uniform_bgr"] or view[a:b, lo:hi].min() != 255:
        return _result("nonwhite_corridor", proof)
    if crossing:
        check([a, b] == old["proof"]["corridor_px"], "Detached open corridor")
    proof["pure_white"] = True
    status = "perpendicular_end" if crossing else "uniform_paper"
    return _result(None, proof, x=cut, n=page["deskew_wh"][axis], status=status)


def analyze(m, p, page, image, rules, opens, more):
    """Only add observations on sides with no existing coordinate or weight."""
    verified_rules._bind(m, p, page)
    check(
        all(
            o["training_approved"] is o["reuse_approved"] is False
            and o["proposal_sha256"] == p["proposal_sha256"]
            and (o["regions"] is None) == (p["regions"] is None)
            for o in (rules, opens, more)
        )
        and isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and sha(memoryview(np.ascontiguousarray(image)))
        == opens["deskewed_bgr_sha256"]
        == more["deskewed_bgr_sha256"]
        == m["rules"]["deskewed_bgr_sha256"],
        "Detached open supplements",
    )
    out = dict(
        proposal_sha256=p["proposal_sha256"],
        deskewed_bgr_sha256=opens["deskewed_bgr_sha256"],
        training_approved=False,
        reuse_approved=False,
        regions=None,
        counts={},
        review_reasons=[],
    )
    if p["regions"] is None:
        out["review_reasons"] = ["reader_failed"]
        return out
    base = geometry_checks.Baseline(page, p)
    rects = base.rects.copy()
    cuts = verified_rules._cuts(m, p, page["deskew_wh"])
    for rid, box in m["allocation"]["allocation_px"].items():
        rects[base.index[rid]] = box
    check(
        base.guard(rects) is None and base.summary(rects) == m["allocation"]["after"],
        "Inconsistent open-side allocation",
    )
    disputed = _disputed(m, base)
    counts = Counter()
    regions = []
    for i, (r, prior, opened, drawn) in enumerate(
        zip(p["regions"], rules["regions"], opens["regions"], more["regions"], strict=True)
    ):
        check(
            r["id"] == prior["id"] == opened["id"] == drawn["id"]
            and prior == verified_rules._region(i, m, p, page["deskew_wh"], cuts),
            "Detached region evidence",
        )
        edges = {}
        for j, side in enumerate(SIDES):
            edge = _side(m, p, page, image, base, rects, disputed, i, j, prior, opened, drawn)
            edges[side] = edge
            counts[edge["status"]] += 1
            counts.update("reason/" + reason for reason in edge["reasons"])
        regions.append(dict(id=r["id"], edges=edges))
    out.update(regions=regions, counts=dict(sorted(counts.items())))
    return out
