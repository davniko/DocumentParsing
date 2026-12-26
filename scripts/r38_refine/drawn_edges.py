"""Additional positive evidence on proposed V7 stroke centers.

Only a supplement to verified_rules and open_edges on the same measurement.
The reader's position is never changed. Unlike a peak in the CIELAB scan,
the cross-section test requires visible darkening at the proposed position
relative to BOTH flanks. A second path checks PDF objects whose explicit
rectangular clipping regions strictly contain the complete painted object.
A clipped declaration never supplies a position by itself. Widths in points
are declared PDF widths, never raster estimates. Evidence masks are local,
conditional on ownership, and do not assign permission or semantic meaning.

Call with the guarded, authenticated Evidence.measure result and originals
from Evidence.ev. The caller verifies the source archive or runs the upstream
functions directly. All spans are half-open in the aligned pixel frame.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from scripts.r38_supervision.pixels_lines import stroke
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import address, check, encode, sha

from . import open_edges, rule_audit, verified_rules
from .ink_layout import SIDES

# Reuse the inverse audit's three-pixel flank, 20-level contrast, 80% length
# and ±0.003 search. Use the same one-pixel center and two-pixel width
# tolerances as verified_rules. Never widen the search for a failed side.
_FLANK = 3
_MIN_LEN = 8


def _profile(page, image, axis, x, span):
    """Measure separate cross sections; a tilted line need not peak on a fixed row."""
    view = image if axis else image.transpose(1, 0, 2)
    a = math.ceil(x - len(view) * rule_audit._RADIUS - 0.5)
    b = math.floor(x + len(view) * rule_audit._RADIUS - 0.5) + 1
    lo, hi = span
    n = hi - lo
    stripe = (lo, a - _FLANK, hi, b + _FLANK) if axis else (a - _FLANK, lo, b + _FLANK, hi)
    if not (a < b and n >= _MIN_LEN and open_edges._inside(page, *stripe)):
        return dict(status="insufficient_frame")
    # Channel-wise median on each side tolerates a single speckle. Compare
    # within the same channel, so a colored line may have little gray contrast.
    left = np.partition(view[a - _FLANK : a, lo:hi], 1, axis=0)[1]
    right = np.partition(view[b : b + _FLANK, lo:hi], 1, axis=0)[1]
    delta = np.minimum(left, right).astype(np.int16) - view[a:b, lo:hi]
    active = delta.max(axis=2) > rule_audit._DARK
    begin = active.argmax(axis=0)
    end = len(active) - active[::-1].argmax(axis=0)
    width = end - begin
    center = a + (end + begin) / 2
    # Reject multiple runs, missing runs and runs cut by the search bounds.
    clean = (width == active.sum(axis=0)) & (begin > 0) & (end < len(active))
    proof = dict(window_px=[a, b], length_px=n, single_runs=int(clean.sum()))
    if proof["single_runs"] < rule_audit._SUPPORT * n:
        return dict(proof, status="insufficient_runs")
    med = float(np.median(center[clean]))
    w = float(np.median(width[clean]))
    aligned = (
        clean
        & (abs(center - med) <= verified_rules._PIXEL)
        & (abs(width - w) <= verified_rules._WIDTH_PX)
    )
    proof.update(center_px=med, width_px=w, aligned_runs=int(aligned.sum()))
    return dict(
        proof,
        status="observed" if proof["aligned_runs"] >= rule_audit._SUPPORT * n else "unstable_runs",
    )


def _white(image, axis, e, dpi):
    """Count all-white slices and adjacent dark print at the directional scan offset."""
    view = image if axis else image.transpose(1, 0, 2)
    lo, hi = e["span_px"]
    n = hi - lo
    start = e["measured_px"] - e["width_px"] / 2
    a = int(start)
    b = a + e["width_px"]
    check(
        a == start and 0 <= a < b <= len(view) and 0 <= lo < hi <= view.shape[1],
        "Detached measured footprint",
    )
    # Direction.from_lab sets this shift on the 200 dpi calibration grid.
    shift = max(7, round(9 * dpi / 200) | 1)
    blank = (view[a:b, lo:hi] == 255).all(axis=(0, 2))
    hits = int(blank.sum())
    if hits < rule_audit._SUPPORT * n:
        return None
    nearby = None
    if a >= shift and b + shift <= len(view):
        adj = np.minimum(view[a - shift : b - shift, lo:hi], view[a + shift : b + shift, lo:hi])
        nearby = int((adj.min(axis=(0, 2)) < 255 - rule_audit._DARK).sum())
    return dict(white_slices=hits, span_samples=n, offset_px=shift, adjacent_dark_slices=nearby)


def _contains(clip, box):
    """Simple closed axis-aligned rectangle in the object's parent coordinate frame."""
    if len(clip) not in (4, 5) or clip[0][0] != "M" or any(c[0] != "L" for c in clip[1:]):
        return False
    if not clip[-1][3] or any(c[3] for c in clip[:-1]):
        return False
    pts = [(x, y) for _, x, y, _ in clip]
    if len(pts) == 5 and pts.pop() != pts[0]:
        return False
    xs, ys = zip(*pts, strict=True)
    if len(set(pts)) != 4 or len(set(xs)) != 2 or len(set(ys)) != 2:
        return False
    if any(x != u and y != v for (x, y), (u, v) in zip(pts, pts[1:] + pts[:1], strict=True)):
        return False
    x, y, u, v = box
    return min(xs) < x <= u < max(xs) and min(ys) < y <= v < max(ys)


class _Clips:
    """Verify local clips in parent space. No inverse transform of clip paths is needed."""

    def __init__(self, vector, page, p):
        check(
            vector["training_approved"] is False
            and vector["owner"] == p["split_binding"]["owner"]
            and sha(encode(vector)) == p["primitive_sha256"],
            "Detached drawing source",
        )
        self.objects = {tuple(o["object_id"]): o for o in vector["objects"]}
        check(len(self.objects) == len(vector["objects"]), "Duplicate drawing identity")
        self.allowed = (
            vector["source_kind"] == "pdf"
            and not vector["review_reasons"]
            and not vector["counts"].get("text_clip")
        )
        self.rules = Corroboration(page, vector, None).rules

    def _clear(self, key, kind):
        obj = self.objects[key]
        # Only direct clips are inspected. Clipping inherited from a form,
        # mixed fill/stroke objects and nonrectangular paths remain unresolved.
        return (
            obj["kind"] == "path"
            and obj["active"]
            and obj["clipped"]
            and bool(obj.get("clips_parent"))
            and obj["stroked"] is (kind == "stroke")
            and bool(obj["fill_mode"]) == (kind == "fill")
            and all(
                self.objects[key[:i]]["kind"] == "form" and not self.objects[key[:i]]["clipped"]
                for i in range(1, len(key))
            )
            and all(_contains(c, obj["bounds_parent"]) for c in obj["clips_parent"])
        )

    def declaration(self, axis, n, e, proof):
        if not self.allowed:
            return None
        x = e["canonical_px"]
        lo, hi = e["span_px"]
        candidates = []
        for start, stop, center, obj in self.rules[axis]:
            if abs(center - x) > rule_audit._RADIUS * n:
                continue
            overlap = min(stop, hi) - max(start, lo)
            # Even a shorter local crossing can invalidate an apparently
            # unique match. Match pixels_support's 50% competition interval.
            if overlap >= (hi - lo) / 2 and (obj["width_px"] is None or obj["width_px"] <= 8):
                candidates.append((overlap, center, obj))
        if len(candidates) != 1:
            return None
        overlap, center, obj = candidates[0]
        color = obj["rgba"]
        ref = e["vector_matches"][0]
        key = tuple(obj["object_id"])
        if not (
            overlap >= rule_audit._OVERLAP * (hi - lo)
            and obj["clipped"]
            and not obj["dashed"]
            and color is not None
            and color[3] == 255
            and min(color[:3]) < 255 - rule_audit._DARK
            and key == tuple(ref["object_id"])
            and ref["clipped"]
            and not ref["dashed"]
            and round(obj["width_pt"], 5) == ref["width_pt"]
            and round(center - e["measured_px"], 3) == ref["offset_px"]
            and self._clear(key, obj["kind"])
        ):
            return None
        proof.update(
            object_id=list(key),
            clip_count=len(self.objects[key]["clips_parent"]),
            overlap=overlap / (hi - lo),
            vector_match_index=0,
        )
        return dict(
            center_px=center,
            width_pt=obj["width_pt"],
            width_px=obj["width_px"],
            weight=stroke(obj["width_pt"]),
        )


def _clipped(e):
    return len(e.get("vector_matches", ())) == 1 and e["vector_matches"][0]["clipped"]


def _eligible(e, prior):
    if e["status"] != "observed" or prior["weight_mask"]:
        return False
    if prior["coordinate_mask"]:
        return _clipped(e)
    return prior["reasons"] in (["weak_or_open"], ["weak_directional_support"])


def _opposite(r, side):
    a = r["edge_details"][SIDES[side]]
    b = r["edge_details"][SIDES[(side + 2) % 4]]
    if b["status"] != "observed":
        return True
    gap = abs(a["canonical_px"] - b["canonical_px"])
    return gap > (a["width_px"] + b["width_px"]) / 2


def _side(page, image, p, r, i, slot, band, prior, opened, clips):
    side = SIDES[slot]
    e = r["edge_details"][side]
    axis = slot % 2
    n = image.shape[1 - axis]
    proof = dict(
        source=f"proposal/regions/{i}/edge_details/{side}",
        band=f"row/rules/regions/{i}/edges/{side}",
    )
    result = verified_rules._result
    if e["status"] != "observed":
        return result(proof, "not_drawn_proposal")
    check(
        not opened["coordinate_mask"] and not opened["weight_mask"], "Conflicting open observation"
    )
    if prior["weight_mask"] or (prior["coordinate_mask"] and not _clipped(e)):
        return result(proof, "already_observed")
    blank = _white(image, axis, e, p["pixel_audit"]["calibration_dpi"])
    if blank:
        proof.update(blank)
        return result(proof, "white_measured_footprint")
    if not _eligible(e, prior) or not _opposite(r, slot):
        return result(proof, "unresolved_prior_conflict")
    if "vector_conflict" in e or e["weight"] == "dashed":
        return result(proof, "ambiguous_declaration")
    x = e["canonical_px"]
    path = None
    pdf = band["pdf_status"]
    if _clipped(e) and pdf == "no_matching_declaration":
        path = clips.declaration(axis, n, e, proof)
        if path is None:
            return result(proof, "unverified_clip")
    elif pdf == "corroborated":
        path = band["paths"][0]
        if (
            "corroborated_pt" not in e
            or e["weight"] != path["weight"]
            or not verified_rules._match_path(e, path, proof)
        ):
            return result(proof, "declaration_disagreement")
    elif pdf != "no_matching_declaration" or "vector_matches" in e:
        return result(proof, "unresolved_declaration")
    if path is None and r["vlm_borders"][side] is not True:
        return result(proof, "unconfirmed_drawn_assignment")
    positions = [x, e["measured_px"]]
    widths = [e["width_px"]]
    if band["status"] == "dark_band":
        positions.append(band["center_px"])
        widths.append(band["band_px"][1] - band["band_px"][0])
    elif band["status"] != "weak_or_open" or e["support_px"] < rule_audit._SUPPORT * (
        e["span_px"][1] - e["span_px"][0]
    ):
        return result(proof, "insufficient_independent_support")
    if not prior["coordinate_mask"]:
        profile = _profile(page, image, axis, x, e["span_px"])
        proof["cross_section"] = profile
        if profile["status"] != "observed":
            return result(proof, profile["status"])
        positions.append(profile["center_px"])
        widths.append(profile["width_px"])
    if path:
        positions.append(path["center_px"])
        widths.append(path["width_px"] if path["width_px"] is not None else 0)
        proof["declared_center_px"] = path["center_px"]
        proof["primitive_sha256"] = p["primitive_sha256"]
        proof["source_weight"] = e["weight"]
    if max(widths) - min(widths) > verified_rules._WIDTH_PX:
        return result(proof, "width_conflict")
    proof["spread_px"] = max(positions) - min(positions)
    if proof["spread_px"] > min(verified_rules._PIXEL, rule_audit._RADIUS * n):
        return result(proof, "position_conflict")
    if path:
        return result(proof, status="pdf_and_raster", x=x, n=n, path=path)
    return result(proof, "physical_weight_unresolved", status="cross_section", x=x, n=n)


def analyze(m, p, page, image, rules, opens, *, originals):
    """Supply additional observations only. Never assign negatives or move an edge."""
    verified_rules._bind(m, p, page)
    check(
        all(
            o["training_approved"] is o["reuse_approved"] is False
            and o["proposal_sha256"] == p["proposal_sha256"]
            and (o["regions"] is None) == (p["regions"] is None)
            for o in (rules, opens)
        )
        and isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and sha(memoryview(np.ascontiguousarray(image)))
        == opens["deskewed_bgr_sha256"]
        == m["rules"]["deskewed_bgr_sha256"],
        "Detached physical supplements",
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
    # Reject changed positive masks before using a measurement as a witness.
    check(
        verified_rules.analyze(m, p, page)["regions"] == rules["regions"],
        "Changed prior physical proof",
    )
    clips = None
    reports = []
    counts = Counter()
    for i, (r, a, prior, opened) in enumerate(
        zip(p["regions"], m["rules"]["regions"], rules["regions"], opens["regions"], strict=True)
    ):
        check(r["id"] == prior["id"] == opened["id"] == a["id"], "Detached region evidence")
        edges = {}
        for slot, side in enumerate(SIDES):
            e = r["edge_details"][side]
            old = prior["edges"][side]
            if clips is None and _eligible(e, old) and _clipped(e):
                clips = _Clips(originals.vec.get(address(m)), page, p)
            edge = _side(
                page, image, p, r, i, slot, a["edges"][side], old, opened["edges"][side], clips
            )
            edges[side] = edge
            counts[edge["status"]] += 1
            if edge["coordinate_mask"]:
                counts["added_coordinates"] += int(not old["coordinate_mask"])
                counts["added_weights"] += int(edge["weight_mask"])
            counts.update("reason/" + reason for reason in edge["reasons"])
        reports.append(dict(id=r["id"], edges=edges))
    if counts["reason/white_measured_footprint"]:
        out["review_reasons"].append("white_measured_footprint")
    out.update(regions=reports, counts=dict(sorted(counts.items())))
    return out
