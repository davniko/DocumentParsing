"""Re-measure adjacent cell sides on a jointly witnessed printed wall.

The original right/bottom search can follow a ray to a stroke beyond the
local search radius. A facing unmeasured side can be left at the reader's
seed. Never use a neighbor's position alone to complete that edge. Require
the original seeds to agree within A3.1, exactly one already confirmed wall,
and two fresh independent full-span measurements in the gap between the
owned detections. No confirmed coordinate moves. A paper cut or proximity
to a stroke is not proof of a printed wall.

Caller supplies authenticated audit and observations in their original order.
The result concerns geometry only. All other A5.1 gates still apply. Use the
alternate atomically through relocalized.project, including its erasures.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from scripts.r38_supervision import pixels, pixels_support
from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    chroma,
    clear_ends,
    open_edges,
    path_ends,
    relocalized,
    rule_audit,
    verified_rules,
)
from . import geometry_checks as gc
from .ink_layout import SIDES

_OVERLAP = "substantial_overlap_pairs"
_CENTERS = "polygon_center_outside"
_PRIOR = ("rules", "opens", "more", "ends", "paths")


def modules():
    return [sys.modules[__name__], path_ends, relocalized, *relocalized.modules()]


@dataclass(frozen=True)
class _Wall:
    # Endpoints are (region index, side index). The search interval is the
    # full, untrimmed gap between the two cells' owned native envelopes.
    anchor: tuple[int, int]
    moving: tuple[int, int]
    gap: tuple[float, float]


def _prior(local, i, j):
    seen = []
    for source in _PRIOR:
        e = local[source]["regions"][i]["edges"][SIDES[j]]
        if e["coordinate_mask"]:
            seen.append(e)
    if not seen:
        return None
    check(
        len({q["center_px"] for q in seen}) == 1
        and len({q["weight"] for q in seen if q["weight_mask"]}) <= 1,
        "Conflicting established side evidence",
    )
    return max(seen, key=lambda e: e["weight_mask"])


def _facing(base, start, m, local, disputed, i, j):
    for axis in (0, 1):
        a, b = sorted((i, j), key=lambda n: start[n, axis])
        if not start[a, axis] < start[b, axis] < start[a, axis + 2] < start[b, axis + 2]:
            continue
        sides = ((a, axis + 2), (b, axis))
        if any(not _eligible(base.regions[n], side, m, n, disputed) for n, side in sides):
            continue
        # Compare integer reader ticks before normalizing the difference.
        seeds = [base.regions[n]["box_1000"][s] for n, s in sides]
        if abs(seeds[1] - seeds[0]) / 1000 > verified_rules._SHARED:
            continue
        known = [pair for pair in sides if _prior(local, *pair)]
        if len(known) != 1:
            continue
        (anchor,) = known
        moving = next(pair for pair in sides if pair != anchor)
        i1, s1 = moving
        old = base.regions[i1]["edge_details"][SIDES[s1]]
        audit = m["rules"]["regions"][i1]["edges"][SIDES[s1]]
        if (
            old["status"] not in ("no_supported_rule", "ambiguous_line_support")
            or "vector_conflict" in old
            or "vector_matches" in old
            or audit["status"] != "weak_or_open"
            or audit["paths"]
        ):
            continue
        i0, s0 = anchor
        if base.regions[i0]["edge_details"][SIDES[s0]]["status"] != "observed":
            continue
        gap = (
            float(base.boxes[base.own[a], axis + 2].max()),
            float(base.boxes[base.own[b], axis].min()),
        )
        if gap[0] < start[anchor] < gap[1]:
            yield _Wall(anchor, moving, gap)


def _eligible(r, side, m, n, disputed):
    return (
        r["vlm_borders"][SIDES[side]] is True
        and r["id"] not in disputed
        and r["id"] not in m["allocation"]["allocation_px"]
        and not r["unresolved_line_ids"]
        and set(r["ownership_confidence_mask"].values()) == {"proposed"}
        and m["semantic"]["regions"][n]["status"] != "disputed"
    )


def _plan(base, start, m, local):
    disputed = clear_ends._disputed(m, base)
    walls = []
    trial = start.copy()
    for left, right in m["allocation"]["after"][_OVERLAP]:
        options = list(
            _facing(base, start, m, local, disputed, base.index[left], base.index[right])
        )
        if len(options) != 1:
            return None
        (wall,) = options
        if trial[wall.moving] not in (start[wall.moving], start[wall.anchor]):
            return None
        trial[wall.moving] = start[wall.anchor]
        walls.append(wall)
    return trial, walls


def _covered(start, trial, walls):
    # Only remove duplicate occupancy. The complete swept strip must remain
    # covered by the cells on the opposite side, even between text lines.
    spans = defaultdict(list)
    for wall in walls:
        i, s = wall.anchor
        if trial[wall.anchor] != start[wall.anchor] or trial[wall.moving] != start[wall.anchor]:
            return False
        # If both opposing sides move, an adjacent anchor may itself shrink.
        # Its retained area must reach the far edge of the discarded strip.
        normal = s % 2
        if not trial[i, normal] <= start[wall.moving] <= trial[i, normal + 2]:
            return False
        axis = 1 - normal
        spans[wall.moving].append((trial[i, axis], trial[i, axis + 2]))
    for (i, s), segments in spans.items():
        axis = 1 - s % 2
        pos = start[i, axis]
        for lo, hi in sorted(segments):
            if lo > pos:
                break
            pos = max(pos, hi)
        if pos < start[i, axis + 2]:
            return False
    return spans.keys() == set(zip(*np.nonzero(start != trial), strict=True))


def _geometry(base, start, trial, walls):
    """Whole page, all sources of overlap and every side of each owned detection."""
    if not (
        (trial[:, :2] < trial[:, 2:]).all()
        and (trial >= 0).all()
        and (trial <= base.extent).all()
        and ((trial - start) * (1, 1, -1, -1) >= 0).all()
    ):
        return "invalid_or_expanded_cell"
    if not _covered(start, trial, walls):
        return "uncovered_sweep"
    if (gc._overlaps(trial) > gc._overlaps(start)).any():
        return "increased_overlap"
    after = base.summary(trial)
    if after[_OVERLAP] or after[_CENTERS]:
        return "remaining_geometry_block"
    if base._order(start) != base._order(trial) or relocalized._order(
        start / base.extent, base
    ) != relocalized._order(trial / base.extent, base):
        return "changed_order"
    for bounds in (base.centers, base.poly, base.boxes):
        pts = bounds[base.ids]
        prior = np.maximum(0, (start[base.owners] - pts) * (1, 1, -1, -1))
        if ((trial[base.owners] - pts) * (1, 1, -1, -1) > prior).any():
            return "increased_spill"
    for i, j in zip(*np.nonzero(trial != start), strict=True):
        axis = j % 2
        # Include the discarded corner when both axes move on the same cell.
        strip = start[i].copy()
        strip[axis], strip[axis + 2] = sorted((start[i, j], trial[i, j]))
        if gc.intersects(base.boxes, strip).any():
            return "crossed_detection"
        # Retain relocalized's veto on a new near-miss or widening an old one.
        opposite = (j + 2) % 4
        dist = abs(trial[:, opposite] - trial[i, j])
        old = abs(start[:, opposite] - start[i, j])
        near = np.minimum(old, dist) <= verified_rules._SHARED * base.extent[axis]
        faces = (trial[:, 1 - axis] < trial[i, 3 - axis]) & (
            trial[:, 3 - axis] > trial[i, 1 - axis]
        )
        faces[i] = False
        if (near & faces & (dist > 0) & (dist != old)).any():
            return "ambiguous_wall"
    return None


def _junction_ink(gray, segments):
    """Prove an uninterrupted raster crossing inside both pairs of bands.

    PDF paths and long-span support can survive an opaque patch right at
    the corner. Use rule_audit's flank offsets (3..7) and contrast on that
    neighborhood. Require a bright 3x3 patch in each diagonal quadrant and
    a single dark row and column through the full neighborhood.
    """
    ranges = []
    for axis in (0, 1):
        bands = [s["edge"]["band_px"] for s in segments if SIDES.index(s["side"]) % 2 == axis]
        starts, stops = zip(*bands, strict=True)
        ranges.append(range(max(starts), min(stops)))
    radius = rule_audit._REACH
    window = len(rule_audit._TRIPLET)
    flanks = (slice(0, radius - window + 1), slice(radius + window, None))
    for x in ranges[0]:
        for y in ranges[1]:
            if min(x, y) < radius or x + radius >= gray.shape[1] or y + radius >= gray.shape[0]:
                continue
            area = gray[y - radius : y + radius + 1, x - radius : x + radius + 1]
            flank = []
            for rows in flanks:
                for cols in flanks:
                    squares = np.lib.stride_tricks.sliding_window_view(
                        area[rows, cols], (window, window)
                    )
                    flank.append(int(squares.min(axis=(2, 3)).max()))
            peak = int(max(area[radius].max(), area[:, radius].max()))
            if min(flank) - peak > rule_audit._DARK:
                return dict(pixel_xy=[x, y], radius_px=radius, peak_gray=peak, flank_gray=flank)
    return None


def _crossings(start, trial, gray, rules):
    """A prior coincident span may become a single closed corner only if
    all four physical segments are independently traced to that exact point.
    A gap, changed coordinate, raster-only guess or competing PDF path fails.
    """
    proof = []
    for (a, s), (b, t) in sorted(relocalized._walls(start) - relocalized._walls(trial)):
        axis = 1 - s % 2
        i, j = sorted((a, b), key=lambda n: trial[n, axis])
        cross = trial[i, axis + 2]
        if cross != trial[j, axis] or trial[a, s] != start[a, s] or trial[b, t] != start[b, t]:
            return None
        segments = []
        for n, slot in ((a, s), (b, t), (i, axis + 2), (j, axis)):
            dim = slot % 2
            x = float(trial[n, slot])
            end = float(trial[a, s] if dim == axis else cross)
            e = rule_audit._edge(gray, rules, dim, x, trial[n, [1 - dim, 3 - dim]].tolist())
            if e["pdf_status"] != "corroborated":
                return None
            (path,) = e["paths"]
            pts = (x, e["center_px"], path["center_px"])
            if max(pts) - min(pts) > min(
                verified_rules._PIXEL, verified_rules._SHARED * gray.shape[1 - dim]
            ) or not any(
                w["span_px"][0] - verified_rules._PIXEL
                <= end
                <= w["span_px"][1] + verified_rules._PIXEL
                for w in path["witnesses"]
            ):
                return None
            segments.append(dict(region_index=n, side=SIDES[slot], endpoint_px=end, edge=e))
        ink = _junction_ink(gray, segments)
        if not ink:
            return None
        for segment in segments:
            segment["junction_ink"] = ink
        proof.append(segments)
    return proof


def _scan(index, scan, gray, rules, trial, side, gap):
    i, j = side
    axis = j % 2
    x = float(trial[side])
    span = trial[i, [1 - axis, 3 - axis]].tolist()
    n = gray.shape[1 - axis]
    # Scan both entire faces for alternatives in the full ownership gap.
    # A single local peak near the proposed wall is insufficient.
    lo, hi = gap
    broad = rule_audit._profile(gray, axis, (lo + hi) / 2, span, radius=(hi - lo) / (2 * n))
    if broad["status"] != "dark_band":
        return None
    band = rule_audit._edge(gray, rules, axis, x, span)
    if band["status"] != "dark_band" or broad["band_px"] != band["band_px"]:
        return None
    # Keep the original drawn-side detector's search threshold. Its selected
    # run must then independently clear verified_rules' full support tests.
    e = scan.scan(gap, span, mode="edge", centre=x, threshold=0.32)
    if e["status"] != "observed":
        return None
    index.compare_rule(axis, e)
    matches = e.get("vector_matches", ())
    if any(w["clipped"] or w["dashed"] for w in matches):
        return None
    paths = {
        (v, obj["width_px"], obj["width_pt"])
        for a, b, v, obj in rules[axis]
        if lo <= v <= hi
        and min(b, span[1]) - max(a, span[0]) >= rule_audit._OVERLAP * (span[1] - span[0])
    }
    if len(paths) > 1 or (paths and band["pdf_status"] != "corroborated"):
        return None
    proof = dict(directional=e, inverse=band, ownership_gap_px=list(gap), full_gap=broad)
    result = verified_rules._positive(band, proof, n, x, e)
    if not result["coordinate_mask"] or (matches and not result["weight_mask"]):
        return None
    return result


def _same_rule(a, b, x, n):
    if a["inverse"]["band_px"] != b["inverse"]["band_px"]:
        return False
    pts = [x, a["inverse"]["center_px"]]
    for data in (a, b):
        direction = data["directional"]
        if abs(x - direction["measured_px"]) > direction["width_px"] / 2:
            return False
        pts.append(direction["measured_px"])
        pts.extend(q["center_px"] for q in data["inverse"]["paths"])
    return max(pts) - min(pts) <= min(verified_rules._PIXEL, verified_rules._SHARED * n)


def _resized(base, p, m, local, page, image, gray, index, rules, scan, trial, i, j):
    """Re-establish each previous perpendicular proof on its shortened face."""
    old = _prior(local, i, j)
    if old is None:
        return dict(status="unmeasured")
    axis = j % 2
    x = float(trial[i, j])
    span = trial[i, [1 - axis, 3 - axis]].tolist()
    r = base.regions[i]
    if (
        old["weight"] == "none"
        or local["opens"]["regions"][i]["edges"][SIDES[j]]["coordinate_mask"]
    ):
        proof = {}
        if (
            open_edges._space(base, trial, i, j, proof)
            or open_edges._paper(
                page,
                image,
                p["pixel_audit"]["page_bg_lab"],
                m["ink"]["probe_height_px"],
                axis,
                x,
                span,
                proof,
            )
            or (old["weight_mask"] and not proof["uniform_bgr"])
        ):
            return None
        return dict(status="rechecked_open", proof=proof)
    own = base.own[i]
    e = pixels._side(
        scan,
        trial[i].tolist(),
        j,
        r["vlm_borders"][SIDES[j]],
        base.boxes[own].tolist(),
        np.delete(base.boxes, own, axis=0).tolist(),
    )
    if e["status"] != "observed":
        return None
    index.compare_rule(axis, e)
    band = rule_audit._edge(gray, rules, axis, x, e["span_px"])
    result = verified_rules._positive(
        band, dict(directional=e, inverse=band), page["deskew_wh"][axis], x, e
    )
    if not result["coordinate_mask"] or (old["weight_mask"] and old["weight"] != result["weight"]):
        return None
    return result


def _measure(p, m, page, image, vector, local, base, start, trial, walls):
    index = pixels_support.Corroboration(page, vector, None)
    rules, _ = rule_audit._declarations(index)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crosses = _crossings(start, trial, gray, rules)
    if crosses is None:
        return None, "unconfirmed_junction"
    lines, _ = pixels._validate(
        page, [dict(r, borders=r["vlm_borders"]) for r in base.regions], *page["deskew_wh"]
    )
    text, _ = pixels._text_mask(page, lines, *page["deskew_wh"])
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    candidates = {}
    resizes = []
    for axis in (0, 1):
        jobs = [q for q in walls if q.moving[1] % 2 == axis]
        resized = np.flatnonzero(
            (trial[:, [1 - axis, 3 - axis]] != start[:, [1 - axis, 3 - axis]]).any(axis=1)
        )
        if not jobs and not len(resized):
            continue
        scan = chroma.direction(lab, text, p["pixel_audit"]["calibration_dpi"], axis == 0)
        for wall in jobs:
            anchor, edge = (
                _scan(index, scan, gray, rules, trial, slot, wall.gap)
                for slot in (wall.anchor, wall.moving)
            )
            if not (anchor and edge):
                return None, "unconfirmed_both_faces"
            pa, pb = anchor["proof"], edge["proof"]
            old = _prior(local, *wall.anchor)
            if (
                not _same_rule(pa, pb, old["center_px"], page["deskew_wh"][axis])
                or abs(pa["directional"]["width_px"] - pb["directional"]["width_px"])
                > verified_rules._WIDTH_PX
                or len({v["weight"] for v in (old, anchor, edge) if v["weight_mask"]}) > 1
                or (old["weight_mask"] and not anchor["weight_mask"])
            ):
                return None, "contrary_wall"
            witness = dict(
                region_index=wall.anchor[0],
                side=SIDES[wall.anchor[1]],
                edge=anchor,
                opposite=pb.copy(),
            )
            if wall.moving in candidates:
                prev = candidates[wall.moving]
                if prev["weight"] != edge["weight"] or prev["center_px"] != edge["center_px"]:
                    return None, "conflicting_witnesses"
            else:
                candidates[wall.moving] = edge
                pb["paired"] = []
            candidates[wall.moving]["proof"]["paired"].append(witness)
        for n in resized.tolist():
            for j in (axis, axis + 2):
                evidence = _resized(
                    base, p, m, local, page, image, gray, index, rules, scan, trial, n, j
                )
                if evidence is None:
                    return None, "lost_perpendicular_proof"
                resizes.append(dict(region_index=n, side=SIDES[j], evidence=evidence))
        del scan
    if relocalized._wall_conflicts(base, start, trial, candidates):
        return None, "neighbor_conflict"
    for (i, j), edge in candidates.items():
        slot = (j + 2) % 4
        opposite = (
            candidates[i, slot]["proof"]["directional"]
            if (i, slot) in candidates
            else base.regions[i]["edge_details"][SIDES[slot]]
        )
        width = opposite["width_px"] if opposite["status"] == "observed" else 0
        if (
            abs(trial[i, j] - trial[i, (j + 2) % 4])
            <= (width + edge["proof"]["directional"]["width_px"]) / 2
        ):
            return None, "collapsed_strokes"
    changes = [
        dict(region_id=base.regions[i]["id"], side=SIDES[j], previous_px=float(start[i, j]), edge=v)
        for (i, j), v in sorted(candidates.items())
    ]
    return dict(changes=changes, perpendicular=resizes, junctions=crosses), None


def _alternate(p, m, page, image, vector, base, start, trial, hits):
    changes = hits["changes"]
    touched = sorted({c["region_id"] for c in changes})
    roles = {r["semantic_role"] for r in p["regions"] if r["id"] in touched} - {None}
    tables = sorted(name for name, group in pixels._TABLES.items() if roles.intersection(group))
    cond = ["form_style"] + (["has_freight_table"] if "freight" in tables else [])
    output = dict(
        mechanism="joint_drawn_wall",
        scope="conditional_physical_alternate",
        proposal_sha256=p["proposal_sha256"],
        deskewed_bgr_sha256=m["rules"]["deskewed_bgr_sha256"],
        primitive_sha256=p["primitive_sha256"],
        training_approved=False,
        reuse_approved=False,
        geometry=dict(
            original_boxes=relocalized._boxes(base, start),
            alternate_boxes=relocalized._boxes(base, trial),
            order=relocalized._order(start / base.extent, base),
            before=base.summary(start),
            after=base.summary(trial),
        ),
        **hits,
        fill_recheck=relocalized._recheck_fill(m, p, page, image, vector, base, trial, touched),
        invalidations=dict(
            regions={rid: ["static_chrome_kind", "caption_placement"] for rid in touched},
            unless_fill_reconfirmed=["fill_style"],
            if_zero_caption=list(relocalized._ZERO),
            tables=tables,
            conditioning=cond,
            recompute_page=["default_border_weight", *relocalized.masks.MARGINS],
        ),
    )
    return dict(output, observation_sha256=sha(encode(output)))


def analyze(m, p, page, image, *, vector, observation):
    """Evaluate an aligned raster and its corresponding vector record in memory."""
    return analyze_lazy(m, p, page, observation=observation, assets=lambda: (image, vector))


def analyze_lazy(m, p, page, *, observation, assets):
    """Return a conditional resolution or hold. Call assets() at most once.

    The supplier returns (deskewed_bgr, vector). Only a viable geometry needs
    the raster. No positive result bypasses asset and original proof checks.
    """
    check(callable(assets), "Missing joint asset supplier")

    def result(reason, alternate=None):
        return dict(
            proposal_sha256=p["proposal_sha256"],
            resolved=alternate is not None,
            reason=reason,
            alternate=alternate,
            training_approved=False,
            reuse_approved=False,
        )

    check(
        address(m) == address(observation)
        and p["proposal_sha256"] == observation["proposal_sha256"] == m["proposal_sha256"]
        and observation["training_approved"] is observation["reuse_approved"] is False,
        "Detached joint observation",
    )
    if p["regions"] is None:
        return result("reader_failed")
    prior = observation["alternate"]
    if prior and prior["changes"]:
        return result("existing_alternate")
    local = observation["local"]
    base = gc.Baseline(page, p)
    start = base.rects.copy()
    a = m["allocation"]
    for rid, box in a["allocation_px"].items():
        start[base.index[rid]] = box
    check(
        base.guard(start) is None
        and base.summary(start) == a["after"]
        and relocalized._boxes(base, start) == observation["screen"]["boxes"],
        "Detached joint allocation",
    )
    if not a["after"][_OVERLAP]:
        return result("no_substantial_overlap")
    if a["after"][_CENTERS]:
        return result("center_outside")
    if len(start) > relocalized.masks.REGION_COUNT or p["raster_only"]:
        return result("ineligible_geometry")
    plan = _plan(base, start, m, local)
    if not plan:
        return result("no_unique_supported_wall")
    trial, walls = plan
    reason = _geometry(base, start, trial, walls)
    if reason:
        return result(reason)
    rules, opens, more, ends, paths = (local[key] for key in _PRIOR)
    image, vector = assets()
    relocalized._bind(m, p, page, image, rules, opens, more, vector)
    check(
        ends == clear_ends.analyze(m, p, page, image, rules, opens, more)
        and paths == path_ends.analyze(m, p, page, image, rules, opens, more, ends, vector=vector),
        "Detached joint endpoint proof",
    )
    hits, reason = _measure(p, m, page, image, vector, local, base, start, trial, walls)
    if reason:
        return result(reason)
    return result(
        "joint_drawn_wall", _alternate(p, m, page, image, vector, base, start, trial, hits)
    )
