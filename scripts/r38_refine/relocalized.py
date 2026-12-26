"""Conditional, non-destructive alternate positions for confirmed white false peaks.

The caller supplies authenticated audit inputs and positive evidence for the
same page. Analyze only after the usual page and membership checks. All
coordinates are measured in deskewed continuous pixel edges. The analysis
does not edit the allocation or authorize any page, carry over writable area,
or claim semantic completeness. A change concerns a proposed side on the
recorded scan span, not an extrapolation of its stroke to both corners.

Projection is opt-in and atomic. Keep the original payload and this evidence
together. Do not copy dependent style, table or layout labels from the old
cells. Existing cut proofs are rechecked or the motion is rejected.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.r38_supervision import controls, extents, pixels, pixels_lines, pixels_support
from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    chroma,
    clear_ends,
    drawn_edges,
    masks,
    open_edges,
    page_controls,
    rule_audit,
    verified_fill,
    verified_rules,
)
from . import (
    geometry_checks as gc,
)

SIDES = masks.SIDES
_WHITE = "white_measured_footprint"
# The no-caption proof inspects the full cell. A positive caption count
# and height use assigned native lines, independent of the cell boundary.
_ZERO = ("caption_h_norm", "n_static_lines_bucket")


def modules():
    return [
        sys.modules[__name__],
        chroma,
        clear_ends,
        drawn_edges,
        gc,
        masks,
        open_edges,
        page_controls,
        rule_audit,
        *verified_fill.modules(),
        controls,
        extents,
        pixels,
        pixels_lines,
        pixels_support,
    ]


def _slots(more):
    for i, r in enumerate(more["regions"] or ()):
        for j, side in enumerate(SIDES):
            if r["edges"][side]["reasons"] == [_WHITE]:
                yield i, j


def needs_assets(more):
    """Call before loading a raster for this optional observation."""
    return next(_slots(more), None) is not None


def _bind(m, p, page, image, rules, opens, more, vector):
    verified_rules._bind(m, p, page)
    check(
        all(
            s["proposal_sha256"] == p["proposal_sha256"]
            and s["training_approved"] is s["reuse_approved"] is False
            and (s["regions"] is None) == (p["regions"] is None)
            for s in (rules, opens, more)
        )
        and isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and opens["deskewed_bgr_sha256"]
        == more["deskewed_bgr_sha256"]
        == m["rules"]["deskewed_bgr_sha256"],
        "Detached relocalization inputs",
    )
    verified_fill._bind(m, p, page, image, vector)
    if p["regions"] is None:
        return
    sem = m["semantic"]
    gc.bind(page, p, image, m["ink"])
    check(
        sem["training_approved"] is sem["reuse_approved"] is False
        and sem["refs"]["proposal_sha256"] == p["proposal_sha256"]
        and sem["refs"]["native_record_sha256"]
        == controls._raw_hash(page)
        == p["native_ref"]["record_sha256"]
        and address(m) == address(sem["refs"]) == address(p["native_ref"])
        and [r["region_id"] for r in sem["regions"]] == [r["id"] for r in p["regions"]]
        and p["pixel_audit"]["calibration_dpi"] == page["deskew_wh"][0] / 8.27
        and rules == verified_rules.analyze(m, p, page)
        and opens == open_edges.analyze(m, p, page, image)
        and more
        == drawn_edges.analyze(
            m, p, page, image, rules, opens, originals=SimpleNamespace(vec={address(m): vector})
        ),
        "Changed previous measurements or placement evidence",
    )


def _flank(page, image, lab, scan, axis, e, delta):
    """Require the very samples that responded on paper to see the new line.

    A neutral white center cannot produce positive luminance contrast.
    Require the original >14 chroma response, an uninterrupted white flank
    (zero in chroma.direction), and dark print at the signed scan offset on
    that same pixel. Count the joint event over the original tangent span.
    """
    bgr = image if axis else image.transpose(1, 0, 2)
    color = lab if axis else lab.transpose(1, 0, 2)
    d = scan.shift
    lo, hi = e["span_px"]
    a = int(e["measured_px"] - e["width_px"] / 2)
    b = a + e["width_px"]
    strip = (lo, a - d, hi, b + d) if axis else (a - d, lo, b + d, hi)
    if not open_edges._inside(page, *strip):
        return None
    gap = d if delta > 0 else -d
    before = pixels_lines._contrast(color[a - d : b + d, lo:hi], d)[d:-d]
    changed = (before > 14) & (scan.contrast[a:b, lo:hi] == 0)
    printed = bgr[a + gap : b + gap, lo:hi].min(axis=2) < 255 - rule_audit._DARK
    white = (bgr[a:b, lo:hi] == 255).all(axis=(0, 2))
    hits = int((white & (changed & printed).any(axis=0)).sum())
    if hits < rule_audit._SUPPORT * (hi - lo):
        return None
    return dict(signed_offset_px=gap, joint_samples=hits, span_samples=hi - lo)


def _screen(m, r, i, j, prior, disputed):
    side = SIDES[j]
    e = r["edge_details"][side]
    b = m["rules"]["regions"][i]["edges"][side]
    if any(w["regions"][i]["edges"][side]["coordinate_mask"] for w in prior):
        return "prior_positive"
    if (
        r["vlm_borders"][side] is not True
        or r["id"] in disputed
        or r["unresolved_line_ids"]
        or not r["ownership_confidence_mask"]
        or set(r["ownership_confidence_mask"].values()) != {"proposed"}
        or m["semantic"]["regions"][i]["status"] == "disputed"
    ):
        return "unconfirmed_assignment"
    if r["id"] in m["allocation"]["allocation_px"]:
        return "allocated_seam"
    if (
        e["status"] != "observed"
        or e["weight"] == "dashed"
        or "vector_conflict" in e
        or "vector_matches" in e
        or b["status"] != "weak_or_open"
        or b["paths"]
        or b["pdf_status"] != "no_matching_declaration"
        or b["peak_samples"] >= open_edges._MIN_LINE * (e["span_px"][1] - e["span_px"][0])
    ):
        return "contrary_original_evidence"
    return None


def _measure(p, page, image, vector, slots, failures):
    w, h = page["deskew_wh"]
    lines, owners = pixels._validate(
        page, [dict(r, borders=r["vlm_borders"]) for r in p["regions"]], w, h
    )
    index = pixels_support.Corroboration(page, vector, None)
    pdf = rule_audit._declarations(index)[0]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    mask, _ = pixels._text_mask(page, lines, w, h)
    candidates = {}
    for axis in (0, 1):
        chosen = [(i, j) for i, j in slots if j % 2 == axis]
        if not chosen:
            continue
        scan = chroma.direction(lab, mask, p["pixel_audit"]["calibration_dpi"], axis == 0)
        for i, j in chosen:
            r = p["regions"][i]
            side = SIDES[j]
            old = r["edge_details"][side]
            rect = [v * k for v, k in zip(r["box_norm_raw_vlm"], (w, h, w, h), strict=True)]
            own = {k: lines[k] for k in owners[r["id"]]}
            other = [b for k, b in lines.items() if k not in own]
            e = pixels._side(scan, rect, j, True, own.values(), other)
            if e["status"] != "observed" or e["span_px"] != old["span_px"]:
                failures[i, j] = "no_replacement_on_original_span"
                continue
            x = e["measured_px"]
            delta = x - old["measured_px"]
            # Half-pixel quantization of each measured stroke, as for the
            # independent center test. Never substitute a different nearby peak.
            if abs(abs(delta) - scan.shift) > verified_rules._PIXEL:
                failures[i, j] = "different_peak"
                continue
            flank = _flank(page, image, lab, scan, axis, old, delta)
            if not flank:
                failures[i, j] = "unconfirmed_chroma_mechanism"
                continue
            index.compare_rule(axis, e)
            band = rule_audit._edge(gray, pdf, axis, x, e["span_px"])
            proof = dict(
                source=f"proposal/regions/{i}/edge_details/{side}",
                original_veto=f"more/regions/{i}/edges/{side}",
                flank=flank,
                directional=e,
                inverse=band,
            )
            hit = verified_rules._positive(band, proof, (w, h)[axis], x, e)
            if not hit["coordinate_mask"]:
                failures[i, j] = "inverse_" + hit["reasons"][0]
                continue
            matches = e.get("vector_matches", ())
            if matches and (
                not hit["weight_mask"]
                or any(z["clipped"] or z["dashed"] for z in matches)
                or len({(z["offset_px"], z["width_pt"]) for z in matches}) != 1
            ):
                failures[i, j] = "unverified_declaration"
                continue
            candidates[i, j] = hit
        del scan
    return candidates


def _order(rects, base):
    return [
        base.regions[i]["id"]
        for i in sorted(
            range(len(rects)),
            key=lambda i: (
                rects[i, 1],
                rects[i, 0],
                rects[i, 3],
                rects[i, 2],
                base.regions[i]["id"],
            ),
        )
    ]


def _walls(rects):
    """Every facing pair with the same coordinate, not just drawn proposals."""
    walls = set()
    for a in (0, 1):
        lo, hi = rects[:, 1 - a], rects[:, 3 - a]
        aligned = rects[:, None, a + 2] == rects[None, :, a]
        for i, k in zip(
            *np.nonzero(aligned & (lo[:, None] < hi) & (hi[:, None] > lo)), strict=True
        ):
            walls.add(((int(i), a + 2), (int(k), a)))
    return walls


def _groups(walls, candidates):
    neighbors = defaultdict(set)
    for a, b in walls:
        neighbors[a].add(b)
        neighbors[b].add(a)
    seen = set()
    for cell in sorted(candidates):
        if cell in seen:
            continue
        group = set()
        todo = [cell]
        while todo:
            slot = todo.pop()
            if slot not in group:
                group.add(slot)
                todo.extend(neighbors[slot] - group)
        seen.update(group)
        yield sorted(group)


def _guard(base, before, after):
    """Monotonicity per pair and per owned line/side, not aggregate counts."""
    if not (
        (after[:, :2] < after[:, 2:]).all() and (after >= 0).all() and (after <= base.extent).all()
    ):
        return "invalid_geometry"
    if (gc._overlaps(after) > gc._overlaps(before)).any():
        return "increased_overlap"
    if base._order(after) != base._order(before) or _order(after / base.extent, base) != _order(
        before / base.extent, base
    ):
        return "changed_order"
    if not _walls(before) <= _walls(after):
        return "lost_shared_wall"
    for shapes in (base.centers, base.poly, base.boxes):
        points = shapes[base.ids]
        spill = np.maximum(0, (before[base.owners] - points) * (1, 1, -1, -1))
        if ((after[base.owners] - points) * (1, 1, -1, -1) > spill).any():
            return "increased_spill"
    for i, j in zip(*np.nonzero(before != after), strict=True):
        axis = j % 2
        swept = after[i].copy()
        swept[axis], swept[axis + 2] = sorted((before[i, j], after[i, j]))
        # Include every native detection, even unassigned blank text.
        hits = gc.intersects(base.boxes, swept)
        hits[base.own[i]] = False
        if hits.any():
            return "foreign_detection"
        # Moving to a pre-existing, exactly coincident wall is possible.
        # Introducing a new near-miss or widening an old one is not.
        other = (j + 2) % 4
        gap = np.abs(after[:, other] - after[i, j])
        old = np.abs(before[:, other] - before[i, j])
        nearby = np.minimum(old, gap) <= verified_rules._SHARED * base.extent[axis]
        faces = (after[:, 1 - axis] < after[i, 3 - axis]) & (
            after[:, 3 - axis] > after[i, 1 - axis]
        )
        faces[i] = False
        if (nearby & faces & (gap > 0) & (gap != old)).any():
            return "ambiguous_wall"
    return None


def _wall_conflicts(base, start, rects, candidates):
    """Coincident facing edges must never introduce opposing declarations.

    An exact contact does not on its own establish a single physical stroke.
    In particular, never infer a class for an uncorroborated neighbor. Reject
    an open/ruled contradiction or conflicting PDF weights at a new contact.
    """

    def evidence(ij):
        i, j = ij
        if start[ij] != rects[ij]:
            return candidates[ij]["proof"]["directional"]
        return base.regions[i]["edge_details"][SIDES[j]]

    for pair in _walls(rects):
        if all(start[ij] == rects[ij] for ij in pair):
            continue
        a, b = map(evidence, pair)
        if any(
            e["status"] != "observed" or "vector_conflict" in e or e["weight"] == "dashed"
            for e in (a, b)
        ):
            return "contrary_neighbor"
        if (
            len({e["corroborated_pt"] for e in (a, b) if "corroborated_pt" in e}) > 1
            or abs(a["measured_px"] - b["measured_px"]) > verified_rules._PIXEL
            or abs(a["width_px"] - b["width_px"]) > verified_rules._WIDTH_PX
        ):
            return "conflicting_wall_evidence"
    return None


def _supports(m, p, page, image, base, start, rects, opens, ends, candidates):
    """Do not invalidate a positive cut, protected seam or measured interval."""
    for i, r in enumerate(base.regions):
        for j, side in enumerate(SIDES):
            axis = j % 2
            old = opens["regions"][i]["edges"][side]
            end = ends["regions"][i]["edges"][side]
            span = rects[i, [1 - axis, 3 - axis]]
            resized = not np.array_equal(span, start[i, [1 - axis, 3 - axis]])
            if old["coordinate_mask"] or end["coordinate_mask"]:
                if open_edges._space(base, rects, i, j, {}):
                    return "open_margin_conflict"
                if not resized:
                    continue
                if end["coordinate_mask"]:
                    return "changed_endpoint_proof"
                proof = {}
                problem = open_edges._paper(
                    page,
                    image,
                    p["pixel_audit"]["page_bg_lab"],
                    m["ink"]["probe_height_px"],
                    axis,
                    rects[i, j],
                    span,
                    proof,
                )
                if problem or (old["weight_mask"] and not proof["uniform_bgr"]):
                    return "open_paper_conflict"
                continue
            moved = rects[i, j] != start[i, j]
            if not moved and not resized:
                continue
            e = candidates[i, j]["proof"]["directional"] if moved else r["edge_details"][side]
            if e["status"] != "observed":
                continue
            # Keep all of the new observation inside the cell. For an
            # unchanged perpendicular side preserve the entire previously
            # in-cell portion. A raw search span sometimes protrudes even
            # before any changes, because the reader supplies that span.
            a, b = e["span_px"]
            if not moved:
                a = max(a, start[i, 1 - axis])
                b = min(b, start[i, 3 - axis])
            if not (span[0] <= a < b <= span[1]):
                return "scan_outside_cell"
            if moved:
                other = (j + 2) % 4
                opp = (
                    candidates[i, other]["proof"]["directional"]
                    if rects[i, other] != start[i, other]
                    else r["edge_details"][SIDES[other]]
                )
                radius = opp["width_px"] / 2 if opp["status"] == "observed" else 0
                if abs(rects[i, j] - rects[i, other]) <= e["width_px"] / 2 + radius:
                    return "collapsed_strokes"
    return None


def _select(m, p, page, image, base, start, opens, ends, candidates, failures):
    rects = start.copy()
    changes = []
    for group in _groups(_walls(start), candidates):
        selected = [s for s in group if s in candidates]
        pos = {candidates[s]["center_px"] for s in selected}
        weights = {candidates[s]["weight"] for s in selected if candidates[s]["weight_mask"]}
        if len(selected) != len(group) or len(pos) != 1 or len(weights) > 1:
            failures.update(dict.fromkeys(selected, "incomplete_or_conflicting_wall"))
            continue
        trial = rects.copy()
        for ij in selected:
            trial[ij] = candidates[ij]["center_px"]
        reason = (
            _guard(base, rects, trial)
            or _guard(base, start, trial)
            or _wall_conflicts(base, start, trial, candidates)
            or _supports(m, p, page, image, base, start, trial, opens, ends, candidates)
        )
        if reason:
            failures.update(dict.fromkeys(selected, reason))
            continue
        changes.extend(
            dict(
                region_id=base.regions[i]["id"],
                side=SIDES[j],
                previous_px=float(start[i, j]),
                edge=candidates[i, j],
            )
            for i, j in selected
        )
        rects = trial
    check(_guard(base, start, rects) is None, "Cumulative geometry regression")
    return changes, rects


def _boxes(base, rects):
    return {
        r["id"]: (rect / base.extent).tolist() for r, rect in zip(base.regions, rects, strict=True)
    }


def _recheck_fill(m, p, page, image, vector, base, rects, touched):
    """Recompute both color proposals and independent paint checks."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    background = pixels._paper(lab[::4, ::4], 40)
    check(background.tolist() == p["pixel_audit"]["page_bg_lab"], "Changed paper reference")
    paper = verified_fill._paper(image, background.tolist())
    panels = list(verified_fill._panels(page, vector)) if paper["supported"] else []
    proof = {}
    for rid in touched:
        i = base.index[rid]
        r = base.regions[i]
        style, de = pixels._fill(lab, rects[i], background, r)
        candidate = dict(
            r, box_norm_canonical=(rects[i] / base.extent).tolist(), fill_style=style, fill_de=de
        )
        measured = verified_fill._region(
            candidate,
            m["semantic"]["regions"][i],
            page,
            image,
            paper,
            panels,
            m["allocation"]["allocation_px"],
        )
        proof[rid] = dict(measured, delta_e=de)
    return dict(paper=paper, regions=proof)


def analyze(m, p, page, image, rules, opens, more, *, vector):
    """Return conditional measurements and explicit abstentions, never permissions.

    Supply the three prior evidence objects as stored, and the original
    VectorIndex.get result. Skip loading inputs when not needs_assets(more).
    The caller retains responsibility for inventory, approval and archive pins.
    """
    _bind(m, p, page, image, rules, opens, more, vector)
    slots = list(_slots(more))
    out = dict(
        proposal_sha256=p["proposal_sha256"],
        primitive_sha256=p["primitive_sha256"],
        deskewed_bgr_sha256=more["deskewed_bgr_sha256"],
        scope="conditional_physical_alternate",
        training_approved=False,
        reuse_approved=False,
        changes=[],
        held=[],
        counts={"screened": len(slots), "added_coordinates": 0, "added_weights": 0},
        review_reasons=[],
        geometry=None,
        fill_recheck=None,
        invalidations=None,
    )
    if p["regions"] is None:
        out["review_reasons"] = ["reader_failed"]
    if slots:
        base = gc.Baseline(page, p)
        start = base.rects.copy()
        for rid, box in m["allocation"]["allocation_px"].items():
            start[base.index[rid]] = box
        check(
            base.guard(start) is None and base.summary(start) == m["allocation"]["after"],
            "Detached allocation",
        )
        ends = clear_ends.analyze(m, p, page, image, rules, opens, more)
        disputed = clear_ends._disputed(m, base)
        failures = {}
        for i, j in slots:
            reason = _screen(m, base.regions[i], i, j, (rules, opens, more, ends), disputed)
            if reason:
                failures[i, j] = reason
        todo = sorted(set(slots) - failures.keys())
        candidates = _measure(p, page, image, vector, todo, failures) if todo else {}
        changes, rects = _select(m, p, page, image, base, start, opens, ends, candidates, failures)
        held = [
            dict(region_id=base.regions[i]["id"], side=SIDES[j], reason=reason)
            for (i, j), reason in sorted(failures.items())
        ]
        check(len(held) + len(changes) == len(slots), "Incomplete alternate evidence")
        out.update(changes=changes, held=held, review_reasons=sorted(set(failures.values())))
        out["counts"].update(
            added_coordinates=len(changes),
            added_weights=sum(c["edge"]["weight_mask"] for c in changes),
        )
        if changes:
            touched = sorted({c["region_id"] for c in changes})
            out["fill_recheck"] = _recheck_fill(m, p, page, image, vector, base, rects, touched)
            roles = {r["semantic_role"] for r in base.regions if r["id"] in touched}
            tables = sorted(
                k
                for k, participants in pixels._TABLES.items()
                if any(role is not None and role in roles for role in participants)
            )
            condition = ["form_style"]
            if "freight" in tables:
                condition.append("has_freight_table")
            out["invalidations"] = dict(
                regions={rid: ["static_chrome_kind", "caption_placement"] for rid in touched},
                unless_fill_reconfirmed=["fill_style"],
                if_zero_caption=list(_ZERO),
                tables=tables,
                conditioning=condition,
                recompute_page=["default_border_weight", *masks.MARGINS],
            )
            out["geometry"] = dict(
                original_boxes=_boxes(base, start),
                alternate_boxes=_boxes(base, rects),
                order=_order(start / base.extent, base),
                before=base.summary(start),
                after=base.summary(rects),
            )
    out["observation_sha256"] = sha(encode(out))
    return out


def _mask(token, fields):
    for name in fields:
        token["values"][name] = None
        token["mask"][name] = False


def project(data, observation, *, proposal_sha256):
    """Return new masked evidence or None if absent, occupied or superseded.

    Data must be the validated projection for the verified proposal. Supplying
    a different slot ordering, pre-existing value or another coordinate change
    precludes the whole alternate. This does not confer release or alter any
    input. Keep the returned payload bound to observation_sha256 externally.
    """
    check(
        observation["training_approved"] is observation["reuse_approved"] is False
        and observation["proposal_sha256"] == proposal_sha256
        and observation["scope"] == "conditional_physical_alternate"
        and observation["observation_sha256"]
        == sha(encode({k: v for k, v in observation.items() if k != "observation_sha256"})),
        "Detached alternate evidence",
    )
    if not observation["changes"]:
        return None
    masks.validate(data)
    geom = observation["geometry"]
    if data["region_order"] != geom["order"]:
        return None
    output = deepcopy(data)
    rows = dict(zip(geom["order"], output["regions"][: len(geom["order"])], strict=True))
    for rid, row in rows.items():
        for key, x in zip(masks.XY, geom["original_boxes"][rid], strict=True):
            if row["values"][key] not in (None, x):
                return None
    for change in observation["changes"]:
        rid = change["region_id"]
        edge = change["edge"]
        j = SIDES.index(change["side"])
        row = rows[rid]
        if row["mask"][masks.XY[j]]:
            return None
        check(
            edge["coordinate_mask"] and edge["coordinate_norm"] == geom["alternate_boxes"][rid][j],
            "Detached alternate coordinate",
        )
        for key, value in (
            (masks.XY[j], edge["coordinate_norm"]),
            ("border_" + SIDES[j], edge["weight"]),
        ):
            row["values"][key] = value
            row["mask"][key] = value is not None
    invalid = observation["invalidations"]
    for rid, fields in invalid["regions"].items():
        row = rows[rid]
        _mask(row, fields)
        if row["values"]["n_static_lines_bucket"] == "0":
            _mask(row, invalid["if_zero_caption"])
        fill = observation["fill_recheck"]["regions"][rid]
        if not fill["mask"] or fill["fill_style"] != row["values"]["fill_style"]:
            _mask(row, invalid["unless_fill_reconfirmed"])
    for name in invalid["tables"]:
        for column in output["tables"][name]:
            _mask(column, masks.COLUMN)
    _mask(output["conditioning"], invalid["conditioning"])
    page = output["page"]["values"]
    votes = Counter(
        row["values"]["border_" + s] or "unresolved" for row in rows.values() for s in SIDES
    )
    weight = page_controls._mode(votes)
    if page["default_border_weight"] not in (None, weight):
        return None
    page["default_border_weight"] = weight
    for j, key in enumerate(masks.MARGINS):
        outer = (min if j < 2 else max)(b[j] for b in geom["alternate_boxes"].values())
        # A visible extremum is not a proven outer margin while any same-side
        # candidate is masked. Match the complete-side policy of page_heads.
        observed = all(row["mask"][masks.XY[j]] for row in rows.values())
        page[key] = (outer if j < 2 else 1 - outer) if observed else None
    output["page"] = masks.token(page, masks.PAGE)
    return masks.validate(output)
