"""Audit of sparse visual claims on a bound conditional Flow allocation.

The source is the sealed local target and its *unmodified* region inventory.
These verifiers consume the sealed pixel statistics. They rebind identities,
geometry, vector paths and class thresholds, never synthesize pixels.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from scripts.r38_supervision.store import check, encode, sha

from . import (
    allocation_absence,
    allocation_captions,
    allocation_inventory,
    allocation_strokes,
    allocation_tint,
    attribute_targets,
    cardinality,
    cell_scope,
    defect_scope,
    drawn_edges,
    fill_evidence,
    local_targets,
    masks,
    open_edges,
    track_scope,
    verified_fill,
    verified_rules,
)
from .local_certificate_audit import _equal

_VISUAL = {"attribute_missing_regions", "attribute_fragment"}


def _visual_sources(inputs, row, o, cells, active, witnesses):
    """Rebind the original blind response. Recheck spatial and citation vetoes."""
    p, m, page, review = inputs
    check(review and row["attribute_call_id"] == review["call_id"], "Detached visual review")
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    check(decision and blocks & _VISUAL == active, "Unbound visual objections")
    _, _, owners = track_scope._links(p, m, decision)
    claims = cell_scope._claims(m["semantic"], m["targeted"])
    visual = defect_scope._visual(p, o, page, decision, owners, claims)
    check(visual is not None, "Unbounded visual region")
    _equal(cells["visual_exclusions"], visual, "Changed visual exclusion")
    envelopes = visual["envelopes_px"]
    sources = cells["localized_sources"]
    for reason in active:
        missing = reason == "attribute_missing_regions"
        bands = visual["missing_px"] if missing else [envelopes[rid] for rid in visual["fragments"]]
        check(bands, "No source for visual objection")
        unsafe = set()
        for rid, (x, y, u, v) in envelopes.items():
            for a, b, c, d in bands:
                off_x = u < a or c < x
                off_y = v < b or d < y
                # Either axis separates an omission. Both must separate a
                # fragment because neither direction has a verified endpoint.
                clear = (off_x or off_y) if missing else (off_x and off_y)
                if not clear:
                    unsafe.add(rid)
        check(
            sources[reason] == sorted(unsafe) and unsafe.isdisjoint(witnesses),
            "Contaminated visual rectangle",
        )
    for rid, w in witnesses.items():
        i = w["region_index"]
        record = decision["regions"][i]
        rules = o["local"]["rules"]["regions"][i]
        check(
            rid == record["id"] == rules["id"]
            and record["basis"] in {"fixed", "mixed", "issuer", "entry_only"}
            and w["native_ids"]
            == sorted(record["line_ids"])
            == sorted(j for j, k in owners.items() if k == rid)
            and all(
                "rules" in w["edges"][s]
                and rules["edges"][s]["coordinate_mask"] is True
                and rules["edges"][s]["status"] in {"pdf_and_raster", "paired_raster"}
                for s in masks.SIDES
            ),
            "Missing third reading or physical enclosure",
        )


def restricted(proof, row, o, data, trace, *, visual_inputs):
    """Recognize six-head-only pages from their parent, never their child claim."""
    if proof is None:
        return False
    cells = proof["cells"]
    flags = {
        "localized_objections",
        "localized_sources",
        "dependent_regions",
        "rectangle_candidates",
    }
    defects = {"instance_fragment", "instance_artifact", "attribute_extra"} | _VISUAL
    active = defects.intersection(proof["issues"])
    if not active and not flags.intersection(cells) and "visual_exclusions" not in cells:
        return False
    check(
        flags <= cells.keys()
        and active
        and not cells["blockers"]
        and proof["masked_role"] is True
        and not proof["retired"]
        and proof["erased_tracks"] == sorted(masks.TABLES),
        "Incomplete independent rectangle scope",
    )
    issues = cells["localized_objections"]
    sources = cells["localized_sources"]
    erased = set(proof["erased"])
    dependent = set(cells["dependent_regions"])
    check(
        type(issues) is list
        and issues == sorted(set(issues))
        and set(issues) <= set(proof["issues"])
        and defects.intersection(issues) == active == defects.intersection(sources)
        and bool(active & _VISUAL) == ("visual_exclusions" in cells)
        and (not active & _VISUAL or active <= _VISUAL)
        and all(
            (ids or reason == "attribute_missing_regions") and set(ids) <= dependent
            for reason, ids in sources.items()
        )
        and dependent <= set(cells["blocked_regions"]) <= erased,
        "Unlocalized rectangle objection",
    )
    _equal(
        trace,
        dict(
            sha256=row["sha256"],
            page_index=row["page_index"],
            parent_target_sha256=sha(encode(data)),
            restricted="localized_objections",
        ),
        "Overlay on an independent rectangle record",
    )
    boxes = allocation_inventory._frame(o, row, data, proof)
    order = data["region_order"]
    witnesses = {w["id"]: w for w in cells["rectangle_candidates"]}
    if active & _VISUAL:
        _visual_sources(visual_inputs(), row, o, cells, active, witnesses)
    check(
        len(witnesses) == len(cells["rectangle_candidates"])
        and erased < set(order)
        and set(order) - erased <= witnesses.keys() <= set(order)
        and order == local_targets._order(boxes),
        "Incomplete independent rectangle witnesses",
    )
    # Rebuild the only permitted token set, including all unknown suffixes.
    regions = [local_targets.blank(masks.REGION) for _ in range(masks.REGION_COUNT)]
    for i, rid in enumerate(order):
        if rid in erased:
            continue
        w = witnesses[rid]
        check(
            w["semantic_role"] not in cardinality.CORE | cardinality.ANCHORS
            and all(w[k] is not None for k in local_targets.TYPES)
            and w["box"] == boxes[rid]
            and w["atom_indices"]
            and w["native_ids"]
            and all(w["edges"][s] for s in masks.SIDES),
            "Detached independent rectangle witness",
        )
        values = dict.fromkeys(masks.REGION)
        values.update({k: w[k] for k in local_targets.TYPES})
        values.update(zip(masks.XY, w["box"], strict=True))
        regions[i] = masks.token(values, masks.REGION)
    expected = dict(
        region_order=order,
        regions=regions,
        conditioning=local_targets.blank(masks.CONDITION),
        page=local_targets.blank(masks.PAGE),
        tables={
            name: [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
            for name in masks.TABLES
        },
    )
    _equal(data, masks.validate(expected), "Extra or missing independent rectangle target")
    return True


def tables(args, trace, additions):
    """Distinguish a missing track, a closed positive prefix and a proven empty track."""
    _, _, _, _, data, proof, _, _ = args
    audited = allocation_absence.analyze(*args)
    _equal(trace["absence"], audited, "Changed table evidence")
    veto = trace["freight"]["mask_track"] or trace["freight"]["mask_presence"]
    output = dict(data["tables"])
    check(
        audited.keys() == {"tables", "has_freight_table"}
        and audited["tables"].keys() == set(masks.TABLES),
        "Incomplete track audit",
    )
    for name, slots in data["tables"].items():
        vote = audited["tables"][name]
        start = vote["start"]
        if start is None or (veto and name == "freight"):
            continue
        check(
            type(start) is int
            and 0 <= start < masks.TRACK_COUNT
            and vote["reason"]
            and vote["evidence"]
            and not (proof and name in proof["erased_tracks"])
            and all(s["values"]["used"] is True for s in slots[:start])
            and all(not any(s["mask"].values()) for s in slots[start:]),
            "Unsupported, nonempty or quarantined column tail",
        )
        output[name] = slots[:start] + [
            masks.token(
                dict(used=False, x_start=None, **dict.fromkeys(masks.DIVIDERS, "[UNUSED]")),
                masks.COLUMN,
            )
            for _ in slots[start:]
        ]
    if not veto:
        current = data["conditioning"]["values"]["has_freight_table"]
        negative = audited["tables"]["freight"]["start"] == 0
        check(
            not negative or (current is not True and "has_freight_table" not in additions),
            "Contradictory freight claim",
        )
        required = False if negative and current is None else None
        check(audited["has_freight_table"] is required, "Unjustified negative control")
        if required is False:
            additions["has_freight_table"] = False
    return output


def drawn(merged, frame, o, trace):
    """Only genuinely drawn sides with a point witness and no weight receive a binary label."""
    prior = {r["id"]: r["edges"] for r in o["local"]["rules"]["regions"]}
    check(prior.keys() == frame.boxes.keys(), "Changed side inventory")
    positions = {(e["id"], e["side"]): e["source"] for e in trace["positions"]}
    expected = {}
    for i, rid in enumerate(merged["region_order"]):
        if rid not in frame.eligible:
            continue
        token = merged["regions"][i]["values"]
        for j, side in enumerate(masks.SIDES):
            if token["border_" + side] is not None or token[masks.XY[j]] is None:
                continue
            e = prior[rid][side]
            if e["status"] == "paired_raster":
                check(
                    (rid, side) not in positions
                    and e["coordinate_mask"] is True
                    and e["weight_mask"] is False
                    and e["weight"] is None
                    and e["reasons"] == ["physical_weight_unresolved"]
                    and math.isclose(
                        e["coordinate_norm"], frame.boxes[rid][j], abs_tol=1e-12, rel_tol=0
                    ),
                    "Detached raster center",
                )
                expected.setdefault(rid, {})[side] = "paired_raster"
            elif positions.get((rid, side)) == "ruled":
                expected.setdefault(rid, {})[side] = "ruled"
    _equal(trace["drawn"], expected, "Unproved or double-counted stroke presence")
    return {rid: dict.fromkeys(sides, True) for rid, sides in expected.items()}


def captions(args, frame, records, *, veto=False):
    """A placement needs a candidate and the same classification from the ink interval."""
    check(type(records) is dict, "Bad placement record")
    if not records:
        return
    check(not veto or args[6] is not None, "Missing independent reading for caption veto")
    candidates = {
        rid: (idx, value, bounds, rect)
        for rid, idx, value, bounds, rect in allocation_captions._candidates(*args, frame, veto)
    }
    check(records.keys() <= candidates.keys(), "Unqualified or displaced caption")
    for rid, record in records.items():
        idx, value, bounds, rect = candidates[rid]
        expected = "top_center" if veto else value
        left, top, right, bottom = rect
        a, b = record["evidence"]["stroke_interval_px"]
        check(
            rid in frame.eligible
            and rid in frame.centers
            and type(a) is type(b) is int
            and math.ceil(bounds[0] + 1) <= a < (left + right) / 2 < b <= math.floor(bounds[2] - 1)
            and left - 1 <= a
            and b <= right + 1
            and max(a - left, right - b) <= (bottom - top) / 2
            and allocation_captions._classify(bounds, [a, top, b, bottom]) == expected
            and (expected != "top_center" or min(a - bounds[0], bounds[2] - b) > bottom - top + 1)
            and value in {"top_left", "top_center"}
            and (not veto or value == "top_left"),
            "Unconfirmed placement or displaced lettering",
        )
        _equal(
            record,
            dict(
                value=value,
                reason="measured_margins_contradict_left"
                if veto
                else "paired_fixed_line_and_visible_ink",
                evidence=dict(
                    native_idx=idx, bounds_px=bounds, polygon_px=rect, stroke_interval_px=[a, b]
                ),
            ),
            "Caption does not match issued line",
        )
        yield rid, "caption_placement", None if veto else value


def _stroke(item, edge, band, page, clips, inverse, j, location):
    axis = j % 2
    n = page["deskew_wh"][axis]
    x = edge["canonical_px"]
    check(
        clips.allowed
        and page["deskew_applied"] is False
        and page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and band["span_source"] == "original_search"
        and band["span_px"] == edge["span_px"]
        and band["source_weight"] == edge["weight"]
        and band["source_status"] == edge["status"]
        and math.isclose(x, band["query_px"], abs_tol=math.ulp(float(n)), rel_tol=0),
        "Detached stroke interval",
    )
    status, vector = allocation_strokes._stripe(clips, inverse, axis, n, edge)
    check(status == "declared" and vector, "Stroke lacks a unique effective PDF class")
    weight = vector["weight"]
    centers = [x, edge["measured_px"], *(w["center_px"] for w in vector["paths"])]
    widths = [edge["width_px"], vector["width_px"] or 0]
    if band["status"] == "dark_band":
        centers.append(band["center_px"])
        widths.append(band["band_px"][1] - band["band_px"][0])
    check(
        max(widths) - min(widths) <= verified_rules._WIDTH_PX
        and (
            "corroborated_pt" not in edge
            or (
                edge["corroborated_pt"] == round(vector["width_pt"], 5) and edge["weight"] == weight
            )
        ),
        "Conflicting stroke width",
    )
    profile = item["profile"]
    length = edge["span_px"][1] - edge["span_px"][0]
    count = profile["supported_px"]
    keys = {"length_px", "supported_px", "run_center_px"}
    check(
        type(count) is int
        and open_edges._MIN_LINE * length <= count <= length
        and profile["length_px"] == length,
        "Invalid stroke length",
    )
    centers.append(profile["run_center_px"])
    if weight == "dashed":
        check(not band["paths"], "Contradictory periodic stroke")
        reason = "periodic_path"
    else:
        keys.update(("profile_center_px", "closed_px"))
        check(
            min(edge["support_px"], count, profile["closed_px"]) >= verified_rules._SUPPORT * length
            and type(profile["closed_px"]) is int
            and profile["closed_px"] <= length,
            "Insufficient continuous stroke",
        )
        centers.append(profile["profile_center_px"])
        reason = "single_path" if len(vector["paths"]) == 1 else "coherent_paths"
    check(
        profile.keys() == keys and all(type(v) in (float, int) for v in centers),
        "Unexpected stroke profile",
    )
    if location:
        _equal(profile, {k: location[k] for k in keys}, "Profile differs from position witness")
    spread = max(centers) - min(centers)
    check(spread <= min(verified_rules._PIXEL, n * verified_rules._SHARED), "Displaced stroke")
    _equal(
        item,
        dict(
            id=item["id"],
            side=masks.SIDES[j],
            reason=reason,
            source="ruled" if location else "paired_raster",
            **vector,
            profile=profile,
            spread_px=spread,
            band=band["status"],
        ),
        "Unbound stroke evidence",
    )
    return weight


def strokes(args, frame, trace, vector_for_page):
    """Re-establish each claimed path from the independently pinned vector inventory."""
    p, m, o, _, data, _, _, page = args
    record = trace["strokes"]
    planned = list(allocation_strokes._plan(p, m, o, frame, data))
    check((record is not None) == bool(planned), "Missing or extra stroke review")
    if not planned:
        return
    targets = record["regions"]
    diag = record["diagnostics"]
    check(
        record.keys() == {"regions", "diagnostics"}
        and type(targets) is list
        and all(type(n) is int and n > 0 for n in diag.values())
        and sum(diag.values()) == len(planned),
        "Incomplete stroke diagnostics",
    )
    new = {
        (r["id"], r["side"]): r["evidence"] for r in trace["positions"] if r["source"] == "ruled"
    }
    active = {
        (r, j): (idx, e, b, missing)
        for idx, (r, j, e, b, missing) in enumerate(planned)
        if not missing or (r, masks.SIDES[j]) in new
    }
    tally = Counter(x["reason"] for x in targets)
    check(
        diag.get("no_supported_drawn_position", 0) == len(planned) - len(active)
        and all(
            diag.get(k, 0) == tally[k] for k in ("periodic_path", "single_path", "coherent_paths")
        ),
        "Omitted or duplicated stroke decision",
    )
    if not targets:
        return
    vector = vector_for_page()
    clips = drawn_edges._Clips(vector, page, p)
    prior = -1
    for target in targets:
        rid, side = target["id"], target["side"]
        j = masks.SIDES.index(side)
        check((rid, j) in active and rid in frame.eligible, "Unavailable stroke position")
        idx, edge, band, missing = active[rid, j]
        location = new.get((rid, side))
        check(
            idx > prior
            and missing == bool(location)
            and band["query_px"] == frame.boxes[rid][j] * page["deskew_wh"][j % 2],
            "Reordered or detached stroke",
        )
        prior = idx
        value = _stroke(
            target, edge, band, page, clips, vector["frame"]["raster_to_pdf"], j, location
        )
        yield rid, "border_" + side, value


def _paint(counts, w, h):
    """Strip and square majorities must support a whole observed panel."""
    n = verified_fill._MIN
    check(
        counts.keys()
        == {
            "supporting_pixels",
            "interior_pixels",
            "horizontal_band_min",
            "vertical_band_min",
            "square_min",
        }
        and all(type(v) is int for v in counts.values())
        and w >= n
        and h >= n
        and counts["interior_pixels"] == w * h
        and w * h < 2 * counts["supporting_pixels"] <= 2 * w * h
        and n * h < 2 * counts["vertical_band_min"] <= 2 * n * h
        and n * w < 2 * counts["horizontal_band_min"] <= 2 * n * w
        and 0 < counts["square_min"] <= n * n,
        "Weak or partial tint panel",
    )


def _diameter(bounds, lab, paper):
    """Reconstruct the maximum pair distance and minimum paper contrast."""
    check(
        type(bounds) is dict
        and bounds.keys() == {"low_lab8", "high_lab8"}
        and all(
            type(values) is list
            and len(values) == 3
            and all(type(v) is int and 0 <= v <= 255 for v in values)
            for values in bounds.values()
        ),
        "Invalid observed tint interval",
    )
    low, high = bounds["low_lab8"], bounds["high_lab8"]
    check(all(u <= v for u, v in zip(low, high, strict=True)), "Reversed tint interval")
    a = [low[0] * 100 / 255, low[1] - 128, low[2] - 128]
    b = [high[0] * 100 / 255, high[1] - 128, high[2] - 128]
    widths, gaps = [], []
    for lo, hi, c, p in zip(a, b, lab, paper, strict=True):
        lower, upper = min(lo, c), max(hi, c)
        widths.append(upper - lower)
        gaps.append(max(lower - p, p - upper, 0))
    check(
        math.hypot(*widths) < verified_fill._DELTA <= math.hypot(*gaps),
        "Unsupported tint diameter or contrast",
    )


def _panel(r, page, paper, measurement, complete):
    box = fill_evidence._interior(r, page)
    check(
        box is not None
        and open_edges._inside(page, *box)
        and measurement["interior_px"] == list(box),
        "Changed tint region",
    )
    x, y, u, v = box
    lab = measurement["panel_lab"]
    check(len(lab) == 3 and all(type(z) in (float, int) for z in lab), "Bad tint color")
    de = float(np.linalg.norm(np.asarray(lab) - paper))
    check(
        de == measurement["delta_e"]
        and de >= verified_fill._DELTA
        and round(de, 3) == r["fill_de"],
        "Changed tint contrast",
    )
    fields = {"interior_px", "panel_lab", "delta_e", "support", "flanks"}
    if complete:
        _paint(measurement["support"], u - x, v - y)
        if "lab_bounds" in measurement:
            fields.add("lab_bounds")
            _diameter(measurement["lab_bounds"], lab, paper)
    else:
        fields.update({"panel_px", "panel", "remaining_pixels", "remaining_paper_pixels"})
        a, b, c, d = measurement["panel_px"]
        check(
            r["fill_style"] == "shaded_header"
            and (a, b, c) == (x, y, u)
            and d < v
            and (u - x) * (v - d) == measurement["remaining_pixels"]
            and measurement["remaining_pixels"]
            < 2 * measurement["remaining_paper_pixels"]
            <= 2 * measurement["remaining_pixels"],
            "Changed partial header panel",
        )
        _paint(measurement["panel"], c - a, d - b)
    check(measurement.keys() == fields, "Unexpected panel evidence")
    n = verified_fill._MIN
    gap = 2 * verified_fill._INSET
    bands = (
        (x - gap - n, y, x - gap, v),
        (x, y - gap - n, u, y - gap),
        (u + gap, y, u + gap + n, v),
        (x, v + gap, u, v + gap + n),
    )
    flanks = {}
    for side, band in zip(masks.SIDES, bands, strict=True):
        if open_edges._inside(page, *band):
            a, b, c, d = band
            total = (c - a) * (d - b)
            pixels = measurement["flanks"][side]["paper_pixels"]
            check(type(pixels) is int and 0 <= pixels <= total, "Bad local paper area")
            flanks[side] = dict(
                box_px=list(band), paper_pixels=pixels, pixels=total, majority=2 * pixels > total
            )
    check(sum(v["majority"] for v in flanks.values()) >= 2, "Unconfirmed local paper")
    _equal(measurement["flanks"], flanks, "Changed local paper evidence")


def _paper(near, prior, lab):
    center, low, high = fill_evidence._limits(lab)
    expected = dict(
        lab=center.tolist(),
        low_lab8=low.astype(int).tolist(),
        high_lab8=high.astype(int).tolist(),
        total=prior["total"],
    )
    if prior["supported"]:
        expected.update(supported=True, minimum_near_pixels=prior["pixels"])
    else:
        n = near["near_pixels"]
        check(type(n) is int and 0 <= n <= prior["total"], "Invalid paper population")
        expected.update(supported=2 * n > prior["total"], near_pixels=n)
    _equal(near, expected, "Changed page paper evidence")
    return center


def tints(args, frame, alternate, t):
    p, m, o, row, data, _, _, page = args
    candidates = allocation_tint._plan(m, p, o, page, data, alternate)
    check((t is not None) == bool(candidates), "Missing or extra tint review")
    if t is None:
        return
    full = t["regions"]
    partial = t["partial_panels"]
    near = t["paper"]
    counts = t["counts"]
    reason = (
        "uncertain_page_paper"
        if not near["supported"]
        else "confirmed"
        if full
        else "no_complete_witness"
    )
    evidence = dict(
        sha256=row["sha256"],
        page_index=row["page_index"],
        proposal_sha256=p["proposal_sha256"],
        issued_sha256=sha(encode(data)),
        raster_sha256=page["raster_sha256"],
        alternate_sha256=alternate["observation_sha256"] if alternate is not None else None,
        deskewed_bgr_sha256=m["rules"]["deskewed_bgr_sha256"],
        scope="conditional_fill_only",
        training_approved=False,
        reuse_approved=False,
        paper=near,
        regions=full,
        partial_panels=partial,
        counts=counts,
        reason=reason,
    )
    _equal(t, dict(evidence, observation_sha256=sha(encode(evidence))), "Unbound tint observation")
    prior = o["local"]["fill"]
    paper = _paper(near, prior["paper"], p["pixel_audit"]["page_bg_lab"])
    check(
        all(type(n) is int and n >= 0 for n in counts.values())
        and counts["candidates"] == len(candidates)
        and sum(counts.values()) == 2 * len(candidates)
        and counts.get("confirmed", 0) == len(full)
        and counts.get("partial_header_panel", 0) == len(partial)
        and counts.get("uncertain_page_paper", 0) == (0 if near["supported"] else len(candidates)),
        "Incomplete tint statistics",
    )
    seen = set()
    for complete, records in ((True, full), (False, partial)):
        last = -1
        for record in records:
            rid = record["id"]
            check(
                rid in candidates and rid not in seen and rid not in frame.moved,
                "Unknown, duplicated or moved tint",
            )
            seen.add(rid)
            i, role = candidates[rid]
            r = p["regions"][i]
            style = r["fill_style"]
            check(
                i > last
                and r["id"] == rid
                and style in {"light_tint", "shaded_header"}
                and role
                is data["regions"][data["region_order"].index(rid)]["mask"]["semantic_role"],
                "Wrong tint identity",
            )
            last = i
            _equal(
                record,
                dict(
                    id=rid,
                    index=i,
                    mask=complete,
                    fill_style=style if complete else None,
                    prior_sha256=sha(encode(prior["regions"][i])),
                    reading_sha256=sha(encode(m["semantic"]["regions"][i])),
                    role_resolved=role,
                    proof=record["proof"],
                ),
                "Incorrect tint decision",
            )
            _panel(r, page, paper, record["proof"], complete)
            if complete:
                yield rid, "fill_style", style
