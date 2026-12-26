"""A5 form-style evidence conditional on a bound, blind second observation.

A page style describes the predominant geometry. It cannot certify any
unresolved border, cell, or table. Use only the original geometry. A later
alternate that changes it must invalidate the form control as usual. The
caller authenticates the audit and review and handles other page blockers.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

from scripts.r38_supervision.store import address, check

from . import attributes, page_controls, rule_audit, verified_rules

_FIELD = "form_style"
_OPEN = "borderless_overlay"
_GRID = "full_ruled"
_HORIZONTAL = "semi_ruled_horiz"
_DRAWN = page_controls._DRAWN
_SIDES = verified_rules._SIDES


def modules():
    return [sys.modules[__name__], attributes, page_controls, rule_audit, verified_rules]


def _bind(p, m, row, decision, page):
    lines, cells = attributes._bind(page, p)
    local = row["local"]
    claims = {r["id"]: r for r in decision["regions"]}
    labels = {_GRID, _OPEN, _HORIZONTAL, None}
    check(
        address(m) == address(row) == address(p["native_ref"])
        and row["proposal_sha256"] == p["proposal_sha256"]
        and row["annotation_lane"] == m["annotation_lane"]
        and row["training_approved"] is row["reuse_approved"] is False
        and [r["id"] for r in decision["regions"]] == list(cells)
        and p[_FIELD] in labels
        and decision[_FIELD] in labels
        and (p["reader_evidence"][_FIELD] is None) == (p[_FIELD] is None)
        and all(
            local[k]["proposal_sha256"] == p["proposal_sha256"]
            and local[k]["training_approved"] is local[k]["reuse_approved"] is False
            for k in ("controls", "rules", "opens", "more", "ends", "paths", "columns")
        )
        and all(
            local[k]["deskewed_bgr_sha256"] == m["rules"]["deskewed_bgr_sha256"]
            and [r["id"] for r in local[k]["regions"]] == list(cells)
            for k in ("opens", "more", "ends", "paths")
        ),
        "Detached form observations",
    )
    errors = set()
    attributes._controls(decision, lines, claims, errors)
    check(not errors, "Invalid attribute citations")
    check(verified_rules.analyze(m, p, page) == local["rules"], "Changed physical observations")
    votes, facts = page_controls._physical(m, p, local["rules"], local["opens"])
    source, _ = page_controls._style(
        p, local["rules"], local["columns"], facts, page_controls._mode(votes)
    )
    prior = local["controls"]
    check(
        prior["controls"][_FIELD] == (p[_FIELD] if source else None)
        and prior["masks"][_FIELD] is bool(source)
        and prior["evidence"][_FIELD]["source"] == source
        and all(prior["evidence"][_FIELD][k] == v for k, v in facts.items()),
        "Changed form evidence",
    )
    return facts, source


def _dividers(p, local):
    """Distinguish a positive divider from an inconclusive gap observation."""
    drawn = []
    open_proposals = not p["pixel_audit"]["internal_header_rules"]
    for name, t in local["columns"]["tables"].items():
        cols = p[name + "_columns"]
        if t.get("internal_bands"):
            drawn.append([name, "internal"])
        if cols is None or t["status"] not in (
            "supported_groups",
            "proposed_empty",
            "supported_empty",
        ):
            open_proposals = False
        for slot in t["slots"]:
            for section, evidence in slot.get("segments", {}).items():
                if evidence["status"] in _DRAWN or evidence["weight"] not in (None, "none"):
                    drawn.append([name, slot["k"], section])
                if evidence.get("possible_paths"):
                    open_proposals = False
        for col in cols or ():
            for field in page_controls._DIVIDERS:
                if col[field] != "none":
                    open_proposals = False
    return drawn, open_proposals


def _sides(p, m, local):
    """Count each proposed side only once, including supplemental observations."""
    walls = defaultdict(set)
    clear, uniform = Counter(), Counter()
    for i, r in enumerate(p["regions"]):
        rid = r["id"]
        for j, side in enumerate(_SIDES):
            base, more, opened, ends, paths = (
                local[k]["regions"][i]["edges"][side]
                for k in ("rules", "more", "opens", "ends", "paths")
            )
            positive = base["status"] in _DRAWN or more["coordinate_mask"]
            if positive:
                walls[rid].add(side)
            if more["coordinate_mask"]:
                check(
                    more["status"] in ("pdf_and_raster", "cross_section")
                    and r["edge_details"][side]["status"] == "observed"
                    and more["center_px"] == r["edge_details"][side]["canonical_px"],
                    "Detached supplemental rule",
                )
            claims = [e for e in (opened, ends, paths) if e["coordinate_mask"]]
            if not claims:
                continue
            check(not positive and len(claims) == 1, "Contradictory open boundary")
            e = claims[0]
            uniform_paper = e["status"] in ("uniform_paper", "perpendicular_end", "pdf_crossing")
            b = m["rules"]["regions"][i]["edges"][side]
            check(
                (uniform_paper or e["status"] == "clear_cut")
                and e["weight_mask"] is uniform_paper
                and e["weight"] == ("none" if uniform_paper else None)
                and (not uniform_paper or e["proof"]["uniform_bgr"] is True)
                and r["borders"][side] == "none"
                and r["vlm_borders"][side] is False
                and b["status"] == "weak_or_open"
                and not b["paths"],
                "Detached paper observation",
            )
            clear[j % 2] += 1
            uniform[j % 2] += uniform_paper
    return walls, [clear[0], clear[1]], [uniform[0], uniform[1]]


def _separator(p, m, local, cited):
    """Require the very same page-spanning PDF stroke on opposite sides.

    Use the 90% rule-span criterion over the entire sheet width, including
    margins. Require the dark-band probe itself to span it and receive support
    at every sample. A short signature line or standalone rule cannot qualify.
    """
    required = rule_audit._OVERLAP * p["deskew_wh"][0]
    groups = defaultdict(list)
    for i, r in enumerate(local["rules"]["regions"]):
        for side in ("top", "bottom"):
            e = r["edges"][side]
            if e["status"] != "pdf_and_raster":
                continue
            band = m["rules"]["regions"][i]["edges"][side]
            a, b = band["span_px"]
            path = band["paths"][0]
            if len(path["witnesses"]) != 1 or band["peak_samples"] != b - a:
                continue
            witness = path["witnesses"][0]
            start, end = witness["span_px"]
            if witness["kind"] != "stroke" or end - start < required:
                continue
            key = (tuple(witness["object_id"]), path["center_px"], start, end, e["center_px"])
            groups[key].append((r["id"], side, a, b))
    for (oid, _, start, end, center), group in groups.items():
        for rid, side, a, b in group:
            if rid not in cited or min(b, end) - max(a, start) < required:
                continue
            opposed = sorted(
                {
                    other
                    for other, face, x, y in group
                    if other != rid and side != face and min(b, y) > max(a, x)
                }
            )
            if opposed:
                return dict(
                    region_id=rid,
                    side=side,
                    opposed=opposed,
                    object_id=list(oid),
                    center_px=center,
                    span_px=[a, b],
                    pdf_span_px=[start, end],
                )
    return None


def analyze(p, m, row, decision, page):
    """An abstention cannot revoke an earlier claim. A contradiction can."""
    physical, prior = _bind(p, m, row, decision, page)
    local = row["local"]
    first, second = p[_FIELD], decision[_FIELD]
    comparison = attributes._comparison(first, second)
    cited = set(decision["form_cells"])
    walls, clear, uniform = _sides(p, m, local)
    dividers, open_tracks = _dividers(p, local)
    alternate = bool(row["alternate"] and row["alternate"]["changes"])
    drawn = bool(
        walls
        or dividers
        or physical["strokes"]
        or physical["confirmed_rectangles"]
        or physical["confirmed_dividers"]
        or alternate
        or "form_style:borderless_with_measured_rules" in p["review_reasons"]
    )
    blocks = ["borderless_conflict"] if _OPEN in (first, second) and drawn else []
    conflicts = [_FIELD] if blocks or comparison == "disagree" else []
    n = len(p["regions"])
    proof = dict(
        comparison=comparison,
        form_cells=sorted(cited),
        prior=prior,
        source=None,
        region_count=n,
        clear_by_axis=clear,
        uniform_by_axis=uniform,
        drawn_sides=sum(map(len, walls.values())),
        additional_dividers=dividers,
    )
    out = dict(form_style=None, conflicts=conflicts, proof=proof, blocks=blocks)
    if (
        comparison != "agree"
        or blocks
        or p["masks"]["controls"][_FIELD] != "proposed"
        or alternate
        or decision["missing"]
        or any(r["basis"] in attributes._PROBLEMS for r in decision["regions"])
    ):
        return out
    # The first reader's form citation may be entirely visual. Only the
    # second reader has explicit cell IDs. Require those to touch the proof.
    if first == _GRID:
        strong = sorted(rid for rid, sides in walls.items() if len(sides) >= 3)
        proof["three_or_more_sides"] = strong
        if prior == "majority_shared_grid" and cited.intersection(physical["both"]):
            proof["source"] = "cited_majority_shared_grid"
        elif (
            len(strong) * 2 > n
            and cited.intersection(strong)
            and physical["both"]
            and max(len(physical["horizontal"]), len(physical["vertical"])) * 2 > n
        ):
            # A strict majority of cells have at least three observed walls
            # (hence both axes), alongside shared walls in both directions.
            proof["source"] = "cited_majority_three_sides_and_shared_grid"
    elif (
        not local["rules"]["rectangles"]
        and not physical["confirmed_dividers"]
        and not dividers
        and open_tracks
        and physical["no_vertical_signal"]
    ):
        if first == _HORIZONTAL and uniform[0] == 2 * n:
            separator = _separator(p, m, local, cited)
            if separator:
                proof.update(
                    source="shared_pdf_separator_and_all_vertical_paper", separator=separator
                )
        elif (
            first == _OPEN
            and not drawn
            and physical["no_divider"]
            and clear == [2 * n, 2 * n]
            and min(uniform) > n
            and not m["rules"]["eligible_paths"]
            and not m["rules"]["excluded_paths"]
            and not (set(m["rules"]["detector_counts"]) - {"incomplete_bands"})
        ):
            # Every cut is observed free of ink. Require a strict majority
            # of fully uniform corridors on each axis as well. A less uniform
            # corridor never receives an individual border weight here.
            proof["source"] = "all_clear_cuts_majority_uniform_both_axes"
    if proof["source"]:
        out[_FIELD] = first
    return out
