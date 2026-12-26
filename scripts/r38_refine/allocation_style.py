"""Page-local form style on an issued, physically checked allocation.

Use the original positive-only targets and allocation_support.prepare frame.
The independent attribute reader, when present, must agree with the first
reader AND the geometry. The cell reviewer does not answer this question.
Without a direct review name the physical source explicitly. Counts include
all proposed cells in their denominators. Erased cells can oppose a claim,
never support one. Neither a field-level decision nor a style proposal here
authorizes a training example or assigns an individual border or divider.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from scripts.r38_supervision.store import check

from . import (
    allocation_captions,
    allocation_support,
    attribute_style,
    attribute_targets,
    layout_targets,
    masks,
    observations,
    page_controls,
    verified_rules,
)

_GRID = "full_ruled"
_SEMI = "semi_ruled_horiz"
_OPEN = "borderless_overlay"


def modules():
    return [
        sys.modules[__name__],
        allocation_support,
        *allocation_captions.modules(),
        *attribute_style.modules(),
        layout_targets,
        masks,
        observations,
    ]


def _profile(p, m, o, data, eligible):
    """One vote per side. Require real opposition for shared walls on either axis."""
    local = o["local"]
    rows = {k: data["regions"][i]["values"] for i, k in enumerate(data["region_order"])}
    totals = [0, 0]
    quiet = [0, 0]
    open_support = [0, 0]
    witnesses = [set(), set()]
    walls = [defaultdict(lambda: ([], [])) for _ in range(2)]
    for i, cell in enumerate(p["regions"]):
        rid = cell["id"]
        region = local["rules"]["regions"][i]
        band = m["rules"]["regions"][i]
        extra = local["more"]["regions"][i]
        check(
            rid == region["id"] == band["id"] == extra["id"],
            "Misordered style measurement",
        )
        if rid not in eligible:
            continue
        row = rows[rid]
        for j, side in enumerate(masks.SIDES):
            axis = j % 2
            original = cell["edge_details"][side]
            base = region["edges"][side]
            scan = band["edges"][side]
            more = extra["edges"][side]
            if base["status"] in page_controls._DRAWN:
                if "shared_wall" in base["proof"]:
                    neighbor = verified_rules._facing(p["regions"], i, j)
                    if neighbor is None or p["regions"][neighbor]["id"] not in eligible:
                        continue
                edge = base
            elif more["coordinate_mask"]:
                check(
                    more["status"] in {"pdf_and_raster", "cross_section"},
                    "Unexpected style supplement",
                )
                edge = more
            else:
                # A non-detection alone is not an open cut. This ratio
                # requires two non-detections AND the first visual read.
                if (
                    cell["vlm_borders"][side] is False
                    and cell["borders"][side] == "none"
                    and original["status"] == "no_supported_rule"
                    and scan["status"] == "weak_or_open"
                    and not scan["paths"]
                    and row["border_" + side] in (None, "none")
                ):
                    quiet[axis] += 1
                    open_support[axis] += row["border_" + side] == "none"
                continue
            value = row[masks.XY[j]]
            if value is None:
                continue
            center = edge["center_px"]
            check(
                original["status"] == "observed"
                and original["canonical_px"] == center
                and cell["borders"][side] in masks.RULES - {"none"}
                and row["border_" + side] != "none"
                and layout_targets.side([edge], value)[0] is not None,
                "Detached style wall",
            )
            totals[axis] += 1
            witnesses[axis].add(rid)
            walls[axis][center][j // 2].append((rid, *scan["span_px"]))
    shared = [
        {x: ids for x, pair in sorted(axis.items()) if (ids := page_controls._adjacent({x: pair}))}
        for axis in walls
    ]
    return dict(
        region_count=len(p["regions"]),
        eligible=sorted(eligible),
        measured=totals,
        quiet=quiet,
        open_support=open_support,
        both=sorted(witnesses[0].intersection(witnesses[1])),
        shared_x_px=sorted(shared[0]),
        shared_y_px=sorted(shared[1]),
        horizontal=sorted({rid for ids in shared[1].values() for rid in ids}),
    )


def _classify(p, m, local, profile):
    n = profile["region_count"]
    vx, hy = profile["measured"]
    x, y = len(profile["shared_x_px"]), len(profile["shared_y_px"])
    # Full grids require a strict majority of cells supported on both axes
    # and repeated physical cuts on each axis. A single cross is insufficient.
    if min(x, y) >= 2 and 2 * len(profile["both"]) > n and min(vx, hy) > n:
        return _GRID, "majority_two_axis_walls", profile["both"]

    # A cargo body can occupy most of the sheet and include several
    # vertical dividers even when the outside of its box is completely open.
    # A disputed or inferred empty column track must not conceal such a grid.
    dividers, open_tracks = attribute_style._dividers(p, local)
    facts = local["controls"]["evidence"]["form_style"]
    if not open_tracks or dividers or facts["confirmed_dividers"]:
        return None
    left_right, top_bottom = profile["quiet"]
    # Count every unavailable vertical side against the hypothesis. Require
    # at least two measured horizontal sides per possible vertical side
    # and at least one opposed separator, to exclude isolated underlines.
    if y and left_right > n and hy >= 2 * (2 * n - left_right):
        return _SEMI, "opposed_horizontal_dominance", profile["horizontal"]
    # Page-wide open geometry needs a quiet result on *every* original
    # side and no grid or rule signal. The caller separately requires
    # measured paper on both axes or an explicit blind open reading.
    if (
        left_right == top_bottom == 2 * n
        and not (vx or hy or local["rules"]["rectangles"] or facts["strokes"])
        and facts["no_divider"]
        and not m["rules"]["eligible_paths"]
        and not set(m["rules"]["detector_counts"]).difference({"incomplete_bands"})
    ):
        return _OPEN, "all_quiet_axes", profile["eligible"]
    return None


def analyze(p, m, o, row, data, proof, review, page, *, frame):
    """Propose only a missing style, using the original frame and scope."""
    allocation_captions._issued(p, m, o, row, data, proof, page, review)
    observations.join(o, (row["sha256"], row["page_index"]), m)
    if proof is not None and "localized_objections" in proof["cells"]:
        # Its six-field grant has no global style head.
        return {}
    claim = p["form_style"]
    reader = p["reader_evidence"]["form_style"]
    controls = o["local"]["controls"]
    if (
        data["conditioning"]["values"]["form_style"] is not None
        or claim not in (_GRID, _SEMI, _OPEN)
        or p["masks"]["controls"]["form_style"] != "proposed"
        or reader is None
        or not reader["observation"].strip()
        or controls["controls"]["form_style"] not in (None, claim)
        or o["scope"]["blocks"]
        or controls["blocks"]
        or p["transport"] != "ocean"
        or row["alternate_sha256"]
        or (proof and (proof["alternate_sha256"] or proof.get("function")))
        or (o["alternate"] and o["alternate"]["changes"])
        or frame.moved
        or m["targeted"]
        or "form_style:borderless_with_measured_rules" in p["review_reasons"]
    ):
        return {}
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    cited = set()
    if review is not None:
        check(review["binding"]["task"] == "attribute_review", "Wrong style review task")
        if blocks or not decision or decision["form_style"] != claim or decision["missing"] != []:
            return {}
        cited = set(decision["form_cells"])
        if not cited:
            return {}

    active = {
        rid
        for i, rid in enumerate(data["region_order"])
        if any(data["regions"][i]["mask"].values())
    }
    erased = set(proof["erased"]) if proof else set()
    check(
        set(data["region_order"]) == frame.boxes.keys() == o["screen"]["boxes"].keys()
        and frame.boxes == o["screen"]["boxes"]
        and frame.eligible <= active
        and not active.intersection(erased)
        and not frame.eligible.intersection(o["screen"]["cardinality"]["unresolved_instances"]),
        "Inconsistent style frame",
    )
    if not cited <= frame.eligible or not frame.eligible:
        return {}
    if reader["line_ids"]:
        supported = {
            s["native_idx"]
            for s in m["semantic"]["spans"]
            if s["first"]["region_id"] in frame.eligible
        }
        if not set(reader["line_ids"]) <= supported:
            return {}
    profile = _profile(p, m, o, data, frame.eligible)
    result = _classify(p, m, o["local"], profile)
    if not result:
        return {}
    observed, reason, cells = result
    if observed != claim or (decision and cited.isdisjoint(cells)):
        return {}
    if observed == _OPEN:
        if min(profile["open_support"]) > 0:
            reason += "_and_open_paper"
        elif decision is not None:
            reason += "_and_blind_open_reading"
        else:
            return {}
    check(
        verified_rules.analyze(m, p, page) == o["local"]["rules"],
        "Changed style measurement",
    )
    profile["direct_cells"] = sorted(cited)
    return dict(
        form_style=dict(
            value=observed,
            source="reader_corroborated" if decision else "measured_geometry",
            reason=reason,
            evidence=profile,
        )
    )
