"""Conditional summaries of the issued allocation. No claims about unseen cells.

A margin is the distance from the page edge to the union of the represented
boxes. A supported side or an attributed center gives an upper bound. An exact
margin needs an observed extremum and a proof that no unmeasured peer can
extend beyond it. Neither the order nor an unmeasured proposal supplies one.

The stroke statistic has one vote per region side, including paired walls.
Use exactly the original completion-invariant rule, counting masked votes
against the winner. With an erased cell or track, emit only upper bounds.
"""

from __future__ import annotations

import sys
from collections import Counter

from scripts.r38_supervision.store import check

from . import masks, page_controls


def modules():
    return [sys.modules[__name__], masks, page_controls]


_FRAME = (0, 0, 1, 1)
# A3.1 excludes intersections strictly over 5% of the smaller area. An
# equality is feasible. Compare integer products, without a float tolerance.
_RECIPROCAL = 20


def _integer_rectangles(rows, centers):
    """Scale all observed dyadic coordinates exactly onto one integer grid.

    Each feasible rectangle contains its inner rectangle and fits within its
    outer rectangle. A missing center bound uses the opposite frame endpoint
    in the inner rectangle, so it cannot produce positive overlap area.
    """
    eligible = {}
    # Include known coordinates on excluded sidebars too: the measured
    # extremum itself is allowed to be a sidebar.
    scale = max(
        (r[k].as_integer_ratio()[1] for r in rows.values() for k in masks.XY if r[k] is not None),
        default=1,
    )
    for rid, row in rows.items():
        if any(row[k] in (None, "margin_sidebar") for k in ("region_kind", "semantic_role")):
            continue
        coords = [row[k] for k in masks.XY]
        outer = []
        inner = []
        for i, v in enumerate(coords):
            outer.append(_FRAME[i] if v is None else v)
            if v is None:
                v = centers[rid][i] if rid in centers else 1 - _FRAME[i]
            inner.append(v)
            scale = max(scale, v.as_integer_ratio()[1])
        eligible[rid] = inner, outer

    def scaled(v):
        n, d = v.as_integer_ratio()
        return n * (scale // d)

    mandatory = {}
    maxima = {}
    for rid, (inner, outer) in eligible.items():
        mandatory[rid] = list(map(scaled, inner))
        x, y, u, v = map(scaled, outer)
        maxima[rid] = (u - x) * (v - y)
    return mandatory, maxima, scale


def _separators(missing, j, edge, geometry):
    """Witness why extending any unknown side to the measured edge is impossible.

    Under that hypothesis, use the mandatory intersection as a lower bound
    and the smaller of the two outer areas as an upper bound on the smaller
    true area. A violating pair refutes the extension for every completion.
    Both identities must positively exclude the sidebar exception.
    """
    mandatory, maxima, scale = geometry
    n, d = edge.as_integer_ratio()
    proof = {}
    for rid in missing:
        if rid not in mandatory:
            return None
        rect = mandatory[rid].copy()
        rect[j] = n * (scale // d)
        x, y, u, v = rect
        for other, (a, b, c, h) in mandatory.items():
            if other == rid:
                continue
            width = min(u, c) - max(x, a)
            height = min(v, h) - max(y, b)
            if (
                width > 0
                and height > 0
                and _RECIPROCAL * width * height > min(maxima[rid], maxima[other])
            ):
                proof[rid] = other
                break
        else:
            return None
    return proof


def _bind(merged, frame, proof):
    masks.validate(merged)
    order = merged["region_order"]
    rows = {
        rid: token["values"]
        for rid, token in zip(order, merged["regions"][: len(order)], strict=True)
    }
    check(
        frame.boxes.keys() == rows.keys() and frame.centers.keys() <= rows.keys(),
        "Unbound page allocation",
    )
    erased = set(proof["erased"]) if proof is not None else set()
    check(erased <= rows.keys(), "Unknown excluded cell")
    for rid, r in rows.items():
        box = frame.boxes[rid]
        x, y, u, v = box
        check(
            0 <= x < u <= 1
            and 0 <= y < v <= 1
            and all(r[k] in (None, q) for k, q in zip(masks.XY, box, strict=True))
            and (rid not in erased or all(q is None for q in r.values())),
            "Invalid or changed page endpoint",
        )
        if rid in frame.centers:
            a, b, c, h = frame.centers[rid]
            check(
                any(q is not None for q in r.values())
                and all(type(q) in (float, int) for q in (a, b, c, h))
                and x <= a <= c <= u
                and y <= b <= h <= v,
                "Invalid or detached center bounds",
            )
    return rows, bool(erased or (proof is not None and proof["erased_tracks"]))


def analyze(merged, frame, proof):
    """Use a validated effective Frame and the final supported cell positions.

    Values are *additions*. Never repeat a measured page head as a bound.
    Evidence identifies original region IDs, including one obstructing peer
    per unknown side when the A3.1 test proves an extremum.
    """
    rows, limited = _bind(merged, frame, proof)
    page = merged["page"]["values"]
    values = {}
    bounds = {}
    evidence = {}
    votes = Counter(
        row["border_" + side] or "unresolved" for row in rows.values() for side in masks.SIDES
    )
    mode = page_controls._mode(votes)
    check(page["default_border_weight"] in (None, mode), "Contradictory page stroke summary")
    if not limited and mode is not None and page["default_border_weight"] is None:
        values["default_border_weight"] = mode
    geometry = None
    for j, key in enumerate(masks.MARGINS):
        outer = min if j < 2 else max
        observed = {}
        missing = []
        for rid, row in rows.items():
            v = row[masks.XY[j]]
            if v is not None:
                observed[rid] = v
            else:
                missing.append(rid)
        limits = dict(observed)
        for rid in missing:
            if rid in frame.centers:
                limits[rid] = frame.centers[rid][j]
        if page[key] is not None:
            check(
                not missing
                and page[key] == (min(observed.values()) if j < 2 else 1 - max(observed.values())),
                "Unsupported original page margin",
            )
            continue
        if not limits:
            continue
        # Observed endpoints win exact ties against center bounds.
        witness = outer(limits, key=limits.__getitem__)
        edge = limits[witness]
        distance = edge if j < 2 else 1 - edge
        basis = "position" if witness in observed else "center"
        proof_ids = None
        if not limited and witness in observed:
            if not missing or edge == _FRAME[j]:
                proof_ids = {}
            else:
                if geometry is None:
                    geometry = _integer_rectangles(rows, frame.centers)
                proof_ids = _separators(missing, j, edge, geometry)
        if proof_ids is not None:
            # Check the result against the realized boxes only *after* the
            # independent proof. Never use an unavailable side as a premise.
            check(edge == outer(q[j] for q in frame.boxes.values()), "Contradictory margin witness")
            values[key] = distance
            basis = "separation" if proof_ids else "frame_edge" if missing else "complete_side"
        else:
            bounds[key] = distance
        evidence[key] = dict(witness=witness, basis=basis, obstructions=proof_ids)
    return dict(
        values=values,
        upper_bounds=bounds,
        evidence=evidence,
        votes=dict(votes),
        limited_by_erasure=limited,
        training_approved=False,
        inventory_approved=False,
    )
