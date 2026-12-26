"""Verify the unsupplemented heads from their sealed per-cell observations.

This is a read-back check, independent of layout_targets.cell/project.
certify validates the wire schema and canonical positions. corroboration
checks supplemental fields and erasures following a change of position.
The checks here establish which sides actually have support, along with
font, border summary, role, kind, orientation, paint and caption targets.
"""

from __future__ import annotations

import math
from collections import Counter

from scripts.r38_supervision.store import check

from . import masks, page_controls


def _sides(slot, regions, changed):
    for axis, side in zip(masks.XY, masks.SIDES, strict=True):
        coordinate = slot[axis]
        weight = slot["border_" + side]
        fresh = side in changed
        observed = weighted = False
        for region in regions:
            e = region["edges"][side]
            x = e["coordinate_norm"]
            w = e["weight"]
            check(
                e["coordinate_mask"] is (x is not None)
                and e["weight_mask"] is (w is not None)
                and (w is None or x is not None),
                "Detached edge observation",
            )
            if x is not None:
                # The payload uses the exact canonical box coordinate. The
                # measuring instrument can round on conversion from pixels.
                check(
                    not fresh
                    and coordinate is not None
                    and math.isclose(x, coordinate, rel_tol=0, abs_tol=1e-12),
                    "Lost or overwritten side evidence",
                )
                observed = True
            if w is not None:
                check(w == weight, "Wrong border class")
                weighted = True
        if not fresh:
            check(
                observed == (coordinate is not None) and weighted == (weight is not None),
                "Unsupported side or stroke class",
            )


def _cell(i, r, sem, local, card, anchor, slot, changed):
    key = r["id"]
    edges = [local[k]["regions"][i] for k in ("rules", "opens", "more", "ends", "paths")]
    fill = local["fill"]["regions"][i]
    zero = local["zeros"]["regions"][i]
    caption = local["owners"]["captions"][i]
    check(
        key
        == sem["region_id"]
        == caption["region_id"]
        == zero["region_id"]
        == fill["id"]
        == anchor["id"]
        and all(e["id"] == key for e in edges)
        and all(sem["first"][k] == r[k] for k in sem["first"])
        and anchor["supported_role"] in (None, r["semantic_role"])
        and fill["mask"] is (fill["fill_style"] is not None)
        and all(b is (v[k] is not None) for v in (zero, caption) for k, b in v["masks"].items()),
        "Detached local region evidence",
    )
    _sides(slot, edges, changed)
    comparison = sem["fields"]
    role_ok = (
        key not in card["disputed_roles"]
        and key not in card["unresolved_instances"]
        and (
            comparison["semantic_role"] == "matched_proposal"
            or anchor["supported_role"] is not None
        )
    )
    kind_ok = key not in card["unknown_kinds"] and comparison["region_kind"] == "matched_proposal"
    direction = None if comparison["orientation"] == "disputed" else caption["orientation"]
    check(
        slot["semantic_role"] == (r["semantic_role"] if role_ok else None)
        and slot["region_kind"] == (r["region_kind"] if kind_ok else None)
        and slot["orientation"] == direction,
        "Role, kind or direction lacks local support",
    )
    if not changed:
        check(slot["fill_style"] == fill["fill_style"], "Unsupported or omitted cell fill")
    check(
        not zero["source"] or (not caption["source"] and caption["n_static_lines_bucket"] is None),
        "Contradictory zero caption proof",
    )
    witness = zero if zero["source"] else caption
    count, height = witness["n_static_lines_bucket"], witness["caption_h_norm"]
    if changed and count == "0":
        count = height = None
    if direction is None and height != 0:
        height = None
    check(
        slot["caption_h_norm"] == height and slot["n_static_lines_bucket"] == count,
        "Unsupported or omitted caption measurement",
    )


def validate(d, p, m, o, row):
    """Check all base heads after masks, frame, anchor and alternate authentication."""
    font = o["font"]
    page = d["page"]["values"]
    local = o["local"]
    check(
        page["base_font_family"] == font["base_font_family"]
        and font["family_mask"] is (page["base_font_family"] is not None)
        and page["aspect_ratio"] == local["controls"]["controls"]["aspect_ratio"]
        and d["conditioning"]["values"]["page_role"] == o["scope"]["page_role"],
        "Unbound page attribute",
    )
    revised = {}
    if row["alternate_sha256"]:
        for move in o["alternate"]["changes"]:
            revised.setdefault(move["region_id"], set()).add(move["side"])
    by_id = {key: d["regions"][i]["values"] for i, key in enumerate(d["region_order"])}
    votes = Counter()
    for i, (r, sem, anchor) in enumerate(
        zip(p["regions"], m["semantic"]["regions"], row["role_anchor"]["regions"], strict=True)
    ):
        slot = by_id[r["id"]]
        _cell(i, r, sem, local, o["screen"]["cardinality"], anchor, slot, revised.get(r["id"], ()))
        for s in masks.SIDES:
            votes[slot["border_" + s] or "unresolved"] += 1
    check(
        page["default_border_weight"] == page_controls._mode(votes), "Unbound page stroke summary"
    )
