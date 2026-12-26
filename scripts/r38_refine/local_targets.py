"""A positive-only cell view for held bills. No open page is a whole-form example.

Slot IDs index the source observation only. Unknown slots and erased regions
are neither negative examples nor evidence for a count, ordering or adjacency.
Global page summaries and inheritance do not survive isolation. Source
controls require fresh support from the retained evidence.
"""

from __future__ import annotations

import sys
from collections import Counter

from scripts.r38_supervision.store import check

from . import (
    attribute_chrome,
    cardinality,
    cell_objections,
    cell_scope,
    layout_targets,
    local_certificate,
    local_controls,
    masks,
    relocalized,
)

TYPES = ("semantic_role", "region_kind")
PRINT = ("static_chrome_kind", "caption_placement")
SHAPE = (*masks.XY, *TYPES)


def modules():
    return [
        sys.modules[__name__],
        *cell_scope.modules(),
        layout_targets,
        local_certificate,
        *local_controls.modules(),
        relocalized,
        *attribute_chrome.modules(),
    ]


def blank(schema):
    return masks.token(dict.fromkeys(schema), schema)


def cells(p, m, o, anchors):
    """Project and independently bind each input value before any masking."""
    original = {}
    local = o["local"]
    gate = o["screen"]
    for i, (r, sem, anchor) in enumerate(
        zip(p["regions"], m["semantic"]["regions"], anchors["regions"], strict=True)
    ):
        rid = r["id"]
        token = layout_targets.cell(
            i, r, gate["boxes"][rid], sem, local, gate["cardinality"], anchor
        )
        local_certificate._cell(i, r, sem, local, gate["cardinality"], anchor, token["values"], ())
        original[rid] = token
    check(
        original.keys() == gate["boxes"].keys() and len(original) == len(p["regions"]),
        "Wrong cell projection",
    )
    return original


def _chrome(original, p, m, o, decision, page):
    """A direct disagreement withdraws an earlier value even on a partial page."""
    if decision is None:
        return
    witnesses = attribute_chrome.analyze(p, m, o, decision, page)
    for r in decision["regions"]:
        key = r["id"]
        prior = original[key]
        proof = witnesses[key]
        for field in PRINT:
            old = prior["values"][field]
            actual = {v for v in (old, proof[field], r[field]) if v is not None}
            supported = proof[field] if old is None else old
            if len(actual) > 1 or field in proof["conflicts"]:
                supported = None
            prior["values"][field] = supported
            prior["mask"][field] = supported is not None


def _order(boxes):
    return sorted(boxes, key=lambda k: (boxes[k][1], boxes[k][0], boxes[k][3], boxes[k][2], k))


def assemble(p, m, o, row, decision, page, role, *, alternate):
    """Assemble conditional observations before removing unsafe dependencies.

    No formula estimates missing fields. Use only independently witnessed
    page-local controls. A supplemental table decision can veto prior claims
    and is handled separately by track_scope.
    """
    original = cells(p, m, o, row["role_anchor"])
    _chrome(original, p, m, o, decision, page)
    boxes = o["screen"]["boxes"]
    order = _order(boxes)
    n = len(order)
    check(0 < n <= masks.REGION_COUNT, "Local inventory overflow")
    tokens = [original[rid] for rid in order]
    tokens.extend(blank(masks.REGION) for _ in range(masks.REGION_COUNT - n))
    control = blank(masks.CONDITION)
    control["values"]["page_role"] = role
    control["mask"]["page_role"] = role is not None
    frame = o["local"]["controls"]
    font = o["font"]
    check(
        frame["proposal_sha256"] == font["proposal_sha256"] == p["proposal_sha256"]
        and frame["training_approved"]
        is frame["reuse_approved"]
        is font["training_approved"]
        is False
        and frame["masks"]["aspect_ratio"] is True
        and type(frame["controls"]["aspect_ratio"]) in (int, float)
        and frame["controls"]["aspect_ratio"] == p["aspect_ratio"]
        and font["family_mask"] is (font["base_font_family"] is not None),
        "Detached local font or source frame",
    )
    headers = blank(masks.PAGE)
    for field, v in (
        ("aspect_ratio", p["aspect_ratio"]),
        ("base_font_family", font["base_font_family"]),
    ):
        headers["values"][field] = v
        headers["mask"][field] = v is not None
    d = masks.validate(
        dict(
            region_order=order,
            regions=tokens,
            conditioning=control,
            page=headers,
            tables=layout_targets.project_tables(o),
        )
    )
    if alternate is not None:
        check(
            alternate["geometry"]["original_boxes"] == boxes and alternate["changes"],
            "Unbound local alternate",
        )
        d = relocalized.project(d, alternate, proposal_sha256=p["proposal_sha256"])
        if d is None:
            return None
        # The alternate recomputes page-wide summaries. Those cannot be
        # exported as facts about a strict subset of the original cells.
        d["page"] = headers
    cell_objections.mask_fields(o, d)
    return masks.validate(d)


def _erase(token, k):
    token["values"][k] = None
    token["mask"][k] = False


def restrict(data, *, excluded, tracks, mask_role):
    """Erase dependent cells and tables in place on an exclusively owned projection."""
    excluded, tracks = set(excluded), set(tracks)
    ids = set(data["region_order"])
    check(excluded <= ids and tracks <= set(masks.TABLES), "Nonexistent exclusion")
    for i, rid in enumerate(data["region_order"]):
        if rid in excluded:
            data["regions"][i] = blank(masks.REGION)
    for name in tracks:
        data["tables"][name] = [blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
    if mask_role:
        _erase(data["conditioning"], "page_role")
    return masks.validate(data)


def count(data):
    """Keep location, function, their intersection and complete print support separate."""
    c = Counter()
    for i in range(len(data["region_order"])):
        token = data["regions"][i]
        v = token["mask"]
        if not any(v.values()):
            continue
        c["cells"] += 1
        c["known_heads"] += sum(v.values())
        c["typed"] += all(v[k] for k in TYPES)
        c["box"] += all(v[k] for k in masks.XY)
        both = all(v[k] for k in SHAPE)
        c["typed_box"] += both
        c["typed_box_print"] += both and all(v[k] for k in PRINT)
        c["complete"] += all(v.values())
        c.update("head/" + k for k, value in v.items() if value)
        if both and token["values"]["semantic_role"] in cardinality.CORE:
            c["positioned/" + token["values"]["semantic_role"]] += 1
    for name, slots in data["tables"].items():
        for t in slots:
            if t["values"]["used"] is True:
                c[name + "/active"] += 1
            if t["values"]["used"] is False:
                c[name + "/unused"] += 1
            c[name + "/starts"] += t["mask"]["x_start"]
    return c


def validate(data, boxes, cells, *, excluded, tracks, role, controls=None):
    """Verify the physical frame and the complete dependency mask on read-back."""
    excluded, tracks = set(excluded), set(tracks)
    masks.validate(data)
    cell_scope.validate(cells, data)
    check(
        data["region_order"] == _order(boxes)
        and data["conditioning"]["values"]
        == local_controls.expected(data, controls, excluded, tracks, role)
        and not any(data["page"]["mask"][k] for k in (*masks.MARGINS, "default_border_weight"))
        and excluded <= boxes.keys()
        and tracks <= data["tables"].keys(),
        "Unsupported page summary, scope or frame",
    )
    for t in tracks:
        check(all(not any(s["mask"].values()) for s in data["tables"][t]), "Reactivated table")
    for i, rid in enumerate(data["region_order"]):
        slot = data["regions"][i]
        if rid in excluded:
            check(not any(slot["mask"].values()), "Unmasked local exclusion")
        check(
            all(slot["values"][k] in (None, x) for k, x in zip(masks.XY, boxes[rid], strict=True)),
            "Wrong local geometry",
        )
    return count(data)
