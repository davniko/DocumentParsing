"""A masked learning view of an audited allocation. No claims of printable text.

All source evidence is read before applying any changes. An estimated extent
cannot corroborate another head, a page condition, or an adjacent region.
"""

from __future__ import annotations

import sys

from scripts.r38_supervision.store import address, check

from . import (
    allocation_entry,
    allocation_freight_ml,
    allocation_release,
    allocation_rotation,
    allocation_style,
    allocation_support,
    independent_compartments,
    independent_distinct,
    independent_enclosures,
    independent_freight,
    independent_types,
    masks,
    ml_borders,
    ml_cargo_boxes,
    ml_columns,
    ml_font,
    ml_headings,
    ml_print,
    ml_tint,
    reader_identity,
    visible_identity,
)


def modules():
    return [
        sys.modules[__name__],
        *allocation_entry.modules(),
        *allocation_freight_ml.modules(),
        *allocation_rotation.modules(),
        *allocation_style.modules(),
        *independent_compartments.modules(),
        *independent_distinct.modules(),
        *independent_enclosures.modules(),
        *independent_freight.modules(),
        *independent_types.modules(),
        *visible_identity.modules(),
        *reader_identity.modules(),
        *ml_borders.modules(),
        *ml_cargo_boxes.modules(),
        *ml_columns.modules(),
        *ml_font.modules(),
        *ml_headings.modules(),
        *ml_print.modules(),
        *ml_tint.modules(),
        *allocation_release.modules(),
    ]


def _presence(data, drawn):
    out = {}
    for i, rid in enumerate(data["region_order"]):
        values = data["regions"][i]["values"]
        sides = {}
        for j, side in enumerate(masks.SIDES):
            w = values["border_" + side]
            if side in drawn.get(rid, {}):
                check(w is None and values[masks.XY[j]] is not None, "Conflicting binary claim")
                sides[side] = True
            else:
                sides[side] = None if w is None else w != "none"
        out[rid] = sides
    return out


def _unused():
    return masks.token(
        dict(used=False, x_start=None, **dict.fromkeys(masks.DIVIDERS, "[UNUSED]")),
        masks.COLUMN,
    )


def _isolated(out, heading):
    # A proved positive prefix ends in unknowns. Keep body_left_divider
    # masked even at k=0, where a full table would have a structural none.
    width = heading["width_px"]
    n = len(heading["groups"])
    actors = {heading["header_id"], heading["body_id"]}
    check(
        len(actors) == 2
        and actors <= set(out["region_order"])
        and all(
            not any(out["regions"][out["region_order"].index(r)]["mask"].values()) for r in actors
        )
        and not any(out["conditioning"]["mask"].values())
        and all(not any(s["mask"].values()) for g in out["tables"].values() for s in g)
        and 1 < n < masks.TRACK_COUNT
        and n == len(heading["spans_px"])
        and type(width) is int
        and width > 0,
        "Expected fully isolated heading",
    )
    cargo = out["tables"]["cargo"]
    for i in range(n):
        allocation_release._add(cargo[i], "used", True)
    allocation_release._add(cargo[0], "x_start", heading["spans_px"][0][0] / width)
    allocation_release._add(cargo[0], "hdr_left_divider", "none")
    binary = []
    for stroke in heading["strokes"]:
        i = stroke["k"]
        check(type(i) is int and 0 < i < n, "Invalid isolated divider index")
        allocation_release._add(cargo[i], "x_start", stroke["measured_px"] / width)
        weight = stroke["weight"]
        if stroke["source"] == "pdf_and_raster":
            check(weight in masks.WEIGHTS - {"none"}, "Missing heading width")
            allocation_release._add(cargo[i], "hdr_left_divider", weight)
        else:
            check(stroke["source"] == "paired_raster" and weight is None, "Unproved heading width")
            binary.append(i)
    return binary


def _columns(out, grant):
    """Keep divider topology separate from the weight target on every track."""
    binary = []
    if grant and "heading" in grant:
        check(grant.keys() == {"heading"}, "Overlapping cargo approvals")
        binary = _isolated(out, grant["heading"])
    elif grant:
        cargo = out["tables"]["cargo"]
        suffix = grant["suffix"]
        if suffix:
            first = suffix["start"]
            check(
                type(first) is int
                and 0 < first < len(cargo)
                and all(t["values"]["used"] is True for t in cargo[:first])
                and all(not any(t["mask"].values()) for t in cargo[first:]),
                "Invalid cargo suffix",
            )
            cargo[first:] = [_unused() for _ in cargo[first:]]
        for item in grant["starts"]:
            i = item["k"]
            check(
                type(i) is int and 0 < i < len(cargo) and cargo[i]["values"]["used"] is True,
                "Inactive column start",
            )
            allocation_release._add(cargo[i], "x_start", item["x_start"])
    flags = {
        table: [
            {
                k: None if t["values"][k] in (None, "[UNUSED]") else t["values"][k] != "none"
                for k in masks.DIVIDERS
            }
            for t in slots
        ]
        for table, slots in out["tables"].items()
    }
    for i in binary:
        flags["cargo"][i]["hdr_left_divider"] = True
    if grant and "heading" not in grant:
        for item in grant["drawn"]:
            i, field = item["k"], item["field"]
            check(
                type(i) is int
                and 0 < i < len(cargo)
                and field in masks.DIVIDERS
                and cargo[i]["values"]["used"] is True
                and cargo[i]["values"]["x_start"] is not None
                and flags["cargo"][i][field] is None,
                "Inactive or duplicated divider",
            )
            flags["cargo"][i][field] = True
    return flags


def project(parent, extra):
    """Apply one overlay without changing the authenticated parent, even on failure."""
    data = parent["targets"]
    # The independent comparison needs an immutable baseline even if a
    # consumer mutates a previously untouched token before checking it.
    clone = allocation_release._clone
    slots = list(map(clone, data["regions"]))
    drawn = {rid: d.copy() for rid, d in parent["drawn"].items()}
    bounds = {rid: d.copy() for rid, d in parent["bounds"].items()}
    out = dict(
        data,
        regions=slots,
        region_order=data["region_order"].copy(),
        page=clone(data["page"]),
        conditioning=clone(data["conditioning"]),
        tables={name: list(map(clone, track)) for name, track in data["tables"].items()},
    )
    index = {rid: i for i, rid in enumerate(data["region_order"])}

    def cell(rid):
        i = index[rid]
        check(any(data["regions"][i]["mask"].values()), "Erased ML region")
        return slots[i]

    if extra:
        font = extra["font"]
        if font is not None:
            field = "base_font_family"
            original = data["page"]["values"][field]
            check(
                font["evidence"]["original_value"] == original
                and (font["value"] is None) != (original is None),
                "Detached font revision",
            )
            out["page"]["values"][field] = font["value"]
            out["page"]["mask"][field] = font["value"] is not None
        typed = extra["independent_types"]
        check(typed.keys() <= extra["independent"].keys(), "Type without independent location")
        if extra["independent"]:
            separate = extra["independent"].keys()
            check(
                all(
                    separate.isdisjoint(group)
                    for group in (
                        extra["entry"],
                        extra["tint"],
                        extra["rotation"],
                        extra["boxes"],
                        extra["borders"]["drawn"],
                        extra["borders"]["absent"],
                    )
                ),
                "Independent coordinates cannot authorize related fields",
            )
        for rid, event in extra["independent"].items():
            i = index[rid]
            coords = event["coordinates"]
            check(
                not any(slots[i]["mask"].values())
                and coords.keys() == set(masks.XY)
                and event["source"] == "independent_geometry",
                "Not a separate rectangle",
            )
            # A separate, positive title and both type witnesses are required.
            values = dict.fromkeys(masks.REGION) | coords
            if rid in typed:
                check(
                    event["evidence"].get("prior_veto")
                    not in {"category_dispute", "linked_distinct_group", "dependent_freight"}
                    and event["reason"]
                    not in {
                        "independently_measured_compartment",
                        "independent_distinct_assignment",
                        "independent_freight_assignment",
                    },
                    "Cannot type a disputed compartment",
                )
                w = typed[rid]
                check(w["source"] == "paired_role_kind", "Unsupported type source")
                for k in ("semantic_role", "region_kind"):
                    check(w[k] is not None, "Incomplete independent type")
                    values[k] = w[k]
            slots[i] = masks.token(values, masks.REGION)
        for rid, event in extra["boxes"].items():
            for field, value in event["coordinates"].items():
                allocation_release._add(cell(rid), field, value)
            bounds.pop(rid, None)
        for rid, sides in extra["borders"]["drawn"].items():
            for s in sides:
                check(s not in drawn.get(rid, {}), "Duplicate line claim")
                drawn.setdefault(rid, {})[s] = True
        for rid, sides in extra["borders"]["absent"].items():
            for s in sides:
                allocation_release._add(cell(rid), "border_" + s, "none")
        for rid, event in extra["tint"].items():
            check(
                event["fill_style"] in {"light_tint", "shaded_header"}
                and rid not in extra["entry"],
                "Unsupported tint observation",
            )
            allocation_release._add(cell(rid), "fill_style", event["fill_style"])
        for rid, e in extra["entry"].items():
            slot = cell(rid)
            check(
                slot["values"]["n_static_lines_bucket"] is None
                and slot["values"]["caption_h_norm"] is None
                and slot["values"]["fill_style"] in (None, "none"),
                "Conflicting entry-only evidence",
            )
            for k in ("static_chrome_kind", "caption_placement"):
                check(e[k] == "none", "Incorrect entry-only target")
                allocation_release._add(slot, k, e[k])
        for rid, event in extra["rotation"].items():
            slot = cell(rid)
            allocation_release._add(slot, "orientation", event["orientation"])
            if "placement" in event["evidence"]:
                placement = event["evidence"]["placement"]
                check(
                    placement["source"] == "paired_stationery_and_pdf_ink"
                    and placement["value"] == "rotated_sidebar",
                    "Unconfirmed sidebar placement",
                )
                allocation_release._add(slot, "caption_placement", placement["value"])
            if event["caption_h_norm"] is not None:
                allocation_release._add(slot, "caption_h_norm", event["caption_h_norm"])
        for name, control in extra["controls"].items():
            allocation_release._add(out["conditioning"], name, control["value"])
        if extra["freight"]:
            check(
                all(not any(t["mask"].values()) for t in data["tables"]["freight"]),
                "Freight track already supervised",
            )
            allocation_release._add(out["conditioning"], "has_freight_table", False)
            out["tables"]["freight"] = [_unused() for _ in range(masks.TRACK_COUNT)]
    presence = _columns(out, extra["columns"] if extra else None)
    return dict(
        targets=masks.validate(out),
        drawn=drawn,
        bounds=bounds,
        border_present=_presence(out, drawn),
        divider_present=presence,
    )


def _controls(args, proof, frame, trace, merged):
    # A separate header can survive a disputed table. Never import any
    # page control from a grant explicitly limited to independent cells.
    if proof and ("maritime" in proof or "page_objections" in proof["cells"]):
        return {}
    controls = reader_identity.analyze(*args, controls=trace["controls"])
    if merged["conditioning"]["values"]["form_style"] is None:
        controls.update(allocation_style.analyze(*args, frame=frame))
    return controls


def evidence(s, row, m, o, proof, data, trace, parent):
    limited = proof is not None and "localized_objections" in proof["cells"]
    check(limited == ("restricted" in trace), "Detached ML restriction")
    if limited:
        return {}, dict(restricted=trace["restricted"]), None
    key = address(row)
    p = s.proposals[key]
    page = s.ev.corpus.page(key)
    frame = allocation_support.prepare(p, m, o, row, data, proof, page)
    merged = parent["targets"]
    args = (p, m, o, row, data, proof, s.attributes.get(key), page)
    controls = _controls(args, proof, frame, trace, merged)
    freight = allocation_freight_ml.analyze(*args, strict=trace["absence"], merged=merged)
    if freight["accepted"]:
        check(
            not (trace["freight"]["mask_track"] or trace["freight"]["mask_presence"]),
            "Contradictory freight review",
        )
    boxes, veto, near = ml_cargo_boxes.analyze(s, *args, frame=frame, merged=merged)
    independent = independent_enclosures.analyze(*args, frame=frame)
    types, type_veto = independent_types.analyze(*args, independent=independent)
    # A categorical objection survives even if a fully observed rectangle is separable.
    compartments = independent_compartments.analyze(*args, frame=frame)
    check(independent.keys().isdisjoint(compartments), "Duplicate independent support")
    independent.update(compartments)
    type_veto.update({rid: ["category_dispute"] for rid in compartments})
    # These groups were excluded from primary-only components by construction.
    # No member of a verified group is an independent type witness.
    separate = independent_distinct.analyze(*args, frame=frame)
    check(independent.keys().isdisjoint(separate), "Duplicate distinct assignment")
    independent.update(separate)
    type_veto.update({rid: ["linked_distinct_group"] for rid in separate})
    schedules = independent_freight.analyze(*args, frame=frame)
    check(independent.keys().isdisjoint(schedules), "Duplicate schedule location")
    independent.update(schedules)
    type_veto.update({rid: ["dependent_freight"] for rid in schedules})
    check(
        types.keys().isdisjoint(type_veto)
        and types.keys() | type_veto.keys() == independent.keys(),
        "Incomplete independent decision",
    )
    need_image = ml_borders.needs_assets(p, m, o, frame, merged, trace)
    needs_entry = allocation_entry.needs_image(*args, frame=frame)
    needs_rotation = allocation_rotation.needs_assets(*args, frame=frame)
    columns_need_image = ml_columns.needs_image(*args, frame=frame, merged=merged, trace=trace)
    image = (
        s.ev.corpus.image(key)
        if need_image or needs_entry or needs_rotation or columns_need_image
        else None
    )
    vector = None

    def source_vector():
        nonlocal vector
        if vector is None:
            vector = s.ev.vec.get(key)
        return vector

    selected = s.ev.corpus.db.selected[key]
    columns = ml_columns.analyze(
        *args,
        frame=frame,
        merged=merged,
        trace=trace,
        image=image,
        vector=source_vector,
        selected=selected,
    )
    heading = ml_headings.analyze(
        *args,
        sources=s,
        merged=merged,
        independent=independent,
        assets=lambda: (image if image is not None else s.ev.corpus.image(key), source_vector()),
    )
    if heading:
        check(columns == dict(starts=[], drawn=[], suffix=None), "Incompatible cargo overlay")
        columns = dict(heading=heading)
    font = (
        ml_font.analyze(*args, vector=source_vector(), selected=selected)
        if ml_font.needs_assets(*args)
        else None
    )
    visible = visible_identity.analyze(
        *args,
        merged=merged,
        controls=controls,
        vector=source_vector,
        selected=s.ev.corpus.db.selected[key],
    )
    check(controls.keys().isdisjoint(visible), "Competing identity grants")
    controls.update(visible)
    borders = ml_borders.analyze(
        p,
        m,
        o,
        page,
        frame=frame,
        merged=merged,
        trace=trace,
        image=image,
        vector=source_vector,
    )
    entry = allocation_entry.analyze(*args, frame=frame, image=image) if needs_entry else {}
    rotation = (
        allocation_rotation.analyze(
            *args,
            frame=frame,
            image=image,
            vector=source_vector(),
            selected=s.ev.corpus.db.selected[key],
        )
        if needs_rotation
        else {}
    )
    entry, rotation = ml_print.supplement(
        *args,
        frame=frame,
        merged=merged,
        boxes=boxes,
        independent=independent,
        entry=entry,
        rotation=rotation,
        image=image,
        vector=source_vector,
        selected=selected,
    )
    tint = ml_tint.analyze(
        *args,
        frame=frame,
        merged=merged,
        image=image,
        vector=source_vector,
        selected=selected,
        tint=trace["tint"],
    )
    extra = dict(
        tint=tint,
        font=font,
        columns=columns,
        independent=independent,
        independent_types=types,
        rotation=rotation,
        boxes=boxes,
        controls=controls,
        freight=freight["accepted"],
        borders=borders,
        entry=entry,
    )
    return (
        extra,
        dict(box_veto=veto, type_veto=type_veto, narrow_overlap=near, freight=freight),
        frame,
    )
