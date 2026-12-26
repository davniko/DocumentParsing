"""ML-only allocation rectangles for isolated A2 primary/distinct groups.

On a component cover, every distinct occurrence is barred from the primary
list by construction. Its primary is also erased through the peer link.
Admit a whole group only when this is the *only* reason for the erasure,
every occurrence is independently located, and none supplies evidence to
any other cell. No type, absence, title, inventory or track is restored.
"""

from __future__ import annotations

import sys

import numpy as np

from scripts.r38_supervision.store import check

from . import (
    allocation_support,
    attribute_chrome,
    attribute_tables,
    attribute_targets,
    cardinality,
    component_scope,
    defect_scope,
    distinct_groups,
    geometry_checks,
    independent_boxes,
    independent_compartments,
    masks,
    ml_boxes,
    track_scope,
    verified_columns,
)


def modules():
    return [
        sys.modules[__name__],
        defect_scope,
        track_scope,
        *distinct_groups.modules(),
        *independent_compartments.modules(),
    ]


def _groups(p, m, o, proof, frame):
    cells, tables = proof["cells"], proof["tables"]
    card = o["screen"]["cardinality"]
    groups = [
        g for g in card["groups"] if g["tier"] == "M" and g["review"] == "supported_occurrences"
    ]
    if not groups:
        return
    sem = m["semantic"]
    check(card == cardinality.analyze(sem), "Detached occurrence inventory")
    if not sem["refs"]["review_sha256"]:
        return
    owners = o["local"]["owners"]
    rows = {}
    for i, (r, q, caption) in enumerate(
        zip(p["regions"], sem["regions"], owners["captions"], strict=True)
    ):
        rid = r["id"]
        check(rid == q["region_id"] == caption["region_id"] and rid not in rows, "Moved occurrence")
        rows[rid] = i, r, q, caption
    eligible = set(proof["erased"]).difference(
        card["unknown_slots"],
        cells["unknown_slots"],
        cells["disputed_roles"],
        cells["disputed_kinds"],
        tables["blocked_regions"],
        frame.moved,
        frame.eligible,
        m["allocation"]["allocation_px"],
    )
    for t in tables["tracks"].values():
        eligible.difference_update(t["region_ids"])
    if o["alternate"] is not None:
        for name in ("changes", "held"):
            eligible.difference_update(v["region_id"] for v in o["alternate"][name])
    for g in groups:
        ids = tuple(g["first"])
        if not eligible.issuperset(ids):
            continue
        primary = next(k for k in ids if rows[k][2]["second"]["instance"] == "primary")
        for rid in ids:
            i, r, q, caption = rows[rid]
            if (
                (rid in cells["independent_primaries"]) != (rid == primary)
                or (rid in cells["blocked_regions"]) != (rid != primary)
                or cells["reasons"].get(rid, [])
                != ([] if rid == primary else ["not_confirmed_primary"])
                or any(
                    step["reasons"][rid] != [{"reason": "requested"}] for step in proof["physical"]
                )
                or q["canonical_slot"] != i
                or q["canonical_mask"] != "proposed"
                or distinct_groups.ANCILLARY.intersection(q["reasons"])
                or not distinct_groups._match(r, q, caption, g["role"], primary, ids)
                or r["orientation"] != "horizontal"
                or r["table_column_headers"]
                or r["region_kind"] in verified_columns._TABLE_KINDS
                or r["static_chrome_kind"] in attribute_tables._HEADER.values()
                or r["box_norm_canonical"] != frame.boxes[rid]
                or r["box_norm_canonical"] != o["screen"]["boxes"][rid]
            ):
                break
        else:
            yield primary, ids


def _ownership(m, owners, by_line, r, own, direct):
    rid = r["id"]
    if not own or r["ownership_confidence_mask"] != {str(j): "proposed" for j in own}:
        return False
    kinds = set()
    for n in own:
        for j in by_line[n]:
            a = owners["spans"][j]
            span = m["semantic"]["spans"][a["semantic_index"]]
            if (
                a["region_id"] != rid
                or not a["layout_supported"]
                or a["basis"] != "reread"
                or a["reasons"]
                or span["first"]["mask"] != "proposed"
                or span["reasons"]
                or not (
                    a["kind"]
                    == span["first"]["kind"]
                    == span["second"]["kind"]
                    in {"entry", "fixed"}
                )
            ):
                return False
            kinds.add(a["kind"])
    if direct is None:
        return True
    return bool(
        direct["line_ids"]
        and set(direct["line_ids"]) <= set(own)
        and {"fixed": {"fixed"}, "mixed": {"entry", "fixed"}, "entry_only": {"entry"}}.get(
            direct["basis"]
        )
        == kinds
        and direct["static_chrome_kind"] not in attribute_tables._HEADER.values()
        and not attribute_chrome._conflicts(r, direct)
    )


def analyze(p, m, o, row, data, proof, review, page, *, frame):
    """Require paired decisions and physically independent native placements."""
    if (
        not proof
        or p["role"] != "F"
        or "function" in proof
        or "maritime" in proof
        or not proof["masked_role"]
        or set(proof["erased_tracks"]) != set(masks.TABLES)
        or m["targeted"]
        or p["reader_errors"]
        or p["transport"] != "ocean"
        or p["page_index"] != 0
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
        or o["scope"]["blocks"]
        or not (p["page_role"] == o["scope"]["page_role"] == "cover_bl")
    ):
        return {}
    cells = proof["cells"]
    if (
        cells["blockers"]
        or "localized_objections" in cells
        or "later_components" in cells
        or not cells.get("page_objections")
        or set(cells["page_objections"]) - component_scope._LOCAL
    ):
        return {}
    groups = list(_groups(p, m, o, proof, frame))
    if not groups:
        return {}
    independent_compartments._bound(p, m, o, row, data, proof, review, page)
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    if blocks - {"attribute_compound"} or (review and (not decision or decision["missing"] != [])):
        return {}
    actors, links, native = track_scope._links(p, m, decision)
    banned = set().union(*actors.values())
    erased = set(proof["erased"])
    if decision:
        for table in decision["tables"].values():
            banned.update(native[n] for n in table["line_ids"])
        for c in decision["regions"]:
            rid = c["id"]
            if c["basis"] == "compound" and (
                rid not in erased or "compound" not in cells["reasons"].get(rid, ())
            ):
                return {}
            for n in c["line_ids"]:
                if native[n] != rid:
                    banned.update((native[n], rid))

    base = geometry_checks.Baseline(page, p)
    check(
        list(base.index) == data["region_order"] and frame.boxes.keys() == base.index.keys(),
        "Detached occurrence slots",
    )
    supported, contested = allocation_support._placements(m, base)
    owners = o["local"]["owners"]
    by_line = verified_columns._atoms(m, owners, page)
    unsafe = defect_scope._unsafe_lines(p, m)
    if m["comparison_derivation"] is not None:
        unsafe.update(m["comparison_derivation"]["lines"])
    candidates = {}
    for primary, ids in groups:
        for rid in ids:
            i = base.index[rid]
            expected = set(ids) - {primary} if rid == primary else {primary}
            if (
                rid in banned
                or rid in contested
                or rid not in supported
                or links[rid] - {rid} != expected
                or unsafe.intersection(base.own[i])
                or not _ownership(
                    m,
                    owners,
                    by_line,
                    base.regions[i],
                    base.own[i],
                    decision["regions"][i] if decision else None,
                )
            ):
                break
        else:
            candidates[primary] = ids
    if not candidates:
        return {}
    free, _ = independent_compartments._disconnected(
        p, m, o, row, proof, base, frame, set().union(*candidates.values())
    )
    rects = np.asarray([frame.boxes[rid] for rid in base.index])
    references = ml_boxes._compartments(m, base.extent)
    out = {}
    for primary, ids in candidates.items():
        if not free.issuperset(ids):
            continue
        events = {}
        for rid in ids:
            i = base.index[rid]
            slot = data["regions"][i]
            check(
                not any(slot["mask"].values()) and all(v is None for v in slot["values"].values()),
                "Nonempty occurrence slot",
            )
            if (
                not np.array_equal(rects[i], base.rects[i] / base.extent)
                or not independent_boxes._isolated(base, i, rects, references)
                or independent_boxes._snaps(base, i, m, o, (), erased) != []
            ):
                break
            events[rid] = dict(
                source="independent_geometry",
                reason="independent_distinct_assignment",
                coordinates=dict(zip(masks.XY, frame.boxes[rid], strict=True)),
                evidence=dict(
                    prior_veto="linked_distinct_group",
                    primary=primary,
                    members=list(ids),
                    review_call_id=row["review_call_id"],
                    region_index=i,
                    native_ids=base.own[i],
                    attribute_line_ids=decision["regions"][i]["line_ids"] if decision else None,
                ),
            )
        else:
            out.update(events)
    return out
