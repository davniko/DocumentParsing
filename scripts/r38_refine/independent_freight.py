"""An ML extent for a complete one-region freight schedule on a component cover.

All table cells are removed by component_scope. A single freight region can
still carry an independent XY observation if *all* its placement and printed
grouping evidence is positive. Multi-region header/body pairs do not qualify.
This never releases the table, its presence, a type, or a divider.
"""

from __future__ import annotations

import sys

import numpy as np

from scripts.r38_supervision.store import check, encode, sha

from . import (
    allocation_support,
    attribute_chrome,
    attribute_tables,
    attribute_targets,
    component_scope,
    defect_scope,
    geometry_checks,
    independent_boxes,
    independent_compartments,
    independent_distinct,
    masks,
    ml_boxes,
    track_scope,
    verified_columns,
)


def modules():
    return [sys.modules[__name__], *independent_distinct.modules(), *track_scope.modules()]


def _single(p, m, o, proof):
    scope = proof["tables"]
    track = scope["tracks"]["freight"]
    if (
        "freight" in scope["blocked_tracks"]
        or track["blocked"]
        or track["observation_status"] != "supported_groups"
        or track["header_geometry"] != "single_header"
        or len(track["region_ids"]) != 1
        or any(
            track[k]
            for k in (
                "attribute_conflicts",
                "observation_reasons",
                "source_reasons",
                "source_warnings",
                "repetitions",
                "diagnostics",
                "body_ids",
            )
        )
    ):
        return None
    h = verified_columns._anchor(m, p, "freight_charges")
    if (
        not h
        or h["region_kind"] != "freight_table"
        or h["static_chrome_kind"] != "freight_col_hdrs"
        or h["orientation"] != "horizontal"
        or h["mixed_line_ids"]
        or h["unresolved_line_ids"]
        or not 2 <= len(h["table_column_headers"]) <= masks.TRACK_COUNT
        or "freight" in p["pixel_audit"]["internal_header_rules"]
    ):
        return None
    rid = h["id"]
    source = o["local"]["columns"]["tables"]["freight"]
    check(
        track["region_ids"] == [rid]
        and track["measurement_sha256"] == sha(encode(source))
        and source["status"] == "supported_groups"
        and source["reasons"] == []
        and source["header_id"] == source["body_id"] == rid
        and track["header_candidates"]
        == [dict(region_id=rid, groups=h["table_column_headers"], resolved=True)],
        "Unbound single freight schedule",
    )
    track_scope._positive("freight", p, m, source)
    return h


def _direct(r, i, d, own, headers):
    item, table = d["regions"][i], d["tables"]["freight"]
    return (
        table["present"] is table["headings"] is True
        and attribute_tables._matches(r, table)
        and item["basis"] == ("mixed" if r["clerk_line_ids"] else "fixed")
        and item["static_chrome_kind"] == r["static_chrome_kind"]
        and not attribute_chrome._conflicts(r, item)
        and headers <= set(table["line_ids"]) <= own
        and headers <= set(item["line_ids"]) <= own
        and not any(
            own.intersection(t["line_ids"]) for name, t in d["tables"].items() if name != "freight"
        )
        and not any(own.intersection(c["line_ids"]) for c in d["regions"] if c["id"] != r["id"])
    )


def analyze(p, m, o, row, data, proof, review, page, *, frame):
    if (
        not proof
        or p["role"] != "F"
        or "function" in proof
        or "maritime" in proof
        or not proof["masked_role"]
        or set(proof["erased_tracks"]) != set(masks.TABLES)
        or m["targeted"]
        or m["comparison_derivation"]
        or p["reader_errors"]
        or p["transport"] != "ocean"
        or p["page_index"] != 0
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
        or o["scope"]["blocks"]
        or not (p["page_role"] == o["scope"]["page_role"] == "cover_bl")
        or p["has_freight_table"] is not True
        or proof["alternate_sha256"]
        or (proof.get("wall") and proof["wall"]["resolved"])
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
    r = _single(p, m, o, proof)
    if not r:
        return {}
    rid = r["id"]
    if (
        rid not in cells["blocked_regions"]
        or cells["reasons"][rid] != ["dependent_role"]
        or rid not in proof["erased"]
        or rid in proof["tables"]["blocked_regions"]
        or any(
            rid in cells[k]
            for k in ("disputed_roles", "disputed_kinds", "unknown_slots", "independent_primaries")
        )
        or any(step["reasons"][rid] != [{"reason": "requested"}] for step in proof["physical"])
        or rid in frame.eligible
        or rid in frame.moved
        or rid in m["allocation"]["allocation_px"]
        or (
            o["alternate"]
            and (
                o["alternate"]["changes"]
                or any(v["region_id"] == rid for v in o["alternate"]["held"])
            )
        )
        or not (frame.boxes[rid] == r["box_norm_canonical"] == o["screen"]["boxes"][rid])
    ):
        return {}
    independent_compartments._bound(p, m, o, row, data, proof, review, page)
    i = data["region_order"].index(rid)
    q = m["semantic"]["regions"][i]
    owners = o["local"]["owners"]
    if (
        q["region_id"] != rid
        or q["status"] != "matched_proposal"
        or q["reasons"]
        or q["canonical_slot"] != i
        or q["canonical_mask"] != "proposed"
        or q["first_same_role"]
        or q["second_same_role"]
        or any(
            not (q["fields"][k] == "matched_proposal" and r[k] == q["first"][k] == q["second"][k])
            for k in ("orientation", "semantic_role", "region_kind")
        )
        or owners["captions"][i].get("incoming_disputes")
    ):
        return {}
    slot = data["regions"][i]
    check(
        not any(slot["mask"].values()) and all(v is None for v in slot["values"].values()),
        "Nonempty freight component",
    )
    d, blocks, _ = attribute_targets.decide(p, o, review)
    base = geometry_checks.Baseline(page, p)
    check(base.index[rid] == i, "Misordered freight region")
    own = set(base.own[i])
    headers = {j for g in r["table_column_headers"] for j in g}
    if (
        not headers <= set(r["static_line_ids"]) <= own
        or not headers <= attribute_tables._freight_ids(p) <= own
        or blocks - {"attribute_compound"}
        or (review and (not d or d["missing"] != [] or not _direct(r, i, d, own, headers)))
        or (
            d
            and any(
                c["basis"] == "compound"
                and (
                    c["id"] not in proof["erased"]
                    or "compound" not in cells["reasons"].get(c["id"], ())
                )
                for c in d["regions"]
            )
        )
        or own.intersection(defect_scope._unsafe_lines(p, m))
    ):
        return {}
    actors, links, _ = track_scope._links(p, m, d)
    supported, contested = allocation_support._placements(m, base)
    if (
        actors["freight"] != {rid}
        or rid in actors["cargo"]
        or rid in actors["container"]
        or rid in contested
        or rid not in supported
        or links[rid] != {rid}
    ):
        return {}
    by_line = verified_columns._atoms(m, owners, page)
    if not independent_distinct._ownership(m, owners, by_line, r, own, None) or any(
        owners["spans"][j]["kind"] != ("fixed" if n in r["static_line_ids"] else "entry")
        for n in own
        for j in by_line[n]
    ):
        return {}
    free, _ = independent_compartments._disconnected(p, m, o, row, proof, base, frame, {rid})
    rects = np.asarray([frame.boxes[k] for k in base.index])
    if (
        rid not in free
        or not np.array_equal(rects[i], base.rects[i] / base.extent)
        or not independent_boxes._isolated(base, i, rects, ml_boxes._compartments(m, base.extent))
        or independent_boxes._snaps(base, i, m, o, (), set(proof["erased"])) != []
    ):
        return {}
    return {
        rid: dict(
            source="independent_geometry",
            reason="independent_freight_assignment",
            coordinates=dict(zip(masks.XY, frame.boxes[rid], strict=True)),
            evidence=dict(
                prior_veto="dependent_freight",
                review_call_id=row["review_call_id"],
                region_index=i,
                native_ids=base.own[i],
                heading_ids=sorted(headers),
                measurement_sha256=proof["tables"]["tracks"]["freight"]["measurement_sha256"],
                attribute_line_ids=d["regions"][i]["line_ids"] if d else None,
            ),
        )
    }
