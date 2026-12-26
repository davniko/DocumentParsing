"""Quarantine a V7 table and its sources for conditional local observation.

The caller supplies authenticated audit/observation inputs and validates every
other local head and eligibility restriction separately. This module never
authorizes a page, reassigns a cell, splits a line or chooses among readers.
The original inventory, every proposed heading group (including overflow)
and every structural objection survive in private evidence. The wire view
retains the original ordering and has no labels at withheld positions.
"""

from __future__ import annotations

import sys
from copy import deepcopy
from itertools import pairwise

from scripts.r38_supervision import pixels
from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    attribute_tables,
    attribute_targets,
    cardinality,
    cell_objections,
    layout_targets,
    masks,
    rejected_attributes,
    screen,
    secondary_cells,
    verified_columns,
    verified_rules,
)

_ROLES = pixels._TABLES
_BY_ROLE = {role: n for n, pair in _ROLES.items() for role in pair if role}
_PRIMARY = frozenset({"multiple_table_anchors", "column_overflow", "cargo_structure_unresolved"})
_OVERFLOW = {n: "attribute_" + n + "_overflow" for n in masks.TABLES}
_PROTOCOL = "r38_conditional_track_scope_v1"
check(
    _BY_ROLE.keys() == cardinality.ANCHORS and _ROLES.keys() == set(masks.TABLES),
    "Unrecognized V7 table inventory",
)


def modules():
    return [
        sys.modules[__name__],
        attribute_tables,
        attribute_targets,
        cardinality,
        layout_targets,
        masks,
        pixels,
        screen,
        secondary_cells,
        verified_columns,
        verified_rules,
    ]


def _bind(p, m, o):
    b = p["split_binding"]
    gate = o["screen"]
    lane = m["annotation_lane"]
    check(
        not p["reader_errors"]
        and p["regions"]
        and o["local"]
        and m["semantic"]
        and address(m)
        == address(o)
        == address(gate)
        == address(b)
        == address(p["native_ref"])
        == (p["source_sha256"], p["source_page_index"])
        and m["logical_index"] == o["logical_index"] == p["page_index"]
        and m["pdf_id"] == o["pdf_id"] == p["pdf_id"]
        and verified_rules._LANES[b["disposition"]]
        == lane
        == o["annotation_lane"]
        == o["scope"]["annotation_lane"]
        == gate["annotation_lane"]
        and b["use"] == p["use"] == "bill"
        and b["split"] == p["split"] in ("train", "expansion")
        and b["role"] == gate["role"] == p["role"] in ("F", "R", "L")
        and p["raster_only"] is False
        and all(r["training_approved"] is False for r in (p, b, m, o, gate, o["scope"]))
        and o["scope"]["reuse_approved"] is o["reuse_approved"] is False,
        "Detached or restricted track source",
    )
    semantic = m["semantic"]
    refs = semantic["refs"]
    local = o["local"]
    digest = p["proposal_sha256"]
    check(
        digest == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"}))
        and address(refs) == address(m)
        and refs["arm"] == lane
        and refs["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and all(refs[f] == b[f] for f in ("split", "split_group_id", "isolation_group_id"))
        and all(b[f] == gate[f] for f in ("split_group_id", "isolation_group_id"))
        and all(
            q["proposal_sha256"] == digest
            for q in (m, refs, o, gate, local["columns"], local["controls"])
        )
        and all(
            q["training_approved"] is q["reuse_approved"] is False
            for q in (semantic, local["columns"], local["controls"])
        )
        and all(
            r["id"] == s["region_id"] and all(r[k] == v for k, v in s["first"].items())
            for r, s in zip(p["regions"], semantic["regions"], strict=True)
        )
        and cardinality.analyze(semantic, m["targeted"]) == gate["cardinality"]
        and set(gate["cardinality"]["blockers"]) <= set(gate["blocks"]),
        "Detached reader or table observations",
    )
    boxes, defects = screen.geometry(p, m["allocation"])
    check(
        boxes == gate["boxes"]
        and defects <= set(gate["blocks"])
        and local["columns"]["tables"].keys() == set(masks.TABLES)
        and p["pixel_audit"]["internal_header_rules"].keys() <= set(masks.TABLES),
        "Detached physical or table inventory",
    )
    return boxes


def _links(p, m, decision):
    """Keep both ends of a disputed placement, including the opposite reader's cell."""
    cells = {r["id"]: r for r in p["regions"]}
    roles = {rid: {r["semantic_role"]} for rid, r in cells.items()}
    neighbors = {rid: set() for rid in cells}
    owners = {}

    def link(a, b):
        check(a in cells and b in cells, "Unknown linked cell")
        neighbors[a].add(b)
        neighbors[b].add(a)

    for rid, r in cells.items():
        for kind in ("static", "clerk", "mixed", "unresolved"):
            for i in r[kind + "_line_ids"]:
                check(
                    type(i) is int and i >= 0 and i not in owners, "Duplicate or invalid native ID"
                )
                owners[i] = rid
        groups = r["table_column_headers"]
        ids = [i for g in groups for i in g]
        check(
            (not groups or r["semantic_role"] in cardinality.TABLE_ROLES)
            and all(groups)
            and len(ids) == len(set(ids))
            and all(type(i) is int and owners.get(i) == rid for i in ids),
            "Detached native header groups",
        )
    check(
        len(owners) == p["diagnostics"]["nonblank_count"]
        and owners.keys() == {s["native_idx"] for s in m["semantic"]["spans"]},
        "Incomplete native lines",
    )
    for report, reading in ((m["semantic"], "second"), (m["targeted"], "focus")):
        if not report:
            continue
        for q in report["regions"]:
            rid, other = q["region_id"], q[reading]
            if other:
                roles[rid].add(other["semantic_role"])
                if other["peer"] is not None:
                    link(rid, other["peer"])
        for q in report["spans"]:
            origin = owners[q["native_idx"]]
            check(q["first"]["region_id"] == origin, "Detached original line placement")
            other = q[reading]
            if other and other["region_id"] is not None:
                link(origin, other["region_id"])

    actors = {name: set() for name in masks.TABLES}
    for rid, labels in roles.items():
        for role in labels & cardinality.ANCHORS:
            actors[_BY_ROLE[role]].add(rid)
    if decision:
        for name, t in decision["tables"].items():
            if t["region_id"] is not None:
                check(t["region_id"] in cells, "Unknown attribute anchor")
                actors[name].add(t["region_id"])
            for group in t["groups"] or ():
                actors[name].update(owners[i] for i in group)
    return actors, neighbors, owners


def _description(headers, boxes):
    """Describe proposed positions only. Distinct axes do not certify a second table."""
    if len(headers) < 2:
        return "single_header" if headers else "no_header"
    rects = sorted((boxes[r["id"]] for r in headers), key=lambda b: b[1])
    if max(b[0] for b in rects) < min(b[2] for b in rects) and all(
        a[3] <= b[1] for a, b in pairwise(rects)
    ):
        if all(len(r["table_column_headers"]) > 1 for r in headers):
            return "stacked_grouped_headers"
        return "stacked_candidates"
    return "multiple_candidates"


def _positive(name, p, m, source):
    """Rebind each used slot to its physical proposals, including the complete grouping."""
    header, body = _ROLES[name]
    h = verified_columns._anchor(m, p, header)
    b = verified_columns._anchor(m, p, body) if body else h
    used = [s for s in source["slots"] if s["used"] is True]
    cols = p[name + "_columns"]
    check(
        h
        and h["id"] == source["header_id"]
        and (b["id"] if b else None) == source["body_id"]
        and h["table_columns_resolved"]
        and cols
        and len(cols) == len(used)
        and [s["native_ids"] for s in used] == h["table_column_headers"]
        and all(
            s["k"] == c["k"]
            and all(s[k] is None or s[k] == c[k] for k in ("x_start", *masks.DIVIDERS))
            for s, c in zip(used, cols, strict=True)
        ),
        "Unbound neighboring column measurement",
    )


def _track(name, p, o, decision, actors, boxes, projected):
    header, body = _ROLES[name]
    headers = [r for r in p["regions"] if r["semantic_role"] == header]
    bodies = [r for r in p["regions"] if body and r["semantic_role"] == body]
    source = o["local"]["columns"]["tables"][name]
    check(
        source["source_slots"] == p["masks"][name + "_columns"]
        and all(source[k] is None or source[k] in actors for k in ("header_id", "body_id")),
        "Detached track or table anchor",
    )
    repeats = [
        g
        for g in o["screen"]["cardinality"]["groups"]
        if g["tier"] == "T" and g["role"] in (header, body)
    ]
    blocks, evidence, warnings = set(), set(), set()
    if repeats:
        blocks.add("multiple_table_anchors")
        evidence.update("repeated_" + g["role"] for g in repeats)
    if any(len(r["table_column_headers"]) > masks.TRACK_COUNT for r in headers):
        blocks.add("column_overflow")
    unresolved = p[name + "_columns"] is None
    check(unresolved == (source["status"] == "unresolved"), "Inconsistent source table status")
    if unresolved:
        if name == "cargo":
            blocks.add("cargo_structure_unresolved")
        else:
            # The screen treats unresolved optional tracks as warnings. A
            # defect on a different table cannot make these anchors usable.
            warnings.add("unknown_" + name + "_columns")
        if any(not r["table_columns_resolved"] for r in headers):
            evidence.add("reader_unresolved_grouping")
        if any(not r["table_column_headers"] for r in headers):
            evidence.add("header_without_groups")
        if name in p["pixel_audit"]["internal_header_rules"]:
            evidence.add("internal_header_rule_alarm")
        if not (blocks or evidence):
            evidence.add("unresolved_source_table")
    conflicts = []
    review = None
    if decision:
        t = decision["tables"][name]
        if len(t["groups"] or ()) > masks.TRACK_COUNT:
            blocks.add(_OVERFLOW[name])
        conflicts = attribute_tables._conflicts(
            p,
            name,
            headers,
            bodies,
            decision["tables"],
            {r["id"]: r for r in decision["regions"]},
            source,
        )
        review = dict(region_id=t["region_id"], groups=deepcopy(t["groups"]), present=t["present"])
    check(not (blocks or warnings) or actors, "No physical cells behind a table restriction")
    return dict(
        source_reasons=sorted(blocks),
        source_warnings=sorted(warnings),
        diagnostics=sorted(evidence),
        header_geometry=_description(headers, boxes),
        header_candidates=[
            dict(
                region_id=r["id"],
                groups=[list(group) for group in r["table_column_headers"]],
                resolved=r["table_columns_resolved"],
            )
            for r in headers
        ],
        body_ids=[r["id"] for r in bodies],
        region_ids=sorted(actors),
        repetitions=deepcopy(repeats),
        attribute=review,
        attribute_conflicts=conflicts,
        observation_status=source["status"],
        observation_reasons=list(source["reasons"]),
        measured_fields=sum(sum(t["mask"].values()) for t in projected),
        measurement_sha256=sha(encode(source)),
    )


def _closure(tracks, actors, neighbors, owners, decision):
    """Mask entire connected tracks, never a preferred occurrence or a seven-column prefix."""
    direct = {
        n
        for n, t in tracks.items()
        if t["source_reasons"] or t["source_warnings"] or t["attribute_conflicts"]
    }
    held = direct.copy()
    regions = set()
    while True:
        size = len(held), len(regions)
        for name in held:
            regions.update(actors[name])
        for rid in list(regions):
            regions.update(neighbors[rid])
        for name, ids in actors.items():
            if not regions.isdisjoint(ids) or (
                decision and any(owners[i] in regions for i in decision["tables"][name]["line_ids"])
            ):
                held.add(name)
        if size == (len(held), len(regions)):
            break
    for name, t in tracks.items():
        t["blocked"] = name in held
        if t["blocked"] and name not in direct:
            t["diagnostics"].append("dependent_on_quarantined_anchor")
    return held, regions


def _controls(p, o, decision, held, ids):
    # Page margins and the border vote depend on all cells. The PDF font vote
    # counts native characters independently of role and table assignments.
    hidden = {"form_style"}
    evidence = o["local"]["controls"]["evidence"]
    if "freight" in held:
        hidden.add("has_freight_table")
    for name in masks.CONDITION:
        claim = p["reader_evidence"][name]
        if claim and not ids.isdisjoint(claim["line_ids"]):
            hidden.add(name)
    if not ids.isdisjoint(evidence["page_role"]["local_ids"]):
        hidden.add("page_role")
    if not ids.isdisjoint(evidence["doc_type"]["line_ids"]):
        hidden.add("doc_type")
    if decision:
        if not ids.isdisjoint(decision["doc_ids"]):
            hidden.add("doc_type")
        if not ids.isdisjoint(decision["carrier_ids"]):
            hidden.add("carrier_tier")
    if "carrier_tier" in hidden:
        hidden.add("doc_type")
    return sorted(hidden)


def analyze(p, m, o, *, attribute=None):
    """Compute a private restriction. All unrelated blockers remain the caller's responsibility."""
    boxes = _bind(p, m, o)
    decision, extra, warnings = attribute_targets.decide(p, o, attribute)
    if attribute is not None:
        check(attribute["binding"]["task"] == "attribute_review", "Wrong review task")
    actors, neighbors, owners = _links(p, m, decision)
    projected = layout_targets.project_tables(o)
    tracks = {n: _track(n, p, o, decision, actors[n], boxes, projected[n]) for n in masks.TABLES}
    for name in rejected_attributes.conflicts(o)[1]:
        tracks[name]["attribute_conflicts"].append(rejected_attributes.BLOCK)
    if history := cell_objections.conflicts(o):
        for name in history["blocked_tracks"]:
            tracks[name]["attribute_conflicts"].append(cell_objections.BLOCK)
    scoped = {v for t in tracks.values() for v in t["source_reasons"]}
    optional = {v for t in tracks.values() for v in t["source_warnings"]}
    issues, _ = layout_targets.eligibility(p, m, o)
    check(
        scoped == (set(o["screen"]["blocks"]) & _PRIMARY) | (extra & set(_OVERFLOW.values()))
        and optional
        == set(o["screen"]["warnings"]) & {"unknown_container_columns", "unknown_freight_columns"}
        and scoped <= issues | extra,
        "Unexplained or missing table restriction",
    )
    held, regions = _closure(tracks, actors, neighbors, owners, decision)
    for name in masks.TABLES:
        source = o["local"]["columns"]["tables"][name]
        if name not in held and source["status"] == "supported_groups":
            _positive(name, p, m, source)
    ids = {i for i, rid in owners.items() if rid in regions}
    order = sorted(boxes, key=lambda i: (boxes[i][1], boxes[i][0], boxes[i][3], boxes[i][2], i))
    result = dict(
        protocol=_PROTOCOL,
        sha256=m["sha256"],
        page_index=m["page_index"],
        annotation_lane=m["annotation_lane"],
        proposal_sha256=p["proposal_sha256"],
        attribute_sha256=sha(encode(attribute)) if attribute is not None else None,
        attribute_warnings=sorted(warnings),
        tracks=tracks,
        region_order=order,
        blocked_tracks=sorted(held),
        blocked_regions=sorted(regions),
        local_only_reasons=sorted(scoped),
        blockers=sorted((issues | extra) - scoped),
        withheld_conditioning=_controls(p, o, decision, held, ids) if held else [],
        withheld_page=["default_border_weight", *masks.MARGINS] if held else [],
        training_approved=False,
        reuse_approved=False,
        joint_approved=False,
    )
    return dict(result, scope_sha256=sha(encode(result)))


def _guard(scope, data):
    masks.validate(data)
    check(
        scope["protocol"] == _PROTOCOL
        and scope["annotation_lane"] in {"development", "known_form"}
        and scope["training_approved"]
        is scope["reuse_approved"]
        is scope["joint_approved"]
        is False
        and scope["scope_sha256"]
        == sha(encode({k: v for k, v in scope.items() if k != "scope_sha256"}))
        and data["region_order"] == scope["region_order"],
        "Unbound or restricted local table payload",
    )


def mask(scope, data):
    """Return a separate local payload, with exactly the original region ordering."""
    _guard(scope, data)
    result = deepcopy(data)
    for i, rid in enumerate(data["region_order"]):
        if rid in scope["blocked_regions"]:
            result["regions"][i] = masks.token(dict.fromkeys(masks.REGION), masks.REGION)
    for n in scope["blocked_tracks"]:
        result["tables"][n] = [
            masks.token(dict.fromkeys(masks.COLUMN), masks.COLUMN) for _ in range(masks.TRACK_COUNT)
        ]
    for name, fields in (
        ("page", scope["withheld_page"]),
        ("conditioning", scope["withheld_conditioning"]),
    ):
        for key in fields:
            result[name]["values"][key] = None
            result[name]["mask"][key] = False
    return masks.validate(result)


def validate(p, m, o, scope, data, *, attribute=None, secondary=None):
    """Recompute all exclusions. Only original, independently measured tracks may survive.

    This guard permits further masking. It does not certify the other heads,
    unmask attribute-only measurements, or resolve any outstanding blocker.
    """
    _guard(scope, data)
    check(scope == analyze(p, m, o, attribute=attribute), "Changed table scope")
    independent = secondary_cells.validate(p, m, o, scope, data, attribute, secondary)
    for name, fields in (
        ("page", scope["withheld_page"]),
        ("conditioning", scope["withheld_conditioning"]),
    ):
        check(not any(data[name]["mask"][k] for k in fields), "Active dependent control")
    for i, rid in enumerate(data["region_order"]):
        slot = data["regions"][i]
        if rid in independent:
            continue
        if rid in scope["blocked_regions"]:
            check(not any(slot["mask"].values()), "Active quarantined region")
        check(
            _BY_ROLE.get(slot["values"]["semantic_role"]) not in scope["blocked_tracks"],
            "Reassigned quarantined table",
        )
    projected = layout_targets.project_tables(o)
    for name, slots in data["tables"].items():
        if name in scope["blocked_tracks"]:
            check(not any(any(s["mask"].values()) for s in slots), "Active quarantined column")
            continue
        check(
            all(
                v is None or v == original["values"][key]
                for s, original in zip(slots, projected[name], strict=True)
                for key, v in s["values"].items()
            ),
            "Unverified neighboring table claim",
        )
