"""Positive type evidence for a named cell on an otherwise held ocean cover.

The original inventory objection stays in force. A literal heading is a
cross-check on two complete independent readings, never a source of a role.
Emit neither box coordinates nor evidence of absence, completeness, text,
page controls, table structure or permission to train.
"""

from collections import Counter

import numpy as np

from scripts.r38_refine import (
    allocation_support,
    anchor_roles,
    attribute_chain,
    attribute_style,
    attribute_targets,
    cardinality,
    cell_objections,
    cell_scope,
    component_scope,
    defect_scope,
    independent_boxes,
    isolated_rects,
    later_components,
    layout_targets,
    local_decision,
    local_isolation,
    local_targets,
    masks,
    ml_boxes,
    rejected_attributes,
    track_scope,
)
from scripts.r38_supervision.store import address, check, encode, sha

from .claims import Claim


def _eligible(page):
    row = page.manifest
    return (
        row["role"] == "F"
        and row["logical_index"] == 0
        and row["use"] == "bill"
        and row["split"] in ("train", "expansion")
        and row["annotation_lane"] in ("development", "known_form")
        and row["route"] == "review"
        and row["source_decision"] == "bill_measured"
        and row["review_call_id"] is not None
        and not row["annotation_holds"]
        and row["target"] is None
        and page.index["scope"] == page.local_index["scope"] == "held"
        and page.index["target"] is page.local_index["target"] is None
        and all(row[name] is False for name in isolated_rects._FORBIDDEN)
    )


def _history(o, cell, attribute):
    """Unlocated earlier omissions cannot be bounded by a later blank report."""
    history = o.get("cell_history")
    check(
        (history is not None) == (cell["binding"]["attempt"] > 1)
        and (not history or history["review_sha256"] == sha(encode(cell))),
        "Detached held-cover cell history",
    )
    if history and (history["page_role_conflict"] or history["withhold_page_role"]):
        return False
    prior = attribute_chain.attempts(attribute)[:-1] if attribute else []
    hist = o.get("attribute_history")
    check(
        (hist is not None) == bool(prior)
        and (
            not hist
            or (
                hist["review_sha256"] == sha(encode(attribute))
                and [(t["call_id"], t["response_sha256"]) for t in hist["attempts"]]
                == [(t["call_id"], t["response_sha256"]) for t in prior]
            )
        ),
        "Detached held-cover attribute history",
    )
    return not hist or all(
        t.get("missing_reports") == 0 and t["invalid_missing"] is False for t in hist["attempts"]
    )


def _duplicate_canvas(page, cells):
    """Localize the disputed core to a second, contested cargo proposal.

    Both proposed canvases stay quarantined. No claim about the second
    panel's actual function is needed to isolate an unrelated route field.
    """
    o, sem = page.observation, page.measurement["semantic"]
    role = sem["page_role"]
    if (
        "unresolved_core/cargo_canvas" not in cells.get("page_objections", ())
        or cells["blockers"]
        or page.attribute is not None
        or "disputed_core" not in o["screen"]["blocks"]
        or o["scope"]["blocks"]
        or set(o["scope"]["warnings"]) - {"lane_known_form", "packet_sequence_only"}
        or not defect_scope._UNSAFE.isdisjoint(page.manifest["warnings"])
        or role["status"] != "matched_proposal"
        or not role["first"] == role["second"] == o["scope"]["page_role"] == "cover_bl"
    ):
        return False
    unknown = set(cells["unknown_slots"])
    claims = cell_scope._claims(sem, None)
    if any(len(pair) != 2 for pair in claims.values()):
        return False
    first, second = [
        {k for k, pair in claims.items() if pair[j]["semantic_role"] == "cargo_canvas"}
        for j in (0, 1)
    ]
    disputed = {k for k in unknown if claims[k][0]["semantic_role"] in cardinality.CORE}
    return (
        len(first) == 2
        and len(second) == 1
        and second < first
        and disputed == first - second
        and first <= set(cells["blocked_regions"])
    )


def _scope(page, decision, extra):
    """Replay the original veto. Only a bounded, single defect family qualifies."""
    p, m, o = page.proposal, page.measurement, page.observation
    cells = component_scope.isolate(p, m, o, cell_scope.analyze(p, m, o, decision))
    duplicate = _duplicate_canvas(page, cells)
    if not duplicate and not defect_scope.applies(p, m, o, page.manifest, cells):
        return None
    issues, _ = layout_targets.eligibility(p, m, o)
    issues.update(page.manifest["blocks"], extra, cells["blockers"])
    trace = page.local_trace
    check(
        trace["proof"]["cells"] == cells
        and sorted(issues) == page.local_index["remaining"] == trace["remaining"]
        and trace["training_approved"] is False,
        "Changed held-cover objections",
    )
    pending = issues - local_decision._GEOMETRY - set(cells["blockers"])
    pending -= local_decision._CELL.intersection(cells["local_only_reasons"])
    if duplicate:
        pending.remove("disputed_core")
    if pending - local_decision._TABLE:
        return None
    tables = track_scope.analyze(p, m, o, attribute=page.attribute)
    if pending - set(tables["local_only_reasons"]):
        return None
    if decision and attribute_style.analyze(p, m, o, decision, page.native)["blocks"]:
        return None
    return cells, tables


def _localize(page, decision, cells):
    p, m, o = page.proposal, page.measurement, page.observation
    readings = cell_scope._claims(m["semantic"], m["targeted"])
    _, links, owners = track_scope._links(p, m, decision)
    expected = (defect_scope._VISUAL | defect_scope._LOCALIZED).intersection(cells["blockers"])
    visual = None
    if expected & defect_scope._VISUAL:
        visual = defect_scope._visual(p, o, page.native, decision, owners, readings)
        if not visual:
            return None
    defects = defect_scope._defects(readings, decision, owners, links, expected, visual=visual)
    if not defects:
        return None
    starts, veto = defects
    core = {component_scope._CORE[b] for b in cells["blockers"] if b in component_scope._CORE}
    if "page_objections" in cells:
        # The scoped component proof has already erased both disputed
        # anchors. Erase all other core fields and both alternative role
        # families too, before dependency closure.
        anchors = sorted(
            k for k, pair in readings.items() if pair[0]["semantic_role"] == "cargo_canvas"
        )
        starts["disputed_core"] = anchors
        core.update(cardinality.CORE)
        core.update(q["semantic_role"] for k in anchors for q in readings[k] if q["semantic_role"])
        veto.update(readings.keys() - set(cells["independent_primaries"]))
    for rid, pair in readings.items():
        if any(c["semantic_role"] in core for c in pair):
            veto.add(rid)
    for key in ("blocked_regions", "disputed_roles", "disputed_kinds", "unknown_slots"):
        veto.update(cells[key])
    veto.update(owners[n] for n in defect_scope._unsafe_lines(p, m))
    veto.update(rejected_attributes.centered(o))
    if history := cell_objections.conflicts(o):
        veto.update(history["withheld_fields"])
        for dispute in history["disputed_spans"]:
            veto.update(dispute[k] for k in ("first_id", "prior_id", "current_id") if dispute[k])
    return owners, starts, veto


def _named(r, q, local, j, atoms, titles, frequency, decision):
    """Require a complete, uncontested primary, a known title and a separate entry."""
    role = r["semantic_role"]
    if (
        not independent_boxes._paired(r, q, local, j)
        or q["status"] != "matched_proposal"
        or q["reasons"]
        or q["unresolved"]
        or r["table_column_headers"]
        or not r["table_columns_resolved"]
        or r["static_chrome_kind"] != "caption_only"
        or any("vector_conflict" in e for e in r["edge_details"].values())
        or not r["orientation"]
        or r["orientation"] != q["second"]["orientation"]
        or q["fields"]["orientation"] != "matched_proposal"
        or frequency[role] != 1
        or {a["kind"] for a in atoms} != {"fixed", "entry"}
    ):
        return None
    fixed = {a["native_idx"] for a in atoms if a["kind"] == "fixed"}
    entry = {a["native_idx"] for a in atoms if a["kind"] == "entry"}
    if (
        fixed != set(r["static_line_ids"])
        or entry != set(r["clerk_line_ids"])
        or {titles[n] for n in fixed} - {None} != {role}
        or (decision and not later_components._direct(r, atoms, decision["regions"][j]))
    ):
        return None
    title = next(n for n in fixed if titles[n] == role)
    return dict(title_id=title, fixed_ids=sorted(fixed), entry_ids=sorted(entry))


def _candidates(page, decision, owners, veto):
    p, m, o, native = page.proposal, page.measurement, page.observation, page.native
    base = local_isolation._bind(p, m, o, native)
    supported, contested = allocation_support._placements(m, base)
    eligible = independent_boxes._unlinked(p, m, o, decision) & supported.keys()
    eligible.difference_update(veto, contested, m["allocation"]["allocation_px"])
    lines = native["ocr_lines"]
    sem = m["semantic"]
    reader = page.cell["decisions"]
    second = {r["id"]: r for r in reader["regions"]}
    intervals = {a["native_idx"]: a["spans"] for a in reader["ownership"]}
    check(
        len(second) == len(reader["regions"]) == len(base.index)
        and second.keys() == base.index.keys()
        and len(intervals) == len(reader["ownership"]) == len(owners)
        and intervals.keys() == owners.keys()
        and reader["page_role"] == p["page_role"],
        "Detached held-cover assignments",
    )
    grouped = isolated_rects._atoms(o["local"]["owners"], sem, lines, owners)
    titles = {n: anchor_roles._TITLES.get(anchor_roles._fold(lines[n]["text"])) for n in owners}
    frequency = Counter(titles.values())
    boxes = np.asarray([o["screen"]["boxes"][rid] for rid in base.index])
    refs = ml_boxes._compartments(m, base.extent)
    candidates = {}
    for rid in sorted(eligible):
        j = base.index[rid]
        r, q = p["regions"][j], sem["regions"][j]
        atoms = [a for _, a in grouped[rid]]
        if (
            not all(
                later_components._confirmed(a, sem["spans"][a["semantic_index"]]) for a in atoms
            )
            or not np.array_equal(boxes[j], base.rects[j] / base.extent)
            or not independent_boxes._isolated(base, j, boxes, refs)
        ):
            continue
        witness = _named(r, q, o["local"], j, atoms, titles, frequency, decision)
        if witness:
            # A matching interval count alone would allow a fixed heading
            # and an entered value to trade owners in the underlying answer.
            check(
                rid == q["region_id"] == r["id"]
                and all(r[k] == q["first"][k] for k in q["first"])
                and all(second[rid][k] == value for k, value in q["second"].items())
                and set(base.own[j]) == {t["native_idx"] for t in atoms}
                and all(
                    intervals[a["native_idx"]] == [sem["spans"][a["semantic_index"]]["second"]]
                    for a in atoms
                ),
                "Unbound held-cover type",
            )
            candidates[rid] = dict(region_index=j, **witness)
    return candidates


def claims(page):
    """Yield only paired type heads for authenticated, still-held source pages."""
    if not _eligible(page):
        return
    p, m, o = page.proposal, page.measurement, page.observation
    if (
        p["page_role"] != "cover_bl"
        or p["stratum"] in {"exposed", "sparse_review"}
        or p["transport"] != "ocean"
        or p["reader_errors"]
        or m["targeted"]
        or m["comparison_derivation"] is not None
        or not o["local"]
        or (o["alternate"] and o["alternate"]["changes"])
    ):
        return
    cell, attribute = page.cell, page.attribute
    if not cell or not cell["decisions"] or cell["errors"]:
        return
    isolated_rects._bind(p, m, o, page.manifest, attribute)
    refs = m["semantic"]["refs"]
    check(
        page.key == address(refs) == address(cell["binding"]) == address(page.manifest)
        and refs["call_id"] == cell["call_id"]
        and refs["review_sha256"] == sha(encode(cell))
        and refs["proposal_sha256"] == cell["binding"]["proposal_sha256"] == p["proposal_sha256"]
        and refs["arm"] == page.manifest["annotation_lane"] == o["annotation_lane"]
        and p["split_binding"]["disposition"]
        == {"development": "development", "known_form": "boundary_review"}[refs["arm"]]
        and p["split_binding"]["training_approved"] is p["training_approved"] is False
        and cell["training_approved"] is False,
        "Unbound held-cover readings",
    )
    decision, extra, warnings = attribute_targets.decide(p, o, attribute)
    if warnings or not _history(o, cell, attribute):
        return
    scope = _scope(page, decision, extra)
    if not scope:
        return
    cells, tables = scope
    localized = _localize(page, decision, cells)
    if not localized:
        return
    owners, starts, veto = localized
    candidates = _candidates(page, decision, owners, veto)
    if not candidates:
        return
    # Remove *all* other cells and tracks before checking physical and
    # semantic dependencies. Reordering these operations could retain a
    # candidate whose alignment depended on an unconfirmed former neighbor.
    erased = o["screen"]["boxes"].keys() - candidates.keys()
    lost, tracks, _, steps = local_decision.isolate(
        p,
        m,
        o,
        page.native,
        dict(cells, blocked_regions=sorted(erased)),
        dict(tables, blocked_tracks=sorted(masks.TABLES)),
        decision,
        False,
    )
    check(veto <= erased <= lost and tracks == set(masks.TABLES), "Incomplete held-cover isolation")
    closure_sha256 = sha(encode(steps))
    for rid in sorted(candidates.keys() - lost):
        evidence = candidates[rid]
        witness = dict(
            **evidence,
            review_call_id=cell["call_id"],
            attribute_call_id=page.manifest["attribute_call_id"],
            objections=starts,
            closure_sha256=closure_sha256,
        )
        r = p["regions"][evidence["region_index"]]
        for field in local_targets.TYPES:
            yield Claim(("region", rid, field), r[field], "held_named_primary", witness)
