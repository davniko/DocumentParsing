"""Recheck two local grants against authenticated source evidence.

The page-wide inventory objections remain in force. A separate compound
must have no physical or semantic dependency on a named request. A named
request on a held page must keep its own original allocation with every
other proposal removed. Neither result authorizes ink, absence, new page
controls or claims on the other regions.
"""

from __future__ import annotations

import numpy as np

from scripts.r38_refine import (
    allocation_support,
    attribute_targets,
    cell_scope,
    component_scope,
    defect_scope,
    independent_boxes,
    independent_enclosures,
    independent_types,
    local_isolation,
    masks,
    ml_boxes,
    track_scope,
)
from scripts.r38_supervision.store import address, check, encode, sha

from . import contract as c
from . import held, printing
from .claims import Claim
from .source import eligible

_TYPES = ("semantic_role", "region_kind")
_TYPE_RULE = "independent_compound_types"
_BOX_RULE = "isolated_named_allocation"


def _allocations(page, targets):
    """Repeat the named-cell and full closure proof before using the box."""
    check(page.ml is None and held._eligible(page), "Unbound held source")
    grants = {}
    for claim in held.claims(page):
        _, rid, field = claim.path
        pair = grants.setdefault(rid, {})
        check(field not in pair and field in _TYPES, "Duplicate or non-type held grant")
        pair[field] = claim

    p, m, o = page.proposal, page.measurement, page.observation
    order = targets["region_order"]
    check(
        grants.keys() == set(order)
        and order == [r["id"] for r in p["regions"] if r["id"] in grants],
        "Changed named-cell inventory",
    )
    base = local_isolation._bind(p, m, o, page.native)
    boxes = o["screen"]["boxes"]
    rects = np.asarray([boxes[rid] for rid in base.index])
    references = ml_boxes._compartments(m, base.extent)
    erased = base.index.keys() - grants.keys()
    for rid, token in zip(order, targets["regions"], strict=True):
        pair = grants[rid]
        j = base.index[rid]
        r = p["regions"][j]
        check(
            pair.keys() == c.TYPES
            and all(pair[k].value == token["values"][k] == r[k] for k in _TYPES)
            and pair[_TYPES[0]].witness == pair[_TYPES[1]].witness,
            "Unconfirmed held types",
        )
        w = pair["semantic_role"].witness
        native = sorted(w["fixed_ids"] + w["entry_ids"])
        check(
            w["region_index"] == j
            and native == base.own[j]
            and w["title_id"] in w["fixed_ids"]
            and w["entry_ids"],
            "Unbound held ownership",
        )
        if (
            rid in m["allocation"]["allocation_px"]
            or not np.array_equal(rects[j], base.rects[j] / base.extent)
            or boxes[rid] != r["box_norm_canonical"]
            or set(native).intersection(p["diagnostics"]["conflicting_native_ids"])
            or not independent_boxes._isolated(base, j, rects, references)
        ):
            continue
        # A survivor may not borrow a wall from another admitted region.
        together = independent_boxes._snaps(base, j, m, o, [], erased)
        solo = independent_boxes._snaps(base, j, m, o, [], base.index.keys() - {rid})
        if together is None or solo is None:
            continue
        coords = dict(zip(masks.XY, boxes[rid], strict=True))
        witness = dict(
            region_index=j,
            review_call_id=w["review_call_id"],
            attribute_call_id=w["attribute_call_id"],
            native_ids=native,
            title_id=w["title_id"],
            entry_ids=w["entry_ids"],
            closure_sha256=w["closure_sha256"],
            snapped_sides=together,
            solo_snapped_sides=solo,
            coordinates=coords,
        )
        for field, value in coords.items():
            yield Claim(("region", rid, field), value, _BOX_RULE, witness)


def _first_reads(page):
    """The exception covers one named compound defect, never a repair."""
    p, m, o = page.proposal, page.measurement, page.observation
    cell, attr = page.cell, page.attribute
    if (
        not cell
        or not attr
        or cell["errors"]
        or attr["errors"]
        or not cell["decisions"]
        or not attr["decisions"]
        or cell["binding"]["attempt"] != 1
        or attr["binding"]["attempt"] != 1
        or m["targeted"]
        or o["scope"]["blocks"]
        or p["page_role"] != "cover_bl"
        or o["scope"]["page_role"] != "cover_bl"
        or p["transport"] != "ocean"
        or p["reader_errors"]
        or not defect_scope._UNSAFE.isdisjoint(page.manifest["warnings"])
        or not held._history(o, cell, attr)
    ):
        return None
    d, blocks, warnings = attribute_targets.decide(p, o, attr)
    if blocks != {"attribute_compound"} or warnings or d["missing"] != []:
        return None
    refs = m["semantic"]["refs"]
    check(
        address(refs) == page.key == address(cell["binding"])
        and all(
            a["training_approved"] is False and a["previous_attempt"] is None for a in (cell, attr)
        )
        and refs["call_id"] == cell["call_id"] == page.manifest["review_call_id"]
        and refs["review_sha256"] == sha(encode(cell))
        and refs["proposal_sha256"] == cell["binding"]["proposal_sha256"] == p["proposal_sha256"]
        and attr["call_id"] == page.manifest["attribute_call_id"]
        and cell["decisions"]["page_role"] == p["page_role"],
        "Detached local reviews",
    )
    return d


def _separate(page, decision, candidates):
    """Supplement V1 graph closure with a geometric and role countercheck."""
    p, m, o = page.proposal, page.measurement, page.observation
    claims = cell_scope._claims(m["semantic"], m["targeted"])
    defects = {r["id"] for r in decision["regions"] if r["basis"] == "compound"}
    defects.update(
        k
        for k, pair in claims.items()
        if any(q.get("instance") in {"compound", "fragment", "artifact"} for q in pair)
    )
    roles = {a["semantic_role"] for k in defects for a in claims[k]}
    _, _, owners = track_scope._links(p, m, decision)
    hulls = defect_scope._envelopes(p, o, page.native, owners)
    affected = printing._objections(page)
    _, uncertain = printing._assignments(m["semantic"], o["local"]["owners"], affected)
    affected.update(uncertain, o["screen"]["cardinality"]["unresolved_instances"])
    for j, r in enumerate(p["regions"]):
        rid = r["id"]
        if rid not in candidates or rid in affected or r["semantic_role"] in roles:
            continue
        q = m["semantic"]["regions"][j]
        ar = decision["regions"][j]
        native = sorted(map(int, r["ownership_confidence_mask"]))
        if (
            q["status"] != "matched_proposal"
            or q["unresolved"]
            or q["reasons"]
            or not r["clerk_line_ids"]
            or ar["basis"] != "mixed"
            or sorted(ar["line_ids"]) != native
            or any(
                set(a["line_ids"]).intersection(native)
                for a in decision["regions"]
                if a["id"] != rid
            )
        ):
            continue
        x, y, u, v = hulls[rid]
        if any(
            min(u, b[2]) > max(x, b[0]) and min(v, b[3]) > max(y, b[1])
            for b in (hulls[k] for k in defects)
        ):
            continue
        yield j, rid, sorted(defects)


def _types(page, targets, candidates):
    decision = _first_reads(page)
    if decision is None:
        return
    p, m, o = page.proposal, page.measurement, page.observation
    proof, data = page.local_trace["proof"], page.local["targets"]
    cells = component_scope.isolate(p, m, o, cell_scope.analyze(p, m, o, decision))
    if not cells.get("page_objections") or cells["blockers"]:
        return
    check(
        proof["cells"]["independent_primaries"] == cells["independent_primaries"]
        and not proof["cells"]["blockers"]
        and page.ml["targets"]["region_order"] == targets["region_order"],
        "Changed local component",
    )
    candidates &= set(cells["independent_primaries"]) - set(proof["cells"]["blocked_regions"])
    selected = list(_separate(page, decision, candidates))
    if not selected:
        return

    # Recompute the full physical exclusion graph, then the type audit.
    # A missing report, title ambiguity, compound touching this request or
    # any other type objection must survive. No input is changed to force
    # the parent audit to return a positive result.
    args = p, m, o, page.manifest, data, proof, page.attribute, page.native
    frame = allocation_support.prepare(p, m, o, page.manifest, data, proof, page.native)
    events = independent_enclosures.analyze(*args, frame=frame)
    accepted, veto = independent_types.analyze(*args, independent=events)
    trace = page.ml_trace
    check(
        not accepted
        and all(trace["diagnostics"]["type_veto"].get(k) == v for k, v in veto.items()),
        "Detached type audit",
    )
    slots = {key: i for i, key in enumerate(targets["region_order"])}
    for j, rid, defects in selected:
        check(veto.get(rid) == ["attribute_inventory"], "Wrong independent type objection")
        event = events[rid]
        check(
            encode(event) == encode(trace["observations"]["independent"][rid])
            and event["source"] == "independent_geometry"
            and event["reason"] == "independent_enclosure_after_physical_veto",
            "Detached independent enclosure",
        )
        evidence = event["evidence"]
        enclosure = evidence["enclosure"]
        r = p["regions"][j]
        q = m["semantic"]["regions"][j]
        old = independent_types._prior(j, r, q, o, page.manifest)
        native = sorted(r["static_line_ids"] + r["clerk_line_ids"])
        pos = slots[rid]
        source = masks._require(page.ml["targets"]["regions"][pos], masks.REGION)
        issued = {k: v for k, v in source.items() if v is not None}
        check(
            enclosure["method"] == "separate_compound"
            and enclosure["compounds"]
            and set(enclosure["compounds"]) <= set(defects)
            and rid not in enclosure["excluded"]
            and native == evidence["native_ids"] == sorted(enclosure["cited"])
            and len(r["static_line_ids"]) == 1
            and all(old[k] == r[k] == q["second"][k] for k in _TYPES)
            and issued == event["coordinates"]
            and all(targets["regions"][pos]["values"][k] == issued[k] for k in masks.XY),
            "Detached compound or typed region",
        )
        witness = dict(
            region_index=j,
            review_call_id=page.cell["call_id"],
            attribute_call_id=page.attribute["call_id"],
            native_ids=native,
            title_id=r["static_line_ids"][0],
            entry_ids=sorted(r["clerk_line_ids"]),
            enclosure_sha256=sha(encode(event)),
            compounds=enclosure["compounds"],
            separated_from=defects,
            prior_veto=evidence["prior_veto"],
        )
        for field in _TYPES:
            yield Claim(("region", rid, field), old[field], _TYPE_RULE, witness)


def _apply(targets, scope, claims):
    """Validate all updates before replacing any target token."""
    groups = {}
    changes = []
    for claim in claims:
        _, rid, field = claim.path
        group = groups.setdefault(rid, {})
        check(field not in group and claim.value is not None, "Duplicate or empty recovery")
        group[field] = claim.value
        changes.append(
            dict(
                path=claim.path,
                before=None,
                after=claim.value,
                provider="local_recovery",
                rule=claim.rule,
                witness=claim.witness,
            )
        )
    if not groups:
        return scope, []
    c.validate(targets, scope)
    regions = targets["regions"].copy()
    check(groups.keys() <= set(targets["region_order"]), "Foreign recovery region")
    for j, rid in enumerate(targets["region_order"]):
        if rid not in groups:
            continue
        additions = groups[rid]
        old = regions[j]["values"]
        known = {k for k, v in old.items() if v is not None}
        if scope == "types_only":
            check(
                additions.keys() == set(masks.XY) and known - c.DERIVED == c.TYPES,
                "Incomplete allocation",
            )
        else:
            check(
                additions.keys() == c.TYPES and known == set(masks.XY),
                "Recovery needs a geometry-only region",
            )
        values = old | additions
        for child, parent, lookup in c.FAMILIES:
            if child in additions:
                values[parent] = lookup.get(values[child])
        regions[j] = masks.token(values, c.REGION)
    updated = "allocations" if scope == "types_only" else scope
    c.validate(dict(targets, regions=regions), updated)
    targets["regions"] = regions
    return updated, changes


def recover(page, targets, scope):
    """Apply local evidence to a fresh packed projection. Return scope and change log."""
    check(scope in {"conditional", "localized", "types_only"}, "Wrong recovery input scope")
    if page.manifest["role"] != "F" or scope == "localized":
        return scope, []
    if scope == "types_only":
        return _apply(targets, scope, _allocations(page, targets))
    check(page.ml is not None, "Missing conditional parent")
    diag = page.ml_trace["diagnostics"]
    check("restricted" not in diag, "Localized recovery forbidden")
    candidates = {
        rid for rid, issues in diag["type_veto"].items() if issues == ["attribute_inventory"]
    }
    if not candidates:
        return scope, []
    check(
        eligible(page.manifest)
        and address(page.manifest) == page.key
        and page.index["scope"] == page.local_index["scope"] == "local"
        and page.ml["field_supervision_approved"] is True
        and all(page.ml[k] is False for k in c.DENIED)
        and page.ml["scope_sha256"] == page.index["trace"]["sha256"]
        and page.ml["proposal_sha256"] == page.manifest["proposal_sha256"],
        "Wrong independent parent",
    )
    return _apply(targets, scope, _types(page, targets, candidates))
