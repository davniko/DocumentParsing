"""Identify the affected cells of a disputed page, without changing its disposition.

For the local evidence view alone. The field-specific proof rules in
layout_targets still apply. In particular a known function does not fill in
a disputed visual type. Errors affecting an entire page cannot be waived here.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from scripts.r38_supervision.store import check

from . import cardinality, cell_objections, masks, rejected_attributes


def modules():
    return [sys.modules[__name__], cardinality, masks]


def _claims(sem, targeted):
    claims = defaultdict(list)
    for s in sem["regions"]:
        key = s["region_id"]
        check(key not in claims, "Repeated cell assertion")
        claims[key].append(s["first"])
        if s["second"]:
            claims[key].append(s["second"])
    if targeted:
        for answer in targeted["regions"]:
            if answer["focus"]:
                key = answer["region_id"]
                check(key in claims, "Unbound crop")
                claims[key].append(answer["focus"])
    return claims


def _links(card):
    for g in card["groups"]:
        ids = set(g["first"])
        if g["second"]:
            ids.update(g["second"])
        for overlay in g["crop_overlays"]:
            ids.update(overlay)
        yield g, ids


def _core(claims, card, compound):
    limits = set()
    for role in cardinality.CORE:
        ids = {
            rid for rid, group in claims.items() if any(q["semantic_role"] == role for q in group)
        }
        if len(ids) != 1 or ids & (set(card["unknown_slots"]) | compound):
            limits.add("unresolved_core/" + role)
    return limits


def analyze(p, m, o, decision):
    """Return possible local exceptions and losses. No global condition is cleared."""
    sem = m["semantic"]
    card = o["screen"]["cardinality"]
    claims = _claims(sem, m["targeted"])
    check(
        list(claims) == [r["id"] for r in p["regions"]]
        and card == cardinality.analyze(sem, m["targeted"]),
        "Mismatched cell census",
    )
    disabled = defaultdict(set)
    limits = set()
    scoped = set()
    defects = set()
    if history := cell_objections.conflicts(o):
        if history["page_role_conflict"]:
            limits.add(cell_objections.SCOPE)
        else:
            scoped.add(cell_objections.BLOCK)
        for rid in history["blocked_regions"]:
            disabled[rid].add(cell_objections.BLOCK)
    prior, tracks = rejected_attributes.conflicts(o)
    if prior or tracks:
        check(set(prior) <= claims.keys(), "Unknown prior cell")
        scoped.add(rejected_attributes.BLOCK)
        for rid in prior:
            disabled[rid].add(rejected_attributes.BLOCK)
    for rid, group in claims.items():
        for q in group[1:]:
            occurrence = q.get("instance", q.get("relation"))
            if occurrence in {"fragment", "artifact"}:
                limits.add("instance_" + occurrence)
            elif occurrence == "compound":
                defects.add(rid)
                scoped.add("instance_compound")
                disabled[rid].add("compound")
            elif occurrence == "unresolved":
                disabled[rid].add("unresolved_instance")
    if decision:
        for direct in decision["regions"]:
            check(direct["id"] in claims, "Missing direct cell")
            if direct["basis"] == "compound":
                defects.add(direct["id"])
                scoped.add("attribute_compound")
                disabled[direct["id"]].add("compound")
            if direct["basis"] in {"extra", "fragment"}:
                limits.add("attribute_" + direct["basis"])
        if decision["missing"]:
            limits.add("attribute_missing_regions")

    if p["role"] == "F":
        limits.update(_core(claims, card, defects))
    if len(defects) > 1:
        limits.add("multiple_compounds")
    for key in defects:
        roles = {q["semantic_role"] for q in claims[key]}
        if None in roles or roles & cardinality.CORE:
            limits.add("unlocalized_or_core_compound")
        # A separate track check must also retire affected table claims.
        if roles & cardinality.ANCHORS:
            limits.add("compound_table_anchor")

    if card["unknown_slots"]:
        scoped.add("unresolved_type_cap")
    for g, ids in _links(card):
        check(ids <= claims.keys(), "Dispute outside the observation")
        if g["tier"] == "S" and g["review"] != "supported_occurrences":
            scoped.add("unresolved_semantic_repetition")
            for rid in ids:
                disabled[rid].add("unresolved_semantic_repetition")
        if g["tier"] == "T" and g["review"] != "supported_occurrences":
            for rid in ids:
                disabled[rid].add("anchor_dispute")

    for atom in sem["spans"]:
        if atom["placement_status"] == "disputed":
            for q in [atom["first"], atom["second"]]:
                if q is not None:
                    check(q["region_id"] in claims, "Unlocated placement conflict")
                    disabled[q["region_id"]].add("disputed_placement")
    if m["targeted"] and "conflicting_relation" in card["blockers"]:
        limits.add("conflicting_relation")
    return dict(
        blocked_regions=sorted(disabled),
        reasons={k: sorted(v) for k, v in disabled.items()},
        blockers=sorted(limits),
        local_only_reasons=sorted(scoped),
        disputed_roles=card["disputed_roles"],
        disputed_kinds=card["unknown_kinds"],
        unknown_slots=card["unknown_slots"],
        training_approved=False,
        reuse_approved=False,
    )


def validate(cells, data):
    """Verify erasure for all role, kind and whole-cell disputes."""
    check(
        not cells["blockers"] and cells["training_approved"] is cells["reuse_approved"] is False,
        "Cell review cannot override a page defect",
    )
    lost = set(cells["blocked_regions"])
    ids = set(data["region_order"])
    check(lost <= ids and set(cells["unknown_slots"]) <= ids, "Unbound mask target")
    for i, rid in enumerate(data["region_order"]):
        observed = data["regions"][i]["mask"]
        if rid in lost:
            check(not any(observed.values()), "Contaminated cell retained")
        if rid in cells["disputed_roles"]:
            check(not observed["semantic_role"], "Disputed role retained")
        if rid in cells["disputed_kinds"]:
            check(not observed["region_kind"], "Disputed kind retained")
