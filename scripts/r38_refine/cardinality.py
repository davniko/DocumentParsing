"""Evaluate roles and instance relationships under the versioned R38 addendum.

Cardinality describes what can be represented. It says nothing about whether
the reader gave this particular box the right label. Preserve those questions
separately. Never delete or combine a region to satisfy a multiplicity check.
"""

from collections import Counter, defaultdict

from scripts.r38_supervision.reader_schema import (
    CARGO_ROLES,
    REPEATABLE,
    SEMANTIC_ROLES,
    TABLE_ROLES,
)
from scripts.r38_supervision.store import check

ADDED = frozenset(
    {
        "freight_payable",
        "signature",
        "bl_number",
        "brand_logo",
        "freight_totals",
        "document_title",
        "movement_or_service_type",
    }
)
MULTIPLE = REPEATABLE | ADDED
ANCHORS = TABLE_ROLES | CARGO_ROLES
SINGLE = frozenset(SEMANTIC_ROLES) - MULTIPLE - ANCHORS
CORE = frozenset({"shipper", "consignee", "cargo_canvas"})
DEFECT = frozenset({"compound", "artifact", "fragment"})
TIERS = {
    name: tier for tier, roles in (("M", MULTIPLE), ("T", ANCHORS), ("S", SINGLE)) for name in roles
}
check(
    len(MULTIPLE) == 13
    and len(ANCHORS) == 5
    and len(SINGLE) == 32
    and TIERS.keys() == set(SEMANTIC_ROLES),
    "Unsupported R38 role inventory",
)


def _members(records):
    roles = defaultdict(list)
    for k, r in records.items():
        name = r["semantic_role"]
        if name is not None:
            check(name in TIERS, "Invalid role")
            roles[name].append(k)
    return roles


def _instance(ids, after):
    """Check that the entire proposed group survives, including incoming cells."""
    primary = [k for k in ids if after[k]["instance"] == "primary"]
    linked = len(primary) == 1 and all(
        after[k]["peer"] is None
        if k == primary[0]
        else after[k]["peer"] == primary[0] and after[k]["instance"] in {"repeat", "distinct"}
        for k in ids
    )
    return linked


def analyze(semantic, crop=None):
    rows = semantic["regions"]
    first = {r["region_id"]: r["first"] for r in rows}
    after = {r["region_id"]: r["second"] for r in rows if r["second"]}
    check(
        bool(first) and len(first) == len(rows) and (not after or after.keys() == first.keys()),
        "Partial role reading",
    )
    original, revised = _members(first), _members(after)
    blocks = set()
    stats = Counter()
    disputed = set()
    unresolved = set()
    uncertain_kind = set()
    changes = []
    for k, r in after.items():
        if r["instance"] in DEFECT:
            blocks.add("instance_" + r["instance"])
        if r["instance"] == "unresolved":
            unresolved.add(k)
        if r["semantic_role"] != first[k]["semantic_role"]:
            disputed.add(k)
        if r["region_kind"] != first[k]["region_kind"]:
            uncertain_kind.add(k)
    local = {}
    for r in crop["regions"] if crop else ():
        key = r["region_id"]
        if r["focus"] and r["focus"]["semantic_role"] is not None:
            local[key] = r["focus"]
        if r["semantic_role"]["status"] in {"disputed", "focus_failed", "abstained"}:
            disputed.add(key)
        if r["focus"] and r["focus"]["relation"] in DEFECT:
            blocks.add("instance_" + r["focus"]["relation"])
        if r["focus"] and r["focus"]["relation"] == "unresolved":
            unresolved.add(key)
    for r in crop["relations"] if crop else ():
        if r["status"] == "disputed":
            blocks.add("conflicting_relation")
    # Crops see a subset. Consider each complete reading plus the visible
    # assertions. A crop cannot clear a collision outside its field of view.
    overlays = [_members(base | local) for base in (first, after) if base and local]
    for role in sorted(set().union(original, revised, *overlays)):
        before, now = original[role], revised[role]
        seen = [alt[role] for alt in overlays]
        if all(len(group) < 2 for group in (before, now, *seen)):
            continue
        tier = TIERS[role]
        same = before == now
        if seen and any(group != before for group in seen):
            relation = "crop_regrouped"
        elif not after:
            relation = "unreviewed"
        elif not same:
            relation = "regrouped"
        elif _instance(now, after):
            relation = "supported_occurrences"
        else:
            relation = "unresolved_or_defective"
        if tier == "T":
            blocks.add("multiple_table_anchors")
        elif tier == "S" and relation != "supported_occurrences":
            blocks.add("unresolved_semantic_repetition")
        elif tier == "M" and relation in ("regrouped", "unresolved_or_defective"):
            # Multiplicity itself is harmless. Conflicting roles cannot be
            # used to infer missing slots or an empty cell.
            disputed.update(set(before) ^ set(now))
            if relation == "unresolved_or_defective":
                unresolved.update(before)
        if len(before) > 1:
            stats[tier + "_repeats"] += 1
            if role in ADDED:
                stats["new_multi_" + relation] += 1
            if role not in REPEATABLE:
                stats["former_singletons"] += 1
        changes.append(
            dict(
                tier=tier,
                role=role,
                first=before,
                second=now if after else None,
                crop_overlays=seen,
                review=relation,
            )
        )
    for k, r in first.items():
        if r["semantic_role"] is None:
            disputed.add(k)
        if r["region_kind"] is None:
            uncertain_kind.add(k)
    unknown = disputed | unresolved | uncertain_kind
    return dict(
        groups=changes,
        disputed_roles=sorted(disputed),
        unresolved_instances=sorted(unresolved),
        unknown_kinds=sorted(uncertain_kind),
        unknown_slots=sorted(unknown),
        blockers=sorted(blocks),
        counts=dict(stats),
    )
