"""Isolate independently reviewed regions when core or compound objections remain.

A whole-page objection is retained in the source and in this receipt. Only
unrelated local positives survive after the additional physical and semantic
closure. Never use this path to infer a page, track or inventory label.
"""

from __future__ import annotations

from collections import defaultdict

from scripts.r38_supervision.store import check

from . import cardinality, masks

_CORE = {"unresolved_core/" + role: role for role in cardinality.CORE}
_LOCAL = set(_CORE) | {
    "multiple_compounds",
    "unlocalized_or_core_compound",
    "compound_table_anchor",
}


def disputed_types(o):
    """Every independent primary requires both types, including on later sheets."""
    history = o.get("cell_history")
    if history:
        for rid, fields in history["withheld_fields"].items():
            if "semantic_role" in fields or "region_kind" in fields:
                yield rid


def isolate(p, m, o, cells):
    """Return original scope if any of the objections cannot be localized."""
    reasons = set(cells["blockers"])
    if not reasons or reasons - _LOCAL:
        return cells
    sem = m["semantic"]
    if (
        m["targeted"]
        or sem["page_role"]["status"] != "matched_proposal"
        or (not o["scope"]["page_role"] or o["scope"]["page_role"] != p["page_role"])
    ):
        return cells
    disputed = {_CORE[k] for k in reasons & _CORE.keys()}
    veto = defaultdict(set, {k: set(v) for k, v in cells["reasons"].items()})
    check(set(veto) == set(cells["blocked_regions"]), "Missing erasure evidence")
    by_region = defaultdict(list)
    for key in disputed_types(o):
        veto[key].add("unconfirmed_type")
    for atom in sem["spans"]:
        by_region[atom["first"]["region_id"]].append(atom)
    candidates = []
    for r in sem["regions"]:
        key = r["region_id"]
        a, b = r["first"], r["second"]
        if not b:
            return cells
        if key in cells["unknown_slots"] or b["instance"] != "primary" or b["peer"] is not None:
            veto[key].add("not_confirmed_primary")
        if any(
            not a[f] or a[f] != b[f] or r["fields"][f] != "matched_proposal"
            for f in ("semantic_role", "region_kind")
        ):
            veto[key].add("unconfirmed_type")
        if {a["semantic_role"], b["semantic_role"]} & (disputed | cardinality.ANCHORS):
            veto[key].add("dependent_role")
        if not by_region[key] or not all(
            t["placement_status"] == "matched_proposal"
            and t["second"]
            and t["second"]["region_id"] == key
            for t in by_region[key]
        ):
            veto[key].add("unconfirmed_assignment")
        if key not in veto:
            candidates.append(key)
    if not candidates:
        return cells
    check(
        set(candidates).isdisjoint(veto)
        and set(candidates) | set(veto) == {r["id"] for r in p["regions"]},
        "Unbound component",
    )
    return dict(
        cells,
        blockers=[],
        page_objections=sorted(reasons),
        independent_primaries=sorted(candidates),
        blocked_regions=sorted(veto),
        reasons={k: sorted(v) for k, v in veto.items()},
    )


def validate(cells, data):
    if "page_objections" not in cells:
        return
    check(
        cells["page_objections"]
        and set(cells["page_objections"]) <= _LOCAL
        and not any(data["conditioning"]["mask"].values())
        and not any(any(t["mask"].values()) for slots in data["tables"].values() for t in slots)
        and not any(data["page"]["mask"][k] for k in (*masks.MARGINS, "default_border_weight")),
        "Whole-page evidence survived component isolation",
    )
    headings = cells.get("independent_headings", {})
    cargo = cells.get("cargo_types", {})
    if "cargo_types" in cells:
        check(
            len(cargo) == 2
            and set(cargo.values()) == {"cargo_header", "cargo_canvas"}
            and cargo.keys() <= set(data["region_order"])
            and cargo.keys().isdisjoint(cells["independent_primaries"])
            and cargo.keys().isdisjoint(cells["blocked_regions"])
            and cargo.keys().isdisjoint(headings),
            "Invalid isolated cargo pair",
        )
    check(
        headings.keys() <= set(data["region_order"])
        and headings.keys().isdisjoint(cells["independent_primaries"])
        and headings.keys().isdisjoint(cells["blocked_regions"]),
        "Invalid isolated heading IDs",
    )
    for i, rid in enumerate(data["region_order"]):
        slot = data["regions"][i]
        if rid in cargo:
            check(
                slot["values"]["semantic_role"] == slot["values"]["region_kind"] == cargo[rid]
                and {k for k, v in slot["mask"].items() if v} == {"semantic_role", "region_kind"},
                "Unverified cargo field",
            )
        elif rid in headings:
            observed = headings[rid]
            check(
                slot["mask"]["semantic_role"]
                and slot["mask"]["region_kind"]
                and slot["values"]["semantic_role"] == observed["role"] in cardinality.TABLE_ROLES
                and slot["values"]["region_kind"] == observed["kind"]
                and slot["mask"]["static_chrome_kind"]
                and slot["values"]["static_chrome_kind"] == observed["static_chrome_kind"],
                "Unverified isolated heading",
            )
        elif any(slot["mask"].values()):
            check(
                rid in cells["independent_primaries"]
                and rid not in cells["blocked_regions"]
                and slot["mask"]["semantic_role"]
                and slot["mask"]["region_kind"]
                and slot["values"]["semantic_role"] not in cardinality.ANCHORS,
                "Unproven component survived",
            )
