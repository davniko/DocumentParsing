"""Resolve evidence scope per original face and independent preprint reference."""

from __future__ import annotations

from collections import defaultdict

from scripts.r37_rebuild.triage import address, key_index, unique_sources
from scripts.r37_rebuild.verify import require

CONTROLS = frozenset({"protected", "held", "hard"})
SPLITS = ("train", "val", "expansion")


def panel(records, expected, choices, extras=()):
    data = key_index(records)
    require(data.keys() == expected, "Review addresses changed")
    for r in data.values():
        require(
            set(r) == {"page_index", "sha256", "reason", "decision", *extras}
            and type(r["page_index"]) is int
            and r["page_index"] >= 0
            and r["decision"] in choices
            and r["reason"].strip(),
            "Invalid source decision",
        )
    return data


def bind(data, bills, refs, pages, removed, exceptions):
    require(
        set(data)
        == {
            "partial",
            "split",
            "integrity",
            "provenance",
            "supplement",
            "roles",
            "structural",
            "parser",
            "links",
        },
        "Unexpected set of reviews",
    )
    partial = {k for k, r in bills.items() if r["queue"] == "partial"}
    restricted = {k for k, r in bills.items() if r["restricted"]}
    challenged = {k for k, r in bills.items() if r.get("prior_scope") == "historical_challenge"}
    require(
        challenged
        == {k for k, r in bills.items() if "verify_provenance_before_using_facts" in r["concerns"]},
        "Missing provenance alert",
    )
    notes = dict(
        partial=panel(data["partial"], partial, {"candidate", "local"}, {"issue"}),
        split=panel(data["split"], restricted, {"distinct_blocked", "related"}),
        integrity=panel(data["integrity"], challenged, {"visible", "fixed", "exclude"}),
        provenance=panel(data["provenance"], challenged, {"unverified"}, {"lineage"}),
    )
    extra = key_index(data["supplement"])
    notes["supplement"] = panel(data["supplement"], extra.keys(), {"local"}, {"issue"})
    for k in extra:
        require(
            k in bills
            and bills[k]["scope"] == "candidate"
            and len(bills[k]["members"]) == 1
            and pages[k]["pages"] == 1,
            "Extra limitation on wrong scope",
        )
    role_changes = key_index(data["roles"])
    for k, r in role_changes.items():
        require(
            set(r) == {"sha256", "page_index", "role", "reason"}
            and type(k[1]) is int
            and r["reason"].strip()
            and k in pages
            and pages[k]["owner"]
            and {r["role"], pages[k]["role"]} == {"R", "L"},
            "Invalid continuation review",
        )
    notes["roles"] = role_changes
    reference = unique_sources(data["structural"])
    originals = unique_sources(refs)
    require(reference.keys() == originals.keys(), "Reference coverage changed")
    for s, r in reference.items():
        chosen = r["usable_indices"]
        require(
            set(r) == {"sha256", "indices", "origin", "decision", "reason", "usable_indices"}
            and r["reason"].strip()
            and all(r[k] == originals[s][k] for k in ("indices", "origin"))
            and r["decision"] == ("fixed" if chosen else "exclude")
            and type(chosen) is list
            and all(type(i) is int for i in chosen)
            and chosen == sorted(set(chosen))
            and set(chosen) <= set(r["indices"]),
            "Reference page substitution",
        )
    notes["structural"] = reference
    issues = key_index(data["parser"], lambda r: r["issue"])
    expected = dict(
        parser=[s for (s, _), r in bills.items() if "parser_conflict" in r["concerns"]],
        issuance=[
            r["sha256"] for r in removed if r["recommendation"] == "withhold_conflicting_issuance"
        ],
        arabic=[r["sha256"] for r in exceptions if r["decision"] == "reconsider"],
    )
    require(issues.keys() == expected.keys(), "Missing special review")
    for issue, r in issues.items():
        require(
            set(r) == {"sha256", "reason", "issue", "decision"}
            and expected[issue] == [r["sha256"]]
            and r["decision"] == "local"
            and r["reason"].strip(),
            "Special case substitution",
        )
    notes["parser"] = issues
    return notes


def connected(prior, links, sources):
    """Preserve old links. Include non-bills and mixed files in transitive closure."""
    edges = defaultdict(set)

    def join(s, t):
        require(s in sources and t in sources, "Unknown source in component")
        edges[s].add(t)
        edges[t].add(s)

    for old in prior:
        require(old["group_id"] in old["members"], "Invalid component anchor")
        for t in old["members"]:
            join(old["group_id"], t)
    pairs = set()
    for r in links:
        s, t = r["sha256"], r["peer"]
        pair = tuple(sorted((s, t)))
        require(
            set(r) == {"sha256", "peer", "reason"}
            and r["reason"].strip()
            and s != t
            and pair not in pairs,
            "Invalid relationship",
        )
        pairs.add(pair)
        join(s, t)
    seen = set()
    for s in sorted(edges):
        if s in seen:
            continue
        members = set()
        todo = {s}
        while todo:
            t = todo.pop()
            members.add(t)
            todo.update(edges[t] - members)
        seen.update(members)
        yield dict(
            group_id=s,
            members=sorted(members),
            controls=sorted(t for t in members if sources[t]["cohort"] in CONTROLS),
            train=sorted(t for t in members if sources[t]["cohort"] == "train"),
            val=sorted(t for t in members if sources[t]["cohort"] == "val"),
        )


def blocked(split, group):
    require(split in SPLITS, "Unknown split")
    if group is None:
        return False
    if split == "val":
        return bool(group["train"])
    return bool(group["controls"] or group["val"])


def disposition(r, notes, group):
    """The strongest applicable restriction wins. No split reassignment."""
    k = address(r)
    if blocked(r["split"], group):
        return "exclude", "prior_boundary" if r["restricted"] else "new_boundary"
    require(not r["restricted"], "Lost prior isolation")
    queue = r["queue"]
    if queue == "quarantine":
        if "parser_conflict" in r["concerns"]:
            require(
                r["concerns"] == ["parser_conflict"]
                and len(r["members"]) == 1
                and k[1] == 0
                and k[0] == notes["parser"]["parser"]["sha256"],
                "Unsafe parser exception",
            )
            return "local", "rendered_face_only"
        return "exclude", "prior_hold"
    if queue == "structure_only":
        return "exclude", "reference_separately"
    require(queue in ("partial", r["split"] + "_refinement"), "Unexpected original queue")
    if k in notes["integrity"]:
        choice = notes["integrity"][k]["decision"]
        require(notes["provenance"][k]["decision"] == "unverified", "Unreviewed factual permission")
        if choice == "exclude":
            return "exclude", "integrity"
        if choice == "fixed":
            return "fixed", "damaged_print"
        require(choice == "visible", "Unrecognized visual scope")
        return "local", "unverified_and_partial" if queue == "partial" else "unverified"
    if queue == "partial":
        resolution = notes["partial"][k]
        if resolution["decision"] == "local":
            return "local", resolution["issue"]
        require(
            resolution["decision"] == "candidate"
            and resolution["issue"] == "numbering"
            and [m["role"] for m in r["members"]] == ["F", "L"],
            "No complete numbered pair",
        )
        return "bill", "numbering_resolved"
    if k in notes["supplement"]:
        return "local", notes["supplement"][k]["issue"]
    return "bill", "retained"


def artwork(pages, inventory, sources):
    """Keep sequence occurrences, assign artwork only once, respect control pixels."""
    by_frame = defaultdict(list)
    reserves = defaultdict(set)
    for (s, _), r in inventory.items():
        role = sources[s]["cohort"]
        if role in CONTROLS or role == "val":
            reserves[r["pixel_sha256"]].add(role)
    for p in pages:
        original = inventory[address(p)]
        require(
            p["original_raster_sha256"] == original["raster_sha256"], "Mismatched original frame"
        )
        px = original["pixel_sha256"]
        p["original_pixel_sha256"] = px
        guard = reserves[px]
        if guard & CONTROLS or ("val" in guard and p["split"] != "val"):
            require(p["role"] == "L", "Protected content in active selection")
            p["artwork"] = "reserved"
        else:
            by_frame[px].append(p)
    for items in by_frame.values():
        # A known training-side form is preferred to an unassigned copy.
        if len(items) > 1:
            require(
                all(p["role"] == "L" for p in items)
                and (
                    all(p["split"] == "val" for p in items)
                    or all(p["split"] != "val" for p in items)
                ),
                "Duplicate active content or crossing of development splits",
            )
        primary = min(
            items, key=lambda p: (p["split"] == "expansion", p["use"] != "bill", address(p))
        )
        for p in items:
            p["artwork"] = "primary" if p is primary else "repeat"
