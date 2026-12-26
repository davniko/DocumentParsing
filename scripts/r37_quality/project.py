"""Reconstruct source-addressed bills and isolate observations with narrower permitted use."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

from scripts.r37_rebuild.triage import address, key_index
from scripts.r37_rebuild.verify import require


def blocks(roles):
    """Retain reviewed discontinuous members. A duplicate face never starts a new bill."""
    starts = [i for i, c in enumerate(roles) if c == "F"]
    for first, stop in pairwise([*starts, len(roles)]):
        indices = [i for i in range(first, stop) if roles[i] in "FRL"]
        copies = [i for i in range(first, stop) if roles[i] == "C"]
        yield first, indices, "".join(roles[i] for i in indices), copies


def member(page, role):
    require(
        role in {"F", "R", "L"} and page["role"] == role,
        "Only a primary face or a verified continuation",
    )
    return dict(
        sha256=page["sha256"],
        page_index=page["page_index"],
        role=role,
        page_sha256=page["page_sha256"],
        raster_sha256=page["raster_sha256"],
        clockwise_degrees=page["clockwise_degrees"],
    )


def isolation(s, split, groups):
    """A distinct bill may share a shipment with a control. Preserve the prior restriction."""
    group = groups.get(s)
    if not group:
        return None, False
    if split == "val":
        return group["group_id"], bool(group["historical_train"])
    return group["group_id"], bool(group["restricted"])


def bill(s, first, members, copies, split, groups, scope, concerns):
    group, restricted = isolation(s, split, groups)
    require(scope in {"candidate", "partial", "structure", "hold"}, "Unknown bill scope")
    require(
        members
        and address(members[0]) == (s, first)
        and members[0]["role"] == "F"
        and all(m["role"] in {"R", "L"} for m in members[1:]),
        "Invalid primary or secondary membership",
    )
    if restricted:
        concerns = [*concerns, "restricted_component"]
    if scope == "hold" or restricted:
        queue = "quarantine"
    elif scope == "structure":
        queue = "structure_only"
    elif scope == "partial":
        queue = "partial"
    else:
        queue = f"{split}_refinement"
    return dict(
        sha256=s,
        page_index=first,
        split=split,
        queue=queue,
        scope=scope,
        concerns=concerns,
        comparison_group=group,
        restricted=restricted,
        members=members,
        copy_faces=copies,
        complete_document_verified=False,
        training_approved=False,
    )


def historical_blocks(source, read, pages, groups, reviews, history):
    s = source["sha256"]
    codes = read["roles"]
    identity = reviews["identity"].get(s)
    authenticity = reviews["integrity"].get(s)
    for first, indices, kinds, copies in blocks(codes):
        k = s, first
        concerns = []
        scope = "candidate"
        if k in reviews["numbering"] and reviews["numbering"][k]["decision"] == "partial":
            scope = "partial"
            concerns.append("limited_evidence")
        if identity:
            relationship = identity["decision"]
            if relationship in {"representative", "related"}:
                concerns.append(relationship)
            elif relationship in {"sandbox", "alternate", "uncertain"}:
                scope = "hold"
                concerns.append(relationship)
        if authenticity and authenticity["decision"] != "candidate":
            concerns.append("authenticity")
            if scope != "hold":
                scope = "structure" if authenticity["decision"] == "structure" else "hold"
        if history["parser_holds"] or "T" in codes:
            scope = "hold"
            concerns.append("parser_conflict" if history["parser_holds"] else "specimen")
        if k in reviews["aliases"]:
            scope = "hold"
            concerns.append("alternate_face")
        members = [member(pages[s, i], c) for i, c in zip(indices, kinds, strict=True)]
        yield bill(s, first, members, copies, source["split"], groups, scope, concerns)


def expansion_block(origin, pages, groups, reviews, children):
    k = address(origin)
    s, first = k
    reading = reviews["expansion"][k]
    scope = reading["decision"]
    concerns = list(origin["risks"])
    if origin["scope"] == "historical_challenge":
        concerns.append("verify_provenance_before_using_facts")
    if origin["scope"] == "archived_booking":
        concerns.append("linked_booking_replacement")
    if origin["scope"] in {"edition", "linked_forms"}:
        concerns.append(origin["scope"])
    kinds = origin["roles"]
    if k in reviews["overrides"]:
        kinds = reviews["overrides"][k]["roles"]
    members = [member(pages[s, i], c) for i, c in zip(origin["indices"], kinds, strict=True)]
    if k in children:
        members.append(member(pages[children[k]], "R"))
        concerns.append("linked_rider")
    row = bill(s, first, members, origin["copy_faces"], "expansion", groups, scope, concerns)
    require(
        not origin["restricted_group_alert"] or row["restricted"],
        "Released a restricted expansion group",
    )
    row["prior_scope"] = origin["scope"]
    return row


def verify_bills(records, sources, pages, reviews, expansion, children):
    mapped = key_index(records)
    expected = {
        (s, i) for s, r in reviews["history"].items() for i, c in enumerate(r["roles"]) if c == "F"
    }
    require(mapped.keys() == expected | expansion.keys(), "Lost or invented face")
    allocated = set()
    active_rasters = set()
    for (s, first), r in mapped.items():
        historical = s in sources
        require(
            r["split"] == (sources[s]["split"] if historical else "expansion"), "Split substitution"
        )
        require(
            not r["training_approved"] and not r["complete_document_verified"],
            "Unexpected approval",
        )
        require(not r["restricted"] or r["queue"] == "quarantine", "Split leakage")
        require(
            (r["queue"] == "quarantine") == (r["scope"] == "hold" or r["restricted"]),
            "Inconsistent isolation",
        )
        if historical:
            roles = reviews["history"][s]["roles"]
            stop = roles.find("F", first + 1)
            end = len(roles) if stop == -1 else stop
            ordered = [(s, i) for i in range(first, end) if roles[i] in "FRL"]
        else:
            ordered = [address(m) for m in expansion[s, first]["members"]]
            if (s, first) in children:
                ordered.append(children[s, first])
        require([address(m) for m in r["members"]] == ordered, "Changed page order or ownership")
        for m in r["members"]:
            k = address(m)
            require(
                k not in allocated
                and k in pages
                and (k[0] == s or (k == children.get((s, first)) and m["role"] == "R"))
                and member(pages[k], m["role"]) == m
                and (pages[k]["nonblank_lines"] > 0 or r["queue"] == "quarantine"),
                "Reused, empty, unverified or unrelated member",
            )
            allocated.add(k)
            # Standard terms can legitimately have identical pixels on unrelated bills.
            if m["role"] != "L" and r["queue"] != "quarantine":
                require(m["raster_sha256"] not in active_rasters, "Repeated active shipment raster")
                active_rasters.add(m["raster_sha256"])
    for k, alias in reviews["aliases"].items():
        other = mapped[alias["peer_sha256"], alias["peer_page_index"]]
        require(
            mapped[k]["queue"] == "quarantine"
            and other["queue"] != "quarantine"
            and mapped[k]["split"] == other["split"],
            "Invalid edition replacement",
        )
    require(set(children.values()) <= allocated, "Lost attached rider")
    return allocated


def project(tables, sources, pages, reviews, components, expansion):
    groups = {s: g for g in components for s in g["members"]}
    children = key_index((r for r in tables["riders"] if r["parent"]), lambda r: tuple(r["parent"]))
    children = {k: tuple(v["page"]) for k, v in children.items()}
    bills, history = [], []
    for s, source in sources.items():
        read = reviews["history"][s]
        old = tables["history"][s]
        items = list(historical_blocks(source, read, pages, groups, reviews, old))
        bills.extend(items)
        history.append(
            dict(
                **source,
                roles=read["roles"],
                reason=read["reason"],
                old_indices=old["processed_indices"],
                old_tasks=old["tasks"],
                identity=reviews["identity"].get(s),
                integrity=reviews["integrity"].get(s),
                starts=[r["page_index"] for r in items],
                comparison_group=groups[s]["group_id"] if s in groups else None,
            )
        )
    for _, face in sorted(expansion.items()):
        bills.append(expansion_block(face, pages, groups, reviews, children))
    used = verify_bills(bills, sources, pages, reviews, expansion, children)
    for k in pages.keys() - used:
        pages[k].update(owner=None, queue="unassigned")
    for r in bills:
        for m in r["members"]:
            pages[address(m)].update(owner=list(address(r)), queue=r["queue"])
    result = {"history": history, "groups": components, "bills": bills}
    for queue in (
        "train_refinement",
        "val_refinement",
        "expansion_refinement",
        "partial",
        "structure_only",
        "quarantine",
    ):
        result[queue] = [r for r in bills if r["queue"] == queue]
    require(
        sum(len(x) for k, x in result.items() if k not in {"history", "groups", "bills"})
        == len(bills),
        "Unknown output queue",
    )
    return result


def counts(result):
    hist = result["history"]
    omitted = Counter(
        c for r in hist for i, c in enumerate(r["roles"]) if i not in r["old_indices"]
    )
    return dict(
        sources=dict(Counter(r["split"] for r in hist)),
        historical_roles=dict(Counter(c for r in hist for c in r["roles"])),
        omitted_roles=dict(omitted),
        historical_without_face=sum(not r["starts"] for r in hist),
        queues={
            sp: dict(Counter(r["queue"] for r in result["bills"] if r["split"] == sp))
            for sp in ("train", "val", "expansion")
        },
        physical_observations=len(result["pages"]),
        proposals=len(result["bills"]),
        training_approved=0,
    )
