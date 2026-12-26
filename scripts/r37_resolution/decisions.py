"""Resolve documents, editions and connected loads at their actual scope of evidence."""

from __future__ import annotations

from collections import defaultdict

from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.verify import require
from scripts.r37_recovery.release import PDF_QUEUES
from scripts.r37_recovery.review import reason_code, validate_records
from scripts.r37_resolution.readings import INPUT, POSITIVE

CANDIDATES = {
    "previous",
    "pdf",
    "image",
    "historical_challenge",
    "edition",
    "linked_forms",
    "partial_face",
}


def legal_sheets(sources):
    expected = {s for s, v in sources.items() if v["blocks"] and "?" in v["codes"]}
    notes = validate_records(rows(INPUT / "tails.jsonl"), expected, {"codes"})
    for s, r in notes.items():
        for i, (before, after) in enumerate(zip(sources[s]["codes"], r["codes"], strict=True)):
            if before == "?":
                require(
                    after in "AL" and (after != "A" or i == 0),
                    "Review may only add legal sheets or a leading notice",
                )
            else:
                require(before == after, "Existing page role altered")
    return notes


def adjudications(records, sources, paired, flags):
    out = {}
    for item in records:
        require(
            set(item) == {"members", "sha256", "scope", "keep", "reason"},
            "Invalid relationship schema",
        )
        reason_code(item["reason"])
        members = item["members"]
        scope = item["scope"]
        require(
            members == sorted(set(members))
            and len(members) >= 2
            and members[0] == item["sha256"]
            and scope in {"edition", "linked", "archived_booking"},
            "Invalid relationship",
        )
        group = set(members)
        outside = group - sources.keys()
        if scope == "archived_booking":
            require(
                len(group) == 2
                and len(outside) == 1
                and all(
                    t in flags
                    and flags[t]["status"] == "off_target_cover"
                    and flags[t]["split"] == "train"
                    for t in outside
                ),
                "Expected off-target training booking",
            )
        else:
            require(not outside, "Cannot combine references with expansion editions")
        require(
            item["keep"] in group if scope == "edition" else item["keep"] is None,
            "Invalid representative",
        )
        for s in group - outside:
            require(
                s not in out and len(sources[s]["blocks"]) == 1,
                "Overlapping or ambiguous membership",
            )
            k = s, sources[s]["blocks"][0]["face"]
            for r in paired[k]["readings"]:
                allowed = {"related", "same"} if scope == "linked" else {"same"}
                require(
                    r["decision"] in allowed
                    and r["lines"]
                    and group.intersection(r["peers"])
                    and all(
                        t in group or (t in sources and sources[t]["queue"] == "other_or_terms")
                        for t in r["peers"]
                    ),
                    "Group contradicts evidence or misses a peer",
                )
            out[s] = item
    return out


def disposition(source, pair, group):
    q = source["queue"]
    if q in PDF_QUEUES:
        return "previous"
    if q == "test_network_hold":
        return "test_hold"
    s = source["sha256"]
    votes = {v["decision"] for v in pair["readings"]}
    if group:
        if group["scope"] == "edition":
            return "edition" if s == group["keep"] else "alternate_edition"
        if group["scope"] == "linked":
            return "linked_forms"
        return "archived_booking"
    if "same" in votes:
        return "overlap_hold"
    if "unsuitable" in votes:
        return "quality_hold"
    if not votes <= POSITIVE:
        return "origin_unresolved" if pair["panel"] == "origin" else "identity_unresolved"
    if pair["panel"] == "origin" or source["cohort"] == "dummy":
        return "historical_challenge"
    return "image" if pair["panel"] == "image" else "pdf"


def peer_groups(paired, orphans, comparisons, originals):
    # A prior shared token alone never creates a group. Keep the more restrictive
    # reading if reviewers disagree about *how* two documents are related.
    adjacency = defaultdict(set)

    def join(a, b):
        adjacency[a].add(b)
        adjacency[b].add(a)

    for (s, _), pair in paired.items():
        for r in pair["readings"]:
            if r["decision"] in {"related", "same", "unclear"}:
                for t in r["peers"]:
                    join(s, t)
    for link in orphans:
        if link["parent"]:
            join(link["page"][0], link["parent"][0])
    for hit in comparisons:
        if hit["relation"] != "different":
            join(hit["left"][0], hit["right"][0])
    seen = set()
    for s in sorted(adjacency):
        if s in seen:
            continue
        members = set()
        todo = {s}
        while todo:
            u = todo.pop()
            members.add(u)
            todo.update(adjacency[u] - members)
        seen.update(members)
        cohorts = {"val", "held", "protected", "hard"}
        yield dict(
            group_id=s,
            members=sorted(members),
            restricted_peers=sorted(t for t in members if originals[t]["cohort"] in cohorts),
            train_peers=sorted(t for t in members if originals[t]["cohort"] == "train"),
            training_approved=False,
        )


def check_members(items, pages, physical, groups):
    refs = {v["pixel_sha256"] for k, v in physical.items() if k not in pages}
    used = set()
    allocated = set()
    for block in items:
        s = block["sha256"]
        require(
            block["scope"] in CANDIDATES
            and not block["training_approved"]
            and not block["complete_document_verified"],
            "Unexpected release authority",
        )
        require(
            block["roles"].startswith("F")
            and set(block["roles"][1:]) <= set("RL")
            and block["indices"]
            == list(range(block["page_index"], block["page_index"] + len(block["roles"]))),
            "Noncontiguous shipment block",
        )
        for i, role, member in zip(block["indices"], block["roles"], block["members"], strict=True):
            k = s, i
            require(k not in allocated and member == pages[k], "Missing, reused or changed member")
            allocated.add(k)
            if role == "L":
                continue
            pixel = member["pixel_sha256"]
            require(
                pixel == physical[k]["pixel_sha256"] and pixel not in used and pixel not in refs,
                "Duplicate or reference pixels",
            )
            used.add(pixel)
            # Exact hits outside an explicitly adjudicated alternate are forbidden.
            if member["external_exact"]:
                g = groups.get(s)
                require(
                    g
                    and g["scope"] == "edition"
                    and g["keep"] == s
                    and all(t in g["members"] and t != s for t, _ in member["external_exact"]),
                    "Unresolved exact link",
                )
    return used
