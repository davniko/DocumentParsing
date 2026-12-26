"""Validate the visual decisions against the exact, pre-filtered review panels."""

from __future__ import annotations

from collections import defaultdict

from scripts.r37_rebuild.triage import address, key_index, unique_sources
from scripts.r37_rebuild.verify import require

ROLES = frozenset("FRLCDABTO")
SCOPES = frozenset({"candidate", "partial", "structure", "hold"})


def check(row, fields, allowed=None):
    require(set(row) == {"sha256", "reason", *fields}, "Unexpected review schema")
    require(isinstance(row["reason"], str) and row["reason"].strip(), "Missing rationale")
    if allowed is not None:
        require(row["decision"] in allowed, "Unrecognized review decision")


def collect_turns(rows, lengths):
    turns = {}
    for r in rows:
        s = r["sha256"]
        require(isinstance(r["rotate"], dict), "Invalid turn evidence")
        for key, angle in r["rotate"].items():
            require(
                isinstance(key, str)
                and key.isdecimal()
                and str(int(key)) == key
                and int(key) < lengths[s]
                and type(angle) is int
                and angle in (90, 180, 270),
                "Invalid rotation or ordinal",
            )
            if "page_index" in r:
                require(type(r["page_index"]) is int, "Invalid face ordinal")
            require((s, int(key)) not in turns, "Multiple rotations for a page")
            turns[s, int(key)] = angle
    return turns


def read_history(records, sources):
    reviews = unique_sources(records)
    require(reviews.keys() == sources.keys(), "Historical visual coverage changed")
    for s, r in reviews.items():
        check(r, {"roles", "rotate"})
        codes = r["roles"]
        require(
            isinstance(codes, str)
            and len(codes) == sources[s]["pages"]
            and codes
            and set(codes) <= ROLES,
            "Original page roles missing or unknown",
        )
    return reviews


def read_expansion(records, expected):
    indexed = key_index(records)
    require(indexed.keys() == expected.keys(), "Expansion visual coverage changed")
    for k, r in indexed.items():
        check(r, {"decision", "page_index", "rotate"}, SCOPES)
        require(
            type(r["page_index"]) is int
            and all(int(i) in expected[k]["indices"] for i in r["rotate"]),
            "Review turn outside proposed block",
        )
        if expected[k]["scope"] == "partial_face":
            require(r["decision"] != "candidate", "Missing continuation cannot be cleared")
    return indexed


def read_restricted(records, expected, protected):
    indexed = key_index(records)
    require(indexed.keys() == expected, "Missing or unexpected protected comparison")
    for r in indexed.values():
        check(
            r,
            {"decision", "reference_ids", "page_index"},
            {"overlap", "related", "distinct", "uncertain"},
        )
        peers = r["reference_ids"]
        require(
            type(r["page_index"]) is int
            and isinstance(peers, list)
            and len(peers) == len(set(peers))
            and peers
            and set(peers) <= protected,
            "Missing or invalid restricted peer",
        )
    return indexed


def read_identity(records, sources, required):
    indexed = unique_sources(records)
    require(required <= indexed.keys() <= sources.keys(), "Historical identity panel mismatch")
    for s, r in indexed.items():
        check(
            r,
            {"decision", "peers"},
            {"representative", "alternate", "related", "distinct", "sandbox", "uncertain"},
        )
        peers = r["peers"]
        require(
            isinstance(peers, list)
            and len(set(peers)) == len(peers)
            and s not in peers
            and set(peers) <= sources.keys(),
            "Invalid identity peers",
        )
        if r["decision"] in {"alternate", "representative", "related"}:
            require(peers, "Identity decision lacks a peer")
        if r["decision"] == "alternate":
            require(
                any(t in indexed and indexed[t]["decision"] == "representative" for t in peers),
                "Suppressed source has no representative",
            )
    return indexed


def read_aliases(records, reviews):
    aliases = key_index(records)
    for k, r in aliases.items():
        check(r, {"page_index", "peer_sha256", "peer_page_index"})
        peer = (r["peer_sha256"], r["peer_page_index"])
        for s, i in [k, peer]:
            require(
                s in reviews
                and type(i) is int
                and 0 <= i < len(reviews[s]["roles"])
                and reviews[s]["roles"][i] == "F",
                "Alias is not a reviewed bill face",
            )
        require(peer not in aliases and peer != k, "Circular or chained replacement")
    return aliases


def read_integrity(records, sources):
    indexed = unique_sources(records)
    require(indexed.keys() <= sources.keys(), "Unknown authenticity case")
    for r in indexed.values():
        check(r, {"decision"}, {"test", "structure", "candidate"})
    return indexed


def groups(tables, identities, aliases, restricted, links):
    """Union prior links, direct comparisons and bundle aliases before any selection."""
    neighbors = defaultdict(set)
    protected = {
        s for s, r in tables["local"].items() if r["cohort"] in {"protected", "hard", "held", "val"}
    }
    train = {s for s, r in tables["history"].items() if r["split"] == "train"}

    def link(s, t):
        neighbors[s].add(t)
        neighbors[t].add(s)

    for g in tables["groups"]:
        for s in g["members"]:
            link(g["group_id"], s)
    for r in tables["riders"]:
        if r["parent"]:
            link(r["page"][0], r["parent"][0])
    for s, r in tables["decisions"].items():
        if r["check_replacement"]:
            link(s, r["check_replacement"][0])
    for s, r in identities.items():
        if r["decision"] != "distinct":
            for t in r["peers"]:
                link(s, t)
    for r in aliases.values():
        link(r["sha256"], r["peer_sha256"])
    for r in links:
        check(r, {"peer"})
        require(
            r["sha256"] in train - tables["decisions"].keys()
            and r["peer"] in (train | protected) - tables["decisions"].keys()
            and r["sha256"] != r["peer"],
            "Invalid supplemental relationship",
        )
        link(r["sha256"], r["peer"])
    for r in restricted.values():
        if r["decision"] != "distinct":
            for t in r["reference_ids"]:
                link(r["sha256"], t)
    seen = set()
    for s in sorted(neighbors):
        if s in seen:
            continue
        members = set()
        todo = {s}
        while todo:
            current = todo.pop()
            members.add(current)
            todo.update(neighbors[current] - members)
        seen.update(members)
        yield dict(
            group_id=s,
            members=sorted(members),
            restricted=sorted(members & protected),
            historical_train=sorted(members & train),
            training_approved=False,
        )


def panels(tables, sources, expansion, data):
    history = read_history(data["history"], sources)
    expected = {address(r) for r in tables["refinement"] if r["restricted_group_alert"]}
    protected = {
        s for s, v in tables["local"].items() if v["cohort"] in {"protected", "held", "hard", "val"}
    }
    required = {
        s
        for s in sources
        if set(tables["history"][s]["tasks"]) & {"cover_repeat_signals", "sandbox_review_sources"}
    }
    integrity = read_integrity(data["integrity"], sources)
    identity = read_identity(data["identity"], sources, required)
    for s, r in history.items():
        if "T" in r["roles"] or (s in identity and identity[s]["decision"] == "sandbox"):
            require(
                s in integrity and integrity[s]["decision"] != "candidate",
                "Missing authenticity decision",
            )
    numbering = key_index(data["limitations"])
    for (s, i), r in numbering.items():
        check(r, {"page_index", "decision"}, {"partial", "candidate"})
        require(
            s in history
            and type(i) is int
            and 0 <= i < len(history[s]["roles"])
            and history[s]["roles"][i] == "F",
            "Limitation without face",
        )
    overrides = key_index(data["overrides"])
    for k, r in overrides.items():
        check(r, {"page_index", "roles"})
        require(
            k in expansion
            and type(k[1]) is int
            and r["roles"] != expansion[k]["roles"]
            and all(
                a == b or (a == "R" and b == "L")
                for a, b in zip(expansion[k]["roles"], r["roles"], strict=True)
            ),
            "Unapproved role change",
        )
    withheld = key_index(data["withheld"])
    require(
        withheld.keys()
        == {
            address(r)
            for r in tables["faces"]
            if r["scope"]
            in {"origin_unresolved", "quality_hold", "identity_unresolved", "test_hold"}
        },
        "Residual review coverage drift",
    )
    for r in withheld.values():
        check(r, {"page_index", "decision"}, {"structure", "hold"})
    exceptions = unique_sources(data["exceptions"])
    require(
        exceptions.keys()
        == {
            r["sha256"]
            for r in tables["sources"]
            if r["previous_queue"] in {"format_hold", "transport_scope"}
            or (r["scope_review"] and r["scope_review"]["scope"] in {"mode_hold", "unlinked_rider"})
        },
        "Format or mode exceptions missing",
    )
    for r in exceptions.values():
        check(r, {"decision"}, {"out_of_scope", "hold", "reconsider"})
    return dict(
        history=history,
        links=data["additional_links"],
        identity=identity,
        integrity=integrity,
        expansion=read_expansion(data["expansion"], expansion),
        restricted=read_restricted(data["restricted"], expected, protected),
        numbering=numbering,
        overrides=overrides,
        aliases=read_aliases(data["aliases"], history),
        withheld=withheld,
        exceptions=exceptions,
    )
