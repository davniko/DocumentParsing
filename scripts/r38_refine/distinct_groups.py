"""Narrow A2 witness for print on individually verified Tier M cells.

An accepted primary/distinct link is a relationship, not a defect in the
physical print of either member. Keep the relationship intact, including
the original first/second reader flags. The witness below can remove just
that objection from a local positive print test. It conveys no value, new
ownership, permission, absence, or evidence of complete page inventory.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from scripts.r38_supervision.store import address, check, encode, sha

from . import cardinality

FIELDS = ("semantic_role", "region_kind", "orientation")
# These do not identify a disagreement about the cell or its occurrence.
# Keep them for each head's existing local test, e.g. issuer vs fixed text.
ANCILLARY = frozenset(
    {
        "unresolved_canonical_slot",
        "issuer_specific",
        "variable:counter",
        "variable:status",
        "variable:notice",
    }
)


def modules():
    return [sys.modules[__name__], cardinality]


@dataclass(frozen=True, slots=True)
class _Witness:
    primary: str
    members: tuple[str, ...]
    review: str

    def proof(self):
        return dict(primary=self.primary, members=list(self.members), review_sha256=self.review)


@dataclass(frozen=True, slots=True)
class _Page:
    measurement: dict
    proposal: dict
    members: dict[str, _Witness]


def bound(groups, m, p):
    """Witnesses are transient and may be used only inside this measurement."""
    if groups is None:
        return {}
    check(
        isinstance(groups, _Page) and groups.measurement is m and groups.proposal is p,
        "Detached distinct group evidence",
    )
    return groups.members


def _match(r, q, caption, role, primary, members):
    rid = r["id"]
    first, second = q["first"], q["second"]
    peers = set(members) - {rid}
    expected = {"peer:distinct" if rid == primary else "instance:distinct"}
    # resolution._sections still uses the original six REPEATABLE roles.
    # A2 explicitly reclassified these seven. Both historical flags must
    # agree with each other and the two complete membership lists.
    if role in cardinality.ADDED:
        expected.update(("first_duplicate_singleton", "second_duplicate_singleton"))
    return (
        second is not None
        and second["instance"] == ("primary" if rid == primary else "distinct")
        and second["peer"] == (None if rid == primary else primary)
        and set(q["first_same_role"]) == set(q["second_same_role"]) == peers
        and len(q["first_same_role"]) == len(q["second_same_role"]) == len(peers)
        and first["semantic_role"] == role
        and all(
            r[k] is not None
            and r[k] == first[k] == second[k]
            and q["fields"][k] == "matched_proposal"
            for k in FIELDS
        )
        and q["status"] == "unresolved"
        and q["unresolved"] is True
        and set(q["reasons"]) - ANCILLARY == expected
        and not caption.get("incoming_disputes")
        and caption["orientation"] == r["orientation"]
        and caption["masks"]["orientation"] is True
    )


def evidence(m, p, gate, owners, alternate):
    """Use the authenticated screen, owner and alternate for this exact page."""
    sem = m["semantic"]
    if (
        not sem
        or not sem["refs"]["review_sha256"]
        or m["annotation_lane"] not in {"development", "known_form"}
        or p["stratum"] in {"exposed", "sparse_review"}
        or m["targeted"]
        or not any(r["second"] and r["second"]["instance"] == "distinct" for r in sem["regions"])
    ):
        return None
    card = gate["cardinality"]
    if card["blockers"]:
        return None
    groups = [
        g for g in card["groups"] if g["tier"] == "M" and g["review"] == "supported_occurrences"
    ]
    if not groups:
        return None
    allocation = m["allocation"]
    check(
        card == cardinality.analyze(sem)
        and address(gate) == address(m) == address(p["native_ref"])
        and gate["annotation_lane"] == m["annotation_lane"]
        and m["proposal_sha256"]
        == p["proposal_sha256"]
        == sem["refs"]["proposal_sha256"]
        == allocation["proposal_sha256"]
        == gate["proposal_sha256"]
        and gate["training_approved"]
        is owners["reuse_approved"]
        is owners["training_approved"]
        is False,
        "Detached distinct group screen",
    )
    after = allocation["after"]
    if (
        after["substantial_overlap_pairs"]
        or after["polygon_center_outside"]
        or any(a["placement_status"] != "matched_proposal" for a in sem["spans"])
    ):
        return None
    moved = set(allocation["allocation_px"])
    if alternate is not None:
        check(
            alternate["proposal_sha256"] == p["proposal_sha256"]
            and alternate["observation_sha256"]
            == sha(encode({k: v for k, v in alternate.items() if k != "observation_sha256"})),
            "Detached distinct group alternate",
        )
        moved.update(x["region_id"] for x in alternate["changes"])
    rows = {}
    for r, q, c in zip(p["regions"], sem["regions"], owners["captions"], strict=True):
        rid = r["id"]
        check(rid == q["region_id"] == c["region_id"] and rid not in rows, "Moved distinct member")
        rows[rid] = r, q, c
    excluded = moved | set(card["unknown_slots"])
    supported = {}
    for g in groups:
        role = g["role"]
        members = tuple(g["first"])
        if excluded.intersection(members):
            continue
        # cardinality.analyze verified the unique primary and all links.
        primary = next(i for i in members if rows[i][1]["second"]["instance"] == "primary")
        if not all(
            rows[i][0]["box_norm_canonical"] == gate["boxes"][i]
            and _match(*rows[i], role, primary, members)
            for i in members
        ):
            continue
        proof = _Witness(primary, members, sem["refs"]["review_sha256"])
        supported.update(dict.fromkeys(members, proof))
    return _Page(m, p, supported) if supported else None
