"""Independently witnessed regions of unresolved secondary column tracks (A5.2).

Apply only after the ordinary writer or read-back graph has reached closure.
Keep that closure's original proof and every other erasure, even neighboring
geometry it propagated. A region can survive without a claim about a heading
group, divider, column count, table presence or overall page completeness.
"""

from scripts.r38_supervision.store import check, encode, sha

from . import attribute_tables, attribute_targets, local_isolation, verified_columns

_NAMES = ("container", "freight")


def _candidate(name, track, p):
    return (
        track["source_warnings"] == ["unknown_" + name + "_columns"]
        and not track["source_reasons"]
        and not track["attribute_conflicts"]
        and not track["repetitions"]
        and track["diagnostics"] == ["reader_unresolved_grouping"]
        and len(track["header_candidates"]) == 1
        and len(track["body_ids"]) <= 1
        and track["observation_status"] == "unresolved"
        and track["measured_fields"] == 0
        and name not in p["pixel_audit"]["internal_header_rules"]
        and p[name + "_columns"] is None
    )


def _observed(m, o, h, ids):
    # Every incoming and outgoing span must retain its proposed owner.
    # A missing second reading or an empty assignment is not positive support.
    key = h["id"]
    witnesses = []
    for span in m["semantic"]["spans"]:
        other = span["second"]
        if span["first"]["region_id"] != key:
            if other and other["region_id"] == key:
                return False
            continue
        if not (
            other and other["region_id"] == key and span["placement_status"] == "matched_proposal"
        ):
            return False
        witnesses.append(span["native_idx"])
    atoms = [a for a in o["local"]["owners"]["spans"] if a["region_id"] == key]
    return (
        bool(ids)
        and h["ownership_confidence_mask"].keys() == set(map(str, ids))
        and ids == set(witnesses) == {s["native_idx"] for s in atoms}
        and all(a["layout_supported"] for a in atoms)
        and all(v == "proposed" for v in h["ownership_confidence_mask"].values())
    )


def _eligible(p, m, o, cells, tables):
    eligible = {}
    for name in _NAMES:
        if name not in tables["blocked_tracks"]:
            continue
        t = tables["tracks"][name]
        if not _candidate(name, t, p):
            continue
        for role in verified_columns._TABLES[name]:
            if not role:
                continue
            h = verified_columns._anchor(m, p, role)
            if h is None:
                continue
            rid = h["id"]
            q = next(s for s in m["semantic"]["regions"] if s["region_id"] == rid)
            kinds = (
                {"container_band"}
                if role == "container_schedule_band"
                else verified_columns._HEADER_KINDS[name]
            )
            if (
                rid not in t["region_ids"]
                or rid not in tables["blocked_regions"]
                or rid in cells["blocked_regions"]
                or rid in cells["unknown_slots"]
                or h["region_kind"] not in kinds
                or h["unresolved_line_ids"]
                or any(rid in v["region_ids"] for key, v in tables["tracks"].items() if key != name)
                or not all(
                    q["fields"][k] == "matched_proposal" and q["second"][k] == h[k]
                    for k in ("semantic_role", "region_kind")
                )
            ):
                continue
            ids = {i for k in ("static", "mixed", "clerk") for i in h[k + "_line_ids"]}
            if _observed(m, o, h, ids):
                eligible[rid] = dict(
                    table=name, role=role, kind=h["region_kind"], native_ids=sorted(ids)
                )
    return eligible


def _affirmed(p, tables, evidence, decision):
    """Check the observed band independently of how headings were grouped.

    The direct read is already ledger-bound and shape-checked. Its citations
    can veto a region, never replace either the role or the ownership read.
    An unresolved grouping may have no group list at all, so retain the
    original track mask even when the direct read supplies one.
    """
    name = evidence["table"]
    claim = decision["tables"][name]
    headers, bodies = attribute_tables._anchors(p, name)
    header = headers[0]
    cells = {c["id"]: c for c in decision["regions"]}
    cell = cells[header["id"]]
    headings = {i for group in header["table_column_headers"] for i in group}
    grouped = {i for group in claim["groups"] or () for i in group}
    citations = set(claim["line_ids"])
    direct = set(cell["line_ids"])
    native = set(evidence["native_ids"])
    header_ids = set(header["static_line_ids"]) | attribute_tables._entries(header)
    if not (
        claim["present"] is claim["headings"] is True
        and claim["region_id"] == header["id"]
        and cell["basis"] in {"fixed", "mixed"}
        and cell["static_chrome_kind"] == attribute_tables._HEADER[name]
        and direct <= header_ids
        and grouped <= header_ids
        and headings.intersection(direct, grouped | citations)
        and citations <= header_ids.union(*(attribute_tables._entries(b) for b in bodies))
    ):
        return False

    current = header
    if evidence["role"] == "container_schedule_band":
        current = attribute_tables._body(name, header, bodies, claim, cells, {})
        if current is None or not set(cells[current["id"]]["line_ids"]) <= native:
            return False
    if any(native.intersection(c["line_ids"]) for rid, c in cells.items() if rid != current["id"]):
        return False
    for other, t in decision["tables"].items():
        if name == other or native.isdisjoint(t["line_ids"]):
            continue
        # A negative on an otherwise empty track cites context by design.
        # It never makes that context a member or confers an absence label.
        tracked = tables["tracks"][other]
        if not (
            t["present"] is False
            and not tracked["region_ids"]
            and not tracked["attribute_conflicts"]
            and tracked["observation_status"] == "proposed_empty"
            and not tracked["measured_fields"]
        ):
            return False
    return True


def after(p, m, o, page, proof, lost, review):
    """Return a new exclusion set and attach a receipt only on actual recovery."""
    if not lost or m["targeted"] or proof["cells"].get("page_objections"):
        return lost
    if (proof.get("wall") and proof["wall"]["resolved"]) or (
        o["alternate"] and o["alternate"]["changes"]
    ):
        # The conditional measurement here is for the original frame only.
        return lost
    possible = _eligible(p, m, o, proof["cells"], proof["tables"])
    if not possible:
        return lost
    tables = proof["tables"]
    check(
        tables["attribute_sha256"] == (sha(encode(review)) if review is not None else None),
        "Detached secondary attribute read",
    )
    if review is not None:
        check(
            review["binding"]["task"] == "attribute_review",
            "Wrong secondary review task",
        )
        decision, _, _ = attribute_targets.decide(p, o, review)
        if decision is None or decision["missing"] != []:
            return lost
        possible = {rid: v for rid, v in possible.items() if _affirmed(p, tables, v, decision)}
        if not possible:
            return lost
    check(possible.keys() <= lost, "Secondary region outside isolation")
    prior = lost - possible.keys()
    replay = local_isolation.isolate(p, m, o, page, prior)
    remaining = set(replay["blocked_regions"])
    check(
        replay["proposal_sha256"] == p["proposal_sha256"]
        and replay["reuse_approved"] is replay["training_approved"] is False
        and prior <= remaining == replay["reasons"].keys(),
        "Detached secondary isolation",
    )
    if not remaining < lost:
        # Never exchange a newly exposed conflict for the prior mask.
        return lost
    proof["secondary"] = dict(
        prior=sorted(lost),
        regions={rid: possible[rid] for rid in sorted(lost - remaining)},
        physical=replay,
    )
    return remaining


def validate(p, m, o, scope, data, attribute, context):
    """Replay the positive exception. Track and control vetoes are unconditional."""
    if context is None:
        return set()
    page, proof = context
    receipt = proof["secondary"]
    check(
        proof["tables"] == scope
        and receipt["regions"]
        and set(scope["blocked_regions"]) | set(proof["cells"]["blocked_regions"])
        <= set(receipt["prior"]),
        "Detached secondary scope",
    )
    trial = {k: v for k, v in proof.items() if k != "secondary"}
    remaining = after(p, m, o, page, trial, set(receipt["prior"]), attribute)
    check(
        encode(trial.get("secondary")) == encode(receipt)
        and set(scope["blocked_regions"]) - remaining == receipt["regions"].keys(),
        "Unverified secondary cells",
    )
    for rid, evidence in receipt["regions"].items():
        values = data["regions"][data["region_order"].index(rid)]["values"]
        check(
            values["semantic_role"] == evidence["role"]
            and values["region_kind"] == evidence["kind"]
            and evidence["table"] in scope["blocked_tracks"],
            "Unsupported independent region",
        )
    return set(receipt["regions"])
