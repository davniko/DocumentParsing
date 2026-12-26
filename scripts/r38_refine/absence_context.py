"""An absence citation on a payment field is not a table membership claim.

Apply after ordinary component, table and physical isolation. Keep all of
their erasures except one independently supported payment box. Never admit
a table or any condition. A disputed potential anchor remains erased.
"""

from __future__ import annotations

from scripts.r38_supervision.store import address, check

from . import defect_scope, header_bands, local_isolation, masks, track_scope


def _context(p, o, claim, table):
    """Both observations explicitly deny a table and no columns were measured."""
    src = o["local"]["columns"]["tables"]["freight"]
    return (
        claim["present"] is claim["headings"] is False
        and claim["groups"] == []
        and claim["region_id"] is None
        and bool(claim["line_ids"])
        and p["has_freight_table"] is False
        and p["masks"]["controls"]["has_freight_table"] == "proposed"
        and p["reader_evidence"]["has_freight_table"]
        and p["freight_columns"] == []
        and p["masks"]["freight_columns"] == ["unused"] * masks.TRACK_COUNT
        and "freight" not in p["pixel_audit"]["internal_header_rules"]
        and src["status"] == table["observation_status"] == "proposed_empty"
        and src["header_id"] is src["body_id"] is None
        and not table["measured_fields"]
        and not table["attribute_conflicts"]
        and not table["source_reasons"]
        and not table["source_warnings"]
    )


def _payment(p, m, o, decision, owners, rid):
    """Require one matched primary and a directly confirmed local caption and entry."""
    regions = p["regions"]
    i = next(i for i, r in enumerate(regions) if r["id"] == rid)
    r = regions[i]
    sem = m["semantic"]
    q = sem["regions"][i]
    other = q["second"]
    direct = decision["regions"][i]
    ids = {j for j, k in owners.items() if k == rid}
    caption = o["local"]["owners"]["captions"][i]
    check(
        q["region_id"] == direct["id"] == caption["region_id"] == rid,
        "Detached payment observation",
    )
    if not (
        other
        and r["semantic_role"] == other["semantic_role"] == "freight_payable"
        and r["region_kind"]
        and r["region_kind"] == other["region_kind"]
        and q["fields"]["region_kind"] == q["fields"]["semantic_role"] == "matched_proposal"
        and q["canonical_mask"] == "proposed"
        and other["instance"] == "primary"
        and other["peer"] is None
        # A2 allows more than one freight_payable. The old singleton
        # warning alone does not contradict either box-level assignment.
        and not set(q["reasons"]) - {"first_duplicate_singleton"}
        and not caption.get("incoming_disputes")
        and not r["table_column_headers"]
        and r["table_columns_resolved"] is True
        and not r["unresolved_line_ids"]
        and not r["mixed_line_ids"]
        and r["static_line_ids"]
        and r["clerk_line_ids"]
        and direct["basis"] == "mixed"
        and direct["static_chrome_kind"] == r["static_chrome_kind"] == "caption_only"
        and ids == set(direct["line_ids"])
        and ids == set(r["static_line_ids"]) | set(r["clerk_line_ids"])
        and set(r["ownership_confidence_mask"]) == set(map(str, ids))
        and set(r["ownership_confidence_mask"].values()) == {"proposed"}
        and ids.isdisjoint(defect_scope._unsafe_lines(p, m))
    ):
        return None
    if any(ids.intersection(c["line_ids"]) for c in decision["regions"] if c["id"] != rid):
        return None
    if any(
        name != "freight" and ids.intersection(t["line_ids"])
        for name, t in decision["tables"].items()
    ):
        return None
    observed = set()
    fixed = set(r["static_line_ids"])
    for atom in o["local"]["owners"]["spans"]:
        j = atom["native_idx"]
        if atom["region_id"] != rid and j not in ids:
            continue
        if not (
            j in ids
            and atom["region_id"] == rid
            and atom["layout_supported"]
            and not atom["reasons"]
            and atom["kind"] == ("fixed" if j in fixed else "entry")
        ):
            return None
        observed.add(j)
    return ids if observed == ids else None


def witness(p, m, o, row, page, proof, lost, review, sources, steps):
    """Reconstruct the only candidate from sealed sources, independently of prior receipts."""
    cells = proof["cells"]
    if (
        not lost
        or review is None
        or not review["decisions"]
        or not cells.get("page_objections")
        or not cells["independent_primaries"]
        or cells["blockers"]
        or proof.get("function")
        or "maritime" in proof
        or (proof.get("wall") and proof["wall"]["resolved"])
        or m["targeted"]
        or p["stratum"] == "exposed"
        or p["transport"] != "ocean"
        or p["role"] != "F"
        or p["page_role"] != "cover_bl"
        or o["scope"]["blocks"]
        or o["scope"]["page_role"] != p["page_role"]
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
    ):
        return None
    d = review["decisions"]
    tables = proof["tables"]
    track = tables["tracks"]["freight"]
    claim = d["tables"]["freight"]
    if d["missing"] != [] or not _context(p, o, claim, track):
        return None
    actors, links, owners = track_scope._links(p, m, d)
    anchors = actors["freight"]
    if not anchors or not anchors <= lost or anchors != set(track["region_ids"]):
        return None
    cited = {owners[i] for i in claim["line_ids"]}
    possible = cited & lost & set(cells["independent_primaries"])
    possible.difference_update(
        *actors.values(), cells["blocked_regions"], tables["blocked_regions"]
    )
    possible.difference_update(
        cells["unknown_slots"], cells["disputed_roles"], cells["disputed_kinds"]
    )
    # The association must be the only cause. Keep every other incoming
    # or outgoing dependency, including a different region's peer reference.
    if len(possible) != 1 or len(lost) == len(p["regions"]):
        return None
    rid = next(iter(possible))
    if links[rid] - {rid} or not steps or steps[0]["reasons"].get(rid) != [{"reason": "requested"}]:
        return None
    key = address(row)
    cell = sources.checks[key]
    if cell["errors"] or not cell["decisions"]:
        return None
    check(sources.attributes[key] == review, "Changed payment review")
    # Same native, projection, ledger, line and span bindings as for the
    # independent heading path. The unit/heading rules do not apply here.
    header_bands._bound(p, m, o, row, page, cell, review, tables)
    ids = _payment(p, m, o, d, owners, rid)
    if not ids:
        return None
    return dict(
        region_id=rid,
        native_ids=sorted(ids),
        context_ids=sorted(ids.intersection(claim["line_ids"])),
        erased_anchors=sorted(anchors),
        prior=sorted(lost),
        cell_review_sha256=m["semantic"]["refs"]["review_sha256"],
        attribute_review_sha256=tables["attribute_sha256"],
    )


def after(p, m, o, row, page, proof, lost, review, sources, steps):
    """Keep the original closure, replaying only the isolated field in its original frame."""
    w = witness(p, m, o, row, page, proof, lost, review, sources, steps)
    if not w:
        return lost
    retained = lost - {w["region_id"]}
    physical = local_isolation.isolate(p, m, o, page, retained)
    check(
        retained <= set(physical["blocked_regions"]) == physical["reasons"].keys()
        and physical["proposal_sha256"] == p["proposal_sha256"]
        and physical["training_approved"] is physical["reuse_approved"] is False,
        "Unbound payment geometry",
    )
    if set(physical["blocked_regions"]) != retained:
        return lost
    proof["absence_context"] = dict(w, physical=physical)
    return retained
