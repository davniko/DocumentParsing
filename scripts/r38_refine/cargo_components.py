"""Witness a cargo header and canvas as two *types* on a disputed cover.

The table, controls and printing remain withheld. The unit decided here
is a pair of unique, separately placed primary cells, not the correctness
of each entered value or the classification of every string inside them.
Attribution of other spans can remain unknown under A4. Neither geometry
nor any static/entered target is implied by this exception.
"""

from __future__ import annotations

from scripts.r38_supervision.store import address, check

from . import (
    attribute_tables,
    header_bands,
    local_isolation,
    masks,
    secondary_cells,
    track_scope,
    verified_columns,
)


def _empty(p, name, t, scope, actors):
    """Only citations required as context for a negative, without any actor."""
    return (
        t["present"] is t["headings"] is False
        and t["region_id"] is None
        and t["groups"] == []
        and not actors
        and not scope["region_ids"]
        and not scope["source_warnings"]
        and not scope["source_reasons"]
        and not scope["attribute_conflicts"]
        and not scope["measured_fields"]
        and scope["observation_status"] == "proposed_empty"
        and p[name + "_columns"] == []
        and p["masks"][name + "_columns"] == ["unused"] * masks.TRACK_COUNT
        and name not in p["pixel_audit"]["internal_header_rules"]
        and (name != "freight" or p["has_freight_table"] is not True)
    )


def _evidence(p, m, o, d, tables, header, body):
    """Separate region membership from a disagreement about stationery inside it."""
    h, b = header["id"], body["id"]
    pair = {h, b}
    actors, links, owners = track_scope._links(p, m, d)
    if actors["cargo"] != pair or any(links[i] - {i} for i in pair):
        return None
    own = {rid: {i for i, key in owners.items() if key == rid} for rid in pair}
    ids = own[h] | own[b]
    direct = {a["id"]: a for a in d["regions"]}
    if (
        not ids.isdisjoint(p["diagnostics"]["conflicting_native_ids"])
        or direct[h]["basis"] != "fixed"
        or direct[h]["static_chrome_kind"] != "cargo_col_hdrs"
        or direct[b]["basis"] not in {"entry_only", "mixed", "dynamic"}
        or any(not set(direct[i]["line_ids"]) <= own[i] for i in pair)
        or any(ids.intersection(a["line_ids"]) for k, a in direct.items() if k not in pair)
        or not secondary_cells._observed(m, o, header, own[h])
    ):
        return None
    for name in ("freight", "container"):
        peer = d["tables"][name]
        if pair & actors[name] or (
            ids.intersection(peer["line_ids"])
            and not _empty(p, name, peer, tables["tracks"][name], actors[name])
        ):
            return None
    cargo = d["tables"]["cargo"]
    citations = set(cargo["line_ids"])
    grouped = {i for group in cargo["groups"] for i in group}
    labels = grouped.intersection(citations, direct[h]["line_ids"])
    if not labels or not citations <= ids or not grouped <= own[h]:
        return None
    entries = attribute_tables._entries(body).intersection(citations, direct[b]["line_ids"])
    confirmed = set()
    for a in o["local"]["owners"]["spans"]:
        rid, idx = a["region_id"], a["native_idx"]
        if rid == h and (a["kind"] != "fixed" or a["reasons"]):
            return None
        if rid != b or idx not in entries:
            continue
        span = m["semantic"]["spans"][a["semantic_index"]]
        if (
            a["layout_supported"]
            and not a["reasons"]
            and a["kind"] == span["first"]["kind"] == span["second"]["kind"] == "entry"
            and span["ownership_status"] == "matched_proposal"
        ):
            confirmed.add(idx)
    if not confirmed:
        return None
    return dict(
        header=h,
        body=b,
        header_ids=sorted(labels),
        entry_ids=sorted(confirmed),
        native_ids={rid: sorted(own[rid]) for rid in sorted(pair)},
    )


def witness(p, m, o, row, page, proof, lost, review, sources):
    """Use only the original scope, before any cargo exception is applied."""
    cells = proof["cells"]
    if (
        not cells.get("page_objections")
        or p["role"] != "F"
        or not review
        or review["errors"]
        or not review["decisions"]
        or review["decisions"]["missing"] != []
        or not set(cells["independent_primaries"]) - lost
        or "unresolved_core/cargo_canvas" in cells["page_objections"]
        or p["page_index"] != 0
        or p["transport"] != "ocean"
        or p["stratum"] in {"exposed", "sparse_review"}
        or p["page_role"] != "cover_bl"
        or o["scope"]["blocks"]
        or o["scope"]["page_role"] != p["page_role"]
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
        or m["targeted"]
        or proof.get("function")
        or "maritime" in proof
        or (proof.get("wall") and proof["wall"]["resolved"])
        or (o["alternate"] and o["alternate"]["changes"])
        or cells["blockers"]
    ):
        return None
    tables = proof["tables"]
    track = tables["tracks"]["cargo"]
    d = review["decisions"]
    claim = d["tables"]["cargo"]
    if (
        track["blocked"]
        or "cargo" in tables["blocked_tracks"]
        or track["attribute_conflicts"]
        or track["observation_status"] != "supported_groups"
        or track["observation_reasons"]
        or claim["present"] is not True
        or claim["headings"] is not True
        or not 2 <= len(claim["groups"] or ()) <= masks.TRACK_COUNT
    ):
        return None
    header = verified_columns._anchor(m, p, "cargo_header")
    body = verified_columns._anchor(m, p, "cargo_canvas")
    if not header or not body or not attribute_tables._matches(header, claim):
        return None
    pair = {header["id"], body["id"]}
    boxes = o["screen"]["boxes"]
    x, _, right, bottom = boxes[header["id"]]
    left, top, end, _ = boxes[body["id"]]
    if (
        len(pair) != 2
        or bottom > top
        or max(x, left) >= min(right, end)
        or pair != set(track["region_ids"])
        or not pair <= lost
        or not pair.isdisjoint(tables["blocked_regions"])
        or not pair.isdisjoint(m["allocation"]["allocation_px"])
        or any(cells["reasons"].get(i) != ["dependent_role"] for i in pair)
        or any(
            not pair.isdisjoint(cells[k])
            for k in ("unknown_slots", "disputed_roles", "disputed_kinds")
        )
        or any(
            a["region_kind"] != a["semantic_role"]
            or not header_bands._aligned(p, m, a["semantic_role"], a["id"])
            for a in (header, body)
        )
    ):
        return None
    key = address(row)
    cell = sources.checks.get(key)
    if not cell or not cell["decisions"] or cell["errors"]:
        return None
    check(sources.attributes[key] == review, "Changed cargo review")
    header_bands._bound(p, m, o, row, page, cell, review, tables)
    src = o["local"]["columns"]["tables"]["cargo"]
    check(
        src["status"] == "supported_groups"
        and src["header_id"] == header["id"]
        and src["body_id"] == body["id"],
        "Detached cargo anchors",
    )
    track_scope._positive("cargo", p, m, src)
    result = _evidence(p, m, o, d, tables, header, body)
    if not result:
        return None
    return dict(
        result,
        prior=sorted(lost),
        cell_review_sha256=m["semantic"]["refs"]["review_sha256"],
        attribute_review_sha256=tables["attribute_sha256"],
    )


def after(p, m, o, row, page, proof, lost, review, sources):
    w = witness(p, m, o, row, page, proof, lost, review, sources)
    if not w:
        return lost
    remaining = lost - w["native_ids"].keys()
    replay = local_isolation.isolate(p, m, o, page, remaining)
    check(
        remaining <= replay["reasons"].keys() == set(replay["blocked_regions"])
        and replay["proposal_sha256"] == p["proposal_sha256"]
        and replay["training_approved"] is replay["reuse_approved"] is False,
        "Detached cargo isolation",
    )
    if set(replay["blocked_regions"]) != remaining:
        return lost
    cells = proof["cells"]
    proof["cargo_components"] = dict(w, physical=replay)
    proof["cells"] = dict(
        cells,
        cargo_types={w["header"]: "cargo_header", w["body"]: "cargo_canvas"},
        blocked_regions=sorted(remaining.intersection(cells["blocked_regions"])),
        reasons={k: v for k, v in cells["reasons"].items() if k in remaining},
    )
    return remaining


def restrict(cells, data):
    for rid, role in cells.get("cargo_types", {}).items():
        i = data["region_order"].index(rid)
        values = data["regions"][i]["values"]
        check(values["semantic_role"] == values["region_kind"] == role, "Changed cargo type")
        v = dict.fromkeys(masks.REGION)
        v.update(semantic_role=role, region_kind=role)
        data["regions"][i] = masks.token(v, masks.REGION)
