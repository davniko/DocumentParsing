"""Independent fixed heading bands on otherwise disputed pages.

The original blind cell question did not specify the unit for adjacent headings.
A later band-aware attribute read may support the same fixed group *as a region*.
Do not reinterpret free text, change an instance to primary, validate the erased
body or activate any track, absence, control or page-wide target. The caller
authenticates both source ledgers and computes ordinary component isolation first.
"""

from __future__ import annotations

import sys

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import (
    attribute_chrome,
    attribute_tables,
    cell_history,
    local_isolation,
    masks,
    recheck,
    secondary_cells,
    typography,
    verified_columns,
)

_ORIGINAL = ["compound", "dependent_role", "not_confirmed_primary"]


def modules():
    return [
        sys.modules[__name__],
        recheck,
        secondary_cells,
        *attribute_chrome.modules(),
        *attribute_tables.modules(),
        *cell_history.modules(),
        *local_isolation.modules(),
    ]


def _bound(p, m, o, row, page, cell, review, tables):
    refs = m["semantic"]["refs"]
    a, b = cell["binding"], review["binding"]
    check(
        address(a) == address(b) == address(row) == address(m) == address(refs)
        and a["task"] == recheck.TASK
        and b["task"] == recheck.ATTRIBUTE_TASK
        and a["selection"] == b["selection"] == PARENT
        and a["raster"] == b["raster"] == row["raster_sha256"] == p["raster_sha256"]
        and a["proposal_sha256"]
        == b["proposal_sha256"]
        == row["proposal_sha256"]
        == p["proposal_sha256"]
        and cell["status"] == review["status"] == "answered"
        and not (cell["errors"] or review["errors"] or row["annotation_holds"])
        and refs["call_id"] == cell["call_id"] == row["review_call_id"]
        and review["call_id"] == row["attribute_call_id"]
        and cell_history.compatible_order(cell, review)
        and refs["review_sha256"] == sha(encode(cell))
        and tables["attribute_sha256"] == sha(encode(review))
        and row["measurement"]["sha256"] == sha(encode(m))
        and row["observation"]["sha256"] == sha(encode(o))
        and row["source_decision"] == "bill_measured"
        and row["route"] == "review"
        and row["annotation_lane"] == o["annotation_lane"] == refs["arm"] in recheck.LANES
        and row["training_approved"]
        is cell["training_approved"]
        is review["training_approved"]
        is False,
        "Unbound heading reviews",
    )
    old = {r["id"]: r for r in cell["decisions"]["regions"]}
    check(
        set(old) == {s["region_id"] for s in m["semantic"]["regions"]}
        and all(
            s["second"] and all(old[s["region_id"]][k] == v for k, v in s["second"].items())
            for s in m["semantic"]["regions"]
        ),
        "Changed earlier cell reading",
    )
    return attribute_tables._bind(p, m, o, review["decisions"], page)


def _aligned(p, m, role, rid):
    # A foreign incoming role or peer disqualifies even a perfect geometric fit.
    regions = m["semantic"]["regions"]
    if (
        [r["id"] for r in p["regions"] if r["semantic_role"] == role] != [rid]
        or [q["region_id"] for q in regions if q["second"]["semantic_role"] == role] != [rid]
        or any(q["second"]["peer"] == rid for q in regions)
    ):
        return False
    q = next(q for q in regions if q["region_id"] == rid)
    atoms = [
        t
        for t in m["semantic"]["spans"]
        if t["first"]["region_id"] == rid or (t["second"] and t["second"]["region_id"] == rid)
    ]
    return (
        q["second"]["peer"] is None
        and all(
            q["fields"][k] == "matched_proposal" and q["first"][k] == q["second"][k]
            for k in ("semantic_role", "region_kind")
        )
        and bool(atoms)
        and all(
            t["second"]
            and t["first"]["region_id"] == t["second"]["region_id"] == rid
            and t["placement_status"] == "matched_proposal"
            for t in atoms
        )
    )


def _candidate(name, p, m, o, decision, proof):
    scope = proof["tables"]
    track = scope["tracks"][name]
    headers, bodies = attribute_tables._anchors(p, name)
    claim = decision["tables"][name]
    if (
        len(headers) != 1
        or len(bodies) != (0 if name == "freight" else 1)
        or track["blocked"]
        or name in scope["blocked_tracks"]
        or track["attribute_conflicts"]
        or track["observation_reasons"] != ["unconfirmed_header"]
        or track["measured_fields"]
        or claim["headings"] is not True
        or claim["present"] is not True
        or not attribute_tables._matches(headers[0], claim)
        or not (2 <= len(claim["groups"]) <= masks.TRACK_COUNT)
    ):
        return None
    h = headers[0]
    rid = h["id"]
    direct = next(r for r in decision["regions"] if r["id"] == rid)
    ids = {i for group in claim["groups"] for i in group}
    own = next(q for q in m["semantic"]["regions"] if q["region_id"] == rid)
    if (
        rid in scope["blocked_regions"]
        or proof["cells"]["reasons"].get(rid) != _ORIGINAL
        or own["second"]["instance"] != "compound"
        or own["fields"]["orientation"] != "matched_proposal"
        or not _aligned(p, m, h["semantic_role"], rid)
        or direct["basis"] != "fixed"
        or direct["static_chrome_kind"] != attribute_tables._HEADER[name]
        or not direct["line_ids"]
        or not set(direct["line_ids"]) <= ids
        or any(ids.intersection(c["line_ids"]) for c in decision["regions"] if c["id"] != rid)
        or any(
            t["present"] and ids.intersection(t["line_ids"])
            for k, t in decision["tables"].items()
            if k != name
        )
        or set(h["static_line_ids"]) != ids
        or h["clerk_line_ids"]
        or h["mixed_line_ids"]
        or h["unresolved_line_ids"]
        or not secondary_cells._observed(m, o, h, ids)
        or ids.intersection(p["diagnostics"]["conflicting_native_ids"])
        or rid in m["allocation"]["allocation_px"]
    ):
        return None
    allowed = ids.copy()
    if bodies:
        # The adjacent body is a veto, never a positive witness. Do not rely on
        # its contents or promote a mixed, interrupted or otherwise erased body.
        body = bodies[0]
        b = body["id"]
        boxes = o["screen"]["boxes"]
        x, _, right, lower = boxes[rid]
        left, upper, end, _ = boxes[b]
        if (
            b in m["allocation"]["allocation_px"]
            or body["region_kind"] != attribute_tables._BODY[name]
            or (x, right, lower) != (left, end, upper)
            or not _aligned(p, m, body["semantic_role"], b)
        ):
            return None
        allowed.update(
            t["native_idx"] for t in m["semantic"]["spans"] if t["first"]["region_id"] == b
        )
    if not set(claim["line_ids"]) <= allowed:
        return None
    return h


def _fixed_kind(p, m, o, page, decision, h, atoms, polygons):
    # Reuse the direct chrome checks, replacing only the generic primary-instance
    # condition. The row test uses both actual polygons and detector envelopes.
    target = next(r for r in decision["regions"] if r["id"] == h["id"])
    uncertain = {r["native_idx"] for r in m["variation"]["flags"]}
    uncertain.update(r["native_idx"] for r in m["variation"]["evidence"] if r["counters"])
    fixed = sorted(h["static_line_ids"])
    partition = typography._ownership(page["ocr_lines"], p["regions"])
    spans = [o["local"]["owners"]["spans"][j] for i in fixed for j in atoms[i]]
    if any(
        a["kind"] != "fixed"
        or m["semantic"]["spans"][a["semantic_index"]]["ownership_status"] != "matched_proposal"
        for a in spans
    ):
        return False
    parts = attribute_chrome._parts(m, spans, partition, uncertain)
    if not parts or parts.keys() != set(fixed):
        return False
    boxes = {i: polygons[i].tolist() for i in fixed}
    basis = attribute_chrome._kind(m, p, h, target, decision["tables"], boxes, parts, fixed)
    return basis == "aligned_heading_groups"


def _measure(p, m, o, page, atoms, candidates, decision, assets):
    _, polygons, centers = extents._geometry(page)
    inspection = verified_columns.Inspection(m, p, page, *assets())
    result = {}
    for name, h in candidates.items():
        rid = h["id"]
        spans, _, reasons, _ = verified_columns._groups(
            m, p, page, o["local"]["owners"], atoms, centers, name, h, inspection
        )
        if reasons:
            continue
        x, y, u, v = verified_columns._bounds(m, page, h)
        ids = set(h["static_line_ids"])
        if any(
            not (
                x <= polygons[i, 0] < polygons[i, 2] <= u
                and y <= polygons[i, 1] < polygons[i, 3] <= v
            )
            for i in ids
        ):
            continue
        if any(
            x < polygons[i, 2] and polygons[i, 0] < u and y < polygons[i, 3] and polygons[i, 1] < v
            for i in atoms.keys() - ids
        ):
            continue
        if not _fixed_kind(p, m, o, page, decision, h, atoms, polygons):
            continue
        result[rid] = dict(
            static_chrome_kind=h["static_chrome_kind"],
            table=name,
            role=h["semantic_role"],
            kind=h["region_kind"],
            groups=[group.copy() for group in h["table_column_headers"]],
            spans_px=spans,
            owner_indices=[j for i in sorted(ids) for j in atoms[i]],
        )
    return result


def after(p, m, o, row, page, proof, lost, review, sources):
    """Keep prior closure. Restore only physically independent fixed header regions.

    Called by writer and reader after their own closure. Only a successful
    recheck updates the proof. Other closures and exclusions stay as measured.
    """
    cells = proof["cells"]
    if (
        "compound_table_anchor" not in cells.get("page_objections", ())
        or p["role"] not in {"F", "R"}
        or review is None
        or review["decisions"] is None
        or recheck.recorded_units(review["binding"]) != "table_bands_v1"
        or review["decisions"]["missing"] != []
        or (o["alternate"] and o["alternate"]["changes"])
        or (proof.get("wall") and proof["wall"]["resolved"])
        or m["targeted"]
    ):
        return lost
    k = address(row)
    cell = sources.checks[k]
    # Reconciliation can preserve individual semantics from a rejected answer.
    # Its receipt is not the original direct read required by this exception.
    if (
        cell["errors"]
        or not cell["decisions"]
        or recheck.recorded_units(cell["binding"]) is not None
    ):
        return lost
    check(
        sources.attributes[k] == review
        and cells["blocked_regions"] == sorted(cells["reasons"])
        and set(cells["blocked_regions"]) <= lost
        and not cells["blockers"]
        and o["scope"]["page_role"] == p["page_role"]
        and m["semantic"]["page_role"]["status"] == "matched_proposal",
        "Unbound component isolation",
    )
    atoms = _bound(p, m, o, row, page, cell, review, proof["tables"])
    candidates = {}
    for name in masks.TABLES:
        h = _candidate(name, p, m, o, review["decisions"], proof)
        if h is not None:
            candidates[name] = h
    if not candidates:
        return lost
    possible = _measure(
        p,
        m,
        o,
        page,
        atoms,
        candidates,
        review["decisions"],
        lambda: (sources.ev.corpus.image(k), sources.ev.vec.get(k)),
    )
    if not possible:
        return lost
    check(possible.keys() <= lost, "Unbound prior heading exclusions")
    prior = lost - possible.keys()
    replay = local_isolation.isolate(p, m, o, page, prior)
    remaining = set(replay["blocked_regions"])
    check(
        replay["proposal_sha256"] == p["proposal_sha256"]
        and replay["reuse_approved"] is replay["training_approved"] is False
        and prior <= remaining == replay["reasons"].keys(),
        "Detached heading isolation",
    )
    if not remaining < lost:
        return lost
    kept = sorted(lost - remaining)
    reasons = {k: v for k, v in cells["reasons"].items() if k in remaining}
    proof["cells"] = dict(
        cells,
        reasons=reasons,
        blocked_regions=sorted(reasons),
        independent_headings={
            rid: dict(possible[rid], prior_reasons=cells["reasons"][rid]) for rid in kept
        },
    )
    proof["header_bands"] = dict(
        prior=sorted(lost),
        physical=replay,
        units=recheck.UNITS,
        cell_review_sha256=m["semantic"]["refs"]["review_sha256"],
        attribute_review_sha256=proof["tables"]["attribute_sha256"],
    )
    return remaining


def apply(cells, data):
    """Supply the independently observed fixed chrome on an isolated heading only."""
    for rid, evidence in cells.get("independent_headings", {}).items():
        token = data["regions"][data["region_order"].index(rid)]
        value = evidence["static_chrome_kind"]
        check(
            token["values"]["semantic_role"] == evidence["role"]
            and token["values"]["region_kind"] == evidence["kind"]
            and token["values"]["static_chrome_kind"] in (None, value)
            and value == attribute_tables._HEADER[evidence["table"]],
            "Unsupported fixed heading chrome",
        )
        token["values"]["static_chrome_kind"] = value
        token["mask"]["static_chrome_kind"] = True
