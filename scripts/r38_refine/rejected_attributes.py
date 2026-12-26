"""Replay locally verifiable objections in rejected attribute answers.

An invalid answer is never a source of positive labels. A locally identifiable
dispute still needs resolution. Only a complete, separately verified heading
band can settle an earlier compound report here. Missing blank compartments
are recorded for the inventory audit and cannot certify a negative slot.
An earlier, physically supported center reading may veto only a marginal
left extension. It never supplies a replacement value or removes the cell.
"""

from __future__ import annotations

import json

from scripts.r38_supervision.store import address, check, encode, sha

from . import attribute_chain, attributes, verified_columns

BLOCK = "rejected_attribute_conflict"


def _band(p, m, old, new, rid):
    """All three inventories must agree on every owned line and its column."""
    if not new or new["missing"] != []:
        return False
    r = next(c for c in p["regions"] if c["id"] == rid)
    names = [name for name, role in attributes._ANCHOR.items() if r["semantic_role"] == role]
    if len(names) != 1 or not r["table_columns_resolved"]:
        return False
    name = names[0]
    groups = r["table_column_headers"]
    ids = {i for g in groups for i in g}
    if not ids or ids != set(map(int, r["ownership_confidence_mask"])):
        return False
    q = next(c for c in m["semantic"]["regions"] if c["region_id"] == rid)
    other = q["second"]
    if (
        not other
        or q["status"] != "matched_proposal"
        or q["unresolved"]
        or other["instance"] != "primary"
        or other["peer"] is not None
        or not all(r[h] and r[h] == other[h] for h in ("semantic_role", "region_kind"))
    ):
        return False
    seen = set()
    for a in m["semantic"]["spans"]:
        b = a["second"]
        if a["native_idx"] in ids:
            if not (
                b
                and a["first"]["region_id"] == b["region_id"] == rid
                and a["placement_status"] == "matched_proposal"
                and a["first"]["kind"] == b["kind"] == "fixed"
            ):
                return False
            seen.add(a["native_idx"])
        elif b and b["region_id"] == rid:
            return False
    if seen != ids:
        return False
    for answer in (old, new):
        table = answer["tables"][name]
        if (
            table["region_id"] != rid
            or table["present"] is not True
            or table["headings"] is not True
            or table["groups"] != groups
            or any(
                t["region_id"] == rid
                or not ids.isdisjoint(t["line_ids"])
                or any(not ids.isdisjoint(g) for g in t["groups"] or ())
                for key, t in answer["tables"].items()
                if key != name
            )
        ):
            return False
    before, after = (next(c for c in a["regions"] if c["id"] == rid) for a in (old, new))
    return (
        before["basis"] == "compound"
        and bool(before["line_ids"])
        and set(before["line_ids"]) <= set(after["line_ids"]) <= ids
        and after["basis"] == "fixed"
        and after["static_chrome_kind"]
        == r["static_chrome_kind"]
        == ("freight_col_hdrs" if name == "freight" else "cargo_col_hdrs")
    )


def _independent_band(rid, lines, box, old, new, errors):
    """When another table failed, require a complete, physically disjoint citation set.

    Called after _band established that exactly one table uses this ID, both
    reads have the same groups and there are no other claims on their IDs.
    """
    name = next(k for k, t in old["tables"].items() if t["region_id"] == rid)
    if name in errors or old["missing"] != []:
        return False
    for answer in (old, new):
        table = answer["tables"][name]
        ids = {i for group in table["groups"] for i in group}
        if set(table["line_ids"]) != ids:
            return False
        elsewhere = {i for r in answer["regions"] if r["id"] != rid for i in r["line_ids"]}
        for key, t in answer["tables"].items():
            if key != name:
                elsewhere.update(t["line_ids"])
                elsewhere.update(i for group in t["groups"] or () for i in group)
        if any(i not in lines or i in ids or attributes._cited([i], lines, box) for i in elsewhere):
            return False
    return True


def _center_objections(p, m, page, lines, boxes, old, new):
    """Look for a credible competing alignment of the very same printed row.

    Apply the native half-row centering tolerance and full row of clearance
    on each side used by allocation_captions. The independent left extension
    requires a bias beyond one pixel. Exclude the verified left footprint
    entirely. This is negative evidence even if the eventual image pass
    cannot isolate the ink, so never use it to certify a positive alignment.
    """
    objections = {}
    if not new:
        return objections
    for r, prior, final in zip(p["regions"], old["regions"], new["regions"], strict=True):
        if not (
            prior["caption_placement"] == "top_center"
            and final["caption_placement"] == r["caption_placement"] == "top_left"
            and prior["static_chrome_kind"]
            == final["static_chrome_kind"]
            == r["static_chrome_kind"]
            == "caption_only"
            and prior["basis"] == final["basis"] in ("fixed", "mixed")
            and sorted(prior["line_ids"]) == sorted(final["line_ids"])
            and r["orientation"] == "horizontal"
            and len(r["static_line_ids"]) == 1
            and not r["mixed_line_ids"]
            and r["static_line_ids"][0] in prior["line_ids"]
        ):
            continue
        rid, j = r["id"], r["static_line_ids"][0]
        check(prior["id"] == final["id"] == rid, "Detached caption objection")
        errors = set()
        attributes._cell(prior, lines, boxes[rid], errors, set())
        if errors:
            continue
        typed = next(t for t in m["typography"]["lines"] if t["native_idx"] == j)
        check(typed["id"] == rid, "Detached caption polygon")
        x, y, u, v = bounds = verified_columns._bounds(m, page, r)
        a, b, c, d = rect = typed["polygon_box_px"]
        left, right, height = a - x, u - c, d - b
        if (
            y <= b < d <= v
            and b + d < y + v
            and a < (x + u) / 2 < c
            and 1 < (right - left) / 2 <= height / 2
            and min(left, right) > height + 1
        ):
            objections[rid] = dict(native_idx=j, bounds_px=bounds, polygon_px=rect)
    return objections


def _inspect(p, m, page, lines, boxes, old, new):
    by_id = {r["id"]: r for r in old["regions"]}
    closed = (
        {r["id"] for r in new["regions"] if r["basis"] in attributes._PROBLEMS} if new else set()
    )
    held, settled, invalid, tracks = set(), set(), set(), set()
    claimed = set()
    table_errors = set()
    for name, t in old["tables"].items():
        errors = set()
        attributes._table(name, t, boxes, by_id, lines, claimed, errors, set())
        if errors:
            table_errors.add(name)
            continue
        u = new["tables"][name] if new else None
        prior = t["present"]
        if prior is not None and (
            (u and u["present"] is not None and u["present"] != prior)
            or (
                name == "freight"
                and p["has_freight_table"] is not None
                and p["has_freight_table"] != prior
            )
            or (not prior and bool(p[name + "_columns"]))
            or (
                u
                and u["groups"]
                and t["groups"]
                and (u["region_id"] != t["region_id"] or u["groups"] != t["groups"])
            )
        ):
            tracks.add(name)
    for rid, r in by_id.items():
        if rid in closed or r["basis"] not in attributes._PROBLEMS:
            continue
        errors = set()
        attributes._cell(r, lines, boxes[rid], errors, set())
        if errors:
            invalid.add(rid)
        if (
            not errors
            and _band(p, m, old, new, rid)
            and (
                not table_errors
                or _independent_band(rid, lines, boxes[rid], old, new, table_errors)
            )
        ):
            settled.add(rid)
        else:
            held.add(rid)
    missing_errors = set()
    attributes._missing(old["missing"], page, lines, missing_errors, set())
    missing = old["missing"] or []
    if missing and not missing_errors and not (new and new["missing"]):
        # A proposed omission can implicate an assigned native line.
        # Separately proposed empty space never proves an existing label wrong.
        disputed = {str(i) for x in missing for i in x["line_ids"]}
        held.update(
            r["id"] for r in p["regions"] if not disputed.isdisjoint(r["ownership_confidence_mask"])
        )
    return dict(
        blocked_regions=sorted(held),
        blocked_tracks=sorted(tracks),
        verified_bands=sorted(settled),
        invalid_cell_citations=sorted(invalid),
        missing_reports=len(missing),
        invalid_missing=bool(missing_errors),
    )


def analyze(p, m, page, review, rejected):
    """The evidence reader already authenticated every response against the ledger."""
    if not rejected:
        check(
            not review
            or (
                not review["previous_attempt"]
                and (not review["errors"] or review["status"] != "answered")
            ),
            "Missing rejected response",
        )
        return None
    chain = attribute_chain.attempts(review)
    failed = [r for r in chain if r["status"] == "answered" and r["errors"]]
    check(
        failed
        and {r["call_id"] for r in failed} == rejected.keys()
        and address(m) == address(p["native_ref"])
        and m["proposal_sha256"] == p["proposal_sha256"]
        and all(
            address(r["binding"]) == address(m)
            and r["binding"]["proposal_sha256"] == p["proposal_sha256"]
            for r in chain
        ),
        "Detached rejection history",
    )
    lines, boxes = attributes._bind(page, p)
    attempts = []
    held, tracks = set(), set()
    for row in failed:
        raw = rejected[row["call_id"]]
        check(sha(encode(raw)) == row["response_sha256"], "Changed rejected response")
        errors = attributes.validate(page, p, raw["content"])["errors"]
        check(errors == row["errors"], "Changed rejection basis")
        rec = dict(call_id=row["call_id"], response_sha256=row["response_sha256"], errors=errors)
        if not set(errors) & {
            "missing_content",
            "malformed_or_duplicate_json",
            "schema_mismatch",
            "region_set",
        }:
            old = attributes.Review.model_validate(
                json.loads(raw["content"], object_pairs_hook=attributes.reader._read_json)
            ).model_dump()
            rec.update(_inspect(p, m, page, lines, boxes, old, review["decisions"]))
            centers = _center_objections(p, m, page, lines, boxes, old, review["decisions"])
            if centers:
                rec["center_objections"] = centers
            held.update(rec["blocked_regions"])
            tracks.update(rec["blocked_tracks"])
        attempts.append(rec)
    return dict(
        attempts=attempts,
        proposal_sha256=p["proposal_sha256"],
        review_sha256=sha(encode(review)),
        blocked_regions=sorted(held),
        blocked_tracks=sorted(tracks),
        training_approved=False,
    )


def conflicts(row):
    history = row.get("attribute_history")
    if history is None:
        return (), ()
    check(
        history["proposal_sha256"] == row["proposal_sha256"]
        and history["training_approved"] is False
        and history["attempts"]
        and all(
            history[key] == sorted({x for a in history["attempts"] for x in a.get(key, ())})
            for key in ("blocked_regions", "blocked_tracks")
        )
        and set(history["blocked_tracks"]) <= attributes._ANCHOR.keys(),
        "Unbound rejected attribute constraints",
    )
    return history["blocked_regions"], history["blocked_tracks"]


def centered(row):
    """Placement-only holds cannot participate in cell or track closure."""
    history = row.get("attribute_history")
    if history is None:
        return set()
    check(
        history["proposal_sha256"] == row["proposal_sha256"]
        and history["training_approved"] is False
        and history["attempts"],
        "Unbound caption objection",
    )
    return {rid for a in history["attempts"] for rid in a.get("center_objections", {})}


def verify_masks(row, result):
    """Check that downstream additions did not reopen an unresolved dispute."""
    regions, tracks = conflicts(row)
    placements = centered(row)
    if not regions and not tracks and not placements:
        return
    data = result["targets"]
    for rid in placements:
        cell = data["regions"][data["region_order"].index(rid)]
        check(
            cell["mask"]["caption_placement"] is False
            and cell["values"]["caption_placement"] is None,
            "Unresolved prior caption objection",
        )
    for rid in regions:
        check(
            rid in data["region_order"]
            and not any(data["regions"][data["region_order"].index(rid)]["mask"].values())
            and rid not in result["bounds"]
            and rid not in result["drawn"]
            and all(v is None for v in result["border_present"][rid].values()),
            "Unresolved prior cell objection",
        )
    for name in tracks:
        check(
            not any(any(t["mask"].values()) for t in data["tables"][name])
            and all(v is None for q in result["divider_present"][name] for v in q.values())
            and (name != "freight" or not data["conditioning"]["mask"]["has_freight_table"]),
            "Unresolved prior track objection",
        )
