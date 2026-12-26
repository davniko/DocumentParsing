"""A veto for an unsupported singleton freight heading in a merged field view.

The caller authenticates the measurements, manifest, decisions and masked data
and enforces A5. This guard never grants a field, inserts a negative or restores
a previously erased cell. A visible title by itself can be a payment box or
remarks. The V7 contract also permits real single-column freight schedules.
"""

import sys
from itertools import pairwise

from scripts.r38_supervision.store import address, check

from . import attribute_tables, attribute_targets, masks, verified_columns, verified_rules


def modules():
    return [sys.modules[__name__], *attribute_tables.modules(), attribute_targets, masks]


def _ruled(m, page, h, headings):
    """Look for the heading and a sequence of dedicated full-width row cells.

    Use the stable, remeasured rectangles. A label over one value compartment
    also occurs on ordinary amount fields. Require repeated body rows, joined
    at exactly the same measured walls. An empty schedule can meet this test.
    """
    w, height = page["deskew_wh"]
    left, top, right, bottom = verified_columns._bounds(m, page, h)
    tol_x, tol_y = w * verified_rules._SHARED, height * verified_rules._SHARED
    owned = headings | set(h["clerk_line_ids"])
    rows = []
    for r in m["rules"]["rectangles"]:
        x, y, u, v = r["box_px"]
        if (
            abs(left - x) <= tol_x
            and abs(right - u) <= tol_x
            and y >= top - tol_y
            and v <= bottom + tol_y
        ):
            if not set(r["native_centers"]) <= owned:
                return False
            rows.append((y, v, x, u, r["native_centers"]))
        elif x >= left - tol_x and u <= right + tol_x and y >= top - tol_y and v <= bottom + tol_y:
            # An independently measured subcell can be a competing column.
            return False
    rows.sort()
    # One physical header and at least two subsequent compartments.
    return (
        len(rows) >= 3
        and abs(rows[0][0] - top) <= tol_y
        and abs(rows[-1][1] - bottom) <= tol_y
        and set(rows[0][4]) == headings
        and set(h["static_line_ids"]) == headings
        and set().union(*(row[4] for row in rows)) == owned
        and all(headings.isdisjoint(v[4]) for v in rows[1:])
        and all(a[1] == b[0] and a[2:4] == b[2:4] for a, b in pairwise(rows))
    )


def _body(page, o, h, headings, claim, cell):
    """Separate evidence for a body, including a column with open sides.

    Require distinct, vertically separated entered rows below the heading.
    A single term, note or total cannot supply a repeating axis. The full
    sheet table review must cite those entries in this very compartment.
    """
    entries = set(h["clerk_line_ids"]).intersection(claim["line_ids"], cell["line_ids"])
    confirmed = set()
    for atom in o["local"]["owners"]["spans"]:
        i = atom["native_idx"]
        if i not in entries:
            continue
        if not (
            atom["layout_supported"] and atom["kind"] == "entry" and atom["region_id"] == h["id"]
        ):
            return False
        confirmed.add(i)
    boxes = page["ocr_lines"]
    below = max(boxes[i]["box_deskewed"][3] for i in headings)
    rows = [boxes[i]["box_deskewed"] for i in confirmed]
    return (
        len(rows) >= 2
        and min(b[1] for b in rows) >= below
        and max(b[0] for b in rows) < min(b[2] for b in rows)
        and all(a[3] <= b[1] for a, b in pairwise(sorted(rows, key=lambda r: r[1])))
    )


def _context(p, m, o, page, h, decision):
    headings = set(h["table_column_headers"][0])
    source = o["local"]["columns"]["tables"]["freight"]
    primary = (
        source["status"] == "supported_groups"
        and source["header_id"] == h["id"]
        and verified_columns._anchor(m, p, "freight_charges") is h
    )
    grid = _ruled(m, page, h, headings)
    if decision is None:
        if primary and grid:
            return True, True, "measured_freight_rows"
        return False, False, "no_independent_freight_body"

    attribute_tables._bind(p, m, o, decision, page)
    claim = decision["tables"]["freight"]
    cells = {c["id"]: c for c in decision["regions"]}
    cell = cells[h["id"]]
    conflicts = set(
        attribute_tables._conflicts(p, "freight", [h], [], decision["tables"], cells, source)
    )
    if conflicts - {"heading_disagreement", "different_groups", "header_chrome_disagreement"}:
        return False, False, "conflicting_freight_anchor"
    if claim["present"] is None:
        ok = primary and grid and not conflicts
        return ok, ok, "measured_freight_rows" if ok else "unconfirmed_freight_body"
    if claim["region_id"] != h["id"]:
        return False, False, "no_independent_freight_anchor"
    body = _body(page, o, h, headings, claim, cell)
    exact = (
        not conflicts
        and attribute_tables._matches(h, claim)
        and cell["static_chrome_kind"] == "freight_col_hdrs"
        and cell["basis"] in ("fixed", "mixed")
        and headings <= set(cell["line_ids"]) & set(claim["line_ids"])
    )
    if exact and (grid or body):
        return True, True, "measured_freight_rows" if grid else "reviewed_freight_body"
    if body or (grid and primary):
        return False, True, "body_without_confirmed_group"
    return False, False, "no_independent_freight_body"


def analyze(p, m, o, row, data, proof, review, page):
    """Return only withdrawals for an existing K=1 freight hypothesis."""

    def result(track, presence, reason):
        return dict(mask_track=track, mask_presence=presence, reason=reason)

    # Count the source groups, never a truncated view of a multicolumn table.
    slots = data["tables"]["freight"]
    track = slots[0]["values"]["used"] is True
    if len(p["freight_columns"] or ()) != 1:
        check(
            not track or slots[1]["values"]["used"] is True, "Singleton view detached from source"
        )
        return result(False, False, "outside_singleton")
    presence = data["conditioning"]["values"]["has_freight_table"] is True
    check(
        address(row)
        == address(m)
        == address(o)
        == address(p["native_ref"])
        == (page["source_sha256"], page["source_page_index"])
        and row["proposal_sha256"]
        == p["proposal_sha256"]
        == o["proposal_sha256"]
        == m["proposal_sha256"]
        and row["attribute_call_id"] == (review["call_id"] if review is not None else None)
        and (review is None or review["binding"]["task"] == "attribute_review")
        and len(slots) == masks.TRACK_COUNT
        and not any(s["values"]["used"] is True for s in slots[1:]),
        "Detached singleton freight evidence",
    )
    if not track and not presence:
        return result(False, False, "already_withheld")
    headers, _ = attribute_tables._anchors(p, "freight")
    if len(headers) != 1:
        return result(track, presence, "ambiguous_freight_anchor")
    h = headers[0]
    if (
        p["has_freight_table"] is not True
        or not h["table_columns_resolved"]
        or len(h["table_column_headers"]) != 1
        or not h["table_column_headers"][0]
        or h["region_kind"] != "freight_table"
        or h["mixed_line_ids"]
        or h["unresolved_line_ids"]
        or "freight" in p["pixel_audit"]["internal_header_rules"]
        or (proof and (h["id"] in proof["erased"] or "freight" in proof["erased_tracks"]))
    ):
        return result(track, presence, "unresolved_freight_anchor")
    d, _, _ = attribute_targets.decide(p, o, review)
    group_ok, presence_ok, reason = _context(p, m, o, page, h, d)
    return result(track and not group_ok, presence and not presence_ok, reason)
