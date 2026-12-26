"""Reconcile a full blind table inventory with its hash-bound physical witnesses.

The caller authenticates the audit and the attribute ledger replay. Empty
first-pass columns alone mean neither absence nor a closed inventory. The
review asks three separate table questions, including bodies without printed
headers. Only freight has an explicit initial yes/no answer. Keep an actual
conflict separate from missing evidence and veto only the affected head.

These are conditional observations of this sheet. Dual reads share pixels,
OCR and proposed cell coordinates. They cannot certify the entire page or
grant permission to train. Output contains references and measurements only.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import pairwise

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import address, check, encode, sha

from . import attributes, masks, verified_columns, verified_columns_physical, verified_rules

_HEADER = {"cargo": "cargo_col_hdrs", "container": "cargo_col_hdrs", "freight": "freight_col_hdrs"}
_BODY = {"cargo": "cargo_canvas", "container": "container_band", "freight": "freight_table"}
_SLOT = ("k", *masks.COLUMN)


def modules():
    return [
        sys.modules[__name__],
        attributes,
        masks,
        verified_columns,
        verified_columns_physical,
        verified_rules,
        extents,
    ]


def _anchors(p, name):
    head, body = verified_columns._TABLES[name]
    return tuple(
        [r for r in p["regions"] if r["semantic_role"] == role] if role else []
        for role in (head, body)
    )


def _matches(h, t):
    return bool(
        h
        and h["table_columns_resolved"]
        and t["groups"]
        and t["region_id"] == h["id"]
        and t["groups"] == h["table_column_headers"]
    )


def needs_assets(p, m, row, decision):
    """Reuse existing authenticated gap measurements. Only measure newly agreed headers."""
    if m["semantic"]["regions"][0]["second"] is not None:
        return False
    for name in masks.TABLES:
        headers, _ = _anchors(p, name)
        if (
            len(headers) == 1
            and _matches(headers[0], decision["tables"][name])
            and row["local"]["columns"]["tables"][name]["reasons"] == ["no_second_reading"]
        ):
            return True
    return False


def _bind(p, m, row, d, page):
    local = row["local"]
    columns = local["columns"]
    check(
        address(row) == address(m)
        and row["annotation_lane"] == m["annotation_lane"]
        and row["logical_index"] == m["logical_index"]
        and row["pdf_id"] == m["pdf_id"]
        and row["proposal_sha256"] == columns["proposal_sha256"] == p["proposal_sha256"]
        and all(q["training_approved"] is q["reuse_approved"] is False for q in (row, columns))
        and type(d) is dict,
        "Detached table observations",
    )
    # Replay schema, region order, membership, native citations and flag consistency.
    raw = json.dumps({k: v for k, v in d.items() if k != "has_freight_table"}, allow_nan=False)
    check(
        attributes.validate(page, p, raw)["decisions"] == d
        and d["has_freight_table"] is d["tables"]["freight"]["present"],
        "Invalid blind table decision",
    )
    verified_columns._bind(m, p, page, local["rules"], local["owners"])
    for name in masks.TABLES:
        old = columns["tables"][name]
        masks.table(old)
        check(
            old["source_slots"] == p["masks"][name + "_columns"], "Detached prior column inventory"
        )
    return verified_columns._atoms(m, local["owners"], page)


def _empty_slots(used=None):
    return [
        dict(k=k, used=used, x_start=None, **dict.fromkeys(masks.DIVIDERS))
        for k in range(masks.TRACK_COUNT)
    ]


def _intact(d):
    return d["missing"] == [] and all(
        r["basis"] is not None and r["basis"] not in attributes._PROBLEMS for r in d["regions"]
    )


def _freight_ids(p):
    item = p["reader_evidence"]["has_freight_table"]
    if item and p["masks"]["controls"]["has_freight_table"] == "proposed":
        return set(item["line_ids"])
    return set()


def _entries(r):
    return set(r["clerk_line_ids"]) | set(r["mixed_line_ids"])


def _conflicts(p, name, headers, bodies, tables, cells, prior):
    bad = set()
    t = tables[name]
    known = p["has_freight_table"] if name == "freight" else None
    if t["present"] is not None and known is not None and t["present"] != known:
        bad.add("presence_disagreement")
    if t["present"] is True and prior["status"] == "supported_empty":
        bad.add("presence_disagreement")
    if len(headers) > 1 or len(bodies) > 1:
        bad.add("duplicate_table_anchor")
    if name in p["pixel_audit"]["internal_header_rules"]:
        bad.add("internal_header_rules")
    if any(cells[r["id"]]["basis"] in attributes._PROBLEMS for r in headers + bodies):
        bad.add("defective_anchor")
    # A reassignment contradicts the original anchor even if the answer
    # abstained about the table that the cell was taken from.
    anchors = {r["id"] for r in headers + bodies}
    old_ids = {i for r in headers for g in r["table_column_headers"] for i in g}
    for other, claim in tables.items():
        if (
            other != name
            and claim["present"]
            and (
                claim["region_id"] in anchors
                or any(old_ids.intersection(g) for g in claim["groups"] or ())
            )
        ):
            bad.add("reassigned_table_anchor")
    groups = t["groups"]
    if groups and len(groups) > masks.TRACK_COUNT:
        bad.add("column_slots_exceeded")
    if groups and t["region_id"] and t["region_id"] not in {r["id"] for r in headers}:
        bad.add("different_header_cell")
    if t["present"] is False and bodies:
        bad.add("body_reported_absent")
    for h in headers:
        old = h["table_column_headers"]
        if old:
            if t["present"] is False:
                bad.add("presence_disagreement")
            elif t["headings"] is False:
                bad.add("heading_disagreement")
            if groups and h["table_columns_resolved"] and old != groups:
                bad.add("different_groups")
            cell = cells[h["id"]]
            if cell["basis"] in {"entry_only", "blank", "dynamic", "graphic"} or cell[
                "static_chrome_kind"
            ] not in (None, _HEADER[name]):
                bad.add("header_chrome_disagreement")
        elif groups and h["table_columns_resolved"]:
            bad.add("heading_disagreement")
    return sorted(bad)


def _body(name, h, bodies, t, cells, proof):
    # A cargo body needs its own witness. A neighboring rectangle or a
    # continuation on another page is insufficient. Freight shares one box.
    if name == "freight":
        return h
    if not bodies:
        return None
    b = bodies[0]
    c = cells[b["id"]]
    joint = _entries(b).intersection(c["line_ids"], t["line_ids"])
    if (
        b["region_kind"] == _BODY[name]
        and c["basis"] in {"entry_only", "mixed", "dynamic"}
        and joint
    ):
        proof["body_citations"] = sorted(joint)
        return b
    return None


def _new_groups(name, p, m, page, h, claims, owners, atoms, centers, inspect, proof):
    """A second independent heading inventory in the absence of a fine role read.

    Do not synthesize span ownership from a cell-level attribute. Require
    every claimed native line to be stationary in the first read, independently
    grouped as a header and clear of all contrary span/variation evidence.
    """
    rid = h["id"]
    reasons = set()
    caption = next(r for r in owners["captions"] if r["region_id"] == rid)
    if not h["orientation"] == caption["orientation"] == "horizontal":
        reasons.add("unconfirmed_orientation")
    if h["region_kind"] not in verified_columns._HEADER_KINDS[name]:
        reasons.add("incompatible_header_kind")
    if name != "freight" and _entries(h):
        reasons.add("entry_in_header")
    if h["unresolved_line_ids"] or set(h["static_line_ids"]) != claims:
        reasons.add("incomplete_fixed_inventory")
    if (
        m["targeted"]
        or any(a["native_idx"] in claims for a in m["variation"]["flags"])
        or any(a["native_idx"] in claims for a in m["semantic"]["refs"]["proof_spans"])
        or any(a["native_idx"] in claims and a["counters"] for a in m["variation"]["evidence"])
    ):
        reasons.add("other_span_evidence")
    owner_indices = [i for n in sorted(claims) for i in atoms[n]]
    proof["owner_indices"] = owner_indices
    for i in owner_indices:
        a = owners["spans"][i]
        s = m["semantic"]["spans"][a["semantic_index"]]
        if not (
            a["region_id"] == rid
            and a["reasons"] == ["no_fine_class"]
            and s["first"]["kind"] == "fixed"
            and s["second"] is None
            and "fixed_numeric_counter" not in s["reasons"]
        ):
            reasons.add("contrary_ownership")
    x, y, u, v = verified_columns._bounds(m, page, h)
    spans = []
    for group in h["table_column_headers"]:
        boxes = []
        for i in group:
            box = page["ocr_lines"][i]["box_deskewed"]
            cx, cy = centers[i, :2]
            if not (x <= cx <= u and y <= cy <= v):
                reasons.add("outside_header")
            if not inspect.contrast(box):
                reasons.add("uniform_header_patch")
            boxes.append(box)
        if max(b[0] for b in boxes) >= min(b[2] for b in boxes):
            reasons.add("disjoint_stack")
        spans.append([f(b[k] for b in boxes) for k, f in enumerate((min, min, max, max))])
    proof["spans_px"] = spans
    if max(s[1] for s in spans) >= min(s[3] for s in spans):
        reasons.add("different_header_rows")
    if any(a[2] >= b[0] for a, b in pairwise(spans)):
        reasons.add("overlapping_groups")
    y1 = min(s[1] for s in spans)
    y2 = max(s[3] for s in spans)
    if any(x <= centers[i, 0] <= u and y1 <= centers[i, 1] <= y2 for i in atoms.keys() - claims):
        reasons.add("ungrouped_header_row_ink")
    bands = inspect.internal(spans)
    if bands:
        proof["internal_bands"] = bands
        reasons.add("internal_pdf_band")
    return spans, sorted(reasons)


def _measure(name, p, m, local, page, t, h, bodies, cells, atoms, centers, inspect, proof):
    prior = local["columns"]["tables"][name]
    groups = t["groups"]
    ids = {i for g in groups for i in g}
    c = cells[h["id"]]
    if not (
        c["static_chrome_kind"] == h["static_chrome_kind"] == _HEADER[name]
        and c["basis"] in {"fixed", "mixed"}
        and ids <= set(t["line_ids"])
        and ids <= set(c["line_ids"])
    ):
        return [], ["incomplete_header_citations"]
    if name == "freight" and p["has_freight_table"] is not True:
        return [], ["unconfirmed_freight"]
    if prior["status"] == "supported_groups":
        tracks = [s for s in prior["slots"] if s["used"]]
        check(
            prior["header_id"] == h["id"]
            and [s["native_ids"] for s in tracks] == groups
            and [s["k"] for s in tracks] == list(range(len(groups))),
            "Detached authenticated header",
        )
        proof.update(source="local.columns", body_id=prior["body_id"])
        return tracks, []
    if prior["reasons"] != ["no_second_reading"]:
        return [], ["unresolved_prior_evidence"]
    check(
        inspect is not None and m["semantic"]["regions"][0]["second"] is None,
        "Missing fresh column witnesses",
    )
    spans, reasons = _new_groups(
        name, p, m, page, h, ids, local["owners"], atoms, centers, inspect, proof
    )
    if reasons:
        return [], reasons
    b = _body(name, h, bodies, t, cells, proof)
    body = verified_columns._bounds(m, page, b) if b else None
    old = local["rules"]["tables"][name]["tracks"]
    check(len(old) == len(groups), "Different physical header count")
    tracks = [
        verified_columns._track(
            k, spans, p, name, q, inspect, body, dict(native_ids=list(groups[k]))
        )
        for k, q in enumerate(old)
    ]
    proof.update(source="independent_gap_probe", body_id=b["id"] if b else None, tracks=tracks)
    return tracks, []


def _legal(m, p, d, cells):
    # Positive fixed prose throughout. Disagreement about which brand or
    # title occupies the margin does not itself imply a cargo schedule.
    if not (
        _intact(d)
        and p["role"] == "L"
        and p["page_index"] > 0
        and p["page_role"] == m["semantic"]["page_role"]["second"] == "legal_terms"
        and p["has_freight_table"] is False
        and not m["semantic"]["refs"]["proof_spans"]
        and not m["rules"]["rectangles"]
        and all(
            p[n + "_columns"] == [] and d["tables"][n]["present"] is False for n in masks.TABLES
        )
    ):
        return False
    legal = set()
    for r, q in zip(p["regions"], m["semantic"]["regions"], strict=True):
        c = cells[r["id"]]
        s = q["second"]
        if not (
            s
            and s["instance"] in {"primary", "distinct", "repeat"}
            and r["static_line_ids"]
            and not _entries(r)
            and not r["unresolved_line_ids"]
            and c["basis"] in {"fixed", "issuer"}
            and r["table_columns_resolved"]
            and not r["table_column_headers"]
            and set(c["line_ids"]) <= set(r["static_line_ids"])
            and all(o["region_kind"] not in verified_columns._TABLE_KINDS for o in (r, s))
            and all(o["static_chrome_kind"] not in _HEADER.values() for o in (r, c))
        ):
            return False
        if r["semantic_role"] in verified_columns._LEGAL:
            if not (
                s["semantic_role"] == r["semantic_role"]
                and c["static_chrome_kind"] == "legal_prose"
                and r["region_kind"] == s["region_kind"] == "legal_clause"
            ):
                return False
            legal.update(r["static_line_ids"])
        elif not {r["semantic_role"], s["semantic_role"]} <= verified_columns._CHROME:
            return False
    return all(legal.intersection(t["line_ids"]) for t in d["tables"].values())


def _context(name, p, m, d, t, cells, headers, others):
    """Require positive local evidence for the alternative to a table."""
    if not _intact(d) or headers or p["role"] == "L":
        return None
    if name == "freight":
        if p["has_freight_table"] is not False or any(
            r["region_kind"] == "freight_table"
            or r["static_chrome_kind"] == "freight_col_hdrs"
            or cells[r["id"]]["static_chrome_kind"] == "freight_col_hdrs"
            or (
                q["second"]
                and (
                    q["second"]["semantic_role"] == "freight_charges"
                    or q["second"]["region_kind"] == "freight_table"
                )
            )
            for r, q in zip(p["regions"], m["semantic"]["regions"], strict=True)
        ):
            return None
        # Both explicit absence answers must cite the same identified
        # payment/total cell or the same positive cargo-only rider context.
        joint = _freight_ids(p).intersection(t["line_ids"])
        roles = {"freight_payable", "freight_totals"}
        if p["role"] == "R" and others["cargo"]["status"] == "supported_groups":
            roles.update(("cargo_header", "cargo_canvas"))
        for r, q in zip(p["regions"], m["semantic"]["regions"], strict=True):
            c = cells[r["id"]]
            ids = joint.intersection(c["line_ids"], set(r["static_line_ids"]) | _entries(r))
            if (
                ids
                and r["semantic_role"] in roles
                and (not q["second"] or q["second"]["semantic_role"] == r["semantic_role"])
            ):
                return dict(
                    source="dual_absence_context", context_id=r["id"], joint_ids=sorted(ids)
                )
    elif name == "container" and others["cargo"]["status"] == "supported_groups":
        # The primary reader has no yes/no schedule field. Demand a
        # positively allocated, separately reviewed alternative for the
        # cited data, with no possible schedule or unresolved goods rows.
        cargo = others["cargo"]["proof"]
        if not (
            cargo["body_id"]
            and not p["unresolved_record_line_ids"]
            and all(r["record_type"] != "container_row" for r in p["cargo_logical_records"])
            and all(
                q["second"]
                and q["first"]["semantic_role"] == q["second"]["semantic_role"]
                and q["first"]["semantic_role"]
                not in {None, "container_header", "container_schedule_band"}
                and all(
                    q[k]["region_kind"] not in {None, "container_band"} for k in ("first", "second")
                )
                for q in m["semantic"]["regions"]
            )
        ):
            return None
        goods = {
            i
            for r in p["cargo_logical_records"]
            if r["record_type"] == "goods_item"
            for i in r["line_ids"]
        }
        ids = goods.intersection(t["line_ids"], cells[cargo["body_id"]]["line_ids"])
        if ids:
            return dict(
                source="reviewed_goods_body", context_id=cargo["body_id"], joint_ids=sorted(ids)
            )
    return None


def _body_only(name, p, m, t, h, bodies, cells):
    b = h if name == "freight" else bodies[0] if bodies and h is None else None
    if not b or b["id"] != t["region_id"] or b["region_kind"] != _BODY[name]:
        return None
    if m["semantic"]["regions"][0]["second"] and not verified_columns._anchor(
        m, p, b["semantic_role"]
    ):
        return None
    c = cells[b["id"]]
    if not (
        c["basis"] == "entry_only"
        and not b["static_line_ids"]
        and not b["mixed_line_ids"]
        and not b["unresolved_line_ids"]
        and b["table_columns_resolved"]
        and not b["table_column_headers"]
    ):
        return None
    ids = set(b["clerk_line_ids"]).intersection(c["line_ids"], t["line_ids"])
    if name == "freight":
        if p["has_freight_table"] is not True:
            return None
        ids &= _freight_ids(p)
    else:
        ids &= {
            i
            for r in p["cargo_logical_records"]
            if r["record_type"] == ("goods_item" if name == "cargo" else "container_row")
            for i in r["line_ids"]
        }
    if ids:
        return dict(source="cited_body_without_header", body_id=b["id"], joint_ids=sorted(ids))
    return None


def _table(name, p, m, row, d, page, cells, atoms, centers, inspect, legal, others):
    local = row["local"]
    prior = local["columns"]["tables"][name]
    t = d["tables"][name]
    headers, bodies = _anchors(p, name)
    h = headers[0] if len(headers) == 1 else None
    exact = _matches(h, t)
    conflicts = _conflicts(p, name, headers, bodies, d["tables"], cells, prior)
    proof = dict(
        prior_status=prior["status"],
        header_ids=[r["id"] for r in headers],
        review_id=t["region_id"],
        review_groups=t["groups"],
        review_citations=t["line_ids"],
    )
    agreement = "exact_groups" if exact else "unconfirmed"
    if name == "freight":
        proof["joint_control_ids"] = sorted(_freight_ids(p).intersection(t["line_ids"]))
        if t["present"] is not None and t["present"] is p["has_freight_table"] and not exact:
            agreement = "presence_only"
    out = dict(
        agreement=agreement,
        status="withheld",
        present=None,
        headings=None,
        block_track=bool(conflicts),
        block_presence=name == "freight" and "presence_disagreement" in conflicts,
        conflicts=conflicts,
        reasons=[],
        slots=_empty_slots(),
        proof=proof,
    )
    if conflicts:
        return dict(out, status="conflict")
    if t["present"] is None:
        return dict(out, reasons=["review_abstained"])
    if t["headings"] is False:
        witness = None
        if p[name + "_columns"] == [] and _intact(d):
            if t["present"]:
                witness = _body_only(name, p, m, t, h, bodies, cells)
            elif legal or prior["status"] == "supported_empty":
                witness = dict(source="fixed_legal_inventory")
            else:
                witness = _context(name, p, m, d, t, cells, headers, others)
        if witness:
            proof.update(witness)
            return dict(
                out,
                status="supported_body_only" if t["present"] else "supported_absent",
                present=t["present"],
                headings=False,
                slots=_empty_slots(False),
            )
        return dict(out, reasons=["unconfirmed_body" if t["present"] else "unconfirmed_absence"])
    if not exact:
        return dict(out, reasons=["no_exact_group_inventory"])
    tracks, reasons = _measure(
        name, p, m, local, page, t, h, bodies, cells, atoms, centers, inspect, proof
    )
    if reasons:
        return dict(out, reasons=reasons)
    # A conditional count needs both complete ordered inventories, every
    # static header ID covered and every start observed. Uncertain divider
    # weight is independent of counted positions. No synthetic padding.
    ids = {i for g in t["groups"] for i in g}
    closed = (
        _intact(d)
        and set(h["static_line_ids"]) == ids
        and not h["unresolved_line_ids"]
        and all(s["x_start"] is not None for s in tracks)
    )
    proof["closed_count"] = closed
    slots = [{k: s[k] for k in _SLOT} for s in tracks]
    slots.extend(_empty_slots(False if closed else None)[len(tracks) :])
    return dict(out, status="supported_groups", present=True, headings=True, slots=slots)


def analyze(p, m, row, decision, page, *, image=None, vector=None):
    """Return seven nullable scalar slots per track, plus vetoes and provenance.

    A true block_track withdraws the existing track. A true block_presence
    withdraws the freight control. A null is only an abstention. False used
    encodes both [UNUSED] classes, never a zero x. Apply page gates separately.
    """
    atoms = _bind(p, m, row, decision, page)
    check(
        (image is None) == (vector is None)
        and (image is not None or not needs_assets(p, m, row, decision)),
        "Missing attribute table assets",
    )
    inspect = centers = None
    if image is not None:
        inspect = verified_columns_physical.Inspection(m, p, page, image, vector)
        _, _, centers = extents._geometry(page)
    cells = {r["id"]: r for r in decision["regions"]}
    legal = _legal(m, p, decision, cells)
    tables = {}
    counts = Counter()
    for name in masks.TABLES:
        t = tables[name] = _table(
            name, p, m, row, decision, page, cells, atoms, centers, inspect, legal, tables
        )
        counts[name + "/" + t["status"]] += 1
        counts.update("conflict/" + k for k in t["conflicts"])
        counts.update("reason/" + k for k in t["reasons"])
        for s in t["slots"]:
            if s["used"] is not None:
                counts["groups" if s["used"] else "unused"] += 1
                counts.update(k for k in masks.COLUMN if s[k] is not None)
    return dict(
        proposal_sha256=p["proposal_sha256"],
        decision_sha256=sha(encode(decision)),
        counts=dict(sorted(counts.items())),
        tables=tables,
        training_approved=False,
        reuse_approved=False,
    )
