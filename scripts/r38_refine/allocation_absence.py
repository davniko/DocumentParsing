"""Independent, conditional evidence for unused Flow V7 table slots.

Use on an authenticated issued allocation *before* any new positions or
controls. The caller verifies the artifact, cohort and page binding. A
paired semantic review checks proposed cells, not a second yes/no table
inventory. A full blind attribute review asks about body-only tables and
omitted cells explicitly. Never infer absence from an empty proposal alone.

A start of zero marks an absent track. Positive start closes a known ordered
heading inventory without filling any unknown divider or position. Null
leaves all slots as issued. A false control is returned only as a new claim.
"""

from __future__ import annotations

import sys

from scripts.r38_supervision.store import address, check

from . import (
    allocation_inventory,
    attribute_tables,
    attribute_targets,
    masks,
    track_scope,
    verified_columns,
)


def modules():
    return [
        sys.modules[__name__],
        *allocation_inventory.modules(),
        *track_scope.modules(),
        *attribute_tables.modules(),
        attribute_targets,
    ]


def _vote(reason, start=None, **evidence):
    return dict(start=start, reason=reason, evidence=evidence)


def _closed(name, issued, prior, p, m, d, cells):
    # Positive occupancy is measured separately from x_start. A disagreement
    # about where to put the divider cannot change an exhaustive inventory
    # of the actual printed labels.
    if d is None or prior["status"] != "supported_groups":
        return _vote("no_independent_header_inventory")
    t = d["tables"][name]
    hs, bs = attribute_tables._anchors(p, name)
    n = sum(v["values"]["used"] is True for v in issued)
    if not (
        1 < n < masks.TRACK_COUNT
        and t["present"] is True
        and t["headings"] is True
        and len(hs) == 1
        and t["groups"]
        and n == len(t["groups"])
        and attribute_tables._matches(hs[0], t)
        and not attribute_tables._conflicts(p, name, hs, bs, d["tables"], cells, prior)
    ):
        return _vote("not_matching_multi_group")
    h = hs[0]
    rid = h["id"]
    ids = {i for group in t["groups"] for i in group}
    cell = cells[rid]
    if not (
        set(h["static_line_ids"]) == ids
        and not h["unresolved_line_ids"]
        and not h["mixed_line_ids"]
        and cell["basis"] in {"fixed", "mixed"}
        and cell["static_chrome_kind"] == h["static_chrome_kind"] == attribute_tables._HEADER[name]
        and ids <= set(t["line_ids"])
        and ids <= set(cell["line_ids"])
    ):
        return _vote("open_header_inventory")
    track_scope._positive(name, p, m, prior)
    check(
        prior["header_id"] == rid and masks.table(prior) == issued, "Changed positive header prefix"
    )
    return _vote(
        "two_complete_header_inventories",
        n,
        region_id=rid,
        groups=t["groups"],
        unobserved_starts=[i for i in range(n) if not issued[i]["mask"]["x_start"]],
    )


def _legal(p, m, decisions, rows):
    # A sheet covered by identified legal print has a positive use for
    # every line. A repeated title or page counter is not a schedule.
    sem = m["semantic"]
    if (
        p["role"] != "L"
        or p["page_index"] <= 0
        or p["page_role"] != "legal_terms"
        or p["has_freight_table"] is not False
        or sem["records"]
        or sem["refs"]["proof_spans"]
        or m["rules"]["rectangles"]
        or any(p[n + "_columns"] != [] for n in masks.TABLES)
        or (decisions and not all(t["present"] is False for t in decisions["tables"].values()))
    ):
        return None
    ids = set()
    for r, q in rows:
        role = r["semantic_role"]
        if not (
            role in verified_columns._LEGAL | verified_columns._CHROME
            and q["semantic_role"] == role
            and r["static_line_ids"]
            and not r["clerk_line_ids"]
            and not r["mixed_line_ids"]
            and not r["unresolved_line_ids"]
            and not r["table_column_headers"]
            and r["table_columns_resolved"]
            and r["static_chrome_kind"] not in attribute_tables._HEADER.values()
            and all(a["region_kind"] not in verified_columns._TABLE_KINDS for a in (r, q))
        ):
            return None
        if role in verified_columns._LEGAL:
            if r["region_kind"] != "legal_clause" or q["region_kind"] != "legal_clause":
                return None
            ids.update(r["static_line_ids"])
    if not ids or not all(
        a["second"]["kind"] in {"fixed", "issuer", "counter"}
        and (a["native_idx"] not in ids or a["second"]["kind"] == "fixed")
        for a in sem["spans"]
    ):
        return None
    return sorted(ids)


def _payment(r, m, page, box, atoms, cell):
    # In the actual review the same payment location is often tagged
    # 'ref_box' by one reader and 'freight_table' by the other. Resolve
    # only the single caption + lone value anatomy. Never infer the kind.
    if not (
        r["orientation"] == "horizontal"
        and r["static_chrome_kind"] == "caption_only"
        and len(r["static_line_ids"]) == len(r["clerk_line_ids"]) == 1
        and not r["mixed_line_ids"]
        and not r["unresolved_line_ids"]
        and not r["table_column_headers"]
        and r["table_columns_resolved"]
    ):
        return None
    label, value = r["static_line_ids"][0], r["clerk_line_ids"][0]
    if cell and (
        cell["basis"] != "mixed"
        or cell["static_chrome_kind"] != "caption_only"
        or not {label, value}.intersection(cell["line_ids"])
    ):
        return None
    for i, kind in ((label, "fixed"), (value, "entry")):
        group = atoms[i]
        if (
            len(group) != 1
            or group[0]["second"]["kind"] != kind
            or group[0]["first"]["mask"] != "proposed"
        ):
            return None
    lines = page["ocr_lines"]
    x, y, u, v = box
    a, b = lines[label]["box_deskewed"], lines[value]["box_deskewed"]
    if not (a[3] <= b[1] or a[2] <= b[0]):
        return None
    inside = {
        j
        for j, t in enumerate(lines)
        if x <= (t["box_deskewed"][0] + t["box_deskewed"][2]) / 2 <= u
        and y <= (t["box_deskewed"][1] + t["box_deskewed"][3]) / 2 <= v
    }
    if inside != {label, value}:
        return None
    if any(
        x < q["box_px"][0] and q["box_px"][2] < u and y < q["box_px"][1] and q["box_px"][3] < v
        for q in m["rules"]["rectangles"]
    ):
        return None
    return [label, value]


def _freight(p, m, page, rows, issued, atoms, scaled, d, cells):
    if (
        p["has_freight_table"] is not False
        or p["masks"]["controls"]["has_freight_table"] != "proposed"
        or not p["reader_evidence"]["has_freight_table"]
    ):
        return _vote("no_explicit_first_negative")
    first = attribute_tables._freight_ids(p)
    found = []
    for r, q in rows:
        rid = r["id"]
        old = issued[rid]["values"]
        if old["region_kind"] == "freight_table" or "freight_col_hdrs" in (
            r["static_chrome_kind"],
            old["static_chrome_kind"],
            cells[rid]["static_chrome_kind"] if d else None,
        ):
            return _vote("competing_freight_cell")
        roles = {r["semantic_role"], q["semantic_role"]}
        if roles == {"freight_payable"}:
            match = _payment(r, m, page, scaled[rid], atoms, cells.get(rid))
            if not match:
                return _vote("ambiguous_payment")
            found.append((rid, match))
        elif "freight_table" in {r["region_kind"], q["region_kind"]} or roles.intersection(
            {"freight_payable", "freight_totals"}
        ):
            return _vote("other_freight_scope")
    if len(found) == 1:
        rid, ids = found[0]
        if first.intersection(ids) and (
            not d or set(d["tables"]["freight"]["line_ids"]).intersection(ids)
        ):
            return _vote("confirmed_payment_field", 0, region_id=rid, line_ids=ids, direct=bool(d))
    if d and p["role"] == "R" and p["page_role"] == "continuation_rider" and not found:
        for r, q in rows:
            if r["semantic_role"] != q["semantic_role"] or r["semantic_role"] not in {
                "cargo_header",
                "cargo_canvas",
                "container_header",
                "container_schedule_band",
            }:
                continue
            rid = r["id"]
            joint = set(cells[rid]["line_ids"]).intersection(d["tables"]["freight"]["line_ids"])
            if joint and first.intersection(joint):
                return _vote(
                    "dual_rider_context",
                    0,
                    region_id=rid,
                    line_ids=sorted(first.intersection(joint)),
                )
    return _vote("unconfirmed_negative_context")


def _container(p, m, o, data, d, rows, cells):
    # Both role readers can miss an entire equipment subtable inside a
    # cargo canvas. Never treat a cargo header citation alone as absence.
    if not d:
        return _vote("missing_schedule_inventory")
    cargo = o["local"]["columns"]["tables"]["cargo"]
    if (
        p["role"] not in ("F", "R")
        or cargo["status"] != "supported_groups"
        or sum(t["values"]["used"] is True for t in data["tables"]["cargo"]) < 2
        or not cargo["body_id"]
        or p["unresolved_record_line_ids"]
        or any(r["record_type"] == "container_row" for r in p["cargo_logical_records"])
    ):
        return _vote("uncertain_cargo_body")
    h, b = cargo["header_id"], cargo["body_id"]
    for r, q in rows:
        rid = r["id"]
        if "container_band" in (r["region_kind"], q["region_kind"]):
            return _vote("schedule_kind")
        if rid != h and (
            "cargo_header" in (r["region_kind"], q["region_kind"])
            or "cargo_col_hdrs" in (r["static_chrome_kind"], cells[rid]["static_chrome_kind"])
        ):
            return _vote("possible_internal_header")
    table = d["tables"]["cargo"]
    head = next(r for r, _ in rows if r["id"] == h)
    if not (
        table["present"] is True
        and table["headings"] is True
        and attribute_tables._matches(head, table)
        and cells[b]["basis"] in {"entry_only", "mixed", "dynamic"}
    ):
        return _vote("no_matching_goods_context")
    first = set()
    second = set()
    for record in m["semantic"]["records"]:
        for key, ids in (("first", first), ("second", second)):
            claim = record[key]
            if claim is None:
                continue
            if claim["record_type"] in (None, "container_row"):
                return _vote("unresolved_or_equipment_record")
            if claim["record_type"] == "goods_item":
                ids.update(s["native_idx"] for s in record["spans"])
    body = d["tables"]["container"]["line_ids"]
    joint = first.intersection(second, cells[b]["line_ids"])
    context = set(body).intersection(cells[b]["line_ids"] + cells[h]["line_ids"])
    if not joint or not context:
        return _vote("uncorroborated_goods_context")
    return _vote(
        "reviewed_goods_only",
        0,
        header_id=h,
        body_id=b,
        context_ids=sorted(context),
        goods_ids=sorted(joint),
    )


def _absence_context(p, m, o, data, proof, page, d, owners, issued, cells, boxes):
    if proof and (proof["erased"] or proof["erased_tracks"]):
        return "partial_local_context", None
    if (
        any(not any(t["mask"].values()) for t in issued.values())
        or o["screen"]["cardinality"]["unresolved_instances"]
    ):
        return "unresolved_instance", None
    rows = []
    for r, s in zip(p["regions"], m["semantic"]["regions"], strict=True):
        q = s["second"]
        if (
            not q
            or q["instance"] not in {"primary", "distinct", "repeat"}
            or any(t[k] is None for t in (r, q) for k in ("semantic_role", "region_kind"))
        ):
            return "incomplete_role_inventory", None
        rows.append((r, q))
    atoms = {}
    for s in m["semantic"]["spans"]:
        if (
            s["placement_status"] != "matched_proposal"
            or not s["second"]
            or s["second"]["region_id"] != s["first"]["region_id"]
        ):
            return "placement_conflict", None
        atoms.setdefault(s["native_idx"], []).append(s)
    if p["diagnostics"]["conflicting_native_ids"]:
        return "native_conflict", None
    if d and any(owners[i] != rid for rid, cell in cells.items() for i in cell["line_ids"]):
        return "attribute_placement_conflict", None
    scaled = {
        rid: [x * n for x, n in zip(box, page["deskew_wh"] * 2, strict=True)]
        for rid, box in boxes.items()
    }
    if allocation_inventory._unrepresented(m, o, scaled):
        return "unassigned_rectangle", None
    legal = (
        None
        if data["conditioning"]["values"]["has_freight_table"] is True
        else _legal(p, m, d, rows)
    )
    return None, (rows, atoms, scaled, legal)


def analyze(p, m, o, row, data, proof, review, page):
    """Report unknown tails that have explicit evidence. Never mutate any target."""
    check(
        address(row)
        == address(o)
        == address(m)
        == address(p["native_ref"])
        == (page["source_sha256"], page["source_page_index"])
        and p["proposal_sha256"]
        == row["proposal_sha256"]
        == o["proposal_sha256"]
        == m["proposal_sha256"]
        and row["source_decision"] == "bill_measured"
        and not row["annotation_holds"]
        and row["use"] == p["use"] == page["use"] == "bill"
        and row["split"] == p["split"] == page["split"] in ("train", "expansion")
        and row["annotation_lane"] == o["annotation_lane"] in ("development", "known_form")
        and row["attribute_call_id"] == (review["call_id"] if review else None)
        and p["stratum"] != "exposed"
        and row["training_approved"] is False,
        "Detached or restricted table source",
    )
    masks.validate(data)
    boxes = allocation_inventory._frame(o, row, data, proof)
    d, blocks, _ = attribute_targets.decide(p, o, review)
    masked = proof and (proof["masked_role"] or proof.get("function"))
    page_role = data["conditioning"]["values"]["page_role"]
    role = m["semantic"]["page_role"]

    def skip(reason):
        return dict(tables={n: _vote(reason) for n in masks.TABLES}, has_freight_table=None)

    if (
        masked
        or page_role is None
        or role["status"] != "matched_proposal"
        or not (role["first"] == role["second"] == page_role == p["page_role"])
        or m["targeted"]
        or (proof or row)["alternate_sha256"]
    ):
        return skip("unresolved_sheet_context")
    if review and (not d or blocks or not attribute_tables._intact(d)):
        return skip("incomplete_blind_inventory")
    if d:
        attribute_tables._bind(p, m, o, d, page)
    actors, _, owners = track_scope._links(p, m, d)
    check(
        owners.keys() == {i for i, t in enumerate(page["ocr_lines"]) if t["text"].strip()},
        "Incomplete table reading",
    )
    issued = {rid: data["regions"][i] for i, rid in enumerate(data["region_order"])}
    cells = {r["id"]: r for r in d["regions"]} if d else {}
    rejected, context = _absence_context(
        p, m, o, data, proof, page, d, owners, issued, cells, boxes
    )
    tables = {}
    for name in masks.TABLES:
        t = d["tables"][name] if d else None
        slots = data["tables"][name]
        prior = o["local"]["columns"]["tables"][name]
        if proof and (name in proof["erased_tracks"] or actors[name].intersection(proof["erased"])):
            vote = _vote("quarantined_track")
        elif slots[-1]["values"]["used"] is not None:
            vote = _vote("already_closed")
        elif slots[0]["values"]["used"] is True:
            vote = _closed(name, slots, prior, p, m, d, cells)
        elif rejected:
            vote = _vote(rejected)
        elif (
            actors[name]
            or p[name + "_columns"] != []
            or prior["status"] != "proposed_empty"
            or p["pixel_audit"]["table_evidence"][name]
            or name in p["pixel_audit"]["internal_header_rules"]
        ):
            vote = _vote("possible_table")
        elif t and t["present"] is not False:
            vote = _vote("no_explicit_blind_negative")
        else:
            rows, atoms, scaled, legal = context
            if legal:
                vote = _vote("identified_terms_print", 0, legal_ids=legal)
            elif name == "container":
                vote = _container(p, m, o, data, d, rows, cells)
            elif (
                name == "freight"
                and data["conditioning"]["values"]["has_freight_table"] is not True
            ):
                vote = _freight(p, m, page, rows, issued, atoms, scaled, d, cells)
            else:
                vote = _vote("no_supported_absence")
        tables[name] = vote
    control = (
        False
        if tables["freight"]["start"] == 0
        and data["conditioning"]["values"]["has_freight_table"] is None
        else None
    )
    return dict(tables=tables, has_freight_table=control)
