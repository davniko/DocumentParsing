"""A3/A5 observations for the three seven-slot Flow column tracks.

A supported group is a measured, coherent native header under the recorded
grouping. A second role and ownership reading is *not* a second column index
reading. Only explicit compatible crop indices supply that extra evidence.
Never turn an unobserved suffix or an unreviewed [] into unused supervision.
Masks refer to these conditional observations only. They are not page release.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise

from scripts.r38_supervision import controls, extents, pixels
from scripts.r38_supervision.store import address, check

from . import verified_rules
from .verified_columns_physical import Inspection

_TABLES = pixels._TABLES
_CAPACITY = 7
_HEADER_KINDS = {
    "cargo": {"cargo_header"},
    "container": {"cargo_header", "container_band"},
    "freight": {"freight_table"},
}
_TABLE_KINDS = {"cargo_header", "cargo_canvas", "container_band", "freight_table"}
_LEGAL = {"legal_col_1", "legal_col_2", "legal_col_3", "legal_prose"}
_CHROME = {
    "document_title",
    "brand_logo",
    "carrier_header_info",
    "page_number",
    "margin_sidebar",
    "other_static_box",
}


def needs_assets(row, proposal):
    """Skip raster/vector reads when the page cannot support a measured group."""
    s = row["semantic"]
    return bool(s and s["regions"][0]["second"] and any(proposal[t + "_columns"] for t in _TABLES))


def _bind(row, p, page, rules, owners):
    verified_rules._bind(row, p, page)
    check(
        rules["proposal_sha256"] == p["proposal_sha256"]
        and all(x["reuse_approved"] is x["training_approved"] is False for x in (rules, owners))
        and address(row) == address(p["native_ref"])
        and p["native_ref"]["record_sha256"] == controls._raw_hash(page)
        and (p["regions"] is None)
        == (rules["tables"] is None)
        == (row["semantic"] is None)
        == (owners["spans"] is None),
        "Detached column inputs",
    )
    if p["regions"] is None:
        return
    s = row["semantic"]
    check(
        s["reuse_approved"] is s["training_approved"] is False
        and s["refs"]["proposal_sha256"] == p["proposal_sha256"]
        and s["refs"]["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and address(s["refs"]) == address(row)
        and [r["id"] for r in p["regions"]]
        == [q["region_id"] for q in s["regions"]]
        == [q["region_id"] for q in owners["captions"]]
        and len({r["second"] is None for r in s["regions"]}) == 1
        and all(
            all(q["first"][k] == r[k] for k in ("semantic_role", "orientation", "region_kind"))
            for r, q in zip(p["regions"], s["regions"], strict=True)
        ),
        "Detached column role reading",
    )
    vertical = list(verified_rules._vertical(row["rules"]))
    for name in _TABLES:
        check(
            rules["tables"][name] == verified_rules._table(p, name, vertical, page["deskew_wh"][0]),
            "Detached column proof",
        )


def _atoms(row, owners, page):
    semantic = row["semantic"]["spans"]
    lines = page["ocr_lines"]
    groups = defaultdict(list)
    for i, atom in enumerate(owners["spans"]):
        j = atom["semantic_index"]
        check(type(j) is int and 0 <= j < len(semantic), "Invalid column owner reference")
        s = semantic[j]
        n = atom["native_idx"]
        check(
            n == s["native_idx"]
            and atom["region_id"] == s["first"]["region_id"]
            and s["start"] <= atom["start"] < atom["end"] <= s["end"] <= len(lines[n]["text"]),
            "Detached column owner",
        )
        groups[n].append(i)
    check(
        groups.keys() == {line["native_idx"] for line in lines if line["text"].strip()},
        "Incomplete column owners",
    )
    for n, indices in groups.items():
        end = 0
        text = lines[n]["text"]
        for i in indices:
            atom = owners["spans"][i]
            check(
                end <= atom["start"] and not text[end : atom["start"]].strip(),
                "Broken column partition",
            )
            end = atom["end"]
        check(not text[end:].strip(), "Missing column suffix")
    return groups


def _stationery(indices, owners, row, region):
    for i in indices:
        atom = owners["spans"][i]
        other = row["semantic"]["spans"][atom["semantic_index"]]["second"]
        if not (
            atom["region_id"] == region
            and atom["layout_supported"]
            and atom["kind"] in {"fixed", "issuer"}
            and other
            and other["region_id"] == region
            and other["kind"] == atom["kind"]
        ):
            return False
    return True


def _empty(row, p, owners):
    """A narrow supported negative: two readings of a legal back and its print."""
    s = row["semantic"]
    if not (
        s["page_role"]["first"] == s["page_role"]["second"] == p["page_role"] == "legal_terms"
        and p["page_index"] > 0
        and p["has_freight_table"] is False
        and all(p[name + "_columns"] == [] for name in _TABLES)
        and all(
            r["table_columns_resolved"]
            and not r["table_column_headers"]
            and r["static_chrome_kind"] not in {"cargo_col_hdrs", "freight_col_hdrs"}
            for r in p["regions"]
        )
        and not p["pixel_audit"]["internal_header_rules"]
        and all(
            a["layout_supported"] and a["kind"] in {"fixed", "issuer", "counter"}
            for a in owners["spans"]
        )
    ):
        return False
    if row["targeted"] and (
        row["targeted"]["headers"]
        or any(
            x["semantic_role"]["status"] not in {"not_requested", "compatible"}
            or (x["focus"] and x["focus"]["relation"] not in {"alone", "distinct", "repeat"})
            for x in row["targeted"]["regions"]
        )
    ):
        return False
    legal = set()
    for r in s["regions"]:
        q = r["second"]
        role = r["first"]["semantic_role"]
        if (
            not q
            or role not in _LEGAL | _CHROME
            or role != q["semantic_role"]
            or r["first"]["region_kind"] in _TABLE_KINDS
            or q["region_kind"] in _TABLE_KINDS
            or q["instance"] not in {"primary", "distinct", "repeat"}
        ):
            return False
        if role in _LEGAL:
            legal.add(r["region_id"])
    return any(a["region_id"] in legal and a["kind"] == "fixed" for a in owners["spans"])


def _anchor(row, p, role):
    first = [r for r in p["regions"] if r["semantic_role"] == role]
    revised = [
        q
        for q in row["semantic"]["regions"]
        if q["second"] and q["second"]["semantic_role"] == role
    ]
    if len(first) != 1 or len(revised) != 1:
        return None
    r = first[0]
    q = revised[0]
    if (
        q["region_id"] != r["id"]
        or q["second"]["instance"] != "primary"
        or q["second"]["peer"] is not None
    ):
        return None
    for other in row["semantic"]["regions"]:
        if other["second"] and other["second"]["peer"] == r["id"]:
            return None
    if row["targeted"]:
        for item in row["targeted"]["regions"]:
            match = item["region_id"] == r["id"]
            focus = item["focus"]
            if match and item["semantic_role"]["status"] not in {"compatible", "not_requested"}:
                return None
            if focus and (
                (focus["semantic_role"] == role) != match
                or (match and focus["relation"] != "alone")
                or focus["peer"] == r["id"]
            ):
                return None
    return r


def _headers(row, rid, claims):
    seen = set()
    reasons = set()
    target = row["targeted"]
    if target:
        for record in target["headers"]:
            first, focus = record["first"], record["focus"]
            if not any(x and x["region_id"] == rid for x in (first, focus)):
                continue
            if record["status"] == "compatible":
                i = target["spans"][record["span_index"]]["native_idx"]
                check(
                    first["column"] == claims[i] == record["candidate"] == focus["column"],
                    "Detached focus column",
                )
                seen.add(i)
            elif record["status"] != "no_header_claim":
                reasons.add("column_" + record["status"])
    return seen, reasons


def _bounds(row, page, r):
    return row["allocation"]["allocation_px"].get(
        r["id"],
        [v * n for v, n in zip(r["box_norm_canonical"], page["deskew_wh"] * 2, strict=True)],
    )


def _groups(row, p, page, owners, atoms, centers, name, r, inspect):
    groups = r["table_column_headers"]
    claims = {i: k for k, g in enumerate(groups) for i in g}
    rid = r["id"]
    check(
        r["table_columns_resolved"]
        and len(groups) == len(p[name + "_columns"])
        and len(claims) == sum(map(len, groups))
        and all(groups)
        and all(type(i) is int and i in atoms for i in claims),
        "Invalid native column group",
    )
    focused, reasons = _headers(row, rid, claims)
    read = next(q["second"] for q in row["semantic"]["regions"] if q["region_id"] == rid)
    caption = next(q for q in owners["captions"] if q["region_id"] == rid)
    if not (r["orientation"] == read["orientation"] == caption["orientation"] == "horizontal"):
        reasons.add("unsupported_header_direction")
    if not {r["region_kind"], read["region_kind"]} <= _HEADER_KINDS[name]:
        reasons.add("inconsistent_header_kind")
    if name == "freight" and p["has_freight_table"] is not True:
        reasons.add("freight_control_disagreement")
    if name != "freight" and (r["mixed_line_ids"] or r["clerk_line_ids"]):
        reasons.add("entry_in_header")
    if r["static_chrome_kind"] != ("freight_col_hdrs" if name == "freight" else "cargo_col_hdrs"):
        reasons.add("inconsistent_chrome")
    left, top, right, bottom = _bounds(row, page, r)
    spans = []
    for group in groups:
        boxes = []
        for i in group:
            line = page["ocr_lines"][i]
            x, y = centers[i, :2]
            if not (left <= x <= right and top <= y <= bottom):
                reasons.add("outside_header")
            if not (
                i in r["static_line_ids"]
                and i in caption["stationery_line_ids"]
                and _stationery(atoms[i], owners, row, rid)
            ):
                reasons.add("unconfirmed_header_print")
            if not inspect.contrast(line["box_deskewed"]):
                reasons.add("uniform_header_patch")
            boxes.append(line["box_deskewed"])
        if max(b[0] for b in boxes) >= min(b[2] for b in boxes):
            reasons.add("disjoint_stack")
        spans.append([f(b[k] for b in boxes) for k, f in enumerate((min, min, max, max))])
    if max(s[1] for s in spans) >= min(s[3] for s in spans):
        reasons.add("different_header_rows")
    if any(a[2] >= b[0] for a, b in pairwise(spans)):
        reasons.add("overlapping_groups")
    y1 = min(s[1] for s in spans)
    y2 = max(s[3] for s in spans)
    if any(
        left <= x <= right and y1 <= y <= y2
        for i, (x, y) in enumerate(centers[:, :2])
        if i in atoms and i not in claims
    ):
        reasons.add("ungrouped_header_row_ink")
    conflicts = inspect.internal(spans)
    if conflicts:
        reasons.add("internal_pdf_band")
    return spans, focused, reasons, conflicts


def _slot(k, used=None, x=None, hdr=None, body=None, **proof):
    values = dict(used=used, x_start=x, hdr_left_divider=hdr, body_left_divider=body)
    return dict(k=k, **values, masks={k: v is not None for k, v in values.items()}, **proof)


def _track(k, spans, p, name, old, inspect, body, proof):
    width = p["deskew_wh"][0]
    anchor = spans[k][0] / width
    col = p[name + "_columns"][k]
    if not k:
        check(
            col["x_start"] == anchor
            and col["hdr_left_divider"] == col["body_left_divider"] == "none",
            "Detached initial anchor",
        )
        return _slot(k, True, anchor, "none", "none", basis="first_text_anchor", **proof)
    raw = p["pixel_audit"]["table_evidence"][name][k - 1]
    # Preserve the original search margin around tight header OCR envelopes.
    gap = [round(spans[k - 1][2] - 2, 3), round(spans[k][0] + 2, 3)]
    segments = {}
    for section in ("header", "body"):
        e = raw[section]
        if "search_px" in e:
            check(e["search_px"] == gap, "Detached column gap")
        if section == "body" and body is None:
            segments[section] = dict(status="unconfirmed_body", weight=None)
        elif (
            section == "body"
            and "search_px" in e
            and not (
                body[0] <= gap[0] < gap[1] <= body[2]
                and body[1] <= e["span_px"][0] < e["span_px"][1] <= body[3]
            )
        ):
            segments[section] = dict(status="outside_body", weight=None)
        else:
            segments[section] = inspect.segment(e, old[section])
    x = col["x_start"]
    drawn = [raw[s]["measured_px"] for s in segments if raw[s]["status"] == "observed"]
    basis = None
    if not drawn:
        check(x == anchor, "Detached open start")
        if all(s["status"] == "open_gap" for s in segments.values()):
            basis = "open_text_anchor"
    elif x is not None and all(
        abs(x * width - y) <= min(verified_rules._PIXEL, verified_rules._SHARED * width)
        for y in drawn
    ):
        if any(s["status"] in {"paired_raster", "pdf_and_raster"} for s in segments.values()):
            basis = "stroke_center"
    return _slot(
        k,
        True,
        x if basis else None,
        segments["header"]["weight"],
        segments["body"]["weight"],
        segments=segments,
        basis=basis,
        **proof,
    )


def _table(row, p, page, rules, owners, atoms, centers, name, inspect, empty):
    header_role, body_role = _TABLES[name]
    out = dict(
        header_id=None,
        body_id=None,
        source_slots=list(p["masks"][name + "_columns"]),
        slots=[_slot(k) for k in range(_CAPACITY)],
        reasons=[],
    )
    if not row["semantic"]:
        return dict(out, status="reader_failed", reasons=["reader_failed"])
    table = rules["tables"][name]
    out["source_status"] = table["status"]
    if name in p["pixel_audit"]["internal_header_rules"]:
        return dict(out, status="unresolved", reasons=["internal_header_rules"])
    if table["tracks"] is None:
        return dict(out, status="unresolved", reasons=["unresolved_source_table"])
    if not table["tracks"]:
        if empty:
            return dict(
                out,
                status="supported_empty",
                slots=[_slot(k, False, basis="legal_back") for k in range(_CAPACITY)],
            )
        return dict(out, status="proposed_empty", reasons=["no_supported_absence"])
    header = _anchor(row, p, header_role)
    if header is None:
        reason = (
            "unconfirmed_header" if row["semantic"]["regions"][0]["second"] else "no_second_reading"
        )
        return dict(out, status="disputed_groups", reasons=[reason])
    out["header_id"] = header["id"]
    check(inspect is not None, "Missing column assets")
    spans, focused, reasons, conflicts = _groups(
        row, p, page, owners, atoms, centers, name, header, inspect
    )
    if reasons:
        return dict(
            out, status="disputed_groups", reasons=sorted(reasons), internal_bands=conflicts
        )
    body = _anchor(row, p, body_role) if body_role else header
    bounds = None
    if body is not None:
        out["body_id"] = body["id"]
        bounds = _bounds(row, page, body)
    else:
        out["reasons"].append("unconfirmed_body")
    groups = header["table_column_headers"]
    for k, g in enumerate(groups):
        proof = dict(
            native_ids=list(g),
            box_px=spans[k],
            owner_indices=[i for n in g for i in atoms[n]],
            crop_confirmed=all(n in focused for n in g),
        )
        out["slots"][k] = _track(k, spans, p, name, table["tracks"][k], inspect, bounds, proof)
    return dict(out, status="supported_groups")


def analyze(row, proposal, page, rules, owners, *, image=None, vector=None):
    """Use current verified_rules and ownership outputs, and assets if needs_assets()."""
    p = proposal
    _bind(row, p, page, rules, owners)
    check(
        (image is None) == (vector is None) and (image is not None or not needs_assets(row, p)),
        "Missing column assets",
    )
    inspect = Inspection(row, p, page, image, vector) if image is not None else None
    atoms = centers = None
    empty = False
    if row["semantic"]:
        atoms = _atoms(row, owners, page)
        if needs_assets(row, p):
            _, _, centers = extents._geometry(page)
        empty = _empty(row, p, owners)
    tables = {
        name: _table(row, p, page, rules, owners, atoms, centers, name, inspect, empty)
        for name in _TABLES
    }
    counts = Counter()
    for name, t in tables.items():
        counts[name + "/" + t["status"]] += 1
        counts.update("issue/" + reason for reason in t["reasons"])
        for s in t["slots"]:
            if s["used"] is not True:
                counts["masked" if s["used"] is None else "unused"] += 1
                continue
            counts["groups"] += 1
            counts["focused_groups"] += int(s["crop_confirmed"])
            for k in ("x_start", "hdr_left_divider", "body_left_divider"):
                counts[k] += int(s["masks"][k])
            if s["basis"]:
                counts[s["basis"]] += 1
            for seg in s.get("segments", {}).values():
                counts["segment/" + seg["status"]] += 1
    return dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        counts=dict(sorted(counts.items())),
        tables=tables,
    )
