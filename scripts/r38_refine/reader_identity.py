"""Experimental identity controls from two direct readings of the same issued face.

Neither reader supplies ground truth. Keep the labels outside the immutable
inspection targets, with source and supporting native IDs. Require a common
literal heading or issuing declaration in a surviving, independently assigned
cell. Never learn a tier from a familiar name, the opposite class by absence,
or the type of a generic bill without a separate issuer witness.

The caller supplies the authenticated unmodified target and the strict
allocation trace. This view cannot grant training rights, revive a region,
or copy evidence across pages. Extra citations are disclosed separately and
never treated as proof; unrelated disputed prose still stays masked.
"""

from __future__ import annotations

import sys
from itertools import pairwise

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    allocation_controls,
    attribute_identity,
    attribute_targets,
    layout_targets,
    local_controls,
    masks,
    observations,
    page_scope,
    principal,
    track_scope,
)

# Complete headings only. Options or alternative modes are never stripped.
_TITLES = {
    **attribute_identity._TITLES,
    "COMBINED TRANSPORT BILL OF LADING": "MTD",
    "COMBINED TRANSPORT DOCUMENT": "MTD",
}
_FORWARDER = {
    "NVOCC",
    "FREIGHT FORWARDER",
    "INTERNATIONAL FREIGHT FORWARDER",
    "NON-VESSEL-OPERATING COMMON CARRIER",
    "NON VESSEL OPERATING COMMON CARRIER",
}
_SIGNED = "SIGNED FOR THE CARRIER "
_FIELDS = ("carrier_tier", "doc_type")


def modules():
    return [sys.modules[__name__], *allocation_controls.modules(), *attribute_identity.modules()]


def _bound(p, m, o, row, data, proof, page):
    """Check source, surviving target and page scope before using any citation."""
    observations.join(o, address(row), m)
    track_scope._bind(p, m, o)
    b = p["split_binding"]
    check(
        address(o) == address(row)
        and row["source_decision"] == "bill_measured"
        and row["annotation_lane"] == o["annotation_lane"] in ("development", "known_form")
        and row["proposal_sha256"] == p["proposal_sha256"]
        and row["pdf_id"] == p["pdf_id"]
        and row["logical_index"] == p["page_index"]
        and row["raster_sha256"] == page["raster_sha256"]
        and row["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and all(
            row[f] == b[f] for f in ("split", "use", "role", "split_group_id", "isolation_group_id")
        )
        and not row["annotation_holds"]
        and all(
            row[f] is False
            for f in (
                "training_approved",
                "clerk_approved",
                "transfer_approved",
                "packet_inheritance_approved",
                "caption_reuse_approved",
                "unmasked_training_approved",
                "unseen_evaluation_approved",
            )
        )
        and o["local"]["owners"]["training_approved"]
        is o["local"]["owners"]["reuse_approved"]
        is False,
        "Restricted or detached reader identity",
    )
    masks.validate(data)
    values = data["conditioning"]["values"]
    excluded = set()
    if proof is not None:
        excluded = set(proof["erased"])
        tracks = set(proof["erased_tracks"])
        check(
            row["route"] == "review"
            and row["blocks"]
            and not row["target"]
            and sha(encode(data)) == proof["target_sha256"]
            and proof["controls"]["proposal_sha256"] == p["proposal_sha256"]
            and local_controls.expected(
                data, proof["controls"], excluded, tracks, values["page_role"]
            )
            == values
            and all(not any(t["mask"].values()) for name in tracks for t in data["tables"][name]),
            "Detached local exclusions",
        )
        if proof["alternate_sha256"] or proof["masked_role"] or proof.get("function"):
            return None
    else:
        check(
            row["route"] in {"measurements", "joint"}
            and not row["blocks"]
            and row["target"]
            and not layout_targets.eligibility(p, m, o)[0],
            "Unissued base face",
        )
    frame = o["local"]["controls"]
    if (
        not (
            values["page_role"]
            == p["page_role"]
            == o["scope"]["page_role"]
            == frame["controls"]["page_role"]
            == "cover_bl"
        )
        or o["scope"]["blocks"]
        or frame["blocks"]
        or row["alternate_sha256"]
        or (o["alternate"] and o["alternate"]["changes"])
        or m["targeted"]
        or p["transport"] != "ocean"
    ):
        return None
    rows = {rid: data["regions"][i] for i, rid in enumerate(data["region_order"])}
    unsafe, stable, clean = local_controls._dependencies(p, m, o, rows, excluded, None)
    # Scope is already established on this exact face. Do not rely on
    # disputed auxiliary citations to a signature, entry, or legal clause.
    if not all(
        page_scope._cited(p, h) and attribute_identity._ids(p, h) & stable
        for h in ("page_role", "transport")
    ):
        return None
    return rows, unsafe, clean


def _witness(m, o, lines, cell, i, kind):
    """An intact line, aligned in the same box on both readings."""
    spans = [s for s in m["semantic"]["spans"] if s["native_idx"] == i]
    owners = [s for s in o["local"]["owners"]["spans"] if s["native_idx"] == i]
    if len(spans) != 1 or len(owners) != 1:
        return False
    s, a = spans[0], owners[0]
    return bool(
        s["second"]
        and s["first"]["kind"] == ("entry" if kind == "status" else "fixed")
        and s["first"]["mask"] == "proposed"
        and s["first"]["region_id"] == s["second"]["region_id"] == a["region_id"] == cell["id"]
        and s["second"]["kind"] == a["kind"] == kind
        and s["placement_status"] == "matched_proposal"
        and s["ownership_status"] in principal._SUPPORTED
        and s["status"] in principal._SUPPORTED
        and a["layout_supported"]
        and not a["reasons"]
        and not a["proof_indices"]
        and not s["proof_indices"]
        and s["start"] == a["start"] == 0
        and s["end"] == a["end"] == len(lines[i]["text"])
        and lines[i]["native_idx"] == i
    )


def _usable(r, rows, unsafe):
    rid = r["id"]
    values = rows[rid]["values"]
    return (
        rid not in unsafe
        and r["orientation"] == "horizontal"
        and values["semantic_role"] == r["semantic_role"]
        and values["region_kind"] == r["region_kind"]
        and values["orientation"] == "horizontal"
    )


def _issuer(p, d, cells, words, usable, witness, common):
    """A paired class still needs an identifiable issuing capacity in print."""
    headers = [r for r in p["regions"] if r["semantic_role"] == "carrier_header_info"]
    if len(headers) > 1:
        return None
    large = d["carrier_tier"] == "large_carrier"
    if not large and d["carrier_tier"] != "nvocc_forwarder":
        # A charter clause or a corporation of unknown size is insufficient.
        return None
    declarations = {}
    forwarding = set()
    for i, text in words.items():
        name = principal._declaration(text)
        if text.startswith(_SIGNED):
            name = principal._OPERATORS.get(text.removeprefix(_SIGNED))
        if name:
            declarations[i] = name
        elif (
            text.startswith(
                ("CARRIER:", "CARRIER :", "CARRIER -", "CARRIER IS ", _SIGNED, "AS CARRIER")
            )
            or text.endswith((" AS CARRIER", " AS CARRIER."))
            or text in principal._OPERATORS
        ):
            return None
        if text in _FORWARDER:
            forwarding.add(i)
    if large:
        if (
            len(set(declarations.values())) != 1
            or forwarding
            or "HBL" in (d["doc_type"], p["doc_type"])
            or any(_TITLES.get(t) == "HBL" for t in words.values())
        ):
            return None
        for r in p["regions"]:
            role = r["semantic_role"]
            if (
                role not in {"carrier_header_info", "signature"}
                or not usable(r)
                or r["mixed_line_ids"]
                or r["unresolved_line_ids"]
            ):
                continue
            c = cells[r["id"]]
            for i in sorted(
                common & declarations.keys() & set(c["line_ids"]) & set(r["static_line_ids"])
            ):
                signed = words[i].startswith(_SIGNED)
                if signed:
                    if (
                        role != "signature"
                        or r["region_kind"] != "execution_box"
                        or c["basis"] not in {"mixed", "fixed", "issuer"}
                    ):
                        continue
                elif (
                    role != "carrier_header_info"
                    or r["region_kind"] != "brand_header"
                    or c["basis"] != "issuer"
                    or r["clerk_line_ids"]
                ):
                    continue
                if witness(r, i, "fixed" if signed else "issuer"):
                    return dict(region=r["id"], line_ids=[i], basis="principal_unctad_2026_ii4")
        return None
    if (
        declarations
        or len(forwarding) != 1
        or len(headers) != 1
        or "MBL" in (d["doc_type"], p["doc_type"])
        or any(_TITLES.get(t) == "MBL" for t in words.values())
    ):
        return None
    r = headers[0]
    c = cells[r["id"]]
    ids = set(r["static_line_ids"])
    if (
        not usable(r)
        or r["region_kind"] != "brand_header"
        or c["basis"] != "issuer"
        or r["clerk_line_ids"]
        or r["mixed_line_ids"]
        or r["unresolved_line_ids"]
        or not forwarding < ids <= common
        or set(c["line_ids"]) != ids
        or any(not witness(r, i, "issuer") for i in ids)
    ):
        return None
    for i in ids - forwarding:
        tokens = {w.strip(".,:;()") for w in words[i].split()}
        if {
            "AGENT",
            "AGENTS",
            "BEHALF",
            "CARRIER",
            "CHARTER",
            "VESSEL",
            "FORWARDER",
            "NVOCC",
        } & tokens or not any(w.isalpha() for w in tokens):
            return None
    return dict(region=r["id"], line_ids=sorted(ids), basis="explicit_forwarder_stationery")


def _title(p, d, cells, lines, words, usable, witness, common, issuer, ocean):
    regions = [r for r in p["regions"] if r["semantic_role"] == "document_title"]
    if len(regions) != 1:
        return None
    r = regions[0]
    c = cells[r["id"]]
    titles = set(r["static_line_ids"])
    marks = set(r["clerk_line_ids"])
    if (
        not usable(r)
        or r["region_kind"] != "brand_header"
        or r["mixed_line_ids"]
        or r["unresolved_line_ids"]
        or not titles
        or c["basis"] != ("mixed" if marks else "fixed")
        or set(c["line_ids"]) != titles | marks
        or not titles <= common
        or any(not witness(r, i, "fixed") for i in titles)
        or any(words[i] not in principal._MARKS or not witness(r, i, "status") for i in marks)
    ):
        return None
    ids = sorted(titles, key=lambda i: lines[i]["box_deskewed"][1])
    boxes = [lines[i]["box_deskewed"] for i in ids]
    if max(b[0] for b in boxes) >= min(b[2] for b in boxes) or any(
        a[3] > b[1] for a, b in pairwise(boxes)
    ):
        return None
    text = " ".join(words[i] for i in ids)
    kind = d["doc_type"]
    for i, t in words.items():
        if i not in titles and (
            t in _TITLES
            or t in attribute_identity._BILLS
            or t in attribute_identity._WAYBILLS
            or t.startswith(
                (
                    "COMBINED TRANSPORT",
                    "MULTIMODAL TRANSPORT",
                    "INTERMODAL TRANSPORT",
                    "FOR MULTIMODAL",
                    "FOR COMBINED",
                    "OR MULTIMODAL",
                )
            )
            or (kind == "HBL" and (principal._declaration(t) or t.startswith(_SIGNED)))
        ):
            return None
    result = dict(region=r["id"], line_ids=ids, status_ids=sorted(marks), basis=d["doc_basis"])
    if text in attribute_identity._BILLS:
        # A carrier-specific title is not assumed. For a generic bill require
        # a separately referenced and independently verifiable liner.
        if (
            d["doc_basis"] != "bill_and_ocean_issuer"
            or not issuer
            or issuer["basis"] != "principal_unctad_2026_ii4"
            or not set(issuer["line_ids"]) <= common
        ):
            return None
        result["issuer"] = issuer
    elif text in attribute_identity._WAYBILLS | {
        "WAYBILL NON NEGOTIABLE",
        "WAYBILL NON-NEGOTIABLE",
    }:
        if d["doc_basis"] != "waybill_title" or not (route := ocean()):
            return None
        result["ocean_route"] = route
    elif _TITLES.get(text) != kind or not d["doc_basis"].endswith("_title"):
        return None
    return result


def analyze(p, m, o, row, data, proof, review, page, *, controls):
    """Emit additions only. Keep strict controls intact even when both readers agree."""
    check(
        row["attribute_call_id"] == (review["call_id"] if review else None),
        "Detached attribute source",
    )
    if not review or p["role"] != "F" or p["page_index"] != 0:
        return {}
    if proof is not None and "localized_objections" in proof["cells"]:
        # A recovered fragment has no grant to assert whole-page attributes.
        return {}
    d, blocks, _ = attribute_targets.decide(p, o, review)
    if not d or blocks or d["missing"] != []:
        return {}
    if not any(
        d[h] and d[h] == p[h] and data["conditioning"]["values"][h] is None and h not in controls
        for h in _FIELDS
    ):
        return {}
    ctx = _bound(p, m, o, row, data, proof, page)
    if not ctx:
        return {}
    lines, cells = attribute_identity._bound(page, p, d)
    return _corroborate(p, m, o, data, d, review["call_id"], lines, cells, controls, *ctx)


def _corroborate(p, m, o, data, d, call_id, lines, cells, controls, rows, unsafe, clean):
    words = {i: principal._norm(t["text"]) for i, t in lines.items()}
    for h in _FIELDS:
        observed = {
            p[h],
            d[h],
            data["conditioning"]["values"][h],
            o["local"]["controls"]["controls"][h],
            o["local"]["principal"][h],
        }
        if h in controls:
            observed.add(controls[h]["value"])
        if len(observed - {None}) > 1:
            return {}
    if any(
        (doc, tier) in {("HBL", "large_carrier"), ("MBL", "nvocc_forwarder")}
        for doc in (p["doc_type"], d["doc_type"])
        for tier in (p["carrier_tier"], d["carrier_tier"])
    ):
        return {}

    def usable(r):
        return _usable(r, rows, unsafe)

    def witness(r, i, kind):
        return i in clean and _witness(m, o, lines, r, i, kind)

    def ocean():
        if not attribute_identity._ocean(p, m, cells):
            return None
        route = {}
        for r in p["regions"]:
            role = r["semantic_role"]
            if role not in {"port_loading", "port_discharge", "vessel_only", "vessel_voyage"}:
                continue
            c = cells[r["id"]]
            if not usable(r) or not set(c["line_ids"]) <= clean or role in route:
                return None
            route[role] = dict(region=r["id"], line_ids=sorted(c["line_ids"]))
        return route

    result = {}
    issuer = None
    for h, prefix in (("carrier_tier", "carrier"), ("doc_type", "doc")):
        if not (p[h] and d[h] == p[h] and page_scope._cited(p, h)):
            continue
        first = attribute_identity._ids(p, h)
        second = set(d[prefix + "_ids"])
        common = first & second & clean
        if not common:
            continue
        if h == "carrier_tier":
            evidence = issuer = _issuer(p, d, cells, words, usable, witness, common)
        else:
            evidence = _title(p, d, cells, lines, words, usable, witness, common, issuer, ocean)
        if evidence and h not in controls and data["conditioning"]["values"][h] is None:
            used = set(evidence["line_ids"])
            if "issuer" in evidence:
                used.update(evidence["issuer"]["line_ids"])
            check(used <= common, "Lost paired citation")
            result[h] = dict(
                value=p[h],
                source="reader_corroborated",
                reason=evidence["basis"],
                evidence=dict(
                    **evidence,
                    attribute_call_id=call_id,
                    unused_citation_ids=sorted((first | second) - used),
                ),
            )
    return result
