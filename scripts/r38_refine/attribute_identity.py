"""Reconcile local bill identity after replay of a blind attribute review.

The caller binds an accepted decisions object to this proposal and page, or
passes None if absent/rejected. Local controls, permissions and the independent
page gate remain with the caller. A disagreement vetoes only the relevant
field. Abstention is neither confirmation nor a negative label.

The two readers see the same page. Direct agreement on an issuer class is
insufficient: pilot scale citations included vessel, cargo, agent and signature
lines. Require principal's independent published size and issuer declaration.
No directory non-match can establish an NVOCC, forwarder or charter issuer.
"""

from __future__ import annotations

import sys
from itertools import pairwise

from scripts.r38_supervision.store import address, check

from . import attributes, principal

_FIELDS = ("carrier_tier", "doc_type")
_TITLES = {
    **principal._TITLES,
    "EXPRESS SEA WAYBILL": "SWB",
    "MULTIMODAL BILL OF LADING": "MTD",
}
_WAYBILLS = {"NON-NEGOTIABLE WAYBILL", "NON NEGOTIABLE WAYBILL"}
_BILLS = {"BILL OF LADING", "OCEAN BILL OF LADING"}


def modules():
    return [sys.modules[__name__], attributes, *principal.modules()]


def _ids(p, field):
    claim = p["reader_evidence"][field]
    return (
        set(claim["line_ids"]) if claim and p["masks"]["controls"][field] == "proposed" else set()
    )


def _local(p, m, row):
    result = row["local"]["principal"]
    group = p["split_binding"]
    check(
        address(row)
        == address(m)
        == address(p["native_ref"])
        == address(group)
        == (p["source_sha256"], p["source_page_index"])
        and p["proposal_sha256"]
        == m["proposal_sha256"]
        == row["proposal_sha256"]
        == result["proposal_sha256"]
        == row["local"]["controls"]["proposal_sha256"]
        and p["split"] == group["split"] in ("train", "expansion")
        and p["use"] == group["use"] == "bill"
        and p["role"] == group["role"]
        and p["raster_only"] is group["training_approved"] is False
        and p["training_approved"]
        is m["training_approved"]
        is row["training_approved"]
        is row["reuse_approved"]
        is result["training_approved"]
        is result["reuse_approved"]
        is False,
        "Detached principal observation",
    )
    proof = {}
    for field in _FIELDS:
        value = result[field]
        source = result["proof"][field]
        ids = source["line_ids"]
        check(
            result["counts"][field] == int(value is not None)
            and (
                (value is None and source["source"] is None and not ids)
                or (
                    source["source"] == "single_read_corroborated"
                    and ids
                    and all(type(i) is int and i >= 0 for i in ids)
                    and set(ids) <= _ids(p, field)
                    and value == p[field]
                    and value
                    in ({"large_carrier"} if field == "carrier_tier" else _TITLES.values())
                    and source["basis"]
                    == (
                        "declared_principal_unctad_2026_ii4"
                        if field == "carrier_tier"
                        else "declared_title"
                    )
                    and p["role"] == "F"
                    and p["page_index"] == 0
                    and p["stratum"] not in {"exposed", "sparse_review"}
                    and m["annotation_lane"] in {"development", "known_form"}
                )
            ),
            "Invalid principal evidence",
        )
        proof[field] = dict(
            source=source["source"],
            basis=source.get("basis") if value else None,
            line_ids=list(ids),
        )
    return {f: result[f] for f in _FIELDS}, proof


def _bound(page, p, d):
    lines, cells = attributes._bind(page, p)
    review = {r["id"]: r for r in d["regions"]}
    check([r["id"] for r in d["regions"]] == list(cells), "Detached identity cells")
    errors = set()
    attributes._controls(d, lines, review, errors)
    for i, r in review.items():
        attributes._cell(r, lines, cells[i], errors, set())
    check(not errors, "Invalid identity evidence")
    return lines, review


def _principal_citations(p, d, review, ids):
    """Direct local agreement supports identity only. Scale still comes from UNCTAD."""
    header = [r for r in p["regions"] if r["semantic_role"] == "carrier_header_info"]
    check(
        len(header) == 1 and set(ids) <= set(header[0]["static_line_ids"]),
        "Missing principal declaration",
    )
    second = review[header[0]["id"]]
    if second["basis"] in {"entry_only", "dynamic", "extra", "blank", "fragment", "compound"}:
        return None
    if d["carrier_tier"] != "large_carrier" or second["basis"] != "issuer":
        return []
    return sorted(set(ids).intersection(d["carrier_ids"], second["line_ids"]))


def _ocean(p, m, review):
    """A plain waybill can describe another mode. Require actual ocean context."""
    transport = _ids(p, "transport")
    roles = set()
    for r, cell in zip(p["regions"], m["semantic"]["regions"], strict=True):
        role = r["semantic_role"]
        if role not in {"vessel_only", "vessel_voyage", "port_loading", "port_discharge"}:
            continue
        other = review[r["id"]]
        cites = set(other["line_ids"])
        if (
            cell["region_id"] == r["id"]
            and cell["first"]["semantic_role"] == role
            and cell["fields"]["semantic_role"] in principal._SUPPORTED
            and other["basis"] == "mixed"
            and cites.intersection(r["static_line_ids"]) & transport
            and cites.intersection(r["clerk_line_ids"])
        ):
            roles.add(role)
    return {"port_loading", "port_discharge"} <= roles and bool(
        roles & {"vessel_only", "vessel_voyage"}
    )


def _scan(m, owners, r, i, typed, text):
    """No underlying PDF text. Require a separate matching cell AND span read."""
    cell = next(x for x in m["semantic"]["regions"] if x["region_id"] == r["id"])
    spans = [s for s in m["semantic"]["spans"] if s["native_idx"] == i]
    atoms = [a for a in owners["spans"] if a["native_idx"] == i]
    if len(spans) != 1 or len(atoms) != 1:
        return False
    s, a = spans[0], atoms[0]
    return (
        m["targeted"] is None
        and typed["pdf_status"] == "no_candidates"
        and not typed["runs"]
        and typed["axis_status"] == "polygon_axis_only"
        and typed["id"] == r["id"]
        and cell["second"] is not None
        and s["second"] is not None
        and cell["fields"]["semantic_role"] == cell["fields"]["region_kind"] == "matched_proposal"
        and cell["second"]["instance"] in {"primary", "distinct", "repeat"}
        and s["status"] == "matched_proposal"
        and s["first"]["mask"] == "proposed"
        and s["first"]["kind"] == s["second"]["kind"] == a["kind"] == "fixed"
        and s["first"]["region_id"] == s["second"]["region_id"] == a["region_id"] == r["id"]
        and s["start"] == a["start"] == 0
        and s["end"] == a["end"] == len(text)
        and a["layout_supported"]
        and not s["proof_indices"]
        and not a["reasons"]
    )


def _title(p, m, owners, review, lines):
    """Read the entire static title cell, including vertically stacked lines."""
    titles = [r for r in p["regions"] if r["semantic_role"] == "document_title"]
    if len(titles) != 1:
        return None
    r = titles[0]
    other = review[r["id"]]
    if (
        r["orientation"] != "horizontal"
        or r["region_kind"] != "brand_header"
        or r["mixed_line_ids"]
        or r["clerk_line_ids"]
        or r["unresolved_line_ids"]
        or not r["static_line_ids"]
        or other["basis"] != "fixed"
        or set(other["line_ids"]) != set(r["static_line_ids"])
    ):
        return None
    ids = sorted(r["static_line_ids"], key=lambda i: lines[i]["box_deskewed"][1])
    boxes = [lines[i]["box_deskewed"] for i in ids]
    if max(b[0] for b in boxes) >= min(b[2] for b in boxes) or any(
        u[3] > v[1] for u, v in pairwise(boxes)
    ):
        return None
    for i in ids:
        typed = next(t for t in m["typography"]["lines"] if t["native_idx"] == i)
        if not (
            principal._witness(m, p, owners, lines, r, i, "fixed")
            or _scan(m, owners, r, i, typed, lines[i]["text"])
        ):
            return None
    text = " ".join(principal._norm(lines[i]["text"]) for i in ids)
    return text, ids


def _paired_doc(p, m, row, d, review, lines, carrier):
    if (
        p["role"] != "F"
        or p["page_index"] != 0
        or row["scope"]["page_role"] != "cover_bl"
        or p["page_role"] != "cover_bl"
        or p["transport"] != "ocean"
        or not _ids(p, "transport")
        or not d["doc_type"]
        or d["doc_type"] != p["doc_type"]
        or d["missing"] != []
    ):
        return None
    title = _title(p, m, row["local"]["owners"], review, lines)
    if not title:
        return None
    text, ids = title
    jointly_cited = _ids(p, "doc_type").intersection(d["doc_ids"])
    if not jointly_cited or not set(ids) <= jointly_cited:
        return None
    expected = d["doc_type"]
    for i, line in lines.items():
        if i not in ids:
            t = principal._norm(line["text"])
            if (
                (t in _TITLES and _TITLES[t] != expected)
                or (t in _WAYBILLS and expected != "SWB")
                or (expected == "HBL" and principal._declaration(t))
                or t.startswith(
                    ("COMBINED TRANSPORT", "MULTIMODAL TRANSPORT", "INTERMODAL TRANSPORT")
                )
            ):
                return None
    if text in _BILLS:
        # A generic bill needs distinct, jointly cited contractual issuer evidence.
        if d["doc_basis"] != "bill_and_ocean_issuer" or carrier != "large_carrier":
            return None
        issuer = row["local"]["principal"]["proof"]["carrier_tier"]["line_ids"]
        if not set(issuer) <= jointly_cited or set(ids).intersection(issuer):
            return None
        ids = ids + issuer
    elif text in _WAYBILLS:
        if d["doc_basis"] != "waybill_title" or not _ocean(p, m, review):
            return None
    elif _TITLES.get(text) != expected or not d["doc_basis"].endswith("_title"):
        return None
    if any(
        (expected, tier) in {("HBL", "large_carrier"), ("MBL", "nvocc_forwarder")}
        for tier in (p["carrier_tier"], d["carrier_tier"])
    ):
        return None
    return dict(source="paired_corroborated", basis=d["doc_basis"], line_ids=ids)


def analyze(p, m, row, decision, page):
    """Field-level evidence only, with no text, corrections or inherited labels."""
    values, proof = _local(p, m, row)
    conflicts = []
    if decision is not None:
        lines, review = _bound(page, p, decision)
        for field in _FIELDS:
            a, b = p[field], decision[field]
            incompatible = a is not None and b is not None and a != b
            if field == "carrier_tier" and values[field]:
                cited = _principal_citations(p, decision, review, proof[field]["line_ids"])
                if cited:
                    proof[field]["paired_ids"] = cited
                incompatible |= cited is None
            if incompatible:
                conflicts.append(field)
                values[field] = None
                proof[field] = dict(source=None, basis=None, line_ids=[])
        if "doc_type" not in conflicts:
            result = _paired_doc(p, m, row, decision, review, lines, values["carrier_tier"])
            if result:
                proof["doc_type"] = result
                values["doc_type"] = p["doc_type"]
    return dict(
        **values, conflicts=conflicts, proof=proof, training_approved=False, reuse_approved=False
    )
