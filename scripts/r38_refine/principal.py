"""Corroborate two existing cover controls from a local declaration.

Run on authenticated audit and observations rows before projection. A positive
result supplies ONE corroborated reading. It never substitutes for the separate
review, packet, permission or page gates. No company or literal is exported.

Scale is a fixed, sufficient operational criterion: the ten leaders in UNCTAD
Review of Maritime Transport 2026, ch. II, pp. 48-49, figure II.4, Q2 2026
scheduled liner capacity. This dates the benchmark, not the bill. Other large
operators can exist. An absent match has no evidential value.
https://unctad.org/system/files/official-document/rmt2026ch2_en.pdf#page=15

The public identity crosswalk below uses the US Federal Maritime Commission's
reporting ocean common carriers and World Shipping Council membership as read
on 2026-12-23. Subsidiaries, service agreements, abbreviations and brand names
alone do not establish the issuing principal. The legal list alone says nothing
about capacity, and neither list says who issued any particular sheet.
https://www.fmc.gov/databases-and-publications/containerized-freight-statistics/
https://www.worldshipping.org/this-is-wsc
"""

from __future__ import annotations

import sys

from scripts.r38_supervision import controls
from scripts.r38_supervision.store import address, check

from . import verified_rules

# Public legal identities only, keyed to figure II.4. No matches on a prefix,
# substring, vessel, SCAC, logo, agent, or corporate family resemblance.
_OPERATORS = {
    "MEDITERRANEAN SHIPPING COMPANY S.A.": "MSC",
    "MAERSK A/S": "Maersk",
    "CMA CGM S.A.": "CMA-CGM",
    "CMA CGM SOCIÉTÉ ANONYME": "CMA-CGM",
    "COSCO SHIPPING LINES CO., LTD.": "COSCO",
    "HAPAG-LLOYD AG": "Hapag-Lloyd",
    "EVERGREEN MARINE CORPORATION": "Evergreen",
    "OCEAN NETWORK EXPRESS PTE. LTD.": "ONE",
    "WAN HAI LINES LTD.": "Wan Hai",
    "HMM COMPANY LIMITED": "HMM",
    "ZIM INTEGRATED SHIPPING SERVICES LTD.": "ZIM",
}
_TITLES = {
    "MASTER BILL OF LADING": "MBL",
    "HOUSE BILL OF LADING": "HBL",
    "SEA WAYBILL": "SWB",
    "SEA WAY BILL": "SWB",
    "NON-NEGOTIABLE SEA WAYBILL": "SWB",
    "NON NEGOTIABLE SEA WAYBILL": "SWB",
    "MULTIMODAL TRANSPORT DOCUMENT": "MTD",
    "MULTIMODAL TRANSPORT BILL OF LADING": "MTD",
}
_MARKS = {"ORIGINAL", "COPY", "NON-NEGOTIABLE", "NON NEGOTIABLE"}
_FIELDS = ("carrier_tier", "doc_type")
_SUPPORTED = {"candidate", "matched_proposal"}


def modules():
    return [sys.modules[__name__], controls, verified_rules]


def _norm(text):
    return " ".join(text.upper().split())


def _declaration(text):
    """Require the entire statement. An optional statutory suffix is discarded.

    The French SA may spell out its legal form and disclose registered capital
    with its name. Accept only the standard full recital with no other words.
    No amount is parsed, retained or used as evidence of operating scale.
    https://entreprendre.service-public.gouv.fr/vosdroits/F37414
    https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000006259054/
    """
    heading, sep, value = text.partition(": ")
    if heading != "CARRIER" or not sep:
        return None
    identity, recital, rest = value.partition(" AU CAPITAL DE ")
    if recital:
        parts = rest.split()
        if (
            not identity.endswith(" SOCIÉTÉ ANONYME")
            or len(parts) < 2
            or parts[-1] not in {"EUR", "EURO", "EUROS", "€"}
            or not all(s.isascii() and s.isdecimal() for s in parts[:-1])
        ):
            return None
    return _OPERATORS.get(identity)


def _witness(m, p, owners, lines, r, i, expected):
    """Check a complete visible line with no movement or competing ownership."""
    rid = r["id"]
    semantic = m["semantic"]
    cell = next(x for x in semantic["regions"] if x["region_id"] == rid)
    if (
        cell["first"]["semantic_role"] != r["semantic_role"]
        or cell["fields"]["semantic_role"] not in _SUPPORTED
        or (cell["second"] and cell["second"]["instance"] not in {"primary", "distinct", "repeat"})
        or i not in r["static_line_ids"]
        or sum(i in a["static_line_ids"] for a in p["regions"]) != 1
    ):
        return False
    if m["targeted"]:
        for c in m["targeted"]["regions"]:
            if c["region_id"] == rid and (
                c["semantic_role"]["status"] not in {"not_requested", "compatible"}
                or (c["focus"] and c["focus"]["relation"] not in {"alone", "distinct", "repeat"})
            ):
                return False
    spans = [s for s in semantic["spans"] if s["native_idx"] == i]
    atoms = [a for a in owners["spans"] if a["native_idx"] == i]
    types = [t for t in m["typography"]["lines"] if t["native_idx"] == i]
    if len(spans) != 1 or len(atoms) != 1 or len(types) != 1:
        return False
    s, a, typed = spans[0], atoms[0], types[0]
    text = lines[i]["text"]
    if not (
        lines[i]["native_idx"] == i
        and typed["id"] == a["region_id"] == s["first"]["region_id"] == rid
        and s["start"] == a["start"] == 0
        and s["end"] == a["end"] == len(text)
        and s["first"]["mask"] == "proposed"
        and s["first"]["kind"] == "fixed"
        and s["status"] in _SUPPORTED
        and not s["proof_indices"]
        and not a["proof_indices"]
        and (not s["second"] or s["second"]["kind"] == expected)
        and (
            (a["kind"] == expected and a["layout_supported"] and not a["reasons"])
            or (not s["second"] and a["kind"] == "unresolved" and a["reasons"] == ["no_fine_class"])
        )
        and typed["axis_status"] == "pdf_direction"
        and typed["pdf_direction"] == "horizontal"
        and typed["pdf_status"] == "exact_sequence"
        and len(typed["pieces"]) == 1
        and typed["pieces"][0]["kind"] == "fixed"
        and typed["pieces"][0]["pdf_box_status"] == "observed"
        and typed["pieces"][0]["span"] == [0, len(text)]
        and typed["runs"]
    ):
        return False
    # For the principal the caption must also be its own native PDF object.
    # A name following a nearby caption, even in this cell, cannot qualify.
    if expected == "issuer" and (
        len(typed["runs"]) < 2 or typed["runs"][0]["span"] != [0, len("CARRIER:")]
    ):
        return False
    pos = 0
    for run in typed["runs"]:
        start, end = run["span"]
        if not (pos <= start < end <= len(text)) or text[pos:start].strip():
            return False
        pos = end
    return pos == len(text)


def _explicit(m, p, owners, lines, texts, field):
    value = p[field]
    issuer = field == "carrier_tier"
    claim = p["reader_evidence"][field]
    if not claim or not claim["line_ids"] or p["masks"]["controls"][field] != "proposed":
        return []
    if issuer and (value != "large_carrier" or p["doc_type"] == "HBL"):
        return []
    role = "carrier_header_info" if issuer else "document_title"
    regions = [r for r in p["regions"] if r["semantic_role"] == role]
    if len(regions) != 1:
        return []
    r = regions[0]
    if any(r[k] for k in ("mixed_line_ids", "clerk_line_ids", "unresolved_line_ids")):
        return []
    local = set(r["static_line_ids"])
    cited = set(claim["line_ids"])
    if not (local | cited) <= texts.keys():
        return []
    if issuer:
        declarations = [i for i in local & cited if _declaration(texts[i])]
        if len(declarations) != 1:
            return []
        i = declarations[0]
        # Reject competing capacity or a second principal. Vetoes only.
        context = local | cited
        for j, t in texts.items():
            if j == i:
                continue
            if (
                t.startswith(("CARRIER:", "CARRIER :", "CARRIER -", "CARRIER IS "))
                or t.endswith((" AS CARRIER", " AS CARRIER."))
                or t in _OPERATORS
                or _TITLES.get(t) == "HBL"
            ):
                return []
            if j in context and {"AGENT", "AGENTS", "BEHALF", "NVOCC", "VESSEL"} & {
                w.strip(".,:;()") for w in t.split()
            }:
                return []
        return [i] if _witness(m, p, owners, lines, r, i, "issuer") else []

    # Unknown neighbouring title words include options and alternate modes.
    # A generic bill title, a shipment reference or a status cannot decide type.
    declares = {i for i in local if texts[i] in _TITLES}
    if not declares & cited or any(texts[j] not in _MARKS for j in local - declares):
        return []
    if any(t in _TITLES and _TITLES[t] != value for t in texts.values()):
        return []
    if any(
        {"COMBINED", "MULTIMODAL", "INTERMODAL", "HOUSE", "MASTER", "WAYBILL"}
        & {w.strip(".,:;()") for w in texts[j].split()}
        for j in cited - local
    ) or any(
        t.startswith(("COMBINED TRANSPORT", "MULTIMODAL TRANSPORT", "INTERMODAL TRANSPORT"))
        for j, t in texts.items()
        if j not in local
    ):
        return []
    if (value, p["carrier_tier"]) in {("HBL", "large_carrier"), ("MBL", "nvocc_forwarder")}:
        return []
    if value == "HBL" and any(_declaration(t) for t in texts.values()):
        return []
    if not all(_witness(m, p, owners, lines, r, i, "fixed") for i in declares):
        return []
    return sorted(declares & cited)


def analyze(m, p, page, local):
    """Return local corroboration only. Caller reconciles separate attribute reviews."""
    verified_rules._bind(m, p, page)
    values = dict.fromkeys(_FIELDS)
    proof = {f: dict(source=None, line_ids=[], reasons=["unsupported_cover"]) for f in _FIELDS}
    if (
        not p["reader_errors"]
        and p["role"] == "F"
        and p["page_index"] == 0
        and p["transport"] == "ocean"
        and p["page_role"] == "cover_bl"
        and p["stratum"] != "exposed"
        and m["annotation_lane"] in {"development", "known_form"}
    ):
        control, owners = local["controls"], local["owners"]
        refs = m["semantic"]["refs"]
        check(
            address(m) == address(refs) == address(p["native_ref"])
            and p["proposal_sha256"] == control["proposal_sha256"] == refs["proposal_sha256"]
            and p["native_ref"]["record_sha256"]
            == refs["native_record_sha256"]
            == controls._raw_hash(page)
            and all(
                x["training_approved"] is x["reuse_approved"] is False
                for x in (control, owners, m["semantic"])
            )
            and m["typography"]["training_approved"] is False,
            "Detached cover evidence",
        )
        if (
            control["controls"]["page_role"] == "cover_bl"
            and control["masks"]["page_role"] is True
            and control["evidence"]["page_role"]["source"] == "cited_face"
            and p["masks"]["controls"]["transport"] == "proposed"
            and m["typography"]["pdf_source"] == "pdf"
        ):
            lines = page["ocr_lines"]
            texts = {i: _norm(line["text"]) for i, line in enumerate(lines) if line["text"].strip()}
            for f in _FIELDS:
                ids = _explicit(m, p, owners, lines, texts, f)
                if ids and control["controls"][f] in (None, p[f]):
                    values[f] = p[f]
                    proof[f] = dict(
                        source="single_read_corroborated",
                        line_ids=ids,
                        reasons=[],
                        basis="declared_principal_unctad_2026_ii4"
                        if f == "carrier_tier"
                        else "declared_title",
                    )
                else:
                    proof[f]["reasons"] = ["no_uncontested_declaration"]
    return dict(
        **values,
        proof=proof,
        counts={k: int(v is not None) for k, v in values.items()},
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
    )
