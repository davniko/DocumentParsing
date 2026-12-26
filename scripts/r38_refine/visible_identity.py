"""Visible identity declarations for an independently scoped, issued ocean cover.

A split between a fixed lead-in and an issuer name can still support the
whole *declaration*. Neither half is promoted to a reusable print target.
The legal crosswalk and dated operational scale criterion live in principal.
Never use a logo, brand, paired guess or generic bill heading on its own.

The caller supplies the original, authenticated local inputs plus the audited
allocation targets, already corroborated ML controls and lazy vector source.
Return only additions. Never assume that abstention proves the opposite.
"""

from __future__ import annotations

import sys
from itertools import pairwise

import numpy as np

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    attribute_identity,
    attribute_targets,
    page_scope,
    principal,
    reader_identity,
    stationery_pdf,
    typography,
)


def modules():
    return [
        sys.modules[__name__],
        stationery_pdf,
        typography,
        *reader_identity.modules(),
        *attribute_targets.modules(),
    ]


def _whole(m, o, r, i, text, kinds):
    """Allow a boundary difference only inside a single affirmative line.

    Each non-space character must have the same box in both readings and
    positive, direct attribution on the full owner partition. Never mix
    fixed/issuer spans with an entry, or drop an unresolved suffix.
    """
    loc = m["semantic"]["spans"]
    atoms = [a for a in o["local"]["owners"]["spans"] if a["native_idx"] == i]
    expected = [n for n, s in enumerate(loc) if s["native_idx"] == i]
    entry = kinds == {"entry"}
    if (
        r["ownership_confidence_mask"][str(i)] != "proposed"
        or i not in r["clerk_line_ids" if entry else "static_line_ids"]
        or not atoms
        or [a["semantic_index"] for a in atoms] != expected
    ):
        return False
    pos = 0
    for a in atoms:
        s = loc[a["semantic_index"]]
        first, second = s["first"], s["second"]
        start, end = s["start"], s["end"]
        if not (
            second
            and first["mask"] == "proposed"
            and first["kind"] == ("entry" if entry else "fixed")
            and first["region_id"] == second["region_id"] == a["region_id"] == r["id"]
            and second["kind"] == a["kind"] in kinds
            and s["placement_status"] == "matched_proposal"
            and s["status"] in principal._SUPPORTED
            and s["ownership_status"] in principal._SUPPORTED
            and set(s["reasons"]) <= {"different_boundaries", "issuer_specific"}
            and a["layout_supported"]
            and not (s["proof_indices"] or a["proof_indices"] or a["reasons"])
            and start == a["start"]
            and end == a["end"]
            and pos <= start < end <= len(text)
            and not text[pos:start].strip()
        ):
            return False
        pos = end
    return not text[pos:].strip()


def _printed(typed, r, i, text):
    t = typed[i]
    return (
        t["id"] == r["id"]
        and t["axis_status"] == "pdf_direction"
        and t["pdf_direction"] == "horizontal"
        and t["pdf_status"] == "exact_sequence"
        and bool(t["runs"])
        and len(t["pieces"]) == 1
        and t["pieces"][0]["kind"] == "fixed"
        and t["pieces"][0]["pdf_box_status"] == "observed"
        and t["pieces"][0]["span"] == [0, len(text)]
    )


def _issuer(words, ids, cell, witness, decision):
    signed = [i for i, t in words.items() if t.startswith("SIGNED FOR THE CARRIER")]
    if len(signed) != 1:
        return None
    i = signed[0]
    name = words[i].removeprefix(reader_identity._SIGNED)
    operator = principal._OPERATORS.get(name)
    if not operator:
        return None
    sign = cell("signature", i, "execution_box", {"mixed", "fixed", "issuer"})
    if not sign or not witness(sign, i, {"fixed", "issuer"}, True):
        return None

    # A second live, separately located citation must affirm the same principal.
    # A declaration can supply the primary citation while execution is separately
    # read off the page. A brand alone can never supply the primary citation.
    declarations = []
    for j, t in words.items():
        principal_name = principal._declaration(t)
        if principal_name:
            if principal_name != operator:
                return None
            declarations.append(j)
        elif (
            t.startswith(("CARRIER:", "CARRIER :", "CARRIER -", "CARRIER IS ", "AS CARRIER"))
            or t.endswith((" AS CARRIER", " AS CARRIER."))
            or t in principal._OPERATORS
            or t in reader_identity._FORWARDER
            or reader_identity._TITLES.get(t) == "HBL"
        ):
            return None
    if declarations:
        if len(declarations) != 1 or declarations[0] not in ids:
            return None
        j = declarations[0]
        other = cell("carrier_header_info", j, "brand_header", {"issuer"})
        if not other or not witness(other, j, {"issuer", "fixed"}, True):
            return None
    else:
        logos = [k for k, t in words.items() if t == principal._norm(operator) and k in ids]
        if len(logos) != 1 or i not in ids:
            return None
        j = logos[0]
        other = cell("brand_logo", j, "brand_header", {"issuer", "graphic"})
        if not other or not witness(other, j, {"issuer"}, False):
            return None
    if (
        decision
        and decision["carrier_tier"]
        and not (set(decision["carrier_ids"]) & ids & ({i, j} if declarations else {i}))
    ):
        return None
    return [i], dict(
        signature=sign["id"],
        other=other["id"],
        other_line=j,
        corroboration="declared_principal" if declarations else "paired_brand",
        registry="declared_principal_unctad_2026_ii4",
    )


def _route(p, cell, witness):
    """Require a separately paired, occupied origin, destination and vessel."""
    out = {}
    cited = attribute_identity._ids(p, "transport")
    for r in p["regions"]:
        role = r["semantic_role"]
        if role not in {"port_loading", "port_discharge", "vessel_only", "vessel_voyage"}:
            continue
        captions = set(r["static_line_ids"]) & cited
        entries = r["clerk_line_ids"]
        if (
            role in out
            or not captions
            or not entries
            or r["mixed_line_ids"]
            or r["unresolved_line_ids"]
            or not all(
                cell(role, i, "route_box", {"mixed"}) and witness(r, i, {"fixed"}, False)
                for i in captions
            )
            or not all(witness(r, i, {"entry"}, False) for i in entries)
        ):
            return None
        out[role] = dict(region=r["id"], headings=sorted(captions), entries=sorted(entries))
    return out if len(out) == 3 and {"port_loading", "port_discharge"} <= out.keys() else None


def _competing(words, ids):
    return any(
        i not in ids
        and (
            t in reader_identity._TITLES
            or t in attribute_identity._BILLS
            or t in attribute_identity._WAYBILLS
            or t.startswith(
                (
                    "COMBINED TRANSPORT",
                    "MULTIMODAL TRANSPORT",
                    "INTERMODAL TRANSPORT",
                    "FOR COMBINED",
                    "FOR MULTIMODAL",
                    "OR MULTIMODAL",
                    "PORT TO PORT OR",
                    "TO BE USED ALSO",
                )
            )
        )
        for i, t in words.items()
    )


def _title(p, words, lines, cited, cell, witness, decision):
    titles = [r for r in p["regions"] if r["semantic_role"] == "document_title"]
    if len(titles) != 1:
        return None
    r = titles[0]
    ids = sorted(r["static_line_ids"], key=lambda i: lines[i]["box_deskewed"][1])
    if (
        not ids
        or r["mixed_line_ids"]
        or r["clerk_line_ids"]
        or r["unresolved_line_ids"]
        or not all(
            cell("document_title", i, "brand_header", {"fixed"}) and witness(r, i, {"fixed"}, True)
            for i in ids
        )
        or (decision and decision["doc_type"] and not set(ids) <= set(decision["doc_ids"]))
    ):
        return None
    boxes = [lines[i]["box_deskewed"] for i in ids]
    if max(b[0] for b in boxes) >= min(b[2] for b in boxes) or any(
        b[3] > c[1] for b, c in pairwise(boxes)
    ):
        return None
    text = " ".join(words[i] for i in ids)
    kind = p["doc_type"]
    evidence = dict(region=r["id"])
    if text in attribute_identity._WAYBILLS | {"WAYBILL NON NEGOTIABLE", "WAYBILL NON-NEGOTIABLE"}:
        anchor = {i for i in ids if "WAYBILL" in words[i].split()}
        if (
            kind != "SWB"
            or p["negotiability"] != "non_negotiable"
            or not anchor <= cited
            or not set(ids) & attribute_identity._ids(p, "negotiability")
            or not (route := _route(p, cell, witness))
        ):
            return None
        evidence["route"] = route
    elif reader_identity._TITLES.get(text) != kind or not set(ids) <= cited:
        return None
    return None if _competing(words, ids) else (ids, evidence)


def _master(p, m, o, words, lines, decision, cells, clean, cell, witness, principal_claim):
    """Generic bill, exact contractual signature and separately declared same liner.

    The title and execution line need joint doc citations AND reversible ink
    evidence. The legal heading needs a joint tier citation plus exact PDF
    alignment. An adjacent issue status is accounted for, never used as proof.
    """
    if not principal_claim:
        return None
    (signed,), issuer = principal_claim
    header = issuer["other_line"]
    if issuer["corroboration"] != "declared_principal" or header not in decision["carrier_ids"]:
        return None
    titles = [r for r in p["regions"] if r["semantic_role"] == "document_title"]
    if len(titles) != 1 or len(titles[0]["static_line_ids"]) != 1:
        return None
    r = titles[0]
    (title,) = r["static_line_ids"]
    marks = r["clerk_line_ids"]
    doc_ids = attribute_identity._ids(p, "doc_type") & set(decision["doc_ids"])
    if (
        not {title, signed} <= doc_ids
        or title not in clean
        or words[title] not in attribute_identity._BILLS
        or r["mixed_line_ids"]
        or r["unresolved_line_ids"]
        or len(marks) > 1
        or set(cells[r["id"]]["line_ids"]) != {title, *marks}
        or _competing(words, {title})
        or any(
            t.startswith(("HOUSE BILL OF LADING", "ACTING AS A FREIGHT FORWARDER"))
            or "OR COMBINED TRANSPORT" in t
            or "OR MULTIMODAL TRANSPORT" in t
            for t in words.values()
        )
        or sum(x["semantic_role"] == "carrier_header_info" for x in p["regions"]) != 1
        or not cell("document_title", title, "brand_header", {"mixed" if marks else "fixed"})
        or not witness(r, title, {"fixed"}, True)
    ):
        return None
    for i in marks:
        if (
            i not in clean
            or words[i] not in principal._MARKS | {"DRAFT", "COPY NON NEGOTIABLE"}
            or not cell("document_title", i, "brand_header", {"mixed"})
            or not reader_identity._witness(m, o, lines, r, i, "status")
        ):
            return None
    return [title, signed], dict(
        **issuer,
        region=r["id"],
        status_ids=list(marks),
        paired_doc_ids=[title, signed],
        paired_tier_ids=[header],
    )


def _plan(p, m, o, row, data, proof, review, page, merged, controls):
    check(
        row["attribute_call_id"] == (review["call_id"] if review else None),
        "Detached attribute review",
    )
    if (
        data is None
        or merged is None
        or p["role"] != "F"
        or p["page_index"] != 0
        or p["raster_only"]
        or p["stratum"] in {"exposed", "sparse_review"}
        or m["typography"]["pdf_source"] != "pdf"
        or (
            proof
            and (
                "maritime" in proof
                or "function" in proof
                or {"localized_objections", "page_objections"} & proof["cells"].keys()
            )
        )
    ):
        return {}
    cols = merged["conditioning"]["values"]
    want = {
        h
        for h in ("carrier_tier", "doc_type")
        if h not in controls
        and cols[h] is None
        and data["conditioning"]["values"][h] is None
        and p[h] in ({"large_carrier"} if h == "carrier_tier" else {"SWB", "MTD", "MBL"})
        and page_scope._cited(p, h)
    }
    master = "doc_type" in want and p["doc_type"] == "MBL"
    if master and not (review and p["carrier_tier"] == "large_carrier"):
        want.discard("doc_type")
    if not want:
        return {}
    dec, blocks, _ = attribute_targets.decide(p, o, review)
    if blocks or (review and (not dec or dec["missing"] != [])):
        return {}
    local = o["local"]
    resolved = {}
    for h in ("carrier_tier", "doc_type"):
        claims = {
            p[h],
            data["conditioning"]["values"][h],
            cols[h],
            local["controls"]["controls"][h],
            local["principal"][h],
        }
        if h in controls:
            claims.add(controls[h]["value"])
        if dec:
            claims.add(dec[h])
        if len(claims - {None}) > 1:
            return {}
        resolved[h] = next(iter(claims - {None}), None)
    if (resolved["doc_type"], resolved["carrier_tier"]) in {
        ("HBL", "large_carrier"),
        ("MBL", "nvocc_forwarder"),
    }:
        return {}
    lines = {i: line for i, line in enumerate(page["ocr_lines"]) if line["text"].strip()}
    words = {i: principal._norm(line["text"]) for i, line in lines.items()}
    signed = any(t.startswith(reader_identity._SIGNED) for t in words.values())
    if not signed:
        want.discard("carrier_tier")
    if master and not (
        signed
        and dec
        and page_scope._cited(p, "carrier_tier")
        and dec["doc_type"] == "MBL"
        and dec["doc_basis"] == "bill_and_ocean_issuer"
        and dec["carrier_tier"] == "large_carrier"
        and dec["carrier_basis"] == "line_and_scale"
    ):
        want.discard("doc_type")
    if not want:
        return {}
    ctx = reader_identity._bound(p, m, o, row, data, proof, page)
    if not ctx:
        return {}
    rows, unsafe, clean = ctx
    typed = {t["native_idx"]: t for t in m["typography"]["lines"]}
    cells = attribute_identity._bound(page, p, dec)[1] if dec else {}
    byline = {i: r for r in p["regions"] for i in map(int, r["ownership_confidence_mask"])}

    def cell(role, i, box, bases):
        r = byline[i]
        if not (
            r["semantic_role"] == role
            and r["region_kind"] == box
            and reader_identity._usable(r, rows, unsafe)
        ):
            return None
        if dec:
            q = cells[r["id"]]
            if q["basis"] not in bases or i not in q["line_ids"]:
                return None
        return r

    def witness(r, i, kinds, printed):
        return (
            i not in p["diagnostics"]["conflicting_native_ids"]
            and byline[i]["id"] == r["id"]
            and typed[i]["pdf_status"] != "text_disagrees"
            and _whole(m, o, r, i, lines[i]["text"], kinds)
            and (not printed or _printed(typed, r, i, lines[i]["text"]))
        )

    claims = {}
    if "carrier_tier" in want or master:
        issuer = _issuer(words, attribute_identity._ids(p, "carrier_tier"), cell, witness, dec)
        if "carrier_tier" in want:
            claims["carrier_tier"] = issuer
    if "doc_type" in want and master:
        claims["doc_type"] = _master(
            p, m, o, words, lines, dec, cells, clean, cell, witness, issuer
        )
    elif "doc_type" in want:
        claims["doc_type"] = _title(
            p, words, lines, attribute_identity._ids(p, "doc_type"), cell, witness, dec
        )
    return {k: v for k, v in claims.items() if v}


def _visible(prints, lines, i):
    if i not in prints:
        return False
    # The PDF font box may extend to a nearby horizontal separator. Keep the
    # full OCR box AND every changed pixel, not the unused font ascender gap.
    t = prints[i]
    cover = stationery_pdf.hull([lines[i]["box_raw"], t.proof["changed_box_px"]])
    if any(
        max(cover[0], x) < min(cover[2], u) and max(cover[1], y) < min(cover[3], v)
        for j, line in enumerate(lines)
        if j != i and line["text"].strip()
        for x, y, u, v in [line["box_raw"]]
    ):
        return False
    patch = t.patch(cover, off=True)
    return bool(np.all(patch == patch[0, 0]))


def analyze(p, m, o, row, data, proof, review, page, *, merged, controls, vector, selected):
    """Proof of print comes from reversible line removal on the original asset."""
    plans = _plan(p, m, o, row, data, proof, review, page, merged, controls)
    if not plans:
        return {}
    v = vector()
    check(
        address(selected) == address(row) == address(v)
        and sha(encode(v)) == p["primitive_sha256"]
        and selected["owner"] == p["split_binding"]["owner"]
        and row["raster_sha256"] == page["raster_sha256"] == p["raster_sha256"]
        and row["use"] == page["use"] == p["use"] == "bill"
        and row["split"] == page["split"] == p["split"] in ("train", "expansion")
        and p["training_approved"] is page["training_approved"] is False,
        "Changed declaration source",
    )
    prints, _ = stationery_pdf.observe(
        selected, page, v, dict.fromkeys(i for ids, _ in plans.values() for i in ids), {}
    )
    out = {}
    for h, (ids, evidence) in plans.items():
        if not all(_visible(prints, page["ocr_lines"], i) for i in ids):
            continue
        reason = "signed_principal" if h == "carrier_tier" else "visible_transport_title"
        if h == "doc_type" and p[h] == "MBL":
            reason = "visible_bill_and_ocean_issuer"
        out[h] = dict(
            value=p[h],
            source="visible_declaration",
            reason=reason,
            evidence=dict(
                **evidence,
                lines=[prints[i].proof for i in ids],
                attribute_call_id=row["attribute_call_id"],
                original_citations=sorted(attribute_identity._ids(p, h)),
                attribute_agreement=(review["decisions"][h] == p[h])
                if review and review["decisions"][h] is not None
                else None,
            ),
        )
    return out
