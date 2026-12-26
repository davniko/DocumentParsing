"""Cited, private packet proposals for R38. No I/O, approval or text output.

The sequence reader compares each later page with the cover. A page pair is
not a cargo record pair. Keep these questions separate even for two sheets.
"""

from __future__ import annotations

from pydantic import TypeAdapter, ValidationError

from document_ocr.label_schemas.mpci_bill_of_lading import ContainerIdentifier

from .packet_evidence import bind

_RIDERS = {"hybrid_rider", "continuation_rider"}
_EQUIPMENT = TypeAdapter(ContainerIdentifier)


def _scope(doc, sheets, replay):
    limits = []
    scope = doc["disposition"]
    if scope != "development":
        limits.append("disposition:" + scope)
    if doc["use"] != "bill":
        scope = doc["use"]
        limits.append("restricted_use:" + scope)
    if any(s.proposal and s.proposal["stratum"] == "exposed" for s in sheets):
        limits.append("exposed")
        scope = "exposed"
    if any(s.member["stage_status"] == "sequence_only" for s in sheets):
        limits.append("sequence_only")
    rasters = [s.member["raster_sha256"] for s in sheets if s.member["artwork"] == "primary"]
    if len(set(rasters)) != len(rasters):
        limits.append("repeated_raster")
    if doc["n_proposals"] == 0:
        limits.append("unrequested")
    elif doc["n_proposals"] != doc["n_primary"]:
        limits.append("partial_reads")
    if any(s.member["stage_status"] == "reader_failed" for s in sheets):
        limits.append("reader_failed")
    if "transport:non_ocean_review" in doc["review_reasons"]:
        limits.append("non_ocean_review")
    if not replay:
        limits.append("receipts_only")
    # Competing readings can be a genuine master/house distinction, two
    # shipments, or an OCR error. No majority vote resolves their meaning.
    references = set()
    for s in sheets:
        references.update(s.bill_values)
        if s.pair and s.pair["parsed"]:
            ref = s.pair["parsed"]["repeated_reference"]
            if ref and ref["kind"] == "bill":
                references.add(ref["text"])
    if len(references) > 1:
        limits.append("competing_bill_values")
    return scope, limits


def _identity(first, sheet, pair, ref, competing):
    if pair["same_shipment"] is False or competing:
        return "conflict"
    if pair["same_shipment"] is not True:
        return "reference_only" if ref else "unresolved"
    if first.texts is None:
        return "receipt_only"
    if (
        first.bill_values
        and first.bill_values == sheet.bill_values
        and not (first.incomplete_bill or sheet.incomplete_bill)
    ):
        return "bill_field_match"
    if not ref:
        return "claim_only"
    if ref["first"]["entered"] and ref["later"]["entered"]:
        return "entered_reference"
    return "reference_only"


def _role(selected, local, pair):
    """Return a precise subtype only where the staged and cited roles agree."""
    if selected == "F" and local == "cover_bl":
        return local, "cited_face"
    if not pair:
        return None, "unresolved"
    role = pair["page_role"]
    if pair["relationship"] == "repeat" or pair["same_shipment"] is False:
        return None, "conflict"
    if selected == "L" and role == "legal_terms" and pair["relationship"] == "other":
        return (role, "cited_terms") if local == role else (None, "terms_disputed")
    if (
        selected == "R"
        and role in _RIDERS
        and pair["relationship"] == "continuation"
        and pair["same_shipment"] is True
    ):
        if local == role:
            return role, "cited_rider"
        if local in _RIDERS:
            return None, "rider_subtype_disputed"
        return None, "rider_disputed"
    return None, "conflict" if role or local else "unresolved"


def _page(first, sheet, competing):
    m, p = sheet.member, sheet.proposal
    pair = sheet.pair["parsed"] if sheet.pair else None
    role = m["controls"].get("page_role")
    local = role["value"] if role and role["line_ids"] and role["mask"] == "proposed" else None
    proposed, support = _role(m["role"], local, pair)
    reasons = []
    reference = None
    identity = "unresolved"
    if not p or p["reader_errors"]:
        reasons.append(m["stage_status"])
    elif not local:
        reasons.append("missing_role_citation")
    if sheet is first and m["role"] == "F":
        identity = "cover" if proposed else "unresolved"
    elif sheet.pair:
        if pair:
            ref = pair["repeated_reference"]
            if ref:
                reference = dict(
                    kind=ref["kind"],
                    first=first.anchor(ref, "first"),
                    later=sheet.anchor(ref, "later"),
                )
            identity = _identity(first, sheet, pair, reference, competing)
            if pair["relationship"] == "repeat":
                reasons.append("possible_copy")
            if pair["same_shipment"] is False:
                reasons.append("different_shipment_claim")
            if pair["page_role"] != local:
                reasons.append("role_disagreement")
            if m["role"] == "R" and identity != "bill_field_match":
                reasons.append("rider_identity_unresolved")
        else:
            reasons.append("pair_read_failed")
    elif p and m["role"] in {"R", "L"}:
        reasons.append("no_pair_read")
    if p and m["role"] == "L" and (p["cargo_logical_records"] or p["unresolved_record_line_ids"]):
        reasons.append("entered_cargo_on_terms")
        proposed, support = None, "terms_disputed"
    if proposed is None:
        reasons.append("unresolved_role")
    return dict(
        **{
            k: m[k]
            for k in (
                "source_sha256",
                "source_page_index",
                "page_index",
                "role",
                "artwork",
                "stage_status",
                "proposal_sha256",
            )
        },
        local_role=p["page_role"] if p else None,
        local_line_ids=list(role["line_ids"]) if role else [],
        pair_call_id=sheet.pair["call_id"] if sheet.pair else None,
        pair_role=pair["page_role"] if pair else None,
        first_line_ids=list(pair["first_line_ids"]) if pair else [],
        later_line_ids=list(pair["later_line_ids"]) if pair else [],
        bill_field_citations=sheet.bill_lines,
        incomplete_bill_field=sheet.incomplete_bill if sheet.texts and sheet.owners else None,
        relationship=pair["relationship"] if pair else None,
        same_shipment=pair["same_shipment"] if pair else None,
        reference=reference,
        identity_support=identity,
        page_role=proposed,
        role_support=support,
        reasons=reasons,
    )


def _check_extension(sheets, pages):
    """Veto obvious repeats without treating text changes as proof of new facts."""
    seen = set()
    for sheet, page in zip(sheets, pages, strict=True):
        page["changed_entry_line_ids"] = None
        if sheet.texts and sheet.owners and page["role"] == "R" and seen:
            changed = sorted(
                i
                for i, (_, _, text) in sheet.entered.items()
                if sheet.owners[i]["semantic_role"] not in (None, "bl_number", "page_number")
                and text not in seen
            )
            page["changed_entry_line_ids"] = changed
            if not changed and page["relationship"] == "continuation":
                page["reasons"].append("no_distinct_body_entry")
                if page["page_role"] in _RIDERS:
                    page.update(page_role=None, role_support="rider_disputed")
                    page["reasons"].append("unresolved_role")
        seen.update(text for _, _, text in sheet.entered.values())


def _records(sheet):
    if sheet.proposal is None or sheet.proposal["reader_errors"]:
        return []
    return sheet.proposal["cargo_logical_records"]


def _anchors(sheet):
    """Index only single fully entered equipment values in proposed container rows.

    Validation is a positive corroboration here. An OCR error or an invalid
    check digit must never erase the source row or turn it into a negative.
    """
    result = {}
    for j, r in enumerate(_records(sheet)):
        if (
            r["continuation"] in (None, "none")
            or r["record_type"] != "container_row"
            or sheet.proposal["masks"]["cargo_logical_records"][j] != "proposed"
            or any(i not in sheet.entered for i in r["line_ids"])
        ):
            continue
        valid = []
        for i in r["line_ids"]:
            value = sheet.entered[i][2]
            try:
                _EQUIPMENT.validate_python(value, strict=True)
            except ValidationError:
                continue
            valid.append((value, i))
        if len(valid) == 1:
            value, i = valid[0]
            # A second mention anywhere on this sheet makes the endpoint
            # ambiguous. Search embedded mentions too, without repairing OCR.
            if sum(text.count(value) for text in sheet.texts.values()) == 1:
                result[value] = (j, i)
    return result


def _links(sheets, pages, limits):
    """Preserve both ends of each direction, including one-sided requests."""
    requests = {}
    unknown_lines = []
    total = none = 0
    for ix, sheet in enumerate(sheets):
        page = sheet.member["page_index"]
        if sheet.proposal and sheet.proposal["unresolved_record_line_ids"]:
            unknown_lines.append(
                dict(page_index=page, line_ids=list(sheet.proposal["unresolved_record_line_ids"]))
            )
        for j, r in enumerate(_records(sheet)):
            total += 1
            direction = r["continuation"]
            if direction == "none":
                none += 1
                continue
            for side in ("from_previous", "to_next") if direction == "both" else (direction,):
                requests[ix, j, side] = dict(
                    page_index=page,
                    record_index=j,
                    direction=side,
                    line_ids=list(r["line_ids"]),
                    reason="direction_unknown" if side is None else "no_reciprocal_endpoint",
                )
    links = []
    if any(side for _, _, side in requests):
        directions = {(ix, side) for ix, _, side in requests if side}
        boundaries = set()
        for (ix, _, side), item in requests.items():
            if side is None:
                continue
            following = side == "to_next"
            peer = ix + (1 if following else -1)
            if limits:
                item["reason"] = "restricted_packet"
            elif not 0 <= peer < len(sheets):
                item["reason"] = "outside_packet"
            elif (peer, "from_previous" if following else "to_next") in directions:
                item["reason"] = "no_unique_row_evidence"
                boundaries.add(max(ix, peer))
        if boundaries:
            anchors = {i: _anchors(sheets[i]) for i in boundaries | {j - 1 for j in boundaries}}
            for ix in sorted(boundaries):
                before, after = pages[ix - 1], pages[ix]
                if (
                    before["page_role"] not in _RIDERS | {"cover_bl"}
                    or after["page_role"] not in _RIDERS
                    or before["identity_support"] not in {"cover", "bill_field_match"}
                    or after["identity_support"] != "bill_field_match"
                    or after["source_sha256"] != before["source_sha256"]
                    or after["source_page_index"] != before["source_page_index"] + 1
                ):
                    continue
                for value, (j, i) in anchors[ix - 1].items():
                    if value not in anchors[ix]:
                        continue
                    k, h = anchors[ix][value]
                    source, target = (ix - 1, j, "to_next"), (ix, k, "from_previous")
                    if source not in requests or target not in requests:
                        continue
                    left = {sheets[ix - 1].entered[n][2] for n in requests[source]["line_ids"]}
                    right = {sheets[ix].entered[n][2] for n in requests[target]["line_ids"]}
                    if not right - left:
                        continue
                    links.append(
                        dict(
                            source=[ix - 1, j],
                            target=[ix, k],
                            source_line_id=i,
                            target_line_id=h,
                            evidence="reciprocal_unique_equipment_with_new_entry",
                            status="proposed",
                        )
                    )
                    del requests[source], requests[target]
    return dict(
        records_total=total,
        records_claiming_none=none,
        record_links=links,
        unresolved_endpoints=list(requests.values()),
        unresolved_record_lines=unknown_lines,
    )


def analyze(doc, proposals, pairs, *, native_pages=None):
    """Analyze one digest-checked R38 review document, without mutating its rows.

    Supply its ordered proposals (including failures) and reconciled pair
    receipts in *logical later-page order*. Optional native_pages maps original
    (source_sha256, source_page_index) keys to NativeIndex.get rows. If supplied,
    every requested page must be present. With receipts alone there is no fresh
    text verification, identity support or record linking.

    pages preserves all occurrences. page_role_sequence holds tentative exact
    roles or nulls, never forced rider subtypes. sequence_supported concerns
    observable role order and cited membership only. Generic terms do not need
    a shipment claim. It cannot certify identity or prove cargo completeness.
    changed_entry_line_ids cites literal entered strings new to earlier reads,
    excluding explicit number fields. This can block a suspected repeat but
    OCR variation, counters in other cells or resegmentation can also differ.
    Source and target addresses are [logical page, zero-based proposal record].
    A "both" record creates two directional obligations. An unknown direction
    creates one unresolved item. "none" is a page claim, never a proven negative.
    """
    sheets = bind(doc, proposals, pairs, native_pages)
    scope, limits = _scope(doc, sheets, native_pages is not None)
    pages = [_page(sheets[0], s, "competing_bill_values" in limits) for s in sheets]
    _check_extension(sheets, pages)
    sequence = [p["page_role"] for p in pages] if doc["use"] == "bill" else None
    return dict(
        pdf_id=doc["pdf_id"],
        split=doc["split"],
        use=doc["use"],
        scope=scope,
        disposition=doc["disposition"],
        restrictions=limits,
        pages=pages,
        page_role_sequence=sequence,
        sequence_supported=not limits
        and all(
            p["page_role"] and (p["role"] != "R" or p["identity_support"] == "bill_field_match")
            for p in pages
        ),
        **_links(sheets, pages, limits),
        identity_certified=False,
        training_approved=False,
    )
