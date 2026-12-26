"""Independent, local evidence for diagnostics that can be caused by interleaved OCR.

Each decision returns the observation used for audit. No issue is cleared because
a reader is usually right. Unresolved evidence remains in the per-child receipt.
"""

from __future__ import annotations

import re
from itertools import pairwise

from scripts.r38_baseline.layout_evidence import review as layout_review
from scripts.r38_baseline.native_freight import review as freight_review
from scripts.r38_baseline.native_long import review as long_review
from scripts.r38_baseline.native_projection import _split_issuer, compact
from scripts.r38_baseline.native_rider import review as rider_review
from scripts.r38_baseline.native_units import review as net_review
from scripts.r38_baseline.native_units_gross import review as measures_review

_ORIGINAL_CAPTIONS = re.compile(
    r"(?:NO\.? OF ORIGINAL B/L(?:S)?|NUMBER OF NEGOTIABLE B/L ISSUED|"
    r"NUMBER OF ORIGI(?:N|NB)AL BILLS OF LADING|NUMBER OF ORIGINAL WAYBILLS|"
    r"NUMBER (?:& SEQUENCE )?OF ORIGINAL B\(S\)/L):?",
    re.I,
)


def original_cells(record):
    """Look for a dedicated count cell under or after its actual caption, never a date."""
    total = record["target"].get("numberOfOriginals")
    if total not in range(6):
        return None
    cover = record["pages"][0]["regions"]
    number_words = ("ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE")
    word = number_words[total]
    direct = re.compile(rf"\[{total}\]\s*ORIGINAL BILLS?\(S\)\s*OF(?: LADING)?", re.I)
    cell = re.compile(rf"(?:0?{total}|{word}(?:\s*\(0?{total}\)|/0?{total})?)", re.I)
    evidence = []
    for i, heading in enumerate(cover):
        label = " ".join(heading["text"].split())
        if direct.fullmatch(label):
            evidence.append([i])
        if not _ORIGINAL_CAPTIONS.fullmatch(label):
            continue
        left, t, r, b = heading["box"]
        for j, candidate in enumerate(cover):
            if i == j:
                continue
            val = candidate["text"].strip()
            x, y, u, v = candidate["box"]
            dy = max(b - t, v - y)
            # One line of free space at most. The reader may encounter a
            # different column between the question and its answer.
            below = y >= t and y - b <= dy and left <= (x + u) / 2 <= r
            same = min(b, v) > max(t, y) and r <= x and x - r <= r - left
            if not (below or same):
                continue
            if cell.fullmatch(val):
                evidence.append([i, j])
            elif re.fullmatch(
                r"(?:[0-5]|ZERO|ONE|TWO|THREE|FOUR|FIVE)(?:\s*\(0?[0-5]\))?", val, re.I
            ):
                return None
    if len(evidence) == 1:
        return {"rule": "dedicated_originals_count", "regions": evidence[0]}
    return None


def declared_registration(record, issue):
    """A nearby registration type line is more specific than the generic exporter ID caption."""
    match = re.fullmatch(
        r"party_id_type_mismatch:shipper\[(\d+)\]:exp=COMMERCIAL_REGISTRATION_NUMBER:got=\['IMPORTER_EXPORTER_REGISTRATION_NUMBER'\]",
        issue,
    )
    if not match:
        return None
    ids = record["target"]["parties"]["shipper"].get("partyIdentifiers", [])
    i = int(match[1])
    if i >= len(ids) or ids[i]["identifierType"] != "COMMERCIAL_REGISTRATION_NUMBER":
        return None
    value = ids[i]["value"]
    for page in record["pages"]:
        regions = page["regions"]
        for j, r in enumerate(regions):
            if value not in r["text"]:
                continue
            x, _, u, _ = r["box"]
            col = [z for z in regions[:j] if min(z["box"][2], u) > max(z["box"][0], x)]
            for n in (1, 2):
                block = [*col[-n:], r]
                if any(
                    c["box"][1] - a["box"][3]
                    > max(a["box"][3] - a["box"][1], c["box"][3] - c["box"][1])
                    for a, c in pairwise(block)
                ):
                    continue
                phrase = " ".join(z["text"].strip() for z in block)
                if re.fullmatch(
                    r"(?:FOREIGN )?EXPORTER (?:REGISTRATION|REGISTRY) TYPE\s*:?\s*COMPANY "
                    r"REGISTRATION NUMBER\s+(?:FOREIGN )?EXPORTER ID\s*:?\s*" + re.escape(value),
                    phrase,
                    re.I,
                ):
                    return {
                        "rule": "explicit_exporter_company_type",
                        "page": page["index"],
                        "regions": [z["index"] for z in block],
                    }
    return None


def notify_identifier(record, issue):
    """Resolve a stacked party column only when full identity and ID share that column."""
    if issue != "party_id_box_swap:notifyParties[0][0]:found_in_consignee_slot":
        return None
    participants = record["target"]["parties"]
    parties = participants.get("notifyParties", [])
    if not parties or not parties[0].get("name"):
        return None
    ids = parties[0].get("partyIdentifiers", [])
    if not ids:
        return None
    id_type, value = ids[0]["identifierType"], ids[0]["value"]
    if any(
        field["value"] == value for field in participants["consignee"].get("partyIdentifiers", [])
    ):
        return None
    labels = {
        "COMMERCIAL_REGISTRATION_NUMBER": "COMMERCIAL REGISTER NO",
        "VALUE_ADDED_TAX_NUMBER": "VAT",
        "TAX_IDENTIFICATION_NUMBER": "TAX ID",
    }
    if id_type not in labels:
        return None
    regions = record["pages"][0]["regions"]
    notice = [i for i, z in enumerate(regions) if re.match(r"^NOTIFY PARTY\b", z["text"], re.I)]
    cons = [i for i, z in enumerate(regions) if z["text"].strip().upper() == "CONSIGNEE"]
    entries = [
        i
        for i, z in enumerate(regions)
        if re.fullmatch(
            re.escape(labels[id_type]) + r":\s*" + re.escape(value) + r"\*?",
            z["text"].strip(),
            re.I,
        )
    ]
    if (
        len(notice) != 1
        or len(cons) != 1
        or len(entries) != 1
        or not cons[0] < notice[0] < entries[0]
    ):
        return None
    h, k = notice[0], entries[0]
    left, top, _, bottom = regions[h]["box"]
    height = bottom - top
    cx, cy = regions[cons[0]]["box"][:2]
    x, y = regions[k]["box"][:2]
    # The repeated headings establish both the column and the party-block pitch.
    if abs(cx - left) > height or abs(x - left) > height or not bottom <= y < top + (top - cy):
        return None
    column = [i for i in range(h + 1, k) if abs(regions[i]["box"][0] - x) <= height]
    name = compact(parties[0]["name"])
    block = [regions[i] for i in [h, *column, k]]
    for a, b in pairwise(block):
        if not (a["box"][1] < b["box"][1] and b["box"][1] - a["box"][3] <= height):
            return None
    text = compact(" ".join(z["text"] for z in block[1:-1]))
    if not name or not (text.startswith(name) or text.startswith("1" + name)):
        return None
    return {"rule": "stacked_notify_name_and_identifier", "page": 0, "regions": [h, *column, k]}


def evidence(record, issue):
    if issue.startswith("numberOfOriginals_"):
        if issue.startswith("numberOfOriginals_contradiction:") and not re.search(
            r":cell=\d\d-\d\d-\d{4}$|:line=three\(3\) original B/L\(s\) have", issue, re.I
        ):
            # Require a demonstrated false alarm: the original reader took
            # a date, or generic boilerplate, in place of a dedicated value.
            return None
        return original_cells(record) or long_review(record, issue)
    if issue.startswith("party_id_type_mismatch:"):
        return declared_registration(record, issue)
    if issue.startswith("party_id_box_swap:"):
        return notify_identifier(record, issue)
    return (
        layout_review(record, issue)
        or net_review(record, issue)
        or measures_review(record, issue)
        or freight_review(record, issue)
        or rider_review(record, issue)
    )


def disposition(record, diagnostics):
    remaining = []
    receipts = []
    for group, items in diagnostics.items():
        for issue in items:
            receipt = None
            if group == "evidence":
                receipt = evidence(record, issue)
            if group == "warnings" and issue == [
                "carrier_name_not_verbatim",
                "transport.carrierName",
            ]:
                issuer = record["target"]["transport"]["carrierName"]
                if _split_issuer(issuer, record["pages"]):
                    receipt = {"rule": "exact_issuer_column"}
            if receipt:
                receipts.append({"group": group, "issue": issue, **receipt})
            else:
                remaining.append([group, issue])
    return remaining, receipts
