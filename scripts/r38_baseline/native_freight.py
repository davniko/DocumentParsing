"""Protect explicit freight terms from false positives in ancillary charge tables."""

import re
from decimal import Decimal

_GRID = "freight_grid_column_contradiction:expected_prepaid_got_collect_col"
_AMOUNT = re.compile(r"[0-9]+\.[0-9]{2}")
_FEES = {"SPOT BOOKING AMENDMENT FEE", "DEMURRAGE FEE - EXPORT"}


def _row(a, b):
    x, y = a["box"], b["box"]
    return max(x[1], y[1]) < min(x[3], y[3])


def review(record, issue):
    """Scope to bills with an explicit shipment declaration and reconciled accessory fees."""
    if issue != _GRID or record["target"].get("freight", {}).get("paymentArrangement") != "prepaid":
        return None
    cover = record["pages"][0]["regions"]
    evidence = []
    for page in record["pages"]:
        for r in page["regions"]:
            text = r["text"].strip().upper()
            if "FREIGHT COLLECT" in text or "OCEAN FREIGHT" in text or "BASIC FREIGHT" in text:
                return None
            if text == "FREIGHT PREPAID":
                evidence.append([page["index"], r["index"]])
    if not evidence:
        return None
    headings = {}
    for k in ("FREIGHT & CHARGES", "CURRENCY", "PREPAID", "COLLECT"):
        matches = [r for r in cover if r["text"].upper().strip() == k]
        if len(matches) != 1:
            return None
        headings[k] = matches[0]
    charge, currency, prepaid, collect = headings.values()
    if any(not _row(collect, h) for h in (charge, currency, prepaid)):
        return None
    if not all(
        a["box"][2] < b["box"][0]
        for a, b in zip((charge, currency, prepaid), (currency, prepaid, collect), strict=True)
    ):
        return None
    # The nearest header centre can be Collect on a right-aligned prepaid
    # column. Require a complete list of accessory charges and its currency
    # summary, with every amount ending strictly before Collect.
    below = [r for r in cover if r["box"][1] > collect["box"][1]]
    charges = [r for r in below if r["text"].strip().upper() in _FEES]
    amounts = [
        r for r in below if r["box"][2] > prepaid["box"][0] and _AMOUNT.fullmatch(r["text"].strip())
    ]
    if not charges or len(amounts) != len(charges) + 1:
        return None
    total = Decimal(0)
    unit = None
    refs = []
    for i, amt in enumerate(sorted(amounts, key=lambda r: r["box"][1])):
        x1, _, x2, _ = amt["box"]
        if x1 <= currency["box"][2] or x2 >= collect["box"][0]:
            return None
        currencies = [
            r
            for r in below
            if _row(r, amt)
            and _AMOUNT.fullmatch(r["text"].strip()) is None
            and re.fullmatch(r"[A-Z]{3}", r["text"].strip())
            and r["box"][0] < currency["box"][2]
            and r["box"][2] > currency["box"][0]
        ]
        if len(currencies) != 1:
            return None
        code = currencies[0]["text"].strip()
        if unit is not None and code != unit:
            return None
        unit = code
        left = [
            r
            for r in below
            if _row(r, amt) and r["box"][0] < charge["box"][2] and r["box"][2] > charge["box"][0]
        ]
        if len(left) != 1:
            return None
        cell = left[0]
        if i < len(charges):
            if cell not in charges or sum(_row(cell, q) for q in amounts) != 1:
                return None
            total += Decimal(amt["text"].strip())
        elif cell["text"].strip() != code or Decimal(amt["text"].strip()) != total:
            return None
        refs.append([cell["index"], currencies[0]["index"], amt["index"]])
    return {
        "proof": "explicit_prepaid_ancillary_only",
        "declaration": evidence,
        "headers": [h["index"] for h in headings.values()],
        "feesAndTotal": refs,
    }
