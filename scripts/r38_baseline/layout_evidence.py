"""Supplemental OCR witnesses for two specific replay gate findings.

The existing findings remain on the ledger. A positive review identifies
physical region indices supporting that finding's value and role. Any other
finding or a missing, competing or contradictory witness stays unresolved.
"""

from __future__ import annotations

import re
from decimal import Decimal


def _same_line(a, b):
    return min(a["box"][3], b["box"][3]) > max(a["box"][1], b["box"][1])


def _under(column, region):
    center = (region["box"][0] + region["box"][2]) / 2
    return column["box"][0] <= center <= column["box"][2] and column["box"][3] <= region["box"][1]


def _label(region):
    return " ".join(region["text"].strip().upper().split())


def _exact(value, amount):
    token = _label(value)
    return bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token)) and Decimal(token) == Decimal(
        str(amount)
    )


def _one(regions, label):
    matches = [z for z in regions if _label(z) == label]
    return matches[0] if len(matches) == 1 else None


def _volume(record):
    items = record["target"].get("goodsItemDetails", [])
    if len(items) != 1:
        return None
    vol = items[0].get("volume")
    mass = items[0].get("grossWeight")
    if not vol or not mass or vol["unit"] != "cubic_metre" or mass["unit"] != "kilogram":
        return None
    evidence = []
    for page in record["pages"]:
        regions = page["regions"]
        for label in regions:
            total = re.fullmatch(r"WEIGHT IN KGS TOTAL:\s*([0-9]+) CONTAINER\(S\)", _label(label))
            if not total:
                continue
            if int(total[1]) != len(record["target"].get("containerInformation", [])):
                return None
            volume = _one(regions, "MEASUREMENT")
            weight = _one(regions, "GROSS WEIGHT")
            unit = _one(regions, "CBM")
            if not (
                weight
                and volume
                and unit
                and _same_line(weight, volume)
                and _under(volume, unit)
                and unit["box"][3] < label["box"][1]
            ):
                return None
            row = [z for z in regions if _same_line(z, label)]
            kg = [z for z in row if _under(weight, z)]
            cbm = [z for z in row if _under(volume, z)]
            if (
                len(kg) != 1
                or len(cbm) != 1
                or kg[0]["box"][2] > cbm[0]["box"][0]
                or not _exact(kg[0], mass["value"])
                or not _exact(cbm[0], vol["value"])
            ):
                return None
            # Another unit between the column title and this row defeats the binding.
            if any(
                _under(volume, z)
                and z["box"][1] < label["box"][1]
                and re.search(r"\b(?:CFT|CUFT|FT3|FT³|LITRES?|LITERS?)\b", _label(z))
                for z in regions
            ):
                return None
            evidence.append(
                {
                    "page": page["index"],
                    "total": label["index"],
                    "grossKg": [weight["index"], kg[0]["index"]],
                    "volumeCbm": [volume["index"], unit["index"], cbm[0]["index"]],
                }
            )
    if evidence:
        return {"proof": "same_row_quantity_weight_volume", "witnesses": evidence}
    return None


def _prefix(region, name):
    return bool(re.match(re.escape(name) + r"(?:$|[\s,./(-])", _label(region)))


def _ports(record):
    route = record["target"].get("route", {})
    load, discharge = [
        " ".join(route.get(k, {}).get("name", "").upper().split())
        for k in ("portOfLoading", "portOfDischarge")
    ]
    if not load or not discharge or load in discharge or discharge in load:
        return None
    evidence = []
    for page in record["pages"]:
        regions = page["regions"]
        a = _one(regions, "PORT OF LOADING")
        b = _one(regions, "PORT OF DISCHARGE")
        if not (a and b and _same_line(a, b) and a["box"][2] < b["box"][0]):
            return None
        # The headings are centered in adjacent columns. Entered values start
        # at their left margins and can fall outside the heading's painted box.
        # Resolve the row jointly using its repeated pitch and direction.
        ax, bx = a["box"][0], b["box"][0]
        pitch = bx - ax
        h = max(z["box"][3] - z["box"][1] for z in (a, b))
        pairs = []
        for left in regions:
            if not (_prefix(left, load) or _prefix(left, discharge)):
                continue
            if not (
                a["box"][1] < left["box"][1] <= a["box"][3] + h
                and abs(left["box"][0] - ax) < pitch / 2
            ):
                continue
            for right in regions:
                if not (
                    _same_line(left, right) and (_prefix(right, load) or _prefix(right, discharge))
                ):
                    continue
                if not (
                    b["box"][1] < right["box"][1] <= b["box"][3] + h
                    and abs(right["box"][0] - bx) < pitch / 2
                ):
                    continue
                if abs((right["box"][0] - left["box"][0]) - pitch) > h:
                    continue
                if not (_prefix(left, load) and _prefix(right, discharge)):
                    return None
                pairs.append((left["index"], right["index"]))
        if len(pairs) != 1:
            return None
        evidence.append(
            {
                "page": page["index"],
                "loading": [a["index"], pairs[0][0]],
                "discharge": [b["index"], pairs[0][1]],
            }
        )
    if len(evidence) >= 2:
        return {"proof": "corroborated_port_columns", "witnesses": evidence}
    return None


def review(record: dict, issue: str) -> dict | None:
    if issue == "measure_unit_missing:goods[0].volume:cubic_metre":
        return _volume(record)
    if issue in {"port_role_swap:pol_slot_has_pod", "port_role_swap:pod_slot_has_pol"}:
        return _ports(record)
    return None
