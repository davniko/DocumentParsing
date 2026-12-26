"""Physical checks for singleton cargo totals missed by the general unit reader."""

from __future__ import annotations

import re
from decimal import Decimal

from scripts.r38_baseline.layout_evidence import _label, _one, _same_line

_GROSS = "measure_unit_missing:goods[0].grossWeight:kilogram"
_VOLUME = "measure_unit_missing:goods[0].volume:cubic_metre"


def _center(r: dict) -> float:
    return (r["box"][0] + r["box"][2]) / 2


def _column(row: list[dict], header: dict) -> dict | None:
    left, _, right, _ = header["box"]
    cells = [r for r in row if left <= _center(r) <= right]
    return cells[0] if len(cells) == 1 else None


def _adjacent(a: dict, b: dict) -> bool:
    """Allow one free line between local cells, measured with their own heights."""
    _, t, _, u = a["box"]
    _, y, _, v = b["box"]
    return t + u < y + v and y - u <= max(u - t, v - y)


def _amount(r: dict, pattern: str, expected: Decimal) -> bool:
    match = re.fullmatch(pattern, _label(r))
    if not match:
        return False
    text = match[1]
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    return Decimal(text) == expected


def _witness(kind: str, regions: list[dict]) -> dict:
    return {"proof": kind, "page": 0, "regions": [r["index"] for r in regions]}


def _gross(regions: list[dict], mass: Decimal, kg: dict, cbm: dict) -> dict | None:
    # The kg caption straddles the right edge of its heading. Assign by the
    # midpoint of the gap to the adjacent measurement column and verify that
    # the number physically spans both its caption and its heading.
    total = _one(regions, "TOTAL")
    if not total or total["box"][2] > kg["box"][0]:
        return None
    left = kg["box"][0]
    boundary = (kg["box"][2] + cbm["box"][0]) / 2
    band = [
        r
        for r in regions
        if _center(r) >= left and r["box"][1] >= kg["box"][3] and r["box"][1] < total["box"][3]
    ]
    if [_label(r) for r in band[:-1]] != ["KGS", "CBM"]:
        return None
    unit, other, num = band
    if not (
        _same_line(unit, other)
        and _same_line(total, num)
        and _adjacent(kg, unit)
        and _adjacent(unit, num)
        and _center(unit) < boundary
        and _center(num) < boundary
        and cbm["box"][0] <= _center(other) <= cbm["box"][2]
        and num["box"][0] < kg["box"][2]
        and num["box"][0] <= _center(unit) <= num["box"][2]
    ):
        return None
    # A single comma after 1-3 digits may denote thousands. A longer
    # ungrouped integer part rules out that reading.
    if not _amount(num, r"([1-9][0-9]{3,},[0-9]{3})", mass):
        return None
    return _witness("headed_gross_total_decimal_comma", [kg, cbm, unit, other, total, num])


def _volume(
    regions: list[dict], mass: Decimal, volume: Decimal, kg: dict, cbm: dict, eq: dict
) -> dict | None:
    if eq["box"][2] >= kg["box"][0]:
        return None
    row = [
        r
        for r in regions
        if eq["box"][1] <= (r["box"][1] + r["box"][3]) / 2 <= eq["box"][3]
        and _center(r) >= kg["box"][0]
    ]
    weight = _column(row, kg)
    measure = _column(row, cbm)
    if not weight or not measure or not _same_line(weight, measure):
        return None
    if weight["box"][2] > measure["box"][0]:
        return None
    if len(row) == 3:
        # Distinguish gross from the intervening tare column. The gross
        # amount's ungrouped leading digits disambiguate the decimal mark.
        tare = _one(regions, "TARE")
        if (
            not tare
            or not _same_line(tare, kg)
            or not kg["box"][2] <= tare["box"][0] < tare["box"][2] <= cbm["box"][0]
        ):
            return None
        tare_amount = _column(row, tare)
        if not tare_amount or not re.fullmatch(r"[0-9]+", _label(tare_amount)):
            return None
        units = [
            r
            for r in regions
            if _center(r) >= kg["box"][0]
            and kg["box"][3] <= (r["box"][1] + r["box"][3]) / 2 < weight["box"][1]
            and r not in row
        ]
        if [_label(r) for r in units] != ["CARGO", "KGS", "KGS", "CBM"]:
            return None
        cargo, first, second, unit = units
        if not (
            _column([cargo], kg)
            and _column([first], kg)
            and _column([second], tare)
            and _column([unit], cbm)
            and _same_line(first, second)
            and _same_line(first, unit)
            and _adjacent(kg, cargo)
            and _adjacent(cargo, first)
            and _adjacent(first, weight)
            and _adjacent(unit, measure)
        ):
            return None
        if not _amount(weight, r"([1-9][0-9]{3,}\.[0-9]{3})", mass) or not _amount(
            measure, r"([0-9]+\.[0-9]{3})", volume
        ):
            return None
        return _witness(
            "cargo_tare_measurement_columns",
            [kg, tare, cbm, *units, eq, weight, tare_amount, measure],
        )
    if len(row) != 2 or not _adjacent(kg, weight) or not _adjacent(cbm, measure):
        return None
    # Require two identical printings in separate, aligned rows. Grouped
    # thousands followed by a comma establish the decimal convention.
    cells = [
        r
        for r in regions
        if _center(r) >= kg["box"][0]
        and r["box"][1] >= weight["box"][1]
        and re.fullmatch(r"[0-9.,]+ [A-Z0-9³]+", _label(r))
    ]
    if len(cells) != 4 or cells[:2] != [weight, measure]:
        return None
    w, v = cells[2:]
    if not (
        _same_line(w, v)
        and w["box"][1] >= weight["box"][3]
        and _column([w], kg)
        and _column([v], cbm)
        and _label(w) == _label(weight)
        and _label(v) == _label(measure)
    ):
        return None
    if not _amount(weight, r"([1-9][0-9]{0,2}(?:\.[0-9]{3})+,[0-9]{3}) KG", mass) or not _amount(
        measure, r"([0-9]+,[0-9]{3,4}) CBM", volume
    ):
        return None
    return _witness("repeated_grouped_kg_cbm_rows", [kg, cbm, eq, *cells])


def review(record: dict, issue: str) -> dict | None:
    """Require one goods item and a locally complete, role-specific cover observation."""
    if issue not in (_GROSS, _VOLUME):
        return None
    target = record["target"]
    goods = target.get("goodsItemDetails", [])
    if len(goods) != 1:
        return None
    gross = goods[0].get("grossWeight")
    if not gross or gross["unit"] != "kilogram" or gross["value"] <= 0:
        return None
    mass = Decimal(str(gross["value"]))
    regions = record["pages"][0]["regions"]
    kg = _one(regions, "GROSS WEIGHT")
    cbm = _one(regions, "MEASUREMENT")
    if not kg or not cbm or not _same_line(kg, cbm) or kg["box"][2] > cbm["box"][0]:
        return None
    vol = goods[0].get("volume")
    if issue == _GROSS:
        return _gross(regions, mass, kg, cbm) if vol is None else None
    inventory = target.get("containerInformation", [])
    placements = goods[0].get("splitGoodsPlacement", [])
    if (
        not vol
        or vol["unit"] != "cubic_metre"
        or vol["value"] <= 0
        or len(inventory) != 1
        or len(placements) != 1
    ):
        return None
    eid = inventory[0]["equipmentIdentifier"]
    if eid != placements[0]["equipmentIdentifier"]:
        return None
    cells = [r for r in regions if re.sub(r"[ -]", "", _label(r)) == eid]
    if len(cells) != 1:
        return None
    return _volume(regions, mass, Decimal(str(vol["value"])), kg, cbm, cells[0])
