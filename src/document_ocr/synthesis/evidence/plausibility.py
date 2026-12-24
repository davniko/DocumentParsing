"""Necessary physical conditions for *declared synthetic* R35 shipment facts.

Use the complete scenario before rendering. An OCR target may have omitted
equipment or read a numeral incorrectly. These checks neither certify evidence
nor justify rewriting an observation or rejecting an extraction.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from fractions import Fraction
from math import isfinite
from typing import Any

from document_ocr.synthesis.evidence import single_item_link_error

# Hapag-Lloyd Container Specification, ISO 668 external dimensions table.
# https://www.hapag-lloyd.com/content/dam/website/downloads/pdf/17038_Update_Container_Specification_engl.pdf#page=4
# Even the entire exterior cuboid (including walls) must hold the declared
# volume. R35's size codes 22, 25, 42, 45, L5 assume the standard 2,438 mm width.
_EXTERIOR_MM3 = {
    "TWENTY_FOOT_STANDARD_HEIGHT": 6058 * 2438 * 2591,
    "TWENTY_FOOT_HIGH_CUBE": 6058 * 2438 * 2896,
    "FORTY_FOOT_STANDARD_HEIGHT": 12192 * 2438 * 2591,
    "FORTY_FOOT_HIGH_CUBE": 12192 * 2438 * 2896,
    "FORTY_FIVE_FOOT_HIGH_CUBE": 13716 * 2438 * 2896,
}
# NIST Handbook 44, Appendix C, international avoirdupois pound.
# https://nvlpubs.nist.gov/nistpubs/hb/2026/NIST.HB.44-2026.pdf#page=536
_KG: dict[str, int | Fraction] = {
    "kilogram": 1,
    "metric_tonne": 1000,
    "pound": Fraction("0.45359237"),
}
_PRODUCTION = re.compile(
    r"(?:PROD(?:UCTION)? DATE|MFG DATE|DATE OF MANUFACTURE)\s*:\s*"
    r"(?:([0-9]{4}-[0-9]{2}-[0-9]{2})|([0-9]{1,2})/([0-9]{1,2})/([0-9]{4}))",
    re.IGNORECASE,
)


def _bound(measure: dict[str, Any], *, upper: bool) -> Fraction:
    """Allow rounding by half a unit in the last retained decimal place.

    JSON numbers lose trailing fractional zeros. A serialized 28.0 could have
    meant 28 whole tonnes. Overlapping intervals cannot prove a contradiction.
    """
    value = Decimal(str(measure["value"]))
    exponent = value.as_tuple().exponent
    if not isinstance(exponent, int) or value <= 0:
        raise ValueError("Expected a finite positive R35 measure")
    # Work in half-steps of the last retained place. The reduced denominator
    # always divides that scale, so the conversion is exact in any Decimal context.
    numerator, denominator = value.as_integer_ratio()
    scale = 2 if denominator == 1 else 2 * 10**-exponent
    steps = numerator * (scale // denominator)
    return Fraction(steps + (1 if upper else -1), scale)


def _mass_kg(measure: dict[str, Any], *, upper: bool) -> Fraction:
    bound = _bound(measure, upper=upper)
    factor = _KG[measure["unit"]]
    return bound if factor == 1 else bound * factor


def _production_after(mark: str, shipment: date) -> bool:
    """A standalone explicit production mark must be later in every valid reading."""
    match = _PRODUCTION.fullmatch(mark.strip())
    if not match:
        return False
    if match[1]:
        try:
            return date.fromisoformat(match[1]) > shipment
        except ValueError:
            return False  # Free text with an invalid date gives no chronological evidence.
    a, b, year = int(match[2]), int(match[3]), int(match[4])
    candidates = []
    for day, month in ((a, b), (b, a)):
        try:
            candidates.append(date(year, month, day))
        except ValueError:
            continue
    return bool(candidates) and min(candidates) > shipment


def plausibility_findings(target: dict[str, Any]) -> tuple[str, ...]:
    """Report only conflicts in a schema-validated, single-item R35 scenario.

    An empty result includes out-of-scope and incomplete cases. The shipment
    must be wholly containerized and disclose its entire equipment list for
    the equipment comparisons. Missing or ambiguous links leave them untested.
    No calculated aggregate is emitted as a shipment declaration.
    """
    items = target.get("goodsItemDetails", ())
    if len(items) != 1:
        return ()
    item = items[0]
    equipment = target.get("containerInformation", ())
    gross = item.get("grossWeight")
    net = item.get("netWeight")
    volume = item.get("volume")
    reasons = []
    if equipment and single_item_link_error(target) is None:
        if volume and all(
            c.get("typeCategory") == "GENERAL_PURPOSE" and c.get("sizeCategory") in _EXTERIOR_MM3
            for c in equipment
        ):
            if volume["unit"] != "cubic_metre":
                raise ValueError("Expected R35 cubic_metre volume")
            exterior = sum(_EXTERIOR_MM3[c["sizeCategory"]] for c in equipment)
            if _bound(volume, upper=False) * 1000**3 > exterior:
                reasons.append("cargo_volume_exceeds_iso_exterior")
        # A packed container includes the goods, securing material and tare.
        # https://www.imo.org/en/ourwork/safety/pages/verification-of-the-gross-mass.aspx
        if gross and all("verifiedGrossMass" in c for c in equipment):
            packed = sum(_mass_kg(c["verifiedGrossMass"], upper=True) for c in equipment)
            if _mass_kg(gross, upper=False) > packed:
                reasons.append("cargo_gross_exceeds_total_vgm")
    if net and gross and _mass_kg(net, upper=False) > _mass_kg(gross, upper=True):
        reasons.append("cargo_net_exceeds_gross")
    if "shippedOnBoardDate" in target:
        shipment = date.fromisoformat(target["shippedOnBoardDate"])
        if any(_production_after(mark, shipment) for mark in item.get("marksAndNumbers", ())):
            reasons.append("production_after_shipment")
    return tuple(reasons)


# The R35 scenario sampler's own single-load ceiling, not a regulatory limit.
_SAMPLER_KG = 28_000
_MASS_UNITS = tuple(_KG)
_VOLUME_UNITS = ("cubic_metre",)
_VGM_UNITS = ("kilogram", "pound")
# Each disclosure mode declares which package levels have a shipment count
# and whether equipment placements carry counts at the selected level.
_QUANTITY_MODES = {
    "equal": ((True,), True),
    "equal_unquantified_secondary": ((True, False), True),
    "nested_different": ((True, True), True),
    "rows_only": ((False,), True),
    "total_only": ((True,), False),
    "neither": ((False,), False),
}


def _valid_measure(measure: object, units: tuple[str, ...]) -> bool:
    if not isinstance(measure, dict) or measure.keys() != {"unit", "value"}:
        return False
    value = measure["value"]
    return (
        measure["unit"] in units
        and (type(value) is int or (type(value) is float and isfinite(value)))
        and value > 0
    )


def _wire_amount(measure: dict[str, Any]) -> Fraction:
    """Keep the exact serialised number, independent of Decimal context precision."""
    return Fraction(Decimal(str(measure["value"])))


def _quantity_error(item: dict[str, Any], options: dict[str, Any]) -> str | None:
    """Reconcile only the declared level, never the sum of nested levels."""
    packages = item.get("numberAndTypeOfPackages", ())
    links = item.get("splitGoodsPlacement", ())
    level = options.get("alloc_pkg_index")
    mode = options.get("cargo_qty_mode")
    if type(level) is not int or not 0 <= level < len(packages):
        return "invalid_package_level"
    for group in (packages, links):
        for row in group:
            if "packageQuantity" in row:
                qty = row["packageQuantity"]
                if type(qty) is not int or qty <= 0:
                    return "invalid_package_quantity"
    # rows_only and total_only are intentional disclosure choices. In particular,
    # breakbulk can have a shipment count and no placement records at all.
    if not isinstance(mode, str) or mode not in _QUANTITY_MODES:
        return "invalid_package_mode"
    levels, has_rows = _QUANTITY_MODES[mode]
    if tuple("packageQuantity" in row for row in packages) != levels:
        return "inconsistent_package_declaration"
    if any(levels) and not levels[level]:
        return "invalid_package_level"
    if any(("packageQuantity" in row) != has_rows for row in links):
        return "inconsistent_placement_quantities"
    total = packages[level].get("packageQuantity")
    if (
        links
        and has_rows
        and total is not None
        and sum(r["packageQuantity"] for r in links) != total
    ):
        return "placement_quantity_mismatch"
    return None


def _partition_findings(
    item: dict[str, Any],
    equipment: list[dict[str, Any]],
    parts: object,
) -> tuple[str, ...]:
    if not isinstance(parts, dict):
        return ("invalid_partition_map",)
    if not parts:
        return ()  # No authored column. Never allocate a shipment value to fill it.
    if parts.keys() != {c["equipmentIdentifier"] for c in equipment}:
        return ("partition_id_mismatch",)
    has_shipment_gross = "grossWeight" in item
    fields = ("grossWeight", "volume") if "volume" in item else ("grossWeight",)
    expected = set(fields)
    if any(not isinstance(row, dict) or row.keys() != expected for row in parts.values()):
        return ("invalid_partition_fields",)

    reasons = []
    for field in fields:
        amounts = [row[field] for row in parts.values()]
        if field == "grossWeight" and not has_shipment_gross:
            # Real bills (e.g. V23/V25/V57) can print per-container gross weights without a
            # declared shipment grand total: validate unit & physical bounds without requiring sum.
            if not all(_valid_measure(m, tuple(_KG)) for m in amounts):
                return ("invalid_partition_measure",)
            if len({m["unit"] for m in amounts}) != 1:
                return ("invalid_partition_measure",)
            continue
        total = item[field]
        if not all(_valid_measure(m, (total["unit"],)) for m in amounts):
            return ("invalid_partition_measure",)
        # Unlike the physical bounds, conservation permits no rounding slack.
        if sum(map(_wire_amount, amounts)) != _wire_amount(total):
            dimension = "gross" if field == "grossWeight" else "volume"
            reasons.append(f"partition_{dimension}_mismatch")

    above_cap = above_vgm = above_exterior = False
    for c in equipment:
        row = parts[c["equipmentIdentifier"]]
        mass = _mass_kg(row["grossWeight"], upper=False)
        above_cap |= mass > _SAMPLER_KG
        if "verifiedGrossMass" in c:
            above_vgm |= mass > _mass_kg(c["verifiedGrossMass"], upper=True)
        size = c.get("sizeCategory")
        if "volume" in row and c.get("typeCategory") == "GENERAL_PURPOSE" and size in _EXTERIOR_MM3:
            above_exterior |= _bound(row["volume"], upper=False) * 1000**3 > _EXTERIOR_MM3[size]
    if above_cap:
        reasons.append("row_gross_exceeds_sampler_cap")
    if above_vgm:
        reasons.append("row_gross_exceeds_vgm")
    if above_exterior:
        reasons.append("row_volume_exceeds_iso_exterior")
    return tuple(reasons)


def _exact_kg(measure: dict[str, Any]) -> Fraction:
    return _wire_amount(measure) * _KG[measure["unit"]]


def _tare_error(
    item: dict[str, Any],
    equipment: list[dict[str, Any]],
    options: dict[str, Any],
) -> str | None:
    """Check the optional authored model VGM = displayed gross in kg + integer tare.

    Only the packed mass is rounded again. Without partitions, a complete
    set of VGMs can constrain the total without inferring individual loads.
    """
    tares = options["ctr_tare_by_id"]
    if not isinstance(tares, dict) or tares.keys() != {c["equipmentIdentifier"] for c in equipment}:
        return "tare_id_mismatch"
    if any(type(kg) is not int or kg <= 0 for kg in tares.values()):
        return "invalid_tare"
    parts = options["per_ctr_measures"]
    lower = upper = Fraction()
    complete = True
    for c in equipment:
        if "verifiedGrossMass" not in c:
            complete = False
            continue
        key = c["equipmentIdentifier"]
        packed = c["verifiedGrossMass"]
        lo = _mass_kg(packed, upper=False) - tares[key]
        hi = _mass_kg(packed, upper=True) - tares[key]
        if hi <= 0 or (parts and not lo <= _exact_kg(parts[key]["grossWeight"]) <= hi):
            return "row_vgm_tare_mismatch"
        lower += lo
        upper += hi
    if (
        complete
        and equipment
        and not parts
        and "grossWeight" in item
        and not lower <= _exact_kg(item["grossWeight"]) <= upper
    ):
        return "cargo_vgm_tare_mismatch"
    return None


def authored_constraint_findings(
    target: dict[str, Any], render_options: dict[str, Any]
) -> tuple[str, ...]:
    """Reject fresh single-item R35 proposals on any returned reason.

    Supply the canonical, schema-validated *source* target and the effective
    render options from the same draw. Empty partitions disclose no row masses.
    Missing size, type or VGM leaves only that comparison untested. The historical
    capture receipt continues to use plausibility_findings alone.
    """
    items = target.get("goodsItemDetails", ())
    if len(items) != 1:
        return ("expected_single_goods_item",)
    item = items[0]
    equipment = target.get("containerInformation", [])
    identifiers = {c["equipmentIdentifier"] for c in equipment}
    if len(identifiers) != len(equipment):
        return ("duplicate_equipment_identifier",)
    link_error = single_item_link_error(target)
    if link_error:
        return (link_error,)
    for field in ("grossWeight", "netWeight", "volume"):
        units = _VOLUME_UNITS if field == "volume" else _MASS_UNITS
        if field in item and not _valid_measure(item[field], units):
            return ("invalid_shipment_measure",)
    if any(
        "verifiedGrossMass" in c and not _valid_measure(c["verifiedGrossMass"], _VGM_UNITS)
        for c in equipment
    ):
        return ("invalid_vgm",)

    reasons = list(plausibility_findings(target))
    if (
        equipment
        and "grossWeight" in item
        and _mass_kg(item["grossWeight"], upper=False) > len(equipment) * _SAMPLER_KG
    ):
        reasons.append("cargo_gross_exceeds_sampler_cap")
    quantity_error = _quantity_error(item, render_options)
    if quantity_error:
        reasons.append(quantity_error)
    partition = _partition_findings(item, equipment, render_options.get("per_ctr_measures"))
    reasons.extend(partition)
    if "ctr_tare_by_id" in render_options and not partition:
        tare_error = _tare_error(item, equipment, render_options)
        if tare_error:
            reasons.append(tare_error)
    return tuple(reasons)
