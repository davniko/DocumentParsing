"""Physical cargo draws and precision-bounded declarations for R35 bills."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from math import exp, fsum, isfinite, log, sqrt
from typing import Any

from document_ocr.synthesis.transport_capacity import TransportCapacityLimits, equipment_capacity

# Nominal envelopes from mpci_bl_diversified_cargo_sampling_v1. Generation has no
# tolerance for declarations above the published reference. R35 additionally
# limits its sampled payload to 28 t and its sampled volume to 68 cubic metres.
_LIMITS = TransportCapacityLimits(
    policy="source_type_aware_maersk_upper_bounds_v1",
    published_reference_margin_fraction=Decimal(0),
    twenty_standard_payload_kg=Decimal(28300),
    twenty_standard_volume_m3=Decimal("33.2"),
    forty_standard_payload_kg=Decimal(28870),
    forty_standard_volume_m3=Decimal("67.7"),
    forty_high_cube_payload_kg=Decimal(28690),
    forty_high_cube_volume_m3=Decimal("76.4"),
    forty_five_high_cube_payload_kg=Decimal(27650),
    forty_five_high_cube_volume_m3=Decimal(86),
    out_of_gauge_payload_kg=Decimal(47300),
    unclassified_payload_kg=Decimal(47300),
    unclassified_volume_m3=Decimal(86),
)

# Exact international avoirdupois definition, as in transport_capacity.
KG_PER_POUND = 0.45359237
_KG = {"kilogram": Decimal(1), "metric_tonne": Decimal(1000), "pound": Decimal(str(KG_PER_POUND))}


@cache
def _limits(size: str | None, kind: str | None) -> tuple[int, float]:
    capacity = equipment_capacity({"sizeCategory": size, "typeCategory": kind}, _LIMITS)
    if capacity.family == "unclassified" and (size is not None or kind is not None):
        raise ValueError(f"Unrecognized R35 equipment pair: {size}, {kind}")
    volume = capacity.volume_m3
    # Open and out-of-gauge equipment has no enclosed-volume limit.
    return min(28000, int(capacity.payload_kg)), 68.0 if volume is None else min(
        68.0, float(volume)
    )


@dataclass(frozen=True, slots=True)
class Load:
    quantity: int
    gross_kg: float
    volume_m3: float
    max_kg: int
    max_m3: float


# Coefficients from scripts/fit_r37_loads.py, using only historical R34
# training examples in unblocked generator training groups. The two count
# strata share the same transformation, with equipment-specific denominators.
_SINGLE = (0.4939, 2.6439, 2.2957, 1.037, 3.1723)
_MULTI = (1.9143, 2.1968, 0.8339, -2.7428, 3.237)


def draw_loads(
    containers: Sequence[Mapping[str, Any]],
    quantities: Sequence[int],
    *,
    unit_kg: float,
    unit_m3: float,
    kg_range: Sequence[float],
    m3_range: Sequence[float],
    tare_by_id: Mapping[str, int],
) -> dict[str, Load]:
    """Turn paired package demands into whole, feasible loads before disclosure."""
    kg_low, kg_high = kg_range
    m3_low, m3_high = m3_range
    if (
        not quantities
        or min(quantities) <= 0
        or not 0 < kg_low <= unit_kg <= kg_high < float("inf")
        or not 0 < m3_low <= unit_m3 <= m3_high < float("inf")
    ):
        raise ValueError("Expected positive demands and units in the commodity ranges")
    a, b, c, d, e = _SINGLE if len(containers) == 1 else _MULTI
    loads = {}
    for ctr, demand in zip(containers, quantities, strict=True):
        key = ctr["equipmentIdentifier"]
        if not key or key in loads:
            raise ValueError("Missing or repeated equipment identifier")
        max_kg, max_m3 = _limits(ctr.get("sizeCategory"), ctr.get("typeCategory"))
        if tare_by_id:
            # Keep the existing 30,480 kg packed-mass ceiling on VGM bills.
            if key not in tare_by_id:
                raise ValueError(f"Missing tare for {key}")
            tare = tare_by_id[key]
            if tare <= 0 or tare >= 30480:
                raise ValueError(f"Infeasible tare for {key}")
            max_kg = min(max_kg, 30480 - tare)
        if kg_low > max_kg or m3_low > max_m3:
            raise ValueError(f"Even one package would exceed capacity for {key}")

        # Map log demand to utilization, coupling volume to both demand scores.
        # The logistic link leaves room at both ends of each capacity interval.
        mass_score = log(demand * unit_kg / max_kg)
        volume_score = log(demand * unit_m3 / max_m3)
        mass_fill = 1 / (1 + exp(-(a + b * mass_score)))
        volume_fill = 1 / (1 + exp(-(c + d * mass_score + e * volume_score)))

        # The closest pair in log space at the requested density divides the
        # correction equally between package mass and volume. Respect the
        # commodity's unit ranges, then pack to the limiting utilization with
        # whole units. No mass or cube is shaved from the last package.
        ratio = (max_kg * mass_fill * unit_m3) / (max_m3 * volume_fill * unit_kg)
        adjustment = sqrt(ratio)
        kg = min(max_kg, kg_high, max(kg_low, unit_kg * adjustment))
        cube = min(max_m3, m3_high, max(m3_low, unit_m3 / adjustment))
        capacity = min(max_kg / kg, max_m3 / cube)
        qty = max(1, min(int(capacity), round(capacity * max(mass_fill, volume_fill))))
        loads[key] = Load(qty, qty * kg, qty * cube, max_kg, max_m3)
    if tare_by_id and len(loads) != len(tare_by_id):
        raise ValueError("Unexpected equipment in tare map")
    return loads


@cache
def _max_steps(limit: float, unit: str, scale: int) -> int:
    # Flooring at the *declared* precision prevents an extra pound (or fraction
    # of a pound) from undoing a tight kg bound after conversion.
    factor = Decimal(1) if unit == "cubic_metre" else _KG[unit]
    return int(Decimal(str(limit)) * scale // factor)


def declare_measure(
    loads: Mapping[str, Load], unit: str, dp: int, rng: random.Random
) -> tuple[int | float, dict[str, int | float]]:
    """Round once in integer display steps, assigning only last-step residuals.

    Equal stowage often ties. Random tie priorities in canonical ID order avoid
    favoring the first printed row, and survive reordering of the schedule.
    """
    if not loads or dp < 0:
        raise ValueError("Expected nonempty loads and nonnegative precision")
    scale = 10**dp
    volume = unit == "cubic_metre"
    factor = scale if volume else scale / float(_KG[unit])
    parts: dict[str, int] = {}
    eligible = []
    raw_steps = []
    for key in sorted(loads):
        load = loads[key]
        raw, limit = (load.volume_m3, load.max_m3) if volume else (load.gross_kg, load.max_kg)
        ceiling = _max_steps(limit, unit, scale)
        if not isfinite(raw) or not 0 < raw <= limit or ceiling < 1:
            raise ValueError(f"Infeasible {unit} declaration for {key}")
        bounded = min(ceiling, max(1.0, raw * factor))
        raw_steps.append(bounded)
        parts[key] = whole = int(bounded)
        priority = rng.random()
        if whole < ceiling and bounded > whole:
            eligible.append((bounded - whole, priority, key))
    total = round(fsum(raw_steps))
    residual = total - sum(parts.values())
    if not 0 <= residual <= len(eligible):
        raise ValueError(f"No feasible rounding allocation for {unit}")
    if residual:
        eligible.sort(reverse=True)
        for _, _, key in eligible[:residual]:
            parts[key] += 1
    if dp == 0:
        return total, {key: parts[key] for key in loads}
    return total / scale, {key: parts[key] / scale for key in loads}


def packed_mass_kg(gross: float, unit: str, tare: int, dp: int) -> int | float:
    """Combine the declared gross and printed tare before rounding the VGM."""
    kg = round(Decimal(str(gross)) * _KG[unit] + tare, dp)
    return int(kg) if kg == int(kg) else float(kg)
