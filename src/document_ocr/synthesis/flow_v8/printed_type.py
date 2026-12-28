"""Edition-level cover print treatment sampled from aggregate training observations."""

from __future__ import annotations

from dataclasses import dataclass

from .repro import derive_sub_rng
from .stationery import CaptionCasing

PRINT_PROTOCOL = "native_cover_print_v1"

# Source scope of the study. Do not extrapolate ordinary headings to the masthead,
# legal text, stamps, rider conventions or independent monetary-grid typography.
COVER_CAPTION_ROLES = frozenset(
    [
        "shipper",
        "consignee",
        "notify",
        "also_notify",
        "delivery_agent",
        "forwarding_agent",
        "port_loading",
        "port_discharge",
        "place_delivery",
        "place_receipt",
        "vessel_only",
        "voyage_only",
        "vessel_voyage",
        "pre_carriage",
        "place_issue",
        "booking_ref",
        "bl_number",
        "export_refs",
        "service_contract",
        "other_ref_box",
        "signature",
        "num_originals",
        "freight_payable",
        "sob_stamp",
    ]
)


@dataclass(frozen=True, slots=True)
class CoverPrint:
    upper_mass: float
    mixed_mass: float
    size_pt: float
    left_pt: float
    top_pt: float
    centered: frozenset[str] = frozenset()


# V8.3 train only, 551 covers with >=5 role-confirmed exact native PDF headings
# in physically observed cells. Group by nearest point and corroborated centering.
# Each row contains uppercase and mixed support mass (one vote per visual cluster
# divided over its observed pages), median page em, optical median rule clearances
# for non-centered text, and roles centered on a majority of pages in that group.
# Inset targets are in points at the standard 595.28 pt page width. Existing
# clearance and available-space constraints take precedence in individual cells.
_PROFILES = (
    CoverPrint(10.64726, 8.98593, 5.00, 3.24, 1.08),
    CoverPrint(0, 0.14153, 5.00, 3.24, 1.08, frozenset({"service_contract", "signature"})),
    CoverPrint(5.28333, 13.34917, 6.00, 4.68, 3.60),
    CoverPrint(4.64957, 9.52525, 6.95, 3.96, 2.52),
    CoverPrint(
        7.09414,
        0.5,
        7.00,
        5.04,
        6.12,
        frozenset(
            {
                "bl_number",
                "place_receipt",
                "port_discharge",
                "port_loading",
                "pre_carriage",
                "vessel_only",
            }
        ),
    ),
    CoverPrint(2.83333, 14.99048, 8.01, 2.52, 2.52),
    CoverPrint(0, 3.0, 9.00, 1.80, 2.34),
    CoverPrint(0, 3.0, 10.00, 3.24, 3.24),
)
_UPPER = tuple(p.upper_mass for p in _PROFILES)
_MIXED = tuple(p.mixed_mass for p in _PROFILES)


def cover_print_for_edition(profile_id: str, casing: CaptionCasing) -> CoverPrint:
    """A fixed binding per stationery ID, independent of shipment and retry seed."""
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError("Measured cover print requires a nonempty stationery profile_id")
    if casing not in ("upper", "title", "sentence"):
        raise ValueError(f"Unsupported print casing {casing!r}")
    weights = _UPPER if casing == "upper" else _MIXED
    return derive_sub_rng(0, PRINT_PROTOCOL, profile_id).choices(_PROFILES, weights=weights)[0]
