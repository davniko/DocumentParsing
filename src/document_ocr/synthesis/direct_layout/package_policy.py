"""Policy for R35 package nouns in commodity sources, before sampling or rendering."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import get_args

from document_ocr.label_schemas.bill_of_lading_r35 import (
    PackageFamilyR35,
    PackageMaterialR35,
    PackageQualifierR35,
)

FAMILIES: tuple[str, ...] = get_args(PackageFamilyR35)
MATERIALS: tuple[str, ...] = get_args(PackageMaterialR35)
QUALIFIERS: tuple[str, ...] = get_args(PackageQualifierR35)
_OTHER = "OTHER_PACKAGE_TYPE"

# Closed spellings come from the schema. Include the commercial aliases defined
# in PackagesR35 and the short noun surfaces used by the direct renderer.
_CLOSED_NOUNS = {f.replace("_", " "): f for f in FAMILIES if f != _OTHER}
_CLOSED_NOUNS.update(
    {
        noun + ("ES" if family == "BOX" else "S"): family
        for noun, family in _CLOSED_NOUNS.items()
        if family not in ("UNPACKAGED", "BULK")
    }
)
_CLOSED_NOUNS.update(
    {
        "CTN": "CARTON",
        "CTNS": "CARTON",
        "PLT": "PALLET",
        "PLTS": "PALLET",
        "PC": "PIECE",
        "PCS": "PIECE",
        "PKG": "PACKAGE",
        "PKGS": "PACKAGE",
        "PACKS": "PACKAGE",
        "COLLI": "PACKAGE",
        "COLLIES": "PACKAGE",
        "SPOOL": "REEL",
        "SPOOLS": "REEL",
        "IBC": "INTERMEDIATE_BULK_CONTAINER",
        "IBCS": "INTERMEDIATE_BULK_CONTAINER",
        "UNPACKED": "UNPACKAGED",
        "UNPACKAGED UNIT": "UNPACKAGED",
        "UNPACKAGED UNITS": "UNPACKAGED",
        "UNPACKED UNIT": "UNPACKAGED",
        "UNPACKED UNITS": "UNPACKAGED",
        "LOOSE UNIT": "UNPACKAGED",
        "LOOSE UNITS": "UNPACKAGED",
    }
)


def _noun(text: str) -> str:
    text = text.strip().upper().replace("(S)", "S").replace("(ES)", "ES")
    return re.sub(r"[\s_-]+", " ", text)


def exact_closed_family(text: str) -> str | None:
    """Map an entire standalone noun. Never discard qualifiers or material words."""
    return _CLOSED_NOUNS.get(_noun(text))


def validate_commodity_package(item: Mapping[str, object]) -> None:
    """Reject malformed source axes before modifier sampling can mask errors."""
    family = item.get("package_family")
    if family not in FAMILIES:
        raise ValueError(f"Unknown R35 package_family {family!r}")
    material = item.get("package_material")
    if material is not None and material not in MATERIALS:
        raise ValueError(f"Unknown R35 package_material {material!r}")
    qualifiers = item.get("package_qualifiers", [])
    if not isinstance(qualifiers, list) or any(q not in QUALIFIERS for q in qualifiers):
        raise ValueError(f"Invalid R35 package_qualifiers {qualifiers!r}")
    noun = item.get("type_of_packages")
    if family != _OTHER:
        if noun is not None:
            raise ValueError(f"Closed family {family} forbids type_of_packages {noun!r}")
        return
    if not isinstance(noun, str) or not re.search("[A-Za-z]", noun):
        raise ValueError("OTHER_PACKAGE_TYPE requires type_of_packages")
    # Reject a known noun hidden behind a modifier as well. Ambiguous phrases
    # require review, never automatic conversion into a different package.
    words = re.findall("[A-Z0-9]+", _noun(noun))
    for i in range(len(words)):
        family_name = _CLOSED_NOUNS.get(" ".join(words[i:]))
        if family_name is not None:
            raise ValueError(
                f"OTHER_PACKAGE_TYPE conflicts with closed family {family_name} for {noun!r}"
            )
    if noun != noun.strip().upper():
        raise ValueError(f"Expected uppercase type_of_packages, got {noun!r}")


def validate_phrase_bank_packages(bank: Mapping[str, object]) -> None:
    """Validate all commodities once on bank load, including rarely sampled entries."""
    rows = bank.get("commodities")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty phrase bank commodities list")
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object at commodities[{i}]")
        try:
            validate_commodity_package(row)
        except ValueError as exc:
            raise ValueError(f"commodities[{i}]: {exc}") from exc
