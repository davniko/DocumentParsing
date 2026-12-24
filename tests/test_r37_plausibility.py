"""Source-only checks for physical contradictions in complete R35 scenarios."""

from __future__ import annotations

import gzip
import json
from copy import deepcopy
from decimal import localcontext
from pathlib import Path
from typing import Any

import pytest

from document_ocr.hashing import canonical_json_bytes
from document_ocr.label_schemas.bill_of_lading_r35 import BillOfLadingR35DirectTarget
from document_ocr.synthesis.evidence.plausibility import (
    authored_constraint_findings,
    plausibility_findings,
)

_VOL = "cargo_volume_exceeds_iso_exterior"
_VGM = "cargo_gross_exceeds_total_vgm"
_NET = "cargo_net_exceeds_gross"
_DATE = "production_after_shipment"
_IDS = ("MSCU1234566", "TGHU2345689", "CSQU3054383", "FSCU2775470")
_TWENTY = "TWENTY_FOOT_STANDARD_HEIGHT"
_FORTY = "FORTY_FOOT_STANDARD_HEIGHT"


def _scenario(*sizes: str, **facts: Any) -> dict[str, Any]:
    goods = {"description": "CARGO", **facts}
    target: dict[str, Any] = {"negotiability": None, "goodsItemDetails": [goods]}
    if sizes:
        target["containerInformation"] = [
            {"equipmentIdentifier": _IDS[i], "typeCategory": "GENERAL_PURPOSE", "sizeCategory": s}
            for i, s in enumerate(sizes)
        ]
        goods["splitGoodsPlacement"] = [
            {"equipmentIdentifier": _IDS[i]} for i in reversed(range(len(sizes)))
        ]
    return target


def _check(target: dict[str, Any], *reasons: str) -> None:
    BillOfLadingR35DirectTarget.model_validate_json(canonical_json_bytes(target))
    before = deepcopy(target)
    assert plausibility_findings(target) == reasons
    assert target == before


@pytest.mark.parametrize(
    ("sizes", "volume"),
    [
        ((_TWENTY,), 68),
        ((_TWENTY,) * 4, 154.982),
        (("TWENTY_FOOT_HIGH_CUBE",), 52.98),
        ((_TWENTY,) * 3, 204),
    ],
)
def test_fresh_volume_conflicts(sizes: tuple[str, ...], volume: float) -> None:
    _check(_scenario(*sizes, volume={"value": volume, "unit": "cubic_metre"}), _VOL)


@pytest.mark.parametrize(
    ("sizes", "exterior"),
    [
        ((_TWENTY,), 38.267525764),
        (("TWENTY_FOOT_HIGH_CUBE",), 42.772193984),
        ((_FORTY,), 77.015132736),
        (("FORTY_FOOT_HIGH_CUBE",), 86.080982016),
        (("FORTY_FIVE_FOOT_HIGH_CUBE",), 96.841104768),
        ((_TWENTY, _FORTY), 115.282658500),
    ],
)
def test_uses_the_entire_exterior_and_all_equipment(
    sizes: tuple[str, ...], exterior: float
) -> None:
    _check(_scenario(*sizes, volume={"value": exterior, "unit": "cubic_metre"}))
    _check(_scenario(*sizes, volume={"value": round(exterior, 1), "unit": "cubic_metre"}))
    _check(_scenario(*sizes, volume={"value": round(exterior, 0), "unit": "cubic_metre"}))
    _check(
        _scenario(*sizes, volume={"value": round(exterior + 0.2, 2), "unit": "cubic_metre"}), _VOL
    )


def test_wire_precision_is_independent_of_decimal_context() -> None:
    with localcontext(prec=3):
        _check(_scenario(_TWENTY, volume={"value": 38.267525764, "unit": "cubic_metre"}))
        _check(_scenario(_TWENTY, volume={"value": 38.267525765, "unit": "cubic_metre"}), _VOL)


def test_unbounded_loads_sparse_and_open_equipment() -> None:
    volume = {"value": 950, "unit": "cubic_metre"}
    _check(_scenario(volume=volume))
    for missing in ("sizeCategory", "typeCategory"):
        target = _scenario(_TWENTY, _FORTY, volume=volume)
        del target["containerInformation"][0][missing]
        _check(target)
    for category in ("PLATFORM_COLLAPSIBLE", "OPEN_TOP", "NAMED_CARGO"):
        target = _scenario(_TWENTY, _FORTY, volume=volume)
        target["containerInformation"][1]["typeCategory"] = category
        _check(target)


def test_vgm_applies_independently_of_enclosed_volume() -> None:
    # A single platform was assigned a VGM smaller than its gross cargo.
    target = _scenario(_FORTY, grossWeight={"value": 28000, "unit": "kilogram"})
    equipment = target["containerInformation"][0]
    equipment["typeCategory"] = "PLATFORM_COLLAPSIBLE"
    equipment["verifiedGrossMass"] = {"value": 18046.9, "unit": "kilogram"}
    _check(target, _VGM)
    equipment["verifiedGrossMass"] = {"value": 30000, "unit": "kilogram"}
    _check(target)


def test_measure_bounds_use_units_and_require_every_vgm() -> None:
    target = _scenario(_TWENTY, _FORTY, grossWeight={"value": 28.0, "unit": "metric_tonne"})
    first, second = target["containerInformation"]
    first["verifiedGrossMass"] = {"value": 10000, "unit": "kilogram"}
    _check(target)
    second["verifiedGrossMass"] = {"value": 39000, "unit": "pound"}
    # 27,690 kg lies inside the possible range represented by 28 whole tonnes.
    _check(target)
    target["goodsItemDetails"][0]["grossWeight"]["value"] = 28.1
    _check(target, _VGM)
    second["verifiedGrossMass"]["value"] = 45000
    _check(target)
    target["goodsItemDetails"][0]["netWeight"] = {"value": 65000, "unit": "pound"}
    _check(target, _NET)
    target["goodsItemDetails"][0]["netWeight"]["value"] = 60000
    _check(target)


def test_missing_duplicate_or_ambiguous_links_cannot_prove_equipment_limits() -> None:
    target = _scenario(
        _TWENTY,
        _TWENTY,
        volume={"value": 190, "unit": "cubic_metre"},
        grossWeight={"value": 40000, "unit": "kilogram"},
    )
    for equipment in target["containerInformation"]:
        equipment["verifiedGrossMass"] = {"value": 14000, "unit": "kilogram"}
    _check(target, _VOL, _VGM)
    goods = target["goodsItemDetails"][0]
    links = goods["splitGoodsPlacement"]
    missing = links.pop()
    _check(target)
    links.append(links[0])
    _check(target)
    links[-1] = missing
    target["goodsItemDetails"].append({"description": "OTHER CARGO"})
    _check(target)
    _check({"negotiability": "non_negotiable"})


@pytest.mark.parametrize(
    ("mark", "conflict"),
    [
        ("PROD DATE: 09/07/2024", True),
        ("PROD DATE: 14/02/2023", True),
        ("production date: 2023-02-04", True),
        ("MFG DATE: 02/04/2023", True),
        ("DATE OF MANUFACTURE: 03/02/2023", False),  # Could be the day of shipment.
        ("PROD DATE: 01/08/2023", False),  # January 8 or August 1.
        ("PROD DATE: 31/01/2023", False),
        ("PROD DATE: 30/02/2024", False),
        ("PROD DATE: 2024-02-30", False),
        ("EXP DATE: 09/07/2024", False),
        ("BATCH REF: PROD DATE: 09/07/2024", False),
    ],
)
def test_production_date_needs_an_explicit_unambiguous_contradiction(
    mark: str, conflict: bool
) -> None:
    target = _scenario(marksAndNumbers=[mark])
    target["issueDate"] = "2021-12-01"
    _check(target)
    target["shippedOnBoardDate"] = "2023-02-03"
    _check(target, *((_DATE,) if conflict else ()))


def test_independent_reasons_have_stable_order_with_no_multiplicity() -> None:
    target = _scenario(
        _TWENTY,
        volume={"value": 68, "unit": "cubic_metre"},
        grossWeight={"value": 26000, "unit": "kilogram"},
        netWeight={"value": 27, "unit": "metric_tonne"},
        marksAndNumbers=["PROD DATE: 23/04/2025", "PROD DATE: 24/04/2025"],
    )
    target["shippedOnBoardDate"] = "2024-07-09"
    target["containerInformation"][0]["verifiedGrossMass"] = {"value": 24000, "unit": "kilogram"}
    _check(target, _VOL, _VGM, _NET, _DATE)


def test_malformed_measures_are_not_substituted() -> None:
    target = _scenario(_TWENTY, volume={"value": 68, "unit": "litre"})
    with pytest.raises(ValueError, match="cubic_metre"):
        plausibility_findings(target)
    target["goodsItemDetails"][0]["volume"] = {"value": float("inf"), "unit": "cubic_metre"}
    with pytest.raises(ValueError, match="finite"):
        plausibility_findings(target)


type _Data = dict[str, Any]


def _proposal() -> tuple[_Data, _Data]:
    # Equipment, placement and partition orders are intentionally different.
    target = _scenario(
        _TWENTY,
        _FORTY,
        grossWeight={"value": 30000, "unit": "kilogram"},
        volume={"value": 95, "unit": "cubic_metre"},
        numberAndTypeOfPackages=[{"packageQuantity": 30}],
    )
    for row, count in zip(
        target["goodsItemDetails"][0]["splitGoodsPlacement"], (20, 10), strict=True
    ):
        row["packageQuantity"] = count
    options = {
        "alloc_pkg_index": 0,
        "cargo_qty_mode": "equal",
        "per_ctr_measures": {
            _IDS[i]: {
                "grossWeight": {"value": mass, "unit": "kilogram"},
                "volume": {"value": volume, "unit": "cubic_metre"},
            }
            for i, mass, volume in [(1, 20000, 60), (0, 10000, 35)]
        },
    }
    return target, options


def test_same_shipment_totals_can_hide_impossible_rows() -> None:
    target, options = _proposal()
    first, second = target["containerInformation"]
    first["verifiedGrossMass"] = {"unit": "pound", "value": 26000}
    second["verifiedGrossMass"] = {"unit": "kilogram", "value": 24000}
    _check(target)
    assert authored_constraint_findings(target, options) == ()
    parts = options["per_ctr_measures"]
    a, b = _IDS[:2]
    parts[a], parts[b] = parts[b], parts[a]
    expected = ("row_gross_exceeds_vgm", "row_volume_exceeds_iso_exterior")
    for order in ([first, second], [second, first]):
        target["containerInformation"] = order
        before = deepcopy((target, options))
        assert authored_constraint_findings(target, options) == expected
        assert (target, options) == before
        _check(target)
    del second["verifiedGrossMass"], second["sizeCategory"]
    assert authored_constraint_findings(target, options) == expected
    first["typeCategory"] = "OPEN_TOP"
    assert authored_constraint_findings(target, options) == expected[:1]
    del first["verifiedGrossMass"]
    assert authored_constraint_findings(target, options) == ()


@pytest.mark.parametrize(
    ("unit", "ok", "over"),
    [
        ("kilogram", 28000, 28000.1),
        ("metric_tonne", 28, 28.1),
        ("pound", 61729, 61731),
    ],
)
def test_sampler_bound_applies_to_individual_rows_and_undivided_totals(
    unit: str, ok: float, over: float
) -> None:
    target, options = _proposal()
    parts = options["per_ctr_measures"]
    item = target["goodsItemDetails"][0]
    for value, expected in ((ok, ()), (over, ("row_gross_exceeds_sampler_cap",))):
        parts[_IDS[0]]["grossWeight"] = {"unit": unit, "value": value}
        parts[_IDS[1]]["grossWeight"] = {"unit": unit, "value": 1}
        item["grossWeight"] = {"unit": unit, "value": value + 1}
        assert authored_constraint_findings(target, options) == expected
    options["per_ctr_measures"] = {}
    item["grossWeight"]["value"] = over * 2
    assert authored_constraint_findings(target, options) == ("cargo_gross_exceeds_sampler_cap",)
    del target["containerInformation"], item["splitGoodsPlacement"]
    assert authored_constraint_findings(target, options) == ()  # Breakbulk.


def test_exact_conservation_does_not_depend_on_float_or_decimal_context() -> None:
    target, options = _proposal()
    first, second = options["per_ctr_measures"].values()
    item = target["goodsItemDetails"][0]
    first["volume"]["value"] = 0.1
    second["volume"]["value"] = 0.2
    item["volume"]["value"] = 0.3
    with localcontext(prec=3):
        assert authored_constraint_findings(target, options) == ()
        first["grossWeight"]["value"] += 0.0001
        item["volume"]["value"] = 0.1 + 0.2
        assert authored_constraint_findings(target, options) == (
            "partition_gross_mismatch",
            "partition_volume_mismatch",
        )


@pytest.mark.parametrize("value", [False, True, 0, -1, "10000", None, float("inf"), float("nan")])
def test_invalid_amounts_fail_even_without_a_physical_comparison(value: object) -> None:
    target, options = _proposal()
    options["per_ctr_measures"][_IDS[0]]["grossWeight"]["value"] = value
    assert authored_constraint_findings(target, options) == ("invalid_partition_measure",)
    options["per_ctr_measures"] = {}
    target["containerInformation"][0]["verifiedGrossMass"] = {"value": value, "unit": "pound"}
    assert authored_constraint_findings(target, options) == ("invalid_vgm",)
    target["goodsItemDetails"][0]["netWeight"] = {"value": value, "unit": "kilogram"}
    assert authored_constraint_findings(target, options) == ("invalid_shipment_measure",)


def test_complete_ids_fields_and_declared_units_are_required() -> None:
    target, options = _proposal()
    item = target["goodsItemDetails"][0]
    parts = options["per_ctr_measures"]
    row = parts[_IDS[0]]
    invalid: object
    for invalid in ([], None, True):
        options["per_ctr_measures"] = invalid
        assert authored_constraint_findings(target, options) == ("invalid_partition_map",)
    del options["per_ctr_measures"]
    assert authored_constraint_findings(target, options) == ("invalid_partition_map",)
    options["per_ctr_measures"] = parts
    parts[_IDS[2]] = parts.pop(_IDS[0])
    assert authored_constraint_findings(target, options) == ("partition_id_mismatch",)
    del parts[_IDS[2]]
    assert authored_constraint_findings(target, options) == ("partition_id_mismatch",)
    for invalid_row in (None, {}, {"grossWeight": row["grossWeight"]}, dict(row, tare=2200)):
        parts[_IDS[0]] = invalid_row
        assert authored_constraint_findings(target, options) == ("invalid_partition_fields",)
    for invalid_mass in (
        {"unit": "pound", "value": 10000},
        {"unit": "kilogram", "value": 10000, "decimals": 0},
        {"value": 10000},
    ):
        parts[_IDS[0]] = dict(row, grossWeight=invalid_mass)
        assert authored_constraint_findings(target, options) == ("invalid_partition_measure",)
    parts[_IDS[0]] = row
    del item["volume"]
    assert authored_constraint_findings(target, options) == ("invalid_partition_fields",)
    for part in parts.values():
        del part["volume"]
    assert authored_constraint_findings(target, options) == ()
    # Per-container row weights WITHOUT shipment grossWeight are valid (matches real V23/V25/V57),
    # while mixed units or row cap violations are still caught.
    del item["grossWeight"]
    assert authored_constraint_findings(target, options) == ()
    parts[_IDS[0]]["grossWeight"] = {"value": 10, "unit": "metric_tonne"}
    assert authored_constraint_findings(target, options) == ("invalid_partition_measure",)
    parts[_IDS[0]]["grossWeight"] = {"value": 30000, "unit": "kilogram"}
    assert authored_constraint_findings(target, options) == ("row_gross_exceeds_sampler_cap",)


def test_bad_parent_links_are_rejected_even_without_partitions() -> None:
    target, options = _proposal()
    options["per_ctr_measures"] = {}
    links = target["goodsItemDetails"][0]["splitGoodsPlacement"]
    missing = links.pop()
    assert authored_constraint_findings(target, options) == ("missing_link",)
    links.append(links[0])
    assert authored_constraint_findings(target, options) == ("duplicate_link",)
    links[-1] = {"equipmentIdentifier": _IDS[2]}
    assert authored_constraint_findings(target, options) == ("unknown_parent",)
    links[-1] = missing
    target["containerInformation"].append(target["containerInformation"][0])
    assert authored_constraint_findings(target, options) == ("duplicate_equipment_identifier",)
    target["goodsItemDetails"].append({"description": "MORE"})
    assert authored_constraint_findings(target, options) == ("expected_single_goods_item",)


def test_nested_quantities_reconcile_only_at_the_authored_level() -> None:
    target, options = _proposal()
    item = target["goodsItemDetails"][0]
    packages = item["numberAndTypeOfPackages"]
    packages.insert(0, {"packageQuantity": 3, "packageFamily": "PALLET"})
    options.update(cargo_qty_mode="nested_different", alloc_pkg_index=1)
    assert authored_constraint_findings(target, options) == ()
    for level in (-1, 2, True, None):
        options["alloc_pkg_index"] = level
        assert authored_constraint_findings(target, options) == ("invalid_package_level",)
    options["alloc_pkg_index"] = 0
    assert authored_constraint_findings(target, options) == ("placement_quantity_mismatch",)
    packages[0]["packageQuantity"] = 30
    packages[1] = {"packageFamily": "CARTON"}
    assert authored_constraint_findings(target, options) == ("inconsistent_package_declaration",)
    options["cargo_qty_mode"] = "equal_unquantified_secondary"
    assert authored_constraint_findings(target, options) == ()
    options["alloc_pkg_index"] = 1
    assert authored_constraint_findings(target, options) == ("invalid_package_level",)


def test_partial_disclosures_are_explicit_and_never_fill_missing_amounts() -> None:
    target, options = _proposal()
    item = target["goodsItemDetails"][0]
    a, b = item["splitGoodsPlacement"]
    options["cargo_qty_mode"] = "unknown"
    assert authored_constraint_findings(target, options) == ("invalid_package_mode",)
    options["cargo_qty_mode"] = "total_only"
    del a["packageQuantity"]
    assert authored_constraint_findings(target, options) == ("inconsistent_placement_quantities",)
    del b["packageQuantity"]
    assert authored_constraint_findings(target, options) == ()
    item["numberAndTypeOfPackages"] = [{"packageFamily": "ROLL"}]
    options["cargo_qty_mode"] = "neither"
    assert authored_constraint_findings(target, options) == ()
    options["cargo_qty_mode"] = "rows_only"
    a["packageQuantity"] = 2
    b["packageQuantity"] = 1
    assert authored_constraint_findings(target, options) == ()
    b["packageQuantity"] = True
    assert authored_constraint_findings(target, options) == ("invalid_package_quantity",)


def test_explicit_tares_reconcile_vgm_per_owner_and_without_partitions() -> None:
    target, options = _proposal()
    a, b = target["containerInformation"]
    a["verifiedGrossMass"] = {"unit": "kilogram", "value": 12200}
    b["verifiedGrossMass"] = {"unit": "kilogram", "value": 23700}
    options["ctr_tare_by_id"] = {_IDS[0]: 2200}
    assert authored_constraint_findings(target, options) == ("tare_id_mismatch",)
    options["ctr_tare_by_id"][_IDS[1]] = 0
    assert authored_constraint_findings(target, options) == ("invalid_tare",)
    options["ctr_tare_by_id"][_IDS[1]] = 3700
    assert authored_constraint_findings(target, options) == ()
    options["ctr_tare_by_id"] = {_IDS[0]: 3700, _IDS[1]: 2200}
    assert authored_constraint_findings(target, options) == ("row_vgm_tare_mismatch",)
    options["per_ctr_measures"] = {}
    assert authored_constraint_findings(target, options) == ()
    b["verifiedGrossMass"]["value"] += 2
    assert authored_constraint_findings(target, options) == ("cargo_vgm_tare_mismatch",)
    del b["verifiedGrossMass"]
    assert authored_constraint_findings(target, options) == ()


def test_shipment_reasons_and_historical_receipts_stay_separate() -> None:
    target, options = _proposal()
    target["shippedOnBoardDate"] = "2024-01-01"
    target["goodsItemDetails"][0].update(
        netWeight={"value": 32, "unit": "metric_tonne"},
        marksAndNumbers=["MFG DATE: 2024-02-01"],
    )
    options["per_ctr_measures"][_IDS[0]]["volume"]["value"] = 50
    _check(target, _NET, _DATE)
    assert authored_constraint_findings(target, options) == (
        _NET,
        _DATE,
        "partition_volume_mismatch",
        "row_volume_exceeds_iso_exterior",
    )
    _check(target, _NET, _DATE)


def test_archived_passing_total_counterexamples() -> None:
    fixture = Path(__file__).parent / "fixtures/r37_bills/proposals.jsonl.gz"
    missed = []
    with gzip.open(fixture) as lines:
        for index, line in enumerate(lines):
            doc, draw = json.loads(line)
            target = doc["target"]
            shipment = plausibility_findings(target)
            reasons = authored_constraint_findings(target, draw["plan"]["render_options"])
            assert reasons[: len(shipment)] == shipment
            if not shipment and "row_volume_exceeds_iso_exterior" in reasons:
                missed.append(index)
    assert missed == [78, 81]
