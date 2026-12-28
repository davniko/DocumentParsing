"""Equipment-level authoring contracts, independent of OCR and layout."""

from __future__ import annotations

import json
import random
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from document_ocr.hashing import canonical_json_bytes
from document_ocr.synthesis.direct_layout.r35_loads import (
    _LIMITS,
    Load,
    declare_measure,
    draw_loads,
    packed_mass_kg,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from scripts.fit_r37_loads import FOLDS, Shipment, fit

_TWENTY = "TWENTY_FOOT_STANDARD_HEIGHT"
_FORTY = "FORTY_FOOT_STANDARD_HEIGHT"
_HC = "FORTY_FOOT_HIGH_CUBE"
_GP = "GENERAL_PURPOSE"
_KG = {
    "kilogram": Decimal(1),
    "metric_tonne": Decimal(1000),
    "pound": Decimal("0.45359237"),
}


def test_utilization_fit_uses_joint_ranks_and_groups() -> None:
    source = [(1.0, 0.1), (2.0, 0.5), (3.0, 0.6), (4.0, 0.3)]
    cohort = [
        Shipment("a", 1, 1500, 1, 10000, 10),
        Shipment("a", 1, 3500, 6, 10000, 10),
        Shipment("b", 2, 9000, 4, 20000, 20),
        Shipment("c", 2, 14000, 14, 20000, 20),
    ]
    assert cohort[0].fold == cohort[1].fold == 10 % FOLDS
    terms = fit(source, cohort)
    assert terms == fit(list(reversed(source)), list(reversed(cohort)))
    assert terms[1] > 0 and terms[4] > 0
    shuffled = [
        Shipment(t.group, t.n, t.mass, u.volume, t.payload, t.cube)
        for t, u in zip(cohort, [cohort[1], cohort[0], *cohort[2:]], strict=True)
    ]
    other = fit(source, shuffled)
    assert terms[:2] == other[:2]
    assert terms[3] != other[3]
    with pytest.raises(ValueError, match="Singular"):
        fit([(x, x) for x, _ in source], cohort)


def test_nominal_envelopes_track_the_reviewed_production_policy() -> None:
    config = (
        Path(__file__).resolve().parents[1]
        / "configs/synthesis/production/mpci_bl_diversified_cargo_sampling_v1.json"
    )
    limits = json.loads(config.read_bytes(), parse_float=Decimal)["transport_capacity"]
    assert _LIMITS.published_reference_margin_fraction == 0
    for key, value in limits.items():
        if key != "published_reference_margin_fraction":
            assert getattr(_LIMITS, key) == value


def test_mixed_equipment_uses_its_own_nominal_envelope() -> None:
    pairs = [
        (_TWENTY, _GP, 28000, 33.2),
        (_FORTY, _GP, 28000, 67.7),
        (_HC, _GP, 28000, 68),
        ("FORTY_FIVE_FOOT_HIGH_CUBE", _GP, 27650, 68),
        (_TWENTY, "REFRIGERATED", 27770, 28.3),
        (_FORTY, "REFRIGERATED", 26130, 58.8),
        (_HC, "REFRIGERATED", 28000, 67.5),
        (_TWENTY, "PRESSURIZED_TANK", 26000, 20),
        (_FORTY, "OPEN_TOP", 28000, 68),
        (_FORTY, "PLATFORM", 28000, 68),
        (None, None, 28000, 68),
    ]
    equipment = [
        {"equipmentIdentifier": str(i), "sizeCategory": size, "typeCategory": kind}
        for i, (size, kind, _, _) in enumerate(pairs)
    ]
    loads = draw_loads(
        equipment,
        [100] * len(pairs),
        unit_kg=300,
        unit_m3=1,
        tare_by_id={},
        kg_range=(200, 400),
        m3_range=(0.5, 2),
    )
    total, rows = declare_measure(loads, "cubic_metre", 1, random.Random(5))
    assert Decimal(str(total)) == sum(Decimal(str(v)) for v in rows.values())
    for i, (_, _, kg, cbm) in enumerate(pairs):
        load = loads[str(i)]
        assert load.max_kg == kg
        assert load.max_m3 == cbm
        assert 0 < load.gross_kg < kg
        assert 0 < rows[str(i)] <= cbm
        assert 200 * load.quantity <= load.gross_kg <= 400 * load.quantity
        assert 0.5 * load.quantity <= load.volume_m3 <= 2 * load.quantity


@pytest.mark.parametrize(
    ("unit", "dp"),
    [
        ("kilogram", 0),
        ("kilogram", 2),
        ("metric_tonne", 2),
        ("metric_tonne", 3),
        ("pound", 0),
        ("pound", 1),
        ("pound", 2),
    ],
)
def test_residual_reconciliation_never_rounds_above_a_bound(unit: str, dp: int) -> None:
    loads = {
        "C": Load(6, 27999.999, 13, 28000, 33.2),
        "A": Load(2, 18888.666, 19, 28000, 33.2),
        "B": Load(2, 18888.666, 19, 28000, 33.2),
        "D": Load(4, 25957, 28, 25957, 33.2),
    }
    total, rows = declare_measure(loads, unit, dp, random.Random(72))
    reversed_loads = dict(reversed(loads.items()))
    assert (total, rows) == declare_measure(reversed_loads, unit, dp, random.Random(72))
    assert Decimal(str(total)) == sum(Decimal(str(v)) for v in rows.values())
    step = _KG[unit] / 10**dp
    for key, value in rows.items():
        kg = Decimal(str(value)) * _KG[unit]
        assert 0 < kg <= loads[key].max_kg
        assert abs(kg - Decimal(str(loads[key].gross_kg))) < step
        packed = packed_mass_kg(value, unit, 3750, 2)
        assert abs(Decimal(str(packed)) - kg - 3750) <= Decimal("0.005")


def test_identical_totals_preserve_distinct_equipment_assignments() -> None:
    a = Load(5, 5500, 6, 28000, 33.2)
    b = Load(8, 8200, 10, 28000, 33.2)
    for unit in ("kilogram", "cubic_metre"):
        one, parts = declare_measure({"A": a, "B": b}, unit, 1, random.Random(3))
        two, other = declare_measure({"A": b, "B": a}, unit, 1, random.Random(3))
        assert one == two
        assert parts["A"] != parts["B"]
        assert other == {"A": parts["B"], "B": parts["A"]}


def test_impossible_declarations_and_mismatched_ids_fail_before_print() -> None:
    with pytest.raises(ValueError, match="Infeasible"):
        declare_measure({"A": Load(1, 4, 1, 4, 1)}, "metric_tonne", 2, random.Random(2))
    ctr = {"equipmentIdentifier": "A", "sizeCategory": _TWENTY, "typeCategory": _GP}
    with pytest.raises(ValueError, match="repeated"):
        draw_loads(
            [ctr, ctr],
            [1, 1],
            unit_kg=1,
            unit_m3=1,
            tare_by_id={},
            kg_range=(1, 2),
            m3_range=(1, 2),
        )
    with pytest.raises(ValueError, match="Missing tare"):
        draw_loads(
            [ctr],
            [1],
            unit_kg=1,
            unit_m3=1,
            tare_by_id={"B": 3800},
            kg_range=(1, 2),
            m3_range=(1, 2),
        )

    with pytest.raises(ValueError, match="Even one package"):
        draw_loads(
            [ctr], [1], unit_kg=10, unit_m3=50, kg_range=(1, 20), m3_range=(48, 56), tare_by_id={}
        )


def test_capacity_conditioning_does_not_concentrate_at_the_upper_bound() -> None:
    ctr = {"equipmentIdentifier": "A", "sizeCategory": _TWENTY, "typeCategory": _GP}
    draws = [
        draw_loads(
            [ctr],
            [n],
            unit_kg=720,
            unit_m3=1.35,
            kg_range=(320, 950),
            m3_range=(0.8, 1.85),
            tare_by_id={},
        )["A"]
        for n in range(25, 43)
    ]
    # Every demand exceeds the volume envelope. The packed loads retain whole
    # packages, differ across the demand range and fit inside that envelope.
    assert len({x.volume_m3 for x in draws}) > 1
    assert all(0 < x.volume_m3 < 33.2 and 0 < x.gross_kg < 28000 for x in draws)
    assert all(
        x.quantity >= 1 and x.quantity * 0.8 <= x.volume_m3 <= x.quantity * 1.85 for x in draws
    )


def test_deterministic_physical_draws_and_partial_disclosure() -> None:
    levels = set()
    units = set()
    row_weights_and_tare_without_total = 49384286
    for seed in (
        49370000,
        49370014,
        49370037,
        49370122,
        49370139,
        49370182,
        49370408,
        49370487,
        49370866,
        49371097,
        row_weights_and_tare_without_total,
    ):
        _, scenario, meta = sample_r35_document_spec(seed=seed)
        _, replay, second_meta = sample_r35_document_spec(seed=seed)
        assert canonical_json_bytes([scenario, meta]) == canonical_json_bytes([replay, second_meta])
        target, opts = scenario["target"], scenario["render_options"]
        goods = target["goodsItemDetails"][0]
        equipment = target["containerInformation"]
        placements = goods["splitGoodsPlacement"]
        keys = [c["equipmentIdentifier"] for c in equipment]
        assert keys == [p["equipmentIdentifier"] for p in placements]
        if opts["cargo_qty_mode"] == "nested_different":
            idx = opts["alloc_pkg_index"]
            levels.add(idx)
            package = goods["numberAndTypeOfPackages"][idx]
            ctx = meta["linguistic_context"]
            assert ctx["package_family"] == package["packageFamily"]
            assert ctx["package_material"] == package.get("packageMaterial")
            assert ctx["pkg_qty"] == package["packageQuantity"]
            assert ctx["pkg_qty"] == sum(p["packageQuantity"] for p in placements)
        rows = opts["per_ctr_measures"]
        if rows:
            assert list(rows) == keys
            row_units = {
                row["grossWeight"]["unit"] for row in rows.values() if "grossWeight" in row
            }
            assert len(row_units) == 1
            units.update(row_units)
            for field in ("grossWeight", "volume"):
                if field in goods:
                    if field == "grossWeight":
                        assert next(iter(row_units)) == goods[field]["unit"]
                    parts = sum(Decimal(str(row[field]["value"])) for row in rows.values())
                    assert parts == Decimal(str(goods[field]["value"]))
        if "ctr_tare_by_id" in opts:
            tares = opts["ctr_tare_by_id"]
            assert list(tares) == keys
            cargo = Decimal(0)
            for ctr in equipment:
                key = ctr["equipmentIdentifier"]
                vgm = Decimal(str(ctr["verifiedGrossMass"]["value"]))
                assert tares[key] < vgm <= 30480
                cargo += vgm - tares[key]
                if rows:
                    gross = rows[key]["grossWeight"]
                    kg = Decimal(str(gross["value"])) * _KG[gross["unit"]]
                    assert abs(vgm - kg - tares[key]) <= Decimal("0.5")
            if "grossWeight" in goods:
                gross = goods["grossWeight"]
                kg = Decimal(str(gross["value"])) * _KG[gross["unit"]]
                assert abs(cargo - kg) <= Decimal("0.5") * len(keys)
        if seed == row_weights_and_tare_without_total:
            assert "grossWeight" not in goods and rows and "ctr_tare_by_id" in opts
    assert units == _KG.keys()
    assert levels == {0, 1}


def test_dated_batch_precedes_loading_and_expiry_follows_it() -> None:
    _, scenario, meta = sample_r35_document_spec(seed=49370182)
    target = scenario["target"]
    batch = target["goodsItemDetails"][0]["marksAndNumbers"]
    production = datetime.strptime(batch[1], "PROD DATE: %d/%m/%Y").date()
    expiry = datetime.strptime(batch[2], "EXP DATE: %d/%m/%Y").date()
    shipment = date.fromisoformat(target["shippedOnBoardDate"])
    assert production <= shipment < expiry
    assert meta["linguistic_context"]["preserve_deterministic_marks"]
    _, scenario, _ = sample_r35_document_spec(seed=49370021)
    assert scenario["target"]["shippedOnBoardDate"] <= scenario["target"]["issueDate"]
