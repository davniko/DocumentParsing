"""Adverse controls for native gross and volume witnesses."""

from __future__ import annotations

import pytest

from scripts.r38_baseline.native_units_gross import review

GROSS = "measure_unit_missing:goods[0].grossWeight:kilogram"
VOL = "measure_unit_missing:goods[0].volume:cubic_metre"
EQ = "TEST0000000"


def cargo(*rows, volume=True):
    goods = {
        "grossWeight": {"unit": "kilogram", "value": 12345.6},
        "splitGoodsPlacement": [{"equipmentIdentifier": EQ}],
    }
    if volume:
        goods["volume"] = {"unit": "cubic_metre", "value": 32.25}
    return {
        "target": {
            "goodsItemDetails": [goods],
            "containerInformation": [{"equipmentIdentifier": EQ}],
        },
        "pages": [
            {
                "regions": [
                    {"index": i, "text": txt, "box": [x, y, x + width, y + 10]}
                    for i, (x, y, width, txt) in enumerate(rows)
                ]
            }
        ],
    }


def total():
    return cargo(
        (100, 10, 40, "Gross weight"),
        (190, 11, 45, "Measurement"),
        (141, 23, 20, "kgs"),
        (193, 23, 20, "cbm"),
        (30, 36, 35, "TOTAL"),
        (120, 36, 45, "12345,600"),
        volume=False,
    )


def tare():
    return cargo(
        (100, 10, 40, "GROSS WEIGHT"),
        (150, 10, 35, "TARE"),
        (190, 10, 50, "Measurement"),
        (102, 21, 24, "Cargo"),
        (102, 34, 25, "KGS"),
        (155, 34, 25, "KGS"),
        (191, 34, 25, "CBM"),
        (10, 43, 70, EQ),
        (95, 44, 40, "12345.600"),
        (154, 44, 25, "2300"),
        (195, 44, 40, "32.250"),
    )


def repeated():
    return cargo(
        (100, 10, 40, "GROSS WEIGHT"),
        (190, 10, 50, "Measurement"),
        (10, 21, 70, EQ),
        (95, 21, 45, "12.345,600 KG"),
        (194, 21, 50, "32,2500 CBM"),
        (95, 65, 45, "12.345,600 KG"),
        (194, 65, 50, "32,2500 CBM"),
    )


@pytest.mark.parametrize(("make", "issue"), [(tare, VOL), (repeated, VOL), (total, GROSS)])
def test_complete_witness_and_missing_evidence(make, issue):
    r = make()
    result = review(r, issue)
    assert result and result["page"] == 0
    assert set(result["regions"]) == set(range(len(r["pages"][0]["regions"])))
    for i in result["regions"]:
        wrong = make()
        wrong["pages"][0]["regions"][i]["text"] = "unrelated"
        assert review(wrong, issue) is None
    r["target"]["goodsItemDetails"][0]["grossWeight"]["value"] *= 1000
    assert review(r, issue) is None


@pytest.mark.parametrize("make", [tare, repeated])
def test_reject_swapped_columns_and_wrong_equipment(make):
    r = make()
    row = r["pages"][0]["regions"]
    row[-1]["box"], row[-2]["box"] = row[-2]["box"], row[-1]["box"]
    assert review(r, VOL) is None
    r = make()
    r["target"]["goodsItemDetails"][0]["splitGoodsPlacement"][0]["equipmentIdentifier"] = "other"
    assert review(r, VOL) is None


def test_reject_ambiguous_three_digit_grouping():
    r = total()
    r["pages"][0]["regions"][-1]["text"] = "123,450"
    for val in (123.45, 123450):
        r["target"]["goodsItemDetails"][0]["grossWeight"]["value"] = val
        assert review(r, GROSS) is None


def test_competing_unit_or_duplicate_total():
    for txt in ("LBS", "TOTAL", "12345,600"):
        r = total()
        r["pages"][0]["regions"].append({"index": 6, "text": txt, "box": [107, 34, 140, 41]})
        assert review(r, GROSS) is None


def test_wrong_role_and_changed_second_printing():
    r = repeated()
    assert review(r, GROSS) is None
    assert review(r, "measure_unit_missing:goods[0].netWeight:kilogram") is None
    r["pages"][0]["regions"][-1]["text"] = "32,2501 CBM"
    assert review(r, VOL) is None
    r = total()
    r["target"]["goodsItemDetails"] *= 2
    assert review(r, GROSS) is None
