"""Interleaved mass/volume columns and subordinate freight costs in native data."""

import pytest

from scripts.r38_baseline.native_freight import review as freight
from scripts.r38_baseline.native_units import review


def _regions(rows):
    return [
        {"text": text, "index": i, "box": [x, y, x + 12, y + 6]}
        for i, (text, x, y) in enumerate(rows)
    ]


@pytest.fixture()
def sample():
    gross = {"unit": "kilogram", "value": 2010.1}
    net = {"unit": "kilogram", "value": 2000.0}
    volume = {"unit": "cubic_metre", "value": 2.5}
    regions = _regions(
        [
            ("GROSS WEIGHT", 60, 10),
            ("MEASUREMENT", 80, 10),
            ("KGS", 62, 21),
            ("CBM(M3)", 82, 21),
            ("2,010.100", 61, 28),
            ("2.500", 81, 28),
            ("NET WEIGHT", 60, 38),
            ("STENCIL", 20, 42),
            ("KGS", 62, 46),
            ("2,000.000", 61, 54),
        ]
    )
    return {
        "pages": [{"index": 0, "regions": regions}],
        "target": {
            "goodsItemDetails": [{"grossWeight": gross, "netWeight": net, "volume": volume}]
        },
    }


ISSUE = "net_weight_cue_missing:goods[0]:val=2000.0"


def test_net_pair(sample):
    expect = {"GROSS WEIGHT": [0, 2, 4], "NET WEIGHT": [6, 8, 9], "MEASUREMENT": [1, 3, 5]}
    for issue in [
        ISSUE,
        "measure_unit_missing:goods[0].volume:cubic_metre",
        "measure_unit_missing:goods[0].grossWeight:kilogram",
        "measure_unit_missing:goods[0].netWeight:kilogram",
    ]:
        assert review(sample, issue)["columns"] == expect
    assert review(sample, "net_weight_cue_missing:goods[0]:val=200.0") is None
    sample["target"]["goodsItemDetails"] *= 2
    assert review(sample, ISSUE) is None


@pytest.mark.parametrize(
    "i,field,change",
    [
        (4, "text", "2,001.100"),
        (6, "text", "NET WEIGHT PER CONTAINER"),
        (8, "text", "LBS"),
        (9, "text", "2.000,00"),
        (9, "text", "2000.001"),
        (5, "box", [10, 30, 50, 39]),
        (7, "box", [60, 45, 70, 50]),
        (9, "box", [60, 64, 70, 70]),
    ],
)
def test_no_cross_column_patch(sample, i, field, change):
    sample["pages"][0]["regions"][i][field] = change
    assert review(sample, ISSUE) is None


@pytest.fixture()
def schedule():
    regions = _regions(
        [
            ("Freight & Charges", 10, 10),
            ("Currency", 40, 10),
            ("Prepaid", 60, 10),
            ("Collect", 100, 10),
            ("Spot Booking Amendment Fee", 10, 18),
            ("USD", 40, 18),
            ("20.00", 85, 18),
            ("Demurrage Fee - Export", 10, 26),
            ("USD", 40, 26),
            ("30.00", 85, 26),
            ("USD", 10, 34),
            ("USD", 40, 34),
            ("50.00", 85, 34),
        ]
    )
    return {
        "target": {"freight": {"paymentArrangement": "prepaid"}},
        "pages": [
            {"index": 0, "regions": regions},
            {"index": 1, "regions": _regions([("FREIGHT PREPAID", 12, 5)])},
        ],
    }


FLAG = "freight_grid_column_contradiction:expected_prepaid_got_collect_col"


def test_ancillary_only(schedule):
    assert freight(schedule, FLAG)["feesAndTotal"] == [[4, 5, 6], [7, 8, 9], [10, 11, 12]]
    assert freight(schedule, "absent") is None
    schedule["pages"][1]["regions"][0]["text"] = "FREIGHT COLLECT"
    assert freight(schedule, FLAG) is None


@pytest.mark.parametrize(
    "i,key,value",
    [
        (4, "text", "OCEAN FREIGHT"),
        (4, "text", "Fares"),
        (5, "text", "AED"),
        (12, "text", "51.00"),
        (9, "box", [95, 26, 105, 32]),
        (2, "text", "Collect"),
        (3, "box", [100, 20, 110, 26]),
    ],
)
def test_unresolved_grid_is_held(schedule, i, key, value):
    schedule["pages"][0]["regions"][i][key] = value
    assert freight(schedule, FLAG) is None
