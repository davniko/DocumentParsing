"""Explicit total rows and aligned POL/POD pairs must survive negative controls."""

from copy import deepcopy

import pytest

from scripts.r38_baseline.layout_evidence import review

_PORT = "port_role_swap:pol_slot_has_pod"
_VOLUME = "measure_unit_missing:goods[0].volume:cubic_metre"


def _sample():
    observations = [
        ("PORT OF LOADING", 145, 30, 205),
        ("PORT OF DISCHARGE", 305, 30, 370),
        ("Alpha, Coast", 100, 43, 149),
        ("Beta", 260, 42, 290),
        ("GROSS WEIGHT", 230, 80, 310),
        ("MEASUREMENT", 330, 80, 420),
        ("CBM", 365, 101, 390),
        ("Weight in Kgs Total: 1 CONTAINER(S)", 50, 165, 225),
        ("1050.5", 260, 164, 289),
        ("2.000", 355, 167, 386),
    ]
    regions = [
        {"text": txt, "index": i, "box": [a, b, c, b + 10]}
        for i, (txt, a, b, c) in enumerate(observations)
    ]
    return {
        "target": {
            "route": {"portOfLoading": {"name": "Alpha"}, "portOfDischarge": {"name": "Beta"}},
            "goodsItemDetails": [
                {
                    "volume": {"value": 2, "unit": "cubic_metre"},
                    "grossWeight": {"value": 1050.5, "unit": "kilogram"},
                }
            ],
            "containerInformation": [{}],
        },
        "pages": [
            {"index": 0, "regions": deepcopy(regions[:4])},
            {"index": 1, "regions": regions},
        ],
    }


def test_repeated_aligned_port_columns():
    result = review(_sample(), _PORT)
    assert [r["loading"] for r in result["witnesses"]] == [[0, 2], [0, 2]]
    assert result["witnesses"][0]["discharge"] == [1, 3]


@pytest.mark.parametrize("change", ["swap", "wrong", "no_repeat", "duplicate", "shift", "caption"])
def test_port_requires_unambiguous_repeated_assignment(change):
    row = _sample()
    r = row["pages"][0]["regions"]
    if change == "swap":
        r[2]["text"], r[3]["text"] = r[3]["text"], r[2]["text"]
    if change == "wrong":
        r[3]["text"] += "xyz"
    if change == "no_repeat":
        row["pages"].pop()
    if change == "duplicate":
        r.append(r[3])
    if change == "shift":
        r[3]["box"] = [410, 42, 455, 52]
    if change == "caption":
        r[1]["text"] = "AGENT AT PORT OF DISCHARGE"
    assert review(row, _PORT) is None


def test_volume_requires_unit_column_and_weighted_total():
    result = review(_sample(), _VOLUME)
    assert result["witnesses"] == [
        {"page": 1, "total": 7, "grossKg": [4, 8], "volumeCbm": [5, 6, 9]}
    ]
    assert review(_sample(), "measure_unit_missing:goods[0].grossWeight:kilogram") is None


@pytest.mark.parametrize(
    "change", ["value", "unit", "weight", "row", "count", "multiple", "other_unit"]
)
def test_total_row_rejects_bad_bindings(change):
    row = _sample()
    r = row["pages"][1]["regions"]
    if change == "value":
        r[9]["text"] = "2.0001"
    if change == "unit":
        r[6]["box"] = [250, 101, 260, 111]
    if change == "weight":
        r[8]["text"] = "500"
    if change == "row":
        r[9]["box"] = [355, 190, 386, 200]
    if change == "count":
        row["target"]["containerInformation"].append({})
    if change == "multiple":
        row["target"]["goodsItemDetails"].append({})
    if change == "other_unit":
        r.append({"index": 10, "text": "CFT", "box": [365, 115, 390, 125]})
    assert review(row, _VOLUME) is None
