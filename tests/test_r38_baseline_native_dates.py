"""Role and value negative controls for native date proofs."""

from __future__ import annotations

import pytest

from scripts.r38_baseline.native_dates import review, supports


def record(*lines):
    return {
        "target": {
            "issueDate": "2024-02-29",
            "shippedOnBoardDate": "2024-02-28",
            "placeOfIssue": {"name": "Test City"},
        },
        "pages": [
            {
                "regions": [
                    {"index": k, "box": [x, y, x + 90, y + 10], "text": text}
                    for k, (x, y, text) in enumerate(lines)
                ]
            }
        ],
    }


def long_pair():
    return record(
        (10, 20, "DATE ISSUED:"),
        (110, 20, "February 29, 2024"),
        (10, 40, "SHIPPED ON BOARD:"),
        (110, 41, "February 28, 2024"),
    )


def short_pair():
    return record(
        (10, 20, "PLACE AND DATE OF BILL(S) ISSUE"),
        (110, 22, "Test City"),
        (220, 33, "29-Feb-24"),
        (10, 45, "SHIPPED ON BOARD ON"),
        (220, 48, "28-FEB-24"),
    )


@pytest.mark.parametrize(
    ("make", "expected"), [(long_pair, [[0, 1], [2, 3]]), (short_pair, [[0, 2], [3, 4]])]
)
def test_distinct_roles_and_dates(make, expected):
    r = make()
    assert supports(r)
    for path, indices in zip(("issueDate", "shippedOnBoardDate"), expected, strict=True):
        assert review(r, path)["regions"] == indices
    r["target"].update(issueDate="2024-02-28", shippedOnBoardDate="2024-02-29")
    assert review(r, "issueDate") is None
    assert review(r, "shippedOnBoardDate") is None


def test_repeated_stamp_does_not_rescue_drift():
    r = long_pair()
    r["target"]["issueDate"] = "2024-02-28"
    r["pages"][0]["regions"][1]["text"] = "February 28, 2024"
    assert review(r, "issueDate")["regions"] == [0, 1]
    assert review(r, "shippedOnBoardDate")["regions"] == [2, 3]
    r["pages"][0]["regions"][1]["box"] = [110, 2, 200, 12]
    assert supports(r) and review(r, "issueDate") is None


def test_single_digit_day_and_unrelated_date():
    r = long_pair()
    r["target"]["issueDate"] = "2024-03-01"
    r["pages"][0]["regions"][1]["text"] = "March 01, 2024"
    assert review(r, "issueDate")["format"] == "MONTH DD, YYYY"
    r["pages"][0]["regions"][0]["text"] = "Invoice date:"
    assert not supports(r) and review(r, "issueDate") is None


def test_conflicting_cell_and_caption():
    r = short_pair()
    r["pages"][0]["regions"].append({"index": 5, "box": [340, 28, 420, 39], "text": "28-FEB-24"})
    assert review(r, "issueDate") is None
    r = short_pair()
    r["pages"][0]["regions"].append({"index": 5, "box": [10, 80, 100, 90], "text": "DATE ISSUED:"})
    assert review(r, "issueDate") is None


@pytest.mark.parametrize("line", ["Test City 29-Feb-24", "Test City 29-FEB-24"])
def test_place_and_date(line):
    r = record((20, 30, "PLACE AND DATE OF ISSUE"), (21, 42, line))
    assert not supports(r)
    assert review(r, "issueDate")["regions"] == [0, 1]
    assert review(r, "shippedOnBoardDate") is None
    assert review(r, "bookingNumber") is None
    r["target"]["placeOfIssue"]["name"] = "Wrong City"
    assert review(r, "issueDate") is None


@pytest.mark.parametrize(
    "line",
    [
        "Test City 29-Feb-23",
        "Test City 29-FOO-24",
        "Test City 28-Feb-24",
        "Test City 29-Feb-2024",
        "Other 29-Feb-24",
        "Test City 29-Feb-24 extra",
    ],
)
def test_wrong_or_unverified_date(line):
    assert review(record((20, 30, "PLACE AND DATE OF ISSUE"), (21, 42, line)), "issueDate") is None
