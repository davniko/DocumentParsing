"""Scoped positive and counterfactual controls for the local rider proofs."""

from __future__ import annotations

import hashlib
from copy import deepcopy

import pytest

from scripts.r38_baseline.native_projection import bind_placement
from scripts.r38_baseline.native_review import evidence
from scripts.r38_baseline.native_rider import mass_precision_hold, row_net_witness

_COUNTER = "stale_page_counter:p1:got=1/1:exp=2/2"
_LOAD = "serviceMode_loadMode_missing:FULL_CONTAINER_LOAD"
_SIZE = "container_sizeType_missing:container[0]:FORTY_FOOT_HIGH_CUBE/REFRIGERATED"


def _page(index, rows):
    return {
        "index": index,
        "regions": [
            {"index": i, "text": text, "box": [x, y, x + 60, y + 10]}
            for i, (text, x, y) in enumerate(rows)
        ],
    }


def _bill():
    headings = [("BILL OF LADING NO.", 0, 0), ("TEST-01", 100, 0)]
    front = _page(
        0,
        [
            *headings,
            ("No. of rider pages", 0, 20),
            ("1 One", 0, 32),
            ("Please see attached rider for container / cargo description(s).", 0, 60),
            ("Carrier's agents endorsements:", 0, 90),
            ("FCLFCL", 0, 103),
        ],
    )
    back = _page(
        1,
        [
            *headings,
            ("Rider Page", 0, 20),
            ("Page 1 of 1", 0, 35),
            ("Gross Cargo", 300, 50),
            ("CTR-A", 0, 80),
            ("40' High Cube Reefer", 0, 94),
            ("2 boxes + 3 crates", 100, 80),
            ("10,000.000 KGS.", 300, 80),
            ("NET WEIGHT : 9.890,00 KGS", 100, 110),
            ("CTR-B", 0, 150),
            ("6 boxes", 100, 150),
            ("8,000.000 KGS.", 300, 150),
            ("NET WEIGHT : 7.999,00 KGS", 100, 175),
            ("18,000.000 KGS.", 300, 210),
        ],
    )
    pages = [front, back]
    raw = "\n".join(r["text"] for page in pages for r in page["regions"])
    return {
        "documentId": "test",
        "sourceDocumentId": "form",
        "pages": pages,
        "joinedRawText": raw,
        "target": {
            "billOfLadingNumber": "TEST-01",
            "documentType": "BILL_OF_LADING",
            "serviceMode": {"loadMode": "FULL_CONTAINER_LOAD"},
            "containerInformation": [
                {
                    "equipmentIdentifier": "CTR-A",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "REFRIGERATED",
                },
                {"equipmentIdentifier": "CTR-B"},
            ],
            "goodsItemDetails": [
                {
                    "netWeight": {"value": 17889, "unit": "kilogram"},
                    "grossWeight": {"value": 18000, "unit": "kilogram"},
                    "splitGoodsPlacement": [
                        {"equipmentIdentifier": "CTR-A", "packageQuantity": 5},
                        {"equipmentIdentifier": "CTR-B", "packageQuantity": 6},
                    ],
                    "numberAndTypeOfPackages": [{"packageQuantity": q} for q in (2, 3, 6)],
                }
            ],
        },
    }


def _receipt(record):
    return {
        "documentId": "test",
        "sourceDocumentId": "form",
        "joinedRawTextSha256": hashlib.sha256(record["joinedRawText"].encode()).hexdigest(),
        "decision": "omit_mixed_sums",
        "rows": [
            {
                "ordinal": 0,
                "page": 1,
                "idRegion": 5,
                "descriptionRegion": 7,
                "parts": [2, 3],
                "qty": 5,
            }
        ],
    }


def test_rider_evidence_has_disjoint_ownership():
    r = _bill()
    assert evidence(r, _COUNTER)["rider"] == [0, 1, 2, 3]
    assert evidence(r, _LOAD)["regions"] == [5, 6]
    assert evidence(r, _SIZE)["regions"] == [5, 6]
    assert not evidence(r, _SIZE.replace("[0]", "[1]"))
    assert not evidence(r, _COUNTER.replace("1/1", "2/1"))
    r["pages"][1]["regions"][6]["text"] = "40' Dry"
    assert not evidence(r, _SIZE)
    assert evidence(r, _LOAD)
    r["pages"][1]["regions"][6]["text"] = "LCL"
    assert not evidence(r, _LOAD)
    assert evidence(r, _COUNTER)


@pytest.mark.parametrize(
    ("page", "i", "line"),
    [
        (0, 1, "TEST-02"),
        (1, 1, "TEST-02"),
        (0, 2, "Originals"),
        (0, 3, "2"),
        (0, 4, "Terms on reverse"),
        (1, 2, "Cover Page"),
        (1, 3, "Page 1 of 2"),
    ],
)
def test_local_counter_must_match_both_surfaces(page, i, line):
    r = _bill()
    r["pages"][page]["regions"][i]["text"] = line
    for issue in (_COUNTER, _LOAD, _SIZE):
        assert not evidence(r, issue)
    assert not row_net_witness(r["target"], r["pages"])


def test_wrong_counter_column_and_extra_page():
    r = _bill()
    r["pages"][0]["regions"][3]["box"] = [70, 32, 115, 42]
    assert not evidence(r, _COUNTER)
    r = _bill()
    r["pages"].append(_page(2, [("Rider Page", 0, 20)]))
    assert not evidence(r, _COUNTER)


def test_gross_column_and_all_equipment_nets_required():
    r = _bill()
    proof = row_net_witness(r["target"], r["pages"])
    assert proof["rows"] == [[5, 9, 8], [10, 13, 12]]
    assert proof["grossTotal"] == 14
    r["pages"][0]["regions"].append(
        {"index": 7, "text": "NET WEIGHT TOTAL", "box": [0, 140, 60, 150]}
    )
    assert not row_net_witness(r["target"], r["pages"])


@pytest.mark.parametrize(
    ("i", "text"),
    [
        (9, "9.890,00 KGS"),
        (13, "NET WEIGHT : 7.998,00 KGS"),
        (14, "17,999.000 KGS."),
        (10, "CTR-X"),
        (8, "10,100.000 KGS."),
        (4, "NET CARGO"),
    ],
)
def test_incomplete_or_conflicting_mass_ledgers(i, text):
    r = _bill()
    r["pages"][1]["regions"][i]["text"] = text
    assert not row_net_witness(r["target"], r["pages"])


def test_qualification_rejects_split_precision_artifact():
    r = _bill()
    assert not mass_precision_hold(r)
    r["pages"][1]["regions"][8]["text"] = "10,000.1234567"
    assert mass_precision_hold(r)
    r["pages"][1]["regions"][8]["text"] += " KGS."
    assert mass_precision_hold(r)


def test_mixed_omission_preserves_other_totals_components_and_ids():
    r = _bill()
    ledger = _receipt(r)
    t = r["target"]
    unchanged = deepcopy(t)
    trace = {"changes": []}
    bind_placement(t, r, ledger, trace)
    assert trace["placementReview"] == ledger
    del unchanged["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"]
    assert t == unchanged


@pytest.mark.parametrize(
    "reason",
    [
        "count",
        "role",
        "printed_sum",
        "extra_package",
        "ownership",
        "stale_text",
        "missing",
        "wrong_page",
        "wrong_total",
    ],
)
def test_mixed_rejection_is_atomic(reason):
    r = _bill()
    review = _receipt(r)
    target = r["target"]
    desc = r["pages"][1]["regions"][7]
    if reason == "count":
        desc["text"] = "2 boxes + 4 crates"
    elif reason == "role":
        review["rows"][0]["ordinal"] = 1
    elif reason == "printed_sum":
        desc["text"] += " Total 5 packages"
    elif reason == "extra_package":
        target["goodsItemDetails"][0]["numberAndTypeOfPackages"].append({"packageQuantity": 1})
    elif reason == "ownership":
        desc["box"] = [100, 150, 160, 160]
    elif reason == "stale_text":
        r["joinedRawText"] += " "
    elif reason == "missing":
        review["rows"].clear()
    elif reason == "wrong_page":
        review["rows"][0]["page"] = 0
    elif reason == "wrong_total":
        review["rows"][0]["qty"] = 6
    frozen = deepcopy(target)
    with pytest.raises(ValueError):
        bind_placement(target, r, review, {"changes": []})
    assert target == frozen
