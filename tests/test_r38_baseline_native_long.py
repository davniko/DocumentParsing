"""The tall originals cell and two reconciled inventories are separate facts."""

from __future__ import annotations

import pytest

from scripts.r38_baseline.native_long import bag_review, review


def _count():
    lines = [
        ("No.Orginal Bills of Lading", [90, 4, 150, 8]),
        ("3", [15, 20, 17, 24]),
        ("3", [110, 30, 115, 34]),
        ("Shipped on Board Date", [91, 40, 145, 44]),
        ("03-03-2026", [101, 48, 132, 52]),
    ]
    regions = [dict(index=i, text=s, box=b) for i, (s, b) in enumerate(lines)]
    return dict(target={"numberOfOriginals": 3}, pages=[dict(regions=regions)])


_UNSEEN = "numberOfOriginals_unwitnessed:expected=3"


def test_originals_stop_at_next_caption_in_the_same_column():
    x = _count()
    assert review(x, _UNSEEN)["regions"] == [0, 2, 3]
    assert review(x, "numberOfOriginals_contradiction:expected=3") is None
    assert review(x, "numberOfOriginals_unwitnessed:expected=2") is None
    regions = x["pages"][0]["regions"]
    regions[0]["text"] = "No. of Original Bills of Lading"
    assert review(x, _UNSEEN)["regions"] == [0, 2, 3]
    regions[2]["text"] = "2"
    assert review(x, _UNSEEN) is None
    regions[2]["text"] = "3"
    regions.append(dict(index=5, text="1", box=[110, 25, 115, 29]))
    assert review(x, _UNSEEN) is None


@pytest.mark.parametrize("i", [0, 2, 3])
def test_originals_unbounded_or_out_of_column(i):
    x = _count()
    x["pages"][0]["regions"][i]["box"] = [175, 30, 180, 34]
    assert review(x, _UNSEEN) is None


def _annexure():
    cover = [
        "MARKS ON BAGS",
        "NET WT. 25 KGS PER PLASTIC BAG",
        "PACKING: IN 25 KG PLASTIC BAGS",
        "Container No.",
        "XXXX0000001/20GP",
        "NET WT. 50.000 KGS",
        "As Agents / Carrier",
    ]
    rider = [
        "ANNEXURE SHEET FOR B/L NO: B001",
        "XXXX0000002/20GP",
        "NET WT. 75.000 KGS",
        "Container No",
        "Seal No",
        "Gross Wt.",
        "Packages",
        "XXXX0000001/20GP",
        "52.000 KGS",
        "2 BGS",
        "S1",
        "XXXX0000002/20GP",
        "S2",
        "78.000 KGS",
        "3 BAG(S)",
    ]
    equipment = [
        dict(equipmentIdentifier=f"XXXX000000{i}", seals=[dict(sealNumber=f"S{i}")]) for i in [1, 2]
    ]
    cargo = {
        "netWeight": dict(value=0.125, unit="metric_tonne"),
        "grossWeight": dict(value=130, unit="kilogram"),
        "numberAndTypeOfPackages": [dict(packageFamily="BAG", packageQuantity=5)],
        "splitGoodsPlacement": [
            dict(equipmentIdentifier=e["equipmentIdentifier"], packageQuantity=i)
            for i, e in enumerate(equipment, start=2)
        ],
    }
    return dict(
        target=dict(
            billOfLadingNumber="B001", containerInformation=equipment, goodsItemDetails=[cargo]
        ),
        pages=[dict(regions=[dict(text=s) for s in lines]) for lines in (cover, rider)],
        joinedRawText="\n".join(cover + rider),
    )


def test_annexure_needs_actual_bags():
    record = _annexure()
    assert bag_review(record) is None
    packages = record["target"]["goodsItemDetails"][0]["numberAndTypeOfPackages"]
    packages[0]["packageFamily"] = "CRATE"
    assert bag_review(record) == "bag_marks_without_declared_bags"
    assert bag_review({"joinedRawText": "MARKS ON BAGS"}) is None


@pytest.mark.parametrize(
    ("page", "i", "text", "reason"),
    [
        (1, 0, "ANNEXURE SHEET FOR B/L NO: B002", "annexure_heading"),
        (0, 2, "PACKING: IN 1000 KG PLASTIC BAGS", "unit_mass_disagrees"),
        (1, 1, "XXXX0000001/20GP", "inventory_incomplete"),
        (1, 2, "NET WT. 70.000 KGS", "inventory_mass_disagrees"),
        (1, 5, "Tare Wt.", "annexure_columns"),
        (1, 8, "53000.000 KGS", "inventory_mass_disagrees"),
        (1, 9, "3 BGS", "inventory_count"),
        (1, 12, "S1", "inventory_seal"),
    ],
)
def test_annexure_must_reconcile_owners_and_masses(page, i, text, reason):
    x = _annexure()
    region = x["pages"][page]["regions"][i]
    x["joinedRawText"] = x["joinedRawText"].replace(region["text"], text)
    region["text"] = text
    assert bag_review(x) == "bag_" + reason


def test_rebalanced_total_cannot_hide_swapped_net_values():
    record = _annexure()
    left = record["pages"][0]["regions"][5]
    right = record["pages"][1]["regions"][2]
    left["text"], right["text"] = right["text"], left["text"]
    assert bag_review(record) == "bag_inventory_row_mass"
