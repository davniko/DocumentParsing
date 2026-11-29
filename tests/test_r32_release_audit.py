"""The release counters must not turn a missing quantity or seal into a value."""

import pytest

from scripts.synthesis.r32_distribution_readback import features
from scripts.synthesis.r32_release_batch import QUOTAS, reserve_shipment_number


def test_source_shaped_short_bill_serial_cannot_collide_across_batches():
    used = {"135"}
    with pytest.raises(ValueError, match="repeated synthetic bill number in new"):
        reserve_shipment_number(used, {"billOfLadingNumber": "135"}, "new")
    reserve_shipment_number(used, {"billOfLadingNumber": "0135"}, "other")
    reserve_shipment_number(used, {}, "unnumbered")
    assert used == {"135", "0135"}


def test_visibility_and_additive_rows_are_independent():
    t = {
        "containerInformation": [
            {
                "equipmentIdentifier": "A",
                "sealNumbers": ["S"],
                "sizeCategory": "20",
                "typeCategory": "DRY",
            },
            {"equipmentIdentifier": "B", "sizeCategory": "40", "typeCategory": "DRY"},
        ],
        "goodsItemDetails": [
            {
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "A", "packageQuantity": 5},
                    {"equipmentIdentifier": "B"},
                ],
                "numberAndTypeOfPackages": [
                    {"typeCategory": "PACKAGE_PALLET", "packageQuantity": 5},
                    {"typeCategory": "PACKAGE_CRATE", "packageQuantity": 4},
                ],
            }
        ],
    }
    f, q = features(t)
    assert f["partlySealed"] and not f["allUnsealed"]
    assert f["partialAllocation"] and f["multiplePackageRows"] and f["mixedEquipment"]
    assert not f["noCountsAllMembers"] and not f["completeMulti"] and q == []
    t["goodsItemDetails"][0]["splitGoodsPlacement"][1]["packageQuantity"] = 4
    f, q = features(t)
    assert f["completeMulti"] and not f["partialAllocation"] and q == [5, 4]


def test_no_members_or_just_one_member_does_not_count_as_fully_unquantified_inventory():
    eq = [{"equipmentIdentifier": "A"}, {"equipmentIdentifier": "B"}]
    for placements in ([], [{"equipmentIdentifier": "A"}]):
        f, q = features(
            {"containerInformation": eq, "goodsItemDetails": [{"splitGoodsPlacement": placements}]}
        )
        assert f["allUnsealed"] and not f["noCountsAllMembers"] and not f["equalComplete"] and not q
    f, q = features({"containerInformation": eq, "goodsItemDetails": [{"splitGoodsPlacement": eq}]})
    assert f["noCountsAllMembers"] and q == []


def test_exact_disjoint_campaign_budget():
    assert [sum(q.values()) for q in QUOTAS] == [100] * 7 + [50]
    assert {k: sum(q[k] for q in QUOTAS) for k in QUOTAS[0]} == {
        "boundary": 350,
        "inventory": 150,
        "allocation": 150,
        "mixed": 100,
    }
