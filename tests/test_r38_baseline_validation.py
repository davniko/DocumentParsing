"""Printed-equipment syntax and count controls found during R34 refresh."""

import pytest

from document_ocr.synthesis.direct_layout.html_realizer import _SIZE_TYPE_WEIGHTED_SURFACES
from document_ocr.synthesis.flow_v8.evidence_gate import _size_type_witness_in_text
from document_ocr.synthesis.paddle_validation import check_synthetic_relations


def test_compact_positive_count_preserves_size_and_type():
    for (size, kind), variants in _SIZE_TYPE_WEIGHTED_SURFACES.items():
        for label, _ in variants:
            for prefix in ("1X", "17x", "2 X "):
                assert _size_type_witness_in_text(size, kind, prefix + label), label


@pytest.mark.parametrize("phrase", ("AX20DC", "REF1X20DC", "1X20DCX", "0X20DC", "2X40DC", "1X20RF"))
def test_counted_witness_needs_boundaries_and_correct_type(phrase):
    assert not _size_type_witness_in_text("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE", phrase)


@pytest.mark.parametrize("feet,size", [(20, "TWENTY"), (40, "FORTY"), (45, "FORTY_FIVE")])
@pytest.mark.parametrize("suffix", ("RF HIGH CUBE", "' HIGH CUBE REFRIGERATED", "RF 9'6"))
def test_height_and_refrigeration_apply_together(feet, size, suffix):
    for prefix in ("", "2X"):
        label = f"{prefix}{feet}{suffix}"
        assert _size_type_witness_in_text(size + "_FOOT_HIGH_CUBE", "REFRIGERATED", label)
        assert not _size_type_witness_in_text(size + "_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", label)
        if feet != 45:
            assert not _size_type_witness_in_text(
                size + "_FOOT_STANDARD_HEIGHT", "REFRIGERATED", label
            )
        assert not _size_type_witness_in_text(
            size + "_FOOT_HIGH_CUBE", "REFRIGERATED", f"{prefix}{feet}RF"
        )


def _packet(packages):
    return {
        "containerInformation": [{"equipmentIdentifier": key} for key in ("A", "B")],
        "goodsItemDetails": [
            {
                "numberAndTypeOfPackages": packages,
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "B", "packageQuantity": 4},
                    {"equipmentIdentifier": "A", "packageQuantity": 3},
                ],
            }
        ],
    }


def test_check_complete_rows_without_inventing_a_total():
    declared = [{"packageFamily": "DRUM"}]
    target = _packet(declared)
    check_synthetic_relations(target)
    assert declared == [{"packageFamily": "DRUM"}]
    declared[0]["packageQuantity"] = 0
    with pytest.raises(ValueError, match="ledger"):
        check_synthetic_relations(target)
    declared[0]["packageQuantity"] = None
    target["goodsItemDetails"][0]["splitGoodsPlacement"][0]["equipmentIdentifier"] = "A"
    with pytest.raises(ValueError, match="duplicate"):
        check_synthetic_relations(target)


def test_comparison_at_the_witnessed_level():
    target = _packet([{"packageQuantity": 1}, {"packageQuantity": 7}])
    check_synthetic_relations(target, allocation_levels={0: 1})
    with pytest.raises(ValueError, match="ledger"):
        check_synthetic_relations(target, allocation_levels={0: 0})
    with pytest.raises(ValueError, match="ledger"):
        check_synthetic_relations(target)
    target["goodsItemDetails"][0]["numberAndTypeOfPackages"][0] = {"packageFamily": "PALLET"}
    with pytest.raises(ValueError, match="level"):
        check_synthetic_relations(target)
    check_synthetic_relations(target, allocation_levels={0: 1})


@pytest.mark.parametrize("key,level", [(1, 0), (False, 0), (0, True), (0, -1), (0, 1)])
def test_wrong_level_rejected(key, level):
    with pytest.raises(ValueError, match="allocation"):
        check_synthetic_relations(_packet([{"packageQuantity": 7}]), allocation_levels={key: level})


@pytest.mark.parametrize("feet,size", [(20, "TWENTY"), (40, "FORTY"), (45, "FORTY_FIVE")])
def test_printed_dry_height(feet, size):
    for syntax in ("{} DRY 9x6", "1X{} DRY 9X6"):
        label = syntax.format(feet)
        assert _size_type_witness_in_text(size + "_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", label)
        assert not _size_type_witness_in_text(
            size + "_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", label.replace("9", "8")
        )
        if feet != 45:
            assert not _size_type_witness_in_text(
                size + "_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE", label
            )


def test_declared_count_before_heading():
    from document_ocr.synthesis.flow_v8.evidence_gate import _check_originals_witness as check

    for line in (
        "[3] ORIGINAL BILLS(S) OF",
        "[3] ORIGINAL BILLS(S)OF",
        "[03] ORIGINAL BILLS OF LADING",
    ):
        assert check(3, [], [line]) is None
        assert "contradiction" in check(1, [], ["ONE (1)", line])
    for line in ("1/[3] ORIGINAL BILLS OF", "[3] ORIGINAL", "[3] ORIGINAL BILLS OF EXCHANGE"):
        assert "unwitnessed" in check(3, [], [line])


def test_count_of_negotiable_bls_issued():
    from document_ocr.synthesis.flow_v8.evidence_gate import _check_originals_witness as check

    caption = "NUMBER OF NEGOTIABLE B/L ISSUED"
    for count, value in [(0, "ZERO (00)"), (3, "THREE (03)")]:
        items = [(caption, (0.25, 0.6, 0.45, 0.61)), (value, (0.3, 0.63, 0.4, 0.65))]
        assert check(count, items, [caption, value]) is None
        assert check(1, items, [caption, value])
        assert check(count, items[:1], [caption])


def test_zero_padded_count_with_type_and_service():
    check = _size_type_witness_in_text
    assert check("FORTY_FOOT_HIGH_CUBE", "REFRIGERATED", "01X40' RH CONTAINER WITH")
    assert not check("FORTY_FOOT_HIGH_CUBE", "REFRIGERATED", "00X40' RH")
    assert check("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE", "40GPFCL/FCL")
    for label in ("40GPFCL", "40GPFCL/FCLX", "Q40GPFCL/FCL", "40GPHQ", "40GPALLET"):
        assert not check("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE", label)
    assert check(
        "FORTY_FIVE_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", "1X45 FOOT HIGH CUBE GENERAL PURPOSE"
    )
    for label in (
        "1X45 FOOT HIGH CUBE",
        "1X45 FOOT HIGH CUBE REEFER",
        "1X40 FOOT HIGH CUBE GENERAL PURPOSE",
    ):
        assert not check("FORTY_FIVE_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", label)


def test_bounded_gp_classifications():
    check = _size_type_witness_in_text
    assert check("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", "WHSU5688567 40SD96 JKWN637766")
    assert check("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", "2 X HC40 STC")
    assert not check("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE", "EHC40X")
    assert not check("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE", "40SD96")
    assert check("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE", "/FCL/20' STANDARD/7000KGS")
    for suffix in ("TANK", "REEFER", "REFRIGERATED", "OPEN TOP"):
        assert not check("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE", "20' STANDARD " + suffix)
