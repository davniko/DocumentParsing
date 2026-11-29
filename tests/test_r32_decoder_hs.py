from copy import deepcopy

import pytest

from document_ocr.hashing import canonical_json_bytes, sha256_bytes
from document_ocr.label_schemas.bill_of_lading_r32 import decoder_hs, project_printed_target
from document_ocr.training.tasks import get_training_task


def test_r32_projection_preserves_evidence_and_first_order():
    target = {
        "negotiability": None,
        "goodsItemDetails": [
            {"description": "HS 01.02.03", "hsCodes": ["01.02.03", "010203", "04 05:06"]},
            {"hsCodes": ["01,02-03"]},
        ],
    }
    orig = deepcopy(target)
    projected = project_printed_target(target)
    assert target == orig
    assert [item["hsCodes"] for item in projected["goodsItemDetails"]] == [
        ["010203", "040506"],
        ["010203"],
    ]
    assert projected["goodsItemDetails"][0]["description"] == "HS 01.02.03"
    assert project_printed_target(projected) == projected


@pytest.mark.parametrize(
    "printed",
    [
        "12345",
        "0" * 19,
        "\uff11\uff12\uff13\uff14\uff15\uff16",
        "123/456",
        "-123456",
        "123456 ",
        "HS 123456",
        "123456\n789012",
    ],
)
def test_r32_projection_rejects_unowned_or_unrepresentable_text(printed):
    with pytest.raises(ValueError):
        decoder_hs(printed)


def test_r32_decoder_not_a_normalizing_parser_and_v7_stays_pinned():
    new = get_training_task("bill_of_lading_extraction_r32_reduced_direct")
    old = get_training_task("bill_of_lading_extraction_v7_reduced_direct")
    assert sha256_bytes(canonical_json_bytes(old.target_schema())) == (
        "58a8c8b4774763750fd5a63b41ceaffb7cd6ccdc75b8f2f2d395e8f1a870f00b"
    )
    historical = {"negotiability": None, "goodsItemDetails": [{"hsCodes": ["01.02.03"]}]}
    assert old.canonicalize(historical) == historical
    with pytest.raises(ValueError):
        new.canonicalize(historical)
    projected = project_printed_target(historical)
    assert new.canonicalize(projected) == projected
    assert decoder_hs("0" * 18) == "0" * 18
