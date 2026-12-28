"""Offline preprinted wording, independent of shipment or training-file access."""

from collections import Counter
from dataclasses import replace
from math import sqrt

import pytest

from document_ocr.synthesis.flow_v8.clause_policy import (
    asserts_shipment_state,
    build_clause_inventory,
    revise_clause_bank,
)
from document_ocr.synthesis.flow_v8.stationery import CarrierStationeryProfile


def _example() -> CarrierStationeryProfile:
    return CarrierStationeryProfile(
        profile_id="example",
        carrier_tier="regional",
        caption_casing="upper",
        use_numbered_boxes=True,
        role_captions={
            "vessel_voyage": "11. VESSEL NAME & VOYAGE NO.",
            "vessel_only": "12. INTENDED VESSEL",
            "shipper": "SHIPPER",
        },
        short_role_captions={"vessel_voyage": "Intended Vessel:"},
        cargo_column_titles={"measurement": "Measurement (CBM)", "weight": "Weight"},
        freight_column_titles={"freight": "Charges"},
        middle_particulars_clause="The Shipper supplies these particulars.",
        cover_legal_clauses=("Originals must be surrendered.", "The holder must present them."),
        micro_legal_notices=("Release to holder.", "Rights of holder."),
        admin_ref_style="none",
    )


def _options() -> CarrierStationeryProfile:
    return replace(
        _example(),
        profile_id="other",
        middle_particulars_clause="The contents are described by the Shipper.",
        cargo_footer_clauses=(
            "Details of free time are available from the depot.",
            "These charges are payable at destination.",
        ),
        extra_cover_clauses=(
            "The applicable conditions are on file.",
            "Transshipment is permitted.",
            "The Merchant supplies the marks.",
            "The Carrier may substitute a vessel.",
            "Tariff available on request.",
        ),
        micro_legal_notices=("Terms and conditions apply.", "Freight payable as agreed."),
    )


def _signals(body: tuple[str, ...]) -> tuple[bool, bool, bool]:
    receipt, execution = body[:2]
    return (
        "apparent good order and condition" in receipt.lower(),
        "received by the carrier" in receipt.lower(),
        "in witness" in execution.lower(),
    )


def test_rewrite_preserves_other_roles_and_numbering_without_mutating_the_bank() -> None:
    source = _example()
    before = source.to_dict()
    inv = build_clause_inventory([source, _options()])
    assert inv == build_clause_inventory([_options(), source, source])
    output = revise_clause_bank([source, _options()], seed=0)[source.profile_id]
    assert source.to_dict() == before
    assert output == revise_clause_bank([_options(), source], seed=0)[source.profile_id]
    assert output.cargo_column_titles == {"measurement": "Measurement", "weight": "Weight"}
    assert output.profile_id == source.profile_id
    assert output.role_captions["shipper"] == "SHIPPER"
    assert output.role_captions["vessel_only"] == "12. VESSEL"
    heading = output.role_captions["vessel_voyage"]
    assert heading.startswith("11. ") and heading.endswith(" NO.")
    assert "VESSEL" in heading and "VOY" in heading
    assert "INTENDED" not in heading and "NAME" not in heading
    assert output.short_role_captions is not None
    short = output.short_role_captions["vessel_voyage"]
    assert short.endswith(":") and "Voy" in short and "Vessel" in short
    assert output.middle_particulars_clause == source.middle_particulars_clause
    neutral = replace(source, cargo_column_titles={"measurement": "Volume"})
    assert revise_clause_bank([neutral], seed=0)[neutral.profile_id].cargo_column_titles == {
        "measurement": "Volume"
    }


def test_supplemental_clauses_use_only_portable_synthetic_options() -> None:
    example = _example()
    source = replace(
        example,
        is_sea_waybill=True,
        middle_particulars_clause="The Shipper warrants the particulars.",
        cover_legal_clauses=(*example.cover_legal_clauses, "See B/L conditions."),
        micro_legal_notices=(*example.micro_legal_notices, "Indemnify the Carrier."),
        extra_cover_clauses=("See Bill of Lading terms.", "Freight payable as agreed."),
        cargo_footer_clauses=("Verified gross mass required.", "Freight payable as agreed."),
    )
    unsafe = replace(
        example,
        middle_particulars_clause="The holder must verify these particulars.",
        extra_cover_clauses=(
            "Tariff on reverse.",
            "Charges per clause 8.",
            "See conditions of the issuing agent.",
            "Above freight payable on surrender.",
            "No equipment on deck under this Bill of Lading.",
        ),
    )
    inv = build_clause_inventory([_options()])
    assert inv == build_clause_inventory([_options(), unsafe])
    new = revise_clause_bank([source, _options()], seed=21)[source.profile_id]
    assert new.middle_particulars_clause in inv.particulars
    assert new.micro_legal_notices[2] in inv.micro
    assert new.extra_cover_clauses[1] == "Freight payable as agreed."
    all_text = [
        new.middle_particulars_clause,
        *new.cover_legal_clauses,
        *new.micro_legal_notices,
        *new.extra_cover_clauses,
        *new.cargo_footer_clauses,
    ]
    assert len(set(all_text)) == len(all_text)
    text = " ".join(all_text).lower()
    assert "sea waybill" in text
    for term in (
        "b/l",
        "bill of lading",
        "surrender",
        "holder",
        "original",
        "indemn",
        "gross mass",
    ):
        assert term not in text


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (replace(_example(), profile_id=" "), "stable profile ID"),
        (replace(_example(), cover_legal_clauses=("one",)), "receipt and execution"),
        (replace(_example(), micro_legal_notices=()), "receipt and execution"),
        (replace(_example(), cargo_footer_clauses=("VGM",)), "no eligible support clauses"),
        (replace(_example(), middle_particulars_clause="VGM required"), "no distinct wording"),
    ],
)
def test_incomplete_profiles_or_exhausted_inventory_raise(
    source: CarrierStationeryProfile, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        revise_clause_bank([source], seed=1)


@pytest.mark.parametrize(
    ("waybill", "counts"),
    [(False, (35, 68, 6, 26, 90, 175, 10, 72)), (True, (8, 1, 0, 3, 43, 10, 29, 24))],
)
def test_full_and_compact_outputs_follow_joint_training_counts(
    waybill: bool, counts: tuple[int, ...]
) -> None:
    source = replace(_example(), is_sea_waybill=waybill)
    observed: Counter[int] = Counter()
    draws = 2000
    for seed in range(draws):
        output = revise_clause_bank([source], seed=seed)[source.profile_id]
        signals = _signals(output.cover_legal_clauses)
        assert _signals(output.micro_legal_notices) == signals
        condition, carrier, execution = signals
        observed[4 * condition + 2 * carrier + execution] += 1
        face = " ".join(output.cover_legal_clauses).lower()
        assert "surrender" not in face
        if waybill:
            assert "consignee" in face
            assert "original" not in face and "bill of lading" not in face
        else:
            assert "waybill" not in face
    for bucket, weight in enumerate(counts):
        p = weight / sum(counts)
        # Fixed streams, five binomial standard deviations, exact for zero-support cells.
        assert abs(observed[bucket] - draws * p) <= 5 * sqrt(draws * p * (1 - p))


def test_bank_allocation_reserves_existing_then_uses_distinct_support_per_field() -> None:
    options = _options()
    sources = [
        replace(
            _example(),
            profile_id=f"target-{i}",
            cargo_footer_clauses=("Originals must be surrendered.",),
        )
        for i in range(7)
    ]
    inputs = [*sources, options]
    result = revise_clause_bank(inputs, seed=17)
    assert result == revise_clause_bank(reversed(inputs), seed=17)
    assert result[options.profile_id].cargo_footer_clauses == options.cargo_footer_clauses
    selected = [result[x.profile_id].cargo_footer_clauses[0] for x in sources]
    assert len(set(selected)) == len(selected)
    assert set(selected).isdisjoint(options.cargo_footer_clauses)
    with pytest.raises(ValueError, match="Duplicate stationery ID"):
        revise_clause_bank([options, options], seed=17)
    with pytest.raises(ValueError, match="Empty stationery source"):
        revise_clause_bank([], seed=17)


@pytest.mark.parametrize(
    ("notice", "neutral"),
    [
        ("FREIGHT PREPAID", "FREIGHT SUBJECT TO THE CARRIER'S TARIFF."),
        ("Ocean freight: collect.", "Freight subject to the Carrier's tariff."),
        ("Freight is pre-paid", "Freight subject to the Carrier's tariff."),
        (
            "The goods are received on board for carriage under the terms hereof.",
            "The goods are received for carriage under the terms hereof.",
        ),
        ("Received on board.", "Received for carriage."),
        ("SHIPPED ON BOARD", "RECEIVED FOR CARRIAGE"),
    ],
)
def test_standalone_shipment_status_is_not_a_printed_fact(notice: str, neutral: str) -> None:
    assert asserts_shipment_state(notice)
    source = replace(_example(), extra_cover_clauses=(notice, "Tariff available on request."))
    revised = revise_clause_bank([source], seed=2)[source.profile_id]
    assert revised.extra_cover_clauses == (neutral, "Tariff available on request.")
    assert not asserts_shipment_state(neutral)


def test_reallocated_micro_notices_also_require_neutral_text() -> None:
    old = replace(
        _example(),
        middle_particulars_clause=None,
        micro_legal_notices=("FREIGHT PREPAID", "Short notice."),
        cargo_footer_clauses=("Verified gross mass required.",),
    )
    result = revise_clause_bank([old], seed=1)[old.profile_id]
    assert result.cargo_footer_clauses == ("FREIGHT SUBJECT TO THE CARRIER'S TARIFF.",)
    with pytest.raises(ValueError, match="duplicate after notice normalization"):
        revise_clause_bank(
            [replace(old, cargo_footer_clauses=("Freight prepaid", "Freight collect"))], seed=1
        )


def test_alternative_terms_receipt_and_sob_prompt_keep_their_meaning() -> None:
    notices = (
        "Freight payable whether prepaid or collect.",
        "Total Freight Prepaid & Collect",
        "Freight prepaid / collect",
        "Where the goods are loaded on board, the tariff applies.",
        "The goods are received for shipment.",
        "Shipped on board date",
    )
    assert all(not asserts_shipment_state(text) for text in notices)
    source = replace(_example(), extra_cover_clauses=notices)
    assert revise_clause_bank([source], seed=9)[source.profile_id].extra_cover_clauses == notices
