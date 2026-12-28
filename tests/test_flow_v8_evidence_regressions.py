"""Small, independent OCR-like witnesses for Flow/R35 admission and omission checks."""

import pytest

from document_ocr.synthesis.flow_v8.evidence_gate import audit_r35_post_ocr_evidence as audit


def _pages(*lines):
    """Use pixel boxes to exercise the actual page normalization path."""
    return [
        {
            "width": 1000,
            "height": 1400,
            "index": 0,
            "regions": [
                {"text": text, "index": i, "box": [x, y, x + width, y + 20]}
                for i, (text, x, y, width) in enumerate(lines)
            ],
        }
    ]


def _has(errors, name):
    return any(s.startswith(name) for s in errors)


def test_wrong_argument_order_is_a_test_error():
    with pytest.raises(TypeError, match="order"):
        audit(_pages(("BILL OF LADING", 5, 5, 110)), {"numberOfOriginals": 2})


@pytest.mark.parametrize(
    "pair",
    [
        ("No. of orig. B/L", "1 OF THREE"),
        ("Number of Original B (s)/L", "3 ORIGINALS /3 COPY"),
        ("ORIGINALS ISSUED", "THREE (03)"),
    ],
)
def test_originals_counts_use_total_and_exclude_page_fraction(pair):
    pages = _pages(
        (pair[0], 10, 500, 300),
        ("PAGE", 325, 500, 100),
        ("1 OF 1", 325, 524, 100),
        (pair[1], 10, 527, 220),
    )
    assert audit({"numberOfOriginals": 3}, pages) == []
    assert _has(audit({}, pages), "numberOfOriginals_omitted")
    assert _has(audit({"numberOfOriginals": 1}, pages), "numberOfOriginals_contradiction")


@pytest.mark.parametrize(
    "text,count",
    [
        ("Number of Original Bill(s) 3", 3),
        ("NUMBER OF ORIGINALS: O(ZERO)", 0),
        ("Number of original B 2 OF THREE", 3),
    ],
)
def test_originals_count_variants(text, count):
    assert audit({"numberOfOriginals": count}, _pages((text, 10, 30, 230))) == []


@pytest.mark.parametrize("reverse", [True, False])
def test_originals_check_all_declarations_even_when_merged_with_legal(reverse):
    original = ("NUMBER OF ORIGINALS: THREE (3)", 10, 110, 340)
    legal = "UPON SURRENDER OF ONE ORIGINAL"
    target = {"numberOfOriginals": 3}
    assert audit(target, _pages(original, (legal, 100, 920, 600))) == []
    lines = [original, ("NUMBER OF ORIGINALS: ONE (1) " + legal, 10, 200, 870)]
    assert _has(
        audit(target, _pages(*(lines[::-1] if reverse else lines))),
        "numberOfOriginals_contradiction",
    )


def test_cued_vessel_can_wrap_past_another_column_but_not_an_intervening_line():
    t = {"transport": {"vesselName": "OCEAN STAR"}}
    lines = [
        ("OCEAN VESSEL", 90, 90, 240),
        ("OCEAN", 90, 115, 145),
        ("PORT OF LOADING", 460, 120, 130),
        ("STAR", 90, 150, 100),
    ]
    assert audit(t, _pages(*lines)) == []
    assert _has(audit({}, _pages(*lines)), "vessel_omitted")
    assert _has(audit(t, _pages(*lines, ("OTHER", 90, 136, 103))), "vessel_missing")
    assert _has(audit(t, _pages(*lines[:-1], ("STAR", 470, 150, 100))), "vessel_missing")
    assert audit({}, _pages(lines[0], ("PORT OF LOADING", 90, 115, 170))) == []


def test_country_needs_owner_and_may_wrap_across_a_telephone_line():
    shipper = {"addressLine": "9 QUAY BRISTOL UNITED KINGDOM", "country": "UNITED KINGDOM"}
    target = {"parties": {"shipper": shipper}}
    lines = [
        ("SHIPPER", 80, 55, 130),
        ("9 QUAY BRISTOL UNITED", 80, 80, 200),
        ("TEL: 12345", 80, 109, 110),
        ("KINGDOM", 80, 141, 80),
        ("CONSIGNEE", 80, 170, 140),
        ("DOHA QATAR", 80, 195, 110),
    ]
    assert audit(target, _pages(*lines)) == []
    bad = {"parties": {"shipper": {**shipper, "country": "QATAR"}}}
    assert _has(audit(bad, _pages(*lines)), "party_country_missing:shipper")
    assert _has(
        audit(target, _pages(*lines[:2], ("KINGDOM", 600, 110, 85))),
        "party_country_missing:shipper",
    )


def test_qualified_long_headings_still_establish_party_ownership():
    pages = _pages(
        ('CONSIGNEE (NON-NEGOTIABLE UNLESS CONSIGNED "TO ORDER")', 40, 100, 420),
        ("NORTH COAST LTD", 40, 130, 210),
        ("NOTIFY PARTY (CARRIER NOT RESPONSIBLE FOR FAILURE TO NOTIFY)", 40, 260, 440),
        ("SOUTH SUPPLY LTD", 40, 290, 180),
    )
    n = {"name": "NORTH COAST LTD"}
    s = {"name": "SOUTH SUPPLY LTD"}
    assert audit({"parties": {"consignee": n, "notifyParties": [s]}}, pages) == []
    swapped = {"parties": {"consignee": s, "notifyParties": [n]}}
    assert _has(audit(swapped, pages), "party_role_swap")


def test_party_id_omissions_and_exporter_conflict_policy():
    p = {
        "addressLine": "9 QUAY BRISTOL UNITED KINGDOM",
        "country": "UNITED KINGDOM",
        "partyIdentifiers": [{"value": "NOG1234567"}],
    }
    t = {"parties": {"shipper": p}}
    lines = [
        ("SHIPPER", 20, 50, 180),
        ("9 QUAY BRISTOL UNITED KINGDOM", 20, 75, 330),
        ("FOREIGN EXPORTER ID: NOG1234567", 50, 805, 340),
    ]
    assert audit(t, _pages(*lines)) == []
    del p["partyIdentifiers"]
    assert _has(audit(t, _pages(*lines)), "omitted_party_id_printed")
    assert audit(t, _pages(*lines, ("FOREIGN EXPORTER COUNTRY CODE: IN", 50, 830, 350))) == []


def test_explicit_seal_and_unrelated_numeric_weight():
    t = {"containerInformation": [{"equipmentIdentifier": "TRLU1234567"}]}
    lines = [("TRLU1234567", 20, 700, 160), ("SEAL NO.", 220, 700, 140)]
    assert audit(t, _pages(*lines, ("19443.00KG", 600, 700, 160))) == []
    assert _has(
        audit(t, _pages(*lines, ("SEAL NO. AA092721", 220, 725, 220))), "omitted_seal_printed"
    )


def test_bookings_nested_and_same_identifier_still_need_independent_support():
    t = {"billOfLadingNumber": "ABCD1234567", "bookingNumber": "1234567"}
    lines = [
        ("BOOKING NO.", 10, 90, 180),
        ("DOCUMENT NO.", 300, 90, 160),
        ("ABCD1234567", 300, 116, 150),
        ("1234567", 10, 120, 150),
    ]
    assert audit(t, _pages(*lines)) == []
    swapped = {"billOfLadingNumber": "1234567", "bookingNumber": "ABCD1234567"}
    assert _has(audit(swapped, _pages(*lines)), "bl_booking_swap")
    same = {**t, "bookingNumber": t["billOfLadingNumber"]}
    assert _has(audit(same, _pages(*lines[:-1])), "booking_not_in_owned_slot")
    assert audit(same, _pages(*lines[:-1], ("ABCD1234567", 10, 120, 160))) == []


def test_nearby_date_fields_and_physically_split_issue_date():
    t = {"issueDate": "2022-07-24", "shippedOnBoardDate": "2022-07-22"}
    lines = [
        ("Date of Issue", 230, 900, 123),
        ("JUL 24, 2022", 364, 901, 150),
        ("Shipped on Board", 230, 924, 146),
        ("JUL 22, 2022", 230, 948, 140),
    ]
    assert audit(t, _pages(*lines)) == []
    swapped = {"issueDate": t["shippedOnBoardDate"], "shippedOnBoardDate": t["issueDate"]}
    assert audit(swapped, _pages(*lines))
    split = _pages(("MARCH", 80, 850, 150), ("TERMS", 480, 850, 140), ("13, 2024", 80, 874, 130))
    assert audit({"issueDate": "2024-03-13"}, split) == []
    split[0]["regions"][2]["box"] = [480, 874, 690, 894]
    assert _has(audit({"issueDate": "2024-03-13"}, split), "issueDate_unwitnessed")


@pytest.mark.parametrize("value,unit,symbol", [(-12.4, "celsius", "C"), (0, "fahrenheit", "F")])
def test_flash_point_requires_cue_value_sign_and_temperature_scale(value, unit, symbol):
    flash = {"temperature": {"value": value, "unit": unit}}
    target = {"goodsItemDetails": [{"dangerousGoods": [{"flashPoint": flash}]}]}
    text = f"FLASH POINT: {value} DEG {symbol}"
    pages = _pages((text, 10, 100, 280))
    assert audit(target, pages) == []
    assert _has(audit({}, pages), "flash_point_omitted")
    for wrong in (
        f"REEFER SETTING: {value} DEG {symbol}",
        f"FLASH POINT: {value} DEG " + ("F" if symbol == "C" else "C"),
        f"FLASH POINT: {-value if value else 1} DEG {symbol}",
    ):
        assert _has(audit(target, _pages((wrong, 10, 100, 280))), "flash_point_unwitnessed")


def test_carrier_code_does_not_substitute_for_explicit_scac():
    t = {"transport": {"carrierCode": "RPSA"}}
    assert audit(t, _pages(("SCAC CODE: RPSA", 10, 90, 210))) == []
    assert _has(
        audit(t, _pages(("CARRIER CODE: RPSA", 10, 90, 210))), "carrier_scac_heading_missing"
    )


def test_package_without_count_and_material_omissions_inside_description():
    pk = {"packageFamily": "CASK"}
    t = {"goodsItemDetails": [{"numberAndTypeOfPackages": [pk]}]}
    assert _has(audit(t, _pages(("DRUMS", 50, 250, 140))), "package_family_unwitnessed")
    pk.update(packageFamily="DRUM", packageMaterial="STEEL")
    assert _has(
        audit(t, _pages(("STEEL PARTS IN DRUMS", 50, 250, 230))), "package_material_unwitnessed"
    )
    desc = "SOLVENT IN 200L STEEL DRUMS"
    t["goodsItemDetails"][0]["description"] = desc
    pages = _pages((desc, 10, 750, 420))
    assert audit(t, pages) == []
    del pk["packageMaterial"]
    assert _has(audit(t, pages), "omitted_package_material_printed")


@pytest.mark.parametrize("fused", [False, True])
def test_two_horizontal_dates_have_distinct_owners_even_when_paddle_merges(fused):
    captions = [("SHIPPED ON BOARD DATE", 100, 510, 230), ("DATE OF ISSUE", 540, 510, 150)]
    values = (
        [("LADEN ON BOARD 2025-03-23 2025-03-25", 100, 540, 620)]
        if fused
        else [("ON BOARD 2025-03-23", 100, 540, 320), ("2025-03-25", 540, 540, 180)]
    )
    target = {"issueDate": "2025-03-25", "shippedOnBoardDate": "2025-03-23"}
    swapped = {"issueDate": "2025-03-23", "shippedOnBoardDate": "2025-03-25"}
    pages = _pages(*captions, *values)
    assert audit(target, pages) == []
    assert _has(audit(swapped, pages), "issueDate_swapped")
    if fused:
        assert _has(audit(target, _pages(captions[0], *values)), "issueDate_swapped")


def test_linked_vessel_on_rider_requires_both_references_heading_and_exact_voyage():
    cover = _pages(
        ("B/L NO. SHIP721004", 10, 110, 340),
        ("VESSEL & VOYAGE", 60, 300, 240),
        ("SEE ATTACHED", 60, 326, 200),
    )
    rider = _pages(
        ("ATTACHED RIDER - BILL OF LADING", 10, 110, 340),
        ("B/L NO. SHIP721004", 10, 142, 340),
        ("VESSEL / VOYAGE NO.:", 60, 300, 220),
        ("M/V HORIZON ROSE / 441E", 60, 326, 300),
    )
    rider[0]["index"] = 1
    t = {
        "billOfLadingNumber": "SHIP721004",
        "transport": {"vesselName": "HORIZON ROSE", "voyageNumber": "441E"},
    }
    assert audit(t, cover + rider) == []
    for page, index, substitution in [
        (rider, 3, "M/V HORIZON ROSE / 441N"),
        (rider, 2, "TRANSSHIPMENT"),
        (rider, 1, "B/L NO. XSHIP721004"),
        (cover, 2, "N/A"),
        (cover, 1, "TRANSSHIPMENT"),
    ]:
        region = page[0]["regions"][index]
        original = region["text"]
        region["text"] = substitution
        assert _has(audit(t, cover + rider), "vessel_missing_on_cover")
        region["text"] = original


def test_partial_originals_denominator_needs_caption():
    t = {"numberOfOriginals": 3}
    declaration = ("OF THREE", 280, 690, 130)
    assert audit(t, _pages(("NO OF ORIG B/L", 40, 690, 160), declaration)) == []
    assert _has(audit(t, _pages(declaration)), "numberOfOriginals_unwitnessed")


@pytest.mark.parametrize(
    "address,country",
    [
        ("LOWER HUTT 0498 N.Z.", "NEW ZEALAND"),
        ("FREE ZONE AL AIN CITY AE (P.O.BOX 15995)", "UNITED ARAB EMIRATES"),
    ],
)
def test_country_aliases_need_contact_address(address, country):
    pages = _pages((address, 40, 100, 350))
    p = {"country": country, "addressLine": address}
    t = {"parties": {"deliveryAgent": p}}
    assert audit(t, pages) == []
    p["country"] = "UNITED KINGDOM"
    assert _has(audit(t, pages), "party_country_missing")


def test_terminal_seal_cue_can_wrap_across_another_column_without_stealing_it():
    header = ("TRLU1234567 / SL:", 40, 750, 230)
    adjacent = ("30022", 550, 774, 180)
    wrapped = ("DW881800", 40, 780, 160)
    t = {"containerInformation": [{"equipmentIdentifier": "TRLU1234567"}]}
    assert audit(t, _pages(header, adjacent)) == []
    pages = _pages(header, adjacent, wrapped)
    assert _has(audit(t, pages), "omitted_seal_printed")
    t["containerInformation"][0]["seals"] = [{"sealNumber": "DW881800"}]
    assert audit(t, pages) == []


@pytest.mark.parametrize("separate", [False, True])
def test_originals_on_rider_require_explicit_total_and_check_cover_conflict(separate):
    cover = _pages(("BILL OF LADING", 30, 50, 300))
    if separate:
        rider = _pages(
            ("NUMBER OF ORIGINALS:", 40, 100, 200),
            ("ZERO\uff08O)", 40, 124, 175),
        )
    else:
        rider = _pages(("NO. OF ORIGINALS: 0/0", 40, 100, 250))
    rider[0]["index"] = 1
    assert audit({"numberOfOriginals": 0}, cover + rider) == []
    assert _has(audit({}, cover + rider), "numberOfOriginals_omitted")
    assert _has(audit({"numberOfOriginals": 1}, cover + rider), "numberOfOriginals_contradiction")
    conflicting = _pages(("NUMBER OF ORIGINALS: THREE (3)", 10, 110, 340))
    assert _has(
        audit({"numberOfOriginals": 3}, conflicting + rider),
        "numberOfOriginals_contradiction",
    )


@pytest.mark.parametrize("surface", ["0/O", "0 / O", "O/0", "O", "0/9"])
def test_malformed_ratio_or_letter_alone_cannot_witness_zero_originals(surface):
    t = {"numberOfOriginals": 0}
    assert _has(
        audit(t, _pages((f"NO. OF ORIGINALS: {surface}", 40, 100, 245))),
        "numberOfOriginals_unwitnessed",
    )


@pytest.mark.parametrize(
    "role,caption",
    [("portOfLoading", "PORT OF LOADING"), ("portOfDischarge", "PORT OF DISCHARGE")],
)
def test_port_can_wrap_around_interleaved_column_but_not_across_columns_or_pages(role, caption):
    target = {"route": {role: {"name": "KING ABDULLAH PORT"}}}
    lines = [
        (caption, 100, 370, 230),
        ("KING ABDULLAH", 100, 400, 180),
        ("ONWARD INLAND ROUTING", 500, 402, 280),
    ]
    assert audit(target, _pages(*lines, ("PORT, SAUDI ARABIA", 101, 425, 218))) == []
    assert _has(
        audit(target, _pages(*lines, ("PORT, SAUDI ARABIA", 500, 425, 218))),
        f"{role}_missing_on_cover",
    )
    rider = _pages((caption, 30, 300, 210), ("KING ABDULLAH PORT", 30, 325, 280))
    rider[0]["index"] = 1
    assert _has(audit(target, _pages(*lines) + rider), f"{role}_missing_on_cover")
