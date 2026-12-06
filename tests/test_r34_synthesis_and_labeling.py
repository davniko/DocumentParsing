"""Unit tests for R34 synthesis helpers, direct-layout merging, and PydanticAI labeler schemas."""

from __future__ import annotations

import pytest

from document_ocr.labeling_agents.r34_fields import (
    R34ExtensionExtraction,
    _is_grounded_in_ocr,
    _norm_alnum_lower,
    _norm_ws_lower,
    estimate_hydrogen_cost_usd,
)
from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion
from document_ocr.synthesis.direct_layout.macro_layout.realizer import _merge_canonical_target
from document_ocr.synthesis.direct_layout.zone_mix import _rewrite_stale_literals
from document_ocr.synthesis.generators import DeterministicStream
from document_ocr.synthesis.r34_fields import (
    freight_arrangement_survived,
    generate_synthetic_booking_number,
    merge_service_modes,
    reconcile_surviving_number_of_originals,
    reconcile_surviving_service_mode,
    render_original_bill_count_surface,
    render_service_mode_surface,
    sample_consistent_number_of_originals,
    sample_consistent_service_mode,
    validate_r34_extension_consistency,
)


def _minimal_r33_target(
    *,
    bl_num: str = "MAEU123456789",
    negotiability: str = "negotiable",
    booking: str | None = None,
    originals: int | None = None,
    service_mode: dict[str, str] | None = None,
    with_container: bool = True,
) -> dict:
    target: dict = {
        "billOfLadingNumber": bl_num,
        "negotiability": negotiability,
        "parties": {
            "shipper": {"name": "ACME EXPORT LTD", "country": "GERMANY"},
            "consignee": {"name": "NILE TRADING CO", "country": "EGYPT"},
        },
        "route": {
            "portOfLoading": {"name": "HAMBURG"},
            "portOfDischarge": {"name": "ALEXANDRIA"},
        },
        "transport": {"vesselName": "MSC AURORA", "voyageNumber": "412W"},
        "containerInformation": (
            [
                {
                    "equipmentIdentifier": "VMLU7391823",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "GENERAL_PURPOSE",
                }
            ]
            if with_container
            else []
        ),
        "goodsItemDetails": [{"description": "INDUSTRIAL PUMPS"}],
    }
    if booking is not None:
        target["bookingNumber"] = booking
    if originals is not None:
        target["numberOfOriginals"] = originals
    if service_mode is not None:
        target["serviceMode"] = service_mode
    return target


def test_generate_synthetic_booking_number_preserves_bl_coupling_and_format() -> None:
    stream = DeterministicStream(seed=101, namespace="test", identity="r34-booking")
    # Coupled template (source booking == source B/L) -> mirrors descendant B/L
    coupled = generate_synthetic_booking_number(
        "MAEU987654321",
        bill_of_lading_number="MAEU111222333",
        source_bill_of_lading_number="MAEU987654321",
        stream=stream,
    )
    assert coupled == "MAEU111222333"

    # Independent booking code -> format-preserving and distinct from source
    distinct = generate_synthetic_booking_number(
        "BKG-2025/88412",
        bill_of_lading_number="HLCU444555666",
        source_bill_of_lading_number="HLCU999888777",
        stream=stream,
    )
    assert distinct != "BKG-2025/88412"
    assert len(distinct) == len("BKG-2025/88412")
    assert distinct[3] == "-" and distinct[8] == "/"


def test_number_of_originals_sampling_and_typography() -> None:
    stream = DeterministicStream(seed=102, namespace="test", identity="r34-orig")
    assert (
        sample_consistent_number_of_originals(
            3, negotiability="non_negotiable", is_sea_waybill=True, stream=stream
        )
        == 0
    )
    neg_count = sample_consistent_number_of_originals(
        0, negotiability="negotiable", is_sea_waybill=False, stream=stream
    )
    assert neg_count in {1, 2, 3}
    assert (
        sample_consistent_number_of_originals(
            None, negotiability="negotiable", is_sea_waybill=False, stream=stream
        )
        is None
    )

    assert render_original_bill_count_surface(3, "THREE (3)") == "THREE (3)"
    assert render_original_bill_count_surface(1, "THREE (3)") == "ONE (1)"
    assert render_original_bill_count_surface(2, "3 (Three)") == "2 (Two)"
    assert render_original_bill_count_surface(0, "0 / ZERO") == "0 / ZERO"
    assert render_original_bill_count_surface(2, "1 Of THREE") == "1 Of TWO"
    assert render_original_bill_count_surface(3, "03") == "03"
    assert render_original_bill_count_surface(1, "THREE") == "ONE"


def test_service_mode_equipment_route_consistency_and_rendering() -> None:
    stream = DeterministicStream(seed=103, namespace="test", identity="r34-svc")
    # 0 containers cannot emit containerized FCL + CY/CY
    assert (
        sample_consistent_service_mode(
            {
                "loadMode": "FULL_CONTAINER_LOAD",
                "originHandover": "CONTAINER_YARD",
                "destinationHandover": "CONTAINER_YARD",
            },
            container_count=0,
            has_place_of_receipt=False,
            has_place_of_delivery=False,
            stream=stream,
        )
        is None
    )
    # Multi-container promotes LCL -> FCL
    multi = sample_consistent_service_mode(
        {
            "loadMode": "LESS_THAN_CONTAINER_LOAD",
            "originHandover": "CONTAINER_YARD",
            "destinationHandover": "FREE_OUT",
        },
        container_count=3,
        has_place_of_receipt=False,
        has_place_of_delivery=False,
        stream=stream,
    )
    assert multi is not None
    assert multi.loadMode == "FULL_CONTAINER_LOAD"
    assert render_service_mode_surface(multi, source_surface="FCL/FCL CY-FO") == "FCL/FCL CY-FO"


def test_merge_service_modes_and_realizer_target_guards() -> None:
    ok, merged = merge_service_modes(
        {"loadMode": "FULL_CONTAINER_LOAD"},
        {"originHandover": "CONTAINER_YARD", "destinationHandover": "FREE_OUT"},
    )
    assert ok and merged == {
        "loadMode": "FULL_CONTAINER_LOAD",
        "originHandover": "CONTAINER_YARD",
        "destinationHandover": "FREE_OUT",
    }

    # Conflicting loadMode fails closed
    ok_bad, merged_bad = merge_service_modes(
        {"loadMode": "FULL_CONTAINER_LOAD"},
        {"loadMode": "LESS_THAN_CONTAINER_LOAD"},
    )
    assert not ok_bad and merged_bad is None

    # Realizer merges bookingNumber (Donor B), numberOfOriginals (Donor C), serviceMode (A+B+C)
    # ONLY when their explicit OCR evidence survived inside each donor's kept zone.
    ta = _minimal_r33_target(service_mode={"loadMode": "FULL_CONTAINER_LOAD"})
    tb = _minimal_r33_target(bl_num="HLCU777888999", booking="BK777888999")
    tc = _minimal_r33_target(
        originals=3,
        service_mode={"originHandover": "CONTAINER_YARD", "destinationHandover": "CONTAINER_YARD"},
    )
    merged_target = _merge_canonical_target(
        ta,
        tb,
        tc,
        {"deliveryAgent": None, "forwardingAgent": None},
        donor_svc_inputs=[
            (ta.get("serviceMode"), "SERVICE TYPE: FCL/FCL", "SERVICE TYPE: FCL/FCL"),
            (tb.get("serviceMode"), "B/L NO HLCU777888999", "B/L NO HLCU777888999"),
            (tc.get("serviceMode"), "CARGO CY/CY 1x40HC", "CARGO CY/CY 1x40HC"),
        ],
        donor_orig_inputs=[
            (None, "SHIPPER ACME", "SHIPPER ACME"),
            (None, "B/L NO HLCU777888999", "B/L NO HLCU777888999"),
            (3, "NO. OF ORIGINAL B/L: THREE (3)", "NO. OF ORIGINAL B/L: THREE (3)"),
        ],
        header_text="BILL OF LADING",
        kept_c="CARGO CY/CY\nNO. OF ORIGINAL B/L: THREE (3)",
        full_c="CARGO CY/CY\nNO. OF ORIGINAL B/L: THREE (3)",
    )
    assert merged_target is not None
    assert merged_target["bookingNumber"] == "BK777888999"
    assert merged_target["numberOfOriginals"] == 3
    assert merged_target["serviceMode"] == {
        "loadMode": "FULL_CONTAINER_LOAD",
        "originHandover": "CONTAINER_YARD",
        "destinationHandover": "CONTAINER_YARD",
    }

    # Discarded-zone serviceMode & numberOfOriginals MUST NOT import phantom labels!
    ok_drop, svc_drop = reconcile_surviving_service_mode(
        [
            (
                {
                    "loadMode": "FULL_CONTAINER_LOAD",
                    "originHandover": "CONTAINER_YARD",
                    "destinationHandover": "CONTAINER_YARD",
                },
                "SHIPPER ACME LTD\nPORT TO PORT SHIPMENT",
                "SHIPPER ACME LTD\nPORT TO PORT SHIPMENT\nCARGO: FCL/FCL CY/CY",
            ),
            (None, "CARGO DESCRIPTION: STEEL COILS", "CARGO DESCRIPTION: STEEL COILS"),
        ]
    )
    assert ok_drop and svc_drop is None

    # Conflicting surviving serviceMode across donors fails closed!
    ok_conf, svc_conf = reconcile_surviving_service_mode(
        [
            ({"loadMode": "FULL_CONTAINER_LOAD"}, "FCL/FCL", "FCL/FCL"),
            ({"loadMode": "LESS_THAN_CONTAINER_LOAD"}, "LCL/LCL", "LCL/LCL"),
        ]
    )
    assert not ok_conf and svc_conf is None

    # Discarded upper-right numberOfOriginals=3 (while footer only has "one (1) original"
    # boilerplate) MUST NOT import phantom numberOfOriginals=3!
    ok_orig_drop, orig_drop = reconcile_surviving_number_of_originals(
        [
            (None, "B/L NO HLCU123456", "B/L NO HLCU123456"),
            (
                3,
                "In WITNESS whereof one (1) original Bill of Lading has been signed",
                "NO. OF ORIGINAL B/L: THREE (3)\nIn WITNESS whereof one (1) original Bill of Lading",
            ),
        ],
        negotiability="non_negotiable",
        header_text="BILL OF LADING",
    )
    assert ok_orig_drop and orig_drop is None

    # Discarded upper-header FREIGHT PREPAID must fail closed!
    assert (
        freight_arrangement_survived(
            {"paymentArrangement": "prepaid"},
            kept_text="CARGO TABLE 100 BAGS 12000 KG",
            full_text="FREIGHT PREPAID\nCARGO TABLE 100 BAGS 12000 KG",
        )
        is False
    )

    # BREAKBULK + containers fails closed
    tc_bb = _minimal_r33_target(service_mode={"loadMode": "BREAKBULK"}, with_container=True)
    assert (
        _merge_canonical_target(
            _minimal_r33_target(),
            tb,
            tc_bb,
            {"deliveryAgent": None, "forwardingAgent": None},
            donor_svc_inputs=[
                (None, "SHIPPER", "SHIPPER"),
                (None, "B/L", "B/L"),
                (tc_bb.get("serviceMode"), "BREAKBULK CARGO", "BREAKBULK CARGO"),
            ],
            donor_orig_inputs=[],
            header_text="BILL OF LADING",
            kept_c="BREAKBULK CARGO",
            full_c="BREAKBULK CARGO",
        )
        is None
    )


def test_rewrite_stale_literals_whole_token_protects_acid_substrings() -> None:
    # Donor numeric B/L "202403006" appears as a substring inside Egypt ACID "8914273652024030061"
    # and as a standalone token "B/L NO: 202403006". Only the standalone token may be rewritten!
    page = PaddlePage(
        0,
        1000.0,
        1400.0,
        (
            PaddleRegion(0, "EG ACID# 8914273652024030061", (10.0, 10.0, 300.0, 30.0)),
            PaddleRegion(1, "B/L NO: 202403006", (10.0, 50.0, 220.0, 70.0)),
        ),
    )
    rewritten = _rewrite_stale_literals(
        [page],
        replacements=[("202403006", "999888777")],
        host_bl="999888777",
    )
    assert rewritten[0].regions[0].text == "EG ACID# 8914273652024030061"
    assert rewritten[0].regions[1].text == "B/L NO: 999888777"


def test_validate_r34_extension_consistency_and_labeler_schema() -> None:
    target = _minimal_r33_target(
        booking="BK-551122",
        originals=3,
        service_mode={"loadMode": "FULL_CONTAINER_LOAD"},
    )
    raw = (
        "BILL OF LADING\nBooking No. BK-551122\nNo. of Original Bs/L: THREE (3)\nFCL/FCL\n"
        "Where this document is a non-negotiable Sea Waybill, terms apply."
    )
    # Legal T&C mention of "Sea Waybill" far below header must NOT false-flag positive originals
    assert validate_r34_extension_consistency(target, raw_text=raw) == []

    # True Sea Waybill header + positive originals flags cleanly
    waybill_raw = "NON-NEGOTIABLE SEA WAYBILL\nBooking No. BK-551122\nFCL/FCL"
    issues = validate_r34_extension_consistency(target, raw_text=waybill_raw)
    assert any(i.startswith("sea_waybill_title_with_positive_originals") for i in issues)

    # PydanticAI output schema rejects placeholder booking and unpaired handovers
    with pytest.raises(ValueError, match="placeholder"):
        R34ExtensionExtraction(bookingNumber="XXXXXXX", bookingEvidence="Booking No. XXXXXXX")
    with pytest.raises(ValueError, match="originHandover and destinationHandover"):
        R34ExtensionExtraction(originHandover="CONTAINER_YARD", serviceModeEvidence="CY")

    ext = R34ExtensionExtraction(
        bookingNumber="5748192637",
        bookingEvidence="Booking No. 5748192637",
        numberOfOriginals=3,
        originalsEvidence="THREE (3)",
        loadMode="FULL_CONTAINER_LOAD",
        originHandover="CONTAINER_YARD",
        destinationHandover="FREE_OUT",
        serviceModeEvidence="FCL/FCL CY-FO",
    )
    assert ext.to_service_mode_dict() == {
        "loadMode": "FULL_CONTAINER_LOAD",
        "originHandover": "CONTAINER_YARD",
        "destinationHandover": "FREE_OUT",
    }
    raw_with_bk = raw + " 5748192637"
    assert _is_grounded_in_ocr(
        "5748192637", _norm_ws_lower(raw_with_bk), _norm_alnum_lower(raw_with_bk)
    )
    cost = estimate_hydrogen_cost_usd(
        input_tokens=1_000_000, cache_read_tokens=500_000, output_tokens=100_000
    )
    assert cost > 0
