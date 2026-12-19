"""Unit tests for v25 post-OCR verbatim target alignment and contradiction guards."""

from __future__ import annotations

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion
from document_ocr.synthesis.direct_layout.post_ocr_align import (
    align_r35_target_to_ocr,
    audit_r35_verbatim_and_contradictions,
)


def _make_page(lines: list[tuple[tuple[float, float, float, float], str]]) -> PaddlePage:
    regions = tuple(
        PaddleRegion(index=i, text=txt, box=box) for i, (box, txt) in enumerate(lines)
    )
    return PaddlePage(index=0, width=1000.0, height=1400.0, regions=regions)


def test_aligns_minor_ocr_punct_and_char_diffs_without_mutating_atomic_ids() -> None:
    page = _make_page(
        [
            ((50, 100, 420, 120), "APEX INDUSTRIAL TRADING LLC"),
            ((50, 125, 420, 145), "ADD:OFFICE 2O8, JAFZA ONE,"),
            ((50, 150, 420, 170), "JEBEL ALI FREE ZONE. DUBAI, UAE"),
            ((50, 420, 220, 440), "BHAVNAGAR 1- 243"),
            ((300, 420, 720, 440), "INDUSTRIAL MIXING MACHINES."),
            ((300, 445, 720, 465), "CRUSHING AND GRINDING UNITS"),
            ((550, 100, 880, 120), "BLNO123456"),
            ((550, 900, 900, 920), "NORTHERN OCEAN LINES S.A."),
        ]
    )
    target = {
        "billOfLadingNumber": "BLNO123456",
        "transport": {"carrierName": "NORTHERN OCEAN LINES S.A."},
        "parties": {
            "shipper": {
                "name": "APEX INDUSTRIAL TRADING LLC",
                "addressLine": "OFFICE 208, JAFZA ONE, JEBEL ALI FREE ZONE, DUBAI, UAE",
            }
        },
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL MIXING MACHINES, CRUSHING AND GRINDING UNITS",
                "marksAndNumbers": ["BHAVNAGAR 1-243", "N/M"],
            }
        ],
    }
    aligned, report = align_r35_target_to_ocr(target, [page])
    # Pure functional: input untouched
    assert target["parties"]["shipper"]["addressLine"].startswith("OFFICE 208")
    # Post-OCR aligned verbatim (no ADD: prefix, exact 2O8 & period from OCR!)
    assert (
        aligned["parties"]["shipper"]["addressLine"]
        == "OFFICE 2O8, JAFZA ONE, JEBEL ALI FREE ZONE. DUBAI, UAE"
    )
    assert (
        aligned["goodsItemDetails"][0]["description"]
        == "INDUSTRIAL MIXING MACHINES. CRUSHING AND GRINDING UNITS"
    )
    assert aligned["goodsItemDetails"][0]["marksAndNumbers"] == ["BHAVNAGAR 1- 243", "N/M"]
    assert aligned["billOfLadingNumber"] == "BLNO123456"
    assert report.aligned_count == 3
    assert audit_r35_verbatim_and_contradictions(aligned, [page]) == []


def test_rejects_clipped_address_instead_of_silently_truncating() -> None:
    page = _make_page(
        [
            ((50, 100, 420, 120), "UNIT 14, AL WARQAA COMMERCIAL COMPLEX"),
        ]
    )
    target = {
        "transport": {"carrierName": None},
        "parties": {
            "shipper": {
                "addressLine": "UNIT 14, AL WARQAA COMMERCIAL COMPLEX, AL WARQAA, DUBAI, U.A.E."
            }
        },
        "goodsItemDetails": [],
    }
    aligned, report = align_r35_target_to_ocr(target, [page])
    assert aligned["parties"]["shipper"]["addressLine"] == target["parties"]["shipper"]["addressLine"]
    assert "parties.shipper.addressLine" in report.unaligned_paths
    fails = audit_r35_verbatim_and_contradictions(aligned, [page])
    assert "verbatim_mismatch:parties.shipper.addressLine" in fails


def test_catches_carrier_null_contradiction_and_allows_clean_unbranded_doc() -> None:
    bad_page = _make_page(
        [
            ((50, 900, 900, 920), "AUTHORIZED CARRIER SIGNATURE & STAMP"),
            ((50, 930, 900, 950), "CARRIER: VENTURE SHIPPING LINES A/S - Share Capital EUR 310,000,000"),
        ]
    )
    bad_page_agent = _make_page(
        [
            ((50, 900, 900, 920), "Malacca Maritime Lines LLC (Gdynia Branch) - As Agent for the Carnier"),
        ]
    )
    clean_page = _make_page(
        [
            ((50, 350, 400, 370), "OCEAN VESSEL: EVER STRONG"),
            ((50, 900, 900, 920), "Received in apparent good order and condition subject to carrier terms."),
            ((50, 930, 900, 950), "AUTHORIZED SIGNATURE & STAMP"),
        ]
    )
    target_null = {"transport": {"vesselName": "EVER STRONG"}, "parties": {}, "goodsItemDetails": []}
    assert "carrier_null_contradiction:transport.carrierName" in audit_r35_verbatim_and_contradictions(
        target_null, [bad_page]
    )
    assert "carrier_null_contradiction:transport.carrierName" in audit_r35_verbatim_and_contradictions(
        target_null, [bad_page_agent]
    )
    assert audit_r35_verbatim_and_contradictions(target_null, [clean_page]) == []


def test_aligns_space_glued_leading_and_trailing_address_tokens() -> None:
    """OCR frequently drops spaces in `NO. 397,` -> `NO.397,` and `8183, AUSTRALIA` -> `8183,AUSTRALIA`."""
    page = _make_page(
        [
            ((83, 235, 322, 257), "PIONEER MARINE PTY LTD"),
            ((83, 262, 160, 286), "NO.397,"),
            ((84, 290, 355, 313), "1102 SUMMIT BUSINESS PARK."),
            ((520, 290, 820, 313), "Domestic Routing / Export Instructions"),
            ((83, 317, 337, 339), "ADELAIDE, 8183,AUSTRALIA"),
        ]
    )
    target = {
        "transport": {},
        "parties": {
            "consignee": {
                "name": "PIONEER MARINE PTY LTD",
                "addressLine": "NO. 397, 1102 SUMMIT BUSINESS PARK, ADELAIDE, 8183, AUSTRALIA",
            }
        },
        "goodsItemDetails": [],
    }
    aligned, report = align_r35_target_to_ocr(target, [page])
    assert aligned["parties"]["consignee"]["addressLine"] == "NO.397, 1102 SUMMIT BUSINESS PARK. ADELAIDE, 8183,AUSTRALIA"
    assert report.aligned_count == 1
    assert audit_r35_verbatim_and_contradictions(aligned, [page]) == []


def test_catches_em_dash_and_bullet_artifacts() -> None:
    page = _make_page([((50, 100, 600, 120), "CHEMICAL CARGO \u2014 INDUSTRIAL GRADE")])
    target = {
        "transport": {},
        "parties": {},
        "goodsItemDetails": [{"description": "CHEMICAL CARGO \u2014 INDUSTRIAL GRADE"}],
    }
    fails = audit_r35_verbatim_and_contradictions(target, [page])
    assert "synthetic_punct_artifact:goodsItemDetails[0].description" in fails


def test_preserves_hyphenated_line_wraps() -> None:
    page = _make_page(
        [
            ((72, 1095, 302, 1116), "ORDER NO: VM-2506-"),
            ((70, 1119, 102, 1145), "38"),
        ]
    )
    target = {
        "transport": {},
        "parties": {},
        "goodsItemDetails": [{"marksAndNumbers": ["ORDER NO: VM-2506-38"]}],
    }
    aligned, report = align_r35_target_to_ocr(target, [page])
    assert aligned["goodsItemDetails"][0]["marksAndNumbers"] == ["ORDER NO: VM-2506-38"]
    assert report.aligned_count == 0
    assert audit_r35_verbatim_and_contradictions(aligned, [page]) == []


def test_rejects_non_latin_ocr_noise_during_alignment() -> None:
    """If PP-OCRv6 misreads '-' as CJK '一' (U+4E00), never inject non-Latin script and catch pre-baked artifacts."""
    page = _make_page([((60, 420, 620, 445), "Jalan Bukit Baru \u4e00 Malaysia")])
    target = {
        "transport": {},
        "parties": {
            "consignee": {
                "addressLine": "Jalan Bukit Baru - Malaysia",
            }
        },
        "goodsItemDetails": [],
    }
    aligned, report = align_r35_target_to_ocr(target, [page])
    assert "\u4e00" not in aligned["parties"]["consignee"]["addressLine"]
    assert report.aligned_count == 0
    assert "verbatim_mismatch:parties.consignee.addressLine" in audit_r35_verbatim_and_contradictions(
        aligned, [page]
    )
    bad_target = {
        "transport": {},
        "parties": {"consignee": {"addressLine": "Jalan Bukit Baru \u4e00 Malaysia"}},
        "goodsItemDetails": [],
    }
    assert "non_latin_artifact:parties.consignee.addressLine" in audit_r35_verbatim_and_contradictions(
        bad_target, [page]
    )


def test_v30_piecewise_disjoint_alignment_positive_idempotent_and_adversarial() -> None:
    """Guard v30 piecewise disjoint alignment for HS-interleaved descriptions & VAT-interrupted addresses."""
    # 1. Positive: HS-interleaved 3-item description with 1-char OCR typo (`REL1EF`) + idempotency on Pass 2
    p1 = _make_page(
        [
            ((350, 500, 900, 525), "HYDRAULIC CONTROL VALVE HV-420"),
            ((350, 530, 580, 555), "HS CODE: 848120"),
            ((350, 560, 900, 585), "PRESSURE REL1EF CARTRIDGE PR-18"),
            ((350, 590, 580, 615), "HS CODE: 848140"),
            ((350, 620, 820, 645), "NITRILE SEAL KIT SK-90/2"),
        ]
    )
    t1 = {
        "goodsItemDetails": [
            {
                "description": (
                    "HYDRAULIC CONTROL VALVE HV-420 "
                    "PRESSURE RELIEF CARTRIDGE PR-18 "
                    "NITRILE SEAL KIT SK-90/2"
                )
            }
        ]
    }
    segs1 = {
        "goodsItemDetails[0].description": [
            "HYDRAULIC CONTROL VALVE HV-420",
            "PRESSURE RELIEF CARTRIDGE PR-18",
            "NITRILE SEAL KIT SK-90/2",
        ]
    }
    a1, rep1 = align_r35_target_to_ocr(t1, [p1], disjoint_segments=segs1)
    assert rep1.unaligned_paths == []
    assert "REL1EF" in a1["goodsItemDetails"][0]["description"]
    assert "HS CODE" not in a1["goodsItemDetails"][0]["description"]
    assert audit_r35_verbatim_and_contradictions(a1, [p1]) == []
    # Idempotency check using aligned_disjoint_segments (Pass 2 in build_r35_donor_free_dataset!)
    assert "goodsItemDetails[0].description" in rep1.aligned_disjoint_segments
    a1_p2, rep1_p2 = align_r35_target_to_ocr(
        a1, [p1], disjoint_segments=rep1.aligned_disjoint_segments
    )
    assert rep1_p2.unaligned_paths == []
    assert a1_p2 == a1

    # 2. Positive: VAT-interrupted address with OCR typo (`N0ZHA`) + bare contactName alignment
    p2 = _make_page(
        [
            ((60, 200, 560, 225), "ELITE HOUSEHOLD APPLIANCES S.A.E."),
            ((60, 230, 560, 255), "7 EL NASIR ST, NEW N0ZHA"),
            ((60, 260, 400, 285), "VAT NO: 482-286-385"),
            ((60, 290, 400, 315), "CAIRO, EGYPT"),
            ((60, 320, 400, 345), "Dalia Youssef"),
        ]
    )
    t2 = {
        "parties": {
            "consignee": {
                "name": "ELITE HOUSEHOLD APPLIANCES S.A.E.",
                "addressLine": "7 EL NASIR ST, NEW NOZHA CAIRO, EGYPT",
                "contactDetails": {"contactName": "Dalia Youssef"},
            }
        }
    }
    segs2 = {"parties.consignee.addressLine": ["7 EL NASIR ST, NEW NOZHA", "CAIRO, EGYPT"]}
    a2, rep2 = align_r35_target_to_ocr(t2, [p2], disjoint_segments=segs2)
    assert rep2.unaligned_paths == []
    assert a2["parties"]["consignee"]["addressLine"] == "7 EL NASIR ST, NEW N0ZHA CAIRO, EGYPT"
    assert audit_r35_verbatim_and_contradictions(a2, [p2]) == []

    # 3. Positive: Glued Name+Addr, Addr+TEL, Prefix+Desc+Suffix
    p3 = _make_page(
        [
            ((60, 120, 720, 145), "ALFORSAN 2000 FOR IMPORT & EXPORT CO., 17, ISMAIL WAHBY STR.,"),
            ((60, 150, 700, 175), "NASR CITY, CAIRO, EGYPT TEL: 0020-2-24718492"),
            ((350, 500, 960, 525), "1X40' HC CONTAINER STC: 570 BAGS WITH PALM KERNEL SHELLS HS:14049000"),
        ]
    )
    t3 = {
        "parties": {
            "consignee": {
                "name": "ALFORSAN 2000 FOR IMPORT & EXPORT CO.",
                "addressLine": "17, ISMAIL WAHBY STR., NASR CITY, CAIRO, EGYPT",
            }
        },
        "goodsItemDetails": [{"description": "PALM KERNEL SHELLS"}],
    }
    a3, rep3 = align_r35_target_to_ocr(t3, [p3])
    assert rep3.unaligned_paths == []
    assert audit_r35_verbatim_and_contradictions(a3, [p3]) == []

    # 4. Adversarial: clipped 3rd segment MUST FAIL
    p4 = _make_page(
        [
            ((350, 500, 900, 525), "HYDRAULIC CONTROL VALVE HV-420"),
            ((350, 530, 580, 555), "HS CODE: 848120"),
            ((350, 560, 900, 585), "PRESSURE RELIEF CARTRIDGE PR-18"),
        ]
    )
    a4, rep4 = align_r35_target_to_ocr(t1, [p4], disjoint_segments=segs1)
    assert "goodsItemDetails[0].description" in rep4.unaligned_paths
    assert len(audit_r35_verbatim_and_contradictions(a4, [p4])) > 0

    # 5. Adversarial: out-of-order segments MUST FAIL
    p5 = _make_page(
        [
            ((350, 500, 820, 525), "NITRILE SEAL KIT SK-90/2"),
            ((350, 560, 900, 585), "HYDRAULIC CONTROL VALVE HV-420"),
            ((350, 620, 900, 645), "PRESSURE RELIEF CARTRIDGE PR-18"),
        ]
    )
    _, rep5 = align_r35_target_to_ocr(t1, [p5], disjoint_segments=segs1)
    assert "goodsItemDetails[0].description" in rep5.unaligned_paths

    # 6. Adversarial: CJK corruption inside disjoint segment MUST FAIL
    p6 = _make_page(
        [
            ((60, 230, 560, 255), "7 EL NASIR ST\u4e00NEW NOZHA"),
            ((60, 260, 400, 285), "VAT NO: 482-286-385"),
            ((60, 290, 400, 315), "CAIRO, EGYPT"),
        ]
    )
    _, rep6 = align_r35_target_to_ocr(t2, [p6], disjoint_segments=segs2)
    assert "parties.consignee.addressLine" in rep6.unaligned_paths


def test_pre_carrier_colon_does_not_trigger_carrier_null_contradiction() -> None:
    p = _make_page(
        [
            ((60, 120, 420, 145), "SEA WAYBILL"),
            ((60, 220, 520, 245), "Place of Receipt by Pre-Carrier: ALTAMIRA"),
            ((60, 280, 420, 305), "OCEAN VESSEL: SUNLIGHT ACE"),
        ]
    )
    t = {"transport": {"vesselName": "SUNLIGHT ACE", "carrierName": None}}
    assert audit_r35_verbatim_and_contradictions(t, [p]) == []


def test_aligns_comma_glued_last_token_address() -> None:
    p = _make_page(
        [
            ((60, 180, 460, 200), "312 EL MAHATTA STREET, CENTRAL QUARTER,"),
            ((60, 205, 360, 225), "DAYR MAWAS, EGYPT"),
        ]
    )
    t = {
        "transport": {},
        "parties": {
            "consignee": {
                "addressLine": "312 EL MAHATTA STREET, CENTRAL QUARTER, DAYR MAWAS,EGYPT",
            }
        },
        "goodsItemDetails": [],
    }
    aligned, rep = align_r35_target_to_ocr(t, [p])
    assert aligned["parties"]["consignee"]["addressLine"] == (
        "312 EL MAHATTA STREET, CENTRAL QUARTER, DAYR MAWAS, EGYPT"
    )
    assert rep.unaligned_paths == []
    assert audit_r35_verbatim_and_contradictions(aligned, [p]) == []


def test_normalizes_fullwidth_ocr_punctuation_to_ascii_while_rejecting_cjk_ideographs() -> None:
    """PP-OCRv6 full-width comma/colon in Latin text normalizes to ASCII, while target stays Latin-only."""
    p = _make_page(
        [
            ((60, 240, 420, 260), "BLDG 726 14/F INNOVATION COMMERCIAL"),
            ((60, 265, 360, 285), "4451\uff0c AUSTRALIA"),
        ]
    )
    t = {
        "transport": {},
        "parties": {
            "consignee": {
                "addressLine": "BLDG 726 14/F INNOVATION COMMERCIAL 4451, AUSTRALIA",
            }
        },
        "goodsItemDetails": [],
    }
    aligned, rep = align_r35_target_to_ocr(t, [p])
    assert aligned["parties"]["consignee"]["addressLine"] == (
        "BLDG 726 14/F INNOVATION COMMERCIAL 4451, AUSTRALIA"
    )
    assert rep.unaligned_paths == []
    assert audit_r35_verbatim_and_contradictions(aligned, [p]) == []
    # Full-width punctuation inside target itself is still rejected as non_latin_artifact!
    bad_t = {
        "transport": {},
        "parties": {"consignee": {"addressLine": "BLDG 726 14/F INNOVATION COMMERCIAL 4451\uff0c AUSTRALIA"}},
        "goodsItemDetails": [],
    }
    assert "non_latin_artifact:parties.consignee.addressLine" in audit_r35_verbatim_and_contradictions(
        bad_t, [p]
    )
