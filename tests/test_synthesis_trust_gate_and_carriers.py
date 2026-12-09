"""Unit tests for automated synthesis Trust Gate, R34 parity, and carrier/seam fixes."""

from __future__ import annotations

import copy
import random

from document_ocr.synthesis.direct_layout.hybrid_pool import (
    DonorTemplateEntry,
    classify_carrier_tier,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (
    _choose_balanced_donor,
    _filter_by_carrier_tier,
)
from document_ocr.synthesis.direct_layout.zone_mix import ZoneMixConfig, find_clean_seam
from document_ocr.synthesis.trust_gate import (
    apply_pass_a1_declared_totals,
    apply_pass_a2_printed_casing,
    audit_target_label_truth,
    audit_wording_proposal,
    build_wording_repair_feedback,
)


def _dummy_region(
    idx: int, text: str, y1: float, y2: float, x1: float = 0.08, x2: float = 0.50
) -> dict:
    return {"index": idx, "text": text, "box": [x1 * 1000.0, y1 * 1400.0, x2 * 1000.0, y2 * 1400.0]}


def test_wording_trust_gate_catches_historical_defects_and_trusts_clean() -> None:
    # 1. Clean proposal + uppercase dotted initials -> AUTO_TRUST
    v_ok = audit_wording_proposal(
        {
            "delivery_name": "NORTHERN HARBOUR AGENCY LTD.",
            "delivery_address": "14 QUAY ROAD, ROTTERDAM, NETHERLANDS",
            "delivery_email": "ops@northernharbour.nl",
            "signature": "J.K.",
        },
        context={"destination": {"country_code": "NL"}, "origin": {"country_code": "CN"}},
    )
    assert v_ok.status == "AUTO_TRUST"
    assert not v_ok.flags

    # 2. Legitimate Egyptian S.A.E. -> AUTO_TRUST
    v_eg = audit_wording_proposal(
        {"notify_name": "DELTA GRAIN TRADING S.A.E."},
        context={"destination": {"country_code": "EG"}, "origin": {"country_code": "GR"}},
    )
    assert v_eg.status == "AUTO_TRUST"

    # 3. Hard rejects: broken email, glued MARITIMEPVT.LTD, foreign S.A.E., vessel mismatch
    v_bad = audit_wording_proposal(
        {
            "deliveryEmail": "ops@ pearlcoast.mo",
            "issuer": "NORDLYS MARITIMEPVT.LTD",
            "notify_name": "POLARSLANGE HANDEL S.A.E.",
            "vessel": "MV WRONG SHIP",
        },
        context={"destination": {"country_code": "NO"}, "origin": {"country_code": "GR"}},
        target_vessel="MV REAL SHIP",
    )
    assert v_bad.status == "REJECT"
    codes = {f.code for f in v_bad.reject_flags}
    assert {
        "invalid_email",
        "glued_legal_suffix",
        "egypt_sae_foreign_country",
        "vessel_mismatch",
    } <= codes
    fb = build_wording_repair_feedback(v_bad)
    assert "invalid_email" in fb and "glued_legal_suffix" in fb

    # 4. Quarantine heuristics: Unicode case glitch, camelCase street, double comma, stub sig
    v_q = audit_wording_proposal(
        {
            "delivery_street": "PRistaniška ULICA 14,,",
            "delivery_address": "14 QuiTrac Avenida Street",
            "signature": "rn",
        },
        context={"destination": {"country_code": "SI"}},
    )
    assert v_q.status == "QUARANTINE_REVIEW"
    qcodes = {f.code for f in v_q.quarantine_flags}
    assert {
        "midword_case_glitch",
        "double_punct",
        "camel_street_glitch",
        "mixed_lang_street",
        "lowercase_stub_signature",
    } <= qcodes


def test_target_label_truth_catches_r31_label_bugs_and_passes_consistent_target() -> None:
    raw_ok = (
        "B/L NO. ABC123456\nSEKU7781275 SEAL SL9988\n"
        "PORT OF LOADING: QINGDAO\nPORT OF DISCHARGE: SOKHNA PORT\n"
        "100 BAGS SYNTHETIC RESIN 25 KG BAGS GROSS 2550 KG NET 2500 KG"
    )
    tgt_ok = {
        "billOfLadingNumber": "ABC123456",
        "parties": {
            "shipper": {"name": "ACME EXPORTS LTD", "addressLine": "12 HARBOUR ROAD, QINGDAO"},
        },
        "route": {
            "portOfLoading": {"name": "QINGDAO", "country": "CHINA"},
            "portOfDischarge": {"name": "SOKHNA PORT", "country": "EGYPT"},
        },
        "containerInformation": [
            {"equipmentIdentifier": "SEKU7781275", "sealNumbers": ["SL9988"]},
        ],
        "goodsItemDetails": [
            {
                "description": "SYNTHETIC RESIN IN 25 KG BAGS",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 100, "typeCategory": "PACKAGE_BAG"}
                ],
                "grossWeight": {"value": 2550.0, "unit": "kilogram"},
                "netWeight": {"value": 2500.0, "unit": "kilogram"},
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "SEKU7781275", "packageQuantity": 100}
                ],
            }
        ],
    }
    v_clean = audit_target_label_truth(tgt_ok, raw_text=raw_ok)
    assert v_clean.status == "AUTO_TRUST", v_clean.flags

    # Quarantine: PACKAGE_DRUM + "STEEL DRUMS" + contradictory unit mass + dup address clause
    tgt_q = copy.deepcopy(tgt_ok)
    tgt_q["parties"]["shipper"]["addressLine"] = (
        "12 HARBOUR ROAD INDUSTRIAL ZONE 12 HARBOUR ROAD INDUSTRIAL ZONE"
    )
    tgt_q["goodsItemDetails"][0]["description"] = "LUBRICANT IN 200 KG STEEL DRUMS"
    tgt_q["goodsItemDetails"][0]["numberAndTypeOfPackages"] = [
        {"packageQuantity": 100, "typeCategory": "PACKAGE_DRUM"}
    ]
    v_q = audit_target_label_truth(tgt_q, raw_text=raw_ok)
    assert v_q.status == "QUARANTINE_REVIEW"
    qcodes = {f.code for f in v_q.quarantine_flags}
    assert {
        "pkg_specificity_conflict",
        "unit_mass_contradiction",
        "duplicated_address_clause",
    } <= qcodes

    # Reject: invalid ISO-6346 check digit + stripped PORT suffix + allocation sum mismatch
    tgt_rej = copy.deepcopy(tgt_ok)
    tgt_rej["containerInformation"][0]["equipmentIdentifier"] = "SEKU7781270"  # wrong check digit
    tgt_rej["route"]["portOfDischarge"]["name"] = "SOKHNA"  # stripped PORT suffix
    tgt_rej["goodsItemDetails"][0]["splitGoodsPlacement"] = [
        {"equipmentIdentifier": "SEKU7781270", "packageQuantity": 99}
    ]
    v_r = audit_target_label_truth(tgt_rej, raw_text=raw_ok)
    assert v_r.status == "REJECT"
    rcodes = {f.code for f in v_r.reject_flags}
    assert {
        "invalid_iso6346_container",
        "stripped_port_suffix",
        "allocation_quantity_mismatch",
    } <= rcodes


def test_pass_a1_and_pass_a2_parity_projection() -> None:
    pages = [
        {
            "index": 0,
            "width": 1000.0,
            "height": 1400.0,
            "regions": [
                _dummy_region(0, "Vessel: Hmm Algeciras", 0.30, 0.32),
                _dummy_region(1, "Port of Loading: Mongla", 0.33, 0.35),
                _dummy_region(2, "Port of Discharge: Kismayu", 0.36, 0.38),
                _dummy_region(3, "Place of Issue: Mongla", 0.80, 0.82),
                _dummy_region(4, "Contact: Mr. Rashid Jama; Mr. Amina Warsame", 0.20, 0.22),
                _dummy_region(5, "120 CARTONS GROSS WT 4,500.00 KG", 0.50, 0.52),
            ],
        }
    ]
    raw_text = "\n".join(r["text"] for r in pages[0]["regions"])
    target = {
        "transport": {"vesselName": "HMM ALGECIRAS", "voyageNumber": "050F"},
        "placeOfIssue": {"name": "MONGLA", "country": "BANGLADESH"},
        "route": {
            "portOfLoading": {"name": "MONGLA", "country": "BANGLADESH"},
            "portOfDischarge": {"name": "KISMAYU", "country": "SOMALIA"},
        },
        "parties": {
            "deliveryAgent": {
                "name": "JUBA AGENCY",
                "contactDetails": {"contactName": "MR. RASHID JAMA; MR. AMINA WARSAME"},
            }
        },
        "goodsItemDetails": [
            {
                "description": "COTTON YARN",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 120, "typeCategory": "PACKAGE_CARTON"}
                ],
                "grossWeight": {"value": 4500.0, "unit": "kilogram"},
                "netWeight": {"value": 4123.45, "unit": "kilogram"},  # Unprinted synthetic sum!
            }
        ],
    }

    a1_edits = apply_pass_a1_declared_totals(target, raw_text)
    assert len(a1_edits) == 1
    assert "netWeight" not in target["goodsItemDetails"][0]
    assert target["goodsItemDetails"][0]["grossWeight"]["value"] == 4500.0

    a2_edits, a2_flags = apply_pass_a2_printed_casing(target, pages)
    assert not a2_flags
    assert len(a2_edits) == 5
    assert target["transport"]["vesselName"] == "Hmm Algeciras"
    assert target["route"]["portOfLoading"]["name"] == "Mongla"
    assert target["route"]["portOfDischarge"]["name"] == "Kismayu"
    assert target["placeOfIssue"]["name"] == "Mongla"
    assert target["parties"]["deliveryAgent"]["contactDetails"]["contactName"] == (
        "Mr. Rashid Jama; Mr. Amina Warsame"
    )


def test_find_clean_seam_unlocks_one_yang_ming_and_tarros_while_staying_fail_closed() -> None:
    cfg = ZoneMixConfig()

    # 1. ONE layout: `TYPE OF MOVEMENT(IF MIXED, USE DESCRIPTION OF PACKAGES AND GOODS FIELD)`
    one_rec = {
        "target": {
            "parties": {
                "shipper": {"name": "SHANGHAI PARTS LTD"},
                "consignee": {"name": "CAIRO IMPORTS"},
            },
            "route": {
                "portOfLoading": {"name": "QINGDAO"},
                "portOfDischarge": {"name": "DAMIETTA"},
            },
            "transport": {"vesselName": "ZEPHYR LUMOS"},
            "goodsItemDetails": [{"description": "FRESH GARLIC"}],
        },
        "pages": [
            {
                "width": 1000.0,
                "height": 1400.0,
                "regions": [
                    _dummy_region(0, "SHANGHAI PARTS LTD", 0.08, 0.10),
                    _dummy_region(1, "CAIRO IMPORTS", 0.18, 0.20),
                    _dummy_region(2, "ZEPHYR LUMOS", 0.36, 0.37),
                    _dummy_region(3, "QINGDAO", 0.36, 0.37),
                    _dummy_region(
                        4,
                        "TYPE OF MOVEMENT(IF MIXED, USE DESCRIPTION OF PACKAGES AND GOODS FIELD)",
                        0.379,
                        0.388,
                    ),
                    _dummy_region(5, "DAMIETTA", 0.389, 0.398),
                    _dummy_region(6, "PARTICULARS DECLARED BY SHIPPER", 0.405, 0.414),
                    _dummy_region(7, "FRESH GARLIC", 0.48, 0.49),
                ],
            }
        ],
    }
    seam_one = find_clean_seam(one_rec, config=cfg)
    assert seam_one is not None and 0.398 <= seam_one <= 0.405

    # 2. Yang Ming layout: repeated vessel/POL in `LOADED ON M/V` below cargo_start_y
    ym_rec = copy.deepcopy(one_rec)
    ym_rec["pages"][0]["regions"].extend(
        [
            _dummy_region(8, "LOADED ON M/V : ZEPHYR LUMOS", 0.495, 0.505),
            _dummy_region(9, "AT: QINGDAO", 0.520, 0.530),
        ]
    )
    seam_ym = find_clean_seam(ym_rec, config=cfg)
    assert seam_ym is not None and 0.398 <= seam_ym <= 0.405

    # 3. Fail closed when a primary route port appears ONLY below cargo_start_y (inverted layout!)
    inv_rec = copy.deepcopy(one_rec)
    inv_rec["pages"][0]["regions"] = [
        r for r in inv_rec["pages"][0]["regions"] if r["text"] != "DAMIETTA"
    ] + [_dummy_region(10, "DAMIETTA", 0.50, 0.51)]
    assert find_clean_seam(inv_rec, config=cfg) is None


def test_carrier_tier_classification_and_balanced_selection() -> None:
    assert classify_carrier_tier(frozenset()) == ("NON_MAJOR_FWD", "forwarder_hbl")
    assert classify_carrier_tier(frozenset({"ONE"})) == ("ONE", "major_liner")
    assert classify_carrier_tier(frozenset({"CMA_CGM"})) == ("CMA_CGM", "major_liner")
    assert classify_carrier_tier(frozenset({"TARROS"})) == ("TARROS", "regional_liner")
    assert classify_carrier_tier(frozenset({"DHL"})) == ("DHL", "forwarder_hbl")

    def _entry(tid: str, brand: str, tier: str) -> DonorTemplateEntry:
        return DonorTemplateEntry(
            template_id=tid,
            source_kind="synthetic_template",
            records=({"documentId": tid},),
            seam_y=0.40,
            has_clean_quadrant=True,
            negotiability="non_negotiable",
            upper_corridor="egypt",
            lower_has_egypt=False,
            upper_brands=frozenset() if brand == "NON_MAJOR_FWD" else frozenset({brand}),
            lower_brands=frozenset(),
            right_brands=frozenset(),
            left_brands=frozenset(),
            upper_h=0.012,
            lower_h=0.012,
            right_h=0.012,
            upper_span_x=0.85,
            lower_span_x=0.85,
            upper_max_y=0.38,
            lower_span_y=0.45,
            container_bucket="1_ctr",
            page_bucket="1_page",
            tags=frozenset(),
            carrier_brand=brand,
            carrier_tier=tier,  # type: ignore[arg-type]
        )

    cands = [
        *[_entry(f"m_{i}", "MAERSK", "major_liner") for i in range(40)],
        *[_entry(f"c_{i}", "COSCO", "major_liner") for i in range(4)],
        *[_entry(f"f_{i}", "NON_MAJOR_FWD", "forwarder_hbl") for i in range(4)],
    ]
    fwd_only = _filter_by_carrier_tier(cands, "forwarder_hbl")
    assert all(e.carrier_tier == "forwarder_hbl" for e in fwd_only)

    # Tempered sqrt carrier balancing boosts COSCO from 4/44 (9.1%) to ~24% (2/(2+sqrt(40)) ≈ 24%)
    major_only = _filter_by_carrier_tier(cands, "major_liner")
    rng = random.Random(42)
    picks = [
        _choose_balanced_donor(major_only, rng, None, None, balance_carriers=True).carrier_brand
        for _ in range(1000)
    ]
    cosco_share = picks.count("COSCO") / len(picks)
    assert 0.18 <= cosco_share <= 0.30, f"unexpected COSCO share: {cosco_share:.3f}"


def test_pass_a1_preserves_newline_adjacent_decimals_and_word_integers() -> None:
    # Regression guard: adjacent OCR lines '146109.85\n296.770' must never fuse across '\n',
    # spelled-out counts ('FIFTY FOUR') stay preserved, and unprinted split quantities drop.
    raw = "TOTAL\n146109.85\n296.770\nTOTAL: FIFTY FOUR ROLL(S) ONLY\n36,777.780 KGS\n"
    tgt = {
        "goodsItemDetails": [
            {
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 54, "typeCategory": "PACKAGE_ROLL"},
                ],
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "MSCU1234561", "packageQuantity": 999},
                ],
                "grossWeight": {"unit": "kilogram", "value": 146109.85},
                "netWeight": {"unit": "kilogram", "value": 36777.78},
                "volume": {"unit": "cubic_metre", "value": 296.77},
            }
        ]
    }
    edits = apply_pass_a1_declared_totals(tgt, raw)
    goods = tgt["goodsItemDetails"][0]
    assert goods["numberAndTypeOfPackages"][0]["packageQuantity"] == 54
    assert goods["grossWeight"]["value"] == 146109.85
    assert goods["netWeight"]["value"] == 36777.78
    assert goods["volume"]["value"] == 296.77
    assert "packageQuantity" not in goods["splitGoodsPlacement"][0]
    assert len(edits) == 1 and edits[0]["path"].endswith("/splitGoodsPlacement/0/packageQuantity")


def test_pass_a3_catches_bare_waived_port_icd_and_invisible_origin_email() -> None:
    """Hardened Pass A3 must reject stripped PORT/ICD even with bare city in address, plus
    invisible goods.origin and contact email dropped by zone-mixing, while allowing captions."""

    raw = (
        "Al Farwaniyah, Kuwait\n"
        "PORT OF LOADING: ICD Wonsan\n"
        "PORT OF DISCHARGE: Kuwait PORT,Kuwait\n"
        "PORT AGENT: Kingston PORT AGENT:\n"
        "SHIPPER: ACME EXPORT LTD\n"
    )
    tgt_bad = {
        "route": {
            "placeOfReceipt": {"name": "Wonsan"},  # stripped ICD prefix!
            "portOfLoading": {"name": "Wonsan"},  # stripped ICD prefix!
            "portOfDischarge": {"name": "Kuwait"},  # stripped PORT despite bare city in address!
        },
        "parties": {
            "deliveryAgent": {
                "name": "KUWAIT AGENCIES",
                "contactDetails": {"emailAddresses": ["invisible@missing.example"]},
            }
        },
        "goodsItemDetails": [
            {
                "description": "STEEL COILS",
                "origin": {"name": "CHRISTMAS ISLAND", "identifier": "CIBAO"},
            }
        ],
    }
    v_bad = audit_target_label_truth(tgt_bad, raw_text=raw)
    assert v_bad.status == "REJECT"
    codes = {f.code for f in v_bad.reject_flags}
    assert {
        "stripped_port_suffix",
        "stripped_icd_prefix",
        "goods_origin_not_in_ocr",
        "contact_email_not_in_ocr",
    } <= codes

    # Keeping literal `ICD Wonsan` + `Kuwait PORT` and fixing invisible origin/email passes,
    # and `Kingston PORT AGENT:` must NOT trigger a false `stripped_port_suffix`!
    raw_ok = raw + "PORT OF DISCHARGE: Kingston\nORIGIN: ITALY (ITGOA)\nops@kuwait.example\n"
    tgt_ok = {
        "route": {
            "placeOfReceipt": {"name": "ICD Wonsan"},
            "portOfLoading": {"name": "ICD Wonsan"},
            "portOfDischarge": {"name": "Kuwait PORT"},
            "placeOfDelivery": {"name": "Kingston"},
        },
        "parties": {
            "deliveryAgent": {
                "name": "KUWAIT AGENCIES",
                "contactDetails": {"emailAddresses": ["ops@kuwait.example"]},
            }
        },
        "goodsItemDetails": [
            {
                "description": "STEEL COILS",
                "origin": {"name": "ITALY", "identifier": "ITGOA"},
            }
        ],
    }
    v_ok = audit_target_label_truth(tgt_ok, raw_text=raw_ok)
    assert v_ok.status == "AUTO_TRUST", v_ok.flags


def test_audit_catches_unlabeled_spatial_delivery_agent_box_without_column_fp() -> None:
    """Spatial unlabeled DA detector rejects populated DA boxes when GT omits deliveryAgent,
    ignores adjacent-column labeled parties, and allows bare placeOfIssue beside ICD route."""

    # 1. Poisoned zone-mix doc: DA box populated below header, yet GT omits parties.deliveryAgent
    poison_pages = [
        {
            "width": 1000.0,
            "height": 1400.0,
            "regions": [
                {"text": "Agent to contact at Destination", "box": [500, 350, 760, 368]},
                {"text": "Midway Freight & Shipping Agents", "box": [500, 380, 790, 398]},
                {"text": "Loro Mero Station Road", "box": [500, 405, 740, 422]},
                {"text": "Phone: +692 2 353213", "box": [500, 430, 700, 448]},
            ],
        }
    ]
    tgt_missing_da = {
        "parties": {
            "shipper": {"name": "Caribbean Edible Oils Srl"},
            "consignee": {"name": "Marshall Food Imports Corporation"},
        }
    }
    v_poison = audit_target_label_truth(tgt_missing_da, pages=poison_pages)
    assert v_poison.status == "REJECT"
    assert any(f.code == "unlabeled_delivery_agent_box" for f in v_poison.reject_flags)

    # 2. Clean two-column layout: empty right-column DESTINATION AGENT next to left-column Notify
    clean_pages = [
        {
            "width": 1000.0,
            "height": 1400.0,
            "regions": [
                {"text": "NOTIFY PARTY", "box": [40, 350, 220, 368]},
                {"text": "DESTINATION AGENT", "box": [520, 350, 680, 368]},
                {"text": "TANGUA COMPONENTES ELETRICOS LTDA", "box": [40, 380, 360, 398]},
                {"text": "ADDRESS: AVENIDA DAS INDUSTRIAS 4500", "box": [40, 405, 380, 422]},
                {"text": "LOADING PIER/TERMINAL", "box": [520, 520, 700, 538]},
            ],
        }
    ]
    tgt_clean = {
        "placeOfIssue": {"name": "HYDERABAD"},
        "route": {"placeOfReceipt": {"name": "ICD HYDERABAD"}},
        "parties": {
            "shipper": {"name": "TONGA PACIFIC SWITCHGEAR CO LTD"},
            "notifyParties": [
                {
                    "name": "TANGUA COMPONENTES ELETRICOS LTDA",
                    "addressLine": "AVENIDA DAS INDUSTRIAS 4500",
                }
            ],
        },
    }
    raw_clean = "ICD HYDERABAD\nHYDERABAD, 27-FEB-2025\n"
    v_clean = audit_target_label_truth(tgt_clean, raw_text=raw_clean, pages=clean_pages)
    assert v_clean.status == "AUTO_TRUST", v_clean.flags


def test_trust_gate_source_fidelity_hs_transport_dates_and_collisions() -> None:
    """Hardened trust gate accepts comma-separated HS lists & wrapped vessel boxes while
    fail-closed rejecting missing HS/vessel/voyage/dates and box-overlap collisions."""

    # 1. Valid comma-separated HS list + wrapped 2-line vessel box passes AUTO_TRUST
    wrapped_pages = [
        {
            "width": 1000.0,
            "height": 1400.0,
            "regions": [
                {"text": "GOOD", "box": [100, 300, 180, 318]},
                {"text": "PROSPECT", "box": [100, 322, 220, 340]},
                {"text": "VOY 124W", "box": [300, 300, 420, 318]},
                {"text": "HS CODE:7506.10-1089,8708.22-6210", "box": [100, 600, 480, 618]},
                {"text": "DATE OF ISSUE: 15-MAY-2025", "box": [100, 900, 380, 918]},
            ],
        }
    ]
    raw_ok = "GOOD\nOTHER COL\nPROSPECT\nVOY 124W\nHS CODE:7506.10-1089,8708.22-6210\n15-MAY-2025\n"
    tgt_ok = {
        "transport": {"vesselName": "GOOD PROSPECT", "voyageNumber": "124W"},
        "goodsItemDetails": [
            {"description": "METAL PARTS", "hsCodes": ["7506101089", "8708226210"]}
        ],
        "issueDate": "2025-05-15",
    }
    v_ok = audit_target_label_truth(tgt_ok, raw_text=raw_ok, pages=wrapped_pages)
    assert v_ok.status == "AUTO_TRUST", v_ok.flags

    # 2. Collided HS code (`1008211607Hehalf of`) and fused transport (`APL BOSTON395AL`) fail!
    raw_collided = (
        "APL BOSTON395AL 'AQABAH\n"
        "HS CODE:1008211607Hehalf of\n"
        "DATE OF ISSUE: 15-MAY-2025\n"
    )
    tgt_collided = {
        "transport": {"vesselName": "APL BOSTON", "voyageNumber": "395"},
        "goodsItemDetails": [{"description": "GRAIN", "hsCodes": ["1008211607"]}],
        "issueDate": "2025-05-15",
    }
    v_col = audit_target_label_truth(tgt_collided, raw_text=raw_collided)
    assert v_col.status == "REJECT"
    rcodes = {f.code for f in v_col.reject_flags}
    assert "hs_code_missing_or_collided_in_ocr" in rcodes
    assert "transport_missing_or_collided_in_ocr" in rcodes

    # 3. Missing date fails closed!
    tgt_bad_date = {
        "transport": {"vesselName": "MAERSK DENVER", "voyageNumber": "502W"},
        "issueDate": "2025-11-30",
    }
    v_date = audit_target_label_truth(
        tgt_bad_date, raw_text="VESSEL: MAERSK DENVER VOY 502W\nDATE: 15-MAY-2025\n"
    )
    assert v_date.status == "REJECT"
    assert any(f.code == "date_missing_ocr_witness" for f in v_date.reject_flags)


def test_audit_target_label_truth_require_grounded_countries() -> None:
    tgt = {
        "parties": {
            "shipper": {"name": "NORDIC EXPORT CO", "country": "GREENLAND"},
            "consignee": {"name": "ALEXANDRIA IMPORTS", "country": "EGYPT"},
        }
    }
    raw_exotic_dotted = "SHIPPER NORDIC EXPORT CO NUUK G.R.L.\nCONSIGNEE ALEXANDRIA IMPORTS EGYPT\n"
    # Disabled by default for backward compatibility
    v_off = audit_target_label_truth(tgt, raw_text=raw_exotic_dotted)
    assert v_off.status == "AUTO_TRUST", v_off.flags

    # Enabled: rejects ungrounded microstate dotted code `G.R.L.` -> `GREENLAND`
    v_on_fail = audit_target_label_truth(
        tgt, raw_text=raw_exotic_dotted, require_grounded_countries=True
    )
    assert v_on_fail.status == "REJECT"
    assert any(f.code == "ungrounded_target_country" for f in v_on_fail.reject_flags)

    # Verbatim printed country passes cleanly
    raw_verbatim = "SHIPPER NORDIC EXPORT CO NUUK GREENLAND\nCONSIGNEE ALEXANDRIA IMPORTS EGYPT\n"
    v_on_ok = audit_target_label_truth(
        tgt, raw_text=raw_verbatim, require_grounded_countries=True
    )
    assert v_on_ok.status == "AUTO_TRUST", v_on_ok.flags


def test_audit_target_label_truth_catches_ocr_corrupted_unlabeled_containers() -> None:
    # 1. OCR check-digit B->8 (`STVU 738291B` repairs to valid ISO-6346 `STVU7382918`) dropped
    raw_repaired = (
        "STVU 738291B/HC40\n"
        "WXYU 5263848/HC40\n"
        "02 X 40'HC FCL CONTRS SAID TO CONTAIN 5681 PACKAGES\n"
    )
    tgt_missing_one = {
        "containerInformation": [{"equipmentIdentifier": "WXYU5263848"}],
    }
    v_rep = audit_target_label_truth(tgt_missing_one, raw_text=raw_repaired)
    assert v_rep.status == "REJECT"
    assert any(f.code == "unlabeled_ocr_corrupted_container" for f in v_rep.reject_flags)

    # 2. OCR check-digit S->5 paired with `/HC40` equipment tag when GT dropped containerInformation
    raw_equip = "JMTU936128S/HC40\n01 X 40'HC FCL CONTR SAID TO CONTAIN 2971 PACKAGES\n"
    v_eq = audit_target_label_truth({}, raw_text=raw_equip)
    assert v_eq.status == "REJECT"
    assert any(f.code == "unlabeled_ocr_corrupted_container" for f in v_eq.reject_flags)

    # 3. Clean labeled container passes (and valid split-B/L prose remark does NOT false-positive)
    raw_clean = (
        "STVU 7382918/HC40\n"
        "WXYU 5263848/HC40\n"
        "02 X 40'HC FCL CONTRS SAID TO CONTAIN 5681 PACKAGES\n"
    )
    tgt_labeled = {
        "containerInformation": [
            {"equipmentIdentifier": "STVU7382918"},
            {"equipmentIdentifier": "WXYU5263848"},
        ]
    }
    v_ok = audit_target_label_truth(tgt_labeled, raw_text=raw_clean)
    assert v_ok.status == "AUTO_TRUST", v_ok.flags

    # Also verify our new flag does not double-fire when GT already repaired `STVU738291B->8`.
    v_rep_labeled = audit_target_label_truth(tgt_labeled, raw_text=raw_repaired)
    assert not any(
        f.code == "unlabeled_ocr_corrupted_container" for f in v_rep_labeled.reject_flags
    )

    raw_split_remark = (
        "ESDU6381740 HC40\n"
        "We received booking of 2X40HC containers (ESDU9274160 & ESDU6381740) on vessel YOKOHAMA\n"
    )
    v_split = audit_target_label_truth(
        {"containerInformation": [{"equipmentIdentifier": "ESDU6381740"}]},
        raw_text=raw_split_remark,
    )
    assert v_split.status == "AUTO_TRUST", v_split.flags
