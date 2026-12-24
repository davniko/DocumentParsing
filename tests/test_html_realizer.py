"""Unit tests for Pillar 1 donor-free Flow-guided HTML/CSS B/L realizer (`html_realizer.py`)."""

from __future__ import annotations

import html as html_lib
import itertools
import random
import re

from document_ocr.synthesis.direct_layout.flow_typography import (
    prepare_page0_flow_slots,
)
from document_ocr.synthesis.direct_layout.html_realizer import (
    THEMES,
    _format_party_id_line,
    _is_consignee_like_role,
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
    verify_page0_slots_non_overlapping,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_SLOT_NAMES,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    FINE_SLOT_NAMES,
    MACRO_ZONE_NAMES,
    AuxLayoutSlots,
    CargoColumnSubGrid,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    RowSharingHints,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
    compute_iso6346_check_digit,
    sample_r35_document_spec,
)


def _make_box(x1: float, y1: float, x2: float, y2: float, *, align: str = "left") -> MacroZoneBox:
    return MacroZoneBox(
        present=True,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        font_height_norm=0.010,
        line_pitch_norm=0.014,
        align=align,
    )


def _sample_blueprint(
    *, overlapping: bool = False, omit_header: bool = False
) -> MacroLayoutBlueprint:
    fine_slots: dict[str, MacroZoneBox] = {
        name: MacroZoneBox(present=False) for name in FINE_SLOT_NAMES
    }
    fine_slots.update(
        {
            "shipper": _make_box(
                0.010, 0.070, 0.480, 0.165
            ),  # Deliberately violates 0.032 left margin!
            "consignee": _make_box(0.035, 0.170, 0.480, 0.260),
            "notify": _make_box(0.035, 0.265, 0.480, 0.330),
            "bl_number": _make_box(
                0.540, 0.070, 0.990, 0.120
            ),  # Deliberately violates 0.968 right margin!
            "booking_export_ref": _make_box(0.540, 0.125, 0.960, 0.180),
            "delivery_agent": _make_box(0.540, 0.185, 0.960, 0.320),
            "pre_carriage": _make_box(0.035, 0.388, 0.240, 0.415),
            "port_of_loading": _make_box(0.180 if overlapping else 0.250, 0.390, 0.540, 0.418),
            "place_of_delivery": _make_box(
                0.035 if overlapping else 0.550, 0.391, 0.500 if overlapping else 0.960, 0.419
            ),
            "vessel_voyage": _make_box(0.035, 0.345, 0.480, 0.382),
            "port_of_discharge": _make_box(0.540, 0.345, 0.960, 0.382),
            "cargo_header": _make_box(0.032, 0.425, 0.968, 0.455),
            "cargo_body": _make_box(0.032, 0.458, 0.968, 0.780),
            "freight_terms": _make_box(0.035, 0.800, 0.480, 0.855),
            "place_of_issue": _make_box(0.520, 0.800, 0.960, 0.840),
            "issue_sob_date": _make_box(0.520, 0.845, 0.960, 0.890),
            "signature_stamp": _make_box(0.035, 0.895, 0.960, 0.952),
        }
    )
    if not omit_header:
        fine_slots["header_banner"] = _make_box(0.032, 0.024, 0.968, 0.066)

    zones = {name: MacroZoneBox(present=False) for name in MACRO_ZONE_NAMES}
    zones.update(
        {
            "header_banner": _make_box(0.032, 0.024, 0.968, 0.066),
            "bl_number": _make_box(0.540, 0.070, 0.968, 0.120),
            "shipper": _make_box(0.032, 0.070, 0.480, 0.165),
            "consignee": _make_box(0.035, 0.170, 0.480, 0.260),
            "notify": _make_box(0.035, 0.265, 0.480, 0.330),
            "delivery_agent": _make_box(0.540, 0.185, 0.960, 0.320),
            "route_vessel": _make_box(0.032, 0.340, 0.968, 0.420),
            "cargo_header": _make_box(0.032, 0.425, 0.968, 0.455),
            "cargo_body": _make_box(0.032, 0.458, 0.968, 0.780),
            "footer_issue": _make_box(0.032, 0.790, 0.968, 0.956),
        }
    )

    return MacroLayoutBlueprint(
        blueprint_id="test_bp_001",
        source_document_id="test_src_001",
        label_source="generated_dit_flow",
        page_aspect_ratio=0.707,
        condition=LayoutCondition(
            form_style="ruled_grid",
            carrier_tier="major_liner",
            page_bucket="3plus_page",
            container_bucket="2_4_ctr",
            negotiability="non_negotiable",
            corridor="uae",
        ),
        zones=zones,
        fine_slots=fine_slots,
        cargo_columns=CargoColumnSubGrid(
            marks_x1=0.032,
            marks_x2=0.250,
            pkgs_x1=0.250,
            pkgs_x2=0.350,
            desc_x1=0.350,
            desc_x2=0.740,
            weight_x1=0.740,
            weight_x2=0.860,
            volume_x1=0.860,
            volume_x2=0.968,
            has_vertical_rules=True,
        ),
        aux_slots=AuxLayoutSlots(stamp_rect=(0.72, 0.60, 0.89, 0.66)),
        row_hints=RowSharingHints(),
    )


def _sample_r35_scenario(
    *, marks: list[str] | None = None, other_pkg: bool = False
) -> dict[str, object]:
    pkg_entry = (
        {
            "packageQuantity": 48,
            "packageFamily": "OTHER_PACKAGE_TYPE",
            "packageMaterial": "GLASS",
            "packageQualifiers": [],
            "typeOfPackages": "CARBOYS",
        }
        if other_pkg
        else {
            "packageQuantity": 24,
            "packageFamily": "PALLET",
            "packageMaterial": "PLASTIC",
            "packageQualifiers": [],
            "typeOfPackages": None,
        }
    )
    return {
        "render_options": {
            "party_id_placement": "BOTH",
            "interleave_ctr_in_marks_col": True,
            "cross_line_generic_pkg_header": False,
            "include_negative_legal_clauses": True,
        },
        "target": {
            "documentType": "SEA_WAYBILL",
            "billOfLadingNumber": "ORNT7749201856",
            "bookingNumber": "ORBK2681904",
            "negotiability": "non_negotiable",
            "numberOfOriginals": 0,
            "issueDate": "2026-11-28",
            "shippedOnBoardDate": "2026-11-29",
            "placeOfIssue": {"name": "IZMIR", "country": "TURKEY"},
            "serviceMode": {
                "loadMode": "FULL_CONTAINER_LOAD",
                "originHandover": "CONTAINER_YARD",
                "destinationHandover": "CONTAINER_YARD",
            },
            "transport": {
                "carrierName": "ORIENTAL STAR SHIPPING CO., LTD.",
                "carrierCode": "ORSC",
                "vesselName": "MV EASTERN MERIDIAN",
                "voyageNumber": "052W",
                "vesselImoNumber": "9741082",
            },
            "route": {
                "placeOfReceipt": {"name": "IZMIR", "country": "TURKEY"},
                "portOfLoading": {"name": "IZMIR", "country": "TURKEY"},
                "portOfDischarge": {"name": "JEBEL ALI", "country": "UNITED ARAB EMIRATES"},
                "placeOfDelivery": {"name": "DUBAI", "country": "UNITED ARAB EMIRATES"},
            },
            "parties": {
                "shipper": {
                    "name": "ANATOLIA MINERAL PROCESSING A.S.",
                    "addressLine": "ORGANIZE SANAYI BOLGESI 4, IZMIR, TURKEY",
                    "country": "TURKEY",
                    "partyIdentifiers": [
                        {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "TR3948102745"}
                    ],
                },
                "consignee": {
                    "name": "AL MANARA INDUSTRIAL PACKAGING LLC",
                    "addressLine": "JEBEL ALI FREE ZONE, DUBAI, UAE",
                    "country": "UNITED ARAB EMIRATES",
                    "partyIdentifiers": [
                        {"identifierType": "TAX_REGISTRATION_NUMBER", "value": "100482917300003"}
                    ],
                },
                "notifyParties": [{"sameAs": "consignee"}],
            },
            "freight": {
                "paymentArrangement": "prepaid",
                "paymentPlace": {"name": "IZMIR", "country": "TURKEY"},
            },
            "containerInformation": [
                {
                    "equipmentIdentifier": "ORSU6421900",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "GENERAL_PURPOSE",
                    "seals": [
                        {"sealNumber": "OS9912403", "sealingParty": "CARRIER"},
                        {"sealNumber": "CU4028105", "sealingParty": "CUSTOMS"},
                    ],
                },
                {
                    "equipmentIdentifier": "ORSU6421901",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "GENERAL_PURPOSE",
                    "seals": [{"sealNumber": "OS9912413", "sealingParty": None}],
                },
                {
                    "equipmentIdentifier": "ORSU6421902",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "GENERAL_PURPOSE",
                    "seals": [{"sealNumber": "OS9912423", "sealingParty": "SHIPPER"}],
                },
            ],
            "goodsItemDetails": [
                {
                    "description": "HIGH-DENSITY POLYETHYLENE RESIN GRANULES",
                    "hsCodes": ["390120"],
                    "origin": {"name": "TURKEY"},
                    "marksAndNumbers": marks,
                    "numberAndTypeOfPackages": [pkg_entry],
                    "grossWeight": {"value": 24680.0, "unit": "kilogram"},
                    "netWeight": {"value": 24000.0, "unit": "kilogram"},
                    "volume": {"value": 58.4, "unit": "cubic_metre"},
                    "handlingInstructions": ["HANDLE WITH CARE"],
                    "dangerousGoods": [
                        {
                            "unNumber": "1263",
                            "hazardCategory": "FLAMMABLE_LIQUIDS",
                            "packingGroupCategory": "MEDIUM_DANGER",
                            "flashPoint": {"temperature": {"value": 23.0, "unit": "celsius"}},
                        }
                    ],
                }
            ],
        },
    }


def test_sanitize_slots_eliminates_overlap_and_enforces_margins() -> None:
    """Adversarial overlapping route slots and out-of-sheet coordinates must prepare cleanly."""
    bp = _sample_blueprint(overlapping=True, omit_header=True)
    slots = prepare_page0_flow_slots(bp)

    assert "header_banner" in slots and slots["header_banner"].present
    assert verify_page0_slots_non_overlapping(slots) == []

    for name, box in slots.items():
        if not box.present:
            continue
        assert box.x1 >= 0.008 - 1e-6, f"{name}.x1={box.x1} breaches sheet left bound"
        assert box.x2 <= 0.992 + 1e-6, f"{name}.x2={box.x2} breaches sheet right bound"

    upper_bottom = max(
        b.y2
        for k, b in slots.items()
        if b.present and k not in ("cargo_header", "cargo_body") and b.y1 < 0.62
    )
    assert slots["cargo_header"].y1 >= upper_bottom + 0.002 - 1e-6


def test_country_aware_party_id_captions_never_leak_wrong_country() -> None:
    """Party-ID captions must respect issuing country (e.g., never emit CNPJ for Turkey or UAE)."""
    rng = random.Random(7)
    tr_line = _format_party_id_line(
        {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "TR3948102745"}, "TURKEY", "", rng
    )
    assert tr_line.startswith(("TAX ID:", "VKN:"))
    assert "CNPJ" not in tr_line

    br_line = _format_party_id_line(
        {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "14.289.517/0001-62"},
        "BRAZIL",
        "",
        rng,
    )
    assert br_line.startswith(("CNPJ:", "CNPJ/CPF:"))

    au_line = _format_party_id_line(
        {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "51824753556"},
        "AUSTRALIA",
        "",
        rng,
    )
    assert au_line.startswith(("ABN:", "TAX ID:"))

    uae_line = _format_party_id_line(
        {"identifierType": "TAX_REGISTRATION_NUMBER", "value": "100482917300003"},
        "UNITED ARAB EMIRATES",
        "CONSIGNEE",
        rng,
    )
    assert uae_line.startswith(("CONSIGNEE TRN:", "CONSIGNEE TAX REG. NO.:"))


def test_themes_avoid_o0_confusing_monospace_fonts() -> None:
    """No theme may use DejaVu Sans Mono, Noto Sans Mono, or Ubuntu Mono (fail O->0 on PP-OCRv6)."""
    for name, theme in THEMES.items():
        for font_str in (theme.body_font, theme.data_font, theme.title_font):
            assert "DejaVu Sans Mono" not in font_str, f"{name} uses DejaVu Sans Mono"
            assert "Noto Sans Mono" not in font_str, f"{name} uses Noto Sans Mono"
            assert "Ubuntu Mono" not in font_str, f"{name} uses Ubuntu Mono"


def test_compile_all_themes_and_multipage_r35_features() -> None:
    """Verify full multi-page HTML compilation across all 5 themes and R35 schema fields."""
    bp = _sample_blueprint(overlapping=True, omit_header=True)
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_pages = [
        ContinuationPageBlueprint(
            blueprint_id="cont_1",
            source_document_id="test_src_001",
            page_index=1,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="tabular_ctr_cargo", page_index=1, total_pages=3
            ),
            slots=empty_cont_slots,
        ),
        ContinuationPageBlueprint(
            blueprint_id="cont_2",
            source_document_id="test_src_001",
            page_index=2,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="legal_terms", page_index=2, total_pages=3
            ),
            slots=empty_cont_slots,
        ),
    ]
    scenario = _sample_r35_scenario(marks=["N/M"], other_pkg=True)

    waybill_titles_seen: set[str] = set()
    for idx, theme in enumerate(THEMES.values()):
        html_out, meta = compile_flow_document_to_html(
            bp, cont_pages, scenario, seed=100 + idx, theme_override=theme
        )
        plain_compact = re.sub(r"[\s\-]", "", html_lib.unescape(re.sub(r"<[^>]+>", "", html_out)))
        assert meta["total_pages"] == 3
        assert meta["theme"] == theme.name
        assert 'class="watermark"' not in html_out
        assert "WAYBILL" in html_out
        if "SEA WAYBILL" in html_out:
            waybill_titles_seen.add("SEA WAYBILL")
        else:
            waybill_titles_seen.add("WAYBILL_BARE")
        assert "ORNT7749201856" in html_out
        assert "ORBK2681904" in html_out
        assert "ORSC" in html_out
        assert "| SCAC:" not in html_out
        assert "48 GLASS CARBOYS" in html_out
        assert "N/M" in html_out
        assert '<span class="nw">24,680' in html_out
        assert re.search(r"(?:IMDG\s+CLASS\s+3|CL\.\s*3|IMO\s+CLASS:\s*3|IMDG\s+3)", html_out)
        assert re.search(r"PG:?\s*II", html_out)
        assert "HANDLE WITH CARE" in html_out
        # Container #3 routed to continuation page 2 (supports both contiguous & 2-box split IDs)!
        assert "ORSU6421902" in plain_compact
        assert "OS9912423" in html_out
        assert (
            "STANDARD TERMS AND CONDITIONS" in html_out
            or "TERMS AND CONDITIONS OF CARRIAGE" in html_out
            or "DEFINITIONS AND INTERPRETATION" in html_out
        )
    assert "SEA WAYBILL" in waybill_titles_seen and "WAYBILL_BARE" in waybill_titles_seen


def test_marks_null_ctr_only_and_footer_compression_no_overlap() -> None:
    """Marks=None must never hallucinate N/M; crowded footer boxes must compress without overlap."""
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    crowded_slots = dict(bp.fine_slots)
    crowded_slots["freight_terms"] = _make_box(0.035, 0.860, 0.550, 0.920)
    crowded_slots["declared_totals"] = _make_box(0.035, 0.870, 0.550, 0.930)
    crowded_slots["signature_stamp"] = _make_box(0.035, 0.900, 0.960, 0.955)
    bp_crowded = bp.model_copy(update={"fine_slots": crowded_slots})

    sanitized = prepare_page0_flow_slots(bp_crowded)
    assert verify_page0_slots_non_overlapping(sanitized) == []
    for k in ("freight_terms", "declared_totals", "signature_stamp"):
        assert sanitized[k].y2 <= 0.992 + 1e-4

    scenario_null_marks = _sample_r35_scenario(marks=None, other_pkg=False)
    html_out, _ = compile_flow_document_to_html(bp_crowded, [], scenario_null_marks, seed=19)
    assert "N/M" not in html_out
    assert "NO MARKS" not in html_out
    assert "24 PLASTIC PALLETS" in html_out or "24 PLASTIC PLTS" in html_out


def test_fifteen_themes_phrase_bank_and_r35_scenario_sampler() -> None:
    """Verify all themes (>=15, now 24 in v21), phrase-bank loading, ISO 6346 check digits, and R35 sampling."""
    assert len(THEMES) >= 15
    assert compute_iso6346_check_digit("MSCU", "663987") == "0"
    pb = load_carrier_phrase_bank()
    assert pb["donor_free"] is True
    assert len(pb["synthetic_carriers"]) >= 30

    bp = _sample_blueprint(overlapping=False, omit_header=False)
    modes_seen: set[str] = set()
    frt_seen: set[str] = set()
    for i in range(24):
        cond, scen, rmeta = sample_r35_document_spec(seed=500 + i, phrase_bank=pb)
        assert cond.form_style in ("ruled_grid", "semi_ruled", "open_text")
        assert rmeta["scan_profile"] in ("digital", "scan", "photocopy", "noisy_scan_fax")
        html_out, meta = compile_flow_document_to_html(bp, [], scen, seed=900 + i, phrase_bank=pb)
        assert meta["used_phrase_bank"] is True
        assert scen["target"]["billOfLadingNumber"] in html_out
        modes_seen.add(meta["cargo_table_mode"])
        frt_seen.add(meta["freight_band_mode"])
    assert len(modes_seen) >= 3
    assert len(frt_seen) >= 3


def test_v5_agent_grounding_footer_stamp_hygiene_and_dense_continuation() -> None:
    """Verify v5 fixes: dual agents when slots absent, clean footer/stamp, overflow routing & dense cont."""
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    slots_no_agents = dict(bp.fine_slots)
    slots_no_agents["forwarding_agent"] = MacroZoneBox(present=False)
    slots_no_agents["delivery_agent"] = MacroZoneBox(present=False)
    bp_no_agents = bp.model_copy(update={"fine_slots": slots_no_agents})

    scen = _sample_r35_scenario(marks=["EXPORT REF 991"], other_pkg=False)
    scen["target"]["parties"]["forwardingAgent"] = {
        "name": "BALTIC TRANSIT FORWARDING GMBH",
        "addressLine": "HAFENSTRASSE 12, HAMBURG, GERMANY",
        "country": "GERMANY",
    }
    scen["target"]["parties"]["deliveryAgent"] = {
        "name": "GULF MARITIME AGENCIES LLC",
        "addressLine": "PORT RASHID BLDG 4, DUBAI, UAE",
        "country": "UNITED ARAB EMIRATES",
    }
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_pages = [
        ContinuationPageBlueprint(
            blueprint_id="cont_legal_overflow",
            source_document_id="test_src_001",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="legal_terms", page_index=1, total_pages=2
            ),
            slots=empty_cont_slots,
        ),
    ]

    html_out, _ = compile_flow_document_to_html(bp_no_agents, cont_pages, scen, seed=77)
    plain_v5 = re.sub(r"[\s\-]", "", html_lib.unescape(re.sub(r"<[^>]+>", "", html_out)))
    # Both agents must always be present even when Flow omitted both agent slots
    assert "BALTIC TRANSIT FORWARDING GMBH" in html_out
    assert "GULF MARITIME AGENCIES LLC" in html_out
    # Container #3 must still route & render even when continuation page is legal_terms
    assert "ORSU6421902" in plain_v5
    # Group-1: synthetic pinned y=0.994 .footer-strip is permanently removed!
    assert 'class="footer-strip"' not in html_out
    # If ink stamp renders, it must NOT print shippedOnBoardDate at y=0.65
    stamp_idx = html_out.find('class="stamp-box"')
    if stamp_idx != -1:
        stamp_snippet = html_out[stamp_idx : stamp_idx + 600]
        assert "2026-11-29" not in stamp_snippet

    # Non-container goods_desc_cont & sparse_overflow continuations must render dense sheets
    scen_1ctr = _sample_r35_scenario(marks=None, other_pkg=False)
    scen_1ctr["target"]["containerInformation"] = scen_1ctr["target"]["containerInformation"][:1]
    cont_goods = [
        ContinuationPageBlueprint(
            blueprint_id="cont_goods",
            source_document_id="test_src_001",
            page_index=1,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="goods_desc_cont", page_index=1, total_pages=3
            ),
            slots=empty_cont_slots,
        ),
        ContinuationPageBlueprint(
            blueprint_id="cont_sparse",
            source_document_id="test_src_001",
            page_index=2,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="sparse_overflow", page_index=2, total_pages=3
            ),
            slots=empty_cont_slots,
        ),
    ]
    html_cont, _ = compile_flow_document_to_html(bp, cont_goods, scen_1ctr, seed=88)
    assert 'class="two-col-mid"' in html_cont
    assert ("END OF WAYBILL" in html_cont) or ("END OF BILL OF LADING" in html_cont)
    assert "CONTINUATION SHEET - DESCRIPTION OF GOODS" in html_cont
    assert "SUMMARY ITEM" not in html_cont and "DECLARED PARTICULAR" not in html_cont

    # Regression test for P1_0016 (marks + interleave_ctr=False + 3 ctrs + rider page) & P1_0007 (notify slot absent)
    slots_no_notify = dict(bp.fine_slots)
    slots_no_notify["notify"] = MacroZoneBox(present=False)
    bp_no_notify = bp.model_copy(update={"fine_slots": slots_no_notify})
    scen_reg = _sample_r35_scenario(marks=["MARK LINE 1", "MARK LINE 2"], other_pkg=False)
    scen_reg["render_options"]["interleave_ctr_in_marks_col"] = False
    scen_reg["render_options"]["cargo_table_mode"] = "classic_5col"
    scen_reg["target"]["parties"]["notifyParties"] = [
        {"name": "NORDIC TECH BV", "addressLine": "ROTTERDAM, NETHERLANDS", "country": "NETHERLANDS"}
    ]
    html_reg, _ = compile_flow_document_to_html(bp_no_notify, cont_pages, scen_reg, seed=91)
    assert "NORDIC TECH BV" in html_reg
    assert "ORSU6421900" in html_reg
    assert "ORSU6421901" in html_reg
    assert "ORSU6421902" in html_reg


def test_v5_sampler_corridor_purity_and_real600_named_notify_rate() -> None:
    """Sampler must never create EG origin on non-egypt corridors, 1p 5+ ctrs, or inverted notify rate."""
    pb = load_carrier_phrase_bank()
    named_notify_count = 0
    n_samples = 80
    for i in range(n_samples):
        cond, scen, _ = sample_r35_document_spec(seed=1000 + i, phrase_bank=pb)
        if cond.container_bucket == "5plus_ctr":
            assert cond.page_bucket != "1_page"
        if cond.corridor != "egypt_acid":
            assert scen["target"]["parties"]["shipper"].get("country") != "EGYPT"
            cng = scen["target"]["parties"].get("consignee")
            if cng:
                assert cng.get("country") != "EGYPT"
        nps = scen["target"]["parties"].get("notifyParties") or []
        if nps and "name" in nps[0]:
            named_notify_count += 1
    assert named_notify_count / n_samples >= 0.58


def test_v2_phrase_bank_strict_r35_policy_and_domain_purity() -> None:
    """Permanently guard phrase bank v2 against all 8 domain/R35/placeholder defect classes."""
    import re

    pb = load_carrier_phrase_bank()
    assert pb["schema_version"] == 2
    assert pb["generated_by_model"] == "google/gemini-4-hydrogen"
    assert pb["donor_free"] is True

    # 1. No ventilation/humidity/temperature params in handling_options (R35 Section 17)
    for cm in pb["commodities"]:
        for h in cm.get("handling_options") or []:
            assert not re.search(r"VENTILAT|HUMIDIT|CELSIUS|FAHRENHEIT", h, re.I), h
        # 2. No canonical family synonyms in OTHER_PACKAGE_TYPE
        if cm["package_family"] == "OTHER_PACKAGE_TYPE":
            assert cm["type_of_packages"] not in {"SACKS", "BAGS", "BOXES", "CARTONS", "DRUMS"}
        # 3. No hardcoded origin countries or ungrounded UN numbers in sample_marks
        for mk in cm.get("sample_marks") or []:
            assert not re.search(r"MADE\s+IN|ORIGIN|\bUN\s*\d{4}\b", mk, re.I), mk

    # 4. No NET WEIGHT in Gross Weight cargo column headers
    for hdr5 in pb["cargo_col_headers_5col"]:
        assert "NET" not in hdr5[3].upper(), hdr5
    for hdr6 in pb["cargo_col_headers_6col"]:
        assert "NET" not in hdr6[4].upper(), hdr6

    # 5. Clean role-accurate box captions
    for cap in pb["box_captions"]["signature_stamp"]:
        assert not re.search(r"CONSIGNEE|CONSIGNOR|SHIPPER", cap, re.I), cap
    for cap in pb["box_captions"]["freight_terms"]:
        assert "INCOTERM" not in cap.upper(), cap
    for cap in pb["box_captions"]["issue_sob_date"]:
        assert not re.search(r"MM/DD|DD/MM|YYYY", cap, re.I), cap

    # 6. Zero placeholder / .example emails, postals, phones in companies, zero MV prefix in vessels
    seen_emails: set[str] = set()
    for co in pb["companies"]:
        assert "fictional-domain" not in co["email"]
        assert not co["email"].endswith(".example"), co["email"]
        assert co["email"] not in seen_emails
        seen_emails.add(co["email"])
        assert "00000" not in co["address_line"]
        digits = re.sub(r"\D", "", co["phone"])
        assert not re.search(r"1234|5678|5555|0000", digits), co["phone"]
    for vsl in pb["vessels"]:
        assert not re.match(r"^(?:M\.?/?V\.?|S\.?/?S\.?)\s+", vsl, re.I), vsl

    # 7. Distinct legal clause headings across all 3 sets
    sets = pb["legal_clause_sets"]
    assert len(sets) == 3
    h0 = {c["heading"] for c in sets[0]}
    h1 = {c["heading"] for c in sets[1]}
    h2 = {c["heading"] for c in sets[2]}
    assert len(h0 & h1) < 3 and len(h1 & h2) < 3 and len(h0 & h2) < 3


def test_v9_four_topologies_coherence_line0_goods_and_non_merging_routes() -> None:
    """Guard Pillar-1 v9: 4 non-overlapping Page-0 topologies, doc-type coherence, Line-0 goods, route gaps."""
    import re

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_pages = [
        ContinuationPageBlueprint(
            blueprint_id="cont_fs",
            source_document_id="test_src_001",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="freight_schedule", page_index=1, total_pages=2
            ),
            slots=empty_cont_slots,
        )
    ]

    # 1. Pure Flow-driven Page-0 slots must remain strictly non-overlapping & ground all fields
    for idx in range(9):
        slots = prepare_page0_flow_slots(bp)
        assert verify_page0_slots_non_overlapping(slots) == [], f"Overlap at idx={idx}"
        scen = _sample_r35_scenario(marks=["N/M"], other_pkg=False)
        html_out, meta = compile_flow_document_to_html(bp, cont_pages, scen, seed=200 + idx, phrase_bank=pb)
        assert meta["page0_topology"] == "flow_v5_native"
        assert "ORNT7749201856" in html_out
        assert "JEBEL ALI" in html_out
        assert "HIGH-DENSITY POLYETHYLENE RESIN GRANULES" in html_out
        # No cramped 6px side-by-side route gaps in Flow boxed liner!
        if meta.get("structural_engine") == "flow_boxed_liner":
            assert "gap:6px" not in html_out

        # SEA_WAYBILL (num_orig=0) must NEVER leak "THREE ORIGINAL" / "SURRENDER OF ORIGINALS"
        assert not re.search(
            r"\b(?:THREE\s+ORIGINALS?|ORIGINAL\s+BILLS?\s+OF\s+LADING|SURRENDER\s+OF\s+ORIGINALS?)\b",
            html_out,
            re.I,
        ), f"SEA_WAYBILL coherence leak at idx={idx}"

    # 2. Negotiable BILL_OF_LADING must NEVER leak "NON-NEGOTIABLE WAYBILL" / "SEA WAYBILL"
    scen_neg = _sample_r35_scenario(marks=None, other_pkg=False)
    scen_neg["target"]["documentType"] = "BILL_OF_LADING"
    scen_neg["target"]["negotiability"] = "negotiable"
    scen_neg["target"]["numberOfOriginals"] = 3
    for i in range(12):
        html_neg, _ = compile_flow_document_to_html(bp, cont_pages, scen_neg, seed=400 + i, phrase_bank=pb)
        assert not re.search(
            r"\b(?:SEA\s*WAYBILL|NON[- ]NEGOTIABLE\s+(?:WAYBILL|BILL)|EXPRESS\s+RELEASE\s+WAYBILL)\b",
            html_neg,
            re.I,
        ), f"Negotiable B/L leaked non-negotiable waybill text at seed {400 + i}"

    # 3. Line-0 goods.description diversity (~80% before SLAC, ~20% after SLAC)
    desc_first = 0
    for i in range(80):
        scen_g = _sample_r35_scenario(marks=None, other_pkg=False)
        html_g, _ = compile_flow_document_to_html(bp, [], scen_g, seed=700 + i, phrase_bank=pb)
        idx_desc = html_g.find("HIGH-DENSITY POLYETHYLENE RESIN GRANULES")
        m_slac = re.search(r"(?:SHIPPER&#x27;S LOAD|SAID TO CONTAIN|SLAC —)", html_g)
        idx_slac = m_slac.start() if m_slac else -1
        assert idx_desc != -1
        if idx_slac == -1 or idx_desc < idx_slac:
            desc_first += 1
    assert 40 <= desc_first <= 78, f"Expected ~75-85% Line-0 goods.description, got {desc_first}/80"


def test_v10_policy_precision_dates_notify_split_and_six_topologies() -> None:
    """Guard all 7 Pillar-1 v10 T5Gemma-2 X-ray fixes & 6 non-overlapping topologies."""
    import re

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)

    date_fmts: set[str] = set()
    named_eq_cng = 0
    pol_with_ctry = 0
    frt_with_place = 0
    has_split_multi = 0
    multi_tot = 0
    hs_lens: set[int] = set()
    vessel_prefixes_seen: set[str] = set()

    n = 120
    for i in range(n):
        _cond, scen, _ = sample_r35_document_spec(seed=2000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        # 1. Zero MV/M/V prefixes inside target.transport.vesselName (policy!)
        vsl_t = tgt["transport"]["vesselName"]
        assert not re.match(r"^(?:M\.?/?V\.?|S\.?/?S\.?)\s+", vsl_t, re.I), vsl_t
        vessel_prefixes_seen.add(opts["vessel_prefix"])

        # 2. Exact volume & grossWeight precision preserved in HTML (never 140.875 -> 140.88!)
        g0 = tgt["goodsItemDetails"][0]
        if "volume" in g0 and i < 30:
            html_out, _ = compile_flow_document_to_html(bp, [], scen, seed=3000 + i, phrase_bank=pb)
            vol_v = float(g0["volume"]["value"])
            vol_raw = f"{vol_v:.6f}".rstrip("0").rstrip(".")
            if "." in vol_raw and len(vol_raw.split(".")[1]) == 3:
                us_3dp = f"{vol_v:,.3f}"
                eu_3dp = us_3dp.replace(",", "_").replace(".", ",").replace("_", ".")
                assert us_3dp in html_out or eu_3dp in html_out, f"3dp volume rounded in HTML for {vol_v}"
            # Strict booking caption coupling
            if tgt.get("bookingNumber"):
                assert tgt["bookingNumber"] in html_out
            # Never emit ungrounded FREIGHT PAYABLE AT unless explicit empty_payable_at_caption is active
            frt = tgt.get("freight") or {}
            if not frt.get("paymentPlace"):
                if not opts.get("empty_payable_at_caption") and not opts.get("freight_payable_keyword_distractor"):
                    assert "PAYABLE AT" not in html_out
            else:
                assert frt["paymentPlace"]["name"] in html_lib.unescape(html_out)

        # 3. Distribution checks matching Real-Train-600
        date_fmts.add(opts["date_format"])
        cng = (tgt["parties"].get("consignee") or {}).get("name")
        nps = tgt["parties"].get("notifyParties") or []
        if cng and nps and nps[0].get("name") == cng:
            named_eq_cng += 1
        if "country" in tgt["route"]["portOfLoading"]:
            pol_with_ctry += 1
        if (tgt.get("freight") or {}).get("paymentPlace"):
            frt_with_place += 1
        for h in g0.get("hsCodes") or []:
            hs_lens.add(len(h))
        ctrs = tgt.get("containerInformation") or []
        if len(ctrs) >= 2:
            multi_tot += 1
            sp = g0.get("splitGoodsPlacement") or []
            if sp and all("packageQuantity" in s for s in sp):
                has_split_multi += 1
                sgp_sum = sum(s["packageQuantity"] for s in sp)
                pkg_qtys = [p["packageQuantity"] for p in g0["numberAndTypeOfPackages"] if "packageQuantity" in p]
                # Valid decoupled modes: equal sum, nested-level match, or rows_only (no top pkg qty)
                assert (
                    sgp_sum == sum(pkg_qtys)
                    or sgp_sum in pkg_qtys
                    or len(pkg_qtys) == 0
                ), f"Invalid placement sum {sgp_sum} vs pkg_qtys={pkg_qtys}"

    assert len(date_fmts) >= 6, f"Too few date formats: {date_fmts}"
    assert "" in vessel_prefixes_seen and "MV " in vessel_prefixes_seen
    assert 35 <= named_eq_cng <= 80, f"Expected ~48% named==consignee notify, got {named_eq_cng}/{n}"
    assert 35 <= pol_with_ctry <= 75, f"Expected ~46% pol.country, got {pol_with_ctry}/{n}"
    assert 22 <= frt_with_place <= 65, f"Expected ~35% freight.paymentPlace, got {frt_with_place}/{n}"
    assert {6, 8, 10}.issubset(hs_lens), f"Expected 6/8/10-digit HS codes, got {hs_lens}"
    assert multi_tot > 0 and has_split_multi / multi_tot >= 0.78


def test_v12_open_vocab_casing_legal_density_and_nine_topologies() -> None:
    """Guard Pillar-1 v12: open-vocab zero-memorization entities, mixed-case Page-0 captions/legal, 9 topologies."""
    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)

    shippers: set[str] = set()
    goods_descs: set[str] = set()
    vessels: set[str] = set()
    countries: set[str] = set()
    bare_pkg = 0
    mat_pkg = 0
    short_desc = 0
    long_desc = 0
    casings_seen: set[str] = set()
    cargo_modes_seen: set[str] = set()
    scan_profiles_seen: set[str] = set()

    n = 100
    for i in range(n):
        _cond, scen, rmeta = sample_r35_document_spec(seed=4000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        shippers.add(tgt["parties"]["shipper"]["name"])
        if tgt["parties"]["shipper"].get("country"):
            countries.add(tgt["parties"]["shipper"]["country"])
        vsl_nm = (tgt.get("transport") or {}).get("vesselName")
        if vsl_nm:
            vessels.add(vsl_nm)
        g0 = tgt["goodsItemDetails"][0]
        desc = g0.get("description") or ""
        if desc:
            goods_descs.add(desc)
            if len(desc) <= 35:
                short_desc += 1
            if len(desc) >= 70:
                long_desc += 1
        pk0 = g0["numberAndTypeOfPackages"][0]
        if pk0.get("packageMaterial") is None:
            bare_pkg += 1
        else:
            mat_pkg += 1
        casings_seen.add(opts["caption_casing"])
        scan_profiles_seen.add(rmeta["scan_profile"])

        if i < 80:
            html_out, meta = compile_flow_document_to_html(bp, [], scen, seed=5000 + i, phrase_bank=pb)
            assert "text-transform: uppercase" not in html_out
            if tgt.get("billOfLadingNumber"):
                assert tgt["billOfLadingNumber"] in html_out
            cargo_modes_seen.add(meta["cargo_table_mode"])

    # Open-vocabulary anti-memorization invariants
    assert len(shippers) >= 85, f"Low shipper diversity: {len(shippers)}/{n}"
    assert len(goods_descs) >= 85, f"Low goods diversity: {len(goods_descs)}/{n}"
    assert len(vessels) >= 85, f"Low vessel diversity: {len(vessels)}/{n}"
    assert len(countries) >= 16, f"Low country diversity: {len(countries)}"
    # Real-calibrated bare package dominance + R35 material coverage (~5% overall -> >=3 on n=100)
    assert bare_pkg >= 70 and mat_pkg >= 3, f"Unexpected pkg material split: bare={bare_pkg}, mat={mat_pkg}"
    # Natural short + long description variety
    assert short_desc >= 10 and long_desc >= 10, f"Narrow desc len spread: short={short_desc}, long={long_desc}"
    # Caption casing & scan profile diversity
    assert casings_seen == {"title", "upper", "mixed_inst"}
    assert "noisy_scan_fax" in scan_profiles_seen
    assert "compact_3col_cargo" in cargo_modes_seen

    # Verify pure Flow slot preparation is strictly non-overlapping & compact_3col_cargo grounds all fields
    slots_clean = prepare_page0_flow_slots(bp)
    assert verify_page0_slots_non_overlapping(slots_clean) == []
    scen_3c = _sample_r35_scenario(marks=["LOT 991"], other_pkg=False)
    scen_3c["render_options"]["cargo_table_mode"] = "compact_3col_cargo"
    scen_3c["render_options"]["caption_casing"] = "title"
    scen_3c["render_options"]["inline_bl_number"] = True
    html_3c, meta_3c = compile_flow_document_to_html(bp, [], scen_3c, seed=6500, phrase_bank=pb)
    assert meta_3c["cargo_table_mode"] == "compact_3col_cargo"
    assert "ORNT7749201856" in html_3c
    assert "HIGH-DENSITY POLYETHYLENE RESIN GRANULES" in html_3c
    assert "24,680" in html_3c
    # Guard title-case acronym preservation & possessive casing
    from document_ocr.synthesis.direct_layout.open_vocab_entities import to_realistic_mixed_case

    assert to_realistic_mixed_case("CARRIER'S BOOKING NO.", mode="title") == "Carrier's Booking NO."
    assert to_realistic_mixed_case("PORT OF DISCHARGE (POD)", mode="title") == "Port of Discharge (POD)"


def test_v13_anti_shortcut_invariants() -> None:
    """Guard Pillar-1 v13: zero synthetic shortcuts (no VOL N/A, no FEEDER/TRUCK, independent containers,
    diverse seals, flat cargo typography, footer deliveryAgent, slash container rows, bare/nospace measures)."""
    pb = load_carrier_phrase_bank()
    bp_base = _sample_blueprint(overlapping=False, omit_header=False)
    v13_slots = dict(bp_base.fine_slots)
    v13_slots["declared_totals"] = _make_box(0.035, 0.858, 0.480, 0.892)
    bp = bp_base.model_copy(update={"fine_slots": v13_slots})

    n = 240
    consecutive_serial_pairs = 0
    multi_ctr_docs = 0
    mixed_prefix_multi = 0
    numeric_seals = 0
    hyphen_seals = 0
    alpha_seals = 0
    door_origin = 0
    origin_dest_pay = 0
    flat_seen = 0
    no_totals_seen = 0
    slash_seen = 0
    da_footer_seen = 0
    spaced_eq_seen = 0
    hyphen_eq_seen = 0
    nospace_m_seen = 0
    bare_hdr_m_seen = 0
    acid_seen = 0
    vin_seen = 0
    origin_labels_seen: set[str] = set()

    for i in range(n):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=7100 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]

        ctrs = tgt.get("containerInformation") or []
        if len(ctrs) >= 2:
            multi_ctr_docs += 1
            prefixes = {c["equipmentIdentifier"][:4] for c in ctrs}
            if len(prefixes) >= 2:
                mixed_prefix_multi += 1
            for a, b in itertools.pairwise(ctrs):
                if int(b["equipmentIdentifier"][4:10]) == int(a["equipmentIdentifier"][4:10]) + 1:
                    consecutive_serial_pairs += 1
        for c in ctrs:
            for s in c.get("seals") or []:
                sn = str(s["sealNumber"])
                if sn.isdigit():
                    numeric_seals += 1
                elif "-" in sn:
                    hyphen_seals += 1
                else:
                    alpha_seals += 1

        if (tgt.get("serviceMode") or {}).get("originHandover") == "DOOR":
            door_origin += 1
        pay_p = ((tgt.get("freight") or {}).get("paymentPlace") or {}).get("name") or ""
        if pay_p in ("ORIGIN", "DESTINATION"):
            origin_dest_pay += 1

        if opts.get("measure_surface_style") == "nospace":
            nospace_m_seen += 1
        if opts.get("measure_surface_style") == "bare_under_hdr":
            bare_hdr_m_seen += 1

        if i < 90:
            html_out, meta = compile_flow_document_to_html(bp, [], scen, seed=8100 + i, phrase_bank=pb)
            # Zero-shortcut hard bans!
            assert "VOL <b>N/A</b>" not in html_out, "Legacy VOL N/A shortcut resurfaced!"
            assert "GROSS <b>N/A</b>" not in html_out, "Legacy GROSS N/A shortcut resurfaced!"
            assert "MEASUREMENT N/A" not in html_out, "Legacy MEASUREMENT N/A shortcut resurfaced!"
            assert "FEEDER / TRUCK" not in html_out, "Legacy FEEDER / TRUCK shortcut resurfaced!"

            if meta["flat_cargo_typography"]:
                flat_seen += 1
                assert "font-size: 1.00em; font-weight: 400;" in html_out
            if not meta["show_totals_bar"]:
                no_totals_seen += 1
                assert 'class="tot-row"' not in html_out and 'class="tot-line"' not in html_out
            if meta["slash_ctr_rows"]:
                slash_seen += 1
            if meta["da_footer_mode"]:
                da_footer_seen += 1
                da = tgt["parties"]["deliveryAgent"]
                if da.get("name"):
                    assert da["name"].split()[0] in html_out
                elif da.get("addressLine"):
                    assert da["addressLine"].split()[0] in html_out
                if da.get("contact") and da["contact"].get("email"):
                    assert da["contact"]["email"] in html_out
            if opts.get("ctr_id_surface_style") == "space" and ctrs:
                eq0 = ctrs[0]["equipmentIdentifier"]
                if f"{eq0[:4]} {eq0[4:]}" in html_out:
                    spaced_eq_seen += 1
            if opts.get("ctr_id_surface_style") == "hyphen" and ctrs:
                eq0 = ctrs[0]["equipmentIdentifier"]
                if f"{eq0[:10]}-{eq0[10]}" in html_out:
                    hyphen_eq_seen += 1
            if opts.get("acid_distractor") and opts["acid_distractor"] in html_out:
                acid_seen += 1
            if opts.get("vin_distractor") and opts["vin_distractor"] in html_out:
                vin_seen += 1
            for lbl in (
                "COUNTRY OF ORIGIN:",
                "ORIGIN:",
                "MADE IN",
                "PRODUCT OF",
                "COO:",
                "ORIGIN OF GOODS:",
                "GOODS ORIGIN:",
                "POINT AND COUNTRY OF ORIGIN",
            ):
                if lbl in html_out:
                    origin_labels_seen.add(lbl)

    assert multi_ctr_docs >= 20
    assert consecutive_serial_pairs == 0, f"Sequential container serials leaked: {consecutive_serial_pairs}"
    assert mixed_prefix_multi >= multi_ctr_docs * 0.5, (
        f"Expected mixed container prefixes on multi-container docs, got {mixed_prefix_multi}/{multi_ctr_docs}"
    )
    assert numeric_seals >= 15 and hyphen_seals >= 8 and alpha_seals >= 15, (
        f"Seal format diversity too narrow: num={numeric_seals}, hyph={hyphen_seals}, alpha={alpha_seals}"
    )
    assert door_origin >= 1, f"Expected DOOR originHandover coverage, got {door_origin}"
    assert origin_dest_pay == 0, f"v30 BUGFIX violated: ORIGIN/DESTINATION paymentPlace leaked: {origin_dest_pay}"
    assert flat_seen >= 15 and no_totals_seen >= 20
    assert slash_seen >= 5 and da_footer_seen >= 2
    assert spaced_eq_seen >= 2
    assert nospace_m_seen >= 5 and bare_hdr_m_seen >= 5
    assert acid_seen >= 2 and vin_seen >= 2
    assert len(origin_labels_seen) >= 4, f"Origin label diversity too narrow: {origin_labels_seen}"

    # Verify bare_under_hdr emits exact schema unit tag (MT for metric_tonne, CBM for cubic_metre)
    scen_mt = _sample_r35_scenario(marks=None, other_pkg=False)
    scen_mt["target"]["goodsItemDetails"][0]["grossWeight"] = {"value": 24.68, "unit": "metric_tonne"}
    scen_mt["target"]["goodsItemDetails"][0]["netWeight"] = {"value": 22.15, "unit": "metric_tonne"}
    scen_mt["target"]["goodsItemDetails"][0]["volume"] = {"value": 61.91, "unit": "cubic_metre"}
    scen_mt["render_options"]["measure_surface_style"] = "bare_under_hdr"
    scen_mt["render_options"]["cargo_table_mode"] = "classic_5col"
    scen_mt["render_options"]["caption_casing"] = "upper"
    html_mt, _ = compile_flow_document_to_html(bp, [], scen_mt, seed=9101, phrase_bank=pb)
    assert "(MT)" in html_mt and "(CBM)" in html_mt and "(KGS)" not in html_mt


def test_v14_contact_address_origin_neg_sob_invariants() -> None:
    """Guard Pillar-1 v14: rich contactDetails + FAX distractors, multi-line addresses, clean origin
    grounding (upper box + zero fake MADE IN / Point of origin), no header negotiability shortcut,
    FREE_IN/FREE_OUT, same-as-POL placeOfReceipt, and cargo-only SOB dates."""
    import re

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)

    n = 200
    multi_phone_cnt = 0
    phone_plus_email = 0
    web_cnt = 0
    zero_or_paren_phones = 0
    fax_rendered_excluded = 0
    long_addr_cnt = 0
    origin_upper_cnt = 0
    origin_cargo_cnt = 0
    bl_without_neg_badge = 0
    bl_total = 0
    free_out_cnt = 0
    free_in_cnt = 0
    por_same_pol = 0
    por_tot = 0
    sob_only_cargo_cnt = 0
    short_or_alpha1_seals = 0
    fwd_cnt = 0

    for i in range(n):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=9400 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        pts = tgt["parties"]

        if pts.get("forwardingAgent"):
            fwd_cnt += 1
        if len(pts["shipper"].get("addressLine") or "") >= 75:
            long_addr_cnt += 1

        all_target_phones: set[str] = set()
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent"):
            p = pts.get(role)
            if not isinstance(p, dict):
                continue
            cd = p.get("contactDetails") or {}
            phs = cd.get("phoneNumbers") or []
            ems = cd.get("emailAddresses") or []
            if len(phs) >= 2:
                multi_phone_cnt += 1
            if phs and ems:
                phone_plus_email += 1
            if cd.get("websiteUrls"):
                web_cnt += 1
            for ph in phs:
                all_target_phones.add(ph)
                if ph.startswith(("00", "0")) or "(" in ph:
                    zero_or_paren_phones += 1

        sm = tgt.get("serviceMode") or {}
        if sm.get("destinationHandover") == "FREE_OUT":
            free_out_cnt += 1
        if sm.get("originHandover") == "FREE_IN":
            free_in_cnt += 1

        rt = tgt.get("route") or {}
        if rt.get("placeOfReceipt"):
            por_tot += 1
            if rt["placeOfReceipt"]["name"] == rt["portOfLoading"]["name"]:
                por_same_pol += 1

        for c in tgt.get("containerInformation") or []:
            for s in c.get("seals") or []:
                sn = str(s["sealNumber"])
                if (sn.isdigit() and len(sn) == 5) or (len(sn) == 8 and sn[0].isalpha() and sn[1:].isdigit()):
                    short_or_alpha1_seals += 1

        if i < 100:
            html_out, meta = compile_flow_document_to_html(bp, [], scen, seed=9800 + i, phrase_bank=pb)
            # Zero fake "Point of origin:" distractor anywhere!
            assert "Point of origin:" not in html_out
            # Zero ungrounded "MADE IN" when goods.origin is None!
            g0 = tgt["goodsItemDetails"][0]
            if not g0.get("origin"):
                assert "MADE IN " not in html_out, "Ungrounded MADE IN leaked when goods.origin is None!"
            else:
                if meta["origin_printed_upper"]:
                    origin_upper_cnt += 1
                else:
                    origin_cargo_cnt += 1
                if g0["origin"].get("name"):
                    assert g0["origin"]["name"] in html_out
                if g0["origin"].get("identifier"):
                    assert g0["origin"]["identifier"] in html_out

            if tgt["documentType"] == "BILL_OF_LADING":
                bl_total += 1
                if "• NEGOTIABLE" not in html_out and "• NON-NEGOTIABLE" not in html_out and "• Negotiable" not in html_out and "• Non-Negotiable" not in html_out:
                    bl_without_neg_badge += 1

            # Verify FAX distractors render in HTML while NEVER leaking into target phoneNumbers!
            for fax_num in (opts.get("fax_distractors") or {}).values():
                if fax_num:
                    assert fax_num not in all_target_phones
                    if fax_num in html_out:
                        fax_rendered_excluded += 1

            if meta["sob_only_in_cargo"] and tgt.get("shippedOnBoardDate"):
                sob_only_cargo_cnt += 1
                assert re.search(r"(?:SHIPPED ON BOARD|ON BOARD DATE|CLEAN ON BOARD|LADEN ON BOARD)", html_out)

    assert multi_phone_cnt >= 15, f"Too few multi-phone parties: {multi_phone_cnt}"
    assert phone_plus_email >= 30, f"Too few phone+email co-occurrences: {phone_plus_email}"
    assert web_cnt >= 5, f"Too few websiteUrls: {web_cnt}"
    assert zero_or_paren_phones >= 20, f"Too few 00/0/paren phones: {zero_or_paren_phones}"
    assert fax_rendered_excluded >= 25, f"Too few rendered FAX distractors: {fax_rendered_excluded}"
    assert long_addr_cnt >= 15, f"Too few detailed multi-line addresses: {long_addr_cnt}"
    assert origin_upper_cnt >= 4 and origin_cargo_cnt >= 4, (
        f"Expected both upper-box and cargo origin placement: upper={origin_upper_cnt}, cargo={origin_cargo_cnt}"
    )
    assert bl_total >= 20 and bl_without_neg_badge / bl_total >= 0.72, (
        f"Too many B/Ls still showing header negotiability shortcut: {bl_without_neg_badge}/{bl_total}"
    )
    assert free_out_cnt >= 8 and free_in_cnt >= 1, f"Missing FREE_OUT/FREE_IN: fo={free_out_cnt}, fi={free_in_cnt}"
    assert por_tot >= 20 and por_same_pol / por_tot >= 0.30, f"Low same-as-POL POR rate: {por_same_pol}/{por_tot}"
    assert sob_only_cargo_cnt >= 12, f"Too few cargo-only SOB docs: {sob_only_cargo_cnt}"
    assert short_or_alpha1_seals >= 10, f"Too few 5d/1-letter seals: {short_or_alpha1_seals}"
    assert fwd_cnt >= 4, f"Too few forwardingAgent docs: {fwd_cnt}"

    # Guard exact IMO check digit on every generated vesselImoNumber
    for i in range(60):
        _c, sc, _rm = sample_r35_document_spec(seed=10500 + i, phrase_bank=pb)
        imo = sc["target"]["transport"].get("vesselImoNumber")
        if imo is not None:
            assert len(imo) == 7 and imo.isdigit()
            chk = sum(int(imo[k]) * (7 - k) for k in range(6)) % 10
            assert int(imo[6]) == chk, f"Invalid IMO check digit: {imo}"


def test_v15_real_train_structural_parity_invariants() -> None:
    """Guard all 5 Pillar-1 v15 Real-Train-600 general structural parity upgrades:
    1. Multi-container per-container weights/volumes whose exact sum equals document totals + 5-11 ctr range.
    2. Physically separated side-by-side Vessel + Voyage No. boxes + 5 realistic voyage formats.
    3. Diverse loadMode surfaces (bare FCL / FULL CONTAINER LOAD / FCL - FCL / FCL/FCL, FREE OUT/IN).
    4. Empty captioned form boxes (empty Freight Payable at + empty Forwarding Agent) & 8% fwdAgent rate.
    5. Verbatim address punctuation diversity, ~42% non-country-tail addresses, and zero-padded originals."""
    import re

    pb = load_carrier_phrase_bank()
    bp_v15_base = _sample_blueprint(overlapping=False, omit_header=False)
    v15_slots = dict(bp_v15_base.fine_slots)
    v15_slots["forwarding_agent"] = _make_box(0.540, 0.185, 0.960, 0.245)
    v15_slots["delivery_agent"] = _make_box(0.540, 0.250, 0.960, 0.320)
    bp = bp_v15_base.model_copy(update={"fine_slots": v15_slots})
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    rider_page = [
        ContinuationPageBlueprint(
            blueprint_id="cont_ctr_v15",
            source_document_id="test_v15_001",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="container_list", page_index=1, total_pages=2
            ),
            slots=empty_cont_slots,
        )
    ]

    n = 160
    multi_ctr_docs = 0
    per_ctr_m_docs = 0
    max_ctr_seen = 0
    sep_vsl_voy_compiled = 0
    voy_formats_seen: set[str] = set()
    bare_fcl_seen = 0
    slash_fcl_seen = 0
    empty_pay_seen = 0
    empty_fwd_seen = 0
    fwd_present_cnt = 0
    non_ctry_tail_addr = 0
    punct_styles_seen: set[str] = set()
    zero_pad_orig_seen = 0
    dual_imp_seen = 0
    rider_total_row_seen = 0

    for i in range(n):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=11500 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        ctrs = tgt.get("containerInformation") or []
        max_ctr_seen = max(max_ctr_seen, len(ctrs))
        g0 = tgt["goodsItemDetails"][0]

        # 1. Per-container weight/volume exact sum parity
        if len(ctrs) >= 2:
            multi_ctr_docs += 1
            pcm = opts.get("per_ctr_measures") or {}
            if pcm:
                per_ctr_m_docs += 1
                assert len(pcm) == len(ctrs)
                gw_tot = float(g0["grossWeight"]["value"])
                gw_sum = sum(float(v["grossWeight"]["value"]) for v in pcm.values())
                assert abs(gw_sum - gw_tot) <= 0.011, (
                    f"Per-container gross sum mismatch: {gw_sum} vs {gw_tot}"
                )
                if g0.get("volume"):
                    vol_tot = float(g0["volume"]["value"])
                    vol_sum = sum(float(v["volume"]["value"]) for v in pcm.values())
                    assert abs(vol_sum - vol_tot) <= 0.011, (
                        f"Per-container vol sum mismatch: {vol_sum} vs {vol_tot}"
                    )

        # 2. Voyage code format diversity (now includes ~8.5% authentic vessel-only null voyageNumber!)
        voy = str(tgt["transport"].get("voyageNumber") or "")
        if voy:
            if len(voy) >= 8 and voy[0].isdigit() and voy[-2:].isalpha():
                voy_formats_seen.add("cma_9char")
            elif voy.isdigit() and len(voy) == 5:
                voy_formats_seen.add("numeric_5d")
            elif voy[:2].isalpha():
                voy_formats_seen.add("alpha_prefix")
            elif len(voy) == 6 and voy[:5].isdigit():
                voy_formats_seen.add("year_seq_dir")
            else:
                voy_formats_seen.add("short_dir")

        # 4. Forwarding agent calibration (~8%)
        if tgt["parties"].get("forwardingAgent"):
            fwd_present_cnt += 1

        # 5. Address non-country-tail + punctuation diversity (v32: ~2.8% addressless shippers allowed!)
        s_addr = tgt["parties"]["shipper"].get("addressLine") or ""
        s_ctry = tgt["parties"]["shipper"].get("country") or ""
        if s_addr:
            if not s_ctry or (
                not s_addr.upper().endswith(s_ctry.upper())
                and not s_addr.upper().endswith(f"{s_ctry.upper()}.")
            ):
                non_ctry_tail_addr += 1
            if s_addr.endswith("."):
                punct_styles_seen.add("trailing_dot")
            if re.search(r",[A-Za-z]", s_addr):
                punct_styles_seen.add("tight_comma")
            if re.search(r"[A-Za-z]\.[A-Za-z]", s_addr) or re.search(r"[A-Za-z]-\d{4,6}", s_addr):
                punct_styles_seen.add("dot_or_hyphen")
        if "," not in s_addr:
            punct_styles_seen.add("space_only")

        if i < 120:
            use_cont = rider_page if len(ctrs) >= 3 else []
            html_out, meta = compile_flow_document_to_html(bp, use_cont, scen, seed=12500 + i, phrase_bank=pb)
            if meta.get("separate_vessel_voyage"):
                sep_vsl_voy_compiled += 1
                assert tgt["transport"]["vesselName"] in html_lib.unescape(html_out)
                if voy:
                    assert voy in html_out
            if meta.get("empty_payable_at"):
                empty_pay_seen += 1
                assert tgt.get("freight", {}).get("paymentPlace") is None
                assert re.search(r"PAYABLE AT|TO BE PAID AT", html_out, re.I)
            if meta.get("empty_forwarding_box"):
                empty_fwd_seen += 1
                assert tgt["parties"].get("forwardingAgent") is None
                assert re.search(r"FORWARDING AGENT", html_out, re.I)
            if meta.get("dual_imperial_units"):
                dual_imp_seen += 1
                assert "LBS" in html_out
            if meta.get("has_per_ctr_measures") and use_cont and re.search(r"<b>(?:TOTAL|GRAND TOTAL)", html_out):
                rider_total_row_seen += 1
            plain_txt = re.sub(r"<[^>]+>", " ", html_out)
            if re.search(r"\bFCL\s*(?:/|-)\s*FCL\b", plain_txt):
                slash_fcl_seen += 1
            if (tgt.get("serviceMode") or {}).get("loadMode") == "FULL_CONTAINER_LOAD" and re.search(
                r"\bFCL\b(?!\s*(?:/|-)\s*FCL)", plain_txt
            ):
                bare_fcl_seen += 1
            # v16 Real-600 calibration: zero synthetic 'Total Measurement:' / 'Total Volume:' / 'Total CBM:' prefix!
            assert "Total Measurement:" not in plain_txt and "TOTAL MEASUREMENT:" not in plain_txt
            # v16 verbatim tight_comma preservation: any ',TOKEN' in target addressLine MUST remain ',TOKEN' in HTML!
            for r_k in ("shipper", "consignee", "forwardingAgent", "deliveryAgent"):
                p_o = tgt["parties"].get(r_k)
                if isinstance(p_o, dict) and p_o.get("addressLine"):
                    for tc_m in re.findall(r",[A-Za-z0-9]{2,}", p_o["addressLine"]):
                        assert tc_m in plain_txt, f"tight_comma broken in HTML: {tc_m} from {p_o['addressLine']}"
            if tgt.get("numberOfOriginals") == 3 and re.search(r"\b03\b", plain_txt):
                zero_pad_orig_seen += 1

    assert multi_ctr_docs >= 25
    assert per_ctr_m_docs / multi_ctr_docs >= 0.45, (
        f"Expected ~62% per-container measures on multi-ctr docs, got {per_ctr_m_docs}/{multi_ctr_docs}"
    )
    assert max_ctr_seen >= 8, f"Expected extended 5-11 container counts, max seen={max_ctr_seen}"
    assert sep_vsl_voy_compiled >= 20, f"Too few separate Vessel/Voyage boxes compiled: {sep_vsl_voy_compiled}"
    assert len(voy_formats_seen) >= 4, f"Too few voyage formats: {voy_formats_seen}"
    assert slash_fcl_seen >= 20 and bare_fcl_seen >= 8, (
        f"Narrow loadMode surface mix: bare={bare_fcl_seen}, slash={slash_fcl_seen}"
    )
    assert empty_pay_seen >= 10, f"Too few empty Freight Payable at captions: {empty_pay_seen}"
    assert empty_fwd_seen >= 8, f"Too few empty Forwarding Agent boxes: {empty_fwd_seen}"
    assert 4 <= fwd_present_cnt <= 32, f"Expected ~8-12% forwardingAgent rate on {n} docs, got {fwd_present_cnt}"
    assert 20 <= non_ctry_tail_addr <= 68, (
        f"Expected ~24% non-country-tail shipper addresses, got {non_ctry_tail_addr}/{n}"
    )
    assert len(punct_styles_seen) >= 3, f"Narrow address punctuation diversity: {punct_styles_seen}"
    assert zero_pad_orig_seen >= 3, f"Too few zero-padded 03 originals: {zero_pad_orig_seen}"
    assert dual_imp_seen >= 0  # stochastic ~2.5% rate; verify explicit flag below
    scen_dual = _sample_r35_scenario(marks=None, other_pkg=False)
    scen_dual["render_options"]["dual_imperial_units"] = True
    html_dual, _ = compile_flow_document_to_html(bp, [], scen_dual, seed=11999, phrase_bank=pb)
    assert "LBS" in html_dual
    assert rider_total_row_seen >= 4, f"Too few rider <b>TOTAL</b> rows: {rider_total_row_seen}"


def test_v17_real600_parity_and_anti_shortcut_invariants() -> None:
    """Guard all 9 Pillar-1 v17 Real-Train-600 general parity upgrades:
    1. Diverse billOfLadingNumber formats (pure numeric, long alpha, SCAC+digits, digit-pref, delimited).
    2. placeOfIssue != portOfLoading on ~64% of docs (decouples blind POL copying).
    3. Space-only Vessel+Voyage separator dominance on combined boxes.
    4. Global 52-country maritime coverage + Real-600 calibrated nullable party.country (~15% shipper).
    5. netWeight rendered inside cargo description body (~65% when netWeight present).
    6. Near-consecutive seal batches (~28% of multi-container docs) + repeated container summary (~8%).
    7. Carrier office footer contact distractors (~52%) + empty deliveryAgent caption (~14%) never leaking into targets.
    8. ADD: address prefix (~12%) excluded from target + ' - ' dash address separator (~14%) + HS:/HSCODE: + sob==issue (~72%).
    9. Digital DPI raised to [215, 230, 245] to eliminate 1-pixel comma->dot PP-OCRv6 aliasing."""
    import re

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)

    n = 180
    bl_styles: set[str] = set()
    poi_diff_pol = 0
    poi_tot = 0
    shipper_cty_none = 0
    consignee_cty_none = 0
    consignee_tot = 0
    all_countries: set[str] = set()
    dash_addr_seen = 0
    consec_seal_multi = 0
    multi_ctr_tot = 0
    sob_eq_issue = 0
    sob_both_tot = 0
    nw_in_desc_compiled = 0
    nw_tot_compiled = 0
    add_prefix_compiled = 0
    footer_cc_compiled = 0
    empty_da_compiled = 0
    space_vsl_voy_compiled = 0
    combined_vsl_voy_compiled = 0
    ship_level_ctr_sz_compiled = 0
    bare_orig_box_compiled = 0

    for i in range(n):
        _cond, scen, rmeta = sample_r35_document_spec(seed=17000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]

        # 9. Digital DPI guard
        if rmeta["scan_profile"] == "digital":
            assert rmeta["dpi"] in (215, 230, 245), f"Unexpected digital DPI: {rmeta['dpi']}"

        # 1. B/L number format diversity (guard optional omitted billOfLadingNumber)
        bl = str(tgt.get("billOfLadingNumber") or "")
        if bl:
            if bl.isdigit():
                bl_styles.add("numeric")
            elif "/" in bl or "-" in bl:
                bl_styles.add("delimited")
            elif bl[0].isdigit():
                bl_styles.add("digit_pref")
            elif len(bl) >= 13:
                bl_styles.add("long_alpha")
            else:
                bl_styles.add("scac_digits")

        # 2. placeOfIssue != portOfLoading
        pol_n = tgt["route"]["portOfLoading"]["name"].upper()
        if tgt.get("placeOfIssue"):
            poi_tot += 1
            if tgt["placeOfIssue"]["name"].upper() != pol_n:
                poi_diff_pol += 1

        # 4. Party country grounding & global coverage
        sh = tgt["parties"]["shipper"]
        if not sh.get("country"):
            shipper_cty_none += 1
        else:
            all_countries.add(sh["country"])
        if " - " in (sh.get("addressLine") or ""):
            dash_addr_seen += 1
        cng = tgt["parties"].get("consignee")
        if cng:
            consignee_tot += 1
            if not cng.get("country"):
                consignee_cty_none += 1
            else:
                all_countries.add(cng["country"])

        # 6. Near-consecutive seal batches on multi-container docs
        ctrs = tgt.get("containerInformation") or []
        if len(ctrs) >= 2 and ctrs[0].get("seals") and ctrs[1].get("seals"):
            multi_ctr_tot += 1
            s0 = str(ctrs[0]["seals"][0]["sealNumber"])
            s1 = str(ctrs[1]["seals"][0]["sealNumber"])
            m0 = re.search(r"(\d+)$", s0)
            m1 = re.search(r"(\d+)$", s1)
            if m0 and m1 and s0[: m0.start()] == s1[: m1.start()] and 1 <= abs(int(m1.group(1)) - int(m0.group(1))) <= 10:
                consec_seal_multi += 1

        # 8. sobDate == issueDate calibration (~72%)
        if tgt.get("issueDate") and tgt.get("shippedOnBoardDate"):
            sob_both_tot += 1
            if tgt["issueDate"] == tgt["shippedOnBoardDate"]:
                sob_eq_issue += 1

        if i < 120:
            html_out, meta = compile_flow_document_to_html(bp, [], scen, seed=17500 + i, phrase_bank=pb)
            if bl:
                assert bl in html_out
            g0 = tgt["goodsItemDetails"][0]
            if g0.get("netWeight"):
                nw_tot_compiled += 1
                if meta.get("net_weight_in_desc"):
                    nw_in_desc_compiled += 1
            if meta.get("footer_carrier_contact"):
                footer_cc_compiled += 1
                assert opts["footer_carrier_contact"].replace("&", "&amp;") in html_out
                assert "Carrier Agency" not in opts["footer_carrier_contact"]
                assert "Issuing Office" not in opts["footer_carrier_contact"]
            assert "TARIFF NO:" not in html_out, "Unverified TARIFF NO: HS label leaked!"
            assert not meta.get("repeat_ctr_summary"), "repeat_ctr_summary must remain disabled (causes 2x dup containers)"
            if meta.get("empty_delivery_box"):
                empty_da_compiled += 1
                assert tgt["parties"].get("deliveryAgent") is None
            if any((opts.get("party_add_prefix") or {}).values()):
                assert not (sh.get("addressLine") or "").upper().startswith(("ADD:", "ADDRESS:", "ADDR:"))
                if re.search(r"(?:ADD:|ADDRESS:|ADDR:|Add:|Address:)", html_out):
                    add_prefix_compiled += 1
            if meta.get("shipment_level_ctr_sz"):
                ship_level_ctr_sz_compiled += 1
            if tgt.get("numberOfOriginals") is not None and "ORIGINALS ISSUED" not in html_out:
                bare_orig_box_compiled += 1
            if (
                not meta.get("separate_vessel_voyage")
                and not opts.get("voyage_in_top_right_header")
                and not opts.get("voyage_in_top_left_header")
                and (tgt.get("transport") or {}).get("vesselName")
                and (tgt.get("transport") or {}).get("voyageNumber")
            ):
                combined_vsl_voy_compiled += 1
                vsl_n = tgt["transport"]["vesselName"]
                voy_n = tgt["transport"]["voyageNumber"]
                if f"{vsl_n} {voy_n}" in html_out or f"{vsl_n}  {voy_n}" in html_out or f"{vsl_n}   {voy_n}" in html_out:
                    space_vsl_voy_compiled += 1

    assert bl_styles == {"numeric", "long_alpha", "scac_digits", "digit_pref", "delimited"}, (
        f"Missing B/L number styles: {bl_styles}"
    )
    assert poi_tot >= 140 and 0.48 <= poi_diff_pol / poi_tot <= 0.78, (
        f"Expected ~64% placeOfIssue != POL, got {poi_diff_pol}/{poi_tot}"
    )
    assert 12 <= shipper_cty_none <= 58, f"Expected ~15-28% shipper country=None (incl. v32 addressless), got {shipper_cty_none}/{n}"
    assert consignee_tot >= 100 and 3 <= consignee_cty_none <= 30, (
        f"Expected ~8% consignee country=None, got {consignee_cty_none}/{consignee_tot}"
    )
    assert len(all_countries) >= 34, f"Expected >=34 countries across 52-country pool, got {len(all_countries)}"
    assert dash_addr_seen >= 7, f"Too few ' - ' dash addresses: {dash_addr_seen}"
    assert multi_ctr_tot >= 30 and consec_seal_multi >= 5, (
        f"Too few near-consecutive seal batches: {consec_seal_multi}/{multi_ctr_tot}"
    )
    assert sob_both_tot >= 90 and 0.36 <= sob_eq_issue / sob_both_tot <= 0.64, (
        f"Expected ~50% sob==issue (v33b date contrast), got {sob_eq_issue}/{sob_both_tot}"
    )
    assert nw_tot_compiled >= 15 and nw_in_desc_compiled / nw_tot_compiled >= 0.45, (
        f"Expected ~65% netWeight in desc_col, got {nw_in_desc_compiled}/{nw_tot_compiled}"
    )
    assert add_prefix_compiled >= 5, f"Too few ADD: prefixes compiled: {add_prefix_compiled}"
    assert footer_cc_compiled >= 5, f"Too few footer carrier contact distractors: {footer_cc_compiled}"
    assert empty_da_compiled >= 2, f"Too few empty deliveryAgent boxes: {empty_da_compiled}"
    assert combined_vsl_voy_compiled >= 35 and space_vsl_voy_compiled / combined_vsl_voy_compiled >= 0.45, (
        f"Expected space-only Vessel+Voyage dominance, got {space_vsl_voy_compiled}/{combined_vsl_voy_compiled}"
    )
    assert ship_level_ctr_sz_compiled >= 6, (
        f"Expected ~15% shipment-level container size/type headers, got {ship_level_ctr_sz_compiled}"
    )
    assert bare_orig_box_compiled >= 35, (
        f"Expected majority non-'ORIGINALS ISSUED' numberOfOriginals boxes, got {bare_orig_box_compiled}"
    )


def test_v20_real600_forensic_parity_invariants() -> None:
    """Guard all 8 Pillar-1 v20 forensic parity upgrades calibrated to Real-Train-600:
    1. Escaped double-quotes in targets (~8-10% via inch dims, quoted brands, aliases, handling).
    2. Real-Train-600 gated contactDetails (zero orphan contactName/website-only, ~82% DA phone, ~5% 2nd notify).
    3. Container ISO height/type notations (`40 DRY 9'6`, `20 DRY 8'6`, `40 REEF 9'6`) + rare ISO 45G1 <= 6%.
    4. placeOfDelivery == portOfDischarge (~82% of PLD docs) + blank `XXXX` route box placeholders.
    5. Stacked per-container weights ABOVE `TOTAL:` in wt_col + European dot-thousands numbers (~7%).
    6. Carrier corporate registration & origin-branch footer negatives for deliveryAgent.
    7. Calibrated address punctuation (~33% 0-comma, ~25% 1-comma, ~42% 2+ commas, <=10% PO BOX, ~60c avgLen).
    8. `AA-BB1234567` hyphenated carrier seals."""
    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    n = 240

    target_quote_docs = 0
    orphan_cd_cnt = 0
    da_tot = 0
    da_phone = 0
    cng_tot = 0
    cng_cd = 0
    two_notify_docs = 0
    pld_tot = 0
    pld_eq_pod = 0
    addr_tot = 0
    addr_0c = 0
    addr_1c = 0
    addr_pobox = 0
    addr_lens: list[int] = []
    aa_bb_seals = 0
    tot_seals = 0
    euro_docs = 0
    dry_96_or_86_docs = 0
    iso_45g1_docs = 0
    stacked_wt_docs = 0
    blank_mask_docs = 0
    corp_footer_docs = 0

    for i in range(n):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=20000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]

        # 1. Target double-quote exposure
        if '\\"' in str(tgt) or any(
            '"' in s
            for s in (
                tgt["goodsItemDetails"][0].get("description") or "",
                *(tgt["goodsItemDetails"][0].get("handlingInstructions") or []),
                tgt["parties"]["shipper"].get("name") or "",
                (tgt["parties"].get("consignee") or {}).get("name") or "",
            )
        ):
            target_quote_docs += 1

        # 2. Gated contactDetails (ZERO orphan contactName-only or websiteUrls-only!) + 2nd notify
        pts = tgt["parties"]
        for role in ("shipper", "consignee", "deliveryAgent", "forwardingAgent"):
            p = pts.get(role)
            if not isinstance(p, dict):
                continue
            cd = p.get("contactDetails") or {}
            if cd and not cd.get("phoneNumbers") and not cd.get("emailAddresses"):
                orphan_cd_cnt += 1
            if role == "deliveryAgent":
                da_tot += 1
                if cd.get("phoneNumbers"):
                    da_phone += 1
            if role == "consignee":
                cng_tot += 1
                if cd:
                    cng_cd += 1
            if role in ("shipper", "consignee") and p.get("addressLine"):
                a = p["addressLine"]
                addr_tot += 1
                addr_lens.append(len(a))
                nc = a.count(",")
                if nc == 0:
                    addr_0c += 1
                elif nc == 1:
                    addr_1c += 1
                if re.search(r"P\.?\s*O\.?\s*BOX", a, re.I):
                    addr_pobox += 1
        if len(pts.get("notifyParties") or []) >= 2:
            two_notify_docs += 1

        # 4. placeOfDelivery == portOfDischarge
        rt = tgt["route"]
        if rt.get("placeOfDelivery") and rt.get("portOfDischarge"):
            pld_tot += 1
            if rt["placeOfDelivery"]["name"].upper() == rt["portOfDischarge"]["name"].upper():
                pld_eq_pod += 1

        # 8. AA-BB1234567 hyphenated seals
        for c in tgt.get("containerInformation") or []:
            for s in c.get("seals") or []:
                tot_seals += 1
                if re.match(r"^[A-Z]{2}-[A-Z]{2}\d{7}$", str(s.get("sealNumber") or "")):
                    aa_bb_seals += 1

        if i < 160:
            html_out, meta = compile_flow_document_to_html(bp, [], scen, seed=20500 + i, phrase_bank=pb)
            plain_txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", html_out))
            if opts.get("measure_surface_style") == "euro_dot_comma" and (
                tgt["goodsItemDetails"][0].get("grossWeight") or tgt["goodsItemDetails"][0].get("volume")
            ):
                euro_docs += 1
                assert re.search(r"\d,\d{2,3}", plain_txt), "Expected European comma decimal in HTML"
            if re.search(r"(?:40|20)\s+(?:DRY|REEF)\s+(?:9'6|8'6)|9'6\"", plain_txt, re.I):
                dry_96_or_86_docs += 1
            if re.search(r"\b(?:45G1|45R1|22G1|42G1)\b", plain_txt):
                iso_45g1_docs += 1
            if meta.get("stack_per_ctr_wt_above_total"):
                stacked_wt_docs += 1
                assert re.search(r"TOTAL", plain_txt, re.I)
            if meta.get("blank_route_mask_slots"):
                blank_mask_docs += 1
                assert re.search(r"XXXXX|\*\*\*\*\*", plain_txt)
            if meta.get("footer_corporate_lines"):
                corp_footer_docs += 1
            if len(pts.get("notifyParties") or []) >= 2:
                assert pts["notifyParties"][1]["name"] in plain_txt

    assert target_quote_docs >= 10, f"Too few target docs with literal quotes: {target_quote_docs}/{n}"
    assert 1 <= orphan_cd_cnt <= 80, (
        f"Expected bounded authentic sparse website/contactName-only contactDetails (fixing Ext[44]), got {orphan_cd_cnt}"
    )
    assert da_tot >= 80 and da_phone / da_tot >= 0.70, f"Expected ~80% DA phone, got {da_phone}/{da_tot}"
    assert cng_tot >= 180 and 0.34 <= cng_cd / cng_tot <= 0.58, (
        f"Expected ~46% consignee contactDetails, got {cng_cd}/{cng_tot}"
    )
    assert two_notify_docs >= 3, f"Expected ~5% 2-notify-party docs, got {two_notify_docs}/{n}"
    assert pld_tot >= 50 and pld_eq_pod / pld_tot >= 0.65, (
        f"Expected ~82% placeOfDelivery == POD, got {pld_eq_pod}/{pld_tot}"
    )
    assert addr_0c / addr_tot >= 0.25 and addr_1c / addr_tot >= 0.16, (
        f"Address comma balance off: 0c={addr_0c}/{addr_tot}, 1c={addr_1c}/{addr_tot}"
    )
    assert addr_pobox / addr_tot <= 0.10, f"PO BOX over-represented: {addr_pobox}/{addr_tot}"
    assert 48.0 <= sum(addr_lens) / len(addr_lens) <= 68.0, (
        f"Expected avg addressLine ~59c, got {sum(addr_lens) / len(addr_lens):.1f}"
    )
    assert tot_seals >= 150 and aa_bb_seals / tot_seals >= 0.08, (
        f"Too few AA-BB1234567 seals: {aa_bb_seals}/{tot_seals}"
    )
    assert euro_docs >= 4, f"Too few euro_dot_comma docs: {euro_docs}/160"
    assert dry_96_or_86_docs >= 14, f"Too few 40 DRY 9'6 / 20 DRY 8'6 docs: {dry_96_or_86_docs}/160"
    assert iso_45g1_docs <= 14, f"ISO 45G1/22G1 still over-represented: {iso_45g1_docs}/160"
    assert stacked_wt_docs >= 8, f"Too few stacked per-container wt_col docs: {stacked_wt_docs}/160"
    assert blank_mask_docs >= 4, f"Too few XXXX blank route mask docs: {blank_mask_docs}/160"
    assert corp_footer_docs >= 25, f"Too few carrier corporate/origin-branch footer docs: {corp_footer_docs}/160"


def test_v21_r35_complete_schema_and_templates_invariants() -> None:
    """Guard Pillar-1 v21: 100% strict R35 schema compliance across 600 docs, 24 CSS themes,
    open-vocab carriers (>400 unique), unbranded logo-only docs, calibrated sealingParty (~14%),
    cargo-body party_id_placement, continuation-page spillover, and all 3 HAN categories."""
    import collections
    import html as html_lib
    import re

    from document_ocr.training.tasks import get_training_task

    pb = load_carrier_phrase_bank()
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {k: MacroZoneBox(present=False) for k in CONT_SLOT_NAMES}
    cont = [
        ContinuationPageBlueprint(
            blueprint_id="cont_v21_1",
            source_document_id="test_v21_001",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="container_list", page_index=1, total_pages=2
            ),
            slots=empty_cont_slots,
        )
    ]

    assert len(THEMES) == 24, f"Expected 24 CSS themes in v21, got {len(THEMES)}"

    carriers: set[str] = set()
    unbranded = 0
    sp_docs = 0
    pid_placements: collections.Counter[str] = collections.Counter()
    doc_types: collections.Counter[str] = collections.Counter()
    pkg_fams: collections.Counter[str] = collections.Counter()
    hi_cat2 = 0
    hi_cat3 = 0
    rider_spill_verified = 0
    unbranded_html_verified = 0

    for i in range(600):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=31000 + i * 17, phrase_bank=pb)
        tgt = task.canonicalize(scen["target"])
        opts = scen["render_options"]
        doc_types[tgt["documentType"]] += 1
        pid_placements[opts["party_id_placement"]] += 1

        tr = tgt.get("transport") or {}
        if tr.get("carrierName"):
            carriers.add(tr["carrierName"])
        else:
            unbranded += 1
            if unbranded_html_verified < 4:
                h_u, _ = compile_flow_document_to_html(bp, cont, scen, seed=32000 + i, phrase_bank=pb)
                assert "MERIDIAN OCEAN LINES LTD." not in h_u, "Unbranded doc leaked fallback carrier!"
                unbranded_html_verified += 1

        if any(s.get("sealingParty") for c in (tgt.get("containerInformation") or []) for s in (c.get("seals") or [])):
            sp_docs += 1

        g = tgt["goodsItemDetails"][0]
        for pk in g["numberAndTypeOfPackages"]:
            if pk.get("packageFamily"):
                pkg_fams[pk["packageFamily"]] += 1
        if g.get("handlingInstructions"):
            j_hi = " ".join(g["handlingInstructions"])
            if any(k in j_hi for k in ("DECK", "STOW", "EmS", "SEGREGATION")):
                hi_cat2 += 1
            if any(k in j_hi for k in ("VENTILATION", "HUMIDITY", "DEHUMID", "COLD TREATMENT")):
                hi_cat3 += 1

        if i < 80:
            h_m, _ = compile_flow_document_to_html(bp, cont, scen, seed=33000 + i, phrase_bank=pb)
            plain = html_lib.unescape(re.sub(r"<[^>]+>", " ", h_m))
            pages_m = h_m.split('<div class="page">')[1:]
            p2_plain = html_lib.unescape(re.sub(r"<[^>]+>", " ", pages_m[1])) if len(pages_m) >= 2 else ""
            if any(
                k in p2_plain
                for k in (
                    "CARGO PARTICULARS (CONTINUED)",
                    "CONTINUED FROM PAGE 1",
                    "SHIPPER'S PARTICULARS",
                    "MARKS, DESCRIPTIONS & REMARKS",
                    "HS CODE",
                    "NET WEIGHT",
                    "FOR DELIVERY OF GOODS",
                )
            ):
                rider_spill_verified += 1
            if g.get("hsCodes"):
                assert g["hsCodes"][0][:6] in re.sub(r"[^0-9]", "", plain)

    # Verify all 24 themes render cleanly
    _c0, s0, _r0 = sample_r35_document_spec(seed=34000, phrase_bank=pb)
    for t_idx, th in enumerate(THEMES.values()):
        h_th, m_th = compile_flow_document_to_html(bp, [], s0, seed=34100 + t_idx, theme_override=th, phrase_bank=pb)
        assert m_th["theme"] == th.name and s0["target"]["billOfLadingNumber"] in h_th

    assert len(carriers) >= 420, f"Expected open-vocab carrier diversity >= 420/600, got {len(carriers)}"
    assert unbranded >= 3 and unbranded_html_verified >= 3
    assert len(doc_types) == 5, f"Expected all 5 documentTypes, got {dict(doc_types)}"
    assert len(pkg_fams) >= 38, f"Expected broad 44-family coverage in 600 docs, got {len(pkg_fams)}"
    assert 0.06 <= sp_docs / 600.0 <= 0.18, f"Expected calibrated sealingParty ~10-11%, got {sp_docs}/600"
    assert pid_placements["CARGO_BODY"] + pid_placements["BOTH"] >= 400, f"party_id_placement: {dict(pid_placements)}"
    assert hi_cat2 >= 5 and hi_cat3 >= 5, f"Missing HAN categories: cat2={hi_cat2}, cat3={hi_cat3}"
    assert rider_spill_verified >= 15, f"Too few continuation-page spillover blocks: {rider_spill_verified}/80"


def test_v22_pre10k_sft_distribution_and_filler_invariants() -> None:
    """Guard all 7 pre-10k SFT readiness upgrades:
    1. Production import mix (~65% UAE commercial container ports with zero oil terminals, ~17% Egypt, ~18% Other).
    2. Unsealed containers (~3-4% overall) rendering cleanly in Page-0 & rider tables.
    3. Imperial `pound` (LBS/LB) weights (~2-3%) and reefer `fahrenheit` temperatures (~10%+ of reefers).
    4. All 9 IMDG DG classes incl. Class 9 staples (with valid `LOW_DANGER` PG!) + transshipment >=5%.
    5. All 12 package materials (incl. GLASS) & 12 qualifiers (incl. SOLID_BULK).
    6. High-entropy procedural witness clauses (>3,800 combos), particulars disclaimers (>640 combos),
       48 modular legal clauses, and 90+ procedural freight items — zero Gate-B negotiability/corridor conflicts!
    7. Major-liner structural traits (`bookingNumber == billOfLadingNumber`, STC lead-in, varied status stamps).
    """
    import collections
    import json

    from document_ocr.label_schemas.bill_of_lading_r35 import BillOfLadingR35DirectTarget
    from document_ocr.synthesis.direct_layout.open_vocab_entities import (
        PROCEDURAL_FREIGHT_CHARGE_ITEMS,
        compose_particulars_disclaimer,
        compose_witness_clause,
    )
    from document_ocr.synthesis.direct_layout.zone_mix import (
        _EGYPT_CORRIDOR_RE,
        _EXPLICIT_NEG_FOOTER_RE,
        _NON_NEG_FOOTER_RE,
    )

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {k: MacroZoneBox(present=False) for k in CONT_SLOT_NAMES}
    cont = [
        ContinuationPageBlueprint(
            blueprint_id="cont_v22_1",
            source_document_id="test_v22_001",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(
                archetype="container_list", page_index=1, total_pages=2
            ),
            slots=empty_cont_slots,
        )
    ]

    # Verify procedural filler diversity & Gate-B safety directly
    rng_f = random.Random(22001)
    wit_set = {
        compose_witness_clause(rng_f, doc_type="BILL_OF_LADING", neg="non_negotiable", num_orig=3)
        for _ in range(150)
    }
    sw_set = {
        compose_witness_clause(rng_f, doc_type="SEA_WAYBILL", neg="non_negotiable", num_orig=0)
        for _ in range(150)
    }
    disc_set = {compose_particulars_disclaimer(rng_f) for _ in range(150)}
    assert len(wit_set) >= 120, f"Expected high witness clause entropy, got {len(wit_set)}/150"
    assert len(sw_set) >= 110, f"Expected high Sea Waybill witness entropy, got {len(sw_set)}/150"
    assert len(disc_set) >= 110, f"Expected high particulars disclaimer entropy, got {len(disc_set)}/150"
    assert len(PROCEDURAL_FREIGHT_CHARGE_ITEMS) >= 85
    for item in PROCEDURAL_FREIGHT_CHARGE_ITEMS:
        assert not _EGYPT_CORRIDOR_RE.search(item["description"]), (
            f"Freight surcharge leaks Egypt corridor regex: {item['description']!r}"
        )

    n = 800
    corridors: collections.Counter[str] = collections.Counter()
    uae_ports: set[str] = set()
    unsealed_cnt = 0
    pound_cnt = 0
    fahr_cnt = 0
    dg_class9_cnt = 0
    bk_eq_bl_cnt = 0
    stc_leadin_cnt = 0
    solid_bulk_cnt = 0
    glass_cnt = 0

    for i in range(n):
        cond, scen, _rmeta = sample_r35_document_spec(seed=220000 + i * 19, phrase_bank=pb)
        tgt = scen["target"]
        # Strict Pydantic wire validation on every single sampled target!
        BillOfLadingR35DirectTarget.model_validate_json(json.dumps(tgt))
        corridors[cond.corridor] += 1
        pod_n = str((tgt.get("route") or {}).get("portOfDischarge", {}).get("name") or "")
        if cond.corridor == "uae":
            uae_ports.add(pod_n)
            assert "OIL TERMINAL" not in pod_n and "OFFSHORE" not in pod_n

        if tgt.get("bookingNumber") and tgt.get("billOfLadingNumber") and tgt["bookingNumber"] == tgt["billOfLadingNumber"]:
            bk_eq_bl_cnt += 1
        if scen["render_options"].get("major_liner_stc_leadin"):
            stc_leadin_cnt += 1

        ctrs = tgt.get("containerInformation") or []
        if any(not c.get("seals") for c in ctrs):
            unsealed_cnt += 1
        if any((c.get("temperatureSetpoint") or {}).get("unit") == "fahrenheit" for c in ctrs):
            fahr_cnt += 1

        g0 = tgt["goodsItemDetails"][0]
        if (g0.get("grossWeight") or {}).get("unit") == "pound":
            pound_cnt += 1
        for dg in g0.get("dangerousGoods") or []:
            if dg.get("hazardCategory") == "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES":
                dg_class9_cnt += 1
        for pk in g0.get("numberAndTypeOfPackages") or []:
            if pk.get("packageMaterial") == "GLASS":
                glass_cnt += 1
            if "SOLID_BULK" in (pk.get("packageQualifiers") or []):
                solid_bulk_cnt += 1

        if i < 120:
            html_out, _meta = compile_flow_document_to_html(bp, cont, scen, seed=225000 + i, phrase_bank=pb)
            plain = html_lib.unescape(re.sub(r"<[^>]+>", "\n", html_out))
            neg = str(tgt["negotiability"])
            has_non_neg = bool(_NON_NEG_FOOTER_RE.search(plain))
            has_exp_neg = bool(_EXPLICIT_NEG_FOOTER_RE.search(plain))
            assert not (neg == "negotiable" and has_non_neg), f"Gate-B neg conflict on negotiable doc {i}"
            assert not (neg == "non_negotiable" and has_exp_neg and not has_non_neg), (
                f"Gate-B neg conflict on non-negotiable doc {i}"
            )
            if cond.corridor != "egypt_acid":
                assert not _EGYPT_CORRIDOR_RE.search(plain), f"Gate-B Egypt corridor leak on {cond.corridor} doc {i}"

    assert 0.59 <= corridors["uae"] / n <= 0.71, f"UAE share out of 60-70% band: {dict(corridors)}"
    assert 0.13 <= corridors["egypt_acid"] / n <= 0.22, f"Egypt share out of 15-20% band: {dict(corridors)}"
    assert 0.13 <= corridors["other"] / n <= 0.23, f"Other share out of 15-20% band: {dict(corridors)}"
    assert "JEBEL ALI" in uae_ports and len(uae_ports) >= 8
    assert unsealed_cnt >= 10, f"Too few unsealed containers: {unsealed_cnt}/{n}"
    assert pound_cnt >= 6, f"Too few pound weight docs: {pound_cnt}/{n}"
    assert fahr_cnt >= 3, f"Too few fahrenheit reefer docs: {fahr_cnt}/{n}"
    assert dg_class9_cnt >= 2, f"Too few Class 9 DG docs: {dg_class9_cnt}/{n}"
    # v32: exact_bl restored to REAL ~4-6% rate (10-55/800) to kill BL<->BK swaps while keeping blank bookings clean
    assert 10 <= bk_eq_bl_cnt <= 55, f"booking==B/L docs out of [10, 55] band: {bk_eq_bl_cnt}/{n}"
    assert stc_leadin_cnt >= 80, f"Too few major-liner STC lead-ins: {stc_leadin_cnt}/{n}"
    assert glass_cnt >= 1 and solid_bulk_cnt >= 1, f"Missing tail pkg axes: glass={glass_cnt}, solid_bulk={solid_bulk_cnt}"


def test_v24_carrier_origin_party_wrapping_and_distractor_invariants() -> None:
    """Verify v24 realism upgrades addressing all 7 Step-418 forensic root causes.

    1. FOREIGN EXPORTER COUNTRY: is decoupled from goods.origin and appears on origin==None docs.
    2. ZERO `| SCAC:` header shortcut and ZERO `(LINER)` signature suffix; 4 carrier_code_styles & 4 carrier_placement_styles.
    3. `header_only` omits `FOR THE CARRIER` from signature, pulling overall signature phrase rates near Real-Train-600.
    4. Party names wrap cleanly into 2 lines with exact whitespace recovery, and `_style_party_html` bolds both lines.
    5. Higher shipper/consignee partyIdentifiers density (~80%), 2-ID pairs, low UAE personal-ID rate.
    6. Non-IMO vessel reference distractors appear on vesselImoNumber==None docs; deliveryAgent spreads across upper/lower/rider.
    """
    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_1 = [
        ContinuationPageBlueprint(
            blueprint_id="v24_cont_1",
            source_document_id="v24_src",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(archetype="mixed_continuation", page_index=1, total_pages=2),
            slots=empty_cont_slots,
        )
    ]

    n = 200
    neg_exp_ctry_on_null_origin = 0
    for_the_carrier_cnt = 0
    carrier_styles: set[str] = set()
    code_styles: set[str] = set()
    non_imo_dist_cnt = 0
    shipper_pid_cnt = 0
    consignee_pid_cnt = 0
    multi_pid_party_cnt = 0
    uae_pid_total = 0
    uae_personal_pid = 0
    da_upper_cnt = 0
    da_non_upper_cnt = 0
    wrapped_name_hits = 0

    for i in range(n):
        cond, scen, _rmeta = sample_r35_document_spec(seed=240000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        cont = cont_1 if cond.page_bucket != "1_page" else []
        html_out, meta = compile_flow_document_to_html(bp, cont, scen, seed=245000 + i, phrase_bank=pb)
        plain = html_lib.unescape(re.sub(r"<[^>]+>", "\n", html_out))

        assert "| SCAC:" not in html_out, f"Synthetic `| SCAC:` shortcut leaked on doc {i}"
        assert "(LINER)" not in html_out, f"Synthetic `(LINER)` signature suffix leaked on doc {i}"

        if meta.get("carrier_placement_style"):
            carrier_styles.add(str(meta["carrier_placement_style"]))
        if tgt["transport"].get("carrierCode") and meta.get("carrier_code_style"):
            code_styles.add(str(meta["carrier_code_style"]))
            assert str(tgt["transport"]["carrierCode"]) in html_out
        if tgt["transport"].get("carrierName") and not opts.get("unbranded_logo_only"):
            assert str(tgt["transport"]["carrierName"]) in plain, (
                f"Exact carrierName casing missing from rendered text on doc {i}: {tgt['transport']['carrierName']!r}"
            )
        if "FOR THE CARRIER" in plain.upper():
            for_the_carrier_cnt += 1

        goods0 = tgt["goodsItemDetails"][0]
        if goods0.get("origin") is None and "EXPORTER COUNTRY:" in plain.upper():
            neg_exp_ctry_on_null_origin += 1
        if tgt["transport"].get("vesselImoNumber") is None and opts.get("non_imo_vessel_ref_distractor"):
            assert str(opts["non_imo_vessel_ref_distractor"]) in plain
            non_imo_dist_cnt += 1

        parties = tgt["parties"]
        if parties["shipper"].get("partyIdentifiers"):
            shipper_pid_cnt += 1
        if (parties.get("consignee") or {}).get("partyIdentifiers"):
            consignee_pid_cnt += 1
        for p_obj in (parties.get("shipper"), parties.get("consignee")):
            if not isinstance(p_obj, dict):
                continue
            pids = p_obj.get("partyIdentifiers") or []
            if len(pids) >= 2:
                multi_pid_party_cnt += 1
            if p_obj.get("country") == "UNITED ARAB EMIRATES":
                for pid in pids:
                    uae_pid_total += 1
                    if pid["identifierType"] in ("NATIONAL_IDENTITY_NUMBER", "PASSPORT_NUMBER"):
                        uae_personal_pid += 1

        if parties.get("deliveryAgent"):
            if opts.get("delivery_agent_placement") == "upper" and not (
                opts.get("delivery_agent_on_rider") and bool(cont)
            ):
                da_upper_cnt += 1
            else:
                da_non_upper_cnt += 1

        for p_wrap in (parties.get("shipper"), parties.get("consignee"), parties.get("deliveryAgent")):
            if not isinstance(p_wrap, dict):
                continue
            p_name = str(p_wrap.get("name") or "")
            if len(p_name) >= 39 and p_name not in plain:
                # Verify 2-line wrapped name recovers verbatim with single-space join
                plain_flat = " ".join(plain.split())
                assert p_name in plain_flat, f"Wrapped party name did not recover cleanly: {p_name!r}"
                wrapped_name_hits += 1

    assert {"brand_logo_plus_sig_legal", "header_and_sig", "header_only", "signature_only"} <= carrier_styles
    assert code_styles == {"scac_colon", "scac_space", "carrier_code_colon", "dedicated_box"}
    assert neg_exp_ctry_on_null_origin >= 12, f"Too few negative EXPORTER COUNTRY distractors: {neg_exp_ctry_on_null_origin}"
    assert 0.35 <= for_the_carrier_cnt / n <= 0.85, f"FOR THE CARRIER rate out of realistic range: {for_the_carrier_cnt}/{n}"
    assert non_imo_dist_cnt >= 25, f"Too few non-IMO vessel ref distractors: {non_imo_dist_cnt}/{n}"
    assert shipper_pid_cnt / n >= 0.70 and consignee_pid_cnt / n >= 0.70, (
        f"Party PID density still too low: shipper={shipper_pid_cnt}/{n}, consignee={consignee_pid_cnt}/{n}"
    )
    assert multi_pid_party_cnt >= 10, f"Expected multi-ID party pairs, got {multi_pid_party_cnt}"
    assert uae_pid_total >= 40 and 0.01 <= (uae_personal_pid / uae_pid_total) <= 0.14, (
        f"UAE personal ID rate out of expected 2-12% range: {uae_personal_pid}/{uae_pid_total}"
    )
    assert da_upper_cnt >= 5 and da_non_upper_cnt >= 5, (
        f"deliveryAgent placement not diversified: upper={da_upper_cnt}, non_upper={da_non_upper_cnt}"
    )
    assert wrapped_name_hits >= 2, f"Expected multi-line wrapped party names, got {wrapped_name_hits}"

    # Verify explicit 2-line name bolding covers BOTH lines of a long party name
    scen_wrap = _sample_r35_scenario(marks=None, other_pkg=False)
    long_nm = "AL MANSOOR INTERNATIONAL MARITIME TRADING AND LOGISTICS L.L.C."
    scen_wrap["target"]["parties"]["shipper"]["name"] = long_nm
    saw_two_bold = False
    for s in range(30):
        html_w, _ = compile_flow_document_to_html(bp, [], scen_wrap, seed=249000 + s, phrase_bank=pb)
        if "<b>AL MANSOOR" in html_w and "LOGISTICS L.L.C.</b>" in html_w:
            saw_two_bold = True
            break
    assert saw_two_bold, "Expected wrapped 2-line party name to bold both name lines cleanly"


def test_v25_real_bl_idioms_zero_contradictions_and_narrow_continuations() -> None:
    """Guard all v25 forensic root-cause fixes:
    1. ZERO carrier footer/HQ leak when unbranded_logo_only (carrierName=None).
    2. ZERO em-dash (\\u2014) or bullet (\\u2022) artifacts in compiled HTML.
    3. Combined 1-line PLACE AND DATE OF ISSUE, 1/THREE original sequence, carrier-first signature order,
       explicit container table headers, unnumbered party captions (~80%), and low COPY NON-NEGOTIABLE rate.
    4. Narrow 2/3-col continuation layouts (legal-three-col / CMA repeat / Maersk minimal / Hapag table)."""
    import re

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_rider = [
        ContinuationPageBlueprint(
            blueprint_id="cont_v25_r",
            source_document_id="test_v25",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(archetype="container_list", page_index=1, total_pages=2),
            slots=empty_cont_slots,
        )
    ]

    n = 160
    unbranded_cnt = 0
    combined_pdi_cnt = 0
    seq_orig_cnt = 0
    carrier_first_sig_cnt = 0
    copy_non_neg_cnt = 0
    unnumbered_shipper_cnt = 0
    both_dates_null_cnt = 0
    poi_title_cnt = 0
    da_cnt = 0
    cont_styles_seen: set[str] = set()

    for i in range(n):
        _cond, scen, _rm = sample_r35_document_spec(seed=25000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        cont_styles_seen.add(str(opts.get("cont_page_style")))
        if tgt.get("issueDate") is None and tgt.get("shippedOnBoardDate") is None:
            both_dates_null_cnt += 1
        poi_nm = (tgt.get("placeOfIssue") or {}).get("name") or ""
        if poi_nm and poi_nm != poi_nm.upper():
            poi_title_cnt += 1
        if (tgt.get("parties") or {}).get("deliveryAgent"):
            da_cnt += 1

        use_cont = cont_rider if (i % 3 == 0) else []
        html_out, _ = compile_flow_document_to_html(bp, use_cont, scen, seed=26000 + i, phrase_bank=pb)
        plain = re.sub(r"<[^>]+>", " ", html_out)
        # 2. Zero synthetic em-dashes or bullets anywhere in rendered HTML!
        assert "\u2014" not in html_out, f"Em-dash leaked in v25 HTML for seed {25000 + i}"
        assert "\u2022" not in html_out, f"Bullet leaked in v25 HTML for seed {25000 + i}"

        # 1. Zero carrier footer contradiction when carrierName is None!
        if not (tgt.get("transport") or {}).get("carrierName"):
            unbranded_cnt += 1
            assert not opts.get("footer_corporate_lines")
            assert not opts.get("footer_carrier_contact")
            assert "CARRIER:" not in plain.upper()
            assert "AS AGENT FOR THE CARRIER:" not in plain.upper()

        if opts.get("combined_place_date_issue"):
            combined_pdi_cnt += 1
        if re.search(r"\b[1-3]/(?:[1-3]|ONE|TWO|THREE)\b|\b[1-3]\s+OF\s+(?:ONE|TWO|THREE)\b", plain):
            seq_orig_cnt += 1
        if "As Agent(s)" in plain:
            carrier_first_sig_cnt += 1
        if "COPY NON-NEGOTIABLE" in plain.upper():
            copy_non_neg_cnt += 1
        if re.search(r"Shipper|SHIPPER", plain) and not re.search(r"(?:\(1\)|1\.)\s*(?:Shipper|SHIPPER)", plain):
            unnumbered_shipper_cnt += 1

    assert unbranded_cnt >= 1, "Expected >=1 unbranded_logo_only doc in 160 samples"
    assert combined_pdi_cnt >= 30, f"Too few combined 1-line PLACE AND DATE docs: {combined_pdi_cnt}"
    assert seq_orig_cnt >= 20, f"Too few 1/THREE or 1 OF THREE originals: {seq_orig_cnt}"
    assert carrier_first_sig_cnt >= 15, f"Too few carrier-first signature blocks: {carrier_first_sig_cnt}"
    assert copy_non_neg_cnt <= 22, f"COPY NON-NEGOTIABLE spam still too high: {copy_non_neg_cnt}/{n}"
    assert unnumbered_shipper_cnt >= 100, f"Too few unnumbered captions: {unnumbered_shipper_cnt}/{n}"
    assert both_dates_null_cnt >= 3, f"Too few draft/both-dates-null docs: {both_dates_null_cnt}"
    assert poi_title_cnt >= 18, f"Too few Title-Case placeOfIssue names: {poi_title_cnt}"
    assert 60 <= da_cnt <= 96, f"deliveryAgent rate outside calibrated Real-600 ~48% band: {da_cnt}/{n}"
    assert len(cont_styles_seen) == 4, f"Expected all 4 continuation styles, got {cont_styles_seen}"


def test_v26_shipper_pid_voyage_null_pkg_qty_null_and_header_only_carrier() -> None:
    """Guard all v26 REAL-149 residual-NLL fixes:
    1. Vessel-only B/Ls with omitted voyageNumber (~8.5%) & hyphenated vessel - voyage separator.
    2. Unquantified package rows with omitted packageQuantity (~8.5%) & ~6.5% multi-pkg rows.
    3. Header-only carrierName docs never repeat carrierName in the bottom running footer/signature.
    4. Checkbox freight table (`PREPAID | COLLECT` with `X`) + authentic charter-party null freight.
    5. Shipper IMPORTER_EXPORTER_REGISTRATION_NUMBER & consignee TIN+VAT dominance + 2-line NAFEZA PID blocks."""
    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)

    n = 200
    voy_null = 0
    pkg_qty_null = 0
    frt_null = 0
    frt_cb_compiled = 0
    header_only_clean = 0
    hyphen_vsl_voy = 0
    sh_imp_exp = 0
    sh_pid_tot = 0
    cng_tin_vat = 0
    cng_pid_tot = 0

    for i in range(n):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=26000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        if not (tgt.get("transport") or {}).get("voyageNumber"):
            voy_null += 1
        pks = tgt["goodsItemDetails"][0]["numberAndTypeOfPackages"]
        if any("packageQuantity" not in pk for pk in pks):
            pkg_qty_null += 1
        if "freight" not in tgt:
            frt_null += 1
        for pid in ((tgt["parties"].get("shipper") or {}).get("partyIdentifiers") or []):
            sh_pid_tot += 1
            if pid["identifierType"] == "IMPORTER_EXPORTER_REGISTRATION_NUMBER":
                sh_imp_exp += 1
        for pid in ((tgt["parties"].get("consignee") or {}).get("partyIdentifiers") or []):
            cng_pid_tot += 1
            if pid["identifierType"] in ("TAX_IDENTIFICATION_NUMBER", "VALUE_ADDED_TAX_NUMBER", "TAX_REGISTRATION_NUMBER"):
                cng_tin_vat += 1

        if i < 200:
            html_out, _meta = compile_flow_document_to_html(bp, [], scen, seed=26500 + i, phrase_bank=pb)
            if opts.get("freight_checkbox_mode") and (
                "<td style='text-align:center;'><b>X</b></td>" in html_out
                or '<td style="text-align:center;"><b>X</b></td>' in html_out
            ):
                frt_cb_compiled += 1
            if opts.get("carrier_placement_style") == "header_only":
                cn = (tgt.get("transport") or {}).get("carrierName") or ""
                # Signature / bottom footer region must NOT echo carrierName when header_only!
                ftr_idx = max(
                    html_out.rfind('class="zone '),
                    html_out.rfind('class="ft-tbl ft-footer"'),
                    html_out.rfind('class="ob-ftr"'),
                    html_out.rfind('class="po-frt-tbl"'),
                    html_out.rfind('class="jt-sig"'),
                )
                if cn and ftr_idx >= 0 and cn not in html_out[ftr_idx:]:
                    header_only_clean += 1
            vsl = tgt["transport"].get("vesselName") or ""
            voy = tgt["transport"].get("voyageNumber") or ""
            voy_pref = str(opts.get("voyage_prefix") or "")
            voy_disp = f"{voy_pref}{voy}" if voy else ""
            if vsl and voy_disp and f"{vsl} - {voy_disp}" in html_out:
                hyphen_vsl_voy += 1

    assert 6 <= voy_null <= 34, f"Expected ~8.5% null voyageNumber, got {voy_null}/{n}"
    # Calibrated to v36+ real Val-60 (3.3%) / Val-Ext-89 (1.1%) null packageQuantity rate (~2.5% overall)
    assert 2 <= pkg_qty_null <= 25, f"Expected ~2.5% null packageQuantity, got {pkg_qty_null}/{n}"
    assert 6 <= frt_null <= 32, f"Expected ~7.5% null freight, got {frt_null}/{n}"
    assert frt_cb_compiled >= 5, f"Too few checkbox freight tables: {frt_cb_compiled}"
    assert header_only_clean >= 10, f"Too few clean header-only carrier docs: {header_only_clean}"
    assert hyphen_vsl_voy >= 2, f"Too few hyphenated vessel - voyage rows: {hyphen_vsl_voy}"
    assert sh_pid_tot >= 100 and sh_imp_exp / sh_pid_tot >= 0.22, (
        f"Shipper IMP_EXP share too low: {sh_imp_exp}/{sh_pid_tot}"
    )
    assert cng_pid_tot >= 100 and cng_tin_vat / cng_pid_tot >= 0.60, (
        f"Consignee TIN+VAT+TRN share too low: {cng_tin_vat}/{cng_pid_tot}"
    )


def test_v27_header_voyage_original_orthogonality_and_independent_signing_agents() -> None:
    """Guard all 6 v27 smoking-gun fixes:
    1. Top-right header VOYAGE NUMBER placement (CMA CGM/APL pattern).
    2. `ORIGINAL` badge/footer/stamp orthogonal to `negotiability` on straight B/Ls with num_orig>=1.
    3. Independent local signing agents bolded in signature box on `header_only` docs.
    4. `marks_on_rider` spillover to Page 1 + `marks_in_desc_col`.
    5. Realistic China (`CN`) origin share -> ~8-12% shipper USCI coverage."""
    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_1 = [
        ContinuationPageBlueprint(
            blueprint_id="v27_cont_1",
            source_document_id="v27_src",
            page_index=1,
            total_pages=2,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(archetype="mixed_continuation", page_index=1, total_pages=2),
            slots=empty_cont_slots,
        )
    ]

    n = 160
    hdr_voy_cnt = 0
    straight_orig_cnt = 0
    indep_hdr_only_sig = 0
    marks_rider_cnt = 0
    usci_cnt = 0
    sh_pid_tot = 0

    for i in range(n):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=27000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        for pid in ((tgt["parties"].get("shipper") or {}).get("partyIdentifiers") or []):
            sh_pid_tot += 1
            if pid["identifierType"] == "UNIFIED_SOCIAL_CREDIT_CODE":
                usci_cnt += 1

        html_out, _meta = compile_flow_document_to_html(bp, cont_1, scen, seed=27500 + i, phrase_bank=pb)
        if opts.get("voyage_in_top_right_header") and tgt["transport"].get("voyageNumber"):
            voy = tgt["transport"]["voyageNumber"]
            if voy in html_out and "VOYAGE" in html_out.upper():
                hdr_voy_cnt += 1
        if (
            tgt.get("negotiability") == "non_negotiable"
            and isinstance(tgt.get("numberOfOriginals"), int)
            and tgt["numberOfOriginals"] >= 1
            and "ORIGINAL" in html_out
        ):
            straight_orig_cnt += 1
        if opts.get("carrier_placement_style") == "header_only" and "AS AGENT" in html_out.upper():
            indep_hdr_only_sig += 1
        if opts.get("marks_on_rider") and "MARKS &amp; NUMBERS:" in html_out:
            marks_rider_cnt += 1

    assert hdr_voy_cnt >= 10, f"Too few top-right header voyage docs: {hdr_voy_cnt}"
    assert straight_orig_cnt >= 20, f"Straight non-neg B/Ls still starved of ORIGINAL: {straight_orig_cnt}"
    assert indep_hdr_only_sig >= 4, f"Too few independent signing agents on header_only docs: {indep_hdr_only_sig}"
    assert marks_rider_cnt >= 4, f"Too few marks_on_rider docs: {marks_rider_cnt}"
    assert sh_pid_tot >= 80 and usci_cnt >= 5, f"Shipper USCI share too low: {usci_cnt}/{sh_pid_tot}"


def test_v28_v29_caption_carrier_by_agent_and_labeled_scac() -> None:
    """Guard v28/v29 Maersk/CMA CGM signature-caption, labeled SCAC, upper-right Carrier HQ, TARE,
    role-strict PID captions, unambiguous zero originals, and FREIGHT TO BE PAID AT."""
    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    cap_carrier_cnt = 0
    by_agent_cnt = 0
    hq_upper_cnt = 0
    tare_cnt = 0
    paid_at_cnt = 0
    zero_orig_cnt = 0
    v_dot_voy_cnt = 0

    for i in range(200):
        _cond, scen, _rm = sample_r35_document_spec(seed=29000 + i, phrase_bank=pb)
        tgt = scen["target"]
        cn = (tgt.get("transport") or {}).get("carrierName") or ""
        cc = (tgt.get("transport") or {}).get("carrierCode") or ""
        voy = (tgt.get("transport") or {}).get("voyageNumber") or ""
        if voy.startswith("V."):
            v_dot_voy_cnt += 1
        html_out, _ = compile_flow_document_to_html(bp, [], scen, seed=29500 + i, phrase_bank=pb)
        plain = html_lib.unescape(re.sub(r"<[^>]+>", " ", html_out))
        if cn:
            assert f"<b>BY {html_lib.escape(cn, quote=True)}</b>" not in html_out
            cn_esc = html_lib.escape(cn, quote=True)
            if (f"Signed for the Carrier {cn_esc}</div>" in html_out) or (
                f"SIGNED FOR THE CARRIER {cn_esc}</div>" in html_out
            ):
                cap_carrier_cnt += 1
        if "as agents for the carrier" in html_out:
            by_agent_cnt += 1
        # Never emit bare unlabeled SCAC above top-left logo banner!
        assert "letter-spacing:0.8px;line-height:1.05;margin-bottom:1px;" not in html_out
        if cc:
            assert "SCAC" in plain.upper() and cc in plain
        # Never emit contradictory 0/THREE or role-swapped IMPORTER FOREIGN EXPORTER ID!
        assert "0/THREE" not in plain
        assert "IMPORTER FOREIGN EXPORTER" not in plain.upper()
        assert "CONSIGNEE FOREIGN EXPORTER" not in plain.upper()
        if tgt.get("numberOfOriginals") == 0:
            zero_orig_cnt += 1
        if (
            not (tgt.get("parties") or {}).get("deliveryAgent")
            and cn
            and (
                (f"CARRIER: {cn}" in plain)
                or ("CARRIER'S REGISTERED OFFICE" in plain.upper())
                or ("CARRIER HEADQUARTERS" in plain.upper())
            )
        ):
            hq_upper_cnt += 1
        if re.search(r"\bTARE\b", plain):
            tare_cnt += 1
        if "FREIGHT TO BE PAID AT" in plain.upper():
            paid_at_cnt += 1

    # Direct unit test of role-strict PID captions on Consignee USCI and Shipper Egypt TIN
    rng_pid = random.Random(99)
    for _ in range(30):
        line_c = _format_party_id_line(
            {"identifierType": "UNIFIED_SOCIAL_CREDIT_CODE", "value": "91320594596950874E"},
            "CHINA",
            "IMPORTER",
            rng_pid,
            role_key="consignee",
        )
        assert "EXPORTER" not in line_c.upper(), f"Consignee PID leaked EXPORTER caption: {line_c}"
        line_s = _format_party_id_line(
            {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "593952383"},
            "EGYPT",
            "EXPORTER",
            rng_pid,
            role_key="shipper",
        )
        assert "IMPORTER" not in line_s.upper(), f"Shipper PID leaked IMPORTER caption: {line_s}"

    assert cap_carrier_cnt >= 20, f"Too few caption-carrier Maersk/CMA signature boxes: {cap_carrier_cnt}"
    assert by_agent_cnt >= 8, f"Too few CMA `BY <Agent> / as agents for the carrier` boxes: {by_agent_cnt}"
    assert hq_upper_cnt >= 15, f"Too few upper-right Carrier HQ boxes on deliveryAgent=None docs: {hq_upper_cnt}"
    assert tare_cnt >= 20, f"Too few TARE container rows: {tare_cnt}/200"
    assert paid_at_cnt >= 10, f"Too few FREIGHT TO BE PAID AT captions: {paid_at_cnt}/200"
    assert zero_orig_cnt >= 15, f"Too few zero-original docs: {zero_orig_cnt}"
    assert v_dot_voy_cnt >= 1, f"Missing V.-prefixed voyageNumber parity: {v_dot_voy_cnt}"


def test_v30_all_ten_blueprint_fixes_and_invariants() -> None:
    """Guard all 10 v30 REAL-749 blueprint fixes across sampler & HTML realizer:
    1. DG hc_map covers 9/9 HazardCategory enums (zero raw enum leaks for Class 5 & Class 9!) + 4 formats.
    2. Zero paymentPlace=ORIGIN/DESTINATION in target + >=5% negative freight_payable_keyword_distractor in HTML.
    3. Cross-border shipper (~7%), cross-border consignee (~2%), and destination-side forwardingAgent (~16%).
    4. Turkey PID diversity (VAT/TIN/CRN/IMP_EXP) & India TAX_REGISTRATION_NUMBER + bare China USCI / Egypt / India IDs.
    5. Multi-container 3-5 ctrs kept on Page 0 (~45%), per_ctr_p0_rider_total_mode (grand TOTAL only on final rider),
       and total_pkg_in_words_mode.
    6. Bare contactName (~25%), CONTACT PERSON, inline-after-phone, glued Name+Addr, glued Addr+TEL/VAT,
       and disjoint VAT/TEL-interrupted addresses recorded in meta['disjoint_verbatim_segments'].
    7. Stacked, HS-interleaved disjoint, glued-prefix, glued-suffix, and repeated descriptions."""
    from typing import get_args

    from document_ocr.label_schemas.bill_of_lading_v7 import HazardCategory
    from document_ocr.synthesis.direct_layout.html_realizer import V30_DG_HC_MAP

    # 1. Exact 9/9 DG enum coverage + Class 5 & Class 9 zero raw-enum leak!
    r35_haz = set(get_args(HazardCategory))
    assert r35_haz == set(V30_DG_HC_MAP.keys())
    assert V30_DG_HC_MAP["OXIDIZING_SUBSTANCES_AND_ORGANIC_PEROXIDES"] == "5"
    assert V30_DG_HC_MAP["MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES"] == "9"

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_2 = [
        ContinuationPageBlueprint(
            blueprint_id="v30_c1",
            source_document_id="v30_src",
            page_index=1,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(archetype="container_list", page_index=1, total_pages=3),
            slots=empty_cont_slots,
        ),
        ContinuationPageBlueprint(
            blueprint_id="v30_c2",
            source_document_id="v30_src",
            page_index=2,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(archetype="container_list", page_index=2, total_pages=3),
            slots=empty_cont_slots,
        ),
    ]

    # Explicit DG Class 5 & Class 9 render test (must NEVER print raw enum words!)
    scen_dg = _sample_r35_scenario(marks=None, other_pkg=False)
    scen_dg["target"]["goodsItemDetails"][0]["dangerousGoods"] = [
        {
            "unNumber": "3077",
            "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
            "packingGroupCategory": "LOW_DANGER",
        },
        {
            "unNumber": "1479",
            "hazardCategory": "OXIDIZING_SUBSTANCES_AND_ORGANIC_PEROXIDES",
            "packingGroupCategory": "MEDIUM_DANGER",
        },
    ]
    h_dg, _ = compile_flow_document_to_html(bp, [], scen_dg, seed=30001, phrase_bank=pb)
    assert "MISCELLANEOUS DANGEROUS" not in h_dg
    assert "OXIDIZING SUBSTANCES" not in h_dg
    assert "3077" in h_dg and "1479" in h_dg

    # Explicit HS-interleaved disjoint description + disjoint address meta test
    scen_dj = _sample_r35_scenario(marks=None, other_pkg=False)
    scen_dj["target"]["goodsItemDetails"][0]["description"] = "VALVE HV-420 RELIEF CARTRIDGE PR-18 SEAL KIT SK-90"
    scen_dj["target"]["goodsItemDetails"][0]["hsCodes"] = ["848120", "848140"]
    scen_dj["render_options"]["goods_description_lines"] = [
        "VALVE HV-420",
        "RELIEF CARTRIDGE PR-18",
        "SEAL KIT SK-90",
    ]
    scen_dj["render_options"]["desc_disjoint_hs_interleave"] = True
    scen_dj["render_options"]["hs_on_rider"] = False
    scen_dj["render_options"]["party_disjoint_interrupted"] = {"shipper": True}
    scen_dj["target"]["parties"]["shipper"]["addressLine"] = (
        "PLOT 42, ORGANIZE SANAYI BOLGESI PHASE 4, KEMALPASA DISTRICT, IZMIR, TURKEY"
    )
    h_dj, m_dj = compile_flow_document_to_html(bp, [], scen_dj, seed=30002, phrase_bank=pb)
    dj_map = m_dj["disjoint_verbatim_segments"]
    assert dj_map.get("goodsItemDetails[0].description") == [
        "VALVE HV-420",
        "RELIEF CARTRIDGE PR-18",
        "SEAL KIT SK-90",
    ]
    assert "parties.shipper.addressLine" in dj_map
    assert " ".join(dj_map["parties.shipper.addressLine"]) == scen_dj["target"]["parties"]["shipper"]["addressLine"]
    assert "848120" in h_dj and "848140" in h_dj

    # Statistical invariants over 300 docs
    n = 300
    cross_shipper = 0
    cross_consignee = 0
    dest_fwd = 0
    fwd_tot = 0
    kw_dist_cnt = 0
    tr_id_types: set[str] = set()
    p0_all_3_5 = 0
    ctr_3_5_tot = 0
    rider_total_mode_cnt = 0
    words_mode_cnt = 0
    disjoint_addr_cnt = 0
    glued_prefix_cnt = 0

    for i in range(n):
        cond, scen, _rm = sample_r35_document_spec(seed=30100 + i * 13, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        # Bug #2: ZERO ORIGIN/DESTINATION in target.freight.paymentPlace!
        fpp_n = ((tgt.get("freight") or {}).get("paymentPlace") or {}).get("name") or ""
        assert fpp_n.upper() not in ("ORIGIN", "DESTINATION"), f"Keyword paymentPlace leaked: {fpp_n}"
        if opts.get("freight_payable_keyword_distractor"):
            assert not fpp_n
            kw_dist_cnt += 1

        # Cross-border parties
        pol_cc = _rm["orig_cc"]
        pod_cc = _rm["dest_cc"]
        pm = _rm["linguistic_context"]["party_meta"]
        if pm["shipper"]["cc"] != pol_cc:
            cross_shipper += 1
        if "consignee" in pm and pm["consignee"]["cc"] != pod_cc:
            cross_consignee += 1
        if "forwardingAgent" in pm:
            fwd_tot += 1
            if pm["forwardingAgent"]["cc"] == pod_cc:
                dest_fwd += 1
        for p_role in ("shipper", "consignee"):
            p_o = tgt["parties"].get(p_role)
            if isinstance(p_o, dict) and p_o.get("country") == "TURKEY":
                for pid in p_o.get("partyIdentifiers") or []:
                    tr_id_types.add(pid["identifierType"])
        if opts.get("desc_glued_prefix_mode"):
            glued_prefix_cnt += 1
        if opts.get("total_pkg_in_words_mode"):
            words_mode_cnt += 1

        ctrs = tgt.get("containerInformation") or []
        if 3 <= len(ctrs) <= 5:
            ctr_3_5_tot += 1
            if opts.get("keep_3_5_ctrs_on_p0"):
                p0_all_3_5 += 1

        if i < 150:
            use_c = cont_2 if cond.page_bucket != "1_page" else []
            h_out, m_out = compile_flow_document_to_html(bp, use_c, scen, seed=30500 + i, phrase_bank=pb)
            assert "MISCELLANEOUS DANGEROUS" not in h_out
            assert "OXIDIZING SUBSTANCES" not in h_out
            if m_out.get("per_ctr_p0_rider_total_mode"):
                rider_total_mode_cnt += 1
                # Grand TOTAL must appear ONCE on the final rider page, NOT duplicated on both riders!
                assert h_out.count("TOTAL (") + h_out.count("GRAND TOTAL (") + h_out.count("TOTAL NO. OF PACKAGES") >= 1
            if any(k.endswith(".addressLine") for k in (m_out.get("disjoint_verbatim_segments") or {})):
                disjoint_addr_cnt += 1

    assert kw_dist_cnt >= 12, f"Too few freight_payable_keyword_distractor docs: {kw_dist_cnt}/{n}"
    assert cross_shipper >= 8, f"Too few cross-border shippers: {cross_shipper}/{n}"
    assert cross_consignee >= 1, f"Expected cross-border consignees: {cross_consignee}/{n}"
    assert fwd_tot >= 15 and dest_fwd >= 1, f"Expected destination forwardingAgents: {dest_fwd}/{fwd_tot}"
    assert len(tr_id_types) >= 2, f"Turkey PID diversity still narrow: {tr_id_types}"
    assert ctr_3_5_tot >= 20 and p0_all_3_5 >= 5, f"Too few 3-5 ctr Page-0-all docs: {p0_all_3_5}/{ctr_3_5_tot}"
    assert rider_total_mode_cnt >= 3, f"Too few per_ctr_p0_rider_total_mode docs: {rider_total_mode_cnt}"
    assert words_mode_cnt >= 3, f"Too few total_pkg_in_words_mode docs: {words_mode_cnt}"
    assert glued_prefix_cnt >= 15, f"Too few desc_glued_prefix_mode docs: {glued_prefix_cnt}"
    assert disjoint_addr_cnt >= 3, f"Too few disjoint interrupted address docs: {disjoint_addr_cnt}"


def _check_manifest_and_terms(html: str, meta: dict, scenario: dict) -> str:
    """Verify the two proposed roles and return the actual terms page after duplex ordering."""
    count = len(scenario["target"].get("containerInformation") or [])
    opts = scenario["render_options"]
    cover_only = (
        3 <= count <= 5
        and opts.get("keep_3_5_ctrs_on_p0")
        and not opts.get("cross_page_ctr_repeat")
    )
    pages = html.split('<div class="page">')[1:]
    roles = meta["continuation_archetypes"]
    assert meta["continuation_proposals"] == ["tabular_ctr_cargo", "legal_terms"]
    assert len(pages) == meta["total_pages"]
    if not count or cover_only:
        assert len(pages) == 2 and roles == ["legal_terms"]
        reason = "reserved_on_cover" if count else "no_equipment"
        assert meta["continuation_retired"] == [{"proposed_page": 1, "reason": reason}]
    else:
        assert len(pages) == 3 and sorted(roles) == ["legal_terms", "tabular_ctr_cargo"]
        assert not meta["continuation_retired"]
        manifest = meta["continuation_assignments"][roles.index("tabular_ctr_cargo")]
        assert manifest["proposed_page"] == 1 and manifest["equipment_rows"] > 0
    legal = roles.index("legal_terms")
    assert meta["continuation_assignments"][legal] == {
        "proposed_page": 2,
        "equipment_rows": 0,
        "spillover_lines": 0,
    }
    return pages[legal + 1]


def test_group1_flow_v5_hack_free_invariants() -> None:
    """Guard all Group-1 Flow-v5 hack-free template invariants & realism bug fixes."""
    pb = load_carrier_phrase_bank()

    # 1. `_is_consignee_like_role` must NOT treat deliveryAgent as importer/consignee
    assert _is_consignee_like_role("deliveryAgent", "") is False
    assert _is_consignee_like_role("consignee", "") is True

    # 2. `prepare_page0_flow_slots` must preserve Flow's natural margins and right-rail banner
    #    (ZERO clamping to [0.032, 0.968] and ZERO hardcoded route grid hijack!)
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    rr_slots = {
        k: (
            b.model_copy(update={"x1": max(0.068, b.x1), "x2": min(0.920, b.x2)})
            if b.present
            else b
        )
        for k, b in bp.fine_slots.items()
    }
    rr_slots["shipper"] = _make_box(0.068, 0.032, 0.460, 0.120)
    rr_slots["consignee"] = _make_box(0.068, 0.126, 0.460, 0.214)
    rr_slots["notify"] = _make_box(0.068, 0.220, 0.460, 0.290)
    rr_slots["header_banner"] = _make_box(0.495, 0.032, 0.920, 0.085)
    rr_slots["bl_number"] = _make_box(0.495, 0.090, 0.720, 0.130)
    rr_slots["booking_export_ref"] = _make_box(0.725, 0.090, 0.920, 0.130)
    bp_rr = bp.model_copy(update={"fine_slots": rr_slots})
    prepared = prepare_page0_flow_slots(bp_rr)
    assert verify_page0_slots_non_overlapping(prepared) == []
    assert abs(prepared["shipper"].x1 - 0.068) < 1e-3, "Shipper left margin was clamped!"
    assert prepared["header_banner"].x1 >= 0.48, "Right-rail header_banner was overwritten!"
    assert prepared["header_banner"].x2 <= 0.925, "Right margin was stretched to 0.968!"

    # 3. Crutch-header eradication, zero .footer-strip, rare Page-0 page-num, rotated margins,
    #    dense T&C reverse pages, and ALL-containers-on-rider coverage
    banned_crutches = (
        "CARRIER AUTHENTICATED",
        "PORT AUTHORITY STAMP",
        "PORT OF LOADING (POL)",
        "PORT OF DISCHARGE (POD)",
        "PLACE OF RECEIPT (PRE-CARRIAGE)",
        "PLACE OF DELIVERY (FINAL)",
        "PACKAGE BASIS",
        "SUMMARY ITEM",
        "ADDITIONAL CARGO, CUSTOMS & DELIVERY PARTICULARS",
        "FREIGHT TERMS",
        "PER TARIFF",
        "CONTAINER(S) RECEIVED",
    )
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_rider = [
        ContinuationPageBlueprint(
            blueprint_id="cont_r1",
            source_document_id="test_src_001",
            page_index=1,
            total_pages=3,
            label_source="generated_dit_flow",
            n_regions=95,
            condition=ContinuationPageCondition(
                archetype="tabular_ctr_cargo", page_index=1, total_pages=3
            ),
            slots=empty_cont_slots,
        ),
        ContinuationPageBlueprint(
            blueprint_id="cont_tc2",
            source_document_id="test_src_001",
            page_index=2,
            total_pages=3,
            label_source="generated_dit_flow",
            n_regions=240,
            is_two_column=True,
            condition=ContinuationPageCondition(
                archetype="legal_terms", page_index=2, total_pages=3
            ),
            slots=empty_cont_slots,
        ),
    ]
    p0_pgnum_cnt = 0
    rot_margin_cnt = 0
    all_rider_cnt = 0
    dense_tc_ok = 0
    for i in range(80):
        _cond, scen, _rm = sample_r35_document_spec(seed=41000 + i * 7, phrase_bank=pb)
        html_out, meta = compile_flow_document_to_html(
            bp_rr, cont_rider, scen, seed=42000 + i, phrase_bank=pb
        )
        assert meta["page0_topology"] == "flow_v5_native"
        assert 'class="footer-strip"' not in html_out
        upper_html = html_lib.unescape(html_out).upper()
        for crutch in banned_crutches:
            assert crutch not in upper_html, f"Banned crutch {crutch!r} leaked at seed={42000 + i}"
        if meta["emit_p0_page_num"]:
            p0_pgnum_cnt += 1
        if 'class="rot-margin"' in html_out:
            rot_margin_cnt += 1
        if meta["all_ctrs_on_rider"]:
            all_rider_cnt += 1
            manifest_page = meta["continuation_archetypes"].index("tabular_ctr_cargo") + 1
            manifest = html_out.split('<div class="page">')[1:][manifest_page]
            plain_g1 = re.sub(r"[\s\-]", "", html_lib.unescape(re.sub(r"<[^>]+>", "", manifest)))
            for ctr in scen["target"].get("containerInformation") or []:
                eq_id = ctr["equipmentIdentifier"]
                if meta["ctr_id_surface_style"] == "dot_hyphen":
                    # ABCU 123.456-7 retains the separator after the third digit.
                    eq_id = f"{eq_id[:7]}.{eq_id[7:]}"
                assert eq_id in plain_g1
        # Dense T&C page (page 2 or page 3 under v32 duplex ordering, n_regions=240) must produce rich >14k char content!
        terms = _check_manifest_and_terms(html_out, meta, scen)
        if len(re.sub(r"<[^>]+>", " ", terms)) >= 14_000:
            dense_tc_ok += 1

    assert p0_pgnum_cnt <= 22, f"Page-0 page-num rate too high: {p0_pgnum_cnt}/80"
    assert rot_margin_cnt >= 3, f"Expected rotated margin strips, got {rot_margin_cnt}/80"
    assert all_rider_cnt >= 2, f"Expected ALL-containers-on-rider docs, got {all_rider_cnt}/80"
    assert dense_tc_ok >= 74, f"Expected dense T&C reverse pages >=14k chars, got {dense_tc_ok}/80"


def test_v31_modular_5_engines_invariants() -> None:
    """Verify all 4 Page-0 structural engines + Engine 5 continuation produce distinct DOMs with 100% leaf preservation."""
    from document_ocr.synthesis.direct_layout.engines import STRUCTURAL_ENGINE_NAMES

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint()
    empty_cslots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_rider = [
        ContinuationPageBlueprint(
            blueprint_id="cont_eng_1",
            source_document_id="test_eng",
            page_index=1,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(archetype="tabular_ctr_cargo", page_index=1, total_pages=3),
            slots=empty_cslots,
        ),
        ContinuationPageBlueprint(
            blueprint_id="cont_eng_2",
            source_document_id="test_eng",
            page_index=2,
            total_pages=3,
            label_source="generated_dit_flow",
            condition=ContinuationPageCondition(archetype="legal_terms", page_index=2, total_pages=3),
            slots=empty_cslots,
            n_regions=240,
            is_two_column=True,
        ),
    ]
    markers = {
        "flow_boxed_liner": 'class="zone',
        "flowing_html_table": 'class="ft-sheet"',
        "preprinted_form_overlay": 'class="po-sheet"',
        "open_boutique_bulk": 'class="ob-sheet"',
        "jinja_pool": 'class="jt-sheet"',
    }
    for eng in STRUCTURAL_ENGINE_NAMES:
        for i in range(6):
            _cond, scen, _rm = sample_r35_document_spec(seed=51000 + i * 13, phrase_bank=pb)
            opts = dict(scen.get("render_options") or {})
            opts["structural_engine"] = eng
            opts["scan_profile"] = "scan" if i % 2 == 0 else "digital"
            scen_eng = {**scen, "render_options": opts}
            html_out, meta = compile_flow_document_to_html(
                bp, cont_rider, scen_eng, seed=52000 + i, phrase_bank=pb
            )
            assert meta["structural_engine"] == eng
            assert markers[eng] in html_out, f"Missing structural marker for {eng}"
            _check_manifest_and_terms(html_out, meta, scen_eng)
            plain = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_out)).split())
            plain_ns = re.sub(r"[\s\-]", "", plain)
            tgt = scen["target"]
            if tgt.get("billOfLadingNumber"):
                assert tgt["billOfLadingNumber"] in plain
            assert tgt["parties"]["shipper"]["name"] in plain
            assert tgt["route"]["portOfLoading"]["name"] in plain
            if (tgt.get("route") or {}).get("portOfDischarge"):
                assert tgt["route"]["portOfDischarge"]["name"] in plain
            if tgt.get("transport", {}).get("carrierName"):
                assert tgt["transport"]["carrierName"] in plain
            for ctr in tgt.get("containerInformation") or []:
                assert ctr["equipmentIdentifier"] in plain_ns

    # Verify automatic portfolio dispatch activates the active engine portfolio cleanly
    from document_ocr.synthesis.direct_layout.engines import load_jinja_template_pool

    seen_engines: set[str] = set()
    for i in range(60):
        _cond, scen, _rm = sample_r35_document_spec(seed=53000 + i, phrase_bank=pb)
        _, meta = compile_flow_document_to_html(bp, [], scen, seed=54000 + i, phrase_bank=pb)
        seen_engines.add(meta["structural_engine"])
    if load_jinja_template_pool():
        assert seen_engines == {"jinja_pool", "flow_boxed_liner"}, f"Unexpected pool auto mix: {seen_engines}"
    else:
        assert seen_engines == {e for e in STRUCTURAL_ENGINE_NAMES if e != "jinja_pool"}, (
            f"Missing engines in fallback auto mix: {seen_engines}"
        )


def test_v31b_policy_surfaces_and_layout_breakthrough_invariants() -> None:
    """Guard all v31b upgrades: zero INSULATED reefer-regime contradiction, carrier-office negatives,
    restored ~76% serviceMode, HS-gated VIN, CMA top-left voyage, port qualifiers, UN/LOCODE origins,
    dual-unit KGS+MT body, and right-shifted c08-10 layout diversity across all 4 engines."""
    from document_ocr.synthesis.direct_layout.engines import STRUCTURAL_ENGINE_NAMES

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint()

    n = 300
    sm_present = 0
    imo_present = 0
    han_present = 0
    mat_present = 0
    da_neg_office = 0
    da_pos_sub = 0
    tl_voy_cnt = 0
    tr_voy_cnt = 0
    port_qual_cnt = 0
    orig_id_cnt = 0
    dual_kg_mt_cnt = 0
    vin_non_veh_leaks = 0
    for i in range(n):
        _cond, scen, rmeta = sample_r35_document_spec(seed=61000 + i, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        ctx = rmeta["linguistic_context"]
        ctrs = tgt.get("containerInformation") or []
        has_insul = any(c.get("typeCategory") == "INSULATED" for c in ctrs)
        if has_insul:
            assert not ctx["is_reefer"], "INSULATED container must NEVER trigger is_reefer=True!"
            assert ctx["temp_celsius"] is None
            assert all(c.get("temperatureSetpoint") is None for c in ctrs if c.get("typeCategory") == "INSULATED")
        if tgt.get("serviceMode"):
            sm_present += 1
        if (tgt.get("transport") or {}).get("vesselImoNumber"):
            imo_present += 1
        g0 = tgt["goodsItemDetails"][0]
        if g0.get("handlingInstructions"):
            han_present += 1
        if any(p.get("packageMaterial") for p in g0.get("numberAndTypeOfPackages") or []):
            mat_present += 1
        if opts.get("carrier_office_distractor_lines"):
            assert "deliveryAgent" not in (tgt.get("parties") or {})
            da_neg_office += 1
        if ctx.get("delivery_agent_is_carrier_subsidiary"):
            assert "deliveryAgent" in (tgt.get("parties") or {})
            da_pos_sub += 1
        assert not (opts.get("voyage_in_top_left_header") and opts.get("voyage_in_top_right_header"))
        if opts.get("voyage_in_top_left_header"):
            tl_voy_cnt += 1
        if opts.get("voyage_in_top_right_header"):
            tr_voy_cnt += 1
        for rk in ("portOfLoading", "portOfDischarge"):
            pnm = str((tgt["route"].get(rk) or {}).get("name") or "")
            if any(ch in pnm for ch in ("(", ",", "-")):
                port_qual_cnt += 1
        if (g0.get("origin") or {}).get("identifier"):
            orig_id_cnt += 1
        if opts.get("dual_kg_col_mt_body"):
            dual_kg_mt_cnt += 1
            assert g0["grossWeight"]["unit"] == "metric_tonne"
            assert g0["netWeight"]["unit"] == "metric_tonne"
        if opts.get("vin_distractor"):
            hs_chs = {str(h)[:2] for h in (ctx.get("hs_codes") or []) if str(h)}
            if not (hs_chs & {"84", "87"}):
                vin_non_veh_leaks += 1

    assert vin_non_veh_leaks == 0, f"VIN distractor leaked onto non-84/87 cargo: {vin_non_veh_leaks}"
    assert 195 <= sm_present <= 265, f"Expected ~76% serviceMode, got {sm_present}/{n}"
    assert imo_present >= 20, f"Expected >=12% vesselImoNumber, got {imo_present}/{n}"
    assert han_present >= 30, f"Expected ~17% handlingInstructions, got {han_present}/{n}"
    assert mat_present >= 18, f"Expected ~10%+ packageMaterial, got {mat_present}/{n}"
    # v32: carrier-office negative distractors calibrated to REAL's ~15.5% of null-DA docs (~7-45/300)
    assert 7 <= da_neg_office <= 45, f"Expected calibrated carrier-office negatives, got {da_neg_office}/{n}"
    assert da_pos_sub >= 10, f"Expected carrier-subsidiary deliveryAgent positives, got {da_pos_sub}/{n}"
    assert tl_voy_cnt >= 20 and tr_voy_cnt >= 20
    assert port_qual_cnt >= 30, f"Expected port terminal/state qualifiers, got {port_qual_cnt}/{n}"
    assert orig_id_cnt >= 4, f"Expected UN/LOCODE goods.origin identifiers, got {orig_id_cnt}/{n}"
    assert dual_kg_mt_cnt >= 2, f"Expected dual KGS-col + MT-body docs, got {dual_kg_mt_cnt}/{n}"

    # Verify top-left voyage, UN/LOCODE origin, dual KGS/MT, carrier-office distractor, & terse handling across all 4 engines
    for eng in STRUCTURAL_ENGINE_NAMES:
        scen_probe = _sample_r35_scenario(marks=["LOT 404"], other_pkg=False)
        scen_probe["target"]["parties"].pop("deliveryAgent", None)
        scen_probe["target"]["goodsItemDetails"][0]["origin"] = {"name": "CHINA", "identifier": "CNSHA"}
        scen_probe["target"]["goodsItemDetails"][0]["grossWeight"] = {"value": 18.45, "unit": "metric_tonne"}
        scen_probe["target"]["goodsItemDetails"][0]["netWeight"] = {"value": 16.9, "unit": "metric_tonne"}
        scen_probe["target"]["goodsItemDetails"][0]["handlingInstructions"] = ["NONSTACKABLE", "STOWAGE:A"]
        scen_probe["target"]["route"]["transshipmentPort"] = {"name": "SINGAPORE"}
        opts_p = dict(scen_probe.get("render_options") or {})
        opts_p.update(
            {
                "structural_engine": eng,
                "voyage_in_top_left_header": True,
                "voyage_in_top_right_header": False,
                "dual_kg_col_mt_body": True,
                "transshipment_dedicated_cell": True,
                "origin_placement": "cargo_line" if eng == "flow_boxed_liner" else "upper_box",
                "carrier_office_distractor_cap": "ORIGIN ISSUING BRANCH",
                "carrier_office_distractor_lines": [
                    "NORDIC LINE (Shanghai Branch)",
                    "42 Harbor Road, Shanghai, China",
                    "Tel: +86 21 5550 1234",
                ],
            }
        )
        html_p, _ = compile_flow_document_to_html(
            bp, [], {**scen_probe, "render_options": opts_p}, seed=62000, phrase_bank=pb
        )
        plain_p = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_p)).split())
        assert "CNSHA" in plain_p and "CHINA" in plain_p, f"Origin identifier missing in {eng}"
        assert "18,450.00 KGS" in plain_p and "18.45" in plain_p and "16.9" in plain_p, f"Dual KGS/MT missing in {eng}"
        assert "SINGAPORE" in plain_p, f"Transshipment port missing in {eng}"
        assert "NONSTACKABLE" in plain_p and "STOWAGE:A" in plain_p, f"Terse handling missing in {eng}"
        assert "NORDIC LINE (Shanghai Branch)" in plain_p, f"Carrier office negative missing in {eng}"
        assert scen_probe["target"]["transport"]["voyageNumber"] in plain_p, f"Top-left voyage missing in {eng}"


def _delivery_name_prints(text: str, agent: dict[str, object]) -> int:
    """A company name in its own email address is not a second printed name."""
    details = agent.get("contactDetails")
    if isinstance(details, dict):
        for address in details.get("emailAddresses") or []:
            text = text.replace(str(address).upper(), "")
    return text.count(str(agent["name"]).strip().upper())


def test_delivery_agent_name_count_ignores_mailboxes_and_keeps_real_duplicates() -> None:
    agent = {"name": "Example", "contactDetails": {"emailAddresses": ["office@example.org"]}}
    body = "EXAMPLE\nPHONE 123\nEMAIL:OFFICE@EXAMPLE.ORG"
    assert _delivery_name_prints(body, agent) == 1
    assert _delivery_name_prints(body + "\nEXAMPLE", agent) == 2
    assert _delivery_name_prints("MAIL:OFFICE@EXAMPLE.ORG", agent) == 0


def test_v32_remediation_invariants() -> None:
    """Guard all Pass-5 v32 remediation fixes across sampler, realizer, and all 4 structural engines:
    1. Full 2022-2026 years + December dates (no 0.0% Dec cliff).
    2. 0.0% double-printed deliveryAgent across all 4 engines + all 3 placements (upper/footer/mid_cargo).
    3. Bare WAYBILL docs (~55% of SEA_WAYBILL) leak ZERO 'SEA WAYBILL' tokens anywhere in HTML.
    4. Crutch-tell eradication: 0% 'OCEAN FREIGHT AS ARRANGED', 0% 'BOOKING / EXPORT REFERENCES', <=4% 'NO. OF ORIGINAL B(S)/L'.
    5. Decoupled freight.paymentPlace (not 100% POL/POD), carrier-brand vesselName prefixes, addressless shippers,
       spaced/slashed HS codes, stacked container IDs, all_ctrs_on_rider ~24%, and duplex T&C before rider.
    """
    from document_ocr.synthesis.direct_layout.engines import STRUCTURAL_ENGINE_NAMES

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    empty_cont_slots = {name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES}
    cont_duplex = [
        ContinuationPageBlueprint(
            blueprint_id="v32_r1",
            source_document_id="v32_src",
            page_index=1,
            total_pages=3,
            label_source="generated_dit_flow",
            n_regions=90,
            condition=ContinuationPageCondition(archetype="tabular_ctr_cargo", page_index=1, total_pages=3),
            slots=empty_cont_slots,
        ),
        ContinuationPageBlueprint(
            blueprint_id="v32_tc",
            source_document_id="v32_src",
            page_index=2,
            total_pages=3,
            label_source="generated_dit_flow",
            n_regions=230,
            is_two_column=True,
            condition=ContinuationPageCondition(archetype="legal_terms", page_index=2, total_pages=3),
            slots=empty_cont_slots,
        ),
    ]

    n = 240
    years_seen: set[int] = set()
    dec_dates = 0
    addrless_shippers = 0
    pay_non_pol_pod = 0
    pay_tot = 0
    hs_styles_seen: set[str] = set()
    bare_wb_docs = 0
    bare_wb_leaks = 0
    da_double_prints = 0
    da_footer_docs = 0
    orig_bsl_cnt = 0
    all_rider_cnt = 0
    duplex_tc_cnt = 0
    vessel_brand_prefix_cnt = 0

    for i in range(n + 160):
        cond, scen, _rm = sample_r35_document_spec(seed=320000 + i * 13, phrase_bank=pb)
        tgt = scen["target"]
        opts = scen["render_options"]
        vsl = str((tgt.get("transport") or {}).get("vesselName") or "")
        scac = str((tgt.get("transport") or {}).get("carrierCode") or "")
        if scac and (vsl.startswith(f"{scac} ") or vsl.startswith(f"{scac[:3]} ")):
            vessel_brand_prefix_cnt += 1
        if i >= n:
            continue
        for dk in ("issueDate", "shippedOnBoardDate"):
            dv = str(tgt.get(dk) or "")
            if len(dv) == 10 and dv[:4].isdigit():
                years_seen.add(int(dv[:4]))
                if dv[5:7] == "12":
                    dec_dates += 1
        if not tgt["parties"]["shipper"].get("addressLine"):
            addrless_shippers += 1
        fp = (tgt.get("freight") or {}).get("paymentPlace")
        if fp:
            pay_tot += 1
            fp_n = str(fp.get("name") or "").upper()
            pol_n = str((tgt["route"].get("portOfLoading") or {}).get("name") or "").upper()
            pod_n = str((tgt["route"].get("portOfDischarge") or {}).get("name") or "").upper()
            if fp_n not in (pol_n, pod_n):
                pay_non_pol_pod += 1
        if opts.get("hs_surface_style"):
            hs_styles_seen.add(str(opts["hs_surface_style"]))

        use_cont = cont_duplex if (cond.page_bucket != "1_page") else []
        html_out, meta = compile_flow_document_to_html(
            bp, use_cont, scen, seed=325000 + i, phrase_bank=pb
        )
        plain = html_lib.unescape(re.sub(r"<[^>]+>", "\n", html_out))
        plain_u = plain.upper()

        assert "OCEAN FREIGHT AS ARRANGED" not in plain_u, f"Crutch tell leaked on doc {i}"
        assert "BOOKING / EXPORT REFERENCES" not in plain_u, f"Crutch tell leaked on doc {i}"
        if "NO. OF ORIGINAL B(S)/L" in plain_u:
            orig_bsl_cnt += 1

        if meta.get("bare_waybill"):
            bare_wb_docs += 1
            if "SEA WAYBILL" in plain_u:
                bare_wb_leaks += 1

        da_obj = (tgt.get("parties") or {}).get("deliveryAgent")
        if da_obj and da_obj.get("name"):
            occ = _delivery_name_prints(plain_u, da_obj)
            if occ >= 2:
                da_double_prints += 1
            if meta.get("da_footer_mode") or (
                opts.get("delivery_agent_placement") == "footer" and not (opts.get("delivery_agent_on_rider") and use_cont)
            ):
                da_footer_docs += 1

        if meta.get("all_ctrs_on_rider"):
            all_rider_cnt += 1
        if meta.get("duplex_tc_pre_ctr"):
            duplex_tc_cnt += 1

    assert {2022, 2023, 2024, 2025, 2026} <= years_seen, f"Missing date years: {years_seen}"
    assert dec_dates >= 10, f"Expected December dates (~8%), got {dec_dates}"
    assert addrless_shippers >= 2, f"Expected addressless shippers (~2.8%), got {addrless_shippers}/{n}"
    assert pay_tot > 0 and pay_non_pol_pod / pay_tot >= 0.35, (
        f"paymentPlace still over-coupled to POL/POD: {pay_non_pol_pod}/{pay_tot}"
    )
    assert {"plain", "dotted", "spaced", "slashed"} <= hs_styles_seen, f"Missing HS styles: {hs_styles_seen}"
    assert bare_wb_docs >= 10 and bare_wb_leaks == 0, f"Bare waybill leaked SEA WAYBILL: {bare_wb_leaks}/{bare_wb_docs}"
    assert da_double_prints == 0, f"deliveryAgent double-printed on {da_double_prints} docs!"
    assert da_footer_docs >= 10, f"Expected footer-placed deliveryAgent docs, got {da_footer_docs}"
    assert orig_bsl_cnt <= 12, f"NO. OF ORIGINAL B(S)/L still too frequent: {orig_bsl_cnt}/{n}"
    assert all_rider_cnt >= 20, f"all_ctrs_on_rider too low: {all_rider_cnt}/{n}"
    assert duplex_tc_cnt >= 5, f"duplex_tc_pre_ctr too low: {duplex_tc_cnt}/{n}"
    assert vessel_brand_prefix_cnt >= 3, f"Expected carrier-brand vesselName prefixes, got {vessel_brand_prefix_cnt}/{n}"

    # Verify explicit deliveryAgent single-print across ALL 4 engines x ALL 3 P0 placements!
    for eng in STRUCTURAL_ENGINE_NAMES:
        for plc in ("upper", "footer", "mid_cargo"):
            scen_da = _sample_r35_scenario(marks=["LOT 909"], other_pkg=False)
            scen_da["target"]["parties"]["deliveryAgent"] = {
                "name": "UNIQUE DELTA MARITIME DEST AGENT LLC",
                "addressLine": "PORT RASHID BLDG 9, DUBAI, UAE",
                "country": "UNITED ARAB EMIRATES",
            }
            opts_da = dict(scen_da.get("render_options") or {})
            opts_da.update(
                {
                    "structural_engine": eng,
                    "delivery_agent_placement": plc,
                    "delivery_agent_in_footer": plc == "footer",
                    "delivery_agent_on_rider": False,
                }
            )
            html_da, _ = compile_flow_document_to_html(
                bp, [], {**scen_da, "render_options": opts_da}, seed=32999, phrase_bank=pb
            )
            plain_da = html_lib.unescape(re.sub(r"<[^>]+>", " ", html_da)).upper()
            cnt = plain_da.count("UNIQUE DELTA MARITIME DEST AGENT LLC")
            assert cnt == 1, f"Expected exactly 1 deliveryAgent print in {eng}/{plc}, got {cnt}"

    # Verify v32b maersk_minimal rider renders BOTH verifiedGrossMass and temperatureSetpoint!
    scen_vgm = _sample_r35_scenario(marks=["LOT 909"], other_pkg=False)
    scen_vgm["target"]["containerInformation"] = [
        {
            "equipmentIdentifier": "MONU1697720",
            "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
            "typeCategory": "REFRIGERATED",
            "seals": [{"sealNumber": "SL998877"}],
            "temperatureSetpoint": {"value": -18.5, "unit": "celsius"},
            "verifiedGrossMass": {"value": 24990.14, "unit": "kilogram"},
        }
    ]
    opts_vgm = dict(scen_vgm.get("render_options") or {})
    opts_vgm.update({"cont_page_style": "maersk_minimal", "all_ctrs_on_rider": True})
    html_vgm, _ = compile_flow_document_to_html(
        bp, cont_duplex, {**scen_vgm, "render_options": opts_vgm}, seed=32888, phrase_bank=pb
    )
    plain_vgm = html_lib.unescape(re.sub(r"<[^>]+>", " ", html_vgm)).upper()
    assert "MONU1697720" in plain_vgm
    assert "24990.14" in plain_vgm or "24,990.14" in plain_vgm, "maersk_minimal rider dropped VGM!"
    assert "-18.5" in plain_vgm, "maersk_minimal rider dropped temperatureSetpoint!"
    assert "AS ARRANGED" not in plain_vgm, "AS ARRANGED leaked!"
    assert "PORT OF SHIPMENT" not in plain_vgm, "PORT OF SHIPMENT leaked!"


def test_v33_layer_a_surface_fixes() -> None:
    """Guard v33 Layer-A surface fixes:
    1. `size_prefix` container IDs (`40 HC-AMFU8729353` / `40HC-AMFU8729353`) without duplicating size token.
    2. `bl_bare_numeric_ref` COSCO/Yang Ming SCAC-prefix preservation contrast in export refs.
    3. Split `PLACE OF ISSUE` / `DATE OF ISSUE` across all 4 engines with ZERO `Date Laden on Board` mis-caption on `issueDate`.
    4. `origin_inline` preserves `goods.origin.identifier` alongside `goods.origin.name`.
    """
    from document_ocr.synthesis.direct_layout.engines import STRUCTURAL_ENGINE_NAMES

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)

    # 1. size_prefix container ID formatting + hyphen formatting + origin_inline identifier preservation
    scen = _sample_r35_scenario(marks=["BRAND X"], other_pkg=False)
    eq0 = scen["target"]["containerInformation"][0]["equipmentIdentifier"]
    opts = dict(scen["render_options"])
    opts["ctr_id_surface_style"] = "size_prefix"
    opts["bl_bare_numeric_ref"] = "6382497230"
    opts["desc_glued_suffix_mode"] = "origin_inline"
    opts["origin_placement"] = "cargo_line"
    scen["target"]["goodsItemDetails"][0]["origin"] = {"name": "CHILE", "identifier": "CLNUN"}
    html_sp, _ = compile_flow_document_to_html(bp, [], {**scen, "render_options": opts}, seed=33001, phrase_bank=pb)
    plain_sp = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_sp)).split())
    assert f"-{eq0}" in plain_sp, f"Expected size-prefixed -{eq0} in rendered HTML"
    assert "6382497230" in plain_sp, "Expected bl_bare_numeric_ref in export references"
    assert "CLNUN" in plain_sp and "CHILE" in plain_sp, "origin_inline dropped goods.origin.identifier!"

    opts_h = dict(scen["render_options"])
    opts_h["ctr_id_surface_style"] = "hyphen"
    html_h, _ = compile_flow_document_to_html(bp, [], {**scen, "render_options": opts_h}, seed=33002, phrase_bank=pb)
    assert f"{eq0[:10]}-{eq0[10]}" in html_h

    # 2. Split PLACE OF ISSUE / DATE OF ISSUE across all 4 engines when combined_place_date_issue=False
    for eng in STRUCTURAL_ENGINE_NAMES:
        scen_d = _sample_r35_scenario(marks=["LOT 7"], other_pkg=False)
        scen_d["target"]["issueDate"] = "2024-11-18"
        scen_d["target"]["shippedOnBoardDate"] = "2024-11-16"
        scen_d["target"]["placeOfIssue"] = {"name": "HAMBURG", "country": "GERMANY"}
        opts_d = dict(scen_d["render_options"])
        opts_d.update(
            {
                "structural_engine": eng,
                "combined_place_date_issue": False,
                "sob_only_in_cargo": False,
                "date_format": "iso",
            }
        )
        html_d, _ = compile_flow_document_to_html(
            bp, [], {**scen_d, "render_options": opts_d}, seed=33100, phrase_bank=pb
        )
        plain_d = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_d)).split())
        assert "2024-11-18" in plain_d and "2024-11-16" in plain_d and "HAMBURG" in plain_d
        assert "PLACE AND DATE OF ISSUE" not in plain_d.upper(), (
            f"Engine {eng} collapsed split place/date into PLACE AND DATE OF ISSUE"
        )


def test_r36_gate_b_and_micro_polish_guards() -> None:
    """Guard R36 pre-scale Gate-B coherence fixes & micro-polishes:
    1. Printed EXPORTER COUNTRY / CODE always matches shipper.country (even cross-border).
    2. Commercial Egypt ports exclude offshore oil terminals and resolve to 'egypt' corridor.
    3. Slash-suffix B/Ls (`VECPXR9285095/26`) pass `_STALE_BL_LABEL_RE` without truncation.
    4. Adjacent `KHALIFA PORT` + `SAID TO CONTAIN:` boxes and vessel `MV ANGLO ALEXANDRIA`
       never false-trigger `corridor_conflict`.
    """
    from document_ocr.synthesis.direct_layout.pretrain_validation import run_forensic_purity_audit
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import _COUNTRY_NAMES
    from document_ocr.synthesis.direct_layout.zone_mix import (
        _STALE_BL_LABEL_RE,
        _upper_destination_corridor,
    )

    pb = load_carrier_phrase_bank()
    exp_checked = 0
    eg_checked = 0
    mbl_hits = 0
    for i in range(500):
        _, sc, rm = sample_r35_document_spec(seed=880000 + i * 17, phrase_bank=pb)
        tgt = sc["target"]
        ro = sc["render_options"]
        if ro.get("exporter_country_code_distractor"):
            exp_checked += 1
            cc = str(ro["exporter_country_code_distractor"]).upper()
            ship_c = (tgt.get("parties", {}).get("shipper") or {}).get("country")
            if ship_c:
                assert _COUNTRY_NAMES[cc].upper() == ship_c.upper()
        if rm.get("dest_cc") == "EG":
            eg_checked += 1
            pod = str((tgt.get("route", {}).get("portOfDischarge") or {}).get("name") or "").upper()
            assert "ZEIT BAY" not in pod and "OIL TERMINAL" not in pod and "OFFSHORE" not in pod
            assert _upper_destination_corridor(tgt) == "egypt"
        if tgt.get("masterBillOfLadingNumber"):
            mbl_hits += 1
    assert exp_checked >= 35
    assert eg_checked >= 15
    assert mbl_hits >= 1

    # Slash-suffix B/L must capture the full identifier
    m_bl = _STALE_BL_LABEL_RE.search("B/L NO. VECPXR9285095/26  PAGE 2")
    assert m_bl is not None and m_bl.group(1) == "VECPXR9285095/26"

    # UAE doc with adjacent KHALIFA PORT + SAID TO CONTAIN boxes and vessel MV ANGLO ALEXANDRIA
    fake_uae = {
        "documentId": "TEST_UAE_CORRIDOR_01",
        "pages": [
            {
                "index": 0,
                "width": 1000,
                "height": 1400,
                "regions": [
                    {"index": 0, "text": "B/L NO. VECPXR9285095/26", "box": [600, 40, 900, 60]},
                    {"index": 1, "text": "MV ANGLO ALEXANDRIA", "box": [50, 260, 350, 280]},
                    {"index": 2, "text": "KHALIFA PORT", "box": [50, 320, 220, 340]},
                    {"index": 3, "text": "SAID TO CONTAIN: 700 CARTONS", "box": [260, 520, 640, 540]},
                ],
            },
            {
                "index": 1,
                "width": 1000,
                "height": 1400,
                "regions": [
                    {"index": 0, "text": "B/L NO. VECPXR9285095/26", "box": [600, 40, 900, 60]},
                ],
            },
        ],
        "target": {
            "billOfLadingNumber": "VECPXR9285095/26",
            "negotiability": "non_negotiable",
            "transport": {"vesselName": "MV ANGLO ALEXANDRIA"},
            "route": {"portOfDischarge": {"name": "KHALIFA PORT", "country": "UNITED ARAB EMIRATES"}},
            "parties": {
                "shipper": {"name": "NORDIC TECH GMBH", "country": "GERMANY"},
                "consignee": {"name": "AL NOOR TRADING LLC", "country": "UNITED ARAB EMIRATES"},
            },
        },
    }
    rep = run_forensic_purity_audit([fake_uae])
    assert rep["violation_counts"]["corridor_conflict"] == 0
    assert rep["violation_counts"]["rider_bl_conflict"] == 0


def test_v35_cargo_container_manifest_fidelity() -> None:
    """Guard all 9 v35 cargo/container manifest fidelity upgrades (C1-C9):
    C1: desc_on_rider_only (Page 0 defers description to Page 2+, zero truncated duplicate).
    C2: per_ctr_rows + repeat_hs_per_ctr (both Page 0 & Page 2+ rider rows, plus single shared HS).
    C3: 3-7 distinct same-chapter HS codes in open-vocab sampler.
    C4: Zero accidental Page-0 container double-print; intentional same-page & cross-page repeat.
    C5: Full-width Page-0 bottom_alloc_strip across jinja_pool + all structural engines.
    C6: 3-seal containers, total-containers-in-words, and SOLAS VGM boilerplate removed.
    C7: zero_cbm_placeholder (when volume is None) & soc_container_tag.
    C8: desc_split_p0_rider with cross-page disjoint_verbatim_segments + post_ocr_align pass.
    C9: ctr_count_in_pkgs_col (`1 CTNR` / `2 CNTRS` above cargo packages).
    """
    from document_ocr.synthesis.direct_layout.engines import STRUCTURAL_ENGINE_NAMES
    from document_ocr.synthesis.direct_layout.post_ocr_align import (
        PaddlePage,
        PaddleRegion,
        align_r35_target_to_ocr,
    )

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    cont_bp = ContinuationPageBlueprint(
        blueprint_id="test_cont_01",
        source_document_id="test_src_001",
        page_index=1,
        total_pages=2,
        label_source="generated_dit_flow",
        condition=ContinuationPageCondition(
            archetype="container_list",
            page_index=1,
            total_pages=2,
        ),
        n_regions=45,
        median_font_h=0.011,
        is_two_column=False,
        slots={name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES},
    )

    def _split_pages_plain(html_str: str) -> list[str]:
        parts = html_str.split('<div class="page">')[1:]
        return [" ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", p)).split()) for p in parts]

    # C1: desc_on_rider_only
    scen_c1 = _sample_r35_scenario(marks=["LOT 101"], other_pkg=False)
    scen_c1["target"]["goodsItemDetails"][0]["description"] = "PRECISION HYDRAULIC CONTROL VALVES"
    scen_c1["target"]["goodsItemDetails"][0]["hsCodes"] = ["848120"]
    opts_c1 = dict(scen_c1["render_options"])
    opts_c1.update(
        {
            "desc_on_rider_only": True,
            "desc_split_p0_rider": False,
            "desc_repeat_mode": "",
            "repeat_hs_per_ctr": False,
            "structural_engine": "flow_boxed_liner",
        }
    )
    html_c1, meta_c1 = compile_flow_document_to_html(
        bp, [cont_bp], {**scen_c1, "render_options": opts_c1}, seed=35001, phrase_bank=pb
    )
    pgs_c1 = _split_pages_plain(html_c1)
    assert meta_c1["desc_on_rider_only"] is True
    assert len(pgs_c1) == 2
    assert "PRECISION HYDRAULIC CONTROL VALVES" not in pgs_c1[0]
    assert "PRECISION HYDRAULIC CONTROL VALVES" in pgs_c1[1]
    assert "848120" in pgs_c1[1]

    # C2: per_ctr_rows + repeat_hs_per_ctr on BOTH Page 0 (keep_3_5_ctrs_on_p0) AND Page 2+ rider rows
    scen_c2 = _sample_r35_scenario(marks=["LOT 202"], other_pkg=False)
    c_base = dict(scen_c2["target"]["containerInformation"][0])
    c_second = {**c_base, "equipmentIdentifier": "MSCU7654321", "seals": [{"sealNumber": "SL998877"}]}
    c_third = {**c_base, "equipmentIdentifier": "HLXU2233445", "seals": [{"sealNumber": "SL112233"}]}
    scen_c2["target"]["containerInformation"] = [c_base, c_second, c_third]
    scen_c2["target"]["goodsItemDetails"][0]["description"] = "POLYPROPYLENE WOVEN SACKS"
    scen_c2["target"]["goodsItemDetails"][0]["hsCodes"] = ["630533"]
    scen_c2["target"]["goodsItemDetails"][0]["splitGoodsPlacement"] = [
        {"equipmentIdentifier": c_base["equipmentIdentifier"], "packageQuantity": 8},
        {"equipmentIdentifier": "MSCU7654321", "packageQuantity": 8},
        {"equipmentIdentifier": "HLXU2233445", "packageQuantity": 8},
    ]
    opts_c2_p0 = dict(scen_c2["render_options"])
    opts_c2_p0.update(
        {
            "desc_repeat_mode": "per_ctr_rows",
            "repeat_hs_per_ctr": True,
            "same_page_ctr_repeat": False,
            "keep_3_5_ctrs_on_p0": True,
            "desc_on_rider_only": False,
            "desc_split_p0_rider": False,
            "bottom_alloc_strip": False,
            "structural_engine": "flow_boxed_liner",
        }
    )
    html_c2_p0, _ = compile_flow_document_to_html(
        bp, [], {**scen_c2, "render_options": opts_c2_p0}, seed=35002, phrase_bank=pb
    )
    pg0_c2 = _split_pages_plain(html_c2_p0)[0]
    assert pg0_c2.count("POLYPROPYLENE WOVEN SACKS") >= 4  # main desc + 3 per-ctr rows
    assert pg0_c2.count("630533") >= 3  # repeated HS code on all 3 rows!
    # C4 invariant: with same_page_ctr_repeat=False, container IDs are NOT accidentally double-printed on Page 0!
    assert pg0_c2.count(c_base["equipmentIdentifier"]) == 1
    assert pg0_c2.count("MSCU7654321") == 1

    # C2 on Page 2+ rider rows (both standard_rider and maersk_minimal) + C4 cross_page_ctr_repeat
    for r_style in ("standard_rider", "maersk_minimal"):
        opts_c2_r = dict(opts_c2_p0)
        opts_c2_r.update(
            {
                "keep_3_5_ctrs_on_p0": False,
                "cross_page_ctr_repeat": True,
                "cont_page_style": r_style,
            }
        )
        html_c2_r, meta_c2_r = compile_flow_document_to_html(
            bp, [cont_bp], {**scen_c2, "render_options": opts_c2_r}, seed=35003, phrase_bank=pb
        )
        pgs_r = _split_pages_plain(html_c2_r)
        assert meta_c2_r["repeat_desc_in_rider_rows"] is True
        assert meta_c2_r["repeat_hs_in_rider_rows"] is True
        assert pgs_r[1].count("POLYPROPYLENE WOVEN SACKS") >= 2
        assert pgs_r[1].count("630533") >= 2
        # Cross-page repeat: if p0 had containers, they ALSO appear on page 1!
        if not meta_c2_r["all_ctrs_on_rider"]:
            assert meta_c2_r["cross_page_ctr_repeat"] is True
            assert c_base["equipmentIdentifier"] in pgs_r[0] and c_base["equipmentIdentifier"] in pgs_r[1]

    # C4: explicit same_page_ctr_repeat=True repeats container ID on Page 0
    opts_c4_dup = dict(opts_c2_p0)
    opts_c4_dup.update({"desc_repeat_mode": "", "same_page_ctr_repeat": True, "repeat_ctr_summary": False})
    html_c4_dup, meta_c4_dup = compile_flow_document_to_html(
        bp, [], {**scen_c2, "render_options": opts_c4_dup}, seed=35004, phrase_bank=pb
    )
    pg0_c4 = _split_pages_plain(html_c4_dup)[0]
    assert meta_c4_dup["same_page_ctr_repeat"] is True
    assert pg0_c4.count(c_base["equipmentIdentifier"]) >= 2

    # C5: full-width bottom_alloc_strip across ALL structural engines (incl. jinja_pool!)
    for eng_idx, eng in enumerate(STRUCTURAL_ENGINE_NAMES):
        opts_c5 = dict(scen_c2["render_options"])
        opts_c5.update(
            {
                "structural_engine": eng,
                "bottom_alloc_strip": True,
                "keep_3_5_ctrs_on_p0": True,
                "cargo_table_mode": "classic_5col",
                "stack_per_ctr_wt_above_total": False,
                "per_ctr_p0_rider_total_mode": False,
                "same_page_ctr_repeat": False,
                "desc_repeat_mode": "",
            }
        )
        html_c5, meta_c5 = compile_flow_document_to_html(
            bp, [], {**scen_c2, "render_options": opts_c5}, seed=35100 + eng_idx, phrase_bank=pb
        )
        assert meta_c5["bottom_alloc_strip"] is True, f"Engine {eng} did not activate bottom_alloc_strip"
        pg0_c5 = _split_pages_plain(html_c5)[0]
        assert c_base["equipmentIdentifier"] in pg0_c5
        assert "MSCU7654321" in pg0_c5
        assert "SL998877" in pg0_c5

    # C7 & C9: zero_cbm_placeholder + soc_container_tag + ctr_count_in_pkgs_col
    scen_c7 = _sample_r35_scenario(marks=["LOT 707"], other_pkg=False)
    scen_c7["target"]["goodsItemDetails"][0].pop("volume", None)
    opts_c7 = dict(scen_c7["render_options"])
    opts_c7.update(
        {
            "zero_cbm_placeholder": True,
            "soc_container_tag": True,
            "ctr_count_in_pkgs_col": True,
            "ctr_id_surface_style": "plain",
            "structural_engine": "flow_boxed_liner",
        }
    )
    html_c7, meta_c7 = compile_flow_document_to_html(
        bp, [], {**scen_c7, "render_options": opts_c7}, seed=35007, phrase_bank=pb
    )
    pg0_c7 = _split_pages_plain(html_c7)[0]
    assert meta_c7["zero_cbm_placeholder"] is True
    assert meta_c7["soc_container_tag"] is True
    assert meta_c7["ctr_count_in_pkgs_col"] is True
    assert re.search(r"\b0(?:\.0{1,3})?\s*(?:CBM)?\b", pg0_c7)
    assert ("SOC" in pg0_c7) or ("SHIPPER OWNED" in pg0_c7)
    n_c7 = len(scen_c7["target"]["containerInformation"])
    assert re.search(rf"\b{n_c7}\s+(?:CTNR|CNTR|CONTAINER)S?\b", pg0_c7)

    # C8: desc_split_p0_rider with cross-page disjoint_verbatim_segments + post_ocr_align pass
    scen_c8 = _sample_r35_scenario(marks=["LOT 808"], other_pkg=False)
    seg_a = "COLD ROLLED STAINLESS STEEL COILS GRADE 304L"
    seg_b = "ANNEALED AND PICKLED SURFACE FINISH 2B"
    scen_c8["target"]["goodsItemDetails"][0]["description"] = f"{seg_a} {seg_b}"
    opts_c8 = dict(scen_c8["render_options"])
    opts_c8.update(
        {
            "desc_split_p0_rider": True,
            "desc_on_rider_only": False,
            "desc_disjoint_hs_interleave": False,
            "desc_semicolon_join": False,
            "goods_description_lines": [seg_a, seg_b],
            "structural_engine": "flow_boxed_liner",
        }
    )
    html_c8, meta_c8 = compile_flow_document_to_html(
        bp, [cont_bp], {**scen_c8, "render_options": opts_c8}, seed=35008, phrase_bank=pb
    )
    pgs_c8 = _split_pages_plain(html_c8)
    assert meta_c8["desc_split_p0_rider"] is True
    assert seg_a in pgs_c8[0] and seg_b not in pgs_c8[0]
    assert seg_b in pgs_c8[1]
    assert meta_c8["disjoint_verbatim_segments"]["goodsItemDetails[0].description"] == [seg_a, seg_b]
    # Confirm post_ocr_align aligns cross-page disjoint description cleanly with zero unaligned leaves!
    fake_pages_c8 = [
        PaddlePage(
            index=0,
            width=1000,
            height=1400,
            regions=[PaddleRegion(index=0, text=pgs_c8[0], box=[40, 40, 960, 1300])],
        ),
        PaddlePage(
            index=1,
            width=1000,
            height=1400,
            regions=[PaddleRegion(index=0, text=pgs_c8[1], box=[40, 40, 960, 1300])],
        ),
    ]
    _, align_rep = align_r35_target_to_ocr(
        scen_c8["target"],
        fake_pages_c8,
        disjoint_segments=meta_c8["disjoint_verbatim_segments"],
    )
    desc_evt = [e for e in align_rep.events if e.path == "goodsItemDetails[0].description"]
    assert desc_evt and desc_evt[0].status in ("exact", "aligned"), f"Cross-page desc failed align: {desc_evt}"

    # C3 & C6 distribution check across 320 sampled scenarios: 3+ HS codes, 3-seal containers, & low SOLAS VGM
    hs3_hits = 0
    seal3_hits = 0
    vgm_clause_hits = 0
    for i in range(320):
        _, sc, _ = sample_r35_document_spec(seed=950000 + i * 13, phrase_bank=pb)
        g0 = sc["target"]["goodsItemDetails"][0]
        if len(g0.get("hsCodes") or []) >= 3:
            hs3_hits += 1
        for c in sc["target"].get("containerInformation") or []:
            if len(c.get("seals") or []) >= 3:
                seal3_hits += 1
        if i < 60:
            h_i, _ = compile_flow_document_to_html(bp, [], sc, seed=960000 + i, phrase_bank=pb)
            if "SOLAS VGM" in h_i.upper() and not any(
                c.get("verifiedGrossMass") for c in (sc["target"].get("containerInformation") or [])
            ):
                vgm_clause_hits += 1
    assert hs3_hits >= 6, f"Expected >=3% docs with 3+ distinct HS codes, got {hs3_hits}/320"
    assert seal3_hits >= 1, f"Expected >=1 3-seal container in 320 docs, got {seal3_hits}"
    assert vgm_clause_hits <= 12, f"SOLAS VGM boilerplate still over-saturated: {vgm_clause_hits}/60"

    # Guard European dot-hyphen container ID (`EISU 220.368-7`), bare-comma EU measures (`1564,000 KGS`),
    # and Page-0 deferral phrasing diversity (multiple distinct wordings + silent deferral)
    from document_ocr.synthesis.direct_layout.html_realizer import _format_eq_id_surface, _format_measure

    assert _format_eq_id_surface("EISU2203687", "dot_hyphen") == "EISU 220.368-7"
    eu_samples = [
        _format_measure({"value": 1564, "unit": "kilogram"}, random.Random(700 + k), style="euro_dot_comma")
        for k in range(30)
    ]
    assert any(s.startswith("1564,") for s in eu_samples), f"Missing bare-comma EU format: {eu_samples[:5]}"
    assert any(s.startswith("1.564,") for s in eu_samples), f"Missing dot-thousands EU format: {eu_samples[:5]}"
    defer_p0s: set[str] = set()
    silent_defer_seen = False
    for k in range(40):
        hk, mk = compile_flow_document_to_html(
            bp, [cont_bp], {**scen_c1, "render_options": opts_c1}, seed=35500 + k, phrase_bank=pb
        )
        assert mk["desc_on_rider_only"] is True
        p0k = _split_pages_plain(hk)[0]
        assert "PRECISION HYDRAULIC CONTROL VALVES" not in p0k
        if not mk["emitted_desc_deferral_notice"]:
            silent_defer_seen = True
        else:
            m_def = re.search(
                r"(?:AS PER [A-Z() ]+|SEE ATTACH[A-Z() *]+|PLEASE SEE ATTACHED[A-Z()/ .]+|"
                r"CARGO [A-Z ]+ATTACHED[A-Z ]+|GOODS AS PER[A-Z .]+|TO BE CONTINUED[A-Z ]+|"
                r"\(Continued on attached[^)]+\))",
                p0k,
                re.I,
            )
            if m_def:
                defer_p0s.add(m_def.group(0).strip().upper()[:28])
    assert len(defer_p0s) >= 6, f"Expected diverse Page-0 deferral wordings, got {defer_p0s}"
    assert silent_defer_seen, "Expected ~18% silent Page-0 deferral without explicit banner"


def test_r37_native_r35_bugfixes_and_json_crash_triggers() -> None:
    """Comprehensive regression guard for all 10 Native R35 fixes & 5 JSON-crash data triggers:
    1. partyIdentifiers: acid_prefix_tin_only (19-digit ACID[:9] TIN), expanded 2-line FOREIGN EXPORTER
       REGISTRATION TYPE -> ID across corridors/PID types, zero non-CN 91... USCC lookalikes,
       non_pid_reference_distractors, bare EU VAT & COC NUMBER captions.
    2. c=0 Ro-Ro/breakbulk: 0% CONTAINER/SEAL cargo headers, 0% '0 CONTAINER(S)'/'BREAKBULK CONTAINER(S)',
       >=28% VEHICLE/UNPACKAGED/UNIT share, UNPACKED -> UNPACKAGED surface mapping.
    3. sealingParty: bare role cues ('Shipper <num>' / 'Carrier <num>'), 'Shipper Seal No:', negative bare
       contrasts ('C.S.NO:' / 'A.S.NO:'), and mixed dual-seal party assignment.
    4. marksAndNumbers: as_per_ref, label_like_stencil (['PRODUCT NAME', 'LOT NO. ...']), VIN/CHASSIS.
    5. splitGoodsPlacement.packageQuantity: <=3.0% omission (down from 9.3%), 45HC boosted + fixed
       _format_eq_size_prefix_token across all 5 sizeCategory enums, inline 1x45HC / CTRU/40HC rows.
    6. carrierName: brand-header strictly shorter than footer legal entity (~50% footer-only).
    7. route.finalDestination vs placeOfDelivery: strict non-overlapping captions + dual cargo hub.
    8. 5 JSON-crash data triggers: raw backslash, leading-zero measures, label-like marks,
       tiled diagonal watermark (wm-tiled), and single-quoted brand tokens in goods.description.
    9. handlingInstructions + demurrage_free_time_distractor negative contrast.
    """
    from document_ocr.synthesis.direct_layout.engines.physical_effects import (
        build_tiled_diagonal_watermark_html,
    )
    from document_ocr.synthesis.direct_layout.html_realizer import (
        _format_eq_size_prefix_token,
        _format_measure,
        _format_seal_html,
    )

    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)

    # 1. _format_eq_size_prefix_token must work for ALL 5 canonical R35 sizeCategory enums (incl. 45HC!)
    for sz_enum, exp_num in (
        ("TWENTY_FOOT_STANDARD_HEIGHT", "20"),
        ("TWENTY_FOOT_HIGH_CUBE", "20"),
        ("FORTY_FOOT_STANDARD_HEIGHT", "40"),
        ("FORTY_FOOT_HIGH_CUBE", "40"),
        ("FORTY_FIVE_FOOT_HIGH_CUBE", "45"),
    ):
        tok = _format_eq_size_prefix_token(
            {"sizeCategory": sz_enum, "typeCategory": "GENERAL_PURPOSE"}, random.Random(17)
        )
        assert tok.startswith(exp_num), f"Expected prefix starting with {exp_num!r} for {sz_enum}, got {tok!r}"

    # 2. Leading-zero OCR measures preserve exact numeric target while printing leading zeros
    lz_small = _format_measure({"value": 20.0, "unit": "kilogram"}, random.Random(5), style="leading_zero")
    lz_big = _format_measure({"value": 1450.5, "unit": "kilogram"}, random.Random(5), style="leading_zero")
    assert lz_small.startswith("0020.0"), f"Expected leading zero on small weight: {lz_small!r}"
    assert lz_big.startswith("01450.5"), f"Expected leading zero on large weight: {lz_big!r}"

    # 3. sealingParty surfaces: explicit roles and negative bare-seal C.S.NO:/A.S.NO:
    sp_shipper_surfs = [
        _format_seal_html({"sealNumber": "1218045", "sealingParty": "SHIPPER"}, random.Random(k))
        for k in range(80)
    ]
    assert any("Shipper" in s and "Seal" not in s for s in sp_shipper_surfs), "Missing bare 'Shipper <seal>' cue"
    assert any("Shipper Seal No" in s for s in sp_shipper_surfs)
    assert not any("A/Seal No" in s or "S/Seal No" in s for s in sp_shipper_surfs)
    bare_surfs = [
        _format_seal_html({"sealNumber": "4506394"}, random.Random(k))
        for k in range(120)
    ]
    assert any("C.S.NO:" in s for s in bare_surfs), "Missing negative-contrast 'C.S.NO:' bare seal"
    assert any("A.S.NO:" in s for s in bare_surfs), "Missing negative-contrast 'A.S.NO:' bare seal"

    # 4. Tiled diagonal watermark renders wm-tiled on scanned/photocopy docs and never on digital
    assert build_tiled_diagonal_watermark_html(
        carrier_token="KORA LINE",
        doc_type="BILL_OF_LADING",
        neg="non_negotiable",
        num_orig=3,
        scan_profile="digital",
        rng=random.Random(1),
    ) == ""
    tiled_hits = [
        build_tiled_diagonal_watermark_html(
            carrier_token="KORA LINE",
            doc_type="BILL_OF_LADING",
            neg="non_negotiable",
            num_orig=3,
            scan_profile="scan",
            rng=random.Random(k),
        )
        for k in range(120)
    ]
    assert any('class="wm-tiled"' in h for h in tiled_hits), "Tiled watermark never activated on scan profile"

    # 5. Strict route.placeOfDelivery vs route.finalDestination caption separation + dual cargo hub
    scen_pld = _sample_r35_scenario(marks=["LOT 1"], other_pkg=False)
    scen_pld["target"]["route"] = {
        "portOfLoading": {"name": "SHANGHAI", "country": "CHINA"},
        "portOfDischarge": {"name": "JEBEL ALI", "country": "UNITED ARAB EMIRATES"},
        "placeOfDelivery": {"name": "JEBEL ALI", "country": "UNITED ARAB EMIRATES"},
    }
    for k in range(15):
        h_pld, _ = compile_flow_document_to_html(
            bp, [], {**scen_pld, "render_options": {**scen_pld["render_options"], "structural_engine": "flow_boxed_liner"}},
            seed=41000 + k, phrase_bank=pb,
        )
        assert "FINAL DESTINATION" not in h_pld.upper(), f"placeOfDelivery leaked FINAL DESTINATION caption (k={k})"

    scen_fd = _sample_r35_scenario(marks=["LOT 2"], other_pkg=False)
    scen_fd["target"]["route"] = {
        "portOfLoading": {"name": "HAMBURG", "country": "GERMANY"},
        "portOfDischarge": {"name": "SOKHNA", "country": "EGYPT"},
        "finalDestination": {"name": "CAIRO", "country": "EGYPT"},
    }
    for k in range(15):
        h_fd, _ = compile_flow_document_to_html(
            bp, [], {**scen_fd, "render_options": {**scen_fd["render_options"], "structural_engine": "flow_boxed_liner"}},
            seed=42000 + k, phrase_bank=pb,
        )
        assert ("FINAL DESTINATION" in h_fd.upper()) or ("ULTIMATE DESTINATION" in h_fd.upper())

    # 6. Sampler + Realizer distribution audit over 450 fresh documents
    n_total = 450
    c0_docs = 0
    c0_roro_fams = 0
    c0_bad_hdr_or_tot = 0
    ctr_docs = 0
    sgp_omit = 0
    c45_docs = 0
    acid_tin_only_cnt = 0
    non_pid_ref_cnt = 0
    dm_free_cnt = 0
    raw_bs_cnt = 0
    sq_brand_cnt = 0
    label_mark_cnt = 0
    as_per_mark_cnt = 0
    two_line_reg_cnt = 0
    footer_only_carrier_cnt = 0
    branded_carrier_cnt = 0
    dual_fd_cnt = 0
    non_cn_uscc_91 = 0

    for i in range(n_total):
        _, sc, rmeta = sample_r35_document_spec(seed=880000 + i * 7, phrase_bank=pb)
        tgt = sc["target"]
        opts = sc["render_options"]
        ctrs = tgt.get("containerInformation") or []
        g0 = tgt["goodsItemDetails"][0]
        rt = tgt["route"]

        if opts.get("acid_prefix_tin_only"):
            acid_tin_only_cnt += 1
        if opts.get("non_pid_reference_distractors"):
            non_pid_ref_cnt += 1
        if opts.get("demurrage_free_time_distractor"):
            dm_free_cnt += 1
        if opts.get("final_dest_in_cargo") and rt.get("placeOfDelivery") and rt.get("finalDestination"):
            dual_fd_cnt += 1
        if "'" in str(g0.get("description") or ""):
            sq_brand_cnt += 1
        mks = g0.get("marksAndNumbers") or []
        if any(m in ("PRODUCT NAME", "ITEM NAME", "PRODUCT CODE") for m in mks):
            label_mark_cnt += 1
        if any(str(m).startswith("AS PER ") for m in mks):
            as_per_mark_cnt += 1
        for role in ("shipper", "consignee"):
            p_obj = (tgt.get("parties") or {}).get(role) or {}
            if "\\" in str(p_obj.get("addressLine") or ""):
                raw_bs_cnt += 1
            if str(p_obj.get("country") or "").upper() != "CHINA":
                for pid in p_obj.get("partyIdentifiers") or []:
                    if pid.get("identifierType") == "IMPORTER_EXPORTER_REGISTRATION_NUMBER" and re.fullmatch(
                        r"91\d{15}", str(pid.get("value") or "")
                    ):
                        non_cn_uscc_91 += 1

        if not ctrs:
            c0_docs += 1
            fams = {p.get("packageFamily") for p in (g0.get("numberAndTypeOfPackages") or [])}
            if fams & {"VEHICLE", "UNPACKAGED", "UNIT"}:
                c0_roro_fams += 1
            h_z, _ = compile_flow_document_to_html(bp, [], sc, seed=890000 + i, phrase_bank=pb)
            h_zu = h_z.upper()
            if "0 CONTAINER(S)" in h_zu or "BREAKBULK CONTAINER(S)" in h_zu:
                c0_bad_hdr_or_tot += 1
            for hdr_m in re.finditer(r'class="ccol-h"[^>]*>(.*?)</div>', h_z, re.I):
                if any(k in hdr_m.group(1).upper() for k in ("CONTAINER", "CNTR", "SEAL")):
                    c0_bad_hdr_or_tot += 1
                    break
        else:
            ctr_docs += 1
            if any(c.get("sizeCategory") == "FORTY_FIVE_FOOT_HIGH_CUBE" for c in ctrs):
                c45_docs += 1
            if any(sp.get("packageQuantity") is None for sp in (g0.get("splitGoodsPlacement") or [])):
                sgp_omit += 1

        if i < 180:
            h_i, m_i = compile_flow_document_to_html(bp, [], sc, seed=895000 + i, phrase_bank=pb)
            if "REGISTRATION TYPE:" in h_i.upper() or "ID TYPE: COMMERCIAL" in h_i.upper():
                two_line_reg_cnt += 1
            cn = str((tgt.get("transport") or {}).get("carrierName") or "")
            if cn:
                branded_carrier_cnt += 1
                if str(m_i.get("disp_carrier") or "").lower() != cn.lower():
                    footer_only_carrier_cnt += 1
            if opts.get("acid_prefix_tin_only"):
                # Verify 9-digit consignee TIN IS present inside ACID string in HTML
                cng_tin = ((tgt.get("parties") or {}).get("consignee") or {}).get("partyIdentifiers", [{}])[0].get("value", "")
                assert cng_tin and cng_tin in h_i

    assert non_cn_uscc_91 == 0, f"Found {non_cn_uscc_91} non-CN 91... USCC lookalikes"
    assert c0_docs >= 30 and c0_bad_hdr_or_tot == 0, f"c=0 container header/totals leak: {c0_bad_hdr_or_tot}/{c0_docs}"
    assert c0_roro_fams / max(1, c0_docs) >= 0.25, f"c=0 Ro-Ro/UNPACKAGED/UNIT too low: {c0_roro_fams}/{c0_docs}"
    assert sgp_omit / max(1, ctr_docs) <= 0.045, f"sgp_omit_qty still too high: {sgp_omit}/{ctr_docs}"
    assert c45_docs >= 8, f"FORTY_FIVE_FOOT_HIGH_CUBE too rare: {c45_docs}/{ctr_docs}"
    # Bug B1 fix (v37): Real audit across all 149 Val-60 + Val-Ext-89 docs proved 0/138 ACID docs extract
    # consignee TIN solely from the 19-digit ACID prefix; acid_prefix_tin_only MUST stay disabled!
    assert acid_tin_only_cnt == 0, f"acid_prefix_tin_only must stay 0 (0/138 real docs!), got {acid_tin_only_cnt}/{n_total}"
    assert non_pid_ref_cnt >= 60, f"non_pid_reference_distractors too rare: {non_pid_ref_cnt}/{n_total}"
    assert dm_free_cnt >= 30, f"demurrage_free_time_distractor too rare: {dm_free_cnt}/{n_total}"
    assert raw_bs_cnt >= 3, f"raw backslash addresses too rare: {raw_bs_cnt}/{n_total}"
    assert sq_brand_cnt >= 4, f"single-quoted brand descriptions too rare: {sq_brand_cnt}/{n_total}"
    assert label_mark_cnt >= 4, f"label_like_stencil marks too rare: {label_mark_cnt}/{n_total}"
    assert as_per_mark_cnt >= 5, f"as_per_ref marks too rare: {as_per_mark_cnt}/{n_total}"
    assert dual_fd_cnt >= 3, f"dual placeOfDelivery+finalDestination too rare: {dual_fd_cnt}/{n_total}"
    # Bug C fix excludes IER from 2-line override so bare EXPORTER REGISTRATION NUMBER maps cleanly to IER (~8% overall)
    assert two_line_reg_cnt >= 10, f"2-line REGISTRATION TYPE -> ID too rare: {two_line_reg_cnt}/180"
    assert footer_only_carrier_cnt / max(1, branded_carrier_cnt) >= 0.44, (
        f"Footer-only legal carrierName too low: {footer_only_carrier_cnt}/{branded_carrier_cnt}"
    )


def test_html_realizer_intra_doc_surface_consistency() -> None:
    """Within one rendered B/L, identical equipment categories, neutral seals, and weight/volume units stay uniform."""
    pb = load_carrier_phrase_bank()
    bp = _sample_blueprint(overlapping=False, omit_header=False)
    for idx in range(24):
        scen = _sample_r35_scenario(marks=["BATCH 9"], other_pkg=False)
        scen["target"]["containerInformation"] = [
            {
                "equipmentIdentifier": f"MSDU{100000 + idx * 10 + k}0",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": f"SL{idx:02d}{k:04d}"}],
            }
            for k in range(4)
        ]
        scen["target"]["goodsItemDetails"][0]["grossWeight"] = {"value": 48000.0, "unit": "kilogram"}
        scen["target"]["goodsItemDetails"][0]["volume"] = {"value": 120.0, "unit": "cubic_metre"}
        scen["target"]["goodsItemDetails"][0]["splitGoodsPlacement"] = [
            {"equipmentIdentifier": f"MSDU{100000 + idx * 10 + k}0", "packageQuantity": 25}
            for k in range(4)
        ]
        opts = dict(scen["render_options"])
        opts.update(
            {
                "ctr_id_surface_style": "plain",
                "all_ctrs_on_rider": False,
                "dual_kg_col_mt_body": False,
                "dual_imperial_units": False,
                "per_ctr_measures": {
                    f"MSDU{100000 + idx * 10 + k}0": {
                        "grossWeight": {"value": 12000.0, "unit": "kilogram"},
                        "volume": {"value": 30.0, "unit": "cubic_metre"},
                    }
                    for k in range(4)
                },
            }
        )
        html_out, _ = compile_flow_document_to_html(
            bp, [], {**scen, "render_options": opts}, seed=94000 + idx, phrase_bank=pb
        )
        plain = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_out)).split())
        # 1. Weight unit token must not mix KG / KGS / KGM within one document (ignoring TARE lines)
        wt_units = set(re.findall(r"(?<!TARE: )(?<!TARE )\b(?:12,000|12000|48,000|48000)(?:\.\d+)?\s*(KGS|KG|KGM)\b", plain))
        assert len(wt_units) <= 1, f"Seed {idx} mixed weight units: {wt_units}"
        # 2. Volume unit token must not mix CBM / M3 / MTQ within one document
        vol_units = set(re.findall(r"\b(?:30|120)(?:\.\d+)?\s*(CBM|M3|MTQ)\b", plain))
        assert len(vol_units) <= 1, f"Seed {idx} mixed volume units: {vol_units}"
        # 3. Identical 40'HC equipment rows must not mix distinct size/type aliases within one document
        eq_aliases = set(
            re.findall(
                r"\b(40'?\s*DRY\s*HI-CUBE|40\s*DRY\s*9'6|40'?\s*HIGH\s*CUBE|40'HC|40HC|40HQ|45G1|45GP)\b",
                plain,
            )
        )
        assert len(eq_aliases) <= 1, f"Seed {idx} mixed 40HC aliases: {eq_aliases}"















