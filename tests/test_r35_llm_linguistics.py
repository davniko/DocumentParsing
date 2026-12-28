"""Unit tests for coupled R35 LLM linguistic completion, validation, and scenario merging."""

from __future__ import annotations

import json
import random
import re

import pytest

from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    load_hs6_commercial_phrases,
    sample_open_vocab_commodity,
)
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
    GeneratedPartyText,
    PartyLinguisticRequest,
    R35LinguisticOutput,
    R35LinguisticRequest,
    _apply_verbatim_address_quirk,
    _apply_verbatim_desc_quirk,
    apply_r35_linguistic_output,
    build_linguistic_request,
    to_ocr_safe_ascii,
    validate_r35_linguistic_output,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
    _load_maritime_dg,
    sample_r35_document_spec,
)
from document_ocr.training.tasks import get_training_task


def _sample_req(
    *,
    corridor: str = "uae",
    allow_origin_mark: bool = False,
    marks_mode: str = "substantive",
    handling_count: int = 1,
    regime: str = "standard",
    dg: dict[str, str] | None = None,
    include_country: bool = True,
    omit_strict: bool = False,
) -> R35LinguisticRequest:
    return R35LinguisticRequest(
        docSeed=1000017,
        corridor=corridor,
        originCountry="TURKEY",
        originPort="IZMIR",
        destinationCountry="UNITED ARAB EMIRATES",
        destinationPort="JEBEL ALI",
        hsCodes=["520522"],
        ukgtConcept="Single yarn of combed cotton fibres",
        packageSummary="420 CARTONS",
        regime=regime,  # type: ignore[arg-type]
        reeferTempCelsius=-18.0 if regime == "reefer" else None,
        dangerousGoods=dg,
        descriptionStyle="concise_commercial",
        descriptionLineCount=1,
        descriptionPunctStyle="plain_space",
        descriptionCasing="UPPER",
        includeQuoteOrInchSpec=False,
        parties=[
            PartyLinguisticRequest(
                role="shipper",
                countryCode="TR",
                countryName="TURKEY",
                city="IZMIR",
                includeCountryInAddress=include_country,
                omitCountryStrictly=omit_strict,
                casingStyle="UPPER",
                namingArchetype="local_founder_surname",
                addressNotationStyle="standard_comma",
                needContactName=True,
                contactNameStyle="bare_full_name",
                emailCount=1,
                emailStyle="corporate",
                websiteCount=1,
            ),
            PartyLinguisticRequest(
                role="consignee",
                countryCode="AE",
                countryName="UNITED ARAB EMIRATES",
                city="DUBAI",
                includeCountryInAddress=True,
                omitCountryStrictly=False,
                casingStyle="UPPER",
                namingArchetype="regional_geography",
                addressNotationStyle="standard_comma",
                needContactName=False,
                contactNameStyle="none",
                emailCount=1,
                emailStyle="freemail",
                websiteCount=0,
            ),
        ],
        marksMode=marks_mode,  # type: ignore[arg-type]
        marksLineCount=2 if marks_mode == "substantive" else 0,
        allowOriginMark=allow_origin_mark,
        handlingCount=handling_count,
        generateCarrierName=True,
        carrierWordBucket="four_plus_legal",
        carrierStartLetter="H",
        carrierNamingStyle="port_or_sea_geo",
        carrierTier="major_liner",
        carrierHqCity="HAMBURG",
        carrierHqCountry="GERMANY",
        carrierCasing="MIXED",
    )


def _valid_output() -> R35LinguisticOutput:
    return R35LinguisticOutput(
        goodsDescriptionLines=["NE 20/1 100% COMBED COTTON YARN FOR WEAVING"],
        carrierName="Hanseatic Nord Container Lines GmbH",
        parties=[
            GeneratedPartyText(
                role="shipper",
                name="EGE IPLIK TEKSTIL SAN. VE TIC. A.S.",
                addressLine="KEMALPASA OSB MAH. ANKARA CAD. NO: 24, 35730 IZMIR, TURKEY",
                contactName="MEHMET YILDIRIM",
                emailAddresses=["export@egeiplik.com.tr"],
                websiteUrls=["www.egeiplik.com.tr"],
            ),
            GeneratedPartyText(
                role="consignee",
                name="AL KHALEEJ TEXTILE IMPORTS L.L.C.",
                addressLine="WAREHOUSE 14, AL QUOZ INDUSTRIAL AREA 3, P.O. BOX 48192, DUBAI, U.A.E.",
                contactName=None,
                emailAddresses=["alkhaleejtextiles82@gmail.com"],
                websiteUrls=[],
            ),
        ],
        marksAndNumbers=["AL KHALEEJ", "DUBAI, UAE C/NO. 1-420"],
        handlingInstructions=["KEEP DRY - PROTECT FROM MOISTURE"],
    )


def test_to_ocr_safe_ascii_transliterates_native_diacritics() -> None:
    raw = "İkitelli OSB Mah. Şişli Cad. \u2014 Straße 12, São Paulo \u201926"
    assert to_ocr_safe_ascii(raw) == "Ikitelli OSB Mah. Sisli Cad. - Strasse 12, Sao Paulo '26"


def test_valid_output_passes_all_deterministic_gates() -> None:
    req = _sample_req(allow_origin_mark=False)
    clean, errs = validate_r35_linguistic_output(req, _valid_output())
    assert errs == []
    assert clean.goodsDescription == "NE 20/1 100% COMBED COTTON YARN FOR WEAVING"


def test_cable_core_spec_does_not_false_positive_temperature() -> None:
    req = _sample_req()
    out = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["4C X 2.5MM2 SHIELDED SIGNAL CABLE"]}
    )
    _, errs = validate_r35_linguistic_output(req, out)
    assert errs == []


@pytest.mark.parametrize(
    "carrier_name",
    [
        "DICLE DENIZCILIK SAN. VE TIC. A.S.",
        "NILE MARITIME TRANSPORT S.A.E.",
        "AL-KHALEEJ CONTAINER SERVICES FZE",
        "Hanseatic Freight Partners GmbH & Co. KG",
        "KOPER PORT SHIPPING D.O.O.",
        "SELATAN STRAIT SHIPPING PT.",
        "PT NUSANTARA OCEAN LINES",
    ],
)
def test_international_carrier_legal_suffixes_accepted(carrier_name: str) -> None:
    req = _sample_req()
    out = _valid_output().model_copy(update={"carrierName": carrier_name})
    _, errs = validate_r35_linguistic_output(req, out)
    assert errs == []


@pytest.mark.parametrize(
    ("mutator", "expected_substr"),
    [
        (
            lambda o: o.model_copy(update={"carrierName": "Maersk Line A/S"}),
            "forbidden real carrier",
        ),
        (
            lambda o: o.model_copy(
                update={"goodsDescriptionLines": ["COTTON YARN 12,400 KGS HS 520522"]}
            ),
            "weight_or_volume_in_desc",
        ),
        (
            lambda o: o.model_copy(
                update={"goodsDescriptionLines": ["FROZEN BEEF SET POINT -18C"]}
            ),
            "temperature_in_desc",
        ),
        (
            lambda o: o.model_copy(
                update={
                    "parties": [
                        o.parties[0].model_copy(
                            update={"addressLine": "ADD: KEMALPASA OSB, IZMIR, TURKEY VAT: TR1234567890"}
                        ),
                        o.parties[1],
                    ]
                }
            ),
            "forbidden prefix/contact/tax",
        ),
        (
            lambda o: o.model_copy(
                update={
                    "parties": [
                        o.parties[0].model_copy(
                            update={"addressLine": "KEMALPASA OSB MAH. NO: 24, 35730 IZMIR"}
                        ),
                        o.parties[1],
                    ]
                }
            ),
            "must include TURKEY",
        ),
        (
            lambda o: o.model_copy(update={"marksAndNumbers": ["AL KHALEEJ", "MADE IN TURKEY"]}),
            "allowOriginMark=false",
        ),
        (
            lambda o: o.model_copy(update={"handlingInstructions": ["MAINTAIN TEMPERATURE -18 CELSIUS"]}),
            "Section 17.5 forbidden term",
        ),
        (
            lambda o: o.model_copy(
                update={
                    "parties": [
                        o.parties[0].model_copy(update={"name": "EGE TRADING TRADING A.S."}),
                        o.parties[1],
                    ]
                }
            ),
            "doubled word",
        ),
        (
            lambda o: o.model_copy(
                update={
                    "parties": [
                        o.parties[0].model_copy(
                            update={"addressLine": "PLOT 12, 10TH OF RAMADAN, CAIRO, EGYPT, TURKEY"}
                        ),
                        o.parties[1],
                    ]
                }
            ),
            "leaks Egypt",
        ),
    ],
)
def test_validator_catches_all_leakage_and_policy_violations(mutator, expected_substr: str) -> None:
    req = _sample_req(allow_origin_mark=False)
    mutated = mutator(_valid_output())
    _, errs = validate_r35_linguistic_output(req, mutated)
    assert any(expected_substr in e for e in errs), f"Expected {expected_substr!r} in {errs}"


def test_omit_country_strictly_rejects_printed_country() -> None:
    req = _sample_req(include_country=False, omit_strict=True)
    _, errs = validate_r35_linguistic_output(req, _valid_output())
    assert any("must NOT mention TURKEY" in e for e in errs)


def test_dg_requires_proper_shipping_name_coverage() -> None:
    req = _sample_req(
        regime="dangerous_goods",
        dg={
            "unNumber": "3480",
            "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
            "properShippingName": "LITHIUM ION BATTERIES",
        },
    )
    bad = _valid_output().model_copy(update={"goodsDescriptionLines": ["INDUSTRIAL ELECTRONIC CELLS"]})
    _, errs_bad = validate_r35_linguistic_output(req, bad)
    assert any("properShippingName" in e for e in errs_bad)

    good = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["LITHIUM ION BATTERIES FOR SOLAR STORAGE MODULES"]}
    )
    _, errs_good = validate_r35_linguistic_output(req, good)
    assert errs_good == []

    # Official IMDG PSN containing qualitative 'TEMPERATURE CONTROLLED' must not trip numeric temp check
    req_tc = _sample_req(
        regime="dangerous_goods",
        dg={
            "unNumber": "3119",
            "hazardCategory": "OXIDIZING_SUBSTANCES_AND_ORGANIC_PEROXIDES",
            "properShippingName": "ORGANIC PEROXIDE TYPE F, LIQUID, TEMPERATURE CONTROLLED",
        },
    )
    good_tc = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["ORGANIC PEROXIDE TYPE F, LIQUID, TEMPERATURE CONTROLLED"]}
    )
    _, errs_tc = validate_r35_linguistic_output(req_tc, good_tc)
    assert errs_tc == []

    # Official cryogenic IMDG PSN containing 'REFRIGERATED LIQUID' must not trip dry-vs-reefer conflict
    req_cryo = _sample_req(
        regime="dangerous_goods",
        dg={
            "unNumber": "1003",
            "hazardCategory": "GASES",
            "properShippingName": "AIR, REFRIGERATED LIQUID, (CRYOGENIC LIQUID)",
        },
    )
    good_cryo = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["AIR, REFRIGERATED LIQUID, (CRYOGENIC LIQUID) IN ISO TANK"]}
    )
    _, errs_cryo = validate_r35_linguistic_output(req_cryo, good_cryo)
    assert errs_cryo == []

    # R35 Pydantic cargo boilerplate guard (e.g. company mark 'STC PTE LTD') must be rejected before caching
    req_mk = _sample_req()
    bad_mk = _valid_output().model_copy(update={"marksAndNumbers": ["STC PTE LTD", "LOT 442"]})
    _, errs_mk = validate_r35_linguistic_output(req_mk, bad_mk)
    assert any("carrier boilerplate" in e for e in errs_mk)


def test_commercial_registries_exclude_narcotics_and_military_ordnance() -> None:
    hs_rows = load_hs6_commercial_phrases()
    assert len(hs_rows) >= 3500
    for row in hs_rows:
        low = row["phrase"].lower()
        assert "cocaine" not in low
        assert "heroin" not in low
        assert "plutonium" not in low
        assert "tetrahydrocannabinol" not in low
        assert "barbiturate" not in low
        assert "benzodiazepine" not in low
        assert "safrole" not in low
        assert "heavy water" not in low
        assert "phenylacetone" not in low
        assert "chloropicrin" not in low
        assert "thiodiglycol" not in low
        assert not row["hs6"].startswith(("2939", "2844", "93", "293295", "121130", "291431", "293336", "29315"))
    dg_rows = _load_maritime_dg()
    assert len(dg_rows) >= 1600
    classes_present = {dg["hazardCategory"] for dg in dg_rows}
    assert len(classes_present) == 9, f"Expected all 9 IMDG classes, got {classes_present}"
    for dg in dg_rows:
        psn = dg["properShippingName"].upper()
        assert "WHITE PHOSPHORUS" not in psn
        assert "AMMUNITION" not in psn
        assert "TORPEDO" not in psn
        assert "GRENADE" not in psn
        assert "CARTRIDGES FOR WEAPONS" not in psn
        assert "FISSILE" not in psn
        assert "TEAR GAS" not in psn
        assert psn != "PHOSGENE" and " PHOSGENE" not in psn


def test_reefer_commodities_couple_hs_chapters_and_temperature_physics() -> None:
    import random

    rng = random.Random(2026)
    allowed_reefer_ch2 = {"02", "03", "04", "07", "08", "16", "20", "21", "29", "30"}
    for _ in range(40):
        comm = sample_open_vocab_commodity(is_reefer=True, is_breakbulk=False, rng=rng)
        hs2 = str(comm["hs_codes"][0])[:2]
        t_c = float(comm["temp_celsius"])
        assert hs2 in allowed_reefer_ch2
        if hs2 in ("07", "08", "20", "29", "30"):
            assert t_c > 0.0, f"Fresh produce/pharma/chem ch={hs2} got freezing temp {t_c}"


def test_build_and_apply_preserves_r35_schema_and_synchronizes_carrier_and_repeated_notify() -> None:
    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    found_repeated = False
    handling_by_arch = {
        "stackability": "UNSTACKABLE",
        "on_deck_risk": "SHIPPED ON DECK AT SHIPPER'S SOLE RISK",
        "reefer_vent_open": "VENTILATION 20 CBM/HR OPEN",
        "reefer_vent_closed": "WITH DESIGNATED VENTILATION CLOSED",
        "reefer_humidity": "HUMIDITY 85%",
        "cold_clean_storage": "SHOULD BE STORED IN A COLD AND CLEAN PLACE",
        "moisture_dry": "KEEP DRY - PROTECT FROM MOISTURE",
        "under_deck_or_hold": "STOW UNDER DECK",
        "stowage_imdg": "STOWAGE CATEGORY B - EmS F-A, S-B",
        "care_orientation": "FRAGILE - HANDLE WITH CARE",
    }
    for seed in range(1000000, 1000000 + 25 * 17, 17):
        _cond, scenario, render_meta = sample_r35_document_spec(seed=seed)
        req = build_linguistic_request(seed, scenario, render_meta)
        # Synthesize a deterministic compliant mock R35LinguisticOutput respecting v3 buckets & archetypes
        mock_parties = []
        for idx, p in enumerate(req.parties):
            if p.addressLengthBucket == "ultra_short_city":
                base_addr = p.city
            elif p.addressLengthBucket == "short":
                base_addr = (
                    p.city if p.landmarkFirstUnnumbered else f"PLOT {10 + idx} PORT RD {p.city}"
                )
            elif p.addressLengthBucket == "long_detailed":
                # The leading landmark already supplies the district. Leave room for the country.
                district = "" if p.landmarkFirstUnnumbered else "PORT DISTRICT "
                base_addr = (
                    f"OFFICE {400 + idx} INTERNATIONAL LOGISTICS CENTRE PHASE II "
                    f"SECTOR {idx + 1} {district}{p.city}"
                )
            elif p.addressLengthBucket == "very_long_complex":
                base_addr = (
                    f"SUITE {400 + idx} FLOOR 8 TOWER B MARITIME LOGISTICS ESTATE PHASE III "
                    f"BLOCK 12 SECTOR {idx + 1} PORT INDUSTRIAL DISTRICT {p.city}"
                )
            else:
                base_addr = f"PLOT {10 + idx} INDUSTRIAL DISTRICT {p.city}"
            if p.addressNotationStyle == "colon_labeled":
                base_addr = f"NO:{10 + idx} {base_addr}"
            elif p.addressNotationStyle == "slash_notation":
                base_addr = f"2/F {base_addr}"
            elif p.addressNotationStyle == "paren_postal":
                base_addr = f"{base_addr} (215026)"
            if p.landmarkFirstUnnumbered:
                base_addr = f"PORT ZONE {base_addr}"
            full_addr = f"{base_addr}, {p.countryName}" if p.includeCountryInAddress else base_addr
            if p.addressNotationStyle == "single_comma" and full_addr.count(",") > 1:
                full_addr = full_addr.replace(",", "", full_addr.count(",") - 1)
            if p.namingArchetype == "mena_for_trade":
                if p.nameLengthBucket == "long_multiline":
                    mock_name = f"ALMANSOUR {p.role.upper()} CO. FOR GENERAL IMPORT AND EXPORT {seed % 997}"
                else:
                    mock_name = f"ALMANSOUR {p.role.upper()} FOR IMPORT AND EXPORT {seed % 97}"
            elif p.nameLengthBucket == "terse_short":
                mock_name = f"BOREALIS {p.role[:4].upper()} {seed % 97}"
            elif p.nameLengthBucket == "long_multiline":
                mock_name = f"BOREALIS INTERNATIONAL {p.role.upper()} MARITIME LOGISTICS {seed % 997} CO., LTD."
            else:
                mock_name = f"BOREALIS {p.role.upper()} {seed % 997} LTD."
            if p.includeQuotedTradeAlias:
                mock_name = f'{mock_name} "KRONOS"'
            mock_cname = (
                (
                    "TARIQ HASSAN; KARIM NABIL"
                    if p.contactNameStyle == "dual_contact"
                    else ("MR. TARIQ HASSAN" if p.contactNameStyle == "titled_name" else "TARIQ HASSAN")
                )
                if p.needContactName
                else None
            )
            mock_parties.append(
                GeneratedPartyText(
                    role=p.role,
                    name=mock_name,
                    addressLine=full_addr,
                    contactName=mock_cname,
                    emailAddresses=[f"ops{k}@borealis{p.role.lower()}.com" for k in range(p.emailCount)],
                    websiteUrls=[f"www.borealis{p.role.lower()}.com" for _ in range(p.websiteCount)],
                )
            )
        dg_prefix = f"{req.dangerousGoods['properShippingName']} - " if req.dangerousGoods else ""
        paren_tag = " (PPGI)" if req.includeParentheticalQualifier else ""
        sq_tag = " 'KRONOS' BRAND" if req.includeSingleQuotedBrand else ""
        orig_tail = f" ORIGIN: {req.originCountry}" if req.embedOriginInDesc else ""
        desc_lines_by_style = {
            "ultra_short": [f"{dg_prefix}STEEL PIPES"],
            "concise_commercial": [f"{dg_prefix}COLD ROLLED CARBON STEEL SHEETS{paren_tag}{sq_tag}{orig_tail}"],
            "spec_brand_grade": [
                f"{dg_prefix}COLD ROLLED CARBON STEEL SHEETS{paren_tag} GRADE DC01 0.8MM X 1250MM{sq_tag}{orig_tail}"
            ],
            "multi_item_stacked": [
                f"{dg_prefix}COLD ROLLED CARBON STEEL SHEETS{paren_tag} GRADE DC01",
                f"HOT DIPPED GALVANIZED STEEL PLATES 1.2MM{sq_tag}{orig_tail}",
            ],
            "dense_commercial_spec": [
                f"{dg_prefix}COLD ROLLED CARBON STEEL SHEETS{paren_tag} GRADE DC01 0.8MM X 1250MM MILL EDGE",
                "HOT DIPPED GALVANIZED STRUCTURAL PLATES Z275 COATING 25KG/UNIT SPEC",
                f"PRECISION INDUSTRIAL STEEL CHANNELS AND FASTENERS SERIES 316L{sq_tag}{orig_tail}",
            ],
        }[req.descriptionStyle]
        if req.marksMode == "substantive":
            if req.marksArchetype == "single_brand_or_ref":
                mock_marks: list[str] | None = ["KRONOS TRADING"]
            elif req.marksArchetype == "as_per_ref":
                mock_marks = ["AS PER APPENDIX"]
            elif req.marksArchetype == "label_like_stencil":
                mock_marks = [
                    "PRODUCT NAME",
                    "LOT NO. A48291",
                    f"MADE IN {req.originCountry}" if req.allowOriginMark else "CARTON NOS: 01 TO 350",
                ]
            elif req.marksArchetype == "chassis_serial":
                mock_marks = ["CHASSIS NO: WDB9634031L892411"]
            elif req.marksArchetype == "batch_prod_exp_dates":
                mock_marks = [
                    "BATCH NO: B2026-44",
                    "PROD DATE: 12/04/2026",
                    f"MADE IN {req.originCountry}" if req.allowOriginMark else "EXP DATE: 12/04/2028",
                ]
            elif req.marksArchetype == "order_supplier_ref":
                mock_marks = [
                    "PO NO: 4500918273",
                    f"MADE IN {req.originCountry}" if req.allowOriginMark else "MODEL: KRN-420",
                ]
            elif req.marksArchetype in ("long_export_stencil", "multi_lot_pairs"):
                mock_marks = [f"LOT REF {k + 1}" for k in range(max(5, req.marksLineCount))]
                if req.allowOriginMark:
                    mock_marks[-1] = f"MADE IN {req.originCountry}"
            else:
                mock_marks = [f"CONSIGNEE REF {k + 1}" for k in range(max(2, req.marksLineCount))]
                if req.allowOriginMark:
                    mock_marks[-1] = f"MADE IN {req.originCountry}"
        else:
            mock_marks = None
        mock_handling = (
            [handling_by_arch[a] for a in req.handlingArchetypes]
            if req.handlingCount > 0
            else None
        )
        mock_carrier: str | None = None
        if req.generateCarrierName:
            mock_carrier = {
                "one_word_brand": "NAVARRO",
                "two_word_brand": "SIDRA LINE",
                "three_word": "Nordic Sea Lines",
                "four_plus_legal": "Nordic Baltic Container Lines A/S",
            }[req.carrierWordBucket]
        mock_out = R35LinguisticOutput(
            goodsDescriptionLines=desc_lines_by_style,
            carrierName=mock_carrier,
            parties=mock_parties,
            marksAndNumbers=mock_marks,
            handlingInstructions=mock_handling,
        )
        clean_out, errs = validate_r35_linguistic_output(req, mock_out)
        assert errs == [], f"Seed {seed} failed validation: {errs}"

        merged = apply_r35_linguistic_output(scenario, render_meta, clean_out, doc_seed=seed)
        canon = r35_task.canonicalize(merged["target"])
        # Verbatim desc quirk may tighten spacing around '-' or ':', preserving all alphanumeric tokens
        assert re.sub(r"[^A-Za-z0-9]", "", canon["goodsItemDetails"][0]["description"]) == re.sub(
            r"[^A-Za-z0-9]", "", clean_out.goodsDescription
        )
        if clean_out.carrierName:
            assert canon["transport"]["carrierName"] == clean_out.carrierName
            if merged["render_options"].get("footer_corporate_lines"):
                assert any(
                    clean_out.carrierName in ln
                    for ln in merged["render_options"]["footer_corporate_lines"]
                )
        ctx = render_meta["linguistic_context"]
        if ctx["notify_mode"] == "repeated_consignee":
            found_repeated = True
            assert canon["parties"]["notifyParties"][0]["name"] == canon["parties"]["consignee"]["name"]
            assert (
                canon["parties"]["notifyParties"][0]["addressLine"]
                == canon["parties"]["consignee"]["addressLine"]
            )
    assert found_repeated, "Expected at least one repeated_consignee scenario in 25 seeds"


def test_deterministic_casing_and_no_comma_enforcement() -> None:
    req = _sample_req()
    req_upper = req.model_copy(
        update={
            "descriptionCasing": "UPPER",
            "carrierCasing": "UPPER",
            "handlingCasing": "UPPER",
            "handlingArchetypes": ["stowage_imdg"],
            "parties": [
                req.parties[0].model_copy(
                    update={
                        "casingStyle": "UPPER",
                        "addressCasingStyle": "UPPER",
                        "addressNotationStyle": "no_comma_space",
                    }
                ),
                req.parties[1].model_copy(
                    update={
                        "casingStyle": "MIXED",
                        "addressCasingStyle": "MIXED",
                        "addressNotationStyle": "standard_comma",
                    }
                ),
            ],
        }
    )
    mixed_out = _valid_output().model_copy(
        update={
            "goodsDescriptionLines": ["Combed Cotton Yarn For Weaving"],
            "carrierName": "Hanseatic Nord Container Lines GmbH",
            "handlingInstructions": ["Stowage Category B - EmS F-A, S-B"],
            "parties": [
                _valid_output().parties[0].model_copy(
                    update={
                        "name": "Ege Iplik Tekstil San. Ve Tic. A.S.",
                        "addressLine": "Kemalpasa OSB Mah., Ankara Cad. No: 24, 35730 Izmir, Turkey",
                        "contactName": "Mehmet Yildirim",
                    }
                ),
                _valid_output().parties[1].model_copy(
                    update={
                        "name": "Al Khaleej Textile Imports L.L.C.",
                        "addressLine": "Warehouse 14, Al Quoz Industrial Area 3, Dubai, U.A.E.",
                    }
                ),
            ],
        }
    )
    clean, errs = validate_r35_linguistic_output(req_upper, mixed_out)
    assert errs == []
    assert clean.goodsDescription == "COMBED COTTON YARN FOR WEAVING"
    assert clean.carrierName == "HANSEATIC NORD CONTAINER LINES GMBH"
    assert clean.parties[0].name == "EGE IPLIK TEKSTIL SAN. VE TIC. A.S."
    assert "," not in clean.parties[0].addressLine
    assert clean.parties[0].addressLine == "KEMALPASA OSB MAH. ANKARA CAD. NO: 24 35730 IZMIR TURKEY"
    assert clean.parties[0].contactName == "MEHMET YILDIRIM"
    # MIXED party retains Title Case and commas
    assert clean.parties[1].name == "Al Khaleej Textile Imports L.L.C."
    assert "," in clean.parties[1].addressLine
    # EmS canonical capitalization preserved when present
    assert clean.handlingInstructions == ["Stowage Category B - EmS F-A, S-B"]


def test_verbatim_punctuation_quirks_preserve_alphanumeric_tokens() -> None:
    sample_addr = "PLOT 14, IKITELLI CAD. NO: 38 - BASAKSEHIR, 34490 ISTANBUL, TURKEY"
    orig_alnum = re.sub(r"[^A-Za-z0-9]", "", sample_addr)
    variants = {_apply_verbatim_address_quirk(sample_addr, random.Random(s)) for s in range(200)}
    assert len(variants) >= 4
    for v in variants:
        assert re.sub(r"[^A-Za-z0-9]", "", v) == orig_alnum
    assert any(v.endswith(".") for v in variants)
    assert any("NO:38" in v for v in variants)
    assert any(" , " in v for v in variants)

    sample_desc = "HDPE GRANULES - GRADE: M200056"
    desc_variants = {_apply_verbatim_desc_quirk(sample_desc, random.Random(s)) for s in range(200)}
    assert len(desc_variants) >= 2
    for dv in desc_variants:
        assert re.sub(r"[^A-Za-z0-9]", "", dv) == re.sub(r"[^A-Za-z0-9]", "", sample_desc)


@pytest.mark.parametrize(("unit", "length"), [(40, 135), (402, 136)])
def test_long_detailed_address_length_includes_landmark_and_country(unit: int, length: int) -> None:
    # The former seed 1000153 merge fixture exceeded the validator limit by one character.
    req = _sample_req()
    req.parties[1] = req.parties[1].model_copy(
        update={
            "role": "deliveryAgent",
            "city": "INTERNATIONAL CITY",
            "addressLengthBucket": "long_detailed",
            "addressNotationStyle": "slash_notation",
            "landmarkFirstUnnumbered": True,
        }
    )
    address = (
        f"NORTH/SOUTH PORT ZONE UNIT {unit} FLOOR 4 MARITIME INDUSTRIAL PARK PHASE II "
        "SECTOR 3 PORT DISTRICT INTERNATIONAL CITY, UNITED ARAB EMIRATES"
    )
    assert len(address) == length
    out = _valid_output()
    out.parties[1] = out.parties[1].model_copy(
        update={"role": "deliveryAgent", "addressLine": address}
    )
    _, errs = validate_r35_linguistic_output(req, out)
    if length == 135:
        assert errs == []
    else:
        assert errs == [
            f"parties.deliveryAgent.addressLine length 136 outside [16, 135]: {address!r}"
        ]


def test_v3_validators_enforce_address_length_handling_and_marks_archetypes() -> None:
    # 1. addressLengthBucket='long_detailed' rejects short 44-char address
    req_long = _sample_req().model_copy(
        update={
            "parties": [
                _sample_req().parties[0].model_copy(update={"addressLengthBucket": "long_detailed"}),
                _sample_req().parties[1],
            ]
        }
    )
    short_addr_out = _valid_output().model_copy(
        update={
            "parties": [
                _valid_output().parties[0].model_copy(update={"addressLine": "PLOT 14, ALIA ST, IZMIR, TURKEY"}),
                _valid_output().parties[1],
            ]
        }
    )
    _, errs = validate_r35_linguistic_output(req_long, short_addr_out)
    assert any("long_detailed" in e for e in errs)

    # 2. handlingArchetypes prevents collapse onto 'KEEP DRY' & enforces open vs closed vents & humidity
    req_stack = _sample_req().model_copy(update={"handlingArchetypes": ["stackability"]})
    _, errs_stack = validate_r35_linguistic_output(req_stack, _valid_output())
    assert any("archetype='stackability'" in e for e in errs_stack)

    req_vent_open = _sample_req(regime="reefer").model_copy(update={"handlingArchetypes": ["reefer_vent_open"]})
    bad_vent_open = _valid_output().model_copy(update={"handlingInstructions": ["VENTILATION CLOSED"]})
    _, errs_vo = validate_r35_linguistic_output(req_vent_open, bad_vent_open)
    assert any("reefer_vent_open" in e for e in errs_vo)

    req_hum = _sample_req(regime="reefer").model_copy(update={"handlingArchetypes": ["reefer_humidity"]})
    bad_hum = _valid_output().model_copy(update={"handlingInstructions": ["VENTILATION 25% OPEN"]})
    _, errs_hm = validate_r35_linguistic_output(req_hum, bad_hum)
    assert any("reefer_humidity" in e for e in errs_hm)
    good_hum = _valid_output().model_copy(update={"handlingInstructions": ["HUMIDITY 85%"]})
    _, errs_hm_ok = validate_r35_linguistic_output(req_hum, good_hum)
    assert errs_hm_ok == []

    # 3. marksArchetype enforces single_brand_or_ref, chassis_serial, batch_prod_exp_dates
    req_single = _sample_req().model_copy(update={"marksArchetype": "single_brand_or_ref", "marksLineCount": 1})
    _, errs_mk = validate_r35_linguistic_output(req_single, _valid_output())
    assert any("single_brand_or_ref" in e for e in errs_mk)

    req_vin = _sample_req().model_copy(update={"marksArchetype": "chassis_serial", "marksLineCount": 1})
    bad_vin = _valid_output().model_copy(update={"marksAndNumbers": ["AL KHALEEJ DUBAI"]})
    _, errs_vin = validate_r35_linguistic_output(req_vin, bad_vin)
    assert any("chassis_serial" in e for e in errs_vin)
    good_vin = _valid_output().model_copy(update={"marksAndNumbers": ["CHASSIS NO: JTMBH31V80D042911"]})
    _, errs_vin_ok = validate_r35_linguistic_output(req_vin, good_vin)
    assert errs_vin_ok == []


def test_v4_long_multiline_names_descriptions_and_order_ref_marks() -> None:
    """Verify v4 linguistic controls: long_multiline party names, wider spec/multi desc ranges, order_supplier_ref marks."""
    req_long_name = _sample_req().model_copy(
        update={
            "parties": [
                _sample_req().parties[0].model_copy(update={"nameLengthBucket": "long_multiline"}),
                _sample_req().parties[1],
            ]
        }
    )
    # Default 36-char shipper name is rejected for long_multiline (<38 chars)
    _, errs_short = validate_r35_linguistic_output(req_long_name, _valid_output())
    assert any("long_multiline" in e for e in errs_short)

    ok_long = _valid_output().model_copy(
        update={
            "parties": [
                _valid_output().parties[0].model_copy(
                    update={"name": "EGE ANADOLU TEKSTIL IPLIK SANAYI VE TICARET A.S. (IZMIR BRANCH)"}
                ),
                _valid_output().parties[1],
            ]
        }
    )
    _, errs_ok = validate_r35_linguistic_output(req_long_name, ok_long)
    assert errs_ok == []

    # order_supplier_ref marks archetype accepts PO / ITEM / MODEL / ORDER refs and rejects bare brand
    req_ord = _sample_req().model_copy(update={"marksArchetype": "order_supplier_ref", "marksLineCount": 2})
    bad_ord = _valid_output().model_copy(update={"marksAndNumbers": ["AL KHALEEJ", "DUBAI UAE"]})
    _, errs_ord_bad = validate_r35_linguistic_output(req_ord, bad_ord)
    assert any("order_supplier_ref" in e for e in errs_ord_bad)

    good_ord = _valid_output().model_copy(update={"marksAndNumbers": ["PO NO: 4500192831", "STYLE: KRN-204"]})
    _, errs_ord_ok = validate_r35_linguistic_output(req_ord, good_ord)
    assert errs_ord_ok == []

    # Expanded dense_commercial_spec accepts 220-char rich multi-line commercial commodity descriptions
    req_multi = _sample_req().model_copy(
        update={"descriptionStyle": "dense_commercial_spec", "descriptionLineCount": 3}
    )
    rich_lines = [
        "100% COMBED RING SPUN COTTON YARN NE 30/1 WAXED FOR KNITTING 25KG/BAG",
        "CARDED COTTON YARN NE 20/1 FOR WEAVING IN 1000 KG IBC TOTE",
        "DYED POLYESTER COTTON BLEND YARN 65/35 691 PIECES FOR GARMENT MANUFACTURING",
    ]
    ok_multi = _valid_output().model_copy(update={"goodsDescriptionLines": rich_lines})
    _, errs_multi = validate_r35_linguistic_output(req_multi, ok_multi)
    assert errs_multi == []


def test_v30_short_carriers_per_unit_specs_long_marks_and_extreme_addresses() -> None:
    """Guard v30 v9b linguistic upgrades: 1-2 word carriers, intrinsic per-unit specs, 5-8 line marks, extreme addresses."""
    # 1. 1-word and 2-word carrier brands pass without mandatory legal suffix
    req_1w = _sample_req().model_copy(update={"carrierWordBucket": "one_word_brand"})
    _, errs_1w = validate_r35_linguistic_output(req_1w, _valid_output().model_copy(update={"carrierName": "NAVARRO"}))
    assert errs_1w == []

    req_2w = _sample_req().model_copy(update={"carrierWordBucket": "two_word_brand"})
    _, errs_2w = validate_r35_linguistic_output(req_2w, _valid_output().model_copy(update={"carrierName": "SIDRA LINE"}))
    assert errs_2w == []

    # 2. Intrinsic per-unit specs (`25KG/BAG`, `1000 KG IBC`, `691 PIECES`) pass while shipment totals fail
    req_spec = _sample_req().model_copy(update={"descriptionStyle": "spec_brand_grade"})
    ok_spec = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["CAUSTIC SODA FLAKES 99% IN 25KG/BAG AND 1000 KG IBC 691 PIECES"]}
    )
    _, errs_spec = validate_r35_linguistic_output(req_spec, ok_spec)
    assert errs_spec == []

    bad_lead_pkg = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["500 BAGS CAUSTIC SODA FLAKES 99% INDUSTRIAL GRADE"]}
    )
    _, errs_pkg = validate_r35_linguistic_output(req_spec, bad_lead_pkg)
    assert any("pkg_count_in_desc" in e for e in errs_pkg)

    # 3. 5-8 line marks (`long_export_stencil`) pass cleanly
    req_long_mk = _sample_req(allow_origin_mark=True).model_copy(
        update={"marksArchetype": "long_export_stencil", "marksLineCount": 6}
    )
    ok_mk = _valid_output().model_copy(
        update={
            "marksAndNumbers": [
                "AL KHALEEJ TEXTILE",
                "JEBEL ALI, U.A.E.",
                "PO NO: 450091827",
                "ITEM: YARN-30/1",
                "C/NO: 1-420",
                "MADE IN TURKEY",
            ]
        }
    )
    _, errs_mk = validate_r35_linguistic_output(req_long_mk, ok_mk)
    assert errs_mk == []

    # 4. ultra_short_city (<20c) and very_long_complex (120+c) addresses pass cleanly
    req_ext = _sample_req().model_copy(
        update={
            "parties": [
                _sample_req().parties[0].model_copy(update={"addressLengthBucket": "ultra_short_city"}),
                _sample_req().parties[1].model_copy(update={"addressLengthBucket": "very_long_complex"}),
            ]
        }
    )
    ok_ext = _valid_output().model_copy(
        update={
            "parties": [
                _valid_output().parties[0].model_copy(update={"addressLine": "IZMIR, TURKEY"}),
                _valid_output().parties[1].model_copy(
                    update={
                        "addressLine": (
                            "SUITE 1408, FLOOR 14, AL KHALEEJ LOGISTICS TOWER B, PLOT S40212, "
                            "JEBEL ALI FREE ZONE SOUTH EXTENSION PHASE II, P.O. BOX 48192, DUBAI, UNITED ARAB EMIRATES"
                        )
                    }
                ),
            ]
        }
    )
    _, errs_ext = validate_r35_linguistic_output(req_ext, ok_ext)
    assert errs_ext == []


def test_v10_donor_free_granularity_and_semantic_contradiction_guards() -> None:
    """Guard v10 donor-free granularity blueprints and zero-contradiction validators."""
    # 1. Contradictory package noun blocked on specific primaryPackageFamily, allowed on match / generic / commodity noun
    req_drum = _sample_req().model_copy(
        update={
            "primaryPackageFamily": "DRUM",
            "packageSummary": "80 DRUMS",
            "ukgtConcept": "Lubricating mineral base oil",
            "descriptionStyle": "concise_commercial",
        }
    )
    bad_bag = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["MINERAL BASE OIL IN 25KG BAGS"]}
    )
    _, errs_bag = validate_r35_linguistic_output(req_drum, bad_bag)
    assert any("conflicting package noun (BAG)" in e for e in errs_bag)

    ok_drum = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["MINERAL BASE OIL IN 200L DRUMS"]}
    )
    _, errs_drum = validate_r35_linguistic_output(req_drum, ok_drum)
    assert errs_drum == []

    # Unauthorized packaging material ('STEEL DRUMS' when packageSummary omits STEEL) is blocked,
    # while explicitly authorized '80 STEEL DRUMS' is accepted!
    bad_mat = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["MINERAL BASE OIL IN 200L STEEL DRUMS"]}
    )
    _, errs_mat = validate_r35_linguistic_output(req_drum, bad_mat)
    assert any("unauthorized packaging material" in e for e in errs_mat)
    req_steel = req_drum.model_copy(update={"packageSummary": "80 STEEL DRUMS"})
    _, errs_steel = validate_r35_linguistic_output(req_steel, bad_mat)
    assert errs_steel == []

    # Generic PACKAGE allows inner retail packing wording
    req_generic = req_drum.model_copy(
        update={"primaryPackageFamily": "PACKAGE", "packageSummary": "120 PACKAGES"}
    )
    _, errs_gen = validate_r35_linguistic_output(req_generic, bad_bag)
    assert errs_gen == []

    # Commodity-intrinsic noun in ukgtConcept ('GLASS BOTTLES' on PALLET) is allowed
    req_bottles = req_drum.model_copy(
        update={
            "primaryPackageFamily": "PALLET",
            "packageSummary": "40 PALLETS",
            "ukgtConcept": "Carboys, bottles, flasks and jars of glass",
        }
    )
    ok_bottles = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["AMBER PHARMACEUTICAL GLASS BOTTLES 250ML"]}
    )
    _, errs_bot = validate_r35_linguistic_output(req_bottles, ok_bottles)
    assert errs_bot == []

    # 2. Frozen / chilled blocked under regime='standard', allowed under regime='reefer'
    bad_frozen = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["FROZEN GREEN PEAS GRADE A"]}
    )
    _, errs_dry = validate_r35_linguistic_output(req_drum, bad_frozen)
    assert any("frozen/chilled/refrigerated" in e for e in errs_dry)

    req_reefer = req_drum.model_copy(
        update={"regime": "reefer", "reeferTempCelsius": -18.0, "primaryPackageFamily": "CARTON", "packageSummary": "1200 CARTONS"}
    )
    _, errs_reefer = validate_r35_linguistic_output(req_reefer, bad_frozen)
    assert errs_reefer == []

    # 3. Duplicate cargo header caption in goodsDescription rejected
    bad_hdr = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["DESCRIPTION OF GOODS: INDUSTRIAL LUBRICANT OIL"]}
    )
    _, errs_hdr = validate_r35_linguistic_output(req_drum, bad_hdr)
    assert any("cargo_header_in_desc" in e for e in errs_hdr)

    # 4. embedOriginInDesc=True requires explicit MADE IN / ORIGIN cue
    req_orig = req_drum.model_copy(update={"embedOriginInDesc": True, "originCountry": "TURKEY"})
    bad_orig = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["MINERAL BASE OIL TURKEY EXPORT QUALITY"]}
    )
    _, errs_orig_bad = validate_r35_linguistic_output(req_orig, bad_orig)
    assert any("explicit 'MADE IN' or 'ORIGIN:'" in e for e in errs_orig_bad)

    ok_orig = _valid_output().model_copy(
        update={"goodsDescriptionLines": ["MINERAL BASE OIL ORIGIN: TURKEY"]}
    )
    _, errs_orig_ok = validate_r35_linguistic_output(req_orig, ok_orig)
    assert errs_orig_ok == []

    # 5. Native Latin diacritics preserved when allowNativeDiacritics=True, transliterated when False
    p_de_diac = _sample_req().parties[0].model_copy(
        update={
            "countryCode": "DE",
            "countryName": "GERMANY",
            "city": "MUNCHEN",
            "casingStyle": "MIXED",
            "addressCasingStyle": "MIXED",
            "allowNativeDiacritics": True,
        }
    )
    p_de_ascii = p_de_diac.model_copy(update={"allowNativeDiacritics": False})
    req_diac = _sample_req().model_copy(update={"parties": [p_de_diac, _sample_req().parties[1]]})
    req_ascii = _sample_req().model_copy(update={"parties": [p_de_ascii, _sample_req().parties[1]]})
    out_diac_in = _valid_output().model_copy(
        update={
            "parties": [
                _valid_output().parties[0].model_copy(
                    update={"name": "Müller Fördertechnik GmbH", "addressLine": "Rößlerstraße 14, 80331 München, Germany"}
                ),
                _valid_output().parties[1],
            ]
        }
    )
    clean_diac, errs_diac = validate_r35_linguistic_output(req_diac, out_diac_in)
    assert errs_diac == []
    assert "ü" in clean_diac.parties[0].name
    assert "ü" in clean_diac.parties[0].addressLine

    clean_ascii, errs_ascii = validate_r35_linguistic_output(req_ascii, out_diac_in)
    assert errs_ascii == []
    assert clean_ascii.parties[0].name.isascii()
    assert clean_ascii.parties[0].addressLine.isascii()


def test_v11_terse_handling_and_carrier_office_sync() -> None:
    """Guard v11 terse handling archetypes (`STOWAGE:A`, `VENT.: 20 CBM/H`, `STOWAGE: HOLD NOS. 2, 3, 5.`)
    and carrier_office_distractor synchronization when LLM replaces carrierName."""
    for arch, phrase in (
        ("stowage_imdg", "STOWAGE:A"),
        ("under_deck_or_hold", "STOWAGE: HOLD NOS. 2, 3, 5."),
        ("reefer_vent_open", "VENT.: 20 CBM/H"),
        ("reefer_vent_open", "VENT 15"),
        ("stackability", "NONSTACKABLE"),
    ):
        req_h = _sample_req(regime="reefer" if "reefer" in arch else "standard").model_copy(
            update={"handlingCount": 1, "handlingArchetypes": [arch]}
        )
        out_h = _valid_output().model_copy(update={"handlingInstructions": [phrase]})
        clean_h, errs_h = validate_r35_linguistic_output(req_h, out_h)
        assert errs_h == [], f"Terse handling {phrase!r} rejected for {arch}: {errs_h}"
        assert clean_h.handlingInstructions == [phrase]

    # Verify carrier_office_distractor_lines syncs to the LLM's newly generated carrierName
    _cond, scen, rmeta = sample_r35_document_spec(seed=63001)
    scen["target"]["parties"].pop("deliveryAgent", None)
    scen["target"]["transport"]["carrierName"] = "OLD PROCEDURAL LINE LTD."
    scen["render_options"]["carrier_office_distractor_cap"] = "ORIGIN ISSUING BRANCH"
    scen["render_options"]["carrier_office_distractor_lines"] = [
        "OLD PROCEDURAL LINE LTD. (Shanghai Branch)",
        "12 Port Rd, Shanghai, China",
    ]
    req_c = build_linguistic_request(63001, scen, rmeta)
    mock_parties = [
        GeneratedPartyText(
            role=p.role,
            name=f"AL KHALEEJ {p.role.upper()} TRADING LLC",
            addressLine=f"PLOT 44 INDUSTRIAL ROAD, {p.city}, {p.countryName}" if p.includeCountryInAddress else f"PLOT 44 INDUSTRIAL ROAD, {p.city}",
            contactName="TARIQ HASSAN" if p.needContactName else None,
            emailAddresses=[f"ops{k}@khaleejtrade.ae" for k in range(p.emailCount)],
            websiteUrls=[f"www.khaleej{k}.ae" for k in range(p.websiteCount)],
        )
        for p in req_c.parties
    ]
    mock_out = R35LinguisticOutput(
        goodsDescriptionLines=["POLYPROPYLENE RESIN GRANULES"],
        carrierName="BALTIKA NAVIGATION A/S" if req_c.generateCarrierName else None,
        parties=mock_parties,
        marksAndNumbers=None,
        handlingInstructions=None,
    )
    merged = apply_r35_linguistic_output(scen, rmeta, mock_out, doc_seed=63001)
    if req_c.generateCarrierName:
        assert any("BALTIKA NAVIGATION A/S" in ln for ln in merged["render_options"]["carrier_office_distractor_lines"])
        assert not any("OLD PROCEDURAL" in ln for ln in merged["render_options"]["carrier_office_distractor_lines"])


def test_v12_address_notation_contact_style_phones_and_oi_guards() -> None:
    """Guard v33 Layer-A fixes: organic address notations, contactNameStyle, bare-digit phones, O/0 safety."""
    from document_ocr.synthesis.direct_layout.open_vocab_entities import synth_phone_number
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import _avoid_digit_adjacent_oi

    # 1. Organic address notation styles (colon_labeled, slash_notation, paren_postal, single_comma)
    base_req = _sample_req()
    base_out = _valid_output()
    for style, good_addr, bad_addr, err_tok in (
        (
            "colon_labeled",
            "PLOT NO:14, GIDC ESTATE, STATE: GUJARAT, TURKEY",
            "PLOT 14, GIDC ESTATE, IZMIR, TURKEY",
            "colon_labeled",
        ),
        (
            "slash_notation",
            "2/F BLOCK B, ATATURK CAD. IZMIR, TURKEY",
            "FLOOR 2 BLOCK B, ATATURK CAD. IZMIR, TURKEY",
            "slash_notation",
        ),
        (
            "paren_postal",
            "KEMALPASA OSB, IZMIR (35730), TURKEY",
            "KEMALPASA OSB, IZMIR 35730, TURKEY",
            "paren_postal",
        ),
        (
            "single_comma",
            "14 HARBOUR ROAD IZMIR, TURKEY",
            "14 HARBOUR ROAD, ALSANCAK, IZMIR, TURKEY",
            "single_comma",
        ),
    ):
        r_s = base_req.model_copy(
            update={"parties": [base_req.parties[0].model_copy(update={"addressNotationStyle": style}), base_req.parties[1]]}
        )
        o_good = base_out.model_copy(
            update={"parties": [base_out.parties[0].model_copy(update={"addressLine": good_addr}), base_out.parties[1]]}
        )
        o_bad = base_out.model_copy(
            update={"parties": [base_out.parties[0].model_copy(update={"addressLine": bad_addr}), base_out.parties[1]]}
        )
        _, errs_g = validate_r35_linguistic_output(r_s, o_good)
        assert errs_g == [], f"Style {style} rejected valid addr {good_addr!r}: {errs_g}"
        _, errs_b = validate_r35_linguistic_output(r_s, o_bad)
        assert any(err_tok in e for e in errs_b), f"Style {style} missed bad addr {bad_addr!r}: {errs_b}"

    # 2. contactNameStyle: bare_full_name strips stray Mr./Ms., titled_name requires title prefix
    o_titled = base_out.model_copy(
        update={"parties": [base_out.parties[0].model_copy(update={"contactName": "Mr. Mehmet Yildirim"}), base_out.parties[1]]}
    )
    clean_bare, errs_bare = validate_r35_linguistic_output(base_req, o_titled)
    assert errs_bare == []
    assert clean_bare.parties[0].contactName == "MEHMET YILDIRIM"

    r_titled = base_req.model_copy(
        update={"parties": [base_req.parties[0].model_copy(update={"contactNameStyle": "titled_name"}), base_req.parties[1]]}
    )
    _, errs_t_bad = validate_r35_linguistic_output(r_titled, base_out)
    assert any("titled_name" in e for e in errs_t_bad)
    clean_t_ok, errs_t_ok = validate_r35_linguistic_output(r_titled, o_titled)
    assert errs_t_ok == []
    assert clean_t_ok.parties[0].contactName == "MR. MEHMET YILDIRIM"

    # 3. synth_phone_number matches REAL-749 bare-digit (~25%), plus (~42%), paren (~8%) targets
    rng_ph = random.Random(2026)
    phones = [synth_phone_number(rng_ph.choice(["AE", "EG", "CN", "IN", "DE", "TR"]), rng_ph) for _ in range(1000)]
    bare_pct = sum(p.isdigit() for p in phones) / len(phones)
    plus_pct = sum(p.startswith("+") for p in phones) / len(phones)
    paren_pct = sum("(" in p for p in phones) / len(phones)
    assert 0.19 <= bare_pct <= 0.31, f"bare_digits={bare_pct:.3f}"
    assert 0.36 <= plus_pct <= 0.56, f"plus_pct={plus_pct:.3f}"
    assert 0.04 <= paren_pct <= 0.13, f"paren_pct={paren_pct:.3f}"

    # 4. O/0 and I/1 boundary safety
    assert _avoid_digit_adjacent_oi("SO") == "SX"
    assert _avoid_digit_adjacent_oi("TRI") == "TRK"
    assert _avoid_digit_adjacent_oi("COSU") == "COSU"

    # 5. Phone extensions (~2-5% overall)
    ext_pct = sum("EXT" in p for p in phones) / len(phones)
    assert 0.01 <= ext_pct <= 0.06, f"ext_pct={ext_pct:.3f}"


def test_v33b_mena_for_trade_and_landmark_unnumbered_validation() -> None:
    """Guard v33b LLM linguistic upgrades: MENA FOR IMPORT/TRADING names, unnumbered landmark addresses,
    no-legal-suffix requests, and quoted trade aliases."""
    base_req = _sample_req()
    base_out = _valid_output()

    # 1. mena_for_trade requires FOR ... trade phrasing
    r_mena = base_req.model_copy(
        update={
            "parties": [
                base_req.parties[0],
                base_req.parties[1].model_copy(
                    update={"namingArchetype": "mena_for_trade", "omitLegalSuffix": True}
                ),
            ]
        }
    )
    _, errs_bad_m = validate_r35_linguistic_output(r_mena, base_out)
    assert any("mena_for_trade" in e for e in errs_bad_m)
    o_good_m = base_out.model_copy(
        update={
            "parties": [
                base_out.parties[0],
                base_out.parties[1].model_copy(update={"name": "AL KHALEEJ FOR GENERAL IMPORT AND EXPORT"}),
            ]
        }
    )
    _, errs_ok_m = validate_r35_linguistic_output(r_mena, o_good_m)
    assert errs_ok_m == []

    # 2. landmarkFirstUnnumbered rejects leading street digits while accepting landmark-first addresses
    r_lm = base_req.model_copy(
        update={
            "parties": [
                base_req.parties[0],
                base_req.parties[1].model_copy(
                    update={"landmarkFirstUnnumbered": True, "streetNumberHint": None}
                ),
            ]
        }
    )
    o_bad_lm = base_out.model_copy(
        update={
            "parties": [
                base_out.parties[0],
                base_out.parties[1].model_copy(update={"addressLine": "42 AL QUOZ ROAD, DUBAI, U.A.E."}),
            ]
        }
    )
    _, errs_bad_lm = validate_r35_linguistic_output(r_lm, o_bad_lm)
    assert any("landmarkFirstUnnumbered" in e for e in errs_bad_lm)
    o_good_lm = base_out.model_copy(
        update={
            "parties": [
                base_out.parties[0],
                base_out.parties[1].model_copy(update={"addressLine": "JEBEL ALI FREE ZONE SOUTH, DUBAI, U.A.E."}),
            ]
        }
    )
    _, errs_ok_lm = validate_r35_linguistic_output(r_lm, o_good_lm)
    assert errs_ok_lm == []

    # 3. Sample distribution check over 150 built requests
    mena_for_cnt = 0
    omit_suf_cnt = 0
    lm_cnt = 0
    tot_p = 0
    for i in range(150):
        _c, sc, rm = sample_r35_document_spec(seed=44000 + i)
        req_i = build_linguistic_request(44000 + i, sc, rm)
        for pr in req_i.parties:
            tot_p += 1
            if pr.namingArchetype == "mena_for_trade":
                mena_for_cnt += 1
            if pr.omitLegalSuffix:
                omit_suf_cnt += 1
            if pr.landmarkFirstUnnumbered:
                lm_cnt += 1
                assert pr.streetNumberHint is None
    assert mena_for_cnt >= 15, f"Too few mena_for_trade requests: {mena_for_cnt}/{tot_p}"
    assert omit_suf_cnt / tot_p >= 0.25, f"Too few omitLegalSuffix requests: {omit_suf_cnt}/{tot_p}"
    assert lm_cnt / tot_p >= 0.14, f"Too few landmarkFirstUnnumbered requests: {lm_cnt}/{tot_p}"


def test_v33c_country_canonical_parenthetical_desc_dual_contact_and_phones() -> None:
    """Guard all 4 v33c upgrades: 100% UPPERCASE .country targets, parenthetical description validator,
    dual_contact '; ' validator, slash/paren phones, and freight_cargo_only."""
    from document_ocr.synthesis.direct_layout.open_vocab_entities import synth_phone_number
    from document_ocr.synthesis.direct_layout.r35_llm_linguistics import PROMPT_VERSION

    assert PROMPT_VERSION == "r35_llm_ling_v17"

    # 1. 100% UPPERCASE canonical .country across all route, placeOfIssue, freight, and party targets
    freight_cargo_only_cnt = 0
    paren_req_cnt = 0
    dual_cn_req_cnt = 0
    for i in range(200):
        _c, sc, rm = sample_r35_document_spec(seed=77000 + i)
        t = sc["target"]
        for slot in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery", "transshipmentPort", "finalDestination"):
            loc = (t.get("route") or {}).get(slot)
            if isinstance(loc, dict) and loc.get("country"):
                assert loc["country"] == loc["country"].upper(), f"Non-upper route.{slot}.country: {loc}"
        if isinstance(t.get("placeOfIssue"), dict) and t["placeOfIssue"].get("country"):
            assert t["placeOfIssue"]["country"] == t["placeOfIssue"]["country"].upper()
        if isinstance((t.get("freight") or {}).get("paymentPlace"), dict) and t["freight"]["paymentPlace"].get("country"):
            assert t["freight"]["paymentPlace"]["country"] == t["freight"]["paymentPlace"]["country"].upper()
        if sc["render_options"].get("freight_cargo_only"):
            freight_cargo_only_cnt += 1
            assert sc["render_options"]["cargo_freight_stamp"] is True
        req_i = build_linguistic_request(77000 + i, sc, rm)
        if req_i.includeParentheticalQualifier:
            paren_req_cnt += 1
        for pr in req_i.parties:
            if pr.contactNameStyle == "dual_contact":
                dual_cn_req_cnt += 1
    assert freight_cargo_only_cnt >= 10, f"Too few freight_cargo_only docs: {freight_cargo_only_cnt}/150"
    assert paren_req_cnt >= 10, f"Too few includeParentheticalQualifier requests: {paren_req_cnt}/150"
    assert dual_cn_req_cnt >= 3, f"Too few dual_contact requests: {dual_cn_req_cnt}/150"

    # 2. Parenthetical qualifier & dual_contact validators
    base_req = _sample_req()
    base_out = _valid_output()
    req_par = base_req.model_copy(update={"includeParentheticalQualifier": True})
    _, errs_par_bad = validate_r35_linguistic_output(req_par, base_out)
    assert any("parenthetical qualifier" in e for e in errs_par_bad)
    ok_par = base_out.model_copy(update={"goodsDescriptionLines": ["PREPAINTED GALVANIZED STEEL COILS (PPGI)"]})
    _, errs_par_ok = validate_r35_linguistic_output(req_par, ok_par)
    assert errs_par_ok == []

    req_dual = base_req.model_copy(
        update={
            "parties": [
                base_req.parties[0].model_copy(update={"contactNameStyle": "dual_contact"}),
                base_req.parties[1],
            ]
        }
    )
    _, errs_d_bad = validate_r35_linguistic_output(req_dual, base_out)
    assert any("dual_contact" in e for e in errs_d_bad)
    ok_dual = base_out.model_copy(
        update={
            "parties": [
                base_out.parties[0].model_copy(update={"contactName": "MAHMOUD EL KADY; AHMED ABOUGAZIA"}),
                base_out.parties[1],
            ]
        }
    )
    _, errs_d_ok = validate_r35_linguistic_output(req_dual, ok_dual)
    assert errs_d_ok == []

    # 3. synth_phone_number emits slash-area (~5%) and paren (~11%) formats
    rng_ph = random.Random(3303)
    phones = [synth_phone_number(rng_ph.choice(["AE", "EG", "CN", "IN", "DE", "TR"]), rng_ph) for _ in range(1000)]
    slash_pct = sum("/" in p for p in phones) / len(phones)
    paren_pct = sum("(" in p for p in phones) / len(phones)
    assert 0.02 <= slash_pct <= 0.09, f"slash_pct={slash_pct:.3f}"
    assert 0.07 <= paren_pct <= 0.16, f"paren_pct={paren_pct:.3f}"


def test_v15_single_quote_label_marks_as_per_ref_and_raw_backslash() -> None:
    """Guard r35_llm_ling_v15 additions: includeSingleQuotedBrand, as_per_ref, label_like_stencil,
    and pure-punctuation raw backslash injection in _apply_verbatim_address_quirk."""
    _, sc, rmeta = sample_r35_document_spec(seed=44001)
    base_req = build_linguistic_request(44001, sc, rmeta)
    # Build minimal valid output matching base_req
    p_reqs = list(base_req.parties)
    base_parties = [
        GeneratedPartyText(
            role=p.role,
            name=(
                'KADRI TEKSTIL "ORION" FOR TRADING'
                if (p.namingArchetype == "mena_for_trade" and p.includeQuotedTradeAlias)
                else (
                    "ALFARHA FOR GENERAL TRADING"
                    if p.namingArchetype == "mena_for_trade"
                    else (
                        'KORA METALS "ORION" LTD'
                        if p.includeQuotedTradeAlias
                        else ("KORA METALS" if p.nameLengthBucket == "terse_short" else "KORA INDUSTRIAL TRADING COMPANY LIMITED")
                    )
                )
            ),
            addressLine=(
                f"{p.city}, {p.countryName}"
                if (p.addressLengthBucket == "ultra_short_city" and p.includeCountryInAddress)
                else (
                    f"{p.city} PORT"
                    if p.addressLengthBucket == "ultra_short_city"
                    else (
                        f"SANTIS ESTATE, PLOT NO:14/B, {p.city} (21502)"
                        + (f", {p.countryName}" if p.includeCountryInAddress else "")
                        if p.addressLengthBucket != "very_long_complex"
                        else (
                            f"SANTIS COMMERCIAL ESTATE, TOWER 4, FLOOR 7, PLOT NO:14/B, INDUSTRIAL ZONE SOUTH, "
                            f"CENTRAL LOGISTICS CORRIDOR, {p.city} (21502)"
                            + (f", {p.countryName}" if p.includeCountryInAddress else "")
                        )
                    )
                )
            ),
            contactName=("MR. KARIM NABIL; MR. TAREK ADEL" if p.contactNameStyle == "dual_contact" else ("MR. KARIM NABIL" if p.needContactName else None)),
            emailAddresses=[f"ops{k}@korametals{i}.com" for k in range(p.emailCount)],
            websiteUrls=[f"www.korametals{i}.com" for _ in range(p.websiteCount)],
        )
        for i, p in enumerate(p_reqs)
    ]
    req_sq = base_req.model_copy(
        update={
            "descriptionStyle": "concise_commercial",
            "descriptionLineCount": 1,
            "includeQuoteOrInchSpec": False,
            "includeSingleQuotedBrand": True,
            "includeParentheticalQualifier": False,
            "embedOriginInDesc": False,
            "marksMode": "none",
            "marksArchetype": "none",
            "marksLineCount": 0,
            "handlingCount": 0,
            "handlingArchetypes": [],
            "generateCarrierName": False,
            "regime": "standard",
            "dangerousGoods": None,
        }
    )
    out_sq_bad = R35LinguisticOutput(
        goodsDescriptionLines=["FROZEN BONELESS BEEF" if req_sq.regime == "reefer" else "REFINED SUNFLOWER COOKING OIL"],
        carrierName=None,
        parties=base_parties,
        marksAndNumbers=None,
        handlingInstructions=None,
    )
    _, errs_sq_bad = validate_r35_linguistic_output(req_sq, out_sq_bad)
    assert any("single-quoted brand" in e for e in errs_sq_bad)
    out_sq_ok = out_sq_bad.model_copy(
        update={"goodsDescriptionLines": ["REFINED SUNFLOWER COOKING OIL 'AL HAMD 'BRAND'"]}
    )
    _, errs_sq_ok = validate_r35_linguistic_output(req_sq, out_sq_ok)
    assert not any("single-quoted brand" in e for e in errs_sq_ok)

    # as_per_ref & label_like_stencil validators
    req_ap = req_sq.model_copy(
        update={"includeSingleQuotedBrand": False, "marksMode": "substantive", "marksArchetype": "as_per_ref", "marksLineCount": 1, "allowOriginMark": False}
    )
    _, errs_ap_bad = validate_r35_linguistic_output(req_ap, out_sq_bad.model_copy(update={"marksAndNumbers": ["LOT 99"]}))
    assert any("as_per_ref" in e for e in errs_ap_bad)
    _, errs_ap_ok = validate_r35_linguistic_output(req_ap, out_sq_bad.model_copy(update={"marksAndNumbers": ["AS PER APPENDIX"]}))
    assert not any("as_per_ref" in e for e in errs_ap_ok)

    req_lbl = req_sq.model_copy(
        update={"includeSingleQuotedBrand": False, "marksMode": "substantive", "marksArchetype": "label_like_stencil", "marksLineCount": 2, "allowOriginMark": False}
    )
    _, errs_lbl_bad = validate_r35_linguistic_output(req_lbl, out_sq_bad.model_copy(update={"marksAndNumbers": ["ONLY ONE"]}))
    assert any("label_like_stencil" in e for e in errs_lbl_bad)
    lbl_marks = ["PRODUCT NAME", "LOT NO. A48291", "CARTON NOS: 01 TO 350"]
    _, errs_lbl_ok = validate_r35_linguistic_output(req_lbl, out_sq_bad.model_copy(update={"marksAndNumbers": lbl_marks}))
    assert not any("label_like_stencil" in e for e in errs_lbl_ok)
    assert json.loads(json.dumps(lbl_marks)) == lbl_marks

    # Raw backslash injection preserves alphanumeric tokens AND JSON roundtrip
    sample_addr = "ROOM 402/B, PLOT 14 - INDUSTRIAL ZONE, 34490 ISTANBUL, TURKEY"
    orig_alnum = re.sub(r"[^A-Za-z0-9]", "", sample_addr)
    bs_variants = [_apply_verbatim_address_quirk(sample_addr, random.Random(s)) for s in range(400)]
    bs_hits = [v for v in bs_variants if "\\" in v]
    assert len(bs_hits) >= 4, f"Expected ~2.5% raw backslash quirks, got {len(bs_hits)}/400"
    for v in bs_hits:
        assert re.sub(r"[^A-Za-z0-9]", "", v) == orig_alnum
        assert json.loads(json.dumps({"addressLine": v}))["addressLine"] == v


def test_v16_step_a_production_date_c0_clauses_and_party_id_captions() -> None:
    """Guard Step A fixes: production_after_shipment rejected at LLM validation,
    c0 non-containerized clauses drop container terms, and unambiguous USCC/IER captions."""
    from document_ocr.synthesis.direct_layout.html_realizer import _format_party_id_line
    from document_ocr.synthesis.direct_layout.open_vocab_entities import (
        compose_particulars_disclaimer,
        compose_witness_clause,
        sample_modular_legal_clauses,
    )

    # 1. Production date after shippedOnBoardDate is rejected before rendering/OCR
    base_req = _sample_req().model_copy(
        update={
            "shippedOnBoardDate": "2025-06-19",
            "marksMode": "substantive",
            "marksArchetype": "batch_prod_exp_dates",
            "marksLineCount": 3,
            "allowOriginMark": False,
        }
    )
    bad_out = _valid_output().model_copy(
        update={
            "marksAndNumbers": [
                "BATCH NO: KJ4826",
                "PROD DATE: 14/03/2026",
                "EXP DATE: 14/03/2028",
            ]
        }
    )
    _, errs_bad = validate_r35_linguistic_output(base_req, bad_out)
    assert any("production date is after shippedOnBoardDate" in e for e in errs_bad), errs_bad

    good_out = _valid_output().model_copy(
        update={
            "marksAndNumbers": [
                "BATCH NO: KJ4826",
                "PROD DATE: 14/03/2025",
                "EXP DATE: 14/03/2027",
            ]
        }
    )
    _, errs_ok = validate_r35_linguistic_output(base_req, good_out)
    assert not any("production date" in e for e in errs_ok), errs_ok

    # 2. has_containers=False eliminates container boilerplate on 0-ctr breakbulk/RoRo docs
    rng_c0 = random.Random(9012)
    for _ in range(100):
        disc = compose_particulars_disclaimer(rng_c0, has_containers=False)
        assert "container" not in disc.lower(), disc
        wit = compose_witness_clause(
            rng_c0, doc_type="BILL_OF_LADING", neg="negotiable", num_orig=3, has_containers=False
        )
        assert "container" not in wit.lower(), wit
    clauses_c0 = sample_modular_legal_clauses(rng_c0, count=20, has_containers=False)
    for cl in clauses_c0:
        combined = f"{cl['heading']} {cl['body']}".lower()
        assert "container" not in combined and "empty equipment" not in combined, cl

    # 3. Unambiguous USCC & Turkey/Agent IER captions (no TAX ID / VAT / bare NUMBER collisions)
    rng_cap = random.Random(4242)
    uscc_pid = {"identifierType": "UNIFIED_SOCIAL_CREDIT_CODE", "value": "91310000123456789X"}
    for _ in range(80):
        ln = _format_party_id_line(uscc_pid, "CHINA", "", rng_cap, role_key="shipper")
        assert not ln.upper().startswith(("TAX ID", "VAT NO", "EXPORTER VAT", "REGISTRATION NO")), ln
    tr_ier_pid = {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": "3850090734"}
    for _ in range(80):
        ln = _format_party_id_line(tr_ier_pid, "TURKEY", "", rng_cap, role_key="shipper")
        assert not ln.upper().startswith("NUMBER:"), ln
    ag_ier_pid = {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": "AE12345678"}
    for _ in range(80):
        ln = _format_party_id_line(ag_ier_pid, "UNITED ARAB EMIRATES", "", rng_cap, role_key="deliveryAgent")
        assert not ln.upper().startswith(("REGISTRATION NO.", "LICENSE NO.")), ln







