"""Unit tests for R37 Large-Carrier profiles, brand-swap anti-fixation, and LLM preservation."""

from __future__ import annotations

from pathlib import Path
import html as html_lib
import re

from document_ocr.synthesis.direct_layout.engines import JinjaTemplateEntry
from document_ocr.synthesis.direct_layout.engines.large_carrier_profiles import (
    LARGE_CARRIER_PROFILES,
    sample_large_carrier_document_spec,
)
from document_ocr.synthesis.direct_layout.html_realizer import (
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
    GeneratedPartyText,
    R35LinguisticOutput,
    apply_r35_linguistic_output,
    build_linguistic_request,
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


def _sample_clean_bp() -> MacroLayoutBlueprint:
    def _bx(x1: float, y1: float, x2: float, y2: float) -> MacroZoneBox:
        return MacroZoneBox(
            present=True, x1=x1, y1=y1, x2=x2, y2=y2, font_height_norm=0.01, line_pitch_norm=0.014
        )

    fine = {k: MacroZoneBox(present=False) for k in FINE_SLOT_NAMES}
    fine.update(
        {
            "header_banner": _bx(0.51, 0.025, 0.965, 0.09),
            "bl_number": _bx(0.51, 0.092, 0.74, 0.145),
            "booking_export_ref": _bx(0.742, 0.092, 0.965, 0.145),
            "shipper": _bx(0.035, 0.025, 0.505, 0.135),
            "consignee": _bx(0.035, 0.138, 0.505, 0.238),
            "notify": _bx(0.035, 0.24, 0.505, 0.315),
            "forwarding_agent": _bx(0.51, 0.148, 0.965, 0.228),
            "delivery_agent": _bx(0.51, 0.23, 0.965, 0.315),
            "pre_carriage": _bx(0.035, 0.318, 0.27, 0.355),
            "place_of_receipt": _bx(0.272, 0.318, 0.505, 0.355),
            "vessel_voyage": _bx(0.035, 0.357, 0.505, 0.396),
            "port_of_loading": _bx(0.51, 0.318, 0.965, 0.355),
            "port_of_discharge": _bx(0.51, 0.357, 0.738, 0.396),
            "place_of_delivery": _bx(0.74, 0.357, 0.965, 0.396),
            "cargo_header": _bx(0.035, 0.40, 0.965, 0.432),
            "cargo_body": _bx(0.035, 0.434, 0.965, 0.72),
            "freight_terms": _bx(0.035, 0.785, 0.505, 0.95),
            "declared_totals": _bx(0.51, 0.785, 0.965, 0.825),
            "place_of_issue": _bx(0.51, 0.828, 0.738, 0.872),
            "issue_sob_date": _bx(0.74, 0.828, 0.965, 0.872),
            "signature_stamp": _bx(0.51, 0.875, 0.965, 0.95),
        }
    )
    zones = {k: MacroZoneBox(present=False) for k in MACRO_ZONE_NAMES}
    zones.update(
        {
            "header_banner": _bx(0.51, 0.025, 0.965, 0.09),
            "bl_number": _bx(0.51, 0.092, 0.965, 0.145),
            "shipper": _bx(0.035, 0.025, 0.505, 0.135),
            "consignee": _bx(0.035, 0.138, 0.505, 0.238),
            "notify": _bx(0.035, 0.24, 0.505, 0.315),
            "delivery_agent": _bx(0.51, 0.23, 0.965, 0.315),
            "route_vessel": _bx(0.035, 0.318, 0.965, 0.396),
            "cargo_header": _bx(0.035, 0.40, 0.965, 0.432),
            "cargo_body": _bx(0.035, 0.434, 0.965, 0.72),
            "footer_issue": _bx(0.035, 0.785, 0.965, 0.95),
        }
    )
    return MacroLayoutBlueprint(
        blueprint_id="test_lc_p0",
        source_document_id="test_lc",
        label_source="generated_dit_flow",
        page_aspect_ratio=0.707,
        condition=LayoutCondition(
            page_bucket="1_page",
            form_style="ruled_grid",
            carrier_tier="major_liner",
            container_bucket="1_ctr",
            negotiability="non_negotiable",
            corridor="uae",
        ),
        zones=zones,
        fine_slots=fine,
        cargo_columns=CargoColumnSubGrid(
            marks_x1=0.035,
            marks_x2=0.25,
            pkgs_x1=0.25,
            pkgs_x2=0.35,
            desc_x1=0.35,
            desc_x2=0.74,
            weight_x1=0.74,
            weight_x2=0.86,
            volume_x1=0.86,
            volume_x2=0.965,
            has_vertical_rules=True,
        ),
        aux_slots=AuxLayoutSlots(stamp_rect=(0.72, 0.60, 0.89, 0.66)),
        row_hints=RowSharingHints(),
    )


def _dummy_pool_entries() -> list[JinjaTemplateEntry]:
    return [
        JinjaTemplateEntry(
            template_id="c01_maersk_orig_bl",
            path=Path("c01_maersk_orig_bl.html.j2"),
            compiled=None,  # type: ignore[arg-type]
            archetype="maersk_orig_bl",
            form_style="ruled_grid",
            da_zone="upper_right",
            weight=1.0,
            meta={"carrier_id": "maersk", "carrier_variant": "orig_bl"},
        ),
        JinjaTemplateEntry(
            template_id="c02_maersk_waybill",
            path=Path("c02_maersk_waybill.html.j2"),
            compiled=None,  # type: ignore[arg-type]
            archetype="maersk_waybill",
            form_style="ruled_grid",
            da_zone="upper_right",
            weight=1.0,
            meta={"carrier_id": "maersk", "carrier_variant": "sea_waybill"},
        ),
        JinjaTemplateEntry(
            template_id="c11_msc_orig_bl",
            path=Path("c11_msc_orig_bl.html.j2"),
            compiled=None,  # type: ignore[arg-type]
            archetype="msc_orig_bl",
            form_style="ruled_grid",
            da_zone="upper_right",
            weight=1.0,
            meta={"carrier_id": "msc", "carrier_variant": "orig_bl"},
        ),
        JinjaTemplateEntry(
            template_id="c31_grimaldi_roro",
            path=Path("c31_grimaldi_roro.html.j2"),
            compiled=None,  # type: ignore[arg-type]
            archetype="grimaldi_roro",
            form_style="ruled_grid",
            da_zone="footer_left",
            weight=1.0,
            meta={"carrier_id": "grimaldi", "carrier_variant": "roro"},
        ),
    ]


def test_form_style_override_preserves_shipment_and_disclosures() -> None:
    # The first seed exposed a resurrected B/L number. Include a VGM case too.
    for seed in (10220, 49370464):
        condition, scenario, meta = sample_r35_document_spec(seed=seed)
        for style in ("ruled_grid", "semi_ruled", "open_text"):
            forced, rerender, render_meta = sample_r35_document_spec(
                seed=seed, form_style_override=style
            )
            assert forced == condition.model_copy(update={"form_style": style})
            assert rerender == scenario
            assert render_meta == meta


def test_carrier_prefix_refresh_keeps_the_load_and_tare_together() -> None:
    seed = 49370464  # Eight equipment rows with both VGM and tare.
    _, base, _ = sample_r35_document_spec(seed=seed, form_style_override="ruled_grid")
    _, renamed, _ = sample_large_carrier_document_spec(
        seed=seed, pool_entries=_dummy_pool_entries()[:1], brand_swap_prob=0
    )
    old = base["target"]["containerInformation"]
    new = renamed["target"]["containerInformation"]
    links = renamed["target"]["goodsItemDetails"][0]["splitGoodsPlacement"]
    assert old != new
    for before, after, link in zip(old, new, links, strict=True):
        source = before["equipmentIdentifier"]
        destination = after["equipmentIdentifier"]
        assert link["equipmentIdentifier"] == destination
        assert before["verifiedGrossMass"] == after["verifiedGrossMass"]
        for field in ("per_ctr_measures", "ctr_tare_by_id"):
            assert (
                renamed["render_options"][field][destination]
                == base["render_options"][field][source]
            )


def test_vgm_tare_and_secondary_imperial_display_reuse_declared_measures() -> None:
    _, scenario, _ = sample_r35_document_spec(seed=49370774)
    doc, _ = compile_flow_document_to_html(_sample_clean_bp(), [], scenario, seed=7)
    text = " ".join(html_lib.unescape(re.sub("<[^>]*>", " ", doc)).split())
    tares = scenario["render_options"]["ctr_tare_by_id"]
    assert [int(t) for t in re.findall(r"TARE: (\d+) KGS", text)] == list(tares.values())

    _, dual, _ = sample_r35_document_spec(seed=49370056)
    doc, _ = compile_flow_document_to_html(_sample_clean_bp(), [], dual, seed=7)
    text = " ".join(html_lib.unescape(re.sub("<[^>]*>", " ", doc)).split())
    assert "24,294.94 LBS" in text
    assert "748.67 CFT" in text


def test_large_carrier_profiles_integrity_and_sampling() -> None:
    """Verify 26 carrier profiles, real-vs-swap split, ISO check digits, Ro-Ro 0-ctr, and waybill conditioning."""
    assert len(LARGE_CARRIER_PROFILES) >= 24
    for cid, prof in LARGE_CARRIER_PROFILES.items():
        assert prof.carrier_id == cid
        assert re.fullmatch(r"[A-Z]{4}", prof.scac), f"{cid}: invalid SCAC {prof.scac}"
        assert prof.legal_names, f"{cid}: missing legal_names"
        assert prof.brand_banners, f"{cid}: missing brand_banners"
        assert prof.sample_weight > 0.0

    pb = load_carrier_phrase_bank()
    pool = _dummy_pool_entries()

    real_cnt = 0
    swap_cnt = 0
    maersk_waybill_seen = False
    grimaldi_roro_seen = False
    msc_da_sub_seen = False

    for i in range(160):
        cond, sc, rm = sample_large_carrier_document_spec(
            seed=550000 + i * 19,
            pool_entries=pool,
            phrase_bank=pb,
            brand_swap_prob=0.15,
        )
        tgt = sc["target"]
        opts = sc["render_options"]
        assert rm["pool_kind"] == "large_carrier"
        assert opts["structural_engine"] == "jinja_pool"
        assert cond.carrier_tier == "major_liner"

        for ctr in tgt.get("containerInformation") or []:
            eq = str(ctr["equipmentIdentifier"])
            assert re.fullmatch(r"[A-Z]{4}\d{7}", eq), f"Bad equipmentIdentifier {eq}"
            assert eq[-1] == str(compute_iso6346_check_digit(eq[:4], eq[4:10]))

        if rm["large_carrier_brand_swapped"]:
            swap_cnt += 1
            assert rm["linguistic_context"]["preserve_carrier_name"] is False
        else:
            real_cnt += 1
            assert rm["linguistic_context"]["preserve_carrier_name"] is True
            assert opts.get("carrier_brand_banner_override")
            cid = str(rm["large_carrier_id"])
            if rm["large_carrier_template_id"] == "c02_maersk_waybill":
                maersk_waybill_seen = True
                assert tgt["documentType"] == "SEA_WAYBILL"
                assert tgt["negotiability"] == "non_negotiable"
            if cid == "grimaldi":
                grimaldi_roro_seen = True
                assert not (tgt.get("containerInformation") or [])
            if cid == "msc" and rm["linguistic_context"].get("preserve_delivery_agent_name"):
                da_nm = str((tgt.get("parties") or {}).get("deliveryAgent", {}).get("name") or "")
                assert "Mediterranean Shipping" in da_nm or "MSC" in da_nm
                msc_da_sub_seen = True

    assert 110 <= real_cnt <= 152, f"Expected ~85% real carriers, got {real_cnt}/160"
    assert 8 <= swap_cnt <= 50, f"Expected ~15% brand swaps, got {swap_cnt}/160"
    assert maersk_waybill_seen
    assert grimaldi_roro_seen
    assert msc_da_sub_seen


def test_llm_linguistics_preserves_large_carrier_and_subsidiary_da_names() -> None:
    """When preserve_carrier_name / preserve_delivery_agent_name are set, LLM refreshes addresses but keeps carrier & DA names."""
    pb = load_carrier_phrase_bank()
    msc_only = [e for e in _dummy_pool_entries() if e.meta.get("carrier_id") == "msc"]
    chosen = None
    for s in range(600000, 600400):
        _c, sc, rm = sample_large_carrier_document_spec(
            seed=s,
            pool_entries=msc_only,
            phrase_bank=pb,
            brand_swap_prob=0.0,
        )
        if rm["linguistic_context"].get("preserve_delivery_agent_name"):
            chosen = (sc, rm)
            break
    assert chosen is not None, "Expected an MSC doc with subsidiary deliveryAgent"
    sc, rm = chosen
    orig_carrier = sc["target"]["transport"]["carrierName"]
    orig_da_name = sc["target"]["parties"]["deliveryAgent"]["name"]

    req = build_linguistic_request(600001, sc, rm)
    assert req.generateCarrierName is False

    fake_parties = [
        GeneratedPartyText(
            role=p.role,
            name=f"FRESH SYNTH {p.role.upper()} LLC",
            addressLine=f"PLOT 44 INDUSTRIAL ZONE, {p.city}, {p.countryName}",
            contactName="MR. ADEL FARID" if p.needContactName else None,
            emailAddresses=[f"ops@{p.role.lower()}.example.com"] if p.emailCount else [],
            websiteUrls=["www.example.com"] if p.websiteCount else [],
        )
        for p in req.parties
    ]
    fake_out = R35LinguisticOutput(
        goodsDescriptionLines=["SYNTHETIC INDUSTRIAL VALVES"],
        carrierName=None,
        parties=fake_parties,
        marksAndNumbers=["LOT 77A"] if req.marksMode == "substantive" else None,
        handlingInstructions=None,
    )
    updated_sc = apply_r35_linguistic_output(sc, rm, fake_out, doc_seed=600001)
    assert updated_sc["target"]["transport"]["carrierName"] == orig_carrier
    assert updated_sc["target"]["parties"]["deliveryAgent"]["name"] == orig_da_name
    assert "PLOT 44 INDUSTRIAL ZONE" in updated_sc["target"]["parties"]["deliveryAgent"]["addressLine"]
    assert updated_sc["target"]["parties"]["shipper"]["name"] == "FRESH SYNTH SHIPPER LLC"


def test_carrier_brand_banner_override_renders_short_header_and_legal_footer() -> None:
    """Verify `carrier_brand_banner_override` prints short banner top (e.g. MAERSK) & full legal name in footer."""
    pb = load_carrier_phrase_bank()
    bp = _sample_clean_bp()
    _c, sc, _rm = sample_large_carrier_document_spec(
        seed=710011,
        pool_entries=[_dummy_pool_entries()[0]],
        phrase_bank=pb,
        brand_swap_prob=0.0,
    )
    opts = dict(sc["render_options"])
    opts.update(
        {
            "structural_engine": "flow_boxed_liner",
            "carrier_placement_style": "brand_logo_plus_sig_legal",
            "carrier_in_signature_only": False,
            "carrier_brand_banner_override": "MAERSK",
            "unbranded_logo_only": False,
        }
    )
    sc["target"]["transport"]["carrierName"] = "Maersk A/S"
    html_out, _meta = compile_flow_document_to_html(
        bp, [], {**sc, "render_options": opts}, seed=710011, phrase_bank=pb
    )
    body_only = re.sub(r"<style\b[^>]*>.*?</style>", " ", html_out, flags=re.I | re.S)
    plain = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", body_only)).split())
    assert "MAERSK" in plain
    assert "Maersk A/S" in plain


def test_r37_bugs_abcd_and_p1_0020_realism_invariants() -> None:
    """Verify Bugs A-D and P1_0020 synthetic-realism fixes across 240 sampled docs + HTML renders."""
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec

    pb = load_carrier_phrase_bank()
    bp = _sample_clean_bp()
    pool = _dummy_pool_entries()

    n_bank_cng = 0
    n_cng_to_order = 0
    n_c0 = 0
    n_c0_bb_mode = 0
    n_cma_hq_with_da = 0
    n_cma_with_da = 0
    n_ier_hyphen = 0

    for seed in range(910000, 910200):
        _cond, sc, rm = sample_r35_document_spec(seed=seed, phrase_bank=pb)
        tgt = sc["target"]
        opts = sc["render_options"]
        # Bug B1: acid_prefix_tin_only MUST be disabled (0/138 real docs!)
        assert opts.get("acid_prefix_tin_only") is False

        # P1_0020: NO invented typeDescription ("MODIFIED BOX UNIT", etc.) & NO INSPECTION_AGENCY seals!
        ctrs = tgt.get("containerInformation") or []
        for c in ctrs:
            assert c.get("typeDescription") is None
            for s in c.get("seals") or []:
                assert s.get("sealingParty") != "INSPECTION_AGENCY"

        # Bug B2: Bank & bare TO ORDER consignees attach Importer PIDs to notifyParties, NOT consignee!
        pts = tgt.get("parties") or {}
        cng = pts.get("consignee")
        nps = pts.get("notifyParties") or []
        if cng is None:
            n_cng_to_order += 1
        elif any(bw in str(cng.get("name") or "").upper() for bw in ("BANK",)):
            n_bank_cng += 1
            assert rm["linguistic_context"].get("preserve_consignee_name") is True
            for pid in cng.get("partyIdentifiers") or []:
                assert pid.get("identifierType") == "OTHER_PARTY_IDENTIFIER"

        # P1_0020: repeated_consignee NEVER invents a conflicting Tax ID for the same company!
        if rm["linguistic_context"].get("notify_mode") == "repeated_consignee" and nps and isinstance(nps[0], dict):
            if nps[0].get("partyIdentifiers"):
                assert nps[0]["partyIdentifiers"] == (cng or {}).get("partyIdentifiers")

        # Bug C: Shipper IER covers hyphenated CargoX/NAFEZA codes (`CN-02-`, `KR-01-`, `CN-1234567`)
        for pid in ((pts.get("shipper") or {}).get("partyIdentifiers") or []):
            if pid.get("identifierType") == "IMPORTER_EXPORTER_REGISTRATION_NUMBER" and "-" in str(pid.get("value") or ""):
                n_ier_hyphen += 1
            if pid.get("identifierType") == "NATIONAL_IDENTITY_NUMBER":
                assert not re.match(r"^[A-Z]{2}-\d+", str(pid.get("value") or ""))

        # Bug D: c=0 docs do NOT spam BREAKBULK serviceMode (Real ~5%)
        if not ctrs:
            n_c0 += 1
            if (tgt.get("serviceMode") or {}).get("loadMode") == "BREAKBULK":
                n_c0_bb_mode += 1

        # Render first 40 docs and assert ZERO banned synthetic-only artifacts!
        if seed < 910040:
            html_out, _m = compile_flow_document_to_html(bp, [], sc, seed=seed, phrase_bank=pb)
            plain_u = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<style\b[^>]*>.*?</style>", " ", html_out, flags=re.I | re.S))).split()).upper()
            assert "EQUIPMENT ALLOCATION DETAILS" not in plain_u
            assert "MODIFIED BOX UNIT" not in plain_u
            assert "VETERINARY SEAL" not in plain_u
            assert "TERMINAL SEAL" not in plain_u

    assert n_bank_cng >= 6, f"Expected >=6 Bank consignees in 200 docs, got {n_bank_cng}"
    assert n_cng_to_order >= 2, f"Expected >=2 bare TO ORDER consignees, got {n_cng_to_order}"
    assert n_ier_hyphen >= 5, f"Expected >=5 hyphenated NAFEZA shipper IERs, got {n_ier_hyphen}"
    assert n_c0 > 0 and (n_c0_bb_mode / n_c0) <= 0.20, f"c=0 BREAKBULK rate too high: {n_c0_bb_mode}/{n_c0}"

    # Bug A: CMA CGM Large-Carrier docs WITH deliveryAgent MUST still carry Marseille HQ corporate block!
    cma_pool = [
        JinjaTemplateEntry(
            template_id="c06_cmacgm_classic_bl",
            path=Path("c06_cmacgm_classic_bl.html.j2"),
            compiled=None,  # type: ignore[arg-type]
            archetype="cmacgm_classic_bl",
            form_style="ruled_grid",
            da_zone="upper_right",
            weight=1.0,
            meta={"carrier_id": "cma_cgm", "carrier_variant": "orig_bl"},
        )
    ]
    for seed in range(920000, 920040):
        _c, sc, _rm = sample_large_carrier_document_spec(
            seed=seed, pool_entries=cma_pool, phrase_bank=pb, brand_swap_prob=0.0
        )
        if "deliveryAgent" in (sc["target"].get("parties") or {}):
            n_cma_with_da += 1
            opts = sc["render_options"]
            if opts.get("footer_corporate_lines") and "Marseille" in " ".join(opts["footer_corporate_lines"]):
                n_cma_hq_with_da += 1
    assert n_cma_with_da >= 5 and (n_cma_hq_with_da / n_cma_with_da) >= 0.70, (
        f"Expected CMA CGM DA docs to carry Marseille HQ distractor: {n_cma_hq_with_da}/{n_cma_with_da}"
    )
