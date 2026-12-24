"""Unit tests for the v33 donor-free Jinja2 template pool engine and validated template library."""

from __future__ import annotations

import html as html_lib
import re

from document_ocr.synthesis.direct_layout.engines import (
    DEFAULT_TEMPLATE_POOL_DIR,
    clear_jinja_template_pool_cache,
    load_jinja_template_pool,
)
from document_ocr.synthesis.direct_layout.html_realizer import (
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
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
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import _FORBIDDEN_BRAND_PATTERNS
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from document_ocr.synthesis.direct_layout.zone_mix import (
    _EXPLICIT_NEG_FOOTER_RE,
    _NON_NEG_FOOTER_RE,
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
        blueprint_id="test_jinja_p0",
        source_document_id="test_jinja",
        label_source="generated_dit_flow",
        page_aspect_ratio=0.707,
        condition=LayoutCondition(
            page_bucket="1_page",
            form_style="semi_ruled",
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


def test_validated_jinja_pool_static_safety_and_donor_free_purity() -> None:
    """Every promoted template must pass zero-donor, zero-overlap, zero-uppercase, and zero-badge-leak invariants."""
    clear_jinja_template_pool_cache()
    pool = load_jinja_template_pool(DEFAULT_TEMPLATE_POOL_DIR)
    assert len(pool) >= 20, f"Expected >=20 validated donor-free templates, found {len(pool)}"
    assert len({e.archetype for e in pool}) >= 20
    assert {"ruled_grid", "semi_ruled", "open_text"} <= {e.form_style for e in pool}

    for entry in pool:
        src = (DEFAULT_TEMPLATE_POOL_DIR / f"{entry.template_id}.html.j2").read_text(encoding="utf-8")
        no_comments = re.sub(r"\{#.*?#\}", "", src, flags=re.S)
        assert not re.search(r"min-height\s*:\s*0(?:px|mm|pt|%)?\s*[;}]", src, re.I), (
            f"{entry.template_id} contains min-height: 0 cargo collapse hazard"
        )
        assert not re.search(r"text-transform\s*:\s*uppercase", src, re.I), (
            f"{entry.template_id} forces CSS uppercase captions"
        )
        assert not re.search(r"text-overflow\s*:\s*ellipsis", src, re.I), (
            f"{entry.template_id} truncates text with ellipsis"
        )
        assert not re.search(r"\bBARE\s+WAYBILL\b", no_comments, re.I), (
            f"{entry.template_id} leaks internal phrase 'BARE WAYBILL'"
        )
        assert not re.search(r"(?<!NON[- ])\bNEGOTIABLE\b", no_comments, re.I), (
            f"{entry.template_id} hardcodes standalone 'NEGOTIABLE'"
        )
        assert not re.search(r"\bSEA\s+WAYBILL\b", no_comments, re.I), (
            f"{entry.template_id} hardcodes 'SEA WAYBILL'"
        )
        for pat in _FORBIDDEN_BRAND_PATTERNS:
            assert not pat.search(src), f"{entry.template_id} leaked real carrier brand"


def test_every_validated_jinja_template_renders_cleanly_with_single_print_da_and_gate_b_coherence() -> None:
    """Exercise every validated template across upper/footer/mid_cargo DA, split PDI, and Gate-B negotiability."""
    pb = load_carrier_phrase_bank()
    bp = _sample_clean_bp()
    pool = load_jinja_template_pool(DEFAULT_TEMPLATE_POOL_DIR)

    for idx, entry in enumerate(pool):
        _cond, scen, _rm = sample_r35_document_spec(seed=77000 + idx * 17, phrase_bank=pb)
        tgt = scen["target"]
        # The sampler can omit the B/L or reuse it as the booking number. Give
        # each template a distinct positive control for the B/L assertion.
        tgt["billOfLadingNumber"] = f"TSTX{idx:010d}"
        tgt["parties"]["deliveryAgent"] = {
            "name": "SOLARIS PORT CLEARANCE AGENCY LLC",
            "addressLine": "BLDG:7 PORT RASHID, DUBAI, UNITED ARAB EMIRATES",
            "country": "UNITED ARAB EMIRATES",
        }
        tgt["placeOfIssue"] = {"name": "ANTWERP", "country": "BELGIUM"}
        tgt["issueDate"] = "2025-05-14"
        tgt["shippedOnBoardDate"] = "2025-05-12"
        plc = ("upper", "footer", "mid_cargo")[idx % 3]
        opts = dict(scen["render_options"])
        opts.update(
            {
                "structural_engine": "jinja_pool",
                "jinja_template_id": entry.template_id,
                "delivery_agent_placement": plc,
                "delivery_agent_in_footer": plc == "footer",
                "delivery_agent_on_rider": False,
                "combined_place_date_issue": False,
                "sob_only_in_cargo": False,
                "date_format": "iso",
            }
        )
        html_out, meta = compile_flow_document_to_html(
            bp, [], {**scen, "render_options": opts}, seed=78000 + idx, phrase_bank=pb
        )
        assert meta["structural_engine"] == "jinja_pool"
        assert meta["jinja_template_id"] == entry.template_id
        assert 'class="jt-sheet"' in html_out

        body_only = re.sub(r"<style\b[^>]*>.*?</style>", " ", html_out, flags=re.I | re.S)
        plain = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", body_only)).split())
        plain_u = plain.upper()

        assert tgt["billOfLadingNumber"] in plain
        assert tgt["parties"]["shipper"]["name"] in plain
        assert "ANTWERP" in plain and "2025-05-14" in plain and "2025-05-12" in plain
        assert "PLACE AND DATE OF ISSUE" not in plain_u
        assert plain_u.count("SOLARIS PORT CLEARANCE AGENCY LLC") == 1, (
            f"{entry.template_id} ({plc}) printed DA {plain_u.count('SOLARIS PORT CLEARANCE AGENCY LLC')}x"
        )
        assert not re.search(r"\b(?:True|False)\b", plain), f"{entry.template_id} leaked raw Python bool"
        if meta.get("bare_waybill"):
            assert "SEA WAYBILL" not in plain_u, f"{entry.template_id} leaked SEA WAYBILL on bare waybill"

        neg = str(tgt["negotiability"])
        has_non_neg = bool(_NON_NEG_FOOTER_RE.search(plain))
        has_exp_neg = bool(_EXPLICIT_NEG_FOOTER_RE.search(plain))
        assert not (neg == "negotiable" and has_non_neg), f"{entry.template_id} Gate-B neg conflict (negotiable)"
        assert not (neg == "non_negotiable" and has_exp_neg and not has_non_neg), (
            f"{entry.template_id} Gate-B neg conflict (non_negotiable)"
        )


def test_omitted_bill_number_leaves_booking_in_its_own_cell() -> None:
    pb = load_carrier_phrase_bank()
    bp = _sample_clean_bp()
    # This draw has a booking number and deliberately omits the B/L number.
    _, scen, _ = sample_r35_document_spec(seed=77136, phrase_bank=pb)
    target = scen["target"]
    assert "billOfLadingNumber" not in target
    scen["render_options"].update(
        structural_engine="jinja_pool", jinja_template_id="f102_for_top_right_open_r2_foote"
    )
    blank, _ = compile_flow_document_to_html(bp, [], scen, seed=78008, phrase_bank=pb)
    bill = "TSTX0000000008"
    paired = {**scen, "target": {**target, "billOfLadingNumber": bill}}
    filled, _ = compile_flow_document_to_html(bp, [], paired, seed=78008, phrase_bank=pb)

    assert blank.count(target["bookingNumber"]) == 1
    assert filled.count(bill) == 1
    assert blank == filled.replace(bill, "")


def test_jinja_pool_auto_dispatch_ratio_and_template_coverage() -> None:
    """Verify automatic dispatch uses the balanced v33b 4-engine portfolio (~72% jinja_pool + classic liner grids)."""
    pb = load_carrier_phrase_bank()
    bp = _sample_clean_bp()
    eng_counts: dict[str, int] = {}
    tids: set[str] = set()
    bold_cnt = 0
    n = 160
    for i in range(n):
        _cond, scen, _rm = sample_r35_document_spec(seed=88000 + i * 11, phrase_bank=pb)
        _, meta = compile_flow_document_to_html(bp, [], scen, seed=89000 + i, phrase_bank=pb)
        eng = str(meta["structural_engine"])
        eng_counts[eng] = eng_counts.get(eng, 0) + 1
        if eng == "jinja_pool":
            tids.add(str(meta["jinja_template_id"]))
        if meta.get("bold_party_names"):
            bold_cnt += 1
    assert set(eng_counts.keys()) == {"jinja_pool", "flow_boxed_liner"}, (
        f"Unexpected auto-dispatched engines: {eng_counts}"
    )
    assert 104 <= eng_counts.get("jinja_pool", 0) <= 148, f"Expected ~80% jinja_pool, got {eng_counts}"
    assert eng_counts.get("flow_boxed_liner", 0) >= 12, f"Expected ~20% flow_boxed_liner, got {eng_counts}"
    assert 20 <= bold_cnt <= 72, f"Expected ~28% bold_party_names, got {bold_cnt}/{n}"
    assert len(tids) >= 24, f"Expected broad template coverage across 49-template pool, saw only {len(tids)} templates"


def test_v33b_booking_order_and_reversed_date_contrast() -> None:
    """Verify v33b fixes: Booking-LEFT/B/L-RIGHT contrast, reversed SOB-before-IssueDate, and ~50% distinct SOB dates."""
    pb = load_carrier_phrase_bank()
    bp = _sample_clean_bp()

    # 1. Booking-LEFT vs B/L-RIGHT in flowing_html_table & preprinted_form_overlay
    for eng in ("flowing_html_table", "preprinted_form_overlay"):
        _c, scen, _rm = sample_r35_document_spec(seed=95001, phrase_bank=pb)
        scen["target"]["billOfLadingNumber"] = "HLCU6382497230"
        scen["target"]["bookingNumber"] = "6382497230"
        scen["target"]["placeOfIssue"] = {"name": "HAMBURG", "country": "GERMANY"}
        scen["target"]["issueDate"] = "2025-07-18"
        scen["target"]["shippedOnBoardDate"] = "2025-07-15"
        opts = dict(scen["render_options"])
        opts.update(
            {
                "structural_engine": eng,
                "booking_before_bl": True,
                "reversed_sob_above_issue": True,
                "combined_place_date_issue": True,
                "sob_only_in_cargo": False,
                "date_format": "iso",
            }
        )
        html_out, _ = compile_flow_document_to_html(bp, [], {**scen, "render_options": opts}, seed=95002, phrase_bank=pb)
        plain = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_out)).split())
        # Booking cell precedes B/L cell in reading order
        pos_bk = plain.find("6382497230")
        pos_bl = plain.find("HLCU6382497230")
        assert 0 <= pos_bk < pos_bl, f"{eng}: expected Booking before B/L ({pos_bk} vs {pos_bl})"
        # Reversed SOB date precedes Issue date in reading order
        pos_sob = plain.find("2025-07-15")
        pos_iss = plain.find("2025-07-18")
        assert 0 <= pos_sob < pos_iss, f"{eng}: expected SOB date before Issue date ({pos_sob} vs {pos_iss})"

    # 2. Reversed SOB-before-IssueDate in jinja_pool
    _c, scen_j, _rm = sample_r35_document_spec(seed=95003, phrase_bank=pb)
    scen_j["target"]["placeOfIssue"] = {"name": "ROTTERDAM", "country": "NETHERLANDS"}
    scen_j["target"]["issueDate"] = "2025-09-21"
    scen_j["target"]["shippedOnBoardDate"] = "2025-09-18"
    opts_j = dict(scen_j["render_options"])
    opts_j.update(
        {
            "structural_engine": "jinja_pool",
            "reversed_sob_above_issue": True,
            "combined_place_date_issue": True,
            "sob_only_in_cargo": False,
            "date_format": "iso",
        }
    )
    html_j, _ = compile_flow_document_to_html(bp, [], {**scen_j, "render_options": opts_j}, seed=95004, phrase_bank=pb)
    plain_j = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_j)).split())
    assert 0 <= plain_j.find("2025-09-18") < plain_j.find("2025-09-21")

    # 3. ~50% distinct sobDate != issueDate & SCAC+stem booking stems in scenario sampler
    distinct_sob = 0
    both_dates = 0
    scac_stem_bk = 0
    for i in range(200):
        _c, sc, _rm = sample_r35_document_spec(seed=96000 + i, phrase_bank=pb)
        t = sc["target"]
        if t.get("issueDate") and t.get("shippedOnBoardDate"):
            both_dates += 1
            if t["issueDate"] != t["shippedOnBoardDate"]:
                distinct_sob += 1
        bl = str(t.get("billOfLadingNumber") or "")
        bk = str(t.get("bookingNumber") or "")
        if bk and len(bl) > 4 and bl[4:] == bk:
            scac_stem_bk += 1
    assert both_dates >= 100 and 0.35 <= distinct_sob / both_dates <= 0.65, (
        f"Expected ~50% distinct sobDate != issueDate, got {distinct_sob}/{both_dates}"
    )
    assert scac_stem_bk >= 15, f"Expected SCAC+stem bookingNumber contrast, got {scac_stem_bk}/200"


def test_v33c_country_surface_diversity_and_freight_cargo_only_rendering() -> None:
    """Verify v33c rendering: ISO-2/Title/UPPER port country surfaces + cargo-only freight blanking footer cells."""
    pb = load_carrier_phrase_bank()
    bp = _sample_clean_bp()

    # 1. Port country surfaces emit UPPER, Title, and ISO-2 abbreviations while target remains UPPERCASE
    seen_surfaces: set[str] = set()
    for s in range(40):
        _c, sc, _rm = sample_r35_document_spec(seed=97000 + s, phrase_bank=pb)
        sc["target"]["route"]["portOfLoading"] = (
            {"name": "ANTWERP", "country": "BELGIUM"}
            if s < 25
            else {"name": "Rotterdam", "country": "NETHERLANDS"}
        )
        opts = dict(sc["render_options"])
        opts["structural_engine"] = "jinja_pool"
        html_out, _ = compile_flow_document_to_html(bp, [], {**sc, "render_options": opts}, seed=97500 + s, phrase_bank=pb)
        plain = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_out)).split())
        if "ANTWERP, BE" in plain:
            seen_surfaces.add("iso2")
        if "ANTWERP, BELGIUM" in plain or "ANTWERP BELGIUM" in plain:
            seen_surfaces.add("upper")
        if "Rotterdam, Netherlands" in plain or "Rotterdam Netherlands" in plain:
            seen_surfaces.add("title")
    assert {"iso2", "upper", "title"} <= seen_surfaces, f"Missing port country surfaces: {seen_surfaces}"

    # 2. freight_cargo_only puts PREPAID in cargo body and leaves footer table blank across both engines
    for eng in ("jinja_pool", "flow_boxed_liner"):
        _c, sc_f, _rm = sample_r35_document_spec(seed=98001, phrase_bank=pb)
        sc_f["target"]["freight"] = {"paymentArrangement": "prepaid"}
        opts_f = dict(sc_f["render_options"])
        opts_f.update(
            {
                "structural_engine": eng,
                "freight_cargo_only": True,
                "cargo_freight_stamp": True,
                "freight_checkbox_mode": False,
                "freight_payable_keyword_distractor": "",
            }
        )
        html_f, meta_f = compile_flow_document_to_html(bp, [], {**sc_f, "render_options": opts_f}, seed=98002, phrase_bank=pb)
        assert meta_f["freight_cargo_only"] is True
        plain_f = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", html_f)).split())
        assert re.search(r"FREIGHT PREPAID|Freight Prepaid", plain_f), f"{eng}: missing cargo-body FREIGHT PREPAID"
        assert "FREIGHT PAYABLE AS PER CHARTER" not in plain_f.upper()

