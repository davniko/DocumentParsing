"""Regression tests for Gate-0 grounding, donor eligibility, and multi-page page matching."""

from __future__ import annotations

import copy
import random
from types import SimpleNamespace
from typing import Any

import pytest

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion
from document_ocr.synthesis.direct_layout.blueprint import verify_target_grounding
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool
from document_ocr.synthesis.direct_layout.macro_layout.continuation_realizer import (
    ContinuationDistractorPool,
    realize_multipage_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_SLOT_NAMES,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
    Page0StyleSummary,
    PrevPageSummary,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import extract_macro_blueprint
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (
    RealizationConfig,
    _has_ungrounded_place_of_issue_country,
    _merge_canonical_target,
    _originals_compatible,
    _pick_compatible_quadrant_donors,
    _pick_compatible_unified_pair,
    realize_macro_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroZoneBox
from document_ocr.synthesis.direct_layout.zone_mix import (
    _rewrite_stale_literals,
    _upper_has_stale_cargo_residue,
    has_amputated_party_details,
    has_rider_bl_conflict,
)


def _make_regions(
    lines: list[tuple[str, float, float, float, float]], pw: float = 1654.0, ph: float = 2339.0
) -> list[dict[str, Any]]:
    return [
        {
            "index": idx,
            "text": txt,
            "box": [round(x1 * pw, 1), round(y1 * ph, 1), round(x2 * pw, 1), round(y2 * ph, 1)],
        }
        for idx, (txt, x1, y1, x2, y2) in enumerate(lines)
    ]


def _build_quad_donor_record(
    *,
    doc_id: str,
    bl_no: str,
    shipper: str,
    consignee: str,
    vessel: str,
    voyage: str,
    imo: str | None = None,
    imo_zone: str = "route",
    voyage_zone: str = "route",
    n_pages: int = 1,
    poi_name: str = "HAMBURG",
    poi_country: str | None = None,
    poi_country_printed: bool = True,
) -> dict[str, Any]:
    """Construct a clean-quadrant donor record with controllable transport/issue placements."""
    pw, ph = 1654.0, 2339.0
    p0_lines: list[tuple[str, float, float, float, float]] = [
        ("BILL OF LADING", 0.04, 0.02, 0.34, 0.045),
        (f"B/L NO. {bl_no}", 0.58, 0.025, 0.94, 0.048),
        ("SHIPPER", 0.04, 0.075, 0.16, 0.090),
        (shipper, 0.04, 0.095, 0.42, 0.112),
        ("HAMBURG STREET 12, GERMANY", 0.04, 0.115, 0.44, 0.132),
        ("CONSIGNEE", 0.04, 0.165, 0.18, 0.180),
        (consignee, 0.04, 0.185, 0.42, 0.202),
        ("DUBAI, UNITED ARAB EMIRATES", 0.04, 0.205, 0.44, 0.222),
        ("NOTIFY PARTY", 0.04, 0.245, 0.20, 0.260),
        ("SAME AS CONSIGNEE", 0.04, 0.265, 0.32, 0.282),
        ("BOOKING REF: BK992211", 0.58, 0.090, 0.90, 0.107),
        ("EXPORT REFERENCES: REF4411", 0.58, 0.125, 0.92, 0.142),
        ("RECEIVED IN APPARENT GOOD ORDER", 0.58, 0.165, 0.94, 0.182),
        ("CARRIER RECEIPT CLAUSE", 0.58, 0.195, 0.92, 0.212),
        (f"OCEAN VESSEL: {vessel}", 0.04, 0.330, 0.46, 0.348),
        ("PORT OF LOADING: HAMBURG", 0.04, 0.365, 0.44, 0.383),
        ("PORT OF DISCHARGE: JEBEL ALI", 0.54, 0.365, 0.92, 0.383),
    ]
    if voyage_zone == "upper_right":
        p0_lines.append((f"VOYAGE NO: {voyage}", 0.58, 0.235, 0.88, 0.252))
    else:
        p0_lines.append((f"VOYAGE NO: {voyage}", 0.54, 0.330, 0.84, 0.348))

    if imo is not None:
        if imo_zone == "upper_right":
            p0_lines.append((f"IMO NUMBER: {imo}", 0.58, 0.260, 0.88, 0.277))
        elif imo_zone == "lower":
            p0_lines.append((f"IMO NUMBER: {imo}", 0.04, 0.720, 0.36, 0.737))
        else:
            p0_lines.append((f"IMO: {imo}", 0.30, 0.395, 0.56, 0.412))

    # Lower cargo + footer
    poi_line = (
        f"PLACE AND DATE OF ISSUE: {poi_name}, {poi_country} 2026-09-14"
        if (poi_country and poi_country_printed)
        else f"PLACE AND DATE OF ISSUE: {poi_name} 2026-09-14"
    )
    p0_lines.extend(
        [
            ("PARTICULARS FURNISHED BY SHIPPER", 0.04, 0.440, 0.50, 0.457),
            ("MARKS & NOS", 0.04, 0.465, 0.18, 0.480),
            ("NO. OF PKGS", 0.24, 0.465, 0.34, 0.480),
            ("DESCRIPTION OF GOODS", 0.38, 0.465, 0.64, 0.480),
            ("GROSS WEIGHT", 0.74, 0.465, 0.85, 0.480),
            ("MEASUREMENT", 0.87, 0.465, 0.96, 0.480),
            ("MSKU9070323", 0.04, 0.505, 0.20, 0.523),
            ("SEAL: SL998877", 0.04, 0.528, 0.20, 0.545),
            ("120 CARTONS", 0.24, 0.505, 0.35, 0.523),
            ("INDUSTRIAL PUMPS AND VALVES", 0.38, 0.505, 0.68, 0.523),
            ("14500.00 KGS", 0.74, 0.505, 0.85, 0.523),
            ("28.50 CBM", 0.87, 0.505, 0.96, 0.523),
            ("FREIGHT PREPAID", 0.04, 0.790, 0.26, 0.806),
            ("TOTAL PACKAGES: 120 CARTONS", 0.38, 0.790, 0.68, 0.806),
            (poi_line, 0.04, 0.835, 0.62, 0.852),
            ("SIGNED FOR THE CARRIER AS AGENT", 0.58, 0.875, 0.94, 0.892),
        ]
    )

    pages: list[dict[str, Any]] = [
        {"index": 0, "width": pw, "height": ph, "regions": _make_regions(p0_lines, pw, ph)}
    ]
    for p_idx in range(1, n_pages):
        rider_lines = [
            ("BILL OF LADING CONTINUATION SHEET", 0.04, 0.025, 0.45, 0.045),
            (f"B/L NO. {bl_no}", 0.55, 0.025, 0.82, 0.043),
            (f"PAGE {p_idx + 1} OF {n_pages}", 0.84, 0.025, 0.96, 0.043),
            ("MARKS & NOS", 0.04, 0.115, 0.18, 0.130),
            ("DESCRIPTION OF GOODS", 0.38, 0.115, 0.64, 0.130),
            ("MSKU9070323", 0.04, 0.160, 0.20, 0.176),
            ("HYDRAULIC PUMP SPARE PARTS", 0.38, 0.160, 0.68, 0.176),
            ("END OF ATTACHMENT", 0.04, 0.780, 0.32, 0.798),
        ]
        pages.append(
            {
                "index": p_idx,
                "width": pw,
                "height": ph,
                "regions": _make_regions(rider_lines, pw, ph),
            }
        )

    transport: dict[str, Any] = {"vesselName": vessel, "voyageNumber": voyage}
    if imo is not None:
        transport["vesselImoNumber"] = imo
    poi_obj: dict[str, Any] = {"name": poi_name}
    if poi_country is not None:
        poi_obj["country"] = poi_country

    return {
        "documentId": doc_id,
        "pages": pages,
        "joinedRawText": "\n".join(r["text"] for pg in pages for r in pg["regions"]),
        "target": {
            "billOfLadingNumber": bl_no,
            "negotiability": "non_negotiable",
            "parties": {
                "shipper": {"name": shipper, "country": "GERMANY"},
                "consignee": {"name": consignee, "country": "UNITED ARAB EMIRATES"},
                "notifyParties": [{"sameAs": "consignee"}],
            },
            "transport": transport,
            "route": {
                "portOfLoading": {"name": "HAMBURG"},
                "portOfDischarge": {"name": "JEBEL ALI"},
            },
            "containerInformation": [
                {"equipmentIdentifier": "MSKU9070323", "sealNumbers": ["SL998877"]}
            ],
            "goodsItemDetails": [
                {
                    "description": "INDUSTRIAL PUMPS AND VALVES",
                    "grossWeight": {"value": 14500.0, "unit": "kilogram"},
                    "volume": {"value": 28.5, "unit": "cubic_metre"},
                }
            ],
            "freight": {"paymentArrangement": "prepaid"},
            "placeOfIssue": poi_obj,
            "issueDate": "2026-09-14",
        },
    }


def _build_legal_distractor_record(doc_id: str = "dist_src_01") -> dict[str, Any]:
    pw, ph = 1654.0, 2339.0
    p0 = _build_quad_donor_record(
        doc_id=doc_id,
        bl_no="DISTBL0001",
        shipper="UNRELATED SHIPPER CO",
        consignee="UNRELATED CONSIGNEE CO",
        vessel="MV UNRELATED",
        voyage="999Z",
    )["pages"][0]
    p1_lines: list[tuple[str, float, float, float, float]] = [
        ("TERMS AND CONDITIONS OF CARRIAGE", 0.22, 0.025, 0.76, 0.045),
        ("PAGE 2 OF 2", 0.82, 0.025, 0.95, 0.042),
    ]
    for i in range(10):
        y = 0.08 + i * 0.075
        p1_lines.append(
            (f"{i + 1}. CLAUSE PARAMOUNT AND HAGUE VISBY TERMS.", 0.04, y, 0.46, y + 0.016)
        )
        p1_lines.append(
            (f"{i + 11}. GENERAL AVERAGE AND JURISDICTION CLAUSE.", 0.53, y, 0.95, y + 0.016)
        )
    p1_page = {"index": 1, "width": pw, "height": ph, "regions": _make_regions(p1_lines, pw, ph)}
    return {
        "documentId": doc_id,
        "pages": [p0, p1_page],
        "target": {"billOfLadingNumber": "DISTBL0001"},
    }


def test_verify_target_grounding_catches_missing_transport_and_place_of_issue() -> None:
    target = {
        "billOfLadingNumber": "HBL202699001",
        "parties": {
            "shipper": {"name": "ACME EXPORTS GMBH"},
            "consignee": {"name": "DELTA IMPORTS LLC"},
        },
        "route": {
            "portOfLoading": {"name": "HAMBURG"},
            "portOfDischarge": {"name": "JEBEL ALI"},
        },
        "transport": {
            "vesselName": "MV HORIZON STAR",
            "voyageNumber": "402E",
            "vesselImoNumber": "9644562",
        },
        "placeOfIssue": {"name": "HAMBURG"},
    }
    full_ocr = (
        "B/L HBL202699001 ACME EXPORTS GMBH DELTA IMPORTS LLC "
        "HAMBURG JEBEL ALI MV HORIZON STAR 402E IMO 9644562 PLACE OF ISSUE HAMBURG"
    )
    assert verify_target_grounding(full_ocr, target) == []

    # Missing IMO must fail closed.
    no_imo = full_ocr.replace("9644562", "")
    assert any("vesselImoNumber" in m for m in verify_target_grounding(no_imo, target))

    # Missing voyage must fail closed.
    no_voy = full_ocr.replace("402E", "")
    assert any("voyageNumber" in m for m in verify_target_grounding(no_voy, target))

    # Missing vessel must fail closed.
    no_ves = full_ocr.replace("MV HORIZON STAR", "")
    assert any("vesselName" in m for m in verify_target_grounding(no_ves, target))

    # Missing placeOfIssue.name must fail closed.
    target_poi = copy.deepcopy(target)
    target_poi["placeOfIssue"] = {"name": "ROTTERDAM"}
    assert any("placeOfIssue.name" in m for m in verify_target_grounding(full_ocr, target_poi))


def test_has_ungrounded_place_of_issue_country_ignores_exporter_country_lines() -> None:
    # Ungrounded city-only footer + stale/same exporter-country metadata line must fail closed.
    page_ungrounded = PaddlePage(
        0,
        1654.0,
        2339.0,
        (
            PaddleRegion(0, "FOREIGN EXPORTER COUNTRY: CAMEROON", (60.0, 1200.0, 620.0, 1230.0)),
            PaddleRegion(1, "PLACE OF ISSUE: Limboh Terminal", (60.0, 1950.0, 580.0, 1980.0)),
        ),
    )
    target_cm = {"placeOfIssue": {"name": "Limboh Terminal", "country": "CAMEROON"}}
    assert _has_ungrounded_place_of_issue_country([page_ungrounded], target_cm) is True

    # Verbatim printed country in footer passes.
    page_verbatim = PaddlePage(
        0,
        1654.0,
        2339.0,
        (
            PaddleRegion(0, "PLACE OF ISSUE: ROUEN, FRANCE", (60.0, 1950.0, 580.0, 1980.0)),
        ),
    )
    assert (
        _has_ungrounded_place_of_issue_country(
            [page_verbatim], {"placeOfIssue": {"name": "ROUEN", "country": "FRANCE"}}
        )
        is False
    )

    # Registry alias (U.S.A. -> UNITED STATES) passes cleanly.
    page_alias = PaddlePage(
        0,
        1654.0,
        2339.0,
        (
            PaddleRegion(0, "PLACE OF ISSUE: LOS ANGELES, U.S.A.", (60.0, 1950.0, 640.0, 1980.0)),
        ),
    )
    assert (
        _has_ungrounded_place_of_issue_country(
            [page_alias], {"placeOfIssue": {"name": "LOS ANGELES", "country": "UNITED STATES"}}
        )
        is False
    )


def test_hybrid_pool_tracks_upper_a_and_quad_a_eligibility_and_routes_imo_to_unified() -> None:
    clean_quad = _build_quad_donor_record(
        doc_id="tpl_clean_quad",
        bl_no="HBL100001",
        shipper="ALPHA EXPORTS GMBH",
        consignee="ALPHA IMPORTS LLC",
        vessel="MV ALPHA",
        voyage="101E",
        imo="9111111",
        imo_zone="route",
    )
    upper_right_imo_quad = _build_quad_donor_record(
        doc_id="tpl_ur_imo_quad",
        bl_no="HBL100002",
        shipper="BETA EXPORTS GMBH",
        consignee="BETA IMPORTS LLC",
        vessel="MV BETA",
        voyage="202E",
        imo="9222222",
        imo_zone="upper_right",
    )
    upper_right_voy_quad = _build_quad_donor_record(
        doc_id="tpl_ur_voy_quad",
        bl_no="HBL100003",
        shipper="GAMMA EXPORTS GMBH",
        consignee="GAMMA IMPORTS LLC",
        vessel="MV GAMMA",
        voyage="303E",
        voyage_zone="upper_right",
    )
    lower_imo_donor = _build_quad_donor_record(
        doc_id="tpl_lower_imo",
        bl_no="HBL100004",
        shipper="DELTA EXPORTS GMBH",
        consignee="DELTA IMPORTS LLC",
        vessel="MV DELTA",
        voyage="404E",
        imo="9444444",
        imo_zone="lower",
    )

    clean_quad_2 = _build_quad_donor_record(
        doc_id="tpl_clean_quad_2",
        bl_no="HBL100005",
        shipper="EPSILON EXPORTS GMBH",
        consignee="EPSILON IMPORTS LLC",
        vessel="MV EPSILON",
        voyage="505E",
    )

    pool = HybridTemplatePool.from_records(
        synthetic_by_template={
            "tpl_clean_quad": [clean_quad],
            "tpl_clean_quad_2": [clean_quad_2],
            "tpl_ur_imo_quad": [upper_right_imo_quad],
            "tpl_ur_voy_quad": [upper_right_voy_quad],
            "tpl_lower_imo": [lower_imo_donor],
        }
    )
    by_id = {e.template_id: e for e in pool.entries}
    assert by_id["tpl_clean_quad"].upper_a_eligible is True
    assert by_id["tpl_clean_quad"].quad_a_eligible is True
    assert by_id["tpl_ur_imo_quad"].has_clean_quadrant is True
    assert by_id["tpl_ur_imo_quad"].upper_a_eligible is True
    assert by_id["tpl_ur_imo_quad"].quad_a_eligible is False
    assert by_id["tpl_ur_voy_quad"].upper_a_eligible is True
    assert by_id["tpl_ur_voy_quad"].quad_a_eligible is False
    assert by_id["tpl_lower_imo"].upper_a_eligible is False
    assert by_id["tpl_lower_imo"].quad_a_eligible is False

    # Verify quadrant_split Donor A never selects quad_a_eligible=False donors.
    bp_quad = extract_macro_blueprint(clean_quad, label_source="gold_real")
    rng = random.Random(42)
    for _ in range(30):
        picked = _pick_compatible_quadrant_donors(bp_quad, pool, rng)
        assert picked is not None
        donor_a, _donor_b, _donor_c = picked
        assert donor_a.quad_a_eligible is True

    # Verify unified_upper Donor A never selects upper_a_eligible=False and DOES reach ur_imo_quad.
    seen_unified_a: set[str] = set()
    for _ in range(60):
        pair = _pick_compatible_unified_pair(bp_quad, pool, rng)
        assert pair is not None
        donor_a, _donor_c = pair
        assert donor_a.upper_a_eligible is True
        seen_unified_a.add(donor_a.template_id)
    assert "tpl_ur_imo_quad" in seen_unified_a
    assert "tpl_lower_imo" not in seen_unified_a


def test_multipage_realizer_matches_donor_c_native_riders_without_page_inflation() -> None:
    d1_a = _build_quad_donor_record(
        doc_id="tpl_1p_a",
        bl_no="HBL200001",
        shipper="NORDIC EXPORTS AB",
        consignee="GULF IMPORTS LLC",
        vessel="MV NORDIC",
        voyage="501E",
        n_pages=1,
    )
    d1_b = _build_quad_donor_record(
        doc_id="tpl_1p_b",
        bl_no="HBL200002",
        shipper="BALTIC EXPORTS AB",
        consignee="RED SEA IMPORTS LLC",
        vessel="MV BALTIC",
        voyage="502E",
        n_pages=1,
    )
    d2_c = _build_quad_donor_record(
        doc_id="tpl_2p_c",
        bl_no="HBL200003",
        shipper="ALPINE EXPORTS GMBH",
        consignee="OASIS IMPORTS LLC",
        vessel="MV ALPINE",
        voyage="503E",
        n_pages=2,
    )
    pool = HybridTemplatePool.from_records(
        synthetic_by_template={"tpl_1p_a": [d1_a], "tpl_1p_b": [d1_b], "tpl_2p_c": [d2_c]}
    )
    distractor_pool = ContinuationDistractorPool.from_records([_build_legal_distractor_record()])
    assert len(distractor_pool) >= 1

    base_p0 = extract_macro_blueprint(d2_c, label_source="gold_real")
    p0_2p = base_p0.model_copy(
        update={
            "upper_topology": "unified_upper",
            "condition": base_p0.condition.model_copy(update={"page_bucket": "2_page"}),
        }
    )
    def _cont_slots(active: dict[str, MacroZoneBox]) -> dict[str, MacroZoneBox]:
        return {
            name: active.get(name, MacroZoneBox(present=False, x1=0.0, y1=0.0, x2=0.01, y2=0.01))
            for name in CONT_SLOT_NAMES
        }

    legal_bp_2p = ContinuationPageBlueprint(
        blueprint_id="cont_legal_2p",
        source_document_id="doc_test_2p",
        label_source="generated_dit_flow",
        page_index=1,
        total_pages=2,
        condition=ContinuationPageCondition(
            doc_condition=p0_2p.condition,
            archetype="legal_terms",
            page_index=1,
            total_pages=2,
            p0_style=Page0StyleSummary.from_page0_blueprint(p0_2p),
            prev_summary=PrevPageSummary.from_page0_blueprint(p0_2p),
        ),
        page_aspect_ratio=p0_2p.page_aspect_ratio,
        left_margin=0.04,
        right_margin=0.96,
        top_margin=0.025,
        bottom_margin=0.95,
        is_two_column=True,
        slots=_cont_slots(
            {"legal_clauses_col1": MacroZoneBox(present=True, x1=0.04, y1=0.08, x2=0.46, y2=0.90)}
        ),
    )
    rec_2p = realize_multipage_blueprint(
        p0_2p,
        [legal_bp_2p],
        pool,
        rng=random.Random(101),
        distractor_pool=distractor_pool,
        config=RealizationConfig(),
    )
    assert rec_2p is not None
    # Exact 2 pages (`[Page 0, legal_terms]`), NOT inflated to 3 pages!
    assert len(rec_2p["pages"]) == 2
    assert rec_2p["continuationArchetypes"] == ["legal_terms"]

    # Planned 3-page `[Page 0, legal_terms, tabular_ctr_cargo]` -> picks 2_page Donor C -> exact 3p!
    p0_3p = base_p0.model_copy(
        update={
            "upper_topology": "unified_upper",
            "condition": base_p0.condition.model_copy(update={"page_bucket": "3plus_page"}),
        }
    )
    legal_bp_3p = legal_bp_2p.model_copy(
        update={
            "blueprint_id": "cont_legal_3p",
            "source_document_id": "doc_test_3p",
            "page_index": 1,
            "total_pages": 3,
            "condition": legal_bp_2p.condition.model_copy(
                update={"doc_condition": p0_3p.condition, "total_pages": 3}
            ),
        }
    )
    cargo_bp_3p = ContinuationPageBlueprint(
        blueprint_id="cont_cargo_3p",
        source_document_id="doc_test_3p",
        label_source="generated_dit_flow",
        page_index=2,
        total_pages=3,
        condition=ContinuationPageCondition(
            doc_condition=p0_3p.condition,
            archetype="tabular_ctr_cargo",
            page_index=2,
            total_pages=3,
            p0_style=Page0StyleSummary.from_page0_blueprint(p0_3p),
            prev_summary=PrevPageSummary(prev_archetype="legal_terms", prev_is_two_column=True),
        ),
        page_aspect_ratio=p0_3p.page_aspect_ratio,
        left_margin=0.04,
        right_margin=0.96,
        top_margin=0.025,
        bottom_margin=0.95,
        is_two_column=False,
        slots=_cont_slots(
            {"cargo_goods_body": MacroZoneBox(present=True, x1=0.04, y1=0.14, x2=0.95, y2=0.82)}
        ),
    )
    rec_3p = realize_multipage_blueprint(
        p0_3p,
        [legal_bp_3p, cargo_bp_3p],
        pool,
        rng=random.Random(202),
        distractor_pool=distractor_pool,
        config=RealizationConfig(),
    )
    assert rec_3p is not None
    assert len(rec_3p["pages"]) == 3
    assert rec_3p["continuationArchetypes"] == ["legal_terms", "tabular_ctr_cargo"]


def test_upper_stale_cargo_residue_allows_msc_receipt_boilerplate_but_blocks_cargo_lines() -> None:
    boilerplate = [
        PaddleRegion(
            0,
            "SHIPPER'S LOAD, STOW AND COUNT:FCL/FCL:SAID TO CONTAIN",
            (920.0, 240.0, 1550.0, 270.0),
        ),
        PaddleRegion(1, "IMO NUMBER: 9379325", (920.0, 310.0, 1300.0, 340.0)),
    ]
    assert _upper_has_stale_cargo_residue(boilerplate, {}) is False

    quantified_cargo = [
        PaddleRegion(0, "2 CONTAINERS SAID TO CONTAIN STEEL COILS", (60.0, 820.0, 800.0, 850.0)),
    ]
    assert _upper_has_stale_cargo_residue(quantified_cargo, {}) is True


def test_rider_bl_conflict_catches_hyphenated_and_empty_host_while_ignoring_dates() -> None:
    p0 = PaddlePage(0, 1000.0, 1400.0, (PaddleRegion(0, "BILL OF LADING", (50.0, 50.0, 300.0, 80.0)),))
    p1_hyphen = PaddlePage(
        1,
        1000.0,
        1400.0,
        (PaddleRegion(0, "STATEMENT TO B/L-NO.: 461-01468-0764", (50.0, 40.0, 420.0, 65.0)),),
    )
    assert has_rider_bl_conflict((p0, p1_hyphen), "ZDZWIRSVO561468") is True
    assert has_rider_bl_conflict((p0, p1_hyphen), "461-01468-0764") is False
    # Empty host_bl MUST fail closed when rider prints a stale B/L!
    assert has_rider_bl_conflict((p0, p1_hyphen), "") is True

    # Pure dates and prose labels must never false-positive.
    p1_safe = PaddlePage(
        1,
        1000.0,
        1400.0,
        (
            PaddleRegion(0, "B/L TERMS AND CONDITIONS", (50.0, 40.0, 320.0, 65.0)),
            PaddleRegion(1, "B/L 2025-04-12", (50.0, 80.0, 220.0, 105.0)),
        ),
    )
    assert has_rider_bl_conflict((p0, p1_safe), "") is False
    assert has_rider_bl_conflict((p0, p1_safe), "ZDZWIRSVO561468") is False


def test_rewrite_stale_literals_fixes_hyphenated_split_bl_short_voyage_glued_vessel_and_rider_ports() -> None:
    p0_lower = PaddlePage(
        0,
        1000.0,
        1400.0,
        (
            # Split-box Evergreen (25) B/L NO.: MKKQ + 060066693043
            PaddleRegion(0, "(25) B/L NO.", (60.0, 1100.0, 160.0, 1118.0)),
            PaddleRegion(1, "MKKQ", (65.0, 1122.0, 130.0, 1138.0)),
            PaddleRegion(2, "060066693043", (65.0, 1142.0, 210.0, 1158.0)),
            # Glued multi-word vessel after voyage
            PaddleRegion(3, "MASTER 81612VBahri Jeddah", (65.0, 1180.0, 320.0, 1198.0)),
            # Protected ACID substring must stay intact
            PaddleRegion(4, "ACID Number: 7492816352023021846", (65.0, 900.0, 400.0, 920.0)),
        ),
    )
    p1_rider = PaddlePage(
        1,
        1000.0,
        1400.0,
        (
            PaddleRegion(0, "STATEMENT TO B/L-NO.: 461-01468-0764", (50.0, 40.0, 420.0, 65.0)),
            PaddleRegion(1, "VOYAGE: 167W", (50.0, 80.0, 180.0, 100.0)),
            # Vertically split POL (`HONG` + `KONG`) and glued duplicate POL
            PaddleRegion(2, "HONG", (280.0, 120.0, 330.0, 138.0)),
            PaddleRegion(3, "KONG", (280.0, 140.0, 330.0, 158.0)),
            PaddleRegion(4, "HONG KONGHONG KONG", (520.0, 600.0, 720.0, 618.0)),
            # Stale POD & Place of Delivery on rider (including parenthesized port name!)
            PaddleRegion(5, "PORT SAID (WEST)", (520.0, 120.0, 660.0, 138.0)),
            PaddleRegion(6, "SHARJAH", (740.0, 120.0, 840.0, 138.0)),
            # Protected lower placeOfIssue must NEVER be overwritten!
            PaddleRegion(7, "PLACE OF ISSUE: AJMAN", (50.0, 1280.0, 260.0, 1300.0)),
        ),
    )

    rewritten = _rewrite_stale_literals(
        [p0_lower, p1_rider],
        replacements=[
            ("MKKQ060066693043", "TTK-IFD-8131"),
            ("749281635", "TTK-IFD-8131"),
            ("Bahri Jeddah", "CONTI CHIVALRY"),
            ("167W", "DQU81H34"),
        ],
        host_bl="TTK-IFD-8131",
        donor_bl="MKKQ060066693043",
        donor_pol="Hong Kong",
        host_pol="Bluefields",
        donor_pod="PORT SAID (WEST)",
        host_pod="Umm Al Quwain",
        donor_place_of_delivery="Sharjah",
        host_place_of_delivery="Dellys",
        lower_place_of_issue="Ajman",
    )

    p0_texts = [r.text for r in rewritten[0].regions]
    assert "MKKQ" not in p0_texts
    assert "060066693043" not in p0_texts
    assert "TTK-IFD-8131" in p0_texts
    assert any("CONTI CHIVALRY" in t and "Bahri Jeddah" not in t for t in p0_texts)
    assert "ACID Number: 7492816352023021846" in p0_texts

    p1_texts = [r.text for r in rewritten[1].regions]
    assert "STATEMENT TO B/L-NO.: TTK-IFD-8131" in p1_texts
    assert "VOYAGE: DQU81H34" in p1_texts
    assert "HONG" not in p1_texts and "KONG" not in p1_texts
    assert "BLUEFIELDS" in p1_texts
    assert not any("HONG KONG" in t.upper() for t in p1_texts)
    assert "UMM AL QUWAIN" in p1_texts and "PORT SAID (WEST)" not in p1_texts
    assert "DELLYS" in p1_texts and "SHARJAH" not in p1_texts
    assert "PLACE OF ISSUE: AJMAN" in p1_texts
    assert has_rider_bl_conflict((rewritten[0], rewritten[1]), "TTK-IFD-8131") is False


def test_realizer_assigns_distinct_provenance_tags_for_inpaint_and_flowedit() -> None:
    d_a = _build_quad_donor_record(
        doc_id="doc_prov_a",
        bl_no="PROVBL123456",
        shipper="PROV EXPORTER GMBH",
        consignee="PROV CONSIGNEE LLC",
        vessel="MV PROV ALPHA",
        voyage="V100",
    )
    d_c = _build_quad_donor_record(
        doc_id="doc_prov_c",
        bl_no="DONORBL654321",
        shipper="DIFFERENT EXPORTER LTD",
        consignee="DIFFERENT BUYER LLC",
        vessel="MV DONOR BETA",
        voyage="V200",
    )
    pool = HybridTemplatePool.from_records(
        synthetic_by_template={"tpl_prov_a": [d_a], "tpl_prov_c": [d_c]}
    )
    base_bp = extract_macro_blueprint(d_a, label_source="gold_real")

    for label_src, expected_gen in (
        ("inpainted_dit_flow", "macro_layout_inpaint_flow"),
        ("flowedit_dit_flow", "macro_layout_flowedit_flow"),
    ):
        bp = base_bp.model_copy(
            update={"label_source": label_src, "upper_topology": "unified_upper"}
        )
        rec = realize_macro_blueprint(bp, pool, rng=random.Random(77), config=RealizationConfig())
        assert rec is not None
        assert rec["generator"] == expected_gen
        assert rec["generatorMode"] == expected_gen
        assert rec["sourceDocumentId"].startswith(f"{expected_gen}_")


def test_r34_number_of_originals_coherence_and_waybill_banner_guard() -> None:
    d_waybill = SimpleNamespace(
        number_of_originals=0,
        upper_has_waybill_banner=True,
        upper_has_explicit_orig_box=True,
    )
    d_orig3 = SimpleNamespace(
        number_of_originals=3,
        upper_has_waybill_banner=False,
        upper_has_explicit_orig_box=False,
    )
    d_waybill_none = SimpleNamespace(
        number_of_originals=None,
        upper_has_waybill_banner=True,
        upper_has_explicit_orig_box=False,
    )
    d_none = SimpleNamespace(
        number_of_originals=None,
        upper_has_waybill_banner=False,
        upper_has_explicit_orig_box=False,
    )
    assert _originals_compatible(d_waybill, d_orig3) is False  # type: ignore[arg-type]
    assert _originals_compatible(d_orig3, d_waybill) is False  # type: ignore[arg-type]
    assert _originals_compatible(d_waybill_none, d_orig3) is False  # type: ignore[arg-type]
    assert _originals_compatible(d_waybill, d_none) is False  # type: ignore[arg-type]
    assert _originals_compatible(d_waybill, d_waybill) is True  # type: ignore[arg-type]
    assert _originals_compatible(d_orig3, d_orig3) is True  # type: ignore[arg-type]
    assert _originals_compatible(d_waybill_none, d_none) is True  # type: ignore[arg-type]

    base = _build_quad_donor_record(
        doc_id="orig_test",
        bl_no="ORIGBL123456",
        shipper="ORIG EXPORTER LTD",
        consignee="ORIG BUYER LLC",
        vessel="MV ORIG",
        voyage="V300",
    )["target"]
    t_orig0 = {**base, "numberOfOriginals": 0}
    t_orig3 = {**base, "numberOfOriginals": 3}
    wb_txt = "NON-NEGOTIABLE SEA WAYBILL\nNO. OF ORIGINAL B/L: ZERO (0)"
    o3_txt = "BILL OF LADING\nNO. OF ORIGINAL B/L: THREE (3)"
    assert (
        _merge_canonical_target(
            t_orig0,
            t_orig0,
            t_orig3,
            {},
            donor_svc_inputs=[],
            donor_orig_inputs=[(0, wb_txt, wb_txt), (3, o3_txt, o3_txt)],
            header_text=wb_txt,
            kept_c=o3_txt,
            full_c=o3_txt,
        )
        is None
    )
    assert (
        _merge_canonical_target(
            t_orig3,
            t_orig0,
            t_orig3,
            {},
            donor_svc_inputs=[],
            donor_orig_inputs=[(3, o3_txt, o3_txt), (0, wb_txt, wb_txt), (3, o3_txt, o3_txt)],
            header_text=wb_txt,
            kept_c=o3_txt,
            full_c=o3_txt,
        )
        is None
    )
    ok = _merge_canonical_target(
        t_orig3,
        t_orig3,
        t_orig3,
        {},
        donor_svc_inputs=[],
        donor_orig_inputs=[(3, o3_txt, o3_txt), (3, o3_txt, o3_txt), (3, o3_txt, o3_txt)],
        header_text=o3_txt,
        kept_c=o3_txt,
        full_c=o3_txt,
    )
    assert ok is not None and ok["numberOfOriginals"] == 3


def test_rewrite_stale_literals_handles_split_exporter_country_ocr_typo_and_long_rider_ports() -> None:
    p0 = PaddlePage(
        0,
        1000.0,
        1400.0,
        (
            PaddleRegion(0, "Foreign Exporter Country:", (350.0, 740.0, 520.0, 755.0)),
            PaddleRegion(1, "SRI LANKA", (352.0, 760.0, 440.0, 775.0)),
            PaddleRegion(2, "Exporter Registration Couy: MARTINIQUE", (100.0, 800.0, 400.0, 815.0)),
            PaddleRegion(3, "Foreign Exporter Country CHINA", (100.0, 825.0, 400.0, 840.0)),
            PaddleRegion(4, "Foreign Exporter Country", (100.0, 850.0, 300.0, 865.0)),
        ),
    )
    p1 = PaddlePage(
        1,
        1000.0,
        1400.0,
        (
            PaddleRegion(0, "SHARJAH", (200.0, 120.0, 310.0, 138.0)),
            PaddleRegion(
                1,
                "30.-/20 CNTR ARE FOR RECEIVER ACCOUNT. ALL LANDING, DISCHARGING AND RELOADING OPERATIONS TO BE EFFECTED BY THE SHARJAH PORT CONTAINERS TERMINAL AT RISK AND EXPENSE OF CONSIGNEE",
                (50.0, 220.0, 950.0, 240.0),
            ),
            PaddleRegion(2, "PLACE OF ISSUE: SHARJAH", (50.0, 1200.0, 300.0, 1220.0)),
        ),
    )
    rewritten = _rewrite_stale_literals(
        [p0, p1],
        replacements=[],
        host_shipper_country="United States",
        host_shipper_iso2="US",
        donor_pod="SHARJAH",
        host_pod="HULAYLAH TERMINAL",
        lower_place_of_issue="SHARJAH",
    )
    p0_texts = [r.text for r in rewritten[0].regions]
    assert "UNITED STATES" in p0_texts and "SRI LANKA" not in p0_texts
    assert "Exporter Registration Couy: UNITED STATES" in p0_texts
    assert "Foreign Exporter Country UNITED STATES" in p0_texts
    assert "Foreign Exporter Country" in p0_texts

    p1_texts = [r.text for r in rewritten[1].regions]
    assert "HULAYLAH TERMINAL" in p1_texts
    assert any("HULAYLAH TERMINAL PORT CONTAINERS TERMINAL" in t for t in p1_texts)
    assert "PLACE OF ISSUE: SHARJAH" in p1_texts


def test_has_amputated_party_details_catches_seam_and_page1_overflow_drops() -> None:
    parties = {
        "shipper": {
            "name": "QUIMICOS ANDINOS S.A.S",
            "addressLine": "KILOMETRO 5 VIA CHIQUIZA BODEGA 8 CALLE 60 NORTE IBAGUE CO",
        },
        "notifyParties": [
            {
                "name": "AL BAHAR HERITAGE TRADING LLC",
                "addressLine": "AL MUSHRAF STREET 14 MIRDIF DUBAI",
                "contactDetails": {
                    "emailAddresses": ["fatima.alzaabi@albaharheritage.ae"],
                    "phoneNumbers": ["00971501238170"],
                    "contactName": "LAYLA AL MANSOURI",
                },
            }
        ],
    }
    full_text = (
        "QUIMICOS ANDINOS S.A.S\nKILOMETRO 5 VIA CHIQUIZA BODEGA 8\n"
        "AL BAHAR HERITAGE TRADING LLC\nAL MUSHRAF STREET 14 MIRDIF DUBAI\n"
        "EMAIL:***\n"
        "--- PAGE 1 ---\n"
        "CALLE 60 NORTE IBAGUE CO\n"
        "***fatima.alzaabi@albaharheritage.ae\n"
        "PHONE 00971501238170 ATTN LAYLA AL MANSOURI"
    )
    # 1. All details present -> False (clean)
    assert not has_amputated_party_details(full_text, full_text, parties, ["shipper", "notifyParties"])

    # 2. Maersk '+' overflow: shipper address tail lost on Page 1 -> True
    kept_no_addr_tail = full_text.replace("CALLE 60 NORTE IBAGUE CO", "")
    assert has_amputated_party_details(kept_no_addr_tail, full_text, parties, ["shipper"])
    assert not has_amputated_party_details(kept_no_addr_tail, full_text, parties, ["notifyParties"])

    # 3. CMA CGM 'EMAIL:***' below-seam email drop -> True
    kept_no_email = full_text.replace("***fatima.alzaabi@albaharheritage.ae", "")
    assert has_amputated_party_details(kept_no_email, full_text, parties, ["notifyParties"])

    # 4. Page-1 notify phone drop -> True
    kept_no_phone = full_text.replace("00971501238170", "")
    assert has_amputated_party_details(kept_no_phone, full_text, parties, ["notifyParties"])

    # 5. Dropped contactName -> True
    kept_no_contact = full_text.replace("LAYLA AL MANSOURI", "")
    assert has_amputated_party_details(kept_no_contact, full_text, parties, ["notifyParties"])


def test_verify_target_grounding_requires_master_and_original_bl_numbers() -> None:
    target = {
        "billOfLadingNumber": "HBL998877",
        "masterBillOfLadingNumber": "MBL445566",
        "originalBillOfLadingNumber": "OBL112233",
    }
    missing = verify_target_grounding("BILL OF LADING HBL998877", target)
    assert any("masterBillOfLadingNumber" in m for m in missing)
    assert any("originalBillOfLadingNumber" in m for m in missing)
    assert verify_target_grounding("HBL998877 MBL445566 OBL112233", target) == []


def test_multipage_realizer_caps_legal_distractors_to_one_and_respects_char_budget() -> None:
    d1_a = _build_quad_donor_record(
        doc_id="tpl_cap_a",
        bl_no="HBL300001",
        shipper="NORDIC EXPORTS AB",
        consignee="GULF IMPORTS LLC",
        vessel="MV NORDIC",
        voyage="601E",
        n_pages=1,
    )
    d1_c = _build_quad_donor_record(
        doc_id="tpl_cap_c",
        bl_no="HBL300002",
        shipper="ALPINE EXPORTS GMBH",
        consignee="OASIS IMPORTS LLC",
        vessel="MV ALPINE",
        voyage="602E",
        n_pages=1,
    )
    pool = HybridTemplatePool.from_records(
        synthetic_by_template={"tpl_cap_a": [d1_a], "tpl_cap_c": [d1_c]}
    )
    distractor_pool = ContinuationDistractorPool.from_records([_build_legal_distractor_record()])
    assert len(distractor_pool) >= 1
    assert (
        distractor_pool.pick_compatible(
            archetype="legal_terms",
            prefer_two_column=False,
            host_brands=frozenset(),
            exclude_doc_ids=frozenset(),
            rng=random.Random(7),
            max_chars_budget=50,
        )
        is None
    )

    base_p0 = extract_macro_blueprint(d1_a, label_source="gold_real")
    p0_3p = base_p0.model_copy(
        update={
            "upper_topology": "unified_upper",
            "condition": base_p0.condition.model_copy(update={"page_bucket": "3plus_page"}),
        }
    )
    slots = {
        name: MacroZoneBox(present=False, x1=0.0, y1=0.0, x2=0.01, y2=0.01)
        for name in CONT_SLOT_NAMES
    }
    legal_bp_1 = ContinuationPageBlueprint(
        blueprint_id="legal_slot_1",
        source_document_id="doc_test_3p_cap",
        label_source="generated_dit_flow",
        page_index=1,
        total_pages=3,
        condition=ContinuationPageCondition(
            doc_condition=p0_3p.condition,
            archetype="legal_terms",
            page_index=1,
            total_pages=3,
            p0_style=Page0StyleSummary.from_page0_blueprint(p0_3p),
            prev_summary=PrevPageSummary.from_page0_blueprint(p0_3p),
        ),
        page_aspect_ratio=p0_3p.page_aspect_ratio,
        left_margin=0.04,
        right_margin=0.96,
        top_margin=0.025,
        bottom_margin=0.95,
        is_two_column=True,
        slots={
            **slots,
            "legal_clauses_col1": MacroZoneBox(present=True, x1=0.04, y1=0.08, x2=0.46, y2=0.90),
        },
    )
    legal_bp_2 = legal_bp_1.model_copy(
        update={
            "blueprint_id": "legal_slot_2",
            "page_index": 2,
            "condition": legal_bp_1.condition.model_copy(update={"page_index": 2}),
        }
    )

    rec = realize_multipage_blueprint(
        p0_3p,
        [legal_bp_1, legal_bp_2],
        pool,
        rng=random.Random(19),
        distractor_pool=distractor_pool,
        max_legal_distractors=1,
    )
    assert rec is not None
    assert rec["continuationArchetypes"].count("legal_terms") == 1
    assert len(rec["pages"]) == 2


def test_unified_pair_prefer_unified_only_prob_avoids_quad_template_starvation() -> None:
    with pytest.raises(ValueError, match="prefer_unified_only_prob"):
        RealizationConfig(prefer_unified_only_prob=1.2)
    with pytest.raises(ValueError, match="prefer_unified_only_prob"):
        RealizationConfig(prefer_unified_only_prob=-0.1)

    # 1 unified_only template + 9 quad_a_eligible templates -> with prefer_unified_only_prob=0.0
    # unified_only should appear near its natural 1/10 share instead of dominating at 65%+.
    recs_by_tpl: dict[str, list[dict[str, Any]]] = {
        "tpl_unified_only": [
            _build_quad_donor_record(
                doc_id="tpl_unified_only",
                bl_no="HBL900000",
                shipper="UNIFIED ONLY SHIPPER",
                consignee="UNIFIED ONLY CONSIGNEE",
                vessel="MV UNIFIED",
                voyage="001E",
                imo="9111111",
                imo_zone="upper_right",
            )
        ]
    }
    for i in range(9):
        recs_by_tpl[f"tpl_quad_{i}"] = [
            _build_quad_donor_record(
                doc_id=f"tpl_quad_{i}",
                bl_no=f"HBL90001{i}",
                shipper=f"QUAD SHIPPER {i}",
                consignee=f"QUAD CONSIGNEE {i}",
                vessel=f"MV QUAD {i}",
                voyage=f"10{i}E",
            )
        ]
    pool = HybridTemplatePool.from_records(synthetic_by_template=recs_by_tpl)
    bp = extract_macro_blueprint(recs_by_tpl["tpl_quad_0"][0], label_source="gold_real")

    # Legacy 0.65 preference hammers the single unified_only donor heavily
    rng_legacy = random.Random(7)
    legacy_hits = sum(
        1
        for _ in range(200)
        if (
            pair := _pick_compatible_unified_pair(
                bp, pool, rng_legacy, balance_carriers=False, prefer_unified_only_prob=0.65
            )
        )
        is not None
        and pair[0].template_id == "tpl_unified_only"
    )
    assert legacy_hits >= 110

    # Zero preference (`allow_quadrant_split=False` default) samples uniformly across all donors
    rng_fair = random.Random(7)
    fair_hits = sum(
        1
        for _ in range(200)
        if (
            pair := _pick_compatible_unified_pair(
                bp, pool, rng_fair, balance_carriers=False, prefer_unified_only_prob=0.0
            )
        )
        is not None
        and pair[0].template_id == "tpl_unified_only"
    )
    assert fair_hits <= 45, f"expected uniform ~11% share, got {fair_hits}/200"




