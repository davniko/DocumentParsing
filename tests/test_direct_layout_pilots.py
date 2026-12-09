"""Unit tests for direct OCR-region layout pilots (Blueprint, OCR noise, Zone-Mix, Grammar)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, serialize
from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy
from document_ocr.synthesis.direct_layout.boilerplate_bank import BoilerplateBank
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool
from document_ocr.synthesis.direct_layout.ocr_noise import (
    PaddleOcrBoxNoisePolicy,
    apply_paddle_ocr_box_noise,
)
from document_ocr.synthesis.direct_layout.parametric_grammar import (
    ARCHETYPES,
    ParametricBlueprintConfig,
    generate_parametric_sample,
)
from document_ocr.synthesis.direct_layout.pretrain_validation import (
    compute_unseen_layout_coverage,
    run_forensic_purity_audit,
    run_tstr_unseen_transfer_benchmark,
)
from document_ocr.synthesis.direct_layout.quadrant_mix import (
    QuadrantMixConfig,
    generate_quadrant_mix_sample,
)
from document_ocr.synthesis.direct_layout.realism_audit import (
    extract_spatial_audit_features,
    run_gate1_discriminator_and_novelty,
)
from document_ocr.synthesis.direct_layout.visualizer import render_page_image
from document_ocr.synthesis.direct_layout.zone_mix import (
    _EGYPT_CORRIDOR_RE,
    ZoneMixConfig,
    _detect_brands,
    _lower_has_donor_party_leak,
    _rewrite_stale_literals,
    _upper_has_stale_cargo_residue,
    generate_zone_mix_sample,
)


def _sample_target(*, with_containers: bool = True, n_ctrs: int = 2) -> dict[str, Any]:
    target: dict[str, Any] = {
        "billOfLadingNumber": "MAEU778899001",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {
                "name": "Deccan Export Works Ltd",
                "addressLine": "42 Industrial Estate, Phase II",
                "country": "INDIA",
            },
            "consignee": {
                "name": "Cairo Delta Trading Co",
                "addressLine": "18 Corniche El Nil, Maadi",
                "country": "EGYPT",
            },
            "notifyParties": [
                {
                    "sameAs": None,
                    "name": "Cairo Delta Customs Clearing",
                    "addressLine": "Port Said Free Zone",
                    "country": "EGYPT",
                }
            ],
        },
        "transport": {"vesselName": "MSC ANNA", "voyageNumber": "412W"},
        "route": {
            "portOfLoading": {"name": "Mundra", "country": "INDIA"},
            "portOfDischarge": {"name": "Sokhna Port", "country": "EGYPT"},
        },
        "goodsItemDetails": [
            {
                "description": "COTTON YARN SPUN",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 120, "typeCategory": "PACKAGE_BAG"}
                ],
                "grossWeight": {"value": 14500.0, "unit": "kilogram"},
                "volume": {"value": 28.5, "unit": "cubic_metre"},
            }
        ],
    }
    if with_containers:
        ctrs = [
            {
                "equipmentIdentifier": "MSCU1234566",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "sealNumbers": ["SL88123"],
            },
            {
                "equipmentIdentifier": "MRKU7654326",
                "sizeCategory": "TWENTY_FOOT_STANDARD_HEIGHT",
                "typeCategory": "GENERAL_PURPOSE",
            },
        ][:n_ctrs]
        target["containerInformation"] = ctrs
        target["goodsItemDetails"][0]["splitGoodsPlacement"] = [
            {"equipmentIdentifier": c["equipmentIdentifier"], "packageQuantity": 60} for c in ctrs
        ]
    return target


def _mock_bank() -> BoilerplateBank:
    return BoilerplateBank(
        source_doc_count=10,
        titles=("BILL OF LADING FOR COMBINED TRANSPORT", "SEA WAYBILL NON-NEGOTIABLE"),
        party_captions=("SHIPPER / EXPORTER", "CONSIGNEE", "NOTIFY PARTY"),
        route_captions=("PORT OF LOADING", "PORT OF DISCHARGE", "OCEAN VESSEL"),
        table_headers=("MARKS & NOS.", "DESCRIPTION OF GOODS", "GROSS WEIGHT (KGS)"),
        freight_distractors=("OCEAN FREIGHT PREPAID", "CY/CY FCL/FCL", "TERMINAL HANDLING"),
        legal_clauses=(
            "RECEIVED BY THE CARRIER IN APPARENT GOOD ORDER AND CONDITION",
            "SHIPPER'S LOAD STOW WEIGHT AND COUNT SAID TO CONTAIN",
            "IN WITNESS WHEREOF THE CARRIER HAS SIGNED THIS BILL OF LADING",
        ),
        stamps=("NON-NEGOTIABLE", "COPY", "ORIGINAL"),
        misc_boilerplate=("PARTICULARS FURNISHED BY SHIPPER NOT CHECKED BY CARRIER",),
    )


def test_paddle_ocr_box_noise_preserves_tokens_and_merges_cleanly() -> None:
    page = PaddlePage(
        0,
        1000.0,
        1000.0,
        (
            PaddleRegion(0, "MSCU1234566", (50.0, 400.0, 180.0, 412.0)),
            PaddleRegion(1, "40'HC", (200.0, 400.0, 260.0, 412.0)),
            PaddleRegion(
                2, "SHIPPER LOAD STOW WEIGHT AND COUNT CLAUSE", (50.0, 500.0, 520.0, 512.0)
            ),
        ),
    )
    pol = PaddleOcrBoxNoisePolicy(
        seed=7,
        horiz_merge_prob=1.0,
        max_merge_gap_frac=0.05,
        midline_split_prob=1.0,
        stray_punct_rate=0.0,
    )
    out, receipt = apply_paddle_ocr_box_noise((page,), policy=pol, identity="noise_test")
    assert receipt["merges"] == 1
    assert receipt["splits"] == 1
    joined = serialize(out, geometry="none")
    assert "MSCU1234566" in joined
    assert "40'HC" in joined
    assert "SHIPPER" in joined and "CLAUSE" in joined


def test_parametric_grammar_realizes_all_archetypes_passing_gate0() -> None:
    bank = _mock_bank()
    cfg = ParametricBlueprintConfig(seed=101)
    noise = PaddleOcrBoxNoisePolicy(seed=101)
    jitter = PaddleLayoutJitterPolicy(seed=101)

    generated = []
    for i, arch in enumerate(ARCHETYPES):
        with_ctrs = arch != "breakbulk_zero_container"
        rec = generate_parametric_sample(
            target=_sample_target(with_containers=with_ctrs),
            document_id=f"param_test_{i}",
            boilerplate_bank=bank,
            config=cfg,
            archetype=arch,
            ocr_noise_policy=noise,
            jitter_policy=jitter,
        )
        assert rec["archetype"] == arch
        assert len(rec["pages"]) >= 1
        assert "MAEU778899001" in rec["joinedRawText"]
        feats, fp = extract_spatial_audit_features(rec)
        assert feats.shape == (19,)
        assert fp.shape == (174,)
        generated.append(rec)

    # Gate 1 audit runs cleanly without external ML libraries.
    audit = run_gate1_discriminator_and_novelty(
        real_records=generated,
        candidate_records=generated,
        n_folds=3,
    )
    assert 0.0 <= audit["discriminator_cv_auc_mean"] <= 1.0


def test_zone_mix_stitches_two_real_docs_cleanly_when_available() -> None:
    real_path = Path(
        "d:/Projects/DocumentParsing/data/curated/mpci-bl-r33-paddle-centroids-v1/real-train.jsonl"
    )
    if not real_path.exists():
        real_path = Path(
            "/mnt/d/Projects/DocumentParsing/data/curated/mpci-bl-r33-paddle-centroids-v1/real-train.jsonl"
        )
    if not real_path.exists():
        return
    docs = []
    with real_path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 25:
                break
            docs.append(json.loads(line))

    cfg = ZoneMixConfig(seed=77)
    stitched = None
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            res = generate_zone_mix_sample(
                upper_donor=docs[i],
                lower_donor=docs[j],
                document_id=f"mix_{i}_{j}",
                config=cfg,
                ocr_noise_policy=PaddleOcrBoxNoisePolicy(seed=77),
                jitter_policy=PaddleLayoutJitterPolicy(seed=77),
            )
            if res is not None:
                stitched = res
                break
        if stitched is not None:
            break
    assert stitched is not None
    assert stitched["upperDonorId"] != stitched["lowerDonorId"]
    assert stitched["generator"] == "zone_mix_v2_3"


def test_zone_mix_v22_brand_detection_excludes_vessel_and_catches_urls() -> None:
    # Vessel "MAERSK HUACHO" on an EMU LINES form must NOT register MAERSK!
    brands = _detect_brands(
        "EMU LINES PVT LTD VESSEL: MAERSK HUACHO VOY 123W",
        exclude_vessel="MAERSK HUACHO",
    )
    assert brands == {"EMU_LINES"}
    # Domain URL `www.coscoshipping.eu` and `DIAMOND LINE` must register COSCO.
    assert "COSCO" in _detect_brands("DIAMOND LINE www.coscoshipping.eu")
    assert "VASCO_MARITIME" in _detect_brands("Signed on behalf of VASCO MARITIME PTE LTD")
    assert "EMIRATES_SHIPPING" in _detect_brands("EMIRATES SHIPPING LINE DMCEST")
    assert "SEA_LEAD" in _detect_brands("Sea Lead Shipping Pte. Ltd.")
    assert "GLOBELINK" in _detect_brands("GLOBELINK CONTAINER LINES LIMITED")
    assert _detect_brands("THE GREAT OCEAN LINE PTE LTD") == {"SCHENKER_GOL"}
    assert _detect_brands("SCHENKER ITALIANA S.P.A.") == {"SCHENKER_GOL"}


def test_zone_mix_v22_upper_cargo_residue_guard_is_fail_closed() -> None:
    target_a = _sample_target(with_containers=True, n_ctrs=1)
    clean_upper = [
        PaddleRegion(0, "SHIPPER: Deccan Export Works Ltd", (40.0, 60.0, 320.0, 80.0)),
        PaddleRegion(1, "PORT OF LOADING: Mundra", (40.0, 320.0, 260.0, 340.0)),
    ]
    assert not _upper_has_stale_cargo_residue(clean_upper, target_a)

    leaked_banner = [
        *clean_upper,
        PaddleRegion(2, "PARTICULARS FURNISHED BY SHIPPER", (40.0, 360.0, 420.0, 380.0)),
    ]
    assert _upper_has_stale_cargo_residue(leaked_banner, target_a)

    leaked_weight = [
        *clean_upper,
        PaddleRegion(2, "GROSS WEIGHT 14,500 KGS", (700.0, 360.0, 900.0, 380.0)),
    ]
    assert _upper_has_stale_cargo_residue(leaked_weight, target_a)


def test_zone_mix_v22_rewrites_rider_bl_exporter_country_and_cob_pol() -> None:
    page = PaddlePage(
        1,
        1000.0,
        1400.0,
        (
            PaddleRegion(0, "B/L:752970876", (700.0, 50.0, 850.0, 70.0)),
            PaddleRegion(1, "EXPORTER COUNTRY: EL SALVADOR", (300.0, 400.0, 560.0, 420.0)),
            PaddleRegion(2, "EXPORTER COUNTRY CODE: SV", (300.0, 425.0, 500.0, 445.0)),
            PaddleRegion(3, "CLEAN ON BOARD", (700.0, 600.0, 860.0, 620.0)),
            PaddleRegion(4, "BANJUL", (700.0, 640.0, 800.0, 660.0)),
            PaddleRegion(
                5,
                "VAT ID OF BONAIRE, SINT EUSTATIUS AND SABA CONSIGNEE. BQ 790726465",
                (300.0, 680.0, 720.0, 700.0),
            ),
        ),
    )
    rewritten = _rewrite_stale_literals(
        [page],
        replacements=[],
        host_bl="609872943",
        host_shipper_country="Cambodia",
        host_shipper_iso2="KH",
        host_consignee_country="Spain",
        host_consignee_iso2="ES",
        donor_pol="Banjul",
        host_pol="Chattogram",
        lower_place_of_issue="Dubai",
    )
    texts = [r.text for r in rewritten[0].regions]
    assert texts[0] == "B/L:609872943"
    assert texts[1] == "EXPORTER COUNTRY: CAMBODIA"
    assert texts[2] == "EXPORTER COUNTRY CODE: KH"
    assert texts[4] == "CHATTOGRAM"
    assert texts[5] == "VAT ID OF SPAIN CONSIGNEE. ES 790726465"
    # Proportional x2 tightening: 66 chars -> 40 chars should shrink width cleanly.
    orig_w = page.regions[5].box[2] - page.regions[5].box[0]
    new_w = rewritten[0].regions[5].box[2] - rewritten[0].regions[5].box[0]
    assert new_w < orig_w * 0.75
    assert _EGYPT_CORRIDOR_RE.search("ACID: 2432071307223563645") is not None
    assert _EGYPT_CORRIDOR_RE.search("ACID 7402262324412113214") is not None
    assert _EGYPT_CORRIDOR_RE.search("Acid Code: 3195401574825523030") is not None


def test_zone_mix_v22_catches_multiline_left_column_consignee_marks_leak() -> None:
    # Simulates Donor B's consignee name wrapped across 2 rows in Marks column,
    # interleaved by cargo description regions in row-major reading order.
    page = PaddlePage(
        0,
        1000.0,
        1400.0,
        (
            PaddleRegion(0, "Gulf Ember", (55.0, 680.0, 140.0, 700.0)),
            PaddleRegion(1, "STC: PHOSPHORUS TRIOXIDE", (350.0, 680.0, 560.0, 700.0)),
            PaddleRegion(2, "Trading Fze", (55.0, 705.0, 145.0, 725.0)),
        ),
    )
    donor_parties = {"consignee": {"name": "Gulf Ember Trading Fze"}}
    assert _lower_has_donor_party_leak([page], donor_parties)


def test_visualizer_renders_ocr_page_image_cleanly() -> None:
    bank = _mock_bank()
    rec = generate_parametric_sample(
        target=_sample_target(with_containers=True, n_ctrs=1),
        document_id="vis_smoke",
        boilerplate_bank=bank,
        config=ParametricBlueprintConfig(seed=42),
    )
    rec["seamAudit"] = {"seamYNorm": 0.40, "fontHeightRatio": 1.0, "marginScaleX": 1.0}
    img = render_page_image(rec, page_index=0, canvas_width=700, header_title="Smoke")
    assert img.width == 700
    assert img.height > 700


def test_pretrain_validation_gates_a_b_c_run_cleanly_in_pure_numpy() -> None:
    bank = _mock_bank()
    cfg = ParametricBlueprintConfig(seed=55)
    docs = [
        generate_parametric_sample(
            target=_sample_target(with_containers=(i % 2 == 0), n_ctrs=1),
            document_id=f"val_doc_{i}",
            boilerplate_bank=bank,
            config=cfg,
            archetype=ARCHETYPES[i % len(ARCHETYPES)],
        )
        for i in range(6)
    ]
    cov = compute_unseen_layout_coverage(
        unseen_records=docs[:2], base_records=docs[2:4], candidate_records=docs[4:]
    )
    assert cov["n_unseen"] == 2
    assert "base_plus_candidate" in cov

    forensic = run_forensic_purity_audit(docs, paired_descendants=[(docs[0], docs[1])])
    assert forensic["n_audited"] == 6
    assert forensic["violation_counts"]["grounding_failure"] == 0
    assert "descendant_variation_pct" in forensic

    tstr = run_tstr_unseen_transfer_benchmark(
        train_records=docs[:4], unseen_real_records=docs[4:], seed=42, epochs=4
    )
    assert 0.0 <= tstr["unseen_real_macro_f1_9roles"] <= 1.0
    assert len(tstr["per_role_f1"]) == 9


def test_quadrant_mix_stitches_three_real_docs_cleanly_when_available() -> None:
    real_path = Path(
        "d:/Projects/DocumentParsing/data/curated/mpci-bl-r33-paddle-centroids-v1/real-train.jsonl"
    )
    if not real_path.exists():
        real_path = Path(
            "/mnt/d/Projects/DocumentParsing/data/curated/mpci-bl-r33-paddle-centroids-v1/real-train.jsonl"
        )
    if not real_path.exists():
        return
    docs = []
    with real_path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 45:
                break
            docs.append(json.loads(line))

    cfg = QuadrantMixConfig(seed=88, enable_boutique_elastic=True)
    stitched = None
    for i in range(len(docs)):
        for j in range(len(docs)):
            if i == j:
                continue
            for k in range(len(docs)):
                if k in (i, j):
                    continue
                res = generate_quadrant_mix_sample(
                    left_route_donor=docs[i],
                    right_header_donor=docs[j],
                    lower_donor=docs[k],
                    document_id=f"qmix_{i}_{j}_{k}",
                    config=cfg,
                    jitter_policy=PaddleLayoutJitterPolicy(seed=88),
                )
                if res is not None:
                    stitched = res
                    break
            if stitched is not None:
                break
        if stitched is not None:
            break
    assert stitched is not None
    assert stitched["generator"] == "quadrant_mix_elastic_v1"
    assert (
        len(
            {stitched["leftRouteDonorId"], stitched["rightHeaderDonorId"], stitched["lowerDonorId"]}
        )
        == 3
    )


def test_hybrid_template_pool_preindexes_and_samples_controllably() -> None:
    real_path = Path(
        "d:/Projects/DocumentParsing/data/curated/mpci-bl-r33-paddle-centroids-v1/real-train.jsonl"
    )
    if not real_path.exists():
        real_path = Path(
            "/mnt/d/Projects/DocumentParsing/data/curated/mpci-bl-r33-paddle-centroids-v1/real-train.jsonl"
        )
    if not real_path.exists():
        return
    docs = []
    with real_path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 80:
                break
            docs.append(json.loads(line))

    pool = HybridTemplatePool.from_records(
        synthetic_by_template={},
        real_oneshot_records=docs,
    )
    summary = pool.summary()
    assert summary["real_oneshot_donors"] >= 20
    assert summary["preindexed_zone_mix_pairs"] >= 50

    zm_docs, zm_stats = pool.sample_batch(
        n_templates=5,
        mode="zone_mix",
        descendants_per_template=1,
        container_bucket_weights={"1_ctr": 1.0},
        seed=91,
    )
    assert len(zm_docs) == 5
    assert zm_stats["container_bucket_dist"] == {"1_ctr": 5}
    assert all(len(d["target"].get("containerInformation") or []) == 1 for d in zm_docs)

    qm_docs, qm_stats = pool.sample_batch(
        n_templates=3,
        mode="boutique_elastic",
        descendants_per_template=1,
        seed=92,
    )
    assert len(qm_docs) == 3
    assert qm_stats["templates_built"] == 3


def test_flow_v4_guards_catch_lower_route_leak_and_rewrite_p0_ports() -> None:
    """Page-0 lower-C duplicate route boxes, stale `AT: BUSAN`, and 5-field route rewrites."""

    from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion
    from document_ocr.synthesis.direct_layout.zone_mix import (
        _rewrite_stale_literals,
        has_lower_route_leak,
    )

    host_route = {
        "portOfLoading": {"name": "LIEPAJA"},
        "portOfDischarge": {"name": "TARTUS"},
        "placeOfReceipt": {"name": "RIGA"},
        "finalDestination": {"name": "DAMASCUS"},
    }
    donor_route = {
        "portOfLoading": {"name": "OLBIA"},
        "portOfDischarge": {"name": "BRIDGETOWN"},
        "placeOfReceipt": {"name": "CAGLIARI"},
        "finalDestination": {"name": "KINGSTON"},
    }
    # 1. Duplicate standalone `Port of Loading` label below seam_y (y_norm=0.45) -> REJECT!
    dup_hdr = [PaddleRegion(0, "Port of Loading", (100.0, 900.0, 260.0, 930.0))]
    assert has_lower_route_leak(
        dup_hdr, page_h=2000.0, donor_route=donor_route, host_route=host_route
    )

    # 2. Inline `AT: BUSAN, KOREA` contradicting Host A `LIEPAJA` -> REJECT!
    stale_at = [PaddleRegion(0, "AT: BUSAN, KOREA", (1200.0, 1100.0, 1450.0, 1130.0))]
    assert has_lower_route_leak(
        stale_at, page_h=2000.0, donor_route=donor_route, host_route=host_route
    )

    # 3. Legitimate Place of Issue in footer (y_norm=0.82) -> ALLOW!
    footer_poi = [PaddleRegion(0, "OLBIA", (500.0, 1640.0, 620.0, 1670.0))]
    assert not has_lower_route_leak(
        footer_poi,
        page_h=2000.0,
        donor_route=donor_route,
        host_route=host_route,
        lower_place_of_issue="OLBIA",
    )

    # 4. Page-0 non-footer `_rewrite_stale_literals` rewrites POD/POR/FD, keeps footer POI!
    pg0 = PaddlePage(
        0,
        1600.0,
        2000.0,
        (
            PaddleRegion(0, "DISCHARGE AT BRIDGETOWN", (100.0, 1000.0, 420.0, 1030.0)),
            PaddleRegion(1, "RECEIPT CAGLIARI", (100.0, 1060.0, 420.0, 1090.0)),
            PaddleRegion(2, "FINAL KINGSTON", (100.0, 1120.0, 420.0, 1150.0)),
            PaddleRegion(3, "OLBIA", (500.0, 1680.0, 620.0, 1710.0)),
        ),
    )
    rewritten = _rewrite_stale_literals(
        [pg0],
        replacements=[],
        donor_pol="OLBIA",
        host_pol="LIEPAJA",
        donor_pod="BRIDGETOWN",
        host_pod="TARTUS",
        donor_place_of_receipt="CAGLIARI",
        host_place_of_receipt="RIGA",
        donor_final_destination="KINGSTON",
        host_final_destination="DAMASCUS",
        lower_place_of_issue="OLBIA",
    )[0]
    texts = [r.text for r in rewritten.regions]
    assert texts[0] == "DISCHARGE AT TARTUS"
    assert texts[1] == "RECEIPT RIGA"
    assert texts[2] == "FINAL DAMASCUS"
    assert texts[3] == "OLBIA"  # Footer Place of Issue untouched!


def test_flow_v4_guards_catch_unanchored_da_carrier_leak_and_ungrounded_countries() -> None:
    """Verify DA header anchor, right-column carrier leak, and grounded-country guards."""

    from document_ocr.spatial_inputs.paddle import PaddleRegion
    from document_ocr.synthesis.direct_layout.zone_mix import (
        has_unanchored_optional_party,
        has_ungrounded_target_countries,
        has_unowned_right_column_address_leak,
    )

    da = {"name": "Compagnia Sicula Di Spedizioni", "country": "ITALY"}
    # Unanchored DA interleaved with route fields -> REJECT!
    unanchored = [
        PaddleRegion(0, "PLACE OF RECEIPT", (100.0, 400.0, 300.0, 420.0)),
        PaddleRegion(1, "Compagnia Sicula Di Spedizioni", (800.0, 400.0, 1100.0, 420.0)),
    ]
    assert has_unanchored_optional_party(unanchored, da, role="deliveryAgent")

    # Properly anchored DA -> ALLOW!
    anchored = [
        PaddleRegion(0, "For delivery of goods please apply to:", (800.0, 360.0, 1150.0, 385.0)),
        PaddleRegion(1, "Compagnia Sicula Di Spedizioni", (800.0, 400.0, 1100.0, 420.0)),
    ]
    assert not has_unanchored_optional_party(anchored, da, role="deliveryAgent")

    # Right-column stale carrier address (`JBahriLine | Riyadh`) not owned by opt_owners -> REJECT!
    right_leak = [
        PaddleRegion(0, "3074 Prince Muhammad Ibn Abdulaziz Rd", (900.0, 200.0, 1400.0, 225.0)),
        PaddleRegion(
            1, "Al Ulaya, Riyadh 12213 - 8022, Saudi Arabia", (900.0, 230.0, 1400.0, 255.0)
        ),
    ]
    assert has_unowned_right_column_address_leak(right_leak, {"deliveryAgent": None})
    # Owned delivery agent address in right column -> ALLOW!
    assert not has_unowned_right_column_address_leak(
        right_leak,
        {
            "deliveryAgent": {
                "name": "BAHRI AGENT",
                "addressLine": (
                    "3074 Prince Muhammad Ibn Abdulaziz Rd, "
                    "Al Ulaya, Riyadh 12213 - 8022, Saudi Arabia"
                ),
            }
        },
    )

    # Exotic ungrounded country behind `F.R.O.` / `S.B` -> REJECT!
    assert has_ungrounded_target_countries(
        "NORDSKIP MODULAR FABRIK 100 TORSHAVN F.R.O.",
        {"parties": {"shipper": {"name": "NORDSKIP", "country": "FAROE ISLANDS"}}},
    )
    # Maritime aliases (`ALEXANDRIA` -> `EGYPT`, `U.A.E.` -> `UNITED ARAB EMIRATES`) -> ALLOW!
    assert not has_ungrounded_target_countries(
        "CONSIGNEE CAIRO ALEXANDRIA PORT | SHIPPER DUBAI U.A.E.",
        {
            "parties": {
                "shipper": {"name": "A", "country": "UNITED ARAB EMIRATES"},
                "consignee": {"name": "B", "country": "EGYPT"},
            }
        },
    )

