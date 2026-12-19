"""Regression tests for R37 independent audit fixes across eval, RL, policy, and synthesis."""

from __future__ import annotations

import json
import re
import statistics

import pytest

from document_ocr.label_schemas.bill_of_lading_r35 import BillOfLadingR35DirectTarget
from document_ocr.labeling_agents.r35_validation_gold import build_r35_policy_prompt
from document_ocr.synthesis.direct_layout.html_realizer import (
    _COUNTRY_TAX_CAPTIONS,
    _ID_TYPE_CAPTIONS,
    _format_party_block,
    _format_pkg_surface,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from document_ocr.training.grpo_rewards import (
    _SINGLE_VALUED_CATEGORY_KINDS,
    _key_aligned_fact_accuracy,
)
from document_ocr.training.metrics import structured_metrics
from document_ocr.training.shared_projection import (
    assert_required_metrics_present,
    project_dict_to_shared_r34_r35_core,
    project_json_text_to_shared_r34_r35_core,
    score_shared_r34_r35_core,
)
from document_ocr.training.tasks import canonical_json, get_training_task


def _minimal_valid_r35_c0_doc() -> dict:
    return {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "TESTBL0001",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {
                "name": "ACME EXPORTS LTD",
                "addressLine": "1 PORT RD, SHANGHAI, CHINA",
                "country": "CHINA",
            },
            "consignee": {
                "name": "NILE TRADING LLC",
                "addressLine": "10 HARBOR ST, ALEXANDRIA, EGYPT",
                "country": "EGYPT",
            },
        },
        "transport": {
            "vesselName": "MV TEST STAR",
            "voyageNumber": "001E",
            "carrierName": "TEST LINE",
        },
        "route": {
            "portOfLoading": {"name": "SHANGHAI", "country": "CHINA"},
            "portOfDischarge": {"name": "ALEXANDRIA", "country": "EGYPT"},
        },
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL PUMPS",
                "numberAndTypeOfPackages": [{"packageQuantity": 10, "packageFamily": "CRATE"}],
                "grossWeight": {"value": 12000, "unit": "kilogram"},
            }
        ],
    }


def test_shared_projection_strips_r35_fields_even_on_schema_invalid_dict() -> None:
    """Prevents the historical pass4l fallback bug that left R35-only fields as FPs."""
    # Schema-invalid container ID (bad check digit) WITH R35-only fields attached
    pred_r35_invalid = {
        **_minimal_valid_r35_c0_doc(),
        "containerInformation": [
            {
                "equipmentIdentifier": "MSKU1234560",  # invalid ISO check digit
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "SL998877", "sealingParty": "SHIPPER"}],
            }
        ],
    }
    pred_r35_invalid["parties"]["shipper"]["partyIdentifiers"] = [
        {"identifierType": "TAX_REGISTRATION_NUMBER", "value": "27AAACA1234A1Z5"}
    ]
    pred_r35_invalid["goodsItemDetails"][0]["marksAndNumbers"] = ["N/M"]
    pred_r35_invalid["goodsItemDetails"][0]["handlingInstructions"] = ["KEEP DRY"]

    projected_text = project_json_text_to_shared_r34_r35_core(json.dumps(pred_r35_invalid))
    projected = json.loads(projected_text)
    assert "documentType" not in projected
    assert "carrierName" not in (projected.get("transport") or {})
    assert "partyIdentifiers" not in projected["parties"]["shipper"]
    assert "marksAndNumbers" not in projected["goodsItemDetails"][0]
    assert "handlingInstructions" not in projected["goodsItemDetails"][0]
    assert projected["containerInformation"][0]["sealNumbers"] == ["SL998877"]
    assert "seals" not in projected["containerInformation"][0]
    assert projected["goodsItemDetails"][0]["numberAndTypeOfPackages"] == [{"packageQuantity": 10}]

    # Unparseable JSON remains unparseable
    bad_json = '{"billOfLadingNumber": "ABC'
    assert project_json_text_to_shared_r34_r35_core(bad_json) == bad_json


def test_shared_projection_symmetric_r34_vs_r35_packages() -> None:
    """R34 typeCategory and R35 3-axis packages project identically onto shared core."""
    r34_doc = {
        "billOfLadingNumber": "BL123",
        "negotiability": "non_negotiable",
        "goodsItemDetails": [
            {
                "description": "STEEL COILS",
                "numberAndTypeOfPackages": [{"packageQuantity": 24, "typeCategory": "COIL"}],
            }
        ],
    }
    r35_doc = {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "BL123",
        "negotiability": "non_negotiable",
        "goodsItemDetails": [
            {
                "description": "STEEL COILS",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 24, "packageFamily": "COIL", "packageMaterial": "STEEL"}
                ],
                "marksAndNumbers": ["LOT-1"],
            }
        ],
    }
    assert project_dict_to_shared_r34_r35_core(r34_doc) == project_dict_to_shared_r34_r35_core(
        r35_doc
    )
    m, _ = score_shared_r34_r35_core([json.dumps(r35_doc)], [json.dumps(r34_doc)])
    assert m["field_value_f1"] == 1.0
    assert m["extraction_supported_composite_f1"] == 1.0


def test_metrics_c0_support_aware_composite_avoids_06667_oracle_cap() -> None:
    """Oracle on c0 slice scores 1.0 on support-aware composite while penalizing FPs."""
    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    c0_gold = canonical_json(r35_task.canonicalize(_minimal_valid_r35_c0_doc()))

    # Perfect oracle prediction on c0-only slice
    m_oracle, _ = structured_metrics([c0_gold], [c0_gold], r35_task, case_sensitive=False)
    assert_required_metrics_present(m_oracle)
    assert m_oracle["cargo_relation_reference_facts"] == 0.0
    assert m_oracle["cargo_relation_predicted_facts"] == 0.0
    assert m_oracle["cargo_relation_fp_docs_fraction"] == 0.0
    assert m_oracle["extraction_composite_f1"] == pytest.approx(2.0 / 3.0)
    assert m_oracle["extraction_supported_composite_f1"] == pytest.approx(1.0)

    # Hallucinating a container on c0-only slice MUST still be penalized
    c0_halluc = _minimal_valid_r35_c0_doc()
    c0_halluc["containerInformation"] = [{"equipmentIdentifier": "MSKU9070323"}]
    c0_halluc["goodsItemDetails"][0]["splitGoodsPlacement"] = [
        {"equipmentIdentifier": "MSKU9070323"}
    ]
    m_fp, _ = structured_metrics(
        [canonical_json(c0_halluc)], [c0_gold], r35_task, case_sensitive=False
    )
    assert m_fp["cargo_relation_fp_docs_fraction"] == 1.0
    assert m_fp["extraction_supported_composite_f1"] < 0.70

    with pytest.raises(KeyError):
        assert_required_metrics_present({"field_value_f1": 1.0})


def test_grpo_rewards_single_valued_r35_categories_no_omission_bias() -> None:
    """Wrong single-valued R35 category counts as 1 error (equal to omission)."""
    for kind in ("document_type", "sealing_party", "package_family", "package_material"):
        assert kind in _SINGLE_VALUED_CATEGORY_KINDS
    assert "party_identifier_type" not in _SINGLE_VALUED_CATEGORY_KINDS
    assert "package_qualifier" not in _SINGLE_VALUED_CATEGORY_KINDS

    ref = frozenset(
        {
            ("document_type", "BILL_OF_LADING"),
            ("sealing_party", "MSKU9070323", "SL123", "SHIPPER"),
            ("package_family", "0", "0", "BAG"),
        }
    )
    pred_wrong_sp = frozenset(
        {
            ("document_type", "BILL_OF_LADING"),
            ("sealing_party", "MSKU9070323", "SL123", "CARRIER"),
            ("package_family", "0", "0", "BAG"),
        }
    )
    pred_omit_sp = frozenset(
        {
            ("document_type", "BILL_OF_LADING"),
            ("package_family", "0", "0", "BAG"),
        }
    )
    acc_wrong = _key_aligned_fact_accuracy(
        pred_wrong_sp, ref, single_valued_kinds=_SINGLE_VALUED_CATEGORY_KINDS
    )
    acc_omit = _key_aligned_fact_accuracy(
        pred_omit_sp, ref, single_valued_kinds=_SINGLE_VALUED_CATEGORY_KINDS
    )
    assert acc_wrong == pytest.approx(acc_omit) == pytest.approx(2.0 / 3.0)

    # Multi-valued party_identifier_type (dual PAN + IEC on same value) retains both facts
    ref_pid = frozenset(
        {
            (
                "party_identifier_type",
                "shipper",
                "APHPG9592H",
                "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
            ),
            ("party_identifier_type", "shipper", "APHPG9592H", "TAX_IDENTIFICATION_NUMBER"),
        }
    )
    assert (
        _key_aligned_fact_accuracy(
            ref_pid, ref_pid, single_valued_kinds=_SINGLE_VALUED_CATEGORY_KINDS
        )
        == 1.0
    )


def test_policy_alignment_gstin_and_cr_no() -> None:
    """GSTIN -> TAX_REGISTRATION_NUMBER and CR NO. -> COMMERCIAL_REGISTRATION_NUMBER everywhere."""
    assert "GSTIN" in _COUNTRY_TAX_CAPTIONS[("INDIA", "TAX_REGISTRATION_NUMBER")]
    assert "GSTIN" not in _COUNTRY_TAX_CAPTIONS[("INDIA", "VALUE_ADDED_TAX_NUMBER")]
    assert "GSTIN" not in _COUNTRY_TAX_CAPTIONS[("INDIA", "TAX_IDENTIFICATION_NUMBER")]
    assert "CR NO." not in _ID_TYPE_CAPTIONS["OTHER_PARTY_IDENTIFIER"]
    assert "CR NO." in _ID_TYPE_CAPTIONS["COMMERCIAL_REGISTRATION_NUMBER"]
    assert "India `GST` / `GSTIN` ->\n      `TAX_REGISTRATION_NUMBER`" in build_r35_policy_prompt()


def test_decoupled_r35_sampler_eliminates_structural_zeroes_and_contradictions() -> None:
    """Verify 320 sampled scenarios pass R35 schema and eliminate all audited structural zeroes."""
    rows_only = 0
    nested_diff = 0
    multi_fam_sum_bad = 0
    mixed_sz_tp = 0
    lead0_serials = 0
    total_ctrs = 0
    roles_3plus_ids = 0
    spread_multi_ids = 0
    c0_total = 0
    c0_short = 0
    c0_gt28t = 0
    ge3_pos = 0
    ge3_div3 = 0
    two_pos = 0
    two_even = 0
    ge5_kg_per_ctr: list[float] = []
    rep_cd_tot = 0
    rep_cd_eq = 0
    omit_gw = 0
    omit_bl = 0
    omit_vsl = 0
    omit_pod = 0
    omit_desc = 0
    omit_pkg_fam = 0
    omit_non_shipper_addr = 0
    short_alnum_marks = 0
    gstin_bad = 0

    for idx in range(320):
        _, sc, _ = sample_r35_document_spec(seed=500000 + idx)
        tgt = sc["target"]
        opts = sc["render_options"]

        # Every generated target MUST validate strictly against R35 Pydantic wire schema!
        BillOfLadingR35DirectTarget.model_validate_json(json.dumps(tgt))

        if not tgt.get("billOfLadingNumber"):
            omit_bl += 1
        if not (tgt.get("transport") or {}).get("vesselName"):
            omit_vsl += 1
        if not ((tgt.get("route") or {}).get("portOfDischarge") or {}).get("name"):
            omit_pod += 1

        ctrs = tgt.get("containerInformation") or []
        total_ctrs += len(ctrs)
        sz_tps = {
            (c.get("sizeCategory"), c.get("typeCategory"))
            for c in ctrs
            if c.get("sizeCategory") or c.get("typeCategory")
        }
        if len(sz_tps) >= 2:
            mixed_sz_tp += 1
        for c in ctrs:
            if str(c["equipmentIdentifier"])[4] == "0":
                lead0_serials += 1

        g0 = tgt["goodsItemDetails"][0]
        if not g0.get("description"):
            omit_desc += 1
        if not g0.get("grossWeight"):
            omit_gw += 1
        pkgs = g0.get("numberAndTypeOfPackages") or []
        if pkgs and pkgs[0].get("packageFamily") is None:
            omit_pkg_fam += 1
        sgp = g0.get("splitGoodsPlacement") or []
        p_qtys = [p["packageQuantity"] for p in pkgs if isinstance(p.get("packageQuantity"), int)]
        s_qtys = [s["packageQuantity"] for s in sgp if isinstance(s.get("packageQuantity"), int)]
        sp, ss = sum(p_qtys), sum(s_qtys)

        if not ctrs:
            c0_total += 1
            if opts.get("c0_short_non_roro"):
                c0_short += 1
            gw = g0.get("grossWeight")
            if gw:
                kg = float(gw["value"]) * (
                    1000.0
                    if gw["unit"] == "metric_tonne"
                    else (0.453592 if gw["unit"] == "pound" else 1.0)
                )
                if kg > 28000.0:
                    c0_gt28t += 1
        else:
            if sp == 0 and ss > 0:
                rows_only += 1
            elif sp > 0 and ss > 0 and sp != ss and any(q == ss for q in p_qtys):
                nested_diff += 1
            fams = {
                p.get("packageFamily")
                for p in pkgs
                if isinstance(p.get("packageQuantity"), int) and p.get("packageFamily")
            }
            if len(p_qtys) >= 2 and len(fams) >= 2 and ss > 0 and sp == ss:
                multi_fam_sum_bad += 1
            if len(ctrs) >= 3 and sp > 0:
                ge3_pos += 1
                if sp % 3 == 0:
                    ge3_div3 += 1
            if len(ctrs) == 2 and sp > 0:
                two_pos += 1
                if sp % 2 == 0:
                    two_even += 1
            if len(ctrs) >= 5 and g0.get("grossWeight"):
                gw = g0["grossWeight"]
                kg = float(gw["value"]) * (
                    1000.0
                    if gw["unit"] == "metric_tonne"
                    else (0.453592 if gw["unit"] == "pound" else 1.0)
                )
                ge5_kg_per_ctr.append(kg / len(ctrs))

        for mk in g0.get("marksAndNumbers") or []:
            if (
                isinstance(mk, str)
                and any(ch.isdigit() for ch in mk)
                and not any(ch.isspace() for ch in mk.strip())
            ):
                short_alnum_marks += 1

        pts = tgt.get("parties") or {}
        mentions = opts.get("party_id_mentions") or {}
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent"):
            po = pts.get(role)
            if isinstance(po, dict):
                if role != "shipper" and po.get("name") and not po.get("addressLine"):
                    omit_non_shipper_addr += 1
                pids = po.get("partyIdentifiers") or []
                if len(pids) >= 3:
                    roles_3plus_ids += 1
                if len(pids) >= 2 and len(set(mentions.get(role) or [])) >= 2:
                    spread_multi_ids += 1
                for pid in pids:
                    if (
                        re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z]1Z\d", str(pid["value"]).upper())
                        and pid["identifierType"] != "TAX_REGISTRATION_NUMBER"
                    ):
                        gstin_bad += 1
        nps = pts.get("notifyParties") or []
        if nps and isinstance(nps[0], dict) and not nps[0].get("sameAs"):
            if nps[0].get("name") and not nps[0].get("addressLine"):
                omit_non_shipper_addr += 1
            if len(nps[0].get("partyIdentifiers") or []) >= 3:
                roles_3plus_ids += 1
            cng = pts.get("consignee")
            if (
                isinstance(cng, dict)
                and cng.get("name") == nps[0].get("name")
                and (cng.get("contactDetails") or nps[0].get("contactDetails"))
            ):
                rep_cd_tot += 1
                if cng.get("contactDetails") == nps[0].get("contactDetails"):
                    rep_cd_eq += 1

    assert multi_fam_sum_bad == 0
    assert gstin_bad == 0
    assert rows_only >= 5
    assert nested_diff >= 8
    assert mixed_sz_tp >= 5
    assert lead0_serials >= 20
    assert roles_3plus_ids >= 5
    assert spread_multi_ids >= 10
    assert c0_short >= 5
    assert c0_gt28t >= 5
    assert omit_gw >= 4
    assert omit_non_shipper_addr >= 3
    assert omit_pkg_fam >= 2
    assert (omit_bl + omit_vsl + omit_pod + omit_desc + omit_pkg_fam) >= 5
    assert short_alnum_marks >= 10
    assert rep_cd_tot >= 10 and (rep_cd_eq / rep_cd_tot) >= 0.70
    assert ge3_pos >= 15 and (ge3_div3 / ge3_pos) < 0.55
    assert two_pos >= 5 and (two_even / two_pos) < 0.80
    assert ge5_kg_per_ctr and statistics.median(ge5_kg_per_ctr) >= 12000.0


def test_realizer_whitespace_boundary_and_bare_pkg_surface() -> None:
    """Whitespace-only name/addr boundary and bare numeric package surface render cleanly."""
    import random

    # Bare numeric package (omitted packageFamily) prints bare digits, NOT "250 PACKAGES"
    short_s, verb_s = _format_pkg_surface({"packageQuantity": 250}, random.Random(7))
    assert short_s == "250" and verb_s == "250"

    # Glued name+address produces whitespace-only transitions (not 100% comma-space)
    ws_hits = 0
    party = {
        "name": "NILE MARITIME TRADING LLC",
        "addressLine": "14 EL HORREYA ROAD, ALEXANDRIA, EGYPT",
        "country": "EGYPT",
    }
    for s in range(40):
        lines = _format_party_block(
            party, render_ids_in_box=False, rng=random.Random(s), glued_name_addr=True
        )
        if any("TRADING LLC 14 EL" in ln for ln in lines):
            ws_hits += 1
    assert ws_hits >= 15

    # Indian GSTIN must get GSTIN/GST/TAX REG captions even when country is omitted
    from document_ocr.synthesis.direct_layout.html_realizer import _format_party_id_line

    gst_pid = {"identifierType": "TAX_REGISTRATION_NUMBER", "value": "27AABCU9603R1ZM"}
    gst_lines = [
        _format_party_id_line(gst_pid, "", "SHIPPER'S", random.Random(s), role_key="shipper")
        for s in range(30)
    ]
    assert all("TRN" not in ln for ln in gst_lines), gst_lines
    assert any("GSTIN" in ln or "GST NO." in ln for ln in gst_lines), gst_lines


def test_six_centralized_v3plus_synthesis_fixes() -> None:
    """Verify all 6 causal synthesis upgrades across 300 deterministic seeds."""
    import random

    from document_ocr.synthesis.direct_layout.blueprint import verify_target_grounding
    from document_ocr.synthesis.direct_layout.html_realizer import (
        _format_seal_html,
        _format_second_seal_subline,
    )
    from document_ocr.synthesis.direct_layout.open_vocab_entities import synth_phone_number
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec

    c0_total = 0
    c0_iso_dist = 0
    bank_cargo_ntf = 0
    rep_cd_tot = 0
    rep_cd_asym = 0
    web_only_cd = 0
    cname_only_cd = 0
    payplace_only_frt = 0
    addr_only_agent = 0
    uuid_or_short_pids = 0
    interleave_subrow = 0

    for seed in range(60000, 60300):
        _, sc, _ = sample_r35_document_spec(seed=seed)
        tgt = sc["target"]
        opts = sc["render_options"]
        ctrs = tgt.get("containerInformation") or []
        if not ctrs:
            c0_total += 1
            if opts.get("c0_iso_ref_distractor"):
                c0_iso_dist += 1
        if opts.get("interleave_seal_subrow"):
            interleave_subrow += 1
        frt = tgt.get("freight") or {}
        if frt and "paymentArrangement" not in frt and "paymentPlace" in frt:
            payplace_only_frt += 1

        pts = tgt.get("parties") or {}
        cng = pts.get("consignee")
        nps = pts.get("notifyParties") or []
        np0 = nps[0] if nps and isinstance(nps[0], dict) else None
        mentions = opts.get("party_id_mentions") or {}
        if (
            (cng is None or "BANK" in str((cng or {}).get("name") or "").upper())
            and isinstance(np0, dict)
            and np0.get("partyIdentifiers")
            and "CARGO_BODY" in (mentions.get("notifyParties") or [])
        ):
            bank_cargo_ntf += 1
        if (
            isinstance(cng, dict)
            and isinstance(np0, dict)
            and not np0.get("sameAs")
            and cng.get("name") == np0.get("name")
            and (cng.get("contactDetails") or np0.get("contactDetails"))
        ):
            rep_cd_tot += 1
            if cng.get("contactDetails") and not np0.get("contactDetails"):
                rep_cd_asym += 1

        for role in ("shipper", "consignee", "deliveryAgent", "forwardingAgent"):
            po = pts.get(role)
            if not isinstance(po, dict):
                continue
            if (
                role in ("deliveryAgent", "forwardingAgent")
                and not po.get("name")
                and po.get("addressLine")
            ):
                addr_only_agent += 1
            cd = po.get("contactDetails") or {}
            if list(cd.keys()) == ["websiteUrls"]:
                web_only_cd += 1
            if list(cd.keys()) == ["contactName"]:
                cname_only_cd += 1
            for pid in po.get("partyIdentifiers") or []:
                v = str(pid["value"])
                if (len(v) == 36 and v.count("-") == 4) or (len(v) <= 6 and v.isdigit()):
                    uuid_or_short_pids += 1

    assert c0_total >= 15 and c0_iso_dist >= 3
    assert bank_cargo_ntf >= 4
    assert rep_cd_tot >= 15 and rep_cd_asym >= 2
    assert web_only_cd >= 3 and cname_only_cd >= 3
    assert payplace_only_frt >= 3 and addr_only_agent >= 2
    assert uuid_or_short_pids >= 4 and interleave_subrow >= 15

    # Bare unlabeled seals ~60% & separate-line 2nd seal formatter
    bare_cnt = sum(
        1
        for s in range(100)
        if "SEAL" not in _format_seal_html({"sealNumber": "M5137473"}, random.Random(s)).upper()
        and "S.NO" not in _format_seal_html({"sealNumber": "M5137473"}, random.Random(s)).upper()
        and "SL:" not in _format_seal_html({"sealNumber": "M5137473"}, random.Random(s)).upper()
    )
    assert 40 <= bare_cnt <= 80, bare_cnt
    sub_ln = _format_second_seal_subline(
        {"sealNumber": "465492", "sealingParty": "CUSTOMS"}, random.Random(3)
    )
    assert "465492" in sub_ln

    # Phones: >=3 hyphens must be rare (<6%)
    hy3 = sum(1 for s in range(300) if synth_phone_number("AE", random.Random(s)).count("-") >= 3)
    assert hy3 / 300.0 < 0.06, hy3

    # Column-wrap-aware verify_target_grounding passes wrapped multi-column shipper name
    wrapped_pages = [
        {
            "width": 1000.0,
            "height": 1400.0,
            "regions": [
                {"box": [40, 80, 420, 100], "text": "HASHIMI & BIANCHI BUILDING MATERIALS CO.,"},
                {"box": [560, 80, 920, 100], "text": "B/L NO. ABC123456"},
                {"box": [40, 105, 160, 125], "text": "LTD."},
            ],
        }
    ]
    missing = verify_target_grounding(
        "HASHIMI & BIANCHI BUILDING MATERIALS CO.,\nB/L NO. ABC123456\nLTD.",
        {
            "billOfLadingNumber": "ABC123456",
            "parties": {"shipper": {"name": "HASHIMI & BIANCHI BUILDING MATERIALS CO., LTD."}},
        },
        pages=wrapped_pages,
    )
    assert missing == [], missing


def test_post_ocr_align_glued_tokens_no_phone_bleed() -> None:
    """When OCR glues slash-separated tokens (`ST./BLDG.6/3RD`), post_ocr_align must match
    the exact shorter-token span and NEVER bleed into a trailing `Ph:` contact line."""
    from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion
    from document_ocr.synthesis.direct_layout.post_ocr_align import align_r35_target_to_ocr

    pages = [
        PaddlePage(
            index=0,
            width=1000.0,
            height=1400.0,
            regions=(
                PaddleRegion(
                    index=0, box=(40.0, 900.0, 420.0, 920.0), text="554 EL GEISH ST./BLDG.6/3RD"
                ),
                PaddleRegion(
                    index=1, box=(40.0, 924.0, 420.0, 944.0), text="FLOOR, AL MAHALLAH AL KUBRA,"
                ),
                PaddleRegion(
                    index=2, box=(40.0, 948.0, 420.0, 968.0), text="GHARBIA, EGYPT P.O. BOX 31064"
                ),
                PaddleRegion(
                    index=3, box=(40.0, 972.0, 420.0, 992.0), text="Ph: +20 (0) 34 7178-7066"
                ),
            ),
        )
    ]
    target = {
        "parties": {
            "deliveryAgent": {
                "name": "ELMASRY PORT SERVICES",
                "addressLine": (
                    "554 EL GEISH ST. / BLDG. 6 / 3RD FLOOR, AL MAHALLAH AL KUBRA, "
                    "GHARBIA, EGYPT P.O. BOX 31064"
                ),
            }
        }
    }
    aligned, _ = align_r35_target_to_ocr(target, pages)
    addr = aligned["parties"]["deliveryAgent"]["addressLine"]
    assert "Ph:" not in addr
    assert addr.endswith("P.O. BOX 31064")
    assert "ST./BLDG.6/3RD" in addr
