"""Regression tests for R37 independent audit fixes across eval, RL, policy, and synthesis."""

from __future__ import annotations

import copy
import json
import random
import re
import statistics
from pathlib import Path

import pytest
from test_html_realizer import _sample_blueprint
from test_large_carrier_profiles import _dummy_pool_entries

from document_ocr.label_schemas.bill_of_lading_r35 import BillOfLadingR35DirectTarget
from document_ocr.labeling_agents.r35_validation_gold import (
    build_r35_policy_prompt,
    run_r35_deterministic_gate,
)
from document_ocr.synthesis.country_presentations import DEFAULT_MANIFEST_SHA256
from document_ocr.synthesis.country_presentations import Registry as CountryRegistry
from document_ocr.synthesis.direct_layout.engines import load_jinja_template_pool
from document_ocr.synthesis.direct_layout.engines.large_carrier_profiles import (
    sample_large_carrier_document_spec,
)
from document_ocr.synthesis.direct_layout.html_realizer import (
    _COUNTRY_TAX_CAPTIONS,
    _ID_TYPE_CAPTIONS,
    _fit_font_pt,
    _format_party_block,
    _format_pkg_surface,
    compile_flow_document_to_html,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroZoneBox
from document_ocr.synthesis.direct_layout.open_vocab_entities import sample_carrier_hq_distractor
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from document_ocr.synthesis.evidence.plausibility import authored_constraint_findings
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

    for seed in range(60000, 60600):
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


def test_party_id_calibration_no_non_eg_9d_shipper_tin_and_monotonic_order() -> None:
    """Verify Dec 18-20 party-ID, Bank+ACID, contact, DA sparsity, and missing-gross row fixes."""
    loc_rank = {"PARTY_BOX": 0, "BOTH": 1, "CARGO_BODY": 2, "RIDER_PAGE": 3}
    id_roles = 0
    multi_roles = 0
    triple_roles = 0
    non_eg_multi_shipper_9d_tin = 0
    order_inversions = 0
    narrow_bank_acid_tin = 0
    orphan_notify_country = 0
    notify_only_contacts = 0
    da_total = 0
    da_sparse = 0
    missing_gross_with_rows = 0

    for idx in range(400):
        _, sc, _ = sample_r35_document_spec(seed=880000 + idx * 13)
        tgt = sc["target"]
        opts = sc["render_options"]
        pts = tgt.get("parties") or {}
        mentions = opts.get("party_id_mentions") or {}

        # Physical / authored constraints must be 100% clean on fresh sampler output
        findings = authored_constraint_findings(tgt, opts)
        assert findings == (), (idx, findings)

        g0 = (tgt.get("goodsItemDetails") or [{}])[0]
        if (
            len(tgt.get("containerInformation") or []) >= 2
            and "grossWeight" not in g0
            and opts.get("per_ctr_measures")
        ):
            missing_gross_with_rows += 1

        if isinstance(pts.get("deliveryAgent"), dict):
            da_total += 1
            da = pts["deliveryAgent"]
            if not da.get("name") or not da.get("addressLine"):
                da_sparse += 1

        cng = pts.get("consignee")
        nps = pts.get("notifyParties") or []
        np0 = nps[0] if (nps and isinstance(nps[0], dict) and not nps[0].get("sameAs")) else None
        if isinstance(cng, dict) and np0 is not None:
            if cng.get("name") == np0.get("name"):
                if not cng.get("addressLine") and not cng.get("country") and np0.get("country"):
                    orphan_notify_country += 1
                if not cng.get("contactDetails") and np0.get("contactDetails"):
                    notify_only_contacts += 1
            if "BANK" in str(cng.get("name") or "").upper() and opts.get("acid_distractor"):
                np_pids = np0.get("partyIdentifiers") or []
                np_locs = mentions.get("notifyParties") or []
                if any(
                    pid.get("identifierType") == "TAX_IDENTIFICATION_NUMBER"
                    and len(re.sub(r"\D+", "", str(pid.get("value") or ""))) == 9
                    for pid in np_pids
                ) and "CARGO_BODY" in np_locs:
                    narrow_bank_acid_tin += 1

        role_objs: list[tuple[str, str, dict]] = []
        for rk in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            if isinstance(pts.get(rk), dict):
                role_objs.append((rk, rk, pts[rk]))
        if np0 is not None:
            role_objs.append(("notify", "notifyParties", np0))

        for rk, m_key, obj in role_objs:
            pids = obj.get("partyIdentifiers") or []
            if not pids:
                continue
            id_roles += 1
            if len(pids) >= 2:
                multi_roles += 1
                if len(pids) >= 3:
                    triple_roles += 1
                locs = mentions.get(m_key) or []
                if len(locs) == len(pids):
                    ranks = [loc_rank[str(loc)] for loc in locs]
                    if ranks != sorted(ranks):
                        order_inversions += 1
                if rk == "shipper" and str(obj.get("country") or "").upper() != "EGYPT":
                    for pid in pids:
                        val = str(pid.get("value") or "")
                        if (
                            pid.get("identifierType") == "TAX_IDENTIFICATION_NUMBER"
                            and val.isdigit()
                            and len(val) == 9
                        ):
                            non_eg_multi_shipper_9d_tin += 1

    assert non_eg_multi_shipper_9d_tin == 0
    assert order_inversions == 0
    assert orphan_notify_country == 0
    assert narrow_bank_acid_tin >= 1
    assert notify_only_contacts >= 2
    assert missing_gross_with_rows >= 2
    multi_rate = multi_roles / max(1, id_roles)
    assert 0.08 <= multi_rate <= 0.20, f"multi_rate={multi_rate:.3f} ({multi_roles}/{id_roles})"
    assert (triple_roles / max(1, id_roles)) <= 0.04, (triple_roles, id_roles)
    assert (da_sparse / max(1, da_total)) <= 0.05, (da_sparse, da_total)


def test_large_carrier_preserves_omitted_bl_and_leading_zero_serials() -> None:
    """Large-carrier profile must preserve omitted B/L numbers and allow 0-leading serials."""
    pool_entries = _dummy_pool_entries()
    lead0_found = 0
    omitted_bl_preserved = 0
    for seed in range(10000, 10250):
        _, base_sc, _ = sample_r35_document_spec(seed=seed)
        base_has_bl = bool(base_sc["target"].get("billOfLadingNumber"))
        _, lc_sc, _ = sample_large_carrier_document_spec(
            seed=seed,
            pool_entries=pool_entries,
            brand_swap_prob=0.0,
        )
        if not base_has_bl:
            assert "billOfLadingNumber" not in lc_sc["target"], f"Seed {seed} invented omitted B/L"
            omitted_bl_preserved += 1
        for ctr in lc_sc["target"].get("containerInformation") or []:
            if str(ctr["equipmentIdentifier"])[4] == "0":
                lead0_found += 1

    assert omitted_bl_preserved >= 1
    assert lead0_found >= 10


def test_page0_reefer_temp_nested_containment_font_floor_and_hq_phone() -> None:
    """Verify Page-0 reefer temp, nested containment, >=5.2pt floor, and HQ phone diversity."""
    # 1. Font floor must never drop below 5.2pt
    tiny_box = MacroZoneBox(present=True, x1=0.05, y1=0.05, x2=0.35, y2=0.10)
    pt, _ = _fit_font_pt(
        tiny_box,
        ["LONG LINE " * 8] * 8,
        page_w_mm=210.0,
        page_h_mm=297.0,
        has_caption=True,
        max_pt=8.0,
    )
    assert pt >= 5.2, pt

    # 2. Carrier HQ distractor must use varied national phone formats, NOT 100% +dd-dd-ddd-dddd
    tell_re = re.compile(r"\+\d{2}-\d{2}-\d{3}-\d{4}")
    phone_re = re.compile(r"(?:Tel:|Customer Care:)([^|]+)")
    carrier = {"name": "MERIDIAN LINE", "hq_city": "ROTTERDAM", "hq_country": "NETHERLANDS"}
    tel_count = 0
    tell_hits = 0
    non_hyphen_formats = 0
    for s in range(120):
        line = sample_carrier_hq_distractor(carrier, random.Random(s))
        m_tel = phone_re.search(line)
        if m_tel:
            tel_count += 1
            tel_s = m_tel.group(1).strip()
            if tell_re.fullmatch(tel_s):
                tell_hits += 1
            if " " in tel_s or "(" in tel_s or "." in tel_s:
                non_hyphen_formats += 1
    assert tel_count >= 50
    assert (tell_hits / tel_count) < 0.35, (tell_hits, tel_count)
    assert non_hyphen_formats >= int(0.40 * tel_count), (non_hyphen_formats, tel_count)

    # 3. Page-0 reefer SET TEMP & VGM survive across staggered_float and need_ctrs_in_desc paths
    bp = _sample_blueprint()
    reefer_checked = 0
    nested_checked = 0
    for s in range(910000, 910500):
        _, sc, _ = sample_r35_document_spec(seed=s)
        tgt = sc["target"]
        opts = sc["render_options"]
        ctrs = tgt.get("containerInformation") or []
        if any(c.get("temperatureSetpoint") for c in ctrs):
            opts["structural_engine"] = "flow_boxed_liner"
            opts["bottom_alloc_strip"] = True
            opts["slash_ctr_rows"] = False
            html_out, _ = compile_flow_document_to_html(bp, [], sc, seed=s + 1)
            assert "SET TEMP:" in html_out, f"Missing Page-0 SET TEMP on seed {s}"
            reefer_checked += 1
        if opts.get("cargo_qty_mode") == "nested_different":
            opts["structural_engine"] = "flow_boxed_liner"
            html_out, _ = compile_flow_document_to_html(bp, [], sc, seed=s + 2)
            g0 = tgt["goodsItemDetails"][0]
            pkgs = g0.get("numberAndTypeOfPackages") or []
            if len(pkgs) == 2 and all(p.get("packageQuantity") is not None for p in pkgs):
                q0, q1 = pkgs[0]["packageQuantity"], pkgs[1]["packageQuantity"]
                assert f"{q0} " not in html_out or f" + {q1}" not in html_out
                nested_checked += 1
        if reefer_checked >= 8 and nested_checked >= 8:
            break
    assert reefer_checked >= 5
    assert nested_checked >= 5


def test_gold_gate_bank_id_scoping_and_shared_projection_id_only_party() -> None:
    """Gold gate flags importer TIN on Bank consignee; shared projection drops empty {}."""
    repo_root = Path(__file__).resolve().parents[1]
    country_reg = CountryRegistry.load(repo_root, expected_sha256=DEFAULT_MANIFEST_SHA256)
    ocr = (
        "CONSIGNEE: COMMERCIAL INTERNATIONAL BANK EGYPT\n"
        "NOTIFY PARTY: NILE IMPORTS LLC, ALEXANDRIA, EGYPT\n"
        "IMPORTER TAX ID: 204889123\n"
        "BILL OF LADING NO: TESTBL0001\n"
    )
    bad_target = _minimal_valid_r35_c0_doc()
    bad_target["parties"]["consignee"] = {
        "name": "COMMERCIAL INTERNATIONAL BANK EGYPT",
        "partyIdentifiers": [
            {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "204889123"}
        ],
    }
    bad_target["parties"]["notifyParties"] = [
        {
            "sameAs": None,
            "name": "NILE IMPORTS LLC",
            "addressLine": "ALEXANDRIA, EGYPT",
            "country": "EGYPT",
        }
    ]
    _, bad_findings = run_r35_deterministic_gate(
        bad_target, ocr, country_registry=country_reg
    )
    assert any(
        f.code == "importer_tax_id_on_bank_consignee" for f in bad_findings
    ), bad_findings

    good_target = _minimal_valid_r35_c0_doc()
    good_target["parties"]["consignee"] = {"name": "COMMERCIAL INTERNATIONAL BANK EGYPT"}
    good_target["parties"]["notifyParties"] = [
        {
            "sameAs": None,
            "name": "NILE IMPORTS LLC",
            "addressLine": "ALEXANDRIA, EGYPT",
            "country": "EGYPT",
            "partyIdentifiers": [
                {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "204889123"}
            ],
        }
    ]
    _, good_findings = run_r35_deterministic_gate(
        good_target, ocr, country_registry=country_reg
    )
    assert not any(
        f.code in ("importer_tax_id_on_bank_consignee", "unattached_importer_tax_id")
        for f in good_findings
    ), good_findings

    # ID-only party must not leave empty {} after stripping partyIdentifiers in shared projection
    id_only_doc = _minimal_valid_r35_c0_doc()
    id_only_doc["parties"]["forwardingAgent"] = {
        "partyIdentifiers": [
            {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "999888777"}
        ]
    }
    id_only_doc["parties"]["notifyParties"] = [
        {
            "partyIdentifiers": [
                {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "111222333"}
            ]
        }
    ]
    proj = project_dict_to_shared_r34_r35_core(id_only_doc)
    assert "forwardingAgent" not in proj["parties"]
    assert "notifyParties" not in proj["parties"]
    r34_task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
    r34_task.canonicalize(proj)


def test_jinja_da_clause_decoupled_from_da_presence() -> None:
    """Adding a tall deliveryAgent block must not suppress Jinja legal/disclaimer clauses."""
    bp = _sample_blueprint()
    pool = load_jinja_template_pool()
    assert pool, "Validated Jinja template pool must be non-empty"
    tpl_id = pool[0].template_id

    lc_with_da = 0
    lc_without_da = 0
    pairs_checked = 0
    for s in range(930000, 930120):
        _, sc, _ = sample_r35_document_spec(seed=s)
        pts = sc["target"]["parties"]
        if not pts.get("deliveryAgent"):
            continue
        sc["render_options"]["structural_engine"] = "jinja_pool"
        sc["render_options"]["jinja_template_id"] = tpl_id
        sc["render_options"]["delivery_agent_placement"] = "footer_box"
        sc["render_options"]["delivery_agent_on_rider"] = False

        sc_no_da = copy.deepcopy(sc)
        sc_no_da["target"]["parties"].pop("deliveryAgent", None)

        html_da, _ = compile_flow_document_to_html(bp, [], sc, seed=s + 7)
        html_no, _ = compile_flow_document_to_html(bp, [], sc_no_da, seed=s + 7)
        lc_with_da += int('class="jt-lc"' in html_da)
        lc_without_da += int('class="jt-lc"' in html_no)
        pairs_checked += 1
        if pairs_checked >= 40:
            break

    assert pairs_checked >= 30
    assert abs(lc_with_da - lc_without_da) <= 2, (lc_with_da, lc_without_da, pairs_checked)


