"""Unit tests for layout-only tail recovery and uniform Flow weighting defaults."""

from __future__ import annotations

import json

from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
    ContinuationDiTConfig,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import extract_macro_blueprint
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
    MacroLayoutDiTConfig,
    MacroLayoutFlowConfig,
)
from document_ocr.synthesis.direct_layout.macro_layout.model import MacroLayoutTrainConfig
from document_ocr.synthesis.direct_layout.macro_layout.tail_recovery import (
    LayoutAnchorExtract,
    anchor_extract_to_target,
    count_core_layout_anchors,
    extract_partial_json_object,
    sanitize_relaxed_layout_target,
)


def test_flow_trainers_default_to_uniform_sample_weights() -> None:
    dit_cfg = MacroLayoutDiTConfig()
    assert dit_cfg.gold_sample_weight == 1.0
    assert dit_cfg.silver_sample_weight == 1.0
    assert dit_cfg.unlabeled_sample_weight == 1.0

    cont_cfg = ContinuationDiTConfig()
    assert cont_cfg.gold_sample_weight == 1.0
    assert cont_cfg.silver_sample_weight == 1.0
    assert cont_cfg.unlabeled_sample_weight == 1.0

    flow_cfg = MacroLayoutFlowConfig()
    assert flow_cfg.gold_sample_weight == 1.0
    assert flow_cfg.silver_sample_weight == 1.0

    cvae_cfg = MacroLayoutTrainConfig()
    assert cvae_cfg.gold_sample_weight == 1.0
    assert cvae_cfg.silver_sample_weight == 1.0


def test_extract_partial_json_object_recovers_truncated_multi_container_prefix() -> None:
    truncated = (
        '{"billOfLadingNumber":"MEDU1234567","negotiability":"non_negotiable",'
        '"parties":{"shipper":{"name":"ACME EXPORTS LTD"},"consignee":{"name":"BETA IMPORTS"}},'
        '"transport":{"vesselName":"MSC AURORA","voyageNumber":"412W"},'
        '"route":{"portOfLoading":{"name":"SHANGHAI"},"portOfDischarge":{"name":"JEDDAH"}},'
        '"containerInformation":[{"equipmentIdentifier":"MSCU1234567","sizeCategory":"FORTY_FOO'
    )
    recovered = extract_partial_json_object(truncated)
    assert recovered is not None
    assert recovered["billOfLadingNumber"] == "MEDU1234567"
    assert recovered["route"]["portOfLoading"]["name"] == "SHANGHAI"
    assert "containerInformation" not in recovered

    sanitized = sanitize_relaxed_layout_target(recovered)
    assert sanitized is not None
    assert count_core_layout_anchors(sanitized) == 6
    assert "containerInformation" not in sanitized


def test_sanitize_relaxed_layout_target_rejects_sparse_garbage() -> None:
    assert sanitize_relaxed_layout_target({"foo": "bar"}) is None
    assert sanitize_relaxed_layout_target({"billOfLadingNumber": "ABC123"}) is None
    valid = sanitize_relaxed_layout_target(
        {
            "billOfLadingNumber": "HLCU998877",
            "parties": {
                "shipper": {"name": "NORDIC TIMBER AB"},
                "consignee": {"name": "CAIRO TRADING CO"},
            },
            "route": {"portOfLoading": "GOTHENBURG", "portOfDischarge": {"name": "ALEXANDRIA"}},
            "containerInformation": [{"equipmentIdentifier": "BAD_ISO_123"}],
        }
    )
    assert valid is not None
    assert valid["route"]["portOfLoading"] == {"name": "GOTHENBURG"}
    assert len(valid["containerInformation"]) == 1


def test_partial_target_and_llm_anchor_preserve_ocr_container_and_negotiability_inference() -> None:
    anchor = LayoutAnchorExtract(
        bill_of_lading_number="ONEY99887766",
        shipper_name="TOKYO INDUSTRIAL CORP",
        consignee_name="TO THE ORDER OF BANK",
        vessel_name="ONE APUS",
        port_of_loading="YOKOHAMA",
        port_of_discharge="JEBEL ALI",
        issue_or_sob_date="2025-04-12",
        negotiability="unknown",
        container_count=2,
    )
    target = anchor_extract_to_target(anchor)
    assert target["containerCount"] == 2
    assert "negotiability" not in target

    rec = {
        "documentId": "doc_tail_test",
        "pages": [
            {
                "index": 0,
                "width": 1000.0,
                "height": 1414.0,
                "regions": [
                    {
                        "index": 0,
                        "text": "ORIGINAL BILL OF LADING NO ONEY99887766",
                        "box": [500, 40, 950, 70],
                    },
                    {
                        "index": 1,
                        "text": "SHIPPER TOKYO INDUSTRIAL CORP",
                        "box": [40, 120, 460, 180],
                    },
                    {
                        "index": 2,
                        "text": "CONSIGNEE TO THE ORDER OF BANK",
                        "box": [40, 220, 460, 280],
                    },
                    {"index": 3, "text": "VESSEL ONE APUS", "box": [40, 420, 320, 450]},
                    {
                        "index": 4,
                        "text": "PORT OF LOADING YOKOHAMA",
                        "box": [340, 420, 620, 450],
                    },
                    {
                        "index": 5,
                        "text": "PORT OF DISCHARGE JEBEL ALI",
                        "box": [640, 420, 950, 450],
                    },
                    {
                        "index": 6,
                        "text": "CNTR MSCU1234567 TCLU7654321 200 CTNS 12500 KGS",
                        "box": [40, 600, 900, 680],
                    },
                    {"index": 7, "text": "DATE OF ISSUE 2025-04-12", "box": [520, 1200, 900, 1240]},
                ],
            }
        ],
        "target": target,
    }
    bp = extract_macro_blueprint(rec, label_source="llm_layout_tagged")
    assert bp.label_source == "llm_layout_tagged"
    assert bp.condition.container_bucket == "2_4_ctr"
    # Negotiability falls back cleanly to OCR regex even when partial target omits it.
    assert bp.condition.negotiability == "negotiable"
    # Also verify relaxed partial target without containerInformation counts OCR ISO-6346 codes.
    rec_relaxed = json.loads(json.dumps(rec))
    rec_relaxed["target"].pop("containerCount", None)
    bp_rel = extract_macro_blueprint(rec_relaxed, label_source="silver_r33_relaxed")
    assert bp_rel.label_source == "silver_r33_relaxed"
    assert bp_rel.condition.container_bucket == "2_4_ctr"
    assert bp_rel.condition.negotiability == "negotiable"
