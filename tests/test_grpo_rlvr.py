"""Unit tests for Pillar 2: JSON span attribution, factored Dr. GRPO rewards, and GRPO config."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from document_ocr.training.grpo_config import (
    GrpoAdvantageConfig,
    GrpoRewardWeightsConfig,
    GrpoSpanCreditConfig,
    load_grpo_training_config,
)
from document_ocr.training.grpo_rewards import compute_group_advantages, score_rollout
from document_ocr.training.json_span_attribution import (
    map_raw_predicted_paths_to_aligned,
    parse_json_with_spans,
    project_char_span_scores_to_tokens,
)
from document_ocr.training.tasks import get_training_task

R33_TASK = "bill_of_lading_extraction_r33_reduced_direct"


class _JsonMockTokenizer:
    _TOK_RE = re.compile(r'"[^"]*"|\d+(?:\.\d+)?|[{}\[\]:,]|true|false|null|\S+')

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        padding: bool = False,
        truncation: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        offsets = [(m.start(), m.end()) for m in self._TOK_RE.finditer(text)]
        out: dict[str, Any] = {"input_ids": list(range(10, 10 + len(offsets)))}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _reference_r33_target(*, with_containers: bool = True) -> dict[str, Any]:
    target: dict[str, Any] = {
        "billOfLadingNumber": "MAEU123456789",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "Deccan Exports Ltd", "country": "INDIA"},
            "consignee": {"name": "Cairo Trading Co", "country": "EGYPT"},
        },
        "route": {
            "portOfLoading": {"name": "Mundra"},
            "portOfDischarge": {"name": "Sokhna Port"},
        },
        "goodsItemDetails": [
            {
                "description": "COTTON YARN",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 100, "typeCategory": "PACKAGE_BAG"}
                ],
                "grossWeight": {"value": 12000.0, "unit": "kilogram"},
            }
        ],
    }
    if with_containers:
        target["containerInformation"] = [
            {
                "equipmentIdentifier": "MSCU1234566",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            },
            {
                "equipmentIdentifier": "MRKU7654326",
                "sizeCategory": "TWENTY_FOOT_STANDARD_HEIGHT",
                "typeCategory": "GENERAL_PURPOSE",
                "sealNumbers": ["SL9988"],
            },
        ]
        target["goodsItemDetails"][0]["splitGoodsPlacement"] = [
            {"equipmentIdentifier": "MSCU1234566", "packageQuantity": 60},
            {"equipmentIdentifier": "MRKU7654326", "packageQuantity": 40},
        ]
    return target


def test_parse_json_with_spans_valid_and_invalid() -> None:
    payload = (
        '{"billOfLadingNumber":"BL1",'
        '"containerInformation":[{"equipmentIdentifier":"MSCU1234567"}]}'
    )
    res = parse_json_with_spans(payload)
    assert res.valid
    assert res.error_pos is None
    span = res.leaf_spans["$.documentPatch.containerInformation[0].equipmentIdentifier"]
    assert payload[span.value_start : span.value_end] == '"MSCU1234567"'
    assert payload[span.pair_start : span.pair_end] == '"equipmentIdentifier":"MSCU1234567"'

    broken = '{"billOfLadingNumber":"BL1", "bad": }'
    bad_res = parse_json_with_spans(broken)
    assert not bad_res.valid
    assert bad_res.error_pos is not None
    assert bad_res.error_pos >= 30


def test_order_invariant_path_mapping_tracks_swapped_containers() -> None:
    ref = _reference_r33_target(with_containers=True)
    swapped = json.loads(json.dumps(ref))
    swapped["containerInformation"] = list(reversed(swapped["containerInformation"]))
    mapping = map_raw_predicted_paths_to_aligned(swapped, ref, case_sensitive=False)
    # Swapped raw index 0 (MRKU7654321) must align to reference index 1!
    assert (
        mapping["$.documentPatch.containerInformation[0].equipmentIdentifier"]
        == "$.documentPatch.containerInformation[1].equipmentIdentifier"
    )
    assert (
        mapping["$.documentPatch.containerInformation[1].equipmentIdentifier"]
        == "$.documentPatch.containerInformation[0].equipmentIdentifier"
    )


def test_factored_rewards_active_support_and_hallucination_penalty() -> None:
    task = get_training_task(R33_TASK)
    weights = GrpoRewardWeightsConfig()

    # 1. Zero-container doc: cargo_relation_f1 has no support -> None, renormalized cleanly to 1.0!
    zero_ref = task.serialize_target(
        task.canonicalize(_reference_r33_target(with_containers=False))
    )
    raw_ocr = (
        "MAEU123456789 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG"
    )
    perfect_zero = score_rollout(
        generated_text=zero_ref,
        reference_text=zero_ref,
        raw_source_text=raw_ocr,
        task=task,
        weights=weights,
    )
    assert perfect_zero.cargo_relation_f1 is None
    assert perfect_zero.total_reward == pytest.approx(1.0, abs=1e-6)

    # 2. Container doc with hallucinated seal absent from OCR gets penalized cleanly.
    ctr_ref_obj = task.canonicalize(_reference_r33_target(with_containers=True))
    ctr_ref = task.serialize_target(ctr_ref_obj)
    hallucinated_obj = json.loads(ctr_ref)
    hallucinated_obj["containerInformation"][0]["sealNumbers"] = ["FAKE99999"]
    hallucinated_text = json.dumps(hallucinated_obj, separators=(",", ":"))
    ocr_with_ctrs = raw_ocr + " MSCU1234566 MRKU7654326 SL9988 60 40"

    clean_sc = score_rollout(
        generated_text=ctr_ref,
        reference_text=ctr_ref,
        raw_source_text=ocr_with_ctrs,
        task=task,
        weights=weights,
    )
    hall_sc = score_rollout(
        generated_text=hallucinated_text,
        reference_text=ctr_ref,
        raw_source_text=ocr_with_ctrs,
        task=task,
        weights=weights,
    )
    assert "$.documentPatch.containerInformation[0].sealNumbers[0]" in hall_sc.ungrounded_paths
    assert hall_sc.hallucination_rate > 0.0
    assert clean_sc.total_reward > hall_sc.total_reward


def test_span_dr_grpo_isolates_hallucinated_seal_and_skips_zero_variance() -> None:
    task = get_training_task(R33_TASK)
    tok = _JsonMockTokenizer()
    ref_text = task.serialize_target(task.canonicalize(_reference_r33_target(with_containers=True)))
    hall_obj = json.loads(ref_text)
    hall_obj["containerInformation"][0]["sealNumbers"] = ["FAKE99999"]
    hall_text = json.dumps(hall_obj, separators=(",", ":"))
    ocr = (
        "MAEU123456789 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG MSCU1234566 MRKU7654326 SL9988 60 40"
    )

    # Identical rollouts -> zero variance -> skipped!
    counts_same = [len(tok(ref_text)["input_ids"]) + 1] * 2
    zero_var = compute_group_advantages(
        generated_texts=[ref_text, ref_text],
        completion_token_counts=counts_same,
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=GrpoSpanCreditConfig(enabled=True),
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    assert zero_var.skipped_zero_variance

    # Contrastive pair: clean vs hallucinated seal -> seal tokens receive strictly sharper penalty!
    counts = [len(tok(ref_text)["input_ids"]) + 1, len(tok(hall_text)["input_ids"]) + 1]
    res = compute_group_advantages(
        generated_texts=[ref_text, hall_text],
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=GrpoSpanCreditConfig(enabled=True, global_weight=0.4, span_weight=0.6),
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    assert not res.skipped_zero_variance
    assert res.sequence_advantages[0] > 0.0
    assert res.sequence_advantages[1] < 0.0

    # Locate the "FAKE99999" token vs "MAEU123456789" token in rollout 1.
    hall_offsets = tok(hall_text, return_offsets_mapping=True)["offset_mapping"]
    fake_pos = hall_text.index('"FAKE99999"')
    bl_pos = hall_text.index('"MAEU123456789"')
    fake_tok = next(i for i, (s, e) in enumerate(hall_offsets) if s <= fake_pos < e)
    bl_tok = next(i for i, (s, e) in enumerate(hall_offsets) if s <= bl_pos < e)
    assert res.token_advantages[1][fake_tok] < res.token_advantages[1][bl_tok]


def test_project_char_span_scores_and_grpo_yaml_config_validation() -> None:
    tok = _JsonMockTokenizer()
    text = '{"a":"1","b":"2"}'
    scores = project_char_span_scores_to_tokens(
        generated_text=text,
        completion_token_count=len(tok(text)["input_ids"]) + 1,
        tokenizer=tok,
        char_span_scores=[(1, 8, 1.5)],
        default_score=0.0,
    )
    assert max(scores) == pytest.approx(1.5)
    assert scores[-1] == 0.0  # EOS slot

    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs/training/deployment"
        / "r33_dr_grpo_span_rlvr_local_offline.yaml"
    )
    cfg = load_grpo_training_config(cfg_path)
    assert cfg.objective == "dr_grpo_rlvr"
    assert cfg.advantage.mode == "dr_grpo"
    assert cfg.span_credit.enabled is True
    assert cfg.loss.normalization == "dr_grpo_constant"
