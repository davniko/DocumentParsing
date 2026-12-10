"""Unit tests for Pillar 2: JSON span attribution, factored Dr. GRPO rewards, and GRPO config."""

from __future__ import annotations

import json
import math
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from document_ocr.hashing import canonical_json_bytes, sha256_bytes
from document_ocr.training.grpo_config import (
    GrpoAdvantageConfig,
    GrpoLossConfig,
    GrpoOffPolicyGuidanceConfig,
    GrpoOptimizationConfig,
    GrpoRewardWeightsConfig,
    GrpoRolloutConfig,
    GrpoSamplingConfig,
    GrpoSpanCreditConfig,
    GrpoSpanDpoConfig,
    load_grpo_training_config,
)
from document_ocr.training.lora_merge import (
    compute_fresh_rl_task_vector_geometry,
    fuse_sft_and_fresh_rl_adapters,
    lora_scaling_from_config,
)
from document_ocr.training.grpo_loss import (
    compute_dr_grpo_loss,
    compute_luffy_off_policy_loss,
    compute_span_dpo_loss,
    decoder_token_logprobs_and_entropy,
    decoder_token_logprobs_entropy_and_full_kl,
)
from document_ocr.training.grpo_rewards import (
    compute_group_advantages,
    compute_token_diff_dpo_weights,
    score_rollout,
)
from document_ocr.training.grpo_trainer import (
    _SFT_REF_ADAPTER_NAME,
    GeneratedGroupRollouts,
    GrpoPromptExample,
    _apply_continued_adapter_trainability,
    _apply_sft_l2_anchor_step,
    _backward_grpo_group_encoder_once,
    _backward_span_dpo_pair_encoder_once,
    _build_grpo_optimizer,
    _capture_sft_anchor_refs,
    _compute_sft_weight_drift_l2,
    _emit_terminal_log,
    _encoder_has_trainable_parameters,
    _format_grpo_eval_log,
    _format_grpo_step_log,
    _format_span_dpo_step_log,
    _forward_decoder_hidden_states,
    _forward_decoder_logprobs,
    _is_better_grpo_eval_checkpoint,
    _make_lr_scheduler,
    _order_epoch_prompts_with_local_length_bucketing,
    _reference_policy_context,
    _resolve_decoder_lm_head_projector,
    _resolve_sft_reference_param_name,
    _save_grpo_policy_checkpoint,
    _take_next_rollout_batch,
    _validate_continued_sft_adapter_config,
    build_grpo_prompt_pool,
    capture_lora_base_snapshots,
    evaluate_grpo_checkpoint,
    generate_batched_group_rollouts_encoder_once,
    generate_group_rollouts_vllm,
    sample_epoch_prompt_order,
    select_span_dpo_pair,
    zero_drift_merged_inference,
)
from document_ocr.training.json_span_attribution import (
    build_offsets_from_token_ids,
    map_raw_predicted_paths_to_aligned,
    parse_json_with_spans,
    project_char_span_scores_to_tokens,
)
from document_ocr.training.spatial_alignment import SPATIAL_FEATURE_DIM
from document_ocr.training.spatial_config import SpatialEmbeddingConfig
from document_ocr.training.spatial_embeddings import SpatialBBoxEncoder
from document_ocr.training.tasks import (
    RelationExplicitTaskConstraints,
    get_training_task,
)

R33_TASK = "bill_of_lading_extraction_r33_reduced_direct"
R34_TASK = "bill_of_lading_extraction_r34_reduced_direct"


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


def test_r34_booking_number_grounding_penalty() -> None:
    task = get_training_task(R34_TASK)
    weights = GrpoRewardWeightsConfig()
    ref_obj = _reference_r33_target(with_containers=False)
    ref_obj["bookingNumber"] = "BKG778899"
    ref_text = task.serialize_target(task.canonicalize(ref_obj))
    hall_obj = json.loads(ref_text)
    hall_obj["bookingNumber"] = "FAKEBK999"
    hall_text = json.dumps(hall_obj, separators=(",", ":"))
    ocr = (
        "MAEU123456789 BKG778899 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG"
    )
    clean_sc = score_rollout(
        generated_text=ref_text,
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        weights=weights,
    )
    hall_sc = score_rollout(
        generated_text=hall_text,
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        weights=weights,
    )
    assert "$.documentPatch.bookingNumber" in hall_sc.ungrounded_paths
    assert hall_sc.hallucination_rate > 0.0
    assert clean_sc.total_reward > hall_sc.total_reward


def test_grpo_optimizer_groups_and_vllm_spatial_fail_loud() -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_a = nn.Linear(8, 4, bias=False)
            self.dec_bias = nn.Parameter(torch.zeros(4))
            self.encoder = nn.Module()
            self.encoder.spatial_encoder = SpatialBBoxEncoder(
                hidden_size=8,
                config=SpatialEmbeddingConfig(
                    hidden_dim=16,
                    num_layers=1,
                    norm_type="rmsnorm",
                    output_init="zero_linear",
                ),
            )

    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs/training/deployment"
        / "r33_dr_grpo_span_rlvr_local_offline.yaml"
    )
    cfg = load_grpo_training_config(cfg_path)
    spatial_cfg = SpatialEmbeddingConfig(lr_multiplier=2.5, weight_decay=0.02)
    raw = cfg.model_dump(mode="python")
    raw["model"]["spatial_embeddings"] = spatial_cfg.model_dump(mode="python")
    raw["init"]["spatial_encoder_path"] = "artifacts/dummy/spatial-encoder"
    raw["dataset"]["fields"]["input_text"] = "joinedRawText"
    cfg_spatial = type(cfg).model_validate(raw, strict=True)

    toy = _ToyModel()
    optimizer, trainable = _build_grpo_optimizer(toy, cfg_spatial)
    assert len(trainable) == sum(1 for p in toy.parameters() if p.requires_grad)
    assert len(optimizer.param_groups) == 4
    group_specs = {(g["lr"], g["weight_decay"]) for g in optimizer.param_groups}
    base_lr = cfg_spatial.optimization.learning_rate
    assert (base_lr, cfg_spatial.optimization.weight_decay) in group_specs
    assert (base_lr, 0.0) in group_specs
    assert (base_lr * 2.5, 0.02) in group_specs
    assert (base_lr * 2.5, 0.0) in group_specs

    # vLLM rollout backend must fail loudly instead of silently dropping 2D spatial geometry.
    spatial_ex = GrpoPromptExample(
        document_id="doc_1",
        raw_source_text="BL 123",
        input_text="BL 123",
        reference_text="{}",
        input_ids=(2, 10),
        attention_mask=(1, 1),
        spatial_features=((0.0,) * SPATIAL_FEATURE_DIM, (0.1,) * SPATIAL_FEATURE_DIM),
        spatial_pages=(0, 1),
        spatial_roles=(1, 6),
    )
    with pytest.raises(ValueError, match="spatial_features"):
        generate_group_rollouts_vllm(
            model=toy,
            tokenizer=None,
            example=spatial_ex,
            rollout_cfg=GrpoRolloutConfig(
                backend="vllm_server", vllm_base_url="http://127.0.0.1:8000"
            ),
            device=torch.device("cpu"),
        )


def test_grpo_encoder_once_backprop_matches_naive_and_trains_spatial_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact encoder-once backprop must route identical gradients to encoder + spatial_encoder."""

    class _BaseModelOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    fake_modeling_outputs = types.ModuleType("transformers.modeling_outputs")
    fake_modeling_outputs.BaseModelOutput = _BaseModelOutput  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.modeling_outputs = fake_modeling_outputs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", fake_modeling_outputs)

    class _TinyEncoder(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.spatial_encoder = SpatialBBoxEncoder(
                hidden_size=hidden,
                config=SpatialEmbeddingConfig(
                    hidden_dim=24,
                    num_layers=1,
                    norm_type="rmsnorm",
                    output_init="small_normal",
                    dropout=0.0,
                ),
            )
            self.proj = nn.Linear(hidden, hidden)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            spatial_features: torch.Tensor,
            spatial_pages: torch.Tensor,
            spatial_roles: torch.Tensor,
            return_dict: bool = True,
        ) -> _BaseModelOutput:
            del attention_mask, return_dict
            x = self.embed(input_ids) + self.spatial_encoder(
                spatial_features, spatial_pages=spatial_pages, spatial_roles=spatial_roles
            )
            return _BaseModelOutput(last_hidden_state=torch.tanh(self.proj(x)))

    class _TinySeq2Seq(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
            super().__init__()
            self.encoder = _TinyEncoder(vocab=vocab, hidden=hidden)
            self.dec_embed = nn.Embedding(vocab, hidden)
            self.dec_proj = nn.Linear(hidden, vocab)

        def get_encoder(self) -> nn.Module:
            return self.encoder

        def forward(
            self,
            encoder_outputs: _BaseModelOutput,
            attention_mask: torch.Tensor,
            labels: torch.Tensor,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> types.SimpleNamespace:
            del attention_mask, use_cache, return_dict
            pooled = encoder_outputs.last_hidden_state.mean(dim=1, keepdim=True)
            safe_labels = labels.clamp(min=0)
            dec_h = self.dec_embed(safe_labels) + pooled
            return types.SimpleNamespace(logits=self.dec_proj(dec_h))

    torch.manual_seed(17)
    model = _TinySeq2Seq(vocab=32, hidden=16)
    assert _encoder_has_trainable_parameters(model) is True

    enc_inputs = {
        "input_ids": torch.tensor([[2, 5, 8, 11]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
        "spatial_features": torch.rand(1, 4, SPATIAL_FEATURE_DIM, dtype=torch.float32),
        "spatial_pages": torch.tensor([[0, 1, 1, 1]], dtype=torch.long),
        "spatial_roles": torch.tensor([[1, 3, 4, 5]], dtype=torch.long),
    }
    # Use group_size=5, micro_batch_rollouts=2 ([2, 2, 1]) to verify non-divisible rollout scaling.
    labels = torch.tensor(
        [
            [3, 4, 5, 1],
            [6, 7, 1, -100],
            [8, 9, 10, 1],
            [11, 12, 1, -100],
            [13, 14, 15, 1],
        ],
        dtype=torch.long,
    )
    advs = torch.tensor(
        [
            [1.0, 0.5, -0.5, 0.2],
            [-0.8, 0.4, 0.1, 0.0],
            [0.6, -0.3, 0.7, -0.1],
            [-0.4, -0.2, 0.5, 0.0],
            [0.9, 0.2, -0.6, 0.3],
        ],
        dtype=torch.float32,
    )
    loss_cfg = GrpoLossConfig(normalization="dr_grpo_constant", kl_beta=0.05)

    with torch.no_grad():
        init_enc = model.get_encoder()(**enc_inputs, return_dict=True).last_hidden_state
        old_lp, _, _ = decoder_token_logprobs_and_entropy(
            model(
                encoder_outputs=_BaseModelOutput(init_enc.expand(5, -1, -1)),
                attention_mask=enc_inputs["attention_mask"].expand(5, -1),
                labels=labels,
            ).logits,
            labels,
        )
        ref_lp = old_lp - 0.15

    # 1. Exact encoder-once backprop across micro-batches [2, 2, 1].
    model.zero_grad(set_to_none=True)
    _backward_grpo_group_encoder_once(
        model=model,
        enc_inputs=enc_inputs,
        cached_encoder_hidden=init_enc.detach(),
        encoder_attention_mask=enc_inputs["attention_mask"],
        labels=labels,
        advs=advs,
        old_lp=old_lp,
        ref_lp=ref_lp,
        encoder_has_trainable=True,
        micro_batch_rollouts=2,
        total_rollouts_in_step=5,
        loss_config=loss_cfg,
        max_completion_tokens=16,
    )
    enc_once_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    assert "encoder.proj.weight" in enc_once_grads
    assert "encoder.spatial_encoder.out_proj.weight" in enc_once_grads
    assert "dec_proj.weight" in enc_once_grads
    assert enc_once_grads["encoder.proj.weight"].abs().sum().item() > 0.0
    assert enc_once_grads["encoder.spatial_encoder.out_proj.weight"].abs().sum().item() > 0.0

    # 2. Naive full-batch encoder+decoder backprop (gold mathematical reference).
    model.zero_grad(set_to_none=True)
    full_enc = model.get_encoder()(**enc_inputs, return_dict=True).last_hidden_state
    full_logits = model(
        encoder_outputs=_BaseModelOutput(full_enc.expand(5, -1, -1)),
        attention_mask=enc_inputs["attention_mask"].expand(5, -1),
        labels=labels,
    ).logits
    cur_lp, cur_ent, cur_mask = decoder_token_logprobs_and_entropy(full_logits, labels)
    naive_loss = compute_dr_grpo_loss(
        log_probs=cur_lp,
        old_log_probs=old_lp,
        ref_log_probs=ref_lp,
        token_advantages=advs,
        completion_mask=cur_mask,
        config=loss_cfg,
        token_entropy=cur_ent,
        max_completion_tokens=16,
    ).loss
    naive_loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing naive grad for {name}"
        assert name in enc_once_grads, f"missing encoder-once grad for {name}"
        assert torch.allclose(enc_once_grads[name], param.grad, atol=1e-5, rtol=1e-4), (
            f"gradient mismatch on {name}"
        )


def test_chunked_decoder_token_logprobs_and_entropy_matches_naive_values_and_grads() -> None:
    """Chunked fp32 logprob/entropy path must match naive full-tensor values and gradients."""

    torch.manual_seed(99)
    base_logits = torch.randn(2, 11, 47, dtype=torch.float32)
    labels = torch.tensor(
        [
            [3, 12, 0, 46, 5, 8, 9, 1, -100, -100, -100],
            [7, 4, 15, 22, 11, 2, 19, 31, 6, 1, -100],
        ],
        dtype=torch.long,
    )
    advs = torch.randn(2, 11, dtype=torch.float32)
    old_lp = torch.randn(2, 11, dtype=torch.float32) - 2.0
    ref_lp = old_lp - 0.1

    # 1. Exact value + gradient match with compute_entropy_grad=False (default RLVR case).
    logits_naive = base_logits.clone().requires_grad_(True)
    mask_ref = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask_ref, 0)
    lp_vocab = torch.log_softmax(logits_naive, dim=-1)
    lp_ref = lp_vocab.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1).masked_fill(~mask_ref, 0.0)
    ent_ref = (-(lp_vocab.exp() * lp_vocab).sum(dim=-1)).masked_fill(~mask_ref, 0.0)
    loss_cfg_no_ent = GrpoLossConfig(normalization="dr_grpo_constant", kl_beta=0.02)
    compute_dr_grpo_loss(
        log_probs=lp_ref,
        old_log_probs=old_lp,
        ref_log_probs=ref_lp,
        token_advantages=advs,
        completion_mask=mask_ref,
        config=loss_cfg_no_ent,
        token_entropy=ent_ref.detach(),
        max_completion_tokens=16,
    ).loss.backward()

    logits_chunked = base_logits.clone().requires_grad_(True)
    lp_c, ent_c, mask_c = decoder_token_logprobs_and_entropy(
        logits_chunked,
        labels,
        chunk_size=3,
        compute_entropy=True,
        compute_entropy_grad=False,
    )
    assert ent_c.requires_grad is False
    assert torch.equal(mask_c, mask_ref)
    assert torch.allclose(lp_c, lp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_c, ent_ref, atol=1e-5, rtol=1e-5)
    compute_dr_grpo_loss(
        log_probs=lp_c,
        old_log_probs=old_lp,
        ref_log_probs=ref_lp,
        token_advantages=advs,
        completion_mask=mask_c,
        config=loss_cfg_no_ent,
        token_entropy=ent_c,
        max_completion_tokens=16,
    ).loss.backward()
    assert logits_naive.grad is not None and logits_chunked.grad is not None
    assert torch.allclose(logits_chunked.grad, logits_naive.grad, atol=1e-5, rtol=1e-4)

    # 2. Exact gradient match when entropy_bonus_coef > 0 (compute_entropy_grad=True).
    loss_cfg_ent = GrpoLossConfig(
        normalization="dr_grpo_constant", kl_beta=0.02, entropy_bonus_coef=0.05
    )
    logits_naive2 = base_logits.clone().requires_grad_(True)
    lp_vocab2 = torch.log_softmax(logits_naive2, dim=-1)
    lp_ref2 = (
        lp_vocab2.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1).masked_fill(~mask_ref, 0.0)
    )
    ent_ref2 = (-(lp_vocab2.exp() * lp_vocab2).sum(dim=-1)).masked_fill(~mask_ref, 0.0)
    compute_dr_grpo_loss(
        log_probs=lp_ref2,
        old_log_probs=old_lp,
        ref_log_probs=ref_lp,
        token_advantages=advs,
        completion_mask=mask_ref,
        config=loss_cfg_ent,
        token_entropy=ent_ref2,
        max_completion_tokens=16,
    ).loss.backward()

    logits_chunked2 = base_logits.clone().requires_grad_(True)
    lp_c2, ent_c2, mask_c2 = decoder_token_logprobs_and_entropy(
        logits_chunked2,
        labels,
        chunk_size=4,
        compute_entropy=True,
        compute_entropy_grad=True,
    )
    assert ent_c2.requires_grad is True
    compute_dr_grpo_loss(
        log_probs=lp_c2,
        old_log_probs=old_lp,
        ref_log_probs=ref_lp,
        token_advantages=advs,
        completion_mask=mask_c2,
        config=loss_cfg_ent,
        token_entropy=ent_c2,
        max_completion_tokens=16,
    ).loss.backward()
    assert logits_naive2.grad is not None and logits_chunked2.grad is not None
    assert torch.allclose(logits_chunked2.grad, logits_naive2.grad, atol=1e-5, rtol=1e-4)

    # 3. compute_entropy=False skips entropy work and returns exact log-probs + zero entropy.
    lp_noent, ent_zero, _ = decoder_token_logprobs_and_entropy(
        base_logits, labels, chunk_size=3, compute_entropy=False
    )
    assert torch.allclose(lp_noent, lp_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(ent_zero, torch.zeros_like(lp_noent))


def test_forward_decoder_logprobs_microbatch_and_decoder_input_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Micro-batched no-grad logprobs match full batch and skip unused HF labels loss."""

    class _BaseModelOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    fake_modeling_outputs = types.ModuleType("transformers.modeling_outputs")
    fake_modeling_outputs.BaseModelOutput = _BaseModelOutput  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.modeling_outputs = fake_modeling_outputs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", fake_modeling_outputs)

    class _ShiftSeq2Seq(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 12) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.head = nn.Linear(hidden, vocab)
            self.seen_batch_sizes: list[int] = []
            self.labels_passed = False

        def prepare_decoder_input_ids_from_labels(self, labels: torch.Tensor) -> torch.Tensor:
            shifted = labels.new_zeros(labels.shape)
            shifted[:, 1:] = labels[:, :-1].clamp(min=0)
            return shifted

        def forward(
            self,
            encoder_outputs: _BaseModelOutput,
            attention_mask: torch.Tensor,
            decoder_input_ids: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> types.SimpleNamespace:
            del attention_mask, use_cache, return_dict
            if labels is not None:
                self.labels_passed = True
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
            assert decoder_input_ids is not None
            self.seen_batch_sizes.append(int(decoder_input_ids.shape[0]))
            pooled = encoder_outputs.last_hidden_state.mean(dim=1, keepdim=True)
            return types.SimpleNamespace(logits=self.head(self.emb(decoder_input_ids) + pooled))

    torch.manual_seed(7)
    model = _ShiftSeq2Seq()
    enc_h = torch.randn(1, 6, 12)
    enc_m = torch.ones(1, 6, dtype=torch.long)
    labels = torch.tensor(
        [
            [3, 4, 5, 1, -100],
            [6, 7, 1, -100, -100],
            [8, 9, 10, 11, 1],
            [2, 1, -100, -100, -100],
            [12, 13, 14, 1, -100],
        ],
        dtype=torch.long,
    )

    lp_full, ent_full, mask_full = _forward_decoder_logprobs(
        model=model,
        encoder_hidden_states=enc_h,
        encoder_attention_mask=enc_m,
        labels=labels,
        use_grad=False,
        compute_entropy=False,
        micro_batch_size=None,
    )
    assert model.labels_passed is False
    assert model.seen_batch_sizes == [5]

    model.seen_batch_sizes.clear()
    lp_mb, ent_mb, mask_mb = _forward_decoder_logprobs(
        model=model,
        encoder_hidden_states=enc_h,
        encoder_attention_mask=enc_m,
        labels=labels,
        use_grad=False,
        compute_entropy=False,
        micro_batch_size=2,
    )
    assert model.labels_passed is False
    assert model.seen_batch_sizes == [2, 2, 1]
    assert torch.allclose(lp_mb, lp_full, atol=1e-6)
    assert torch.equal(ent_mb, ent_full)
    assert torch.equal(mask_mb, mask_full)


def test_zero_drift_merged_inference_matches_peft_and_restores_exact_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Snapshot-merge inference must match LoRA output, keep non-LoRA modules active, and restore bit-exact."""

    class _MockLoraLayer(nn.Module):
        def __init__(self, in_f: int, out_f: int, r: int, alpha: float) -> None:
            super().__init__()
            self.base_layer = nn.Linear(in_f, out_f, bias=False)
            self.lora_A = nn.ModuleDict({"rl_test": nn.Linear(in_f, r, bias=False)})
            self.lora_B = nn.ModuleDict({"rl_test": nn.Linear(r, out_f, bias=False)})
            self.scaling = {"rl_test": alpha / (r**0.5)}
            self.active_adapters = ["rl_test"]
            self.merged = False
            self.disable_adapters = False
            self.lora_variant: dict[str, Any] = {}

        def get_base_layer(self) -> nn.Linear:
            return self.base_layer

        def get_delta_weight(self, adapter: str) -> torch.Tensor:
            return (self.lora_B[adapter].weight @ self.lora_A[adapter].weight) * self.scaling[
                adapter
            ]

        def enable_adapters(self, enabled: bool) -> None:
            self.disable_adapters = not enabled

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base_layer(x)
            if self.disable_adapters:
                return out
            delta_out = self.lora_B["rl_test"](self.lora_A["rl_test"](x.float()))
            return out + (delta_out * self.scaling["rl_test"]).to(dtype=out.dtype)

    fake_peft = types.ModuleType("peft")
    fake_tuners = types.ModuleType("peft.tuners")
    fake_lora = types.ModuleType("peft.tuners.lora")
    fake_layer = types.ModuleType("peft.tuners.lora.layer")
    fake_layer.LoraLayer = _MockLoraLayer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "peft.tuners", fake_tuners)
    monkeypatch.setitem(sys.modules, "peft.tuners.lora", fake_lora)
    monkeypatch.setitem(sys.modules, "peft.tuners.lora.layer", fake_layer)

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = _MockLoraLayer(16, 16, r=4, alpha=8.0)
            self.proj.base_layer.to(dtype=torch.bfloat16)
            self.spatial_extra = nn.Linear(16, 16, bias=False).to(dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x) + self.spatial_extra(x)

    torch.manual_seed(123)
    model = _MiniBlock()
    with torch.no_grad():
        model.proj.lora_B["rl_test"].weight.normal_(0.0, 0.25)
    model.eval()

    x = torch.randn(3, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_out = model(x)

    snapshots = capture_lora_base_snapshots(model)
    assert len(snapshots) == 1
    orig_base = snapshots[0].base_weight.clone()

    # Repeated cycles (including exception path) must match LoRA output and leave 0.0 weight drift.
    for cycle in range(5):
        with zero_drift_merged_inference(snapshots):
            assert snapshots[0].module.disable_adapters is True
            with torch.no_grad():
                fast_out = model(x)
            assert torch.allclose(fast_out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
        assert snapshots[0].module.disable_adapters is False
        assert torch.equal(snapshots[0].module.get_base_layer().weight, orig_base)
        if cycle == 2:
            with pytest.raises(RuntimeError, match="boom"):
                with zero_drift_merged_inference(snapshots):
                    raise RuntimeError("boom")
            assert snapshots[0].module.disable_adapters is False
            assert torch.equal(snapshots[0].module.get_base_layer().weight, orig_base)


def test_local_length_bucketing_and_rollout_token_budget_batching() -> None:
    """Local-window length sorting and encoder token budgeting bound rollout batch padding."""

    lengths = [1000, 4000, 1500, 3500, 2000, 6000, 1200, 5000]
    prompts = [
        GrpoPromptExample(
            document_id=f"d_{i}",
            raw_source_text="x",
            input_text="x",
            reference_text="{}",
            input_ids=tuple(range(length)),
            attention_mask=(1,) * length,
        )
        for i, length in enumerate(lengths)
    ]
    bucketed = _order_epoch_prompts_with_local_length_bucketing(prompts, batch_prompts=2)
    assert sorted(ex.document_id for ex in bucketed) == sorted(ex.document_id for ex in prompts)
    # Window size = 2 * 4 = 8 -> entire list sorted descending.
    assert [len(ex.input_ids) for ex in bucketed] == sorted(lengths, reverse=True)

    # Budget=10000 with [6000, 5000, 4000, ...]: batch 1 takes only [6000] (2*6000=12000 > 10000),
    # batch 2 takes [5000, 4000] (2*5000=10000 <= 10000).
    b1, c1 = _take_next_rollout_batch(
        bucketed, cursor=0, max_prompts=4, max_batch_encoder_tokens=10000
    )
    assert [len(ex.input_ids) for ex in b1] == [6000]
    b2, c2 = _take_next_rollout_batch(
        bucketed, cursor=c1, max_prompts=4, max_batch_encoder_tokens=10000
    )
    assert [len(ex.input_ids) for ex in b2] == [5000, 4000]
    assert c2 == 3


def test_batched_group_rollouts_unpads_encoder_and_eval_writes_ordered_predictions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Batched rollouts slice exact unpadded encoder states and eval writes ordered predictions."""

    class _BaseModelOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class _StoppingCriteria:
        pass

    class _StoppingCriteriaList(list):
        pass

    fake_modeling_outputs = types.ModuleType("transformers.modeling_outputs")
    fake_modeling_outputs.BaseModelOutput = _BaseModelOutput  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.modeling_outputs = fake_modeling_outputs  # type: ignore[attr-defined]
    fake_transformers.StoppingCriteria = _StoppingCriteria  # type: ignore[attr-defined]
    fake_transformers.StoppingCriteriaList = _StoppingCriteriaList  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", fake_modeling_outputs)

    task = get_training_task(R33_TASK)
    ref_short_obj = _reference_r33_target(with_containers=False)
    ref_short_obj["billOfLadingNumber"] = "SHORT0001"
    ref_short = task.serialize_target(task.canonicalize(ref_short_obj))
    ref_long_obj = _reference_r33_target(with_containers=False)
    ref_long_obj["billOfLadingNumber"] = "LONG0002"
    ref_long = task.serialize_target(task.canonicalize(ref_long_obj))

    class _MockTok:
        pad_token_id = 0
        eos_token_id = 1
        bos_token_id = 2

        def batch_decode(
            self, seqs: list[list[int]] | torch.Tensor, skip_special_tokens: bool = True
        ) -> list[str]:
            del skip_special_tokens
            rows = seqs.tolist() if isinstance(seqs, torch.Tensor) else seqs
            return [ref_short if (r and r[0] == 5) else ref_long for r in rows]

    class _MockSeq2Seq(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(decoder_start_token_id=2)
            self.seen_gen_shapes: list[tuple[int, int]] = []

        def get_encoder(self) -> Any:
            def _enc(
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                return_dict: bool = True,
            ) -> _BaseModelOutput:
                del attention_mask, return_dict
                h = input_ids.unsqueeze(-1).float().expand(-1, -1, 8).clone()
                return _BaseModelOutput(last_hidden_state=h)

            return _enc

        def generate(self, **kwargs: Any) -> torch.Tensor:
            if "encoder_outputs" in kwargs:
                enc_h = kwargs["encoder_outputs"].last_hidden_state
                self.seen_gen_shapes.append((int(enc_h.shape[0]), int(enc_h.shape[1])))
                bs = int(enc_h.shape[0])
                out = torch.tensor([[2, 10 + i, 1] for i in range(bs)], dtype=torch.long)
                return out
            inp = kwargs["input_ids"]
            self.seen_gen_shapes.append((int(inp.shape[0]), int(inp.shape[1])))
            return torch.tensor(
                [[int(inp[i, 0].item()), 1] for i in range(inp.shape[0])], dtype=torch.long
            )

    ex_short = GrpoPromptExample(
        document_id="doc_short",
        raw_source_text="short",
        input_text="short",
        reference_text=ref_short,
        input_ids=(5, 6, 7, 8),
        attention_mask=(1, 1, 1, 1),
    )
    ex_long = GrpoPromptExample(
        document_id="doc_long",
        raw_source_text="long",
        input_text="long",
        reference_text=ref_long,
        input_ids=(9, 10, 11, 12, 13, 14, 15),
        attention_mask=(1, 1, 1, 1, 1, 1, 1),
    )
    model = _MockSeq2Seq()
    tok = _MockTok()

    # 1. Batched rollout encodes 2 prompts once (padded to 7), tiles x G=3 (=6), unpads back to 4 & 7.
    rollouts = generate_batched_group_rollouts_encoder_once(
        model=model,
        tokenizer=tok,
        examples=[ex_short, ex_long],
        rollout_cfg=GrpoRolloutConfig(group_size=3, enable_repetition_loop_stopping=True),
        device=torch.device("cpu"),
    )
    assert model.seen_gen_shapes == [(6, 7)]
    assert len(rollouts) == 2
    assert tuple(rollouts[0].encoder_outputs.shape) == (1, 4, 8)
    assert tuple(rollouts[1].encoder_outputs.shape) == (1, 7, 8)
    assert len(rollouts[0].completion_ids) == 3
    assert len(rollouts[1].completion_ids) == 3

    # 2. Length-sorted greedy eval restores original order [doc_short, doc_long] in predictions.jsonl.
    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs/training/deployment"
        / "r33_dr_grpo_span_rlvr_local_offline.yaml"
    )
    cfg = load_grpo_training_config(cfg_path)
    pred_out = tmp_path / "predictions.jsonl"
    metrics = evaluate_grpo_checkpoint(
        model=model,
        tokenizer=tok,
        examples=[ex_short, ex_long],
        task=task,
        config=cfg,
        device=torch.device("cpu"),
        predictions_output_path=pred_out,
    )
    assert metrics["canonical_exact_match"] == pytest.approx(1.0)
    rows = [json.loads(ln) for ln in pred_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["document_id"] for r in rows] == ["doc_short", "doc_long"]
    assert rows[0]["generated_text"] == ref_short
    assert rows[1]["generated_text"] == ref_long
    assert all(r["schema_valid"] and r["canonical_exact_match"] for r in rows)


def test_grpo_terminal_log_formatting_writes_only_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """GRPO progress logs must format cleanly and write to stderr, keeping CLI stdout JSON intact."""

    step_line = _format_grpo_step_log(
        step=12,
        max_steps=250,
        epoch=0,
        step_seconds=27.4,
        avg_step_seconds=38.2,
        elapsed_seconds=578.0,
        eta_seconds=6521.0,
        payload={
            "lr": 1.2e-5,
            "reward_mean": 0.9612,
            "policy_loss": -0.00123,
            "kl_div": 0.00045,
            "entropy": 0.1284,
            "clip_frac_high": 0.012,
            "skipped_zero_var_groups": 3,
            "loop_stopped_rollouts": 1,
            "signals": {
                "json_valid": 1.0,
                "schema_valid": 0.96875,
                "field_f1": 0.985,
                "cargo_relation_f1": 0.99,
                "hallucination_rate": 0.0,
            },
        },
    )
    assert "[grpo step  12/250 (  4.8%) | ep 0 | 27.4s (avg 38.2s) | elap 9m38s | ETA 1h48m]" in step_line
    assert "R=0.9612" in step_line
    assert "kl=0.00045" in step_line
    assert "skip=3 loop=1" in step_line
    assert "json=1.000 schm=0.969 f1=0.985 rel=0.990 hall=0.000" in step_line

    eval_line = _format_grpo_eval_log(
        step=50,
        eval_seconds=120.4,
        metrics={
            "extraction_composite_f1": 0.9531,
            "field_value_f1": 0.9310,
            "cargo_relation_f1": 0.9650,
            "cargo_relation_exact_match": 0.9333,
            "category_value_f1": 0.9633,
            "json_valid": 1.0,
            "schema_valid": 0.95,
        },
        is_best=True,
    )
    assert "[grpo eval step= 50 | 120.4s]" in eval_line
    assert "CompF1=0.9531" in eval_line
    assert eval_line.endswith("*NEW BEST*")

    _emit_terminal_log(step_line, enabled=True)
    _emit_terminal_log("suppressed", enabled=False)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert step_line in captured.err
    assert "suppressed" not in captured.err


def test_sample_epoch_prompt_order_shuffles_weighted_selection_without_front_loading() -> None:
    """Weighted A-Res sampling must enrich high-weight prompts WITHOUT clustering them at the start."""

    examples = [
        GrpoPromptExample(
            document_id=f"real_{i}" if i < 200 else f"syn_{i}",
            raw_source_text="x",
            input_text="x",
            reference_text="{}",
            input_ids=(2, 3),
            attention_mask=(1, 1),
            sampling_weight=6.0 if i < 200 else 1.0,
        )
        for i in range(1000)
    ]
    sampling = GrpoSamplingConfig(max_prompts_per_epoch=500, shuffle_seed=424)
    ordered = sample_epoch_prompt_order(examples, epoch=0, sampling=sampling)
    assert len(ordered) == 500
    assert len({ex.document_id for ex in ordered}) == 500

    first_half_real = sum(1 for ex in ordered[:250] if ex.document_id.startswith("real_"))
    second_half_real = sum(1 for ex in ordered[250:] if ex.document_id.startswith("real_"))
    total_real = first_half_real + second_half_real
    # Weighted selection still enriches real docs well above the 20% unweighted base rate (~100/500).
    assert total_real >= 150
    # Post-selection shuffle prevents Efraimidis-Spirakis front-loading into the first half.
    assert abs(first_half_real - second_half_real) <= 35


def test_build_grpo_prompt_pool_excludes_targets_exceeding_rollout_budget(
    tmp_path: Path,
) -> None:
    """Impossible-to-finish training targets (> max_new_tokens) must be dropped for train, kept for eval."""

    from document_ocr.training.data import NormalizedRecord
    from document_ocr.training.prompting import PromptTemplate

    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs/training/deployment"
        / "r33_dr_grpo_span_rlvr_local_offline.yaml"
    )
    cfg = load_grpo_training_config(cfg_path)
    raw = cfg.model_dump(mode="python")
    raw["rollout"]["max_new_tokens"] = 10
    raw["sampling"]["difficulty_manifest_path"] = None
    raw["sampling"]["exclude_targets_exceeding_rollout_budget"] = True
    cfg_small = type(cfg).model_validate(raw, strict=True)

    class _SpaceTok:
        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            padding: bool = False,
            truncation: bool = False,
            max_length: int | None = None,
            return_attention_mask: bool = False,
        ) -> dict[str, Any]:
            del add_special_tokens, padding, truncation, max_length
            toks = list(range(1, len(text.split()) + 1))
            out: dict[str, Any] = {"input_ids": toks}
            if return_attention_mask:
                out["attention_mask"] = [1] * len(toks)
            return out

    prompt = PromptTemplate(
        path=tmp_path / "p.txt",
        encoded=b"{{document_text}}",
        text="{{document_text}}",
        placeholder="{{document_text}}",
        sha256="a" * 64,
        template_sha256="a" * 64,
        output_schema_sha256="a" * 64,
    )
    rec_fit = NormalizedRecord(
        document_id="doc_fit",
        input_text="a b c",
        target_text="t1 t2 t3 t4 t5 t6 t7 t8 t9",  # 9 + 1 EOS = 10 <= 10
        input_sha256="b" * 64,
        target_leaf_paths=(),
    )
    rec_too_long = NormalizedRecord(
        document_id="doc_too_long",
        input_text="a b c",
        target_text="t1 t2 t3 t4 t5 t6 t7 t8 t9 t10",  # 10 + 1 EOS = 11 > 10
        input_sha256="c" * 64,
        target_leaf_paths=(),
    )
    tok = _SpaceTok()
    train_pool = build_grpo_prompt_pool(
        records=[rec_fit, rec_too_long],
        tokenizer=tok,
        config=cfg_small,
        prompt=prompt,
        project_root=tmp_path,
        apply_difficulty_filter=True,
    )
    assert [ex.document_id for ex in train_pool] == ["doc_fit"]

    eval_pool = build_grpo_prompt_pool(
        records=[rec_fit, rec_too_long],
        tokenizer=tok,
        config=cfg_small,
        prompt=prompt,
        project_root=tmp_path,
        apply_difficulty_filter=False,
    )
    assert [ex.document_id for ex in eval_pool] == ["doc_fit", "doc_too_long"]


def test_grpo_lr_scheduler_honors_min_lr_ratio_floor() -> None:
    """Cosine and linear GRPO schedulers must respect optimization.min_lr_ratio instead of hitting zero."""

    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs/training/deployment"
        / "r33_dr_grpo_span_rlvr_local_offline.yaml"
    )
    base_cfg = load_grpo_training_config(cfg_path)
    for sched_type in ("cosine", "linear"):
        raw = base_cfg.model_dump(mode="python")
        raw["optimization"]["learning_rate"] = 1e-5
        raw["optimization"]["max_steps"] = 20
        raw["optimization"]["warmup_steps"] = 4
        raw["optimization"]["lr_scheduler_type"] = sched_type
        raw["optimization"]["min_lr_ratio"] = 0.2
        cfg = type(base_cfg).model_validate(raw, strict=True)
        param = nn.Parameter(torch.ones(2))
        opt = torch.optim.AdamW([param], lr=cfg.optimization.learning_rate)
        sched = _make_lr_scheduler(opt, cfg)
        lrs = []
        for _ in range(20):
            lrs.append(sched.get_last_lr()[0])
            opt.step()
            sched.step()
        assert lrs[0] == pytest.approx(2.5e-6)
        assert lrs[3] == pytest.approx(1e-5)
        assert lrs[-1] >= 2.0e-6 - 1e-12
        assert sched.get_last_lr()[0] == pytest.approx(2.0e-6)


def test_span_dr_grpo_does_not_penalize_key_tokens_on_present_ref_wrong_value() -> None:
    """Wrong value on a real GT key must penalize ONLY the value span; extra keys penalize key+value."""

    task = get_training_task(R33_TASK)
    tok = _JsonMockTokenizer()
    ref_text = task.serialize_target(task.canonicalize(_reference_r33_target(with_containers=False)))
    wrong_val_obj = json.loads(ref_text)
    wrong_val_obj["goodsItemDetails"][0]["description"] = "WRONG TEXT"
    wrong_val_text = json.dumps(wrong_val_obj, separators=(",", ":"))

    extra_key_obj = json.loads(ref_text)
    extra_key_obj["parties"]["shipper"]["addressLine"] = "BOGUS EXTRA ADDR"
    extra_key_text = json.dumps(extra_key_obj, separators=(",", ":"))

    ocr = (
        "MAEU123456789 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG"
    )
    texts = [ref_text, wrong_val_text, extra_key_text]
    counts = [len(tok(t)["input_ids"]) + 1 for t in texts]
    res = compute_group_advantages(
        generated_texts=texts,
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=GrpoSpanCreditConfig(
            enabled=True,
            global_weight=0.4,
            span_weight=0.6,
            attribute_missing_recall_to_structural_tokens=False,
            leaf_length_normalization="none",
            zero_mean_group_span_advantages=False,
        ),
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    # 1. Present-in-GT key "description" with wrong value: key token gets only global_term,
    #    while wrong value token receives the sharp negative span penalty.
    wv_offs = tok(wrong_val_text, return_offsets_mapping=True)["offset_mapping"]
    desc_key_pos = wrong_val_text.index('"description"')
    desc_val_pos = wrong_val_text.index('"WRONG TEXT"')
    desc_key_tok = next(i for i, (s, e) in enumerate(wv_offs) if s <= desc_key_pos < e)
    desc_val_tok = next(i for i, (s, e) in enumerate(wv_offs) if s <= desc_val_pos < e)
    expected_wv_global = 0.4 * res.sequence_advantages[1]
    assert res.token_advantages[1][desc_key_tok] == pytest.approx(expected_wv_global, abs=1e-6)
    assert res.token_advantages[1][desc_val_tok] < expected_wv_global - 0.5

    # 2. Extra key "addressLine" absent from GT: BOTH key token AND value token are penalized.
    ek_offs = tok(extra_key_text, return_offsets_mapping=True)["offset_mapping"]
    addr_key_pos = extra_key_text.index('"addressLine"')
    addr_val_pos = extra_key_text.index('"BOGUS EXTRA ADDR"')
    addr_key_tok = next(i for i, (s, e) in enumerate(ek_offs) if s <= addr_key_pos < e)
    addr_val_tok = next(i for i, (s, e) in enumerate(ek_offs) if s <= addr_val_pos < e)
    expected_ek_global = 0.4 * res.sequence_advantages[2]
    assert res.token_advantages[2][addr_key_tok] < expected_ek_global - 0.4
    assert res.token_advantages[2][addr_val_tok] < expected_ek_global - 0.4


def test_span_dr_grpo_bounds_and_normalizes_syntax_window_without_polluting_valid_siblings() -> (
    None
):
    """Invalid JSON stays strictly in its normalized error window with zero sibling pollution."""

    task = get_training_task(R33_TASK)
    tok = _JsonMockTokenizer()
    ref_text = task.serialize_target(
        task.canonicalize(_reference_r33_target(with_containers=False))
    )
    # Break JSON in the middle so valid prefix tokens precede the syntax error window
    # AND valid trailing tokens follow it.
    broken_text = ref_text.replace('"Deccan Exports Ltd"', '"Deccan"Exports Ltd"', 1)
    ocr = (
        "MAEU123456789 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG"
    )
    texts = [ref_text, ref_text, ref_text, broken_text]
    counts = [len(tok(t)["input_ids"]) + 1 for t in texts]

    # 1. Verify exact window bound and consistent length normalization (none / sqrt / linear).
    for norm_mode, expected_total in (
        ("none", -1.5 * 6),
        ("sqrt", -1.5 * (6**0.5)),
        ("linear", -1.5),
    ):
        res = compute_group_advantages(
            generated_texts=texts,
            completion_token_counts=counts,
            reference_text=ref_text,
            raw_source_text=ocr,
            task=task,
            tokenizer=tok,
            reward_config=GrpoRewardWeightsConfig(),
            span_config=GrpoSpanCreditConfig(
                enabled=True,
                global_weight=0.0,
                span_weight=1.0,
                syntax_error_penalty=-1.5,
                syntax_error_window_tokens=6,
                leaf_length_normalization=norm_mode,
                zero_mean_group_span_advantages=True,
            ),
            advantage_config=GrpoAdvantageConfig(mode="dr_grpo", advantage_clip=5.0),
        )
        broken_adv = res.token_advantages[3]
        penalized_indices = [idx for idx, val in enumerate(broken_adv) if val < -1e-6]
        assert len(penalized_indices) == 6
        assert sum(broken_adv) == pytest.approx(expected_total, abs=1e-5)
        # Valid prefix tokens before the window AND trailing tokens after it remain exact 0.0.
        assert broken_adv[0] == pytest.approx(0.0)
        assert broken_adv[1] == pytest.approx(0.0)
        assert broken_adv[-1] == pytest.approx(0.0)
        assert broken_adv[-5] == pytest.approx(0.0)
        # All 3 identical valid siblings must remain at exact 0.0 (zero agreed-leaf pollution).
        for valid_idx in range(3):
            assert all(abs(v) < 1e-9 for v in res.token_advantages[valid_idx])

    # 2. With global_weight > 0, valid prefix tokens of the invalid rollout STILL stay exact 0.0.
    res_mixed = compute_group_advantages(
        generated_texts=texts,
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=GrpoSpanCreditConfig(
            enabled=True,
            global_weight=0.4,
            span_weight=0.6,
            syntax_error_penalty=-1.5,
            syntax_error_window_tokens=6,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
        ),
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", advantage_clip=5.0),
    )
    broken_adv_mixed = res_mixed.token_advantages[3]
    penalized_mixed = [idx for idx, val in enumerate(broken_adv_mixed) if val < -1e-6]
    assert len(penalized_mixed) == 6
    assert broken_adv_mixed[0] == pytest.approx(0.0)
    assert broken_adv_mixed[-1] == pytest.approx(0.0)
    # Identical valid siblings have 0.0 within-valid contrast -> zero spurious windfall.
    for valid_idx in range(3):
        assert all(abs(v) < 1e-9 for v in res_mixed.token_advantages[valid_idx])


def test_span_dr_grpo_invalid_json_and_extra_keys_never_distort_valid_leaf_credits() -> None:
    """Issues 2, 3, and 4 regression guard: valid leaf contrast is invariant to invalid siblings
    and unrelated extra keys, with zero cross-leaf crushing and zero wrong-rollout windfall."""

    task = get_training_task(R33_TASK)
    tok = _JsonMockTokenizer()
    ref_text = task.serialize_target(
        task.canonicalize(_reference_r33_target(with_containers=False))
    )
    wrong_port_obj = json.loads(ref_text)
    wrong_port_obj["route"]["portOfDischarge"]["name"] = "Sokhna"
    wrong_port_text = json.dumps(wrong_port_obj, separators=(",", ":"))

    extra_obj = json.loads(ref_text)
    extra_obj["parties"]["shipper"]["addressLine"] = "EXTRA STREET 123"
    extra_obj["parties"]["deliveryAgent"] = {
        "name": "SPURIOUS AGENT LTD",
        "addressLine": "99 FAKE RD",
        "country": "EGYPT",
    }
    extra_text = json.dumps(extra_obj, separators=(",", ":"))
    broken_text = ref_text.replace('"Sokhna Port"', '"Sokhna"Port"', 1)
    ocr = (
        "MAEU123456789 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG"
    )

    def _port_tok_idx(txt: str, needle: str) -> int:
        offs = tok(txt, return_offsets_mapping=True)["offset_mapping"]
        pos = txt.index(needle)
        return next(i for i, (s, e) in enumerate(offs) if s <= pos < e)

    ref_port_tok = _port_tok_idx(ref_text, '"Sokhna Port"')
    wrong_port_tok = _port_tok_idx(wrong_port_text, '"Sokhna"')
    ref_bl_tok = _port_tok_idx(ref_text, '"MAEU123456789"')

    # 1. Compare 7-valid-only [4 exact, 3 wrong] vs 8-rollout [1 invalid, 4 exact, 3 wrong].
    valid_only = [ref_text] * 4 + [wrong_port_text] * 3
    with_invalid = [broken_text, *valid_only]
    cfg_span = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.4,
        span_weight=0.6,
        attribute_missing_recall_to_structural_tokens=False,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )
    res_clean = compute_group_advantages(
        generated_texts=valid_only,
        completion_token_counts=[len(tok(t)["input_ids"]) + 1 for t in valid_only],
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=cfg_span,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    res_with_inv = compute_group_advantages(
        generated_texts=with_invalid,
        completion_token_counts=[len(tok(t)["input_ids"]) + 1 for t in with_invalid],
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=cfg_span,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    # Every valid rollout's token advantages must be BIT-IDENTICAL despite the invalid sibling!
    for idx in range(len(valid_only)):
        assert res_with_inv.token_advantages[idx + 1] == pytest.approx(
            res_clean.token_advantages[idx], abs=1e-9
        )
    # Wrong-port rollout stays strictly negative overall (never turned positive by invalid sibling).
    assert sum(res_with_inv.token_advantages[5]) < 0.0
    # Agreed leaves have pure global_term only (0.0 span credit).
    assert (
        res_with_inv.token_advantages[1][ref_bl_tok]
        < res_with_inv.token_advantages[1][ref_port_tok]
    )

    # 2. Cross-leaf isolation (Issue 4): adding unrelated multi-field extra keys in rollout 0 must
    #    NOT crush or alter token span credits on the differing `portOfDischarge.name` leaf!
    span_only_cfg = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.0,
        span_weight=1.0,
        attribute_missing_recall_to_structural_tokens=False,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )
    grp_plain = [ref_text, ref_text, wrong_port_text, wrong_port_text]
    grp_with_extra = [extra_text, ref_text, wrong_port_text, wrong_port_text]
    res_plain = compute_group_advantages(
        generated_texts=grp_plain,
        completion_token_counts=[len(tok(t)["input_ids"]) + 1 for t in grp_plain],
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=span_only_cfg,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    res_extra = compute_group_advantages(
        generated_texts=grp_with_extra,
        completion_token_counts=[len(tok(t)["input_ids"]) + 1 for t in grp_with_extra],
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=span_only_cfg,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    # `portOfDischarge.name` token advantages on ref (idx 1) and wrong (idx 2, 3) are identical.
    assert res_extra.token_advantages[1][ref_port_tok] == pytest.approx(
        res_plain.token_advantages[1][ref_port_tok], abs=1e-9
    )
    assert res_extra.token_advantages[2][wrong_port_tok] == pytest.approx(
        res_plain.token_advantages[2][wrong_port_tok], abs=1e-9
    )
    # Agreed leaves remain exact 0.0 on all rollouts.
    assert res_extra.token_advantages[1][ref_bl_tok] == pytest.approx(0.0, abs=1e-9)


def test_grpo_best_checkpoint_selection_rejects_json_valid_regression() -> None:
    """Issue 7b regression guard: higher CompF1 with worse json_valid must not win *NEW BEST*."""

    step0 = {"extraction_composite_f1": 0.9472, "json_valid": 59 / 60}
    step25 = {"extraction_composite_f1": 0.9480, "json_valid": 59 / 60}
    step50_broken_json = {"extraction_composite_f1": 0.9503, "json_valid": 58 / 60}
    step75_valid_better = {"extraction_composite_f1": 0.9510, "json_valid": 60 / 60}

    assert _is_better_grpo_eval_checkpoint(
        step25,
        metric_name="extraction_composite_f1",
        best_metric=step0["extraction_composite_f1"],
        best_json_valid=step0["json_valid"],
    )
    assert not _is_better_grpo_eval_checkpoint(
        step50_broken_json,
        metric_name="extraction_composite_f1",
        best_metric=step25["extraction_composite_f1"],
        best_json_valid=step25["json_valid"],
    )
    assert _is_better_grpo_eval_checkpoint(
        step75_valid_better,
        metric_name="extraction_composite_f1",
        best_metric=step25["extraction_composite_f1"],
        best_json_valid=step25["json_valid"],
    )


def test_project_char_span_scores_length_normalization_modes() -> None:
    """Span length normalization must scale multi-token spans cleanly under none/sqrt/linear."""

    class _WordTok:
        _RE = re.compile(r"\S+")

        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            padding: bool = False,
            truncation: bool = False,
            return_offsets_mapping: bool = False,
        ) -> dict[str, Any]:
            del add_special_tokens, padding, truncation
            offs = [(m.start(), m.end()) for m in self._RE.finditer(text)]
            out: dict[str, Any] = {"input_ids": list(range(len(offs)))}
            if return_offsets_mapping:
                out["offset_mapping"] = offs
            return out

    tok = _WordTok()
    text = "alpha beta gamma delta epsilon"
    # Span covering 4 tokens ("alpha beta gamma delta") with raw score 2.0.
    span = [(0, len("alpha beta gamma delta"), 2.0)]
    s_none = project_char_span_scores_to_tokens(
        generated_text=text, completion_token_count=6, tokenizer=tok, char_span_scores=span,
        length_normalization="none",
    )
    s_sqrt = project_char_span_scores_to_tokens(
        generated_text=text, completion_token_count=6, tokenizer=tok, char_span_scores=span,
        length_normalization="sqrt",
    )
    s_lin = project_char_span_scores_to_tokens(
        generated_text=text, completion_token_count=6, tokenizer=tok, char_span_scores=span,
        length_normalization="linear",
    )
    assert s_none[:4] == pytest.approx([2.0, 2.0, 2.0, 2.0])
    assert s_sqrt[:4] == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert s_lin[:4] == pytest.approx([0.5, 0.5, 0.5, 0.5])
    assert s_sqrt[4:] == pytest.approx([0.0, 0.0])


def test_dual_adapter_continued_sft_lora_supports_decoder_only_and_enc_dec_and_single_export(
    tmp_path: Path,
) -> None:
    """Continued SFT LoRA preserves SFT ref KL, exact requires_grad mask, and 1-adapter export."""
    peft = pytest.importorskip("peft")
    PeftLoraConfig = peft.LoraConfig
    PeftModel = peft.PeftModel
    get_peft_model = peft.get_peft_model

    class _TinyEncDec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.encoder = nn.Module()
            self.model.encoder.text_model = nn.Module()
            self.model.encoder.text_model.layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {"self_attn": nn.ModuleDict({"q_proj": nn.Linear(8, 8, bias=False)})}
                    )
                ]
            )
            self.model.decoder = nn.Module()
            self.model.decoder.layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {"self_attn": nn.ModuleDict({"q_proj": nn.Linear(8, 8, bias=False)})}
                    )
                ]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.model.encoder.text_model.layers[0]["self_attn"]["q_proj"](x)
            return self.model.decoder.layers[0]["self_attn"]["q_proj"](h)

    torch.manual_seed(17)
    base_for_sft = _TinyEncDec()
    base_state = {k: v.detach().clone() for k, v in base_for_sft.state_dict().items()}
    sft_cfg = PeftLoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        bias="none",
        use_rslora=True,
        target_modules=r"^model\.(?:encoder\.text_model|decoder)\.layers\.0\.self_attn\.q_proj$",
    )
    sft_peft = get_peft_model(base_for_sft, sft_cfg, adapter_name="sft_v1")
    with torch.no_grad():
        for p in sft_peft.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.1)
    sft_dir = tmp_path / "sft"
    sft_peft.save_pretrained(str(sft_dir))
    sft_leaf = sft_dir / "sft_v1"

    # Load SFT twice onto raw base (policy + frozen __grpo_sft_ref__)
    raw_base = _TinyEncDec()
    raw_base.load_state_dict(base_state)
    policy_name = "rl_policy_v2"
    policy_model = PeftModel.from_pretrained(
        raw_base, str(sft_leaf), adapter_name=policy_name, is_trainable=True
    )
    policy_model.load_adapter(str(sft_leaf), adapter_name=_SFT_REF_ADAPTER_NAME, is_trainable=False)
    policy_model.set_adapter(policy_name, inference_mode=True)

    # 1. Decoder-only mask: encoder LoRA stays active & frozen, ref frozen, dropout=0.
    dec_regex = r"^model\.decoder\.layers\.0\.self_attn\.q_proj$"
    matched_dec = _apply_continued_adapter_trainability(
        policy_model,
        policy_adapter_name=policy_name,
        target_modules_regex=dec_regex,
        train_spatial_encoder=False,
        lora_dropout=0.0,
    )
    assert matched_dec == {"model.decoder.layers.0.self_attn.q_proj"}
    trainable_dec = {n for n, p in policy_model.named_parameters() if p.requires_grad}
    assert trainable_dec and all(".decoder." in n and policy_name in n for n in trainable_dec)
    assert all(_SFT_REF_ADAPTER_NAME not in n for n in trainable_dec)
    assert all(".encoder." not in n for n in trainable_dec)

    # Step-0 outputs match SFT ref bit-for-bit in both eval() and train() modes (ref dropout=0),
    # and context manager restores requires_grad.
    x = torch.randn(2, 8)
    policy_model.eval()
    out_policy_step0 = policy_model(x)
    with _reference_policy_context(
        policy_model, merged_reference_base=False, policy_adapter_name=policy_name
    ):
        out_ref_step0 = policy_model(x)
    assert torch.allclose(out_policy_step0, out_ref_step0, atol=1e-6)
    policy_model.train()
    with _reference_policy_context(
        policy_model, merged_reference_base=False, policy_adapter_name=policy_name
    ):
        out_ref_step0_train = policy_model(x)
    assert torch.allclose(out_ref_step0_train, out_ref_step0, atol=1e-6)
    policy_model.eval()
    assert {n for n, p in policy_model.named_parameters() if p.requires_grad} == trainable_dec

    # Mutating decoder policy moves policy output while SFT ref stays anchored to SFT!
    with torch.no_grad():
        for _name, param in policy_model.named_parameters():
            if param.requires_grad:
                param.add_(0.25)
    out_policy_step1 = policy_model(x)
    with _reference_policy_context(
        policy_model, merged_reference_base=False, policy_adapter_name=policy_name
    ):
        out_ref_step1 = policy_model(x)
    assert not torch.allclose(out_policy_step1, out_ref_step1, atol=1e-4)
    assert torch.allclose(out_ref_step0, out_ref_step1, atol=1e-6)

    # Zero-drift snapshot merge works on the active adapter without altering raw base weights.
    snaps = capture_lora_base_snapshots(policy_model)
    assert len(snaps) == 2 and all(s.adapter_name == policy_name for s in snaps)
    with zero_drift_merged_inference(snaps):
        out_merged = policy_model(x)
    assert torch.allclose(out_policy_step1, out_merged, atol=1e-5)

    # Single-adapter export saves ONLY policy_name and reloads cleanly on raw base.
    export_dir = tmp_path / "exported_rl"
    _save_grpo_policy_checkpoint(policy_model, export_dir, policy_adapter_name=policy_name)
    assert (export_dir / policy_name / "adapter_config.json").is_file()
    assert not (export_dir / _SFT_REF_ADAPTER_NAME).exists()

    reload_base = _TinyEncDec()
    reload_base.load_state_dict(base_state)
    reloaded = PeftModel.from_pretrained(reload_base, str(export_dir / policy_name))
    reloaded.eval()
    assert torch.allclose(reloaded(x), out_policy_step1, atol=1e-6)

    # 2. Encoder+Decoder trainable mask also works cleanly via target_modules_regex.
    enc_dec_regex = r"^model\.(?:encoder\.text_model|decoder)\.layers\.0\.self_attn\.q_proj$"
    matched_both = _apply_continued_adapter_trainability(
        policy_model,
        policy_adapter_name=policy_name,
        target_modules_regex=enc_dec_regex,
        train_spatial_encoder=False,
        lora_dropout=0.0,
    )
    assert len(matched_both) == 2
    trainable_both = {n for n, p in policy_model.named_parameters() if p.requires_grad}
    assert any(".encoder." in n for n in trainable_both) and any(
        ".decoder." in n for n in trainable_both
    )
    assert all(_SFT_REF_ADAPTER_NAME not in n for n in trainable_both)


def test_validate_continued_sft_adapter_config_rejects_shape_mismatch(tmp_path: Path) -> None:
    sft_dir = tmp_path / "sft"
    sft_dir.mkdir()
    (sft_dir / "adapter_config.json").write_text(
        json.dumps({"r": 64, "lora_alpha": 32, "use_rslora": True, "bias": "none"}),
        encoding="utf-8",
    )
    good = types.SimpleNamespace(
        peft=types.SimpleNamespace(rank=64, alpha=32, use_rslora=True, bias="none")
    )
    _validate_continued_sft_adapter_config(sft_dir, good)  # type: ignore[arg-type]

    bad = types.SimpleNamespace(
        peft=types.SimpleNamespace(rank=32, alpha=32, use_rslora=False, bias="none")
    )
    with pytest.raises(ValueError, match=r"sft=64 != config\.peft=32"):
        _validate_continued_sft_adapter_config(sft_dir, bad)  # type: ignore[arg-type]


def test_span_dr_grpo_zero_delimiter_bleed_and_zero_agreed_token_bias() -> None:
    """Merged JSON delimiter tokens (`":"`, `","`, `"},`) must NEVER receive leaf penalties,
    and agreed tokens must remain at exact `0.0` net group advantage for all `k_right` splits."""

    class _MergedPunctTokenizer:
        """Mimics T5Gemma2 SentencePiece merging JSON punctuation into multi-char tokens."""

        _TOK_RE = re.compile(
            r'":"|","|":\{"|":\["|"\},|"\]\}|"\]|"\},|"\}|\{"|\[\{"|\}\]|\}\}|'
            r'[A-Za-z0-9_.+-]+|\S'
        )

        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool = False,
            padding: bool = False,
            truncation: bool = False,
            return_offsets_mapping: bool = False,
        ) -> dict[str, Any]:
            del add_special_tokens, padding, truncation
            offsets = [(m.start(), m.end()) for m in self._TOK_RE.finditer(text)]
            out: dict[str, Any] = {"input_ids": list(range(100, 100 + len(offsets)))}
            if return_offsets_mapping:
                out["offset_mapping"] = offsets
            return out

    task = get_training_task(R33_TASK)
    tok = _MergedPunctTokenizer()
    ref_text = task.serialize_target(
        task.canonicalize(_reference_r33_target(with_containers=False))
    )
    wrong_obj = json.loads(ref_text)
    wrong_obj["route"]["portOfDischarge"]["name"] = "Sokhna"
    wrong_text = json.dumps(wrong_obj, separators=(",", ":"))
    ocr = (
        "MAEU123456789 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG"
    )

    for norm_mode in ("sqrt", "linear"):
        for k_right in (7, 4, 1):
            gens = [ref_text] * k_right + [wrong_text] * (8 - k_right)
            counts = [len(tok(g)["input_ids"]) + 1 for g in gens]
            res = compute_group_advantages(
                generated_texts=gens,
                completion_token_counts=counts,
                reference_text=ref_text,
                raw_source_text=ocr,
                task=task,
                tokenizer=tok,
                reward_config=GrpoRewardWeightsConfig(),
                span_config=GrpoSpanCreditConfig(
                    enabled=True,
                    global_weight=0.0,
                    span_weight=1.0,
                    attribute_missing_recall_to_structural_tokens=False,
                    leaf_length_normalization=norm_mode,
                    zero_mean_group_span_advantages=True,
                ),
                advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
            )
            assert not res.skipped_zero_variance
            # 1. Exact zero total span advantage across the group.
            assert sum(sum(row) for row in res.token_advantages) == pytest.approx(0.0, abs=1e-6)
            # 2. Every merged JSON delimiter token stays at exact 0.0 (no bleed from wrong leaf).
            for g_idx, g_text in enumerate(gens):
                offs = tok(g_text, return_offsets_mapping=True)["offset_mapping"]
                for t_idx, (ts, te) in enumerate(offs):
                    seg = g_text[ts:te]
                    if any(ch in ",:{}[]" for ch in seg):
                        assert res.token_advantages[g_idx][t_idx] == pytest.approx(0.0, abs=1e-9), (
                            f"delimiter bleed on {seg!r}: {res.token_advantages[g_idx][t_idx]}"
                        )
            # 3. Every agreed prefix token before the differing value has exact 0.0 advantage.
            ref_offs = tok(ref_text, return_offsets_mapping=True)["offset_mapping"]
            pod_val_pos = ref_text.index('"Sokhna Port"')
            for t_idx, (_ts, te) in enumerate(ref_offs):
                if te <= pod_val_pos:
                    for g_idx in range(8):
                        assert res.token_advantages[g_idx][t_idx] == pytest.approx(0.0, abs=1e-9)

    # 4. Extra key absent from GT penalizes key+value content while keeping `":"` & `","` at 0.0.
    extra_obj = json.loads(ref_text)
    extra_obj["parties"]["shipper"]["addressLine"] = "BOGUS ADDR"
    extra_text = json.dumps(extra_obj, separators=(",", ":"))
    gens_extra = [ref_text] * 7 + [extra_text]
    counts_extra = [len(tok(g)["input_ids"]) + 1 for g in gens_extra]
    res_extra = compute_group_advantages(
        generated_texts=gens_extra,
        completion_token_counts=counts_extra,
        reference_text=ref_text,
        raw_source_text=ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(),
        span_config=GrpoSpanCreditConfig(
            enabled=True,
            global_weight=0.0,
            span_weight=1.0,
            attribute_missing_recall_to_structural_tokens=False,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
        ),
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo"),
    )
    extra_offs = tok(extra_text, return_offsets_mapping=True)["offset_mapping"]
    key_tok = next(i for i, (s, e) in enumerate(extra_offs) if extra_text[s:e] == "addressLine")
    colon_tok = next(
        i for i, (s, e) in enumerate(extra_offs) if i > key_tok and extra_text[s:e] == '":"'
    )
    val_tok = next(i for i, (s, e) in enumerate(extra_offs) if extra_text[s:e] == "BOGUS")
    assert res_extra.token_advantages[7][key_tok] < -0.1
    assert res_extra.token_advantages[7][val_tok] < -0.1
    assert res_extra.token_advantages[7][colon_tok] == pytest.approx(0.0, abs=1e-9)
    # Clean rollouts' agreed tokens are NOT shifted positive/negative by the extra key.
    assert all(abs(v) < 1e-9 for v in res_extra.token_advantages[0])


def test_chunked_full_vocab_kl_matches_naive_values_and_grads() -> None:
    """Chunked exact full-vocab KL must match naive analytical KL in values and gradients."""

    torch.manual_seed(131)
    hidden_dim = 10
    vocab_size = 47
    lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
    for param in lm_head.parameters():
        param.requires_grad_(False)
    softcap = 30.0

    def project_ref(hidden_chunk: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.tanh(lm_head(hidden_chunk) / softcap) * softcap

    ref_hidden = torch.randn(2, 11, hidden_dim, dtype=torch.float32)
    ref_logits = project_ref(ref_hidden)
    base_logits = ref_logits + 0.35 * torch.randn(2, 11, vocab_size, dtype=torch.float32)
    labels = torch.tensor(
        [
            [3, 12, 0, 46, 5, 8, 9, 1, -100, -100, -100],
            [7, 4, 15, 22, 11, 2, 19, 31, 6, 1, -100],
        ],
        dtype=torch.long,
    )
    advs = torch.randn(2, 11, dtype=torch.float32)
    old_lp = torch.randn(2, 11, dtype=torch.float32) - 2.0
    mask_ref = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask_ref, 0)

    # 1. Exact value + gradient parity with compute_entropy_grad=False across checkpointed chunks.
    logits_naive = base_logits.clone().requires_grad_(True)
    lp_vocab = torch.log_softmax(logits_naive, dim=-1)
    ref_lp_vocab = torch.log_softmax(ref_logits, dim=-1)
    lp_ref = lp_vocab.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1).masked_fill(~mask_ref, 0.0)
    ent_ref = (-(lp_vocab.exp() * lp_vocab).sum(dim=-1)).masked_fill(~mask_ref, 0.0)
    kl_ref = ((lp_vocab.exp() * (lp_vocab - ref_lp_vocab)).sum(dim=-1)).masked_fill(~mask_ref, 0.0)
    loss_cfg = GrpoLossConfig(
        normalization="dr_grpo_constant", kl_estimator="full_vocab", kl_beta=0.10
    )
    naive_out = compute_dr_grpo_loss(
        log_probs=lp_ref,
        old_log_probs=old_lp,
        ref_log_probs=None,
        token_advantages=advs,
        completion_mask=mask_ref,
        config=loss_cfg,
        token_entropy=ent_ref.detach(),
        precomputed_token_kl=kl_ref,
        max_completion_tokens=16,
    )
    naive_out.loss.backward()

    logits_chunked = base_logits.clone().requires_grad_(True)
    ref_hidden_req = ref_hidden.clone().requires_grad_(True)
    lp_c, ent_c, kl_c, mask_c = decoder_token_logprobs_entropy_and_full_kl(
        logits_chunked,
        labels,
        ref_hidden_states=ref_hidden_req,
        project_ref_logits=project_ref,
        chunk_size=3,
        compute_entropy_grad=False,
    )
    assert ent_c.requires_grad is False
    assert torch.equal(mask_c, mask_ref)
    assert torch.allclose(lp_c, lp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_c, ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl_c, kl_ref, atol=1e-5, rtol=1e-5)
    chunked_out = compute_dr_grpo_loss(
        log_probs=lp_c,
        old_log_probs=old_lp,
        ref_log_probs=None,
        token_advantages=advs,
        completion_mask=mask_c,
        config=loss_cfg,
        token_entropy=ent_c,
        precomputed_token_kl=kl_c,
        max_completion_tokens=16,
    )
    chunked_out.loss.backward()
    assert logits_naive.grad is not None and logits_chunked.grad is not None
    assert torch.allclose(logits_chunked.grad, logits_naive.grad, atol=1e-5, rtol=1e-4)
    assert ref_hidden_req.grad is None
    assert chunked_out.kl_div == pytest.approx(naive_out.kl_div, abs=1e-6)

    # 2. Exact gradient parity when compute_entropy_grad=True (entropy_bonus_coef > 0).
    loss_cfg_ent = GrpoLossConfig(
        normalization="dr_grpo_constant",
        kl_estimator="full_vocab",
        kl_beta=0.10,
        entropy_bonus_coef=0.05,
    )
    logits_n2 = base_logits.clone().requires_grad_(True)
    lp_v2 = torch.log_softmax(logits_n2, dim=-1)
    lp_r2 = lp_v2.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1).masked_fill(~mask_ref, 0.0)
    ent_r2 = (-(lp_v2.exp() * lp_v2).sum(dim=-1)).masked_fill(~mask_ref, 0.0)
    kl_r2 = ((lp_v2.exp() * (lp_v2 - ref_lp_vocab)).sum(dim=-1)).masked_fill(~mask_ref, 0.0)
    compute_dr_grpo_loss(
        log_probs=lp_r2,
        old_log_probs=old_lp,
        ref_log_probs=None,
        token_advantages=advs,
        completion_mask=mask_ref,
        config=loss_cfg_ent,
        token_entropy=ent_r2,
        precomputed_token_kl=kl_r2,
        max_completion_tokens=16,
    ).loss.backward()

    logits_c2 = base_logits.clone().requires_grad_(True)
    lp_c2, ent_c2, kl_c2, mask_c2 = decoder_token_logprobs_entropy_and_full_kl(
        logits_c2,
        labels,
        ref_hidden_states=ref_hidden,
        project_ref_logits=project_ref,
        chunk_size=4,
        compute_entropy_grad=True,
    )
    assert ent_c2.requires_grad is True
    compute_dr_grpo_loss(
        log_probs=lp_c2,
        old_log_probs=old_lp,
        ref_log_probs=None,
        token_advantages=advs,
        completion_mask=mask_c2,
        config=loss_cfg_ent,
        token_entropy=ent_c2,
        precomputed_token_kl=kl_c2,
        max_completion_tokens=16,
    ).loss.backward()
    assert logits_n2.grad is not None and logits_c2.grad is not None
    assert torch.allclose(logits_c2.grad, logits_n2.grad, atol=1e-5, rtol=1e-4)

    # 3. Identical policy and reference distributions yield exact zero KL.
    _, _, kl_zero, _ = decoder_token_logprobs_entropy_and_full_kl(
        ref_logits,
        labels,
        ref_hidden_states=ref_hidden,
        project_ref_logits=project_ref,
        chunk_size=3,
    )
    assert float(kl_zero.abs().max().item()) < 1e-6

    # 4. Fail loudly when precomputed_token_kl is missing or has wrong shape.
    with pytest.raises(ValueError, match="precomputed_token_kl"):
        compute_dr_grpo_loss(
            log_probs=lp_c.detach(),
            old_log_probs=old_lp,
            ref_log_probs=None,
            token_advantages=advs,
            completion_mask=mask_c,
            config=loss_cfg,
            precomputed_token_kl=None,
        )
    with pytest.raises(ValueError, match="disagrees"):
        compute_dr_grpo_loss(
            log_probs=lp_c.detach(),
            old_log_probs=old_lp,
            ref_log_probs=None,
            token_advantages=advs,
            completion_mask=mask_c,
            config=loss_cfg,
            precomputed_token_kl=torch.zeros(2, 5),
        )


def test_full_vocab_kl_trainer_projector_and_encoder_once_backprop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-vocab KL projector, micro-batched ref hidden, and encoder-once grads match naive."""

    class _BaseModelOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    fake_modeling_outputs = types.ModuleType("transformers.modeling_outputs")
    fake_modeling_outputs.BaseModelOutput = _BaseModelOutput  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.modeling_outputs = fake_modeling_outputs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", fake_modeling_outputs)

    class _InnerSeq2Seq(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 12) -> None:
            super().__init__()
            self.enc_emb = nn.Embedding(vocab, hidden)
            self.enc_proj = nn.Linear(hidden, hidden, bias=False)
            self.dec_emb = nn.Embedding(vocab, hidden)
            self.dec_proj = nn.Linear(hidden, hidden, bias=False)

        def encode(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_dict: bool = True
        ) -> _BaseModelOutput:
            del attention_mask, return_dict
            return _BaseModelOutput(self.enc_proj(self.enc_emb(input_ids)))

        def forward(
            self,
            encoder_outputs: _BaseModelOutput,
            attention_mask: torch.Tensor,
            decoder_input_ids: torch.Tensor,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> _BaseModelOutput:
            del attention_mask, use_cache, return_dict
            pooled = encoder_outputs.last_hidden_state.mean(dim=1, keepdim=True)
            return _BaseModelOutput(self.dec_proj(self.dec_emb(decoder_input_ids) + pooled))

    class _SoftcapSeq2SeqLM(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 12, softcap: float = 30.0) -> None:
            super().__init__()
            self.model = _InnerSeq2Seq(vocab=vocab, hidden=hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            for param in self.lm_head.parameters():
                param.requires_grad_(False)
            self.config = types.SimpleNamespace(
                decoder=types.SimpleNamespace(final_logit_softcapping=softcap)
            )

        def get_encoder(self) -> Any:
            return self.model.encode

        def prepare_decoder_input_ids_from_labels(self, labels: torch.Tensor) -> torch.Tensor:
            shifted = labels.new_zeros(labels.shape)
            shifted[:, 1:] = labels[:, :-1].clamp(min=0)
            return shifted

        def forward(
            self,
            encoder_outputs: _BaseModelOutput,
            attention_mask: torch.Tensor,
            decoder_input_ids: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> types.SimpleNamespace:
            if decoder_input_ids is None:
                assert labels is not None
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
            hidden = self.model(
                encoder_outputs=encoder_outputs,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                use_cache=use_cache,
                return_dict=return_dict,
            ).last_hidden_state
            cap = self.config.decoder.final_logit_softcapping
            logits = torch.tanh(self.lm_head(hidden) / cap) * cap
            return types.SimpleNamespace(logits=logits)

    torch.manual_seed(211)
    model = _SoftcapSeq2SeqLM()
    enc_inputs = {
        "input_ids": torch.tensor([[2, 5, 7, 9, 1]], dtype=torch.long),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
    }
    labels = torch.tensor(
        [
            [3, 4, 5, 1, -100],
            [6, 7, 1, -100, -100],
            [8, 9, 10, 11, 1],
            [2, 1, -100, -100, -100],
            [12, 13, 14, 1, -100],
        ],
        dtype=torch.long,
    )
    advs = torch.randn(5, 5, dtype=torch.float32)

    inner, project_ref_logits = _resolve_decoder_lm_head_projector(model)
    assert inner is model.model

    # Compute frozen reference hidden states before perturbing policy weights.
    with torch.no_grad():
        ref_enc = model.get_encoder()(**enc_inputs, return_dict=True).last_hidden_state
        ref_h_full = _forward_decoder_hidden_states(
            model=model,
            encoder_hidden_states=ref_enc,
            encoder_attention_mask=enc_inputs["attention_mask"],
            labels=labels,
            micro_batch_size=None,
        )
        ref_h_mb = _forward_decoder_hidden_states(
            model=model,
            encoder_hidden_states=ref_enc,
            encoder_attention_mask=enc_inputs["attention_mask"],
            labels=labels,
            micro_batch_size=2,
        )
        assert torch.allclose(ref_h_full, ref_h_mb, atol=1e-6)
        direct_ref_logits = model(
            encoder_outputs=_BaseModelOutput(ref_enc.expand(5, -1, -1)),
            attention_mask=enc_inputs["attention_mask"].expand(5, -1),
            labels=labels,
        ).logits
        assert torch.allclose(project_ref_logits(ref_h_full), direct_ref_logits, atol=1e-6)

        # Perturb policy decoder weights so KL > 0 and old_lp matches perturbed policy.
        model.model.dec_proj.weight.add_(0.2)
        cur_enc = model.get_encoder()(**enc_inputs, return_dict=True).last_hidden_state
        old_lp, _, _ = _forward_decoder_logprobs(
            model=model,
            encoder_hidden_states=cur_enc,
            encoder_attention_mask=enc_inputs["attention_mask"],
            labels=labels,
            use_grad=False,
            compute_entropy=False,
        )

    loss_cfg = GrpoLossConfig(
        normalization="dr_grpo_constant", kl_estimator="full_vocab", kl_beta=0.10
    )
    model.zero_grad(set_to_none=True)
    _backward_grpo_group_encoder_once(
        model=model,
        enc_inputs=enc_inputs,
        cached_encoder_hidden=cur_enc.detach(),
        encoder_attention_mask=enc_inputs["attention_mask"],
        labels=labels,
        advs=advs,
        old_lp=old_lp,
        ref_lp=None,
        ref_hidden_states=ref_h_mb,
        project_ref_logits=project_ref_logits,
        encoder_has_trainable=True,
        micro_batch_rollouts=2,
        total_rollouts_in_step=5,
        loss_config=loss_cfg,
        max_completion_tokens=16,
    )
    enc_once_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    assert "model.enc_proj.weight" in enc_once_grads
    assert "model.dec_proj.weight" in enc_once_grads
    assert "lm_head.weight" not in enc_once_grads

    # Gold naive full-batch reference
    model.zero_grad(set_to_none=True)
    full_enc = model.get_encoder()(**enc_inputs, return_dict=True).last_hidden_state
    full_logits = model(
        encoder_outputs=_BaseModelOutput(full_enc.expand(5, -1, -1)),
        attention_mask=enc_inputs["attention_mask"].expand(5, -1),
        labels=labels,
    ).logits
    mask = labels.ne(-100)
    safe_lbl = labels.masked_fill(~mask, 0)
    lp_v = torch.log_softmax(full_logits.float(), dim=-1)
    ref_lp_v = torch.log_softmax(direct_ref_logits.float(), dim=-1)
    cur_lp = lp_v.gather(-1, safe_lbl.unsqueeze(-1)).squeeze(-1).masked_fill(~mask, 0.0)
    cur_kl = (lp_v.exp() * (lp_v - ref_lp_v)).sum(dim=-1).masked_fill(~mask, 0.0)
    naive_loss = compute_dr_grpo_loss(
        log_probs=cur_lp,
        old_log_probs=old_lp,
        ref_log_probs=None,
        token_advantages=advs,
        completion_mask=mask,
        config=loss_cfg,
        precomputed_token_kl=cur_kl,
        max_completion_tokens=16,
    ).loss
    naive_loss.backward()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert param.grad is None
            continue
        assert param.grad is not None and name in enc_once_grads
        assert torch.allclose(enc_once_grads[name], param.grad, atol=1e-5, rtol=1e-4), name

    # Fail loudly if lm_head is trainable or missing.
    model.lm_head.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="frozen, non-LoRA `lm_head`"):
        _resolve_decoder_lm_head_projector(model)
    with pytest.raises(RuntimeError, match=r"exposing `\.model` and `\.lm_head`"):
        _resolve_decoder_lm_head_projector(nn.Linear(4, 4))


def test_continued_adapter_spatial_trainability_and_deterministic_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dual-adapter RLVR enforces spatial isolation, dropout=0 override, and fail-closed checks."""

    from document_ocr.training.grpo_trainer import (
        _SFT_REF_ADAPTER_NAME,
        _apply_continued_adapter_trainability,
    )
    from document_ocr.training.spatial_config import SpatialEmbeddingConfig
    from document_ocr.training.spatial_embeddings import SpatialBBoxEncoder

    class _MockLoraLayer(nn.Module):
        def __init__(self, adapters: tuple[str, ...]) -> None:
            super().__init__()
            self.lora_A = nn.ModuleDict({a: nn.Linear(4, 2, bias=False) for a in adapters})
            self.lora_B = nn.ModuleDict({a: nn.Linear(2, 4, bias=False) for a in adapters})
            self.lora_dropout = nn.ModuleDict({a: nn.Dropout(p=0.05) for a in adapters})

    class _MockModulesToSave(nn.Module):
        def __init__(self, orig: nn.Module, copies: dict[str, nn.Module]) -> None:
            super().__init__()
            self.original_module = orig
            self.modules_to_save = nn.ModuleDict(copies)
            self.active_adapter = "policy_rl"

    fake_peft = types.ModuleType("peft")
    fake_tuners = types.ModuleType("peft.tuners")
    fake_lora = types.ModuleType("peft.tuners.lora")
    fake_layer = types.ModuleType("peft.tuners.lora.layer")
    fake_layer.LoraLayer = _MockLoraLayer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "peft.tuners", fake_tuners)
    monkeypatch.setitem(sys.modules, "peft.tuners.lora", fake_lora)
    monkeypatch.setitem(sys.modules, "peft.tuners.lora.layer", fake_layer)

    sp_cfg = SpatialEmbeddingConfig(
        projection_type="fourier_mlp",
        activation="swiglu",
        norm_type="rmsnorm",
        hidden_dim=16,
        num_layers=1,
        dropout=0.05,
        num_fourier_bands=2,
        page_embed_dim=4,
        role_embed_dim=4,
    )

    class _MockDualAdapterModel(nn.Module):
        def __init__(self, *, wrap_spatial: bool) -> None:
            super().__init__()
            adapters = ("policy_rl", _SFT_REF_ADAPTER_NAME)
            enc_text = nn.Module()
            enc_text.layers = nn.ModuleList([nn.Module()])
            enc_text.layers[0].self_attn = nn.Module()
            enc_text.layers[0].self_attn.q_proj = _MockLoraLayer(adapters)
            if wrap_spatial:
                enc_text.spatial_encoder = _MockModulesToSave(
                    SpatialBBoxEncoder(hidden_size=8, config=sp_cfg),
                    {
                        "policy_rl": SpatialBBoxEncoder(hidden_size=8, config=sp_cfg),
                        _SFT_REF_ADAPTER_NAME: SpatialBBoxEncoder(hidden_size=8, config=sp_cfg),
                    },
                )
            else:
                enc_text.spatial_encoder = SpatialBBoxEncoder(hidden_size=8, config=sp_cfg)
            dec = nn.Module()
            dec.layers = nn.ModuleList([nn.Module()])
            dec.layers[0].self_attn = nn.Module()
            dec.layers[0].self_attn.q_proj = _MockLoraLayer(adapters)
            inner = nn.Module()
            inner.encoder = nn.Module()
            inner.encoder.text_model = enc_text
            inner.decoder = dec
            self.base_model = nn.Module()
            self.base_model.model = nn.Module()
            self.base_model.model.model = inner

    enc_dec_re = r"^model\.(?:encoder\.text_model|decoder)\.layers\.[0-9]+\.self_attn\.q_proj$"
    model = _MockDualAdapterModel(wrap_spatial=True)
    matched = _apply_continued_adapter_trainability(
        model,
        policy_adapter_name="policy_rl",
        target_modules_regex=enc_dec_re,
        train_spatial_encoder=True,
        lora_dropout=0.0,
        spatial_dropout=0.0,
    )
    assert len(matched) == 2

    sp_wrap = model.base_model.model.model.encoder.text_model.spatial_encoder
    assert all(p.requires_grad for p in sp_wrap.modules_to_save["policy_rl"].parameters())
    ref_sp = sp_wrap.modules_to_save[_SFT_REF_ADAPTER_NAME]
    assert all(not p.requires_grad for p in ref_sp.parameters())
    assert all(not p.requires_grad for p in sp_wrap.original_module.parameters())
    for copy_mod in (
        sp_wrap.modules_to_save["policy_rl"],
        ref_sp,
        sp_wrap.original_module,
    ):
        assert copy_mod.config.dropout == 0.0
        for sub in copy_mod.modules():
            if isinstance(sub, nn.Dropout):
                assert sub.p == 0.0

    # Fail loudly if train_spatial_encoder=True yet spatial_encoder is not in modules_to_save.
    unwrapped = _MockDualAdapterModel(wrap_spatial=False)
    with pytest.raises(RuntimeError, match="requires the SFT adapter to include 'spatial_encoder'"):
        _apply_continued_adapter_trainability(
            unwrapped,
            policy_adapter_name="policy_rl",
            target_modules_regex=enc_dec_re,
            train_spatial_encoder=True,
            lora_dropout=0.0,
            spatial_dropout=0.0,
        )


class _SubtokenMockTokenizer:
    """Splits text into word, digit-run, space-prefixed word, and punctuation tokens."""

    _TOK_RE = re.compile(
        r'":"|","|":\{"|":\["|"\},|"\]\}|"\]|"\}|\{"|\[\{"|\}\]|\}\}|'
        r' [A-Za-z]+| [0-9]+| ,|[A-Za-z]+|[0-9]+|\S'
    )

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        padding: bool = False,
        truncation: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        del add_special_tokens, padding, truncation
        offsets = [(m.start(), m.end()) for m in self._TOK_RE.finditer(text)]
        out: dict[str, Any] = {"input_ids": list(range(200, 200 + len(offsets)))}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _reference_r34_with_delivery_agent() -> dict[str, Any]:
    target = _reference_r33_target(with_containers=True)
    target["bookingNumber"] = "ST216672"
    target["parties"]["deliveryAgent"] = {
        "name": "NILE LOGISTICS SERVICES",
        "addressLine": "PLOT 12, INDUSTRIAL ZONE, CAIRO, EGYPT",
        "country": "EGYPT",
        "contactDetails": {
            "phoneNumbers": ["+20 2 22681234"],
            "emailAddresses": ["OPS@NILELOGISTICS.COM"],
        },
    }
    return target


def test_v2d_soft_ned_field_f1_and_span_credit_ordering_and_atomic_strictness() -> None:
    """Soft NED eliminates omission drift on free-text OCR strings while keeping atomics binary."""

    with pytest.raises(ValueError, match="soft_string_max_partial_credit"):
        GrpoRewardWeightsConfig(
            soft_string_match_threshold=0.7,
            soft_string_max_partial_credit=0.7,
        )

    task = get_training_task(R34_TASK)
    tok = _SubtokenMockTokenizer()
    ref_obj = task.canonicalize(_reference_r34_with_delivery_agent())
    ref_text = task.serialize_target(ref_obj)

    v2d_rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.32,
        cargo_relation_f1=0.32,
        category_f1=0.32,
        exact_match=0.0,
        hallucination_penalty=0.0,
        soft_string_match_threshold=0.5,
        soft_string_max_partial_credit=0.85,
    )
    v2d_span = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.15,
        span_weight=0.85,
        correct_leaf_reward=1.0,
        wrong_leaf_reward=-1.0,
        hallucinated_leaf_reward=-1.0,
        extra_key_leaf_reward=-1.0,
        soft_partial_leaf_max_reward=0.65,
        attribute_missing_recall_to_structural_tokens=False,
        localize_schema_errors=True,
        mask_shared_leaf_tokens=True,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )

    near_miss_obj = json.loads(ref_text)
    near_miss_obj["parties"]["deliveryAgent"]["addressLine"] = (
        "PLOT 12, INDUSTRIAL ZONE, CAIRO , EGYPT"
    )
    near_miss_obj["parties"]["deliveryAgent"]["contactDetails"]["phoneNumbers"] = [
        "+20 2 22681234 EXT 9"
    ]
    near_miss_obj["parties"]["deliveryAgent"]["contactDetails"]["emailAddresses"] = [
        "OPS@NILELOGISTICS.CO"
    ]
    near_miss_text = json.dumps(near_miss_obj, separators=(",", ":"))

    partial_obj = json.loads(ref_text)
    partial_obj["parties"]["deliveryAgent"]["addressLine"] = "PLOT 12, INDUSTRIAL ZONE"
    partial_text = json.dumps(partial_obj, separators=(",", ":"))

    omit_addr_obj = json.loads(ref_text)
    del omit_addr_obj["parties"]["deliveryAgent"]["addressLine"]
    omit_addr_text = json.dumps(omit_addr_obj, separators=(",", ":"))

    garbage_obj = json.loads(ref_text)
    garbage_obj["parties"]["deliveryAgent"]["addressLine"] = "ZZZZZ"
    garbage_text = json.dumps(garbage_obj, separators=(",", ":"))

    omit_da_obj = json.loads(ref_text)
    del omit_da_obj["parties"]["deliveryAgent"]
    omit_da_text = json.dumps(omit_da_obj, separators=(",", ":"))

    # 1. Exact > Near-miss (address+phone+email) > Omit DA; Exact > Partial > Omit > Garbage > Inv.
    s_exact = score_rollout(
        generated_text=ref_text,
        reference_text=ref_text,
        raw_source_text="",  # hallucination_penalty=0.0 skips OCR substring check completely.
        task=task,
        weights=v2d_rewards,
    )
    s_near = score_rollout(
        generated_text=near_miss_text,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )
    s_partial = score_rollout(
        generated_text=partial_text,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )
    s_omit_addr = score_rollout(
        generated_text=omit_addr_text,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )
    s_garbage = score_rollout(
        generated_text=garbage_text,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )
    s_omit_da = score_rollout(
        generated_text=omit_da_text,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )
    s_invalid = score_rollout(
        generated_text='{"billOfLadingNumber":',
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )

    assert s_exact.total_reward == pytest.approx(1.0, abs=1e-9)
    assert s_exact.hallucination_rate == 0.0 and not s_exact.ungrounded_paths
    assert s_exact.total_reward > s_near.total_reward > s_omit_da.total_reward
    assert (
        s_exact.total_reward
        > s_partial.total_reward
        > s_omit_addr.total_reward
        > s_garbage.total_reward
        > s_invalid.total_reward
        == 0.0
    )

    # 2. Atomic fields stay strictly binary (1-char mismatch in sealNumbers gets 0 soft TP).
    bad_seal_obj = json.loads(ref_text)
    bad_seal_obj["containerInformation"][1]["sealNumbers"] = ["SL9989"]
    bad_seal_text = json.dumps(bad_seal_obj, separators=(",", ":"))
    omit_seal_obj = json.loads(ref_text)
    del omit_seal_obj["containerInformation"][1]["sealNumbers"]
    omit_seal_text = json.dumps(omit_seal_obj, separators=(",", ":"))
    s_bad_seal = score_rollout(
        generated_text=bad_seal_text,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )
    s_omit_seal = score_rollout(
        generated_text=omit_seal_text,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        weights=v2d_rewards,
    )
    # Wrong atomic seal gets 0.0 TP (strictly worse than omitting it!).
    assert s_bad_seal.field_f1 < s_omit_seal.field_f1

    # 3. Attempting deliveryAgent (with near-miss address/phone/email) gets POSITIVE span credit
    #    on both keys and values when siblings omit deliveryAgent!
    gens = [near_miss_text, omit_da_text]
    counts = [len(tok(g)["input_ids"]) + 1 for g in gens]
    res = compute_group_advantages(
        generated_texts=gens,
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=v2d_rewards,
        span_config=v2d_span,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False),
    )
    assert res.sequence_advantages[0] > 0.0
    assert res.sequence_advantages[1] < 0.0
    offs0 = tok(near_miss_text, return_offsets_mapping=True)["offset_mapping"]
    addr_key_idx = next(
        i for i, (s, e) in enumerate(offs0) if near_miss_text[s:e] == "addressLine"
    )
    addr_val_idx = next(i for i, (s, e) in enumerate(offs0) if near_miss_text[s:e] == "PLOT")
    assert res.token_advantages[0][addr_key_idx] > 0.0
    assert res.token_advantages[0][addr_val_idx] > 0.0

    # 4. Extra deliveryAgent absent from GT gets extra_key_leaf_reward=-1.0 on key+value.
    extra_res = compute_group_advantages(
        generated_texts=[omit_da_text, ref_text],
        completion_token_counts=[
            len(tok(omit_da_text)["input_ids"]) + 1,
            len(tok(ref_text)["input_ids"]) + 1,
        ],
        reference_text=omit_da_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=v2d_rewards,
        span_config=v2d_span,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False),
    )
    assert extra_res.sequence_advantages[0] > 0.0
    assert extra_res.sequence_advantages[1] < 0.0
    offs_ref = tok(ref_text, return_offsets_mapping=True)["offset_mapping"]
    da_key_idx = next(i for i, (s, e) in enumerate(offs_ref) if ref_text[s:e] == "addressLine")
    da_val_idx = next(i for i, (s, e) in enumerate(offs_ref) if ref_text[s:e] == "PLOT")
    assert extra_res.token_advantages[1][da_key_idx] < -0.1
    assert extra_res.token_advantages[1][da_val_idx] < -0.1


def test_v2d_localize_schema_errors_overrides_soft_credit_and_ignores_cascading_wrappers() -> None:
    """Pydantic ValidationError locs and frozen-vocab violations localize onto offending leaves."""

    base_task = get_training_task(R34_TASK)
    task = base_task.bind_constraints(
        RelationExplicitTaskConstraints(
            schemaVersion=1,
            task=R34_TASK,
            basePromptSchemaSha256=base_task.base_prompt_schema_sha256(),
            targetSchemaSha256=sha256_bytes(canonical_json_bytes(base_task.target_schema())),
            packageRegistrySha256="0" * 64,
            containerRegistrySha256="0" * 64,
            packageCategoryTokens=("PACKAGE_BAG",),
            containerCategoryTokens=("GENERAL_PURPOSE",),
        )
    )

    tok = _SubtokenMockTokenizer()
    ref_obj = task.canonicalize(_reference_r34_with_delivery_agent())
    ref_text = task.serialize_target(ref_obj)

    v2d_rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.32,
        cargo_relation_f1=0.32,
        category_f1=0.32,
        exact_match=0.0,
        hallucination_penalty=0.0,
        soft_string_match_threshold=0.5,
        soft_string_max_partial_credit=0.85,
    )
    span_only_cfg = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.0,
        span_weight=1.0,
        correct_leaf_reward=1.0,
        wrong_leaf_reward=-1.0,
        extra_key_leaf_reward=-1.0,
        soft_partial_leaf_max_reward=0.65,
        attribute_missing_recall_to_structural_tokens=False,
        localize_schema_errors=True,
        mask_shared_leaf_tokens=False,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )

    # (a) Email in addressLine has high NED (~0.70 >= 0.5) yet violates schema -> forced -1.0!
    email_addr_obj = json.loads(ref_text)
    email_addr_obj["parties"]["deliveryAgent"]["addressLine"] = (
        "PLOT 12, INDUSTRIAL ZONE, CAIRO, EGYPT INFO@NILE.COM"
    )
    email_addr_text = json.dumps(email_addr_obj, separators=(",", ":"))
    omit_addr_obj = json.loads(ref_text)
    del omit_addr_obj["parties"]["deliveryAgent"]["addressLine"]
    omit_addr_text = json.dumps(omit_addr_obj, separators=(",", ":"))

    # Contrast email-polluted addressLine directly against omitting addressLine: schema violation
    # MUST force wrong_leaf_reward (-1.0 < 0.0 baseline -> negative!), never positive soft credit.
    res_email = compute_group_advantages(
        generated_texts=[email_addr_text, omit_addr_text],
        completion_token_counts=[
            len(tok(email_addr_text)["input_ids"]) + 1,
            len(tok(omit_addr_text)["input_ids"]) + 1,
        ],
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=v2d_rewards,
        span_config=span_only_cfg,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False),
    )
    assert res_email.rollout_scores[0].schema_valid == 0.0
    offs_em = tok(email_addr_text, return_offsets_mapping=True)["offset_mapping"]
    email_tok = next(i for i, (s, e) in enumerate(offs_em) if email_addr_text[s:e] == " INFO")
    assert res_email.token_advantages[0][email_tok] < -0.05

    # (b) Bad equipmentIdentifier on container 1 must NOT carpet-bomb container 0 via too_short.
    bad_ctr_obj = json.loads(ref_text)
    bad_ctr_obj["containerInformation"][1]["equipmentIdentifier"] = "BAD123"
    bad_ctr_text = json.dumps(bad_ctr_obj, separators=(",", ":"))
    res_ctr = compute_group_advantages(
        generated_texts=[ref_text, bad_ctr_text],
        completion_token_counts=[
            len(tok(ref_text)["input_ids"]) + 1,
            len(tok(bad_ctr_text)["input_ids"]) + 1,
        ],
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=v2d_rewards,
        span_config=span_only_cfg,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False),
    )
    assert res_ctr.rollout_scores[1].schema_valid == 0.0
    offs_bc = tok(bad_ctr_text, return_offsets_mapping=True)["offset_mapping"]
    good_ctr0_tok = next(i for i, (s, e) in enumerate(offs_bc) if bad_ctr_text[s:e] == "MSCU")
    bad_ctr1_tok = next(i for i, (s, e) in enumerate(offs_bc) if bad_ctr_text[s:e] == "BAD")
    assert res_ctr.token_advantages[1][good_ctr0_tok] == pytest.approx(0.0, abs=1e-9)
    assert res_ctr.token_advantages[1][bad_ctr1_tok] < -0.2

    # (c) Out-of-vocabulary typeCategory localizes strictly onto typeCategory.
    bad_cat_obj = json.loads(ref_text)
    bad_cat_obj["containerInformation"][0]["typeCategory"] = "NOT_A_REAL_CATEGORY"
    bad_cat_text = json.dumps(bad_cat_obj, separators=(",", ":"))
    res_cat = compute_group_advantages(
        generated_texts=[ref_text, bad_cat_text],
        completion_token_counts=[
            len(tok(ref_text)["input_ids"]) + 1,
            len(tok(bad_cat_text)["input_ids"]) + 1,
        ],
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=v2d_rewards,
        span_config=span_only_cfg,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False),
    )
    assert res_cat.rollout_scores[1].schema_valid == 0.0
    offs_cat = tok(bad_cat_text, return_offsets_mapping=True)["offset_mapping"]
    bad_cat_tok = next(i for i, (s, e) in enumerate(offs_cat) if bad_cat_text[s:e] == "NOT")
    assert res_cat.token_advantages[1][bad_cat_tok] < -0.1


def test_v2d_mask_shared_leaf_tokens_isolates_diff_and_handles_truncation_deletions() -> None:
    """Group-common LCP/LCS masking zeros shared tokens while handling truncation/deletions."""

    task = get_training_task(R34_TASK)
    tok = _SubtokenMockTokenizer()
    ref_obj = task.canonicalize(_reference_r34_with_delivery_agent())
    ref_text = task.serialize_target(ref_obj)

    v2d_rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.32,
        cargo_relation_f1=0.32,
        category_f1=0.32,
        exact_match=0.0,
        hallucination_penalty=0.0,
        soft_string_match_threshold=0.5,
        soft_string_max_partial_credit=0.85,
    )
    span_cfg = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.0,
        span_weight=1.0,
        correct_leaf_reward=1.0,
        wrong_leaf_reward=-1.0,
        extra_key_leaf_reward=-1.0,
        soft_partial_leaf_max_reward=0.65,
        attribute_missing_recall_to_structural_tokens=False,
        localize_schema_errors=True,
        mask_shared_leaf_tokens=True,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )

    def _run_pair(wrong_text: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        gens = [ref_text, wrong_text]
        counts = [len(tok(g)["input_ids"]) + 1 for g in gens]
        res = compute_group_advantages(
            generated_texts=gens,
            completion_token_counts=counts,
            reference_text=ref_text,
            raw_source_text="",
            task=task,
            tokenizer=tok,
            reward_config=v2d_rewards,
            span_config=span_cfg,
            advantage_config=GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False),
        )
        assert not res.skipped_zero_variance
        assert sum(sum(row) for row in res.token_advantages) == pytest.approx(0.0, abs=1e-6)
        nz_pair: list[list[tuple[str, float]]] = []
        for g_idx, g_text in enumerate(gens):
            offs = tok(g_text, return_offsets_mapping=True)["offset_mapping"]
            nz_pair.append(
                [
                    (g_text[s:e], res.token_advantages[g_idx][t_idx])
                    for t_idx, (s, e) in enumerate(offs)
                    if abs(res.token_advantages[g_idx][t_idx]) > 1e-9
                ]
            )
        return nz_pair[0], nz_pair[1]

    # (a) Middle punctuation error in long address: ONLY `,` vs ` ,` are non-zero!
    comma_obj = json.loads(ref_text)
    comma_obj["parties"]["deliveryAgent"]["addressLine"] = (
        "PLOT 12, INDUSTRIAL ZONE, CAIRO , EGYPT"
    )
    nz_good, nz_bad = _run_pair(json.dumps(comma_obj, separators=(",", ":")))
    assert [s for s, _ in nz_good] == [","]
    assert [s for s, _ in nz_bad] == [" ,"]
    assert nz_good[0][1] > 0.0 and nz_bad[0][1] < 0.0

    # (b) Pure suffix truncation ("Sokhna Port" vs "Sokhna"): shared "Sokhna" in exact is 0.0,
    #     " Port" gets +, and truncated boundary "Sokhna" gets -!
    trunc_obj = json.loads(ref_text)
    trunc_obj["route"]["portOfDischarge"]["name"] = "Sokhna"
    nz_good, nz_bad = _run_pair(json.dumps(trunc_obj, separators=(",", ":")))
    assert [s for s, _ in nz_good] == [" Port"]
    assert [s for s, _ in nz_bad] == ["Sokhna"]
    assert nz_good[0][1] > 0.0 and nz_bad[0][1] < 0.0

    # (c) Pure prefix insertion ("ST216672" vs "DC20-ST216672"): shared "216672" (both) and "ST"
    #     (wrong) are 0.0; "DC","20","-" get -, causal boundary "ST" on exact gets +!
    pref_obj = json.loads(ref_text)
    pref_obj["bookingNumber"] = "DC20-ST216672"
    nz_good, nz_bad = _run_pair(json.dumps(pref_obj, separators=(",", ":")))
    assert [s for s, _ in nz_good] == ["ST"]
    assert [s for s, _ in nz_bad] == ["DC", "20", "-"]
    assert nz_good[0][1] > 0.0 and all(v < 0.0 for _, v in nz_bad)

    # (d) Pure middle insertion ("COTTON YARN" vs "COTTON RAW YARN"): shared "COTTON" is 0.0 on
    #     both; " RAW" gets -, causal divergence token " YARN" on exact gets +!
    mid_obj = json.loads(ref_text)
    mid_obj["goodsItemDetails"][0]["description"] = "COTTON RAW YARN"
    nz_good, nz_bad = _run_pair(json.dumps(mid_obj, separators=(",", ":")))
    assert [s for s, _ in nz_good] == [" YARN"]
    assert [s for s, _ in nz_bad] == [" RAW"]
    assert nz_good[0][1] > 0.0 and nz_bad[0][1] < 0.0

    # (e) Key-presence contrast (4 emit vs 4 omit deliveryAgent.addressLine): LCP/LCS must NOT
    #     mask emitting rollouts even though all 4 emitters share the exact same value tokens!
    omit_addr_obj = json.loads(ref_text)
    del omit_addr_obj["parties"]["deliveryAgent"]["addressLine"]
    omit_addr_text = json.dumps(omit_addr_obj, separators=(",", ":"))
    gens_pres = [ref_text] * 4 + [omit_addr_text] * 4
    counts_pres = [len(tok(g)["input_ids"]) + 1 for g in gens_pres]
    res_pres = compute_group_advantages(
        generated_texts=gens_pres,
        completion_token_counts=counts_pres,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=v2d_rewards,
        span_config=span_cfg,
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False),
    )
    ref_offs = tok(ref_text, return_offsets_mapping=True)["offset_mapping"]
    key_tok = next(i for i, (s, e) in enumerate(ref_offs) if ref_text[s:e] == "addressLine")
    val_tok = next(i for i, (s, e) in enumerate(ref_offs) if ref_text[s:e] == "PLOT")
    assert res_pres.token_advantages[0][key_tok] > 0.05
    assert res_pres.token_advantages[0][val_tok] > 0.05


def test_v2d_span_aware_zero_variance_rescues_complementary_leaf_errors() -> None:
    """Tied scalar rewards with complementary leaf errors must NOT be skipped under Span-Dr.GRPO."""

    task = get_training_task(R34_TASK)
    tok = _SubtokenMockTokenizer()
    ref_obj = task.canonicalize(_reference_r33_target(with_containers=False))
    ref_text = task.serialize_target(ref_obj)

    err_shipper = json.loads(ref_text)
    err_shipper["parties"]["shipper"]["country"] = "GERMANY"
    err_shipper_text = json.dumps(err_shipper, separators=(",", ":"))

    err_consignee = json.loads(ref_text)
    err_consignee["parties"]["consignee"]["country"] = "FRANCE"
    err_consignee_text = json.dumps(err_consignee, separators=(",", ":"))

    rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.32,
        cargo_relation_f1=0.32,
        category_f1=0.32,
        exact_match=0.0,
        hallucination_penalty=0.0,
        soft_string_match_threshold=0.5,
        soft_string_max_partial_credit=0.85,
    )
    span_on = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.15,
        span_weight=0.85,
        attribute_missing_recall_to_structural_tokens=False,
        localize_schema_errors=True,
        mask_shared_leaf_tokens=True,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )
    adv_cfg = GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False)

    # 1. Complementary errors have identical scalar reward (range_r == 0.0), yet contrasting leaves!
    gens = [err_shipper_text, err_consignee_text]
    counts = [len(tok(g)["input_ids"]) + 1 for g in gens]
    res = compute_group_advantages(
        generated_texts=gens,
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_on,
        advantage_config=adv_cfg,
    )
    assert res.reward_range == pytest.approx(0.0, abs=1e-12)
    assert not res.skipped_zero_variance
    assert res.sequence_advantages == (0.0, 0.0)

    offs0 = tok(err_shipper_text, return_offsets_mapping=True)["offset_mapping"]
    offs1 = tok(err_consignee_text, return_offsets_mapping=True)["offset_mapping"]
    ger_idx = next(i for i, (s, e) in enumerate(offs0) if err_shipper_text[s:e] == "GERMANY")
    egy_idx = next(i for i, (s, e) in enumerate(offs0) if err_shipper_text[s:e] == "EGYPT")
    ind_idx = next(i for i, (s, e) in enumerate(offs1) if err_consignee_text[s:e] == "INDIA")
    fra_idx = next(i for i, (s, e) in enumerate(offs1) if err_consignee_text[s:e] == "FRANCE")
    assert res.token_advantages[0][ger_idx] < -0.5
    assert res.token_advantages[0][egy_idx] > 0.5
    assert res.token_advantages[1][ind_idx] > 0.5
    assert res.token_advantages[1][fra_idx] < -0.5

    # 2. Byte-identical rollouts still skip cleanly.
    res_ident = compute_group_advantages(
        generated_texts=[ref_text, ref_text],
        completion_token_counts=[len(tok(ref_text)["input_ids"]) + 1] * 2,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_on,
        advantage_config=adv_cfg,
    )
    assert res_ident.skipped_zero_variance

    # 3. Pure scalar Dr. GRPO (span disabled) skips the tied complementary pair.
    res_no_span = compute_group_advantages(
        generated_texts=gens,
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=GrpoSpanCreditConfig(enabled=False),
        advantage_config=adv_cfg,
    )
    assert res_no_span.skipped_zero_variance


def test_v2e_composite_metric_span_routing_amplifies_rel_and_cat_preserving_zero_mean() -> None:
    """CompF1-routed span attribution must amplify RelF1/CatF1 leaves while keeping zero-mean."""

    task = get_training_task(R34_TASK)
    tok = _SubtokenMockTokenizer()
    ref_obj = task.canonicalize(_reference_r33_target(with_containers=True))
    ref_text = task.serialize_target(ref_obj)

    # 1. Wrong package typeCategory (CatF1 leaf) vs wrong ordinary field (portOfLoading.name).
    wrong_cat = json.loads(ref_text)
    wrong_cat["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["typeCategory"] = (
        "PACKAGE_CARTON"
    )
    wrong_cat_text = json.dumps(wrong_cat, separators=(",", ":"))

    wrong_ord = json.loads(ref_text)
    wrong_ord["route"]["portOfLoading"]["name"] = "CHENNAI"
    wrong_ord_text = json.dumps(wrong_ord, separators=(",", ":"))

    # 2. Wrong splitGoodsPlacement.packageQuantity (RelF1 leaf).
    wrong_rel = json.loads(ref_text)
    wrong_rel["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"] = 999
    wrong_rel_text = json.dumps(wrong_rel, separators=(",", ":"))

    rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.32,
        cargo_relation_f1=0.32,
        category_f1=0.32,
        exact_match=0.0,
        hallucination_penalty=0.0,
        soft_string_match_threshold=0.5,
        soft_string_max_partial_credit=0.85,
    )
    span_off = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.0,
        span_weight=1.0,
        attribute_missing_recall_to_structural_tokens=False,
        localize_schema_errors=True,
        mask_shared_leaf_tokens=True,
        route_composite_metrics_to_spans=False,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )
    span_on = span_off.model_copy(update={"route_composite_metrics_to_spans": True})
    adv_cfg = GrpoAdvantageConfig(
        mode="dr_grpo", factored_signal_centering=False, advantage_clip=3.0
    )

    # Pair A: Category contrast (1 winner vs 7 losers -> tests asymmetric split + symmetric cap!).
    cat_gens = [ref_text] + [wrong_cat_text] * 7
    cat_counts = [len(tok(g)["input_ids"]) + 1 for g in cat_gens]
    res_cat_off = compute_group_advantages(
        generated_texts=cat_gens,
        completion_token_counts=cat_counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_off,
        advantage_config=adv_cfg,
    )
    res_cat_on = compute_group_advantages(
        generated_texts=cat_gens,
        completion_token_counts=cat_counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_on,
        advantage_config=adv_cfg,
    )
    # Amplified category leaf strictly exceeds unrouted baseline and preserves exact zero-mean!
    assert sum(res_cat_on.token_advantages[0]) > sum(res_cat_off.token_advantages[0]) * 1.4
    assert sum(sum(row) for row in res_cat_on.token_advantages) == pytest.approx(0.0, abs=1e-5)
    assert max(abs(v) for row in res_cat_on.token_advantages for v in row) <= 3.0 + 1e-9

    # Pair B: Ordinary field leaf MUST stay bit-for-bit identical under route_composite_metrics!
    ord_gens = [ref_text, wrong_ord_text]
    ord_counts = [len(tok(g)["input_ids"]) + 1 for g in ord_gens]
    res_ord_off = compute_group_advantages(
        generated_texts=ord_gens,
        completion_token_counts=ord_counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_off,
        advantage_config=adv_cfg,
    )
    res_ord_on = compute_group_advantages(
        generated_texts=ord_gens,
        completion_token_counts=ord_counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_on,
        advantage_config=adv_cfg,
    )
    assert res_ord_on.token_advantages == res_ord_off.token_advantages

    # Pair C: Cargo-relation leaf (`splitGoodsPlacement.packageQuantity`) gets amplified credit!
    rel_gens = [ref_text, wrong_rel_text]
    rel_counts = [len(tok(g)["input_ids"]) + 1 for g in rel_gens]
    res_rel_off = compute_group_advantages(
        generated_texts=rel_gens,
        completion_token_counts=rel_counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_off,
        advantage_config=adv_cfg,
    )
    res_rel_on = compute_group_advantages(
        generated_texts=rel_gens,
        completion_token_counts=rel_counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_on,
        advantage_config=adv_cfg,
    )
    assert sum(res_rel_on.token_advantages[0]) > sum(res_rel_off.token_advantages[0]) * 1.5
    assert sum(sum(row) for row in res_rel_on.token_advantages) == pytest.approx(0.0, abs=1e-5)

    # Pair D: Extra hallucinated `splitGoodsPlacement.packageQuantity` (absent in GT) gets
    # amplified negative span penalty relative to unrouted baseline!
    ref_no_qty = json.loads(ref_text)
    del ref_no_qty["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"]
    ref_no_qty_text = task.serialize_target(task.canonicalize(ref_no_qty))
    extra_qty_gens = [ref_no_qty_text, ref_text]
    extra_qty_counts = [len(tok(g)["input_ids"]) + 1 for g in extra_qty_gens]
    res_ex_off = compute_group_advantages(
        generated_texts=extra_qty_gens,
        completion_token_counts=extra_qty_counts,
        reference_text=ref_no_qty_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_off,
        advantage_config=adv_cfg,
    )
    res_ex_on = compute_group_advantages(
        generated_texts=extra_qty_gens,
        completion_token_counts=extra_qty_counts,
        reference_text=ref_no_qty_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_on,
        advantage_config=adv_cfg,
    )
    assert sum(res_ex_on.token_advantages[1]) < sum(res_ex_off.token_advantages[1]) * 1.5


def test_v2e_composite_metric_span_routing_inactive_relations_on_zero_container_doc() -> None:
    """0-container breakbulk doc must keep relation unit at 0 while still routing CatF1."""

    task = get_training_task(R34_TASK)
    tok = _SubtokenMockTokenizer()
    ref_obj = task.canonicalize(_reference_r33_target(with_containers=False))
    ref_text = task.serialize_target(ref_obj)
    wrong_pkg = json.loads(ref_text)
    wrong_pkg["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["typeCategory"] = (
        "PACKAGE_CARTON"
    )
    wrong_pkg_text = json.dumps(wrong_pkg, separators=(",", ":"))

    rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.32,
        cargo_relation_f1=0.32,
        category_f1=0.32,
        exact_match=0.0,
        hallucination_penalty=0.0,
    )
    span_off = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.0,
        span_weight=1.0,
        attribute_missing_recall_to_structural_tokens=False,
        mask_shared_leaf_tokens=True,
        route_composite_metrics_to_spans=False,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )
    span_on = span_off.model_copy(update={"route_composite_metrics_to_spans": True})
    adv_cfg = GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False)

    gens = [ref_text, wrong_pkg_text]
    counts = [len(tok(g)["input_ids"]) + 1 for g in gens]
    res_off = compute_group_advantages(
        generated_texts=gens,
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_off,
        advantage_config=adv_cfg,
    )
    res_on = compute_group_advantages(
        generated_texts=gens,
        completion_token_counts=counts,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_on,
        advantage_config=adv_cfg,
    )
    assert sum(res_on.token_advantages[0]) > sum(res_off.token_advantages[0]) * 1.5
    assert sum(sum(row) for row in res_on.token_advantages) == pytest.approx(0.0, abs=1e-5)


def test_v2f_key_aligned_reward_eliminates_omission_bias_across_all_signals() -> None:
    """`set_metric_mode='key_aligned'` enforces exact R(wrong)==R(omit) symmetry on GT-present
    fields, categories, and relations while penalizing extra hallucinated keys and rewarding
    soft partial credit strictly above omission."""

    task = get_training_task(R34_TASK)
    ref_raw = _reference_r33_target(with_containers=True)
    ref_raw["parties"]["shipper"]["addressLine"] = "123 PORT ROAD, MUMBAI, INDIA"
    ref_obj = task.canonicalize(ref_raw)
    ref_text = task.serialize_target(ref_obj)

    # 1. Container sizeCategory: wrong value vs omitted value vs extra container
    wrong_size = json.loads(ref_text)
    wrong_size["containerInformation"][0]["sizeCategory"] = "FORTY_FOOT_STANDARD_HEIGHT"
    omit_size = json.loads(ref_text)
    del omit_size["containerInformation"][0]["sizeCategory"]

    # 2. Cargo splitGoodsPlacement.packageQuantity: wrong qty vs omitted qty
    wrong_qty = json.loads(ref_text)
    wrong_qty["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"] = 999
    omit_qty = json.loads(ref_text)
    del omit_qty["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"]

    # 3. Free-text field: completely wrong vs omitted vs soft near-miss vs extra field
    wrong_addr = json.loads(ref_text)
    wrong_addr["parties"]["shipper"]["addressLine"] = "ZZZZZ UNRELATED 00000"
    omit_addr = json.loads(ref_text)
    del omit_addr["parties"]["shipper"]["addressLine"]
    soft_addr = json.loads(ref_text)
    soft_addr["parties"]["shipper"]["addressLine"] = (
        soft_addr["parties"]["shipper"]["addressLine"] + " X"
    )
    extra_field = json.loads(ref_text)
    extra_field["bookingNumber"] = "EXTRA999"

    weights_key = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.0,
        field_f1=0.34,
        cargo_relation_f1=0.33,
        category_f1=0.33,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
        soft_string_match_threshold=0.5,
        soft_string_max_partial_credit=0.85,
    )
    weights_tuple = weights_key.model_copy(update={"set_metric_mode": "tuple_set"})

    def _sc(obj: dict[str, Any], w: GrpoRewardWeightsConfig) -> Any:
        return score_rollout(
            generated_text=json.dumps(obj, separators=(",", ":")),
            reference_text=ref_text,
            raw_source_text="",
            task=task,
            weights=w,
        )

    # Under legacy tuple_set, omitting sizeCategory STRICTLY beats emitting wrong sizeCategory!
    assert _sc(omit_size, weights_tuple).category_f1 > _sc(wrong_size, weights_tuple).category_f1
    assert _sc(omit_qty, weights_tuple).cargo_relation_f1 > _sc(
        wrong_qty, weights_tuple
    ).cargo_relation_f1

    # Under key_aligned: exact Bayes symmetry R(wrong) == R(omit) across all 3 signals!
    sc_ws = _sc(wrong_size, weights_key)
    sc_os = _sc(omit_size, weights_key)
    assert sc_ws.category_f1 == pytest.approx(sc_os.category_f1, abs=1e-12)
    assert sc_ws.field_f1 == pytest.approx(sc_os.field_f1, abs=1e-12)
    assert sc_ws.total_reward == pytest.approx(sc_os.total_reward, abs=1e-12)

    sc_wq = _sc(wrong_qty, weights_key)
    sc_oq = _sc(omit_qty, weights_key)
    assert sc_wq.cargo_relation_f1 == pytest.approx(sc_oq.cargo_relation_f1, abs=1e-12)
    assert sc_wq.total_reward == pytest.approx(sc_oq.total_reward, abs=1e-12)

    sc_wa = _sc(wrong_addr, weights_key)
    sc_oa = _sc(omit_addr, weights_key)
    sc_sa = _sc(soft_addr, weights_key)
    sc_ex = _sc(extra_field, weights_key)
    sc_gt = _sc(json.loads(ref_text), weights_key)
    assert sc_wa.field_f1 == pytest.approx(sc_oa.field_f1, abs=1e-12)
    assert sc_oa.field_f1 < sc_sa.field_f1 < sc_gt.field_f1 <= 1.0
    assert sc_ex.field_f1 < sc_gt.field_f1


def test_v2f_zero_omission_pressure_and_bounded_composite_multiplier() -> None:
    """`wrong_leaf_reward=0.0` + `key_aligned` eliminates omission pressure when 0/G rollouts
    hit exact, and `composite_metric_max_multiplier` bounds N_C=1 category span leverage."""

    task = get_training_task(R34_TASK)
    tok = _SubtokenMockTokenizer()
    ref_raw = _reference_r33_target(with_containers=False)
    ref_raw["parties"]["shipper"]["addressLine"] = "123 PORT ROAD, MUMBAI, INDIA"
    ref_obj = task.canonicalize(ref_raw)
    ref_text = task.serialize_target(ref_obj)

    wrong_pkg = json.loads(ref_text)
    wrong_pkg["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["typeCategory"] = (
        "PACKAGE_CARTON"
    )
    wrong_text = json.dumps(wrong_pkg, separators=(",", ":"))

    omit_addr = json.loads(ref_text)
    del omit_addr["parties"]["shipper"]["addressLine"]
    omit_addr_text = json.dumps(omit_addr, separators=(",", ":"))
    wrong_addr = json.loads(ref_text)
    wrong_addr["parties"]["shipper"]["addressLine"] = "TOTALLY WRONG ADDRESS 99999"
    wrong_addr_text = json.dumps(wrong_addr, separators=(",", ":"))

    rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.0,
        field_f1=0.34,
        cargo_relation_f1=0.33,
        category_f1=0.33,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
    )
    span_cfg = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.15,
        span_weight=0.85,
        correct_leaf_reward=1.0,
        wrong_leaf_reward=0.0,
        extra_key_leaf_reward=-1.0,
        hallucinated_leaf_reward=-1.0,
        attribute_missing_recall_to_structural_tokens=False,
        mask_shared_leaf_tokens=True,
        route_composite_metrics_to_spans=True,
        composite_metric_max_multiplier=2.5,
        leaf_length_normalization="sqrt",
        zero_mean_group_span_advantages=True,
    )
    adv_cfg = GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False)

    # 6 wrong vs 2 omit on a GT-present field: ZERO omission advantage!
    gens_omit = [wrong_addr_text] * 6 + [omit_addr_text] * 2
    counts_omit = [len(tok(g)["input_ids"]) + 1 for g in gens_omit]
    res_omit = compute_group_advantages(
        generated_texts=gens_omit,
        completion_token_counts=counts_omit,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_cfg,
        advantage_config=adv_cfg,
    )
    assert res_omit.skipped_zero_variance is True
    assert all(all(v == 0.0 for v in row) for row in res_omit.token_advantages)

    # Bounded composite multiplier on 0-container N_C=1 doc stays <= uncapped & zero-mean.
    span_uncapped = span_cfg.model_copy(
        update={"composite_metric_max_multiplier": None, "global_weight": 0.0, "span_weight": 1.0}
    )
    span_capped = span_uncapped.model_copy(update={"composite_metric_max_multiplier": 2.0})
    gens_cat = [ref_text, wrong_text]
    counts_cat = [len(tok(g)["input_ids"]) + 1 for g in gens_cat]
    res_unc = compute_group_advantages(
        generated_texts=gens_cat,
        completion_token_counts=counts_cat,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_uncapped,
        advantage_config=adv_cfg,
    )
    res_cap = compute_group_advantages(
        generated_texts=gens_cat,
        completion_token_counts=counts_cat,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_capped,
        advantage_config=adv_cfg,
    )
    assert max(abs(v) for v in res_cap.token_advantages[0]) < max(
        abs(v) for v in res_unc.token_advantages[0]
    )
    assert sum(sum(row) for row in res_cap.token_advantages) == pytest.approx(0.0, abs=1e-5)


def test_v2f_direct_completion_ids_offsets_immune_to_non_canonical_bpe_splits() -> None:
    """`build_offsets_from_token_ids` preserves exact token-to-char alignment when sampled
    `completion_ids` emit non-canonical BPE splits (e.g. `['\\\\', '\"']` instead of `'\\\\\"'`)."""

    class _NonCanonicalMockTok:
        eos_token_id = 1
        pad_token_id = 0

        def __init__(self) -> None:
            self.all_special_ids = [0, 1]
            self.id_to_piece = {
                10: '{"a":"',
                11: "24",
                12: "\\",
                13: '"',
                14: '\\"',  # canonical merged token
                15: 'OD","b":"',
                16: "OK",
                17: '"}',
            }

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(
                self.id_to_piece[i]
                for i in ids
                if not (skip_special_tokens and i in self.all_special_ids)
            )

    tok = _NonCanonicalMockTok()
    # Non-canonical sampled sequence splits '\"' into TWO tokens (12, 13) -> length 8 (with EOS).
    non_canon_ids = [10, 11, 12, 13, 15, 16, 17, 1]
    text, offsets = build_offsets_from_token_ids(non_canon_ids, tok)
    assert text == '{"a":"24\\"OD","b":"OK"}'
    assert len(offsets) == len(non_canon_ids)
    assert text[offsets[2][0] : offsets[2][1]] == "\\"
    assert text[offsets[3][0] : offsets[3][1]] == '"'
    assert text[offsets[5][0] : offsets[5][1]] == "OK"
    assert offsets[7] == (len(text), len(text))


def test_v2f_luffy_off_policy_leaf_guidance_targets_zero_discovery_only_and_prevents_skip() -> None:
    """LUFFY guidance activates strictly on 0/G missed GT leaves, leaves >=1/G leaves untouched,
    includes key tokens when omitted, and prevents zero-variance skipping on unanimous errors."""

    class _DecodableSubtokenMockTokenizer(_SubtokenMockTokenizer):
        eos_token_id = 999999
        pad_token_id = 0

        def __init__(self) -> None:
            self.all_special_ids = [0, 999999]
            self._piece_to_id: dict[str, int] = {}
            self._id_to_piece: dict[int, str] = {}

        def _intern(self, piece: str) -> int:
            if piece not in self._piece_to_id:
                idx = len(self._piece_to_id) + 10
                self._piece_to_id[piece] = idx
                self._id_to_piece[idx] = piece
            return self._piece_to_id[piece]

        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            base = super().__call__(text, return_offsets_mapping=True)
            offsets = base["offset_mapping"]
            ids = [self._intern(text[a:b]) for a, b in offsets]
            return {"input_ids": ids, "offset_mapping": offsets}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(
                self._id_to_piece[i]
                for i in ids
                if not (skip_special_tokens and i in self.all_special_ids)
            )

    task = get_training_task(R34_TASK)
    tok = _DecodableSubtokenMockTokenizer()
    ref_raw = _reference_r33_target(with_containers=False)
    ref_raw["parties"]["shipper"]["addressLine"] = "123 PORT ROAD, MUMBAI, INDIA"
    ref_raw["transport"] = {"vesselName": "MAERSK DENVER"}
    ref_obj = task.canonicalize(ref_raw)
    ref_text = task.serialize_target(ref_obj)
    ref_ids = [*tok(ref_text)["input_ids"], tok.eos_token_id]

    # Case 1: All 4 rollouts unanimously omit `shipper.addressLine` AND put wrong `vesselName`!
    bad = json.loads(ref_text)
    del bad["parties"]["shipper"]["addressLine"]
    bad["transport"]["vesselName"] = "WRONG VESSEL"
    bad_text = json.dumps(bad, separators=(",", ":"))
    bad_ids = [*tok(bad_text)["input_ids"], tok.eos_token_id]

    rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.0,
        field_f1=0.5,
        cargo_relation_f1=0.25,
        category_f1=0.25,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
    )
    span_cfg = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.15,
        span_weight=0.85,
        correct_leaf_reward=1.0,
        wrong_leaf_reward=0.0,
        extra_key_leaf_reward=-1.0,
        hallucinated_leaf_reward=-1.0,
        attribute_missing_recall_to_structural_tokens=False,
        mask_shared_leaf_tokens=True,
        route_composite_metrics_to_spans=True,
        composite_metric_max_multiplier=3.0,
    )
    adv_cfg = GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False)
    luffy_cfg = GrpoOffPolicyGuidanceConfig(enabled=True, max_discovery_rate=0.0, shaping_gamma=0.1)

    res = compute_group_advantages(
        generated_texts=[bad_text] * 4,
        completion_token_counts=[len(bad_ids)] * 4,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_cfg,
        advantage_config=adv_cfg,
        completion_ids=[bad_ids] * 4,
        off_policy_config=luffy_cfg,
        reference_token_ids=ref_ids,
    )
    assert res.skipped_zero_variance is False
    assert res.off_policy_targets is not None
    assert set(res.off_policy_targets.guided_paths) == {
        "$.documentPatch.parties.shipper.addressLine",
        "$.documentPatch.transport.vesselName",
    }
    assert res.off_policy_targets.active_token_count > 0
    # Omitted leaf guides its key `"addressLine"`; present-key wrong leaf skips `"vesselName"` key.
    _, ref_offs = build_offsets_from_token_ids(ref_ids, tok)
    active_pieces = [
        ref_text[ref_offs[i][0] : ref_offs[i][1]]
        for i, w in enumerate(res.off_policy_targets.token_weights)
        if w > 0.0
    ]
    assert "addressLine" in active_pieces
    assert "vesselName" not in active_pieces

    # Case 2: If 1 of 4 rollouts matches `vesselName`, LUFFY drops it and guides only `addressLine`.
    partial = json.loads(bad_text)
    partial["transport"]["vesselName"] = ref_obj["transport"]["vesselName"]
    partial_text = json.dumps(partial, separators=(",", ":"))
    partial_ids = [*tok(partial_text)["input_ids"], tok.eos_token_id]
    res2 = compute_group_advantages(
        generated_texts=[partial_text, bad_text, bad_text, bad_text],
        completion_token_counts=[len(partial_ids), len(bad_ids), len(bad_ids), len(bad_ids)],
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_cfg,
        advantage_config=adv_cfg,
        completion_ids=[partial_ids, bad_ids, bad_ids, bad_ids],
        off_policy_config=luffy_cfg,
        reference_token_ids=ref_ids,
    )
    assert res2.off_policy_targets is not None
    assert res2.off_policy_targets.guided_paths == ("$.documentPatch.parties.shipper.addressLine",)


def test_v2f_luffy_loss_exact_shaping_gradient_and_encoder_once_backward() -> None:
    """Verify exact LUFFY policy-shaping derivative `-w * p * gamma / (p + gamma)^2` and
    end-to-end gradient flow into both encoder and decoder in `_backward_grpo_group_encoder_once`.
    """

    gamma = 0.1
    probs = torch.tensor([[0.05, 0.10, 0.50, 0.90]], dtype=torch.float32)
    log_p = torch.log(probs).detach().requires_grad_(True)
    weights = torch.tensor([[0.0, 0.8, 0.4, 0.0]], dtype=torch.float32)
    mask = torch.ones_like(weights, dtype=torch.bool)
    loss_cfg = GrpoLossConfig(normalization="dr_grpo_constant", constant_normalizer_tokens=4)

    out = compute_luffy_off_policy_loss(
        log_probs=log_p,
        token_weights=weights,
        completion_mask=mask,
        config=loss_cfg,
        shaping_gamma=gamma,
    )
    out.loss.backward()
    assert out.active_tokens == 2
    assert out.mean_target_prob == pytest.approx(0.30, abs=1e-6)
    expected_grad = -(weights * probs * gamma / ((probs + gamma) ** 2)) / 4.0
    assert torch.allclose(log_p.grad, expected_grad, atol=1e-6)


def test_v2f_constrained_decoding_config_validation_and_factory_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`vllm_server + constrained_decoding` fails closed, and `constrained_factory` attaches
    per-batch `LogitsProcessorList` in both rollout sampling and greedy evaluation."""

    with pytest.raises(ValueError, match="constrained_decoding"):
        GrpoRolloutConfig(
            backend="vllm_server",
            vllm_base_url="http://127.0.0.1:8000",
            constrained_decoding=True,
        )

    class _BaseModelOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class _LogitsProcessorList(list):
        pass

    class _StoppingCriteriaList(list):
        pass

    fake_mo = types.ModuleType("transformers.modeling_outputs")
    fake_mo.BaseModelOutput = _BaseModelOutput  # type: ignore[attr-defined]
    fake_tf = types.ModuleType("transformers")
    fake_tf.modeling_outputs = fake_mo  # type: ignore[attr-defined]
    fake_tf.LogitsProcessorList = _LogitsProcessorList  # type: ignore[attr-defined]
    fake_tf.StoppingCriteriaList = _StoppingCriteriaList  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", fake_mo)

    seen_batch_sizes: list[int] = []

    class _MockFactory:
        def make_logits_processor(self, *, batch_size: int, device: Any) -> Any:
            del device
            seen_batch_sizes.append(batch_size)
            return ("mock_proc", batch_size)

    class _MockTok:
        pad_token_id = 0
        eos_token_id = 1
        bos_token_id = 2

        def batch_decode(self, seqs: Any, skip_special_tokens: bool = True) -> list[str]:
            del skip_special_tokens
            return ['{"billOfLadingNumber":"A"}' for _ in range(len(seqs))]

    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(decoder_start_token_id=2)
            self.saw_logits_processor = False

        def get_encoder(self) -> Any:
            def _enc(input_ids: torch.Tensor, **kwargs: Any) -> _BaseModelOutput:
                del kwargs
                return _BaseModelOutput(input_ids.unsqueeze(-1).float().expand(-1, -1, 4).clone())

            return _enc

        def generate(self, **kwargs: Any) -> torch.Tensor:
            lp = kwargs.get("logits_processor")
            if lp is not None and len(lp) == 1:
                self.saw_logits_processor = True
            bs = int(kwargs["encoder_outputs"].last_hidden_state.shape[0])
            return torch.tensor([[2, 5, 1] for _ in range(bs)], dtype=torch.long)

    ex = GrpoPromptExample(
        document_id="doc_1",
        raw_source_text="x",
        input_text="x",
        reference_text='{"billOfLadingNumber":"A"}',
        input_ids=(5, 6),
        attention_mask=(1, 1),
    )
    model = _MockModel()
    generate_batched_group_rollouts_encoder_once(
        model=model,
        tokenizer=_MockTok(),
        examples=[ex],
        rollout_cfg=GrpoRolloutConfig(
            group_size=3,
            enable_repetition_loop_stopping=False,
            constrained_decoding=True,
        ),
        device=torch.device("cpu"),
        constrained_factory=_MockFactory(),
    )
    assert model.saw_logits_processor is True
    assert seen_batch_sizes == [3]


def test_v2f_llguidance_logits_processor_handles_early_stopped_pad_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-row StoppingCriteria pads finished rows with `pad_token_id` while peers continue;
    `LlguidanceSeq2SeqLogitsProcessor` must mark them finished instead of calling consume_token."""

    consumed_log: list[int] = []

    class _FakeMatcher:
        def __init__(self, tok: Any, grm: str) -> None:
            del tok, grm

        def is_error(self) -> bool:
            return False

        def get_error(self) -> str:
            return "bad token"

    fake_llg = types.ModuleType("llguidance")
    fake_llg.LLMatcher = _FakeMatcher  # type: ignore[attr-defined]
    fake_llg.LLTokenizer = object  # type: ignore[attr-defined]
    fake_llg.LLExecutor = object  # type: ignore[attr-defined]
    fake_hf = types.ModuleType("llguidance.hf")
    fake_torch = types.ModuleType("llguidance.torch")

    def _alloc(bs: int, vocab: int) -> torch.Tensor:
        return torch.zeros((bs, (vocab + 31) // 32), dtype=torch.int32)

    def _consume(executor: Any, pairs: list[tuple[Any, int]]) -> list[bool]:
        del executor
        out: list[bool] = []
        for _, tid in pairs:
            consumed_log.append(tid)
            out.append(tid != 99)
        return out

    def _fill(executor: Any, pairs: list[tuple[Any, int]], bm: torch.Tensor) -> None:
        del executor
        for _, row in pairs:
            bm[row].fill_(-1)

    fake_torch.allocate_token_bitmask = _alloc  # type: ignore[attr-defined]
    fake_torch.consume_token_par = _consume  # type: ignore[attr-defined]
    fake_torch.fill_next_token_bitmask_par = _fill  # type: ignore[attr-defined]

    fake_tf = types.ModuleType("transformers")
    fake_tf.LogitsProcessor = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "llguidance", fake_llg)
    monkeypatch.setitem(sys.modules, "llguidance.hf", fake_hf)
    monkeypatch.setitem(sys.modules, "llguidance.torch", fake_torch)
    monkeypatch.delitem(sys.modules, "document_ocr.training.constrained_decoding", raising=False)
    from document_ocr.training.constrained_decoding import LlguidanceSeq2SeqLogitsProcessor

    ll_tok = types.SimpleNamespace(vocab_size=64)
    proc = LlguidanceSeq2SeqLogitsProcessor(
        ll_tokenizer=ll_tok,
        grammar="{}",
        executor=object(),
        batch_size=2,
        eos_token_id=1,
        pad_token_id=0,
        device=torch.device("cpu"),
    )
    # Step 0: initial decoder_start token; no token consumed yet.
    proc(torch.tensor([[2], [2]]), torch.zeros((2, 64)))
    assert consumed_log == []
    # Step 1: row 0 emits token 7; row 1 was stopped by repetition guard and padded with pad=0.
    proc(torch.tensor([[2, 7], [2, 0]]), torch.zeros((2, 64)))
    assert consumed_log == [7]
    assert proc.finished == [False, True]
    # Step 2: illegal non-stop token 99 on active row 0 STILL fails loudly!
    with pytest.raises(RuntimeError, match="llguidance rejected generated token on row 0"):
        proc(torch.tensor([[2, 7, 99], [2, 0, 0]]), torch.zeros((2, 64)))


class _CharTokenizer:
    """Exact 1-char-per-token tokenizer for deterministic char-level span tests."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        padding: bool = False,
        truncation: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict[str, Any]:
        del add_special_tokens, padding, truncation, return_offsets_mapping
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_v2g_config_rejects_factored_with_coarse_structural_recall() -> None:
    """`factored_presence_value_credit` replaces coarse structural recall; reject both on."""

    with pytest.raises(ValueError, match="factored_presence_value_credit cannot be combined"):
        GrpoSpanCreditConfig(
            factored_presence_value_credit=True,
            attribute_missing_recall_to_structural_tokens=True,
        )

    valid_cfg = GrpoSpanCreditConfig(
        factored_presence_value_credit=True,
        attribute_missing_recall_to_structural_tokens=False,
        enable_soft_partial_spans=False,
        span_positive_weight=0.5,
        wrong_leaf_reward=0.0,
        leaf_length_normalization="linear",
    )
    assert valid_cfg.factored_presence_value_credit is True
    assert valid_cfg.enable_soft_partial_spans is False
    assert valid_cfg.span_positive_weight == 0.5


def test_v2g_factored_stage1_penalizes_exact_premature_array_close_zero_sum() -> None:
    """Omitting container #2 penalizes only premature `]` and rewards only opening `,`."""

    task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
    tok = _CharTokenizer()
    ref_obj = {
        "billOfLadingNumber": "BL900",
        "negotiability": "non_negotiable",
        "parties": {"shipper": {"name": "ACME CORP"}},
        "containerInformation": [
            {
                "equipmentIdentifier": "CSQU3054383",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            },
            {
                "equipmentIdentifier": "BEAU4971573",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            },
        ],
    }
    omit_obj = {
        "billOfLadingNumber": "BL900",
        "negotiability": "non_negotiable",
        "parties": {"shipper": {"name": "ACME CORP"}},
        "containerInformation": [ref_obj["containerInformation"][0]],
    }
    ref_text = json.dumps(ref_obj, separators=(",", ":"))
    omit_text = json.dumps(omit_obj, separators=(",", ":"))
    raw_ocr = "BL900 ACME CORP CSQU3054383 BEAU4971573 40HC"

    res = compute_group_advantages(
        generated_texts=[ref_text, omit_text],
        completion_token_counts=[len(ref_text), len(omit_text)],
        reference_text=ref_text,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(
            json_valid=0.0,
            schema_valid=0.04,
            field_f1=0.32,
            cargo_relation_f1=0.32,
            category_f1=0.32,
            exact_match=0.0,
            hallucination_penalty=0.0,
            set_metric_mode="key_aligned",
        ),
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            extra_key_leaf_reward=-1.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
    )

    adv_emit, adv_omit = res.token_advantages
    # Emitting rollout: ONLY the opening `,` before container #2 gets positive credit.
    pos_idxs = [i for i, v in enumerate(adv_emit) if v > 1e-12]
    assert len(pos_idxs) == 1
    assert ref_text[pos_idxs[0]] == ","
    assert ref_text[pos_idxs[0] : pos_idxs[0] + 24] == ',{"equipmentIdentifier":'
    # Verify interior value characters of BEAU4971573 received ZERO spurious sharpening!
    val_idx = ref_text.index("BEAU4971573")
    assert all(abs(adv_emit[j]) <= 1e-12 for j in range(val_idx, val_idx + len("BEAU4971573")))

    # Omitting rollout: ONLY the premature `]` closing containerInformation gets negative credit!
    neg_idxs = [i for i, v in enumerate(adv_omit) if v < -1e-12]
    assert len(neg_idxs) == 1
    assert omit_text[neg_idxs[0]] == "]"

    # Exact zero-sum conservation across emitting and omitting rollouts!
    assert abs(sum(adv_emit) + sum(adv_omit)) < 1e-9
    assert adv_emit[pos_idxs[0]] > 0.0
    assert adv_omit[neg_idxs[0]] < 0.0


def test_v2g_factored_stage1_object_key_omission_hits_next_key_or_close_brace() -> None:
    """Omitting `deliveryAgent` hits `forwardingAgent` when present, else closing `}`."""

    task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
    tok = _CharTokenizer()
    ref_obj = {
        "billOfLadingNumber": "BL901",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
            "deliveryAgent": {"name": "GAMMA AGENT", "country": "EGYPT"},
        },
    }
    omit_close_obj = {
        "billOfLadingNumber": "BL901",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
        },
    }
    ref_text = json.dumps(ref_obj, separators=(",", ":"))
    omit_text = json.dumps(omit_close_obj, separators=(",", ":"))
    raw_ocr = "BL901 ALPHA SHIP BETA CONS GAMMA AGENT EGYPT"

    res = compute_group_advantages(
        generated_texts=[ref_text, omit_text],
        completion_token_counts=[len(ref_text), len(omit_text)],
        reference_text=ref_text,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(
            json_valid=0.0,
            schema_valid=0.04,
            field_f1=0.96,
            cargo_relation_f1=0.0,
            category_f1=0.0,
            exact_match=0.0,
            hallucination_penalty=0.0,
            set_metric_mode="key_aligned",
        ),
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
    )
    adv_emit, adv_omit = res.token_advantages
    # Positive credit lands strictly on `deliveryAgent` key characters (not GAMMA AGENT or EGYPT!)
    pos_chars = "".join(ref_text[i] for i, v in enumerate(adv_emit) if v > 1e-12)
    assert pos_chars == "deliveryAgent"
    # Negative credit lands strictly on the `}` closing `parties` (the second-to-last `}`!)
    neg_idxs = [i for i, v in enumerate(adv_omit) if v < -1e-12]
    assert len(neg_idxs) == 1
    assert omit_text[neg_idxs[0]] == "}"
    assert neg_idxs[0] == len(omit_text) - 2
    assert abs(sum(adv_emit) + sum(adv_omit)) < 1e-9

    # Also test skipping `forwardingAgent` while emitting later schema sibling `deliveryAgent`
    # (R34 schema order: shipper, consignee, notifyParties, forwardingAgent, deliveryAgent):
    ref_both = {
        "billOfLadingNumber": "BL901",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
            "forwardingAgent": {"name": "DELTA FWD"},
            "deliveryAgent": {"name": "GAMMA AGENT", "country": "EGYPT"},
        },
    }
    omit_fwd_keep_da = {
        "billOfLadingNumber": "BL901",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
            "deliveryAgent": {"name": "GAMMA AGENT", "country": "EGYPT"},
        },
    }
    t_both = json.dumps(ref_both, separators=(",", ":"))
    t_skip = json.dumps(omit_fwd_keep_da, separators=(",", ":"))
    res_skip = compute_group_advantages(
        generated_texts=[t_both, t_skip],
        completion_token_counts=[len(t_both), len(t_skip)],
        reference_text=t_both,
        raw_source_text=raw_ocr + " DELTA FWD",
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(
            json_valid=0.0,
            schema_valid=0.04,
            field_f1=0.96,
            cargo_relation_f1=0.0,
            category_f1=0.0,
            exact_match=0.0,
            hallucination_penalty=0.0,
            set_metric_mode="key_aligned",
        ),
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
    )
    neg_skip = [i for i, v in enumerate(res_skip.token_advantages[1]) if v < -1e-12]
    assert len(neg_skip) == 1
    assert t_skip[neg_skip[0] : neg_skip[0] + 15] == '"deliveryAgent"'
    assert abs(sum(res_skip.token_advantages[0]) + sum(res_skip.token_advantages[1])) < 1e-9


def test_v2g_factored_stage2_emitter_conditioned_binary_nosoft_and_nsr_damping() -> None:
    """Stage-2 value contrast must condition strictly on emitters, mask shared tokens even when
    1 sibling omits, treat near-misses strictly binary when `enable_soft_partial_spans=False`,
    and apply `span_positive_weight` cleanly for NSR damping."""

    task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
    tok = _CharTokenizer()
    ref_obj = {
        "billOfLadingNumber": "BL902",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {
                "name": "DELTA CORP",
                "addressLine": "123 HARBOR ROAD PORT CITY",
            }
        },
    }
    near_miss_obj = {
        "billOfLadingNumber": "BL902",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {
                "name": "DELTA CORP",
                "addressLine": "123 HARBOR ROAD PORT CITT",  # 1-char typo (sim=0.96)
            }
        },
    }
    omit_addr_obj = {
        "billOfLadingNumber": "BL902",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {
                "name": "DELTA CORP",
            }
        },
    }
    t_ok = json.dumps(ref_obj, separators=(",", ":"))
    t_bad = json.dumps(near_miss_obj, separators=(",", ":"))
    t_omit = json.dumps(omit_addr_obj, separators=(",", ":"))
    raw_ocr = "BL902 DELTA CORP 123 HARBOR ROAD PORT CITY PORT CITT"

    rew_cfg = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.96,
        cargo_relation_f1=0.0,
        category_f1=0.0,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
        soft_string_match_threshold=0.5,
        soft_string_max_partial_credit=0.85,
    )
    res_sym = compute_group_advantages(
        generated_texts=[t_ok, t_bad, t_omit],
        completion_token_counts=[len(t_ok), len(t_bad), len(t_omit)],
        reference_text=t_ok,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=rew_cfg,
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            span_positive_weight=1.0,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
    )
    adv_ok, adv_bad, adv_omit = res_sym.token_advantages
    # Shared prefix "123 HARBOR ROAD PORT CIT" must be masked to 0.0 on BOTH emitters.
    shared_start = t_ok.index("123 HARBOR ROAD PORT CIT")
    assert all(
        abs(adv_ok[j]) <= 1e-12
        for j in range(shared_start, shared_start + len("123 HARBOR ROAD PORT CIT"))
    )
    # Differing character 'Y' vs 'T' receives strict binary +0.5 / -0.5!
    y_idx = t_ok.index("CITY") + 3
    t_idx = t_bad.index("CITT") + 3
    assert adv_ok[y_idx] == pytest.approx(0.5, abs=1e-6)
    assert adv_bad[t_idx] == pytest.approx(-0.5, abs=1e-6)
    # Near-miss emitter STILL receives positive Stage-1 credit on key `addressLine`!
    key_idx = t_bad.index("addressLine")
    assert adv_bad[key_idx] > 0.0
    # Overall Stage-1 + Stage-2 is strictly zero-sum!
    assert abs(sum(adv_ok) + sum(adv_bad) + sum(adv_omit)) < 1e-9

    # Now test NSR damping (`span_positive_weight=0.5` and `0.0`):
    res_half = compute_group_advantages(
        generated_texts=[t_ok, t_bad, t_omit],
        completion_token_counts=[len(t_ok), len(t_bad), len(t_omit)],
        reference_text=t_ok,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=rew_cfg,
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            span_positive_weight=0.5,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
    )
    assert res_half.token_advantages[0][y_idx] == pytest.approx(0.25, abs=1e-6)
    assert res_half.token_advantages[1][t_idx] == pytest.approx(-0.5, abs=1e-6)

    res_nsr = compute_group_advantages(
        generated_texts=[t_ok, t_bad, t_omit],
        completion_token_counts=[len(t_ok), len(t_bad), len(t_omit)],
        reference_text=t_ok,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=rew_cfg,
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            span_positive_weight=0.0,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
    )
    # Stage-2 Value positive credit is damped strictly to 0.0 under span_positive_weight=0.0,
    # while Stage-2 negative stays -0.5 AND Stage-1 Presence remains strictly zero-sum symmetric
    # (preventing asymmetric negative hammering on closing delimiters `}` / `]`).
    assert res_nsr.token_advantages[0][y_idx] == pytest.approx(0.0, abs=1e-9)
    assert res_nsr.token_advantages[1][t_idx] == pytest.approx(-0.5, abs=1e-6)
    key_start_ok = t_ok.index("addressLine")
    key_end_ok = key_start_ok + len("addressLine")
    key_start_bad = t_bad.index("addressLine")
    key_end_bad = key_start_bad + len("addressLine")
    stage1_pos_mass = sum(res_nsr.token_advantages[0][key_start_ok:key_end_ok]) + sum(
        res_nsr.token_advantages[1][key_start_bad:key_end_bad]
    )
    stage1_neg_mass = sum(res_nsr.token_advantages[2])
    assert stage1_pos_mass > 0.5
    assert stage1_neg_mass < -0.5
    assert abs(stage1_pos_mass + stage1_neg_mass) < 1e-9


def test_v2g_factored_preserves_valid_seq_adv_isolation_on_invalid_sibling() -> None:
    """When 1 rollout has invalid JSON and 2 valid siblings tie on reward, valid siblings must
    NOT get inflated positive global advantages from the invalid sibling."""

    task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
    tok = _CharTokenizer()
    ref_obj = {
        "billOfLadingNumber": "BL903",
        "negotiability": "non_negotiable",
        "parties": {"shipper": {"name": "OMEGA"}},
    }
    t_ok = json.dumps(ref_obj, separators=(",", ":"))
    t_inv = '{"billOfLadingNumber":"BL903",'  # truncated invalid JSON
    raw_ocr = "BL903 OMEGA"

    res = compute_group_advantages(
        generated_texts=[t_ok, t_ok, t_inv],
        completion_token_counts=[len(t_ok), len(t_ok), len(t_inv)],
        reference_text=t_ok,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=GrpoRewardWeightsConfig(
            json_valid=0.0,
            schema_valid=0.04,
            field_f1=0.96,
            cargo_relation_f1=0.0,
            category_f1=0.0,
            exact_match=0.0,
            hallucination_penalty=0.0,
            set_metric_mode="key_aligned",
        ),
        span_config=GrpoSpanCreditConfig(
            global_weight=0.25,
            span_weight=0.75,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
    )
    # Valid siblings tied at 1.0 -> valid_seq_adv == 0.0 -> zero global inflation!
    assert all(abs(v) <= 1e-12 for v in res.token_advantages[0])
    assert all(abs(v) <= 1e-12 for v in res.token_advantages[1])
    # Invalid sibling gets negative syntax window penalty
    assert sum(res.token_advantages[2]) < 0.0


def test_stage1_symmetric_extra_presence_credit_and_greedy_error_focus() -> None:
    """Verify mirror Stage-1b extra-key closing-token credit and `greedy_error_focus` filtering."""

    task = get_training_task(R34_TASK)
    tok = _CharTokenizer()
    ref_obj = {
        "billOfLadingNumber": "BL910",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
        },
    }
    extra_da_obj = {
        "billOfLadingNumber": "BL910",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
            "deliveryAgent": {"name": "NOISE AGENT"},
        },
    }
    t_clean = json.dumps(ref_obj, separators=(",", ":"))
    t_extra = json.dumps(extra_da_obj, separators=(",", ":"))
    raw_ocr = "BL910 ALPHA SHIP BETA CONS NOISE AGENT"

    rew_cfg = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.96,
        cargo_relation_f1=0.0,
        category_f1=0.0,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
    )

    # 1. Symmetric mirror Stage-1b extra-key presence contrast (greedy_idx=0 has extra -> fires!).
    res_mirror = compute_group_advantages(
        generated_texts=[t_extra, t_clean],
        completion_token_counts=[len(t_extra), len(t_clean)],
        reference_text=t_clean,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=rew_cfg,
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            stage1_presence_weight=0.5,
            symmetric_extra_presence_credit=True,
            greedy_error_focus=True,
            span_positive_weight=0.5,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
        greedy_idx=0,
    )
    adv_ex, adv_cl = res_mirror.token_advantages
    # Extra emitter penalized on `deliveryAgent` key; clean sibling rewarded on closing `}`!
    neg_chars = "".join(t_extra[i] for i, v in enumerate(adv_ex) if v < -1e-12)
    pos_idxs = [i for i, v in enumerate(adv_cl) if v > 1e-12]
    assert neg_chars == "deliveryAgent"
    assert len(pos_idxs) == 1
    assert t_clean[pos_idxs[0]] == "}"
    # Strictly zero-sum symmetric & scaled by stage1_presence_weight=0.5 (not span_positive_weight).
    assert abs(sum(adv_ex) + sum(adv_cl)) < 1e-9
    assert sum(adv_cl) == pytest.approx(0.25, abs=1e-6)
    assert sum(adv_ex) == pytest.approx(-0.25, abs=1e-6)

    # 2. When greedy_idx=0 is ALREADY clean (`t_clean`), greedy_error_focus skips the noisy sample!
    res_skip_noise = compute_group_advantages(
        generated_texts=[t_clean, t_extra],
        completion_token_counts=[len(t_clean), len(t_extra)],
        reference_text=t_clean,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=rew_cfg,
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            stage1_presence_weight=0.5,
            symmetric_extra_presence_credit=True,
            greedy_error_focus=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
        greedy_idx=0,
    )
    assert all(abs(v) <= 1e-12 for row in res_skip_noise.token_advantages for v in row)

    # 3. Passing greedy_error_focus=True without greedy_idx must fail loudly.
    with pytest.raises(ValueError, match="greedy_error_focus=True requires greedy_idx"):
        compute_group_advantages(
            generated_texts=[t_clean, t_extra],
            completion_token_counts=[len(t_clean), len(t_extra)],
            reference_text=t_clean,
            raw_source_text=raw_ocr,
            task=task,
            tokenizer=tok,
            reward_config=rew_cfg,
            span_config=GrpoSpanCreditConfig(
                attribute_missing_recall_to_structural_tokens=False,
                factored_presence_value_credit=True,
                greedy_error_focus=True,
            ),
            advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
        )


def test_compute_token_diff_dpo_weights_symmetry_and_hunk_normalization() -> None:
    """Token-diff DPO weights must be zero on unchanged tokens, symmetric, and hunk-normalized."""

    # Identical sequences -> None.
    assert compute_token_diff_dpo_weights([1, 2, 3], [1, 2, 3]) is None

    # Single replace hunk: [10, 20, 30, 40] vs [10, 99, 98, 40]
    rep = compute_token_diff_dpo_weights([10, 20, 30, 40], [10, 99, 98, 40])
    assert rep is not None
    assert rep.num_hunks == 1
    assert rep.win_weights == pytest.approx((0.0, 0.5, 0.5, 0.0))
    assert rep.lose_weights == pytest.approx((0.0, 0.5, 0.5, 0.0))

    # Exact insert/delete mirror symmetry with boundary_weight=0.25 and boundary_weight=0.0.
    ins = compute_token_diff_dpo_weights([1, 2, 3, 4], [1, 4], boundary_weight=0.25)
    dele = compute_token_diff_dpo_weights([1, 4], [1, 2, 3, 4], boundary_weight=0.25)
    assert ins is not None and dele is not None
    assert ins.win_weights == pytest.approx(dele.lose_weights)
    assert ins.lose_weights == pytest.approx(dele.win_weights)
    assert ins.win_weights == pytest.approx((0.0, 0.5, 0.5, 0.0))
    assert ins.lose_weights == pytest.approx((0.0, 0.25))

    ins_nobnd = compute_token_diff_dpo_weights([1, 2, 3, 4], [1, 4], boundary_weight=0.0)
    assert ins_nobnd is not None
    assert ins_nobnd.lose_weights == pytest.approx((0.0, 0.0))
    assert ins_nobnd.active_lose_tokens == 0

    # Two hunks with normalize_by_hunks=True vs False + max_hunks cutoff.
    two_norm = compute_token_diff_dpo_weights(
        [1, 2, 3, 4, 5], [1, 9, 3, 8, 5], normalize_by_hunks=True
    )
    two_raw = compute_token_diff_dpo_weights(
        [1, 2, 3, 4, 5], [1, 9, 3, 8, 5], normalize_by_hunks=False
    )
    assert two_norm is not None and two_raw is not None
    assert two_norm.num_hunks == 2
    assert sum(two_norm.win_weights) == pytest.approx(1.0)
    assert sum(two_raw.win_weights) == pytest.approx(2.0)
    assert compute_token_diff_dpo_weights([1, 2, 3, 4, 5], [1, 9, 3, 8, 5], max_hunks=1) is None


def test_compute_span_dpo_loss_gradients_kl_and_self_limiting_damping() -> None:
    """Span-DPO loss must yield exact signed gradients on differing tokens and self-limit."""

    loss_cfg = GrpoLossConfig(
        normalization="dr_grpo_constant",
        constant_normalizer_tokens=10,
        kl_beta=0.0,
        kl_estimator="k3",
    )
    win_lp = torch.tensor([[-0.5, -1.2, -0.3]], requires_grad=True)
    lose_lp = torch.tensor([[-0.5, -0.4, -0.3]], requires_grad=True)
    ref_w = win_lp.detach().clone()
    ref_l = lose_lp.detach().clone()
    w_wt = torch.tensor([[0.0, 1.0, 0.0]])
    l_wt = torch.tensor([[0.0, 1.0, 0.0]])
    mask = torch.tensor([[True, True, True]])

    out0 = compute_span_dpo_loss(
        win_log_probs=win_lp,
        lose_log_probs=lose_lp,
        ref_win_log_probs=ref_w,
        ref_lose_log_probs=ref_l,
        win_weights=w_wt,
        lose_weights=l_wt,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.5,
        rpo_nll_weight=0.0,
        loss_config=loss_cfg,
    )
    assert out0.margin == pytest.approx(0.0, abs=1e-6)
    assert out0.dpo_loss == pytest.approx(0.693147, abs=1e-5)
    out0.loss.backward()
    assert win_lp.grad is not None and lose_lp.grad is not None
    # Unchanged tokens (0 and 2) receive EXACT 0.0 gradient!
    assert win_lp.grad[0, 0].item() == pytest.approx(0.0, abs=1e-9)
    assert win_lp.grad[0, 2].item() == pytest.approx(0.0, abs=1e-9)
    assert lose_lp.grad[0, 0].item() == pytest.approx(0.0, abs=1e-9)
    assert lose_lp.grad[0, 2].item() == pytest.approx(0.0, abs=1e-9)
    # Differing token 1 gets -sigmoid(0)*beta on win and +sigmoid(0)*beta on lose (no / c_norm!).
    assert win_lp.grad[0, 1].item() == pytest.approx(-0.25, abs=1e-6)
    assert lose_lp.grad[0, 1].item() == pytest.approx(+0.25, abs=1e-6)

    # Self-limiting sigmoid damping when policy already prefers win by large margin (+10 log-ratio).
    win_lp2 = torch.tensor([[-0.5, -0.2, -0.3]], requires_grad=True)
    lose_lp2 = torch.tensor([[-0.5, -10.4, -0.3]], requires_grad=True)
    out_sat = compute_span_dpo_loss(
        win_log_probs=win_lp2,
        lose_log_probs=lose_lp2,
        ref_win_log_probs=ref_w,
        ref_lose_log_probs=ref_l,
        win_weights=w_wt,
        lose_weights=l_wt,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.5,
        rpo_nll_weight=0.0,
        loss_config=loss_cfg,
    )
    out_sat.loss.backward()
    assert win_lp2.grad is not None
    assert abs(win_lp2.grad[0, 1].item()) < 0.01  # >25x self-limited!

    # Full-vocab KL + RPO anchor check.
    full_kl_cfg = GrpoLossConfig(
        normalization="dr_grpo_constant",
        constant_normalizer_tokens=10,
        kl_beta=0.03,
        kl_estimator="full_vocab",
    )
    win_lp3 = torch.tensor([[-0.5, -1.2, -0.3]], requires_grad=True)
    lose_lp3 = torch.tensor([[-0.5, -0.4, -0.3]], requires_grad=True)
    pre_kl = torch.tensor([[0.01, 0.02, 0.03]], requires_grad=True)
    out_full = compute_span_dpo_loss(
        win_log_probs=win_lp3,
        lose_log_probs=lose_lp3,
        ref_win_log_probs=ref_w,
        ref_lose_log_probs=ref_l,
        win_weights=w_wt,
        lose_weights=l_wt,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.5,
        rpo_nll_weight=0.15,
        loss_config=full_kl_cfg,
        precomputed_lose_kl=pre_kl,
    )
    assert out_full.rpo_nll == pytest.approx(1.2, abs=1e-5)
    assert out_full.kl_div == pytest.approx(0.02, abs=1e-6)
    out_full.loss.backward()
    assert pre_kl.grad is not None
    assert torch.allclose(pre_kl.grad, torch.full_like(pre_kl, 0.03), atol=1e-6)


def test_generate_batched_group_rollouts_include_greedy_and_greedy_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encoder must run ONCE per batch when prepending greedy rollout or running greedy_only."""

    class _FakeBaseModelOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class _FakeLogitsProcessorList(list):
        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            for proc in self:
                scores = proc(input_ids, scores)
            return scores

    fake_tf = types.ModuleType("transformers")
    fake_tf.StoppingCriteriaList = list  # type: ignore[attr-defined]
    fake_tf.LogitsProcessorList = _FakeLogitsProcessorList  # type: ignore[attr-defined]
    fake_mo = types.ModuleType("transformers.modeling_outputs")
    fake_mo.BaseModelOutput = _FakeBaseModelOutput  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.modeling_outputs", fake_mo)

    class _CountingEncDec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(decoder_start_token_id=0)
            self.encode_calls = 0
            self.generate_calls: list[dict[str, Any]] = []

        def get_encoder(self) -> Any:
            parent = self

            def _enc(
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                return_dict: bool = True,
            ) -> Any:
                del attention_mask, return_dict
                parent.encode_calls += 1
                bs, sl = input_ids.shape
                return types.SimpleNamespace(last_hidden_state=torch.ones(bs, sl, 4))

            return _enc

        def generate(self, **kwargs: Any) -> torch.Tensor:
            self.generate_calls.append(kwargs)
            bs = int(kwargs["attention_mask"].shape[0])
            tok = 7 if not kwargs["do_sample"] else 9
            return torch.tensor([[0, tok, 2] for _ in range(bs)], dtype=torch.long)

    class _SimpleTok:
        pad_token_id = 0
        eos_token_id = 2
        bos_token_id = 0

        def batch_decode(
            self, seqs: list[list[int]], skip_special_tokens: bool = True
        ) -> list[str]:
            del skip_special_tokens
            return [",".join(str(t) for t in s if t != 2) for s in seqs]

    examples = [
        GrpoPromptExample(
            document_id=f"d{i}",
            raw_source_text="src",
            input_text="inp",
            reference_text="{}",
            input_ids=(1, 2, 3),
            attention_mask=(1, 1, 1),
        )
        for i in range(2)
    ]

    # 1. include_greedy_rollout=True with group_size=4 -> 1 encode, 1 fused generate(bs=8)
    #    with RowSelectiveGreedyLogitsProcessor anchored on rows [0, 4]!
    from document_ocr.training.grpo_trainer import RowSelectiveGreedyLogitsProcessor

    class _FusedMockEncDec(_CountingEncDec):
        def generate(self, **kwargs: Any) -> torch.Tensor:
            self.generate_calls.append(kwargs)
            bs = int(kwargs["attention_mask"].shape[0])
            if not kwargs["do_sample"]:
                return torch.tensor([[0, 7, 2] for _ in range(bs)], dtype=torch.long)
            # Simulate applying logits_processor on synthetic scores where tok 7 is argmax.
            scores = torch.full((bs, 12), 1.0, dtype=torch.float32)
            scores[:, 7] = 5.0
            scores[:, 9] = 4.9
            lp = kwargs.get("logits_processor")
            if lp is not None:
                scores = lp(torch.zeros((bs, 1), dtype=torch.long), scores)
            out_rows: list[list[int]] = []
            for row in range(bs):
                finite = torch.isfinite(scores[row]).nonzero(as_tuple=False).view(-1).tolist()
                out_rows.append([0, finite[0] if len(finite) == 1 else 9, 2])
            return torch.tensor(out_rows, dtype=torch.long)

    m1 = _FusedMockEncDec()
    res1 = generate_batched_group_rollouts_encoder_once(
        model=m1,
        tokenizer=_SimpleTok(),
        examples=examples,
        rollout_cfg=GrpoRolloutConfig(
            group_size=4, include_greedy_rollout=True, enable_repetition_loop_stopping=False
        ),
        device=torch.device("cpu"),
    )
    assert m1.encode_calls == 1
    assert len(m1.generate_calls) == 1
    assert m1.generate_calls[0]["do_sample"] is True
    assert int(m1.generate_calls[0]["attention_mask"].shape[0]) == 8
    procs = list(m1.generate_calls[0]["logits_processor"])
    assert len(procs) == 1 and isinstance(procs[0], RowSelectiveGreedyLogitsProcessor)
    assert procs[0].greedy_row_indices == (0, 4)
    assert len(res1) == 2
    assert res1[0].generated_texts == ["7", "9", "9", "9"]
    assert res1[1].completion_ids[0] == [7, 2]

    # 2. Verify processor ordering: constrained_factory processor runs BEFORE greedy argmax!
    class _FakeConstrainedFactory:
        def make_logits_processor(self, *, batch_size: int, device: Any) -> Any:
            del batch_size, device
            return lambda _ids, scores: scores.index_fill(-1, torch.tensor([7]), float("-inf"))

    m1c = _FusedMockEncDec()
    res1c = generate_batched_group_rollouts_encoder_once(
        model=m1c,
        tokenizer=_SimpleTok(),
        examples=examples,
        rollout_cfg=GrpoRolloutConfig(
            group_size=4, include_greedy_rollout=True, enable_repetition_loop_stopping=False
        ),
        device=torch.device("cpu"),
        constrained_factory=_FakeConstrainedFactory(),
    )
    procs_c = list(m1c.generate_calls[0]["logits_processor"])
    assert len(procs_c) == 2 and isinstance(procs_c[1], RowSelectiveGreedyLogitsProcessor)
    # Token 7 was masked out by constrained decoding, so greedy row deterministically picks 9!
    assert res1c[0].completion_ids[0] == [9, 2]

    # 3. Verify RowSelectiveGreedyLogitsProcessor stays 100% deterministic under T/top-p sampling!
    g_proc = RowSelectiveGreedyLogitsProcessor([0, 3])
    raw_scores = torch.tensor(
        [
            [0.5, 2.0, 1.9, 1.8],
            [0.5, 2.0, 1.9, 1.8],
            [0.5, 2.0, 1.9, 1.8],
            [3.1, 1.0, float("-inf"), 3.2],
        ],
        dtype=torch.float32,
    )
    warped = g_proc(torch.zeros((4, 1), dtype=torch.long), raw_scores.clone())
    # Apply temperature scaling + softmax exactly as HF sampling does after logits_processor.
    probs = torch.softmax(warped / 0.85, dim=-1)
    assert probs[0, 1].item() == pytest.approx(1.0)
    assert probs[3, 3].item() == pytest.approx(1.0)
    # Non-greedy rows remain genuinely stochastic (non-degenerate distribution).
    assert 0.2 < probs[1, 1].item() < 0.8
    assert torch.all(torch.multinomial(probs[0], num_samples=32, replacement=True) == 1)
    assert torch.all(torch.multinomial(probs[3], num_samples=32, replacement=True) == 3)

    # 4. greedy_only=True -> 1 encode, 1 greedy(bs=2), 0 sampled calls!
    m2 = _CountingEncDec()
    res2 = generate_batched_group_rollouts_encoder_once(
        model=m2,
        tokenizer=_SimpleTok(),
        examples=examples,
        rollout_cfg=GrpoRolloutConfig(
            group_size=4, include_greedy_rollout=True, enable_repetition_loop_stopping=False
        ),
        device=torch.device("cpu"),
        greedy_only=True,
    )
    assert m2.encode_calls == 1
    assert len(m2.generate_calls) == 1
    assert m2.generate_calls[0]["do_sample"] is False
    assert [r.generated_texts for r in res2] == [["7"], ["7"]]


def test_select_span_dpo_pair_on_policy_minimal_gt_and_hybrid() -> None:
    """Verify hybrid Span-DPO prefers on-policy winners and falls back to RPO minimal_gt cleanly."""

    task = get_training_task(R34_TASK)
    ref_obj = {
        "billOfLadingNumber": "BL920",
        "negotiability": "non_negotiable",
        "parties": {"shipper": {"name": "ALPHA SHIP"}, "consignee": {"name": "BETA CONS"}},
    }
    wrong_obj = {
        "billOfLadingNumber": "BL920",
        "negotiability": "non_negotiable",
        "parties": {"shipper": {"name": "ALPHA SHIP"}, "consignee": {"name": "WRONG CONS"}},
    }
    t_ref = json.dumps(ref_obj, separators=(",", ":"))
    t_wrong = json.dumps(wrong_obj, separators=(",", ":"))
    ref_ids = [ord(c) for c in t_ref]
    wrong_ids = [ord(c) for c in t_wrong]

    ex = GrpoPromptExample(
        document_id="syn_1",
        raw_source_text="BL920 ALPHA SHIP BETA CONS",
        input_text="inp",
        reference_text=t_ref,
        input_ids=(1, 2),
        attention_mask=(1, 1),
        reference_token_ids=tuple(ref_ids),
    )

    def _fake_cfg(pair_source: str) -> Any:
        return types.SimpleNamespace(
            rewards=GrpoRewardWeightsConfig(set_metric_mode="key_aligned"),
            span_dpo=GrpoSpanDpoConfig(
                enabled=True,
                pair_source=pair_source,  # type: ignore[arg-type]
                rpo_nll_weight=0.15,
                boundary_weight=0.25,
                max_diff_hunks=10,
                normalize_by_hunks=True,
            ),
        )

    # Case A: sampled rollout beats greedy -> hybrid selects on_policy with rpo_nll_weight=0.0!
    roll_with_winner = GeneratedGroupRollouts(
        completion_ids=[wrong_ids, ref_ids],
        generated_texts=[t_wrong, t_ref],
        encoder_outputs=None,
        encoder_attention_mask=None,
    )
    pair_hyb_onp = select_span_dpo_pair(
        example=ex, rollouts=roll_with_winner, task=task, config=_fake_cfg("hybrid")
    )
    assert pair_hyb_onp is not None
    assert pair_hyb_onp.pair_source == "on_policy"
    assert pair_hyb_onp.rpo_nll_weight == 0.0
    assert pair_hyb_onp.weights.num_hunks == 1

    # Case B: zero discovery (all sampled rollouts tie greedy) -> on_policy returns None,
    # hybrid falls back to minimal_gt with rpo_nll_weight=0.15!
    roll_zero_disc = GeneratedGroupRollouts(
        completion_ids=[wrong_ids, wrong_ids],
        generated_texts=[t_wrong, t_wrong],
        encoder_outputs=None,
        encoder_attention_mask=None,
    )
    assert (
        select_span_dpo_pair(
            example=ex, rollouts=roll_zero_disc, task=task, config=_fake_cfg("on_policy")
        )
        is None
    )
    pair_hyb_gt = select_span_dpo_pair(
        example=ex, rollouts=roll_zero_disc, task=task, config=_fake_cfg("hybrid")
    )
    assert pair_hyb_gt is not None
    assert pair_hyb_gt.pair_source == "minimal_gt"
    assert pair_hyb_gt.rpo_nll_weight == pytest.approx(0.15)
    assert pair_hyb_gt.win_ids == ref_ids

    # Case C: greedy already exact match -> skipped in all modes.
    roll_perfect = GeneratedGroupRollouts(
        completion_ids=[ref_ids, ref_ids],
        generated_texts=[t_ref, t_ref],
        encoder_outputs=None,
        encoder_attention_mask=None,
    )
    assert (
        select_span_dpo_pair(
            example=ex, rollouts=roll_perfect, task=task, config=_fake_cfg("hybrid")
        )
        is None
    )

    # Case D: formatter renders cleanly with zero missing keys.
    log_line = _format_span_dpo_step_log(
        step=1,
        max_steps=50,
        epoch=0,
        step_seconds=12.5,
        avg_step_seconds=12.5,
        elapsed_seconds=12.5,
        eta_seconds=600.0,
        payload={
            "lr": 2e-6,
            "reward_mean": 0.95,
            "dpo_loss": 0.693,
            "margin": 0.012,
            "kl_div": 0.0004,
            "rpo_nll": 0.45,
            "grad_norm": 0.12,
            "hunks": 8,
            "on_policy_pairs": 5,
            "minimal_gt_pairs": 3,
            "skipped_zero_var_groups": 1,
            "loop_stopped_rollouts": 0,
            "signals": {"json_valid": 1.0, "field_f1": 0.96},
        },
    )
    assert "[dpo  step   1/50" in log_line
    assert "src=5onp/3gt" in log_line
    assert "gnorm=0.120" in log_line


def test_grpo_config_strict_validators_for_greedy_focus_and_span_dpo() -> None:
    """Strict config validators must reject conflicting greedy/Span-DPO settings loudly."""

    with pytest.raises(ValueError, match="symmetric_extra_presence_credit"):
        GrpoSpanCreditConfig(
            factored_presence_value_credit=False, symmetric_extra_presence_credit=True
        )
    with pytest.raises(ValueError, match="include_greedy_rollout"):
        GrpoRolloutConfig(
            backend="vllm_server",
            vllm_base_url="http://localhost:8000",
            include_greedy_rollout=True,
        )
    # Verify default config parses cleanly and _backward_span_dpo_pair_encoder_once is importable.
    assert callable(_backward_span_dpo_pair_encoder_once)
    dpo_cfg = GrpoSpanDpoConfig()
    assert dpo_cfg.enabled is False and dpo_cfg.pair_source == "hybrid"


def test_span_dpo_delete_only_hunk_zeros_rpo_and_floors_denominator() -> None:
    """RPO NLL must NEVER amplify delete-boundary closing braces or low-mass hunks."""

    # Extra-key delete hunk: lose has [30, 31] absent from win; win[1]=99 is the closing brace.
    dw = compute_token_diff_dpo_weights(
        win_ids=[10, 99],
        lose_ids=[10, 30, 31, 99],
        boundary_weight=0.25,
        max_hunks=10,
        normalize_by_hunks=False,
    )
    assert dw is not None
    # DPO keeps symmetric boundary credit on win[1] (paired with lose[1:3])...
    assert dw.win_weights == pytest.approx((0.0, 0.25))
    # ...while win_rpo_weights is exact 0.0 everywhere so RPO never unconditionally boosts `}`!
    assert dw.win_rpo_weights == pytest.approx((0.0, 0.0))

    win_lp = torch.tensor([[-0.2, -0.5]], requires_grad=True)
    lose_lp = torch.tensor([[-0.2, -0.6, -0.7, -0.5]], requires_grad=True)
    loss_cfg = GrpoLossConfig(
        kl_beta=0.0,
        kl_estimator="k1",
        normalization="dr_grpo_constant",
        constant_normalizer_tokens=10,
    )
    out = compute_span_dpo_loss(
        win_log_probs=win_lp,
        lose_log_probs=lose_lp,
        ref_win_log_probs=win_lp.detach(),
        ref_lose_log_probs=lose_lp.detach(),
        win_weights=torch.tensor([dw.win_weights]),
        win_rpo_weights=torch.tensor([dw.win_rpo_weights]),
        lose_weights=torch.tensor([dw.lose_weights]),
        win_mask=torch.ones_like(win_lp, dtype=torch.bool),
        lose_mask=torch.ones_like(lose_lp, dtype=torch.bool),
        beta_dpo=0.5,
        rpo_nll_weight=0.10,
        loss_config=loss_cfg,
    )
    assert out.rpo_nll == pytest.approx(0.0)

    # Low-mass content hunk (win_mass=0.25 < 1.0) must clamp denominator at 1.0 (never 4x amplify).
    out_low = compute_span_dpo_loss(
        win_log_probs=torch.tensor([[-2.0, -4.0]]),
        lose_log_probs=torch.tensor([[-2.0, -4.0]]),
        ref_win_log_probs=torch.tensor([[-2.0, -4.0]]),
        ref_lose_log_probs=torch.tensor([[-2.0, -4.0]]),
        win_weights=torch.tensor([[0.0, 0.25]]),
        win_rpo_weights=torch.tensor([[0.0, 0.25]]),
        lose_weights=torch.tensor([[0.0, 0.25]]),
        win_mask=torch.ones((1, 2), dtype=torch.bool),
        lose_mask=torch.ones((1, 2), dtype=torch.bool),
        beta_dpo=0.5,
        rpo_nll_weight=0.10,
        loss_config=loss_cfg,
    )
    # 0.25 * 4.0 / max(0.25, 1.0) == 1.0 (NOT 4.0!)
    assert out_low.rpo_nll == pytest.approx(1.0)


def test_span_dpo_dpop_penalizes_only_negative_winner_log_ratio() -> None:
    """DPOP must be exact no-op when log_ratio_win >= 0 and enforce (1+lambda) slope when < 0."""

    loss_cfg = GrpoLossConfig(
        kl_beta=0.0,
        kl_estimator="k1",
        normalization="dr_grpo_constant",
        constant_normalizer_tokens=10,
    )
    w_mask = torch.ones((1, 2), dtype=torch.bool)
    weights = torch.tensor([[0.0, 1.0]])

    # Case A: positive winner log-ratio (+0.3) -> DPOP matches standard Span-DPO bit-for-bit.
    win_pos_std = torch.tensor([[-0.5, -0.7]], requires_grad=True)
    lose_pos_std = torch.tensor([[-0.5, -1.2]], requires_grad=True)
    ref_win = torch.tensor([[-0.5, -1.0]])
    ref_lose = torch.tensor([[-0.5, -1.0]])

    out_std = compute_span_dpo_loss(
        win_log_probs=win_pos_std,
        lose_log_probs=lose_pos_std,
        ref_win_log_probs=ref_win,
        ref_lose_log_probs=ref_lose,
        win_weights=weights,
        lose_weights=weights,
        win_mask=w_mask,
        lose_mask=w_mask,
        beta_dpo=0.5,
        dpop_lambda=0.0,
        rpo_nll_weight=0.0,
        loss_config=loss_cfg,
    )
    out_std.loss.backward()

    win_pos_dpop = win_pos_std.detach().clone().requires_grad_(True)
    lose_pos_dpop = lose_pos_std.detach().clone().requires_grad_(True)
    out_dpop_pos = compute_span_dpo_loss(
        win_log_probs=win_pos_dpop,
        lose_log_probs=lose_pos_dpop,
        ref_win_log_probs=ref_win,
        ref_lose_log_probs=ref_lose,
        win_weights=weights,
        lose_weights=weights,
        win_mask=w_mask,
        lose_mask=w_mask,
        beta_dpo=0.5,
        dpop_lambda=2.0,
        rpo_nll_weight=0.0,
        loss_config=loss_cfg,
    )
    out_dpop_pos.loss.backward()
    assert out_dpop_pos.dpo_loss == pytest.approx(out_std.dpo_loss, abs=1e-7)
    assert out_dpop_pos.margin == pytest.approx(out_std.margin, abs=1e-7)
    assert win_pos_std.grad is not None and win_pos_dpop.grad is not None
    assert torch.allclose(win_pos_std.grad, win_pos_dpop.grad, atol=1e-7)

    # Case B: negative winner log-ratio (-0.4, likelihood displacement!) -> DPOP adds
    # penalty lambda * 0.4 and gives (1 + dpop_lambda) = 3.0x steeper upward gradient on win!
    win_neg = torch.tensor([[-0.5, -1.4]], requires_grad=True)
    lose_neg = torch.tensor([[-0.5, -2.0]], requires_grad=True)
    out_neg_std = compute_span_dpo_loss(
        win_log_probs=win_neg.detach().clone().requires_grad_(True),
        lose_log_probs=lose_neg.detach().clone().requires_grad_(True),
        ref_win_log_probs=ref_win,
        ref_lose_log_probs=ref_lose,
        win_weights=weights,
        lose_weights=weights,
        win_mask=w_mask,
        lose_mask=w_mask,
        beta_dpo=0.5,
        dpop_lambda=0.0,
        rpo_nll_weight=0.0,
        loss_config=loss_cfg,
    )
    out_neg_dpop = compute_span_dpo_loss(
        win_log_probs=win_neg,
        lose_log_probs=lose_neg,
        ref_win_log_probs=ref_win,
        ref_lose_log_probs=ref_lose,
        win_weights=weights,
        lose_weights=weights,
        win_mask=w_mask,
        lose_mask=w_mask,
        beta_dpo=0.5,
        dpop_lambda=2.0,
        rpo_nll_weight=0.0,
        loss_config=loss_cfg,
    )
    out_neg_dpop.loss.backward()
    # Expected margin drop: beta * dpop_lambda * (-log_ratio_win) = 0.5 * 2.0 * 0.4 = 0.4.
    assert out_neg_dpop.margin == pytest.approx(out_neg_std.margin - 0.4, abs=1e-6)
    assert out_neg_dpop.dpo_loss > out_neg_std.dpo_loss
    assert win_neg.grad is not None and lose_neg.grad is not None
    # Unchanged token 0 stays exact 0.0; active token 1 has |grad_win / grad_lose| == 1 + 2.0 = 3.0!
    assert win_neg.grad[0, 0].item() == pytest.approx(0.0)
    assert win_neg.grad[0, 1].item() < 0.0 and lose_neg.grad[0, 1].item() > 0.0
    assert (-win_neg.grad[0, 1].item()) / lose_neg.grad[0, 1].item() == pytest.approx(3.0, abs=1e-6)

    with pytest.raises(ValueError, match="dpop_lambda"):
        compute_span_dpo_loss(
            win_log_probs=win_neg.detach(),
            lose_log_probs=lose_neg.detach(),
            ref_win_log_probs=ref_win,
            ref_lose_log_probs=ref_lose,
            win_weights=weights,
            lose_weights=weights,
            win_mask=w_mask,
            lose_mask=w_mask,
            beta_dpo=0.5,
            dpop_lambda=-0.1,
            rpo_nll_weight=0.0,
            loss_config=loss_cfg,
        )


def test_span_dpo_rpo_damping_gamma_attenuates_outliers_with_raw_mass_denominator() -> None:
    """Probability-damped RPO must cap low-prob outlier NLL using un-damped mass denominator."""

    loss_cfg = GrpoLossConfig(
        kl_beta=0.0,
        kl_estimator="k1",
        normalization="dr_grpo_constant",
        constant_normalizer_tokens=10,
    )
    # 5 active outlier tokens each with p=0.02 (log_p=-3.912023) -> raw_win_mass = 5.0!
    p_low = 0.02
    lp_low = float(torch.log(torch.tensor(p_low)).item())
    gamma = 0.1
    expected_damp = p_low / (p_low + gamma)  # 0.02 / 0.12 = 1/6

    win_lp = torch.full((1, 5), lp_low, requires_grad=True)
    lose_lp = torch.full((1, 5), lp_low)
    w = torch.ones((1, 5))
    mask = torch.ones((1, 5), dtype=torch.bool)

    out_undamped = compute_span_dpo_loss(
        win_log_probs=win_lp.detach().clone().requires_grad_(True),
        lose_log_probs=lose_lp,
        ref_win_log_probs=win_lp.detach(),
        ref_lose_log_probs=lose_lp,
        win_weights=w,
        win_rpo_weights=w,
        lose_weights=w,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.5,
        rpo_nll_weight=0.15,
        rpo_damping_gamma=None,
        loss_config=loss_cfg,
    )
    out_damped = compute_span_dpo_loss(
        win_log_probs=win_lp,
        lose_log_probs=lose_lp,
        ref_win_log_probs=win_lp.detach(),
        ref_lose_log_probs=lose_lp,
        win_weights=w,
        win_rpo_weights=w,
        lose_weights=w,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.5,
        rpo_nll_weight=0.15,
        rpo_damping_gamma=gamma,
        loss_config=loss_cfg,
    )
    # Crucially, damped NLL is attenuated by EXACTLY p/(p+gamma) = 1/6 even across 5 tokens
    # (proving denominator uses un-damped raw_win_mass=5.0 rather than cancelling damping out!).
    assert out_undamped.rpo_nll == pytest.approx(-lp_low, abs=1e-5)
    assert out_damped.rpo_nll == pytest.approx(-lp_low * expected_damp, abs=1e-5)

    # Mixed prompt: 1 outlier (p=0.02) + 1 learnable token (p=0.50) -> learnable keeps 5/6 weight.
    p_hi = 0.50
    lp_hi = float(torch.log(torch.tensor(p_hi)).item())
    mixed_win = torch.tensor([[lp_low, lp_hi]], requires_grad=True)
    mixed_lose = torch.tensor([[lp_low, lp_hi]])
    w2 = torch.ones((1, 2))
    m2 = torch.ones((1, 2), dtype=torch.bool)
    out_mixed = compute_span_dpo_loss(
        win_log_probs=mixed_win,
        lose_log_probs=mixed_lose,
        ref_win_log_probs=mixed_win.detach(),
        ref_lose_log_probs=mixed_lose,
        win_weights=torch.zeros((1, 2)),
        win_rpo_weights=w2,
        lose_weights=torch.zeros((1, 2)),
        win_mask=m2,
        lose_mask=m2,
        beta_dpo=0.5,
        rpo_nll_weight=0.20,
        rpo_damping_gamma=gamma,
        loss_config=loss_cfg,
    )
    out_mixed.loss.backward()
    assert mixed_win.grad is not None
    # Gradient ratio w.r.t. log_p equals exact ratio of damping weights: (0.02/0.12) / (0.5/0.6).
    expected_grad_ratio = (p_low / (p_low + gamma)) / (p_hi / (p_hi + gamma))
    assert mixed_win.grad[0, 0].item() / mixed_win.grad[0, 1].item() == pytest.approx(
        expected_grad_ratio, abs=1e-6
    )

    with pytest.raises(ValueError, match="rpo_damping_gamma"):
        compute_span_dpo_loss(
            win_log_probs=mixed_win.detach(),
            lose_log_probs=mixed_lose,
            ref_win_log_probs=mixed_win.detach(),
            ref_lose_log_probs=mixed_lose,
            win_weights=w2,
            lose_weights=w2,
            win_mask=m2,
            lose_mask=m2,
            beta_dpo=0.5,
            rpo_nll_weight=0.15,
            rpo_damping_gamma=0.0,
            loss_config=loss_cfg,
        )


def test_sft_l2_anchor_pulls_toward_sft_not_zero_and_logs_drift() -> None:
    """Decoupled L2-SP must alias __grpo_sft_ref__, pull toward W_sft, and track L2 drift."""

    # 1. Exact PEFT parameter name resolution without adapter prefix collisions.
    expected_lora_ref = (
        f"base_model.model.decoder.layers.0.self_attn.q_proj."
        f"lora_A.{_SFT_REF_ADAPTER_NAME}.weight"
    )
    assert (
        _resolve_sft_reference_param_name(
            "base_model.model.decoder.layers.0.self_attn.q_proj.lora_A.pol.weight",
            policy_adapter_name="pol",
        )
        == expected_lora_ref
    )
    expected_spatial_ref = (
        f"base_model.model.encoder.spatial_encoder."
        f"modules_to_save.{_SFT_REF_ADAPTER_NAME}.mlp.0.weight"
    )
    assert (
        _resolve_sft_reference_param_name(
            "base_model.model.encoder.spatial_encoder.modules_to_save.pol.mlp.0.weight",
            policy_adapter_name="pol",
        )
        == expected_spatial_ref
    )
    assert (
        _resolve_sft_reference_param_name(
            "base_model.model.decoder.layers.0.self_attn.q_proj.lora_A.pol_v2.weight",
            policy_adapter_name="pol",
        )
        is None
    )

    # 2. Dual-adapter model: zero-copy alias directly to frozen __grpo_sft_ref__ parameter.
    class _DualAdapterStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = nn.ParameterDict(
                {
                    "pol": nn.Parameter(torch.tensor([10.0, 20.0]), requires_grad=True),
                    _SFT_REF_ADAPTER_NAME: nn.Parameter(
                        torch.tensor([10.0, 20.0]), requires_grad=False
                    ),
                }
            )
            self.spatial_encoder = nn.Module()
            self.spatial_encoder.modules_to_save = nn.ModuleDict(
                {
                    "pol": nn.Linear(2, 1, bias=False),
                    _SFT_REF_ADAPTER_NAME: nn.Linear(2, 1, bias=False),
                }
            )
            with torch.no_grad():
                self.spatial_encoder.modules_to_save["pol"].weight.fill_(5.0)
                self.spatial_encoder.modules_to_save[_SFT_REF_ADAPTER_NAME].weight.fill_(5.0)
            self.spatial_encoder.modules_to_save[_SFT_REF_ADAPTER_NAME].weight.requires_grad_(False)

    stub = _DualAdapterStub()
    refs = _capture_sft_anchor_refs(
        stub, policy_adapter_name="pol", merged_reference_base=False
    )
    p_lora = stub.lora_A["pol"]
    p_ref_lora = stub.lora_A[_SFT_REF_ADAPTER_NAME]
    p_spatial = stub.spatial_encoder.modules_to_save["pol"].weight
    assert refs[id(p_lora)].data_ptr() == p_ref_lora.data_ptr()
    assert _compute_sft_weight_drift_l2([p_lora, p_spatial], refs) == pytest.approx(0.0)

    # Drift both params AWAY from W_sft: p_lora (+1, -1), p_spatial (-0.5, -0.5).
    # p_spatial moved DOWN (closer to 0), so L2-SP must pull it UP toward +5.0 (not 0).
    with torch.no_grad():
        p_lora.add_(torch.tensor([1.0, -1.0]))
        p_spatial.add_(torch.tensor([[-0.5, -0.5]]))
    drift_before = _compute_sft_weight_drift_l2([p_lora, p_spatial], refs)
    assert drift_before == pytest.approx((1.0 + 1.0 + 0.25 + 0.25) ** 0.5, abs=1e-6)

    opt = torch.optim.AdamW(
        [
            {"params": [p_lora], "lr": 1e-3, "weight_decay": 0.0},
            {"params": [p_spatial], "lr": 2e-3, "weight_decay": 0.0},
        ]
    )
    _apply_sft_l2_anchor_step(opt, refs, sft_anchor_l2_weight=100.0)
    # p_lora: alpha=0.1 -> [10.9, 19.1]; p_spatial: alpha=0.2 -> [4.6, 4.6] (pulled UP toward 5.0!).
    assert torch.allclose(p_lora.detach(), torch.tensor([10.9, 19.1]), atol=1e-6)
    assert torch.allclose(p_spatial.detach(), torch.tensor([[4.6, 4.6]]), atol=1e-6)
    assert _compute_sft_weight_drift_l2([p_lora, p_spatial], refs) < drift_before

    # 3. Missing frozen ref in dual-adapter mode must fail loudly (no silent fallback).
    broken = nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="Failed to resolve frozen SFT anchor"):
        _capture_sft_anchor_refs(broken, policy_adapter_name="pol", merged_reference_base=False)

    # 4. Merged-reference mode captures independent step-0 clone.
    merged_refs = _capture_sft_anchor_refs(
        broken, policy_adapter_name="pol", merged_reference_base=True
    )
    assert merged_refs[id(broken.weight)].data_ptr() != broken.weight.data_ptr()

    # 5. Terminal formatters render `w_drift=` when `sft_weight_drift_l2` is present.
    dpo_line = _format_span_dpo_step_log(
        step=5,
        max_steps=50,
        epoch=0,
        step_seconds=100.0,
        avg_step_seconds=100.0,
        elapsed_seconds=500.0,
        eta_seconds=4500.0,
        payload={
            "lr": 2e-6,
            "reward_mean": 0.96,
            "dpo_loss": 0.65,
            "margin": 0.08,
            "kl_div": 0.0007,
            "rpo_nll": 0.35,
            "grad_norm": 0.14,
            "sft_weight_drift_l2": 0.0412,
            "hunks": 42,
            "on_policy_pairs": 0,
            "minimal_gt_pairs": 64,
            "skipped_zero_var_groups": 3,
            "loop_stopped_rollouts": 0,
        },
    )
    assert "w_drift=0.0412" in dpo_line
    grpo_line = _format_grpo_step_log(
        step=5,
        max_steps=50,
        epoch=0,
        step_seconds=200.0,
        avg_step_seconds=200.0,
        elapsed_seconds=1000.0,
        eta_seconds=9000.0,
        payload={
            "lr": 3e-6,
            "reward_mean": 0.95,
            "policy_loss": -0.001,
            "kl_div": 0.0005,
            "entropy": 0.12,
            "clip_frac_high": 0.0,
            "grad_norm": 0.09,
            "sft_weight_drift_l2": 0.0385,
            "skipped_zero_var_groups": 4,
            "loop_stopped_rollouts": 0,
        },
    )
    assert "w_drift=0.0385" in grpo_line


def test_grpo_config_strict_validators_for_dpop_rpo_damping_and_l2sp() -> None:
    """Strict config models must enforce bounds and validate both updated v2h-b64 configs."""

    with pytest.raises(ValueError):
        GrpoSpanDpoConfig(dpop_lambda=-0.5)
    with pytest.raises(ValueError):
        GrpoSpanDpoConfig(rpo_damping_gamma=0.0)
    with pytest.raises(ValueError):
        GrpoOptimizationConfig(sft_anchor_l2_weight=-1.0)

    root = Path(__file__).resolve().parents[1]
    dpo_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_span_dpo_v2h_unseen_local.yaml"
    )
    assert dpo_cfg.run.run_id == "r34-dr-grpo-span-dpo-v2h-b64-unseen"
    assert dpo_cfg.optimization.prompts_per_step == 64
    assert dpo_cfg.optimization.max_steps == 50
    assert dpo_cfg.optimization.weight_decay == 0.0
    assert dpo_cfg.optimization.sft_anchor_l2_weight == pytest.approx(5000.0)
    assert dpo_cfg.rollout.batch_prompts == 32
    assert dpo_cfg.rollout.max_batch_encoder_tokens == 80000
    assert dpo_cfg.span_dpo.dpop_lambda == pytest.approx(2.0)
    assert dpo_cfg.span_dpo.rpo_damping_gamma == pytest.approx(0.1)
    assert dpo_cfg.loss.kl_beta == pytest.approx(0.08)

    grpo_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_greedy_rlvr_v2h_unseen_local.yaml"
    )
    assert grpo_cfg.run.run_id == "r34-dr-grpo-greedy-rlvr-v2h-b64-unseen"
    assert grpo_cfg.optimization.prompts_per_step == 64
    assert grpo_cfg.optimization.max_steps == 50
    assert grpo_cfg.optimization.weight_decay == 0.0
    assert grpo_cfg.model.spatial_embeddings is not None
    assert grpo_cfg.model.spatial_embeddings.weight_decay == 0.0
    assert grpo_cfg.optimization.sft_anchor_l2_weight == pytest.approx(4000.0)
    assert grpo_cfg.rollout.batch_prompts == 12
    assert grpo_cfg.rollout.max_batch_encoder_tokens == 24000
    assert grpo_cfg.init.train_spatial_encoder is True

    # Verify max_window_size caps length bucketing to step boundaries (no cross-step length bias).
    examples_w = [
        GrpoPromptExample(
            document_id=f"doc_{i}",
            raw_source_text="x",
            input_text="x",
            reference_text="{}",
            input_ids=tuple(range(length)),
            attention_mask=(1,) * length,
        )
        for i, length in enumerate([10, 50, 20, 60, 15, 70, 25, 80])
    ]
    capped = _order_epoch_prompts_with_local_length_bucketing(
        examples_w, batch_prompts=2, max_window_size=4
    )
    assert [len(ex.input_ids) for ex in capped[:4]] == [60, 50, 20, 10]
    assert [len(ex.input_ids) for ex in capped[4:]] == [80, 70, 25, 15]


def test_v2i_luffy_greedy_token_diff_masking_and_unshaped_nll() -> None:
    """Greedy token-diff masking strips shared tokens from wrong GT leaves, keeps causal
    boundary token on extra-token deletions, retains key+value on omitted leaves, and
    `shaping_gamma=None` computes exact unshaped surgical NLL gradients."""

    class _DecodableSubtokenMockTokenizer(_SubtokenMockTokenizer):
        eos_token_id = 999999
        pad_token_id = 0

        def __init__(self) -> None:
            self.all_special_ids = [0, 999999]
            self._piece_to_id: dict[str, int] = {}
            self._id_to_piece: dict[int, str] = {}

        def _intern(self, piece: str) -> int:
            if piece not in self._piece_to_id:
                idx = len(self._piece_to_id) + 10
                self._piece_to_id[piece] = idx
                self._id_to_piece[idx] = piece
            return self._piece_to_id[piece]

        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            base = super().__call__(text, return_offsets_mapping=True)
            offsets = base["offset_mapping"]
            ids = [self._intern(text[a:b]) for a, b in offsets]
            return {"input_ids": ids, "offset_mapping": offsets}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(
                self._id_to_piece[i]
                for i in ids
                if not (skip_special_tokens and i in self.all_special_ids)
            )

    task = get_training_task(R34_TASK)
    tok = _DecodableSubtokenMockTokenizer()
    ref_raw = _reference_r33_target(with_containers=False)
    ref_raw["parties"]["shipper"]["name"] = "ALFORSAN TRADING CO."
    ref_raw["parties"]["shipper"]["addressLine"] = "123 PORT ROAD, MUMBAI, INDIA"
    ref_raw["transport"] = {"vesselName": "MAERSK DENVER"}
    ref_obj = task.canonicalize(ref_raw)
    ref_text = task.serialize_target(ref_obj)
    ref_ids = [*tok(ref_text)["input_ids"], tok.eos_token_id]

    # Greedy: (1) trailing extra token in shipper.name ("CO. EXTRA"), (2) single differing word in
    # addressLine ("DELHI" instead of "MUMBAI"), (3) completely omitted vesselName.
    greedy_obj = json.loads(ref_text)
    greedy_obj["parties"]["shipper"]["name"] = "ALFORSAN TRADING CO. EXTRA"
    greedy_obj["parties"]["shipper"]["addressLine"] = "123 PORT ROAD, DELHI, INDIA"
    del greedy_obj["transport"]["vesselName"]
    greedy_text = json.dumps(greedy_obj, separators=(",", ":"))
    greedy_ids = [*tok(greedy_text)["input_ids"], tok.eos_token_id]

    rewards = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.0,
        field_f1=0.5,
        cargo_relation_f1=0.25,
        category_f1=0.25,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
    )
    span_cfg = GrpoSpanCreditConfig(
        enabled=True,
        global_weight=0.25,
        span_weight=0.75,
        factored_presence_value_credit=True,
        attribute_missing_recall_to_structural_tokens=False,
        greedy_error_focus=True,
    )
    adv_cfg = GrpoAdvantageConfig(mode="dr_grpo", factored_signal_centering=False)
    luffy_diff = GrpoOffPolicyGuidanceConfig(
        enabled=True,
        max_discovery_rate=0.0,
        shaping_gamma=None,
        mask_shared_tokens_with_greedy=True,
    )

    res = compute_group_advantages(
        generated_texts=[greedy_text] * 4,
        completion_token_counts=[len(greedy_ids)] * 4,
        reference_text=ref_text,
        raw_source_text="",
        task=task,
        tokenizer=tok,
        reward_config=rewards,
        span_config=span_cfg,
        advantage_config=adv_cfg,
        completion_ids=[greedy_ids] * 4,
        off_policy_config=luffy_diff,
        reference_token_ids=ref_ids,
        greedy_idx=0,
    )
    assert res.off_policy_targets is not None
    _, ref_offs = build_offsets_from_token_ids(ref_ids, tok)
    active_pieces = [
        ref_text[ref_offs[i][0] : ref_offs[i][1]]
        for i, w in enumerate(res.off_policy_targets.token_weights)
        if w > 0.0
    ]
    # Wrong addressLine keeps strictly " MUMBAI" (strips shared "123", "PORT", "ROAD", "INDIA").
    # Omitted vesselName keeps both key + value tokens ("vesselName", "MAERSK", " DENVER").
    # Pure extra-token deletion in shipper.name ("EXTRA") keeps causal boundary token (".").
    assert active_pieces == [".", " MUMBAI", "vesselName", "MAERSK", " DENVER"]
    assert "$.documentPatch.parties.shipper.name" in res.off_policy_targets.guided_paths

    # Verify unshaped surgical NLL (`shaping_gamma=None`) gives exact `-w / denom` gradient.
    probs = torch.tensor([[0.01, 0.10, 0.80, 0.95]], dtype=torch.float32)
    log_p = torch.log(probs).detach().requires_grad_(True)
    weights = torch.tensor([[0.8, 0.0, 0.4, 0.0]], dtype=torch.float32)
    mask = torch.ones_like(weights, dtype=torch.bool)
    loss_cfg = GrpoLossConfig(normalization="dr_grpo_constant", constant_normalizer_tokens=4)
    out = compute_luffy_off_policy_loss(
        log_probs=log_p,
        token_weights=weights,
        completion_mask=mask,
        config=loss_cfg,
        shaping_gamma=None,
    )
    out.loss.backward()
    assert out.active_tokens == 2
    assert out.mean_shaped_ratio == pytest.approx(1.0, abs=1e-6)
    expected_grad = -weights / 4.0
    assert torch.allclose(log_p.grad, expected_grad, atol=1e-6)

    with pytest.raises(ValueError, match="shaping_gamma"):
        compute_luffy_off_policy_loss(
            log_probs=log_p.detach(),
            token_weights=weights,
            completion_mask=mask,
            config=loss_cfg,
            shaping_gamma=0.0,
        )
    with pytest.raises(ValueError, match="mask_shared_tokens_with_greedy"):
        compute_group_advantages(
            generated_texts=[greedy_text] * 2,
            completion_token_counts=[len(greedy_ids)] * 2,
            reference_text=ref_text,
            raw_source_text="",
            task=task,
            tokenizer=tok,
            reward_config=rewards,
            span_config=GrpoSpanCreditConfig(enabled=True, greedy_error_focus=False),
            advantage_config=adv_cfg,
            completion_ids=[greedy_ids] * 2,
            off_policy_config=luffy_diff,
            reference_token_ids=ref_ids,
            greedy_idx=None,
        )


def test_r34_v2i_flagship_deployment_configs_validate_cleanly() -> None:
    """Both R34 v2i b64 flagship configs must load cleanly with locked X-Ray settings."""

    root = Path(__file__).resolve().parents[1]
    dpo_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_span_dpo_v2i_unseen_local.yaml"
    )
    grpo_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_greedy_rlvr_v2i_unseen_local.yaml"
    )

    assert dpo_cfg.run.run_id == "r34-dr-grpo-span-dpo-v2i-b64-unseen"
    assert dpo_cfg.init.train_spatial_encoder is True
    assert dpo_cfg.span_dpo.enabled is True
    assert dpo_cfg.span_dpo.dpop_lambda == pytest.approx(2.0)
    assert dpo_cfg.span_dpo.rpo_nll_weight == pytest.approx(0.15)
    assert dpo_cfg.span_dpo.rpo_damping_gamma is None
    assert dpo_cfg.loss.kl_beta == pytest.approx(0.03)
    assert dpo_cfg.optimization.sft_anchor_l2_weight == pytest.approx(1500.0)
    assert dpo_cfg.optimization.prompts_per_step == 64
    assert dpo_cfg.optimization.max_steps == 50

    assert grpo_cfg.run.run_id == "r34-dr-grpo-greedy-rlvr-v2i-b64-unseen"
    assert grpo_cfg.init.train_spatial_encoder is True
    assert grpo_cfg.span_credit.enabled is True
    assert grpo_cfg.span_credit.global_weight == pytest.approx(0.25)
    assert grpo_cfg.off_policy_guidance.enabled is True
    assert grpo_cfg.off_policy_guidance.mask_shared_tokens_with_greedy is True
    assert grpo_cfg.off_policy_guidance.shaping_gamma == pytest.approx(0.1)
    assert grpo_cfg.loss.kl_beta == pytest.approx(0.03)
    assert grpo_cfg.optimization.sft_anchor_l2_weight == pytest.approx(1500.0)
    assert grpo_cfg.optimization.prompts_per_step == 64
    assert grpo_cfg.optimization.max_steps == 50

    for cfg in (dpo_cfg, grpo_cfg):
        assert cfg.sampling.difficulty_manifest_path is not None
        assert (root / cfg.sampling.difficulty_manifest_path).is_file()
        assert cfg.sampling.max_prompts_per_epoch == 2722


def test_span_dpo_composite_hunk_multipliers_and_v2i_ep3_config() -> None:
    """Span-DPO optional composite hunk multipliers scale Rel/Cat hunks symmetrically while
    defaulting to uniform weights, and the Ep-3 controlled A/B config matches v2i strictly."""

    with pytest.raises(ValueError):
        GrpoSpanDpoConfig(composite_metric_max_multiplier=0.5)

    # 2 replace hunks: token index 1 (ordinary FieldF1, mult=1.0) vs token index 4 (Rel/Cat, mult=3.0).
    win_ids = [10, 20, 30, 40, 50, 60]
    lose_ids = [10, 99, 30, 40, 88, 60]
    dw_uniform = compute_token_diff_dpo_weights(
        win_ids, lose_ids, boundary_weight=0.25, max_hunks=10, normalize_by_hunks=True
    )
    dw_weighted = compute_token_diff_dpo_weights(
        win_ids,
        lose_ids,
        boundary_weight=0.25,
        max_hunks=10,
        normalize_by_hunks=True,
        win_token_multipliers=[1.0, 1.0, 1.0, 1.0, 3.0, 1.0],
        lose_token_multipliers=[1.0, 1.0, 1.0, 1.0, 3.0, 1.0],
    )
    assert dw_uniform is not None and dw_weighted is not None
    assert dw_weighted.win_weights[1] == pytest.approx(dw_uniform.win_weights[1])
    assert dw_weighted.win_weights[4] == pytest.approx(3.0 * dw_uniform.win_weights[4])
    assert dw_weighted.lose_weights[4] == pytest.approx(3.0 * dw_uniform.lose_weights[4])
    assert dw_weighted.win_rpo_weights[4] == pytest.approx(3.0 * dw_uniform.win_rpo_weights[4])
    assert dw_weighted.win_weights[0] == 0.0 and dw_weighted.win_weights[2] == 0.0

    with pytest.raises(ValueError):
        compute_token_diff_dpo_weights(win_ids, lose_ids, win_token_multipliers=[1.0])

    # Controlled Ep-3 A/B config parity check against Ep-6 v2i Span-DPO config.
    root = Path(__file__).resolve().parents[1]
    ep6_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_span_dpo_v2i_unseen_local.yaml"
    )
    ep3_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_span_dpo_v2i_ep3_unseen_local.yaml"
    )
    assert ep3_cfg.run.run_id == "r34-dr-grpo-span-dpo-v2i-ep3-b64-unseen"
    assert ep3_cfg.init.sft_adapter_path.endswith("checkpoints/checkpoint-750")
    assert ep3_cfg.init.spatial_encoder_path is not None
    assert ep3_cfg.init.spatial_encoder_path.endswith("checkpoints/checkpoint-750/spatial-encoder")
    assert ep3_cfg.span_dpo == ep6_cfg.span_dpo
    assert ep3_cfg.span_dpo.route_composite_metrics is False
    assert ep3_cfg.optimization == ep6_cfg.optimization
    assert ep3_cfg.loss == ep6_cfg.loss
    assert ep3_cfg.sampling == ep6_cfg.sampling
    assert ep3_cfg.rollout == ep6_cfg.rollout
    assert ep3_cfg.rewards == ep6_cfg.rewards
    assert ep3_cfg.init.train_spatial_encoder == ep6_cfg.init.train_spatial_encoder


def test_span_dpo_loss_invariant_to_c_norm_and_seq_len() -> None:
    """Span-DPO must stay on canonical sequence scale (never / c_norm=1800 or / seq_len)."""

    win_lp = torch.tensor([[-0.5, -1.2, -0.3]])
    lose_lp = torch.tensor([[-0.5, -0.4, -0.3]])
    w_wt = torch.tensor([[0.0, 1.0, 0.0]])
    mask = torch.ones((1, 3), dtype=torch.bool)
    pre_kl = torch.tensor([[0.01, 0.02, 0.03]])

    cfg_10 = GrpoLossConfig(
        normalization="dr_grpo_constant",
        constant_normalizer_tokens=10,
        kl_beta=0.03,
        kl_estimator="full_vocab",
    )
    cfg_1800 = GrpoLossConfig(
        normalization="dr_grpo_constant",
        constant_normalizer_tokens=1800,
        kl_beta=0.03,
        kl_estimator="full_vocab",
    )
    cfg_seq = GrpoLossConfig(
        normalization="sequence_mean",
        kl_beta=0.03,
        kl_estimator="full_vocab",
    )

    out_10 = compute_span_dpo_loss(
        win_log_probs=win_lp.clone().requires_grad_(True),
        lose_log_probs=lose_lp.clone().requires_grad_(True),
        ref_win_log_probs=win_lp,
        ref_lose_log_probs=lose_lp,
        win_weights=w_wt,
        lose_weights=w_wt,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.15,
        rpo_nll_weight=0.15,
        loss_config=cfg_10,
        precomputed_lose_kl=pre_kl,
    )
    out_1800 = compute_span_dpo_loss(
        win_log_probs=win_lp.clone().requires_grad_(True),
        lose_log_probs=lose_lp.clone().requires_grad_(True),
        ref_win_log_probs=win_lp,
        ref_lose_log_probs=lose_lp,
        win_weights=w_wt,
        lose_weights=w_wt,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.15,
        rpo_nll_weight=0.15,
        loss_config=cfg_1800,
        precomputed_lose_kl=pre_kl,
    )
    out_seq = compute_span_dpo_loss(
        win_log_probs=win_lp.clone().requires_grad_(True),
        lose_log_probs=lose_lp.clone().requires_grad_(True),
        ref_win_log_probs=win_lp,
        ref_lose_log_probs=lose_lp,
        win_weights=w_wt,
        lose_weights=w_wt,
        win_mask=mask,
        lose_mask=mask,
        beta_dpo=0.15,
        rpo_nll_weight=0.15,
        loss_config=cfg_seq,
        precomputed_lose_kl=pre_kl,
    )
    expected = math.log(2.0) + 0.15 * 1.2 + 0.03 * 0.06
    assert out_10.loss.item() == pytest.approx(expected, abs=1e-6)
    assert out_1800.loss.item() == pytest.approx(expected, abs=1e-6)
    assert out_seq.loss.item() == pytest.approx(expected, abs=1e-6)


def test_greedy_error_focus_masks_global_term_and_blocks_extra_reinforcement() -> None:
    """`greedy_error_focus` must block global_term leakage onto greedy-correct leaves (preventing
    anti-specificity PACKAGE_* retreat) and never let positive global_term reinforce extra keys."""

    task = get_training_task(R34_TASK)
    tok = _CharTokenizer()
    ref_obj = {
        "billOfLadingNumber": "BL920",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
        },
        "goodsItemDetails": [
            {
                "description": "STEEL PARTS",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 10, "typeCategory": "PACKAGE_PACKAGE"}
                ],
            }
        ],
    }
    # Greedy rollout 0: got PACKAGE_PACKAGE RIGHT, but hallucinated an extra deliveryAgent.
    g0_obj = {
        **ref_obj,
        "parties": {
            **ref_obj["parties"],
            "deliveryAgent": {"name": "NOISE AGENT"},
        },
    }
    # Sibling rollout 1: ALSO hallucinated extra deliveryAgent AND randomly sampled PACKAGE_BAG
    # on the already-correct typeCategory leaf -> lower seq_adv than g0!
    g1_obj = {
        **g0_obj,
        "goodsItemDetails": [
            {
                "description": "STEEL PARTS",
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 10, "typeCategory": "PACKAGE_BAG"}
                ],
            }
        ],
    }
    t_ref = json.dumps(ref_obj, separators=(",", ":"))
    t_g0 = json.dumps(g0_obj, separators=(",", ":"))
    t_g1 = json.dumps(g1_obj, separators=(",", ":"))
    raw_ocr = "BL920 ALPHA SHIP BETA CONS NOISE AGENT 10 PACKAGES STEEL PARTS"

    rew_cfg = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.32,
        cargo_relation_f1=0.32,
        category_f1=0.32,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
    )
    res = compute_group_advantages(
        generated_texts=[t_g0, t_g1],
        completion_token_counts=[len(t_g0), len(t_g1)],
        reference_text=t_ref,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=rew_cfg,
        span_config=GrpoSpanCreditConfig(
            global_weight=0.25,
            span_weight=0.75,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            stage1_presence_weight=1.0,
            symmetric_extra_presence_credit=True,
            greedy_error_focus=True,
            span_positive_weight=0.5,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
        greedy_idx=0,
    )
    assert res.sequence_advantages[0] > 0.0 and res.sequence_advantages[1] < 0.0
    adv0, adv1 = res.token_advantages

    # 1. Zero anti-specificity leakage on greedy-correct `typeCategory` in BOTH rollouts!
    p0_start = t_g0.index("PACKAGE_PACKAGE")
    assert all(abs(adv0[i]) <= 1e-12 for i in range(p0_start, p0_start + len("PACKAGE_PACKAGE")))
    p1_start = t_g1.index("PACKAGE_BAG")
    assert all(abs(adv1[i]) <= 1e-12 for i in range(p1_start, p1_start + len("PACKAGE_BAG")))

    # 2. Zero positive reinforcement on greedy's hallucinated `deliveryAgent` extra leaf!
    ex0_start = t_g0.index('"deliveryAgent"')
    ex0_end = ex0_start + len('"deliveryAgent":{"name":"NOISE AGENT"}')
    assert all(adv0[i] <= 1e-12 for i in range(ex0_start, ex0_end))


def test_zero_discovery_extra_key_balanced_luffy_and_stage1b_contrast() -> None:
    """When 100% of rollouts emit an extra key, LUFFY + Stage-1b must place strictly zero-sum
    contrast on GT's closing delimiter (+) and the emitters' extra key (-), rescuing zero-var."""

    class _DecodableCharTokenizer(_CharTokenizer):
        eos_token_id = 999999
        pad_token_id = 0
        all_special_ids = [0, 999999]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(
                chr(i) for i in ids if not (skip_special_tokens and i in self.all_special_ids)
            )

    task = get_training_task(R34_TASK)
    tok = _DecodableCharTokenizer()
    ref_obj = {
        "billOfLadingNumber": "BL930",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
        },
    }
    extra_obj = {
        "billOfLadingNumber": "BL930",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {"name": "ALPHA SHIP"},
            "consignee": {"name": "BETA CONS"},
            "deliveryAgent": {"name": "HALLUCINATED AGENT"},
        },
    }
    t_ref = json.dumps(ref_obj, separators=(",", ":"))
    t_ex = json.dumps(extra_obj, separators=(",", ":"))
    ref_ids = [ord(c) for c in t_ref]
    ex_ids = [ord(c) for c in t_ex]
    raw_ocr = "BL930 ALPHA SHIP BETA CONS HALLUCINATED AGENT"

    rew_cfg = GrpoRewardWeightsConfig(
        json_valid=0.0,
        schema_valid=0.04,
        field_f1=0.96,
        cargo_relation_f1=0.0,
        category_f1=0.0,
        exact_match=0.0,
        hallucination_penalty=0.0,
        set_metric_mode="key_aligned",
    )
    res = compute_group_advantages(
        generated_texts=[t_ex, t_ex, t_ex],
        completion_token_counts=[len(ex_ids), len(ex_ids), len(ex_ids)],
        completion_ids=[ex_ids, ex_ids, ex_ids],
        reference_text=t_ref,
        reference_token_ids=ref_ids,
        raw_source_text=raw_ocr,
        task=task,
        tokenizer=tok,
        reward_config=rew_cfg,
        span_config=GrpoSpanCreditConfig(
            global_weight=0.0,
            span_weight=1.0,
            wrong_leaf_reward=0.0,
            enable_soft_partial_spans=False,
            attribute_missing_recall_to_structural_tokens=False,
            factored_presence_value_credit=True,
            stage1_presence_weight=1.0,
            symmetric_extra_presence_credit=True,
            greedy_error_focus=True,
            mask_shared_leaf_tokens=True,
            leaf_length_normalization="linear",
            zero_mean_group_span_advantages=True,
            route_composite_metrics_to_spans=False,
        ),
        advantage_config=GrpoAdvantageConfig(factored_signal_centering=False),
        off_policy_config=GrpoOffPolicyGuidanceConfig(
            enabled=True,
            max_discovery_rate=0.0,
            shaping_gamma=0.1,
            include_metric_multipliers=False,
            mask_shared_tokens_with_greedy=True,
        ),
        greedy_idx=0,
    )
    # Must NOT skip despite 3/3 identical rollouts!
    assert res.skipped_zero_variance is False
    assert res.off_policy_targets is not None
    assert "$.documentPatch.parties.deliveryAgent[extra_omit]" in res.off_policy_targets.guided_paths

    # GT's positive weight lands strictly on the closing `}` of `parties`.
    gt_pos_idxs = [i for i, w in enumerate(res.off_policy_targets.token_weights) if w > 1e-12]
    assert len(gt_pos_idxs) == 1
    assert t_ref[gt_pos_idxs[0]] == "}"
    gt_pos_mass = sum(res.off_policy_targets.token_weights)

    # All 3 on-policy rollouts get negative mass strictly on `deliveryAgent` key tokens, exact zero-sum!
    on_policy_neg_mass = 0.0
    for row in res.token_advantages:
        neg_chars = "".join(t_ex[i] for i, v in enumerate(row) if v < -1e-12)
        assert neg_chars == "deliveryAgent"
        assert all(v <= 1e-12 for v in row)
        on_policy_neg_mass += sum(row)
    assert gt_pos_mass > 0.5
    assert abs(gt_pos_mass + on_policy_neg_mass) < 1e-9


def test_sample_epoch_prompt_order_defaults_uniform_and_fails_loudly_on_silent_weight_noop() -> None:
    """Default real_doc_weight must be 1.0 (no real upweighting), uniform pools shuffle cleanly,
    and non-uniform weights with max_prompts_per_epoch >= len(pool) must fail loudly."""

    default_cfg = GrpoSamplingConfig()
    assert default_cfg.real_doc_weight == pytest.approx(1.0)
    assert default_cfg.synthetic_doc_weight == pytest.approx(1.0)

    uniform_examples = [
        GrpoPromptExample(
            document_id=f"doc_{i}",
            raw_source_text="x",
            input_text="x",
            reference_text="{}",
            input_ids=(2, 3),
            attention_mask=(1, 1),
            sampling_weight=1.0,
        )
        for i in range(10)
    ]
    out_u = sample_epoch_prompt_order(
        uniform_examples,
        epoch=0,
        sampling=GrpoSamplingConfig(max_prompts_per_epoch=20, shuffle_seed=7),
    )
    assert len(out_u) == 10
    assert {e.document_id for e in out_u} == {e.document_id for e in uniform_examples}

    weighted_examples = [
        GrpoPromptExample(
            document_id=f"doc_{i}",
            raw_source_text="x",
            input_text="x",
            reference_text="{}",
            input_ids=(2, 3),
            attention_mask=(1, 1),
            sampling_weight=3.5 if i < 2 else 1.0,
        )
        for i in range(10)
    ]
    with pytest.raises(ValueError, match="silently discarded"):
        sample_epoch_prompt_order(
            weighted_examples,
            epoch=0,
            sampling=GrpoSamplingConfig(max_prompts_per_epoch=10, shuffle_seed=7),
        )


def test_v2j_proof_run_deployment_configs_and_clean_manifest() -> None:
    """Validate both R34 v2j fresh-r16 deployment configs and the clean uniform v2j manifest."""

    root = Path(__file__).resolve().parents[1]
    dpo_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_span_dpo_v2j_unseen_local.yaml"
    )
    grpo_cfg = load_grpo_training_config(
        root / "configs/training/deployment/r34_dr_grpo_greedy_rlvr_v2j_unseen_local.yaml"
    )

    for cfg in (dpo_cfg, grpo_cfg):
        assert cfg.init.merge_sft_adapter_into_reference is True
        assert cfg.init.train_spatial_encoder is True
        assert cfg.peft.rank == 16
        assert cfg.peft.alpha == 32
        assert cfg.peft.use_rslora is True
        assert cfg.model.spatial_embeddings is not None
        assert cfg.model.spatial_embeddings.lr_multiplier == pytest.approx(0.5)
        assert cfg.sampling.real_doc_weight == pytest.approx(1.0)
        assert cfg.sampling.synthetic_doc_weight == pytest.approx(1.0)
        assert cfg.sampling.max_prompts_per_epoch is None
        assert cfg.optimization.prompts_per_step == 64
        assert cfg.optimization.max_steps == 50
        assert cfg.optimization.sft_anchor_l2_weight == pytest.approx(800.0)
        assert cfg.loss.kl_estimator == "full_vocab"
        assert cfg.loss.kl_beta == pytest.approx(0.03)
        assert cfg.sampling.difficulty_manifest_path is not None
        manifest_path = root / cfg.sampling.difficulty_manifest_path
        assert manifest_path.is_file()

    assert dpo_cfg.span_dpo.enabled is True
    assert dpo_cfg.span_dpo.route_composite_metrics is True
    assert dpo_cfg.span_dpo.composite_metric_max_multiplier == pytest.approx(3.0)
    assert dpo_cfg.optimization.learning_rate == pytest.approx(3.0e-6)
    assert dpo_cfg.optimization.max_grad_norm == pytest.approx(40.0)

    assert grpo_cfg.span_dpo.enabled is False
    assert grpo_cfg.span_credit.enabled is True
    assert grpo_cfg.span_credit.greedy_error_focus is True
    assert grpo_cfg.span_credit.span_positive_weight == pytest.approx(1.0)
    assert grpo_cfg.off_policy_guidance.enabled is True
    assert grpo_cfg.off_policy_guidance.mask_shared_tokens_with_greedy is True
    assert grpo_cfg.loss.constant_normalizer_tokens == 16
    assert grpo_cfg.optimization.learning_rate == pytest.approx(3.5e-6)
    assert grpo_cfg.optimization.max_grad_norm == pytest.approx(3.0)

    assert dpo_cfg.sampling.difficulty_manifest_path is not None
    manifest = json.loads((root / dpo_cfg.sampling.difficulty_manifest_path).read_text("utf-8"))
    weights = {float(r["weight"]) for r in manifest["records"].values()}
    assert weights == {0.0, 1.0}
    assert manifest["active_summary"]["excluded_package_contradictions"] == 27
    assert manifest["active_summary"]["active_imperfect_count"] == 2678


def test_fresh_rl_exact_geometry_and_bit_exact_lossless_sft_fusion() -> None:
    """Fresh lower-rank RL adapters must fuse with SFT into one bit-exact PEFT adapter."""

    torch.manual_seed(17)
    d_in, d_out = 24, 20
    sft_cfg = {"r": 64, "lora_alpha": 32, "use_rslora": True, "lora_dropout": 0.05}
    rl_cfg = {"r": 16, "lora_alpha": 32, "use_rslora": True, "lora_dropout": 0.0}
    s_sft = lora_scaling_from_config(sft_cfg)
    s_rl = lora_scaling_from_config(rl_cfg)
    assert s_sft == pytest.approx(4.0)
    assert s_rl == pytest.approx(8.0)

    ka = "base_model.model.model.decoder.layers.0.mlp.down_proj.lora_A.weight"
    kb = "base_model.model.model.decoder.layers.0.mlp.down_proj.lora_B.weight"
    ks = "base_model.model.model.encoder.text_model.spatial_encoder.out.weight"

    w_sft = {ka: torch.randn(64, d_in), kb: torch.randn(d_out, 64), ks: torch.randn(8, 8)}
    w_a = {ka: torch.randn(16, d_in), kb: torch.randn(d_out, 16), ks: w_sft[ks] + 0.1 * torch.ones(8, 8)}
    w_b = {ka: torch.randn(16, d_in), kb: torch.randn(d_out, 16), ks: w_sft[ks] - 0.05 * torch.ones(8, 8)}

    geom = compute_fresh_rl_task_vector_geometry(w_sft, w_a, rl_cfg, w_b, rl_cfg)
    assert geom.cross_term_rel_error_pct == 0.0
    assert geom.lora_norm_a > 0.0 and geom.lora_norm_b > 0.0
    assert geom.spatial_cosine == pytest.approx(-1.0, abs=1e-5)

    # Single-arm fusion (r = 64 + 16 = 80)
    fused1, fcfg1, _, _ = fuse_sft_and_fresh_rl_adapters(
        sft_weights=w_sft, sft_config=sft_cfg, rl_components=[(1.0, w_a, rl_cfg)]
    )
    assert fcfg1["r"] == 80 and fcfg1["use_rslora"] is True and fcfg1["lora_dropout"] == 0.0
    s_f1 = lora_scaling_from_config(fcfg1)
    exact1 = s_sft * (w_sft[kb] @ w_sft[ka]) + s_rl * (w_a[kb] @ w_a[ka])
    recon1 = s_f1 * (fused1[kb] @ fused1[ka])
    assert torch.allclose(recon1, exact1, atol=1e-4, rtol=1e-5)
    assert torch.allclose(fused1[ks], w_a[ks], atol=1e-6)

    # Two-arm merge fusion (r = 64 + 16 + 16 = 96)
    alpha_a, alpha_b = 0.7, 0.65
    fused2, fcfg2, _, _ = fuse_sft_and_fresh_rl_adapters(
        sft_weights=w_sft,
        sft_config=sft_cfg,
        rl_components=[(alpha_a, w_a, rl_cfg), (alpha_b, w_b, rl_cfg)],
    )
    assert fcfg2["r"] == 96
    s_f2 = lora_scaling_from_config(fcfg2)
    exact2 = (
        s_sft * (w_sft[kb] @ w_sft[ka])
        + alpha_a * s_rl * (w_a[kb] @ w_a[ka])
        + alpha_b * s_rl * (w_b[kb] @ w_b[ka])
    )
    recon2 = s_f2 * (fused2[kb] @ fused2[ka])
    assert torch.allclose(recon2, exact2, atol=1e-4, rtol=1e-5)
    expected_sp2 = w_sft[ks] + alpha_a * (w_a[ks] - w_sft[ks]) + alpha_b * (w_b[ks] - w_sft[ks])
    assert torch.allclose(fused2[ks], expected_sp2, atol=1e-6)





