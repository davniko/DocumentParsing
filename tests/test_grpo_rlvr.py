"""Unit tests for Pillar 2: JSON span attribution, factored Dr. GRPO rewards, and GRPO config."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from document_ocr.training.grpo_config import (
    GrpoAdvantageConfig,
    GrpoLossConfig,
    GrpoRewardWeightsConfig,
    GrpoRolloutConfig,
    GrpoSamplingConfig,
    GrpoSpanCreditConfig,
    load_grpo_training_config,
)
from document_ocr.training.grpo_loss import (
    compute_dr_grpo_loss,
    decoder_token_logprobs_and_entropy,
    decoder_token_logprobs_entropy_and_full_kl,
)
from document_ocr.training.grpo_rewards import compute_group_advantages, score_rollout
from document_ocr.training.grpo_trainer import (
    _SFT_REF_ADAPTER_NAME,
    GrpoPromptExample,
    _apply_continued_adapter_trainability,
    _backward_grpo_group_encoder_once,
    _build_grpo_optimizer,
    _emit_terminal_log,
    _encoder_has_trainable_parameters,
    _format_grpo_eval_log,
    _format_grpo_step_log,
    _forward_decoder_hidden_states,
    _forward_decoder_logprobs,
    _make_lr_scheduler,
    _order_epoch_prompts_with_local_length_bucketing,
    _reference_policy_context,
    _resolve_decoder_lm_head_projector,
    _save_grpo_policy_checkpoint,
    _take_next_rollout_batch,
    _validate_continued_sft_adapter_config,
    build_grpo_prompt_pool,
    capture_lora_base_snapshots,
    evaluate_grpo_checkpoint,
    generate_batched_group_rollouts_encoder_once,
    generate_group_rollouts_vllm,
    sample_epoch_prompt_order,
    zero_drift_merged_inference,
)
from document_ocr.training.json_span_attribution import (
    map_raw_predicted_paths_to_aligned,
    parse_json_with_spans,
    project_char_span_scores_to_tokens,
)
from document_ocr.training.spatial_alignment import SPATIAL_FEATURE_DIM
from document_ocr.training.spatial_config import SpatialEmbeddingConfig
from document_ocr.training.spatial_embeddings import SpatialBBoxEncoder
from document_ocr.training.tasks import get_training_task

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


def test_span_dr_grpo_bounds_syntax_error_window_and_centers_group_span_advantages() -> None:
    """Syntax penalty must stay within syntax_error_window_tokens and group span sum must be zero."""

    task = get_training_task(R33_TASK)
    tok = _JsonMockTokenizer()
    ref_text = task.serialize_target(task.canonicalize(_reference_r33_target(with_containers=False)))
    # Break JSON early near billOfLadingNumber while leaving dozens of valid trailing tokens.
    broken_text = ref_text.replace('"MAEU123456789"', '"MAEU"123456789"', 1)
    ocr = (
        "MAEU123456789 Deccan Exports Ltd INDIA Cairo Trading Co EGYPT "
        "Mundra Sokhna Port 100 BAGS COTTON YARN 12000 KG"
    )
    texts = [ref_text, ref_text, ref_text, broken_text]
    counts = [len(tok(t)["input_ids"]) + 1 for t in texts]

    # 1. Pure span-only (global_weight=0) without group centering: verify exact window bound!
    res_uncentered = compute_group_advantages(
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
            zero_mean_group_span_advantages=False,
        ),
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", advantage_clip=5.0),
    )
    broken_adv = res_uncentered.token_advantages[3]
    penalized_indices = [idx for idx, val in enumerate(broken_adv) if val < -0.5]
    assert 1 <= len(penalized_indices) <= 6
    # Trailing tokens far past the 6-token syntax error window must remain unpenalized (0.0).
    assert broken_adv[-1] == pytest.approx(0.0)
    assert broken_adv[-5] == pytest.approx(0.0)

    # 2. With zero_mean_group_span_advantages=True (default): total group span sum == 0.0!
    res_centered = compute_group_advantages(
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
            zero_mean_group_span_advantages=True,
        ),
        advantage_config=GrpoAdvantageConfig(mode="dr_grpo", advantage_clip=5.0),
    )
    total_span_sum = sum(sum(row) for row in res_centered.token_advantages)
    assert total_span_sum == pytest.approx(0.0, abs=1e-5)
    # Syntax-error tokens stay sharply negative while clean rollouts absorb positive mass.
    assert min(res_centered.token_advantages[3]) < -1.0
    assert sum(res_centered.token_advantages[0]) > 0.0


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
