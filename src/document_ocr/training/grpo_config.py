"""Strict YAML configuration for Encoder-Decoder Dr. GRPO / Span-Dr.GRPO RLVR post-training."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from document_ocr.training.config import (
    DatasetConfig,
    FiniteFloat,
    LoggingConfig,
    LoraConfig,
    ModelConfig,
    NonEmptyString,
    NonNegativeFloat,
    NonNegativeInteger,
    OpenUnitFloat,
    PositiveFloat,
    PositiveInteger,
    PromptConfig,
    RunConfig,
    RuntimeConfig,
    TaskConstraintsConfig,
    _parse_yaml_mapping,
    _StrictModel,
    _validate_config_path,
)

GrpoAdvantageMode = Literal["dr_grpo", "rloo", "grpo_std"]
GrpoLossNormalization = Literal["dr_grpo_constant", "group_token_mean", "sequence_mean"]
GrpoKlEstimator = Literal["k3", "k1", "full_vocab"]
GrpoRolloutBackend = Literal["hf_encoder_once", "vllm_server"]
GrpoSpanLengthNorm = Literal["none", "sqrt", "linear"]
GrpoSetMetricMode = Literal["tuple_set", "key_aligned"]
GrpoSpanDpoPairSource = Literal["on_policy", "minimal_gt", "hybrid"]


class GrpoInitConfig(_StrictModel):
    """SFT checkpoint & optional Pillar-1 spatial encoder initialization for RLVR."""

    sft_adapter_path: NonEmptyString
    sft_adapter_name: NonEmptyString | None = None
    spatial_encoder_path: NonEmptyString | None = None
    train_spatial_encoder: bool = False
    merge_sft_adapter_into_reference: bool = True

    @model_validator(mode="after")
    def validate_paths(self) -> GrpoInitConfig:
        _validate_config_path(self.sft_adapter_path)
        if self.spatial_encoder_path is not None:
            _validate_config_path(self.spatial_encoder_path)
        return self


class GrpoRolloutConfig(_StrictModel):
    """On-policy rollout sampling parameters (supports `llguidance` constrained decoding)."""

    backend: GrpoRolloutBackend = "hf_encoder_once"
    vllm_base_url: NonEmptyString | None = None
    vllm_model_name: NonEmptyString | None = None
    vllm_timeout_seconds: PositiveFloat = 120.0
    group_size: Annotated[int, Field(ge=2, le=64)] = 8
    batch_prompts: PositiveInteger | None = None
    max_batch_encoder_tokens: PositiveInteger = 24000
    enable_repetition_loop_stopping: bool = True
    zero_drift_merged_rollouts: bool = True
    constrained_decoding: bool = False
    include_greedy_rollout: bool = False
    temperature: Annotated[float, Field(gt=0.0, le=2.0)] = 0.7
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] = 0.95
    top_k: PositiveInteger | None = None
    max_new_tokens: PositiveInteger = 2048
    repetition_penalty: Annotated[float, Field(ge=1.0, le=2.0)] = 1.0

    @model_validator(mode="after")
    def validate_backend_invariants(self) -> GrpoRolloutConfig:
        if self.backend == "vllm_server" and self.vllm_base_url is None:
            raise ValueError("rollout.backend='vllm_server' requires rollout.vllm_base_url")
        if self.backend == "vllm_server" and self.constrained_decoding:
            raise ValueError(
                "rollout.constrained_decoding=true is only supported with "
                "rollout.backend='hf_encoder_once'"
            )
        if self.backend == "vllm_server" and self.include_greedy_rollout:
            raise ValueError(
                "rollout.include_greedy_rollout=true is only supported with "
                "rollout.backend='hf_encoder_once'"
            )
        return self


class GrpoRewardWeightsConfig(_StrictModel):
    """Independently configurable multi-signal verifiable rewards for structured B/L KIE."""

    json_valid: NonNegativeFloat = 0.15
    schema_valid: NonNegativeFloat = 0.15
    field_f1: NonNegativeFloat = 0.30
    cargo_relation_f1: NonNegativeFloat = 0.20
    category_f1: NonNegativeFloat = 0.15
    exact_match: NonNegativeFloat = 0.05
    hallucination_penalty: NonNegativeFloat = 0.15
    length_penalty: NonNegativeFloat = 0.0
    length_penalty_ratio_threshold: Annotated[float, Field(gt=1.0, le=5.0)] = 1.5
    case_sensitive: bool = False
    active_support_renormalization: bool = True
    set_metric_mode: GrpoSetMetricMode = "tuple_set"
    soft_string_match_threshold: Annotated[float, Field(gt=0.0, lt=1.0)] | None = None
    soft_string_max_partial_credit: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.85

    @model_validator(mode="after")
    def at_least_one_positive_signal(self) -> GrpoRewardWeightsConfig:
        positive_total = (
            self.json_valid
            + self.schema_valid
            + self.field_f1
            + self.cargo_relation_f1
            + self.category_f1
            + self.exact_match
        )
        if positive_total <= 0.0:
            raise ValueError("at least one positive GRPO reward signal must have weight > 0")
        if (
            self.soft_string_match_threshold is not None
            and self.soft_string_max_partial_credit <= self.soft_string_match_threshold
        ):
            raise ValueError(
                "rewards.soft_string_max_partial_credit must exceed "
                "rewards.soft_string_match_threshold"
            )
        return self


class GrpoSpanCreditConfig(_StrictModel):
    """Field-attributed token/span-level credit assignment (`Span-Dr.GRPO`)."""

    enabled: bool = True
    global_weight: Annotated[float, Field(ge=0.0, le=1.0)] = 0.40
    span_weight: Annotated[float, Field(ge=0.0, le=1.0)] = 0.60
    correct_leaf_reward: FiniteFloat = 1.0
    wrong_leaf_reward: FiniteFloat = -1.0
    hallucinated_leaf_reward: FiniteFloat = -1.25
    extra_key_leaf_reward: FiniteFloat | None = None
    enable_soft_partial_spans: bool = True
    soft_partial_leaf_max_reward: Annotated[float, Field(ge=0.0, le=1.0)] = 0.65
    syntax_error_penalty: FiniteFloat = -1.5
    syntax_error_window_tokens: PositiveInteger = 16
    attribute_missing_recall_to_structural_tokens: bool = True
    factored_presence_value_credit: bool = False
    stage1_presence_weight: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0
    symmetric_extra_presence_credit: bool = False
    greedy_error_focus: bool = False
    span_positive_weight: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0
    localize_schema_errors: bool = False
    mask_shared_leaf_tokens: bool = False
    route_composite_metrics_to_spans: bool = False
    composite_metric_max_multiplier: PositiveFloat | None = None
    leaf_length_normalization: GrpoSpanLengthNorm = "sqrt"
    zero_mean_group_span_advantages: bool = True
    span_advantage_clip: PositiveFloat | None = 2.0

    @model_validator(mode="after")
    def weights_are_nonzero_when_enabled(self) -> GrpoSpanCreditConfig:
        if self.enabled and (self.global_weight + self.span_weight) <= 0.0:
            raise ValueError("span_credit.global_weight + span_weight must be positive")
        if (
            self.composite_metric_max_multiplier is not None
            and self.composite_metric_max_multiplier < 1.0
        ):
            raise ValueError("span_credit.composite_metric_max_multiplier must be >= 1.0")
        if (
            self.factored_presence_value_credit
            and self.attribute_missing_recall_to_structural_tokens
        ):
            raise ValueError(
                "span_credit.factored_presence_value_credit cannot be combined with "
                "attribute_missing_recall_to_structural_tokens (Stage-1 presence credit "
                "replaces coarse structural recall attribution)"
            )
        if self.symmetric_extra_presence_credit and not self.factored_presence_value_credit:
            raise ValueError(
                "span_credit.symmetric_extra_presence_credit=true requires "
                "span_credit.factored_presence_value_credit=true"
            )
        return self


class GrpoSpanDpoConfig(_StrictModel):
    """Online Minimal-Edit Token-Diff Span-DPO (+ optional RPO anchor) configuration.

    Contrasts a winning sequence against the model's live greedy prediction strictly on the
    differing token hunks (assigning exact 0.0 weight to every unchanged token) with exact
    KL regularization over the full losing trajectory.
    """

    enabled: bool = False
    pair_source: GrpoSpanDpoPairSource = "hybrid"
    beta_dpo: PositiveFloat = 0.5
    dpop_lambda: NonNegativeFloat = 0.0
    rpo_nll_weight: NonNegativeFloat = 0.15
    rpo_damping_gamma: PositiveFloat | None = None
    boundary_weight: Annotated[float, Field(ge=0.0, le=1.0)] = 0.25
    max_diff_hunks: PositiveInteger = 10
    normalize_by_hunks: bool = True
    route_composite_metrics: bool = False
    composite_metric_max_multiplier: PositiveFloat | None = None
    min_on_policy_reward_margin: NonNegativeFloat = 1e-4
    require_valid_greedy_json: bool = True

    @model_validator(mode="after")
    def validate_composite_multiplier(self) -> GrpoSpanDpoConfig:
        if (
            self.composite_metric_max_multiplier is not None
            and self.composite_metric_max_multiplier < 1.0
        ):
            raise ValueError("span_dpo.composite_metric_max_multiplier must be >= 1.0")
        return self


class GrpoOffPolicyGuidanceConfig(_StrictModel):
    """LUFFY-style mixed-policy off-policy leaf guidance on zero/low-discovery GT leaves.

    When all (or nearly all) on-policy rollouts fail to recover a ground-truth leaf, applies
    bounded regularized importance-sampling policy shaping `f(p) = p / (p + gamma)` strictly
    onto the missed GT leaf tokens, breaking past the on-policy Pass@K capability ceiling
    without full-sequence SFT calibration drift.
    """

    enabled: bool = False
    max_discovery_rate: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    shaping_gamma: PositiveFloat | None = 0.1
    weight: PositiveFloat = 1.0
    include_key_tokens_on_omitted: bool = True
    include_metric_multipliers: bool = True
    mask_shared_tokens_with_greedy: bool = False


class GrpoAdvantageConfig(_StrictModel):
    """Group-relative advantage estimation settings (Dr. GRPO default)."""

    mode: GrpoAdvantageMode = "dr_grpo"
    factored_signal_centering: bool = True
    advantage_clip: PositiveFloat | None = 3.0
    min_group_reward_range: NonNegativeFloat = 1e-4


class GrpoLossConfig(_StrictModel):
    """Dr. GRPO / DAPO policy-gradient objective and KL regularization."""

    normalization: GrpoLossNormalization = "dr_grpo_constant"
    constant_normalizer_tokens: PositiveInteger | None = None
    clip_eps_low: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.20
    clip_eps_high: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.28
    kl_beta: NonNegativeFloat = 0.02
    kl_estimator: GrpoKlEstimator = "k3"
    entropy_bonus_coef: NonNegativeFloat = 0.0


class GrpoSamplingConfig(_StrictModel):
    """RL prompt-pool difficulty filtering and real-vs-synthetic prioritization."""

    difficulty_manifest_path: NonEmptyString | None = None
    min_sft_error_rate: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    exclude_targets_exceeding_rollout_budget: bool = True
    real_doc_weight: PositiveFloat = 1.0
    synthetic_doc_weight: PositiveFloat = 1.0
    real_document_id_prefix: NonEmptyString = "doc_"
    max_prompts_per_epoch: PositiveInteger | None = None
    shuffle_seed: NonNegativeInteger = 424

    @model_validator(mode="after")
    def validate_manifest_path(self) -> GrpoSamplingConfig:
        if self.difficulty_manifest_path is not None:
            _validate_config_path(self.difficulty_manifest_path)
        return self


class GrpoOptimizationConfig(_StrictModel):
    """Optimizer & PPO-step budget for RLVR post-training."""

    num_epochs: PositiveFloat = 2.0
    max_steps: PositiveInteger = 400
    prompts_per_step: PositiveInteger = 4
    ppo_epochs: Annotated[int, Field(ge=1, le=8)] = 1
    micro_batch_rollouts: PositiveInteger = 2
    learning_rate: PositiveFloat = 1.5e-5
    warmup_steps: NonNegativeInteger = 20
    lr_scheduler_type: Literal["constant", "cosine", "linear"] = "cosine"
    min_lr_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    adam_beta1: OpenUnitFloat = 0.9
    adam_beta2: OpenUnitFloat = 0.999
    adam_epsilon: PositiveFloat = 1e-8
    weight_decay: NonNegativeFloat = 0.01
    sft_anchor_l2_weight: NonNegativeFloat = 0.0
    max_grad_norm: PositiveFloat = 1.0
    seed: NonNegativeInteger = 424


class GrpoEvaluationConfig(_StrictModel):
    """Deterministic greedy validation schedule during RLVR post-training."""

    split: Literal["validation", "test"] = "validation"
    case_sensitive: bool = False
    eval_steps: PositiveInteger = 50
    save_steps: PositiveInteger = 50
    eval_on_start: bool = True
    per_device_batch_size: PositiveInteger = 2
    max_batch_tokens: PositiveInteger = 80000
    save_predictions: bool = True
    constrained_decoding: bool = False
    generation_max_length: PositiveInteger = 3329
    metric_for_best_model: NonEmptyString = "extraction_composite_f1"


class GrpoTrainingConfig(_StrictModel):
    """Complete strict configuration for one Dr. GRPO / Span-Dr.GRPO RLVR run."""

    schema_version: Literal[1] = 1
    objective: Literal["dr_grpo_rlvr"] = "dr_grpo_rlvr"
    task: Literal[
        "bill_of_lading_extraction_v7_reduced_direct",
        "bill_of_lading_extraction_r32_reduced_direct",
        "bill_of_lading_extraction_r33_reduced_direct",
        "bill_of_lading_extraction_r34_reduced_direct",
        "bill_of_lading_extraction_r35_reduced_direct",
    ]
    run: RunConfig
    model: ModelConfig
    prompt: PromptConfig
    task_constraints: TaskConstraintsConfig | None = None
    dataset: DatasetConfig
    init: GrpoInitConfig
    peft: LoraConfig
    rollout: GrpoRolloutConfig = Field(default_factory=GrpoRolloutConfig)
    rewards: GrpoRewardWeightsConfig = Field(default_factory=GrpoRewardWeightsConfig)
    span_credit: GrpoSpanCreditConfig = Field(default_factory=GrpoSpanCreditConfig)
    span_dpo: GrpoSpanDpoConfig = Field(default_factory=GrpoSpanDpoConfig)
    off_policy_guidance: GrpoOffPolicyGuidanceConfig = Field(
        default_factory=GrpoOffPolicyGuidanceConfig
    )
    advantage: GrpoAdvantageConfig = Field(default_factory=GrpoAdvantageConfig)
    loss: GrpoLossConfig = Field(default_factory=GrpoLossConfig)
    sampling: GrpoSamplingConfig = Field(default_factory=GrpoSamplingConfig)
    optimization: GrpoOptimizationConfig = Field(default_factory=GrpoOptimizationConfig)
    runtime: RuntimeConfig
    evaluation: GrpoEvaluationConfig = Field(default_factory=GrpoEvaluationConfig)
    logging: LoggingConfig

    @model_validator(mode="after")
    def validate_grpo_invariants(self) -> GrpoTrainingConfig:
        requires_constraints = self.task != "bill_of_lading_extraction_r35_reduced_direct"
        if requires_constraints != (self.task_constraints is not None):
            raise ValueError(
                "GRPO tasks V7-R34 require task_constraints, while R35 uses self-contained "
                "closed enums and must set task_constraints=null"
            )
        if self.peft.init_lora_weights == "eva":
            raise ValueError(
                "GRPO RL LoRA should use standard zero-B initialization (init_lora_weights=true), "
                "not EVA calibration, so step 0 matches the exact SFT reference policy"
            )
        if self.span_credit.greedy_error_focus and not self.rollout.include_greedy_rollout:
            raise ValueError(
                "span_credit.greedy_error_focus=true requires rollout.include_greedy_rollout=true"
            )
        if (
            self.off_policy_guidance.enabled
            and self.off_policy_guidance.mask_shared_tokens_with_greedy
            and not self.rollout.include_greedy_rollout
        ):
            raise ValueError(
                "off_policy_guidance.mask_shared_tokens_with_greedy=true requires "
                "rollout.include_greedy_rollout=true"
            )
        if self.span_dpo.enabled and self.off_policy_guidance.enabled:
            raise ValueError(
                "span_dpo.enabled=true cannot be combined with off_policy_guidance.enabled=true"
            )
        if self.span_dpo.enabled and self.rollout.backend != "hf_encoder_once":
            raise ValueError(
                "span_dpo.enabled=true requires rollout.backend='hf_encoder_once'"
            )
        if self.model.spatial_embeddings is not None:
            if self.init.spatial_encoder_path is None:
                raise ValueError(
                    "model.spatial_embeddings requires init.spatial_encoder_path pointing to the "
                    "trained SFT spatial-encoder sidecar"
                )
            if self.dataset.fields.input_text != "joinedRawText":
                raise ValueError(
                    "model.spatial_embeddings requires dataset.fields.input_text='joinedRawText'"
                )
        if self.evaluation.save_steps % self.evaluation.eval_steps != 0:
            raise ValueError("evaluation.save_steps must be a multiple of evaluation.eval_steps")
        if self.model.dtype == "bfloat16" and not self.runtime.bf16:
            raise ValueError("bfloat16 model loading requires runtime.bf16=true")
        if self.model.dtype == "float16" and not self.runtime.fp16:
            raise ValueError("float16 model loading requires runtime.fp16=true")
        if self.model.dtype == "float32" and (self.runtime.bf16 or self.runtime.fp16):
            raise ValueError("float32 model loading is incompatible with mixed-precision flags")
        return self


def parse_grpo_training_config(payload: bytes | str) -> GrpoTrainingConfig:
    """Parse one strict Dr. GRPO YAML payload without importing torch."""

    return GrpoTrainingConfig.model_validate(
        _parse_yaml_mapping(payload, "GRPO training configuration"),
        strict=True,
    )


def load_grpo_training_config(path: Path) -> GrpoTrainingConfig:
    """Load one strict Dr. GRPO YAML configuration file."""

    return parse_grpo_training_config(path.read_bytes())
