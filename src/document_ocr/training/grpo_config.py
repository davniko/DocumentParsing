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
    """On-policy rollout sampling parameters (unconstrained by design during RL)."""

    backend: GrpoRolloutBackend = "hf_encoder_once"
    vllm_base_url: NonEmptyString | None = None
    vllm_model_name: NonEmptyString | None = None
    vllm_timeout_seconds: PositiveFloat = 120.0
    group_size: Annotated[int, Field(ge=2, le=64)] = 8
    batch_prompts: PositiveInteger | None = None
    max_batch_encoder_tokens: PositiveInteger = 24000
    enable_repetition_loop_stopping: bool = True
    zero_drift_merged_rollouts: bool = True
    temperature: Annotated[float, Field(gt=0.0, le=2.0)] = 0.7
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] = 0.95
    top_k: PositiveInteger | None = None
    max_new_tokens: PositiveInteger = 2048
    repetition_penalty: Annotated[float, Field(ge=1.0, le=2.0)] = 1.0

    @model_validator(mode="after")
    def vllm_backend_requires_endpoint(self) -> GrpoRolloutConfig:
        if self.backend == "vllm_server" and self.vllm_base_url is None:
            raise ValueError("rollout.backend='vllm_server' requires rollout.vllm_base_url")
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
        return self


class GrpoSpanCreditConfig(_StrictModel):
    """Field-attributed token/span-level credit assignment (`Span-Dr.GRPO`)."""

    enabled: bool = True
    global_weight: Annotated[float, Field(ge=0.0, le=1.0)] = 0.40
    span_weight: Annotated[float, Field(ge=0.0, le=1.0)] = 0.60
    correct_leaf_reward: FiniteFloat = 1.0
    wrong_leaf_reward: FiniteFloat = -1.0
    hallucinated_leaf_reward: FiniteFloat = -1.25
    syntax_error_penalty: FiniteFloat = -1.5
    syntax_error_window_tokens: PositiveInteger = 16
    attribute_missing_recall_to_structural_tokens: bool = True
    leaf_length_normalization: GrpoSpanLengthNorm = "sqrt"
    zero_mean_group_span_advantages: bool = True
    span_advantage_clip: PositiveFloat | None = 2.0

    @model_validator(mode="after")
    def weights_are_nonzero_when_enabled(self) -> GrpoSpanCreditConfig:
        if self.enabled and (self.global_weight + self.span_weight) <= 0.0:
            raise ValueError("span_credit.global_weight + span_weight must be positive")
        return self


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
    real_doc_weight: PositiveFloat = 3.0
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
    ]
    run: RunConfig
    model: ModelConfig
    prompt: PromptConfig
    task_constraints: TaskConstraintsConfig
    dataset: DatasetConfig
    init: GrpoInitConfig
    peft: LoraConfig
    rollout: GrpoRolloutConfig = Field(default_factory=GrpoRolloutConfig)
    rewards: GrpoRewardWeightsConfig = Field(default_factory=GrpoRewardWeightsConfig)
    span_credit: GrpoSpanCreditConfig = Field(default_factory=GrpoSpanCreditConfig)
    advantage: GrpoAdvantageConfig = Field(default_factory=GrpoAdvantageConfig)
    loss: GrpoLossConfig = Field(default_factory=GrpoLossConfig)
    sampling: GrpoSamplingConfig = Field(default_factory=GrpoSamplingConfig)
    optimization: GrpoOptimizationConfig = Field(default_factory=GrpoOptimizationConfig)
    runtime: RuntimeConfig
    evaluation: GrpoEvaluationConfig = Field(default_factory=GrpoEvaluationConfig)
    logging: LoggingConfig

    @model_validator(mode="after")
    def validate_grpo_invariants(self) -> GrpoTrainingConfig:
        if self.peft.init_lora_weights == "eva":
            raise ValueError(
                "GRPO RL LoRA should use standard zero-B initialization (init_lora_weights=true), "
                "not EVA calibration, so step 0 matches the exact SFT reference policy"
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
