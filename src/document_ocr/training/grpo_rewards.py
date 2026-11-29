"""Factored multi-signal verifiable reward engine and Span-Dr.GRPO credit assignment.

Evaluates every rollout against the exact task canonicalizer and `metrics.py`
matching semantics, tracks each signal independently (with active-support masking
for 0-container documents), penalizes OCR-ungrounded hallucinations (e.g. invented
seals or container digits), and optionally projects leaf-level group-relative
advantages directly onto each generated token span.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from document_ocr.training.grpo_config import (
    GrpoAdvantageConfig,
    GrpoRewardWeightsConfig,
    GrpoSpanCreditConfig,
)
from document_ocr.training.json_span_attribution import (
    map_raw_predicted_paths_to_aligned,
    parse_json_with_spans,
    project_char_span_scores_to_tokens,
)
from document_ocr.training.metrics import (
    PredictionAssessment,
    _assess_prediction,
    _relation_metric_profile,
)
from document_ocr.training.tasks import TrainingTask

_ALNUM_ONLY_RE = re.compile(r"[^A-Z0-9]")
_GROUNDED_LEAF_SUFFIXES = (
    ".equipmentIdentifier",
    ".sealNumbers[",
    ".hsCodes[",
    ".packageQuantity",
    ".grossWeight.value",
    ".netWeight.value",
    ".volume.value",
    ".verifiedGrossMass.value",
    ".vesselImoNumber",
)


@dataclass(frozen=True, slots=True)
class RolloutSignalScores:
    """Per-rollout decomposed verifiable reward signals."""

    json_valid: float
    schema_valid: float
    field_f1: float
    cargo_relation_f1: float | None  # None when active support is absent (e.g. 0-container doc)
    category_f1: float | None
    exact_match: float
    hallucination_rate: float
    length_excess: float
    ungrounded_paths: frozenset[str]
    total_reward: float
    assessment: PredictionAssessment


@dataclass(frozen=True, slots=True)
class GroupAdvantageResult:
    """Group-relative scalar + optional token-level advantages and signal diagnostics."""

    rollout_scores: tuple[RolloutSignalScores, ...]
    sequence_advantages: tuple[float, ...]
    token_advantages: tuple[list[float], ...]
    reward_mean: float
    reward_std: float
    reward_range: float
    skipped_zero_variance: bool
    signal_means: dict[str, float]
    signal_ranges: dict[str, float]


def _set_f1(predicted: frozenset[Any], reference: frozenset[Any]) -> float:
    if not predicted and not reference:
        return 1.0
    if not predicted or not reference:
        return 0.0
    tp = len(predicted & reference)
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (len(predicted) + len(reference))


def _value_grounded_in_ocr(raw_value: Any, *, raw_ocr: str, ocr_alnum: str) -> bool:
    """Fast deterministic check whether an identifier/number appears in source OCR."""

    if isinstance(raw_value, bool) or raw_value is None:
        return True
    if isinstance(raw_value, (int, float)):
        if not math.isfinite(float(raw_value)):
            return False
        if isinstance(raw_value, int) or float(raw_value).is_integer():
            digits = str(round(float(raw_value)))
            return digits in ocr_alnum or digits in raw_ocr
        text = f"{float(raw_value):.6f}".rstrip("0").rstrip(".")
        digits = text.replace(".", "")
        return text in raw_ocr or text.replace(".", ",") in raw_ocr or digits in ocr_alnum
    if isinstance(raw_value, str):
        compact = _ALNUM_ONLY_RE.sub("", raw_value.upper())
        if len(compact) < 3:
            return True
        return compact in ocr_alnum
    return True


def _find_ungrounded_paths(
    leaf_spans: dict[str, Any],
    *,
    raw_source_text: str,
) -> tuple[frozenset[str], int]:
    """Identify high-risk numeric/identifier leaves absent from source OCR."""

    if not leaf_spans or not raw_source_text:
        return frozenset(), 0
    ocr_alnum = _ALNUM_ONLY_RE.sub("", raw_source_text.upper())
    checked = 0
    ungrounded: set[str] = set()
    for path, span in leaf_spans.items():
        if not any(suffix in path for suffix in _GROUNDED_LEAF_SUFFIXES):
            continue
        checked += 1
        if not _value_grounded_in_ocr(span.value, raw_ocr=raw_source_text, ocr_alnum=ocr_alnum):
            ungrounded.add(path)
    return frozenset(ungrounded), checked


def score_rollout(
    *,
    generated_text: str,
    reference_text: str,
    raw_source_text: str,
    task: TrainingTask,
    weights: GrpoRewardWeightsConfig,
) -> RolloutSignalScores:
    """Compute exact factored verifiable signals for one generated JSON rollout."""

    profile = _relation_metric_profile(task)
    assessment = _assess_prediction(
        generated_text,
        reference_text,
        task,
        profile,
        case_sensitive=weights.case_sensitive,
    )
    json_valid = 1.0 if assessment.json_valid else 0.0
    schema_valid = 1.0 if assessment.schema_valid else 0.0
    exact_match = 1.0 if assessment.canonical_exact_match else 0.0
    field_f1 = _set_f1(assessment.predicted_field_values, assessment.reference_field_values)

    has_rel_support = bool(
        assessment.reference_cargo_relation_facts or assessment.predicted_cargo_relation_facts
    )
    cargo_rel_f1: float | None = (
        _set_f1(
            assessment.predicted_cargo_relation_facts,
            assessment.reference_cargo_relation_facts,
        )
        if has_rel_support
        else None
    )

    has_cat_support = bool(
        assessment.reference_category_values or assessment.predicted_category_values
    )
    category_f1: float | None = (
        _set_f1(assessment.predicted_category_values, assessment.reference_category_values)
        if has_cat_support
        else None
    )

    # Hallucination grounding check on high-risk identifiers/numbers (seals, containers, HS, mass).
    span_parse = parse_json_with_spans(generated_text) if assessment.json_valid else None
    if span_parse is not None and span_parse.valid:
        ungrounded_paths, checked_count = _find_ungrounded_paths(
            span_parse.leaf_spans, raw_source_text=raw_source_text
        )
        hallucination_rate = len(ungrounded_paths) / checked_count if checked_count > 0 else 0.0
    else:
        ungrounded_paths = frozenset()
        hallucination_rate = 0.0

    # Optional runaway-length excess penalty relative to reference length.
    ref_len = max(len(reference_text), 1)
    ratio = len(generated_text) / ref_len
    length_excess = max(0.0, ratio - weights.length_penalty_ratio_threshold)

    # Combine active positive signals with optional active-support weight renormalization.
    active_signals: list[tuple[float, float]] = [
        (weights.json_valid, json_valid),
        (weights.schema_valid, schema_valid),
        (weights.field_f1, field_f1),
        (weights.exact_match, exact_match),
    ]
    if cargo_rel_f1 is not None:
        active_signals.append((weights.cargo_relation_f1, cargo_rel_f1))
    elif not weights.active_support_renormalization:
        active_signals.append((weights.cargo_relation_f1, 1.0))

    if category_f1 is not None:
        active_signals.append((weights.category_f1, category_f1))
    elif not weights.active_support_renormalization:
        active_signals.append((weights.category_f1, 1.0))

    total_pos_weight = sum(w for w, _ in active_signals)
    base_weight_sum = (
        weights.json_valid
        + weights.schema_valid
        + weights.field_f1
        + weights.cargo_relation_f1
        + weights.category_f1
        + weights.exact_match
    )
    if weights.active_support_renormalization and total_pos_weight > 0.0:
        positive_score = sum(w * val for w, val in active_signals) * (
            base_weight_sum / total_pos_weight
        )
    else:
        positive_score = sum(w * val for w, val in active_signals)

    total_reward = (
        positive_score
        - weights.hallucination_penalty * hallucination_rate
        - weights.length_penalty * length_excess
    )

    return RolloutSignalScores(
        json_valid=json_valid,
        schema_valid=schema_valid,
        field_f1=field_f1,
        cargo_relation_f1=cargo_rel_f1,
        category_f1=category_f1,
        exact_match=exact_match,
        hallucination_rate=hallucination_rate,
        length_excess=length_excess,
        ungrounded_paths=ungrounded_paths,
        total_reward=total_reward,
        assessment=assessment,
    )


def _center_group_values(
    values: Sequence[float],
    *,
    mode: str,
) -> list[float]:
    n = len(values)
    if n == 0:
        return []
    mean = sum(values) / n
    if mode == "dr_grpo":
        return [v - mean for v in values]
    if mode == "rloo":
        if n == 1:
            return [0.0]
        total = sum(values)
        return [v - (total - v) / (n - 1) for v in values]
    if mode == "grpo_std":
        var = sum((v - mean) ** 2 for v in values) / n
        std = math.sqrt(var) + 1e-6
        return [(v - mean) / std for v in values]
    raise ValueError(f"unsupported advantage mode: {mode!r}")


def _clip_scalar(val: float, limit: float | None) -> float:
    if limit is None:
        return val
    return max(-limit, min(limit, val))


def compute_group_advantages(
    *,
    generated_texts: Sequence[str],
    completion_token_counts: Sequence[int],
    reference_text: str,
    raw_source_text: str,
    task: TrainingTask,
    tokenizer: Any,
    reward_config: GrpoRewardWeightsConfig,
    span_config: GrpoSpanCreditConfig,
    advantage_config: GrpoAdvantageConfig,
) -> GroupAdvantageResult:
    """Compute factored Dr. GRPO sequence + optional leaf-span token advantages for one group."""

    group_size = len(generated_texts)
    if group_size == 0 or len(completion_token_counts) != group_size:
        raise ValueError("generated_texts and completion_token_counts must be non-empty and equal")

    scores = tuple(
        score_rollout(
            generated_text=text,
            reference_text=reference_text,
            raw_source_text=raw_source_text,
            task=task,
            weights=reward_config,
        )
        for text in generated_texts
    )
    totals = [s.total_reward for s in scores]
    mean_r = sum(totals) / group_size
    var_r = sum((r - mean_r) ** 2 for r in totals) / group_size
    std_r = math.sqrt(var_r)
    range_r = max(totals) - min(totals)

    # Track per-signal means & spreads independently for rich RL telemetry.
    signal_series: dict[str, list[float]] = {
        "json_valid": [s.json_valid for s in scores],
        "schema_valid": [s.schema_valid for s in scores],
        "field_f1": [s.field_f1 for s in scores],
        "exact_match": [s.exact_match for s in scores],
        "hallucination_rate": [s.hallucination_rate for s in scores],
    }
    rel_vals = [s.cargo_relation_f1 for s in scores if s.cargo_relation_f1 is not None]
    if rel_vals:
        signal_series["cargo_relation_f1"] = rel_vals
    cat_vals = [s.category_f1 for s in scores if s.category_f1 is not None]
    if cat_vals:
        signal_series["category_f1"] = cat_vals

    signal_means = {k: sum(v) / len(v) for k, v in signal_series.items()}
    signal_ranges = {k: max(v) - min(v) for k, v in signal_series.items()}

    if range_r < advantage_config.min_group_reward_range:
        zeros = tuple([0.0] * cnt for cnt in completion_token_counts)
        return GroupAdvantageResult(
            rollout_scores=scores,
            sequence_advantages=tuple(0.0 for _ in range(group_size)),
            token_advantages=zeros,
            reward_mean=mean_r,
            reward_std=std_r,
            reward_range=range_r,
            skipped_zero_variance=True,
            signal_means=signal_means,
            signal_ranges=signal_ranges,
        )

    # Sequence-level advantage (either direct total or explicit factored per-signal centering).
    if advantage_config.factored_signal_centering and advantage_config.mode == "grpo_std":
        # Under grpo_std, centering & normalizing each active signal independently prevents
        # one high-variance signal from drowning out finer F1 signals.
        base_sum = (
            reward_config.json_valid
            + reward_config.schema_valid
            + reward_config.field_f1
            + reward_config.cargo_relation_f1
            + reward_config.category_f1
            + reward_config.exact_match
        )
        weighted_components: list[tuple[float, list[float]]] = [
            (reward_config.json_valid, [s.json_valid for s in scores]),
            (reward_config.schema_valid, [s.schema_valid for s in scores]),
            (reward_config.field_f1, [s.field_f1 for s in scores]),
            (reward_config.exact_match, [s.exact_match for s in scores]),
        ]
        if any(s.cargo_relation_f1 is not None for s in scores):
            weighted_components.append(
                (
                    reward_config.cargo_relation_f1,
                    [0.0 if s.cargo_relation_f1 is None else s.cargo_relation_f1 for s in scores],
                )
            )
        if any(s.category_f1 is not None for s in scores):
            weighted_components.append(
                (
                    reward_config.category_f1,
                    [0.0 if s.category_f1 is None else s.category_f1 for s in scores],
                )
            )
        active_w = sum(w for w, _ in weighted_components) or 1.0
        scale = (base_sum / active_w) if reward_config.active_support_renormalization else 1.0
        raw_seq_adv = [0.0] * group_size
        for weight, vals in weighted_components:
            if weight <= 0.0 or (max(vals) - min(vals)) < 1e-8:
                continue
            centered = _center_group_values(vals, mode=advantage_config.mode)
            for i in range(group_size):
                raw_seq_adv[i] += weight * scale * centered[i]
        if reward_config.hallucination_penalty > 0.0:
            h_vals = [s.hallucination_rate for s in scores]
            if max(h_vals) - min(h_vals) >= 1e-8:
                h_adv = _center_group_values(h_vals, mode=advantage_config.mode)
                for i in range(group_size):
                    raw_seq_adv[i] -= reward_config.hallucination_penalty * h_adv[i]
    else:
        raw_seq_adv = _center_group_values(totals, mode=advantage_config.mode)

    seq_adv = tuple(
        _clip_scalar(a, advantage_config.advantage_clip) for a in raw_seq_adv
    )

    if not span_config.enabled or span_config.span_weight <= 0.0:
        tok_advs = tuple(
            [seq_adv[i]] * completion_token_counts[i] for i in range(group_size)
        )
        return GroupAdvantageResult(
            rollout_scores=scores,
            sequence_advantages=seq_adv,
            token_advantages=tok_advs,
            reward_mean=mean_r,
            reward_std=std_r,
            reward_range=range_r,
            skipped_zero_variance=False,
            signal_means=signal_means,
            signal_ranges=signal_ranges,
        )

    # Span-Dr.GRPO: attribute exact leaf correctness/hallucination onto each rollout's token spans!
    ref_obj = task.canonicalize(json.loads(reference_text))
    ref_patch = task.document_facts(ref_obj)

    # 1. Score every leaf path in each valid rollout, and gather per-aligned-path group means.
    parsed_rollouts = [parse_json_with_spans(text) for text in generated_texts]
    rollout_leaf_raw_scores: list[dict[str, tuple[int, int, float]]] = []
    aligned_path_observations: dict[str, list[float]] = {}

    for parsed_res, sc in zip(parsed_rollouts, scores, strict=True):
        leaf_map: dict[str, tuple[int, int, float]] = {}
        if parsed_res.valid and parsed_res.parsed is not None:
            raw_patch = (
                parsed_res.parsed.get(task.document_field)
                if task.document_field is not None
                else parsed_res.parsed
            )
            if isinstance(raw_patch, dict):
                raw_to_aligned = map_raw_predicted_paths_to_aligned(
                    raw_patch,
                    ref_patch,
                    case_sensitive=reward_config.case_sensitive,
                )
                ref_exact_set = sc.assessment.reference_field_values
                ref_path_set = {p for p, _ in ref_exact_set}
                pred_exact_by_path = dict(sc.assessment.predicted_field_values)
                for raw_path, span in parsed_res.leaf_spans.items():
                    aligned_path = raw_to_aligned.get(raw_path, raw_path)
                    pred_val_str = pred_exact_by_path.get(aligned_path)
                    if pred_val_str is not None and (aligned_path, pred_val_str) in ref_exact_set:
                        leaf_r = span_config.correct_leaf_reward
                    elif raw_path in sc.ungrounded_paths or aligned_path not in ref_path_set:
                        leaf_r = span_config.hallucinated_leaf_reward
                    else:
                        leaf_r = span_config.wrong_leaf_reward
                    leaf_map[aligned_path] = (span.pair_start, span.pair_end, leaf_r)
                    aligned_path_observations.setdefault(aligned_path, []).append(leaf_r)
        rollout_leaf_raw_scores.append(leaf_map)

    # Group baseline per aligned leaf path (if a path wasn't emitted by some rollouts,
    # missing rollouts contribute 0.0 so emitting a correct field gets positive contrast!).
    path_baselines: dict[str, float] = {
        path: sum(obs) / group_size for path, obs in aligned_path_observations.items()
    }

    token_advantages_list: list[list[float]] = []
    g_w = span_config.global_weight
    s_w = span_config.span_weight
    norm_w = g_w + s_w

    for i in range(group_size):
        tok_count = completion_token_counts[i]
        global_term = (g_w / norm_w) * seq_adv[i]
        parsed_res = parsed_rollouts[i]

        if parsed_res.valid:
            char_spans: list[tuple[int, int, float]] = []
            for aligned_path, (c_start, c_end, leaf_r) in rollout_leaf_raw_scores[i].items():
                centered_leaf = _clip_scalar(
                    leaf_r - path_baselines.get(aligned_path, 0.0),
                    span_config.span_advantage_clip,
                )
                char_spans.append((c_start, c_end, centered_leaf))

            # Optional missing-recall signal placed on closing structural delimiters.
            if span_config.attribute_missing_recall_to_structural_tokens:
                ref_count = max(len(scores[i].assessment.reference_field_values), 1)
                tp = len(
                    scores[i].assessment.predicted_field_values
                    & scores[i].assessment.reference_field_values
                )
                recall_vals = [
                    len(s.assessment.predicted_field_values & s.assessment.reference_field_values)
                    / max(len(s.assessment.reference_field_values), 1)
                    for s in scores
                ]
                recall_adv = _clip_scalar(
                    (tp / ref_count) - (sum(recall_vals) / group_size),
                    span_config.span_advantage_clip,
                )
                for close_pos in parsed_res.structural_close_positions:
                    char_spans.append((close_pos, close_pos + 1, recall_adv))

            span_tok_adv = project_char_span_scores_to_tokens(
                generated_text=generated_texts[i],
                completion_token_count=tok_count,
                tokenizer=tokenizer,
                char_span_scores=char_spans,
                default_score=0.0,
            )
            combined = [
                _clip_scalar(
                    global_term + (s_w / norm_w) * s_adv,
                    advantage_config.advantage_clip,
                )
                for s_adv in span_tok_adv
            ]
        else:
            # Invalid JSON: localize extra syntax penalty onto the token window around error_pos.
            combined = [global_term] * tok_count
            if parsed_res.error_pos is not None and tok_count > 0:
                err_pos = parsed_res.error_pos
                err_spans = [
                    (
                        max(0, err_pos - 4),
                        len(generated_texts[i]),
                        span_config.syntax_error_penalty,
                    )
                ]
                err_tok = project_char_span_scores_to_tokens(
                    generated_text=generated_texts[i],
                    completion_token_count=tok_count,
                    tokenizer=tokenizer,
                    char_span_scores=err_spans,
                    default_score=0.0,
                )
                # Ensure syntax_error_window_tokens around the first hit get penalized.
                first_hit = next(
                    (idx for idx, val in enumerate(err_tok) if val != 0.0),
                    tok_count - 1,
                )
                win_start = max(0, first_hit - span_config.syntax_error_window_tokens // 2)
                for idx in range(win_start, tok_count):
                    penalty = _clip_scalar(
                        span_config.syntax_error_penalty,
                        span_config.span_advantage_clip,
                    )
                    combined[idx] = _clip_scalar(
                        global_term + (s_w / norm_w) * penalty,
                        advantage_config.advantage_clip,
                    )

        token_advantages_list.append(combined)

    return GroupAdvantageResult(
        rollout_scores=scores,
        sequence_advantages=seq_adv,
        token_advantages=tuple(token_advantages_list),
        reward_mean=mean_r,
        reward_std=std_r,
        reward_range=range_r,
        skipped_zero_variance=False,
        signal_means=signal_means,
        signal_ranges=signal_ranges,
    )
