"""Factored multi-signal verifiable reward engine and Span-Dr.GRPO credit assignment.

Evaluates every rollout against the exact task canonicalizer and `metrics.py`
matching semantics, tracks each signal independently (with active-support masking
for 0-container documents), penalizes OCR-ungrounded hallucinations (e.g. invented
seals or container digits), and optionally projects leaf-level group-relative
advantages directly onto each generated token span.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from document_ocr.training.grpo_config import (
    GrpoAdvantageConfig,
    GrpoOffPolicyGuidanceConfig,
    GrpoRewardWeightsConfig,
    GrpoSpanCreditConfig,
)
from document_ocr.training.json_span_attribution import (
    JsonLeafSpan,
    JsonSpanParseResult,
    build_offsets_from_token_ids,
    collect_char_span_group_token_indices,
    find_token_index_for_char,
    leaf_key_content_span,
    leaf_value_content_span,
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
_TRAILING_INDEX_RE = re.compile(r"\[\d+\]$")
_GENERIC_INDEX_RE = re.compile(r"\[\d+\]")
_SCHEMA_KEY_ORDER_CACHE: dict[str, dict[str, tuple[str, ...]]] = {}
# Exact leaf-path patterns mirroring `metrics._mpci_aligned_facts` and
# `metrics._relation_explicit_facts` so `route_composite_metrics_to_spans` routes
# RelF1 & CatF1 credit onto their exact participating leaves.
_MPCI_CTR_LEAF_RE = re.compile(
    r"^(containerInformation\[\d+\])\.(equipmentIdentifier|sizeCategory|typeCategory)$"
)
_MPCI_PKG_CAT_RE = re.compile(
    r"^goodsItemDetails\[\d+\]\.numberAndTypeOfPackages\[\d+\]\."
    r"(typeCategory|packageFamily|packageMaterial|packageQualifiers\[\d+\])$"
)
_MPCI_R35_SEAL_LEAF_RE = re.compile(
    r"^(containerInformation\[\d+\]\.seals\[\d+\])\.(sealNumber|sealingParty)$"
)
_MPCI_R35_PID_LEAF_RE = re.compile(
    r"^(parties\.(?:shipper|consignee|forwardingAgent|deliveryAgent|consolidator|"
    r"notifyParties\[\d+\])\.partyIdentifiers\[\d+\])\.(identifierType|value)$"
)
_MPCI_DG_LEAF_RE = re.compile(
    r"^(goodsItemDetails\[\d+\]\.dangerousGoods\[\d+\])\."
    r"(unNumber|hazardCategory|packingGroupCategory|subsidiaryHazardCategories\[\d+\])$"
)
_MPCI_SPLIT_LEAF_RE = re.compile(
    r"^(goodsItemDetails\[\d+\]\.splitGoodsPlacement\[\d+\])\."
    r"(equipmentIdentifier|packageQuantity)$"
)
_LEGACY_CTR_LEAF_RE = re.compile(
    r"^(containers\[\d+\])\.(containerNumber|sizeCategory|typeCategory)$"
)
_LEGACY_PKG_LEAF_RE = re.compile(r"^cargoPackages\[\d+\]\.(groupId|packageId|typeCategory)$")
_LEGACY_DG_LEAF_RE = re.compile(
    r"^(cargoGroups\[\d+\]\.dangerousGoods\[\d+\])\."
    r"(unNumber|hazardCategory|packingGroupCategory|subsidiaryHazardCategories\[\d+\])$"
)
_LEGACY_ALLOC_LEAF_RE = re.compile(
    r"^(cargoAllocationGroups\[\d+\])\.("
    r"coverage|packageIds\[\d+\]|"
    r"(allocations\[\d+\])\.(containerNumber|packageQuantity|packageId))$")
_GROUNDED_LEAF_SUFFIXES = (
    ".bookingNumber",
    ".equipmentIdentifier",
    ".sealNumbers[",
    ".sealNumber",
    ".partyIdentifiers[",
    ".carrierCode",
    ".hsCodes[",
    ".packageQuantity",
    ".grossWeight.value",
    ".netWeight.value",
    ".volume.value",
    ".verifiedGrossMass.value",
    ".vesselImoNumber",
)
# Schema-verified R34/R35 free-text OCR string leaf names eligible for ANLS-style Normalized Edit
# Similarity (NED) partial credit in training rewards. All atomic fields (numbers, dates, enums,
# categories, countries, container/BL/booking/seal/HS/IMO/UN/voyage codes) remain strictly binary.
_SOFT_STRING_LEAF_NAMES = frozenset(
    {
        "name",
        "addressLine",
        "description",
        "handlingInstructions",
        "marksAndNumbers",
        "carrierName",
        "contactName",
        "phoneNumbers",
        "emailAddresses",
        "websiteUrls",
        "vesselName",
        "typeDescription",
        "typeOfPackages",
    }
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
class OffPolicyGuidanceTargets:
    """LUFFY off-policy GT token weights restricted strictly to missed GT leaves."""

    reference_token_ids: tuple[int, ...]
    token_weights: tuple[float, ...]
    guided_paths: tuple[str, ...]
    active_token_count: int


@dataclass(frozen=True, slots=True)
class TokenDiffDpoWeights:
    """Symmetric minimal-edit token-diff weights for Online Span-DPO.

    `win_rpo_weights` contains only `replace` and `insert` winning content weights (exact `0.0`
    on `delete`-boundary closing tokens) so an RPO NLL anchor never amplifies unconditional
    closing-brace emission when `lose` hallucinated an extra key.
    """

    win_weights: tuple[float, ...]
    lose_weights: tuple[float, ...]
    win_rpo_weights: tuple[float, ...]
    num_hunks: int
    active_win_tokens: int
    active_lose_tokens: int


def compute_span_dpo_token_multipliers(
    token_ids: Sequence[int],
    *,
    tokenizer: Any,
    task: TrainingTask,
    assessment: PredictionAssessment,
    reward_config: GrpoRewardWeightsConfig,
    max_multiplier: float | None = None,
) -> tuple[float, ...]:
    """Map exact L2-equalized RelF1/CatF1 composite leaf multipliers onto `token_ids`.

    Uses interior key and value spans (`leaf_key_content_span` and `leaf_value_content_span`)
    so multipliers cover both inserted/deleted key-value pairs (e.g., `splitGoodsPlacement`
    `packageQuantity` or `typeCategory`) without spilling onto boundary delimiter tokens of
    neighboring `FieldF1`-only leaves. Returns uniform `1.0` multipliers when the task has no
    structured relation/category profile or when `token_ids` do not parse as valid JSON.
    """

    n_tok = len(token_ids)
    if n_tok == 0:
        return ()
    profile = _relation_metric_profile(task)
    if not profile.supported:
        return (1.0,) * n_tok

    decoded_text, offsets = build_offsets_from_token_ids(token_ids, tokenizer)
    span_root = "$" if task.document_field is not None else "$.documentPatch"
    parsed = parse_json_with_spans(decoded_text, root_path=span_root)
    if not parsed.valid or not parsed.leaf_spans:
        return (1.0,) * n_tok

    leaf_mults = _composite_metric_leaf_multipliers(
        parsed.leaf_spans.keys(),
        observed_aligned_paths=parsed.leaf_spans.keys(),
        num_ref_fields=len(assessment.reference_field_values),
        num_ref_relations=len(assessment.reference_cargo_relation_facts),
        num_ref_categories=len(assessment.reference_category_values),
        has_rel_support=bool(assessment.reference_cargo_relation_facts),
        has_cat_support=bool(assessment.reference_category_values),
        reward_config=reward_config,
        mpci_aligned_v6=profile.mpci_aligned_v6,
        max_multiplier=max_multiplier,
    )
    if not leaf_mults:
        return (1.0,) * n_tok

    probe_spans: list[tuple[int, int, float, int]] = []
    grp_mults: dict[int, float] = {}
    for grp_id, (path, mult) in enumerate(leaf_mults.items()):
        span = parsed.leaf_spans.get(path)
        if span is None or mult <= 1.0:
            continue
        grp_mults[grp_id] = mult
        key_span = leaf_key_content_span(span, decoded_text)
        if key_span is not None and key_span[1] > key_span[0]:
            probe_spans.append((key_span[0], key_span[1], mult, grp_id))
        val_start, val_end = leaf_value_content_span(span, decoded_text)
        if val_end > val_start:
            probe_spans.append((val_start, val_end, mult, grp_id))

    if not probe_spans:
        return (1.0,) * n_tok

    grp_tok_indices = collect_char_span_group_token_indices(
        generated_text=decoded_text,
        completion_token_count=n_tok,
        offsets=offsets,
        char_span_scores=probe_spans,
        protect_json_delimiters=True,
    )
    tok_mults = [1.0] * n_tok
    for grp_id, tok_indices in grp_tok_indices.items():
        mult = grp_mults[grp_id]
        for tidx in tok_indices:
            if mult > tok_mults[tidx]:
                tok_mults[tidx] = mult
    return tuple(tok_mults)


def compute_token_diff_dpo_weights(
    win_ids: Sequence[int],
    lose_ids: Sequence[int],
    *,
    boundary_weight: float = 0.25,
    max_hunks: int = 10,
    normalize_by_hunks: bool = True,
    win_token_multipliers: Sequence[float] | None = None,
    lose_token_multipliers: Sequence[float] | None = None,
) -> TokenDiffDpoWeights | None:
    """Compute symmetric minimal-edit token-diff preference weights for `(win_ids, lose_ids)`.

    Unchanged (`equal`) tokens receive exact `0.0` weight so already-correct fields are untouched:
    - `replace`: `+m/len_w` across win hunk tokens, `+m/len_l` across lose hunk tokens.
    - `insert` (omitted in `lose`): `+m/len_w` across win hunk tokens, `+m*boundary_weight` on
      `lose[i1]` (the next key or closing delimiter skipped past the omitted branch).
    - `delete` (extra in `lose`): `+m/len_l` across extra lose tokens, `+m*boundary_weight` on
      `win[j1]` (exact mirror image).

    When `win_token_multipliers` / `lose_token_multipliers` are provided (e.g., L2-equalized
    composite RelF1/CatF1 multipliers), each hunk receives `m = max(1.0, max multiplier across
    its win/lose tokens)` symmetrically on both sides of the hunk.

    Returns `None` when the sequences are identical or differ by more than `max_hunks`.
    """

    if boundary_weight < 0.0:
        raise ValueError(f"boundary_weight must be non-negative, got {boundary_weight}")
    if max_hunks <= 0:
        raise ValueError(f"max_hunks must be positive, got {max_hunks}")
    if win_token_multipliers is not None and len(win_token_multipliers) != len(win_ids):
        raise ValueError(
            f"win_token_multipliers length ({len(win_token_multipliers)}) must match "
            f"win_ids length ({len(win_ids)})"
        )
    if lose_token_multipliers is not None and len(lose_token_multipliers) != len(lose_ids):
        raise ValueError(
            f"lose_token_multipliers length ({len(lose_token_multipliers)}) must match "
            f"lose_ids length ({len(lose_ids)})"
        )

    matcher = difflib.SequenceMatcher(a=lose_ids, b=win_ids, autojunk=False)
    opcodes = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    num_hunks = len(opcodes)
    if num_hunks == 0 or num_hunks > max_hunks:
        return None

    win_len = len(win_ids)
    lose_len = len(lose_ids)
    w_win = [0.0] * win_len
    w_win_rpo = [0.0] * win_len
    w_lose = [0.0] * lose_len

    for tag, i1, i2, j1, j2 in opcodes:
        hunk_mult = 1.0
        if win_token_multipliers is not None and j2 > j1:
            hunk_mult = max(hunk_mult, max(float(win_token_multipliers[j]) for j in range(j1, j2)))
        if lose_token_multipliers is not None and i2 > i1:
            hunk_mult = max(
                hunk_mult, max(float(lose_token_multipliers[i]) for i in range(i1, i2))
            )

        if tag == "replace":
            inv_w = hunk_mult / float(max(1, j2 - j1))
            inv_l = hunk_mult / float(max(1, i2 - i1))
            for j in range(j1, j2):
                w_win[j] += inv_w
                w_win_rpo[j] += inv_w
            for i in range(i1, i2):
                w_lose[i] += inv_l
        elif tag == "insert":
            inv_w = hunk_mult / float(max(1, j2 - j1))
            for j in range(j1, j2):
                w_win[j] += inv_w
                w_win_rpo[j] += inv_w
            if boundary_weight > 0.0 and i1 < lose_len:
                w_lose[i1] += hunk_mult * boundary_weight
        elif tag == "delete":
            inv_l = hunk_mult / float(max(1, i2 - i1))
            for i in range(i1, i2):
                w_lose[i] += inv_l
            if boundary_weight > 0.0 and j1 < win_len:
                w_win[j1] += hunk_mult * boundary_weight

    if normalize_by_hunks and num_hunks > 1:
        inv_hunks = 1.0 / float(num_hunks)
        w_win = [v * inv_hunks for v in w_win]
        w_win_rpo = [v * inv_hunks for v in w_win_rpo]
        w_lose = [v * inv_hunks for v in w_lose]

    active_w = sum(1 for v in w_win if v > 0.0)
    active_l = sum(1 for v in w_lose if v > 0.0)
    if active_w == 0 and active_l == 0:
        return None

    return TokenDiffDpoWeights(
        win_weights=tuple(w_win),
        lose_weights=tuple(w_lose),
        win_rpo_weights=tuple(w_win_rpo),
        num_hunks=num_hunks,
        active_win_tokens=active_w,
        active_lose_tokens=active_l,
    )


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
    off_policy_targets: OffPolicyGuidanceTargets | None = None


def _set_f1(predicted: frozenset[Any], reference: frozenset[Any]) -> float:
    if not predicted and not reference:
        return 1.0
    if not predicted or not reference:
        return 0.0
    tp = len(predicted & reference)
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (len(predicted) + len(reference))


def _key_aligned_fact_accuracy(
    predicted: frozenset[tuple[str, ...]],
    reference: frozenset[tuple[str, ...]],
    *,
    single_valued_kinds: frozenset[str],
) -> float:
    """Omission-free key-aligned Jaccard accuracy over structured relation/category fact tuples.

    For single-valued fact kinds (e.g. `container_size`, `package_type`,
    `container_package_quantity`), key identity is `fact[:-1]` and value is `fact[-1]`.
    A wrong value on a GT-present key counts as 1 error (identical to omitting it) instead of
    `1 FP + 1 FN = 2`, eliminating Bayes omission bias while strictly penalizing extra keys
    absent from GT. Multi-valued set facts (e.g. `goods_uses_container`,
    `subsidiaryHazardCategory`) treat the full tuple as key identity.
    """

    if not predicted and not reference:
        return 1.0
    if not predicted or not reference:
        return 0.0

    def _fact_key(fact: tuple[str, ...]) -> tuple[str, ...]:
        if fact and fact[0] in single_valued_kinds and len(fact) >= 2:
            return fact[:-1]
        return fact

    pred_keys = {_fact_key(f) for f in predicted}
    ref_keys = {_fact_key(f) for f in reference}
    denom = len(pred_keys | ref_keys)
    if denom == 0:
        return 1.0
    tp = len(predicted & reference)
    return float(tp) / float(denom)


_SINGLE_VALUED_CATEGORY_KINDS = frozenset(
    {
        "document_type",
        "container_size",
        "container_type",
        "sealing_party",
        "package_type",
        "package_family",
        "package_material",
        "hazardCategory",
        "packingGroupCategory",
    }
)
# Intentionally multi-valued (excluded from _SINGLE_VALUED_CATEGORY_KINDS):
# - `subsidiaryHazardCategory` (list per DG item)
# - `package_qualifier` (list per package row)
# - `party_identifier_type` (one `(role, value)` can legitimately carry dual types,
#   e.g. India PAN + IEC)
_SINGLE_VALUED_RELATION_KINDS = frozenset({"container_package_quantity"})


def _decode_json_string(serialized: str) -> str | None:
    """Decode a canonical JSON-serialized string scalar, or return None for non-strings."""

    if len(serialized) < 2 or serialized[0] != '"' or serialized[-1] != '"':
        return None
    if "\\" not in serialized:
        return serialized[1:-1]
    decoded = json.loads(serialized)
    return decoded if isinstance(decoded, str) else None


def _leaf_field_name(path: str) -> str:
    """Extract the terminal field name from a metric/span path, stripping any `[idx]`."""

    return _TRAILING_INDEX_RE.sub("", path.rsplit(".", 1)[-1])


def _is_soft_string_path(path: str) -> bool:
    """Return True when `path` is a schema-verified free-text OCR string leaf."""

    return _leaf_field_name(path) in _SOFT_STRING_LEAF_NAMES


def _normalized_edit_similarity(a: str, b: str, *, min_threshold: float = 0.0) -> float:
    """Exact ANLS-style Normalized Edit Similarity: `1 - levenshtein(a, b) / max(|a|, |b|)`.

    When ``min_threshold > 0``, returns ``0.0`` early whenever the exact similarity is
    provably strictly below ``min_threshold`` (length bound and DP row-minimum lower bound).
    """

    if a == b:
        return 1.0
    len_a = len(a)
    len_b = len(b)
    max_len = max(len_a, len_b)
    if max_len == 0:
        return 1.0
    if len_a == 0 or len_b == 0:
        return 0.0

    max_dist = (
        math.floor((1.0 - min_threshold) * max_len + 1e-12)
        if min_threshold > 0.0
        else max_len
    )
    if abs(len_a - len_b) > max_dist:
        return 0.0

    # Strip exact common prefix and non-overlapping suffix without changing edit distance.
    prefix = 0
    min_len = min(len_a, len_b)
    while prefix < min_len and a[prefix] == b[prefix]:
        prefix += 1
    end_a = len_a
    end_b = len_b
    while end_a > prefix and end_b > prefix and a[end_a - 1] == b[end_b - 1]:
        end_a -= 1
        end_b -= 1

    sub_a = a[prefix:end_a]
    sub_b = b[prefix:end_b]
    if not sub_a:
        dist = len(sub_b)
    elif not sub_b:
        dist = len(sub_a)
    else:
        if len(sub_a) < len(sub_b):
            sub_a, sub_b = sub_b, sub_a
        prev = list(range(len(sub_b) + 1))
        for i, ch_a in enumerate(sub_a, start=1):
            curr = [i]
            row_min = i
            for j, ch_b in enumerate(sub_b, start=1):
                cost = 0 if ch_a == ch_b else 1
                val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
                curr.append(val)
                if val < row_min:
                    row_min = val
            if row_min > max_dist:
                return 0.0
            prev = curr
        dist = prev[-1]

    if dist > max_dist:
        return 0.0
    return 1.0 - (dist / max_len)


def _key_aligned_field_accuracy(
    predicted: frozenset[tuple[str, str]],
    reference: frozenset[tuple[str, str]],
    *,
    threshold: float | None,
    max_partial_credit: float,
) -> float:
    """Omission-free key-aligned field accuracy (`soft_tp / |P_keys | R_keys|`).

    Bounded strictly in `[0.0, 1.0]`:
    - Wrong value (`0` partial credit) on a GT-present key scores identically to omitting it
      (`R(wrong) == R(omit)`), eliminating Bayes omission bias at every confidence level.
    - Soft near-miss (`sim >= threshold`) on a free-text string strictly beats omitting it while
      remaining strictly below exact match (`max_partial_credit < 1.0`).
    - Extra keys absent from GT increase the denominator `|P_keys | R_keys|` by 1, strictly
      deterring hallucinations.
    """

    if not predicted and not reference:
        return 1.0
    if not predicted or not reference:
        return 0.0
    ref_by_path = dict(reference)
    pred_paths = {path for path, _ in predicted}
    denom = len(pred_paths | ref_by_path.keys())
    if denom == 0:
        return 1.0
    soft_tp = 0.0
    for path, pred_val in predicted:
        ref_val = ref_by_path.get(path)
        if ref_val is None:
            continue
        if pred_val == ref_val:
            soft_tp += 1.0
            continue
        if threshold is None or not _is_soft_string_path(path):
            continue
        pred_str = _decode_json_string(pred_val)
        ref_str = _decode_json_string(ref_val)
        if pred_str is None or ref_str is None:
            continue
        sim = _normalized_edit_similarity(pred_str, ref_str, min_threshold=threshold)
        if sim >= threshold:
            soft_tp += min(max_partial_credit, sim)
    return soft_tp / float(denom)


def _soft_field_f1(
    predicted: frozenset[tuple[str, str]],
    reference: frozenset[tuple[str, str]],
    *,
    threshold: float,
    max_partial_credit: float,
) -> float:
    """Compute field F1 with ANLS-style NED soft-TP credit on free-text OCR string leaves.

    Exact matches receive ``1.0``. Mismatches on present-GT free-text string paths receive
    ``min(max_partial_credit, sim)`` when ``sim >= threshold`` and ``0.0`` otherwise, so
    emitting a near-miss strictly beats omitting it while retaining a sharp exact-match
    margin. All atomic fields remain strictly binary.
    """

    if not predicted and not reference:
        return 1.0
    if not predicted or not reference:
        return 0.0
    ref_by_path = dict(reference)
    soft_tp = 0.0
    for path, pred_val in predicted:
        ref_val = ref_by_path.get(path)
        if ref_val is None:
            continue
        if pred_val == ref_val:
            soft_tp += 1.0
            continue
        if not _is_soft_string_path(path):
            continue
        pred_str = _decode_json_string(pred_val)
        ref_str = _decode_json_string(ref_val)
        if pred_str is None or ref_str is None:
            continue
        sim = _normalized_edit_similarity(pred_str, ref_str, min_threshold=threshold)
        if sim >= threshold:
            soft_tp += min(max_partial_credit, sim)
    if soft_tp <= 0.0:
        return 0.0
    return (2.0 * soft_tp) / (len(predicted) + len(reference))


def _loc_to_raw_path(loc: Sequence[Any], *, root_path: str = "$.documentPatch") -> str:
    """Convert a Pydantic `ValidationError` location tuple into a span-parser raw path."""

    parts = [root_path]
    for seg in loc:
        if isinstance(seg, int):
            parts.append(f"[{seg}]")
        else:
            parts.append(f".{seg}")
    return "".join(parts)


def _find_schema_violating_raw_paths(
    parsed_obj: dict[str, Any],
    leaf_spans: Mapping[str, JsonLeafSpan],
    task: TrainingTask,
    *,
    root_path: str = "$.documentPatch",
) -> frozenset[str]:
    """Identify raw leaf paths in `parsed_obj` that fail schema or frozen-vocab validation."""

    if not leaf_spans:
        return frozenset()
    violating: set[str] = set()
    try:
        task.canonicalize(parsed_obj)
        return frozenset()
    except ValidationError as exc:
        for err in exc.errors():
            loc = err.get("loc", ())
            if not loc:
                continue
            loc_path = _loc_to_raw_path(loc, root_path=root_path)
            if loc_path in leaf_spans:
                violating.add(loc_path)
                continue
            # Direct scalar-array validators (skipping cascading `too_short` container wrappers).
            if err.get("type") == "too_short":
                continue
            loc_len = len(loc_path)
            for raw_path in leaf_spans:
                if raw_path.startswith(loc_path) and _TRAILING_INDEX_RE.fullmatch(
                    raw_path[loc_len:]
                ):
                    violating.add(raw_path)
    except ValueError:
        # Non-Pydantic frozen-vocabulary error raised by `TrainingTask.canonicalize`.
        pass

    if task.constraints is not None:
        container_tokens = set(task.constraints.containerCategoryTokens)
        package_tokens = set(task.constraints.packageCategoryTokens)
        for raw_path, span in leaf_spans.items():
            if not isinstance(span.value, str) or not raw_path.endswith(".typeCategory"):
                continue
            if ".containerInformation[" in raw_path or ".containers[" in raw_path:
                if span.value not in container_tokens:
                    violating.add(raw_path)
            elif (
                ".numberAndTypeOfPackages[" in raw_path or ".cargoPackages[" in raw_path
            ) and span.value not in package_tokens:
                violating.add(raw_path)

    return frozenset(violating)


def _mask_shared_leaf_token_indices(
    rollout_tokens: Sequence[tuple[int, float, list[int]]],
    *,
    offsets_by_rollout: Mapping[int, Sequence[tuple[int, int]]],
    generated_texts: Sequence[str],
    case_sensitive: bool,
) -> list[tuple[int, float, list[int]]]:
    """Strip exact group-common prefix/suffix tokens across a pure value-contrast leaf.

    Compares rendered token surface slices so behavior is identical across real SentencePiece/BPE
    tokenizers and mock test tokenizers. When trimming empties a rollout's slice (e.g. pure
    suffix truncation `"SOKHNA"` vs `"SOKHNA PORT"`, prefix deletion `"ST216672"` vs
    `"DC20-ST216672"`, or middle deletion `['A','B']` vs `['A','X','B']`), falls back to the
    single exact causal boundary token adjoining the divergence.
    """

    if len(rollout_tokens) < 2:
        return list(rollout_tokens)

    surfaces: list[list[str]] = []
    for rollout_idx, _, tok_indices in rollout_tokens:
        offsets = offsets_by_rollout[rollout_idx]
        text = generated_texts[rollout_idx]
        if case_sensitive:
            surfaces.append([text[offsets[t][0] : offsets[t][1]] for t in tok_indices])
        else:
            surfaces.append([text[offsets[t][0] : offsets[t][1]].casefold() for t in tok_indices])

    first = surfaces[0]
    if all(seq == first for seq in surfaces[1:]):
        return [
            (rollout_idx, centered_leaf, []) for rollout_idx, centered_leaf, _ in rollout_tokens
        ]

    min_len = min(len(seq) for seq in surfaces)
    if min_len == 0:
        return list(rollout_tokens)

    lcp = 0
    while lcp < min_len and all(seq[lcp] == first[lcp] for seq in surfaces[1:]):
        lcp += 1

    max_lcs = min_len - lcp
    lcs = 0
    while lcs < max_lcs and all(
        seq[len(seq) - 1 - lcs] == first[len(first) - 1 - lcs] for seq in surfaces[1:]
    ):
        lcs += 1

    if lcp == 0 and lcs == 0:
        return list(rollout_tokens)

    masked: list[tuple[int, float, list[int]]] = []
    for rollout_idx, centered_leaf, tok_indices in rollout_tokens:
        n_toks = len(tok_indices)
        end_idx = n_toks - lcs
        trimmed = tok_indices[lcp:end_idx]
        if not trimmed and n_toks > 0:
            # Causal boundary fallback: when a common suffix exists (middle or prefix deletion),
            # `tok_indices[lcp]` is the exact token emitted at the divergence step; otherwise
            # (pure suffix truncation), `tok_indices[lcp - 1]` is the final token before stop.
            boundary_pos = lcp if lcs > 0 else (lcp - 1)
            trimmed = [tok_indices[boundary_pos]]
        masked.append((rollout_idx, centered_leaf, trimmed))
    return masked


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
    if weights.set_metric_mode == "key_aligned":
        field_f1 = _key_aligned_field_accuracy(
            assessment.predicted_field_values,
            assessment.reference_field_values,
            threshold=weights.soft_string_match_threshold,
            max_partial_credit=weights.soft_string_max_partial_credit,
        )
    elif weights.soft_string_match_threshold is not None:
        field_f1 = _soft_field_f1(
            assessment.predicted_field_values,
            assessment.reference_field_values,
            threshold=weights.soft_string_match_threshold,
            max_partial_credit=weights.soft_string_max_partial_credit,
        )
    else:
        field_f1 = _set_f1(assessment.predicted_field_values, assessment.reference_field_values)

    has_rel_support = bool(
        assessment.reference_cargo_relation_facts or assessment.predicted_cargo_relation_facts
    )
    if has_rel_support:
        cargo_rel_f1: float | None = (
            _key_aligned_fact_accuracy(
                assessment.predicted_cargo_relation_facts,
                assessment.reference_cargo_relation_facts,
                single_valued_kinds=_SINGLE_VALUED_RELATION_KINDS,
            )
            if weights.set_metric_mode == "key_aligned"
            else _set_f1(
                assessment.predicted_cargo_relation_facts,
                assessment.reference_cargo_relation_facts,
            )
        )
    else:
        cargo_rel_f1 = None

    has_cat_support = bool(
        assessment.reference_category_values or assessment.predicted_category_values
    )
    if has_cat_support:
        category_f1: float | None = (
            _key_aligned_fact_accuracy(
                assessment.predicted_category_values,
                assessment.reference_category_values,
                single_valued_kinds=_SINGLE_VALUED_CATEGORY_KINDS,
            )
            if weights.set_metric_mode == "key_aligned"
            else _set_f1(assessment.predicted_category_values, assessment.reference_category_values)
        )
    else:
        category_f1 = None

    # Optional OCR substring grounding check (skipped completely when hallucination_penalty == 0).
    if weights.hallucination_penalty > 0.0 and assessment.json_valid:
        span_parse = parse_json_with_spans(generated_text)
        if span_parse.valid:
            ungrounded_paths, checked_count = _find_ungrounded_paths(
                span_parse.leaf_spans, raw_source_text=raw_source_text
            )
            hallucination_rate = (
                len(ungrounded_paths) / checked_count if checked_count > 0 else 0.0
            )
        else:
            ungrounded_paths = frozenset()
            hallucination_rate = 0.0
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


def _compute_sequence_advantages(
    scores: Sequence[RolloutSignalScores],
    *,
    reward_config: GrpoRewardWeightsConfig,
    advantage_config: GrpoAdvantageConfig,
) -> tuple[float, ...]:
    """Compute clipped group-relative sequence advantages over a set of rollout scores."""

    count = len(scores)
    if count == 0:
        return ()
    if count == 1:
        return (0.0,)

    totals = [s.total_reward for s in scores]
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
        raw_seq_adv = [0.0] * count
        for weight, vals in weighted_components:
            if weight <= 0.0 or (max(vals) - min(vals)) < 1e-8:
                continue
            centered = _center_group_values(vals, mode=advantage_config.mode)
            for idx in range(count):
                raw_seq_adv[idx] += weight * scale * centered[idx]
        if reward_config.hallucination_penalty > 0.0:
            h_vals = [s.hallucination_rate for s in scores]
            if max(h_vals) - min(h_vals) >= 1e-8:
                h_adv = _center_group_values(h_vals, mode=advantage_config.mode)
                for idx in range(count):
                    raw_seq_adv[idx] -= reward_config.hallucination_penalty * h_adv[idx]
    else:
        raw_seq_adv = _center_group_values(totals, mode=advantage_config.mode)

    return tuple(_clip_scalar(a, advantage_config.advantage_clip) for a in raw_seq_adv)


def _length_norm_scale(token_count: int, length_normalization: str) -> float:
    """Return per-token scale matching `leaf_length_normalization`."""

    safe_tokens = max(token_count, 1)
    if length_normalization == "linear":
        return 1.0 / float(safe_tokens)
    if length_normalization == "sqrt":
        return 1.0 / math.sqrt(safe_tokens)
    if length_normalization == "none":
        return 1.0
    raise ValueError(f"unsupported length_normalization: {length_normalization!r}")


def _normalized_window_score(score: float, token_count: int, length_normalization: str) -> float:
    """Scale a scalar window penalty consistently with `leaf_length_normalization`."""

    return score * _length_norm_scale(token_count, length_normalization)


def _projected_leaf_mass(
    centered_score: float, token_count: int, length_normalization: str
) -> float:
    """Return total token-summed mass that one leaf contributes after projection."""

    if token_count <= 0:
        return 0.0
    if length_normalization == "linear":
        return centered_score
    if length_normalization == "sqrt":
        return centered_score * math.sqrt(token_count)
    return centered_score * float(token_count)


def _strip_fact_path_root(aligned_path: str) -> str:
    if aligned_path.startswith("$.documentPatch."):
        return aligned_path[len("$.documentPatch.") :]
    if aligned_path.startswith("$."):
        return aligned_path[2:]
    return aligned_path


def _leaf_metric_fact_counts(
    stripped_path: str,
    *,
    observed_stripped: frozenset[str],
    mpci_aligned_v6: bool,
) -> tuple[int, int]:
    """Return `(k_rel, k_cat)` — exact count of cargo-relation & category facts this leaf anchors.

    Mirrors `metrics._mpci_aligned_facts` (v6/v7/R34) and `metrics._relation_explicit_facts`
    (v3-v5) 1-to-1 so span-level credit reflects exact `CompF1` leaf participation.
    """

    if mpci_aligned_v6:
        if stripped_path == "documentType":
            return 0, 1
        m_ctr = _MPCI_CTR_LEAF_RE.match(stripped_path)
        if m_ctr is not None:
            prefix, field = m_ctr.group(1), m_ctr.group(2)
            if field in ("sizeCategory", "typeCategory"):
                return 0, 1
            # `equipmentIdentifier` anchors `container_size`, `container_type`, & `sealing_party`.
            seal_sp_count = sum(
                1
                for p in observed_stripped
                if p.startswith(f"{prefix}.seals[") and p.endswith(".sealingParty")
            )
            k_cat = (
                int(f"{prefix}.sizeCategory" in observed_stripped)
                + int(f"{prefix}.typeCategory" in observed_stripped)
                + seal_sp_count
            )
            return 0, k_cat
        m_seal = _MPCI_R35_SEAL_LEAF_RE.match(stripped_path)
        if m_seal is not None:
            prefix, field = m_seal.group(1), m_seal.group(2)
            if field == "sealingParty":
                return 0, 1
            return 0, int(f"{prefix}.sealingParty" in observed_stripped)
        m_pid = _MPCI_R35_PID_LEAF_RE.match(stripped_path)
        if m_pid is not None:
            prefix, field = m_pid.group(1), m_pid.group(2)
            if field == "identifierType":
                return 0, 1
            return 0, int(f"{prefix}.identifierType" in observed_stripped)
        if _MPCI_PKG_CAT_RE.match(stripped_path) is not None:
            return 0, 1
        m_dg = _MPCI_DG_LEAF_RE.match(stripped_path)
        if m_dg is not None:
            prefix, field = m_dg.group(1), m_dg.group(2)
            if field != "unNumber":
                return 0, 1
            dg_prefix = f"{prefix}."
            k_cat = sum(
                1
                for p in observed_stripped
                if p.startswith(dg_prefix)
                and p[len(dg_prefix) :].startswith(
                    ("hazardCategory", "packingGroupCategory", "subsidiaryHazardCategories[")
                )
            )
            return 0, k_cat
        m_split = _MPCI_SPLIT_LEAF_RE.match(stripped_path)
        if m_split is not None:
            prefix, field = m_split.group(1), m_split.group(2)
            if field == "packageQuantity":
                return 1, 0
            # `equipmentIdentifier` emits `goods_uses_container` and anchors
            # `container_package_quantity` when `packageQuantity` is present.
            k_rel = 1 + int(f"{prefix}.packageQuantity" in observed_stripped)
            return k_rel, 0
        return 0, 0

    m_lctr = _LEGACY_CTR_LEAF_RE.match(stripped_path)
    if m_lctr is not None:
        prefix, field = m_lctr.group(1), m_lctr.group(2)
        if field in ("sizeCategory", "typeCategory"):
            return 0, 1
        k_cat = int(f"{prefix}.sizeCategory" in observed_stripped) + int(
            f"{prefix}.typeCategory" in observed_stripped
        )
        return 0, k_cat
    m_lpkg = _LEGACY_PKG_LEAF_RE.match(stripped_path)
    if m_lpkg is not None:
        field = m_lpkg.group(1)
        return (0, 1) if field == "typeCategory" else (1, 0)
    m_ldg = _LEGACY_DG_LEAF_RE.match(stripped_path)
    if m_ldg is not None:
        prefix, field = m_ldg.group(1), m_ldg.group(2)
        if field != "unNumber":
            return 0, 1
        dg_prefix = f"{prefix}."
        k_cat = sum(
            1
            for p in observed_stripped
            if p.startswith(dg_prefix)
            and p[len(dg_prefix) :].startswith(
                ("hazardCategory", "packingGroupCategory", "subsidiaryHazardCategories[")
            )
        )
        return 0, k_cat
    m_lalloc = _LEGACY_ALLOC_LEAF_RE.match(stripped_path)
    if m_lalloc is not None:
        group_prefix, rest, alloc_sub, alloc_field = (
            m_lalloc.group(1),
            m_lalloc.group(2),
            m_lalloc.group(3),
            m_lalloc.group(4),
        )
        if alloc_field == "containerNumber" and alloc_sub is not None:
            full_alloc = f"{group_prefix}.{alloc_sub}"
            k_rel = (
                1
                + int(f"{full_alloc}.packageQuantity" in observed_stripped)
                + int(f"{full_alloc}.packageId" in observed_stripped)
            )
            return k_rel, 0
        if rest:
            return 1, 0
    return 0, 0


def _composite_metric_leaf_multipliers(
    aligned_paths: Iterable[str],
    *,
    observed_aligned_paths: Iterable[str],
    num_ref_fields: int,
    num_ref_relations: int,
    num_ref_categories: int,
    has_rel_support: bool,
    has_cat_support: bool,
    reward_config: GrpoRewardWeightsConfig,
    mpci_aligned_v6: bool,
    max_multiplier: float | None = None,
) -> dict[str, float]:
    """Compute exact L2-equalized per-leaf multipliers routing RelF1 & CatF1 to spans.

    Under `CompF1 = (FieldF1 + RelF1 + CatF1) / 3`, each metric `M` with `N_M` independent
    leaves contributes gradient L2 norm proportional to `sqrt(N_M) * c_M`. Equalizing each
    metric's gradient L2 budget to its reward weight `w_M` yields `c_M ~ w_M / sqrt(N_M)`.
    Normalizing an ordinary field leaf (`k_rel=0, k_cat=0`) to `1.0` gives:

        m(p) = sqrt(1 + k_rel(p) * (w_R / w_F)^2 * (N_F / N_R)
                      + k_cat(p) * (w_C / w_F)^2 * (N_F / N_C))

    Multipliers depend strictly on group-level aligned path structure and reference counts, so
    every rollout observing a given path receives the exact same multiplier (preserving zero-mean
    per-leaf symmetry).
    """

    w_field = float(reward_config.field_f1)
    if w_field <= 0.0:
        return {}
    w_rel = float(reward_config.cargo_relation_f1) if has_rel_support else 0.0
    w_cat = float(reward_config.category_f1) if has_cat_support else 0.0
    if w_rel <= 0.0 and w_cat <= 0.0:
        return {}

    n_f = float(max(num_ref_fields, 1))
    rel_unit = (
        ((w_rel / w_field) ** 2) * (n_f / float(max(num_ref_relations, 1)))
        if w_rel > 0.0
        else 0.0
    )
    cat_unit = (
        ((w_cat / w_field) ** 2) * (n_f / float(max(num_ref_categories, 1)))
        if w_cat > 0.0
        else 0.0
    )
    observed_stripped = frozenset(_strip_fact_path_root(p) for p in observed_aligned_paths)

    multipliers: dict[str, float] = {}
    for path in aligned_paths:
        k_rel, k_cat = _leaf_metric_fact_counts(
            _strip_fact_path_root(path),
            observed_stripped=observed_stripped,
            mpci_aligned_v6=mpci_aligned_v6,
        )
        sq = 1.0 + k_rel * rel_unit + k_cat * cat_unit
        if sq > 1.0:
            mult = math.sqrt(sq)
            if max_multiplier is not None:
                mult = min(mult, max_multiplier)
            multipliers[path] = mult
    return multipliers


def _mask_gt_leaf_tokens_against_greedy(
    gt_toks: Sequence[int],
    *,
    decoded_ref: str,
    ref_offsets: Sequence[tuple[int, int]],
    greedy_toks: Sequence[int],
    greedy_text: str,
    greedy_offsets: Sequence[tuple[int, int]],
    case_sensitive: bool,
) -> list[int]:
    """Isolate strictly the differing GT leaf value tokens vs greedy's emitted value tokens.

    Uses exact `difflib.SequenceMatcher` over rendered token surfaces so shared prefix,
    middle, and suffix tokens already emitted by greedy receive `0.0` off-policy weight.
    On pure extra-token deletions in greedy (e.g. trailing comma `"Co.,"` vs GT `"Co."`),
    retains the exact causal boundary GT token adjoining the deletion.
    """

    if not gt_toks or not greedy_toks:
        return list(gt_toks)

    if case_sensitive:
        gt_surf = [decoded_ref[ref_offsets[t][0] : ref_offsets[t][1]] for t in gt_toks]
        gr_surf = [greedy_text[greedy_offsets[t][0] : greedy_offsets[t][1]] for t in greedy_toks]
    else:
        gt_surf = [decoded_ref[ref_offsets[t][0] : ref_offsets[t][1]].casefold() for t in gt_toks]
        gr_surf = [
            greedy_text[greedy_offsets[t][0] : greedy_offsets[t][1]].casefold()
            for t in greedy_toks
        ]

    matcher = difflib.SequenceMatcher(a=gr_surf, b=gt_surf, autojunk=False)
    diff_toks: list[int] = []
    delete_boundaries: list[int] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            diff_toks.extend(gt_toks[j1:j2])
        elif tag == "delete":
            bpos = j1 if j1 < len(gt_toks) else (len(gt_toks) - 1)
            delete_boundaries.append(gt_toks[bpos])

    if diff_toks:
        return diff_toks
    if delete_boundaries:
        return list(dict.fromkeys(delete_boundaries))
    return list(gt_toks)


def build_off_policy_gt_leaf_weights(
    *,
    reference_text: str,
    reference_token_ids: Sequence[int],
    rollout_scores: Sequence[RolloutSignalScores],
    valid_leaf_indices: Sequence[int],
    rollout_leaf_raw_scores: Sequence[Mapping[str, tuple[JsonLeafSpan, float, str]]],
    task: TrainingTask,
    tokenizer: Any,
    reward_config: GrpoRewardWeightsConfig,
    span_config: GrpoSpanCreditConfig,
    advantage_config: GrpoAdvantageConfig,
    guidance_config: GrpoOffPolicyGuidanceConfig,
    path_metric_multipliers: Mapping[str, float] | None = None,
    greedy_idx: int | None = None,
    greedy_text: str | None = None,
    greedy_offsets: Sequence[tuple[int, int]] | None = None,
    greedy_token_count: int | None = None,
) -> OffPolicyGuidanceTargets:
    """Compute per-token LUFFY off-policy weights strictly on zero/low-discovery GT leaves.

    For every GT leaf path whose on-policy exact-match discovery rate is at most
    `guidance_config.max_discovery_rate` (default `0.0`, i.e., `0/G` rollouts exact),
    computes the exact mixed-group Dr. GRPO advantage `(1.0 - mean_r_with_gt)` and projects
    it onto the GT token spans (built directly from `reference_token_ids`, never re-tokenized).
    When `guidance_config.mask_shared_tokens_with_greedy=True` and greedy emitted the leaf,
    masks out tokens already matching greedy via `SequenceMatcher` so already-correct
    continuation tokens receive exact weight `0.0`.
    """

    ref_ids = tuple(int(tid) for tid in reference_token_ids)
    n_ref = len(ref_ids)
    if n_ref == 0 or not guidance_config.enabled:
        return OffPolicyGuidanceTargets(
            reference_token_ids=ref_ids,
            token_weights=(0.0,) * n_ref,
            guided_paths=(),
            active_token_count=0,
        )

    decoded_ref, ref_offsets = build_offsets_from_token_ids(ref_ids, tokenizer)
    span_root = "$" if task.document_field is not None else "$.documentPatch"
    gt_parse = parse_json_with_spans(decoded_ref, root_path=span_root)
    if not gt_parse.valid or not gt_parse.leaf_spans:
        raise ValueError(
            f"LUFFY off-policy guidance failed to parse canonical reference JSON: "
            f"{gt_parse.error_msg} at pos {gt_parse.error_pos}"
        )

    valid_count = len(valid_leaf_indices)
    ref_exact_by_path = dict(rollout_scores[0].assessment.reference_field_values)
    mask_vs_greedy = (
        guidance_config.mask_shared_tokens_with_greedy
        and greedy_idx is not None
        and greedy_idx in valid_leaf_indices
        and greedy_text is not None
        and greedy_offsets is not None
        and greedy_token_count is not None
    )
    greedy_leaves = (
        rollout_leaf_raw_scores[greedy_idx]
        if mask_vs_greedy and greedy_idx is not None
        else {}
    )

    # Identify zero/low-discovery GT leaves & compute mixed-group Dr. GRPO positive weight.
    guided_entries: list[tuple[str, int, float]] = []
    probe_spans: list[tuple[int, int, float, int]] = []
    greedy_diff_targets: dict[int, JsonLeafSpan] = {}
    for grp_id, (gt_path, span) in enumerate(gt_parse.leaf_spans.items()):
        if gt_path not in ref_exact_by_path:
            continue
        exact_hits = 0
        emitted_count = 0
        raw_sum = 0.0
        for r_idx in valid_leaf_indices:
            obs = rollout_leaf_raw_scores[r_idx].get(gt_path)
            if obs is None:
                continue
            emitted_count += 1
            _, leaf_r, leaf_kind = obs
            raw_sum += leaf_r
            if leaf_kind == "correct":
                exact_hits += 1

        discovery_rate = (exact_hits / valid_count) if valid_count > 0 else 0.0
        if discovery_rate > guidance_config.max_discovery_rate:
            continue

        # Exact LUFFY mixed-group Dr. GRPO advantage for the GT expert trace (score = 1.0):
        # mean over (valid_count on-policy rollouts + 1 GT trace), clamped to >= 0.
        correct_r = float(span_config.correct_leaf_reward)
        mixed_mean = (raw_sum + correct_r) / float(valid_count + 1)
        leaf_adv = _clip_scalar(
            max(0.0, correct_r - mixed_mean),
            span_config.span_advantage_clip,
        )
        if leaf_adv <= 1e-12:
            continue

        greedy_obs = greedy_leaves.get(gt_path) if mask_vs_greedy else None
        val_start, val_end = leaf_value_content_span(span, decoded_ref)
        if mask_vs_greedy and greedy_obs is not None:
            # Greedy already emitted this key (with wrong value): target strictly the differing
            # value tokens and skip reinforcing the already-emitted key span.
            include_key = False
            greedy_diff_targets[grp_id] = greedy_obs[0]
        else:
            include_key = (
                guidance_config.include_key_tokens_on_omitted and emitted_count < valid_count
            ) or (valid_count == 0 and guidance_config.include_key_tokens_on_omitted)
        ranges: list[tuple[int, int]] = []
        if include_key:
            key_span = leaf_key_content_span(span, decoded_ref)
            if key_span is not None and key_span[1] > key_span[0]:
                ranges.append(key_span)
        if val_end > val_start:
            ranges.append((val_start, val_end))
        if not ranges:
            continue

        guided_entries.append((gt_path, grp_id, leaf_adv))
        for r_start, r_end in ranges:
            probe_spans.append((r_start, r_end, leaf_adv, grp_id))

    if not probe_spans:
        return OffPolicyGuidanceTargets(
            reference_token_ids=ref_ids,
            token_weights=(0.0,) * n_ref,
            guided_paths=(),
            active_token_count=0,
        )

    grp_tok_indices = collect_char_span_group_token_indices(
        generated_text=decoded_ref,
        completion_token_count=n_ref,
        offsets=ref_offsets,
        char_span_scores=probe_spans,
        protect_json_delimiters=True,
    )

    if mask_vs_greedy and greedy_diff_targets:
        assert greedy_text is not None
        assert greedy_offsets is not None
        assert greedy_token_count is not None
        greedy_probe_spans: list[tuple[int, int, float, int]] = []
        for grp_id, g_span in greedy_diff_targets.items():
            g_vs, g_ve = leaf_value_content_span(g_span, greedy_text)
            if g_ve > g_vs:
                greedy_probe_spans.append((g_vs, g_ve, 1.0, grp_id))
        greedy_tok_map = (
            collect_char_span_group_token_indices(
                generated_text=greedy_text,
                completion_token_count=greedy_token_count,
                offsets=greedy_offsets,
                char_span_scores=greedy_probe_spans,
                protect_json_delimiters=True,
            )
            if greedy_probe_spans
            else {}
        )
        for grp_id in greedy_diff_targets:
            gt_toks = grp_tok_indices.get(grp_id, [])
            gr_toks = greedy_tok_map.get(grp_id, [])
            if gt_toks and gr_toks:
                grp_tok_indices[grp_id] = _mask_gt_leaf_tokens_against_greedy(
                    gt_toks,
                    decoded_ref=decoded_ref,
                    ref_offsets=ref_offsets,
                    greedy_toks=gr_toks,
                    greedy_text=greedy_text,
                    greedy_offsets=greedy_offsets,
                    case_sensitive=reward_config.case_sensitive,
                )

    # Resolve optional composite multipliers directly for all guided GT leaves (including
    # leaves omitted by 100% of on-policy rollouts).
    mults: Mapping[str, float] = {}
    if guidance_config.include_metric_multipliers and span_config.route_composite_metrics_to_spans:
        profile = _relation_metric_profile(task)
        if profile.supported:
            ref_assess = rollout_scores[0].assessment
            mults = _composite_metric_leaf_multipliers(
                [p for p, _, _ in guided_entries],
                observed_aligned_paths=ref_exact_by_path.keys(),
                num_ref_fields=len(ref_assess.reference_field_values),
                num_ref_relations=len(ref_assess.reference_cargo_relation_facts),
                num_ref_categories=len(ref_assess.reference_category_values),
                has_rel_support=bool(ref_assess.reference_cargo_relation_facts),
                has_cat_support=bool(ref_assess.reference_category_values),
                reward_config=reward_config,
                mpci_aligned_v6=profile.mpci_aligned_v6,
                max_multiplier=span_config.composite_metric_max_multiplier,
            )

    tok_sums = [0.0] * n_ref
    tok_hits = [0] * n_ref
    guided_paths: list[str] = []
    for gt_path, grp_id, leaf_adv in guided_entries:
        toks = grp_tok_indices.get(grp_id, [])
        if not toks:
            continue
        guided_paths.append(gt_path)
        mult = mults.get(gt_path, 1.0)
        norm_scale = _length_norm_scale(len(toks), span_config.leaf_length_normalization)
        per_tok = _clip_scalar(leaf_adv * mult * norm_scale, advantage_config.advantage_clip)
        for tidx in toks:
            tok_sums[tidx] += per_tok
            tok_hits[tidx] += 1

    weights = tuple(
        (tok_sums[i] / tok_hits[i] if tok_hits[i] > 1 else tok_sums[i]) for i in range(n_ref)
    )
    active_count = sum(1 for w in weights if w > 0.0)
    return OffPolicyGuidanceTargets(
        reference_token_ids=ref_ids,
        token_weights=weights,
        guided_paths=tuple(guided_paths),
        active_token_count=active_count,
    )


def _parent_json_path(path: str) -> tuple[str | None, str]:
    """Split `path` into `(parent, child_segment)` e.g. `('$.a.b', '[1]')`."""

    if path.endswith("]"):
        lb = path.rfind("[")
        if lb > 0:
            return path[:lb], path[lb:]
    dot = path.rfind(".")
    if dot > 0:
        return path[:dot], path[dot:]
    return None, path


def _path_depth(path: str) -> int:
    return path.count(".") + path.count("[")


def _climb_path_to_depth(raw_path: str, target_depth: int) -> str:
    cur = raw_path
    while _path_depth(cur) > target_depth:
        parent, _ = _parent_json_path(cur)
        if parent is None:
            break
        cur = parent
    return cur


def _unwrap_schema_object_node(
    node: Mapping[str, Any],
    defs: Mapping[str, Any],
    *,
    seen_refs: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/") and ref not in seen_refs:
        target = defs.get(ref.removeprefix("#/$defs/"))
        if isinstance(target, Mapping):
            return _unwrap_schema_object_node(target, defs, seen_refs=seen_refs | {ref})
    for union_key in ("anyOf", "oneOf"):
        variants = node.get(union_key)
        if isinstance(variants, list):
            for variant in variants:
                if isinstance(variant, Mapping) and variant.get("type") != "null":
                    resolved = _unwrap_schema_object_node(variant, defs, seen_refs=seen_refs)
                    if "properties" in resolved or "items" in resolved:
                        return resolved
    return node


def _collect_schema_key_order(
    node: Mapping[str, Any],
    defs: Mapping[str, Any],
    generic_path: str,
    out: dict[str, tuple[str, ...]],
    *,
    visited: set[tuple[str, int]] | None = None,
) -> None:
    resolved = _unwrap_schema_object_node(node, defs)
    if visited is None:
        visited = set()
    state = (generic_path, id(resolved))
    if state in visited:
        return
    visited.add(state)

    props = resolved.get("properties")
    if isinstance(props, Mapping):
        keys = tuple(str(k) for k in props)
        if keys:
            out[generic_path] = keys
        for key, child in props.items():
            if isinstance(child, Mapping):
                _collect_schema_key_order(
                    child, defs, f"{generic_path}.{key}", out, visited=visited
                )
    items = resolved.get("items")
    if isinstance(items, Mapping):
        _collect_schema_key_order(items, defs, f"{generic_path}[]", out, visited=visited)


def _schema_property_order_for_task(
    task: TrainingTask,
    ref_patch: Mapping[str, Any],
) -> dict[str, tuple[str, ...]]:
    """Return canonical property declaration order per generic path (`llguidance` order)."""

    cached = _SCHEMA_KEY_ORDER_CACHE.get(task.name)
    if cached is None:
        parsed_order: dict[str, tuple[str, ...]] = {}
        try:
            schema_obj = json.loads(task.prompt_schema_json())
        except Exception:
            schema_obj = None
        if isinstance(schema_obj, Mapping):
            defs = schema_obj.get("$defs")
            defs_map: Mapping[str, Any] = defs if isinstance(defs, Mapping) else {}
            root_node = schema_obj
            if task.document_field is not None:
                props = schema_obj.get("properties")
                if isinstance(props, Mapping) and isinstance(
                    props.get(task.document_field), Mapping
                ):
                    root_node = props[task.document_field]
            _collect_schema_key_order(root_node, defs_map, "$.documentPatch", parsed_order)
        _SCHEMA_KEY_ORDER_CACHE[task.name] = parsed_order
        cached = parsed_order

    if cached:
        return cached

    # Fallback strictly for minimal/custom test tasks whose schema omits `properties`.
    fallback: dict[str, list[str]] = {}

    def _walk_ref(obj: Any, generic_path: str) -> None:
        if isinstance(obj, Mapping):
            cur = fallback.setdefault(generic_path, [])
            for k, v in obj.items():
                ks = str(k)
                if ks not in cur:
                    cur.append(ks)
                _walk_ref(v, f"{generic_path}.{ks}")
        elif isinstance(obj, list):
            for item in obj:
                _walk_ref(item, f"{generic_path}[]")

    _walk_ref(ref_patch, "$.documentPatch")
    return {k: tuple(v) for k, v in fallback.items()}


def _cap_path_multiplier(
    obs_rows: Sequence[tuple[int, float, Sequence[int]]],
    *,
    pos_scale: float,
    neg_scale: float,
    metric_mult: float,
    span_tok_cap: float | None,
    length_norm: str,
) -> float:
    """Symmetrically cap `metric_mult` so `advantage_clip` never clips only one sign."""

    if metric_mult <= 1.0 or span_tok_cap is None:
        return metric_mult
    max_tok_mag = 0.0
    for _, centered_val, active_toks in obs_rows:
        n_toks = len(active_toks)
        if n_toks == 0:
            continue
        cand_mag = abs(
            centered_val * (pos_scale if centered_val > 0.0 else neg_scale) * metric_mult
        ) * _length_norm_scale(n_toks, length_norm)
        if cand_mag > max_tok_mag:
            max_tok_mag = cand_mag
    if max_tok_mag > span_tok_cap:
        return metric_mult * (span_tok_cap / max_tok_mag)
    return metric_mult


def _locate_single_non_emitter_skip_token(
    *,
    branch_ap: str,
    par_ap: str,
    seg: str,
    par_depth: int,
    parsed_res: JsonSpanParseResult,
    leaves_by_aligned_path: Mapping[str, JsonLeafSpan],
    offsets: Sequence[tuple[int, int]],
    tok_lim: int,
    schema_key_order: Mapping[str, tuple[str, ...]],
) -> list[int]:
    """Locate the exact close/next-key decision token where `branch_ap` was omitted."""

    raw_par = par_ap
    if raw_par not in parsed_res.container_close_positions:
        sib_ap = next(
            (
                k
                for k in leaves_by_aligned_path
                if k.startswith(par_ap + ".") or k.startswith(par_ap + "[")
            ),
            None,
        )
        if sib_ap is not None:
            raw_par = _climb_path_to_depth(leaves_by_aligned_path[sib_ap].path, par_depth)
    if raw_par not in parsed_res.container_close_positions:
        return []
    if seg.startswith("["):
        cpos = parsed_res.container_close_positions[raw_par]
        t_pos = find_token_index_for_char(offsets, cpos, limit=tok_lim)
        return [t_pos] if t_pos is not None else []
    key_name = seg[1:]
    generic_par = _GENERIC_INDEX_RE.sub("[]", par_ap)
    g_order = schema_key_order.get(generic_par, ())
    target_rank = g_order.index(key_name) if key_name in g_order else len(g_order)
    decision_char = parsed_res.container_close_positions[raw_par]
    for kn, ks, _ in parsed_res.object_key_spans.get(raw_par, ()):
        rank_kn = g_order.index(kn) if kn in g_order else len(g_order)
        if rank_kn > target_rank:
            decision_char = ks
            break
    t_pos = find_token_index_for_char(offsets, decision_char, limit=tok_lim)
    return [t_pos] if t_pos is not None else []


def _locate_branch_emit_and_skip_tokens(
    *,
    branch_ap: str,
    emitters_set: set[int],
    non_emitters: Sequence[int],
    parsed_rollouts: Sequence[JsonSpanParseResult],
    rollout_leaf_raw_scores: Sequence[Mapping[str, tuple[JsonLeafSpan, float, str]]],
    valid_offsets: Mapping[int, Sequence[tuple[int, int]]],
    completion_token_counts: Sequence[int],
    schema_key_order: Mapping[str, tuple[str, ...]],
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Locate exact branch-opening/key tokens on emitters and skip/close tokens on non-emitters."""

    par_ap, seg = _parent_json_path(branch_ap)
    if par_ap is None:
        return {}, {}
    branch_depth = _path_depth(branch_ap)
    par_depth = _path_depth(par_ap)

    emit_toks_by_i: dict[int, list[int]] = {}
    skip_toks_by_i: dict[int, list[int]] = {}

    for i in sorted(emitters_set):
        offs = valid_offsets[i]
        pr = parsed_rollouts[i]
        tok_lim = completion_token_counts[i]
        leaves = rollout_leaf_raw_scores[i]
        sample_ap = next(
            (
                k
                for k in leaves
                if k == branch_ap
                or k.startswith(branch_ap + ".")
                or k.startswith(branch_ap + "[")
            ),
            None,
        )
        if sample_ap is None:
            continue
        raw_branch = _climb_path_to_depth(leaves[sample_ap][0].path, branch_depth)
        raw_par, raw_seg = _parent_json_path(raw_branch)
        if raw_par is None:
            continue
        if seg.startswith("["):
            arr_spans = pr.array_item_spans.get(raw_par)
            if arr_spans and raw_seg.startswith("["):
                raw_idx = int(raw_seg[1:-1])
                if 0 <= raw_idx < len(arr_spans):
                    item_start = arr_spans[raw_idx][0]
                    target_char = max(0, item_start - 1) if raw_idx > 0 else item_start
                    t_pos = find_token_index_for_char(offs, target_char, limit=tok_lim)
                    if t_pos is not None:
                        emit_toks_by_i[i] = [t_pos]
        else:
            key_name = seg[1:]
            for kn, ks, ke in pr.object_key_spans.get(raw_par, ()):
                if kn == key_name:
                    t_list = [
                        ti
                        for ti in range(min(len(offs), tok_lim))
                        if offs[ti][1] > offs[ti][0]
                        and offs[ti][1] > ks + 1
                        and offs[ti][0] < ke - 1
                    ]
                    if not t_list:
                        t0 = find_token_index_for_char(offs, ks, limit=tok_lim)
                        if t0 is not None:
                            t_list = [t0]
                    if t_list:
                        emit_toks_by_i[i] = t_list
                    break

    for i in non_emitters:
        skip_toks = _locate_single_non_emitter_skip_token(
            branch_ap=branch_ap,
            par_ap=par_ap,
            seg=seg,
            par_depth=par_depth,
            parsed_res=parsed_rollouts[i],
            leaves_by_aligned_path={k: v[0] for k, v in rollout_leaf_raw_scores[i].items()},
            offsets=valid_offsets[i],
            tok_lim=completion_token_counts[i],
            schema_key_order=schema_key_order,
        )
        if skip_toks:
            skip_toks_by_i[i] = skip_toks

    return emit_toks_by_i, skip_toks_by_i


def _scatter_symmetric_presence_contrast(
    *,
    pos_toks_by_i: Mapping[int, list[int]],
    neg_toks_by_i: Mapping[int, list[int]],
    metric_mult: float,
    presence_weight: float,
    span_config: GrpoSpanCreditConfig,
    span_tok_cap: float | None,
    valid_tok_sums: Mapping[int, list[float]],
    valid_tok_hits: Mapping[int, list[int]],
) -> None:
    """Apply strictly symmetric (1.0/1.0) zero-sum presence credit scaled by `presence_weight`.

    Never applies `span_positive_weight` (NSR damping is confined strictly to Stage-2 Value),
    preventing asymmetric negative hammering on closing delimiters (`}` / `]`).
    """

    if not pos_toks_by_i or not neg_toks_by_i or presence_weight <= 0.0:
        return
    len_norm = span_config.leaf_length_normalization
    active_n = len(pos_toks_by_i) + len(neg_toks_by_i)
    p_bar = len(pos_toks_by_i) / float(active_n)
    a_pos = _clip_scalar(1.0 - p_bar, span_config.span_advantage_clip) * presence_weight
    a_neg = _clip_scalar(-p_bar, span_config.span_advantage_clip) * presence_weight

    obs_stage1: list[tuple[int, float, list[int]]] = [
        *((i, a_pos, ts) for i, ts in pos_toks_by_i.items()),
        *((i, a_neg, ts) for i, ts in neg_toks_by_i.items()),
    ]
    pos_scale, neg_scale = 1.0, 1.0
    if span_config.zero_mean_group_span_advantages:
        pos_mass = sum(
            _projected_leaf_mass(a_pos, len(ts), len_norm) for ts in pos_toks_by_i.values()
        )
        neg_abs = sum(
            -_projected_leaf_mass(a_neg, len(ts), len_norm) for ts in neg_toks_by_i.values()
        )
        if pos_mass > 1e-12 and neg_abs > 1e-12:
            if pos_mass > neg_abs:
                pos_scale = neg_abs / pos_mass
            elif neg_abs > pos_mass:
                neg_scale = pos_mass / neg_abs

    branch_mult = _cap_path_multiplier(
        obs_stage1,
        pos_scale=pos_scale,
        neg_scale=neg_scale,
        metric_mult=metric_mult,
        span_tok_cap=span_tok_cap,
        length_norm=len_norm,
    )
    for rollout_idx, centered_val, active_toks in obs_stage1:
        if not active_toks:
            continue
        side_scale = pos_scale if centered_val > 0.0 else neg_scale
        per_tok = (
            centered_val
            * side_scale
            * branch_mult
            * _length_norm_scale(len(active_toks), len_norm)
        )
        if abs(per_tok) <= 1e-12:
            continue
        sums_row = valid_tok_sums[rollout_idx]
        hits_row = valid_tok_hits[rollout_idx]
        for ti in active_toks:
            sums_row[ti] += per_tok
            hits_row[ti] += 1


def _populate_zero_discovery_extra_key_contrast(
    *,
    valid_leaf_indices: Sequence[int],
    parsed_rollouts: Sequence[JsonSpanParseResult],
    rollout_leaf_raw_scores: Sequence[Mapping[str, tuple[JsonLeafSpan, float, str]]],
    valid_offsets: Mapping[int, Sequence[tuple[int, int]]],
    completion_token_counts: Sequence[int],
    ref_paths: frozenset[str],
    schema_key_order: Mapping[str, tuple[str, ...]],
    path_metric_multipliers: Mapping[str, float],
    task: TrainingTask,
    tokenizer: Any,
    span_config: GrpoSpanCreditConfig,
    guidance_config: GrpoOffPolicyGuidanceConfig,
    span_tok_cap: float | None,
    valid_tok_sums: Mapping[int, list[float]],
    valid_tok_hits: Mapping[int, list[int]],
    off_policy_targets: OffPolicyGuidanceTargets,
) -> OffPolicyGuidanceTargets:
    """Close the zero-discovery extra-key blind spot using strictly zero-sum GT/rollout contrast.

    When all `valid_count / valid_count` on-policy rollouts emit an `extra` key absent from GT,
    on-policy Stage-1b skips (no clean sibling) and leaf-level LUFFY skips (absent from GT leaves).
    Using the GT reference as the single clean sibling in the mixed `(valid_count + 1)` group,
    places positive LUFFY weight on GT's exact close/next-key token and strictly balanced negative
    presence advantage on the emitters' extra key token(s) — firing ONLY when both sides resolve
    so total mixed-group mass stays exact zero-sum (no negative-gradient squeezing).
    """

    valid_count = len(valid_leaf_indices)
    stage1_w = span_config.stage1_presence_weight
    if valid_count == 0 or stage1_w <= 0.0:
        return off_policy_targets

    all_valid_set = set(valid_leaf_indices)
    extra_paths_all = sorted(
        {
            ap
            for i in valid_leaf_indices
            for ap, (_, _, lk) in rollout_leaf_raw_scores[i].items()
            if lk == "extra"
        }
    )

    def _branch_present_all(branch_path: str) -> bool:
        return all(
            any(
                k == branch_path
                or k.startswith(branch_path + ".")
                or k.startswith(branch_path + "[")
                for k in rollout_leaf_raw_scores[i]
            )
            for i in valid_leaf_indices
        )

    zero_disc_branches: dict[str, float] = {}
    for aligned_path in extra_paths_all:
        emitters = {i for i in valid_leaf_indices if aligned_path in rollout_leaf_raw_scores[i]}
        if len(emitters) != valid_count:
            continue
        cur = aligned_path
        while True:
            par, _ = _parent_json_path(cur)
            if par is None or par == "$.documentPatch":
                break
            par_in_ref = any(
                rp == par or rp.startswith(par + ".") or rp.startswith(par + "[")
                for rp in ref_paths
            )
            if not par_in_ref and _branch_present_all(par):
                cur = par
            else:
                break
        prev_m = zero_disc_branches.get(cur, 1.0)
        mult = (
            path_metric_multipliers.get(aligned_path, 1.0)
            if guidance_config.include_metric_multipliers
            else 1.0
        )
        zero_disc_branches[cur] = max(prev_m, mult)

    if not zero_disc_branches:
        return off_policy_targets

    ref_ids = off_policy_targets.reference_token_ids
    n_ref = len(ref_ids)
    if n_ref == 0:
        return off_policy_targets
    decoded_ref, ref_offsets = build_offsets_from_token_ids(ref_ids, tokenizer)
    scan_root = "$" if task.document_field is not None else "$.documentPatch"
    gt_parse = parse_json_with_spans(decoded_ref, root_path=scan_root)
    if not gt_parse.valid:
        return off_policy_targets

    len_norm = span_config.leaf_length_normalization
    new_gt_weights = list(off_policy_targets.token_weights)
    new_guided_paths = list(off_policy_targets.guided_paths)
    p_bar = 1.0 / float(valid_count + 1)
    a_pos = _clip_scalar(1.0 - p_bar, span_config.span_advantage_clip) * stage1_w
    a_neg = _clip_scalar(-p_bar, span_config.span_advantage_clip) * stage1_w
    added_any = False

    for branch_ap in sorted(zero_disc_branches):
        par_ap, seg = _parent_json_path(branch_ap)
        if par_ap is None:
            continue
        extra_emit_toks, _ = _locate_branch_emit_and_skip_tokens(
            branch_ap=branch_ap,
            emitters_set=all_valid_set,
            non_emitters=(),
            parsed_rollouts=parsed_rollouts,
            rollout_leaf_raw_scores=rollout_leaf_raw_scores,
            valid_offsets=valid_offsets,
            completion_token_counts=completion_token_counts,
            schema_key_order=schema_key_order,
        )
        gt_skip_toks = _locate_single_non_emitter_skip_token(
            branch_ap=branch_ap,
            par_ap=par_ap,
            seg=seg,
            par_depth=_path_depth(par_ap),
            parsed_res=gt_parse,
            leaves_by_aligned_path=gt_parse.leaf_spans,
            offsets=ref_offsets,
            tok_lim=n_ref,
            schema_key_order=schema_key_order,
        )
        if not extra_emit_toks or not gt_skip_toks:
            continue

        obs_mixed: list[tuple[int, float, list[int]]] = [
            (-1, a_pos, gt_skip_toks),
            *((i, a_neg, ts) for i, ts in extra_emit_toks.items()),
        ]
        pos_scale, neg_scale = 1.0, 1.0
        if span_config.zero_mean_group_span_advantages:
            pos_mass = _projected_leaf_mass(a_pos, len(gt_skip_toks), len_norm)
            neg_abs = sum(
                -_projected_leaf_mass(a_neg, len(ts), len_norm) for ts in extra_emit_toks.values()
            )
            if pos_mass <= 1e-12 or neg_abs <= 1e-12:
                continue
            if pos_mass > neg_abs:
                pos_scale = neg_abs / pos_mass
            elif neg_abs > pos_mass:
                neg_scale = pos_mass / neg_abs

        branch_mult = _cap_path_multiplier(
            obs_mixed,
            pos_scale=pos_scale,
            neg_scale=neg_scale,
            metric_mult=zero_disc_branches[branch_ap],
            span_tok_cap=span_tok_cap,
            length_norm=len_norm,
        )
        gt_per_tok = (
            a_pos * pos_scale * branch_mult * _length_norm_scale(len(gt_skip_toks), len_norm)
        )
        if gt_per_tok <= 1e-12:
            continue
        for ti in gt_skip_toks:
            new_gt_weights[ti] += gt_per_tok
        new_guided_paths.append(f"{branch_ap}[extra_omit]")
        added_any = True

        for rollout_idx, active_toks in extra_emit_toks.items():
            if not active_toks:
                continue
            neg_per_tok = (
                a_neg
                * neg_scale
                * branch_mult
                * _length_norm_scale(len(active_toks), len_norm)
            )
            if abs(neg_per_tok) <= 1e-12:
                continue
            sums_row = valid_tok_sums[rollout_idx]
            hits_row = valid_tok_hits[rollout_idx]
            for ti in active_toks:
                sums_row[ti] += neg_per_tok
                hits_row[ti] += 1

    if not added_any:
        return off_policy_targets
    return OffPolicyGuidanceTargets(
        reference_token_ids=ref_ids,
        token_weights=tuple(new_gt_weights),
        guided_paths=tuple(new_guided_paths),
        active_token_count=sum(1 for w in new_gt_weights if w > 1e-12),
    )


def _collect_leaf_pair_token_indices(
    spans: Sequence[JsonLeafSpan],
    *,
    offsets: Sequence[tuple[int, int]],
    tok_lim: int,
    extra_char_ranges: Sequence[tuple[int, int]] = (),
) -> set[int]:
    """Return tokens overlapping `[span.pair_start, span.pair_end)` or `extra_char_ranges`."""

    if (not spans and not extra_char_ranges) or tok_lim <= 0:
        return set()
    limit = min(len(offsets), tok_lim)
    ranges: list[tuple[int, int]] = [
        (sp.pair_start, sp.pair_end) for sp in spans if sp.pair_end > sp.pair_start
    ]
    ranges.extend((a, b) for a, b in extra_char_ranges if b > a)
    hit_tokens: set[int] = set()
    for start_c, end_c in ranges:
        for ti in range(limit):
            t_start, t_end = offsets[ti]
            if t_end > t_start and t_end > start_c and t_start < end_c:
                hit_tokens.add(ti)
    return hit_tokens


def _collect_extra_branch_char_ranges(
    *,
    leaves_i: Mapping[str, tuple[JsonLeafSpan, float, str]],
    parsed_res: JsonSpanParseResult,
    ref_paths: frozenset[str],
) -> list[tuple[int, int]]:
    """Collect full char spans for every `extra` leaf and any non-GT enclosing wrapper branch."""

    ranges: list[tuple[int, int]] = []
    seen_branches: set[str] = set()
    for ap, (sp, _, lk) in leaves_i.items():
        if lk != "extra":
            continue
        if sp.pair_end > sp.pair_start:
            ranges.append((sp.pair_start, sp.pair_end))
        cur = ap
        while True:
            par, _ = _parent_json_path(cur)
            if par is None or par == "$.documentPatch":
                break
            par_in_ref = any(
                rp == par or rp.startswith(par + ".") or rp.startswith(par + "[")
                for rp in ref_paths
            )
            if not par_in_ref:
                cur = par
            else:
                break
        if cur == ap or cur in seen_branches:
            continue
        seen_branches.add(cur)
        raw_cur = _climb_path_to_depth(sp.path, _path_depth(cur))
        raw_par, raw_seg = _parent_json_path(raw_cur)
        if raw_par is None:
            continue
        if raw_seg.startswith("["):
            arr_spans = parsed_res.array_item_spans.get(raw_par)
            if arr_spans:
                idx = int(raw_seg[1:-1])
                if 0 <= idx < len(arr_spans):
                    ranges.append(arr_spans[idx])
        else:
            key_name = raw_seg[1:]
            close_pos = parsed_res.container_close_positions.get(raw_cur)
            for kn, ks, ke in parsed_res.object_key_spans.get(raw_par, ()):
                if kn == key_name:
                    end_c = (close_pos + 1) if close_pos is not None else ke
                    ranges.append((ks, max(ke, end_c)))
                    break
    return ranges


def _populate_factored_presence_value_spans(
    *,
    valid_leaf_indices: Sequence[int],
    parsed_rollouts: Sequence[JsonSpanParseResult],
    rollout_leaf_raw_scores: Sequence[Mapping[str, tuple[JsonLeafSpan, float, str]]],
    valid_offsets: Mapping[int, Sequence[tuple[int, int]]],
    valid_texts: Sequence[str],
    completion_token_counts: Sequence[int],
    ref_paths: frozenset[str],
    schema_key_order: Mapping[str, tuple[str, ...]],
    path_metric_multipliers: Mapping[str, float],
    reward_config: GrpoRewardWeightsConfig,
    span_config: GrpoSpanCreditConfig,
    span_tok_cap: float | None,
    valid_tok_sums: Mapping[int, list[float]],
    valid_tok_hits: Mapping[int, list[int]],
    greedy_idx: int | None = None,
) -> None:
    """Two-Stage Factored Span Credit:
    - Stage 1 (Branch/Key Presence): strictly symmetric 1.0/1.0 contrast on omitted GT branches
      (and optionally exact mirror contrast on extra branches when
      `symmetric_extra_presence_credit=True`), scaled uniformly by `stage1_presence_weight`.
    - Stage 2 (Emitter-Conditioned Value): value-only contrast computed strictly over the
      `k >= 2` rollouts that emitted each GT leaf (shared-token masked, zero-sum; NSR
      `span_positive_weight` damping applies strictly here).
    - Extra Keys: either mirror Stage-1b presence contrast (`symmetric_extra_presence_credit=True`)
      or negative penalty strictly on emitting rollouts' key+value spans.
    """

    valid_count = len(valid_leaf_indices)
    pos_w = span_config.span_positive_weight
    stage1_w = span_config.stage1_presence_weight
    len_norm = span_config.leaf_length_normalization
    focus_greedy = span_config.greedy_error_focus and greedy_idx is not None

    def _branch_present(branch_path: str, rollout_idx: int) -> bool:
        leaves = rollout_leaf_raw_scores[rollout_idx]
        if branch_path in leaves:
            return True
        dot_p = branch_path + "."
        br_p = branch_path + "["
        return any(k.startswith(dot_p) or k.startswith(br_p) for k in leaves)

    # --- Stage 1a: Exact Omitted-GT Branch Presence Contrast (strictly 1.0/1.0 symmetric) ---
    if valid_count >= 2 and stage1_w > 0.0:
        gt_emitters: dict[str, set[int]] = {}
        for aligned_path in sorted(ref_paths):
            emitters = {i for i in valid_leaf_indices if aligned_path in rollout_leaf_raw_scores[i]}
            if 0 < len(emitters) < valid_count:
                if focus_greedy and greedy_idx in emitters:
                    # Greedy already emitted this GT key; skip pure sampling-omission noise.
                    continue
                gt_emitters[aligned_path] = emitters

        branch_emitters: dict[str, set[int]] = {}
        branch_max_mult: dict[str, float] = {}
        for aligned_path, emitters in gt_emitters.items():
            cur = aligned_path
            while True:
                par, _ = _parent_json_path(cur)
                if par is None or par == "$.documentPatch":
                    break
                par_emitters = {i for i in valid_leaf_indices if _branch_present(par, i)}
                if par_emitters == emitters:
                    cur = par
                else:
                    break
            branch_emitters.setdefault(cur, set()).update(emitters)
            prev_m = branch_max_mult.get(cur, 1.0)
            branch_max_mult[cur] = max(prev_m, path_metric_multipliers.get(aligned_path, 1.0))

        for branch_ap in sorted(branch_emitters):
            emitters_set = branch_emitters[branch_ap]
            omitters = [i for i in valid_leaf_indices if i not in emitters_set]
            if not emitters_set or not omitters:
                continue
            emit_toks_by_i, omit_toks_by_i = _locate_branch_emit_and_skip_tokens(
                branch_ap=branch_ap,
                emitters_set=emitters_set,
                non_emitters=omitters,
                parsed_rollouts=parsed_rollouts,
                rollout_leaf_raw_scores=rollout_leaf_raw_scores,
                valid_offsets=valid_offsets,
                completion_token_counts=completion_token_counts,
                schema_key_order=schema_key_order,
            )
            _scatter_symmetric_presence_contrast(
                pos_toks_by_i=emit_toks_by_i,
                neg_toks_by_i=omit_toks_by_i,
                metric_mult=branch_max_mult.get(branch_ap, 1.0),
                presence_weight=stage1_w,
                span_config=span_config,
                span_tok_cap=span_tok_cap,
                valid_tok_sums=valid_tok_sums,
                valid_tok_hits=valid_tok_hits,
            )

        # --- Stage 1b: Mirror Extra-Key Branch Presence Contrast (optional, strictly 1.0/1.0) ---
        if span_config.symmetric_extra_presence_credit:
            extra_paths_s1 = sorted(
                {
                    ap
                    for i in valid_leaf_indices
                    for ap, (_, _, lk) in rollout_leaf_raw_scores[i].items()
                    if lk == "extra"
                }
            )
            extra_branches: dict[str, set[int]] = {}
            extra_max_mult: dict[str, float] = {}
            for aligned_path in extra_paths_s1:
                emitters = {
                    i for i in valid_leaf_indices if aligned_path in rollout_leaf_raw_scores[i]
                }
                if not (0 < len(emitters) < valid_count):
                    continue
                if focus_greedy and greedy_idx not in emitters:
                    # Greedy already cleanly omitted this extra key; skip sampling hallucination.
                    continue
                cur = aligned_path
                while True:
                    par, _ = _parent_json_path(cur)
                    if par is None or par == "$.documentPatch":
                        break
                    par_in_ref = any(
                        rp == par or rp.startswith(par + ".") or rp.startswith(par + "[")
                        for rp in ref_paths
                    )
                    if not par_in_ref and {
                        i for i in valid_leaf_indices if _branch_present(par, i)
                    } == emitters:
                        cur = par
                    else:
                        break
                extra_branches.setdefault(cur, set()).update(emitters)
                prev_m = extra_max_mult.get(cur, 1.0)
                extra_max_mult[cur] = max(prev_m, path_metric_multipliers.get(aligned_path, 1.0))

            for branch_ap in sorted(extra_branches):
                emitters_set = extra_branches[branch_ap]
                clean_siblings = [i for i in valid_leaf_indices if i not in emitters_set]
                if not emitters_set or not clean_siblings:
                    continue
                extra_emit_toks, clean_skip_toks = _locate_branch_emit_and_skip_tokens(
                    branch_ap=branch_ap,
                    emitters_set=emitters_set,
                    non_emitters=clean_siblings,
                    parsed_rollouts=parsed_rollouts,
                    rollout_leaf_raw_scores=rollout_leaf_raw_scores,
                    valid_offsets=valid_offsets,
                    completion_token_counts=completion_token_counts,
                    schema_key_order=schema_key_order,
                )
                # Mirror of Stage 1a: clean siblings' close/next-key (+), extra emitters' key (-).
                _scatter_symmetric_presence_contrast(
                    pos_toks_by_i=clean_skip_toks,
                    neg_toks_by_i=extra_emit_toks,
                    metric_mult=extra_max_mult.get(branch_ap, 1.0),
                    presence_weight=stage1_w,
                    span_config=span_config,
                    span_tok_cap=span_tok_cap,
                    valid_tok_sums=valid_tok_sums,
                    valid_tok_hits=valid_tok_hits,
                )

    # --- Stage 2: Value Accuracy Contrast conditioned STRICTLY on emitters (k >= 2) ---
    for aligned_path in sorted(ref_paths):
        emitters = [i for i in valid_leaf_indices if aligned_path in rollout_leaf_raw_scores[i]]
        if len(emitters) < 2:
            continue
        r_vals = [rollout_leaf_raw_scores[i][aligned_path][1] for i in emitters]
        if max(r_vals) - min(r_vals) <= 1e-12:
            continue
        if (
            focus_greedy
            and greedy_idx in emitters
            and rollout_leaf_raw_scores[greedy_idx][aligned_path][2] == "correct"
        ):
            # Greedy already extracted this leaf 100% exact; skip random sampling glitches.
            continue
        base_r = sum(r_vals) / float(len(emitters))
        obs_rows: list[tuple[int, float, list[int]]] = []
        for i in emitters:
            span, leaf_r, _ = rollout_leaf_raw_scores[i][aligned_path]
            centered_leaf = _clip_scalar(leaf_r - base_r, span_config.span_advantage_clip)
            if abs(centered_leaf) <= 1e-12:
                continue
            val_start, val_end = leaf_value_content_span(span, valid_texts[i])
            if val_end <= val_start:
                continue
            toks = collect_char_span_group_token_indices(
                generated_text=valid_texts[i],
                completion_token_count=completion_token_counts[i],
                offsets=valid_offsets[i],
                char_span_scores=[(val_start, val_end, centered_leaf, 0)],
                protect_json_delimiters=True,
            ).get(0, [])
            if toks:
                obs_rows.append((i, centered_leaf, toks))
        if len(obs_rows) < 2:
            continue
        if span_config.mask_shared_leaf_tokens:
            obs_rows = _mask_shared_leaf_token_indices(
                obs_rows,
                offsets_by_rollout=valid_offsets,
                generated_texts=valid_texts,
                case_sensitive=reward_config.case_sensitive,
            )
        pos_scale, neg_scale = 1.0, 1.0
        if span_config.zero_mean_group_span_advantages:
            pos_mass = sum(
                _projected_leaf_mass(c, len(ts), len_norm) for _, c, ts in obs_rows if c > 0.0
            )
            neg_abs = sum(
                -_projected_leaf_mass(c, len(ts), len_norm) for _, c, ts in obs_rows if c < 0.0
            )
            if pos_mass <= 1e-12 or neg_abs <= 1e-12:
                continue
            if pos_mass > neg_abs:
                pos_scale = neg_abs / pos_mass
            elif neg_abs > pos_mass:
                neg_scale = pos_mass / neg_abs

        metric_mult = _cap_path_multiplier(
            obs_rows,
            pos_scale=pos_scale,
            neg_scale=neg_scale,
            metric_mult=path_metric_multipliers.get(aligned_path, 1.0),
            span_tok_cap=span_tok_cap,
            length_norm=len_norm,
        )
        for rollout_idx, centered_leaf, active_toks in obs_rows:
            if not active_toks:
                continue
            side_scale = pos_scale * pos_w if centered_leaf > 0.0 else neg_scale
            per_tok = (
                centered_leaf
                * side_scale
                * metric_mult
                * _length_norm_scale(len(active_toks), len_norm)
            )
            if abs(per_tok) <= 1e-12:
                continue
            sums_row = valid_tok_sums[rollout_idx]
            hits_row = valid_tok_hits[rollout_idx]
            for ti in active_toks:
                sums_row[ti] += per_tok
                hits_row[ti] += 1

    # --- Extra Keys: Negative penalty on key+value when symmetric Stage-1b is off ---
    if not span_config.symmetric_extra_presence_credit:
        extra_paths = sorted(
            {
                ap
                for i in valid_leaf_indices
                for ap, (_, _, lk) in rollout_leaf_raw_scores[i].items()
                if lk == "extra"
            }
        )
        for aligned_path in extra_paths:
            emitters = [i for i in valid_leaf_indices if aligned_path in rollout_leaf_raw_scores[i]]
            if not emitters or valid_count <= 0:
                continue
            if focus_greedy and greedy_idx not in emitters:
                continue
            obs_r = [rollout_leaf_raw_scores[i][aligned_path][1] for i in emitters]
            base_r = sum(obs_r) / float(valid_count)
            extra_rows: list[tuple[int, float, list[int]]] = []
            for i in emitters:
                span, leaf_r, _ = rollout_leaf_raw_scores[i][aligned_path]
                centered_leaf = _clip_scalar(leaf_r - base_r, span_config.span_advantage_clip)
                if centered_leaf >= -1e-12:
                    continue
                ranges: list[tuple[int, int]] = []
                key_span = leaf_key_content_span(span, valid_texts[i])
                if key_span is not None and key_span[1] > key_span[0]:
                    ranges.append(key_span)
                val_start, val_end = leaf_value_content_span(span, valid_texts[i])
                if val_end > val_start:
                    ranges.append((val_start, val_end))
                if not ranges:
                    continue
                toks = collect_char_span_group_token_indices(
                    generated_text=valid_texts[i],
                    completion_token_count=completion_token_counts[i],
                    offsets=valid_offsets[i],
                    char_span_scores=[(a, b, centered_leaf, 0) for a, b in ranges],
                    protect_json_delimiters=True,
                ).get(0, [])
                if toks:
                    extra_rows.append((i, centered_leaf, toks))
            if not extra_rows:
                continue
            metric_mult = _cap_path_multiplier(
                extra_rows,
                pos_scale=1.0,
                neg_scale=1.0,
                metric_mult=path_metric_multipliers.get(aligned_path, 1.0),
                span_tok_cap=span_tok_cap,
                length_norm=len_norm,
            )
            for rollout_idx, centered_leaf, active_toks in extra_rows:
                per_tok = (
                    centered_leaf * metric_mult * _length_norm_scale(len(active_toks), len_norm)
                )
                sums_row = valid_tok_sums[rollout_idx]
                hits_row = valid_tok_hits[rollout_idx]
                for ti in active_toks:
                    sums_row[ti] += per_tok
                    hits_row[ti] += 1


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
    completion_ids: Sequence[Sequence[int]] | None = None,
    off_policy_config: GrpoOffPolicyGuidanceConfig | None = None,
    reference_token_ids: Sequence[int] | None = None,
    greedy_idx: int | None = None,
) -> GroupAdvantageResult:
    """Compute factored Dr. GRPO sequence + optional leaf-span & LUFFY off-policy advantages."""

    group_size = len(generated_texts)
    if group_size == 0 or len(completion_token_counts) != group_size:
        raise ValueError("generated_texts and completion_token_counts must be non-empty and equal")
    if greedy_idx is not None and not (0 <= greedy_idx < group_size):
        raise ValueError(f"greedy_idx ({greedy_idx}) out of range for group_size ({group_size})")
    if span_config.greedy_error_focus and greedy_idx is None:
        raise ValueError(
            "span_config.greedy_error_focus=True requires greedy_idx to be passed to "
            "compute_group_advantages"
        )
    if completion_ids is not None:
        if len(completion_ids) != group_size:
            raise ValueError(
                f"completion_ids count ({len(completion_ids)}) != group_size ({group_size})"
            )
        for idx, (seq, tok_cnt) in enumerate(
            zip(completion_ids, completion_token_counts, strict=True)
        ):
            if len(seq) != tok_cnt:
                raise ValueError(
                    f"completion_ids[{idx}] length ({len(seq)}) disagrees with "
                    f"completion_token_counts[{idx}] ({tok_cnt})"
                )
    off_policy_active = off_policy_config is not None and off_policy_config.enabled
    if off_policy_active and reference_token_ids is None:
        raise ValueError(
            "off_policy_guidance.enabled=true requires reference_token_ids to be passed to "
            "compute_group_advantages"
        )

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

    low_scalar_variance = range_r < advantage_config.min_group_reward_range
    span_active = span_config.enabled and span_config.span_weight > 0.0
    all_exact_match = all(s.exact_match >= 1.0 for s in scores)

    # Skip immediately only when scalar & span contrast are absent AND no LUFFY off-policy
    # guidance can fire (either disabled or every rollout already matched GT exactly).
    if (
        low_scalar_variance
        and (not span_active or len(set(generated_texts)) <= 1)
        and (not off_policy_active or all_exact_match)
    ):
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

    seq_adv = (
        tuple(0.0 for _ in range(group_size))
        if low_scalar_variance
        else _compute_sequence_advantages(
            scores,
            reward_config=reward_config,
            advantage_config=advantage_config,
        )
    )

    if not span_active and not off_policy_active:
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

    # Span-Dr.GRPO: attribute exact leaf correctness/schema/soft-NED onto each rollout's tokens.
    ref_obj = task.canonicalize(json.loads(reference_text))
    ref_patch = task.document_facts(ref_obj)
    extra_leaf_reward = (
        span_config.extra_key_leaf_reward
        if span_config.extra_key_leaf_reward is not None
        else span_config.hallucinated_leaf_reward
    )
    soft_threshold = (
        reward_config.soft_string_match_threshold
        if span_config.enable_soft_partial_spans
        else None
    )

    # 1. Score every leaf path in each valid parsed rollout; invalid-JSON rollouts are tracked
    #    separately so syntax failures NEVER pollute agreed leaves of valid siblings.
    scan_root = "$" if task.document_field is not None else "$.documentPatch"
    parsed_rollouts = [parse_json_with_spans(text, root_path=scan_root) for text in generated_texts]
    rollout_leaf_raw_scores: list[dict[str, tuple[JsonLeafSpan, float, str]]] = []
    aligned_path_observations: dict[str, list[float]] = {}
    valid_leaf_indices: list[int] = []

    for rollout_idx, (parsed_res, sc) in enumerate(zip(parsed_rollouts, scores, strict=True)):
        leaf_map: dict[str, tuple[JsonLeafSpan, float, str]] = {}
        if parsed_res.valid and parsed_res.parsed is not None:
            raw_patch = (
                parsed_res.parsed.get(task.document_field)
                if task.document_field is not None
                else parsed_res.parsed
            )
            if isinstance(raw_patch, dict):
                valid_leaf_indices.append(rollout_idx)
                raw_to_aligned = map_raw_predicted_paths_to_aligned(
                    raw_patch,
                    ref_patch,
                    case_sensitive=reward_config.case_sensitive,
                )
                ref_exact_by_path = dict(sc.assessment.reference_field_values)
                pred_exact_by_path = dict(sc.assessment.predicted_field_values)
                schema_bad_raw_paths = (
                    _find_schema_violating_raw_paths(
                        parsed_res.parsed, parsed_res.leaf_spans, task
                    )
                    if span_config.localize_schema_errors and not sc.assessment.schema_valid
                    else frozenset()
                )
                for raw_path, span in parsed_res.leaf_spans.items():
                    aligned_path = raw_to_aligned.get(raw_path, raw_path)
                    pred_val_str = pred_exact_by_path.get(aligned_path)
                    ref_val_str = ref_exact_by_path.get(aligned_path)
                    if raw_path in schema_bad_raw_paths:
                        # Schema-violating leaf (e.g. email in addressLine, invalid container ID,
                        # out-of-vocab typeCategory): never grant exact or soft partial credit.
                        if ref_val_str is None:
                            leaf_r = min(extra_leaf_reward, span_config.wrong_leaf_reward)
                            leaf_kind = "extra"
                        else:
                            leaf_r = span_config.wrong_leaf_reward
                            leaf_kind = "wrong_val"
                    elif ref_val_str is not None and pred_val_str == ref_val_str:
                        leaf_r = span_config.correct_leaf_reward
                        leaf_kind = "correct"
                    elif ref_val_str is None:
                        # Extra key absent from GT: penalize key + value content.
                        leaf_r = extra_leaf_reward
                        leaf_kind = "extra"
                    elif raw_path in sc.ungrounded_paths:
                        # Reference key is present, but its value is ungrounded in source OCR:
                        # penalize only the value content so RL does not learn to omit valid keys.
                        leaf_r = span_config.hallucinated_leaf_reward
                        leaf_kind = "wrong_val"
                    else:
                        # Reference key is present, value differs: apply ANLS-style NED soft credit
                        # on eligible free-text strings; all atomic fields remain strictly binary.
                        leaf_r = span_config.wrong_leaf_reward
                        leaf_kind = "wrong_val"
                        if (
                            soft_threshold is not None
                            and pred_val_str is not None
                            and _is_soft_string_path(aligned_path)
                        ):
                            pred_str = _decode_json_string(pred_val_str)
                            ref_str = _decode_json_string(ref_val_str)
                            if pred_str is not None and ref_str is not None:
                                sim = _normalized_edit_similarity(
                                    pred_str, ref_str, min_threshold=soft_threshold
                                )
                                if sim >= soft_threshold:
                                    frac = (sim - soft_threshold) / (1.0 - soft_threshold)
                                    leaf_r = span_config.soft_partial_leaf_max_reward * frac
                                    leaf_kind = "soft_partial"
                    leaf_map[aligned_path] = (span, leaf_r, leaf_kind)
                    aligned_path_observations.setdefault(aligned_path, []).append(leaf_r)
        rollout_leaf_raw_scores.append(leaf_map)

    valid_leaf_index_set = set(valid_leaf_indices)
    valid_count = len(valid_leaf_indices)

    # Pre-resolve greedy offsets when greedy token-diff masking is active (reused below for spans).
    precomputed_valid_offsets: dict[int, Sequence[tuple[int, int]]] = {}
    valid_texts: list[str] = list(generated_texts)
    greedy_text_for_luffy: str | None = None
    greedy_offsets_for_luffy: Sequence[tuple[int, int]] | None = None
    greedy_tok_cnt_for_luffy: int | None = None
    if (
        off_policy_active
        and off_policy_config is not None
        and off_policy_config.mask_shared_tokens_with_greedy
    ):
        if greedy_idx is None:
            raise ValueError(
                "off_policy_guidance.mask_shared_tokens_with_greedy=True requires greedy_idx "
                "to be passed to compute_group_advantages"
            )
        if greedy_idx in valid_leaf_index_set:
            g_text = generated_texts[greedy_idx]
            if completion_ids is not None:
                decoded_g, g_offsets = build_offsets_from_token_ids(
                    completion_ids[greedy_idx], tokenizer
                )
                if decoded_g != g_text:
                    g_text = decoded_g
                    valid_texts[greedy_idx] = decoded_g
                    reparsed_g = parse_json_with_spans(decoded_g, root_path=scan_root)
                    if reparsed_g.valid:
                        parsed_rollouts[greedy_idx] = reparsed_g
            else:
                g_offsets = tokenizer(
                    g_text,
                    add_special_tokens=False,
                    padding=False,
                    truncation=False,
                    return_offsets_mapping=True,
                )["offset_mapping"]
            precomputed_valid_offsets[greedy_idx] = g_offsets
            greedy_text_for_luffy = g_text
            greedy_offsets_for_luffy = g_offsets
            greedy_tok_cnt_for_luffy = completion_token_counts[greedy_idx]

    off_policy_targets: OffPolicyGuidanceTargets | None = None
    if off_policy_active:
        assert off_policy_config is not None and reference_token_ids is not None
        off_policy_targets = build_off_policy_gt_leaf_weights(
            reference_text=reference_text,
            reference_token_ids=reference_token_ids,
            rollout_scores=scores,
            valid_leaf_indices=valid_leaf_indices,
            rollout_leaf_raw_scores=rollout_leaf_raw_scores,
            task=task,
            tokenizer=tokenizer,
            reward_config=reward_config,
            span_config=span_config,
            advantage_config=advantage_config,
            guidance_config=off_policy_config,
            greedy_idx=greedy_idx,
            greedy_text=greedy_text_for_luffy,
            greedy_offsets=greedy_offsets_for_luffy,
            greedy_token_count=greedy_tok_cnt_for_luffy,
        )

    if not span_active:
        has_off_policy = (
            off_policy_targets is not None and off_policy_targets.active_token_count > 0
        )
        if low_scalar_variance and not has_off_policy:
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
                off_policy_targets=off_policy_targets,
            )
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
            off_policy_targets=off_policy_targets,
        )

    # Group baseline per aligned leaf path over VALID parsed rollouts only (if a valid rollout
    # omitted a path, it contributes 0.0; invalid-JSON rollouts never dilute valid leaf baselines).
    path_baselines: dict[str, float] = (
        {
            path: sum(obs) / valid_count
            for path, obs in aligned_path_observations.items()
        }
        if valid_count > 0
        else {}
    )
    path_emit_counts: dict[str, int] = {
        path: len(obs) for path, obs in aligned_path_observations.items()
    }

    # Single-pass exact offset mapping & token-index collection per valid rollout.
    # When exact `completion_ids` are supplied, build offsets directly from those generated token
    # IDs so non-canonical sampled BPE splits never shift token indices.
    valid_offsets: dict[int, Sequence[tuple[int, int]]] = dict(precomputed_valid_offsets)
    active_leaf_tokens_by_path: dict[str, list[tuple[int, float, list[int]]]] = {}

    for i in valid_leaf_indices:
        gen_text = valid_texts[i]
        tok_count = completion_token_counts[i]
        if i in valid_offsets:
            offsets = valid_offsets[i]
        elif completion_ids is not None:
            decoded_i, offsets = build_offsets_from_token_ids(completion_ids[i], tokenizer)
            if decoded_i != gen_text:
                # Re-parse with exact decoded text if tokenizer decode differed in any edge case
                gen_text = decoded_i
                valid_texts[i] = decoded_i
                reparsed = parse_json_with_spans(decoded_i, root_path=scan_root)
                if reparsed.valid:
                    parsed_rollouts[i] = reparsed
        else:
            offsets = tokenizer(
                gen_text,
                add_special_tokens=False,
                padding=False,
                truncation=False,
                return_offsets_mapping=True,
            )["offset_mapping"]
        valid_offsets[i] = offsets

        if span_config.factored_presence_value_credit:
            continue

        entries: list[tuple[str, int, float]] = []
        probe_spans: list[tuple[int, int, float, int]] = []
        for grp_id, (aligned_path, (span, leaf_r, leaf_kind)) in enumerate(
            rollout_leaf_raw_scores[i].items()
        ):
            centered_leaf = _clip_scalar(
                leaf_r - path_baselines.get(aligned_path, 0.0),
                span_config.span_advantage_clip,
            )
            if abs(centered_leaf) <= 1e-12:
                continue
            val_start, val_end = leaf_value_content_span(span, gen_text)
            # Symmetric targeting: when every valid rollout emitted this GT key, credit/penalize
            # ONLY the interior value span. Include the interior key span only for key-presence
            # contrasts (extra key absent from GT, or positive-advantage GT key omitted by at
            # least one sibling), never placing negative gradient on a genuine GT key.
            include_key = leaf_kind == "extra" or (
                leaf_kind in ("correct", "soft_partial")
                and centered_leaf > 0.0
                and path_emit_counts.get(aligned_path, 0) < valid_count
            )
            ranges: list[tuple[int, int]] = []
            if include_key:
                key_span = leaf_key_content_span(span, gen_text)
                if key_span is not None and key_span[1] > key_span[0]:
                    ranges.append(key_span)
            if val_end > val_start:
                ranges.append((val_start, val_end))
            if not ranges:
                continue
            entries.append((aligned_path, grp_id, centered_leaf))
            for r_start, r_end in ranges:
                probe_spans.append((r_start, r_end, centered_leaf, grp_id))

        if probe_spans:
            grp_tok_indices = collect_char_span_group_token_indices(
                generated_text=gen_text,
                completion_token_count=tok_count,
                offsets=offsets,
                char_span_scores=probe_spans,
                protect_json_delimiters=True,
            )
            for aligned_path, grp_id, centered_leaf in entries:
                active_leaf_tokens_by_path.setdefault(aligned_path, []).append(
                    (i, centered_leaf, grp_tok_indices.get(grp_id, []))
                )

    # Optional group-common prefix/suffix token masking on pure value-contrast leaves so
    # long shared spans (e.g. 24 shared address tokens around 1 wrong comma) receive 0.0.
    if span_config.mask_shared_leaf_tokens and valid_count >= 2:
        for aligned_path, obs_rows in list(active_leaf_tokens_by_path.items()):
            if path_emit_counts.get(aligned_path, 0) != valid_count or len(obs_rows) < 2:
                continue
            active_leaf_tokens_by_path[aligned_path] = _mask_shared_leaf_token_indices(
                obs_rows,
                offsets_by_rollout=valid_offsets,
                generated_texts=valid_texts,
                case_sensitive=reward_config.case_sensitive,
            )

    # Per-leaf sign-preserving balancing for pure value-contrast leaves using post-masking
    # active token counts: removes tokenization-length asymmetry strictly within each path.
    path_sign_scales: dict[str, tuple[float, float]] = {}
    if span_config.zero_mean_group_span_advantages and valid_count >= 2:
        for aligned_path, obs_rows in active_leaf_tokens_by_path.items():
            if path_emit_counts.get(aligned_path, 0) != valid_count:
                continue
            pos_mass = 0.0
            neg_abs = 0.0
            for _, centered_leaf, active_toks in obs_rows:
                mass = _projected_leaf_mass(
                    centered_leaf, len(active_toks), span_config.leaf_length_normalization
                )
                if mass > 0.0:
                    pos_mass += mass
                elif mass < 0.0:
                    neg_abs += -mass
            if pos_mass > 1e-12 and neg_abs > 1e-12:
                if pos_mass > neg_abs:
                    path_sign_scales[aligned_path] = (neg_abs / pos_mass, 1.0)
                elif neg_abs > pos_mass:
                    path_sign_scales[aligned_path] = (1.0, pos_mass / neg_abs)

    # Optional exact L2-equalized routing of RelF1 & CatF1 onto their participating leaf spans so
    # Span-Dr.GRPO optimizes `CompF1 = (FieldF1 + RelF1 + CatF1)/3` rather than `FieldF1` alone.
    ref_paths = frozenset(p for p, _ in scores[0].assessment.reference_field_values)
    path_metric_multipliers: dict[str, float] = {}
    if span_config.route_composite_metrics_to_spans and (
        active_leaf_tokens_by_path or span_config.factored_presence_value_credit
    ):
        profile = _relation_metric_profile(task)
        if profile.supported:
            ref_assess = scores[0].assessment
            observed_paths: set[str] = set(ref_paths)
            observed_paths.update(aligned_path_observations.keys())
            target_paths = (
                observed_paths
                if span_config.factored_presence_value_credit
                else active_leaf_tokens_by_path.keys()
            )
            path_metric_multipliers = _composite_metric_leaf_multipliers(
                target_paths,
                observed_aligned_paths=observed_paths,
                num_ref_fields=len(ref_assess.reference_field_values),
                num_ref_relations=len(ref_assess.reference_cargo_relation_facts),
                num_ref_categories=len(ref_assess.reference_category_values),
                has_rel_support=any(s.cargo_relation_f1 is not None for s in scores),
                has_cat_support=any(s.category_f1 is not None for s in scores),
                reward_config=reward_config,
                mpci_aligned_v6=profile.mpci_aligned_v6,
                max_multiplier=span_config.composite_metric_max_multiplier,
            )

    # Direct O(active tokens) scatter onto per-rollout span vectors (zero redundant offset scans).
    valid_tok_sums: dict[int, list[float]] = {
        i: [0.0] * completion_token_counts[i] for i in valid_leaf_indices
    }
    valid_tok_hits: dict[int, list[int]] = {
        i: [0] * completion_token_counts[i] for i in valid_leaf_indices
    }
    norm_w_for_cap = span_config.global_weight + span_config.span_weight
    span_tok_cap = (
        advantage_config.advantage_clip / (span_config.span_weight / norm_w_for_cap)
        if advantage_config.advantage_clip is not None
        and span_config.span_weight > 0.0
        and norm_w_for_cap > 0.0
        else None
    )
    if span_config.factored_presence_value_credit:
        schema_order = _schema_property_order_for_task(task, ref_patch)
        _populate_factored_presence_value_spans(
            valid_leaf_indices=valid_leaf_indices,
            parsed_rollouts=parsed_rollouts,
            rollout_leaf_raw_scores=rollout_leaf_raw_scores,
            valid_offsets=valid_offsets,
            valid_texts=valid_texts,
            completion_token_counts=completion_token_counts,
            ref_paths=ref_paths,
            schema_key_order=schema_order,
            path_metric_multipliers=path_metric_multipliers,
            reward_config=reward_config,
            span_config=span_config,
            span_tok_cap=span_tok_cap,
            valid_tok_sums=valid_tok_sums,
            valid_tok_hits=valid_tok_hits,
            greedy_idx=greedy_idx,
        )
        if (
            off_policy_active
            and off_policy_config is not None
            and off_policy_targets is not None
            and span_config.symmetric_extra_presence_credit
            and valid_count > 0
        ):
            off_policy_targets = _populate_zero_discovery_extra_key_contrast(
                valid_leaf_indices=valid_leaf_indices,
                parsed_rollouts=parsed_rollouts,
                rollout_leaf_raw_scores=rollout_leaf_raw_scores,
                valid_offsets=valid_offsets,
                completion_token_counts=completion_token_counts,
                ref_paths=ref_paths,
                schema_key_order=schema_order,
                path_metric_multipliers=path_metric_multipliers,
                task=task,
                tokenizer=tokenizer,
                span_config=span_config,
                guidance_config=off_policy_config,
                span_tok_cap=span_tok_cap,
                valid_tok_sums=valid_tok_sums,
                valid_tok_hits=valid_tok_hits,
                off_policy_targets=off_policy_targets,
            )
    else:
        for aligned_path, obs_rows in active_leaf_tokens_by_path.items():
            pos_scale, neg_scale = path_sign_scales.get(aligned_path, (1.0, 1.0))
            metric_mult = _cap_path_multiplier(
                obs_rows,
                pos_scale=pos_scale,
                neg_scale=neg_scale,
                metric_mult=path_metric_multipliers.get(aligned_path, 1.0),
                span_tok_cap=span_tok_cap,
                length_norm=span_config.leaf_length_normalization,
            )
            for rollout_idx, centered_leaf, active_toks in obs_rows:
                n_toks = len(active_toks)
                if n_toks == 0:
                    continue
                side_scale = (
                    pos_scale * span_config.span_positive_weight
                    if centered_leaf > 0.0
                    else neg_scale
                )
                scaled_score = centered_leaf * side_scale * metric_mult
                per_tok_val = scaled_score * _length_norm_scale(
                    n_toks, span_config.leaf_length_normalization
                )
                sums_row = valid_tok_sums[rollout_idx]
                hits_row = valid_tok_hits[rollout_idx]
                for tok_idx in active_toks:
                    sums_row[tok_idx] += per_tok_val
                    hits_row[tok_idx] += 1

    raw_span_advs: list[list[float]] = []
    invalid_windows: dict[int, tuple[int, int]] = {}
    recall_vals = [
        len(s.assessment.predicted_field_values & s.assessment.reference_field_values)
        / max(len(s.assessment.reference_field_values), 1)
        for s in scores
    ]
    recall_mean = (
        sum(recall_vals[idx] for idx in valid_leaf_indices) / valid_count
        if valid_count > 0
        else 0.0
    )

    for i in range(group_size):
        tok_count = completion_token_counts[i]
        parsed_res = parsed_rollouts[i]

        if i in valid_leaf_index_set:
            sums_row = valid_tok_sums[i]
            hits_row = valid_tok_hits[i]
            span_tok_adv = [
                sums_row[idx] / hits_row[idx] if hits_row[idx] > 1 else sums_row[idx]
                for idx in range(tok_count)
            ]

            # Optional missing-recall signal placed on closing structural delimiters (only where
            # no leaf span already assigned a score).
            if span_config.attribute_missing_recall_to_structural_tokens and valid_count >= 2:
                recall_adv = _clip_scalar(
                    recall_vals[i] - recall_mean,
                    span_config.span_advantage_clip,
                )
                if abs(recall_adv) > 1e-12 and parsed_res.structural_close_positions:
                    struct_spans = [
                        (close_pos, close_pos + 1, recall_adv)
                        for close_pos in parsed_res.structural_close_positions
                    ]
                    struct_tok_adv = project_char_span_scores_to_tokens(
                        generated_text=generated_texts[i],
                        completion_token_count=tok_count,
                        tokenizer=tokenizer,
                        char_span_scores=struct_spans,
                        default_score=0.0,
                        length_normalization=span_config.leaf_length_normalization,
                        protect_json_delimiters=False,
                        precomputed_offsets=valid_offsets[i],
                    )
                    for idx in range(tok_count):
                        if span_tok_adv[idx] == 0.0 and struct_tok_adv[idx] != 0.0:
                            span_tok_adv[idx] = struct_tok_adv[idx]

            raw_span_advs.append(span_tok_adv)
        else:
            # Invalid JSON: localize length-normalized syntax penalty strictly onto the configured
            # `syntax_error_window_tokens` around `error_pos`, never hammering valid prefix tokens.
            span_tok_adv = [0.0] * tok_count
            win_start = 0
            win_end = 0
            if tok_count > 0:
                window_size = min(tok_count, span_config.syntax_error_window_tokens)
                if parsed_res.error_pos is not None:
                    err_pos = parsed_res.error_pos
                    err_spans = [
                        (
                            max(0, err_pos - 4),
                            min(len(generated_texts[i]), max(err_pos + 4, 1)),
                            span_config.syntax_error_penalty,
                        )
                    ]
                    err_offsets = (
                        build_offsets_from_token_ids(completion_ids[i], tokenizer)[1]
                        if completion_ids is not None
                        else None
                    )
                    err_tok = project_char_span_scores_to_tokens(
                        generated_text=generated_texts[i],
                        completion_token_count=tok_count,
                        tokenizer=tokenizer,
                        char_span_scores=err_spans,
                        default_score=0.0,
                        precomputed_offsets=err_offsets,
                    )
                    first_hit = next(
                        (idx for idx, val in enumerate(err_tok) if val != 0.0),
                        tok_count - 1,
                    )
                    win_start = max(0, first_hit - window_size // 2)
                    win_end = min(tok_count, win_start + window_size)
                    win_start = max(0, win_end - window_size)
                else:
                    win_end = tok_count
                    win_start = max(0, tok_count - window_size)
                penalty = _clip_scalar(
                    span_config.syntax_error_penalty,
                    span_config.span_advantage_clip,
                )
                per_tok_penalty = _normalized_window_score(
                    penalty,
                    win_end - win_start,
                    span_config.leaf_length_normalization,
                )
                for idx in range(win_start, win_end):
                    span_tok_adv[idx] = per_tok_penalty
            invalid_windows[i] = (win_start, win_end)
            raw_span_advs.append(span_tok_adv)

    # Span-aware zero-variance check: complementary leaf errors with tied scalar reward still
    # carry clean contrasting span signal; skip only when scalar, span, AND LUFFY signal are zero.
    has_off_policy_signal = (
        off_policy_targets is not None and off_policy_targets.active_token_count > 0
    )
    if low_scalar_variance:
        has_span_signal = any(any(abs(val) > 1e-12 for val in row) for row in raw_span_advs)
        if not has_span_signal:
            zeros = tuple([0.0] * cnt for cnt in completion_token_counts)
            return GroupAdvantageResult(
                rollout_scores=scores,
                sequence_advantages=tuple(0.0 for _ in range(group_size)),
                token_advantages=zeros,
                reward_mean=mean_r,
                reward_std=std_r,
                reward_range=range_r,
                skipped_zero_variance=not has_off_policy_signal,
                signal_means=signal_means,
                signal_ranges=signal_ranges,
                off_policy_targets=off_policy_targets,
            )

    # Isolate valid rollouts' sequence-level global term when the group mixes valid (>=2) and
    # invalid-JSON rollouts, so a syntax-error sibling never inflates wrong valid rollouts positive.
    effective_seq_adv = list(seq_adv)
    if not low_scalar_variance and 2 <= valid_count < group_size:
        valid_seq_adv = _compute_sequence_advantages(
            [scores[idx] for idx in valid_leaf_indices],
            reward_config=reward_config,
            advantage_config=advantage_config,
        )
        for idx, v_adv in zip(valid_leaf_indices, valid_seq_adv, strict=True):
            effective_seq_adv[idx] = v_adv

    token_advantages_list: list[list[float]] = []
    g_w = span_config.global_weight
    s_w = span_config.span_weight
    norm_w = g_w + s_w

    # Honor `greedy_error_focus` on `global_term` (zeroing global leak onto greedy-correct leaves
    # so stochastic glitches on already-correct leaves like `PACKAGE_PACKAGE` never push down
    # specific subtypes) and prevent positive `global_term` from reinforcing hallucinated `extra`
    # keys (e.g. zero-discovery extra `packageQuantity` on a greedy rollout with seq_adv > 0).
    greedy_correct_paths: frozenset[str] = (
        frozenset(
            ap
            for ap, (_, _, lk) in rollout_leaf_raw_scores[greedy_idx].items()
            if lk == "correct"
        )
        if (
            g_w > 0.0
            and span_config.greedy_error_focus
            and greedy_idx is not None
            and greedy_idx in valid_leaf_index_set
        )
        else frozenset()
    )

    for i in range(group_size):
        global_term = (g_w / norm_w) * effective_seq_adv[i]
        if i in invalid_windows:
            win_start, win_end = invalid_windows[i]
            combined = [
                _clip_scalar(
                    (global_term if win_start <= idx < win_end else 0.0)
                    + (s_w / norm_w) * s_adv,
                    advantage_config.advantage_clip,
                )
                for idx, s_adv in enumerate(raw_span_advs[i])
            ]
        elif abs(global_term) > 1e-12 and i in valid_leaf_index_set:
            leaves_i = rollout_leaf_raw_scores[i]
            offs_i = valid_offsets[i]
            lim_i = completion_token_counts[i]
            protected_toks = (
                _collect_leaf_pair_token_indices(
                    [sp for ap, (sp, _, _) in leaves_i.items() if ap in greedy_correct_paths],
                    offsets=offs_i,
                    tok_lim=lim_i,
                )
                if greedy_correct_paths
                else set()
            )
            extra_toks = (
                _collect_leaf_pair_token_indices(
                    (),
                    offsets=offs_i,
                    tok_lim=lim_i,
                    extra_char_ranges=_collect_extra_branch_char_ranges(
                        leaves_i=leaves_i,
                        parsed_res=parsed_rollouts[i],
                        ref_paths=ref_paths,
                    ),
                )
                if global_term > 0.0
                else set()
            )
            combined = [
                _clip_scalar(
                    (
                        0.0
                        if (idx in protected_toks or idx in extra_toks)
                        else global_term
                    )
                    + (s_w / norm_w) * s_adv,
                    advantage_config.advantage_clip,
                )
                for idx, s_adv in enumerate(raw_span_advs[i])
            ]
        else:
            combined = [
                _clip_scalar(
                    global_term + (s_w / norm_w) * s_adv,
                    advantage_config.advantage_clip,
                )
                for s_adv in raw_span_advs[i]
            ]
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
        off_policy_targets=off_policy_targets,
    )
