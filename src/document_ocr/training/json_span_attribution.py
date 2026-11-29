"""Exact character-span JSON parser and order-invariant leaf attribution for Span-Dr.GRPO.

Pure Python (zero torch dependency). Maps every leaf scalar and key-value pair in a
generated JSON string to its exact character range and order-independent aligned
metric path, enabling token-level credit assignment on structured extraction rollouts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from document_ocr.training.metric_matching import (
    UNMATCHED,
    _identity,
    _maximum_weight_pairs,
    _scalar_count,
    align_list_items,
    unordered_key,
)

_WHITESPACE = frozenset(" \t\r\n")


@dataclass(frozen=True, slots=True)
class JsonLeafSpan:
    """Character range of one leaf scalar and its enclosing key-value pair (when in an object)."""

    path: str
    value_start: int
    value_end: int
    pair_start: int
    pair_end: int
    value: Any


@dataclass(frozen=True, slots=True)
class JsonSpanParseResult:
    """Result of span-aware JSON parsing (valid parse or exact syntax-error offset)."""

    valid: bool
    parsed: dict[str, Any] | None
    leaf_spans: dict[str, JsonLeafSpan]
    structural_close_positions: tuple[int, ...]
    error_pos: int | None
    error_msg: str | None


class _SpanJsonScanner:
    """Exact recursive-descent JSON scanner built on stdlib JSONDecoder.raw_decode."""

    def __init__(self, text: str, root_path: str) -> None:
        self._text = text
        self._len = len(text)
        self._decoder = json.JSONDecoder()
        self._root_path = root_path
        self.leaf_spans: dict[str, JsonLeafSpan] = {}
        self.close_positions: list[int] = []

    def _skip_ws(self, idx: int) -> int:
        text = self._text
        n = self._len
        while idx < n and text[idx] in _WHITESPACE:
            idx += 1
        return idx

    def _parse_value(
        self,
        idx: int,
        path: str,
        *,
        pair_start: int | None = None,
    ) -> tuple[Any, int]:
        idx = self._skip_ws(idx)
        if idx >= self._len:
            raise json.JSONDecodeError("Expecting value", self._text, idx)
        ch = self._text[idx]
        if ch == "{":
            return self._parse_object(idx, path)
        if ch == "[":
            return self._parse_array(idx, path)
        value, end_idx = self._decoder.raw_decode(self._text, idx)
        self.leaf_spans[path] = JsonLeafSpan(
            path=path,
            value_start=idx,
            value_end=end_idx,
            pair_start=idx if pair_start is None else pair_start,
            pair_end=end_idx,
            value=value,
        )
        return value, end_idx

    def _parse_object(self, idx: int, path: str) -> tuple[dict[str, Any], int]:
        assert self._text[idx] == "{"
        idx = self._skip_ws(idx + 1)
        obj: dict[str, Any] = {}
        if idx < self._len and self._text[idx] == "}":
            self.close_positions.append(idx)
            return obj, idx + 1
        while True:
            idx = self._skip_ws(idx)
            if idx >= self._len or self._text[idx] != '"':
                raise json.JSONDecodeError(
                    "Expecting property name enclosed in double quotes", self._text, idx
                )
            key_start = idx
            key, idx = self._decoder.raw_decode(self._text, idx)
            if not isinstance(key, str):
                raise json.JSONDecodeError("Object key must be a string", self._text, key_start)
            idx = self._skip_ws(idx)
            if idx >= self._len or self._text[idx] != ":":
                raise json.JSONDecodeError("Expecting ':' delimiter", self._text, idx)
            idx += 1
            child_path = f"{path}.{key}"
            val, idx = self._parse_value(idx, child_path, pair_start=key_start)
            obj[key] = val
            idx = self._skip_ws(idx)
            if idx >= self._len:
                raise json.JSONDecodeError("Expecting ',' delimiter", self._text, idx)
            if self._text[idx] == "}":
                self.close_positions.append(idx)
                return obj, idx + 1
            if self._text[idx] != ",":
                raise json.JSONDecodeError("Expecting ',' delimiter", self._text, idx)
            idx += 1

    def _parse_array(self, idx: int, path: str) -> tuple[list[Any], int]:
        assert self._text[idx] == "["
        idx = self._skip_ws(idx + 1)
        items: list[Any] = []
        if idx < self._len and self._text[idx] == "]":
            self.close_positions.append(idx)
            return items, idx + 1
        item_idx = 0
        while True:
            child_path = f"{path}[{item_idx}]"
            val, idx = self._parse_value(idx, child_path)
            items.append(val)
            item_idx += 1
            idx = self._skip_ws(idx)
            if idx >= self._len:
                raise json.JSONDecodeError("Expecting ',' delimiter", self._text, idx)
            if self._text[idx] == "]":
                self.close_positions.append(idx)
                return items, idx + 1
            if self._text[idx] != ",":
                raise json.JSONDecodeError("Expecting ',' delimiter", self._text, idx)
            idx += 1

    def parse(self) -> JsonSpanParseResult:
        try:
            start = self._skip_ws(0)
            if start >= self._len or self._text[start] != "{":
                raise json.JSONDecodeError("Expecting root JSON object", self._text, start)
            parsed, end = self._parse_object(start, self._root_path)
            trailing = self._skip_ws(end)
            if trailing != self._len:
                raise json.JSONDecodeError("Extra data", self._text, trailing)
        except json.JSONDecodeError as exc:
            return JsonSpanParseResult(
                valid=False,
                parsed=None,
                leaf_spans={},
                structural_close_positions=(),
                error_pos=exc.pos,
                error_msg=exc.msg,
            )
        return JsonSpanParseResult(
            valid=True,
            parsed=parsed,
            leaf_spans=self.leaf_spans,
            structural_close_positions=tuple(self.close_positions),
            error_pos=None,
            error_msg=None,
        )


def parse_json_with_spans(
    text: str,
    *,
    root_path: str = "$.documentPatch",
) -> JsonSpanParseResult:
    """Parse a JSON object string while recording exact character spans of every leaf."""

    return _SpanJsonScanner(text, root_path).parse()


def _casefold_tree(value: Any) -> Any:
    if isinstance(value, str):
        return value.casefold()
    if isinstance(value, dict):
        return {k: _casefold_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_casefold_tree(v) for v in value]
    return value


def _map_aligned_paths(
    raw_pred: Any,
    reference: Any,
    raw_path: str,
    aligned_path: str,
    out_raw_to_aligned: dict[str, str],
) -> None:
    """Walk raw predicted JSON alongside reference using metric_matching's exact Hungarian rules."""

    if raw_pred is UNMATCHED:
        return
    if isinstance(raw_pred, dict):
        if isinstance(reference, dict):
            for key, child_val in raw_pred.items():
                _map_aligned_paths(
                    child_val,
                    reference.get(key, UNMATCHED),
                    f"{raw_path}.{key}",
                    f"{aligned_path}.{key}",
                    out_raw_to_aligned,
                )
        else:
            for key, child_val in raw_pred.items():
                _map_aligned_paths(
                    child_val,
                    UNMATCHED,
                    f"{raw_path}.{key}",
                    f"{aligned_path}.{key}",
                    out_raw_to_aligned,
                )
        return

    if isinstance(raw_pred, list):
        if not raw_pred:
            return
        if not isinstance(reference, list) or not reference:
            for idx, item in enumerate(raw_pred):
                _map_aligned_paths(
                    item,
                    UNMATCHED,
                    f"{raw_path}[{idx}]",
                    f"{aligned_path}[{idx}]",
                    out_raw_to_aligned,
                )
            return
        if len(raw_pred) == len(reference) == 1:
            _map_aligned_paths(
                raw_pred[0],
                reference[0],
                f"{raw_path}[0]",
                f"{aligned_path}[0]",
                out_raw_to_aligned,
            )
            return

        # Replicate metric_matching.align_list_items's exact Hungarian pairing while tracking
        # the original raw index of each predicted list element.
        pred_keys = [unordered_key(row) for row in raw_pred]
        ref_keys = [unordered_key(row) for row in reference]
        pred_order = sorted(range(len(raw_pred)), key=pred_keys.__getitem__)
        ref_order = sorted(range(len(reference)), key=ref_keys.__getitem__)

        pair_scores = [
            [
                _scalar_count(reference[j])
                if pred_keys[i] == ref_keys[j]
                else align_list_items(raw_pred[i], reference[j])[2]
                for j in ref_order
            ]
            for i in pred_order
        ]
        identity_weight = 1 + sum(max(row) for row in pair_scores)
        weights = [
            [
                pair_scores[pi][ri]
                + (
                    identity_weight
                    if (ident := _identity(raw_pred[pred_order[pi]])) is not None
                    and ident == _identity(reference[ref_order[ri]])
                    else 0
                )
                for ri in range(len(ref_order))
            ]
            for pi in range(len(pred_order))
        ]
        matched = _maximum_weight_pairs(weights)
        matched_pred_orig: dict[int, int] = {
            pred_order[pi]: ref_order[ri] for pi, ri in matched
        }
        next_extra_idx = len(reference)
        for raw_idx in pred_order:
            if raw_idx in matched_pred_orig:
                ref_idx = matched_pred_orig[raw_idx]
                _map_aligned_paths(
                    raw_pred[raw_idx],
                    reference[ref_idx],
                    f"{raw_path}[{raw_idx}]",
                    f"{aligned_path}[{ref_idx}]",
                    out_raw_to_aligned,
                )
            else:
                _map_aligned_paths(
                    raw_pred[raw_idx],
                    UNMATCHED,
                    f"{raw_path}[{raw_idx}]",
                    f"{aligned_path}[{next_extra_idx}]",
                    out_raw_to_aligned,
                )
                next_extra_idx += 1
        return

    out_raw_to_aligned[raw_path] = aligned_path


def map_raw_predicted_paths_to_aligned(
    raw_predicted_patch: dict[str, Any],
    reference_patch: dict[str, Any],
    *,
    case_sensitive: bool = False,
    root_path: str = "$.documentPatch",
) -> dict[str, str]:
    """Return mapping `{raw_predicted_leaf_path: aligned_reference_leaf_path}`."""

    pred_cmp = raw_predicted_patch if case_sensitive else _casefold_tree(raw_predicted_patch)
    ref_cmp = reference_patch if case_sensitive else _casefold_tree(reference_patch)
    mapping: dict[str, str] = {}
    _map_aligned_paths(pred_cmp, ref_cmp, root_path, root_path, mapping)
    return mapping


def project_char_span_scores_to_tokens(
    *,
    generated_text: str,
    completion_token_count: int,
    tokenizer: Any,
    char_span_scores: Sequence[tuple[int, int, float]],
    default_score: float = 0.0,
) -> list[float]:
    """Map character-level span scores onto exact completion token positions.

    Any trailing EOS token beyond text offsets receives ``default_score``. When
    multiple spans overlap a token, their scores are averaged cleanly.
    """

    if completion_token_count <= 0:
        return []
    encoding = tokenizer(
        generated_text,
        add_special_tokens=False,
        padding=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    offsets: Sequence[tuple[int, int]] = encoding["offset_mapping"]
    token_scores = [default_score] * completion_token_count
    if not char_span_scores or not offsets:
        return token_scores

    # Sort spans by start offset for fast linear scan over sorted token offsets.
    ordered_spans = sorted(char_span_scores, key=lambda item: (item[0], item[1]))
    span_ptr = 0
    num_spans = len(ordered_spans)
    limit = min(len(offsets), completion_token_count)

    for tok_idx in range(limit):
        t_start, t_end = offsets[tok_idx]
        if t_start == t_end:
            continue
        while span_ptr < num_spans and ordered_spans[span_ptr][1] <= t_start:
            span_ptr += 1
        acc = 0.0
        hits = 0
        probe = span_ptr
        while probe < num_spans and ordered_spans[probe][0] < t_end:
            s_start, s_end, score = ordered_spans[probe]
            if s_end > t_start and s_start < t_end:
                acc += score
                hits += 1
            probe += 1
        if hits > 0:
            token_scores[tok_idx] = acc / hits

    return token_scores


def leaf_value_lookup(
    field_values: frozenset[tuple[str, str]],
) -> Mapping[str, str]:
    """Index canonical `(path, serialized_value)` pairs by path."""

    return dict(field_values)
