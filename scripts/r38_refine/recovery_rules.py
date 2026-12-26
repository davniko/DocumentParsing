"""Reconcile formatting only. Never change a value, owner, record or citation target."""

from __future__ import annotations

import json

from scripts.r38_supervision import reader, sequence_reader
from scripts.r38_supervision.store import check, encode, sha


def _caption(raw, static, clerk):
    """Keep the uniquely located entered suffix verbatim, including its punctuation.

    The observed reader errors pad a final colon in the printed prefix. Require
    the exact native caption, preserving even spaces within it. The only possible
    changes are deleting redundant ASCII spaces beside the final colon.
    """
    if not clerk.strip() or not raw.endswith(clerk) or raw.find(clerk) != len(raw) - len(clerk):
        return None
    native = raw[: -len(clerk)]
    caption = native.rstrip(" ")
    proposed = static.rstrip(" ")
    if (
        not caption.endswith(":")
        or not proposed.endswith(":")
        or not caption[:-1].strip()
        or not proposed[:-1].startswith(caption[:-1])
        or proposed[len(caption) - 1 : -1].strip(" ")
    ):
        return None
    spans = reader._split_spans(raw, caption, clerk)
    if spans != ([0, len(caption)], [len(native), len(raw)]):
        return None
    return caption, spans


def bill(page, data, proofs):
    """Return a fully revalidated observation and a private receipt, or no derivation.

    The caller authenticates the rejected final answer and its repair lineage.
    Original notes remain in the sealed source, including for unanswered fields.
    """
    content = data["content"]
    options = dict(reasoning_tokens=data["reasoning_tokens"], verified_spans=proofs)
    before = reader.validate_response(page, content, **options)
    errors = before["errors"]
    if not errors or not all(
        e.endswith(":evidence_for_unknown") or ":inexact_or_ambiguous_mixed_span=" in e
        for e in errors
    ):
        return None
    obs = json.loads(content, object_pairs_hook=reader._read_json)
    lines = reader._native(page)
    withheld, captions = {}, []
    handled = []
    for field in ("doc_type", "negotiability", "carrier_tier"):
        proof = obs["evidence"][field]
        if obs[field] is not None or proof is None:
            continue
        ids = proof["line_ids"]
        if not (
            proof["observation"].strip()
            and ids
            and len(set(ids)) == len(ids)
            and set(ids) <= lines.keys()
        ):
            return None
        withheld[field] = dict(line_ids=ids, note_sha256=sha(encode(proof)))
        obs["evidence"][field] = None
        handled.append(f"{field}:evidence_for_unknown")
    for region in obs["regions"]:
        for split in region["mixed_line_splits"]:
            idx = split["line_id"]
            err = f"{region['id']}:inexact_or_ambiguous_mixed_span={idx}"
            if err not in errors:
                continue
            change = _caption(lines[idx]["text"], split["static_text"], split["clerk_text"])
            if change is None:
                return None
            static, (fixed, entered) = change
            captions.append(
                dict(
                    region_id=region["id"],
                    native_idx=idx,
                    original_split_sha256=sha(encode(split)),
                    static_span=fixed,
                    clerk_span=entered,
                )
            )
            split["static_text"] = static
            handled.append(err)
    if sorted(handled) != sorted(errors):
        return None
    corrected = encode(obs)
    result = reader.validate_response(page, corrected.decode(), **options)
    check(result["parsed"] and not result["errors"], "Invalid reader derivation")
    conflicts = result["diagnostics"]["conflicting_native_ids"]
    if any(change["native_idx"] in conflicts for change in captions):
        return None
    return result, dict(
        original_errors=errors,
        original_response_sha256=sha(encode(data)),
        derived_content_sha256=sha(corrected),
        withheld_unknown_notes=withheld,
        caption_padding_removed=captions,
        training_approved=False,
    )


def reference_issues(first, later, data, errors):
    """Diagnose partial references without ever changing or accepting a comparison."""
    issues = {}
    for label, page in (("first", first), ("later", later)):
        if f"{label}:invalid_reference_span" not in errors:
            continue
        pair = json.loads(data["content"], object_pairs_hook=reader._read_json)
        ref = pair["repeated_reference"]
        text = ref["text"]
        idx = ref[label + "_id"]
        lines = reader._native(page)
        raw = lines[idx]["text"]
        check(
            idx in pair[label + "_line_ids"] and sequence_reader._span(raw, text) is None,
            "Detached reference rejection",
        )
        if not text or text.strip() != text or not any(c.isalnum() for c in text):
            problem = "invalid_value"
        elif text not in raw:
            problem = "absent"
        elif raw.find(text) != raw.rfind(text):
            problem = "ambiguous"
        else:
            problem = "partial_alphanumeric_reference"
        issues[label] = dict(
            native_idx=idx,
            problem=problem,
            exact_lines=sum(
                sequence_reader._span(line["text"], text) is not None for line in lines.values()
            ),
        )
    return issues
