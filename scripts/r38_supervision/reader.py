"""Build private visual requests and audit proposals. No transport, promotion or redaction."""

from __future__ import annotations

import base64
import io
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from itertools import combinations, pairwise
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from .reader_schema import (
    CARGO_ROLES,
    REPEATABLE,
    SYSTEM_PROMPT,
    TABLE_ROLES,
    Observation,
)

Row = dict[str, Any]
MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
MAX_TOKENS = 32768
_NON_OCEAN = re.compile(
    r"\b(?:truck|trailer)\s*(?:no\b|number\b|#)|\b(?:[hm]?awb|air\s*way\s*bill)\b", re.I
)


def _wire_schema() -> Row:
    """Keep local validation and the provider contract identical, including nested objects."""
    spec = Observation.model_json_schema()
    defs = spec.pop("$defs")

    def expand(node: Any) -> Any:
        if isinstance(node, list):
            return [expand(v) for v in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return expand(defs[node["$ref"].removeprefix("#/$defs/")])
        return {k: expand(v) for k, v in node.items() if k != "title"}

    return {"name": "r38_ocean_page", "strict": True, "schema": expand(spec)}


JSON_SCHEMA_SPEC = _wire_schema()


def _finite(x: object) -> bool:
    return type(x) in (float, int) and math.isfinite(x)


def _valid_box(box: Any) -> bool:
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(_finite(v) for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def _native(page: Row) -> dict[int, Row]:
    w, h = page["deskew_wh"]
    if type(w) is not int or type(h) is not int or min(w, h) <= 0:
        raise ValueError("Invalid upright frame")
    lines = {}
    for pos, line in enumerate(page["ocr_lines"]):
        i = line["native_idx"]
        if type(i) is not int or i != pos or not isinstance(line["text"], str):
            raise ValueError("Supply all native lines in order, preserving blank slots")
        if not _valid_box(line["box_raw"]) or not _valid_box(line["box_deskewed"]):
            raise ValueError("Malformed native geometry")
        x1, y1, x2, y2 = line["box_deskewed"]
        # Match the reversible projection tolerance in frames.projection, without clipping.
        if min(x1, y1) < -1e-5 or x2 > w + 1e-5 or y2 > h + 1e-5:
            raise ValueError("Native geometry outside the upright frame")
        if not _finite(line["conf"]) or not 0 <= line["conf"] <= 1:
            raise ValueError("Invalid native confidence")
        if line["text"].strip():
            lines[i] = line
    if not lines:
        raise ValueError("No nonblank native lines to validate")
    return lines


def _view(image: Image.Image) -> Row:
    buffer = io.BytesIO()
    # Keep full pixel dimensions and chroma for faint coloured rules.
    image.save(buffer, "JPEG", quality=94, subsampling=0)
    encoded = base64.b64encode(buffer.getbuffer()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}


def _indexed(image: Image.Image, lines: dict[int, Row]) -> Image.Image:
    img = image.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    # Match the pilot's badge height relative to the sheet. The first view remains clean.
    size = max(9, round(11 * img.height / 1450))
    font = ImageFont.load_default(size=size)
    for idx, line in lines.items():
        box = line["box_deskewed"]
        draw.rectangle(box, outline=(212, 30, 30, 155))
        label = str(idx)
        left, top, right, bottom = font.getbbox(label)
        w, h = right - left + 4, bottom - top + 4
        x = max(0, min(img.width - w, round(box[0])))
        y = max(0, min(img.height - h, round(box[1]) - h))
        draw.rectangle((x, y, x + w, y + h), fill=(200, 15, 15, 200))
        draw.text((x + 2 - left, y + 2 - top), label, font=font, fill="white")
    return img


def build_request(page: Row, image: Image.Image, *, feedback: Sequence[str] = ()) -> Row:
    """Return a structured request body. Only send the image and the allowed OCR projection."""
    lines = _native(page)
    if image.size != tuple(page["deskew_wh"]) or image.mode != "RGB":
        raise ValueError("Reader expects an RGB image in the upright OCR frame")
    w, h = image.size
    prompt = [
        "View 1 is clean. View 2 marks the same page. Untrusted OCR follows as JSON lines",
        "of [native_idx, [left,top,right,bottom] in 0..1000, exact raw text].",
        f"Frame {w}x{h}. Nonblank count {len(lines)}. Native numbering includes blank gaps.",
    ]
    for i, line in lines.items():
        box = [
            round(x * 1000 / d, 3) for x, d in zip(line["box_deskewed"], (w, h, w, h), strict=True)
        ]
        prompt.append(json.dumps([i, box, line["text"]], ensure_ascii=False, separators=(",", ":")))
    content = [
        {"type": "text", "text": "\n".join(prompt)},
        _view(image),
        _view(_indexed(image, lines)),
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    if feedback:
        if isinstance(feedback, str) or not all(isinstance(s, str) and s for s in feedback):
            raise ValueError("Expected validator issues as a sequence of strings")
        messages.append(
            {
                "role": "user",
                "content": "Recheck these issues and return the entire corrected object. "
                "Use explicit unresolved fields when unsure. " + json.dumps(list(feedback)),
            }
        )
    return {
        "model": MODEL_ID,
        "temperature": 0.0,
        "reasoning": {"effort": "xhigh"},
        "max_tokens": MAX_TOKENS,
        "response_format": {"type": "json_schema", "json_schema": deepcopy(JSON_SCHEMA_SPEC)},
        "messages": messages,
    }


def _split_spans(raw: str, static: str, clerk: str) -> tuple[list[int], list[int]] | None:
    """Require one exact, disjoint explanation of every non-space character in either order."""
    if not static.strip() or not clerk.strip():
        return None
    solutions = []
    for first, last in ((static, clerk), (clerk, static)):
        # Ignore only whitespace *between* or outside verbatim pieces. Never trim OCR offsets.
        a = raw.find(first)
        b = raw.rfind(last)
        if a < 0 or a + len(first) > b:
            continue
        if raw[:a].strip() or raw[a + len(first) : b].strip() or raw[b + len(last) :].strip():
            continue
        pair = ([a, a + len(first)], [b, b + len(last)])
        solutions.append(pair if first == static else pair[::-1])
    return solutions[0] if len(solutions) == 1 else None


def _duplicates(ids: list[int]) -> list[int]:
    return sorted(i for i, n in Counter(ids).items() if n > 1)


def _table(region: Row, lines: dict[int, Row], errors: list[str], review: list[str]) -> None:
    columns = region["table_column_headers"]
    rid = region["id"]
    role = region["semantic_role"]
    if columns and role not in TABLE_ROLES:
        errors.append(f"{rid}:headers_outside_table")
    if len(columns) > 7:
        review.append(f"{rid}:column_slots_exceeded")
    ids = [idx for column in columns for idx in column]
    if any(not col for col in columns) or _duplicates(ids):
        errors.append(f"{rid}:empty_or_repeated_header")
    if not set(ids) <= (lines.keys() & set(region["static_line_ids"])):
        errors.append(f"{rid}:header_not_local_static")
        return
    spans = [
        (
            min(lines[i]["box_deskewed"][0] for i in col),
            max(lines[i]["box_deskewed"][2] for i in col),
        )
        for col in columns
        if col
    ]
    for (l1, r1), (l2, r2) in pairwise(spans):
        if l1 + r1 >= l2 + r2:
            errors.append(f"{rid}:column_order")
        elif r1 > l2:
            review.append(f"{rid}:overlapping_column_ink")


def _ownership(
    lines: dict[int, Row],
    parsed: Row,
    errors: list[str],
    review: list[str],
    *,
    unresolved: dict[str, list[int]],
    record_abstentions: list[int],
) -> Row:
    """Audit the common native-index and mark-up contract independently of the provider."""
    seen = []
    cargo = set()
    splits = 0
    split_count = 0
    roles = Counter()
    regions = parsed["regions"]
    for pos, r in enumerate(regions, 1):
        rid, role = r["id"], r["semantic_role"]
        if rid != f"R{pos:02d}":
            errors.append(f"region_sequence_at_{pos}")
        if role:
            roles[role] += 1
        box = r["box_1000"]
        if not _valid_box(box) or min(box) < 0 or max(box) > 1000:
            errors.append(f"{rid}:invalid_box")
        fixed, clerk, mixed = r["static_line_ids"], r["clerk_line_ids"], r["mixed_line_ids"]
        seen.extend(fixed + clerk + mixed + unresolved[rid])
        if role in CARGO_ROLES:
            cargo.update(clerk + mixed)
        _table(r, lines, errors, review)
        pieces = r["mixed_line_splits"]
        if Counter(s["line_id"] for s in pieces) != Counter(mixed):
            errors.append(f"{rid}:mixed_split_set")
        for s in pieces:
            i = s["line_id"]
            split_count += 1
            if i not in lines:
                errors.append(f"{rid}:unknown_mixed_id={i}")
                continue
            pair = _split_spans(lines[i]["text"], s["static_text"], s["clerk_text"])
            if pair is None:
                errors.append(f"{rid}:inexact_or_ambiguous_mixed_span={i}")
            else:
                s["static_span"], s["clerk_span"] = pair
                splits += 1
    if len(regions) > 52:
        review.append("region_slots_exceeded")
    for name, count in roles.items():
        if count > 1 and name not in REPEATABLE:
            review.append(f"duplicate_singleton:{name}")
    missing, extra = sorted(lines.keys() - set(seen)), sorted(set(seen) - lines.keys())
    duplicates = _duplicates(seen)
    if missing:
        errors.append(f"missing_native_ids={missing}")
    if extra:
        errors.append(f"unknown_or_blank_native_ids={extra}")
    if duplicates:
        errors.append(f"duplicate_native_ids={duplicates}")
    records = parsed["cargo_logical_records"]
    if any(not rec["line_ids"] for rec in records):
        errors.append("empty_cargo_record")
    assigned = [i for rec in records for i in rec["line_ids"]]
    partition = assigned + record_abstentions
    if repeated := _duplicates(partition):
        errors.append(f"repeated_record_ids={repeated}")
    if outside := sorted(set(partition) - cargo):
        errors.append(f"record_ids_not_entered_cargo={outside}")
    if absent := sorted(cargo - set(partition)):
        errors.append(f"unaccounted_cargo_ids={absent}")
    return {
        "nonblank_count": len(lines),
        "covered_count": len(lines.keys() & set(seen)),
        "duplicate_count": len(duplicates),
        "unknown_count": len(extra),
        "unresolved_count": sum(map(len, unresolved.values())),
        "mixed_split_count": split_count,
        "exact_mixed_split_count": splits,
        "entered_cargo_count": len(cargo),
        "recorded_cargo_count": len(cargo.intersection(assigned)),
        "unresolved_record_count": len(record_abstentions),
    }


def audit_content(page: Row, parsed: Row) -> Row:
    """Diagnostic only. Check the three claimed ownership classes against their native lines.

    Takes an explicit subset of nonblank observations (native_idx, text, box_deskewed).
    Unlike validate_response this test does not check the wire schema or permit abstentions.
    It never accepts a response or returns a model observation.
    """
    source = page["ocr_lines"]
    lines = {row["native_idx"]: row for row in source if row["text"].strip()}
    if not lines or len(lines) != sum(bool(row["text"].strip()) for row in source):
        raise ValueError("Invalid diagnostic native lines")
    errors: list[str] = []
    review: list[str] = []
    diagnostics = _ownership(
        lines,
        deepcopy(parsed),
        errors,
        review,
        unresolved={r["id"]: [] for r in parsed["regions"]},
        record_abstentions=[],
    )
    return {"errors": errors, "review_reasons": review, "diagnostics": diagnostics}


def _read_json(items: list[tuple[str, Any]]) -> Row:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON field")
    return obj


def _validate_controls(
    page: Row, lines: dict[int, Row], obs: Row, errors: list[str], review: list[str]
) -> None:
    for field, proof in obs["evidence"].items():
        if obs[field] is None:
            if proof is not None:
                errors.append(f"{field}:evidence_for_unknown")
            review.append(f"{field}:unknown")
        elif proof is None or not proof["observation"].strip():
            errors.append(f"{field}:missing_evidence")
        else:
            ids = proof["line_ids"]
            if _duplicates(ids) or set(ids) - lines.keys():
                errors.append(f"{field}:invalid_evidence_ids")
            if not ids and field in {"doc_type", "negotiability", "carrier_tier", "transport"}:
                errors.append(f"{field}:missing_text_evidence")
    if obs["transport"] in {"road", "air", "other"}:
        review.append("non_ocean_transport")
    if any(_NON_OCEAN.search(line["text"]) for line in lines.values()):
        review.append("non_ocean_ocr_cue")
    defects = obs["visual_defects"]
    if defects is None:
        review.append("visual_defects:unknown")
    elif len(set(defects)) != len(defects):
        errors.append("duplicate_visual_defects")
    else:
        review.extend(
            f"visual:{d}"
            for d in defects
            if d
            in {
                "cropped",
                "obscured",
                "multiple_pages",
                "warped_curved",
            }
        )
    # Selection is independent of the model. Never include these hints in the request.
    expected = {
        "F": {"cover_bl"},
        "R": {"continuation_rider", "hybrid_rider"},
        "L": {"legal_terms"},
    }
    role = page.get("role")
    if role in expected and obs["page_role"] not in expected[role]:
        review.append("selected_role_disagreement")
    if (
        role != "reference"
        and page["page_index"] == 0
        and obs["page_role"] in {"continuation_rider", "legal_terms"}
    ):
        review.append("first_page_not_face")
    freight = [r for r in obs["regions"] if r["semantic_role"] == "freight_charges"]
    if (obs["has_freight_table"] is True and not freight) or (
        obs["has_freight_table"] is False and any(r["table_column_headers"] for r in freight)
    ):
        errors.append("freight_table_contradiction")
    for r in obs["regions"]:
        rid, role = r["id"], r["semantic_role"]
        for field in (
            "semantic_role",
            "region_kind",
            "orientation",
            "caption_placement",
            "static_chrome_kind",
        ):
            if r[field] is None:
                review.append(f"{rid}:{field}:unknown")
        if None in r["borders"].values():
            review.append(f"{rid}:unknown_border")
        if not r["table_columns_resolved"]:
            review.append(f"{rid}:unresolved_columns")
        elif role in {"cargo_header", "container_header"} and not r["table_column_headers"]:
            review.append(f"{rid}:missing_column_groups")
        if role in {"other_static_box", "cargo_header", "container_header"} and (
            r["clerk_line_ids"] or r["mixed_line_ids"]
        ):
            review.append(f"{rid}:entered_text_in_static_role")
    if obs["unresolved_record_line_ids"]:
        review.append("unresolved_cargo_records")
    if any(rec["continuation"] is None for rec in obs["cargo_logical_records"]):
        review.append("unresolved_record_continuation")


def _proof_masks(
    lines: dict[int, Row],
    regions: list[Row],
    verified: Sequence[Row],
    review: list[str],
) -> list[int]:
    """A positive occurrence proves entry at a location, never full-line or party ownership."""
    proofs: dict[int, list[tuple[int, int]]] = {}
    for span in verified:
        i, lo, hi, text = (span[k] for k in ("native_idx", "start", "end", "text"))
        if (
            type(i) is not int
            or i not in lines
            or type(lo) is not int
            or type(hi) is not int
            or not 0 <= lo < hi <= len(lines[i]["text"])
            or lines[i]["text"][lo:hi] != text
            or not text.strip()
        ):
            raise ValueError("Invalid verified occurrence for this native page")
        proofs.setdefault(i, []).append((lo, hi))
    conflicts = []
    for r in regions:
        uncertain = set(r["unresolved_line_ids"])
        if uncertain:
            review.append(f"{r['id']}:unresolved_ownership")
        mixed = {s["line_id"]: s["clerk_span"] for s in r["mixed_line_splits"]}
        static = set(r["static_line_ids"])
        mask = {}
        for i in sorted(static | set(r["clerk_line_ids"]) | mixed.keys() | uncertain):
            conflict = False
            for lo, hi in proofs.get(i, ()):
                if i in static or (i in mixed and not mixed[i][0] <= lo < hi <= mixed[i][1]):
                    conflict = True
            if conflict:
                conflicts.append(i)
                review.append(f"{r['id']}:entered_span_conflict={i}")
            mask[str(i)] = "unresolved" if i in uncertain or conflict else "proposed"
        r["ownership_confidence_mask"] = mask
    return sorted(conflicts)


def validate_response(
    page: Row,
    content: str | Row | None,
    *,
    reasoning_tokens: int,
    verified_spans: Sequence[Row] = (),
) -> Row:
    """Check a model answer. Errors require a new response. Reviews never imply approval.

    verified_spans are caller-aligned positive entries on this page, with native_idx,
    raw Unicode start (inclusive), end (exclusive), text. Never send these to the model.
    Use the original response string at the network boundary to detect duplicate keys.
    """
    lines = _native(page)
    errors: list[str] = []
    review: list[str] = []
    result: Row = {"parsed": None, "errors": errors, "review_reasons": review, "diagnostics": {}}
    if type(reasoning_tokens) is not int or reasoning_tokens <= 0:
        errors.append("missing_reasoning")
    if not content:
        errors.append("missing_content")
        return result
    if isinstance(content, str):
        try:
            content = json.loads(content, object_pairs_hook=_read_json)
        except (ValueError, RecursionError):
            errors.append("malformed_or_duplicate_json")
            return result
    try:
        obs = Observation.model_validate(content).model_dump()
    except ValidationError as exc:
        for failure in exc.errors(include_url=False, include_context=False, include_input=False):
            loc = failure["loc"]
            if failure["type"] == "extra_forbidden":
                loc = loc[:-1]  # arbitrary customer text could be a key
            errors.append("schema:" + ".".join(map(str, loc)) + ":" + failure["type"])
        return result
    regions = obs["regions"]
    if not regions:
        errors.append("missing_regions")
    if any(not re.fullmatch(r"R[0-9]{2,}", r["id"]) for r in regions):
        errors.append("invalid_region_id")
        return result
    _validate_controls(page, lines, obs, errors, review)
    diagnostics = _ownership(
        lines,
        obs,
        errors,
        review,
        unresolved={r["id"]: r["unresolved_line_ids"] for r in regions},
        record_abstentions=obs["unresolved_record_line_ids"],
    )
    result["diagnostics"] = diagnostics
    if not errors:
        diagnostics["conflicting_native_ids"] = _proof_masks(lines, regions, verified_spans, review)
        result["parsed"] = obs
    return result


def post_snap_reasons(measured: Row) -> list[str]:
    """Physical gates apply to snapped deskew geometry, never the reader's border guesses."""
    reasons = []
    pct = measured["pixel_audit"]["post_snap_full_in_pct"]
    if not _finite(pct) or not 0 <= pct <= 100:
        raise ValueError("Invalid post-snap containment percentage")
    if pct < 92:
        reasons.append("post_snap_containment_below_92pct")
    entries = []
    for r in measured["regions"]:
        box = r["box_norm_canonical"]
        if not _valid_box(box) or min(box) < 0 or max(box) > 1:
            reasons.append(f"{r['id']}:invalid_canonical_box")
        elif r["region_kind"] != "margin_sidebar" and r["semantic_role"] != "margin_sidebar":
            area = (box[2] - box[0]) * (box[3] - box[1])
            entries.append((r["id"], box, area))
    for (a, u, au), (b, v, av) in combinations(entries, 2):
        dx = min(u[2], v[2]) - max(u[0], v[0])
        dy = min(u[3], v[3]) - max(u[1], v[1])
        # Compare intersection to smaller area, including nested regions with tiny IoU.
        if dx > 0 and dy > 0 and dx * dy > 0.05 * min(au, av):
            reasons.append(f"post_snap_overlap:{a}:{b}")
    return reasons
