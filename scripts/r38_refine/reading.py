"""Blind, page-local R38 rereads. Build request bytes only. Never change an observation."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from PIL import Image

from scripts.r38_supervision import reader, transport

_GUIDANCE = """Apply these distinctions to the visible page.

Physical occurrences. One cell can have a caption, several lines, a wrap, a seal and a
signature. These need not be separate regions. Identify its function by its boundaries and
local caption. A repeated B/L reference inside prose or a table belongs to that cell. Reserve
bl_number for a field dedicated to that number. Distinguish freight payment location or
instruction from rates, totals and payment terms in prose. Distinguish the printed brand
from a signing agent's stamp. Keep a continuous cargo heading band together. Where two
physically distinct fields genuinely serve the same function, give each its own region with
the true role, even for signatures, freight instructions, logos, headers and bill numbers.
Never fabricate a different role, merge across intervening cells or discard a real repeat.

Geometry. Read rules in the clean view. On unruled edges use local alignment, gutters and
neighbouring baselines to bound the block. Leave room for all its text including last lines
and indents. Check each assigned line's centre and ink against its cell. At a shared boundary
use one common coordinate. Do not span neighbours to absorb a crossing OCR rectangle.
Preserve actual overprint or overflow, flag visible defects and abstain on uncertain ownership.
No diagrams, parent rectangles around child cells or invented dividers.

Ownership. Imagine the same empty stationery for a different shipment. A standard-looking
sentence, release instruction, route-specific agent, copy mark, page counter, equipment
declaration, date or stamp may depend on the shipment or the issued packet even when printed
in the same font. Treat a packet-dependent addition as clerk. Keep demonstrably fixed print
static. Decide per occurrence by the surrounding print and function, never by repetition
alone. If a counter or caption and a value share a native line, split only when one exact
fixed substring and one exact entered substring exhaust it. Preserve punctuation and OCR
mistakes. Multiple alternations, fused unrelated cells or uncertain boundaries go to
unresolved_line_ids. Never assign the whole line to static to save part of a caption.

Header evidence. Each inner table_column_headers group must be NONEMPTY and cite only
distinct static_line_ids owned by this same region. Use each header ID at most once.
If a middle column has no reliable native header, keep other supported groups in spatial
order and set table_columns_resolved=false. No empty placeholder, invented ID, reused label
or data as header. If none are supported use [] and mark unresolved when a header is missing.

Record eligibility. Freeze the region assignments FIRST. Construct set E only from
clerk_line_ids and mixed_line_ids in regions whose semantic_role is cargo_canvas or
container_schedule_band. Ignore region_kind for this test. The complete disjoint union of
all record line_ids and unresolved_record_line_ids must equal E exactly.
* A separately boxed total_pkgs_or_ctrs_words, carrier_receipt, freight total or other
outside summary stays in its own region, never in either record list. A summary actually
entered inside the cargo body can be a record. Preserve both mentions if repeated.
* Ownership unknown goes to unresolved_line_ids only, even inside cargo. Grouping unknown
for an eligible entered or mixed ID goes to unresolved_record_line_ids. These two types of
abstention can never share an ID. If E is empty, both record lists are empty.
Do not move text to another cell or invent an assignment to satisfy the record check."""

_RECHECK = """Re-read the original evidence independently. The final message contains only
machine checks from an unsuccessful attempt. Region numbers there refer to that attempt,
not to this page's native IDs. Reconsider the indicated memberships and check the whole
partition again. Keep each genuine source occurrence even if it is ineligible as a record
or header. Return a complete new observation."""

# Only the structural error vocabulary may cross the blind boundary. In particular,
# independent control findings and review reasons must never become repair hints.
_ISSUE = re.compile(
    r"(?:missing_reasoning|missing_content|malformed_or_duplicate_json|missing_regions|"
    r"invalid_region_id|freight_table_contradiction|duplicate_visual_defects|empty_cargo_record|"
    r"region_sequence_at_[0-9]+|"
    r"(?:missing_native_ids|unknown_or_blank_native_ids|duplicate_native_ids|repeated_record_ids|"
    r"record_ids_not_entered_cargo|unaccounted_cargo_ids)=\[-?[0-9]+(?:, -?[0-9]+)*\]|"
    r"R[0-9]{2,}:(?:headers_outside_table|empty_or_repeated_header|header_not_local_static|"
    r"column_order|invalid_box|mixed_split_set|(?:unknown_mixed_id|inexact_or_ambiguous_mixed_span)=-?[0-9]+)|"
    r"(?:page_role|form_style|has_freight_table|doc_type|negotiability|carrier_tier|capture_profile|"
    r"base_font_family|transport):(?:evidence_for_unknown|missing_evidence|invalid_evidence_ids|"
    r"missing_text_evidence))"
)


def _feedback(errors: Sequence[str] | None) -> list[str]:
    if errors is None:
        return []
    if not isinstance(errors, (list, tuple)):
        raise ValueError("Expected validator errors")
    issues = []
    for issue in errors:
        if not isinstance(issue, str):
            raise ValueError("Expected validator error string")
        # A schema path can originate from provider-generated keys. Withhold it entirely.
        if issue.startswith("schema:"):
            issue = "schema_mismatch"
        elif not _ISSUE.fullmatch(issue):
            raise ValueError("Unexpected reader error")
        if issue not in issues:
            issues.append(issue)
    return issues


def payload(page: reader.Row, image: np.ndarray, errors: Sequence[str] | None = None) -> bytes:
    """Prepare a fresh read or a repair from reader.validate_response errors, using upright BGR."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("Expected an upright uint8 BGR image")
    feedback = _feedback(errors)
    body = reader.build_request(page, Image.fromarray(image[:, :, ::-1]), feedback=feedback)
    system = body["messages"][0]
    system["content"] += "\n\n" + _GUIDANCE
    if feedback:
        system["content"] += "\n\n" + _RECHECK
    return transport.prepare(body, by_price=True)
