"""Integrity across the separated print, Paddle and training stages.

The shipment specification fixes the answers before the Clerk runs. Recorded
placements and a digest of the intended answers stay outside the KIE input.
This protects against target drift. It cannot establish that the OCR is legible.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from document_ocr.synthesis.direct_layout.post_ocr_align import FieldAlignmentEvent
    from document_ocr.synthesis.flow_v8.clerk import ClerkedPacketBundle


def intent_digest(document_id: str, target: Mapping[str, Any]) -> str:
    data = json.dumps([document_id, target], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def print_receipt(bundle: ClerkedPacketBundle, expected_digest: str) -> dict[str, Any]:
    """Bind the normalized pre-Clerk shipment and final (including duplex) page indices."""
    if intent_digest(bundle.document_id, bundle.target) != expected_digest:
        raise ValueError(f"{bundle.document_id} changed the shipment during printing")
    pages = [{t.region_id for t in page.text_lines} for page in bundle.document_spec.pages]
    locations: dict[str, list[dict[str, Any]]] = {}
    for m in bundle.conservation.mentions:
        if not (0 <= m.page_index < len(pages)) or m.region_id not in pages[m.page_index]:
            raise ValueError(f"{bundle.document_id} has a missing print location for {m.fact_path}")
        locations.setdefault(m.fact_path, []).append(
            dict(page=m.page_index, region=m.region_id, role=m.role, surface=m.surface_text)
        )
    return {"intent_sha256": expected_digest, "locations": locations}


def _leaves(value: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from _leaves(child, f"{path}.{key}" if path else key)
    elif isinstance(value, list) and value:
        for index, child in enumerate(value):
            yield from _leaves(child, f"{path}[{index}]")
    else:
        yield path, value


def changed_answers(
    intended: Mapping[str, Any],
    candidate: Mapping[str, Any],
    events: Iterable[FieldAlignmentEvent],
) -> list[str]:
    """Allow only exact text substitutions actually made by the R35 aligner.

    The caller must compute events on the original shipment, never on a proposed
    replacement. Paths retain party and row ownership, including repeated values.
    """
    expected = dict(_leaves(intended))
    for event in events:
        if event.status == "aligned":
            if expected.get(event.path) != event.before or not event.after.strip():
                raise ValueError(f"unbound alignment event at {event.path}")
            expected[event.path] = event.after
    actual = dict(_leaves(candidate))
    return sorted(
        p
        for p in expected.keys() | actual.keys()
        if p not in actual
        or p not in expected
        or actual[p] != expected[p]
        or isinstance(actual[p], bool) != isinstance(expected[p], bool)
    )
