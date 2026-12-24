"""Check competing cover titles in pinned synthetic R35 DOM receipts.

Use after read_verified and require_no_clip. The locked R35 policy restricts
MULTIMODAL_TRANSPORT_DOCUMENT to a title explicitly saying "multimodal
transport document". An alternate banner alone cannot certify this label.
This check never assigns a replacement type or validates OCR survival.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, get_args

from document_ocr.label_schemas.bill_of_lading_r35 import DocumentTypeR35

type Record = Mapping[str, Any]

# Match the affirmative title grammar in synthesis.evidence.core._TITLES.
# Preserve a hyphen across a wrapped line in "multi-modal".
_MODAL = r"MULTI(?:- ?| )?MODAL"
_REQUIRED = re.compile(rf"{_MODAL} TRANSPORT DOCUMENT")
_ALTERNATE = re.compile(rf"(?:{_MODAL}(?: TRANSPORT)? BILL OF LADING|COMBINED TRANSPORT DOCUMENT)")


def title_issues(target: Record, dom_pages: Sequence[Record]) -> tuple[str, ...]:
    """Veto an unsupported alternate banner for a positive multimodal claim.

    Only page zero can establish documentType. Reassemble Chromium line
    fragments within each direct parent, preserving DOM order across wraps.
    Require an entire container for the alternate, so a sentence or a field
    reference containing a title cannot trigger the veto. Also accept complete
    affirmative text nodes within a decorated banner as competing evidence.
    An empty result only clears this particular conflict check.
    """
    kind = target.get("documentType")
    if kind is not None and kind not in get_args(DocumentTypeR35):
        raise ValueError("Invalid R35 document type")
    if not dom_pages or dom_pages[0]["index"] != 0 or dom_pages[0]["archetype"] != "cover":
        raise ValueError("Missing DOM cover")
    if kind != "MULTIMODAL_TRANSPORT_DOCUMENT":
        return ()
    cover = dom_pages[0]
    if cover["verified"] is not True:
        return ("title_cover_unverified",)
    by_parent: dict[int, list[str]] = defaultdict(list)
    by_node: dict[int, list[str]] = defaultdict(list)
    for line in cover["lines"]:
        text = " ".join(line["text"].upper().split())
        if text and line["visible_box"] is not None:
            by_parent[line["parent"]].append(text)
            by_node[line["node"]].append(text)
    if not by_parent:
        raise ValueError("Empty verified DOM cover")
    blocks = {" ".join(parts) for parts in by_parent.values()}
    if not any(_ALTERNATE.fullmatch(text) for text in blocks):
        return ()
    blocks.update(" ".join(parts) for parts in by_node.values())
    if any(_REQUIRED.fullmatch(text) for text in blocks):
        return ()
    return ("title_multimodal_alternate",)
