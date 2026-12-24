"""Veto incompatible release or handling instructions in a synthetic bill's HTML or OCR.

Check the whole immutable record before pair selection. Positive obligations
are distinct from waived surrender, optional release procedures and general
terms about other document types. This is a bounded contradiction check.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from html.parser import HTMLParser
from typing import Any

from document_ocr.spatial_inputs.paddle import pages_from_record, validate

type Record = Mapping[str, Any]

_SURRENDER = re.compile(
    r"\b(?:"
    r"(?:bills? of lading|originals?) (?:must|shall) be surrendered|"
    r"surrender of (?:one |an? )?(?:(?:duly |properly )?endorsed )?original is required|"
    r"delivery (?:shall be made )?(?:against|upon) surrender of "
    r"(?:one |an? )?(?:(?:duly |properly )?endorsed )?original"
    r")\b",
    re.I,
)
_SIGNED_BILL = re.compile(r"\bhas signed this bill of lading\b", re.I)
_BREAKBULK_REF = re.compile(r"\bNON[- ]CONTAINERIZED BREAKBULK\s*\(REF\s*:", re.I)


class _FormText(HTMLParser):
    """Read the authored text including clauses lost to clipping or recognition."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.skip is None and tag in {"head", "script", "style", "template"}:
            self.skip = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self.skip:
            self.skip = None

    def handle_data(self, data: str) -> None:
        if self.skip is None:
            self.parts.append(data)


def disclosure_issues(target: Record, pages: Sequence[Record], html: str) -> tuple[str, ...]:
    """Return stable veto codes for an otherwise validated R35 source record."""
    frames = pages_from_record({"pages": pages})
    validate(frames)
    if not html.strip():
        raise ValueError("Missing source HTML")
    waybill = target["documentType"] == "SEA_WAYBILL"
    check_release = waybill or target.get("numberOfOriginals") == 0
    # The affirmative cargo declaration is distinct from a generic mention
    # of breakbulk in the terms and from a cancelled container reservation.
    check_ref = (
        not target.get("containerInformation")
        and (target.get("serviceMode") or {}).get("loadMode") != "BREAKBULK"
    )
    if not check_release and not check_ref:
        return ()

    form = _FormText()
    form.feed(html)
    form.close()
    source = " ".join(" ".join(form.parts).split())
    if not source or form.skip:
        raise ValueError("Missing or incomplete source form text")

    issues: set[str] = set()
    texts = [source]
    for frame in frames:
        texts.append(" ".join(" ".join(r.text for r in frame.regions).split()))
    for text in texts:
        if check_ref and _BREAKBULK_REF.search(text):
            issues.add("breakbulk_reference_conflict")
        if check_release and _SURRENDER.search(text):
            issues.add("original_surrender_required")
        if waybill and _SIGNED_BILL.search(text):
            issues.add("waybill_signed_as_bill_of_lading")
    return tuple(sorted(issues))
