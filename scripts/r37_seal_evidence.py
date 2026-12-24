"""Veto unsupported R35 sealing parties in pre-screened synthetic captures.

Run on the unedited, untruncated OCR and target before drawing matched pairs.
This is a supplementary check of explicit owner evidence for known seal IDs.
It does not certify seal-to-container geometry or recover new labels.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, pages_from_record, validate

type Record = Mapping[str, Any]

_SEAL_PARTY: dict[str, str] = {
    "CARRIER": "CARRIER",
    "LINE": "CARRIER",
    "SHIPPER": "SHIPPER",
    "CUSTOMS": "CUSTOMS",
    "TERMINAL": "TERMINAL_OR_AGENT",
    "AGENT": "TERMINAL_OR_AGENT",
    "VETERINARY": "INSPECTION_AGENCY",
    "INSPECTION": "INSPECTION_AGENCY",
}

# The identifier is a single native token. Never fix recognition, remove
# punctuation, discard a leading zero or join unrelated cells to make it fit.
_TOKEN = re.compile(r"(?<![\w.-])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w.-])")
_ROLE = "|".join(_SEAL_PARTY)
_CAPTION = re.compile(
    rf"\b(?:(?P<party>{_ROLE})(?:['\u2019]S)?\s+SEAL|[ACS]/SEAL)"
    r"(?:\s+(?:NUMBER|NO\.?))?[\s:#/]*$",
    re.I,
)
_ROW_ROLE = re.compile(
    r"(?:^|/|\b[A-Z]{3}[UJZ]\d{7}\s+)\s*(?P<party>SHIPPER|CARRIER|CUSTOMS|AGENT)\s+$",
    re.I,
)
_RIDER = re.compile(r"^ATTACHED LIST OF SHIPPER[- ]SEALED CONTAINERS$", re.I)
_CARGO = re.compile(
    r"(?:^CONTAINER SEALED BY SHIPPER\b|"
    r"\bSTOWED, COUNTED AND SEALED BY SHIPPER$|"
    r"^SHIPPER['\u2019]S LOAD[,.] (?:COUNT & SEAL|STOW, TALLY AND SEAL)\b)",
    re.I,
)


def _adjacent(source: PaddleRegion, cell: PaddleRegion) -> bool:
    """Only direct right neighbours or a left-aligned single-line wrap.

    Bound the gap and indentation by the smaller text height. A second
    plausible continuation, even an unrelated token, makes the join unsafe.
    """
    x, y, right, bottom = source.box
    u, v, _, end = cell.box
    line = min(bottom - y, end - v)
    if 0 <= u - right <= line:
        return min(bottom, end) - max(y, v) >= line / 2
    return 0 <= v - bottom <= line and abs(u - x) <= line


def _attributions(page: PaddlePage, known: set[str]) -> Iterator[tuple[str, str | None]]:
    """Read an explicit party tied locally to each exact seal token.

    None denotes an ambiguous initial. Short 'Shipper 00123' forms require a
    role immediately before this ID on the same line. Never propagate a role
    to the next seal, including another seal of the same container.
    """
    for cell in page.regions:
        text = cell.text
        if not text:
            continue
        for token in _TOKEN.finditer(text):
            number = token[0]
            if number not in known:
                continue
            prefix = text[: token.start()]
            if match := _CAPTION.search(prefix) or _ROW_ROLE.search(prefix):
                yield number, _SEAL_PARTY.get((match["party"] or "").upper())
        if not (caption := _CAPTION.search(text)):
            continue
        adjacent = [r for r in page.regions if r.text.strip() and _adjacent(cell, r)]
        if (
            len(adjacent) == 1
            and (value := _TOKEN.match(adjacent[0].text.lstrip()))
            and value[0] in known
        ):
            yield value[0], _SEAL_PARTY.get((caption["party"] or "").upper())


def _declared_shipper(page: PaddlePage, containers: Sequence[Record]) -> bool:
    """Check affirmative synthetic cargo claims, never conditional legal terms.

    The manifest title is scoped to the listed equipment on this page. A
    customs seal in addition to an explicit shipper seal is consistent.
    """
    rider = cargo = False
    for cell in page.regions:
        text = cell.text.strip()
        rider |= _RIDER.fullmatch(text) is not None
        cargo |= _CARGO.search(text) is not None
    if not rider and not cargo:
        return False
    scope = containers
    if not cargo:
        tokens = {m[0] for r in page.regions for m in _TOKEN.finditer(r.text)}
        scope = [
            c
            for c in containers
            if c["equipmentIdentifier"] in tokens
            or any(s["sealNumber"] in tokens for s in c.get("seals") or ())
        ]
    return not scope or any(
        not any(s.get("sealingParty") == "SHIPPER" for s in c.get("seals") or ()) for c in scope
    )


def seal_issues(target: Record, pages: Sequence[Record]) -> tuple[str, ...]:
    """Return stable veto codes, with no OCR text, for a validated R35 record.

    Exclude a matched seed if either arm has a veto. Missing party evidence is
    distinct from a contradictory assertion. An empty tuple only clears this
    check. Identity survival and clipping are separate upstream requirements.
    """
    frames = pages_from_record({"pages": pages})
    validate(frames)
    containers = target.get("containerInformation") or ()
    claims: dict[str, str | None] = {}
    reused: set[str] = set()
    issues: set[str] = set()
    for container in containers:
        for seal in container.get("seals") or ():
            number, party = seal["sealNumber"], seal.get("sealingParty")
            if not isinstance(number, str) or not number.strip():
                raise ValueError("Invalid seal number")
            if party is not None and party not in _SEAL_PARTY.values():
                raise ValueError("Unrecognized R35 sealing party")
            if number in claims and (party or claims[number]):
                issues.add("seal_reused_number")
                reused.add(number)
            claims[number] = party
    known = set(claims) - reused
    found: dict[str, set[str | None]] = defaultdict(set)
    for page in frames:
        if _declared_shipper(page, containers):
            issues.add("seal_shipper_declaration")
        if known:
            for number, party in _attributions(page, known):
                found[number].add(party)
    for number in known:
        party = claims[number]
        owners = found[number]
        if owners - {None, party}:
            issues.add("seal_party_conflict")
        elif party and party not in owners:
            issues.add("seal_party_initial" if None in owners else "seal_party_unverified")
    return tuple(sorted(issues))
