"""Offline wording policy for the printed face of a maritime transport document.

The training observations are counts of conventions, never OCR strings sampled
from a donor. The writer composes a receipt and an execution block together.
Their short and long alternatives always serve the same purpose. Additional
authored clauses remain available except where they would introduce unsupported
release conditions or repeat the prompt's stock warranties.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from typing import NamedTuple

from .repro import derive_sub_rng
from .stationery import CarrierStationeryProfile


class _Face(NamedTuple):
    condition: bool
    carrier_receipt: bool
    witness: bool


# R34 real-train.jsonl, 600 covers. Strip non-alphanumerics from first-page
# OCR in reading order. Count joint presence of the three expressions below,
# stratifying on "sea waybill" because the old targets lack documentType.
# The independent replay and source digest are in the stationery fixes audit.
# In particular, drawing the three events independently loses the strong
# association between the form type and the execution block.
_FACE_COUNTS = {
    # "apparent good order and condition", "received by the carrier", "in witness"
    #                                                   other     sea waybill
    _Face(False, False, False): (35, 8),
    _Face(False, False, True): (68, 1),
    _Face(False, True, False): (6, 0),
    _Face(False, True, True): (26, 3),
    _Face(True, False, False): (90, 43),
    _Face(True, False, True): (175, 10),
    _Face(True, True, False): (10, 29),
    _Face(True, True, True): (72, 24),
}


def _receipt(face: _Face, rng: random.Random) -> tuple[str, str]:
    cargo = rng.choice(("The goods", "The packages or units", "The goods or containers"))
    detail = rng.choice(
        ("described herein", "listed on this document", "identified by the Shipper")
    )
    form = rng.choice(
        (
            "the terms and conditions herein",
            "the applicable terms of carriage",
            "the conditions of carriage and the applicable tariff",
        )
    )
    # First-page R34 train occurrence counts, conditional on one of the
    # conventional exception cues (otherwise stated / noted / indicated,
    # except as, as noted). These may overlap within a cover.
    exception = rng.choices(
        (
            "unless otherwise stated",
            "unless otherwise noted",
            "unless otherwise indicated",
            "except as stated herein",
            "except as noted herein",
        ),
        weights=(348, 157, 30, 43, 3),
        k=1,
    )[0]
    if face.carrier_receipt:
        action = "received by the Carrier"
    else:
        action = rng.choice(("received for carriage", "taken in charge", "accepted for carriage"))
    condition = " in apparent good order and condition" if face.condition else ""
    if rng.choice((True, False)):
        opening = f"{cargo} {detail} are {action}{condition}, {exception}."
    else:
        opening = f"{action.upper()}{condition}, {exception}, {cargo.lower()} {detail}."
    continuation = rng.choice(
        (
            f"Carriage to the agreed destination is subject to {form}.",
            f"The Merchant accepts {form} by taking delivery of this document.",
            f"Transport from the place of receipt to the place of delivery is subject to {form}.",
            f"The Carrier undertakes to deliver the goods in accordance with {form}.",
        )
    )
    short = f"{action[0].upper()}{action[1:]}{condition}, {exception}."
    return f"{opening} {continuation}", short


def _execution(face: _Face, swb: bool, rng: random.Random) -> tuple[str, str]:
    actor = rng.choice(("the Carrier", "the Carrier or its agent", "the undersigned"))
    instrument = "this Sea Waybill" if swb else "this document"
    if face.witness:
        lead = rng.choice(
            ("IN WITNESS WHEREOF", "In witness whereof", "In witness of the foregoing")
        )
        sign = rng.choice(("signed", "executed"))
        short = f"{lead}, {actor} has {sign} {instrument}."
        where = rng.choice(
            (
                "at the place and on the date shown",
                "on the date of issue",
                "on the date shown herein",
            )
        )
        opening = f"{short[:-1]} {where}."
    else:
        signer = "the Carrier's representative" if actor == "the undersigned" else actor
        short = rng.choice(
            (
                f"Issued for the Carrier at the place of issue shown on {instrument}.",
                f"Signed by {signer} on the date shown herein.",
                "Signed for the Carrier at the place and date of issue.",
                f"On behalf of the Carrier, {instrument} is issued as dated herein.",
                f"This {instrument.removeprefix('this ')} is signed by {signer}.",
            )
        )
        opening = short
    if swb:
        close = rng.choice(
            (
                "Delivery is made to the named Consignee upon satisfactory identification.",
                "The named Consignee must establish identity at destination.",
                "This non-negotiable waybill identifies the Consignee.",
            )
        )
    else:
        # Even a B/L can be issued without paper originals. Never assert a count,
        # paper release obligation or a shipment-specific release instruction.
        close = rng.choice(
            (
                "If several originals are issued, delivery against one voids the others.",
                "Any originals issued for the same shipment are of like tenor and date.",
                "Where more than one original is signed, all are of the same tenor and date.",
                "All originals, if issued, bear the same date and constitute a single contract.",
                "Delivery under one of several originals, if issued, renders the others void.",
                "The Merchant is bound by the terms and conditions incorporated herein.",
                "The conditions of carriage are available from the Carrier at the place of issue.",
            )
        )
    return f"{opening} {close}", short


# Apply to full *clauses*, never arbitrary substrings or cargo values. A legal
# pool selected for the form cannot know the shipment's actual measurements,
# release arrangements, documents of title or export restrictions.
_REPLACE = re.compile(
    r"\b(?:verified\s+gross|v\.?g\.?m|indemn\w*|warrant\w*|the\s+face\s+hereof|"
    r"originals?|surrender\w*|endors\w*|negotiable|to\s+order|or\s+order|holder|produce|present|release|"
    r"presentation|presented|production\s+of|document\s+of\s+title|"
    r"shipper\s+(?:certifies|represents|declares)|export\s+control\w*|sanctions?|"
    r"dangerous\s+goods|against\s+any\s+loss|in\s+witness|apparent\s+good\s+order)\b",
    re.IGNORECASE,
)

# Reuse only independently authored, already validated neutral clauses from
# the *synthetic bank*. No shipment identifier, statutory venue, document type
# or equipment-specific undertaking should be imported from another profile.
_NOT_PORTABLE = re.compile(
    r"\b(?:bills?\s+of\s+lading|b/l|waybill|law|court|jurisdiction|consignee|"
    r"claims?|rights?|liability|defen[cs]es|damage|agent|issuer|named|signature|"
    r"declares|agrees|customs|sub-?contract\w*|title|acting|above|below|reverse|liable|temperature|lien|shipper\s+shall|"
    r"references?|clause|article|stated\s+above|stated\s+below)\b|\d",
    re.IGNORECASE,
)

# Select a topic before selecting a sentence. Otherwise the bank's very many
# demurrage variants would simply replace one overrepresented subject with
# another. Keep the two forms of routing together to avoid conflicting notices.
_TOPICS = (
    ("equipment", re.compile(r"demurrage|detention|free time|redeliver", re.I)),
    ("routing", re.compile(r"deck|trans-?s?hip|substitut|deviation", re.I)),
    ("detail", re.compile(r"particulars|marks|contents|weight|quantit", re.I)),
    ("freight", re.compile(r"freight|tariff|charges", re.I)),
    ("contract", re.compile(r"conditions|contract of carriage", re.I)),
)


class ClauseInventory(NamedTuple):
    """Eligible, deduplicated synthetic support text in stable topic order."""

    topics: tuple[tuple[str, tuple[str, ...]], ...]
    particulars: tuple[str, ...]
    micro: tuple[str, ...]


def _topic(text: str) -> str | None:
    return next((name for name, rx in _TOPICS if rx.search(text)), None)


def build_clause_inventory(profiles: Iterable[CarrierStationeryProfile]) -> ClauseInventory:
    """Collect neutral support variants once per validated, synthetic source bank."""
    subjects: dict[str, set[str]] = {}
    particulars: set[str] = set()
    micro: set[str] = set()
    for profile in profiles:
        middle = profile.middle_particulars_clause
        for line in (
            *profile.cargo_footer_clauses,
            *profile.extra_cover_clauses,
            *profile.micro_legal_notices,
            *((middle,) if middle else ()),
        ):
            if _REPLACE.search(line) or _NOT_PORTABLE.search(line):
                continue
            topic = _topic(line)
            if topic is None:
                continue
            if line == middle:
                particulars.add(line)
            if line in profile.micro_legal_notices:
                micro.add(line)
            if len(line) <= 300:  # Tightest applicable full-prose limit (cargo footer).
                subjects.setdefault(topic, set()).add(line)
    return ClauseInventory(
        tuple((name, tuple(sorted(lines))) for name, lines in sorted(subjects.items())),
        tuple(sorted(particulars)),
        tuple(sorted(micro)),
    )


def _headings(captions: dict[str, str], rng: random.Random) -> None:
    for role in ("vessel_voyage", "vessel_only"):
        text = captions.get(role)
        if not text:
            continue
        # The old bank substituted an intended-vessel prompt for a combined
        # vessel/voyage field. Keep box numbers, case and trailing punctuation.
        if role == "vessel_voyage":
            replacement = rng.choice(("Vessel / Voyage", "Vessel & Voyage", "Ocean Vessel / Voy"))
        else:
            replacement = "Vessel"
        captions[role] = re.sub(
            r"\b(?:intended\s+vessel|vessel\s+name)(?:\s*[/&-]\s*voyage|\s+and\s+voyage)?\b",
            replacement.upper() if text.isupper() else replacement,
            text,
            flags=re.IGNORECASE,
        )


# Match complete assertions in prose slots only. A tariff clause mentioning both
# options, a date heading and a condition that starts on loading are different.
_FREIGHT_STATUS = re.compile(
    r"(?:OCEAN\s+)?FREIGHT(?:\s+IS)?\s*[:\-]?\s*(?:PRE[- ]?PAID|COLLECT)\s*[.!]?", re.I
)
_ON_BOARD = re.compile(
    r"(?P<subject>(?:the\s+)?goods\s+(?:are\s+)?)?"
    r"(?:received|shipped|loaded)\s+on\s*board\b(?!\s+date\b)"
    r"(?:\s+for\s+(?:carriage|shipment)\b)?",
    re.I,
)


def asserts_shipment_state(text: str) -> bool:
    """Identify payment or loading assertions that cannot belong to fixed form prose."""
    line = text.strip()
    return bool(_FREIGHT_STATUS.fullmatch(line) or _ON_BOARD.match(line))


def _printable(text: str) -> str:
    """Make a selected notice shipment-neutral without disturbing any other assignment."""
    line = text.strip()
    if _FREIGHT_STATUS.fullmatch(line):
        neutral = "Freight subject to the Carrier's tariff."
    elif match := _ON_BOARD.match(line):
        subject = match.group("subject") or ""
        receipt = "received for carriage" if subject else "Received for carriage"
        neutral = subject + receipt + line[match.end() :]
    else:
        return text
    return neutral.upper() if line.isupper() else neutral


def _eligible(text: str, swb: bool) -> bool:
    return not _REPLACE.search(text) and not (
        swb and re.search(r"\b(?:bills?\s+of\s+lading|b/l)\b", text, re.I)
    )


def _support(profile: CarrierStationeryProfile) -> dict[str, tuple[str, ...]]:
    middle = profile.middle_particulars_clause
    return {
        "middle": (middle,) if middle else (),
        "cover": profile.cover_legal_clauses[2:],
        "micro": profile.micro_legal_notices[2:],
        "extra": profile.extra_cover_clauses,
        "footer": profile.cargo_footer_clauses,
    }


def _revise_profile(
    profile: CarrierStationeryProfile,
    *,
    seed: int,
    inventory: ClauseInventory,
    usage: dict[str, Counter[str]],
) -> CarrierStationeryProfile:
    """Materialize one validated bank profile, independent of bank iteration order."""
    if not profile.profile_id.strip():
        raise ValueError("A stable profile ID is required for clause selection")
    if len(profile.cover_legal_clauses) < 2 or len(profile.micro_legal_notices) < 2:
        raise ValueError("Expected receipt and execution positions in both full and short pools")
    rng = derive_sub_rng(seed, "face_clause_policy", profile.profile_id)
    weights = [counts[int(profile.is_sea_waybill)] for counts in _FACE_COUNTS.values()]
    face = rng.choices(tuple(_FACE_COUNTS), weights=weights, k=1)[0]
    receipt, short_receipt = _receipt(face, rng)
    execution, short_execution = _execution(face, profile.is_sea_waybill, rng)
    # Reserve existing approved clauses first. Spread replacements over the
    # least represented subjects across the whole profile, without repeating
    # a sentence. Keep short notices and particulars in their respective pools.
    retained = {
        s
        for pool in _support(profile).values()
        for s in pool
        if _eligible(s, profile.is_sea_waybill)
    }
    used = retained.copy()
    counts = Counter(_topic(s) for s in used)

    printed: set[str] = set()

    def register(text: str) -> str:
        value = _printable(text)
        if value in printed:
            raise ValueError(f"{profile.profile_id}: duplicate after notice normalization")
        printed.add(value)
        return value

    def revise(text: str, field: str, pool: tuple[str, ...] | None = None) -> str:
        if text in retained:
            retained.remove(text)
            return register(text)
        seen = usage[field]
        if pool is None:
            available = [
                (name, lines)
                for name, lines in inventory.topics
                if any(line not in used for line in lines)
            ]
            if not available:
                raise ValueError(f"{profile.profile_id}: no eligible support clauses")
            # Sample topics before sentences, preferring still-unseen support.
            # Equipment dominates the bank and must not dominate every page.
            fresh = [
                (name, lines)
                for name, lines in available
                if any(line not in seen and line not in used for line in lines)
            ]
            relevant = fresh or available
            least = min(counts[name] for name, _ in relevant)
            pool = rng.choice([lines for name, lines in relevant if counts[name] == least])
        choices = [s for s in pool if s not in used]
        if not choices:
            raise ValueError(f"{profile.profile_id}: no distinct wording available for clause")
        least_usage = min(seen[s] for s in choices)
        selected = rng.choice([s for s in choices if seen[s] == least_usage])
        seen[selected] += 1
        used.add(selected)
        counts[_topic(selected)] += 1
        return register(selected)

    middle = profile.middle_particulars_clause
    if middle:
        middle = revise(middle, "middle", inventory.particulars)
    caps = dict(profile.role_captions)
    compact = dict(profile.short_role_captions) if profile.short_role_captions is not None else None
    headers = derive_sub_rng(seed, "face_vessel_headings", profile.profile_id)
    _headings(caps, headers)
    if compact is not None:
        _headings(compact, headers)
    columns = dict(profile.cargo_column_titles)
    # Units depend on what the Clerk actually prints, e.g. a bare value under
    # a shared unit heading. Never precommit a volume column to cubic metres.
    if "measurement" in columns:
        columns["measurement"] = re.sub(
            r"\s*\(CBM\)$", "", columns["measurement"], flags=re.IGNORECASE
        )
    return replace(
        profile,
        role_captions=caps,
        short_role_captions=compact,
        cargo_column_titles=columns,
        middle_particulars_clause=middle,
        cover_legal_clauses=(
            receipt,
            execution,
            *(revise(t, "cover") for t in profile.cover_legal_clauses[2:]),
        ),
        micro_legal_notices=(
            short_receipt,
            short_execution,
            *(revise(t, "micro", inventory.micro) for t in profile.micro_legal_notices[2:]),
        ),
        extra_cover_clauses=tuple(revise(t, "extra") for t in profile.extra_cover_clauses),
        cargo_footer_clauses=tuple(revise(t, "footer") for t in profile.cargo_footer_clauses),
    )


def revise_clause_bank(
    profiles: Iterable[CarrierStationeryProfile], *, seed: int
) -> dict[str, CarrierStationeryProfile]:
    """Allocate support fairly within each print role, once per validated bank.

    Reserve all existing usable wording before assigning replacements. Assign
    without replacement until that role exhausts the eligible inventory.
    The seeded traversal depends only on stable IDs, never source order.
    """
    sources: dict[str, CarrierStationeryProfile] = {}
    usage: dict[str, Counter[str]] = {}
    for profile in profiles:
        if profile.profile_id in sources:
            raise ValueError(f"Duplicate stationery ID {profile.profile_id}")
        sources[profile.profile_id] = profile
        for field, pool in _support(profile).items():
            usage.setdefault(field, Counter()).update(
                t for t in pool if _eligible(t, profile.is_sea_waybill)
            )
    if not sources:
        raise ValueError("Empty stationery source")
    inventory = build_clause_inventory(sources.values())
    order = sorted(sources)
    derive_sub_rng(seed, "clause_allocation").shuffle(order)
    return {
        pid: _revise_profile(sources[pid], seed=seed, inventory=inventory, usage=usage)
        for pid in order
    }
