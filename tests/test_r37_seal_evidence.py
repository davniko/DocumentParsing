"""Sealing parties must be grounded per exact seal, including repeated riders."""

from __future__ import annotations

import html
import random
import re
from typing import Any

import pytest

from document_ocr.synthesis.direct_layout.html_realizer import (
    _format_seal_html,
    _format_second_seal_subline,
)
from document_ocr.synthesis.direct_layout.seal_ownership import neutral_seal_text
from scripts.r37_seal_evidence import seal_issues

type Record = dict[str, Any]

_NUMBER = "AA-00017"
_TITLE = "ATTACHED LIST OF SHIPPER-SEALED CONTAINERS"


def _seal(party: str | None, number: str = _NUMBER) -> Record:
    return {"sealNumber": number, "sealingParty": party}


def _target(*seals: Record) -> Record:
    return {"containerInformation": [{"equipmentIdentifier": "TSTU0000001", "seals": seals}]}


def _page(*lines: str, index: int = 0) -> Record:
    return {
        "index": index,
        "width": 500,
        "height": 500,
        "regions": [
            {"index": i, "text": line, "box": [10, 15 * i, 150, 15 * i + 10]}
            for i, line in enumerate(lines)
        ],
    }


@pytest.mark.parametrize(
    "party",
    [None, "SHIPPER", "CARRIER", "TERMINAL_OR_AGENT", "CUSTOMS", "INSPECTION_AGENCY"],
)
def test_realized_ownership_is_recoverable_without_ambiguous_initials(party: str | None) -> None:
    seal = _seal(party)
    for seed in range(120):
        for renderer in (_format_seal_html, _format_second_seal_subline):
            printed = renderer(seal, random.Random(seed))
            assert _NUMBER in printed and not re.search("[ACS]/Seal", printed)
            lines = [html.unescape(re.sub("<[^>]+>", "", s)) for s in printed.split("<br/>")]
            assert not seal_issues(_target(seal), [_page(*lines)])


@pytest.mark.parametrize("role", ["A", "S", "C"])
def test_initial_does_not_assign_a_party_or_borrow_another_rows_role(role: str) -> None:
    owner = "CARRIER" if role == "C" else "SHIPPER"
    page = _page(f"{role}/Seal No: {_NUMBER}", f"{owner} SEAL: 0071")
    assert seal_issues(_target(_seal(owner), _seal(owner, "0071")), [page]) == (
        "seal_party_initial",
    )
    assert not seal_issues(_target(_seal(None), _seal(owner, "0071")), [page])


def test_repeated_or_mixed_seals_do_not_transfer_ownership() -> None:
    two = _target(_seal("SHIPPER"), _seal(None, "0199"))
    assert not seal_issues(two, [_page(f"SHIPPER'S SEAL: {_NUMBER} / SEAL: 0199")])
    assert seal_issues(two, [_page(f"SHIPPER'S SEAL: {_NUMBER} / LINE SEAL: 0199")]) == (
        "seal_party_conflict",
    )
    assert seal_issues(two, [_page(f"SHIPPER {_NUMBER}", f"Agent Seal: {_NUMBER}")]) == (
        "seal_party_conflict",
    )
    assert seal_issues(_target(_seal("SHIPPER"), _seal(None)), [_page(f"SHIPPER {_NUMBER}")]) == (
        "seal_reused_number",
    )


@pytest.mark.parametrize(
    "value", ["00017", "AA-000170", "XAA-00017", "AA-00017-X", "AA00017", "AA-17"]
)
def test_exact_surface_is_required(value: str) -> None:
    assert seal_issues(_target(_seal("CARRIER")), [_page(f"LINE SEAL: {value}")]) == (
        "seal_party_unverified",
    )


def test_owner_can_be_on_a_single_wrapped_line_but_not_in_another_column_or_page() -> None:
    target = _target(_seal("INSPECTION_AGENCY"))
    caption = "VETERINARY SEAL NO."
    assert not seal_issues(target, [_page(caption, _NUMBER)])
    same = _page(caption, _NUMBER)
    same["regions"][1]["box"] = [152, 0, 245, 10]
    assert not seal_issues(target, [same])
    other = _page(caption, _NUMBER)
    other["regions"][1]["box"] = [300, 15, 450, 25]
    distant = _page(caption, _NUMBER)
    distant["regions"][1]["box"] = [10, 30, 150, 40]
    ambiguous = _page(caption, _NUMBER, "002")
    ambiguous["regions"][2]["box"] = [152, 0, 245, 10]
    for pages in (
        [other],
        [distant],
        [ambiguous],
        [_page(caption), _page(_NUMBER, index=1)],
        [_page("VETERINARY", f"SEAL: {_NUMBER}")],
    ):
        assert seal_issues(target, pages) == ("seal_party_unverified",)


@pytest.mark.parametrize(
    "claim",
    [
        _TITLE,
        "CONTAINER SEALED BY SHIPPER. CARRIER HAS NO KNOWLEDGE OF CONTENTS.",
        "SHIPPER'S LOAD, STOW, TALLY AND SEAL. ALL MARKS FURNISHED BY MERCHANT.",
        "SHIPPER'S LOAD, COUNT & SEAL",
        "STOWED, COUNTED AND SEALED BY SHIPPER",
    ],
)
def test_independent_claims_do_not_make_unattributed_seals_correct(claim: str) -> None:
    target = _target(_seal(None))
    assert seal_issues(target, [_page(claim, _NUMBER)]) == ("seal_shipper_declaration",)
    both = _target(_seal("SHIPPER"), _seal("CUSTOMS", "0002"))
    assert not seal_issues(both, [_page(claim, f"Shipper Seal: {_NUMBER}", "Customs 0002")])


def test_rider_scope_excludes_an_unrelated_page_and_conditional_terms() -> None:
    target = _target(_seal("SHIPPER"))
    target["containerInformation"].append(
        {"equipmentIdentifier": "TSTU0000002", "seals": [_seal(None, "0034")]}
    )
    first = _page("CARRIER ACCEPTS NO LIABILITY FOR SHIPPER-SEALED EQUIPMENT.", "0034")
    rider = _page(_TITLE, f"SHIPPER SEAL: {_NUMBER}", index=1)
    assert not seal_issues(target, [first, rider])
    assert seal_issues(target, [first, _page(_TITLE, f"SHIPPER {_NUMBER}", "0034", index=1)]) == (
        "seal_shipper_declaration",
    )


def test_phrase_bank_openings_are_neutral_and_do_not_erase_conditional_text() -> None:
    assert neutral_seal_text(_TITLE) == "ATTACHED LIST OF CONTAINERS"
    for opening in ("CONTAINER SEALED BY SHIPPER.", "SHIPPER'S LOAD, STOW, TALLY AND SEAL."):
        tail = " CARRIER HAS NO KNOWLEDGE OF CONTENTS."
        replacement = neutral_seal_text(opening + tail)
        assert opening not in replacement and replacement.endswith(tail)
    legal = "IF A CONTAINER IS SEALED BY SHIPPER, ALL SPECIAL TERMS APPLY."
    assert neutral_seal_text(legal) == legal


def test_malformed_frames_and_owner_input_fail() -> None:
    page = _page("Carrier AA-00017")
    page["regions"][0]["box"][2] = 501
    with pytest.raises(ValueError, match="outside page"):
        seal_issues(_target(_seal("CARRIER")), [page])
    with pytest.raises(ValueError, match="native order"):
        seal_issues({}, [_page("ignored", index=1)])
    with pytest.raises(ValueError, match="number"):
        seal_issues(_target(_seal(None, "")), [_page("EMPTY")])
    with pytest.raises(ValueError, match="party"):
        seal_issues(_target(_seal("AGENT")), [_page("Agent AA-00017")])
    with pytest.raises(ValueError, match="party"):
        _format_seal_html(_seal("AGENT"), random.Random(1))
