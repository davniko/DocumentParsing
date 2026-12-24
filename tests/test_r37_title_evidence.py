"""A competing cover banner must not certify a synthetic multimodal claim."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.r37_title_evidence import title_issues

type Record = dict[str, Any]

_TARGET = {"documentType": "MULTIMODAL_TRANSPORT_DOCUMENT"}
_CUE = "MULTIMODAL TRANSPORT DOCUMENT"
_OTHER = "MULTIMODAL BILL OF LADING"
_VETO = ("title_multimodal_alternate",)


def _cover(*blocks: list[str]) -> Record:
    return {
        "index": 0,
        "archetype": "cover",
        "verified": True,
        "lines": [
            {
                "text": text,
                "parent": parent,
                "node": parent + len(blocks),
                "visible_box": [0, i, 100, i + 1],
            }
            for parent, lines in enumerate(blocks)
            for i, text in enumerate(lines)
        ],
    }


@pytest.mark.parametrize(
    "title",
    [
        [_OTHER],
        ["MULTIMODAL", "BILL OF", "LADING"],
        ["Multi-modal Transport", "BILL OF LADING"],
        ["Multi-", "modal Bill of Lading"],
        ["Combined Transport", "Document"],
    ],
)
def test_standalone_alternate_banner_is_insufficient(title: list[str]) -> None:
    cover = _cover(title)
    assert title_issues(_TARGET, [cover]) == _VETO
    for i, line in enumerate(cover["lines"]):
        line["node"] += i
    assert title_issues(_TARGET, [cover]) == _VETO
    for kind in (None, "BILL_OF_LADING", "SEA_WAYBILL", "MASTER_BILL_OF_LADING"):
        assert not title_issues({"documentType": kind}, [cover])
    assert not title_issues({}, [cover])


@pytest.mark.parametrize(
    "title",
    [
        [_CUE],
        ["MULTIMODAL", "TRANSPORT", "DOCUMENT"],
        [" multi-", "modal transport    document "],
        ["Multi-modal transport", "document"],
    ],
)
def test_affirmative_banner_clears_veto_even_when_decorated(title: list[str]) -> None:
    cover = _cover([_OTHER], title)
    assert not title_issues(_TARGET, [cover])
    cover["lines"].append(dict(cover["lines"][-1], text="ORIGINAL", node=77))
    assert not title_issues(_TARGET, [cover])


def test_only_printed_cover_evidence_can_resolve_the_alternate() -> None:
    other = _cover([_OTHER], ["MULTIMODAL"], ["TRANSPORT DOCUMENT"])
    back = dict(_cover([_CUE]), index=1, archetype="terms")
    assert title_issues(_TARGET, [other, back]) == _VETO
    hidden = _cover([_OTHER], [_CUE])
    hidden["lines"][-1]["visible_box"] = None
    assert title_issues(_TARGET, [hidden]) == _VETO
    assert title_issues(_TARGET, [_cover([_OTHER], [_CUE + " NO. 1001"])]) == _VETO


def test_references_and_legal_prose_do_not_trigger_the_check() -> None:
    assert not title_issues(_TARGET, [_cover(["FOR THE", _OTHER, "REFER TO THE TERMS."])])
    assert not title_issues(_TARGET, [_cover([_OTHER + " NO."])])
    assert not title_issues(_TARGET, [_cover(["MULTIMODAL"], ["BILL OF LADING"])])
    assert not title_issues(_TARGET, [_cover(["COMBINED TRANSPORT BILL OF LADING"])])


def test_bad_provenance_never_clears_a_multimodal_claim() -> None:
    with pytest.raises(ValueError, match="document type"):
        title_issues({"documentType": "UNKNOWN"}, [_cover([_CUE])])
    with pytest.raises(ValueError, match="Missing"):
        title_issues(_TARGET, [])
    with pytest.raises(ValueError, match="Missing"):
        title_issues(_TARGET, [dict(_cover([_CUE]), index=1)])
    with pytest.raises(ValueError, match="Empty"):
        title_issues(_TARGET, [_cover()])
    assert title_issues(_TARGET, [dict(_cover([_CUE]), verified=False)]) == (
        "title_cover_unverified",
    )
