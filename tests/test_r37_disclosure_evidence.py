"""Release terms must agree with the document even when OCR misses the clause."""

from __future__ import annotations

from typing import Any

import pytest
from test_jinja_template_engine import _sample_clean_bp

from document_ocr.synthesis.direct_layout.engines.physical_effects import (
    clip_concise_legal_paragraphs,
)
from document_ocr.synthesis.direct_layout.html_realizer import (
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.open_vocab_entities import _PARTICULARS_TAILS
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from scripts.r37_disclosure_evidence import disclosure_issues

_WAYBILL = {"documentType": "SEA_WAYBILL"}
_CLAIM = "One of the Bills of Lading must be surrendered duly endorsed."


def _pages(*lines: str) -> list[dict[str, Any]]:
    return [
        {
            "index": 0,
            "width": 600,
            "height": 800,
            "regions": [
                {"index": i, "text": text, "box": [0, i * 10, 300, i * 10 + 9]}
                for i, text in enumerate(lines)
            ],
        }
    ]


@pytest.mark.parametrize(
    ("kind", "number", "blocked"),
    [
        ("SEA_WAYBILL", None, True),
        ("SEA_WAYBILL", 0, True),
        ("MULTIMODAL_TRANSPORT_DOCUMENT", 0, True),
        ("BILL_OF_LADING", 0, True),
        ("BILL_OF_LADING", 1, False),
        ("BILL_OF_LADING", None, False),
    ],
)
def test_native_and_source_checked_separately(kind: str, number: int | None, blocked: bool) -> None:
    target = {"documentType": kind, "numberOfOriginals": number}
    expected = ("original_surrender_required",) if blocked else ()
    markup = "<b>Bills of Lading</b><br>must&nbsp;be surrendered."
    assert disclosure_issues(target, _pages("Title"), markup) == expected
    split = _pages("BILLS OF LADING MUST", "be surrendered", _CLAIM)
    assert disclosure_issues(target, split, "<body>Title</body>") == expected


def test_prior_reference_cannot_silently_change_service_mode() -> None:
    target: dict[str, Any] = {"documentType": "BILL_OF_LADING", "numberOfOriginals": 2}
    markup = "<p>NON-CONTAINERIZED BREAKBULK (REF: MSCU1234566)</p>"
    clean = "<b>Terms for carriage of breakbulk consignments</b>"
    conflict = ("breakbulk_reference_conflict",)
    assert disclosure_issues(target, _pages(_CLAIM), markup) == conflict
    assert (
        disclosure_issues(target, _pages("NON-CONTAINERIZED", "BREAKBULK (REF: ABC)"), clean)
        == conflict
    )
    assert disclosure_issues(target, _pages("PREVIOUS BOOKING REF: ABC"), clean) == ()
    target["serviceMode"] = {"loadMode": "LESS_THAN_CONTAINER_LOAD"}
    assert disclosure_issues(target, _pages("Title"), markup) == conflict
    target["serviceMode"] = {"loadMode": "BREAKBULK"}
    assert disclosure_issues(target, _pages("Title"), markup) == ()


def test_separate_waivers_and_conditional_terms_from_direct_mandates() -> None:
    text = (
        "No physical document surrender is required. Delivery without surrender of an original. "
        "Where issued as a negotiable Bill of Lading, one original properly endorsed must be "
        "surrendered. Surrender of hard-copy documents is waived."
    )
    markup = f"<head><style>{_CLAIM}</style></head><body>{text}<script>{_CLAIM}</script></body>"
    assert disclosure_issues(_WAYBILL, _pages(text), markup) == ()
    for requirement in (
        "Delivery shall be made against surrender of one properly endorsed original.",
        "Surrender of one duly endorsed original is required for cargo release.",
        "Delivery upon surrender of one duly endorsed original.",
    ):
        assert disclosure_issues(_WAYBILL, _pages(text), requirement) == (
            "original_surrender_required",
        )


def test_signed_document_and_originals_are_distinct() -> None:
    html = "IN WITNESS WHEREOF the Carrier has signed this Bill of Lading."
    assert disclosure_issues(_WAYBILL, _pages(_CLAIM), html) == (
        "original_surrender_required",
        "waybill_signed_as_bill_of_lading",
    )
    express = {"documentType": "BILL_OF_LADING", "numberOfOriginals": 0}
    assert disclosure_issues(express, _pages("Title"), html) == ()


def test_fail_closed_on_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="page frames"):
        disclosure_issues(_WAYBILL, [], "body")
    for markup in (" ", "<style>only CSS</style>", "<body>foo<script>"):
        with pytest.raises(ValueError, match="source"):
            disclosure_issues(_WAYBILL, _pages("Title"), markup)


def test_upper_notice_does_not_invent_sentence_endings() -> None:
    receipt = "Received from Shipper in apparent good order."
    clause = "The Carrier agrees to " + "carry the Goods " * 10 + "subject to the contract."
    assert clip_concise_legal_paragraphs([clause], max_chars=120) == []
    assert clip_concise_legal_paragraphs([receipt + " " + clause], max_chars=120) == [receipt]
    assert clip_concise_legal_paragraphs([receipt, clause], max_chars=120) == [receipt]
    assert clip_concise_legal_paragraphs([clause], max_chars=len(clause)) == [clause]


def test_particulars_never_assert_original_release() -> None:
    for tail in _PARTICULARS_TAILS:
        assert "surrender" not in tail.lower()
        assert "bill of lading" not in tail.lower()


def test_jinja_short_and_long_waybill_clauses() -> None:
    bank = load_carrier_phrase_bank()
    blueprint = _sample_clean_bp()
    _, scenario, _ = sample_r35_document_spec(seed=77000, phrase_bank=bank)
    target = scenario["target"]
    target.update(documentType="SEA_WAYBILL", numberOfOriginals=0, negotiability="non_negotiable")
    options = scenario["render_options"]
    options.update(
        structural_engine="jinja_pool", jinja_template_id="f102_for_top_right_open_r2_foote"
    )
    for seed in range(24):
        options["c0_short_non_roro"] = bool(seed % 2)
        markup, _ = compile_flow_document_to_html(
            blueprint, [], scenario, seed=seed, phrase_bank=bank
        )
        assert disclosure_issues(target, _pages("Title"), markup) == ()
