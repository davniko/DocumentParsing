"""Verify service movement and freight payment placement on printed Jinja covers."""

from __future__ import annotations

import html
import re
from copy import deepcopy

import pytest
from test_jinja_template_engine import _sample_clean_bp

from document_ocr.synthesis.direct_layout.html_realizer import (
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec


def _text(markup: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).upper().split())


def _render(
    mode: dict[str, str] | None,
    *,
    placement: str = "footer",
    payment: str = "collect",
    cargo_only: bool = True,
) -> tuple[str, str]:
    bank = load_carrier_phrase_bank()
    _, scenario, _ = sample_r35_document_spec(seed=98001, phrase_bank=bank)
    target = scenario["target"]
    target["freight"] = {"paymentArrangement": payment}
    if mode is None:
        target.pop("serviceMode", None)
    else:
        target["serviceMode"] = mode
    scenario["render_options"].update(
        structural_engine="jinja_pool",
        jinja_template_id="f75_for_top_right_rule_r2_foote",
        sm_placement=placement,
        freight_cargo_only=cargo_only,
        freight_checkbox_mode=False,
        freight_payable_keyword_distractor="",
        cargo_freight_stamp=cargo_only,
    )
    expected = deepcopy(target)
    markup, meta = compile_flow_document_to_html(
        _sample_clean_bp(), [], scenario, seed=98002, phrase_bank=bank
    )
    assert target == expected
    assert meta["freight_cargo_only"] is cargo_only
    main, footer = markup.split("<body>")[1].split('<div class="f75-fr">')
    return _text(main), _text(footer)


@pytest.mark.parametrize(
    ("mode", "pattern"),
    [
        (
            {
                "loadMode": "LESS_THAN_CONTAINER_LOAD",
                "originHandover": "FREE_IN",
                "destinationHandover": "CONTAINER_FREIGHT_STATION",
            },
            r"LCL(?:[-/]LCL)? (?:FREE IN|FI)\s*[-/]\s*CFS",
        ),
        ({"loadMode": "FCL_TO_LCL"}, r"FCL[-/]LCL"),
        (
            {"originHandover": "PORT", "destinationHandover": "CONTAINER_YARD"},
            r"PORT\s*[-/]\s*CY",
        ),
    ],
)
@pytest.mark.parametrize("payment", ["collect", "prepaid"])
def test_footer_movement_survives_cargo_only_payment(
    mode: dict[str, str], pattern: str, payment: str
) -> None:
    main, footer = _render(mode, payment=payment)
    assert len(re.findall(pattern, footer)) == 1
    assert not re.search(pattern, main)
    assert f"FREIGHT {payment.upper()}" in main
    assert f"FREIGHT {payment.upper()}" not in footer


@pytest.mark.parametrize("placement", ["cargo", "upper"])
def test_no_extra_movement_in_payment_summary(placement: str) -> None:
    main, footer = _render({"loadMode": "FCL_TO_LCL"}, placement=placement)
    assert re.search(r"FCL[-/]LCL", main)
    assert not re.search(r"FCL[-/]LCL|FREIGHT COLLECT", footer)


def test_empty_summary_and_regular_payment_summary() -> None:
    main, footer = _render(None)
    assert "FREIGHT COLLECT" in main
    assert not re.search(r"FREIGHT COLLECT|MOVEMENT:|SERVICE TYPE:", footer)
    _, footer = _render({"loadMode": "FCL_TO_LCL"}, cargo_only=False)
    assert "FREIGHT COLLECT" in footer
    assert len(re.findall(r"FCL[-/]LCL", footer)) == 1
