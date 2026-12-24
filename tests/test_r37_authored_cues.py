"""Preserve a discriminating cue for the locked R35 policy before OCR."""

from __future__ import annotations

import random
import re
from typing import Any

import pytest
from test_html_realizer import _sample_blueprint, _sample_r35_scenario

from document_ocr.synthesis.direct_layout import html_realizer as renderer


def test_multimodal_is_not_a_bill_offering_combined_transport() -> None:
    for titles in (renderer._LONG_DOCUMENT_TITLES, renderer._SHORT_DOCUMENT_TITLES):
        banners = titles["MULTIMODAL_TRANSPORT_DOCUMENT"]
        assert all(re.fullmatch("MULTI-?MODAL TRANSPORT DOCUMENT", t, re.I) for t in banners)
        assert not set(banners) & set(titles["BILL_OF_LADING"])
        assert "COMBINED TRANSPORT BILL OF LADING" in titles["BILL_OF_LADING"]


@pytest.mark.parametrize(
    ("country", "prefix", "role"),
    [
        ("EGYPT", "IMPORTER", "consignee"),
        ("TURKEY", "EXPORTER", "shipper"),
        ("UNITED ARAB EMIRATES", "IMPORTER", "notifyParties"),
    ],
)
def test_role_prefix_does_not_change_identifier_type(country: str, prefix: str, role: str) -> None:
    labels: dict[str, str] = {}
    for kind in (
        "TAX_IDENTIFICATION_NUMBER",
        "VALUE_ADDED_TAX_NUMBER",
        "NATIONAL_IDENTITY_NUMBER",
        "COMMERCIAL_REGISTRATION_NUMBER",
        "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
    ):
        captions = {
            renderer._format_party_id_line(
                {"identifierType": kind, "value": "123456789"},
                country,
                prefix,
                random.Random(i),
                role_key=role,
            ).partition(":")[0]
            for i in range(128)
        }
        assert len(captions) >= 2 and not captions.intersection(labels)
        assert f"{prefix} NUMBER" not in captions or kind == "IMPORTER_EXPORTER_REGISTRATION_NUMBER"
        assert (
            not ({"IMPORTER ID", "EXPORTER ID"} & captions)
            or kind == "IMPORTER_EXPORTER_REGISTRATION_NUMBER"
        )
        for c in captions:
            labels[c] = kind


def test_reference_does_not_declare_a_load_mode() -> None:
    bp = _sample_blueprint()
    scenario: dict[str, Any] = _sample_r35_scenario(marks=["RESIN"])
    del scenario["target"]["containerInformation"]
    scenario["target"].pop("serviceMode")
    scenario["render_options"].update(
        c0_iso_ref_distractor="MSCU1234566", structural_engine="flow_boxed_liner"
    )
    seen = False
    for i in range(24):
        html, _ = renderer.compile_flow_document_to_html(bp, [], scenario, seed=i)
        assert "NON-CONTAINERIZED BREAKBULK" not in html
        if "PREVIOUS BOOKING REF: MSCU1234566" in html:
            seen = True
            break
    assert seen
