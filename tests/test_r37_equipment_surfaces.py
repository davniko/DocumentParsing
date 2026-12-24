"""The R35 HTML equipment tokens must convey the sampled size and type."""

from __future__ import annotations

import html
import random
import re
from typing import Any

import pytest
from test_html_realizer import _sample_blueprint, _sample_r35_scenario

from document_ocr.synthesis.container_semantics import review_source_equipment_surface
from document_ocr.synthesis.direct_layout.html_realizer import (
    _SIZE_TYPE_WEIGHTED_SURFACES,
    _format_eq_size_prefix_token,
    _format_eq_size_type,
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)

STANDARD_20 = "TWENTY_FOOT_STANDARD_HEIGHT"
STANDARD_40 = "FORTY_FOOT_STANDARD_HEIGHT"
HIGH_40 = "FORTY_FOOT_HIGH_CUBE"


def _assert_equipment(token: str, size: str, kind: str) -> None:
    # A setpoint cannot substitute for a printed equipment category.
    decoded = review_source_equipment_surface(token, temperature_present=False)
    assert (decoded.size_category, decoded.type_category) == (size, kind), token


def test_weighted_iso_details_preserve_the_declared_equipment_family() -> None:
    checked = {}
    for (size, kind), weighted in _SIZE_TYPE_WEIGHTED_SURFACES.items():
        assert size and kind
        for token, weight in weighted:
            if re.fullmatch(r"(?:22|25|42|45|L5)(?:[A-Z]\d|KL)", token):
                _assert_equipment(token, size, kind)
                checked[token] = weight
    for code, expected in {
        "45R0": 0.04,
        "42R0": 0.08,
        "22R0": 0.08,
        "42P0": 0.10,
        "42P3": 0.15,
        "45H5": 0.15,
        "45H6": 0.30,
        "42H5": 0.15,
        "22H5": 0.15,
        "22KL": 0.10,
    }.items():
        assert checked[code] == expected
    high_insulated = dict(_SIZE_TYPE_WEIGHTED_SURFACES[HIGH_40, "INSULATED"])
    assert "40'HI" not in high_insulated


@pytest.mark.parametrize(
    ("size", "kind"),
    [
        *_SIZE_TYPE_WEIGHTED_SURFACES,
        (STANDARD_40, "PLATFORM_FIXED"),
        (STANDARD_20, "REFRIGERATED_AND_HEATED"),
        (STANDARD_40, "REFRIGERATED_AND_HEATED"),
        (HIGH_40, "REFRIGERATED_AND_HEATED"),
        ("TWENTY_FOOT_HIGH_CUBE", "REFRIGERATED"),
        ("FORTY_FIVE_FOOT_HIGH_CUBE", "REFRIGERATED"),
    ],
)
def test_compact_prefix_is_sufficient_without_an_additional_size_column(
    size: str, kind: str
) -> None:
    equipment = {"sizeCategory": size, "typeCategory": kind}
    tokens = {_format_eq_size_prefix_token(equipment, random.Random(i)) for i in range(64)}
    for token in tokens:
        _assert_equipment(token, size, kind)
    if kind == "REFRIGERATED" and size == HIGH_40:
        assert tokens == {"40RH", "40 RH", "40HR", "40 HR"}
    if kind == "REFRIGERATED" and size == STANDARD_40:
        assert tokens == {"40RE", "40 RE", "40RF", "40 RF"}


def test_equipment_surface_correction_preserves_subsequent_seeded_choices() -> None:
    actual, reference = random.Random(137), random.Random(137)
    for size, kind in _SIZE_TYPE_WEIGHTED_SURFACES:
        assert size and kind
        row = {"sizeCategory": size, "typeCategory": kind}
        _format_eq_size_type(row, actual)
        _format_eq_size_prefix_token(row, actual)
        reference.random()  # Weighted row declaration.
        if size in (STANDARD_20, STANDARD_40):
            reference.choice(range(3))  # Standard dry alias.
        reference.choice(range(2))  # Reefer or high-cube alias.
        if kind != "INSULATED" or size == HIGH_40:
            reference.random()  # Variable prefix spacing.
        assert actual.getstate() == reference.getstate(), row


@pytest.mark.parametrize(
    ("size", "kind"),
    [(HIGH_40, "REFRIGERATED"), (STANDARD_40, "REFRIGERATED"), (HIGH_40, "INSULATED")],
)
def test_html_equipment_prefix_belongs_to_the_correct_container(size: str, kind: str) -> None:
    scenario: dict[str, Any] = _sample_r35_scenario(marks=["TEXT"], other_pkg=False)
    row = scenario["target"]["containerInformation"][0]
    row.update(sizeCategory=size, typeCategory=kind)
    scenario["render_options"]["ctr_id_surface_style"] = "size_prefix"
    markup, _ = compile_flow_document_to_html(
        _sample_blueprint(overlapping=False, omit_header=False),
        [],
        scenario,
        seed=33001,
        phrase_bank=load_carrier_phrase_bank(),
    )
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).split())
    prefix = re.search(r"\b([A-Z0-9]{2} ?[A-Z][A-Z0-9])-" + row["equipmentIdentifier"], text)
    assert prefix
    _assert_equipment(prefix[1], size, kind)
