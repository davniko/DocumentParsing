"""Shipment arrangement must be explicitly selected, including on charge riders."""

from __future__ import annotations

import re
from copy import deepcopy

import pytest
from test_html_realizer import _sample_blueprint, _sample_r35_scenario

from document_ocr.label_schemas.bill_of_lading_r33 import FreightV7
from document_ocr.label_schemas.bill_of_lading_r35 import BillOfLadingR35DirectTarget
from document_ocr.labeling_agents.r35_validation_gold import (
    PROMPT_VERSION,
    build_adjudicator_system_prompt,
    build_pass1_system_prompt,
    build_pass2_system_prompt,
    build_r35_policy_prompt,
)
from document_ocr.synthesis.direct_layout.html_realizer import (
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_SLOT_NAMES,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroZoneBox


@pytest.mark.parametrize("engine", ["flow_boxed_liner", "jinja_pool"])
@pytest.mark.parametrize(
    ("term", "place"),
    [
        (None, None),
        (None, "IZMIR"),
        ("prepaid", None),
        ("collect", "IZMIR"),
        ("third_party", None),
        ("payable_elsewhere", "IZMIR"),
    ],
)
def test_freight_schedule_prints_only_selected_arrangement(
    engine: str, term: str | None, place: str | None
) -> None:
    blueprint = _sample_blueprint()
    rider = ContinuationPageBlueprint(
        blueprint_id="freight",
        source_document_id=blueprint.source_document_id,
        page_index=1,
        total_pages=2,
        label_source="generated_dit_flow",
        condition=ContinuationPageCondition(
            archetype="freight_schedule", page_index=1, total_pages=2
        ),
        slots={name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES},
    )
    scenario = _sample_r35_scenario()
    options = scenario["render_options"]
    target = scenario["target"]
    assert isinstance(target, dict) and isinstance(options, dict)
    options["structural_engine"] = engine
    # Equipment overflow would use this sheet as a container list instead.
    del target["containerInformation"]
    del target["freight"]
    if term or place:
        target["freight"] = FreightV7.model_validate(
            {"paymentArrangement": term, "paymentPlace": {"name": place} if place else None}
        ).model_dump(exclude_none=True)
    original = deepcopy(target)
    markup, metadata = compile_flow_document_to_html(
        blueprint, [rider], scenario, seed=109, phrase_bank=load_carrier_phrase_bank()
    )
    assert metadata["structural_engine"] == engine
    assert target == original
    # Empty Prepaid/Collect headings on the first page are not selected values.
    start = markup.index("<th>PAYMENT</th>")
    schedule = markup[start : markup.index("ALL CHARGES PAYABLE", start)]
    rows = re.findall(r"<tr>(.*?)</tr>", schedule, re.S)
    assert rows
    for row in rows:
        cells = re.findall(r"<td>(.*?)</td>", row, re.S)
        assert len(cells) == 4 and cells[0] and cells[1]
        assert cells[3] == (term.upper().replace("_", " ") if term else "")
    if place:
        assert f"<b>PAYABLE AT:</b> {place}." in schedule
    else:
        assert "PAYABLE AT:" not in schedule


def test_freight_gold_policy_agrees_with_r35_schema_in_every_pass() -> None:
    assert PROMPT_VERSION != "r35_real_val_gold_v4"
    policy = build_r35_policy_prompt()
    clause = policy.split("- **`freight`**", 1)[1].split("- **`numberOfOriginals`**", 1)[0]
    schema = BillOfLadingR35DirectTarget.model_json_schema()
    choices = schema["$defs"]["FreightV7"]["properties"]["paymentArrangement"]["anyOf"]
    expected = next(choice["enum"] for choice in choices if "enum" in choice)
    assert set(expected) == {"prepaid", "collect", "third_party", "payable_elsewhere"}
    for term in expected:
        assert f"`{term}`" in clause
    assert "charter-party" in clause
    assert "as arranged" in clause
    assert "DESTINATION" in clause
    for prompt in (
        build_pass1_system_prompt(),
        build_pass2_system_prompt(),
        build_adjudicator_system_prompt(),
    ):
        assert policy in prompt
        assert "as_arranged" not in prompt
