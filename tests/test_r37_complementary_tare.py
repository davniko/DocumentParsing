"""One immutable shipment can carry a second, complementary equipment list."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from test_html_realizer import _sample_blueprint, _sample_r35_scenario

from document_ocr.synthesis.direct_layout.html_realizer import compile_flow_document_to_html
from document_ocr.synthesis.generators import iso6346_check_digit


def _spec(engine: str, count: int) -> dict[str, Any]:
    scenario: dict[str, Any] = _sample_r35_scenario(marks=["RESIN"])
    containers = []
    tares = {}
    for i in range(count):
        prefix = f"ORSU{642190 + i}"
        key = prefix + iso6346_check_digit(prefix)
        containers.append(
            {
                "equipmentIdentifier": key,
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            }
        )
        tares[key] = 3700 + 10 * i
    if count:
        scenario["target"]["containerInformation"] = containers
    else:
        del scenario["target"]["containerInformation"]
    scenario["render_options"].update(structural_engine=engine, ctr_tare_by_id=tares)
    return scenario


@pytest.mark.parametrize(
    "engine",
    [
        "flow_boxed_liner",
        "jinja_pool",
        "open_boutique_bulk",
        "preprinted_form_overlay",
        "flowing_html_table",
    ],
)
def test_tare_is_associated_and_never_partially_listed(engine: str) -> None:
    bp = _sample_blueprint()
    scenario = _spec(engine, 7)
    before = deepcopy(scenario)
    treatment = deepcopy(scenario)
    treatment["render_options"]["complementary_tare"] = True
    statuses = set()
    for seed in range(12):
        html, meta = compile_flow_document_to_html(bp, [], treatment, seed=seed)
        assert meta["structural_engine"] == engine
        assert treatment["target"] == before["target"]
        info = meta.pop("complementary_tare")
        statuses.add(info["status"])
        ordinary, base = compile_flow_document_to_html(bp, [], scenario, seed=seed)
        assert "complementary_tare" not in base
        if info["status"] == "inline_tare_selected":
            assert (html, meta) == (ordinary, base)
        else:
            assert info["status"] == "authored"
            tares = before["render_options"]["ctr_tare_by_id"]
            assert len(info["rows"]) == len(tares) and dict(info["rows"]) == tares
            for key, kg in tares.items():
                assert html.count(f"{key} TARE: {kg} KG") == 1
            assert meta["total_pages"] == base["total_pages"] == 1
        if len(statuses) == 2:
            break
    assert statuses == {"authored", "inline_tare_selected"}
    assert scenario == before


@pytest.mark.parametrize(
    ("count", "repeat", "reason"),
    [(0, False, "not_multi"), (1, False, "not_multi"), (3, True, "repeat_selected")],
)
def test_existing_list_or_no_multi_preserves_the_draw(
    count: int, repeat: bool, reason: str
) -> None:
    bp = _sample_blueprint()
    scenario = _spec("flow_boxed_liner", count)
    scenario["render_options"]["same_page_ctr_repeat"] = repeat
    plain, base = compile_flow_document_to_html(bp, [], scenario, seed=777)
    scenario["render_options"]["complementary_tare"] = True
    html, meta = compile_flow_document_to_html(bp, [], scenario, seed=777)
    assert meta.pop("complementary_tare") == {"status": reason}
    assert (html, meta) == (plain, base)
    scenario["render_options"]["complementary_tare"] = "yes"
    with pytest.raises(ValueError, match="explicit positive"):
        compile_flow_document_to_html(bp, [], scenario, seed=777)
