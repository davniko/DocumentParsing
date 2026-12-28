"""Regression cases for printed table ownership, quantities, receipts and measured fit."""

from __future__ import annotations

import random
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal

import pytest

from document_ocr.synthesis.flow_v8.clerk import _build_r35_freight_rows
from document_ocr.synthesis.flow_v8.physical_form import build_freight_table_plan_v2
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    _emit_table_header_row,
    align_rider_table_header,
    build_unified_table_column_plan,
    cargo_header_covers_plan,
    freight_grid_owner,
)
from document_ocr.synthesis.flow_v8.schema import TableColumnPlan
from document_ocr.synthesis.flow_v8.table_delivery import (
    FreightRow,
    cargo_titles_with_units,
    confirmed_header_units,
    freight_entry_lines,
    inline_unit_headings,
    plan_freight_layout,
)
from document_ocr.synthesis.vector_pdf.metrics import estimate_text_width_pt
from document_ocr.synthesis.vector_pdf.schema import (
    VectorPageSpec,
    VectorTextLine,
    validate_page_geometry,
)

_W, _H = 595.28, 841.89
_INK = (0.0, 0.0, 0.0)
_BORDERS = (True, True, True, True)


def test_freight_owner_is_the_same_in_proposal_and_filling() -> None:
    panel = RenderRegionSpec(
        "panel", "freight_charges", "freight_panel", (0.02, 0.66, 0.53, 0.696), _BORDERS
    )
    grid = RenderRegionSpec(
        "grid", "freight_charges", "freight_unspecified", (0.06, 0.696, 0.44, 0.82), _BORDERS
    )
    plan = build_freight_table_plan_v2(0.06, 0.44, [0.2, 0.4, 0.6, 0.8])
    for proposed in (None, plan):
        for regions in ((panel, grid), (grid, panel)):
            assert freight_grid_owner(regions, physical_contract=True, plan=proposed) == grid
    same_span = replace(panel, box=(0.06, 0.66, 0.44, 0.696))
    assert freight_grid_owner((same_span, grid), physical_contract=True, plan=plan) == grid
    assert freight_grid_owner((same_span,), physical_contract=True, plan=plan) is None
    assert freight_grid_owner((panel,), physical_contract=False, plan=plan) is None
    narrow = replace(grid, box=(0.06, 0.696, 0.33, 0.82))
    assert freight_grid_owner((narrow,), physical_contract=True) is None
    assert freight_grid_owner((narrow,), physical_contract=False) == narrow
    assert freight_grid_owner((narrow,), physical_contract=False, plan=plan) is None


def test_partial_rider_header_can_only_expand_into_unoccupied_space() -> None:
    plan = build_unified_table_column_plan("cargo", 0.05, 0.90, [0.22, 0.34, 0.74, 0.87])
    header = RenderRegionSpec(
        "H", "cargo_header", "table_header", (0.30, 0.12, 0.64, 0.15), _BORDERS
    )
    body = RenderRegionSpec("B", "cargo_canvas", "table_body", (0.05, 0.15, 0.90, 0.60), _BORDERS)
    rider = RenderPageBlueprint(
        "rider",
        "continuation_rider",
        "full_ruled",
        False,
        _W / _H,
        (0.05, 0.02, 0.95, 0.98),
        (header, body),
        (),
        plan,
        None,
    )
    assert not cargo_header_covers_plan(plan, header.box)
    widened = align_rider_table_header(rider, _W)
    assert widened.regions[0].box == (0.05, 0.12, 0.90, 0.15)
    assert cargo_header_covers_plan(plan, widened.regions[0].box)
    assert align_rider_table_header(widened, _W) is widened
    assert widened.regions[1] == body
    obstacle = replace(body, region_id="S", role="shipper", box=(0.05, 0.12, 0.30, 0.15))
    with pytest.raises(ValueError, match="occupied"):
        align_rider_table_header(replace(rider, regions=(header, body, obstacle)), _W)


def _titles(
    plan: TableColumnPlan, height: float, authored: dict[str, str]
) -> tuple[dict[str, str], list[VectorTextLine]]:
    lines: list[VectorTextLine] = []
    actual = _emit_table_header_row(
        lines,
        [],
        plan,
        0.1,
        0.1 + height / _H,
        _W,
        _H,
        "Helvetica-Bold",
        _INK,
        "thin",
        _INK,
        "table",
        title_overrides=authored,
        clip_x=(plan.owner_x1, plan.owner_x2),
    )
    return actual, lines


def test_thin_hm_column_and_short_rider_row_keep_real_text() -> None:
    plan = build_unified_table_column_plan("cargo", 0.035, 0.972, [0.2, 0.304, 0.322, 0.712, 0.867])
    assert cargo_header_covers_plan(plan, (0.035, 0.1, 0.972, 0.11))
    actual, lines = _titles(plan, 6.18, {"hm_flag": "HAZARDOUS GOODS"})
    assert actual["hm_flag"] == "HM"
    assert len(actual) == 6
    validate_page_geometry(
        VectorPageSpec(text_lines=tuple(lines)), check_horizontal_ink_bounds=True
    )


def test_optional_unit_preferences_belong_to_the_form_and_leave_global_rng_alone() -> None:
    forms = [f"carrier-{i}" for i in range(32)]
    state = random.getstate()
    first = {name: inline_unit_headings(name) for name in forms}
    assert first == {name: inline_unit_headings(name) for name in reversed(forms)}
    assert random.getstate() == state
    assert len(set(first.values())) > 1


@pytest.mark.parametrize(
    ("preferences", "weight", "volume", "combined"),
    [
        ((False, False), "", "", ""),
        ((True, False), " (MT)", "", " (MT)"),
        ((False, True), "", " (CBM)", " (CBM)"),
        ((True, True), " (MT)", " (CBM)", " (MT/CBM)"),
    ],
)
def test_optional_headings_respect_dimension_and_required_unit_precedence(
    preferences: tuple[bool, bool], weight: str, volume: str, combined: str
) -> None:
    for base, optional in (
        (
            {"gross_weight": "WT", "measurement": "VOL"},
            {"gross_weight": f"WT{weight}", "measurement": f"VOL{volume}"},
        ),
        ({"weight_and_measurement": "WT/VOL"}, {"weight_and_measurement": f"WT/VOL{combined}"}),
    ):
        args = (base, "metric_tonne", "cubic_metre")
        enriched = cargo_titles_with_units(*args, need_units=False, inline_preferences=preferences)
        assert enriched == optional
        required = cargo_titles_with_units(*args, need_units=True, inline_preferences=preferences)
        assert confirmed_header_units(required, *args[1:]) == ("metric_tonne", "cubic_metre")


def test_optional_combined_title_does_not_invent_or_replace_a_compatible_dimension() -> None:
    key = "weight_and_measurement"
    assert cargo_titles_with_units(
        {key: "WT/MEAS"}, "", "cubic_foot", need_units=False, inline_preferences=(True, True)
    ) == {key: "WT/MEAS (CFT)"}
    authored = {key: "WT/MEAS (CFT)"}
    assert (
        cargo_titles_with_units(
            authored, "pound", "cubic_foot", need_units=False, inline_preferences=(True, True)
        )
        == authored
    )


def test_combined_header_proves_each_dimension_separately() -> None:
    key = "weight_and_measurement"
    original = {key: "Gross Weight & Measurement (CBM)", "gross_weight": "Gross Weight (kg)"}
    assert confirmed_header_units({key: original[key]}, "metric_tonne", "cubic_metre") == (
        "",
        "cubic_metre",
    )
    fixed = cargo_titles_with_units(original, "metric_tonne", "cubic_metre", need_units=True)
    assert fixed[key] == "Gross Weight & Measurement (MT/CBM)"
    assert fixed["gross_weight"] == "Gross Weight (MT)"
    assert cargo_titles_with_units(fixed, "metric_tonne", "cubic_metre", need_units=True) == fixed
    plan = build_unified_table_column_plan("cargo", 0.05, 0.95, [0.73])
    titles, _ = _titles(plan, 24.0, fixed)
    assert confirmed_header_units(titles, "metric_tonne", "cubic_metre") == (
        "metric_tonne",
        "cubic_metre",
    )
    compact, _ = _titles(plan, 8.0, {key: "UNBREAKABLE" * 18 + " (MT/CBM)"})
    assert compact[key] == plan.columns[-1].title
    assert confirmed_header_units(compact, "metric_tonne", "cubic_metre") == ("", "")
    assert (
        cargo_titles_with_units(original, "kilogram", "cubic_metre", need_units=True)[
            "gross_weight"
        ]
        == "Gross Weight (kg)"
    )


def test_unsupported_header_units_never_license_numeric_cells() -> None:
    original = {"gross_weight": "Weight (KG)", "measurement": "Measurement (M3)"}
    assert confirmed_header_units(original, "pound", "cubic_foot") == ("", "")
    assert confirmed_header_units({}, "pound", "cubic_foot") == ("", "")
    assert confirmed_header_units({"gross_weight": "WEIGHT (KGS/LBS)"}, "kilogram", "") == ("", "")
    fixed = cargo_titles_with_units(original, "pound", "cubic_foot", need_units=False)
    assert fixed == {"gross_weight": "Weight (LBS)", "measurement": "Measurement (CFT)"}
    assert confirmed_header_units(fixed, "pound", "cubic_foot") == ("pound", "cubic_foot")


@pytest.mark.parametrize("side", ["collect", "prepaid"])
def test_noncontainer_measures_use_the_complete_visible_quantity(side: str) -> None:
    target = {
        "freight": {"paymentArrangement": side},
        "goodsItemDetails": [
            {
                "grossWeight": {"value": 12430, "unit": "kilogram"},
                "volume": {"value": 19.1, "unit": "cubic_metre"},
            },
            {
                "grossWeight": {"value": 20, "unit": "pound"},
                "volume": {"value": 200, "unit": "cubic_foot"},
            },
        ],
    }
    qty = {
        "MT": Decimal("12.43") + 20 * Decimal("0.00045359237"),
        "CBM": Decimal("19.1") + 200 * Decimal("0.3048") ** 3,
        "LUMP SUM": Decimal(1),
        "B/L": Decimal(1),
    }
    seen = set()
    for seed in range(50):
        rows = _build_r35_freight_rows(target, random.Random(seed))
        assert rows[-1].code == "TOT"
        assert rows[-1].cells()["basis_or_rate"] == ""
        assert rows[-1].amount == sum(r.amount for r in rows[:-1])
        for r in rows[:-1]:
            assert r.code != "SEAL"
            assert bool(r.collect) == (side == "collect") and bool(r.prepaid) == (side == "prepaid")
            seen.add(r.basis)
            rate = Decimal(r.rate.replace(",", ""))
            assert r.amount == (qty[r.basis] * rate).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
    assert seen == set(qty)


def test_missing_or_unusable_measurements_cannot_be_billed_as_one_unit() -> None:
    target = {
        "freight": {"paymentArrangement": "prepaid"},
        "goodsItemDetails": [{"volume": {"value": 1, "unit": "cubic_metre"}}, {}],
    }
    for seed in range(15):
        assert {r.basis for r in _build_r35_freight_rows(target, random.Random(seed))} == {
            "LUMP SUM",
            "B/L",
            "",
        }
    bad = {
        "freight": target["freight"],
        "goodsItemDetails": [{"volume": {"unit": "cubic_metre", "value": -1}}],
    }
    with pytest.raises(ValueError, match="quantity"):
        _build_r35_freight_rows(bad, random.Random(1))
    for arr in ("third_party", "payable_elsewhere", None):
        assert not _build_r35_freight_rows(
            {"freight": {"paymentArrangement": arr}}, random.Random(1)
        )


def _charges() -> list[FreightRow]:
    return _build_r35_freight_rows(
        {"freight": {"paymentArrangement": "collect"}, "containerInformation": [{}, {}]},
        random.Random(30),
    )


@pytest.mark.parametrize(
    "height,mode", [(125.0, "itemized"), (28.4, "grouped"), (22.0, "grouped"), (16.0, "total_only")]
)
def test_every_charge_is_accounted_for_at_the_actual_cell_size(height: float, mode: str) -> None:
    plan = build_freight_table_plan_v2(
        0.013, 0.802, [0.09, 0.22, 0.36, 0.48, 0.67], first_col_inset_rel=0.056, schema_variant=1
    )
    rows = _charges()
    layout = plan_freight_layout(
        plan,
        rows,
        page_width_pt=_W,
        page_height_pt=_H,
        height_pt=height,
        nominal_font_pt=8.5,
        entry_font="Helvetica",
        caption_font="Helvetica-Bold",
    )
    assert layout.disclosure == mode
    assert layout.rows[-1] == rows[-1]
    if mode != "total_only":
        assert sum(r.amount for r in layout.rows[:-1]) == rows[-1].amount
    assert layout.plan.columns[0].x_left == plan.owner_x1
    assert layout.plan.columns[-1].x_right == pytest.approx(plan.owner_x2)
    titles, header = _titles(
        layout.plan, layout.header_height_pt, {"charge_description": "Charge Description"}
    )
    assert set(titles) == {c.semantic_function for c in plan.columns}
    body = freight_entry_lines(
        layout,
        box=(0.013, 0.1, 0.802, 0.1 + height / _H),
        region_id="grid",
        page_width_pt=_W,
        page_height_pt=_H,
        entry_font="Helvetica",
        color_rgb=_INK,
    )
    expected = [
        r.cells()[c.semantic_function]
        for r in layout.rows
        for c in plan.columns
        if r.cells()[c.semantic_function]
    ]
    assert [line.text for line in body] == expected
    for line in body:
        assert line.font_size_pt is not None and line.explicit_tz_pct is not None
        assert line.font_size_pt == round(line.font_size_pt, 2)
        assert line.explicit_tz_pct == round(line.explicit_tz_pct, 1)
        advance = estimate_text_width_pt(line.text, line.font_family, line.font_size_pt)
        assert advance * line.explicit_tz_pct / 100 <= (line.x2 - line.x1) * _W + 1e-6
    assert "TOTAL FREIGHT & CHARGES" in expected
    assert all(0.1 < line.y1 < line.y2 <= 0.1 + height / _H for line in body)
    validate_page_geometry(
        VectorPageSpec(text_lines=tuple(header + body)), check_horizontal_ink_bounds=True
    )


def test_inconsistent_or_impossible_ledger_refused_before_rendering() -> None:
    def fit(plan: TableColumnPlan, rows: list[FreightRow]) -> None:
        plan_freight_layout(
            plan,
            rows,
            page_width_pt=_W,
            page_height_pt=_H,
            height_pt=90.0,
            nominal_font_pt=8.5,
            entry_font="Helvetica",
            caption_font="Helvetica-Bold",
        )

    rows = _charges()
    plan = build_freight_table_plan_v2(0.02, 0.90, [0.2, 0.4, 0.6, 0.8])
    with pytest.raises(ValueError, match="reconcile"):
        fit(plan, rows[:-1])
    with pytest.raises(ValueError, match="readable columns"):
        fit(build_freight_table_plan_v2(0.02, 0.10, [0.2, 0.4, 0.6, 0.8]), rows)


def test_reclaim_large_first_column_indent_before_abbreviating() -> None:
    plan = build_unified_table_column_plan(
        "cargo", 0.039, 0.953, [0.198, 0.329, 0.703, 0.827], first_col_inset_rel=0.146
    )
    authored = {"marks_and_container": "MARKS & NOS. / CONTAINER & SEAL NO."}
    titles, lines = _titles(plan, 9.1, authored)
    assert titles["marks_and_container"] == authored["marks_and_container"]
    assert lines[0].x1 < plan.owner_x1 + plan.first_col_inset_norm
    assert lines[0].x2 <= plan.columns[0].x_right


def test_exact_minimum_font_survives_pdf_quantization() -> None:
    plan = build_freight_table_plan_v2(0.04, 0.96, [0.30, 0.50, 0.65, 0.83])
    layout = plan_freight_layout(
        plan,
        _charges(),
        page_width_pt=_W,
        page_height_pt=_H,
        height_pt=45.0,
        nominal_font_pt=4.60,
        entry_font="Helvetica",
        caption_font="Helvetica-Bold",
    )
    lines = freight_entry_lines(
        layout,
        box=(0.04, 0.2, 0.96, 0.2 + 45.0 / _H),
        region_id="ledger",
        page_width_pt=_W,
        page_height_pt=_H,
        entry_font="Helvetica",
        color_rgb=_INK,
    )
    assert lines and all(line.font_size_pt == 4.60 for line in lines)


def test_receipt_side_cannot_leak_through_widths_or_header_height() -> None:
    plan = build_freight_table_plan_v2(0.03, 0.87, [0.08, 0.12, 0.25, 0.45, 0.49])
    layouts = []
    for side in ("prepaid", "collect", "payable_elsewhere", "third_party", None):
        target = {
            "freight": {"paymentArrangement": side},
            "containerInformation": [{}, {}, {}, {}, {}, {}, {}],
        }
        stream = random.Random(44)
        rows = _build_r35_freight_rows(target, stream)
        reserve = () if rows else _build_r35_freight_rows(target, stream, reserve_only=True)
        layout = plan_freight_layout(
            plan,
            rows,
            reservation=reserve,
            page_width_pt=_W,
            page_height_pt=_H,
            height_pt=32,
            nominal_font_pt=8.5,
            entry_font="Helvetica",
            caption_font="Helvetica-Bold",
        )
        layouts.append((layout.plan, layout.header_height_pt))
        if side in ("prepaid", "collect"):
            assert layout.rows and all(row.cells()[side] for row in layout.rows)
        else:
            assert not layout.rows
            assert layout.disclosure == "settlement_not_disclosed"
            with pytest.raises(ValueError, match="two-sided"):
                plan_freight_layout(
                    plan,
                    reserve,
                    page_width_pt=_W,
                    page_height_pt=_H,
                    height_pt=32,
                    nominal_font_pt=8.5,
                    entry_font="Helvetica",
                    caption_font="Helvetica-Bold",
                )
    assert all(layout == layouts[0] for layout in layouts)
