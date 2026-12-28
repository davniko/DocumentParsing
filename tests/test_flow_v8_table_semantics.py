"""Regression cases for Stage A/B table roles and physical realization."""

from __future__ import annotations

import random
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal
from types import SimpleNamespace

import pytest

from document_ocr.synthesis.flow_v8.clerk import (
    _build_r35_freight_rows,
    _CargoLineItem,
    _pack_cargo_items_into_canvas,
)
from document_ocr.synthesis.flow_v8.clerk_v2.synthetic_adapter import (
    build_synthetic_blank_from_packet,
)
from document_ocr.synthesis.flow_v8.packets import (
    MultiPagePacketBlueprint,
    carrier_identity_from_r35_scenario,
)
from document_ocr.synthesis.flow_v8.physical_form import build_freight_table_plan_v2
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    _emit_table_header_row,
    build_unified_table_column_plan,
    cargo_header_covers_plan,
)
from document_ocr.synthesis.flow_v8.table_delivery import (
    fit_cargo_columns,
    freight_entry_lines,
    plan_freight_layout,
)
from document_ocr.synthesis.flow_v8.table_semantics import (
    fit_table_order_prior,
    parse_heading_order,
)
from document_ocr.synthesis.vector_pdf.schema import VectorPageSpec, validate_page_geometry

_W, _H = 595.28, 841.89
_INK = (0.0, 0.0, 0.0)
_HM = ("marks_and_container", "packages", "hm_flag", "description", "gross_weight", "measurement")
_TARE = (
    "marks_and_container",
    "packages",
    "description",
    "gross_weight",
    "tare_weight",
    "measurement",
)
_CHARGE = (
    "charge_code",
    "charge_description",
    "rated_quantity",
    "basis",
    "rate",
    "prepaid",
    "collect",
)
_GAPS = (0.2, 0.304, 0.3155, 0.712, 0.867)
_RULES = (True, False, True, True, False)
_BODY = RenderRegionSpec(
    "body", "cargo_canvas", "cargo_table", (0.035, 0.2, 0.972, 0.65), (True,) * 4
)
_HEADER = RenderRegionSpec(
    "head", "cargo_header", "table_header", (0.035, 0.16, 0.972, 0.2), (True,) * 4
)
_FREIGHT = RenderRegionSpec(
    "grid", "freight_charges", "freight_table", (0.035, 0.65, 0.972, 0.82), (True,) * 4
)


def _track(order, cuts):
    return SimpleNamespace(
        name="cargo",
        semantic_order=order,
        corroborated_count=len(order),
        supported_count=len(order),
        attr_groups_agreed=True,
        owner_x1=0.0,
        owner_x2=1.0,
        proposal_x_starts=(0.01, *cuts),
    )


def _cover(group, track, *, split="train", stage="F"):
    return SimpleNamespace(
        assigned_split=split,
        staged_role=stage,
        isolation_group_id=group,
        cargo_table=track,
        freight_table=SimpleNamespace(semantic_order=None, corroborated_count=None),
    )


def _roles(plan):
    return tuple(c.semantic_function for c in plan.columns)


def test_grouped_heading_roles_are_conditional_on_the_evidence():
    assert (
        parse_heading_order(
            "cargo",
            [
                "MARKS & NOS.",
                "Quantity for customs declaration only",
                "HM",
                "Description of goods",
                "Gross weight (kg)",
                "Measurement",
            ],
        )
        == _HM
    )
    assert (
        parse_heading_order(
            "cargo",
            [
                "CONTAINER NO / SEAL",
                "NO. OF PKGS.",
                "Description",
                "Weight",
                "Tare Kgs",
                "Volume",
            ],
        )
        == _TARE
    )
    assert (
        parse_heading_order(
            "freight", ["ITEM NO.", "CHG", "Rated as", "PER", "20 RATE", "Prepaid", "Collect"]
        )
        == _CHARGE
    )
    assert parse_heading_order("freight", ["CHG", "Rated as", "RATE", "Prepaid", "Collect"]) is None
    assert parse_heading_order("freight", ["CHG", "RATE", "RATE", "COLLECT"]) is None
    assert parse_heading_order("cargo", ["DESCRIPTION", "NET WEIGHT"]) is None
    assert parse_heading_order("cargo", ["MARKS", "??", "DESCRIPTION"]) is None


def test_training_only_balanced_order_support_and_missing_evidence():
    hm = _track(_HM, _GAPS)
    tare = _track(_TARE, (0.17, 0.30, 0.68, 0.81, 0.89))
    rows = [
        _cover("A", hm),
        _cover("A", hm),
        _cover("B", hm, split="val"),
        _cover("C", hm, stage="R"),
        _cover("D", _track(_HM, (0.2, 0.3, None, 0.7, 0.9))),
        _cover("E", _track(_HM, (0.2, 0.3, 0.2, 0.7, 0.9))),
    ]
    assert not fit_table_order_prior(rows).patterns
    rows.extend([_cover("F", hm), _cover("G", tare), _cover("H", tare)])
    prior = fit_table_order_prior(rows)
    assert fit_table_order_prior(rows[::-1]) == prior
    assert prior.select("cargo", _GAPS) == (_HM, "train_heading_clr", 2)
    assert prior.select("cargo", tare.proposal_x_starts[1:]) == (_TARE, "train_heading_clr", 2)
    unsupported = build_freight_table_plan_v2(0.0, 1.0, [0.5], order_prior=prior)
    assert unsupported.order_source == "authored_no_supported_order"
    assert unsupported.order_support == 0
    inferred = build_unified_table_column_plan("cargo", 0.0, 1.0, _GAPS, order_prior=prior)
    assert (_roles(inferred), inferred.order_source, inferred.order_support) == (
        _HM,
        "train_heading_clr",
        2,
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_unified_table_column_plan(
            "cargo", 0.0, 1.0, _GAPS, order_prior=prior, semantic_order=_HM
        )


def test_observed_functions_override_widest_column_and_preserve_every_cut():
    # An atypically wide measurement slot cannot turn the description into a tare field.
    plan = build_unified_table_column_plan(
        "cargo", 0.0, 1.0, _GAPS, semantic_order=_TARE, header_dividers=_RULES
    )
    assert _roles(plan) == _TARE and plan.order_source == "observed_heading"
    assert tuple(c.x_left for c in plan.columns[1:]) == _GAPS
    assert tuple(c.header_divider_left for c in plan.columns[1:]) == _RULES
    for cuts in (
        (0.5, 0.4),
        (0.5, 0.5),
        (0.1, 1.0),
        (0.0,),
        (0.1, float("nan")),
        tuple(x / 10 for x in range(1, 8)),
    ):
        with pytest.raises(ValueError, match="ordered interior cuts"):
            build_unified_table_column_plan("cargo", 0.0, 1.0, cuts)
        with pytest.raises(ValueError, match="ordered interior cuts"):
            build_freight_table_plan_v2(0.0, 1.0, cuts)
    with pytest.raises(ValueError, match="Divider count"):
        build_unified_table_column_plan("cargo", 0.0, 1.0, _GAPS, body_dividers=[True])
    with pytest.raises(ValueError, match="Invalid cargo column order"):
        build_unified_table_column_plan("cargo", 0.0, 1.0, _GAPS, semantic_order=_CHARGE)


def test_header_clipping_requires_a_legible_title_not_a_single_glyph():
    # Accepted A1 cover 129. Its 159pt-wide body slot intersects the header for only 12.5pt.
    a, b = 0.093639607, 0.982637831
    raw = ((0.360939735 - a) / (b - a), (0.656071238 - a) / (b - a))
    plan = build_unified_table_column_plan("cargo", a, b, raw)
    assert fit_cargo_columns(plan) is plan
    assert _roles(plan)[0] == "marks_and_container"
    assert not cargo_header_covers_plan(plan, (0.339940488, 0.376, b, 0.396))
    assert cargo_header_covers_plan(plan, (a + 0.01, 0.376, b, 0.396))


@pytest.mark.parametrize("face", ["Courier", "Times-Roman", "Helvetica"])
def test_narrow_hm_header_and_body_preserve_roles_rules_and_alignment(face):
    observed = build_unified_table_column_plan(
        "cargo", 0.035, 0.972, _GAPS, semantic_order=_HM, header_dividers=_RULES
    )
    assert not cargo_header_covers_plan(observed, _HEADER.box)
    plan = fit_cargo_columns(observed)
    assert _roles(plan) == _HM and plan.n_columns == 6
    assert plan.columns[0].x_left == 0.035 and plan.columns[-1].x_right == 0.972
    assert tuple(c.header_divider_left for c in plan.columns[1:]) == _RULES
    assert cargo_header_covers_plan(plan, _HEADER.box)
    header = []
    titles = _emit_table_header_row(
        header, [], plan, 0.16, 0.2, _W, _H, "Helvetica-Bold", _INK, "thin", _INK, "head"
    )
    assert set(titles) == set(_HM) and titles["hm_flag"] == "HM"
    values = ("ABCD1234567", "3 PKG", "DG", "CARGO", "90 KGS", "2 CBM")
    item = _CargoLineItem(
        "container_row", dict(zip(_HM, values, strict=True)), (" ".join(values),), ()
    )
    carrier = replace(carrier_identity_from_r35_scenario({}, {}, {}, seed=51), entry_font=face)
    lines, _, _, remaining = _pack_cargo_items_into_canvas(
        [item],
        _BODY,
        plan,
        carrier,
        _W,
        _H,
        0,
        border_weight="thin",
        stroke_rgb=_INK,
        entry_rgb=_INK,
    )
    assert not remaining
    assert [ln.text for ln in lines] == list(values)
    assert plan.columns[2].x_left <= lines[2].x1 < lines[2].x2 <= plan.columns[2].x_right
    validate_page_geometry(
        VectorPageSpec(text_lines=tuple(header + lines)), check_horizontal_ink_bounds=True
    )


def _grid():
    return build_freight_table_plan_v2(
        0.035, 0.972, (0.18, 0.24, 0.37, 0.45, 0.62, 0.8), semantic_order=_CHARGE
    )


@pytest.mark.parametrize("height", [16.0, 28.4, 125.0])
def test_rated_quantity_honors_real_billing_unit_and_binds_to_one_column(height):
    plan = _grid()
    assert _roles(plan) == _CHARGE
    assert plan.columns[4].title == "RATE" and plan.columns[2].title == "QTY"
    layouts = []
    for side in ("prepaid", "collect"):
        rows = _build_r35_freight_rows(
            {"freight": {"paymentArrangement": side}, "containerInformation": [{}, {}]},
            random.Random(30),
        )
        result = plan_freight_layout(
            plan,
            rows,
            page_width_pt=_W,
            page_height_pt=_H,
            height_pt=height,
            nominal_font_pt=8.0,
            entry_font="Courier",
            caption_font="Helvetica-Bold",
        )
        assert result.rows[-1].rated_quantity == ""
        for row in result.rows[:-1]:
            qty = Decimal(row.rated_quantity)
            assert qty == (1 if row.basis in ("B/L", "LUMP SUM") else 2)
            assert row.amount == (qty * Decimal(row.rate.replace(",", ""))).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        lines = freight_entry_lines(
            result,
            box=(0.035, 0.2, 0.972, 0.2 + height / _H),
            region_id="grid",
            page_width_pt=_W,
            page_height_pt=_H,
            entry_font="Courier",
            color_rgb=_INK,
        )
        assert [x.text for x in lines] == [
            r.cells()[f] for r in result.rows for f in _CHARGE if r.cells()[f]
        ]
        assert _roles(result.plan) == _CHARGE
        layouts.append(result.plan)
    assert layouts[0] == layouts[1]


def test_clerk_v2_interface_retains_table_widths_order_and_quantity_title():
    cargo = fit_cargo_columns(
        build_unified_table_column_plan("cargo", 0.035, 0.972, _GAPS, semantic_order=_HM)
    )
    grid = _grid()
    page = RenderPageBlueprint(
        "BP",
        "cover_bl",
        "full_ruled",
        True,
        _W / _H,
        (0.035, 0.035, 0.972, 0.972),
        (_HEADER, _BODY, _FREIGHT),
        (),
        cargo,
        grid,
    )
    pkt = MultiPagePacketBlueprint(
        "packet",
        carrier_identity_from_r35_scenario({}, {}, {}, seed=17),
        "full_ruled",
        True,
        _W / _H,
        "mode_a_lm",
        page,
    )
    geom, summary = build_synthetic_blank_from_packet(pkt)
    assert (
        geom.freight_columns
        == tuple(summary.freight_columns)
        == tuple(c.title for c in grid.columns)
    )
    assert [(c.x0, c.x1) for c in geom.cargo_columns] == [
        (c.x_left, c.x_right) for c in cargo.columns
    ]


def test_tight_ledger_reclaims_padding_before_dropping_an_item_or_rejecting_a_bill():
    # The six-column Courier test ledger needs 154.35pt (ordinary insets)
    # or 149.55pt (insets shared with the header), measured from the glyphs.
    plans = []
    for side in ("prepaid", "collect", None):
        rows = _build_r35_freight_rows(
            {"freight": {"paymentArrangement": side}, "containerInformation": [{}, {}]},
            random.Random(30),
            reserve_only=side is None,
        )

        def layout(width, rows=rows, side=side):
            p = build_freight_table_plan_v2(
                0.035, 0.035 + width / _W, [0.18, 0.34, 0.45, 0.6, 0.81], schema_variant=1
            )
            return plan_freight_layout(
                p,
                rows if side else (),
                reservation=() if side else rows,
                page_width_pt=_W,
                page_height_pt=_H,
                height_pt=125.0,
                nominal_font_pt=8.0,
                entry_font="Courier",
                caption_font="Helvetica-Bold",
            )

        assert layout(160.0).side_padding_pt == 2.4
        with pytest.raises(ValueError, match="readable columns"):
            layout(148.0)
        tight = layout(152.0)
        assert tight.side_padding_pt == 2.0
        assert tight.rows == (tuple(rows) if side else ())
        plans.append(tight.plan)
        header = []
        emitted = _emit_table_header_row(
            header,
            [],
            tight.plan,
            0.2,
            0.2 + tight.header_height_pt / _H,
            _W,
            _H,
            "Helvetica-Bold",
            _INK,
            "thin",
            _INK,
            "grid",
        )
        assert tuple(emitted) == _roles(tight.plan)
        body = freight_entry_lines(
            tight,
            box=(0.035, 0.2, 0.035 + 152.0 / _W, 0.2 + 125.0 / _H),
            region_id="grid",
            page_width_pt=_W,
            page_height_pt=_H,
            entry_font="Courier",
            color_rgb=_INK,
        )
        assert [x.text for x in body] == [
            r.cells()[f] for r in tight.rows for f in _roles(tight.plan) if r.cells()[f]
        ]
        validate_page_geometry(
            VectorPageSpec(text_lines=tuple(header + body)), check_horizontal_ink_bounds=True
        )
    assert plans[0] == plans[1] == plans[2]
