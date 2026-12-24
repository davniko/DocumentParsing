"""Shipment declarations, equipment allocations and setpoints on continuation sheets."""

from __future__ import annotations

import html
import random
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from document_ocr.synthesis.direct_layout.flow_continuation_renderer import (
    ContinuationRenderContext,
    render_continuation_page_html,
)
from document_ocr.synthesis.direct_layout.html_realizer import _format_seal_html, _InlineSealStyle
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_SLOT_NAMES,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroZoneBox

_IDS = ("UETU5273210", "BMOU0122510", "UETU8218264", "DFSU6857669", "TGBU1205340", "CRXU9618301")


@pytest.fixture(
    params=[
        ("maersk_minimal", False),
        ("maersk_minimal", True),
        ("hapag_table", True),
        ("cma_repeat_hdr", False),
    ]
)
def context(request: pytest.FixtureRequest) -> ContinuationRenderContext:
    style, measured = request.param
    containers = [
        {
            "equipmentIdentifier": key,
            "seals": [{"sealNumber": f"SH{index}"}],
            "temperatureSetpoint": {"value": 53.6, "unit": "fahrenheit"},
        }
        for index, key in enumerate(_IDS)
    ]
    measures = {key: {"grossWeight": {"value": 12581, "unit": "kilogram"}} for key in _IDS}
    return ContinuationRenderContext(
        theme_accent="#333",
        theme_border="#444",
        theme_header_bg="#eee",
        theme_caption_color="#000",
        theme_body_font="Arial",
        theme_data_font="Arial",
        show_page_frame=False,
        carrier_name="CARRIER",
        hide_carrier_in_hdr=False,
        title_text="SEA WAYBILL",
        bl_num="ABC134",
        voyage_num="",
        vessel_joined_html="",
        pol_str="",
        pod_str="",
        shipper_name="",
        consignee_name="",
        doc_type="SEA_WAYBILL",
        neg="non_negotiable",
        num_orig=0,
        total_pages=2,
        cont_page_style=style,
        caption_casing="upper",
        frt_arr="",
        frt_place="",
        sm_str="FCL",
        gw_str_unit="75,486 KGS",
        vol_str_unit="",
        pkg_summary_bits=["181 PLTS"],
        primary_pkg_noun="PLTS",
        all_ctrs=containers,
        split_qty_by_ctr={},
        per_ctr_measures=measures if measured else {},
        ctr_tare_by_id=dict.fromkeys(_IDS, 4020),
        include_ctr_tare=True,
        has_per_ctr_m=measured,
        eff_per_ctr_p0_rider_total=False,
        all_ctrs_on_rider=True,
        coherent_neg_pool=(),
        phrase_bank={},
        use_non_ascii_glyphs=False,
        split_ctr_id_2box=False,
        goods_desc_full="FRESH FIGS",
        page_h_mm=294.4,
    )


def _render(
    ctx: ContinuationRenderContext,
    *,
    index: int = 0,
    last: int = 0,
    subset: slice = slice(None),
    size: str = "40RF",
    body: bool = False,
    header: bool = False,
    seal_column: bool = False,
    section_seal_fn: Callable[[str, random.Random], str] | None = None,
) -> str:
    condition = ContinuationPageCondition(
        archetype="container_list", page_index=index + 1, total_pages=ctx.total_pages
    )
    blueprint = ContinuationPageBlueprint(
        blueprint_id="test",
        source_document_id="test",
        page_index=condition.page_index,
        total_pages=condition.total_pages,
        label_source="generated_dit_flow",
        condition=condition,
        slots={name: MacroZoneBox(present=False) for name in CONT_SLOT_NAMES},
    )
    if body:
        blueprint.slots["cargo_goods_body"] = MacroZoneBox(x1=0.1, y1=0.2, x2=0.9, y2=0.8)
    if header:
        blueprint.slots["cargo_col_headers"] = MacroZoneBox(x1=0.1, y1=0.1, x2=0.9, y2=0.2)
    if seal_column:
        blueprint = blueprint.model_copy(
            update={
                "cargo_columns": blueprint.cargo_columns.model_copy(
                    update={"has_dedicated_seal_col": True}
                )
            }
        )
    return render_continuation_page_html(
        blueprint,
        ctx,
        r_idx=index,
        ctrs_here=ctx.all_ctrs[subset],
        last_ctr_rider_idx=last,
        rider_spillover_lines=(),
        eq_disp_fn=lambda c: ("" if size else "40RF-") + str(c["equipmentIdentifier"]),
        row_eq_sz_fn=lambda _: size,
        format_seal_fn=lambda seal, _: str(seal["sealNumber"]),
        section_seal_fn=section_seal_fn,
        format_measure_fn=lambda m, _, style: f"{m['value']} KGS" if m else "",
        pick_witness_fn=lambda: "",
        word_trunc_fn=lambda text, limit: text[:limit],
        rng=random.Random(137),
    )


def _text(markup: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", markup)).split())


def test_single_neutral_caption_is_local_to_a_running_list(
    context: ContinuationRenderContext,
) -> None:
    rows = [dict(c) for c in context.all_ctrs]
    rows[0]["seals"] = [{"sealNumber": "OWNED", "sealingParty": "SHIPPER"}]
    rows[1]["seals"] = [{"sealNumber": "FIRST"}, {"sealNumber": "SECOND"}]
    rows[2]["seals"] = []
    ctx = replace(context, all_ctrs=rows)
    seen = []

    def format_one(number: str, rng: random.Random) -> str:
        seen.append(number)
        return "PREFIX" + number

    inline = _text(_render(ctx, body=True, section_seal_fn=format_one))
    assert seen == ["SH3", "SH4", "SH5"]
    assert inline.count("PREFIX") == 3
    for token in ("OWNED", "FIRST", "SECOND"):
        assert token in inline and "PREFIX" + token not in inline
    seen.clear()
    table = _render(ctx, body=True, header=True, seal_column=True, section_seal_fn=format_one)
    if ctx.cont_page_style == "maersk_minimal":
        assert seen == ["SH3", "SH4", "SH5"]
    else:
        assert not seen and table == _render(ctx, body=True, header=True, seal_column=True)


def test_sharing_keeps_the_first_caption_and_the_following_random_draws() -> None:
    forms = set()
    for seed in range(32):
        baseline = random.Random(seed)
        revised = random.Random(seed)
        shared = _InlineSealStyle()
        for i in range(15):
            number = f"S&<{i}>"
            original = _format_seal_html({"sealNumber": number}, baseline)
            printed = shared(number, revised)
            if not i:
                assert printed == original
                forms.add(bool(shared.prefix))
            assert _text(printed).endswith(number)
            assert shared.prefix is not None
            assert printed == shared.prefix + f'<span class="nw">{html.escape(number)}</span>'
        assert baseline.getstate() == revised.getstate()
    assert forms == {False, True}


def _rows(markup: str) -> list[str]:
    if "<tbody>" in markup:
        return [
            row for row in re.findall(r"<tr>(.*?)</tr>", markup) if any(key in row for key in _IDS)
        ]
    return re.findall(r'<div style="font-size:[^"]*line-height:1.38;[^"]*">(.*?)</div>', markup)


def test_body_only_manifest_preserves_each_equipment_record(
    context: ContinuationRenderContext,
) -> None:
    ctx = replace(context, split_qty_by_ctr={_IDS[1]: 31}, primary_pkg_noun=None)
    ruled = _render(ctx)
    running = _render(ctx, body=True)
    assert _render(ctx, body=True, header=True) == ruled
    assert _render(ctx, body=True, seal_column=True) == ruled
    if context.cont_page_style == "maersk_minimal":
        assert running == ruled
        return
    assert 'class="rider-tbl"' in ruled and 'class="cont-schedule"' in running
    records = re.findall(r'<div class="cont-record"[^>]*>(.*?)</div>', running)
    assert len(records) == len(_IDS)
    for i, (row, record) in enumerate(zip(_rows(ruled), records, strict=True)):
        cells = [
            _text(cell.replace("<br/>", " / ")) or "-"
            for cell in re.findall(r"<td>(.*?)</td>", row)
        ]
        if i == 1:
            cells[3 if ctx.has_per_ctr_m else 4] = "QTY: 31"
        cells[-1] = f"TARE: {cells[-1]} KG"
        assert _text(record).split(" | ") == cells
        assert _IDS[i] in record and f"SH{i}" in record and "181 PLTS" not in record
    assert running.count('class="cont-total"') == 1
    assert "181 PLTS" in running.partition('class="cont-total"')[2]


@pytest.mark.parametrize(
    "counts",
    [(), (31, None, None, 25, None, None), (31, 30, 30, 30, 30, 30)],
)
def test_only_explicit_row_counts_even_when_shipment_total_is_present(
    context: ContinuationRenderContext,
    counts: tuple[int | None, ...],
) -> None:
    mapping = {_IDS[i]: n for i, n in enumerate(counts) if n is not None}
    markup = _render(replace(context, split_qty_by_ctr=mapping))
    text = _text(markup)
    assert text.count("181 PLTS") == 1
    assert "TOTAL" in text and "181 PLTS" in text[text.index("TOTAL") :]
    for i, (row, key) in enumerate(zip(_rows(markup), _IDS, strict=True)):
        plain = _text(row)
        assert key in plain and f"SH{i}" in plain and "4020" in plain
        assert plain.count("+53.6 DEG F") == 1
        assert "181 PLTS" not in plain
        expected = f"{mapping[key]} PLTS" if key in mapping else ""
        if context.cont_page_style == "maersk_minimal":
            assert f"40RF {expected or '-'} " in plain
        else:
            cells = re.findall(r"<td>(.*?)</td>", row)
            assert _text(cells[3 if context.has_per_ctr_m else 4]) == expected
        if context.has_per_ctr_m:
            assert re.search(r"12,?581(?:\.00)? KG", plain)


def test_package_levels_and_allocations_retained_across_riders(
    context: ContinuationRenderContext,
) -> None:
    outer, inner = "181 WOODEN PALLETS", "1,810 HAND-PACKED CARTONS"
    ctx = replace(
        context,
        total_pages=4,
        pkg_summary_bits=(outer, inner),
        primary_pkg_noun="CARTONS",
        split_qty_by_ctr={_IDS[0]: 410, _IDS[-1]: 310},
        repeat_desc_in_rider_rows=True,
        repeat_hs_in_rider_rows=True,
        hs_codes_formatted="080420",
    )
    first = _text(_render(ctx, subset=slice(0, 3), last=1))
    last = _text(_render(ctx, subset=slice(3, None), index=1, last=1))
    assert "410 CARTONS" in first and "310 CARTONS" in last
    assert outer not in first and inner not in first
    assert last.count(f"{outer} / {inner}") == 1
    assert (first + last).count("FRESH FIGS") == 6
    assert (first + last).count("080420") == 6


@pytest.mark.parametrize("bits", [(), ("PALLETS",)])
def test_no_imputed_totals_for_absent_or_unquantified_declarations(
    context: ContinuationRenderContext,
    bits: tuple[str, ...],
) -> None:
    ctx = replace(context, pkg_summary_bits=bits, split_qty_by_ctr={_IDS[0]: 31})
    output = _text(_render(ctx))
    assert "AS DECLARED" not in output and "STC AS PER B/L" not in output
    assert output.count("31 PLTS") == 1
    assert output.count("PALLETS") == len(bits)
    if not bits:
        assert "TOTAL NO. OF PACKAGES" not in output
    if context.has_per_ctr_m or context.cont_page_style == "maersk_minimal":
        assert "75,486 KGS" in output
    empty = replace(ctx, gw_str_unit="", pkg_summary_bits=(), split_qty_by_ctr={})
    assert "TOTAL" not in _text(_render(empty))


def test_single_equipment_never_inherits_a_count(context: ContinuationRenderContext) -> None:
    ctx = replace(context, all_ctrs=context.all_ctrs[:1], gw_str_unit="12,581 KGS")
    (row,) = _rows(_render(ctx))
    assert "181 PLTS" not in _text(row)
    explicit = replace(ctx, split_qty_by_ctr={_IDS[0]: 181})
    (row,) = _rows(_render(explicit))
    assert _text(row).count("181 PLTS") == 1


def test_cover_only_and_deferred_totals(context: ContinuationRenderContext) -> None:
    split = replace(context, all_ctrs_on_rider=False)
    page = _text(_render(split, subset=slice(3, None)))
    assert page.count("181 PLTS") == int(context.has_per_ctr_m)
    deferred = replace(split, eff_per_ctr_p0_rider_total=True)
    assert _text(_render(deferred, subset=slice(3, None))).count("181 PLTS") == 1


def test_mixed_setpoints_follow_equipment_even_with_size_embedded_in_id(
    context: ContinuationRenderContext,
) -> None:
    containers: list[dict[str, Any]] = [
        {
            "equipmentIdentifier": _IDS[0],
            "temperatureSetpoint": {"value": -15.0, "unit": "celsius"},
        },
        {"equipmentIdentifier": _IDS[1]},
        {"equipmentIdentifier": _IDS[2], "temperatureSetpoint": {"value": 0.0, "unit": "celsius"}},
        {
            "equipmentIdentifier": _IDS[3],
            "temperatureSetpoint": {"value": 32.5, "unit": "fahrenheit"},
        },
    ]
    ctx = replace(context, all_ctrs=containers, use_non_ascii_glyphs=True)
    rows = [_text(row) for row in _rows(_render(ctx, size=""))]
    for i, expected in enumerate(("-15.0 °C", None, "+0.0 °C", "+32.5 DEG F")):
        assert f"40RF-{_IDS[i]}" in rows[i]
        if expected is None:
            assert "°C" not in rows[i] and "DEG F" not in rows[i]
        else:
            assert rows[i].count(expected) == 1
    containers[0]["temperatureSetpoint"]["value"] = -15.25
    ascii_text = _text(_render(replace(ctx, use_non_ascii_glyphs=False)))
    assert "-15.25 DEG C" in ascii_text and "+0.0 DEG C" in ascii_text
    containers[0]["temperatureSetpoint"]["unit"] = "unknown"
    with pytest.raises(ValueError, match="temperature scale"):
        _render(ctx)
