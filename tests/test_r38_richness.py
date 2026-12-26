"""Private coverage audit of masked Flow observations."""

import json
from copy import deepcopy

import pytest

from scripts.r38_refine import masks, richness

_FULL = dict(
    semantic_role="shipper",
    region_kind="party_box",
    orientation="horizontal",
    fill_style="none",
    static_chrome_kind="caption_only",
    caption_placement="top_left",
    n_static_lines_bucket="1",
    caption_h_norm=0.01,
    x1=0.1,
    y1=0.2,
    x2=0.3,
    y2=0.4,
    border_left="thin",
    border_top="hairline",
    border_right="none",
    border_bottom="none",
)
_OFF = dict(used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")


def _token(spec, **values):
    return masks.token(dict.fromkeys(spec) | values, spec)


def _row(i=0, **more):
    return (
        dict(
            sha256="a" * 64,
            page_index=i,
            pdf_id="bill1",
            isolation_group_id="fam1",
            role="F",
            route="review",
        )
        | more
    )


def _data(*items):
    return {
        "conditioning": _token(masks.CONDITION),
        "page": _token(masks.PAGE),
        "region_order": [f"R{i + 1:02d}" for i in range(len(items))],
        "regions": [_token(masks.REGION, **v) for v in items]
        + [_token(masks.REGION) for _ in range(masks.REGION_COUNT - len(items))],
        "tables": {
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    }


def _one(data, drawn):
    audit = richness.Richness()
    audit.add(_row(), data, drawn)
    return audit.report()["breakdown"]["F"]


def test_empty_audit_is_explicit_and_never_permission():
    report = richness.Richness().report()
    assert report["breakdown"] == {}
    assert report["training_approved"] is False


def test_erased_named_distinct_from_padding_and_typed():
    data = _data(_FULL, {}, dict(x1=0.1, y1=0.2, x2=0.3, y2=0.4), dict(semantic_role="consignee"))
    result = _one(data, {})
    assert result["proposed"]["total"] == 4 and result["active"]["total"] == 3
    f = result["fields"]
    assert f["region/box"]["supported"] == 2
    assert f["region/typed"]["supported"] == 1
    assert f["region/typed_box"]["supported"] == 1
    assert f["region/typed_box_print"]["supported"] == 1
    assert f["region/complete"]["supported"] == 1
    assert f["region/known_heads"]["supported"] == 21
    assert f["region/known_heads"]["proposed"]["candidates"] == 4 * 16
    assert f["region/semantic_role"]["class_histogram"]["[EMPTY]"] == 0
    assert f["region/semantic_role"]["class_histogram"]["shipper"] == 1
    assert f["region/semantic_role"]["active"]["masked"] == 1
    assert f["region/semantic_role"]["proposed"]["masked"] == 2
    assert f["region/semantic_role"]["active"]["median_fraction"] == 2 / 3
    assert f["region/semantic_role"]["proposed"]["median_fraction"] == 0.5
    assert f["region/orientation"]["unsupported_classes"] == ["rotated_ccw_90"]
    assert f["region/n_static_lines_bucket"]["supported"] == 1
    assert f["region/caption_h_norm"]["supported"] == 1


def test_erased_only_page_kept_out_of_active_rate():
    out = _one(_data({}, {}), {})
    box = out["fields"]["region/box"]
    assert box["known_per_sheet"]["histogram"] == {"0": 1}
    assert box["proposed"]["zero"] == 1
    assert box["active"]["zero"] == 0
    assert box["active"]["eligible_pages"] == 0
    assert box["active"]["not_applicable_pages"] == 1
    assert box["active"]["pooled_fraction"] is None
    assert box["active"]["median_fraction"] is None
    assert out["gates"]["active_median_box_above_85_pct"] is None
    assert out["gates"]["proposed_median_box_above_85_pct"] is False


def test_exact_midpoint_gate_and_unequal_denominators():
    audit = richness.Richness()
    for i, (hits, n) in enumerate(((4, 5), (9, 10))):
        audit.add(_row(i), _data(*([_FULL] * hits + [{}] * (n - hits))), {})
    result = audit.report()["breakdown"]["F"]
    box = result["fields"]["region/box"]
    assert box["known_per_sheet"] == dict(total=13, median=6.5, histogram={"4": 1, "9": 1})
    rates = box["proposed"]
    assert rates["sheet_histogram"] == {"4/5": 1, "9/10": 1}
    assert rates["median_fraction"] == 0.85
    assert rates["pooled_fraction"] == 13 / 15
    assert rates["above_85_pct"] == 1 and rates["at_least_80_pct"] == 2
    assert rates["complete"] == 0 and rates["zero"] == 0
    assert result["gates"]["proposed_median_box_above_85_pct"] is False
    assert result["gates"]["active_median_box_above_85_pct"] is True
    assert box["active"]["complete"] == 2
    audit.add(_row(2), _data(*([_FULL] * 17 + [{}] * 3)), {})
    expr = audit.report()["breakdown"]["F"]["fields"]["region/box"]["proposed"]
    assert expr["median_fraction"] == 0.85 and expr["above_85_pct"] == 1


def test_binary_border_uses_measured_positives_and_explicit_none_only():
    data = _data(_FULL | dict(border_left=None, border_top=None, x1=0), dict(x1=0.2))
    drawn = {"R01": {"left": True, "top": True}}
    snapshot = deepcopy((data, drawn))
    result = _one(data, drawn)
    assert (data, drawn) == snapshot
    assert result["supplementary_drawn"]["total"] == 2
    fields = result["fields"]
    assert fields["region/borders"]["supported"] == 2
    assert fields["region/border_present"]["class_histogram"] == {"True": 2, "False": 2}
    assert fields["region/border_present"]["proposed"]["candidates"] == 8
    assert fields["region/border_present_left"]["class_histogram"] == {"True": 1, "False": 0}
    assert fields["region/border_present_right"]["class_histogram"] == {"True": 0, "False": 1}
    assert fields["region/all_border_present"]["supported"] == 1
    assert fields["region/complete_binary"]["supported"] == 1
    assert fields["region/complete"]["supported"] == 0
    assert fields["region/all_borders"]["supported"] == 0


def test_seven_slot_occupancy_true_false_unknown_and_implicit_none():
    data = _data(_FULL)
    cargo = data["tables"]["cargo"]
    cargo[0] = _token(masks.COLUMN, used=True, x_start=0.08, hdr_left_divider="none")
    cargo[1] = _token(masks.COLUMN, used=True, hdr_left_divider="thin")
    data["tables"]["freight"] = [_token(masks.COLUMN, **_OFF) for _ in range(masks.TRACK_COUNT)]
    f = _one(data, {})["fields"]
    assert f["cargo/used"]["supported"] == 2 and f["cargo/slot2_used"]["supported"] == 0
    assert f["cargo/slot1_used"]["class_histogram"]["True"] == 1
    assert f["cargo/closed_width"]["supported"] == 0
    assert f["cargo/x_start"]["proposed"]["pooled_fraction"] == 1 / 7
    assert f["cargo/x_start_on_used"]["proposed"]["pooled_fraction"] == 0.5
    assert f["cargo/hdr_left_divider"]["supported"] == 2
    assert f["cargo/internal_hdr_left_divider"]["supported"] == 1
    assert f["cargo/internal_hdr_left_divider"]["class_histogram"]["none"] == 0
    assert f["cargo/internal_body_left_divider"]["proposed"]["zero"] == 1
    assert f["freight/closed_width"]["class_histogram"]["0"] == 1
    assert f["freight/slot0_used"]["class_histogram"] == {"True": 0, "False": 1}
    assert f["freight/hdr_left_divider"]["class_histogram"]["[UNUSED]"] == 7
    assert f["freight/x_start_on_used"]["proposed"]["not_applicable_pages"] == 1
    assert f["freight/internal_hdr_left_divider"]["proposed"]["not_applicable_pages"] == 1
    assert f["control/has_freight_table"]["supported"] == 0
    assert f["container/slot0_used"]["supported"] == 0
    assert f["container/closed_width"]["supported"] == 0


def test_controls_class_and_group_support_and_deterministic_cuts():
    cases = []
    for i, (role, route) in enumerate((("F", "review"), ("R", "joint"), ("L", "measurements"))):
        data = _data(_FULL)
        data["conditioning"] = _token(masks.CONDITION, doc_type="SWB", has_freight_table=i == 2)
        data["page"] = _token(masks.PAGE, base_font_family="Helvetica")
        row = _row(i, role=role, route=route)
        if i == 2:
            row.update(sha256="b" * 64, pdf_id="bill2", isolation_group_id="fam2")
        cases.append((row, data, {}))
    audit = richness.Richness()
    reverse = richness.Richness()
    for args in cases:
        audit.add(*args)
    for args in reversed(cases):
        reverse.add(*args)
    report = audit.report()
    assert report == reverse.report()
    encoded = json.dumps(report, allow_nan=False)
    assert "fam1" not in encoded and "bill1" not in encoded and "a" * 64 not in encoded
    splits = report["breakdown"]
    assert set(splits) == {"all", "base", "local", "F", "R", "L", "F/local", "R/base", "L/base"}
    assert splits["base"]["pages"] == 2 and splits["local"]["pages"] == 1
    all_sheets = splits["all"]
    fields = all_sheets["fields"]
    f = fields["control/doc_type"]
    assert f["class_histogram"] == {"SWB": 3, "HBL": 0, "MBL": 0, "MTD": 0}
    assert f["multiclass"] is False and f["effective_classes"] == 1
    assert f["unsupported_classes"] == ["HBL", "MBL", "MTD"]
    assert f["class_support"]["SWB"] == dict(
        supported=3,
        pages=3,
        bills=2,
        isolation_groups=2,
        largest_group_share=2 / 3,
        effective_groups=1.8,
    )
    assert fields["page/base_font_family"]["class_histogram"]["Helvetica"] == 3
    assert fields["control/has_freight_table"]["single_group_classes"] == ["False", "True"]
    assert fields["control/has_freight_table"]["largest_class_share"] == 2 / 3
    assert all_sheets["gates"]["control/has_freight_table"] == dict(
        multiclass=True, every_class=True, every_class_multiple_groups=False
    )
    assert all_sheets["gates"]["control/form_style"]["multiclass"] is False


@pytest.mark.parametrize(
    "drawn",
    [
        {"R01": {"top": True}},
        {"R02": {"left": True}},
        {"R01": {"left": 1}},
        {"R01": {"left": False}},
        {"R01": {"west": True}},
        {"R01": {}},
        {"R01": {"right": True}},
    ],
)
def test_bad_or_duplicated_drawn_evidence_rejected(drawn):
    data = _data(dict(x1=0.1, y1=0.2, border_top="none"))
    with pytest.raises(ValueError):
        _one(data, drawn)


def test_duplicate_invalid_mask_bad_route_and_unproven_padding_rejected_before_count():
    data = _data(_FULL)
    row = _row()
    audit = richness.Richness()
    audit.add(row, data, {})
    before = audit.report()
    with pytest.raises(ValueError, match="Duplicate"):
        audit.add(row, data, {})
    with pytest.raises(ValueError, match="route"):
        audit.add(_row(1, route="invented"), data, {})
    with pytest.raises(ValueError, match="route"):
        audit.add(_row(1, role="invented"), data, {})
    data["regions"][0]["mask"]["orientation"] = False
    with pytest.raises(ValueError, match="Mask"):
        audit.add(_row(1), data, {})
    with pytest.raises(ValueError, match="padding"):
        audit.add(_row(1), _data(dict(semantic_role="[EMPTY]")), {})
    assert before == audit.report()
