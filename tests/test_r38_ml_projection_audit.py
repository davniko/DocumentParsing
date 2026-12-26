"""Direct comparison tests without constructing a projection via the writer."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_refine import masks
from scripts.r38_refine.ml_projection_audit import check_projection
from scripts.r38_supervision.store import encode


def _token(schema, **values):
    return masks.token(dict.fromkeys(schema) | values, schema)


def _set(token, field, value):
    token["values"][field] = value
    token["mask"][field] = value is not None


def _example():
    coords = {
        "R01": [0.0, 0.0, 0.1, 0.4],
        "R02": [0.1, 0.1, 0.5, 0.4],
        "R03": [0.5, 0.1, 0.9, 0.4],
        "R04": [0.1, 0.4, 0.9, 0.5],
    }
    order = ["R02", "R03", "R01", "R04"]
    roles = {"R02": "shipper", "R03": "consignee"}
    slots = [
        _token(masks.REGION, semantic_role=roles["R02"], x1=0.1, x2=0.5),
        _token(
            masks.REGION,
            semantic_role=roles["R03"],
            x1=0.5,
            x2=0.9,
            y1=0.1,
            y2=0.4,
            border_bottom="thin",
        ),
        _token(masks.REGION),
        _token(masks.REGION, y1=0.4, border_top="none"),
    ]
    slots.extend(_token(masks.REGION) for _ in range(masks.REGION_COUNT - len(slots)))
    base = dict(
        conditioning=_token(masks.CONDITION, page_role="cover_bl"),
        page=_token(masks.PAGE, aspect_ratio=1.5),
        regions=slots,
        region_order=order,
        tables={
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    parent = dict(
        targets=masks.validate(base),
        bounds={"R02": dict(y1=0.2, y2=0.3), "R04": dict(x2=0.5)},
        drawn={"R02": dict(left=True)},
    )
    extra = dict(
        columns=dict(drawn=[], starts=[], suffix=None),
        font=None,
        boxes={
            "R02": dict(
                coordinates=dict(y1=0.1, y2=0.4),
                reason="consistent",
                source="allocated_region",
                evidence={"assignment": True},
            )
        },
        controls={
            "doc_type": dict(
                value="SWB", source="printed", reason="title", evidence={"native_index": 1}
            )
        },
        rotation={},
        independent={},
        independent_types={},
        tint={},
        entry={
            "R03": dict(
                static_chrome_kind="none",
                caption_placement="none",
                reason="entry_only",
                evidence={"visible": True},
            )
        },
        freight=True,
        borders=dict(
            drawn={"R02": dict(right="cross_section")},
            absent={
                "R03": dict(left=dict(reason="no_material_rule", source="clear_cut", length_px=30))
            },
            diagnostics={"cross_section": 1},
        ),
    )
    # Write out the expected changes explicitly, including the negative table
    # suffix, positive-only sparse map and complete ternary mask over named IDs.
    new = deepcopy(base)
    new["conditioning"] = _token(
        masks.CONDITION, page_role="cover_bl", doc_type="SWB", has_freight_table=False
    )
    new["tables"]["freight"] = [
        _token(masks.COLUMN, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")
        for _ in range(masks.TRACK_COUNT)
    ]
    _set(new["regions"][0], "y1", 0.1)
    _set(new["regions"][0], "y2", 0.4)
    _set(new["regions"][1], "static_chrome_kind", "none")
    _set(new["regions"][1], "caption_placement", "none")
    _set(new["regions"][1], "border_left", "none")
    result = dict(
        divider_present={
            t: [dict.fromkeys(masks.DIVIDERS) for _ in range(masks.TRACK_COUNT)]
            for t in masks.TABLES
        },
        targets=masks.validate(new),
        bounds={"R04": dict(x2=0.5)},
        drawn={"R02": dict(left=True, right=True)},
        border_present={
            "R02": dict(left=True, top=None, right=True, bottom=None),
            "R03": dict(left=False, top=None, right=None, bottom=True),
            "R01": dict.fromkeys(masks.SIDES),
            "R04": dict(left=None, top=False, right=None, bottom=None),
        },
    )
    return parent, extra, result, SimpleNamespace(boxes=coords)


def test_deltas_match_even_with_reordered_ids():
    p, e, r, f = _example()
    before = encode([p, e, r, f.boxes])
    check_projection(p, e, r, f)
    assert before == encode([p, e, r, f.boxes])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("caption_placement", "none"),
        ("static_chrome_kind", "none"),
        ("n_static_lines_bucket", "1"),
        ("fill_style", "light_tint"),
    ],
)
def test_unqualified_entry_field_rejected(field, value):
    p, e, r, f = _example()
    for data in (p, r):
        _set(data["targets"]["regions"][1], field, value)
    with pytest.raises(ValueError):
        check_projection(p, e, r, f)


@pytest.mark.parametrize("change", ["set", "both", "control", "used", "presence", "confirmed"])
def test_even_agreement_cannot_overwrite_a_parent(change):
    p, e, r, f = _example()
    d = p["targets"]
    if change == "set":
        _set(d["regions"][1], "static_chrome_kind", "caption_only")
    if change == "both":
        for name in ("static_chrome_kind", "caption_placement"):
            _set(d["regions"][1], name, "none")
    if change == "control":
        _set(d["conditioning"], "doc_type", "SWB")
    if change == "used":
        _set(d["tables"]["freight"][0], "used", True)
    if change == "presence":
        _set(d["conditioning"], "has_freight_table", False)
    if change == "confirmed":
        d["tables"]["freight"] = deepcopy(r["targets"]["tables"]["freight"])
    masks.validate(d)
    with pytest.raises(ValueError):
        check_projection(p, e, r, f)


def _mutate(item, path, value):
    *prefix, last = path.split("/")
    for k in prefix:
        item = item[int(k) if k.isdigit() else k]
    item[int(last) if last.isdigit() else last] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("e/extra", True),
        ("e/freight", 1),
        ("e/freight", False),
        ("e/boxes/R02/source", "observed"),
        ("e/boxes/R02/reason", "  "),
        ("e/boxes/R02/evidence", {}),
        ("e/boxes/R02/coordinates", {}),
        ("e/boxes/R02/coordinates/x2", 0.5),
        ("e/boxes/R02/coordinates/y1", 0.10001),
        ("e/boxes/R05", {}),
        ("e/entry/R03/static_chrome_kind", "caption_only"),
        ("e/entry/R03/evidence", None),
        ("e/entry/R03/caption_placement", None),
        ("e/entry/R03/extra", True),
        ("e/controls/has_freight_table", {}),
        ("e/controls/doc_type/value", "MBL"),
        ("e/controls/doc_type/evidence", []),
        ("e/controls/doc_type/source", ""),
        ("e/controls/page_role", {}),
        ("e/borders/drawn/R02/right", "whitespace"),
        ("e/borders/drawn/R02/left", "cross_section"),
        ("e/borders/drawn/R02/unknown", "cross_section"),
        ("e/borders/drawn/R03", {"left": "cross_section"}),
        ("e/borders/absent/R03/left/source", ""),
        ("e/borders/absent/R03/left/reason", 3),
        ("e/borders/absent/R02", {}),
        ("e/borders/diagnostics", None),
        ("r/unexpected", False),
        ("r/drawn/R02/left", 1),
        ("r/drawn/R02/right", False),
        ("r/drawn/R03", {"left": False}),
        ("r/bounds/R02", {"y1": 0.2}),
        ("r/bounds/R04/x2", 0.50001),
        ("r/bounds", {}),
        ("r/border_present/R04/top", 0),
        ("r/border_present/R02/right", 1),
        ("r/border_present/R03/bottom", None),
        ("r/border_present/R03/left", None),
        ("r/border_present/R01/left", False),
        ("r/border_present/R02/top", False),
        ("r/border_present/R02/extra", None),
        ("r/border_present/R05", {}),
        ("r/border_present/R01", {}),
        ("r/targets/region_order", ["R01", "R02", "R03", "R04"]),
        ("r/targets/regions/0/mask/y1", False),
        ("r/targets/regions/0/values/y1", 0.11),
        ("r/targets/regions/0/values/x1", 0.11),
        ("r/targets/regions/0/values/semantic_role", "consignee"),
        ("r/targets/regions/1/values/border_left", "medium"),
        ("r/targets/regions/1/values/border_bottom", "medium"),
        ("r/targets/regions/1/values/caption_placement", "top_left"),
        ("r/targets/page/values/aspect_ratio", 2),
        ("r/targets/conditioning/values/doc_type", "HBL"),
        ("r/targets/conditioning/values/has_freight_table", True),
        ("r/targets/tables/freight/3/values/used", True),
        ("r/targets/tables/container/0", _token(masks.COLUMN, used=True)),
    ],
)
def test_bad_proposal_or_changed_output(path, value):
    p, e, r, f = _example()
    _mutate(dict(e=e, r=r), path, value)
    with pytest.raises(ValueError):
        check_projection(p, e, r, f)


@pytest.mark.parametrize(
    "mode",
    [
        "only_one",
        "same_new_position",
        "erased",
        "born",
        "attached_to_new",
        "changed_frame",
        "unclaimed",
        "false_class",
    ],
)
def test_even_consistent_tampering_is_rejected(mode):
    p, e, r, f = _example()
    new = r["targets"]["regions"]
    if mode == "only_one":
        del e["boxes"]["R02"]["coordinates"]["y1"]
        _set(new[0], "y1", None)
        r["bounds"]["R02"] = {"y1": 0.2}
    if mode == "same_new_position":
        e["boxes"]["R02"]["coordinates"]["y1"] = 0.105
        _set(new[0], "y1", 0.105)
    if mode == "erased":
        e["boxes"]["R01"] = dict(
            e["boxes"]["R02"], coordinates=dict(zip(masks.XY, f.boxes["R01"], strict=True))
        )
        for k, x in e["boxes"]["R01"]["coordinates"].items():
            _set(new[2], k, x)
    if mode == "born":
        e["entry"]["R01"] = e["entry"]["R03"]
        for k in ("static_chrome_kind", "caption_placement"):
            _set(new[2], k, "none")
    if mode == "attached_to_new":
        e["borders"]["drawn"]["R02"]["top"] = "cross_section"
        r["drawn"]["R02"]["top"] = r["border_present"]["R02"]["top"] = True
    if mode == "changed_frame":
        del f.boxes["R04"]
    if mode == "unclaimed":
        _set(new[3], "fill_style", "light_tint")
    if mode == "false_class":
        _set(new[0], "border_right", "hairline")
    masks.validate(r["targets"])
    with pytest.raises(ValueError):
        check_projection(p, e, r, f)


def test_fragment_forbids_all_extras_and_requires_full_null_border_map():
    p, e, _, _ = _example()
    d = p["targets"]
    p.update(drawn={}, bounds={})
    d["regions"] = [_token(masks.REGION) for _ in d["regions"]]
    d["regions"][0] = _token(
        masks.REGION,
        semantic_role="shipper",
        region_kind="party_box",
        x1=0.1,
        y1=0.2,
        x2=0.5,
        y2=0.4,
    )
    d["conditioning"] = _token(masks.CONDITION)
    d["page"] = _token(masks.PAGE)
    result = dict(
        deepcopy(p),
        border_present={rid: dict.fromkeys(masks.SIDES) for rid in d["region_order"]},
        divider_present={
            t: [dict.fromkeys(masks.DIVIDERS) for _ in range(masks.TRACK_COUNT)]
            for t in masks.TABLES
        },
    )
    check_projection(p, {}, result, None)
    with pytest.raises(ValueError):
        check_projection(p, e, result, None)
    result["border_present"]["R01"]["top"] = False
    with pytest.raises(ValueError):
        check_projection(p, {}, result, None)


def _sidebar(height):
    p, e, r, f = _example()
    f.eligible = {"R04"}
    f.centers = {"R04": [0.2, 0.41, 0.3, 0.49]}
    for d in (p, r):
        slot = d["targets"]["regions"][3]
        _set(slot, "region_kind", "margin_sidebar")
        _set(slot, "semantic_role", "margin_sidebar")
        if height is not None:
            _set(slot, "n_static_lines_bucket", "1")
    e["rotation"] = dict(
        R04=dict(
            orientation="rotated_ccw_90",
            caption_h_norm=height,
            evidence=dict(
                source="pdf_advance_visible_ink",
                deskew_wh=[800, 1000],
                height_source="ocr_whole_line" if height is not None else None,
                height_line_ids=[0] if height is not None else [],
                lines=[
                    dict(
                        native_idx=0,
                        object_indices=[2],
                        polygon_box_px=[180, 410, 193, 488],
                        delta_px=[181, 411, 192, 486],
                        delta_sha256="b" * 64,
                        changed_pixels=122,
                    )
                ],
            ),
        )
    )
    _set(r["targets"]["regions"][3], "orientation", "rotated_ccw_90")
    _set(r["targets"]["regions"][3], "caption_h_norm", height)
    return p, e, r, f


@pytest.mark.parametrize("height", [None, 0.013])
def test_direction_with_optional_independently_witnessed_height(height):
    check_projection(*_sidebar(height))


@pytest.mark.parametrize(
    "event",
    [
        "duplicate",
        "wrong_type",
        "horizontal",
        "placement",
        "not_eligible",
        "no_center",
        "height_drift",
        "omit_direction",
        "missing_lines",
        "height_source",
        "unknown_rotation",
        "entry_conflict",
        "masked_height",
        "erased_height_witness",
        "wrong_source",
        "other_role",
    ],
)
def test_no_rotated_claims_without_parent_context_or_witness(event):
    p, e, r, f = _sidebar(None if event in {"omit_direction", "masked_height"} else 0.013)
    w = e["rotation"]["R04"]
    s = p["targets"]["regions"][3]
    t = r["targets"]["regions"][3]
    if event == "duplicate":
        _set(s, "orientation", "rotated_ccw_90")
    if event == "horizontal":
        _set(t, "orientation", "horizontal")
        w["orientation"] = "horizontal"
    if event == "placement":
        for v in (s, t):
            _set(v, "caption_placement", "top_left")
    if event == "wrong_type":
        for v in (s, t):
            _set(v, "region_kind", "party_box")
    if event == "other_role":
        for v in (s, t):
            _set(v, "semantic_role", "shipper")
    if event == "not_eligible":
        f.eligible.clear()
    if event == "no_center":
        f.centers.clear()
    if event == "height_drift":
        _set(t, "caption_h_norm", 0.12)
    if event == "omit_direction":
        _set(t, "orientation", None)
    if event == "missing_lines":
        w["evidence"]["lines"] = []
    if event == "height_source":
        w["evidence"]["height_source"] = None
    if event == "unknown_rotation":
        e["rotation"]["R05"] = w
    if event == "entry_conflict":
        e["entry"]["R04"] = e["entry"]["R03"]
        for k in ("static_chrome_kind", "caption_placement"):
            _set(t, k, "none")
    if event == "masked_height":
        w["evidence"]["height_line_ids"] = [0]
    if event == "erased_height_witness":
        w["evidence"]["height_line_ids"] = []
    if event == "wrong_source":
        w["evidence"]["source"] = "proposal"
    with pytest.raises(ValueError):
        check_projection(p, e, r, f)


def _independent():
    p, e, r, f = _example()
    coords = dict(zip(masks.XY, f.boxes["R01"], strict=True))
    e["independent"] = dict(
        R01=dict(
            source="independent_geometry",
            reason="independent",
            coordinates=coords,
            evidence={"separate": True},
        )
    )
    for head, x in coords.items():
        _set(r["targets"]["regions"][2], head, x)
    return p, e, r, f


def test_separate_blank_slot_grant_is_geometry_only():
    p, e, r, f = _independent()
    before = encode([p, e, r, f.boxes])
    check_projection(p, e, r, f)
    assert before == encode([p, e, r, f.boxes])


@pytest.mark.parametrize(
    "mode",
    [
        "role",
        "chrome",
        "tint",
        "binary",
        "border",
        "entry",
        "box",
        "parent",
        "missing",
        "wrong_source",
        "bad_stamp",
        "moved",
        "missing_output",
        "bound",
        "unsupported",
        "as_integer",
        "negative_zero",
        "bypass",
    ],
)
def test_independent_coordinates_cannot_supply_other_targets(mode):
    p, e, r, f = _independent()
    claim = e["independent"]["R01"]
    token = r["targets"]["regions"][2]
    if mode == "role":
        _set(token, "semantic_role", "shipper")
    if mode == "chrome":
        _set(token, "caption_placement", "none")
    if mode == "tint":
        _set(token, "fill_style", "none")
    if mode == "binary":
        e["borders"]["drawn"]["R01"] = {"left": "cross_section"}
        r["drawn"]["R01"] = {"left": True}
        r["border_present"]["R01"]["left"] = True
    if mode == "border":
        e["borders"]["absent"]["R01"] = {"left": {"source": "open", "reason": "clear"}}
        _set(token, "border_left", "none")
        r["border_present"]["R01"]["left"] = False
    if mode == "entry":
        e["entry"]["R01"] = e["entry"]["R03"]
        for field in ("static_chrome_kind", "caption_placement"):
            _set(token, field, "none")
    if mode == "box":
        e["boxes"]["R01"] = dict(claim, source="allocated_region")
    if mode == "parent":
        for v in (p, r):
            _set(v["targets"]["regions"][2], "semantic_role", "shipper")
    if mode == "missing":
        del claim["coordinates"]["y1"]
        _set(token, "y1", None)
    if mode == "wrong_source":
        claim["source"] = "allocated_region"
    if mode == "bad_stamp":
        claim["evidence"] = {}
    if mode == "moved":
        claim["coordinates"]["y1"] = 0.05
        _set(token, "y1", 0.05)
    if mode == "missing_output":
        _set(token, "y1", None)
    if mode == "bound":
        r["bounds"]["R01"] = dict(x1=0.02)
    if mode == "unsupported":
        del e["independent"]["R01"]
    if mode == "as_integer":
        _set(token, "x1", 0)
    if mode == "negative_zero":
        _set(token, "x1", -0.0)
    if mode == "bypass":
        del e["independent"]
    masks.validate(r["targets"])
    with pytest.raises(ValueError):
        check_projection(p, e, r, f)
