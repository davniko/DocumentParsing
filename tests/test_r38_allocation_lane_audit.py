"""Cross-check real lane implementations on fictitious pixels and PDF paths."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
from test_r38_allocation_absence import _payment, _tail
from test_r38_allocation_captions import _disputed, _scene
from test_r38_allocation_strokes import _case
from test_r38_allocation_tint import _fixture

from scripts.r38_refine import allocation_lane_audit as lanes
from scripts.r38_refine import allocation_release, masks
from scripts.r38_supervision.store import encode, sha


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("veto", ["mask_track", "mask_presence", None])
def test_close_table_occupancy_only_on_positive_inventory(negative, veto):
    args = _payment() if negative else _tail()
    before = encode(args)
    data = args[4]
    trace = dict(
        absence=lanes.allocation_absence.analyze(*args),
        freight=dict(mask_track=veto == "mask_track", mask_presence=veto == "mask_presence"),
    )
    changes = {}
    audited = lanes.tables(args, trace, changes)
    output = deepcopy(data)
    allocation_release._close(output, trace["absence"], trace["freight"])
    assert encode(output["tables"]) == encode(audited)
    assert changes == ({"has_freight_table": False} if negative and not veto else {})
    if veto:
        assert audited["freight"] == data["tables"]["freight"]
    else:
        start = 0 if negative else 2
        slots = audited["freight"]
        assert slots[:start] == data["tables"]["freight"][:start]
        assert all(t["values"]["used"] is False for t in slots[start:])
        assert all(t["values"]["x_start"] is None for t in slots[start:])
        assert all(t["values"][k] == "[UNUSED]" for t in slots[start:] for k in masks.DIVIDERS)
        if start:
            assert slots[1]["values"]["x_start"] is None
    assert before == encode(args)
    trace["absence"]["tables"]["freight"]["start"] = 1
    with pytest.raises(ValueError, match="table evidence"):
        lanes.tables(args, trace, {})


@pytest.mark.parametrize("mutation", ["prefix", "first", "secondary", "tracks", "control"])
def test_vote_does_not_override_active_or_erased_column(monkeypatch, mutation):
    args = _tail()
    report = lanes.allocation_absence.analyze(*args)
    if mutation == "prefix":
        report["tables"]["freight"]["start"] = 1
    elif mutation == "first":
        report["tables"]["freight"]["start"] = 0
    elif mutation == "secondary":
        report["tables"]["freight"]["start"] = 3
    elif mutation == "tracks":
        args[5] = dict(erased_tracks=["freight"])
    else:
        report["has_freight_table"] = False
    monkeypatch.setattr(lanes.allocation_absence, "analyze", lambda *a: report)
    with pytest.raises(ValueError):
        lanes.tables(
            args, dict(absence=report, freight=dict(mask_track=False, mask_presence=False)), {}
        )


@pytest.mark.parametrize("center", [False, True])
def test_owned_caption_needs_independent_ink_and_polygon(center):
    args, frame, image = _scene(center=center)
    receipt = lanes.allocation_captions.analyze(*args, frame=frame, image=image)
    expected = "top_center" if center else "top_left"
    assert list(lanes.captions(args, frame, receipt)) == [("R01", "caption_placement", expected)]
    for key, value in (
        ("native_idx", 7),
        ("stroke_interval_px", [1, 2]),
        ("polygon_px", [1, 1, 1, 1]),
        ("bounds_px", [2, 3, 4, 5]),
    ):
        fake = deepcopy(receipt)
        fake["R01"]["evidence"][key] = value
        with pytest.raises(ValueError):
            list(lanes.captions(args, frame, fake))
    receipt["R01"]["value"] = "top_left" if center else "top_center"
    with pytest.raises(ValueError):
        list(lanes.captions(args, frame, receipt))


def _stroke_case(*, missing=False, side="left"):
    t = _case(side, missing=missing)
    positions = t["positions"]
    report = lanes.allocation_strokes.analyze(**t)
    if missing:
        positions[0]["evidence"].update(report["regions"][0]["profile"])
    args = t["p"], t["m"], t["o"], {}, t["data"], None, None, t["page"]
    trace = dict(strokes=report, positions=positions)
    return t, trace, lambda: list(lanes.strokes(args, t["frame"], trace, lambda: t["vector"]))


@pytest.mark.parametrize("side", masks.SIDES)
@pytest.mark.parametrize("missing", [True, False])
def test_true_stroke_uses_native_vector_and_one_supported_position(side, missing):
    t, trace, read = _stroke_case(missing=missing, side=side)
    assert read() == [("R01", "border_" + side, "thin")]
    t["vector"]["objects"][0]["stroke_width"] = 0.1
    with pytest.raises(ValueError, match="Detached drawing"):
        read()
    assert trace["strokes"]["regions"][0]["weight"] == "thin"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["positions"][0].update(source="open"),
        lambda r: r["positions"][0]["evidence"].update(supported_px=739),
        lambda r: r["strokes"]["regions"][0].update(weight="hairline"),
        lambda r: r["strokes"]["regions"][0].update(width_px=5.0),
        lambda r: r["strokes"]["regions"][0].update(source="paired_raster"),
        lambda r: r["strokes"]["regions"][0].update(id="R02"),
        lambda r: r["strokes"]["regions"][0]["paths"][0].update(object_id=[1]),
        lambda r: r["strokes"]["regions"][0]["profile"].update(run_center_px=42.0),
        lambda r: r["strokes"]["regions"][0]["profile"].update(supported_px=7),
        lambda r: r["strokes"]["regions"].clear(),
        lambda r: r["strokes"]["diagnostics"].clear(),
        lambda r: r.update(strokes=None),
    ],
)
def test_substituted_stroke_or_new_whitespace_rejected(mutation):
    _, trace, read = _stroke_case(missing=True)
    mutation(trace)
    with pytest.raises(ValueError):
        read()


def test_positive_binary_only_where_weight_is_missing():
    v = dict(
        x1=0.1,
        y1=0.2,
        x2=0.3,
        y2=0.4,
        border_left=None,
        border_top=None,
        border_right="thin",
        border_bottom=None,
    )
    data = dict(region_order=["R01"], regions=[dict(values=v)])
    frame = NS(boxes={"R01": [0.1, 0.2, 0.3, 0.4]}, eligible={"R01"})
    prior = {s: dict(status="unresolved") for s in masks.SIDES}
    prior["left"].update(
        status="paired_raster",
        weight_mask=False,
        coordinate_mask=True,
        coordinate_norm=0.1,
        weight=None,
        reasons=["physical_weight_unresolved"],
    )
    o = dict(local=dict(rules=dict(regions=[dict(id="R01", edges=prior)])))
    pos = [
        dict(id="R01", side=side, source=source)
        for side, source in (("top", "open"), ("right", "ruled"), ("bottom", "ruled"))
    ]
    trace = dict(positions=pos, drawn=dict(R01=dict(left="paired_raster", bottom="ruled")))
    assert lanes.drawn(data, frame, o, trace) == {"R01": {"left": True, "bottom": True}}
    for side in ("top", "right"):
        edited = deepcopy(trace)
        edited["drawn"]["R01"][side] = "ruled"
        with pytest.raises(ValueError):
            lanes.drawn(data, frame, o, edited)
    prior["left"]["coordinate_norm"] = 0.2
    with pytest.raises(ValueError):
        lanes.drawn(data, frame, o, trace)


def _tint_case(tmp_path, mode, header):
    base, kw, image = _fixture(tmp_path, mode=mode, header=header)
    m, p, o, page, data = base
    args = p, m, o, m, data, None, None, page
    frame = NS(moved=set())
    t = lanes.allocation_tint.analyze(*base, **kw, image=image)
    return t, lambda: list(lanes.tints(args, frame, None, t))


@pytest.mark.parametrize(
    "mode,header,expected",
    [
        ("solid", False, "light_tint"),
        ("solid", True, "shaded_header"),
        ("drift", True, "shaded_header"),
        ("blue", True, "shaded_header"),
        ("asymmetric", True, "shaded_header"),
        ("reordered", False, "light_tint"),
        ("patchy", True, None),
        ("partial", True, None),
        ("obstructed", True, None),
        ("flanks", True, None),
    ],
)
def test_header_subset_is_never_a_full_panel(tmp_path, mode, header, expected):
    t, read = _tint_case(tmp_path, mode, header)
    assert read() == ([("R01", "fill_style", expected)] if expected else [])
    if mode == "partial":
        t["partial_panels"][0]["mask"] = True
        _reseal(t)
        with pytest.raises(ValueError):
            read()


def _reseal(t):
    del t["observation_sha256"]
    t["observation_sha256"] = sha(encode(t))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda x: x.update(role_resolved=False),
        lambda x: x.update(prior_sha256="b" * 64),
        lambda x: x.update(fill_style="light_tint"),
        lambda x: x.update(mask=False),
        lambda x: x.update(index=2),
        lambda x: x["proof"].update(interior_px=[0, 0, 1, 1]),
        lambda x: x["proof"].update(delta_e=0),
        lambda x: x["proof"]["support"].update(square_min=0),
        lambda x: x["proof"]["support"].update(vertical_band_min=1),
        lambda x: x["proof"]["flanks"]["left"].update(majority=False),
    ],
)
def test_invalid_tint_cannot_be_resealed(tmp_path, mutation):
    t, read = _tint_case(tmp_path, "solid", True)
    mutation(t["regions"][0])
    _reseal(t)
    with pytest.raises(ValueError):
        read()


@pytest.mark.parametrize(
    "bad",
    [
        dict(low_lab8=[0, 128, 128], high_lab8=[0, 128, 135]),
        dict(low_lab8=[9, 128, 128], high_lab8=[8, 128, 128]),
        dict(low_lab8=[0, 128, 128], high_lab8=[0, 135, 128], extra=0),
        dict(low_lab8=[-1, 128, 128], high_lab8=[1, 128, 128]),
        dict(low_lab8=[False, 128, 128], high_lab8=[1, 128, 128]),
        dict(low_lab8=[10, 130, 130], high_lab8=[14, 132, 132]),
    ],
)
def test_tint_bounds_are_checked_against_the_stated_center(tmp_path, bad):
    t, read = _tint_case(tmp_path, "asymmetric", True)
    t["regions"][0]["proof"]["lab_bounds"] = bad
    _reseal(t)
    with pytest.raises(ValueError):
        read()


def test_observed_tint_bounds_must_stay_away_from_paper():
    interval = dict(low_lab8=[230, 128, 128], high_lab8=[242, 128, 128])
    with pytest.raises(ValueError, match="contrast"):
        lanes._diameter(interval, [230 * 100 / 255, 0, 0], [100, 0, 0])


def test_only_independently_verified_existing_left_may_be_masked():
    args, frame, image = _disputed()
    before = deepcopy(args[4])
    receipt = lanes.allocation_captions.withhold(*args, frame=frame, image=image)
    assert list(lanes.captions(args, frame, receipt, veto=True)) == [
        ("R01", "caption_placement", None)
    ]
    assert args[4] == before
    with pytest.raises(ValueError):
        list(lanes.captions(args, frame, receipt))
    for edit in [
        lambda q: q.update(value="top_center"),
        lambda q: q.update(reason="paired_fixed_line_and_visible_ink"),
        lambda q: q["evidence"].update(stroke_interval_px=[53, 110]),
        lambda q: q["evidence"].update(stroke_interval_px=[53, 1530]),
        lambda q: q["evidence"].update(native_idx=2),
    ]:
        fake = deepcopy(receipt)
        edit(fake["R01"])
        with pytest.raises(ValueError):
            list(lanes.captions(args, frame, fake, veto=True))
    args[4]["regions"][0]["values"]["x1"] = None
    with pytest.raises(ValueError):
        list(lanes.captions(args, frame, receipt, veto=True))
