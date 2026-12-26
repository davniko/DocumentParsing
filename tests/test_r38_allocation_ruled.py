"""Conservative position recovery does not assign a border class or shift a wall."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.r38_refine import allocation_ruled as ar


def case(side="left", *, status="observed", weight="thin", value=232):
    j = ar.SIDES.index(side)
    image = np.full((1600, 1600, 3), 255, np.uint8)
    box = [0.25, 0.25, 0.75, 0.75]
    x = int(box[j] * 1600)
    view = image if j % 2 else image.transpose(1, 0, 2)
    view[x - 1 : x + 1, 400:1200] = value
    edge = dict(status=status, span_px=[414, 1186], weight=weight)
    if status == "observed":
        edge.update(canonical_px=x, measured_px=x, width_px=2, support_px=772)
    r = dict(
        id="R01",
        vlm_borders={side: True},
        borders={side: weight},
        box_norm_canonical=box,
        box_norm_raw_vlm=box.copy(),
        edge_details={side: edge},
        static_line_ids=[0],
        clerk_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_ids=[],
    )
    band = dict(
        query_px=x,
        source_status=status,
        source_weight=weight,
        span_px=[414, 1186],
        span_source="original_search",
        status="weak_or_open",
        paths=[],
        center_px=None,
    )
    digest = dict(proposal_sha256="b" * 64)
    p = dict(**digest, deskew_wh=[1600, 1600], regions=[r], form_style="full_ruled")
    m = dict(
        **digest, rules=dict(**digest, regions=[dict(id="R01", edges={side: band})], rectangles=[])
    )
    o = dict(**digest, screen=dict(boxes={"R01": box}))
    page = dict(deskew_wh=[1600, 1600], deskew_applied=False)
    args = dict(
        p=p,
        m=m,
        o=o,
        page=page,
        image=image,
        boxes={"R01": box.copy()},
        requested={("R01", side)},
        eligible={"R01"},
    )
    return args, r, edge, band


def inspect(case):
    values = ar.analyze(**case)
    assert set(values) == case["requested"]
    (out,) = values.values()
    assert type(out["accepted"]) is bool and out["reason"]
    assert not ({"weight", "border", "border_class", "coordinate_norm"} & out.keys())
    json.dumps(out, allow_nan=False)
    return out


@pytest.mark.parametrize("side", ar.SIDES)
def test_faint_continuous_with_scanner_breaks(side):
    sample, r, _, _ = case(side)
    vertical = side in ("left", "right")
    view = sample["image"].transpose(1, 0, 2) if vertical else sample["image"]
    view[:, ::4] = 255
    before = deepcopy(r)
    result = inspect(sample)
    assert result["accepted"] and result["reason"] == "directional_center"
    assert result["supported_px"] < result["closed_px"] == result["length_px"]
    assert result["spread_px"] == 0 and r == before


def test_width_conflict_is_irrelevant_only_for_one_shared_center():
    sample, _, e, a = case(value=40)
    e.update(
        vector_conflict="multiple_widths", vector_matches=[dict(offset_px=0), dict(offset_px=0.2)]
    )
    a.update(paths=[dict(center_px=400), dict(center_px=400.2)], status="dark_band", center_px=400)
    result = inspect(sample)
    assert result["accepted"] and result["reason"] == "inverse_band_center"
    a["paths"][1]["center_px"] = 401.01
    assert inspect(sample)["reason"] == "displaced_rule"


@pytest.mark.parametrize("source", ["no_supported_rule", "ambiguous_line_support"])
def test_open_or_ambiguous_search_needs_independent_positive_band(source):
    sample, r, _, a = case(
        status=source, weight="none" if source == "no_supported_rule" else None, value=40
    )
    assert not inspect(sample)["accepted"]
    a.update(status="dark_band", center_px=400)
    assert inspect(sample)["accepted"]
    a["center_px"] = 402
    assert not inspect(sample)["accepted"]
    a["center_px"] = 400
    r["vlm_borders"]["left"] = False
    assert not inspect(sample)["accepted"]


def test_separate_rails_are_not_one_stripe():
    sample, *_ = case(value=20)
    sample["image"][400:1200, 402:403] = 40
    assert inspect(sample)["reason"] == "multiple_stripes"


def test_periodic_requires_two_periodic_measurements():
    sample, _, e, a = case(weight="dashed", value=10)
    assert not inspect(sample)["accepted"]
    sample["image"][np.arange(1600) % 12 >= 6] = 255
    assert inspect(sample)["reason"] == "periodic_center"
    a["source_weight"] = e["weight"] = sample["p"]["regions"][0]["borders"]["left"] = "thin"
    assert not inspect(sample)["accepted"]


def test_multiple_ocr_matched_rectangles_veto_large_displacements():
    sample, r, *_ = case()
    r["box_norm_raw_vlm"][0] = 0.27
    assert inspect(sample)["reason"] == "unconfirmed_large_snap"
    rects = sample["m"]["rules"]["rectangles"]
    rects.append(dict(native_centers=[1], box_px=[400, 400, 1200, 1200]))
    assert not inspect(sample)["accepted"]
    rects.append(dict(native_centers=[0], box_px=[400, 400, 1200, 1200]))
    assert inspect(sample)["accepted"]
    rects.append(dict(native_centers=[0], box_px=[411, 400, 1200, 1200]))
    assert inspect(sample)["reason"] == "competing_rectangle"


@pytest.mark.parametrize(
    "mode",
    [
        "blank",
        "offset",
        "panel",
        "step",
        "partial",
        "twisted",
        "halo",
        "watermark",
        "weak",
        "multiple",
        "inactive",
        "changed",
        "overlay",
        "conflict",
        "foreign",
    ],
)
def test_negative_controls(mode):
    sample, r, e, a = case(value=25)
    im = sample["image"]
    if mode == "blank":
        im.fill(255)
    elif mode == "offset":
        sample["image"] = np.roll(im, 2, axis=1)
    elif mode == "panel":
        im[:, 395:405] = 0
    elif mode == "step":
        im[:, :400] = 100
        im[:, 400:] = 255
    elif mode == "partial":
        im[730:1100] = 255
    elif mode == "twisted":
        im[735:] = np.roll(im[735:], 3, axis=1)
    elif mode == "halo":
        im[:, 390:410] = 255
        im[:, 409] = 0
    elif mode == "watermark":
        im.fill(255)
        im[np.arange(400, 1200), np.arange(400, 1200)] = 0
    elif mode == "weak":
        e["support_px"] = 300
    elif mode == "multiple":
        a["status"] = "multiple_bands"
    elif mode == "inactive":
        sample["eligible"].clear()
    elif mode == "changed":
        sample["boxes"]["R01"][2] = 0.79
    elif mode == "overlay":
        sample["p"]["form_style"] = "borderless_overlay"
    elif mode == "conflict":
        e["vector_conflict"] = "dash"
    elif mode == "foreign":
        r["vlm_borders"]["left"] = None
    assert not inspect(sample)["accepted"]


def test_unbound_inputs_fail_closed():
    sample, _, e, _ = case()
    sample["requested"].add(("R02", "right"))
    with pytest.raises(ValueError, match="Unknown"):
        ar.analyze(**sample)
    sample["requested"].remove(("R02", "right"))
    e["span_px"][0] += 1
    with pytest.raises(ValueError, match="extent"):
        ar.analyze(**sample)
    sample["m"]["proposal_sha256"] = "bad"
    with pytest.raises(ValueError, match="inputs"):
        ar.analyze(**sample)


def test_regular_intersections_are_not_ink_gaps():
    sample, *_ = case(weight="dashed", value=10)
    sample["image"][np.arange(1600) % 12 >= 6] = 10
    result = inspect(sample)
    assert not result["accepted"]
    assert result["reason"] == "intersections_or_uncertain_gaps"
