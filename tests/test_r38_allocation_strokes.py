"""Stroke weights need independent evidence even on an already measured center."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.r38_refine import allocation_strokes as strokes
from scripts.r38_refine.allocation_support import Frame
from scripts.r38_supervision.store import encode, sha


def _clip(low, high):
    return [
        ["M", low, 0, False],
        ["L", high, 0, False],
        ["L", high, 800, False],
        ["L", low, 800, True],
    ]


def _case(side="left", *, missing=False, points=0.75, weak=False):
    size = 1600
    j = strokes.masks.SIDES.index(side)
    axis = j % 2
    rid = "R01"
    box = [0.25, 0.25, 0.75, 0.75]
    x = size * box[j]
    image = np.full((size, size, 3), 255, np.uint8)
    view = image if axis else image.transpose(1, 0, 2)
    view[int(x) - 1 : int(x) + 1, 400:1200] = 232 if weak else 10
    page = dict(
        source_sha256="b" * 64,
        source_page_index=0,
        raster_sha256="c" * 64,
        width_raw=size,
        height_raw=size,
        deskew_wh=[size, size],
        deskew_applied=False,
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
    )

    def op(name, z):
        return [name, *(([z, x / 2]) if axis else ([x / 2, z])), False]

    path = dict(
        kind="path",
        active=True,
        object_id=[0],
        clipped=True,
        clips_parent=[_clip(20, 780)],
        stroked=True,
        fill_mode=0,
        ctm=[1, 0, 0, 1, 0, 0],
        dash_array=[],
        stroke_rgba=[10, 10, 10, 255],
        stroke_width=points,
        segments=[op("M", 200), op("L", 600)],
    )
    vector = dict(
        training_approved=False,
        owner="a",
        source_kind="pdf",
        review_reasons=[],
        counts={},
        sha256=page["source_sha256"],
        page_index=0,
        raster_sha256=page["raster_sha256"],
        width_raw=size,
        height_raw=size,
        frame=dict(pdf_to_raster=[2, 0, 0, 2, 0, 0], raster_to_pdf=[0.5, 0, 0, 0.5, 0, 0]),
        objects=[path],
    )
    proof = dict(proposal_sha256="a" * 64)
    e = dict(
        status="observed",
        weight="thin",
        vector_matches=[
            dict(object_id=[0], offset_px=0, width_pt=points, clipped=True, dashed=False)
        ],
        span_px=[420, 1180],
        support_px=760,
        width_px=2,
        measured_px=x,
        canonical_px=x,
    )
    band = dict(
        status="weak_or_open" if weak else "dark_band",
        paths=[],
        band_px=[x - 1, x + 1],
        center_px=x,
        query_px=x,
        source_status="observed",
        source_weight="thin",
        span_px=e["span_px"].copy(),
        span_source="original_search",
    )
    r = dict(
        id=rid, box_norm_canonical=box.copy(), edge_details={side: e}, vlm_borders={side: True}
    )
    p = dict(
        **proof,
        deskew_wh=page["deskew_wh"],
        form_style="full_ruled",
        deskew_applied=False,
        raster_only=False,
        split_binding=dict(owner="a"),
        regions=[r],
        primitive_sha256=sha(encode(vector)),
    )
    m = dict(
        **proof,
        rules=dict(
            **proof,
            regions=[dict(id=rid, edges={side: band})],
            deskewed_bgr_sha256=sha(memoryview(image)),
        ),
    )
    prior = dict(
        status="unresolved" if missing else "paired_raster",
        weight_mask=False,
        coordinate_mask=not missing,
    )
    boxes = {rid: box}
    o = dict(
        **proof,
        screen=dict(boxes=deepcopy(boxes)),
        local=dict(rules=dict(regions=[dict(id=rid, edges={side: prior})])),
    )
    frame = Frame(
        boxes, frozenset([rid]), frozenset([(rid, side)] if missing else []), {}, frozenset()
    )
    token = dict(mask={"border_" + s: s != side for s in strokes.masks.SIDES}, values={})
    token["mask"][strokes.masks.XY[j]] = not missing
    token["values"][strokes.masks.XY[j]] = None if missing else box[j]
    data = dict(region_order=[rid], regions=[token])
    positions = (
        [dict(id=rid, side=side, source="ruled", evidence=dict(accepted=True))] if missing else []
    )
    return dict(
        p=p,
        m=m,
        o=o,
        page=page,
        image=image,
        data=data,
        positions=positions,
        frame=frame,
        vector=vector,
    )


def _observe(t):
    t["p"]["primitive_sha256"] = sha(encode(t["vector"]))
    t["m"]["rules"]["deskewed_bgr_sha256"] = sha(memoryview(t["image"]))
    result = strokes.analyze(**t)
    json.dumps(result, allow_nan=False)
    return result["regions"]


def _need(t):
    return strokes.needs_assets(*(t[k] for k in ["p", "m", "o", "frame", "data"]))


@pytest.mark.parametrize("side", strokes.masks.SIDES)
@pytest.mark.parametrize("missing", [True, False])
def test_local_clip(side, missing):
    t = _case(side, missing=missing, weak=missing)
    before = deepcopy(t["data"])
    assert _need(t)
    (out,) = _observe(t)
    assert out["weight"] == "thin" and out["side"] == side
    assert out["source"] == ("ruled" if missing else "paired_raster")
    assert out["clipped_paths"] == 1 and t["data"] == before
    assert strokes in strokes.modules()


@pytest.mark.parametrize(
    ("points", "expected"), [(0, "hairline"), (0.5, "hairline"), (0.62, "thin"), (1.15, "medium")]
)
def test_identical_raster_is_not_an_identifiable_stroke(points, expected):
    t = _case(points=points)
    (item,) = _observe(t)
    assert item["weight"] == expected
    t["vector"]["objects"].clear()
    assert not _observe(t)


def test_periodic_needs_dashes_in_both_pdf_and_raster():
    t = _case(missing=True, weak=True)
    t["vector"]["objects"][0]["dash_array"] = [3, 3]
    assert not _observe(t)
    e = t["p"]["regions"][0]["edge_details"]["left"]
    e["weight"] = "dashed"
    e["vector_matches"][0]["dashed"] = True
    t["m"]["rules"]["regions"][0]["edges"]["left"]["source_weight"] = "dashed"
    assert not _observe(t)
    t["image"][np.arange(1600) % 12 >= 6, :, :] = 255
    assert _observe(t)[0]["weight"] == "dashed"


def test_recover_contiguous_fragments_and_tight_overdraw_only():
    t = _case(points=0.75)
    a = t["vector"]["objects"][0]
    b = deepcopy(a)
    b["object_id"] = [1]
    t["vector"]["objects"].append(b)
    a["segments"][1][2] = 400
    b["segments"][0][2] = 400
    assert _observe(t)[0]["reason"] == "coherent_paths"
    b["segments"][0][2] = 401
    assert not _observe(t)
    b["segments"][0][2] = 200
    for op in b["segments"]:
        op[1] += 0.125
    assert _observe(t)[0]["weight"] == "thin"
    for op in b["segments"]:
        op[1] += 0.3
    assert not _observe(t)  # combined class changed
    for op in b["segments"]:
        op[1] -= 0.425
    b["stroke_width"] = 0.8
    assert not _observe(t)


def test_parent_clip_must_contain_full_local_stripe():
    t = _case()
    a = t["vector"]["objects"][0]
    a.update(object_id=[0, 0], ctm=[1, 0, 0, 1, 100, 0], clips_parent=[_clip(90, 110)])
    for op in a["segments"]:
        op[1] -= 100
    parent = dict(
        object_id=[0], active=True, kind="form", ctm=a["ctm"], clips_parent=[_clip(187, 213)]
    )
    t["vector"]["objects"].append(parent)
    assert _observe(t)
    parent["clips_parent"] = [_clip(198, 200)]
    assert not _observe(t)
    parent["clips_parent"] = [_clip(187, 213)]
    a["clips_parent"] = [_clip(90, 100)]
    assert not _observe(t)


@pytest.mark.parametrize(
    "mode",
    [
        "blank",
        "offset",
        "split",
        "weak",
        "different",
        "alpha",
        "wrong_ink",
        "trimmed",
        "partial",
        "skew",
        "mixed",
        "text_clip",
        "device",
        "deskew",
        "ambiguous",
        "missing",
        "open",
        "borderless",
        "moved",
        "prior",
        "unverified",
    ],
)
def test_negative_controls(mode):
    t = _case(missing=mode in ("open", "missing"))
    e = t["p"]["regions"][0]["edge_details"]["left"]
    obj = t["vector"]["objects"][0]
    if mode == "blank":
        t["image"][:] = 255
    elif mode == "offset":
        t["image"] = np.roll(t["image"], 2, axis=1)
    elif mode == "split":
        t["image"][:, 403:404] = 20
    elif mode == "weak":
        e["support_px"] = 300
    elif mode == "different":
        e["corroborated_pt"] = 0.5
    elif mode == "alpha":
        obj["stroke_rgba"][3] = 100
    elif mode == "wrong_ink":
        obj["stroke_rgba"] = [255] * 4
    elif mode == "trimmed":
        obj["clips_parent"] = [_clip(200, 201)]
    elif mode == "partial":
        obj["segments"][1][2] = 520
    elif mode == "skew":
        obj["segments"][0][1] += 0.1
    elif mode == "mixed":
        obj["fill_mode"] = 1
    elif mode == "text_clip":
        t["vector"]["counts"]["text_clip"] = 1
    elif mode == "device":
        obj.update(stroke_width=0)
        e["width_px"] = 3
    elif mode == "deskew":
        t["p"]["deskew_applied"] = True
    elif mode == "ambiguous":
        e["vector_conflict"] = "multiple_widths"
    elif mode == "missing":
        t["positions"] = []
    elif mode == "open":
        t["positions"][0]["source"] = "open"
    elif mode == "borderless":
        t["p"]["form_style"] = "borderless_overlay"
    elif mode == "moved":
        t["frame"] = replace(t["frame"], eligible=frozenset(), moved=frozenset(["R01"]))
    elif mode == "prior":
        t["data"]["regions"][0]["mask"]["border_left"] = True
    elif mode == "unverified":
        t["vector"]["review_reasons"] = ["bad_primitive"]
    assert not _observe(t)


def test_reject_detached_inputs():
    t = _case()
    t["image"][1, 1] = 0
    with pytest.raises(ValueError, match="Changed upright"):
        strokes.analyze(**t)
    t = _case()
    t["vector"]["objects"].clear()
    with pytest.raises(ValueError, match="Detached drawing"):
        strokes.analyze(**t)
    t = _case(missing=True)
    t["positions"] *= 2
    with pytest.raises(ValueError, match="Unbound"):
        strokes.analyze(**t)
