"""Known positions, witnesses and absence are distinct ML observations."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.r38_refine import ml_borders as ml
from scripts.r38_refine.allocation_support import Frame
from scripts.r38_supervision.store import encode, sha


def case(side="left", *, mode="clear_cut"):
    n = 1000
    j = ml.masks.SIDES.index(side)
    rid = "R01"
    box = [0.2, 0.2, 0.8, 0.8]
    image = np.full((n, n, 3), 255, np.uint8)
    page = dict(
        deskew_wh=[n, n],
        deskew_applied=False,
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        source_sha256="b" * 64,
        source_page_index=0,
        raster_sha256="c" * 64,
        width_raw=n,
        height_raw=n,
    )
    extra = mode == "cross_section"
    pos = mode == "bounded_whitespace"
    additions = []
    if pos:
        additions.append(
            dict(
                id=rid,
                side=side,
                source="open",
                evidence=dict(accepted=True, reason=mode, proof=dict(reader_border=False)),
            )
        )
    edges = {
        s: dict(status="no_supported_rule", weight="none", peak_continuity=0, span_px=[210, 790])
        for s in ml.masks.SIDES
    }
    if extra:
        edges[side].update(status="observed", weight="medium")
    r = dict(
        id=rid,
        box_norm_canonical=box.copy(),
        edge_details=edges,
        vlm_borders={side: extra},
        borders={s: e["weight"] for s, e in edges.items()},
    )
    digest = dict(proposal_sha256="a" * 64)
    p = dict(
        **digest,
        deskew_wh=page["deskew_wh"],
        regions=[r],
        pixel_audit=dict(page_bg_lab=[100, 0, 0]),
    )
    bands = {
        s: dict(
            status="weak_or_open",
            paths=[],
            span_px=e["span_px"],
            source_status=e["status"],
            source_weight=e["weight"],
            span_source="original_search",
            center_px=None,
            peak_samples=0,
        )
        for s, e in edges.items()
    }
    m = dict(
        **digest,
        ink=dict(probe_height_px=15),
        rules=dict(
            **digest,
            regions=[dict(id=rid, edges=bands)],
            deskewed_bgr_sha256=sha(memoryview(image)),
            eligible_paths=0,
            excluded_paths={},
        ),
    )

    def source(active):
        hit = dict(
            status=mode,
            weight_mask=False,
            coordinate_mask=True,
            coordinate_norm=box[j],
            weight=None,
            reasons=["physical_weight_unresolved" if extra else "border_unresolved"],
        )
        return dict(
            regions=[dict(id=rid, edges={side: hit if active else dict(status="unresolved")})]
        )

    local = dict(opens=source(not pos and not extra), rules=source(False), more=source(extra))
    o = dict(**digest, local=local, screen=dict(boxes={rid: box.copy()}))
    frame = Frame(
        {rid: box}, frozenset([rid]), frozenset([(rid, side)] if pos else []), {}, frozenset()
    )
    token = {s: None for s in ml.masks.XY}
    token.update({"border_" + s: None for s in ml.masks.SIDES})
    token[ml.masks.XY[j]] = box[j]
    return dict(
        p=p,
        m=m,
        o=o,
        page=page,
        frame=frame,
        image=image,
        trace=dict(positions=additions, drawn={}),
        merged=dict(region_order=[rid], regions=[dict(values=token)]),
    )


def observe(t):
    t["m"]["rules"]["deskewed_bgr_sha256"] = sha(memoryview(t["image"]))
    result = ml.analyze(**t)
    json.dumps(result, allow_nan=False)
    return result


def need(t):
    return ml.needs_assets(*(t[k] for k in ("p", "m", "o", "frame", "merged", "trace")))


@pytest.mark.parametrize("side", ml.masks.SIDES)
@pytest.mark.parametrize("mode", ["clear_cut", "bounded_whitespace"])
def test_open_with_dust_and_crossing(side, mode):
    t = case(side, mode=mode)
    before = deepcopy(t["merged"])
    j = ml.masks.SIDES.index(side)
    view = t["image"] if j % 2 else t["image"].transpose(1, 0, 2)
    y = int(t["frame"].boxes["R01"][j] * 1000)
    view[y, 255] = 0
    view[y - 8 : y + 9, 444:446] = 64
    assert need(t)
    z = observe(t)
    assert z["absent"]["R01"][side]["source"] == mode and not z["drawn"]
    assert t["merged"] == before and ml in ml.modules()


def test_extra_drawn_no_class_no_replacement():
    t = case(mode="cross_section")
    assert not need(t)
    t["image"] = None
    z = ml.analyze(**t)
    assert z["drawn"] == {"R01": {"left": "cross_section"}} and not z["absent"]
    t["trace"]["drawn"] = {"R01": {"left": "paired_raster"}}
    assert not ml.analyze(**t)["drawn"]
    t["trace"]["drawn"] = {}
    t["merged"]["regions"][0]["values"]["border_left"] = "medium"
    assert not ml.analyze(**t)["drawn"]


@pytest.mark.parametrize("value", [254, 246, 236, 16])
@pytest.mark.parametrize(
    "kind", ["dotted", "partial", "continuous", "dash", "diagonal", "double", "fade"]
)
def test_preserve_visible_rule(value, kind):
    t = case()
    view = t["image"][200:800]
    if kind == "continuous":
        view[:, 200] = value
    elif kind == "dotted":
        view[::6, 200] = value
    elif kind == "partial":
        view[150:245, 200] = value
    elif kind == "dash":
        view[np.arange(600) % 20 < 4, 200] = value
    elif kind == "diagonal":
        view[np.arange(600), 198 + np.arange(600) // 150] = value
    elif kind == "double":
        view[:, 198] = value
        view[:, 202] = value
    elif kind == "fade":
        view[np.arange(600) % 10 < 6, 200] = value
    assert not observe(t)["absent"]


@pytest.mark.parametrize(
    "kind",
    [
        "hidden",
        "positive",
        "previous",
        "moved",
        "shift",
        "unknown",
        "inverse",
        "partial",
        "wall",
        "existing",
    ],
)
def test_block_unusable_or_existing(kind):
    t = case()
    r = t["p"]["regions"][0]
    if kind == "hidden":
        t["merged"]["regions"][0]["values"]["x1"] = None
    elif kind == "positive":
        r["vlm_borders"]["left"] = True
    elif kind == "previous":
        t["merged"]["regions"][0]["values"]["border_left"] = "hairline"
    elif kind == "moved":
        t["frame"] = replace(t["frame"], moved=frozenset(["R01"]), eligible=frozenset())
    elif kind == "shift":
        t["o"]["screen"]["boxes"]["R01"][0] = 0.21
    elif kind == "unknown":
        r["vlm_borders"]["left"] = None
    elif kind == "inverse":
        t["m"]["rules"]["regions"][0]["edges"]["left"]["paths"] = [{}]
    elif kind == "partial":
        r["edge_details"]["left"]["peak_continuity"] = 0.25
    elif kind == "wall":
        r["box_norm_canonical"][2] = 0.202
        r["edge_details"]["right"]["status"] = "observed"
    elif kind == "existing":
        t["trace"]["drawn"] = {"R01": {"left": "ruled"}}
    assert not observe(t)["absent"]


def test_native_veto_and_lazy_access():
    t = case()
    vector = dict(
        training_approved=False,
        sha256="b" * 64,
        page_index=0,
        raster_sha256="c" * 64,
        width_raw=1000,
        height_raw=1000,
        frame=dict(pdf_to_raster=[1, 0, 0, 1, 0, 0]),
        objects=[
            dict(
                active=True,
                kind="path",
                clipped=False,
                object_id=[0],
                ctm=[1, 0, 0, 1, 0, 0],
                stroke_width=0.5,
                stroke_rgba=[10, 10, 10, 255],
                dash_array=[1, 9],
                segments=[["M", 200, 205, False], ["L", 200, 790, False]],
            )
        ],
    )
    t["p"]["primitive_sha256"] = sha(encode(vector))
    t["m"]["rules"]["excluded_paths"] = {"dashed": 1}
    with pytest.raises(ValueError, match="vector loader"):
        observe(t)
    calls = []

    def load():
        calls.append(True)
        return vector

    t["vector"] = load
    assert observe(t)["diagnostics"]["native_mark"] == 1 and len(calls) == 1
    t["image"][:, 200] = 0
    assert not observe(t)["absent"] and len(calls) == 1
    t["image"][:, 200] = 255
    vector["objects"].clear()
    with pytest.raises(ValueError, match="Detached border vector"):
        observe(t)


def test_wrong_position_or_asset_raises():
    t = case(mode="cross_section")
    t["o"]["local"]["more"]["regions"][0]["edges"]["left"]["coordinate_norm"] = 0.21
    with pytest.raises(ValueError, match="cross-section"):
        observe(t)
    t = case(mode="bounded_whitespace")
    t["trace"]["positions"] *= 2
    with pytest.raises(ValueError, match="Unbound"):
        observe(t)
    t = case()
    t["image"][0, 0] = 0
    with pytest.raises(ValueError, match="upright"):
        ml.analyze(**t)


@pytest.mark.parametrize("value", [245, 190, 20])
def test_extra_marks_do_not_hide_dots(value):
    t = case()
    t["image"][200:800:5, 200] = value
    t["image"][444:446, 200] = 12
    assert not observe(t)["absent"]
