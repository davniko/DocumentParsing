"""One-side physical evidence without a document fixture or live data."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.r38_refine import masks, verified_rules
from scripts.r38_supervision.store import encode, sha
from scripts.r38_v2 import geometry as g


def _band(x, object_id):
    return dict(
        status="dark_band",
        pdf_status="corroborated",
        center_px=x,
        band_px=[x - 1, x + 1],
        span_px=[300, 700],
        peak_samples=400,
        paths=[
            dict(
                center_px=x,
                weight="thin",
                width_px=2,
                width_pt=1,
                witnesses=[dict(object_id=[object_id], span_px=[300, 700])],
            )
        ],
    )


def _sample(monkeypatch, j=3):
    axis, lateral = j % 2, 1 - j % 2
    k = (j + 2) % 4
    field, side = masks.XY[j], masks.SIDES[j]
    facing = masks.SIDES[k]
    coords = [300, 300, 700, 700]
    old = [x / 1000 for x in coords]
    old[j] += 0.01 if j < 2 else -0.01
    boxes = {"own": old}
    edge = dict(
        status="no_supported_rule", weight="none", search_px=[301, 320] if j < 2 else [680, 699]
    )
    r = dict(
        id="own",
        edge_details={side: edge},
        vlm_borders={side: True},
        ownership_confidence_mask={"0": "paired"},
    )
    rect = dict(
        box_px=coords,
        all_pdf_corroborated=True,
        native_centers=[0],
        edges={s: _band(coords[i], i) for i, s in enumerate(masks.SIDES)},
        dimensions={d: dict(status="observed") for d in ("width", "height")},
    )
    obs = dict(regions=[], rectangles=[verified_rules._rectangle(0, rect, [1000, 1000])])
    rules = dict(regions=[], rectangles=[rect])
    present = {"own": {side: None}}
    for peer, lo, hi in [("west", 0.3, 0.5), ("east", 0.5, 0.7)]:
        other = [None] * 4
        other[lateral], other[lateral + 2] = lo, hi
        other[k] = coords[j] / 1000
        other[j] = 0.1 if j < 2 else 0.9
        boxes[peer] = other
        present[peer] = {facing: True}
        rules["regions"].append(dict(id=peer, edges={facing: _band(coords[j], j)}))
        obs["regions"].append(
            dict(
                id=peer,
                edges={
                    facing: dict(
                        status="pdf_and_raster", coordinate_mask=True, coordinate_norm=other[k]
                    )
                },
            )
        )
    frame = SimpleNamespace(boxes=boxes, eligible=set(boxes), centers={"own": [0.5] * 4})
    values = dict(zip(masks.XY, old, strict=True))
    values[field] = values["border_" + side] = None
    mask = {k: v is not None for k, v in values.items()}
    mask.update(semantic_role=True, region_kind=True)
    order = ["east", "own", "west"]
    slots = [dict(values=dict(zip(masks.XY, boxes[key], strict=True))) for key in order]
    slots[1] = dict(values=values, mask=mask)
    targets = {"regions": slots, "region_order": order}
    ml = dict(
        targets=targets,
        field_supervision_approved=True,
        training_approved=False,
        proposal_sha256="signed",
        bounds={"own": {field: 0.5}},
        border_present=present,
    )
    image = np.full((1000, 1000, 3), 255, np.uint8)
    view = image if axis else image.transpose(1, 0, 2)
    view[coords[j] - 1 : coords[j] + 1, 300:700] = 0
    rules["deskewed_bgr_sha256"] = sha(memoryview(image))
    glyph = dict(
        active=True,
        clipped=False,
        render_mode=0,
        kind="text",
        text="private",
        quad_raster=[[480, 480], [520, 480], [520, 520], [480, 520]],
    )
    vector = dict(objects=[glyph])
    line = dict(
        id="own",
        native_idx=0,
        polygon_box_px=[480, 480, 520, 520],
        pdf_status="exact_sequence",
        unaligned_objects=[],
        runs=[dict(object_index=0)],
    )
    native = dict(deskew_wh=[1000, 1000], deskew_applied=False, deskew_M_fwd=[[1, 0, 0], [0, 1, 0]])
    page = SimpleNamespace(
        source=SimpleNamespace(vec={"k": vector}),
        key="k",
        manifest={"role": "F"},
        proposal=dict(
            regions=[r],
            role="F",
            reader_errors=[],
            proposal_sha256="signed",
            primitive_sha256=sha(encode(vector)),
        ),
        ml=ml,
        ml_trace=dict(diagnostics=dict(box_veto={"own": g._VETO})),
        local={"targets": targets},
        local_trace=None,
        measurement=dict(rules=rules, typography={"lines": [line]}),
        observation={"local": dict(rules=obs)},
        native=native,
        image=image,
    )
    shape = (None, np.array([[480.0, 480.0, 520.0, 520.0]]), np.full((1, 4), 500.0))
    monkeypatch.setattr(g.allocation_support, "prepare", lambda *a: frame)
    monkeypatch.setattr(g.extents, "_geometry", lambda p: shape)
    return page, frame


@pytest.mark.parametrize("j", range(4))
def test_exact_one_side_both_neighbors_no_mutation(monkeypatch, j):
    page, frame = _sample(monkeypatch, j)
    original = deepcopy((page.ml, page.proposal, frame.boxes))
    (claim,) = g.claims(page)
    assert claim.path == ("region", "own", masks.XY[j])
    assert claim.value == (0.3 if j < 2 else 0.7)
    assert claim.witness["native_ids"] == [0]
    assert set(claim.witness["anchors"]) == {"west", "east"}
    assert claim.witness["profile"]["supported_px"] == 400
    assert b"private" not in encode(claim.witness)
    assert (page.ml, page.proposal, frame.boxes) == original
    assert list(g.claims(page)) == [claim]


@pytest.mark.parametrize(
    "defect",
    [
        "held",
        "rider",
        "different_veto",
        "untyped",
        "two_missing",
        "placement",
        "no_centers",
        "no_read",
        "inside_search",
        "ambiguous_compartment",
        "no_pdf",
        "wrong_membership",
        "other_position",
        "unissued_peer",
        "peer_blocked",
        "different_path",
        "gap",
        "collision",
        "barrier",
        "no_pixels",
        "inexact",
        "missing_lines",
        "outside_text",
        "additional_text",
        "hidden_text",
        "opaque_foreign",
        "restricted",
        "short_path",
        "no_single_path",
    ],
)
def test_reject_weak_evidence(monkeypatch, defect):
    page, frame = _sample(monkeypatch)
    rect = page.measurement["rules"]["rectangles"][0]
    region = page.proposal["regions"][0]
    mask = page.ml["targets"]["regions"][1]["mask"]
    if defect == "held":
        page.ml = None
    elif defect == "rider":
        page.manifest["role"] = "R"
    elif defect == "restricted":
        page.ml_trace["diagnostics"] = {"restricted": {}}
    elif defect == "different_veto":
        page.ml_trace["diagnostics"]["box_veto"]["own"] = "overlapping_peer"
    elif defect == "untyped":
        mask["semantic_role"] = False
    elif defect == "two_missing":
        mask["x2"] = False
    elif defect == "placement":
        frame.eligible.remove("own")
    elif defect == "no_centers":
        frame.centers.clear()
    elif defect == "no_read":
        region["vlm_borders"]["bottom"] = False
    elif defect == "inside_search":
        region["edge_details"]["bottom"]["search_px"][1] = 700
    elif defect == "ambiguous_compartment":
        page.measurement["rules"]["rectangles"].append(rect)
    elif defect == "no_pdf":
        rect["all_pdf_corroborated"] = False
    elif defect == "wrong_membership":
        rect["native_centers"] = [0, 1]
    elif defect == "other_position":
        frame.boxes["own"][0] = page.ml["targets"]["regions"][1]["values"]["x1"] = 0.302
    elif defect == "unissued_peer":
        page.ml["border_present"]["east"]["top"] = None
    elif defect == "peer_blocked":
        frame.eligible.remove("east")
    elif defect == "different_path":
        page.measurement["rules"]["regions"][0]["edges"]["top"] = _band(700, 20)
    elif defect == "short_path":
        bands = [rect["edges"]["bottom"]] + [
            item["edges"]["top"] for item in page.measurement["rules"]["regions"]
        ]
        for b in bands:
            b["paths"][0]["witnesses"][0]["span_px"] = [300, 698]
    elif defect == "no_single_path":
        added = dict(object_id=[42], span_px=[300, 700])
        rect["edges"]["bottom"]["paths"][0]["witnesses"].append(added)
        edge = page.measurement["rules"]["regions"][0]["edges"]["top"]
        edge["paths"][0]["witnesses"] = [added]
    elif defect == "gap":
        frame.boxes["west"][2] = 0.499999999
        page.ml["targets"]["regions"][2]["values"]["x2"] = None
    elif defect == "collision":
        frame.boxes["east"][1] = 0.699999999
        page.ml["targets"]["regions"][0]["values"]["y1"] = 0.699999999
    elif defect in ("barrier", "no_pixels"):
        if defect == "barrier":
            page.image[692, 480] = 254
        else:
            page.image.fill(255)
        page.measurement["rules"]["deskewed_bgr_sha256"] = sha(memoryview(page.image))
    elif defect == "inexact":
        page.measurement["typography"]["lines"][0]["pdf_status"] = "ambiguous"
    elif defect == "missing_lines":
        page.measurement["typography"]["lines"].clear()
    else:
        vec = page.source.vec["k"]
        if defect == "outside_text":
            vec["objects"][0]["quad_raster"][1][0] = 700
        elif defect == "hidden_text":
            vec["objects"][0]["render_mode"] = 3
        elif defect == "opaque_foreign":
            vec["objects"].append(dict(vec["objects"][0], text=""))
        else:
            assert defect == "additional_text"
            vec["objects"].append(vec["objects"][0])
        page.proposal["primitive_sha256"] = sha(encode(vec))
    assert not list(g.claims(page))


@pytest.mark.parametrize(
    "defect", ["bound", "position", "observation", "vector", "image", "permission"]
)
def test_detached_inputs_are_errors(monkeypatch, defect):
    page, _ = _sample(monkeypatch)
    if defect == "bound":
        page.ml["bounds"]["own"]["y2"] = 0.51
    elif defect == "position":
        page.ml["targets"]["regions"][1]["values"]["x1"] = 0.301
    elif defect == "observation":
        page.observation["local"]["rules"]["rectangles"][0] = {}
    elif defect == "vector":
        page.proposal["primitive_sha256"] = "changed"
    elif defect == "image":
        page.image[0, 0] = 0
    else:
        page.ml["field_supervision_approved"] = False
    with pytest.raises(ValueError):
        list(g.claims(page))


def test_no_center_reassignment_or_foreign_spill():
    box = np.array([100.0, 100.0, 200.0, 200.0])
    c = SimpleNamespace(native=(0,))
    env = np.array([[99.0, 120.0, 160.0, 170.0], [199.0, 110.0, 260.0, 160.0]])
    centers = (env[:, :2] + env[:, 2:]) / 2
    geometry = (None, env, centers)
    lines = [dict(native_idx=i, polygon_box_px=xy) for i, xy in enumerate(env)]
    assert g._native_clear(c, box, geometry, lines)
    assert not g._native_clear(c, box, geometry, lines[:1])
    env[0, 0] = 98
    assert not g._native_clear(c, box, geometry, lines)
    env[0, 0] = 99
    env[1, 0] = 198
    assert not g._native_clear(c, box, geometry, lines)
    env[1, 0] = 199
    centers[1, 0] = 200
    assert not g._native_clear(c, box, geometry, lines)
    centers[1, 0] = 190
    assert not g._native_clear(c, box, geometry, lines)


def test_no_chained_or_colliding_extensions():
    boxes = {"a": [0, 0, 1, 0.4], "b": [0, 0.6, 1, 1]}
    a = SimpleNamespace(anchors={"b": {}}, revised=[0, 0, 1, 0.5])
    b = SimpleNamespace(anchors={"c": {}}, revised=[0, 0.5, 1, 1])
    moves = {"a": a, "b": b}
    assert list(g._independent(moves, boxes)) == [b]
    b.revised[1] = 0.49
    assert not list(g._independent(moves, boxes))
