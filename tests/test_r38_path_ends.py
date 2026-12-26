"""Private-data-free native stroke controls for the supplemental open cuts."""

import json
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_r38_clear_ends import _example, _masked, _proofs
from test_r38_rule_audit import _case, _sign
from test_r38_verified_rules import _case_row

from scripts.r38_refine import (
    clear_ends,
    drawn_edges,
    geometry,
    ink,
    open_edges,
    path_ends,
    rule_audit,
    verified_rules,
)
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import encode, sha


def _sample(*, walls=("top",), reader=False, change=None):
    m, p, page, image, *_ = _example(sides=walls)
    eye = [1, 0, 0, 1, 0, 0]
    vector = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        owner=[m["sha256"], m["page_index"]],
        source_kind="pdf",
        review_reasons=[],
        counts={},
        frame=dict(pdf_to_raster=eye, raster_to_pdf=eye),
        objects=[],
        **{
            k: page[k]
            for k in (
                "split",
                "use",
                "role",
                "width_raw",
                "height_raw",
                "raster_sha256",
                "page_sha256",
                "training_approved",
            )
        },
    )
    r = p["regions"][0]
    for j, side in enumerate(walls):
        r["vlm_borders"][side] = reader
        at = r["edge_details"][side]["canonical_px"]
        # Half-covered antialias sample and a solid black core, on either axis.
        t = at + 0.25
        if side == "left":
            a, b = (t, 0), (t, 155)
            image[:, at - 1] = 128
        else:
            a, b = (0, t), (155, t)
            image[at - 1] = 128
        vector["objects"].append(
            dict(
                kind="path",
                active=True,
                stroke_rgba=[0, 0, 0, 255],
                object_id=[j],
                clipped=False,
                ctm=eye,
                stroke_width=1.5,
                dash_array=[],
                segments=[["M", *a, False], ["L", *b, False]],
            )
        )
    if change:
        change(image, vector, r)
    index = Corroboration(page, vector, None)
    for slot, side in enumerate(path_ends.SIDES):
        index.compare_rule(slot % 2, r["edge_details"][side])
        r["borders"][side] = r["edge_details"][side]["weight"]
    p.update(primitive_sha256=sha(encode(vector)), deskew_applied=False)
    p["split_binding"]["owner"] = vector["owner"]
    p["pixel_audit"]["calibration_dpi"] = page["width_raw"] / 8.27
    _sign(p)
    digest = p["proposal_sha256"]
    m["rules"].update(
        proposal_sha256=digest,
        deskewed_bgr_sha256=sha(memoryview(image)),
        regions=[
            rule_audit._region(
                r, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), rule_audit._declarations(index)[0]
            )
        ],
    )
    m["ink"] = ink.analyze(page, p, image)
    m["allocation"] = geometry.analyze(page, p, image, m["ink"])
    m["semantic"].update(
        training_approved=False,
        reuse_approved=False,
        refs=dict(proposal_sha256=digest),
        regions=[dict(region_id=r["id"])],
    )
    m["proposal_sha256"] = digest
    rules = verified_rules.analyze(m, p, page)
    opens = open_edges.analyze(m, p, page, image)
    originals = SimpleNamespace(vec={(m["sha256"], m["page_index"]): vector})
    more = drawn_edges.analyze(m, p, page, image, rules, opens, originals=originals)
    args = (m, p, page, image, rules, opens, more)
    return (*args, clear_ends.analyze(*args)), vector


def _read(case, side="left"):
    args, v = case
    return path_ends.analyze(*args, vector=v)["regions"][0]["edges"][side]


@pytest.mark.parametrize(
    ("walls", "side", "span"),
    [
        (("top",), "left", [21, 95]),
        (("bottom",), "left", [20, 94]),
        (("top", "bottom"), "left", [21, 94]),
        (("left",), "top", [11, 89]),
    ],
)
def test_exact_projection_covers_every_ink_pixel_and_preserves_cut(walls, side, span):
    args, v = _sample(walls=walls)
    before = encode([*args[:3], *args[4:], v])
    image = args[3].copy()
    assert path_ends.needs_assets(args[0], args[1], *args[4:7])
    old = args[5]["regions"][0]["edges"][side]
    assert old["reasons"] == ["nonpaper_cut"]
    assert args[-1]["regions"][0]["edges"][side]["reasons"] == ["unconfirmed_transverse_footprint"]
    out = path_ends.analyze(*args, vector=v)
    assert out == json.loads(encode(out)) == path_ends.analyze(*args, vector=v)
    assert before == encode([*args[:3], *args[4:], v]) and np.array_equal(image, args[3])
    assert out["training_approved"] is out["reuse_approved"] is False
    e = out["regions"][0]["edges"][side]
    assert e["status"] == "pdf_crossing" and e["proof"]["span_px"] == span
    assert e["mask"] is e["weight_mask"] is e["coordinate_mask"] is True
    assert e["weight"] == "none" and e["center_px"] == (10 if side == "left" else 20)
    assert e["coordinate_norm"] == e["center_px"] / 200
    assert e["proof"]["original_span_px"] == old["proof"]["span_px"]
    assert [a["side"] for a in e["proof"]["endpoints"]] == list(walls)
    for wall in walls:
        _masked(out["regions"][0]["edges"][wall])


@pytest.mark.parametrize(
    "event",
    [
        "faint",
        "color",
        "broken_control",
        "adjacent",
        "nonblack_core",
        "weak",
        "gray",
        "alpha",
        "tilted",
        "dash",
        "clipped",
        "short",
        "competing",
        "parallel",
        "projection",
        "review",
        "text_clip",
        "ancestor",
        "reader",
    ],
)
def test_unexplained_pixels_or_missing_opaque_unique_projection_never_pass(event):
    def edit(image, v, r):
        obj = v["objects"][0]
        if event == "faint":
            image[40, 10] = 254
        elif event == "color":
            image[19, 10, 1] = 127
        elif event == "broken_control":
            image[20, 7] = 255
        elif event == "adjacent":
            image[18, 12] = 1
        elif event == "nonblack_core":
            image[20] = 1
        elif event == "weak":
            image[19] = 235
        elif event == "gray":
            obj["stroke_rgba"][0] = 5
        elif event == "alpha":
            obj["stroke_rgba"][-1] = 250
        elif event == "tilted":
            obj["segments"][1][2] += 0.1
        elif event == "dash":
            obj["dash_array"] = [3, 3]
        elif event == "clipped":
            obj["clipped"] = True
        elif event == "short":
            obj["segments"][0][1] = 8
        elif event in ("competing", "parallel"):
            other = deepcopy(obj)
            other["object_id"] = [1]
            other["segments"] = (
                [["M", 5, 20.25, False], ["L", 14, 20.25, False]]
                if event == "competing"
                else [["M", 10, 40, False], ["L", 10, 50, False]]
            )
            v["objects"].append(other)
        elif event == "projection":
            obj["stroke_width"] = 2.0
        elif event == "review":
            v["review_reasons"] = ["singular_ctm"]
        elif event == "text_clip":
            v["counts"]["text_clip"] = 1
        elif event == "ancestor":
            obj["object_id"] = [1, 0]
        elif event == "reader":
            r["vlm_borders"]["left"] = True

    _masked(_read(_sample(change=edit)))


def test_existing_observation_or_moving_cell_precludes_supplement():
    args, v = _sample(reader=True)
    assert args[-1]["regions"][0]["edges"]["left"]["coordinate_mask"]
    _masked(_read((args, v)))
    args, v = _sample()
    args[6]["regions"][0]["edges"]["right"]["reasons"] = ["white_measured_footprint"]
    e = _read((args, v))
    _masked(e)
    assert e["reasons"] == ["possible_relocalization"]


@pytest.mark.parametrize(
    "cause", ["source", "prior", "pixels", "path", "interval", "split", "region"]
)
def test_detached_measurements_rejected(cause):
    args, v = _sample()
    if cause == "source":
        v["page_index"] += 1
    elif cause == "prior":
        args[4]["regions"][0]["edges"]["top"]["weight"] = "thin"
    elif cause == "pixels":
        args[3][0, 0] = 0
    elif cause == "path":
        v["objects"][0]["stroke_width"] = 2
    elif cause == "interval":
        args[5]["regions"][0]["edges"]["left"]["proof"]["span_px"][0] += 1
    elif cause == "split":
        args[2]["split"] = "validation"
    elif cause == "region":
        args[-1]["regions"][0]["id"] = "new"
    with pytest.raises(ValueError):
        _read((args, v))


def test_reader_failure_never_supplies_cuts():
    m, p, page = _case_row(failed=True)
    _, _, image, v, _ = _case(failed=True)
    p["primitive_sha256"] = sha(encode(v))
    _sign(p)
    m["rules"]["proposal_sha256"] = m["proposal_sha256"] = p["proposal_sha256"]
    args = _proofs(m, p, page, image)
    assert not path_ends.needs_assets(m, p, *args[4:])
    out = path_ends.analyze(*args, clear_ends.analyze(*args), vector=v)
    assert out["regions"] is None and out["review_reasons"] == ["reader_failed"]


def test_any_potential_relocalization_blocks_all_overlapping_cells():
    # A moving corner may change the span of a different opening, even
    # when the opening under review is on a different axis.
    base = SimpleNamespace(regions=[dict(id=k) for k in ("top", "left", "right")])
    rects = np.array([[10, 20, 90, 60], [10, 50, 45, 95], [55, 50, 90, 95]])
    more = dict(
        regions=[
            dict(edges={"bottom": dict(reasons=[])}),
            dict(edges={"left": dict(reasons=["white_measured_footprint"])}),
            dict(edges={"top": dict(reasons=[])}),
        ]
    )
    assert path_ends._motion(base, rects, more) == {"top", "left"}


def test_ambiguous_ownership_vetoes_even_native_corroboration():
    args, v = _sample()
    args[0]["semantic"]["spans"][0]["second"]["region_id"] = None
    e = _read((args, v))
    assert e["reasons"] == ["unresolved_placement"]
    _masked(e)
