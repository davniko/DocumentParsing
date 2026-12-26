"""Private-data-free contrasts, clipping, and replay checks on V7 supplements."""

import json
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_r38_rule_audit import _case, _sign
from test_r38_verified_rules import _case_row

from scripts.r38_refine import drawn_edges as de
from scripts.r38_refine import rule_audit, verified_rules
from scripts.r38_supervision.pixels_lines import Direction
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import address, encode, sha


def _clip():
    return [
        ["M", 50, 50, False],
        ["L", 900, 50, False],
        ["L", 900, 900, False],
        ["L", 50, 900, False],
        ["L", 50, 50, True],
    ]


def _sample(*, clipping=True, mutate=None, failed=False):
    m, p, page = _case_row(raster=True, failed=failed)
    page["deskew_applied"] = False
    _, _, image, v, wired = _case(raster=not clipping, failed=failed)
    v.update(counts={}, review_reasons=[])
    if clipping:
        v["objects"][0].update(
            clipped=True,
            clips_parent=[_clip()],
            bounds_parent=[99, 199, 302, 402],
            stroked=True,
            fill_mode=0,
        )
    if not failed:
        p["pixel_audit"]["calibration_dpi"] = 200
        r = p["regions"][0]
        r["vlm_borders"] = dict.fromkeys(de.SIDES, True)
        if mutate:
            mutate(v, r, image)
        index = Corroboration(page, v, None)
        for i, s in enumerate(de.SIDES):
            index.compare_rule(i % 2, r["edge_details"][s])
    p["primitive_sha256"] = sha(encode(v))
    _sign(p)
    digest = p["proposal_sha256"]
    m.update(proposal_sha256=digest, rules=rule_audit.analyze(page, p, image, v, wired))
    raster = m["rules"]["deskewed_bgr_sha256"]
    if not failed:
        m["ink"].update(proposal_sha256=digest, deskewed_bgr_sha256=raster)
        m["allocation"].update(proposal_sha256=digest, ink_sha256=sha(encode(m["ink"])))
    rules = verified_rules.analyze(m, p, page)
    opens = dict(
        proposal_sha256=digest,
        deskewed_bgr_sha256=raster,
        regions=None
        if failed
        else [
            dict(
                id="R01",
                edges={s: dict(coordinate_mask=False, weight_mask=False) for s in de.SIDES},
            )
        ],
        training_approved=False,
        reuse_approved=False,
    )
    return (m, p, page, image, rules, opens), SimpleNamespace(vec={address(m): v})


def _analyze(case):
    args, originals = case
    return de.analyze(*args, originals=originals)


def test_confirm_width_on_prior_paired_raster_when_clip_is_outside_print():
    args, obj = _sample()
    snapshot = encode([*args[:3], *args[4:], *obj.vec.values()])
    before = args[3].copy()
    out = _analyze((args, obj))
    assert json.loads(encode(out)) == out == _analyze((args, obj))
    assert encode([*args[:3], *args[4:], *obj.vec.values()]) == snapshot and np.array_equal(
        before, args[3]
    )
    assert out["training_approved"] is out["reuse_approved"] is False
    assert out["counts"]["added_coordinates"] == 0 and out["counts"]["added_weights"] == 4
    left = out["regions"][0]["edges"]["left"]
    assert left["center_px"] == 100.5 and left["weight"] == "thin" and left["width_pt"] == 1.0
    assert left["proof"]["source_weight"] == "hairline" and left["proof"]["clip_count"] == 1
    assert left["proof"]["primitive_sha256"] == args[1]["primitive_sha256"]


@pytest.mark.parametrize(
    "event",
    [
        "touched",
        "cropped",
        "tilted",
        "open",
        "curve",
        "reordered",
        "transparent",
        "text_clip",
        "ancestor",
        "review",
        "missing",
        "competing",
    ],
)
def test_clips_that_do_not_prove_scope_never_add_a_weight(event):
    def edit(v, r, image):
        obj = v["objects"][0]
        c = obj["clips_parent"][0]
        if event == "touched":
            obj["bounds_parent"][0] = 50
        elif event == "cropped":
            obj["bounds_parent"][0] = 0
        elif event == "tilted":
            c[0][1] = c[-1][1] = 52
        elif event == "open":
            c[-1][3] = False
        elif event == "curve":
            c[1][0] = "C"
        elif event == "reordered":
            c[1], c[2] = c[2], c[1]
        elif event == "transparent":
            obj["stroke_rgba"][-1] = 128
        elif event == "text_clip":
            v["counts"]["text_clip"] = 1
        elif event == "ancestor":
            v["objects"].append(dict(kind="form", object_id=[6], clipped=True))
            obj["object_id"] = [6, 0]
        elif event == "review":
            v["review_reasons"] = ["singular_ctm"]
        elif event == "missing":
            obj.pop("clips_parent")
        elif event == "competing":
            alt = deepcopy(obj)
            alt["object_id"] = [7]
            v["objects"].append(alt)

    result = _analyze(_sample(mutate=edit))
    assert not result["counts"].get("added_weights", 0)
    assert all(not e["mask"] for e in result["regions"][0]["edges"].values())


def test_clipped_filled_rectangle_with_unclipped_parent_can_supply_weight():
    def edit(v, r, image):
        obj = v["objects"][0]
        obj.pop("stroke_rgba")
        obj.update(
            stroked=False,
            fill_mode=1,
            fill_rgba=[10, 10, 10, 255],
            segments=[
                ["M", 100, 200, False],
                ["L", 101, 200, False],
                ["L", 101, 401, False],
                ["L", 100, 401, True],
            ],
            bounds_parent=[100, 200, 101, 401],
            object_id=[6, 1],
        )
        v["objects"].append(dict(kind="form", object_id=[6], clipped=False))

    result = _analyze(_sample(mutate=edit))
    left = result["regions"][0]["edges"]["left"]
    assert left["weight_mask"] and left["width_pt"] == 1 and left["proof"]["object_id"] == [6, 1]


def test_bgr_recovers_chromatic_stroke_with_little_gray_contrast_but_no_width():
    def edit(v, r, image):
        # Yellow against white differs by only 2 gray levels in this strip.
        image[205:395, 100] = [230, 255, 255]

    case = _sample(clipping=False, mutate=edit)
    prior = case[0][4]["regions"][0]["edges"]["left"]
    assert not prior["mask"] and prior["reasons"] == ["weak_or_open"]
    left = _analyze(case)["regions"][0]["edges"]["left"]
    assert (
        left["coordinate_mask"] and left["center_px"] == 100.5 and left["status"] == "cross_section"
    )
    assert not left["weight_mask"] and left["weight"] is left["width_pt"] is None


def test_restore_short_directional_support_only_when_two_other_local_tests_agree():
    def edit(v, r, image):
        r["edge_details"]["left"]["support_px"] = 130

    case = _sample(clipping=False, mutate=edit)
    assert case[0][4]["regions"][0]["edges"]["left"]["reasons"] == ["weak_directional_support"]
    left = _analyze(case)["regions"][0]["edges"]["left"]
    assert left["coordinate_mask"] and left["proof"]["cross_section"]["aligned_runs"] == 190


def test_navy_neighbour_induces_directional_peak_on_white_gutter_and_is_rejected():
    # Keep the same print intensity span but compare colored and neutral print.
    img = np.full((1000, 1000, 3), 255, np.uint8)
    for navy in (True, False):
        img[60:64] = [128, 0, 0] if navy else [0, 0, 0]
        scan = Direction.from_lab(
            cv2.cvtColor(img, cv2.COLOR_BGR2LAB), np.zeros(img.shape[:2], np.uint8), 200, False
        )
        e = scan.scan((45, 58), [1, 499], mode="edge", centre=53, threshold=0.55)
        if navy:
            assert e["status"] == "observed" and e["measured_px"] == 53 and e["width_px"] == 4
            assert de._white(img, 1, e, 200) == dict(
                white_slices=470, span_samples=470, offset_px=9, adjacent_dark_slices=470
            )
            page = dict(deskew_wh=[1000, 1000], deskew_applied=False)
            assert de._profile(page, img, 1, 53, e["span_px"])["status"] != "observed"
        else:
            assert e["status"] == "no_supported_rule"


def test_measured_footprint_with_no_ink_is_a_review_reason_not_a_negative():
    def edit(v, r, image):
        image[205:395, 100] = 255
        image[205:395, 109] = [128, 0, 0]

    out = _analyze(_sample(clipping=False, mutate=edit))
    left = out["regions"][0]["edges"]["left"]
    assert out["review_reasons"] == ["white_measured_footprint"]
    assert not left["mask"] and left["weight"] is None
    assert left["proof"]["white_slices"] == left["proof"]["adjacent_dark_slices"] == 190


@pytest.mark.parametrize("event", ["two_lines", "gap", "broad", "unstable", "short", "outside"])
def test_ambiguous_or_incomplete_band_has_no_clear_profile(event):
    image = np.full((1000, 1000, 3), 255, np.uint8)
    page = dict(deskew_wh=[1000, 1000], deskew_applied=False)
    image[100, 200:400] = 0
    x = 100.5
    span = [200, 400]
    if event == "two_lines":
        image[102, 200:400] = 0
    elif event == "gap":
        image[100, 200:241] = 255
    elif event == "broad":
        image[97:102, 200:400] = 0
    elif event == "unstable":
        image[100, 200:260] = 255
        image[102, 200:260] = 0
    elif event == "short":
        span = [200, 207]
    else:
        x = 3
    assert de._profile(page, image, 1, x, span)["status"] != "observed"


@pytest.mark.parametrize(
    "event", ["bytes", "permissions", "prior", "digest", "primitive", "conflicting_open"]
)
def test_detached_or_competing_supplements_are_rejected(event):
    args, obj = _sample()
    row, _, _, image, rules, opens = args
    if event == "bytes":
        image[90, 1] = 0
    elif event == "permissions":
        rules["training_approved"] = True
    elif event == "prior":
        rules["regions"][0]["edges"]["left"]["status"] = "invalid"
    elif event == "digest":
        opens["proposal_sha256"] = "0" * 64
    elif event == "primitive":
        obj.vec[address(row)]["objects"][0]["bounds_parent"][0] += 1
    else:
        opens["regions"][0]["edges"]["right"]["coordinate_mask"] = True
    with pytest.raises(ValueError):
        _analyze((args, obj))


def test_reader_failure_produces_no_region_labels():
    r = _analyze(_sample(failed=True))
    assert r["regions"] is None and r["review_reasons"] == ["reader_failed"]
