"""Private-data-free checks on independent R38 stroke and detector evidence."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.r38_refine import rule_audit as ra
from scripts.r38_supervision.store import encode, sha


def _sign(p):
    p.pop("proposal_sha256", None)
    p["proposal_sha256"] = sha(encode(p))


def _case(*, disposition="development", failed=False, raster=False):
    key = "a" * 64
    owner = [key, 2]
    base = dict(
        width_raw=1000,
        height_raw=1000,
        role="F",
        source_sha256=key,
        source_page_index=2,
        page_index=0,
        pdf_id="imaginary",
        raster_sha256="b" * 64,
        page_sha256="c" * 64,
        clockwise_degrees=0,
        split="train",
        use="bill",
        raster_only=False,
        training_approved=False,
    )
    transform = [[1, 0, 0], [0, 1, 0]]
    page = dict(
        **base,
        ocr_pipeline="native",
        deskew_wh=[1000, 1000],
        deskew_M_fwd=transform,
        deskew_M_inv=transform,
        inverse_error_px=0,
        aspect_ratio=1.0,
    )
    rect = [0.1005, 0.2005, 0.3005, 0.4005]
    region = dict(
        id="R01",
        box_norm_canonical=rect,
        edge_details={
            s: dict(
                status="no_supported_rule",
                weight="none",
                span_px=[205, 395] if i % 2 == 0 else [105, 295],
            )
            for i, s in enumerate(("left", "top", "right", "bottom"))
        },
    )
    binding = dict(
        sha256=key,
        page_index=2,
        training_approved=False,
        development_eligible=disposition == "development",
        use="bill",
        role="F",
        owner=owner,
        split="train",
        disposition=disposition,
    )
    p = dict(
        **deepcopy(page),
        split_binding=binding,
        stage_status="reader_failed" if failed else "needs_review",
        reader_errors=["failed"] if failed else [],
        regions=None if failed else [region],
        pixel_audit=None if failed else {"wired_cells": 2},
    )
    _sign(p)
    quad = [[10, 20], [50, 20], [50, 30], [10, 30]]
    page["ocr_lines"] = [
        dict(
            native_idx=0,
            detection_index=0,
            text="Example",
            box_raw=[10, 20, 50, 30],
            polygon_raw=quad,
            box_deskewed=[10, 20, 50, 30],
            raw_box_corners_deskewed=quad,
        )
    ]
    identity = [1, 0, 0, 1, 0, 0]
    obj = dict(
        kind="path",
        active=True,
        stroke_rgba=[10, 10, 10, 255],
        object_id=[6],
        clipped=False,
        ctm=identity,
        stroke_width=1.0,
        dash_array=[],
        segments=[
            ["M", 100.5, 200.5, False],
            ["L", 300.5, 200.5, False],
            ["L", 300.5, 400.5, False],
            ["L", 100.5, 400.5, True],
        ],
    )
    vector = dict(
        base,
        sha256=key,
        owner=owner,
        page_index=2,
        source_kind="image" if raster else "pdf",
        frame=None if raster else dict(pdf_to_raster=identity, raster_to_pdf=identity),
        objects=[] if raster else [obj],
    )
    image = np.full((1000, 1000, 3), 255, np.uint8)
    image[200:401, [100, 300]] = 0
    image[[200, 400], 100:301] = 0
    wired = [dict(box_norm=rect, score=0.95), dict(box_norm=[0.101, 0.2, 0.3, 0.401], score=0.71)]
    return page, p, image, vector, wired


@pytest.mark.parametrize("disposition", ["development", "boundary_review", "sparse_review"])
def test_inverse_detector_measures_and_deduplicates_without_overwriting(disposition):
    row = _case(disposition=disposition)
    orig = row[2].copy()
    old = encode([*row[:2], *row[3:]])
    z = ra.analyze(*row)
    assert z == ra.analyze(*row) == json.loads(encode(z))
    assert np.array_equal(row[2], orig)
    assert encode([*row[:2], *row[3:]]) == old
    assert z["disposition"] == disposition and z["training_approved"] is False
    (r,) = z["regions"]
    assert r["dimensions"]["width"] == dict(status="pdf_and_dark_bands", dark_px=200, pdf_px=200)
    assert r["dimensions"]["height"]["pdf_px"] == 200
    assert all(
        e["comparison"] == "band_near_open_side" and e["pdf_status"] == "corroborated"
        for e in r["edges"].values()
    )
    (c,) = z["rectangles"]
    assert c["box_px"] == [100.5, 200.5, 300.5, 400.5]
    assert c["all_pdf_corroborated"] and c["wired_indices"] == [0, 1]
    assert not c["native_centers"] and not c["envelope_intersections"]
    assert c["region_overlaps"][0]["iou"] == 1.0
    assert "owner" not in c and "semantic_role" not in c
    assert z["detector_counts"] == {"stable_rectangle": 2}


def test_child_grid_inside_selected_region_is_not_an_extra_semantic_region():
    row = _case()
    p = row[1]
    p["regions"][0]["box_norm_canonical"] = [0.01, 0.01, 0.99, 0.99]
    _sign(p)
    z = ra.analyze(*row)
    assert len(z["regions"]) == 1
    assert z["regions"][0]["dimensions"]["height"]["status"] == "unresolved"
    (r,) = z["rectangles"]
    (overlap,) = r["region_overlaps"]
    assert overlap["fraction_of_detection"] == 1 and overlap["iou"] < 0.05


def test_failure_retains_scanned_rectangles_without_manufacturing_absences():
    z = ra.analyze(*_case(failed=True, raster=True))
    assert z["regions"] is None and z["review_reasons"] == ["reader_failed"]
    (c,) = z["rectangles"]
    assert c["region_overlaps"] is None
    assert not c["all_pdf_corroborated"]
    assert c["dimensions"]["width"]["status"] == "dark_bands_only"
    assert c["dimensions"]["width"]["pdf_px"] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(dash_array=[2.0, 2.0]),
        dict(stroke_rgba=[0, 0, 0, 0]),
        dict(clipped=True),
        dict(stroke_width=12.0),
        dict(active=False),
    ],
)
def test_unusable_declarations_never_substitute_for_raster(change):
    row = _case()
    row[3]["objects"][0].update(change)
    z = ra.analyze(*row)
    assert z["eligible_paths"] == 0 and not z["rectangles"][0]["all_pdf_corroborated"]
    assert z["regions"][0]["dimensions"]["height"]["status"] == "dark_bands_only"


def test_reject_inconsistent_physical_width_multiple_paths_and_occlusion():
    row = _case()
    obj = row[3]["objects"][0]
    obj["stroke_width"] = 4.0
    z = ra.analyze(*row)
    assert z["rectangles"][0]["edges"]["top"]["pdf_status"] == "width_conflict"
    row[3]["objects"].append(dict(obj, object_id=[1], stroke_width=1.0))
    z = ra.analyze(*row)
    assert z["rectangles"][0]["edges"]["top"]["pdf_status"] == "multiple_declarations"
    row[3]["objects"].pop()
    row[2][200, :, :] = 255
    z = ra.analyze(*row)
    assert not z["rectangles"]
    assert z["regions"][0]["edges"]["top"]["pdf_status"] == "no_unique_dark_band"
    assert z["regions"][0]["dimensions"]["height"]["dark_px"] is None


def test_interrupted_and_displaced_controls():
    gray = np.full((100, 1000), 255, np.uint8)
    span = (10, 110)
    gray[50, 10:90] = 234
    p = ra._profile(gray, 1, 50.5, span, radius=0.03)
    assert p["peak_samples"] == 80 and p["status"] == "dark_band"
    assert ra._profile(gray, 1, 50.5, span, support=0.81)["status"] == "weak_or_open"
    assert ra._profile(gray, 1, 50.5, span, dark=21)["status"] == "weak_or_open"
    assert ra._profile(gray, 1, 70.5, span)["status"] == "weak_or_open"
    assert ra._profile(gray, 1, 0.5, span)["status"] == "insufficient_support"
    gray[52, 10:90] = 234
    assert ra._profile(gray, 1, 50.5, span, radius=0.03)["status"] == "multiple_bands"
    gray[:51, :] = 0
    assert ra._profile(gray, 1, 50.5, span)["status"] == "weak_or_open"


@pytest.mark.parametrize(
    "label,value",
    [
        ("use", "fixed"),
        ("use", "local"),
        ("split", "val"),
        ("development_eligible", False),
        ("disposition", "reserve"),
        ("training_approved", True),
        ("role", "R"),
    ],
)
def test_refuse_nonbill_restricted_occurrence_or_detached_scope(label, value):
    row = _case()
    row[1]["split_binding"][label] = value
    _sign(row[1])
    with pytest.raises(ValueError, match="restricted"):
        ra.analyze(*row)


def test_refuse_detached_detector_proposal_primitive_or_raster():
    page, p, img, v, wired = _case()
    with pytest.raises(ValueError, match="detector"):
        ra.analyze(page, p, img, v, wired[:1])
    with pytest.raises(ValueError, match="aligned"):
        ra.analyze(page, p, img[1:], v, wired)
    with pytest.raises(ValueError, match="Detached"):
        ra.analyze(page, p, img, dict(v, page_index=0), wired)
    p["regions"][0]["id"] = "R02"
    with pytest.raises(ValueError, match="Detached"):
        ra.analyze(page, p, img, v, wired)
