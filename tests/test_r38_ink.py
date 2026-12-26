"""Diagnostic-only fixtures, measured in actual deskewed sample cells."""

import itertools
import json
from copy import deepcopy

import cv2
import numpy as np
import pytest

from scripts.r38_refine import ink, ink_layout
from scripts.r38_supervision import extents, frames
from scripts.r38_supervision.store import encode, sha


def _region(i, rect):
    x, y, u, v = rect
    return dict(
        id=f"R{i:02d}",
        reader_id=f"R{i:02d}",
        region_kind="party_box",
        semantic_role="shipper",
        orientation="horizontal",
        box_1000=[10 * x, 10 * y, 10 * u, 10 * v],
        box_norm_raw_vlm=[q / 100 for q in rect],
        box_norm_canonical=[q / 100 * 100 / 100 for q in rect],
        edge_details={k: dict(status="no_supported_rule") for k in ink.SIDES},
        static_line_ids=[],
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
    )


def _rule(center):
    return dict(
        status="observed", width_px=2, measured_px=center, canonical_px=center, span_px=[20, 70]
    )


def _case(*, wall=False, competing=False):
    image = np.full((100, 100, 3), 255, np.uint8)
    image[34:44, 28:37] = 0
    bounds = [[20, 30, 89, 50]]
    if competing:
        bounds.append([80, 30, 95, 50])
    lines = []
    for i, (x, y, u, v) in enumerate(bounds):
        lines.append(
            dict(
                native_idx=i,
                detection_index=i,
                text="X" if i == 0 else " ",
                polygon_raw=[[x, y], [u, y], [u, v], [x, v]],
                box_raw=[x, y, u, v],
            )
        )
    page = dict(
        pdf_id="sample",
        source_sha256="a" * 64,
        source_page_index=3,
        page_index=0,
        raster_sha256="b" * 64,
        page_sha256="c" * 64,
        ocr_pipeline="d" * 64,
        clockwise_degrees=90,
        width_raw=100,
        height_raw=100,
        deskew_wh=[100, 100],
        deskew_M_fwd=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        deskew_M_inv=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        split="train",
        use="bill",
        role="F",
        training_approved=False,
    )
    page["inverse_error_px"], corners, boxes = frames.projection(page, lines)
    for line, quad, box in zip(lines, corners.tolist(), boxes.tolist(), strict=True):
        line.update(raw_box_corners_deskewed=quad, box_deskewed=box)
    region = _region(1, [10, 20, 80, 95])
    region["clerk_line_ids"] = [0]
    if wall:
        region["edge_details"]["right"] = _rule(80)
        image[20:95, 79:81] = 0
    proposal = dict(
        **deepcopy(page),
        reader_errors=[],
        reader_to_canonical={"R01": "R01"},
        regions=[region],
        pixel_audit=dict(
            nonblank_lines=1,
            tolerance_norm=0.012,
            strict_spills=[0],
            post_snap_spills=[0],
            page_bg_lab=[100, 0, 0],
        ),
        review_reasons=[],
    )
    page["ocr_lines"] = lines
    proposal["extent_audit"] = extents.audit(page, proposal)
    proposal["proposal_sha256"] = sha(encode(proposal))
    return page, proposal, image


def test_visible_air_gap_versus_clipping_and_competing_lines():
    page, proposal, image = _case()
    original = deepcopy((page, proposal))
    pixels = image.copy()
    result = ink.analyze(page, proposal, image)
    assert result["counts"] == {"padding_consistent": 1}
    assert result["training_approved"] is False
    assert (page, proposal) == original
    np.testing.assert_array_equal(image, pixels)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["deskewed_bgr_sha256"] == sha(pixels.tobytes())
    assert result["regions"][0]["vacancy_px"] == [10, 50, 80, 70]
    assert result["regions"][0]["clerk_envelopes_fitting_individually"] == [0]
    image[33:44, 75:87] = 0
    line = ink.analyze(page, proposal, image)["lines"][0]
    assert line["status"] == "crossing_dark_component"
    assert line["sides"]["right"]["crossing_components"] == 1
    assert line["dark_beyond_pixels"] == 11 * 6  # cols 81..86 past the one-cell fringe
    image[33:44, 75:84] = 255
    assert ink.analyze(page, proposal, image)["counts"] == {"dark_beyond_boundary": 1}
    page, proposal, image = _case(competing=True)
    image[33:44, 75:87] = 0
    line = ink.analyze(page, proposal, image)["lines"][0]
    assert line["status"] == "uncertain"
    assert line["sides"]["right"]["uncertainty"] == "competing_detection"


def test_measured_wall_is_not_automatically_ink_overflow_or_padding():
    page, proposal, image = _case(wall=True)
    result = ink.analyze(page, proposal, image)
    assert result["counts"] == {"rule_separated": 1}
    assert result["regions"][0]["interior_px"] == [10, 20, 79, 95]
    image[36:42, 67:79] = 0
    contact = ink.analyze(page, proposal, image)["lines"][0]
    assert contact["status"] == "uncertain"
    assert contact["sides"]["right"]["uncertainty"] == "wall_contact"
    image[36:42, 79:88] = 0
    assert ink.analyze(page, proposal, image)["counts"] == {"dark_beyond_boundary": 1}


def test_background_color_reversed_paper_and_thresholds():
    image = np.full((20, 30, 3), (235, 220, 210), np.uint8)
    a, b, c = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[0, 0].tolist()
    paper = [a * 100 / 255, b - 128, c - 128]
    weak, dark = ink._contrast(image, paper, 7)
    assert not weak.any() and not dark.any()
    image[3:7, 4:7] = 0
    image[9:12, 4:7] = 255
    weak, dark = ink._contrast(image, paper, 7)
    assert weak[3, 4] and dark[3, 4]
    assert weak[10, 5] and not dark[10, 5]
    assert not (dark & ~weak).any()


@pytest.mark.parametrize(("color", "reason"), [(0, "boundary_fringe"), (230, "boundary_fringe")])
def test_antialias_band_abstains(color, reason):
    page, proposal, image = _case()
    image[33:42, 79] = color
    item = ink.analyze(page, proposal, image)["lines"][0]
    assert item["status"] == "uncertain" and item["sides"]["right"]["uncertainty"] == reason


def test_unbound_proposal_frame_and_stale_audit():
    page, proposal, image = _case()
    with pytest.raises(ValueError, match="Invalid deskewed image"):
        ink.analyze(page, proposal, image[:90])
    proposal["extent_audit"]["polygon_spills"] = []
    with pytest.raises(ValueError, match="Changed proposal"):
        ink.analyze(page, proposal, image)
    del proposal["proposal_sha256"]
    proposal["proposal_sha256"] = sha(encode(proposal))
    with pytest.raises(ValueError, match="Changed containment"):
        ink.analyze(page, proposal, image)


def test_physical_wall_samples_and_overlap_coverage():
    p, q = [5, 10, 50, 85], [50, 20, 90, 90]
    a, b = _region(1, p), _region(2, q)
    a["edge_details"]["right"] = _rule(50)
    b["edge_details"]["left"] = _rule(50)
    dark = np.zeros((100, 100), bool)
    native = np.zeros_like(dark, np.int32)
    dark[10:90, 49:51] = True
    overlaps, walls, spaces = ink_layout.measure([a, b], [p, q], 14, dark, dark, native)
    assert overlaps == []
    assert walls[0]["status"] == "continuous_dark_support"
    assert walls[0]["dark_samples"] == 50
    assert spaces[0]["interior_px"][2] == 49 and spaces[1]["interior_px"][0] == 51
    dark[30, 49:51] = False
    assert next(ink_layout._walls(a, b, dark))["status"] == "partial_dark_support"
    q = [40, 20, 90, 90]
    b = _region(2, q)
    native[40:42, 44:45] = 1
    overlaps, walls, spaces = ink_layout.measure([a, b], [p, q], 14, dark, dark, native)
    assert not walls and overlaps[0]["above_gate"]
    assert overlaps[0]["native_envelope_pixels"] == 2
    assert overlaps[0]["whole_pixels"] == 650
    assert spaces[0]["vacancy_px"][2] <= 40
    assert spaces[1]["vacancy_px"][0] >= 50
    b["region_kind"] = "margin_sidebar"
    assert not ink_layout._intersection(a, b, p, q, dark, native)["above_gate"]


def test_line_witness_matches_exhaustive_maximum_over_tiny_masks():
    for pattern in itertools.product((0, 1), repeat=6):
        free = np.array(pattern, dtype=np.uint8).reshape(3, 2)
        for h in range(1, 5):
            valid = [
                (x, y, u, y + h)
                for y in range(4 - h)
                for x in range(2)
                for u in range(x + 1, 3)
                if free[y : y + h, x:u].all()
            ]
            expected = max(valid, key=lambda box: box[2] - box[0], default=None)
            assert ink_layout._line_witness(free, h) == expected


def test_physical_extent_out_of_bounds_is_rejected():
    page, proposal, image = _case(wall=True)
    proposal["regions"][0]["edge_details"]["right"]["span_px"] = [-1, 70]
    del proposal["proposal_sha256"]
    proposal["proposal_sha256"] = sha(encode(proposal))
    with pytest.raises(ValueError, match="Invalid physical stroke"):
        ink.analyze(page, proposal, image)
