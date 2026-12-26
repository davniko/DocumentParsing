"""Frame-bound polygon containment, distinct from evidence of visible ink."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.r38_supervision import extents, frames


def _quad(x, y, u, v):
    return [[x, y], [u, y], [u, v], [x, v]]


def _pair(*, rotated=False):
    if rotated:
        # A long slanted text line maps to [140,620,240,640] on the
        # deskewed canvas. Its already enclosed raw box spans y=572..688.
        polygons = [[[100, 100], [180, 160], [168, 176], [88, 116]]]
        wh = [1400, 1400]
        matrix = [[0.8, 0.6, 0], [-0.6, 0.8, 600]]
        reader = [90, 440, 180, 460]
        observed = {}
        ownership = [[0], [], [], []]
    else:
        polygons = [
            _quad(20, 50, 100, 130),
            _quad(21, 20, 100, 29),  # blank in native order
            _quad(95, 184, 112, 224),  # exactly at the 0.012 threshold on both axes
            [[33, 160], [80, 160], [80, 225]],  # >0.012 only on y
            _quad(1, 65, 5, 71),
        ]
        wh = [1000, 2000]
        matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        reader = [10, 20, 125, 115]
        observed = {"left": 0, "right": 100, "bottom": 200}
        ownership = [[0], [2], [3], [4]]
    lines = []
    for i, polygon in enumerate(polygons):
        pts = np.array(polygon)
        lines.append(
            dict(
                native_idx=i,
                detection_index=i,
                text="   " if i == 1 else "X",
                polygon_raw=polygon,
                box_raw=pts.min(axis=0).tolist() + pts.max(axis=0).tolist(),
            )
        )
    page = dict(
        pdf_id="example",
        source_sha256="a" * 64,
        source_page_index=3,
        page_index=0,
        raster_sha256="b" * 64,
        page_sha256="c" * 64,
        clockwise_degrees=90,
        ocr_pipeline="d" * 64,
        split="train",
        use="bill",
        role="F",
        width_raw=1000,
        height_raw=1000 if rotated else 2000,
        training_approved=False,
        deskew_wh=wh,
        deskew_M_fwd=matrix,
        deskew_M_inv=np.linalg.inv([*matrix, [0, 0, 1]])[:2].tolist(),
    )
    page["inverse_error_px"], corners, boxes = frames.projection(page, lines)
    for line, quad, box in zip(lines, corners.tolist(), boxes.tolist(), strict=True):
        line.update(raw_box_corners_deskewed=quad, box_deskewed=box)
    edges = {}
    raw = [v / 1000 for v in reader]
    canonical = []
    for side, v, n in zip(("left", "top", "right", "bottom"), raw, wh * 2, strict=True):
        if side in observed:
            edges[side] = dict(status="observed", canonical_px=observed[side])
            canonical.append(observed[side] / n)
        else:
            edges[side] = dict(status="no_supported_rule")
            canonical.append(v * n / n)
    region = dict(
        id="R01",
        reader_id="R03",
        box_1000=reader,
        box_norm_raw_vlm=raw,
        box_norm_canonical=canonical,
        edge_details=edges,
        static_line_ids=ownership[0],
        clerk_line_ids=ownership[1],
        mixed_line_ids=ownership[2],
        unresolved_line_ids=ownership[3],
    )
    proposal = dict(
        **deepcopy(page),
        reader_errors=[],
        reader_to_canonical={"R03": "R01"},
        regions=[region],
        pixel_audit=dict(
            nonblank_lines=1 if rotated else 4,
            tolerance_norm=0.012,
            strict_spills=[0] if rotated else [3, 2],
            post_snap_spills=[0] if rotated else [3],
        ),
    )
    return dict(**page, ocr_lines=lines), proposal


def test_overhangs_keep_native_gaps_and_record_snap_direction_without_mutation():
    pair = _pair()
    original = deepcopy(pair)
    audit = extents.audit(*pair)
    assert pair == original
    assert json.loads(json.dumps(audit, allow_nan=False)) == audit
    assert audit["side_order"] == ["left", "top", "right", "bottom"]
    assert audit["polygon_spills"] == audit["new_after_snap"] == [2, 3]
    assert audit["raw_polygon_spills"] == audit["recovered_after_snap"] == [4]
    assert audit["polygon_tolerant_spills"] == [3]
    assert audit["polygon_center_outside"] == [2]
    assert audit["polygon_full_in_pct"] == 50
    assert audit["polygon_tolerant_full_in_pct"] == 75
    a, b = audit["spill_measurements"]
    assert a == dict(
        native_idx=2,
        region_id="R01",
        ownership="clerk",
        spill_px=[0, 0, 12, 24],
        spill_norm=[0, 0, 0.012, 0.012],
        center_spill_px=[0, 0, 3.5, 4],
        center_spill_norm=[0, 0, 0.0035, 0.002],
    )
    assert b["native_idx"] == 3 and b["ownership"] == "mixed"
    assert b["spill_px"] == [0, 0, 0, 25]


def test_enclosing_twice_explains_a_box_only_spill():
    audit = extents.audit(*_pair(rotated=True))
    assert audit["box_only_spills"] == [0]
    assert audit["polygon_spills"] == audit["polygon_center_outside"] == []
    assert audit["polygon_full_in_pct"] == 100


@pytest.mark.parametrize(
    "key",
    [
        "page_index",
        "source_page_index",
        "page_sha256",
        "raster_sha256",
        "clockwise_degrees",
        "ocr_pipeline",
        "split",
        "pdf_id",
        "deskew_wh",
        "deskew_M_fwd",
        "deskew_M_inv",
        "training_approved",
    ],
)
def test_detached_page(key):
    page, proposal = _pair()
    proposal[key] = None
    with pytest.raises(ValueError, match="Detached page"):
        extents.audit(page, proposal)


@pytest.mark.parametrize(
    "key,value",
    [
        ("polygon_raw", [[0, 0], [1, 1]]),
        ("polygon_raw", [[1, 1], [1, 2], [2, 1]]),
        ("polygon_raw", [[1, 1], [1, 2], [np.nan, 1]]),
        ("raw_box_corners_deskewed", _quad(0, 0, 20, 50)),
        ("box_deskewed", [1, 1, 2, 2]),
        ("native_idx", False),
        ("detection_index", 1),
    ],
)
def test_bad_native_geometry_or_index(key, value):
    page, proposal = _pair()
    page["ocr_lines"][0][key] = value
    with pytest.raises(ValueError):
        extents.audit(page, proposal)


@pytest.mark.parametrize(
    "key,value",
    [
        ("clerk_line_ids", [2, 0]),
        ("mixed_line_ids", []),
        ("static_line_ids", [False]),
        ("unresolved_line_ids", [1, 4]),
        ("box_norm_canonical", [0.0, 0.0, 1.0, 1.0]),
        ("box_norm_raw_vlm", [0.0, 0.0, 1.0, 1.0]),
        ("id", "R02"),
    ],
)
def test_detached_projection(key, value):
    page, proposal = _pair()
    proposal["regions"][0][key] = value
    with pytest.raises(ValueError):
        extents.audit(page, proposal)


@pytest.mark.parametrize(
    "key,value",
    [
        ("tolerance_norm", 0.02),
        ("post_snap_spills", []),
        ("strict_spills", [3, 2, 2]),
        ("nonblank_lines", 5),
    ],
)
def test_detached_pixel_coverage(key, value):
    page, proposal = _pair()
    proposal["pixel_audit"][key] = value
    with pytest.raises(ValueError):
        extents.audit(page, proposal)


def test_bool_is_not_a_logical_page_index():
    page, proposal = _pair()
    proposal["page_index"] = False
    with pytest.raises(ValueError, match="Detached page"):
        extents.audit(page, proposal)


def test_unmeasured_edge_cannot_claim_a_measured_position():
    page, proposal = _pair()
    proposal["regions"][0]["edge_details"]["top"]["canonical_px"] = 40
    with pytest.raises(ValueError, match="Unbound physical edge"):
        extents.audit(page, proposal)
