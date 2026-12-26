"""Private-data-free geometry checks. Run with Paddle environment OpenCV available."""

import json
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 physical measurements require the Paddle OCR environment")

from scripts.r38_supervision.pixels import measure_page


def paper(background=(255, 255, 255)):
    return np.full((1000, 1000, 3), background, np.uint8)


def ocr(idx, box, text="LABEL"):
    return {"native_idx": idx, "box_deskewed": box, "text": text}


def page(*lines):
    return {"ocr_lines": list(lines), "deskew_wh": [1000, 1000]}


def region(name, box, ids=(), role="shipper", **borders):
    edges = dict.fromkeys(("left", "top", "right", "bottom"), False)
    edges.update(borders)
    return {
        "id": name,
        "region_kind": "party_box",
        "semantic_role": role,
        "box_1000": box,
        "borders": edges,
        "static_line_ids": list(ids),
        "clerk_line_ids": [],
        "mixed_line_ids": [],
        "unresolved_line_ids": [],
        "table_column_headers": [],
        "table_columns_resolved": True,
    }


def test_bbox_integrity_blank_gaps_unresolved_ownership_and_no_mutation():
    blank = ocr(0, [90, 90, 100, 100], " ")
    record = page(blank, ocr(1, [98, 102, 300, 123]), ocr(2, [200, 150, 500, 177]))
    cell = region("R01", [100, 100, 400, 200], [1])
    cell["unresolved_line_ids"] = [2]
    snapshot = deepcopy((record, cell))
    img = paper()
    out = measure_page(img, record, [cell])
    assert (record, cell) == snapshot
    assert img.min() == 255 and json.loads(json.dumps(out, allow_nan=False)) == out
    stats = out["pixel_audit"]
    assert stats["nonblank_lines"] == 2 and stats["strict_spills"] == [1, 2]
    assert stats["post_snap_spills"] == [2] and stats["post_snap_full_in_pct"] == 50
    assert out["default_border_weight"] == "none"
    assert out["outer_margins_norm"] == pytest.approx([0.1, 0.1, 0.6, 0.8])
    assert out["regions"][0]["unresolved_line_ids"] == [2]
    with pytest.raises(ValueError, match="partition"):
        measure_page(img, record, [dict(cell, unresolved_line_ids=[])])
    with pytest.raises(ValueError, match="ownership"):
        measure_page(img, record, [dict(cell, static_line_ids=[0, 1])])
    with pytest.raises(ValueError, match="native index"):
        measure_page(img, page(blank, blank), [])


@pytest.mark.parametrize(
    "box", [[-1, 0, 10, 10], [0, 0, 1001, 10], [0, 10, 40, 10], [0, 0, float("nan"), 10]]
)
def test_invalid_box_never_clipped(box):
    with pytest.raises(ValueError, match="bounding box"):
        measure_page(paper(), page(), [region("R01", box)])


def test_wrong_dimensions_and_unmeasurably_small_regions():
    with pytest.raises(ValueError, match="frame"):
        measure_page(paper()[:-1], page(), [])
    with pytest.raises(ValueError, match="BGR"):
        measure_page(paper()[:, :, 0], page(), [])
    with pytest.raises(ValueError, match="DPI"):
        measure_page(paper(), page(), [], dpi=0)
    out = measure_page(paper(), page(), [region("R01", [100, 100, 112, 111])])
    assert out["regions"][0]["fill_style"] is None
    assert out["regions"][0]["borders"]["left"] is None
    assert {"pixel_fill_unresolved", "pixel_border_unresolved"} <= set(out["review_reasons"])


def test_single_nearby_wall_cannot_collapse_opposite_sides():
    img = paper()
    img[203, 100:800] = 0
    narrow = region("R01", [100, 200, 800, 215], [3], top=True, bottom=True)
    data = page(ocr(3, [190, 204, 290, 214]))
    out = measure_page(img, data, [narrow])
    rec = out["regions"][0]
    assert rec["box_norm_canonical"] == pytest.approx([0.1, 0.2035, 0.8, 0.215])
    assert rec["borders"]["top"] == "hairline"
    assert rec["borders"]["bottom"] == "none"
    assert out["pixel_audit"]["strict_spills"] == []


def test_nested_overlapping_and_nearby_parallel_segments_do_not_chain():
    img = paper()
    img[100:300, 500] = 0
    img[300:500, 501] = 0
    img[520:800, 502] = 0
    regs = [
        region("R01", [100, 100, 499, 500]),
        region("R02", [505, 100, 900, 300]),
        region("R03", [506, 300, 900, 500]),
        region("R04", [505, 520, 900, 800]),
    ]
    out = measure_page(img, page(), regs)
    a, b, c, unrelated = [r["box_norm_canonical"] for r in out["regions"]]
    assert a[2] == b[0] == c[0] and unrelated[0] == 0.5025
    assert out["pixel_audit"]["shared_wall_gap_after"] == 0


def test_ray_finds_outward_wall_but_does_not_cross_other_ocr():
    img = paper()
    img[100:350, 600] = 0
    cell = region("R01", [100, 100, 300, 350], right=True)
    edge = measure_page(img, page(), [cell])["regions"][0]["edge_details"]["right"]
    assert edge["mode"] == "ray" and edge["measured_px"] == 600.5
    other = region("R02", [350, 100, 700, 350], [9])
    observed = measure_page(img, page(ocr(9, [370, 150, 500, 164])), [cell, other])
    assert observed["regions"][0]["borders"]["right"] == "none"


def test_repeated_equals_differ_from_genuine_dashes():
    img = paper()
    for x in range(100, 900, 20):
        img[100:102, x : x + 12] = 0
    cell = region("R01", [100, 100, 900, 300])
    assert measure_page(img, page(), [cell])["regions"][0]["borders"]["top"] == "dashed"
    img[105:107] = img[100:102]
    out = measure_page(img, page(), [cell])
    assert out["regions"][0]["borders"]["top"] == "none"


@pytest.mark.parametrize(
    ("role", "expected"), [("cargo_header", "shaded_header"), ("notify", "light_tint")]
)
def test_fill_is_relative_to_colored_paper_and_does_not_add_edges(role, expected):
    img = paper((228, 215, 156))
    cell = region("R01", [100, 100, 650, 250], role=role)
    assert measure_page(img, page(), [cell])["regions"][0]["fill_style"] == "none"
    img[100:250, 100:650] = (165, 150, 120)
    out = measure_page(img, page(), [cell])["regions"][0]
    assert out["fill_style"] == expected
    assert set(out["borders"].values()) == {"none"}


def test_tick_body_and_undivided_columns_are_independent():
    img = paper()
    # Strong upright rules immediately beside captions, far from the gap midpoint.
    img[100:141, 298] = 0
    img[160:600, 498] = 0
    img[100:600, 698:700] = 0
    lines = [ocr(i, [x, 105, x + 35, 130]) for i, x in enumerate((110, 300, 500, 700, 850))]
    head = region("R01", [100, 100, 920, 145], range(5), role="cargo_header")
    head["table_column_headers"] = [[i] for i in range(5)]
    body = region("R02", [100, 145, 920, 600], role="cargo_canvas")
    out = measure_page(img, page(*lines), [head, body])
    cols = out["cargo_columns"]
    assert [c["x_start"] for c in cols] == pytest.approx([0.11, 0.2985, 0.4985, 0.699, 0.85])
    assert [c["hdr_left_divider"] != "none" for c in cols] == [False, True, False, True, False]
    assert [c["body_left_divider"] != "none" for c in cols] == [False, False, True, True, False]
    assert out["container_columns"] == out["freight_columns"] == []
    out = measure_page(img, page(*lines), [head])
    assert out["cargo_columns"][1]["body_left_divider"] is None
    assert "pixel_divider_unresolved" in out["review_reasons"]


def test_single_open_fused_and_oversized_headers_are_distinct():
    img = paper()
    head = region("R01", [100, 100, 920, 145], [0], role="cargo_header")
    head["table_column_headers"] = [[0]]
    lines = page(ocr(0, [110, 105, 400, 130]))
    cols = measure_page(img, lines, [head])["cargo_columns"]
    assert len(cols) == 1 and cols[0]["body_left_divider"] == "none"
    img[100:145, 250] = 0
    out = measure_page(img, lines, [head])
    assert out["cargo_columns"] is None
    assert "pixel_header_internal_rule" in out["review_reasons"]
    head["table_columns_resolved"] = False
    assert measure_page(paper(), lines, [head])["cargo_columns"] is None
    head["table_columns_resolved"] = True
    head["static_line_ids"] = list(range(8))
    head["table_column_headers"] = [[i] for i in range(8)]
    many = page(*(ocr(i, [x, 105, x + 30, 130]) for i, x in enumerate(range(110, 910, 100))))
    assert measure_page(img, many, [head])["cargo_columns"] is None


def test_vector_geometry_must_agree_with_pixels_and_physical_source_slot():
    img = paper()
    cell = region("R01", [100, 100, 400, 200])
    raw = dict(sha256="src", page_index=5, raster_sha256="hash", width_raw=1000, height_raw=1000)
    identity = [1, 0, 0, 1, 0, 0]
    path = dict(
        kind="path",
        active=True,
        stroke_rgba=[0, 0, 0, 255],
        object_id=[9],
        clipped=False,
        stroke_width=0.5,
        dash_array=[],
        ctm=identity,
        segments=[["M", 100, 100, False], ["L", 400, 100, False]],
    )
    vectors = dict(raw, objects=[path], frame=dict(pdf_to_raster=identity, raster_to_pdf=identity))
    data = dict(
        page(),
        source_sha256="src",
        source_page_index=5,
        page_index=0,
        raster_sha256="hash",
        width_raw=1000,
        height_raw=1000,
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
    )
    wired = [dict(box_norm=[0.1, 0.1, 0.4, 0.2], score=0.99)]
    out = measure_page(img, data, [cell], vectors=vectors, wired=wired)
    assert out["regions"][0]["borders"]["top"] == "none"
    assert out["regions"][0]["corroboration"]["wired"]["iou"] == 1
    img[99:101, 100:400] = 0
    edge = measure_page(img, data, [cell], vectors=vectors)["regions"][0]["edge_details"]["top"]
    assert edge["corroborated_pt"] == 0.5 and edge["weight"] == "hairline"
    path["clipped"] = True
    edge = measure_page(img, data, [cell], vectors=vectors)["regions"][0]["edge_details"]["top"]
    assert "vector_matches" in edge and "corroborated_pt" not in edge
    with pytest.raises(ValueError, match="identity"):
        measure_page(img, data, [cell], vectors=dict(vectors, page_index=0))
    with pytest.raises(ValueError, match="wired"):
        measure_page(img, data, [cell], wired=[dict(box_norm=[-0.1, 0.1, 0.4, 0.2], score=0.99)])


def test_polygon_ink_mask_alignment():
    rec = ocr(0, [140, 125, 240, 147])
    rec["polygon_raw"] = [[140, 130], [240, 125], [240, 142], [140, 147]]
    data = dict(page(rec), deskew_M_fwd=[[1, 0, 0], [0, 1, 0]])
    cell = region("R01", [100, 100, 500, 160], [0])
    out = measure_page(paper(), data, [cell])
    assert out["pixel_audit"]["text_support"] == "native_polygons"
    data["deskew_M_fwd"][1][2] = 10
    with pytest.raises(ValueError, match="Detached OCR"):
        measure_page(paper(), data, [cell])
