"""Offline R38 typography contract and counterexamples. All marks are synthetic."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.r38_refine.typography import analyze
from scripts.r38_supervision import frames


def _quad(x, y, u, v):
    return [[x, y], [u, y], [u, v], [x, v]]


def _run(text, box, font=0, **changes):
    obj = dict(
        kind="text",
        active=True,
        render_mode=0,
        clipped=False,
        fill_rgba=[0, 0, 0, 255],
        font_size=8.0,
        ctm=[1, 0, 0, 1, 0, 0],
        text=text,
        quad_raster=_quad(*box),
        font_index=font,
    )
    obj.update(changes)
    return obj


def _case(items, runs=(), orientation="horizontal", *, deskew=False):
    lines = []
    region = dict(
        id="R01",
        static_line_ids=[],
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
        ownership_confidence_mask={},
        orientation=orientation,
        static_chrome_kind="caption_only",
        caption_placement="top_left",
    )
    for i, (text, polygon, kind) in enumerate(items):
        pts = np.array(polygon)
        lines.append(
            dict(
                native_idx=i,
                detection_index=i,
                text=text,
                polygon_raw=polygon,
                box_raw=[*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist()],
            )
        )
        if not text.strip():
            continue
        if isinstance(kind, tuple):
            fixed, entered = kind
            region["mixed_line_splits"].append(
                dict(
                    line_id=i,
                    static_text=fixed,
                    clerk_text=entered,
                    static_span=[text.index(fixed), text.index(fixed) + len(fixed)],
                    clerk_span=[text.index(entered), text.index(entered) + len(entered)],
                )
            )
            kind = "mixed"
        region[kind + "_line_ids"].append(i)
        region["ownership_confidence_mask"][str(i)] = (
            "unresolved" if kind == "unresolved" else "proposed"
        )
    identity = dict(
        role="F",
        split="train",
        use="bill",
        width_raw=1000,
        height_raw=1000,
        raster_sha256="b" * 64,
        page_sha256="c" * 64,
        clockwise_degrees=0,
        training_approved=False,
        raster_only=False,
    )
    matrix = [[0.8, 0.6, 0], [-0.6, 0.8, 600]] if deskew else [[1, 0, 0], [0, 1, 0]]
    page = dict(
        **identity,
        source_sha256="a" * 64,
        source_page_index=3,
        page_index=0,
        pdf_id="test",
        ocr_pipeline="native",
        deskew_wh=[1400, 1400] if deskew else [1000, 1000],
        deskew_M_fwd=matrix,
        deskew_M_inv=np.linalg.inv([*matrix, [0, 0, 1]])[:2].tolist(),
    )
    page["inverse_error_px"], corners, boxes = frames.projection(page, lines)
    for line, quad, box in zip(lines, corners.tolist(), boxes.tolist(), strict=True):
        line.update(raw_box_corners_deskewed=quad, box_deskewed=box)
    proposal = dict(**deepcopy(page), reader_errors=[], regions=[region])
    vector = dict(
        **identity,
        source_kind="pdf",
        sha256="a" * 64,
        page_index=3,
        objects=list(runs),
        counts={"text": len(runs)},
        frame={"pdf_to_raster": [1, 0, 0, -1, 0, 1000]},
        fonts=[
            dict(base="ABCDEF+Helvetica-Bold", family="Chrome Sans MM", embedded=0),
            dict(base="CourierNew", family="Courier", embedded=1),
        ]
        if runs
        else [],
    )
    return dict(**page, ocr_lines=lines), proposal, vector


def test_separate_font_declarations_geometry_and_native_offsets():
    # An entry precedes the caption. The PDF objects are in reverse spatial order.
    case = _case(
        [
            (" ", _quad(0, 0, 8, 8), None),
            ("77  Νº:", _quad(10, 20, 110, 40), ("Νº:", "77")),
        ],
        [
            _run("Νº:", (70, 21, 106, 37)),
            _run("7", (32, 26, 54, 34), 1),
            _run("7", (12, 26, 30, 34), 1),
        ],
    )
    original = deepcopy(case)
    out = analyze(*case)
    assert case == original
    assert analyze(*case) == out == json.loads(json.dumps(out, allow_nan=False))
    assert "Νº:" not in json.dumps(out, ensure_ascii=False)
    assert out["training_approved"] is False
    (line,) = out["lines"]
    assert line["native_idx"] == 1
    assert [run["object_index"] for run in line["runs"]] == [2, 1, 0]
    entry, caption = line["pieces"]
    assert entry["kind"] == "entered" and entry["span"] == [0, 2]
    assert entry["pdf_h_px"] == 8
    assert caption["span"] == [4, 7] and caption["kind"] == "fixed"
    assert caption["pdf_box_px"] == [70, 21, 106, 37]
    (region,) = out["regions"]
    assert region["n_static_lines_bucket"] == "1"
    assert region["caption_h_norm"] is None
    assert region["pdf_caption_h_norm"] == 16 / 1000
    assert out["entered"]["observed_base"] == "CourierNew"
    assert out["entered"]["declared_family"] is None
    assert out["fixed"]["declared_family"] == "Helvetica"
    assert out["fonts"][0]["substitute_family_signal"]
    assert not out["fonts"][0]["native"]["embedded"]


def test_shared_object_is_not_two_measured_boxes():
    out = analyze(
        *_case(
            [
                ("DESK", _quad(0, 0, 100, 20), "static"),
                ("Ref № 99", _quad(0, 30, 100, 60), ("Ref №", "99")),
            ],
            [_run("DESK", (5, 1, 96, 19)), _run("Ref№99", (2, 32, 98, 58))],
        )
    )
    (region,) = out["regions"]
    assert region["n_static_lines_bucket"] == "2"
    assert region["caption_h_norm"] is region["pdf_caption_h_norm"] is None
    assert out["fixed"]["font_chars"] == {"0": 8}
    assert out["entered"]["font_chars"] == {"0": 2}
    for piece in out["lines"][1]["pieces"]:
        assert piece["pdf_box_px"] is piece["pdf_h_px"] is None
        assert piece["pdf_box_status"] == "cross_boundary_run"


def test_measures_deskewed_true_polygon_not_raw_box_and_rotated_transverse_extent():
    case = _case(
        [("label", [[100, 100], [180, 160], [168, 176], [88, 116]], "static")], deskew=True
    )
    assert case[0]["ocr_lines"][0]["box_deskewed"][3] == 688
    assert analyze(*case)["regions"][0]["caption_h_norm"] == pytest.approx(20 / 1400)
    out = analyze(
        *_case([("rule", _quad(50, 10, 63, 930), "static")], orientation="rotated_ccw_90")
    )
    assert out["lines"][0]["axis_status"] == "polygon_axis_only"
    assert out["regions"][0]["caption_h_norm"] == 13 / 1000


@pytest.mark.parametrize("dy", [-1, 1])
def test_orientation_sign_comes_from_pdf_and_display(dy):
    out = analyze(
        *_case(
            [("UP", _quad(50, 10, 65, 950), "static")],
            [_run("UP", (52, 11, 64, 945), ctm=[0, dy, -dy, 0, 0, 0])],
            "rotated_ccw_90",
        )
    )
    (line,) = out["lines"]
    (region,) = out["regions"]
    assert line["pdf_status"] == "exact_sequence"
    assert region["pdf_caption_h_norm"] == 12 / 1000
    if dy < 0:
        assert line["pdf_direction"] == "rotated_cw_90"
        assert region["caption_h_norm"] is None
        assert "pdf_direction_conflict" in region["review_reasons"]
    else:
        assert line["pdf_direction"] == "rotated_ccw_90"
        assert region["caption_h_norm"] == 15 / 1000


def test_absence_requires_positive_evidence_and_unresolved_characters_count_against_majority():
    case = _case([("DATA", _quad(20, 0, 110, 20), "clerk")])
    region = case[1]["regions"][0]
    assert analyze(*case)["regions"][0]["n_static_lines_bucket"] is None
    region.update(caption_placement="none", static_chrome_kind="none")
    result = analyze(*case)
    assert result["regions"][0]["n_static_lines_bucket"] == "0"
    assert result["regions"][0]["caption_h_norm"] == 0
    assert result["fixed"]["observed_base"] is None
    out = analyze(
        *_case(
            [
                ("No", _quad(0, 0, 50, 20), "static"),
                ("x", _quad(0, 50, 20, 70), "unresolved"),
                ("y", _quad(0, 75, 30, 95), "static"),
            ],
            [_run("No", (1, 1, 48, 18))],
        )
    )
    assert out["fixed"]["observed_base"] is out["fixed"]["declared_family"] is None
    assert out["fixed"]["uncertain_chars"] == out["fixed"]["unmatched_chars"] == 1
    assert out["regions"][0]["n_static_lines_bucket"] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(render_mode=3),
        dict(render_mode=7),
        dict(clipped=True),
        dict(active=False),
        dict(fill_rgba=[0, 0, 0, 0]),
        dict(text="ab"),
        dict(text=None),
        dict(quad_raster=_quad(-1, 0, 30, 19)),
        dict(quad_raster=_quad(3, 3, 7, 9)),
    ],
)
def test_rejects_invisible_or_unverified_declarations(change):
    obj = _run("AB", (2, 1, 38, 19))
    obj.update(change)
    out = analyze(*_case([("AB", _quad(0, 0, 40, 20), "static")], [obj]))
    assert out["fixed"]["observed_base"] is None
    assert out["regions"][0]["pdf_caption_h_norm"] is None
    assert out["regions"][0]["caption_h_norm"] == 0.02


def test_no_proportional_split_or_ambiguous_matching():
    line = ("AB", _quad(0, 0, 40, 20), "static")
    obj = _run("AB", (2, 1, 38, 19))
    out = analyze(*_case([line, line], [obj]))
    assert {line["pdf_status"] for line in out["lines"]} == {"ambiguous_detection"}
    out = analyze(*_case([line], [obj, obj]))
    assert out["lines"][0]["pdf_status"] == "ambiguous_order"
    assert out["fixed"]["font_chars"] == {}
    out = analyze(*_case([("AB", _quad(0, 0, 40, 20), ("A", "B"))]))
    assert out["regions"][0]["n_static_lines_bucket"] == "1"
    assert all(piece["pdf_box_px"] is None for piece in out["lines"][0]["pieces"])


def test_refuses_unbound_references_wrong_offsets_and_conflicted_ownership():
    case = _case([("AB", _quad(0, 0, 40, 20), ("A", "B"))])
    case[2]["page_index"] = 0
    with pytest.raises(ValueError, match="join"):
        analyze(*case)
    case[2]["page_index"] = 3
    r = case[1]["regions"][0]
    r["mixed_line_splits"][0]["static_span"] = [0, 2]
    with pytest.raises(ValueError, match="mixed spans"):
        analyze(*case)
    r["mixed_line_splits"][0]["static_span"] = [0, 1]
    r["ownership_confidence_mask"]["0"] = "unresolved"
    out = analyze(*case)
    assert out["regions"][0]["n_static_lines_bucket"] is None
    assert out["fixed"]["nonspace_chars"] == out["entered"]["nonspace_chars"] == 0
    r["static_line_ids"] = [0]
    with pytest.raises(ValueError, match="ownership"):
        analyze(*case)


def test_conflicting_advances_retain_evidence_without_forcing_a_direction():
    out = analyze(
        *_case(
            [("AB", _quad(0, 0, 40, 20), "static")],
            [_run("A", (1, 1, 18, 18)), _run("B", (22, 1, 38, 18), ctm=[0, 1, -1, 0, 0, 0])],
        )
    )
    (line,) = out["lines"]
    assert line["axis_status"] == "inconsistent_advances"
    assert line["unaligned_objects"] == [0, 1]
    assert out["regions"][0]["caption_h_status"] == "unresolved_axis"
    assert out["fixed"]["declared_family"] is None


def test_degenerate_or_unknown_orientation_and_unsupported_family_remain_explicit():
    out = analyze(
        *_case(
            [("AB", _quad(0, 0, 40, 20), "static")],
            [_run("AB", (1, 1, 39, 19), 1), _run("AB", (1, 1, 39, 19), ctm=[1, 1, 1, 1, 0, 0])],
            orientation=None,
        )
    )
    assert out["text_objects"] == {"candidate": 1, "degenerate_text_transform": 1}
    assert out["lines"][0]["axis_status"] == "unknown_orientation"
    assert out["regions"][0]["caption_h_norm"] is None
    assert out["fixed"]["observed_base"] == "CourierNew"
    assert out["fixed"]["declared_family_status"] == "unsupported_base"
    assert out["fixed"]["declared_family"] is None


def test_polygon_filter_rejects_envelope_only_hit():
    out = analyze(
        *_case([("AB", [[0, 0], [40, 0], [0, 20]], "static")], [_run("AB", (15, 5, 39, 19))])
    )
    assert out["text_objects"] == {"no_detection": 1}
    assert out["lines"][0]["pdf_status"] == "no_candidates"
