"""Subpixel, clipped, mismatched and ambiguous ML allocation checks."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_r38_ml_projection_audit import _example

from scripts.r38_refine import masks, ml_boxes


@pytest.fixture
def sample(monkeypatch):
    parent, _, _, frame = _example()
    frame.eligible = {"R02"}
    frame.moved = set()
    frame.centers = {"R02": [0.2, 0.2, 0.2, 0.2]}
    points = np.array(
        [[5, 15, 5, 15], [20, 20, 20, 20], [60, 30, 60, 30], [50, 41, 50, 41]], dtype=float
    )
    monkeypatch.setattr(ml_boxes.extents, "_geometry", lambda p: (None, None, points))
    page = {"deskew_wh": [100, 100], "ocr_lines": [{"text": "X"} for _ in range(4)]}
    regions = [
        dict(
            id=k,
            ownership_confidence_mask={str(i): "proposed"},
            clerk_line_ids=[i],
            static_line_ids=[],
            unresolved_line_ids=[],
            mixed_line_ids=[],
            edge_details={s: {"status": "no_supported_rule"} for s in masks.SIDES},
        )
        for i, k in enumerate(sorted(frame.boxes))
    ]
    rules = dict(
        rectangles=[dict(native_centers=[1], all_pdf_corroborated=True, box_px=[10, 10, 50, 40])]
    )
    args = ({"regions": regions}, {"rules": rules}, page, frame, parent["targets"])
    return SimpleNamespace(args=args, points=points, frame=frame, rows=regions, rules=rules)


def test_allocated_open_positions_and_exact_shared_boundary(sample):
    got, veto, near = ml_boxes.analyze(*sample.args)
    assert set(got) == {"R02"} and got["R02"]["coordinates"] == {"y1": 0.1, "y2": 0.4}
    assert got["R02"]["evidence"]["corroborated_compartments"] == [0]
    assert got["R02"]["evidence"]["placement_paired"] is True
    assert veto == {"R04": "placement_or_instance_dispute"} and near == {}


@pytest.mark.parametrize(
    "change",
    [
        "no_membership",
        "bad_ownership",
        "duplicate",
        "unseen",
        "outside",
        "collapsed",
        "empty",
        "bad_shape",
        "nan",
        "foreign_id",
    ],
)
def test_invalid_frame_fails_loudly(sample, change):
    f = sample.frame
    if change == "no_membership":
        sample.points[1, 0] = 9
    if change == "bad_ownership":
        sample.rows[1]["ownership_confidence_mask"] = {}
    if change == "duplicate":
        sample.rows[0]["clerk_line_ids"] = [1]
        sample.rows[0]["ownership_confidence_mask"] = {"1": "proposed"}
    if change == "unseen":
        sample.args[2]["ocr_lines"][0]["text"] = " "
    if change == "outside":
        f.boxes["R02"][2] = 1.01
    if change == "collapsed":
        f.boxes["R01"][2] = 0
    if change == "empty":
        f.boxes = {}
    if change == "bad_shape":
        f.boxes["R02"] = [0.1, 0.2]
    if change == "nan":
        f.boxes["R01"][0] = float("nan")
    if change == "foreign_id":
        sample.rows[0]["id"] = "R05"
    with pytest.raises(ValueError):
        ml_boxes.analyze(*sample.args)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("erased_peer", "overlapping_peer"),
        ("narrow", "overlapping_peer"),
        ("foreign", "foreign_center"),
        ("compartment", "competing_physical_compartment"),
        ("ownership", "conflicting_edge_search"),
        ("center", "conflicting_edge_search"),
        ("moved", "changed_frame"),
        ("empty", "no_attributed_line"),
    ],
)
def test_conflicts_remain_local(sample, change, reason):
    f = sample.frame
    if change == "erased_peer":
        f.boxes["R01"][2] = 0.119
    if change == "narrow":
        f.boxes["R01"][2] = 0.100001
    if change == "foreign":
        sample.points[2, 0] = 50
    if change == "compartment":
        sample.rules["rectangles"][0]["box_px"][1] = 4
    if change == "ownership":
        sample.rows[1]["edge_details"]["top"]["status"] = "ownership_conflict"
    if change == "center":
        sample.rows[1]["edge_details"]["bottom"]["status"] = "centre_conflict"
    if change == "moved":
        f.moved = {"R02"}
        f.eligible = set()
    if change == "empty":
        sample.rows[1].update(clerk_line_ids=[], ownership_confidence_mask={})
        sample.args[2]["ocr_lines"][1]["text"] = ""
    got, veto, near = ml_boxes.analyze(*sample.args)
    assert not got and veto["R02"] == reason
    assert bool(near) == (change == "narrow")
    if near:
        assert near["R02"]["peers"] == ["R01"]


def test_paired_placement_independent_from_ownership(sample):
    sample.frame.centers.clear()
    sample.rows[1]["unresolved_line_ids"] = sample.rows[1].pop("clerk_line_ids")
    sample.rows[1]["clerk_line_ids"] = []
    got, _, _ = ml_boxes.analyze(*sample.args)
    assert not got["R02"]["evidence"]["placement_paired"]
