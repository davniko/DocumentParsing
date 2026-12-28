"""Reproduce the observed vertical donor, partial canvas and semi-ruled failure modes."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from document_ocr.synthesis.flow_v8.physical_form import (
    NORMALIZED_SIZE_TOLERANCE,
    primary_cargo_region,
    repair_starved_vertical_bands,
    solve_shared_x_boundaries,
)
from document_ocr.synthesis.flow_v8.renderer import RenderRegionSpec
from document_ocr.synthesis.flow_v8.schema import BoxTuple, GuillotineNode
from document_ocr.synthesis.flow_v8.tree_codec import (
    NODE_KIND_V,
    FlattenedTreeArrays,
    flatten_tree_unbounded,
)


def _split(axis: Literal["V", "H"], *parts: tuple[float, GuillotineNode]) -> GuillotineNode:
    return GuillotineNode(axis, tuple(p[0] for p in parts), tuple(p[1] for p in parts))


def _leaf(index: int) -> GuillotineNode:
    return GuillotineNode("leaf", leaf_idx=index)


def _layout(node: GuillotineNode) -> tuple[FlattenedTreeArrays, np.ndarray]:
    """Resolve all nodes in the same order used by the Flow sampler."""
    flat = flatten_tree_unbounded(node)
    boxes = []

    def visit(part: GuillotineNode, frame: BoxTuple) -> None:
        boxes.append(frame)
        if not part.children:
            return
        x1, y1, x2, y2 = frame
        cut = y1 if part.kind == "V" else x1
        for weight, child in zip(part.ratios, part.children, strict=True):
            ratio = weight / sum(part.ratios)
            if part.kind == "V":
                end = cut + ratio * (y2 - y1)
                visit(child, (x1, cut, x2, end))
            else:
                end = cut + ratio * (x2 - x1)
                visit(child, (cut, y1, end, y2))
            cut = end

    visit(node, (0.0, 0.0, 1.0, sum(node.ratios)))
    return flat, np.array(boxes)


def _repair(node: GuillotineNode, roles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    flat, original = _layout(node)
    source = original.copy()
    result = repair_starved_vertical_bands(flat, original, roles)
    np.testing.assert_array_equal(original, source)
    np.testing.assert_array_equal(result[:, [0, 2]], source[:, [0, 2]])
    np.testing.assert_array_equal(result[0], source[0])
    for parent, kind in enumerate(flat.node_kind):
        children = result[flat.node_parent == parent]
        if not len(children):
            continue
        if kind == NODE_KIND_V:
            assert children[0, 1] == result[parent, 1]
            assert children[-1, 3] == result[parent, 3]
            np.testing.assert_array_equal(children[:-1, 3], children[1:, 1])
        else:
            assert np.all(children[:, 1] == result[parent, 1])
            assert np.all(children[:, 3] == result[parent, 3])
    leaves = flat.node_leaf_idx >= 0
    centers = original[leaves][:, (1, 3)].mean(axis=1)
    assert np.all(centers >= result[leaves, 1] - NORMALIZED_SIZE_TOLERANCE)
    assert np.all(centers <= result[leaves, 3] + NORMALIZED_SIZE_TOLERANCE)
    return source[leaves], result[leaves]


def test_nested_donor_respects_each_descendant_in_parallel_columns() -> None:
    # Scaling the whole band to .195 would take the shipper below .044.
    column = _split("V", (0.04475, _leaf(0)), (0.16025, _leaf(1)))
    donor = _split("H", (0.55, column), (0.45, _leaf(2)))
    tree = _split("V", (0.205, donor), (0.004, _leaf(3)))
    _, boxes = _repair(tree, ["shipper", "legal_prose", "other_static_box", "date_of_issue"])
    heights = boxes[:, 3] - boxes[:, 1]
    assert heights[0] >= 0.044 - NORMALIZED_SIZE_TOLERANCE
    assert heights[3] == pytest.approx(0.014)


def test_coincident_float32_cuts_follow_tree_order() -> None:
    # The last cut of a nested column rounds to the same y as its parent's
    # bottom. Sorting by y alone can visit the parent before its prerequisite.
    inner = _split("V", (0.000018, _leaf(0)), (1e-13, _leaf(1)))
    band = _split("H", (0.50, inner), (0.50, _leaf(2)))
    outer = _split("V", (0.000018, band), (0.029, _leaf(3)), (0.18, _leaf(4)))
    flat, boxes = _layout(outer)
    raw = boxes.astype(np.float32)
    _, top, _, bottom = raw[flat.node_leaf_idx == 1][0]
    assert top == bottom
    result = repair_starved_vertical_bands(
        flat,
        raw,
        ["legal_prose", "issue_place_date", "other_static_box", "signature", "other_static_box"],
    )
    heights = (result[:, 3] - result[:, 1])[flat.node_leaf_idx >= 0]
    assert heights[1] == pytest.approx(0.014)
    assert heights[3] >= 0.024 - NORMALIZED_SIZE_TOLERANCE


def test_split_cargo_cannot_displace_route_or_schedule_to_invent_capacity() -> None:
    # A separate container schedule immediately follows the compact goods section.
    sizes = (0.028, 0.0194, 0.028, 0.005, 0.232)
    tree = _split("V", *((s, _leaf(i)) for i, s in enumerate(sizes)))
    source, boxes = _repair(
        tree,
        [
            "port_loading",
            "cargo_header",
            "cargo_canvas",
            "container_header",
            "container_schedule_band",
        ],
    )
    np.testing.assert_allclose(boxes, source, atol=1e-14)


def test_spacer_can_supply_writable_primary_but_secondary_is_not_expanded() -> None:
    tree = _split(
        "V", (0.012, _leaf(0)), (0.06, _leaf(1)), (0.08, GuillotineNode("spacer")), (0.20, _leaf(2))
    )
    source, boxes = _repair(tree, ["cargo_canvas", "cargo_canvas", "legal_prose"])
    assert boxes[1, 3] - boxes[1, 1] == pytest.approx(0.105)
    np.testing.assert_allclose(boxes[[0, 2]], source[[0, 2]], atol=1e-14)


def test_narrow_subdivision_cannot_be_made_writable_by_adding_height() -> None:
    band = _split("H", (0.20, _leaf(0)), (0.80, _leaf(1)))
    source, boxes = _repair(
        _split("V", (0.023, band), (0.20, GuillotineNode("spacer"))),
        ["cargo_canvas", "legal_prose"],
    )
    np.testing.assert_array_equal(boxes, source)


def test_partial_canvas_height_protected_when_another_role_needs_slack() -> None:
    band = _split("H", (0.2, _leaf(0)), (0.8, _leaf(1)))
    tree = _split("V", (0.023, band), (0.009, _leaf(2)), (0.18, _leaf(3)))
    _, result = _repair(tree, ["cargo_canvas", "legal_prose", "bl_number", "legal_prose"])
    assert result[0, 3] - result[0, 1] >= 0.023 - NORMALIZED_SIZE_TOLERANCE
    assert result[2, 3] - result[2, 1] == pytest.approx(0.0165)


def test_secondary_growth_must_not_steal_ownership() -> None:
    # The second canvas shares a band with an undersized party. Expanding it
    # unchecked would make it the new largest, despite the separate header.
    band = _split("H", (0.90, _leaf(1)), (0.10, _leaf(2)))
    source, boxes = _repair(
        _split("V", (0.039, _leaf(0)), (0.038, band), (0.008, GuillotineNode("spacer"))),
        ["cargo_canvas", "cargo_canvas", "shipper"],
    )
    assert boxes[2, 3] - boxes[2, 1] > source[2, 3] - source[2, 1]
    assert np.prod(boxes[0, 2:] - boxes[0, :2]) > np.prod(boxes[1, 2:] - boxes[1, :2])


def test_canvas_selector_uses_largest_area_and_first_tie() -> None:
    def region(name: str, role: str, width: float, height: float) -> RenderRegionSpec:
        return RenderRegionSpec(name, role, "cargo_table", (0.0, 0.0, width, height), (True,) * 4)

    header = region("H", "cargo_header", 1.0, 0.50)
    narrow = region("A", "cargo_canvas", 0.125, 0.50)
    body = region("B", "cargo_canvas", 1.0, 0.125)
    tie = region("C", "cargo_canvas", 0.5, 0.25)
    assert primary_cargo_region([header]) is None
    assert primary_cargo_region([header, narrow, body, tie]) is body


def test_roundoff_ignored_but_true_shortfall_repaired() -> None:
    for shortage in (1e-14, NORMALIZED_SIZE_TOLERANCE * 2):
        tree = _split("V", (0.044 - shortage, _leaf(0)), (0.025, GuillotineNode("spacer")))
        source, boxes = _repair(tree, ["notify"])
        if shortage < NORMALIZED_SIZE_TOLERANCE:
            np.testing.assert_array_equal(boxes, source)
        else:
            assert boxes[0, 3] - boxes[0, 1] == pytest.approx(0.044, abs=1e-14)


def test_semi_spine_uses_grid_range_only_at_an_evidenced_wall() -> None:
    top = _split("H", (0.44, _leaf(0)), (0.56, _leaf(1)))
    bottom = _split("H", (0.58, _leaf(2)), (0.42, _leaf(3)))
    flat, original = _layout(_split("V", (0.10, top), (0.10, bottom)))
    roles = ["shipper", "bl_number", "consignee", "booking_ref"]
    sides = np.zeros_like(original)
    unruled = solve_shared_x_boundaries(flat, original, roles, sides, form_style="semi_ruled_horiz")
    np.testing.assert_array_equal(unruled, original)
    sides[flat.node_leaf_idx == 1, 0] = 1
    ruled = solve_shared_x_boundaries(flat, original, roles, sides, form_style="semi_ruled_horiz")
    leaves = ruled[flat.node_leaf_idx >= 0]
    np.testing.assert_allclose(leaves[[0, 2], 2], 0.51, atol=1e-14)
    np.testing.assert_array_equal(leaves[[0, 2], 2], leaves[[1, 3], 0])
