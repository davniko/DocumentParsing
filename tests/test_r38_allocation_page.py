"""Measure only page attributes invariant to missing measurements."""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest

from scripts.r38_refine import allocation_page as page
from scripts.r38_refine import masks


def _token(spec, **kwargs):
    return masks.token({**dict.fromkeys(spec), **kwargs}, spec)


def _case(*, boxes=None, votes=None):
    if boxes is None:
        boxes = [[1 / 8, 1 / 8, 1 / 2, 7 / 8], [1 / 2, 1 / 8, 7 / 8, 7 / 8]]
    if votes is None:
        votes = [None] * (4 * len(boxes))
    keyed = {f"R{i + 1:02d}": box for i, box in enumerate(boxes)}
    regions = [
        _token(
            masks.REGION,
            semantic_role="shipper",
            region_kind="party_box",
            **dict(zip(masks.XY, box, strict=True)),
            **{"border_" + s: votes[4 * i + j] for j, s in enumerate(masks.SIDES)},
        )
        for i, box in enumerate(boxes)
    ]
    regions.extend(_token(masks.REGION) for _ in range(masks.REGION_COUNT - len(boxes)))
    data = dict(
        page=_token(masks.PAGE),
        regions=regions,
        tables={
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
        region_order=list(keyed),
        conditioning=_token(masks.CONDITION),
    )
    return data, SimpleNamespace(boxes=keyed, centers={})


def _set(data, i, k, v):
    token = data["regions"][i]
    token["values"][k] = v
    token["mask"][k] = v is not None


def test_recover_complete_sides_once():
    d, f = _case()
    d["page"] = _token(masks.PAGE, margin_left=1 / 8)
    prior = deepcopy(d)
    out = page.analyze(d, f, None)
    assert d == prior
    assert out["values"] == dict(margin_top=1 / 8, margin_right=1 / 8, margin_bottom=1 / 8)
    assert not out["upper_bounds"]
    assert out["votes"] == dict(unresolved=8)
    assert not out["training_approved"] and not out["inventory_approved"]


@pytest.mark.parametrize(
    ("votes", "expected"),
    [
        (["none"] * 8, "none"),
        (["none"] * 7 + [None], None),
        (["none"] * 7 + ["dashed"], None),
        (["dashed"] * 7 + ["hairline"], "hairline"),
        (["thin"] * 4 + ["medium"] * 3 + [None], None),
        (["thin"] * 4 + ["medium"] * 2 + [None, "none"], "thin"),
        ([None] * 4 + ["medium"] * 4, None),
    ],
)
def test_adversarial_unknown_votes(votes, expected):
    d, f = _case(votes=votes)
    q = page.analyze(d, f, None)
    assert q["values"].get("default_border_weight") == expected
    assert sum(q["votes"].values()) == 8


def test_count_shared_wall_twice():
    d, f = _case(votes=["none", "medium", "thin", "none", "thin", "none", "none", "none"])
    q = page.analyze(d, f, None)
    assert q["votes"]["thin"] == 2
    assert q["values"]["default_border_weight"] == "thin"


@pytest.mark.parametrize("axis", range(4))
def test_unique_extremum_despite_unobserved_interior_endpoint(axis):
    boxes = [[1 / 8, 1 / 8, 1 / 2, 7 / 8], [1 / 2, 1 / 8, 7 / 8, 7 / 8]]
    if axis >= 2:
        boxes.reverse()
    if axis % 2:
        boxes = [[b[1], b[0], b[3], b[2]] for b in boxes]
    d, f = _case(boxes=boxes)
    _set(d, 1, masks.XY[axis], None)
    out = page.analyze(d, f, None)
    name = masks.MARGINS[axis]
    assert out["values"][name] == 1 / 8
    assert out["evidence"][name] == dict(
        witness="R01", basis="separation", obstructions={"R02": "R01"}
    )


@pytest.mark.parametrize("k", ["region_kind", "semantic_role"])
@pytest.mark.parametrize("v", [None, "margin_sidebar"])
@pytest.mark.parametrize("index", [0, 1])
def test_sidebar_or_unresolved_identity_is_never_an_obstruction(k, v, index):
    d, f = _case()
    _set(d, 1, "x1", None)
    _set(d, index, k, v)
    q = page.analyze(d, f, None)
    assert "margin_left" not in q["values"] and q["upper_bounds"]["margin_left"] == 1 / 8


def test_center_is_only_an_upper_bound_unless_a_supported_side_attains_the_minimum():
    d, f = _case()
    _set(d, 0, "x1", None)
    _set(d, 0, "x2", None)
    f.centers["R01"] = [0.2, 0.25, 0.3, 0.6]
    q = page.analyze(d, f, None)
    assert q["upper_bounds"]["margin_left"] == 0.2
    assert q["evidence"]["margin_left"]["basis"] == "center"
    assert "margin_left" not in q["values"]
    _set(d, 1, "x1", None)
    _set(d, 1, "x2", None)
    q = page.analyze(d, f, None)
    assert q["upper_bounds"]["margin_right"] == 0.7
    f.centers.clear()
    q = page.analyze(d, f, None)
    assert not q["upper_bounds"] and set(q["values"]) == {"margin_top", "margin_bottom"}


def test_frame_zero_has_real_endpoint():
    d, f = _case(boxes=[[0, 0, 0.4, 0.5], [0.1, 0.6, 0.7, 0.9]])
    _set(d, 1, "x1", None)
    out = page.analyze(d, f, None)
    assert (
        out["values"]["margin_left"] == 0
        and out["evidence"]["margin_left"]["basis"] == "frame_edge"
    )


def test_exactly_five_percent_is_permitted_and_does_not_determine_margin():
    # The left cell has height 20/32. The right shares just 1/32
    # vertically and could extend below the witnessed left margin.
    d, f = _case(boxes=[[1 / 8, 1 / 8, 7 / 16, 6 / 8], [1 / 2, 23 / 32, 7 / 8, 1]])
    _set(d, 1, "x1", None)
    out = page.analyze(d, f, None)
    assert "margin_left" not in out["values"]
    assert out["upper_bounds"]["margin_left"] == 1 / 8


def test_uniformly_weaker_observations_do_not_create_exact_margin():
    d, f = _case()
    _set(d, 1, "x1", None)
    _set(d, 1, "y1", None)
    out = page.analyze(d, f, None)
    assert set(out["upper_bounds"]) == {"margin_left", "margin_top"}
    f.centers["R02"] = [0.6, 0.25, 0.7, 0.45]
    out = page.analyze(d, f, None)
    assert out["values"]["margin_left"] == 1 / 8
    assert "margin_top" not in out["values"]


@pytest.mark.parametrize("erase", ["cell", "track"])
def test_isolated_pages_keep_inequalities_only(erase):
    d, f = _case(votes=["thin"] * 8)
    proof = dict(erased=[], erased_tracks=[])
    if erase == "cell":
        proof["erased"].append("R02")
        d["regions"][1] = _token(masks.REGION)
    else:
        proof["erased_tracks"].append("cargo")
    q = page.analyze(d, f, proof)
    assert q["limited_by_erasure"] and not q["values"]
    assert set(q["upper_bounds"]) == set(masks.MARGINS)


@pytest.mark.parametrize("key", ["weight", "endpoint", "center", "erased", "page", "native"])
def test_reject_contradictions(key):
    d, f = _case()
    proof = dict(erased=[], erased_tracks=[])
    if key == "weight":
        d["page"] = _token(masks.PAGE, default_border_weight="thin")
    if key == "endpoint":
        f.boxes["R01"][0] = 0.6
    if key == "center":
        f.centers["R01"] = [0, 0.2, 0.3, 0.4]
    if key == "erased":
        proof["erased"].append("R01")
    if key == "page":
        d["page"] = _token(masks.PAGE, margin_bottom=0.5)
    if key == "native":
        f.centers["R03"] = [0, 0, 0.3, 0.4]
    with pytest.raises(ValueError):
        page.analyze(d, f, proof)


def test_all_grid_completions_agree_with_the_certified_side():
    # Remove x1, y1 on the right cell and compare to finite exhaustive
    # completions respecting the same center, frame, and A3.1 predicates.
    d, f = _case()
    _set(d, 1, "x1", None)
    _set(d, 1, "y1", None)
    f.centers["R02"] = [0.625, 0.5, 0.75, 0.75]
    out = page.analyze(d, f, None)
    left = []
    top = []
    for i, j in product(range(11), range(9)):
        x, y = i / 16, j / 16
        intersection = max(0, 0.5 - max(0.125, x)) * (0.875 - max(0.125, y))
        if 20 * intersection > min(0.375 * 0.75, (0.875 - x) * (0.875 - y)):
            continue
        left.append(min(0.125, x))
        top.append(min(0.125, y))
    assert set(left) == {out["values"]["margin_left"]}
    assert len(set(top)) > 1 and max(top) == out["upper_bounds"]["margin_top"]
