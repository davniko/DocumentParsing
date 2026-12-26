"""Cross the actual ML-only enclosure boundary without trusting crop exemptions."""

from collections import defaultdict
from copy import deepcopy

import numpy as np
import pytest
import test_r38_independent_boxes as source

from scripts.r38_refine import independent_enclosures as ie
from scripts.r38_refine import later_components, masks, ml_projection
from scripts.r38_supervision.store import encode, sha

observed = source.observed
pair = source.case


@pytest.fixture
def sample(pair):
    return pair


def _read(c, review=None):
    return ie.analyze(c.p, c.m, c.o, c.row, c.data, c.proof, review, c.page, frame=c.frame)


def _spill(case, ruled=True):
    # The synthetic line is over a measured left rule or open top. Keep the
    # deskew matrix and the raw rectangle/polygon corner correspondence.
    native = case.page["ocr_lines"][1]
    x, y, u, v = (99, 260, 144, 280) if ruled else (124, 199, 144, 280)
    points = [[x, y], [u, y], [u, v], [x, v]]
    native.update(
        polygon_raw=points,
        box_raw=[x, y, u, v],
        raw_box_corners_deskewed=points,
        box_deskewed=[x, y, u, v],
    )
    case.p["pixel_audit"]["strict_spills"] = [1]
    case.p["extent_audit"]["polygon_spills"] = [1]
    status = "rule_separated" if ruled else "padding_consistent"
    evidence = dict(
        status=status,
        uncertainty=None,
        wall_status="observed" if ruled else "no_supported_rule",
        dark_inside=12,
        weak_outside=0,
        dark_outside=0,
        crossing_components=0,
        weak_wall_to_interior=False,
        weak_edge_pixels=0,
        dark_on_rule=6 if ruled else 0,
    )
    line = dict(
        region_id="R02",
        native_idx=1,
        status=status,
        dark_pixels=12,
        dark_beyond_pixels=0,
        center_outside=False,
        sides={"left" if ruled else "top": evidence},
    )
    case.m["ink"]["lines"] = [line]
    _sign(case)
    return line, evidence


def _sign(c):
    c.m["allocation"]["ink_sha256"] = sha(encode(c.m["ink"]))


def _envelope(c, base, lines, refs=None):
    if refs is None:
        refs = defaultdict(list)
    return ie._enclosed(base, 1, base.rects / base.extent, refs, lines, c.m, c.o)


def test_pinned_local_branch_never_uses_enclosure_overlay(sample):
    assert later_components.independent_boxes is ie.independent_boxes
    assert ie not in later_components.modules()
    assert {ie, ie.independent_boxes, ie.ink, ie.extents} <= set(ie.modules())
    assert ie in ml_projection.modules()
    assert _read(sample) == sample.call()
    sample.proof["cells"]["localized_objections"] = ["issue"]
    assert _read(sample) == {}


@pytest.mark.parametrize("ruled", [True, False])
def test_ink_witness_only_affects_coordinates(sample, ruled):
    line, _ = _spill(sample, ruled)
    assert sample.call() == {}
    prior = deepcopy((sample.proof, sample.data, sample.p, sample.m, sample.o))
    event = _read(sample)
    assert list(event) == ["R02"]
    item = event["R02"]
    assert item["source"] == "independent_geometry"
    assert item["coordinates"] == dict(zip(masks.XY, sample.frame.boxes["R02"], strict=True))
    assert item["evidence"]["enclosure"] == dict(
        method="separated_ink",
        normalized_outside=[1],
        normalized_incoming=[],
        outside=[1],
        incoming=[],
        separated=[dict(native_idx=1, sides={"left" if ruled else "top": line["status"]})],
    )
    assert b"Label" not in encode(event)
    assert event == _read(sample)
    assert prior == (sample.proof, sample.data, sample.p, sample.m, sample.o)


@pytest.mark.parametrize(
    "field,value",
    [
        ("uncertainty", "competing_detection"),
        ("weak_outside", 1),
        ("dark_outside", 1),
        ("crossing_components", 1),
        ("dark_inside", 0),
        ("dark_on_rule", 0),
        ("weak_wall_to_interior", True),
        ("wall_status", "no_supported_rule"),
        ("status", "uncertain"),
    ],
)
def test_no_weak_or_crossing_ink(sample, field, value):
    _, detail = _spill(sample)
    detail[field] = value
    _sign(sample)
    assert not _read(sample)


@pytest.mark.parametrize(
    "field,value",
    [
        ("region_id", "R01"),
        ("status", "uncertain"),
        ("center_outside", True),
        ("sides", {}),
        ("dark_pixels", 0),
        ("dark_beyond_pixels", 1),
    ],
)
def test_native_witness_must_be_complete(sample, field, value):
    line, _ = _spill(sample)
    line[field] = value
    _sign(sample)
    assert not _read(sample)


@pytest.mark.parametrize(
    "failure", ["present", "missing", "shifted", "shared", "vector", "masked", "multi"]
)
def test_wall_controls(sample, failure):
    line, side = _spill(sample)
    if failure == "present":
        sample.m["rules"]["regions"][1]["edges"]["left"]["status"] = "multiple_bands"
    if failure == "missing":
        sample.witness["status"] = "uncertain"
    if failure == "shifted":
        sample.witness["center_px"] += 0.1
    if failure == "shared":
        sample.witness["proof"]["shared_wall"] = {}
    if failure == "vector":
        sample.edge["vector_conflict"] = True
    if failure == "masked":
        sample.witness["coordinate_mask"] = False
    if failure == "multi":
        line["sides"]["top"] = side
        _sign(sample)
    assert not _read(sample)


@pytest.mark.parametrize("failure", ["edge", "vlm", "status", "paths", "physical"])
def test_open_controls(sample, failure):
    _, side = _spill(sample, False)
    if failure == "edge":
        side["weak_edge_pixels"] = 1
    if failure == "vlm":
        sample.cell["vlm_borders"]["top"] = True
    if failure == "status":
        side["wall_status"] = "observed"
    if failure == "paths":
        sample.m["rules"]["regions"][1]["edges"]["top"]["paths"] = [{}]
    if failure == "physical":
        sample.m["rules"]["regions"][1]["edges"]["top"]["status"] = "dark_band"
    _sign(sample)
    assert not _read(sample)


@pytest.mark.parametrize("failure", ["binding", "proposal", "raster", "duplicate", "missing"])
def test_no_detached_ink(sample, failure):
    line, _ = _spill(sample)
    ink = sample.m["ink"]
    if failure == "proposal":
        ink["proposal_sha256"] = "0" * 64
    if failure == "raster":
        ink["deskewed_bgr_sha256"] = "0" * 64
    if failure == "duplicate":
        ink["lines"].append(dict(line))
    if failure == "missing":
        ink["lines"] = []
    if failure == "binding":
        line["dark_pixels"] += 1
    else:
        _sign(sample)
    with pytest.raises(ValueError, match="Detached enclosure ink"):
        _read(sample)


@pytest.mark.parametrize("owned,incoming", [(True, True), (False, True), (True, False)])
def test_enclosing_box_empty_corners_only(sample, owned, incoming):
    base = ie.geometry_checks.Baseline(sample.page, sample.p)
    assert not _envelope(sample, base, {})
    lines = {}
    if owned:
        base.boxes[1, 0] = 99
        lines[1] = dict(
            region_id="R02", native_idx=1, status="box_only", sides={}, center_outside=False
        )
        assert not _envelope(sample, base, {})
    if incoming:
        base.boxes[0, 2] = 101
    w = _envelope(sample, base, lines)
    assert w["method"] == "polygon_envelope"
    assert w["outside"] == ([1] if owned else [])
    assert w["incoming"] == ([0] if incoming else [])
    if owned:
        base.poly[1, 0] = 99
        assert not _envelope(sample, base, lines)
    if incoming:
        base.poly[0, 2] = 101
        assert not _envelope(sample, base, lines)


def test_round_trip_not_a_tolerance(sample):
    base = ie.geometry_checks.Baseline(sample.page, sample.p)
    base.extent[[0, 2]] = 1081
    # This pixel center maps upward by one ULP on round-trip.
    base.boxes[1, 0] = 100.5
    assert (100.5 / 1081) * 1081 > 100.5
    w = _envelope(sample, base, {})
    assert w["method"] == "pixel_round_trip"
    assert w["outside"] == [] and w["normalized_outside"] == [1]
    base.boxes[1, 0] = np.nextafter(100.5, 0)
    assert not _envelope(sample, base, {})


@pytest.mark.parametrize("issue", ["pdf", "center", "foreign_center", "overlap"])
def test_no_isolation_bypass(sample, issue):
    base = ie.geometry_checks.Baseline(sample.page, sample.p)
    base.boxes[0, 2] = 102
    refs = defaultdict(list)
    if issue == "pdf":
        refs[(1,)].append((0, (base.rects[1] + 20) / base.extent))
    if issue == "center":
        base.centers[1, 0] = 98
    if issue == "foreign_center":
        base.centers[0, 0] = 150
    if issue == "overlap":
        base.rects[0, 2] = 101
    assert not _envelope(sample, base, {}, refs)


def _compound(c):
    c.proof["cells"].update(page_objections=["multiple_compounds"], independent_primaries=["R02"])
    c.proof["alternate_sha256"] = None
    c.o["alternate"] = None
    c.o["local"]["owners"]["spans"] = [
        dict(native_idx=1, region_id="R02", layout_supported=True, reasons=[])
    ]
    c.q.update(status="matched_proposal", reasons=[])
    chrome = dict(static_chrome_kind="caption_only", caption_placement="top_left")
    c.cell.update(chrome)
    c.veto.clear()
    c.veto.update(
        reason="alignment_changed", side="left", original_px=100.5, without_blocked_px=100.0
    )
    d = source._decision(c)
    d["decisions"]["regions"][0]["basis"] = "compound"
    d["decisions"]["regions"][1].update(chrome, basis="fixed")
    return d


def test_independent_component_does_not_consume_compound(sample):
    review = _compound(sample)
    assert not sample.call(review)
    event = _read(sample, review)
    assert list(event) == ["R02"]
    support = event["R02"]["evidence"]["enclosure"]
    assert support == dict(
        method="separate_compound", compounds=["R01"], excluded=["R01"], cited=[1]
    )
    assert sample.proof["cells"]["blocked_regions"] == ["R01"]
    assert sample.proof["erased"] == ["R01", "R02"]


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "unknown",
        "fragment",
        "citation",
        "dispute",
        "basis",
        "actor",
        "direct",
        "owner",
        "status",
        "reasons",
        "claim",
        "unblocked",
        "unknown_role",
        "nonprimary",
        "competing",
        "absent",
    ],
)
def test_compound_stays_quarantined(sample, failure):
    review = _compound(sample)
    answer = review["decisions"]
    me = answer["regions"][1]
    if failure == "missing":
        answer["missing"] = ["extra"]
    if failure == "unknown":
        answer["missing"] = None
    if failure == "fragment":
        me["basis"] = "fragment"
    if failure == "citation":
        me["line_ids"] = []
    if failure == "dispute":
        me["caption_placement"] = "bottom_left"
    if failure == "basis":
        me["basis"] = "dynamic"
    if failure == "actor":
        answer["tables"]["freight"]["line_ids"] = [1]
    if failure == "direct":
        sample.veto.clear()
        sample.veto.update(reason="interacting_geometry", peer="R01")
    if failure == "owner":
        sample.o["local"]["owners"]["spans"][0]["layout_supported"] = False
    if failure == "status":
        sample.q["status"] = "unresolved"
    if failure == "reasons":
        sample.q["reasons"] = ["unclear"]
    if failure == "claim":
        sample.proof["cells"]["reasons"]["R01"] = ["anchor_dispute"]
    if failure == "unblocked":
        sample.proof["cells"]["blocked_regions"] = []
    if failure == "unknown_role":
        sample.proof["cells"]["unknown_slots"] = ["R02"]
    if failure == "nonprimary":
        sample.proof["cells"]["independent_primaries"] = []
    if failure == "competing":
        answer["regions"][0]["line_ids"] = [1]
    if failure == "absent":
        sample.o["local"]["owners"]["spans"] = []
    assert not _read(sample, review)


def test_physical_chain_closes_transitively(sample, monkeypatch):
    review = _compound(sample)
    # Force just a dependency in the recomputed graph, not in the erasure
    # receipt. A separate component must fail closed even in this case.
    monkeypatch.setattr(
        ie.local_isolation, "_dependencies", lambda *a: iter([("R02", "R01", "changed_wall")])
    )
    assert not _read(sample, review)
