"""Private-data-free checks on bounded allocations and competing evidence."""

import json
from copy import deepcopy

import numpy as np
import pytest
from test_r38_open_edges import _sample

from scripts.r38_refine import allocation_open as ao
from scripts.r38_refine import screen, verified_rules
from scripts.r38_supervision.store import encode


def _fixture(**kwargs):
    m, p, page, image = _sample(**kwargs)
    m["rules"]["rectangles"] = []
    m["semantic"] = dict(
        spans=[
            dict(
                native_idx=idx,
                first=dict(region_id=r["id"]),
                second=None,
                placement_status="candidate",
            )
            for r in p["regions"]
            for idx in r["clerk_line_ids"]
        ]
    )
    m["targeted"] = None
    wh = page["deskew_wh"]
    cuts = verified_rules._cuts(m, p, wh)
    rules = dict(
        regions=[verified_rules._region(i, m, p, wh, cuts) for i in range(len(p["regions"]))]
    )
    o = {"screen": {"boxes": screen.geometry(p, m["allocation"])[0]}, "local": {"rules": rules}}
    p["diagnostics"] = {"conflicting_native_ids": []}
    return p, m, o, page, image


def _check(fixture, rid="R01", side="left", *, eligible=None, boxes=None):
    if boxes is None:
        boxes = fixture[2]["screen"]["boxes"]
    if eligible is None:
        eligible = set(boxes)
    key = (rid, side)
    result = ao.analyze(*fixture, boxes=boxes, requested={key}, eligible=eligible)
    assert set(result) == {key}
    out = result[key]
    assert out == json.loads(json.dumps(out, allow_nan=False))
    assert set(out) == {"accepted", "reason", "proof"}
    assert out["accepted"] is (out["reason"] == "bounded_whitespace")
    return out


@pytest.mark.parametrize(
    "lane,stratum", [("development", "recent_silver"), ("boundary_review", "known_form")]
)
@pytest.mark.parametrize("reader", [True, False, None])
def test_position_only_and_deterministic(lane, stratum, reader):
    f = _fixture(lane=lane, stratum=stratum)
    p, m, o, page, image = f
    p["regions"][0]["vlm_borders"]["left"] = reader
    before = encode([p, m, o, page]), image.copy()
    result = _check(f)
    assert result == _check(f)
    assert result["accepted"] and result["proof"]["reader_border"] is reader
    anchor = result["proof"]["anchor"]
    assert anchor["kind"] == "line_height_text"
    assert anchor["ink_distance_px"] == 18.5 < anchor["limit_px"] == 20
    assert _check(f, side="right")["accepted"]
    # White paper alone is insufficient even when OCR is contained.
    assert _check(f, side="bottom")["reason"] == "unconstrained_whitespace"
    assert encode([p, m, o, page]) == before[0] and np.array_equal(image, before[1])


@pytest.mark.parametrize("status", ["dark_band", "multiple_bands", "insufficient_support"])
def test_contrary_inverse(status):
    f = _fixture()
    f[1]["rules"]["regions"][0]["edges"]["left"]["status"] = status
    assert _check(f)["reason"] == "contrary_physical_evidence"


@pytest.mark.parametrize(
    "field", ["query", "path", "vector", "first_peak", "second_peak", "source", "interval"]
)
def test_no_stroke_or_malformed_proof(field):
    f = _fixture()
    r = f[0]["regions"][0]
    band = f[1]["rules"]["regions"][0]["edges"]["left"]
    e = r["edge_details"]["left"]
    if field == "query":
        band["center_px"] = 11
    elif field == "path":
        band["paths"] = [{"center_px": 11}]
    elif field == "vector":
        e["vector_conflict"] = False
    elif field == "first_peak":
        e["peak_continuity"] = 0.25
    elif field == "second_peak":
        band["peak_samples"] = 17
    elif field == "source":
        band["source_weight"] = "thin"
    else:
        band["span_source"] = "proposed_interval"
    if field in ("source", "interval"):
        with pytest.raises(ValueError, match="Detached allocation"):
            _check(f)
    else:
        assert _check(f)["reason"] == (
            "possible_partial_line" if "peak" in field else "contrary_physical_evidence"
        )


@pytest.mark.parametrize(
    "change",
    ["noisy", "dust", "connected", "weak_cross", "linear", "interior", "no_print", "fringe"],
)
def test_margin_requires_position_and_photometric_evidence(change):
    f = _fixture()
    image = f[-1]
    if change == "noisy":
        image[20:95, 9:13] = np.random.default_rng(42).integers(
            249, 256, (75, 4, 3), dtype=np.uint8
        )
    elif change == "dust":
        image[38, 10] = 0
    elif change == "connected":
        image[38, 10] = image[39, 11] = 0
    elif change == "weak_cross":
        image[38, 5:14] = 230
    elif change == "linear":
        image[32:75, 10] = 200
    elif change == "interior":
        image[38, 14:17] = 0
    elif change == "no_print":
        image[:] = 255
    else:
        image[38, 8:10] = 0
    result = _check(f)
    if change == "dust":
        assert result["accepted"] and result["proof"]["isolated_samples"] == 1
    elif change == "noisy":
        assert result["accepted"]
    elif change == "linear":
        assert result["reason"] == "nearby_linear_mark"
    elif change == "no_print":
        assert result["reason"] == "unconstrained_whitespace"
    else:
        assert result["reason"] == "connected_margin_ink"


@pytest.mark.parametrize("case", ["present", "broken", "uncertain", "extra", "too_wide", "missed"])
def test_transverse_footprints_must_be_continuous_and_exact(case):
    f = _fixture()
    _, m, o, _, image = f
    image[19:21, :] = 0
    m["rules"]["regions"][0]["edges"]["top"].update(
        status="dark_band", band_px=[19, 21], center_px=20
    )
    prior = o["local"]["rules"]["regions"][0]["edges"]["top"]
    prior.update(status="paired_raster", coordinate_mask=True, center_px=20)
    if case == "broken":
        image[20, 10] = 255
    elif case == "uncertain":
        prior["coordinate_mask"] = False
    elif case == "extra":
        image[21, 5:15] = 0
    elif case == "too_wide":
        image[19:29, :] = 0
        m["rules"]["regions"][0]["edges"]["top"]["band_px"] = [11, 29]
    elif case == "missed":
        prior["center_px"] = 22
    r = _check(f)
    if case == "present":
        assert r["accepted"] and r["proof"]["transverse_bands"] == ["top"]
    elif case == "too_wide":
        assert r["reason"] == "short_transverse_interior"
    else:
        assert not r["accepted"]


@pytest.mark.parametrize(
    "case", ["incoming", "outgoing", "unresolved", "focus", "empty_focus", "historical"]
)
def test_placement_not_static_vs_entered(case):
    f = _fixture(overlap=True)
    p, m = f[:2]
    spans = m["semantic"]["spans"]
    assert _check(f, side="top")["accepted"]
    if case in ("incoming", "outgoing"):
        spans[int(case == "incoming")]["second"] = {
            "region_id": "R01" if case == "incoming" else "R02"
        }
    elif case == "unresolved":
        spans[0]["placement_status"] = "unresolved"
    elif case in ("focus", "empty_focus"):
        m["targeted"] = dict(
            spans=[
                dict(
                    native_idx=0,
                    span_index=0,
                    focus=dict(region_id="R02") if case == "focus" else None,
                )
            ]
        )
    else:
        p["diagnostics"]["conflicting_native_ids"] = [0]
    assert _check(f, side="top")["reason"] == (
        "conflicting_native" if case == "historical" else "assignment_dispute"
    )


def test_complete_containment_and_full_context():
    f = _fixture(mask="unresolved")
    assert _check(f)["reason"] == "incomplete_containment"
    f = _fixture(overlap=True)
    b = deepcopy(f[2]["screen"]["boxes"])
    b["R02"][0] = 0.27
    assert _check(f, boxes=b, side="top", eligible={"R01"})["reason"] == "intersecting_region"
    assert _check(f, "R02", "top", boxes=b)["reason"] == "ineligible_or_changed"
    assert _check(f, "R02", "top", eligible={"R01"})["reason"] == "ineligible_or_changed"
    assert _check(f, "R02", "left", eligible={"R02"})["reason"] == "unconfirmed_seam"
    f = _fixture(extra="blank")
    f[2]["screen"]["boxes"]["R01"][2] = 0.46
    assert _check(f)["reason"] == "foreign_center"


def test_binding_and_request_integrity():
    f = _fixture()
    with pytest.raises(ValueError, match="Invalid allocation requests"):
        _check(f, rid="R05")
    with pytest.raises(ValueError, match="Invalid allocation requests"):
        _check(f, side="center")
    with pytest.raises(ValueError, match="Invalid allocation requests"):
        _check(f, eligible={"R02"})
    with pytest.raises(ValueError, match="Wrong allocation raster"):
        _check((*f[:-1], f[-1][1:]))
    with pytest.raises(ValueError, match="Invalid allocation boxes"):
        _check(f, boxes={"R01": [0.1, 0.2, float("nan"), 0.9]})
    assert ao.analyze(*f, requested=set(), boxes=f[2]["screen"]["boxes"], eligible=set()) == {}
    f[1]["semantic"]["spans"].clear()
    with pytest.raises(ValueError, match="Incomplete allocation"):
        _check(f)


def test_cut_must_be_on_observed_paper():
    f = _fixture()
    f[2]["screen"]["boxes"]["R01"][0] = 0.005
    f[-1][37:39, 20:22] = 0
    assert _check(f)["reason"] == "outside_observed_raster"


def test_displaced_proposals_and_phantom_text():
    f = _fixture()
    boxes = f[2]["screen"]["boxes"]
    boxes["R01"][0] = 0.12
    assert _check(f)["reason"] == "incomplete_containment"
    boxes["R01"][0] = 0.02
    assert _check(f)["reason"] == "unconstrained_whitespace"
    boxes["R01"][0] = 0.05
    f[-1][:] = 255
    f[-1][37, 28] = 0
    assert _check(f)["reason"] == "unconstrained_whitespace"


def test_tight_cut_from_facing_print_requires_eligible_witness():
    f = _fixture(overlap=True)
    # A page wider than 1,000 pixels gives A3.1 enough room for both
    # a blank cut and a visible mark near the opposite cell.
    p, _, _, page, image = f
    image = np.pad(image, ((0, 0), (0, 1000), (0, 0)), constant_values=255)
    for obj in (p, page):
        obj.update(width_raw=1200, deskew_wh=[1200, 200])
    base = ao.geometry_checks.Baseline
    rects = np.array([[10, 20, 65, 95], [65, 20, 100, 95]], float)
    for r, box in zip(p["regions"], rects, strict=True):
        r["box_norm_raw_vlm"] = [v / s for v, s in zip(box, [1200, 200, 1200, 200], strict=True)]
    p["pixel_audit"]["strict_spills"] = []
    p["extent_audit"].update(polygon_spills=[], polygon_center_outside=[])
    src = base(page, p)
    assert ao._assignment(src, rects, 0, set()) is None
    assert ao._assignment(src, rects, 1, set()) is None

    def facing(live, height=30):
        return ao._anchor(
            src,
            page,
            image,
            p["pixel_audit"]["page_bg_lab"],
            height,
            2,
            65,
            [20, 95],
            0,
            rects,
            live,
        )

    # Opposing mark by itself cannot promote a cut one row too far from
    # the cell's own visible text.
    assert facing({0, 1}, 17) is None
    assert facing({0, 1})["facing"]["kind"] == "opposing_text"
    assert "facing" not in facing({0})
    image[34:44, 67:69] = 255
    assert "facing" not in facing({0, 1})


def test_prevent_relying_on_rotated_or_empty_regions():
    f = _fixture(mask="unresolved")
    f[0]["regions"][0]["orientation"] = "rotated_ccw_90"
    assert _check(f)["reason"] == "outside_horizontal_scope"
    f = _fixture(extra="neighbor")
    assert _check(f, "R02")["reason"] == "empty_assignment"


@pytest.mark.parametrize("extra", [False, True])
def test_competing_measured_rectangle_does_not_need_to_be_near_cut(extra):
    f = _fixture()
    if extra:
        # A blank native observation on the opposite side of the page
        # must not hide an exact match on the nonempty native set.
        blank = deepcopy(f[3]["ocr_lines"][0])
        blank.update(native_idx=1, detection_index=1, text="  ")
        for key in ("polygon_raw", "raw_box_corners_deskewed"):
            blank[key] = [[x + 100, y] for x, y in blank[key]]
        for key in ("box_raw", "box_deskewed"):
            blank[key] = [v + 100 if i % 2 == 0 else v for i, v in enumerate(blank[key])]
        f[3]["ocr_lines"].append(blank)
    assert _check(f)["accepted"]
    f[1]["rules"]["rectangles"].append(dict(native_centers=[0, 1] if extra else [0]))
    assert _check(f)["reason"] == "competing_ruled_rectangle"
