"""Cross-check the learning projection against the independently written wire."""

import pytest
from test_r38_ml_projection_audit import _example, _independent, _set, _sidebar

from scripts.r38_refine import ml_projection as projection
from scripts.r38_refine import ml_projection_audit as audit
from scripts.r38_supervision.store import encode


@pytest.mark.parametrize(
    "fixture", [_example, _independent, lambda: _sidebar(None), lambda: _sidebar(0.013)]
)
def test_positive_projection(fixture):
    p, e, result, f = fixture()
    prior = encode([p, e])
    got = projection.project(p, e)
    audit.check_projection(p, e, got, f)
    assert encode(got) == encode(result) and encode([p, e]) == prior


@pytest.mark.parametrize(
    "event",
    [
        "entry_overlap",
        "entry_tint",
        "entry_count",
        "entry_wrong",
        "erased",
        "freight",
        "binary",
        "present",
        "stroke",
        "activated_control",
        "clashing_xy",
    ],
)
def test_negative_projection(event):
    p, e, _, _ = _example()
    data = p["targets"]
    if event == "entry_overlap":
        _set(data["regions"][1], "caption_placement", "top_left")
    if event == "entry_tint":
        _set(data["regions"][1], "fill_style", "light_tint")
    if event == "entry_count":
        _set(data["regions"][1], "n_static_lines_bucket", "1")
    if event == "entry_wrong":
        e["entry"]["R03"]["caption_placement"] = "top_left"
    if event == "erased":
        e["boxes"]["R01"] = e["boxes"]["R02"]
    if event == "freight":
        _set(data["tables"]["freight"][0], "used", True)
    if event == "binary":
        e["borders"]["drawn"]["R02"]["left"] = "cross_section"
    if event == "present":
        e["borders"]["drawn"]["R03"] = {"bottom": "cross_section"}
    if event == "stroke":
        e["borders"]["absent"]["R03"]["bottom"] = {}
    if event == "activated_control":
        _set(data["conditioning"], "doc_type", "SWB")
    if event == "clashing_xy":
        e["boxes"]["R02"]["coordinates"]["x1"] = 0.2
    before = encode(p)
    with pytest.raises(ValueError):
        projection.project(p, e)
    assert encode(p) == before


@pytest.mark.parametrize("event", ["entry", "rotation", "boxes", "drawn", "absent"])
def test_independent_coordinates_cannot_license_another_field(event):
    p, e, _, _ = _independent()
    group = e["borders"] if event in ("drawn", "absent") else e
    group[event]["R01"] = e["entry"]["R03"]
    before = encode(p)
    with pytest.raises(ValueError, match="Independent coordinates"):
        projection.project(p, e)
    assert encode(p) == before


def test_restricted_no_augmentation_or_assets():
    p, _, _, _ = _example()
    flags = dict(cells=dict(localized_objections=["instance_fragment"]))
    args = (None, None, None, None, flags, None)
    with pytest.raises(ValueError):
        projection.evidence(*args, {}, p)
    assert projection.evidence(*args, {"restricted": "localized_objections"}, p) == (
        {},
        {"restricted": "localized_objections"},
        None,
    )
    result = projection.project(p, {})
    assert result["targets"] == p["targets"] and result["drawn"] == p["drawn"]
    assert result["border_present"]["R03"]["bottom"] is True
    assert result["border_present"]["R04"]["top"] is False
    assert result["border_present"]["R04"]["bottom"] is None


def test_wire_cannot_mutate_audit_baseline():
    p, e, _, _ = _example()
    before = encode(p)
    result = projection.project(p, e)
    d = result["targets"]
    _set(d["regions"][-1], "orientation", "horizontal")
    _set(d["page"], "aspect_ratio", 2.0)
    d["region_order"].reverse()
    _set(d["tables"]["container"][0], "used", True)
    result["bounds"]["R04"]["x2"] = 0.1
    assert encode(p) == before


@pytest.mark.parametrize(
    "event", ["normal", "source", "title", "region", "role", "kind", "detached", "other"]
)
def test_paired_title_requires_independent_assignment(event):
    p, e, _, frame = _independent()
    e["independent"]["R01"]["evidence"]["native_ids"] = [3, 5]
    witness = dict(
        semantic_role="shipper",
        region_kind="party_box",
        source="paired_role_kind",
        reason="matched_native_title",
        evidence=dict(region_index=0, native_ids=[3, 5], title_native_id=3),
    )
    e["independent_types"]["R01"] = witness
    result = projection.project(p, e)
    if event == "source":
        witness["source"] = "proposal"
    if event == "title":
        witness["evidence"]["title_native_id"] = 2
    if event == "region":
        witness["evidence"]["region_index"] = 2
    if event == "role":
        witness["semantic_role"] = "consignee"
    if event == "kind":
        witness["region_kind"] = None
    if event == "detached":
        e["independent_types"]["R04"] = witness
    if event == "other":
        _set(result["targets"]["regions"][2], "orientation", "horizontal")
    if event == "normal":
        audit.check_projection(p, e, result, frame)
        assert sum(result["targets"]["regions"][2]["mask"].values()) == 6
    else:
        with pytest.raises(ValueError):
            audit.check_projection(p, e, result, frame)


@pytest.mark.parametrize(
    "proof", [{"maritime": {}}, {"cells": {"page_objections": ["compound_table_anchor"]}}]
)
def test_component_only_has_no_page_grant(proof):
    assert projection._controls((), proof, None, None, None) == {}


@pytest.mark.parametrize("event", ["normal", "source", "count", "mask", "prior", "font", "reason"])
@pytest.mark.parametrize("remove", [False, True])
def test_raster_denominator_and_printed_majority(event, remove):
    p, e, _, frame = _example()
    old = "Helvetica" if remove else None
    expected = None if remove else "Courier"
    _set(p["targets"]["page"], "base_font_family", old)
    e["font"] = dict(
        value=expected,
        source="pdf_raster_ink" if remove else "pdf_glyph_ink",
        reason="insufficient_majority_with_raster_print"
        if remove
        else "exact_native_glyph_majority",
        evidence=dict(
            in_frame_chars=9,
            visible_chars=6,
            raster_chars=3,
            native_chars=8,
            original_value=old,
            prior_font_sha256="b" * 64,
            additional_matched_chars=2,
            denominator=12 if remove else 11,
            lines=[1],
        ),
    )
    before = encode(p)
    result = projection.project(p, e)
    assert encode(p) == before
    token = result["targets"]["page"]
    assert token["values"]["base_font_family"] == expected
    if event == "source":
        e["font"]["source"] = "declared"
    if event == "count":
        e["font"]["evidence"]["visible_chars"] = 7 if remove else 5
    if event == "mask":
        token["mask"]["base_font_family"] = remove
    if event == "prior":
        e["font"]["evidence"]["original_value"] = "Times-Roman"
    if event == "font":
        _set(token, "base_font_family", "Times-Roman")
    if event == "reason":
        e["font"]["reason"] = "unknown"
    if event == "normal":
        audit.check_projection(p, e, result, frame)
    else:
        with pytest.raises(ValueError):
            audit.check_projection(p, e, result, frame)


@pytest.mark.parametrize(
    "event",
    [
        "normal",
        "lost_tick",
        "detached",
        "start",
        "duplicate",
        "unseen",
        "first",
        "suffix",
        "source",
        "binary",
        "missing",
        "weight",
        "unsafe_elsewhere",
    ],
)
def test_binary_columns_retain_original_weights_and_scope(event):
    p, e, _, frame = _example()
    columns = p["targets"]["tables"]["cargo"]
    for i in range(3):
        _set(columns[i], "used", True)
    _set(columns[0], "x_start", 0.0)
    _set(columns[0], "hdr_left_divider", "none")
    _set(columns[2], "x_start", 0.6)
    _set(columns[2], "hdr_left_divider", "thin")
    tick = dict(
        k=1, field="hdr_left_divider", source="pdf_header_tick", evidence=dict(x_start=0.25)
    )
    body = dict(
        k=2,
        field="body_left_divider",
        source="paired_raster",
        evidence=dict(x_start=0.6, band_px=[59, 61]),
    )
    start = dict(k=1, source="pdf_header_tick", x_start=0.25, evidence=dict(object_ids=[[1]]))
    grant = e["columns"] = dict(
        suffix=dict(start=3, source="separated_banner", evidence=dict(groups=[[0], [1], [2]])),
        drawn=[tick, body],
        starts=[start],
    )
    before = encode(p)
    result = projection.project(p, e)
    assert before == encode(p)
    observed = result["targets"]["tables"]["cargo"]
    flags = result["divider_present"]["cargo"]
    assert flags[0]["hdr_left_divider"] is False
    assert flags[1]["hdr_left_divider"] is True and flags[1]["body_left_divider"] is None
    assert all(flags[2].values()) and flags[3]["hdr_left_divider"] is None
    assert observed[1]["values"]["hdr_left_divider"] is None
    assert observed[1]["values"]["x_start"] == 0.25
    assert observed[3]["values"]["used"] is False
    if event == "lost_tick":
        grant["drawn"].remove(tick)
    if event == "detached":
        tick["evidence"]["x_start"] = 0.3
    if event == "start":
        _set(observed[1], "x_start", 0.24)
    if event == "duplicate":
        grant["drawn"].append(body)
    if event == "unseen":
        flags[3]["hdr_left_divider"] = False
    if event == "first":
        body["k"] = 0
    if event == "suffix":
        grant["suffix"]["start"] = 2
    if event == "source":
        body["source"] = "proposal"
    if event == "binary":
        flags[1]["hdr_left_divider"] = 1
    if event == "missing":
        grant["starts"] = []
    if event == "weight":
        _set(observed[1], "hdr_left_divider", "thin")
    if event == "unsafe_elsewhere":
        other = result["targets"]["tables"]["container"][0]
        _set(other, "used", True)
    if event == "normal":
        audit.check_projection(p, e, result, frame)
    else:
        with pytest.raises(ValueError):
            audit.check_projection(p, e, result, frame)
