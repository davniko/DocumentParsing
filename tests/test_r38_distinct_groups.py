"""Synthetic adjacent cells, independent ownership and physical controls."""

from copy import deepcopy

import pytest
from test_r38_attribute_chrome import _case
from test_r38_fill_evidence import _painted, _seal

from scripts.r38_refine import (
    attribute_chrome,
    cardinality,
    distinct_groups,
    fill_evidence,
    observations,
    resolution,
    verified_chrome,
    verified_fill,
)
from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import encode, sha


def _readings(m, p, row):
    p["masks"] = {"regions": ["proposed"] * 2 + ["unused"] * 50}
    regions = []
    for i, r in enumerate(p["regions"]):
        fields = {f: r[f] for f in distinct_groups.FIELDS}
        regions.append(
            dict(
                **fields,
                id=r["id"],
                instance="distinct" if i else "primary",
                peer="R01" if i else None,
            )
        )
    sections = resolution._sections(p, dict(regions=regions))
    resolution._finalize(sections)
    m["semantic"]["regions"] = list(sections.values())
    del p["proposal_sha256"]
    digest = p["proposal_sha256"] = sha(encode(p))
    refs = m["semantic"]["refs"]
    refs.update(review_sha256="7" * 64, native_record_sha256=p["native_ref"]["record_sha256"])
    m["targeted"] = None
    gate = row["screen"]
    gate["boxes"] = {r["id"]: r["box_norm_canonical"].copy() for r in p["regions"]}
    gate["cardinality"] = cardinality.analyze(m["semantic"])
    row["alternate"] = None
    for obj in [m, m["allocation"], m["ink"], refs, row, gate]:
        obj["proposal_sha256"] = digest


def _example(role="other_ref_box"):
    p, m, row, d, page = _case(fine=True, separate=False)
    cells = p["regions"]
    cells[0].update(semantic_role=role, box_norm_canonical=[0, 0, 1, 0.5])
    cells.append(deepcopy(cells[0]))
    cells[1].update(
        id="R02",
        box_norm_canonical=[0, 0.5, 1, 1],
        mixed_line_ids=[1],
        ownership_confidence_mask={"1": "proposed"},
    )
    cells[1]["mixed_line_splits"][0]["line_id"] = 1
    d["regions"].append(dict(d["regions"][0], id="R02", line_ids=[1]))
    lines = page["ocr_lines"]
    lines.append(
        dict(
            lines[0],
            native_idx=1,
            detection_index=1,
            box_raw=[10, 120, 90, 135],
            polygon_raw=[[10, 120], [90, 120], [90, 135], [10, 135]],
        )
    )
    _, corners, boxes = frames.projection(page, lines)
    lines[1].update(box_deskewed=boxes[1].tolist(), raw_box_corners_deskewed=corners[1].tolist())
    p["native_ref"]["record_sha256"] = controls._raw_hash(page)
    typed = m["typography"]["lines"]
    typed.append(dict(typed[0], id="R02", native_idx=1, polygon_box_px=boxes[1].tolist()))
    owners = row["local"]["owners"]
    owners["captions"].append(dict(owners["captions"][0], region_id="R02", stationery_line_ids=[1]))
    for s in m["semantic"]["spans"]:
        s["placement_status"] = "matched_proposal"
    for span in deepcopy(m["semantic"]["spans"]):
        span["native_idx"] = 1
        span["first"]["region_id"] = span["second"]["region_id"] = "R02"
        m["semantic"]["spans"].append(span)
    for a in deepcopy(owners["spans"]):
        a.update(native_idx=1, semantic_index=a["semantic_index"] + 2, region_id="R02")
        owners["spans"].append(a)
    _readings(m, p, row)
    m["style"]["refs"] = deepcopy(m["semantic"]["refs"])
    return p, m, row, d, page


def _group(p, m, row):
    return distinct_groups.evidence(m, p, row["screen"], row["local"]["owners"], row["alternate"])


@pytest.mark.parametrize("role", ["other_ref_box", "bl_number"])
def test_link_preserved_on_both_readings_without_lifting_fine_masks(role):
    args = _example(role)
    before = deepcopy(args)
    p, m, row, d, page = args
    owners = row["local"]["owners"]
    groups = _group(p, m, row)
    assert groups is not None
    old = verified_chrome.analyze(m, p, page, owners, None)
    assert not any(any(r["masks"].values()) for r in old["regions"])
    new = verified_chrome.analyze(m, p, page, owners, None, groups=groups)
    blind = attribute_chrome.analyze(*args)
    assert args == before
    for r in [*new["regions"], *blind.values()]:
        assert r["static_chrome_kind"] == "caption_only"
        assert r["caption_placement"] == "inline_left"
        assert r["proof"]["distinct_group"] == dict(
            primary="R01", members=["R01", "R02"], review_sha256="7" * 64
        )
        assert b"EXAMPLE" not in encode(r)
    assert new["training_approved"] is new["reuse_approved"] is False
    d["regions"][1]["caption_placement"] = "top_left"
    revised = attribute_chrome.analyze(*args)
    assert revised["R02"]["conflicts"] == ["caption_placement"]
    assert revised["R02"]["caption_placement"] is None


@pytest.mark.parametrize(
    "problem",
    [
        "repeat",
        "fragment",
        "missing_link",
        "wrong_primary",
        "new_role",
        "axis",
        "proposed_axis",
        "unknown",
        "leftover",
        "allocation",
        "alternate",
        "disputed_line",
        "targeted",
        "moved",
        "incoming",
        "no_orientation",
        "old_warning",
        "missing_warning",
        "conflict",
        "unconfirmed_axis",
        "rejected_geometry",
        "stale_peers",
        "no_review",
        "exposed",
        "sparse",
    ],
)
def test_any_unresolved_member_withholds_both_sides(problem):
    p, m, row, *_ = _example("bl_number")
    sem = m["semantic"]
    q = sem["regions"][1]
    c = row["local"]["owners"]["captions"][1]
    if problem == "repeat":
        q["second"]["instance"] = "repeat"
    elif problem == "fragment":
        q["second"]["instance"] = "fragment"
    elif problem == "missing_link":
        q["second"]["peer"] = None
    elif problem == "wrong_primary":
        sem["regions"][0]["second"]["instance"] = "distinct"
    elif problem == "new_role":
        q["second"]["semantic_role"] = "document_title"
    elif problem == "axis":
        q["second"]["orientation"] = "rotated_ccw_90"
    elif problem == "proposed_axis":
        q["first"]["orientation"] = "rotated_ccw_90"
    elif problem == "unknown":
        q["second"]["region_kind"] = None
    elif problem == "leftover":
        q["reasons"].append("different_boundaries")
    elif problem == "allocation":
        m["allocation"]["allocation_px"]["R02"] = [0, 105, 100, 200]
    elif problem == "alternate":
        alt = dict(proposal_sha256=p["proposal_sha256"], changes=[dict(region_id="R02")])
        row["alternate"] = dict(alt, observation_sha256=sha(encode(alt)))
    elif problem == "disputed_line":
        sem["spans"][0]["placement_status"] = "disputed"
    elif problem == "targeted":
        m["targeted"] = {"regions": []}
    elif problem == "moved":
        row["screen"]["boxes"]["R02"][1] = 0.52
    elif problem == "incoming":
        c["incoming_disputes"] = [0]
    elif problem == "no_orientation":
        c["orientation"] = None
    elif problem == "old_warning":
        q["reasons"].append("instance:unresolved")
    elif problem == "missing_warning":
        q["reasons"].remove("second_duplicate_singleton")
    elif problem == "conflict":
        q["fields"]["semantic_role"] = "disputed"
    elif problem == "unconfirmed_axis":
        c["masks"]["orientation"] = False
    elif problem == "rejected_geometry":
        m["allocation"]["after"]["polygon_center_outside"] = [0]
    elif problem == "stale_peers":
        q["first_same_role"] = []
    elif problem == "no_review":
        sem["refs"]["review_sha256"] = None
    elif problem == "exposed":
        p["stratum"] = "exposed"
    else:
        m["annotation_lane"] = "sparse_review"
    row["screen"]["cardinality"] = cardinality.analyze(sem)
    assert _group(p, m, row) is None


@pytest.mark.parametrize("role", ["cargo_header", "shipper"])
def test_no_table_anchor_or_singleton_exception(role):
    assert _group(*_example(role)[:3]) is None


def test_detached_or_forged_page_veto_and_runtime_dependencies():
    p, m, row, _, page = _example()
    groups = _group(p, m, row)
    with pytest.raises(ValueError, match="Detached distinct group evidence"):
        verified_chrome.analyze(deepcopy(m), p, page, row["local"]["owners"], None, groups=groups)
    row["alternate"] = dict(proposal_sha256=p["proposal_sha256"], changes=[], observation_sha256="")
    with pytest.raises(ValueError, match="alternate"):
        _group(p, m, row)
    row["screen"]["cardinality"]["unknown_slots"] = ["R02"]
    with pytest.raises(ValueError, match="screen"):
        _group(p, m, row)
    for module in (observations, attribute_chrome, verified_fill, fill_evidence):
        assert {distinct_groups, cardinality} <= set(module.modules())


def test_positive_ownership_and_measured_caption_still_required():
    p, m, row, _, page = _example()
    owners = row["local"]["owners"]
    owners["spans"][0]["layout_supported"] = False
    result = verified_chrome.analyze(m, p, page, owners, None, groups=_group(p, m, row))
    assert result["regions"][0]["static_chrome_kind"] is None
    assert result["regions"][0]["caption_placement"] is None
    z = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        regions=[dict(region_id=rid, source="entry_removed_white") for rid in ("R01", "R02")],
    )
    result = verified_chrome.analyze(m, p, page, owners, z, groups=_group(p, m, row))
    assert all(
        r["static_chrome_kind"] is None and r["caption_placement"] is None
        for r in result["regions"]
    )


@pytest.mark.parametrize("clipped", [False, True])
def test_positive_paint_requires_factual_color_and_matching_group_class(clipped):
    sample = _painted(
        caption="ADDITIONAL CLAUSES", role="legal_prose", kind="legal_clause", clipped=clipped
    )
    m, p, page, image, vector = sample
    p.update(stratum="comparison")
    p["native_ref"].update(sha256=m["sha256"], page_index=m["page_index"])
    p["regions"].append(
        dict(
            p["regions"][0], id="R02", box_norm_canonical=[0.4, 0.2, 0.6, 0.4], static_line_ids=[1]
        )
    )
    m["rules"]["regions"].append(dict(m["rules"]["regions"][0], id="R02"))
    secondary = [[415, 240], [460, 240], [460, 263], [415, 263]]
    page["ocr_lines"].append(
        dict(
            page["ocr_lines"][0],
            native_idx=1,
            detection_index=1,
            polygon_raw=secondary,
            box_raw=[415, 240, 460, 263],
        )
    )
    image[243:260, 420:458:5] = 0
    _seal(sample)
    m["allocation"]["after"] = dict(substantial_overlap_pairs=[], polygon_center_outside=[])
    m["semantic"]["spans"] = [dict(placement_status="matched_proposal") for _ in range(2)]
    bound = {k: m[k] for k in ("sha256", "page_index", "annotation_lane", "training_approved")}
    owners = dict(
        training_approved=False,
        reuse_approved=False,
        captions=[
            dict(region_id=r["id"], orientation="horizontal", masks=dict(orientation=True))
            for r in p["regions"]
        ],
    )
    row = dict(screen=bound, local=dict(owners=owners))
    _readings(m, p, row)
    _seal(sample)
    groups = _group(p, m, row)
    assert groups is not None
    prior, first = fill_evidence.evaluate(m, p, page, image, vector=vector)
    assert first["regions"][0]["fill_style"] is None
    base, new = fill_evidence.evaluate(m, p, page, image, vector=vector, groups=groups)
    item = new["regions"][0]
    assert item["fill_style"] == "light_tint" and item["mask"] is True
    assert item["proof"]["distinct_group"]["primary"] == "R01"
    assert item["proof"]["exact_pixels"] == first["regions"][0]["proof"]["exact_pixels"]
    assert bool(base["regions"][0]["mask"]) is not clipped
    assert new["regions"][1]["fill_style"] is None
    assert fill_evidence.analyze(m, p, page, image, vector=vector, groups=groups, prior=base) == new
    if not clipped:
        with pytest.raises(ValueError, match="Detached original"):
            fill_evidence.analyze(m, p, page, image, vector=vector, groups=groups, prior=prior)
    # Ancillary uncertainty remains a veto for a fill even on a valid link.
    m["semantic"]["regions"][0]["reasons"].append("unresolved_canonical_slot")
    _, held = fill_evidence.evaluate(m, p, page, image, vector=vector, groups=_group(p, m, row))
    assert held["regions"][0]["fill_style"] is None
