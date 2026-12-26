"""Reproduce the fill checks on synthetic authenticated bill geometry."""

import json
from copy import deepcopy

import numpy as np
import pytest
from test_r38_rule_audit import _case, _sign

from scripts.r38_refine import rule_audit
from scripts.r38_refine import verified_fill as fill
from scripts.r38_supervision.store import encode, sha


def _sample(
    style="none",
    *,
    failed=False,
    raster=False,
    lane="development",
    clipped=False,
    alpha=255,
    rgb=(185, 205, 225),
    broad=False,
    tint=True,
):
    page, p, image, vector, wired = _case(failed=failed, raster=raster, disposition=lane)
    if not failed:
        p["pixel_audit"]["page_bg_lab"] = [100.0, 0.0, 0.0]
        r = p["regions"][0]
        desc = (
            dict(region_kind="cargo_header", semantic_role="cargo_header")
            if style == "shaded_header"
            else dict(region_kind="party_box", semantic_role="shipper")
        )
        r.update(**desc, fill_style=style, fill_de=0 if style == "none" else 15.0)
        if style in ("light_tint", "shaded_header") or broad:
            if not raster:
                vector["objects"][0].update(fill_rgba=[*rgb, alpha], clipped=clipped)
            if tint:
                image[201:400, 101:300] = rgb[::-1]
    p["primitive_sha256"] = sha(encode(vector))
    _sign(p)
    digest = p["proposal_sha256"]
    q = rule_audit.analyze(page, p, image, vector, wired)
    ink = allocation = sem = None
    if not failed:
        ink = dict(
            training_approved=False,
            proposal_sha256=digest,
            deskewed_bgr_sha256=q["deskewed_bgr_sha256"],
        )
        allocation = dict(
            training_approved=False,
            proposal_sha256=digest,
            ink_sha256=sha(encode(ink)),
            physical_strokes_changed=False,
            writable_area_claimed=False,
            scope="conditional_allocation_only",
            allocation_px={},
        )
        sem = dict(
            training_approved=False,
            reuse_approved=False,
            refs=dict(proposal_sha256=digest),
            regions=[
                dict(
                    region_id=r["id"],
                    first=desc,
                    second=dict(desc, instance="primary"),
                    status="matched_proposal",
                )
            ],
        )
    m = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=page["page_index"],
        pdf_id=page["pdf_id"],
        stage_status=p["stage_status"],
        proposal_sha256=digest,
        annotation_lane=fill.verified_rules._LANES[lane],
        training_approved=False,
        rules=q,
        ink=ink,
        allocation=allocation,
        semantic=sem,
    )
    return m, p, page, image, vector


def _read(sample):
    m, p, page, image, vector = sample
    return fill.analyze(m, p, page, image, vector=vector)


@pytest.mark.parametrize("lane", ["development", "boundary_review", "sparse_review"])
@pytest.mark.parametrize("style", ["none", "light_tint", "shaded_header"])
def test_conditional_and_reproducible_without_side_effects(lane, style):
    sample = _sample(style, lane=lane)
    m, p, page, image, vector = sample
    before = encode([m, p, page, vector])
    pixels = image.copy()
    result = _read(sample)
    assert result == json.loads(encode(result)) == _read(sample)
    assert np.array_equal(image, pixels) and before == encode([m, p, page, vector])
    assert result["training_approved"] is result["reuse_approved"] is False
    (item,) = result["regions"]
    assert item["id"] == "R01" and item["fill_style"] == style and item["mask"] is True
    assert item["proof"]["exact_pixels"] == item["proof"]["interior_pixels"]
    assert item["proof"]["square_min"] == 144
    assert item["proof"]["pdf_objects"] == ([] if style == "none" else [[6]])
    assert item["proof"]["bgr"] == ([255] * 3 if style == "none" else [225, 205, 185])


def test_reader_failure_and_unknown_do_not_create_absence():
    failed = _read(_sample(failed=True))
    assert failed["regions"] is None and failed["counts"] == {"reader_failed": 1}
    (unknown,) = _read(_sample(None))["regions"]
    assert unknown["fill_style"] is None and not unknown["mask"]
    assert _read(_sample(raster=True))["regions"][0]["fill_style"] == "none"


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        (dict(clipped=True), "ambiguous_pdf_paint"),
        (dict(alpha=180), "ambiguous_pdf_paint"),
        (dict(rgb=(250, 250, 250)), "weak_declared_contrast"),
        (dict(tint=False), "inconsistent_local_paint"),
        (dict(raster=True), "no_opaque_panel"),
    ],
)
def test_tint_needs_opaque_matching_pdf_and_pixel_support(params, reason):
    (item,) = _read(_sample("light_tint", **params))["regions"]
    assert not item["mask"] and item["fill_style"] is None and item["reason"] == reason


def test_contrary_pdf_panel_vetoes_apparent_paper():
    (item,) = _read(_sample("none", broad=True, tint=False))["regions"]
    assert not item["mask"] and item["proof"]["contrary_object"] == [6]


@pytest.mark.parametrize("damage", ["no_second", "class", "compound", "changed_box", "status"])
def test_physical_color_is_distinct_from_confirmed_class(damage):
    sample = _sample("shaded_header")
    m = sample[0]
    r = m["semantic"]["regions"][0]
    if damage == "no_second":
        r["second"] = None
    elif damage == "class":
        r["second"].update(region_kind="party_box", semantic_role="shipper")
    elif damage == "compound":
        r["second"]["instance"] = "compound"
    elif damage == "changed_box":
        m["allocation"]["allocation_px"]["R01"] = [1, 2, 12, 14]
    else:
        r["status"] = "unresolved"
    (item,) = _read(sample)["regions"]
    assert item["fill_style"] is None and not item["mask"]
    assert item["reason"] == (
        "changed_allocation" if damage == "changed_box" else "paint_confirmed_class_unresolved"
    )


def test_strict_paper_mode_requires_joint_bgr_and_matching_reference():
    image = np.full((24, 24, 3), 255, np.uint8)
    image[:12] = 200
    assert not fill._paper(image, [100, 0, 0])["supported"]
    image[12] = 200
    assert fill._paper(image, fill._lab((200, 200, 200)))["supported"]
    assert not fill._paper(image, [100, 0, 0])["supported"]
    for i in range(3):
        image[i * 8 : (i + 1) * 8] = 255
        image[i * 8 : (i + 1) * 8, :, i] = 200
    assert not fill._paper(image, [100, 0, 0])["supported"]


@pytest.mark.parametrize("case", ["horizontal", "vertical", "square", "tie", "interior"])
def test_whole_area_majority_cannot_hide_a_contrary_patch(case):
    mask = np.ones((64, 64), np.uint8)
    if case == "horizontal":
        mask[6:18, :] = 0
    elif case == "vertical":
        mask[:, 7:19] = 0
    elif case == "square":
        mask[-12:, -12:] = 0
    elif case == "tie":
        mask[:, ::2] = 0
    else:
        mask[20:32, 10:22] = 0
    ok, proof = fill._support(mask)
    assert not ok
    if case != "tie":
        assert 2 * proof["exact_pixels"] > proof["interior_pixels"]
    if case in {"square", "interior"}:
        assert proof["square_min"] == 0
    # Sparse print is still charged to the denominator.
    mask.fill(1)
    mask[::3, :] = 0
    ok, proof = fill._support(mask)
    assert ok and proof["exact_pixels"] < proof["interior_pixels"]


def test_polygon_coverage_counts_centers_not_bounding_boxes():
    pts = np.array([[21, 10], [32, 21], [21, 32], [10, 21]], dtype=float)
    mask = np.zeros((22, 22), bool)
    fill._painted(mask, (10, 10, 32, 32), pts)
    assert mask[11, 11] and not mask[0, 0] and not mask[-1, -1]
    before = mask.copy()
    fill._painted(mask, (10, 10, 32, 32), pts[::-1])
    assert np.array_equal(mask, before)
    fill._painted(mask, (10, 10, 32, 32), pts + 100)
    assert np.array_equal(mask, before)
    fill._painted(mask, (10, 10, 32, 32), np.array([[10, 10], [21, 10], [21, 32], [10, 32]]))
    assert mask[:, :11].all() and not mask[-1, -1]


def test_padding_and_small_interiors_abstain():
    m, p, page, image, _ = _sample()
    r = deepcopy(p["regions"][0])
    paper = fill._paper(image, [100, 0, 0])
    for box in ([0.1, 0.1, 0.123, 0.14], [0.1, 0.1, 0.14, 0.123]):
        r["box_norm_canonical"] = box
        assert not fill._region(r, None, page, image, paper, [], {})["mask"]
    page["deskew_M_inv"][0][2] = -500
    assert not fill._region(
        p["regions"][0], m["semantic"]["regions"][0], page, image, paper, [], {}
    )["mask"]


@pytest.mark.parametrize(
    "bad", ["pixels", "vector", "digest", "role", "permission", "lane", "readings"]
)
def test_changed_evidence_is_an_error(bad):
    m, p, page, image, vector = sample = _sample()
    if bad == "pixels":
        image[0, 0] = 0
    elif bad == "vector":
        vector["objects"].clear()
    elif bad == "digest":
        p["regions"][0]["fill_style"] = "light_tint"
    elif bad == "role":
        page["role"] = "R"
    elif bad == "permission":
        vector["training_approved"] = True
    elif bad == "lane":
        m["annotation_lane"] = "known_form"
    else:
        m["semantic"]["regions"][0]["region_id"] = "other"
    with pytest.raises(ValueError, match="Detached"):
        _read(sample)
