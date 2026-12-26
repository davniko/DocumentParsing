"""Independent synthetic color, allocation and hard-negative controls."""

from __future__ import annotations

import json
from copy import deepcopy

import cv2
import numpy as np
import pytest
from test_r38_fill_evidence import _seal
from test_r38_verified_fill import _sample

from scripts.r38_refine import allocation_tint as at
from scripts.r38_refine import masks, verified_fill
from scripts.r38_supervision import pixels
from scripts.r38_supervision.store import encode, sha


def _token(schema, **values):
    return masks.token({**dict.fromkeys(schema), **values}, schema)


def _fixture(tmp_path, *, header=False, prior_panel=False, mode="solid"):
    style = "shaded_header" if header else "light_tint"
    sample = _sample(style, raster=not prior_panel, rgb=(235, 235, 235))
    m, p, page, image, vector = sample
    r = p["regions"][0]
    reading = m["semantic"]["regions"][0]
    if prior_panel:
        reading.update(status="disputed", reasons=["semantic_role:disputed"])
        reading["second"]["semantic_role"] = "consignee"
    if mode == "embedded":
        image[140:460, 40:360] = [235, 235, 235]
    if mode == "drift":
        # No one BGR triplet wins even half this region.
        for i in range(3):
            image[201:400, 101 + i : 300 : 3] = 216 + i
    if mode == "blue":
        image[201:400, 101:300] = [118, 45, 21]
        image[270:302, 130:268:5] = 255
    if mode == "asymmetric":
        image[201:400, 101:300] = 0
        # A one-sided near-black run interrupts the symmetric cube across
        # more than half of a vertical strip, but is the same tint.
        image[201:400, 132:140] = 14
    if mode == "partial":
        image[350:400, 101:300] = 255
    if mode == "obstructed":
        image[230:242, 147:159] = 0
    if mode == "flanks":
        image[140:460, 40:360] = [235, 235, 235]
        image[180:200, 100:300] = 255
    if mode == "faint":
        image[201:400, 101:300] = [249, 249, 249]
    if mode == "cast":
        image[:] = [255, 250, 242]
    if mode == "patchy":
        image[:, :350] = [200, 225, 230]
        image[:, 350:700] = [232, 252, 238]
        image[201:400, 101:300] = [118, 45, 21]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    paper = pixels._paper(lab[::4, ::4], 40)
    p["pixel_audit"]["page_bg_lab"] = paper.tolist()
    r["fill_style"], r["fill_de"] = pixels._fill(lab, [100.5, 200.5, 300.5, 400.5], paper, r)
    if mode == "bad_rounding":
        r["fill_de"] += 0.001
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path = tmp_path / "test.png"
    path.write_bytes(encoded.tobytes())
    for item in (p, page, vector):
        item.update(raster_sha256=sha(encoded.tobytes()), deskew_applied=False)
    p["stratum"] = "known_form"
    if mode == "reordered":
        p["regions"].append(
            dict(
                deepcopy(r),
                id="R02",
                fill_style="none",
                fill_de=0,
                box_norm_canonical=[0.6, 0.2, 0.9, 0.4],
            )
        )
        m["rules"]["regions"].append(dict(m["rules"]["regions"][0], id="R02"))
        m["semantic"]["regions"].append(dict(reading, region_id="R02"))
    _seal(sample)
    fill = verified_fill.analyze(m, p, page, image, vector=vector)
    if prior_panel:
        assert fill["regions"][0]["reason"] == "paint_confirmed_class_unresolved"
    o = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        annotation_lane=m["annotation_lane"],
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        local=dict(fill=fill),
        screen=dict(boxes={x["id"]: x["box_norm_canonical"] for x in p["regions"]}),
        alternate=None,
    )
    selected = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        owner=p["split_binding"]["owner"],
        training_approved=False,
        raster_only=False,
        artwork="primary",
        raster_path=path,
        **{
            name: page[name]
            for name in (
                "role",
                "split",
                "use",
                "clockwise_degrees",
                "page_sha256",
                "raster_sha256",
            )
        },
    )
    slot = _token(
        masks.REGION,
        orientation="horizontal",
        region_kind=r["region_kind"],
        semantic_role=None if prior_panel else r["semantic_role"],
    )
    issued = dict(
        conditioning=_token(masks.CONDITION),
        page=_token(masks.PAGE),
        region_order=["R01"],
        regions=[slot] + [_token(masks.REGION) for _ in range(masks.REGION_COUNT - 1)],
        tables={
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    if mode == "reordered":
        issued["region_order"] = ["R02", "R01"]
        issued["regions"][:2] = reversed(issued["regions"][:2])
    return (m, p, o, page, issued), dict(selected=selected, alternate=None), image


def test_reordered_issued_roles_use_identifiers(tmp_path):
    args, kw, image = _fixture(tmp_path, mode="reordered")
    issued = args[-1]
    assert at.needs_assets(*args, alternate=None)
    (hit,) = at.analyze(*args, image=image, **kw)["regions"]
    assert hit["id"] == "R01" and hit["index"] == 0 and hit["role_resolved"] is True
    issued["regions"][:2] = reversed(issued["regions"][:2])
    assert not at.needs_assets(*args, alternate=None)
    assert not at.analyze(*args, image=image, **kw)["regions"]


@pytest.mark.parametrize(("header", "mode"), [(False, "solid"), (False, "drift"), (True, "blue")])
def test_vector_free_positive_reproduces_issued_scope(tmp_path, header, mode):
    args, kw, image = _fixture(tmp_path, header=header, mode=mode)
    assert at.needs_assets(*args, alternate=None)
    assert args[2]["local"]["fill"]["regions"][0]["reason"] == "no_opaque_panel"
    before = encode(args)
    out = at.analyze(*args, **kw)
    assert out == json.loads(encode(out)) == at.analyze(*args, image=image, **kw)
    assert out["observation_sha256"] == sha(
        encode({k: v for k, v in out.items() if k != "observation_sha256"})
    )
    assert out["issued_sha256"] == sha(encode(args[-1]))
    assert out["training_approved"] is out["reuse_approved"] is False
    assert b"test.png" not in encode(out) and b'"text"' not in encode(out)
    assert out["partial_panels"] == []
    (hit,) = out["regions"]
    assert hit["mask"] and hit["role_resolved"] and hit["index"] == 0 and hit["id"] == "R01"
    assert hit["fill_style"] == ("shaded_header" if header else "light_tint")
    assert hit["proof"]["support"]["square_min"] >= 1
    assert hit["proof"]["delta_e"] >= 7
    assert sum(z["majority"] for z in hit["proof"]["flanks"].values()) == 4
    if mode == "drift":
        _, count = np.unique(image[206:394, 106:294, 0], return_counts=True)
        assert count.max() * 2 < count.sum()
    hit["proof"]["interior_px"][0] = 100
    assert encode(args) == before and at in at.modules()


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("embedded", "insufficient_local_paper"),
        ("flanks", "insufficient_local_paper"),
        ("partial", "partial_header_panel"),
        ("obstructed", "interrupted_panel"),
        ("bad_rounding", "contrast_not_reproduced"),
        ("patchy", "uncertain_page_paper"),
    ],
)
def test_false_positive_controls(tmp_path, mode, expected):
    args, kw, image = _fixture(tmp_path, header=True, mode=mode)
    out = at.analyze(*args, image=image, **kw)
    assert not out["regions"] and out["counts"][expected] == 1
    if mode == "partial":
        (partial,) = out["partial_panels"]
        assert partial["mask"] is False and partial["fill_style"] is None
        assert partial["proof"]["panel_px"] == [106, 206, 294, 350]
    else:
        assert not out["partial_panels"]


def test_narrower_role_dispute_stays_masked(tmp_path):
    args, kw, image = _fixture(tmp_path, prior_panel=True)
    before = encode(args)
    out = at.analyze(*args, image=image, **kw)
    (hit,) = out["regions"]
    assert not hit["role_resolved"] and hit["fill_style"] == "light_tint"
    assert encode(args) == before
    args[0]["semantic"]["regions"][0]["second"]["semantic_role"] = "container_header"
    assert not at.needs_assets(*args, alternate=None)


@pytest.mark.parametrize(
    "event",
    [
        "erased",
        "fixed",
        "different_role",
        "different_kind",
        "one_reading",
        "fragment",
        "allocated",
        "faint",
        "cast",
        "unissued_role",
    ],
)
def test_negative_screen_skips_disk(tmp_path, event):
    args, kw, _image = _fixture(tmp_path, mode=event)
    m, _p, _o, _page, issued = args
    reading = m["semantic"]["regions"][0]
    if event == "erased":
        issued["regions"][0] = _token(masks.REGION)
    elif event == "fixed":
        issued["regions"][0] = _token(
            masks.REGION, region_kind="party_box", semantic_role="shipper", fill_style="none"
        )
    elif event == "different_role":
        reading["second"]["semantic_role"] = "consignee"
    elif event == "different_kind":
        reading["second"]["region_kind"] = "brand_header"
    elif event == "one_reading":
        reading["second"] = None
    elif event == "fragment":
        reading["second"]["instance"] = "fragment"
    elif event == "allocated":
        m["allocation"]["allocation_px"]["R01"] = [100, 200, 300, 400]
    elif event == "unissued_role":
        issued["regions"][0] = _token(masks.REGION, region_kind="party_box")
    kw["selected"]["raster_path"].unlink()
    assert not at.needs_assets(*args, alternate=None)
    assert at.analyze(*args, **kw)["reason"] == "no_eligible_cells"


def test_alternate_affected_region_never_uses_prior(tmp_path):
    args, kw, image = _fixture(tmp_path)
    _m, p, o, _page, _issued = args
    alt = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        changes=[dict(region_id="R01")],
        geometry=dict(
            original_boxes=o["screen"]["boxes"], alternate_boxes={"R01": [0.09, 0.2, 0.3, 0.41]}
        ),
    )
    alt["observation_sha256"] = sha(encode(alt))
    o["alternate"] = deepcopy(alt)
    assert not at.needs_assets(*args, alternate=alt)
    with pytest.raises(ValueError, match="Missing original"):
        at.analyze(*args, image=image, **kw)
    kw["alternate"] = alt
    assert at.analyze(*args, image=image, **kw)["regions"] == []


@pytest.mark.parametrize(
    "event",
    [
        "image",
        "selected",
        "mask",
        "paper",
        "order",
        "prior",
        "proposal",
        "reading",
        "heldout",
        "reuse",
        "coordinates",
    ],
)
def test_input_binding_rejects_mutation(tmp_path, event):
    args, kw, image = _fixture(tmp_path)
    m, p, o, page, issued = args
    if event == "image":
        image[0, 0] = 0
    elif event == "selected":
        kw["selected"]["owner"] = ["0" * 64, 2]
    elif event == "mask":
        issued["regions"][0]["mask"]["orientation"] = False
    elif event == "paper":
        o["local"]["fill"]["paper"]["pixels"] -= 1
    elif event == "order":
        issued["region_order"] = ["R02"]
    elif event == "prior":
        o["local"]["fill"]["regions"][0]["mask"] = True
    elif event == "proposal":
        p["regions"][0]["fill_de"] += 0.002
    elif event == "reading":
        m["semantic"]["regions"][0]["first"]["region_kind"] = "brand_header"
    elif event == "heldout":
        page["split"] = "validation"
    elif event == "reuse":
        o["reuse_approved"] = True
    else:
        issued["regions"][0] = _token(
            masks.REGION, region_kind="party_box", semantic_role="shipper", x1=0.2
        )
    with pytest.raises(ValueError):
        at.analyze(*args, image=image, **kw)


def test_close_to_threshold_each_support_pixel_must_contrast():
    crop = np.array([[[237, 128, 128], [238, 128, 128], [237, 132, 128]]], dtype=np.uint8)
    panel = [237 * 100 / 255, 0, 0]
    assert at._support(crop, panel, [100, 0, 0]).tolist() == [[1, 0, 0]]


def test_observed_envelope_recovers_only_a_complete_coherent_background(tmp_path):
    args, kw, image = _fixture(tmp_path, header=True, mode="asymmetric")
    before = encode(args)
    (hit,) = at.analyze(*args, **kw, image=image)["regions"]
    proof = hit["proof"]
    patch = cv2.cvtColor(image[206:394, 106:294], cv2.COLOR_BGR2LAB)
    old = at._support(patch, proof["panel_lab"], [100, 0, 0])
    assert not at._counts(old)[0]
    assert proof["support"]["supporting_pixels"] == old.size
    assert proof["lab_bounds"] == dict(
        low_lab8=[0, 128, 128], high_lab8=patch.max(axis=(0, 1)).tolist()
    )
    assert hit["fill_style"] == "shaded_header" and before == encode(args)


def test_full_ball_is_insufficient_without_pairwise_and_paper_separation():
    crop = np.full((48, 64, 3), [150, 128, 128], dtype=np.uint8)
    center = [150 * 100 / 255, 0, 0]
    paper = [100, 0, 0]
    crop[:, :16, 0] = 167
    assert at._diameter(crop, center, paper)
    # Both extremes satisfy the radius test; their pair exceeds it.
    crop[:, -16:, 0] = 133
    assert at._diameter(crop, center, paper) is None
    crop[:, -16:, 0] = 150
    # The median is distinct from this paper but the bright tail is not.
    assert at._diameter(crop, center, [180 * 100 / 255, 0, 0]) is None
    crop[:12, :12] = 255
    assert at._diameter(crop, center, paper) is None


def test_exact_diameter_threshold_is_exclusive_and_includes_center():
    lab = np.full((24, 24, 3), [150, 128, 128], dtype=np.uint8)
    center = [150 * 100 / 255, 0, 0]
    paper = [100, 0, 0]
    lab[:, 12:, 1] = 131
    lab[:, :12, 1] = 124
    assert at._diameter(lab, center, paper) is None
    lab[:, :12, 1] = 125
    assert at._diameter(lab, center, paper)
    # A cube spanning only observed pixels would miss the diagonal from
    # the proposed center to the opposite unobserved corner.
    lab[:, 12:, 1:] = [133, 128]
    lab[:, :12, 1:] = [129, 133]
    assert at._diameter(lab, center, paper) is None
