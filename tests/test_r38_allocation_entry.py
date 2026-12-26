"""Direct entry-only proposals need two independent partitions and visible ink."""

from copy import deepcopy

import numpy as np
import pytest
from test_r38_allocation_controls import _case

from scripts.r38_refine import allocation_entry as entry
from scripts.r38_refine import allocation_support, cardinality, masks
from scripts.r38_supervision.store import encode, sha


def _scene():
    p, m, o, row, data, _proof, _review, page = _case()
    rid = "R01"
    box = [0.05, 0.1, 0.95, 0.9]
    labels = dict(semantic_role="voyage_only", region_kind="route_box", orientation="horizontal")
    p.update(
        regions=[
            dict(
                id=rid,
                **labels,
                box_norm_canonical=box,
                fill_style="none",
                static_chrome_kind="none",
                caption_placement="none",
                static_line_ids=[],
                mixed_line_ids=[],
                mixed_line_splits=[],
                unresolved_line_ids=[],
                clerk_line_ids=[0],
                ownership_confidence_mask={"0": "proposed"},
            )
        ],
        diagnostics=dict(conflicting_native_ids=[]),
        pixel_audit=dict(page_bg_lab=[100.0, 0.0, 0.0]),
    )
    page.update(
        deskew_wh=[200, 100],
        width_raw=200,
        height_raw=100,
        deskew_applied=False,
        deskew_M_inv=[[1, 0, 0], [0, 1, 0]],
        ocr_lines=[dict(native_idx=0, text="AX42", box_deskewed=[46, 32, 144, 63])],
    )
    line = dict(region_id=rid, kind="entry")
    span = dict(
        native_idx=0,
        start=0,
        end=4,
        first=dict(line, mask="proposed"),
        second=line,
        placement_status="matched_proposal",
        ownership_status="matched_proposal",
        reasons=[],
    )
    semantic = dict(
        regions=[
            dict(
                region_id=rid,
                first=labels,
                second=dict(labels, instance="primary", peer=None),
                fields={},
            )
        ],
        spans=[span],
        refs=dict(review_sha256="b" * 64),
    )
    m.update(
        semantic=semantic,
        variation=dict(flags=[], evidence=[]),
        targeted=None,
        allocation=dict(allocation_px={}),
        typography=dict(lines=[dict(native_idx=0, pdf_status="no_candidates")]),
        ink=dict(probe_height_px=15),
    )
    owners = dict(
        spans=[
            dict(
                native_idx=0,
                region_id=rid,
                start=0,
                end=4,
                semantic_index=0,
                layout_supported=True,
                reasons=[],
                witnesses=[],
                basis="reread",
                kind="entry",
            )
        ],
        captions=[
            dict(
                region_id=rid,
                orientation="horizontal",
                stationery_line_ids=[],
                reasons=["no_positive_stationery"],
            )
        ],
    )
    walls = {name: dict(coordinate_mask=False) for name in masks.SIDES}
    o["screen"]["cardinality"] = cardinality.analyze(semantic)
    o["local"] = dict(owners=owners, rules=dict(regions=[dict(id=rid, edges=walls)]))
    attrib = dict(
        id=rid,
        basis="entry_only",
        static_chrome_kind="none",
        caption_placement="none",
        line_ids=[0],
    )
    decision = dict(
        regions=[attrib],
        missing=[],
        tables={name: dict(groups=[], present=False) for name in data["tables"]},
        has_freight_table=False,
    )
    row["attribute_call_id"] = 15
    review = dict(
        call_id=15,
        decisions=decision,
        training_approved=False,
        errors=[],
        binding=dict(p["native_ref"], proposal_sha256=p["proposal_sha256"]),
    )
    token = masks.token({**dict.fromkeys(masks.REGION), **labels}, masks.REGION)
    data.update(
        region_order=[rid],
        regions=[token]
        + [
            masks.token(dict.fromkeys(masks.REGION), masks.REGION)
            for _ in range(masks.REGION_COUNT - 1)
        ],
    )
    frame = allocation_support.Frame(
        {rid: box.copy()},
        frozenset([rid]),
        frozenset(),
        {rid: [0.475, 0.475, 0.475, 0.475]},
        frozenset(),
    )
    image = np.full((100, 200, 3), 255, np.uint8)
    image[36:60, 49:142:4] = 0
    m["rules"] = dict(deskewed_bgr_sha256=sha(memoryview(image)), regions=[dict(id=rid, edges={})])
    return (p, m, o, row, data, None, review, page), frame, image


def test_private_entry_only_does_not_change_role_count_or_height():
    args, frame, image = _scene()
    before = deepcopy(args)
    assert entry in entry.modules() and entry.needs_image(*args, frame=frame)
    out = entry.analyze(*args, frame=frame, image=image)
    assert args == before and list(out) == ["R01"]
    hit = out["R01"]
    assert hit.keys() == {"static_chrome_kind", "caption_placement", "reason", "evidence"}
    assert hit["static_chrome_kind"] == hit["caption_placement"] == "none"
    assert hit["evidence"]["attribute_call_id"] == 15 and hit["evidence"]["native_indices"] == [0]
    assert b"AX42" not in encode(out)
    assert "n_static_lines_bucket" not in hit and "caption_h_norm" not in hit
    assert (
        hit["evidence"]["unexplained_ink_pixels"] == 0
        and hit["evidence"]["strong_ink_by_line"][0] > 0
    )
    with pytest.raises(ValueError, match="Missing source"):
        entry.analyze(*args, frame=frame, image=None)


@pytest.mark.parametrize(
    "event",
    [
        "entry_missing",
        "dynamic",
        "partial",
        "blank",
        "unanswered",
        "missing",
        "caption",
        "count",
        "height",
        "shifted",
        "hidden",
        "mixed",
        "unresolved",
        "fixed",
        "axis",
        "split",
        "placed_elsewhere",
        "no_second",
        "notice",
        "partial_ownership",
        "pdf_disagreement",
        "counter",
        "stamp",
        "allocated",
        "overlap",
        "conflict",
        "erased",
        "unconfirmed_role",
        "no_attribute",
    ],
)
def test_disagreement_and_absence_are_not_entry_evidence(event):
    args, frame, _image = _scene()
    p, m, o, row, data, _, review, page = args
    r = p["regions"][0]
    dec = review["decisions"]
    at = dec["regions"][0]
    slot = data["regions"][0]
    span = m["semantic"]["spans"][0]
    if event == "entry_missing":
        r["clerk_line_ids"] = []
    elif event == "dynamic":
        at["basis"] = "dynamic"
    elif event == "partial":
        at["line_ids"] = []
    elif event == "blank":
        at["basis"] = "blank"
    elif event == "unanswered":
        review.update(decisions=None, errors=["failed"])
    elif event == "missing":
        dec["missing"] = [dict(box_1000=[30, 50, 80, 62])]
    elif event == "caption":
        slot["values"]["caption_placement"] = "top_left"
        slot["mask"]["caption_placement"] = True
    elif event == "count":
        slot["values"]["n_static_lines_bucket"] = "1"
        slot["mask"]["n_static_lines_bucket"] = True
    elif event == "height":
        slot["values"]["caption_h_norm"] = 0.2
        slot["mask"]["caption_h_norm"] = True
    elif event == "shifted":
        page["ocr_lines"][0]["box_deskewed"] = [9, 32, 144, 63]
    elif event == "hidden":
        o["local"]["owners"]["captions"][0]["stationery_line_ids"] = [0]
    elif event == "mixed":
        r["mixed_line_ids"] = [0]
    elif event == "unresolved":
        r["ownership_confidence_mask"]["0"] = "unresolved"
    elif event == "fixed":
        r["static_line_ids"] = [0]
    elif event == "axis":
        r["orientation"] = "rotated_ccw_90"
    elif event == "split":
        span["reasons"] = ["different_boundaries"]
    elif event == "placed_elsewhere":
        span["second"]["region_id"] = "R02"
    elif event == "no_second":
        span["second"] = None
    elif event == "notice":
        span["second"]["kind"] = "notice"
    elif event == "partial_ownership":
        o["local"]["owners"]["spans"][0]["layout_supported"] = False
    elif event == "pdf_disagreement":
        m["typography"]["lines"][0]["pdf_status"] = "text_disagrees"
    elif event == "counter":
        m["variation"]["evidence"] = [dict(native_idx=0, counters=True)]
    elif event == "stamp":
        at["static_chrome_kind"] = "form_code_stamp"
    elif event == "allocated":
        m["allocation"]["allocation_px"]["R01"] = [10, 10, 190, 90]
    elif event == "overlap":
        frame.boxes["R02"] = [0.1, 0.2, 0.3, 0.4]
    elif event == "conflict":
        p["diagnostics"]["conflicting_native_ids"] = [0]
    elif event == "erased":
        frame.centers.clear()
    elif event == "unconfirmed_role":
        slot["values"]["semantic_role"] = None
        slot["mask"]["semantic_role"] = False
    else:
        row["attribute_call_id"] = None
        args = (*args[:6], None, page)
    assert not entry.needs_image(*args, frame=frame)
    assert entry.analyze(*args, frame=frame, image=None) == {}


@pytest.mark.parametrize(
    "event", ["extra_print", "faint_print", "no_visible_entry", "partial_line"]
)
def test_raster_controls(event):
    args, frame, image = _scene()
    if event == "extra_print":
        image[25:28, 20:43] = 0
    elif event == "faint_print":
        image[25:28, 20:43] = 220
    elif event == "no_visible_entry":
        image[:] = 255
    else:
        image[:, 80:] = 255
    args[1]["rules"]["deskewed_bgr_sha256"] = sha(memoryview(image))
    assert entry.needs_image(*args, frame=frame)
    assert not entry.analyze(*args, frame=frame, image=image)


@pytest.mark.parametrize("side", masks.SIDES)
def test_deskew_only_connected_weak_pixels_beside_verified_wall(side):
    args, frame, image = _scene()
    _p, m, o, _row, data, _proof, _review, page = args
    page["deskew_applied"] = True
    j = masks.SIDES.index(side)
    slot = data["regions"][0]
    field = masks.XY[j]
    center = [10, 10, 190, 90][j]
    bounds = [center - 1, center + 1]
    normal = frame.boxes["R01"][j]
    slot["values"][field] = normal
    slot["mask"][field] = True
    m["rules"]["regions"][0]["edges"][side] = dict(band_px=bounds)
    o["local"]["rules"]["regions"][0]["edges"][side] = dict(
        coordinate_mask=True, status="paired_raster", center_px=center, coordinate_norm=normal
    )
    img = image.transpose(1, 0, 2) if j % 2 == 0 else image
    img[bounds[0] : bounds[1], :] = 0
    pos = 80 if j % 2 else 50
    start = center + 1 if j < 2 else center - 2
    step = 1 if j < 2 else -1
    img[start, pos] = 230
    img[start + step, pos] = 230

    def read():
        m["rules"]["deskewed_bgr_sha256"] = sha(memoryview(image))
        return entry.analyze(*args, frame=frame, image=image)

    assert read()["R01"]["evidence"]["wall_fringe_pixels"] == 2
    page["deskew_applied"] = False
    assert not read()
    page["deskew_applied"] = True
    img[start, pos] = 255
    assert not read()
    img[start, pos] = 0
    assert not read()
    img[start, pos] = 230
    img[start + 2 * step, pos] = 230
    assert not read()


@pytest.mark.parametrize("event", ["review_id", "digest", "moved", "unsupported", "foreign"])
def test_binding(event):
    args, frame, image = _scene()
    _p, _m, _o, row, _data, _proof, _review, page = args
    if event == "review_id":
        row["attribute_call_id"] += 1
    elif event == "digest":
        image[0, 0] = 0
    elif event == "moved":
        frame.boxes["R01"][2] -= 0.02
    elif event == "unsupported":
        row["split"] = "validation"
    else:
        page["ocr_lines"][0]["native_idx"] = 7
    with pytest.raises(ValueError):
        entry.analyze(*args, frame=frame, image=image)


def test_no_gap_inside_a_corroborated_band():
    weak = np.zeros((8, 10), bool)
    strong = weak.copy()
    weak[3, 0] = weak[3, 2] = weak[3, 3] = strong[3, 0] = True
    args = weak[2:6, 3:9], weak, strong, {"left": [0, 3]}, [3, 2, 9, 6], [0, 0]
    assert not entry._fringe(*args)
    weak[3, 1] = True
    assert entry._fringe(*args)
    assert not strong[3, 2] and weak[3, 3]


@pytest.mark.parametrize(
    "field,name",
    [
        ("semantic_role", "legal_col_1"),
        ("semantic_role", "carrier_header_info"),
        ("semantic_role", "page_number"),
        ("region_kind", "cargo_header"),
    ],
)
def test_entry_class_cannot_override_a_structural_role(field, name):
    args, frame, image = _scene()
    p, m, o, _, data, *_ = args
    sem = m["semantic"]["regions"][0]
    for fields in (p["regions"][0], data["regions"][0]["values"], sem["first"], sem["second"]):
        fields[field] = name
    o["screen"]["cardinality"] = cardinality.analyze(m["semantic"])
    assert not entry.needs_image(*args, frame=frame)
    assert not entry.analyze(*args, frame=frame, image=image)
