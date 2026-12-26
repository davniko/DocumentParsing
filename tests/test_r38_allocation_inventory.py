"""A reviewed inventory candidate is distinct from a measured lower bound."""

import json
from copy import deepcopy

import pytest

from scripts.r38_refine import allocation_inventory as inventory
from scripts.r38_refine import masks
from scripts.r38_supervision import frames
from scripts.r38_supervision.store import encode, sha


def _token(spec, **values):
    return masks.token({**dict.fromkeys(spec), **values}, spec)


def _fixture():
    addr = dict(sha256="a" * 64, page_index=4, proposal_sha256="b" * 64)
    boxes = {"R01": [0.1, 0.1, 0.4, 0.7], "R02": [0.5, 0.1, 0.8, 0.7]}
    obs = dict(
        **addr,
        screen=dict(boxes=boxes, cardinality=dict(groups=[], unresolved_instances=[], blockers=[])),
        local=dict(owners=dict(spans=[]), rules=dict(rectangles=[])),
        alternate=None,
    )
    row = dict(
        **addr,
        attribute_call_id=98,
        review_call_id=26,
        annotation_lane="development",
        split="train",
        use="bill",
        route="measurements",
        alternate_sha256=None,
    )
    frame = dict(
        sha256=addr["sha256"],
        page_index=4,
        deskew_wh=[100, 100],
        raster_sha256="c" * 64,
        width_raw=100,
        height_raw=100,
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        deskew_M_inv=[[1, 0, 0], [0, 1, 0]],
        inverse_error_px=0,
    )
    page = dict(
        source_sha256=addr["sha256"],
        source_page_index=4,
        ocr_lines=[],
        raster_sha256=frame["raster_sha256"],
        width_raw=100,
        height_raw=100,
    )
    p = dict(
        native_ref=addr, deskew_wh=[100, 100], regions=[], proposal_sha256=addr["proposal_sha256"]
    )
    m = dict(
        **addr,
        semantic=dict(
            regions=[],
            spans=[],
            page_role=dict(status="matched_proposal", first="cover_bl", second="cover_bl"),
        ),
        targeted=None,
        typography=dict(lines=[]),
        rules=dict(rectangles=[]),
    )
    d = dict(
        regions=[],
        missing=[],
        tables={name: dict(present=None, region_id=None, groups=None) for name in masks.TABLES},
    )
    review = dict(call_id=98, binding=addr, decisions=d, errors=[])
    data = dict(
        conditioning=_token(masks.CONDITION, page_role="cover_bl"),
        page=_token(masks.PAGE),
        tables={
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
        region_order=list(boxes),
        regions=[],
    )
    for j, (rid, role) in enumerate(zip(boxes, ("shipper", "consignee"), strict=True)):
        start = len(page["ocr_lines"])
        p["regions"].append(
            dict(
                id=rid,
                semantic_role=role,
                static_line_ids=[start],
                clerk_line_ids=[start + 1],
                mixed_line_ids=[],
                unresolved_line_ids=[],
            )
        )
        first = dict(semantic_role=role)
        m["semantic"]["regions"].append(
            dict(
                region_id=rid,
                status="matched_proposal",
                canonical_mask="proposed",
                first=first,
                second=dict(**first, instance="primary", peer=None),
                first_same_role=[],
                second_same_role=[],
            )
        )
        d["regions"].append(dict(id=rid, basis="mixed", line_ids=[start]))
        data["regions"].append(
            _token(masks.REGION, semantic_role=role, **dict(zip(masks.XY, boxes[rid], strict=True)))
        )
        for i, kind in enumerate(("fixed", "entry")):
            n = start + i
            x, y = 15 + 40 * j, 15 + 25 * i
            rect = [x, y, x + 15, y + 10]
            page["ocr_lines"].append(
                dict(
                    native_idx=n,
                    detection_index=n,
                    text="redacted",
                    polygon_raw=[[x, y], [x + 15, y], [x + 15, y + 10], [x, y + 10]],
                    box_raw=rect,
                )
            )
            m["typography"]["lines"].append(dict(native_idx=n, id=rid, polygon_box_px=rect))
            m["semantic"]["spans"].append(
                dict(
                    native_idx=n,
                    first=dict(region_id=rid),
                    second=dict(region_id=rid),
                    placement_status="matched_proposal",
                )
            )
            obs["local"]["owners"]["spans"].append(
                dict(native_idx=n, region_id=rid, kind=kind, layout_supported=True, reasons=[])
            )
    data["regions"].extend(_token(masks.REGION) for _ in range(50))
    return [p, m, obs, row, data, None, review, frames.aligned(page, frame)]


def _direct(args):
    return args[6]["decisions"]


def _local(args, **kwargs):
    args[3]["route"] = "review"
    args[5] = dict(
        erased=[], erased_tracks=[], alternate_sha256=None, target_sha256=sha(encode(args[4]))
    )
    args[5].update(kwargs)


def test_diagnostic_only():
    args = _fixture()
    original = deepcopy(args)
    out = inventory.analyze(*args)
    assert args == original
    assert out["reviewed_count"] == out["lower_bound"] == 2
    assert out["reviewed_ids"] == ["R01", "R02"]
    assert out["positive_fields"][1]["fixed_atoms"] == [2]
    assert out["positive_fields"][1]["entry_atoms"] == [3]
    assert not out["training_approved"] and not out["inventory_approved"]
    assert "redacted" not in json.dumps(out) and "[EMPTY]" not in json.dumps(out)


@pytest.mark.parametrize("basis", ["extra", "compound", "fragment", None])
def test_bad_direct_cell(basis):
    args = _fixture()
    _direct(args)["regions"][0]["basis"] = basis
    out = inventory.analyze(*args)
    assert out["reviewed_count"] is None and out["lower_bound"] == 1


@pytest.mark.parametrize("omission", [None, [dict(box_1000=[100, 700, 400, 850], line_ids=[])]])
def test_direct_omission(omission):
    args = _fixture()
    _direct(args)["missing"] = omission
    out = inventory.analyze(*args)
    assert out["reviewed_count"] is None and out["lower_bound"] == 2


def test_only_positive_presence_without_direct_read():
    args = _fixture()
    args[6] = None
    args[3]["attribute_call_id"] = None
    q = inventory.analyze(*args)
    assert q["lower_bound"] == 2 and q["reviewed_count"] is None
    for atom in args[2]["local"]["owners"]["spans"]:
        atom["layout_supported"] = False
    q = inventory.analyze(*args)
    assert q["lower_bound"] == 0 and q["reviewed_count"] is None and not q["positive_fields"]


def test_unclaimed_ruled_region_and_duplicate_detector():
    args = _fixture()
    q = dict(
        index=0, edges={s: dict(coordinate_mask=True, status="pdf_and_raster") for s in masks.SIDES}
    )
    r = dict(
        box_px=[10, 70, 40, 90],
        all_pdf_corroborated=True,
        native_centers=[],
        envelope_intersections=[],
    )
    args[1]["rules"]["rectangles"].append(r)
    args[2]["local"]["rules"]["rectangles"].append(q)
    out = inventory.analyze(*args)
    assert out["reviewed_count"] is None and out["lower_bound"] == 2
    assert out["unrepresented_rectangles"] == [
        dict(rectangle_index=0, pdf_and_raster=True, no_native_intersection=True)
    ]
    r["box_px"] = [10, 10, 40, 70]
    assert inventory.analyze(*args)["reviewed_count"] == 2


def test_local_wall_and_erasure_scope():
    args = _fixture()
    alt = deepcopy(args[2]["screen"]["boxes"])
    alt["R01"][2] = 0.6
    args[4]["regions"][0]["values"]["x2"] = 0.6
    _local(args, alternate_sha256="z")
    args[5]["wall"] = dict(
        resolved=True,
        alternate=dict(
            changes=[1],
            observation_sha256="z",
            geometry=dict(original_boxes=args[2]["screen"]["boxes"], alternate_boxes=alt),
        ),
    )
    out = inventory.analyze(*args)
    assert out["reviewed_count"] is None and out["lower_bound"] == 0
    args = _fixture()
    _local(args, erased_tracks=["cargo"])
    assert inventory.analyze(*args)["reviewed_count"] is None
    args[4]["regions"][0] = _token(masks.REGION)
    _local(args, erased=["R01"])
    out = inventory.analyze(*args)
    assert out["lower_bound"] == 1 and not out["reviewed_ids"]


@pytest.mark.parametrize(
    "case",
    ["incoming", "direct", "unknown", "target", "unassigned", "unlocated", "duplicate", "page"],
)
def test_conflicting_readings(case):
    args = _fixture()
    if case == "incoming":
        args[1]["semantic"]["spans"][0]["second"]["region_id"] = "R02"
    if case == "direct":
        _direct(args)["regions"][1]["line_ids"] = [1]
    if case == "unknown":
        args[1]["semantic"]["regions"][0]["second"]["instance"] = "unresolved"
    if case == "target":
        args[1]["targeted"] = dict(spans=[dict(native_idx=1, focus=dict(region_id="R02"))])
    if case == "unassigned":
        args[1]["semantic"]["spans"][0]["second"] = None
    if case == "unlocated":
        _direct(args)["tables"]["cargo"]["present"] = True
    if case == "duplicate":
        args[2]["screen"]["cardinality"]["groups"].append(
            dict(first=["R01", "R02"], second=None, crop_overlays=[], review="unreviewed")
        )
    if case == "page":
        args[4]["conditioning"] = _token(masks.CONDITION)
    assert inventory.analyze(*args)["reviewed_count"] is None


@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "call",
        "position",
        "padding",
        "predicate",
        "native",
        "pointer",
        "alternate",
        "proof",
    ],
)
def test_fail_closed(case):
    args = _fixture()
    if case == "scope":
        args[3]["split"] = "val"
    if case == "call":
        args[3]["attribute_call_id"] = None
    if case == "position":
        args[4]["regions"][0]["values"]["y1"] = 0
    if case == "padding":
        args[4]["regions"][2] = _token(masks.REGION, semantic_role="[EMPTY]")
    if case == "predicate":
        args[2]["local"]["owners"]["spans"][1]["region_id"] = "R02"
    if case == "native":
        args[1]["typography"]["lines"].pop()
    if case == "pointer":
        args[0]["regions"][0]["static_line_ids"].append(1)
    if case == "alternate":
        args[3]["alternate_sha256"] = "mismatch"
    if case == "proof":
        _local(args, target_sha256="mismatch")
    with pytest.raises(ValueError):
        inventory.analyze(*args)


def test_dynamic_cell_and_missing_head_separate_count_from_positive_field():
    args = _fixture()
    _direct(args)["regions"][0]["basis"] = "entry_only"
    args[4]["regions"][1] = _token(masks.REGION, semantic_role="consignee")
    q = inventory.analyze(*args)
    assert q["reviewed_count"] == 2 and q["lower_bound"] == 0


def test_bad_positive_group_or_unattributed_supplement():
    args = _fixture()
    _direct(args)["tables"]["cargo"].update(present=True, region_id="R01", groups=[[2]])
    q = inventory.analyze(*args)
    assert q["reviewed_count"] is None and "table_assignment" in q["unresolved"]
    args = _fixture()
    args[2]["screen"]["cardinality"]["blockers"].append("instance_artifact")
    assert inventory.analyze(*args)["reviewed_count"] is None


def test_failed_review_and_wrong_semantic_packet():
    args = _fixture()
    args[6].update(decisions=None, errors=["abstained"])
    assert inventory.analyze(*args)["reviewed_count"] is None
    args[3]["review_call_id"] = None
    with pytest.raises(ValueError):
        inventory.analyze(*args)
