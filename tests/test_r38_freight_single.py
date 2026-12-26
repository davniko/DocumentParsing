"""Private-data-free checks on the final singleton freight veto."""

from copy import deepcopy

import pytest
from test_r38_attribute_tables import _review
from test_r38_layout_targets import payload, put
from test_r38_rule_audit import _sign

from scripts.r38_refine import freight_single as guard
from scripts.r38_refine import masks, rule_audit, verified_columns, verified_rules
from scripts.r38_supervision import controls
from scripts.r38_supervision.store import encode, sha


def _scene(*, review=False, grid=False, overlap=False):
    (p, m, o, d, page), assets = _review(prior=True)
    h = p["regions"][0]
    h.update(table_column_headers=[[0]], static_line_ids=[0], clerk_line_ids=[1, 2])
    p["freight_columns"] = p["freight_columns"][:1]
    p["masks"]["freight_columns"] = ["proposed"] + ["unused"] * 6
    p["pixel_audit"]["table_evidence"]["freight"] = []
    owners = o["local"]["owners"]
    owners["captions"][0]["stationery_line_ids"] = [0]
    for i, y in [(1, 210), (2, 220 if overlap else 410)]:
        line = page["ocr_lines"][i]
        xy = [[142, y], [220, y], [220, y + 20], [142, y + 20]]
        box = [142, y, 220, y + 20]
        line.update(box_deskewed=box, box_raw=box, polygon_raw=xy, raw_box_corners_deskewed=xy)
        owners["spans"][i].update(kind="entry")
        sem = m["semantic"]["spans"][i]
        sem["first"] = sem["second"] = dict(kind="entry", region_id="R01")
    p["native_ref"]["record_sha256"] = m["semantic"]["refs"]["native_record_sha256"] = (
        controls._raw_hash(page)
    )
    image = assets["image"]
    image[100:650, 100:900] = 255
    for line in page["ocr_lines"]:
        x, y, u, v = line["box_deskewed"]
        image[y + 3 : v - 3, x + 4 : u - 4 : 5] = 0
    wired = []
    if grid:
        image[100:651, [100, 900]] = 0
        image[[100, 170, 330, 650], 100:901] = 0
        for start, stop in [(100, 170), (170, 330), (330, 650)]:
            wired.append(dict(box_norm=[0.1, start / 1000, 0.9, stop / 1000], score=0.95))
    p["pixel_audit"]["wired_cells"] = len(wired)
    _sign(p)
    m["rules"] = rule_audit.analyze(page, p, image, assets["vector"], wired)
    m["ink"]["deskewed_bgr_sha256"] = m["rules"]["deskewed_bgr_sha256"]
    for record in (o, m, m["rules"], m["ink"], m["allocation"], m["semantic"]["refs"]):
        record["proposal_sha256"] = p["proposal_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    local = o["local"]
    local["rules"] = verified_rules.analyze(m, p, page)
    local["columns"] = verified_columns.analyze(m, p, page, local["rules"], owners, **assets)
    assert local["columns"]["tables"]["freight"]["status"] == "supported_groups"
    data = payload()
    data["tables"]["freight"] = masks.table(local["columns"]["tables"]["freight"])
    put(data["conditioning"], has_freight_table=True)
    d["tables"]["freight"]["groups"] = [[0]]
    d["regions"][0]["basis"] = "mixed"
    row = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        attribute_call_id=7 if review else None,
    )
    a = (
        dict(
            binding=dict(row, task="attribute_review"),
            call_id=7,
            training_approved=False,
            errors=[],
            decisions=d,
        )
        if review
        else None
    )
    return [p, m, o, row, masks.validate(data), None, a, page]


def test_title_alone_cannot_confirm_table_or_leak_into_control():
    args = _scene()
    before = encode(args)
    assert guard.analyze(*args) == dict(
        mask_track=True, mask_presence=True, reason="no_independent_freight_body"
    )
    assert before == encode(args)
    assert guard in guard.modules()
    put(args[4]["conditioning"], has_freight_table=None)
    r = guard.analyze(*args)
    assert r["mask_track"] and not r["mask_presence"]
    args[4]["tables"]["freight"] = payload()["tables"]["freight"]
    assert guard.analyze(*args)["reason"] == "already_withheld"
    put(args[4]["conditioning"], has_freight_table=True)
    r = guard.analyze(*args)
    assert not r["mask_track"] and r["mask_presence"]


@pytest.mark.parametrize("with_review", [True, False])
def test_distinct_ruled_body_is_valid_even_without_attribute_review(with_review):
    args = _scene(review=with_review, grid=True)
    assert guard.analyze(*args) == dict(
        mask_track=False, mask_presence=False, reason="measured_freight_rows"
    )


@pytest.mark.parametrize(
    "damage",
    ["foreign", "moved", "gap", "truncated", "single_row", "duplicated_heading", "subcell"],
)
def test_ordinary_value_field_and_foreign_row_cannot_make_grid(damage):
    args = _scene(grid=True)
    rects = args[1]["rules"]["rectangles"]
    if damage == "subcell":
        rects.append(dict(box_px=[100, 170, 440, 330], native_centers=[1]))
    elif damage == "foreign":
        rects[1]["native_centers"].append(3)
    elif damage == "moved":
        rects[1]["box_px"][2] += 1
    elif damage == "gap":
        rects[1]["box_px"][1] += 1
    elif damage == "truncated":
        rects[-1]["box_px"][3] -= 30
    elif damage == "single_row":
        rects[1]["box_px"][3] = 650
        rects.pop()
    else:
        rects[1]["native_centers"].append(0)
    assert guard.analyze(*args)["mask_track"]


def test_open_single_column_with_independent_review():
    args = _scene(review=True)
    before = encode(args)
    assert guard.analyze(*args) == dict(
        mask_track=False, mask_presence=False, reason="reviewed_freight_body"
    )
    assert encode(args) == before


@pytest.mark.parametrize(
    "issue",
    [
        "unconfirmed",
        "caption_only",
        "single_note",
        "overlap",
        "actor",
        "track",
        "answer",
        "uncertain",
    ],
)
def test_missing_or_conflicting_body_evidence(issue):
    args = _scene(review=True, overlap=issue == "overlap")
    d = args[6]["decisions"]
    claim = d["tables"]["freight"]
    if issue == "unconfirmed":
        args[2]["local"]["owners"]["spans"][1]["layout_supported"] = False
    elif issue == "caption_only":
        claim["line_ids"] = [0]
    elif issue == "single_note":
        claim["line_ids"] = [0, 1]
    elif issue == "actor":
        args[5] = dict(erased=["R01"], erased_tracks=[])
    elif issue == "track":
        args[5] = dict(erased=[], erased_tracks=["freight"])
    elif issue == "answer":
        d["has_freight_table"] = False
        claim.update(present=False, region_id=None, headings=False, groups=[])
    elif issue == "uncertain":
        d["has_freight_table"] = None
        claim.update(present=None, region_id=None, headings=None, groups=None, line_ids=[])
    r = guard.analyze(*args)
    assert r["mask_track"] and r["mask_presence"]


def test_group_disagreement_does_not_veto_independent_body():
    args = _scene(review=True)
    args[6]["decisions"]["tables"]["freight"].update(headings=False, groups=[])
    assert guard.analyze(*args) == dict(
        mask_track=True, mask_presence=False, reason="body_without_confirmed_group"
    )


@pytest.mark.parametrize("damage", ["page", "review", "task", "binding", "slots"])
def test_detached_inputs_are_rejected(damage):
    args = _scene(review=True)
    if damage == "page":
        args[3]["sha256"] = "changed"
    elif damage == "review":
        args[3]["attribute_call_id"] = 8
    elif damage == "task":
        args[6]["binding"]["task"] = "cell_review"
    elif damage == "binding":
        args[6]["binding"]["proposal_sha256"] = "changed"
    else:
        slots = args[4]["tables"]["freight"]
        slots[1] = deepcopy(slots[0])
    with pytest.raises(ValueError):
        guard.analyze(*args)


@pytest.mark.parametrize("other", [None, [], [{}, {}]])
def test_non_singleton_unchanged(other):
    args = _scene()
    args[0]["freight_columns"] = other
    with pytest.raises(ValueError, match="Singleton view"):
        guard.analyze(*args)
    if other:
        args[4]["tables"]["freight"][1] = deepcopy(args[4]["tables"]["freight"][0])
        put(args[4]["tables"]["freight"][1], x_start=0.3)
    else:
        args[4]["tables"]["freight"] = payload()["tables"]["freight"]
    assert guard.analyze(*args) == dict(
        mask_track=False, mask_presence=False, reason="outside_singleton"
    )
