"""Position evidence on synthetic issued rows, with deliberately unreported ink."""

from copy import deepcopy

import numpy as np
import pytest
from test_r38_allocation_controls import _case

from scripts.r38_refine import allocation_captions as captions
from scripts.r38_refine import allocation_support
from scripts.r38_supervision.store import encode, sha


def _scene(*, center=False):
    p, m, o, row, data, _, _, page = _case()
    bounds = [5, 5, 205, 85]
    page.update(deskew_wh=[210, 90], deskew_applied=False)
    target = "top_center" if center else "top_left"
    place = dict(
        orientation="horizontal",
        semantic_role="port_loading",
        region_kind="route_box",
        static_chrome_kind="caption_only",
    )
    p["regions"][0].update(
        place,
        caption_placement=target,
        static_line_ids=[0],
        clerk_line_ids=[1, 2],
        mixed_line_ids=[],
        unresolved_line_ids=[],
    )
    data["regions"][0]["values"].update(place)
    o["local"]["chrome"] = dict(
        regions=[
            dict(
                id="R01",
                caption_placement=None,
                static_chrome_kind="caption_only",
                proof=dict(
                    kind_basis="field_stationery", bounds_px=bounds, stationery_line_ids=[0]
                ),
            )
        ]
    )
    m["variation"] = dict(flags=[], evidence=[])
    rect = [56, 10, 160, 29] if center else [8, 10, 120, 29]
    for i, rec in enumerate((rect, [10, 32, 120, 55], [10, 56, 120, 80])):
        m["typography"]["lines"][i].update(id="R01", polygon_box_px=rec)
    frame = allocation_support.Frame(
        boxes={"R01": [5 / 210, 5 / 90, 205 / 210, 85 / 90]},
        eligible=frozenset(["R01"]),
        requested=frozenset(),
        centers={"R01": [0.1, 0.2, 0.6, 0.8]},
        moved=frozenset(),
    )
    image = np.full((90, 210, 3), 255, np.uint8)
    for x in range(rect[0] + 1, rect[2] - 1, 6):
        image[13:27, x : x + 2] = 0
    return (p, m, o, row, data, None, None, page), frame, image


@pytest.mark.parametrize("center", [True, False])
def test_recover_visible_ordinal_placement_only(center):
    args, frame, image = _scene(center=center)
    before = deepcopy(args)
    assert captions in captions.modules()
    assert captions.needs_image(*args, frame=frame)
    result = captions.analyze(*args, frame=frame, image=image)
    assert args == before
    assert list(result) == ["R01"]
    item = result["R01"]
    assert item["value"] == ("top_center" if center else "top_left")
    assert set(item) == {"value", "reason", "evidence"}
    assert item["evidence"]["native_idx"] == 0
    with pytest.raises(ValueError, match="Missing source"):
        captions.analyze(*args, frame=frame, image=None)


def test_other_caption_or_partial_word_in_visible_row_abstains():
    args, frame, image = _scene()

    def read(bgr):
        return captions.analyze(*args, frame=frame, image=bgr)

    assert read(image)
    # A single isolated speck, then an omitted right-hand caption.
    image[18, 144] = 0
    assert read(image)
    image[12:26, 162:194:3] = 0
    assert not read(image)
    _, _, partial = _scene()
    partial[:, 45:] = 255
    assert not read(partial)
    _, _, fragment = _scene()
    fragment[:, :40] = 255
    fragment[:, 80:] = 255
    assert not read(fragment)
    assert not read(np.full_like(partial, 255))


def test_uncertain_frame_or_ownership_does_not_restore_mask():
    args, frame, image = _scene()
    for change in (
        dict(mixed_line_ids=[1]),
        dict(unresolved_line_ids=[2]),
        dict(static_line_ids=[0, 1]),
        dict(caption_placement="top_center"),
        dict(orientation="rotated_ccw_90"),
    ):
        trial = deepcopy(args)
        trial[0]["regions"][0].update(change)
        assert not captions.needs_image(*trial, frame=frame)
        assert not captions.analyze(*trial, frame=frame, image=image)
    trial = deepcopy(args)
    trial[4]["regions"][0]["values"]["caption_placement"] = "top_left"
    assert not captions.needs_image(*trial, frame=frame)
    trial = deepcopy(args)
    trial[1]["variation"]["flags"] = [dict(native_idx=0)]
    assert not captions.needs_image(*trial, frame=frame)
    trial = deepcopy(frame)
    trial.centers.clear()
    assert not captions.needs_image(*args, frame=trial)
    frame.boxes["R01"][2] -= 0.1
    with pytest.raises(ValueError, match="Detached caption"):
        captions.analyze(*args, frame=frame, image=image)


def test_receipt_restrictions_and_conflicts():
    args, frame, image = _scene()
    for changes in (
        dict(annotation_holds=["protected"]),
        dict(transfer_approved=True),
        dict(annotation_lane="sparse_review"),
        dict(use="limited"),
        dict(split="val"),
        dict(route="review"),
        dict(attribute_call_id=3),
        dict(isolation_group_id="other"),
    ):
        trial = deepcopy(args)
        trial[3].update(changes)
        with pytest.raises(ValueError, match="Unissued"):
            captions.analyze(*trial, frame=frame, image=image)
    p, m, o, row, data, _, _, page = args
    row.update(route="review", blocks=["independent"], target=None, attribute_call_id=10)
    proof = dict(target_sha256=sha(encode(data)), erased=[])
    cell = dict(
        id="R01",
        basis="mixed",
        caption_placement="top_center",
        static_chrome_kind="caption_only",
        line_ids=[0, 1],
    )
    decision = dict(
        regions=[cell],
        missing=[],
        tables={name: dict(groups=[], present=False) for name in data["tables"]},
        has_freight_table=False,
    )
    review = dict(
        call_id=10,
        decisions=decision,
        training_approved=False,
        errors=[],
        binding=dict(p["native_ref"], proposal_sha256=p["proposal_sha256"]),
    )

    def read():
        return captions.analyze(p, m, o, row, data, proof, review, page, frame=frame, image=image)

    assert not read()
    cell["caption_placement"] = "top_left"
    assert read()
    cell["line_ids"] = [1]
    assert not read()
    review.update(decisions=None, errors=["failed"])
    assert not read()
    proof["target_sha256"] = "bad"
    with pytest.raises(ValueError, match="Unissued"):
        read()


def test_inline_ambiguous_and_full_width_are_not_top_alignments():
    bounds = [0, 0, 100, 100]
    assert captions._position(bounds, [3, 10, 65, 21], [[10, 18, 70, 30]]) == "top_left"
    assert not captions._position(bounds, [3, 10, 65, 21], [[70, 10, 90, 25]])
    assert not captions._position(bounds, [1, 10, 99, 21], [])
    assert not captions._position(bounds, [3, 43, 65, 52], [])
    assert not captions._position(bounds, [-1, 10, 65, 21], [])


def _disputed():
    args, frame, image = _scene(center=True)
    p, m, o, row, data, _, _, page = args
    row.update(attribute_call_id=82)
    slot = data["regions"][0]
    slot["values"].update(caption_placement="top_left", x1=5 / 210, x2=205 / 210)
    slot["mask"].update(caption_placement=True, x1=True, x2=True)
    p["regions"][0]["caption_placement"] = "top_left"
    # Two readers see left alignment. Native and visible centres are less
    # than a half-height from the middle, with ample margin on both sides.
    m["typography"]["lines"][0]["polygon_box_px"] = [51, 10, 155, 29]
    cell = dict(
        id="R01",
        basis="mixed",
        caption_placement="top_left",
        static_chrome_kind="caption_only",
        line_ids=[0, 1],
    )
    decision = dict(
        regions=[cell],
        missing=[],
        tables={name: dict(groups=[], present=False) for name in data["tables"]},
        has_freight_table=False,
    )
    review = dict(
        call_id=82,
        decisions=decision,
        training_approved=False,
        errors=[],
        binding=dict(p["native_ref"], proposal_sha256=p["proposal_sha256"]),
    )
    image[:] = 255
    image[13:27, 52:155:6] = 0
    return (p, m, o, row, data, None, review, page), frame, image


def test_veto_withdraws_only_the_measured_left_label():
    args, frame, image = _disputed()
    before = deepcopy(args)
    assert captions.needs_image(*args, frame=frame)
    assert not captions.analyze(*args, frame=frame, image=image)
    bad = captions.withhold(*args, frame=frame, image=image)
    assert list(bad) == ["R01"]
    assert bad["R01"]["value"] == "top_left"
    assert bad["R01"]["reason"] == "measured_margins_contradict_left"
    assert args == before
    assert not captions.withhold(*args, frame=frame, image=np.full_like(image, 255))
    args[4]["regions"][0]["values"]["x2"] = None
    args[4]["regions"][0]["mask"]["x2"] = False
    assert not captions.withhold(*args, frame=frame, image=image)


def test_tight_centered_footprint_cannot_certify_alignment_or_veto_existing():
    args, frame, image = _disputed()
    args[1]["typography"]["lines"][0]["polygon_box_px"] = [20, 10, 185, 29]
    image[:] = 255
    image[13:27, 20:185:6] = 0
    assert not captions.withhold(*args, frame=frame, image=image)
    candidate, frame, _ = _scene(center=True)
    candidate[1]["typography"]["lines"][0]["polygon_box_px"] = [20, 10, 185, 29]
    assert not captions.analyze(*candidate, frame=frame, image=image)
