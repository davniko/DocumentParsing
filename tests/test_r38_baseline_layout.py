"""Printed geometry, pairing, replay independence and source fencing."""

from __future__ import annotations

import hashlib
from copy import deepcopy

import numpy as np
import pytest

from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import PageSequencePrior
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    FINE_SLOT_NAMES,
    MACRO_ZONE_NAMES,
    AuxLayoutSlots,
    CargoColumnSubGrid,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    RowSharingHints,
)
from scripts.r38_baseline.layout_geometry import _shifts, cover_hold, place
from scripts.r38_baseline.layout_sources import Bank, Pool, distinct


def _blueprint(parent="template", *, top=0.1, bottom=0.65):
    blank = MacroZoneBox(present=False)
    fine = dict.fromkeys(FINE_SLOT_NAMES, blank)
    fine["shipper"] = MacroZoneBox(x1=0.08, x2=0.6, y1=top, y2=top + 0.12)
    fine["consignee"] = MacroZoneBox(x1=0.08, x2=0.38, y1=top, y2=top + 0.09)
    fine["cargo_body"] = MacroZoneBox(x1=0.09, x2=0.75, y1=bottom, y2=bottom + 0.15)
    return MacroLayoutBlueprint(
        blueprint_id="test",
        source_document_id=parent,
        label_source="gold_real",
        condition=LayoutCondition(),
        zones=dict.fromkeys(MACRO_ZONE_NAMES, blank),
        fine_slots=fine,
        cargo_columns=CargoColumnSubGrid(),
        aux_slots=AuxLayoutSlots(),
        row_hints=RowSharingHints(),
    )


def _row(doc="example", parent="template"):
    page = {
        "index": 0,
        "width": 1000,
        "height": 1000,
        "regions": [
            {"index": 0, "text": "Name", "box": [100, 105, 235, 125]},
            {"index": 1, "text": doc, "box": [220, 110, 340, 130]},
            {"index": 2, "text": "Label", "box": [10, 455, 205, 475]},
            {"index": 3, "text": "CARGO", "box": [100, 680, 640, 700]},
        ],
    }
    row = {
        "documentId": doc,
        "sourceDocumentId": parent,
        "pages": [page],
        "target": {"billOfLadingNumber": doc, "parties": {"shipper": {"name": doc}}},
    }
    raw = serialize(pages_from_record(row), geometry="none")
    row["joinedRawText"] = raw
    row["joinedRawTextSha256"] = hashlib.sha256(raw.encode()).hexdigest()
    return row


def test_larger_locked_slot_dominates_movable_nested_slot():
    old, new = _blueprint(), _blueprint(top=0.3, bottom=0.78)
    page = _row()["pages"][0]
    before = deepcopy(page)
    (result,) = place((page,), old, new, ("shipper",), (set(),))
    assert page == before
    assert result.page["regions"][:2] == before["regions"][:2]
    assert result.audit["pinned"] == 2
    assert result.audit["overlapPairs"] == 1
    assert result.audit["newOverlapPairs"] == 0
    assert result.audit["relativeXLines"] <= 1
    assert result.audit["maxExtentErrorPx"] < 1e-8
    assert result.page["regions"][-1]["box"][1] > 680
    assert cover_hold(result.audit, ("shipper",)) is None
    assert [z["text"] for z in page["regions"]] == [z["text"] for z in result.page["regions"]]


def test_identity_and_empty_pin_interventions_are_not_accepted():
    old = _blueprint()
    page = _row()["pages"][0]
    (result,) = place((page,), old, old, (), (set(),))
    assert page == result.page
    assert cover_hold(result.audit, ()) == "no_material_anchor_motion"
    assert cover_hold(result.audit, ("notify",)) == "missing_printed_pins"
    assert (
        cover_hold({**result.audit, "movedAnchorsHalfLine": 1}, ())
        == "less_than_one_line_relative_motion"
    )
    assert (
        cover_hold({**result.audit, "movedAnchorsHalfLine": 1, "relativeSpreadLines": 2}, ())
        == "no_anchor_improvement"
    )
    with pytest.raises(ValueError, match="slots"):
        place((page,), old, old, ("bogus",), (set(),))


def test_frame_roundoff_and_spacing():
    # A boundary at exactly zero exposed a negative, one-ulp displacement
    # after adding and subtracting cumulative intervals in the reverse chain.
    rng = np.random.default_rng(42)
    for _ in range(120):
        edge = np.sort(rng.random(8))
        edge[0], edge[-1] = 0, 1
        box = np.array([edge[::2], edge[::2], edge[1::2], edge[1::2]]).T
        goal = rng.uniform(-1, 1, size=(4, 2))
        d = _shifts(box, goal, np.zeros(4, bool), 1, 0.84)[0]
        assert d[0] >= 0 and d[-1] <= 0
        assert np.all(np.abs(np.diff(d)) <= 0.16 * np.diff(box[:, (1, 3)].mean(axis=1)) + 1e-10)
        before = box[1:, 1] - box[:-1, 3]
        assert np.all(before + np.diff(d) > 0)


@pytest.mark.parametrize("bad", [[1, 0, 2, 0], [1, -2, 2, 6], [1, 0, 2000, 2], [1, 2, np.nan, 3]])
def test_invalid_input_never_clipped(bad):
    page = _row()["pages"][0]
    page["regions"][0]["box"] = bad
    with pytest.raises(ValueError):
        place((page,), _blueprint(), _blueprint(), (), (set(),))


def _bank():
    parent = _blueprint()
    return Bank({"template": parent}, {"template": []}, PageSequencePrior.fit([parent], []))


def test_disjoint_replays_and_atomic_pair_requeue():
    a, b, c = map(_row, ["AA1", "BB1", "CC1"])
    p = Pool(_bank(), [a, b, c], [c], 7)
    assert p.remaining() == 2
    req = p.draw("upper", True)
    assert {v["documentId"] for v in req.members} == {"AA1", "BB1"}
    assert p.draw("fresh", False) is None
    p.close(req, "upper", False)
    assert p.remaining() == 2
    second = p.draw("lower", True)
    p.close(second, "lower", True)
    assert p.remaining() == 0
    assert p.dispositions["CC1"] == "reserved_or_duplicate"


def test_repeated_facts_do_not_make_a_pair():
    a, b = map(_row, ["AA1", "BB1"])
    b["target"]["parties"] = a["target"]["parties"]
    assert not distinct(a, b)
    p = Pool(_bank(), [a, b], [], 7)
    assert p.draw("local", True) is None
    assert p.remaining() == 2


def test_raw_hash_and_parent_fences(tmp_path):
    a = _row()
    a["pages"][0]["regions"][0]["text"] = "stale"
    with pytest.raises(ValueError, match="OCR changed"):
        Pool(_bank(), [a], [], 7)
    with pytest.raises(KeyError):
        Pool(_bank(), [_row(parent="outside")], [], 7)
    register = tmp_path / "fake"
    register.write_text("{}\n")
    with pytest.raises(ValueError, match="register"):
        Bank.load(register, tmp_path)


def test_paired_fills_share_one_geometry_across_different_wraps():
    a, b = [_row(key)["pages"][0] for key in ("first", "second")]
    b["regions"].append({"index": 4, "text": "wrap", "box": [100, 670, 575, 690]})
    old, new = _blueprint(), _blueprint(top=0.25, bottom=0.72)
    x, y = place((a, b), old, new, ("shipper",), (set(), set()))
    for i in range(len(a["regions"])):
        assert x.page["regions"][i]["box"] == y.page["regions"][i]["box"]
    assert x.page["regions"][1]["text"] == "first"
    assert y.page["regions"][1]["text"] == "second"
    assert len(x.page["regions"]) == 4 and len(y.page["regions"]) == 5
    assert y.audit["overlapPairs"] == x.audit["overlapPairs"] + 1
    assert x.page["regions"][-1]["box"] != a["regions"][-1]["box"]
    b["width"] += 1
    with pytest.raises(ValueError, match="different page frames"):
        place((a, b), old, new, (), (set(), set()))


def test_independent_readback_detects_row_shift_and_size_changes():
    from scripts.r38_baseline.layout_audit import _position_audit

    src = _blueprint()
    page = _row()["pages"][0]
    (good,) = place((page,), src, _blueprint(top=0.3, bottom=0.78), ("shipper",), (set(),))
    _, audit = _position_audit(page, good.page, src.fine_slots, ("shipper",))
    assert audit["pinned"] == 2
    mutated = deepcopy(good.page)
    mutated["regions"][3]["box"][2] -= 1
    with pytest.raises(ValueError, match="text size"):
        _position_audit(page, mutated, src.fine_slots, ("shipper",))
    mutated = deepcopy(good.page)
    mutated["regions"][0]["text"] += "wrong"
    with pytest.raises(ValueError, match="ordered OCR"):
        _position_audit(page, mutated, src.fine_slots, ("shipper",))
    mutated = deepcopy(good.page)
    for r in mutated["regions"][:2]:
        r["box"][1] += 1
        r["box"][3] += 1
    with pytest.raises(ValueError, match="printed pin"):
        _position_audit(page, mutated, src.fine_slots, ("shipper",))


def test_native_manifest_cannot_be_substituted(tmp_path):
    import json

    from scripts.r38_baseline.layout_sources import qualified_pool

    pin = {"files": {"pool.jsonl": "not-the-digest"}, "summary": {"native": 641, "shortfall": 0}}
    (tmp_path / "manifest.json").write_text(json.dumps(pin))
    (tmp_path / "pool.jsonl").write_text("different\n")
    with pytest.raises(ValueError, match="selection file changed"):
        qualified_pool(_bank(), tmp_path, 42)


def test_literal_pins_protect_wrapped_content_beyond_slot():
    from scripts.r38_baseline.layout_sources import pinned_mentions

    row = _row()
    row["target"]["parties"]["shipper"]["name"] = "Label CARGO"
    pins = ("shipper",)
    hits = pinned_mentions(row, pins)
    assert hits == {2, 3}
    page = row["pages"][0]
    (layout,) = place((page,), _blueprint(), _blueprint(bottom=0.8), pins, (hits,))
    assert page == layout.page
    row["target"]["parties"]["shipper"]["name"] = "abel"
    assert pinned_mentions(row, pins) == set()
    row["target"]["parties"]["shipper"]["name"] = "Label"
    row["pages"][0]["regions"][3]["text"] = "Label"
    assert pinned_mentions(row, pins) == {2, 3}
    with pytest.raises(ValueError, match="invalid literal pin"):
        place((page,), _blueprint(), _blueprint(), pins, ({5},))


def test_one_ulp_whitespace_is_not_a_usable_cut():
    # Adjacent edges observed on a reflowed continuation. Splitting them
    # allowed a +1 ulp separation to become -1 ulp after translation.
    from scripts.r38_baseline.layout_geometry import _groups

    boxes = (
        np.array(
            [
                [0, 360, 250, 392.4786915677326],
                [0, 392.47869156773265, 250, 430],
                [0, 431, 250, 460],
            ]
        )
        / 2339
    )
    assert _groups(boxes, 1)[2].tolist() == [2, 1]
    y = _shifts(boxes, np.full((3, 2), 0.1), np.zeros(3, bool), 1, 0.84)[0]
    assert y[0] == y[1]
