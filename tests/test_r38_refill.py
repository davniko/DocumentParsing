"""Small synthetic controls. Do not fetch any real bill or initialize Paddle."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.r38_refine import refill, refill_pdf

OLD = [1, 1, 4, 3]
NEW = [6, 3, 10, 5]
OTHER = [5, 6, 9, 8]
INK = dict(source=dict(box_px=OLD), shifted=dict(box_px=NEW))


def _line(i, text, box):
    return dict(native_idx=i, text=text, box_raw=box, polygon_raw=[box[:2], box[2:]])


def _case():
    return SimpleNamespace(
        proof=dict(
            sha256="test", page_index=0, citation=dict(native_idx=0), interior_px=[0, 0, 10, 6]
        ),
        lines=[_line(0, "OLD", OLD), _line(1, "OLD", OTHER)],
    )


@pytest.mark.parametrize(
    "change",
    [
        {"split": "val"},
        {"annotation_lane": "boundary_review"},
        {"role": "R"},
        {"use": "fixed"},
        {"annotation_holds": ["unresolved"]},
        {"training_approved": True},
        {"decision": "pending"},
    ],
)
def test_closed_scope(change):
    row = dict(
        annotation_lane="development",
        decision="bill_measured",
        split="train",
        role="F",
        use="bill",
        annotation_holds=[],
        training_approved=False,
    )
    assert refill_pdf._scope(row)
    assert not refill_pdf._scope(row | change)


def test_exact_interval_required():
    proof = dict(native_idx=0, start=0, end=3)
    piece = dict(
        native_idx=0,
        span=[0, 3],
        region_id="id",
        kind="entered",
        held=False,
        text_relation="verbatim",
    )
    region = dict(region_id="id", role="bl_number", vacancy_px=NEW)
    measurement = dict(
        semantic=dict(refs=dict(proof_spans=[proof])), style=dict(pieces=[piece], regions=[region])
    )
    assert list(refill_pdf._candidates(measurement)) == [(piece, region, proof)]
    proof["end"] -= 1
    assert not list(refill_pdf._candidates(measurement))
    proof["end"] += 1
    piece["held"] = True
    assert not list(refill_pdf._candidates(measurement))


def test_delta_preserves_source_duplicates_order_and_confidence():
    case = _case()
    lines = [*reversed(case.lines), _line(2, refill.MARKER, NEW)]
    lines[2]["conf"] = 0.125
    delta = refill._delta(case.lines, lines)
    assert refill._restore(case.lines, delta) == lines
    broken = deepcopy(delta)
    broken["rows"][2][1]["conf"] += 0.001
    with pytest.raises(ValueError, match="delta changed"):
        refill._restore(case.lines, broken)
    delta["rows"][0][0] = -1
    with pytest.raises(ValueError, match="delta index"):
        refill._restore(case.lines, delta)


def test_duplicate_elsewhere_cannot_validate_slot():
    case = _case()
    other = _line(0, "OLD", OTHER)
    blank = refill._compare(case, "blank", [other], INK)
    assert blank["old_elsewhere"] == 1 and blank["hit"] is None
    assert blank["same_other_text_boxes_polygons"]
    with pytest.raises(ValueError, match="still present"):
        refill._compare(case, "blank", case.lines, INK)
    replacement = _line(1, refill.MARKER, NEW)
    assert refill._compare(case, "shifted", [other, replacement], INK)["hit"] == 1
    changed = refill._compare(case, "shifted", [other | {"text": "0LD"}, replacement], INK)
    assert not changed["same_other_text_order"]
    assert changed["missing_other_text"] == changed["added_other_text"] == 1
    for bad in (
        [other],
        [replacement | {"box_raw": OTHER}],
        [replacement, replacement],
        [replacement | {"text": refill.MARKER + "X"}],
        [replacement, _line(0, "label", NEW)],
    ):
        with pytest.raises(ValueError, match="Replacement"):
            refill._compare(case, "shifted", bad, INK)


def test_pixel_comparison_covers_whole_canvas_and_background():
    case = _case()
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    blank = img.copy()
    img[3:5, 6:10] = 192
    assert refill_pdf._ink(img, blank, case) == dict(pixels=8, box_px=NEW)
    img[9, 9] = 42
    with pytest.raises(ValueError, match="outside field"):
        refill_pdf._ink(img, blank, case)
    img[9, 9] = 0
    blank[3, 7] = 1
    with pytest.raises(ValueError, match="Other print"):
        refill_pdf._ink(img, blank, case)
    case.lines[1]["box_raw"] = NEW
    with pytest.raises(ValueError, match="Neighboring"):
        refill_pdf._ink(img, blank * 0, case)


def test_all_originals_before_edits_and_replay_binds_render(monkeypatch):
    case = _case()
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    monkeypatch.setattr(refill, "original", lambda case: image)

    def fake_challenge(case):
        return dict(ink=INK | dict(anchor=dict(box_px=OLD))), dict(
            blank=image, anchor=image, shifted=image
        )

    monkeypatch.setattr(refill, "challenge", fake_challenge)
    readings = iter([case.lines, []])
    monkeypatch.setattr(refill, "_observe", lambda reader, im: next(readings))
    with pytest.raises(ValueError, match="Original Paddle"):
        refill._measure([case, case], object(), None)
    other = _line(0, "OLD", OTHER)
    readings = iter(
        [
            case.lines,
            [other],
            [other, _line(1, refill.MARKER, OLD)],
            [other, _line(1, refill.MARKER, NEW)],
        ]
    )
    observed = refill._measure([case], object(), None)
    saved = observed[2]
    assert observed == refill._measure([case], None, saved)
    saved[-1]["image_sha256"] = "changed"
    with pytest.raises(ValueError, match="presentation"):
        refill._measure([case], None, saved)


@pytest.mark.parametrize(
    "direction,token,error",
    [(1, "a", None), (-1, "a", "displacement"), (1, "b", "Replacement IDs")],
)
def test_same_ids_require_movement_at_token_location(monkeypatch, direction, token, error):
    record = dict(
        views={k: {} for k in ("source", "blank", "anchor", "shifted")},
        physical=dict(displacement_px=[5, 2]),
    )

    def fake(_):
        return dict(
            items=[
                dict(
                    input_sha256=str(i),
                    target=dict(
                        token_sha256=token if i == 3 else "a",
                        centers_normalized=[[direction * i, i]],
                    ),
                )
                for i in range(4)
            ]
        )

    monkeypatch.setattr(refill, "_align", fake)
    if error is None:
        assert refill._inputs([record], []) == {}
    else:
        with pytest.raises(ValueError, match=error):
            refill._inputs([record], [])
