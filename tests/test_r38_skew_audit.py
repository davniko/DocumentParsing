"""Reproduce the projection ambiguity without distributing any source pages."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("cv2", reason="R38 measurements use the Paddle OCR environment")

from scripts.r38_supervision import deskew, frames, skew_audit, vectors


def _columns(offset, angle):
    """Five columns of repeated glyphs with known baseline slope and stagger."""
    image = np.full((1990, 1410, 3), 255, np.uint8)
    lines = []
    for column in range(5):
        x = np.arange(46 + column * 264, 20 + (column + 1) * 264, 11)
        tilt = np.rint(x * math.tan(math.radians(angle))).astype(int)
        for baseline in range(50, 1910, 20):
            y = baseline + offset * column + tilt
            for u, v in zip(x, y, strict=True):
                image[v : v + 12, u : u + 7] = 0
            box = [int(x[0] - 1), int(min(y) - 2), int(x[-1] + 8), int(max(y) + 14)]
            lines.append(dict(native_idx=2 * len(lines) + 1, box_raw=box))
    frame = deskew.analyze(image)
    frame.update(sha256="source", page_index=3, raster_sha256="raster", training_approved=False)
    return image, frame, lines


def test_staggered_upright_columns_can_win_wrong_rotation(monkeypatch):
    image, frame, lines = _columns(offset=4, angle=0)
    before = deepcopy(frame)
    assert frame["skew_source"] == "radon" and frame["deskew_applied"]
    monkeypatch.setattr(frames, "image", lambda _: image)
    row = skew_audit._inspect(({}, frame, {"counts": {}}, lines))
    assert frame == before
    pair = row["evidence"]["paired"]
    assert pair["native_indices"] == [o["native_idx"] for o in lines]
    assert pair["raw"]["median_deg"] == 0
    assert pair["worsened"] == len(lines)
    scores = row["evidence"]["projection_scores"]
    assert scores[0]["proposed"] > scores[0]["identity"]
    assert len(scores) == 3 and all(s["proposed"] < s["identity"] for s in scores[1:])
    assert row["audit_reasons"] == ["skew_paired_glyph_regression", "skew_projection_reversal"]
    assert set(row["review_reasons"]) == set(frame["review_reasons"] + row["audit_reasons"])
    assert row["training_approved"] is False
    json.dumps(row, allow_nan=False)


def test_real_tilt_benefits_and_missing_glyphs_are_explicit(monkeypatch):
    image, frame, lines = _columns(offset=0, angle=1.3)
    assert frame["skew_source"] == "radon" and frame["deskew_applied"]
    monkeypatch.setattr(frames, "image", lambda _: image)
    row = skew_audit._inspect(({}, frame, {"counts": {"image": 1}}, lines))
    assert not row["audit_reasons"]
    pair = row["evidence"]["paired"]
    assert abs(pair["rectified"]["median_deg"]) < 0.1
    assert pair["improved"] > 0.9 * len(lines)
    missing = skew_audit._inspect(({}, frame, {"counts": {}}, []))
    assert missing["audit_reasons"] == ["skew_radon_no_paired_glyphs"]
    assert missing["evidence"]["raw_glyph_stats"] is None
    assert missing["evidence"]["paired"] is None


def test_native_text_checks_paint_mode_and_display_orientation():
    text = dict(kind="text", active=True, render_mode=0, ctm=[0, 1, -1, 0, 0, 0])
    data = dict(
        frame={"pdf_to_raster": [0, -1, 1, 0, 0, 0]},
        objects=[
            text,
            dict(text, active=False),
            dict(text, render_mode=3),
            dict(text, render_mode=7),
            {"kind": "image"},
        ],
    )
    assert skew_audit._upright_text(data) == {"active_text": 1, "horizontal": 1}
    data["objects"].append(dict(text, ctm=[1, 0, 0, 1, 0, 0]))
    assert skew_audit._upright_text(data) == {"active_text": 2, "horizontal": 1}


def test_vector_conflict_applies_only_to_image_free_pages(monkeypatch):
    image, frame, lines = _columns(offset=0, angle=1.3)
    monkeypatch.setattr(frames, "image", lambda _: image)
    payload = dict(
        frame={"pdf_to_raster": [1, 0, 0, 1, 0, 0]},
        objects=[dict(kind="text", active=True, render_mode=0, ctm=[1, 0, 0, 1, 0, 0])],
    )
    monkeypatch.setattr(vectors, "read_page", lambda _: payload)
    pure = skew_audit._inspect(({}, frame, {"counts": {"text": 1}}, lines))
    mixed = skew_audit._inspect(({}, frame, {"counts": {"text": 1, "image": 1}}, lines))
    assert pure["audit_reasons"] == ["skew_horizontal_pdf_text"]
    assert mixed["evidence"]["image_free_pdf"] is None and not mixed["audit_reasons"]


def test_pairs_never_reindex_dropped_observations():
    assert skew_audit._compare({2: 0.0}, {3: 0.7}) is None
    result = skew_audit._compare({2: 0.0, 6: -1}, {6: 0, 7: -0.75})
    assert result["native_indices"] == [6]
    assert result["improved"] == 1 and not skew_audit._regressed(result)
    # A single bad outlier does not establish a page-wide regression.
    result = skew_audit._compare({1: -0.2, 2: 0.1, 3: 0.1}, {1: 0, 2: 0, 3: 1.0})
    assert not skew_audit._regressed(result)


def test_unchanged_review_stays_pending_and_cannot_lose_evidence(monkeypatch):
    image = np.full((200, 320, 3), 255, np.uint8)
    frame = deskew.analyze(image)
    frame.update(sha256="source", page_index=1, raster_sha256="raster")
    monkeypatch.setattr(frames, "image", lambda _: image)
    row = skew_audit._inspect(({}, frame, {}, []))
    assert row["review_reasons"] == ["skew_unresolved"] and not row["audit_reasons"]
    assert row["evidence"]["raw_glyph_lines"] == 0
    assert row["evidence"]["rectified_glyph_lines"] is None
    transforms = {("source", 1): frame}
    skew_audit._validate([row], transforms)
    for change in (
        {"review_reasons": []},
        {"evidence": None},
        {"training_approved": True},
        {"raster_sha256": "wrong"},
    ):
        with pytest.raises(ValueError, match="scope"):
            skew_audit._validate([{**row, **change}], transforms)
    with pytest.raises(ValueError, match="coverage"):
        skew_audit._validate([row, row], transforms)


def test_low_resolution_page_does_not_invent_extra_votes():
    gray = np.full((180, 120), 255, np.uint8)
    gray[40:43, 10:110] = 0
    assert len(skew_audit._scales(gray, 0)) == 1
    with pytest.raises(ValueError, match="Radon winner"):
        skew_audit._scales(gray, 4)
