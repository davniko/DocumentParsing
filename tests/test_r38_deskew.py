"""Synthetic, locally generated pages exercise R38 geometry without the private corpus."""

import json
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="R38 deskew requires the Paddle OCR environment")

from scripts.r38_supervision import deskew  # noqa: E402


def _ruled(angle: float, bow: float = 0) -> np.ndarray:
    page = np.full((980, 760, 3), (250, 243, 210), dtype=np.uint8)
    x = np.arange(50, 710)
    slope = (x - 380) * math.tan(math.radians(angle))
    curvature = bow * (1 - ((x - 380) / 330) ** 2)
    for y in range(90, 900, 80):
        points = np.column_stack((x, y + np.rint(slope + curvature))).astype(np.int32)
        cv2.polylines(page, [points], False, (28, 40, 52), 3)
    return page


def _text(angle: float) -> np.ndarray:
    page = np.full((900, 650, 3), 255, dtype=np.uint8)
    for i in range(22):
        cv2.putText(
            page,
            f"Goods {i * 7} / BOXES",
            (80, 80 + i * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
    rotation = cv2.getRotationMatrix2D((325, 450), -angle, 1)
    return cv2.warpAffine(page, rotation, (650, 900), borderValue=(255, 255, 255))


@pytest.mark.parametrize("angle", [-2.4, 2.4])
def test_tilt_sign_replay_and_zero_crop(angle: float) -> None:
    image = _ruled(angle)
    h, w = image.shape[:2]
    original = image.copy()
    result = deskew.analyze(image)
    assert result == deskew.analyze(image)
    assert result["skew_source"] == "lsd"
    assert result["lsd_deg"] == pytest.approx(angle, abs=0.1)
    assert result["radon_deg"] == pytest.approx(angle, abs=0.1)
    assert result["deskew_applied"] is True
    assert result["deskew_fill_bgr"] == [250, 243, 210]
    assert abs(result["post_deskew_residual_deg"]) < 0.1
    assert result["review_reasons"] == []

    record = json.loads(json.dumps(result, allow_nan=False))
    rectified = deskew.rectify(image, record)
    assert np.array_equal(image, original)
    assert np.array_equal(rectified, deskew.rectify(image, result))
    assert rectified[0, 0].tolist() == result["deskew_fill_bgr"]
    assert list(rectified.shape[1::-1]) == result["deskew_wh"]
    # Check every corner (including raw page edges) in both directions.
    points = np.array([(x, y) for x in (0, 3, w - 3, w) for y in (0, 4, h - 4, h)])
    forward = np.asarray(record["deskew_M_fwd"])
    inverse = np.asarray(record["deskew_M_inv"])
    transformed = points @ forward[:, :2].T + forward[:, 2]
    assert np.all(transformed >= 0)
    assert np.all(transformed <= record["deskew_wh"])
    restored = transformed @ inverse[:, :2].T + inverse[:, 2]
    np.testing.assert_allclose(restored, points, atol=1e-10, rtol=0)


def test_flat_rules_distinguish_zero_bow_from_absent_measurement() -> None:
    image = _ruled(0)
    record = deskew.analyze(image)
    assert (record["width_raw"], record["height_raw"]) == (760, 980)
    assert record["aspect_ratio"] == 760 / 980
    assert record["bow_rule_count"] == 11
    assert record["bow_curvature_norm"] == 0
    assert record["deskew_applied"] is False
    assert record["deskew_M_fwd"] == record["deskew_M_inv"] == [[1, 0, 0], [0, 1, 0]]
    assert np.array_equal(deskew.rectify(image, record), image)
    assert record["review_reasons"] == []


def test_borderless_text_can_be_measured_without_rule_evidence() -> None:
    record = deskew.analyze(_text(1.7))
    assert record["lsd_deg"] is None
    assert record["signal_disagree_deg"] is None
    assert record["skew_source"] == "radon"
    assert record["radon_deg"] == pytest.approx(1.7, abs=0.3)
    assert abs(record["post_deskew_residual_deg"]) < 0.25
    assert record["bow_rule_count"] == 0
    assert record["bow_curvature_norm"] is None
    assert record["review_reasons"] == []


@pytest.mark.parametrize("case", ["blank", "dot", "noise"])
def test_unsupported_skew_is_never_an_arbitrary_search_angle(case: str) -> None:
    gray = np.full((1200, 900), 235, dtype=np.uint8)
    if case == "dot":
        cv2.circle(gray, (568, 268), 3, 0, -1)
    elif case == "noise":
        gray = np.random.default_rng(42).integers(0, 256, gray.shape, dtype=np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    record = deskew.analyze(image)
    assert record["optical_skew_deg"] is None
    assert record["radon_deg"] is None
    assert record["radon_status"] == ("no_ink" if case == "blank" else "weak_peak")
    assert record["post_deskew_residual_deg"] is None
    assert record["review_reasons"] == ["skew_unresolved"]
    assert np.array_equal(deskew.rectify(image, record), image)
    json.dumps(record, allow_nan=False)


def test_review_signals_are_independent() -> None:
    curved = deskew.analyze(_ruled(0, bow=10))
    assert curved["bow_curvature_norm"] > 0.005
    assert "bow_curvature" in curved["review_reasons"]
    # Printed rules and the data entered into them have different orientations.
    mixed = _text(2.4)
    for x in range(300, 600, 18):
        cv2.line(mixed, (x, 40), (x, 850), (21, 21, 21), 2)
    conflict = deskew.analyze(mixed)
    assert conflict["signal_disagree_deg"] > 2
    assert "skew_signal_disagreement" in conflict["review_reasons"]
    clipped = deskew.analyze(_ruled(-5.5))
    assert clipped["radon_deg"] == -5
    assert "skew_search_limit" in clipped["review_reasons"]


@pytest.mark.parametrize("shape", [(0, 100, 3), (10, 10), (200, 1, 3), (20, 20, 4)])
def test_invalid_raster_shape_rejected(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        deskew.analyze(np.zeros(shape, np.uint8))


def test_replay_rejects_bad_rasters_and_invalid_transforms() -> None:
    image = _ruled(1.3)
    record = deskew.analyze(image)
    with pytest.raises(ValueError, match="uint8"):
        deskew.analyze(image.astype(np.float32))
    with pytest.raises(ValueError, match="dimensions"):
        deskew.rectify(image[1:], record)
    for key, bad in [
        ("deskew_M_inv", [[0, 0, 0], [0, 0, 0]]),
        ("deskew_M_fwd", [[1, 0, 0], [0, 1, 0]]),
        ("deskew_wh", [40, 80]),
        ("deskew_applied", False),
        ("deskew_fill_bgr", None),
        ("optical_skew_deg", math.nan),
    ]:
        with pytest.raises(ValueError, match="skew"):
            deskew.rectify(image, {**record, key: bad})
