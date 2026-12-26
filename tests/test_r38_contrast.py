"""Directional contrast should be independent of CPU dispatch and worker count."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("cv2")
from scripts.r38_supervision.pixels_lines import _contrast


def test_repeated_peak_rounding_boundary():
    # A neutral rule on white paper from the release digest regression.
    lab = np.full((1255, 1717, 3), [255, 128, 128], dtype=np.uint8)
    lab[750:752, :, 0] = 16

    def measure(_):
        row = _contrast(lab, 9)
        assert np.count_nonzero(row) == 2 * 1717
        # The calibrated reader converts L* with a float32 scale factor.
        assert np.all(row[750:752] == np.float32(239) * np.float32(100.0 / 255.0))
        return round(float(np.median(row[750, 586:965])), 3)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert set(pool.map(measure, range(16))) == {93.725}


@pytest.mark.parametrize(
    "rows,cols,shift", [(23, 11, 9), (20, 123, 7), (33, 81, 3), (13, 1000, 7), (401, 3201, 12)]
)
def test_chunked_norm_and_keep_condition_against_exact_arithmetic(rows, cols, shift):
    lab = np.random.default_rng(42).integers(0, 256, (rows, cols, 3), dtype=np.uint8)
    image = lab.astype(np.float64)
    expected = np.zeros((rows, cols))
    delta = (image[: -2 * shift] + image[2 * shift :]) * 0.5 - image[shift:-shift]
    delta[..., 0] = np.maximum(delta[..., 0], 0) * (100 / 255)
    contrast = np.linalg.norm(delta, axis=-1)
    peak = (
        np.maximum(image[: -2 * shift, :, 0], image[2 * shift :, :, 0]) - image[shift:-shift, :, 0]
    )
    accepted = (contrast > 14) | ((peak >= 12) & (delta[..., 0] > 2.5))
    expected[shift:-shift] = np.where(accepted, contrast, 0)
    actual = _contrast(lab, shift)
    assert np.array_equal(expected > 0, actual > 0)
    np.testing.assert_allclose(actual, expected, rtol=2e-7)
