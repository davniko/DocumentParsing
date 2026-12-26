"""Private-data-free controls for chromatic ghosts, reverse lines and replay."""

import cv2
import numpy as np
import pytest

from scripts.r38_refine import chroma
from scripts.r38_supervision import pixels_lines as lines


def _sample(color, *, vertical=False, paper=(255, 255, 255)):
    image = np.full((120, 500, 3), paper, np.uint8)
    image[60:64] = color
    if vertical:
        image = cv2.transpose(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    return lab, np.zeros(lab.shape[:2], np.uint8)


def _line(scan, center):
    return scan.scan((center - 6, center + 5), (1, 499), mode="edge", centre=center, threshold=0.55)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("bgr", [(128, 0, 0), (0, 0, 128), (0, 128, 0), (0, 255, 255)])
def test_colored_ink_does_not_create_two_more_rules_on_paper(vertical, bgr):
    lab, text = _sample(bgr, vertical=vertical)
    before = lab.copy()
    original = lines.Direction.from_lab(lab, text, 200, vertical)
    untouched = original.contrast.copy()
    alt = chroma.direction(lab, text, 200, vertical)
    assert np.array_equal(before, lab) and np.array_equal(untouched, original.contrast)
    assert not text.any() and not np.shares_memory(alt.contrast, original.contrast)
    assert original.shift == alt.shift == 9
    for side in (-1, 1):
        where = 62 + side * original.shift
        assert _line(original, where)["measured_px"] == where
        assert _line(alt, where)["status"] == "no_supported_rule"
    real = _line(alt, 62)
    assert real == _line(original, 62)
    assert real["measured_px"] == 62 and real["width_px"] == 4


def test_reproduction_in_a_bounded_window_does_not_jump_to_a_neighbor():
    lab, text = _sample((128, 0, 0))
    frozen = lines.Direction.from_lab(lab, text, 200, False)
    alt = chroma.direction(lab, text, 200, False)
    args = ((45, 58), (1, 499))
    options = dict(mode="edge", centre=53, threshold=0.55)
    hit = frozen.scan(*args, **options)
    assert hit["peak_de"] == 40.106 and hit["support_px"] == 470
    assert hit["measured_px"] == 53 and hit["weight"] == "medium"
    assert alt.scan(*args, **options)["status"] == "no_supported_rule"
    # If both locations are searched, the alternative can expose the actual
    # rule. It still cannot say which region owns it.
    assert alt.scan((45, 70), args[1], **options)["measured_px"] == 62


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("dpi", [125, 200, 300])
@pytest.mark.parametrize(
    ("color", "paper"),
    [
        ((0, 0, 0), (255, 255, 255)),  # Black rule on paper
        ((255, 255, 255), (128, 0, 0)),  # Reverse rule on a colored field
        ((245, 210, 205), (210, 245, 210)),  # Two nonwhite colors
    ],
)
def test_no_change_without_a_one_sided_white_run(vertical, dpi, color, paper):
    lab, text = _sample(color, vertical=vertical, paper=paper)
    a = lines.Direction.from_lab(lab, text, dpi, vertical)
    b = chroma.direction(lab, text, dpi, vertical)
    for name in ("contrast", "thin", "opened", "text"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert a.shift == b.shift and a.kernel == b.kernel and _line(a, 62) == _line(b, 62)
    if color == (255, 255, 255):
        assert _line(b, 62)["measured_px"] == 62


def test_matching_remote_white_flank_alone_cannot_erase_a_reverse_stroke():
    # A thin stripe of white on navy, with another white area one offset away.
    lab, _ = _sample((255, 255, 255), paper=(128, 0, 0))
    lab[51:55] = (255, 128, 128)
    old = lines._contrast(lab, 9)
    new = chroma.contrast(lab, 9)
    assert np.all(old[60:64] > 0)
    assert np.array_equal(old[60:64], new[60:64])


@pytest.mark.parametrize("shift", [1, 7, 9, 13])
def test_matches_exact_inclusive_run_oracle_near_both_boundaries(shift):
    rng = np.random.default_rng(128)
    lab = np.full((70, 85, 3), (255, 128, 128), np.uint8)
    paint = rng.random(lab.shape[:2]) < 0.15
    lab[paint] = rng.integers(10, 240, (int(paint.sum()), 3), dtype=np.uint8)
    expected = lines._contrast(lab, shift)
    white = np.all(lab == (255, 128, 128), axis=2)
    for i in range(shift, len(lab) - shift):
        flag = white[i - shift : i + 1].all(axis=0) | white[i : i + shift + 1].all(axis=0)
        expected[i, flag] = 0
    assert np.array_equal(chroma.contrast(lab, shift), expected)


@pytest.mark.parametrize(
    ("shape", "dtype", "shift"),
    [
        ((20, 3), np.uint8, 7),
        ((40, 10, 3), np.float32, 9),
        ((14, 5, 3), np.uint8, 7),
        ((40, 1, 3), np.uint8, 0),
        ((40, 1, 3), np.uint8, True),
        ((60, 0, 3), np.uint8, 3),
    ],
)
def test_invalid_profile_is_never_an_empty_detection(shape, dtype, shift):
    with pytest.raises(ValueError):
        chroma.contrast(np.empty(shape, dtype=dtype), shift)


@pytest.mark.parametrize("event", ["text", "shape", "dpi", "direction"])
def test_invalid_direction_geometry(event):
    lab, text = _sample((0, 0, 0))
    dpi = 200
    vertical = False
    if event == "text":
        text = text.astype(bool)
    elif event == "shape":
        text = text[:3]
    elif event == "dpi":
        dpi = float("nan")
    else:
        vertical = 0
    with pytest.raises(ValueError):
        chroma.direction(lab, text, dpi, vertical)
