"""Non-textual caption and layout observations shared by calibration and selection."""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

# Only singleton roles whose full headings can be observed independently.
# Table headings are assembled across cells, not interchangeable with labels.
CAPTION_ROLES = (
    "shipper",
    "consignee",
    "notify",
    "place_receipt",
    "vessel_voyage",
    "place_delivery",
    "bl_number",
    "num_originals",
    "freight_payable",
)
# These are the settings evaluated in the 27 December family ablation.
NEIGHBORS = 5
MIN_CAPTIONS = 4


def style_code(text: str) -> int:
    """Encode the ten tested style indicators. No words or digit values survive."""
    words = re.findall("[a-z]+", text.lower())
    if not words:
        raise ValueError("A caption must contain words")
    bits = (
        text.isupper(),
        text.strip().endswith(":"),
        bool(re.search(r"^\s*\(?\d+[.) ]", text)),
        any(c in text for c in "()[]"),
        "*" in text,
        len(words) >= 3,
        len(words) >= 6,
        len(words) >= 10,
        "no" in words or "nos" in words,
        bool({"clause", "article", "note", "condition", "conditions"}.intersection(words)),
    )
    return sum(int(bit) << i for i, bit in enumerate(bits))


def layout_features(
    regions: Iterable[tuple[str | None, tuple[float, float, float, float]]],
    index: dict[str, int],
) -> NDArray[np.float64]:
    """Encode capped role multiplicity and centered mean box per role."""
    values = np.zeros((len(index), 5), dtype=np.float64)
    for role, box in regions:
        if role is None or role not in index:
            continue
        x, y, right, bottom = box
        if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
            raise ValueError("Invalid layout box")
        row = values[index[role]]
        row[0] += 1
        row[1] += x - 0.5
        row[2] += y - 0.5
        row[3] += right - 0.5
        row[4] += bottom - 0.5
    values[:, 1:] /= np.maximum(values[:, :1], 1)
    values[:, 0] = np.minimum(values[:, 0], 2) * 0.5
    return values.ravel()
