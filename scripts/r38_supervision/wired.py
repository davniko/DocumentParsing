"""Local RT-DETR wired-cell proposals for independent wall checks.

Feed one persistent detector consecutive groups of four verified, upright,
deskewed BGR images. The final batch is unpadded. Replay the same groups on
resume: changing batch size can move predictions across the score threshold.
Overlaps, duplicates and pages without proposals are valid. No proposal here
establishes a physical border, region or text ownership.
"""

from __future__ import annotations

import os
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np

from document_ocr.hashing import sha256_file
from scripts.r38_supervision.store import check

MODEL = "RT-DETR-L_wired_table_cell_det"
MODEL_DIR = Path.home() / ".paddlex" / "official_models" / MODEL
# Static inference snapshot from the local Step 1 benchmark.
_FILES = {
    "inference.json": "abea237f1e53d3dc3bf7ea1321dfebe78552a6070e567dfc94028b622fd575e8",
    "inference.pdiparams": "357321c2845f0a035e8d118622649685a3cdb89d28b09a64e45a5a3df7a9fedc",
    "inference.yml": "edf6d6180f2b9e3e666c744ee5ded38a72c6ef9056cd193250e3e55ba268acef",
}
_VERSIONS = {
    "paddlepaddle-gpu": "3.3.1",
    "paddlex": "3.7.2",
    "numpy": "2.3.5",
    "opencv-contrib-python": "4.10.0.84",
}
_THRESHOLD = 0.30  # Step 1 panel setting. PaddleX uses a strict greater-than test.
_MAX_CELLS = 300  # Number of queries in the pinned RT-DETR graph.
BATCH_SIZE = 4  # Matched single-page proposal counts on the 24-page deskewed panel.


def provenance():
    """Expected receipt, also available on offline verification hosts."""
    return {
        "model_name": MODEL,
        "model_files_sha256": _FILES.copy(),
        "versions": _VERSIONS.copy(),
        "device": "gpu:0",
        "engine": "paddle_static",
        "threshold": _THRESHOLD,
        "batch_size": BATCH_SIZE,
        "pad_last_batch": False,
        "frame": "deskewed_bgr_xyxy_normalized",
        "proposals_only": True,
    }


def validate_proposals(cells):
    """Check one serialized page, including legitimate zero-proposal results."""
    check(isinstance(cells, list) and len(cells) <= _MAX_CELLS, "Invalid wired proposal list")
    for cell in cells:
        check(
            isinstance(cell, dict) and cell.keys() == {"box_norm", "score"},
            "Invalid wired proposal fields",
        )
        box, score = cell["box_norm"], cell["score"]
        check(
            isinstance(box, list)
            and len(box) == 4
            and all(type(v) is float for v in box)
            and 0 <= box[0] < box[2] <= 1
            and 0 <= box[1] < box[3] <= 1
            and type(score) is float
            and _THRESHOLD < score <= 1,
            "Invalid wired geometry or score",
        )


def _proposals(result, image):
    # The pinned array path returns the very same BGR object, even for empty
    # results. This detects page swaps between equally sized inputs in O(1).
    check(
        isinstance(result, dict)
        and result.keys() == {"input_path", "page_index", "input_img", "boxes"}
        and result["input_path"] is None
        and result["page_index"] is None
        and result["input_img"] is image
        and isinstance(result["boxes"], list),
        "Invalid or misaligned wired result",
    )
    h, w, _ = image.shape
    cells = []
    for item in result["boxes"]:
        check(
            isinstance(item, dict)
            and item.keys() == {"cls_id", "label", "score", "coordinate"}
            and type(item["cls_id"]) is int
            and item["cls_id"] == 0
            and item["label"] == "cell"
            and type(item["score"]) is float,
            "Unexpected wired detector output",
        )
        xy = item["coordinate"]
        # PaddleX emits float32 coordinates plus integer page edges after clipping.
        check(
            isinstance(xy, list)
            and len(xy) == 4
            and all(type(v) in (int, float, np.float32) for v in xy),
            "Invalid wired coordinates",
        )
        box = [float(v) / extent for v, extent in zip(xy, (w, h, w, h), strict=True)]
        cells.append({"box_norm": box, "score": item["score"]})
    validate_proposals(cells)
    return cells


class WiredDetector:
    """One local GPU predictor, called serially from the Paddle worker."""

    def __init__(self):
        for name, digest in _FILES.items():
            path = MODEL_DIR / name
            check(path.is_file() and sha256_file(path) == digest, f"Bad wired model file: {name}")
        for pkg, expected in _VERSIONS.items():
            check(version(pkg) == expected, f"Unexpected wired runtime version for {pkg}")
        # PaddleX reads these flags at import time in the worker.
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        os.environ["PADDLE_PDX_DISABLE_DEVICE_FALLBACK"] = "True"
        paddle = import_module("paddle")
        check(
            paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0,
            "Wired detector requires gpu:0",
        )
        self.provenance = provenance()
        self._model = import_module("paddlex").create_model(
            model_name=MODEL,
            model_dir=str(MODEL_DIR),
            device=self.provenance["device"],
            engine=self.provenance["engine"],
        )

    def predict(self, images: list[np.ndarray]) -> list[list[dict]]:
        """Return ordered pages of {box_norm: [x1, y1, x2, y2], score} in input frames."""
        check(
            isinstance(images, list) and 1 <= len(images) <= BATCH_SIZE,
            "Invalid wired batch size",
        )
        for image in images:
            check(
                isinstance(image, np.ndarray)
                and image.dtype == np.uint8
                and image.ndim == 3
                and image.shape[2] == 3
                and image.size > 0,
                "Expected nonempty uint8 BGR image",
            )
        results = self._model.predict(images, threshold=_THRESHOLD, batch_size=len(images))
        return [_proposals(r, im) for r, im in zip(results, images, strict=True)]
