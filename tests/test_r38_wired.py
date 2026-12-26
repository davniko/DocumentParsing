"""Test the wired-cell boundary without importing Paddle or reading private pages."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.r38_supervision import wired


def cell(**changes):
    return {
        "cls_id": 0,
        "label": "cell",
        "score": 0.81,
        "coordinate": [0, np.float32(0.5), 4, np.float32(1.5)],
        **changes,
    }


def page(image, *boxes):
    return dict(input_img=image, input_path=None, page_index=None, boxes=list(boxes))


class WiredBatchTests(unittest.TestCase):
    def setUp(self):
        self.detector = wired.WiredDetector.__new__(wired.WiredDetector)
        self.model = self.detector._model = Mock()
        self.a = np.zeros((2, 4, 3), dtype=np.uint8)
        self.b = np.ones((4, 8, 3), dtype=np.uint8)

    def test_per_page_frames_native_order_and_unpadded_tail(self):
        images = [self.a, self.b, self.a.copy()]
        self.model.predict.return_value = iter(
            [
                page(self.a, cell(), cell(score=0.99), cell()),
                page(self.b, cell()),
                page(images[-1]),
            ]
        )
        result = self.detector.predict(images)
        self.model.predict.assert_called_once_with(images, threshold=0.30, batch_size=3)
        first = {"box_norm": [0.0, 0.25, 1.0, 0.75], "score": 0.81}
        self.assertEqual(
            json.loads(json.dumps(result, allow_nan=False)),
            [
                [first, {**first, "score": 0.99}, first],
                [{"box_norm": [0.0, 0.125, 0.5, 0.375], "score": 0.81}],
                [],
            ],
        )

    def test_preflight_inputs_before_inference(self):
        for bad in (
            [],
            self.a,
            [self.a] * 5,
            [self.a, "url"],
            [self.a[:, :, 0]],
            [self.a[:, :, :2]],
            [self.a[:0]],
            [self.a.astype(np.float32)],
        ):
            with self.subTest(), self.assertRaises(ValueError):
                self.detector.predict(bad)
        self.model.predict.assert_not_called()

    def test_no_dropped_added_or_swapped_pages(self):
        same_shape = self.a.copy()
        one, two = page(self.a), page(same_shape)
        for batch in ([one], [one, two, one], [two, one]):
            self.model.predict.return_value = iter(batch)
            with self.subTest(), self.assertRaises(ValueError):
                self.detector.predict([self.a, same_shape])

    def test_invalid_native_results_fail_even_with_valid_neighbours(self):
        good = page(self.a, cell())
        for bad in (
            {**good, "error": "failed"},
            {**good, "page_index": 0},
            {**good, "input_path": "different input"},
            {**good, "boxes": None},
            {},
            page(self.a, {}),
            page(self.a, cell(cls_id=False)),
            page(self.a, cell(cls_id=1)),
            page(self.a, cell(label="table")),
            page(self.a, cell(score=True)),
            page(self.a, cell(score=0.3)),
            page(self.a, cell(coordinate=[1, 2, 3])),
            page(self.a, cell(coordinate=[True, 0, 2, 2])),
            page(self.a, cell(coordinate=[0, 0, 4.1, 2])),
            page(self.a, cell(coordinate=[0, "0", 1, 2])),
        ):
            self.model.predict.return_value = [page(self.b), bad]
            with self.subTest(), self.assertRaises(ValueError):
                self.detector.predict([self.b, self.a])

    def test_receipt_replay_rejects_nonfinite_or_malformed_values(self):
        valid = {"box_norm": [0.0, 0.0, 1.0, 1.0], "score": 1.0}
        wired.validate_proposals([])
        wired.validate_proposals([valid] * 300)
        for bad in (
            None,
            [valid] * 301,
            [{"box_norm": valid["box_norm"]}],
            [{**valid, "accepted": True}],
            *(
                [{**valid, "score": value}]
                for value in (0.0, 0.30, 1.01, float("nan"), float("inf"), True, "0.91")
            ),
            *(
                [{**valid, "box_norm": box}]
                for box in (
                    [0.0, 0.0, 1.0],
                    [-0.1, 0.0, 1.0, 1.0],
                    [0.0, 0.1, 1.0, 0.1],
                    [0.8, 0.0, 0.3, 0.5],
                    [0.0, float("nan"), 1.0, 1.0],
                    [0.0, 0.0, 1.0, float("inf")],
                )
            ),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                wired.validate_proposals(bad)


class WiredLoadTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(wired, "MODEL_DIR", root))
        for name in wired.provenance()["model_files_sha256"]:
            (root / name).write_bytes(b"test")
        self.digest = self.enterContext(
            patch.object(
                wired,
                "sha256_file",
                side_effect=lambda p: wired.provenance()["model_files_sha256"][p.name],
            )
        )
        self.version = self.enterContext(
            patch.object(wired, "version", side_effect=wired.provenance()["versions"].__getitem__)
        )
        self.paddle = Mock()
        self.paddle.is_compiled_with_cuda.return_value = True
        self.paddle.device.cuda.device_count.return_value = 1
        self.pdx = Mock()
        modules = {"paddle": self.paddle, "paddlex": self.pdx}
        self.loader = self.enterContext(
            patch.object(wired, "import_module", side_effect=modules.__getitem__)
        )

    def test_pinned_gpu_with_explicit_local_path(self):
        detector = wired.WiredDetector()
        self.assertEqual(detector.provenance, wired.provenance())
        self.assertIs(detector.provenance["proposals_only"], True)
        self.assertEqual(detector.provenance["batch_size"], 4)
        self.assertEqual(os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"], "True")
        self.assertEqual(os.environ["PADDLE_PDX_DISABLE_DEVICE_FALLBACK"], "True")
        self.pdx.create_model.assert_called_once_with(
            model_name="RT-DETR-L_wired_table_cell_det",
            model_dir=str(wired.MODEL_DIR),
            device="gpu:0",
            engine="paddle_static",
        )

    def test_changed_files_or_runtime_fail_before_paddle_import(self):
        self.version.side_effect = lambda _: "changed"
        with self.assertRaisesRegex(ValueError, "version"):
            wired.WiredDetector()
        self.digest.side_effect = lambda _: "changed"
        with self.assertRaisesRegex(ValueError, "model file"):
            wired.WiredDetector()
        (wired.MODEL_DIR / "inference.json").unlink()
        with self.assertRaisesRegex(ValueError, "model file"):
            wired.WiredDetector()
        self.loader.assert_not_called()

    def test_unavailable_gpu_is_fatal(self):
        self.paddle.device.cuda.device_count.return_value = 0
        with self.assertRaisesRegex(ValueError, "gpu:0"):
            wired.WiredDetector()
        self.pdx.create_model.assert_not_called()
