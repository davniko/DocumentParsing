"""Verify upright side observations without requiring a GPU or private inputs."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from document_ocr.atomic import AtomicConflictError
from document_ocr.hashing import canonical_json_bytes, canonical_json_sha256, sha256_bytes
from scripts import r37_upright as up


def image_bytes(mode="RGB"):
    img = Image.new(mode, (3, 2))
    img.putpixel((0, 0), (255, 0, 0) if mode == "RGB" else 255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def native(job, value):
    box = [[0, 0], [1, 0], [1, 1], [0, 1]]
    return {
        "input_path": str(job.file("rasters", "png")),
        "rec_texts": [value],
        "rec_scores": [0.98],
        "rec_boxes": [[0, 0, 1, 1]],
        "rec_polys": [box],
        "dt_polys": [box],
    }


def predict(job, raster, fingerprint, settings):
    return up.obs.commit(job, fingerprint, raster, native(job, "ABC-12"), {"mode": "gpu"})


class RotationTests(unittest.TestCase):
    def test_exact_pixel_permutation(self):
        data = image_bytes()
        for angle, red in [(90, (1, 0)), (270, (0, 2))]:
            png, raster = up.turn(data, angle)
            self.assertEqual(raster["input_raster_sha256"], sha256_bytes(data))
            self.assertEqual(raster["raster_sha256"], sha256_bytes(png))
            with Image.open(io.BytesIO(png)) as image:
                self.assertEqual(image.size, (2, 3))
                self.assertEqual(image.getpixel(red), (255, 0, 0))
            original, _ = up.turn(png, 360 - angle)
            self.assertEqual(data, original)

    def test_no_guessing_or_implicit_conversion(self):
        with self.assertRaisesRegex(ValueError, "quarter turn"):
            up.turn(image_bytes(), 180)
        with self.assertRaisesRegex(ValueError, "RGB"):
            up.turn(image_bytes("L"), 90)
        with self.assertRaisesRegex(ValueError, "empty OCR"):
            up.measurements({"lines": [{"text": " "}]})


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data = image_bytes()
        source = root / "original.png"
        source.write_bytes(data)
        digest = sha256_bytes(data)
        self.parent = up.obs.Job(source, digest, "image", "image", 1, 0, root / "obs")
        self.output = root / "upright"
        self.raster = self.parent.file("rasters", "png")
        self.raster.parent.mkdir(parents=True)
        self.raster.write_bytes(data)
        pins = {"code": {str(up.obs.SCRIPT): up.sha256_file(up.obs.SCRIPT)}}
        fingerprint = up.obs.archive_pipeline(self.parent.output, pins)
        self.row = up.obs.commit(
            self.parent,
            fingerprint,
            {"raster_width_px": 3, "raster_height_px": 2, "raster_sha256": digest},
            native(self.parent, "A"),
            {"mode": "gpu"},
        )
        self.index = self.parent.output / "manifest.jsonl"
        self.index.write_bytes(canonical_json_bytes(self.row) + b"\n")
        self.enterContext(
            patch.multiple(
                up,
                OUT=self.output,
                PARENT_INDEX=up.sha256_file(self.index),
                PARENT_PIPELINE=fingerprint,
                CLOCKWISE={digest: 90},
            )
        )
        self.enterContext(patch.object(up.obs, "OUT", self.parent.output))
        self.enterContext(patch.object(up.obs, "provenance", return_value=pins))
        self.enterContext(
            patch.object(up.obs, "load_config", return_value=SimpleNamespace(paddle=object()))
        )
        self.recognize = self.enterContext(patch.object(up.obs, "recognize", side_effect=predict))

    def test_replay_preserves_parent_and_checks_hashes(self):
        original_page = self.parent.file("pages", "json").read_bytes()
        (row,) = up.run(False)
        self.assertEqual([row], up.run(True))
        self.assertEqual([row], up.run(False))
        self.recognize.assert_called_once()
        self.assertEqual(self.raster.read_bytes(), image_bytes())
        self.assertEqual(self.parent.file("pages", "json").read_bytes(), original_page)
        self.assertEqual(row["sha256"], self.parent.sha256)
        self.assertEqual(row["page_index"], 0)
        self.assertEqual(row["clockwise_degrees"], 90)
        self.assertEqual(row["parent_page_sha256"], sha256_bytes(original_page))
        self.assertEqual(row["input_raster_sha256"], up.sha256_file(self.raster))
        self.assertEqual(row["raster_sha256"], up.sha256_file(Path(row["raster_path"])))
        page = json.loads(Path(row["path"]).read_bytes())
        self.assertEqual(row["result_sha256"], canonical_json_sha256(page["result"]))
        self.assertEqual(row["page_sha256"], up.sha256_file(Path(row["path"])))
        self.assertEqual(row["before"]["alphanumeric_chars"], 1)
        self.assertEqual(row["after"]["alphanumeric_chars"], 5)
        self.assertEqual((row["after"]["width"], row["after"]["height"]), (2, 3))

    def test_parent_tampering_and_model_drift(self):
        with (
            patch.object(up.obs, "provenance", return_value={"different": True}),
            self.assertRaisesRegex(ValueError, "pipeline differs"),
        ):
            up.run(False)
        self.raster.write_bytes(b"other pixels")
        with self.assertRaisesRegex(ValueError, "provenance"):
            up.run(False)
        self.index.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "inventory"):
            up.run(False)
        self.assertFalse(self.output.exists())
        self.recognize.assert_not_called()

    def test_ordinal_and_duplicate_selection(self):
        for rows in ([], [self.row, self.row], [dict(self.row, page_index=1)]):
            self.index.write_bytes(b"".join(canonical_json_bytes(r) + b"\n" for r in rows))
            with (
                patch.object(up, "PARENT_INDEX", up.sha256_file(self.index)),
                self.assertRaisesRegex(ValueError, "incomplete|duplicate|inconsistent"),
            ):
                up.run(False)
        self.recognize.assert_not_called()

    def test_sidecar_and_pixel_tampering_are_never_repaired(self):
        (row,) = up.run(False)
        index = self.output / "manifest.jsonl"
        index.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "upright replay"):
            up.run(True)
        with self.assertRaises(AtomicConflictError):
            up.run(False)
        Path(row["raster_path"]).write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "upright replay"):
            up.run(True)
        self.recognize.assert_called_once()

    def test_rehashed_wrong_frame_is_rejected(self):
        (row,) = up.run(False)
        file = Path(row["path"])
        payload = json.loads(file.read_bytes())
        del payload["payload_sha256"]
        payload["raster"]["clockwise_degrees"] = 270
        payload["payload_sha256"] = canonical_json_sha256(payload)
        file.write_bytes(canonical_json_bytes(payload))
        with self.assertRaisesRegex(ValueError, "coordinate frame"):
            up.run(True)
