"""Small self-contained checks for observation identity, replay and release isolation."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from document_ocr.hashing import canonical_json_bytes, canonical_json_sha256, sha256_file
from scripts.r37_rebuild import observe as obs


def evidence():
    right = [[11, 0], [20, 0], [20, 7], [11, 7]]
    left = [[0, 0], [10, 0], [10, 7], [0, 7]]
    return {
        "dt_polys": [left, right, right],
        "rec_texts": ["RIGHT", ""],
        "rec_scores": [0.96, 0.0],
        "rec_polys": [right, left],
        "rec_boxes": [[11, 0, 20, 7], [0, 0, 10, 7]],
    }


def put(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return dict(path=rel, sha256=sha256_file(path), size_bytes=len(data))


class TestObservation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        image = self.root / "sample.png"
        Image.new("RGBA", (30, 12), (0, 0, 0, 0)).save(image)
        self.job = obs.Job(image, sha256_file(image), "image", "image", 1, 0, self.root / "out")
        self.config = obs.load_config(obs.CONFIG).raster

    def test_selector_ignores_all_non_candidate_roles(self):
        path = self.root / "manifest.jsonl"
        roles = ["train", "val", "hard", "held", "protected", "other", "dummy", "maritime"]
        rows = [
            dict(cohort=r, path=str(self.job.path), sha256=f"{i:064x}", format="pdf", pages=8)
            for i, r in enumerate(roles)
        ]
        rows.append(dict(cohort="other", format="spreadsheet", sha256="d" * 64, pages=0))
        path.write_bytes(b"".join(canonical_json_bytes(r) + b"\n" for r in rows))
        selected = obs.select([path], ["dummy", "maritime"], {rows[5]["sha256"]}, self.root)
        self.assertEqual(len(selected), 24)
        self.assertEqual([x.cohort for x in selected[::8]], ["maritime", "dummy", "other"])
        self.assertEqual([x.page_index for x in selected[:8]], list(range(8)))
        with self.assertRaisesRegex(ValueError, "ineligible"):
            obs.select([path], obs.ORDER, {rows[1]["sha256"]}, self.root)
        with self.assertRaisesRegex(ValueError, "duplicate source"):
            obs.select([path, path], obs.ORDER, set(), self.root)

    def test_image_order_detection_join_and_replay(self):
        job = self.job
        row, raster = obs.prepare(job, self.config, "run", None, False)
        self.assertIsNone(row)
        with Image.open(job.file("rasters", "png")) as im:
            self.assertEqual(im.getpixel((1, 1)), (255, 255, 255))
        row = obs.commit(job, "run", raster, evidence(), {"mode": "gpu"})
        payload = json.loads(job.file("pages", "json").read_bytes())
        self.assertEqual(row["lines"], 2)
        self.assertEqual(row["nonblank_lines"], 1)
        self.assertEqual([r["detection_index"] for r in payload["result"]["lines"]], [1, 0])
        self.assertEqual(payload["result"]["unrecognized_detection_indices"], [2])
        self.assertEqual(row, obs.verify(job, "run"))
        with self.assertRaisesRegex(ValueError, "provenance"):
            obs.verify(job, "different")
        job.file("rasters", "png").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "provenance"):
            obs.verify(job, "run")

    def test_source_and_ordinal_binding(self):
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            obs.prepare(replace(self.job, sha256="f" * 64), self.config, "run", None, False)
        with self.assertRaisesRegex(ValueError, "frame count"):
            obs.render(replace(self.job, pages=2), self.config)
        raster = obs.render(self.job, self.config)
        obs.commit(self.job, "run", raster, evidence(), {"mode": "gpu"})
        page = self.job.file("pages", "json")
        payload = json.loads(page.read_bytes())
        payload["page_index"] = 1
        page.write_bytes(canonical_json_bytes(payload))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            obs.verify(self.job, "run")

    def test_jpeg_and_multiframe_tiff_are_individually_addressable(self):
        image = self.root / "sample.jpg"
        white = Image.new("RGB", (25, 30), "white")
        white.save(image)
        raster = obs.render(replace(self.job, path=image, sha256=sha256_file(image)), self.config)
        self.assertEqual(raster["display_pixels"], [25, 30])
        image = self.root / "sample.tiff"
        white.save(image, save_all=True, append_images=[Image.new("RGB", white.size, "blue")])
        job = replace(self.job, path=image, sha256=sha256_file(image), pages=2)
        p0 = obs.render(job, self.config)
        p1 = obs.render(replace(job, page_index=1), self.config)
        self.assertNotEqual(p0["raster_sha256"], p1["raster_sha256"])

    def test_archived_driver_identity_and_ocr_contract(self):
        pins = {"code": {str(obs.SCRIPT): sha256_file(obs.SCRIPT)}, "dpi": 200}
        fp = obs.archive_pipeline(self.root, pins)
        obs.verify_pipeline(self.root, fp, pins)
        with self.assertRaisesRegex(ValueError, "different observation contract"):
            obs.verify_pipeline(self.root, fp, {**pins, "dpi": 201})
        (self.root / "pipelines" / fp / "source.py.txt").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "driver archive hash mismatch"):
            obs.verify_pipeline(self.root, fp, pins)

    def test_complete_replay_requires_ordinal_in_manifest(self):
        config = obs.load_config(obs.CONFIG)
        job = self.job
        pins = {"code": {str(obs.SCRIPT): sha256_file(obs.SCRIPT)}}
        fingerprint = obs.archive_pipeline(job.output, pins)
        raster = obs.render(job, self.config)
        row = obs.commit(job, fingerprint, raster, evidence(), {"mode": "gpu"})
        obs.snapshot(job.output, {(job.sha256, 0): row}, [])
        summary = obs.process([job], config, pins, {}, 1, True)
        self.assertEqual(summary["by_pipeline"], {fingerprint: 1})
        self.assertEqual(summary["by_cohort"], {"image": 1})
        obs.snapshot(job.output, {}, [])
        with self.assertRaisesRegex(RuntimeError, "1 pages failed"):
            obs.process([job], config, pins, {}, 1, True)

    def test_legacy_inventory_stays_bound_to_the_exact_engine(self):
        root = self.root / "legacy"
        doc = {"source_sha256": self.job.sha256, "page_count": 1}
        inventory = put(root, "inventory.json", canonical_json_bytes({"documents": [doc]}))
        page = put(root, f"pages/pdf_{self.job.sha256}/000001.json", b"{}")
        identity = {"code": {}, "settings": {"gpu": True}, "runtime": {}, "models": {}}
        legacy = {
            "runtime": {},
            "config": {"paddle": {"gpu": True}},
            "code": {},
            "models": {},
            "inventory_sha256": inventory["sha256"],
        }
        fingerprint = canonical_json_sha256(legacy)
        legacy["pipeline_fingerprint"] = fingerprint
        reference = put(root, "provenance.json", canonical_json_bytes(legacy))
        manifest = {"pipeline_fingerprint": fingerprint, "artifacts": [reference, inventory, page]}
        put(root, "manifest.json", canonical_json_bytes(manifest))
        self.assertEqual(set(obs.index_cache(root, identity)), {(self.job.sha256, 0)})
        with self.assertRaisesRegex(ValueError, "incompatible models"):
            obs.index_cache(root, {**identity, "models": {"recognizer": "wrong"}})
        put(root, "inventory.json", b"{}")
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            obs.index_cache(root, identity)

    def test_cached_native_requires_exact_image_page_and_result(self):
        job = self.job
        raster = obs.render(job, self.config)
        root = self.root / "cache"
        raw = evidence()
        nat = put(root, "native.json", canonical_json_bytes(raw))
        img = put(root, "input.png", job.file("rasters", "png").read_bytes())
        old = dict(
            pipeline_fingerprint="prior",
            source_sha256=job.sha256,
            document_id="pdf_" + job.sha256,
            page_index=0,
            raster=raster,
            result=dict(
                **obs.normalized(raw, raster),
                native_path=nat["path"],
                native_sha256=nat["sha256"],
                coordinate_frame="rendered_page",
                coordinate_image_path=img["path"],
                coordinate_image_sha256=img["sha256"],
            ),
            artifacts=[nat, img],
        )
        page = put(root, "page.json", canonical_json_bytes(old))
        ref = (root, "prior", page, 1)
        self.assertEqual(obs.cached_native(job, ref, raster)[0], raw)
        with self.assertRaisesRegex(ValueError, "identity"):
            obs.cached_native(replace(job, page_index=1), ref, raster)
        with self.assertRaisesRegex(ValueError, "coordinate image"):
            obs.cached_native(job, ref, dict(raster, raster_sha256="wrong"))
        old["result"]["lines"][0]["text"] = "rewritten"
        put(root, "page.json", canonical_json_bytes(old))
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            obs.cached_native(job, ref, raster)
        page = put(root, "page.json", canonical_json_bytes(old))
        with self.assertRaisesRegex(ValueError, "differs from native"):
            obs.cached_native(job, (root, "prior", page, 1), raster)

    def test_gpu_contract_rejects_coordinate_change_and_extra_pages(self):
        raster = obs.render(self.job, self.config)
        obj = {"doc_preprocessor_res": {"output_img": SimpleNamespace(shape=(11, 30, 3))}}
        with patch.object(obs, "ENGINE") as backend:
            backend.engine.predict_iter.return_value = iter([obj])
            with self.assertRaisesRegex(ValueError, "coordinate frame"):
                obs.recognize(self.job, raster, "run", None)
            backend.engine.predict_iter.return_value = iter([obj, obj])
            with self.assertRaisesRegex(ValueError, "too many"):
                obs.recognize(self.job, raster, "run", None)

    def test_verification_rederives_structured_result(self):
        raster = obs.render(self.job, self.config)
        obs.commit(self.job, "run", raster, evidence(), {"mode": "gpu"})
        page = self.job.file("pages", "json")
        payload = json.loads(page.read_bytes())
        payload["result"]["lines"][0]["text"] = "wrong"
        payload.pop("payload_sha256")
        payload["payload_sha256"] = canonical_json_sha256(payload)
        page.write_bytes(canonical_json_bytes(payload))
        with self.assertRaisesRegex(ValueError, "provenance"):
            obs.verify(self.job, "run")
