"""Private-data-free checks for original-index selection and upright evidence."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from document_ocr.hashing import canonical_json_bytes, canonical_json_sha256, sha256_bytes
from scripts import r37_quality_ocr as quality

SHA = "a" * 64
STAGED = "b" * 64


def png():
    image = Image.new("RGB", (4, 3), "white")
    image.putpixel((0, 0), (0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def native(path):
    box = [[0, 0], [1, 0], [1, 1], [0, 1]]
    return dict(
        input_path=str(path),
        dt_polys=[box],
        rec_polys=[box],
        rec_boxes=[[0, 0, 1, 1]],
        rec_texts=["TEST"],
        rec_scores=[0.99],
    )


class HistoricalPlanTests(unittest.TestCase):
    def setUp(self):
        self.doc = dict(sha256=SHA, cohort="train", pages=6, format="pdf", path="sample.pdf")
        self.bill = dict(
            sha256=SHA,
            split="train",
            observations_by_page=[
                dict(
                    original_index=i,
                    raster_sha256=str(i),
                    nonblank=0 if i == 3 else 3,
                    **({} if i in (0, 4) else {"native": f"native/{i}"}),
                )
                for i in range(5)
            ],
            page_links=[
                dict(original_index=0, attached_ocr_index=0, compiled_index=0),
                dict(original_index=2, attached_ocr_index=1, compiled_index=1),
            ],
        )
        self.parser = dict(cohort="train", pdfium={"pages": 6}, reasons=["pypdf_count_conflict"])
        self.review = dict(
            split="train",
            wrong_ocr_joins=[2],
            changed_pixels=[0],
            changed_png=[0, 4],
            parser_holds=self.parser["reasons"],
        )
        self.refs = {
            (SHA, i): dict(raster_sha256="other" if i in (0, 4) else str(i))
            for i in range(self.doc["pages"])
        }

    def work(self):
        return dict(
            quality.historical_plan(self.bill, self.doc, self.review, self.parser, self.refs)
        )

    def test_compacted_indices_never_substitute_ocr(self):
        work = self.work()
        self.assertEqual(len(work), 6)
        job, prior, reasons, link = work[SHA, 2]
        self.assertEqual(
            (job.page_index, prior["original_index"], link["attached_ocr_index"]), (2, 2, 1)
        )
        self.assertEqual(reasons, [])
        self.assertIsNone(work[SHA, 1][-1])
        self.assertEqual(work[SHA, 0][2], ["changed_pixels", "missing_native"])
        self.assertEqual(work[SHA, 3][2], ["empty_receipt"])
        self.assertEqual(work[SHA, 4][2], ["png_only", "missing_native"])
        self.assertEqual(work[SHA, 5][2], ["missing_receipt"])

    def test_reject_drift_and_duplicate_evidence(self):
        self.review["wrong_ocr_joins"] = []
        with self.assertRaisesRegex(ValueError, "review drift"):
            self.work()
        self.review["wrong_ocr_joins"] = [2]
        self.bill["observations_by_page"].append(self.bill["observations_by_page"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.work()

    def test_reject_wrong_split_or_renderer(self):
        self.doc["cohort"] = "protected"
        with self.assertRaisesRegex(ValueError, "split"):
            self.work()
        self.doc["cohort"] = "train"
        self.parser["pdfium"]["pages"] = 5
        with self.assertRaisesRegex(ValueError, "pages"):
            self.work()

    def test_exclusion_set_must_be_contained(self):
        with (
            patch.object(quality, "records", return_value=[]),
            self.assertRaisesRegex(ValueError, "exclusion"),
        ):
            quality.plan([])

    def test_expansion_continuation_allowed_but_excluded_source_never_selected(self):
        excluded = [dict(sha256=f"{i:064x}") for i in range(50)]
        extension = dict(self.doc, sha256=STAGED, cohort="maritime", pages=2)
        observation = dict(extension, source_path=extension["path"], page_index=1)
        rows = {
            "local/manifest.jsonl": [self.doc, extension],
            "baseline/manifest.jsonl": [self.bill, *excluded],
            "scope_audit/decisions.jsonl": excluded,
            "local/reference.jsonl": [
                dict(r, sha256=s, page_index=i) for (s, i), r in self.refs.items()
            ],
            "parser/manifest.jsonl": [dict(self.parser, sha256=SHA)],
            quality.REVIEW: [dict(self.review, sha256=SHA)],
            quality.OBSERVATIONS: [observation],
            "resolution/refinement.jsonl": [dict(sha256=STAGED, indices=[1])],
        }

        def records(path):
            return rows.get(str(path.relative_to(quality.ROOT)), [])

        turn = dict(sha256=STAGED, page_index=1, clockwise_degrees=90)
        with patch.object(quality, "records", side_effect=records):
            pages, bills, refs, parser, turns = quality.plan([turn])
            self.assertEqual(list(bills), [SHA])
            self.assertEqual(pages.keys(), {*self.refs, (STAGED, 1)})
            self.assertEqual(refs[STAGED, 1], observation)
            self.assertEqual(turns, {(STAGED, 1): 90})
            self.assertEqual(parser[SHA]["reasons"], self.review["parser_holds"])
            with self.assertRaisesRegex(ValueError, "ineligible"):
                quality.plan([dict(turn, sha256=excluded[0]["sha256"])])
            with self.assertRaisesRegex(ValueError, "ineligible"):
                quality.plan([dict(turn, page_index=0)])

    def test_extra_rotation_requires_reviewed_ordinal(self):
        eligible = {(SHA, 0)}
        row = dict(sha256=SHA, page_index=0, clockwise_degrees=180)
        with patch.object(quality, "records", return_value=[]):
            self.assertEqual(quality.review_turns([row], eligible), {(SHA, 0): 180})
            for bad in [
                dict(row, page_index=1),
                dict(row, page_index=False),
                dict(row, clockwise_degrees=0),
                dict(row, clockwise_degrees=90.0),
                dict(row, sha256=STAGED),
                dict(row, other=True),
            ]:
                with self.assertRaises(ValueError):
                    quality.review_turns([bad], eligible)
            with self.assertRaisesRegex(ValueError, "duplicate turn"):
                quality.review_turns([row, row], eligible)
        self.assertEqual(quality.merge_rotations([row], [row]), [row])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            quality.merge_rotations([row], [dict(row, clockwise_degrees=270)])


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.job = quality.obs.Job(root / "source.pdf", SHA, "train", "pdf", 6, 2, root)
        self.zpath = root / "pages-train.zip"
        self.bill = dict(staged_sha256=STAGED)
        self.reference = dict(width=4, height=3, raster_sha256=sha256_bytes(png()))
        self.prior = dict(
            original_index=2,
            nonblank=1,
            receipt="sample/pages/pdf/000003.json",
            native="sample/native/page.json",
            raster_sha256=self.reference["raster_sha256"],
        )
        self.native = native("sample/raster.png")
        result = quality.obs.normalize_result(self.native, 4, 3)
        self.page = dict(
            page_index=2,
            document_id=f"pdf_{STAGED}",
            source_sha256=STAGED,
            pipeline_fingerprint="old",
            raster=self.reference,
            result=dict(
                result,
                coordinate_frame="rendered_page",
                native_path="native/page.json",
                native_sha256=canonical_json_sha256(self.native),
                coordinate_image_path="raster.png",
                coordinate_image_sha256=self.reference["raster_sha256"],
            ),
        )

    def read(self, corrupt=False):
        members = {}
        with ZipFile(self.zpath, "w") as z:
            for path, item in (
                (self.prior["receipt"], self.page),
                (self.prior["native"], self.native),
            ):
                z.writestr(path, canonical_json_bytes(item))
                members[path] = dict(sha256=canonical_json_sha256(item), location=self.zpath.name)
        if corrupt:
            members[self.prior["native"]]["sha256"] = "corrupt"
        with ZipFile(self.zpath) as z:
            return quality.archived(self.job, self.bill, self.prior, self.reference, z, members)

    def test_clipped_source_reuse_requires_exact_ordinal_and_render(self):
        out = self.read()
        self.assertEqual(out["sha256"], SHA)
        self.assertEqual(out["staged_sha256"], STAGED)
        self.assertEqual(out["page_sha256"], canonical_json_sha256(self.page))
        self.assertEqual(out["result_sha256"], canonical_json_sha256(self.page["result"]))
        self.page["page_index"] = 1
        with self.assertRaisesRegex(ValueError, "ordinal"):
            self.read()
        self.page["page_index"] = 2
        self.reference["raster_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "raster"):
            self.read()

    def test_member_digest_and_text_corruption(self):
        with self.assertRaisesRegex(ValueError, "archive member"):
            self.read(corrupt=True)
        self.page["result"]["lines"][0]["text"] = "wrong"
        with self.assertRaisesRegex(ValueError, "native mismatch"):
            self.read()


class UprightTests(unittest.TestCase):
    def test_clockwise_pixel_mapping(self):
        for angle, corner in [(90, (2, 0)), (180, (3, 2)), (270, (0, 3))]:
            data, receipt = quality.transpose(png(), angle)
            self.assertEqual(receipt["raster_sha256"], sha256_bytes(data))
            with Image.open(io.BytesIO(data)) as im:
                self.assertEqual(im.getpixel(corner), (0, 0, 0))
            self.assertEqual(quality.transpose(data, 360 - angle)[0], png())
        with self.assertRaisesRegex(ValueError, "rotation"):
            quality.transpose(png(), -90)

    def test_parent_and_replay_digests(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(quality, "OUT", Path(tmp)):
            root = Path(tmp)
            parent = root / "original.png"
            parent.write_bytes(png())
            job = quality.obs.Job(parent, SHA, "train", "pdf", 6, 2, root)
            prior = dict(
                raster_path=str(parent), raster_sha256=sha256_bytes(png()), page_sha256=SHA
            )

            def capture(target, raster, fp, _settings):
                return quality.obs.commit(
                    target, fp, raster, native(target.file("rasters", "png")), {"mode": "gpu"}
                )

            with patch.object(quality.obs, "recognize", side_effect=capture) as recog:
                record = quality.upright(job, prior, 90, "profile", None, False)
                self.assertEqual(quality.upright(job, prior, 90, "profile", None, True), record)
                recog.assert_called_once()
            self.assertEqual(record["parent"], prior)
            self.assertEqual(record["input_raster_sha256"], prior["raster_sha256"])
            self.assertEqual(record["page_index"], 2)
            self.assertEqual(record["width"], 3)
            payload = json.loads(Path(record["path"]).read_bytes())
            self.assertEqual(record["native_sha256"], canonical_json_sha256(payload["native"]))
            with self.assertRaisesRegex(ValueError, "parent mismatch"):
                quality.upright(job, dict(prior, raster_sha256="bad"), 90, "profile", None, True)
            Path(record["raster_path"]).write_bytes(png())
            with self.assertRaisesRegex(ValueError, "provenance"):
                quality.upright(job, prior, 90, "profile", None, True)
            self.assertEqual(parent.read_bytes(), png())
