"""Native paint must survive forms, crops, page rotation and optical correction."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdf
import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, RectangleObject

from scripts.r38_supervision import store, vectors
from scripts.r38_supervision.vectors_native import display_frame, observe_pdf, point


def _document(rotation=0, content=None):
    writer = PdfWriter()
    page = writer.add_blank_page(450, 650)
    page.cropbox = RectangleObject([30, 50, 430, 550])
    page.rotate(rotation)
    name = NameObject
    font = DictionaryObject(
        {
            name("/Type"): name("/Font"),
            name("/Subtype"): name("/Type1"),
            name("/BaseFont"): name("/Helvetica"),
        }
    )
    form = DecodedStreamObject()
    form.update(
        {
            name("/Type"): name("/XObject"),
            name("/Subtype"): name("/Form"),
            name("/BBox"): RectangleObject([0, 0, 180, 120]),
            name("/Resources"): DictionaryObject(
                {name("/Font"): DictionaryObject({name("/F1"): writer._add_object(font)})}
            ),
        }
    )
    if content is None:
        content = (
            b"q 2 0 0 3 2 4 cm 1 4 25 18 re W n 0.4 w [2 6] 4 d "
            b"1 5 m 51 5 l S 0 1 0 rg 10 10 6 6 re f "
            b"0 0 1 rg BT /F1 6 Tf 1 0 0 1 5 10 Tm (ABC) Tj ET Q"
        )
    form.set_data(content)
    page[name("/Resources")] = DictionaryObject(
        {name("/XObject"): DictionaryObject({name("/X1"): writer._add_object(form)})}
    )
    outer = DecodedStreamObject()
    outer.set_data(b"q 2 0 0 4 40 55 cm /X1 Do Q")
    page[name("/Contents")] = writer._add_object(outer)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("correction", [0, 90, 180, 270])
def test_pdf_crop_and_upright_coordinates_match_actual_pixels(rotation, correction):
    doc = pdf.PdfDocument(_document(rotation))
    page = doc[0]
    bitmap = page.render(scale=2)
    try:
        # Selection corrects the already displayed raster by a quarter turn.
        raster = np.rot90(np.array(bitmap.to_pil().convert("RGB")), -correction // 90)
        h, w, _ = raster.shape
        data = observe_pdf(page, w, h, correction)
        assert data["frame"]["pdf_rotate_meta"] == rotation
        assert data["frame"]["display_box"] == (30, 50, 430, 550)
        (fill,) = vectors.iter_fills(data)
        assert fill["rgba"] == [0, 255, 0, 255]
        yy, xx = np.where(np.all(raster == [0, 255, 0], axis=2))
        xy = np.array(fill["quad"])
        assert xy.min(0) == pytest.approx((xx.min(), yy.min()), abs=1)
        assert xy.max(0) == pytest.approx((xx.max() + 1, yy.max() + 1), abs=1)
        assert point(data["frame"]["raster_to_pdf"], *xy[0]) == pytest.approx((84, 191))
        stroke, stripe = vectors.iter_rules(data)
        assert stroke["clipped"] is True and stroke["dashed"] is True
        assert stroke["object_id"] == (0, 0)
        assert stroke["width_pt"] == pytest.approx(4.8)
        assert stroke["width_px"] == pytest.approx(9.6)
        assert stripe["width_pt"] == pytest.approx(24)
        assert stripe["width_px"] == pytest.approx(48)
        assert point(data["frame"]["raster_to_pdf"], *stroke["p1"]) == pytest.approx((48, 131))
        assert point(data["frame"]["raster_to_pdf"], *stroke["p2"]) == pytest.approx((248, 131))
        form, path, _, text = data["objects"]
        assert form["children"] == 3
        assert path["ctm"] == (4, 0, 0, 12, 44, 71)
        assert path["dash_array"] == [2, 6] and path["dash_phase"] == 4
        assert path["clips_parent"][0][0] == ("M", 4, 16, False)
        assert text["font_size"] == 6 and text["text"] == "ABC"
        assert data["fonts"][text["font_index"]]["base"] == "Helvetica"
        assert text["ctm"] == (4, 0, 0, 12, 64, 191)
        # PDFium already applied the child's own matrix to text bounds.
        tl = point(data["frame"]["raster_to_pdf"], *text["quad_raster"][0])
        assert tl == pytest.approx((64.336, 189.704), abs=0.01)
    finally:
        bitmap.close()
        page.close()
        doc.close()


def test_paths_keep_curves_fill_modes_hidden_text_and_device_hairlines():
    doc = pdf.PdfDocument(
        _document(
            content=(
                b"0 w 4 10 50 2 re S 2 w 4 10 m 8 20 12 34 14 55 c S "
                b"10 10 5 8 re 12 12 1 2 re f* "
                b"BT /F1 9 Tf 3 Tr 1 0 0 1 5 10 Tm (OVERLAY) Tj ET"
            )
        )
    )
    page = doc[0]
    try:
        record = observe_pdf(page, 400, 500, 0)
        assert record["counts"]["invisible_text"] == 1
        assert "nonpainting_text" in record["limitations"]
        assert record["objects"][-1]["text"] == "OVERLAY"
        assert [s[0] for s in record["objects"][2]["segments"]] == ["M", "C", "C", "C"]
        assert record["objects"][3]["fill_mode"] == pdf.raw.FPDF_FILLMODE_ALTERNATE
        assert list(vectors.iter_fills(record)) == []
        rules = list(vectors.iter_rules(record))
        assert len(rules) == 4
        assert all(r["width_pt"] == 0 and r["width_px"] is None for r in rules)
        with pytest.raises(ValueError, match="dimensions disagree"):
            display_frame(page, 500, 400, 0)
        with pytest.raises(ValueError, match="rotation"):
            display_frame(page, 400, 500, 45)
    finally:
        page.close()
        doc.close()


def test_shear_and_anisotropy_do_not_share_one_width():
    doc = pdf.PdfDocument(_document(content=(b"q 2 1 0 2 1 1 cm 1 w 1 1 m 41 1 l 41 20 l S Q")))
    page = doc[0]
    try:
        record = observe_pdf(page, 400, 500, 0)
        diagonal, vertical = vectors.iter_rules(record)
        # Composed matrix [4,4,0,8]. Area/length gives perpendicular thickness.
        assert diagonal["width_pt"] == pytest.approx(32 / np.hypot(4, 4))
        assert vertical["width_pt"] == pytest.approx(4)
    finally:
        page.close()
        doc.close()


def _input(base, kind):
    data = _document()
    src = base / "input.pdf"
    src.write_bytes(data)
    original = base / "page.png"
    Image.new("RGB", (400, 500), "white").save(original)
    if kind == "image":
        src = original
    digest = store.sha(original.read_bytes())
    return dict(
        sha256=store.sha(src.read_bytes()),
        page_index=0,
        source_path=None if kind == "raster_only" else str(src),
        raster_path=str(original),
        raster_only=kind == "raster_only",
        clockwise_degrees=0,
        original_raster_sha256=digest,
        raster_sha256=digest,
        page_sha256="b" * 64,
        split="train",
        use="local",
        owner=None,
        role="F",
        artwork="primary",
        training_approved=False,
    )


@pytest.mark.parametrize("kind", ["image", "raster_only"])
def test_no_native_pdf_when_restricted_or_image(kind, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Raster route invoked PDFium")

    row = _input(tmp_path, kind)
    monkeypatch.setattr(pdf, "PdfDocument", forbidden)
    ((summary, _),) = vectors._source([row])
    assert summary["source_kind"] == kind
    assert summary["pdf_rotate_meta"] is None
    assert summary["limitations"] and not summary["counts"]
    assert not summary["training_approved"]
    if kind == "raster_only":
        with pytest.raises(ValueError, match="Raster-only"):
            vectors._source([dict(row, source_path="forbidden.pdf")])
    Path(row["raster_path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed input"):
        vectors._source([row])


def test_replay_digests_authority_and_corruption(tmp_path, monkeypatch):
    row = _input(tmp_path, "pdf")
    dst = tmp_path / "vectors"
    monkeypatch.setattr(vectors, "OUT", dst)
    monkeypatch.setattr(store, "primary", lambda: [row])
    vectors.run("build", 1)
    vectors.run("verify", 1)
    record = json.loads((dst / "pages.jsonl").read_bytes())
    assert record["source_kind"] == "pdf"
    assert record["training_approved"] is False
    data = vectors.read_page(record, dst)
    assert data == vectors.VectorIndex().get(store.address(row))
    assert len(list(vectors.iter_rules(data))) == 2
    with pytest.raises(ValueError, match="Misaddressed"):
        vectors.read_page(dict(record, raster_sha256="0" * 64), dst)
    with pytest.raises(ValueError, match="Corrupt primitive record"):
        vectors.read_page(dict(record, primitive_sha256="0" * 64), dst)
    rel = record["primitive_ref"]["file"]
    (dst / rel).write_bytes(b"damage")
    with pytest.raises(ValueError, match="Corrupt primitive storage"):
        vectors.read_page(record, dst)
    with pytest.raises(ValueError, match="Changed release file"):
        vectors.run("verify", 1)
    Path(row["source_path"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed input"):
        vectors._source([row])
