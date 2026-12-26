"""Reproduce the two New297 raster policies on in-memory generated documents."""

from __future__ import annotations

import io
from pathlib import Path

import pypdf
import pytest
from PIL import Image

from document_ocr.config import RasterConfig
from scripts.r37_rebuild import historical as audit
from scripts.r37_rebuild.baseline import Row, digest


def png(image: Image.Image, level: int) -> str:
    stream = io.BytesIO()
    image.save(stream, format="PNG", compress_level=level)
    return digest(stream.getvalue())


def source(monkeypatch: pytest.MonkeyPatch, tall: bool) -> Row:
    # At 200 dpi these physical sizes produce exact 400x400 or 400x4000
    # rasters. The tall document exercises both distinct long-side caps.
    output = io.BytesIO()
    with pypdf.PdfWriter() as writer:
        writer.add_blank_page(width=144, height=1440 if tall else 144)
        writer.write(output)
    raw = output.getvalue()
    monkeypatch.setattr(Path, "read_bytes", lambda self: raw)
    sha = digest(raw)
    historical = Image.new("RGB", (260, 2600) if tall else (400, 400), "white")
    active = Image.new("RGB", (350, 3500) if tall else (400, 400), "white")
    ref = {
        "width": active.width,
        "height": active.height,
        "page_index": 0,
        "sha256": sha,
        "pixel_sha256": audit.pixels(active),
        "raster_sha256": png(active, 6),
    }
    receipt = {"reference": ref, "receipt_sha256": "a" * 64, "raster_sha256": png(historical, 1)}
    return {"path": "in-memory.pdf", "sha256": sha, "pages": 1, "observations": [receipt]}


@pytest.fixture
def raster() -> RasterConfig:
    return RasterConfig(
        dpi=200,
        max_side_pixels=3500,
        max_pixels=12250000,
        max_pages_per_document=1,
        max_pdf_bytes=50000,
        max_cached_documents_per_process=1,
        image_format="png",
        draw_annotations=True,
        reject_xfa=True,
    )


@pytest.mark.parametrize("tall", [True, False])
def test_exact_replay_is_distinct_from_reference(
    monkeypatch: pytest.MonkeyPatch, raster: RasterConfig, tall: bool
) -> None:
    (result,) = audit.replay((source(monkeypatch, tall), raster))
    assert result["control_exact"]
    assert result["expected_sha256"] == result["replay_sha256"] != result["reference_sha256"]
    assert result["resized"] is tall
    if tall:
        assert result["status"] == "size_policy_and_compression"
        assert result["historical_pixel_sha256"] != result["reference_pixel_sha256"]
    else:
        assert result["status"] == "compression_only"
        assert result["historical_pixel_sha256"] == result["reference_pixel_sha256"]


def test_resize_uses_lanczos_and_integer_truncation() -> None:
    image = Image.new("RGB", (2601, 123), "white")
    for x in range(0, image.width, 3):
        image.paste("black", (x, 0, x + 1, image.height))
    expected = image.resize((2600, 122), Image.Resampling.LANCZOS)
    assert digest(audit.historical_png(image)) == png(expected, 1)


@pytest.mark.parametrize("problem", ["receipt", "reference_bytes", "reference_pixels"])
def test_damage_kept_visible(
    monkeypatch: pytest.MonkeyPatch, raster: RasterConfig, problem: str
) -> None:
    doc = source(monkeypatch, False)
    item = doc["observations"][0]
    if problem == "receipt":
        item["raster_sha256"] = "0" * 64
    elif problem == "reference_bytes":
        item["reference"]["raster_sha256"] = "0" * 64
    else:
        item["reference"]["pixel_sha256"] = "0" * 64
    (result,) = audit.replay((doc, raster))
    if problem == "receipt":
        assert result["status"] == "historical_receipt_mismatch"
        assert result["control_exact"]
    else:
        assert result["status"] == "unexplained_reference"
        assert not result["control_exact"]


@pytest.mark.parametrize("problem", ["source", "ordinal", "count"])
def test_wrong_source_or_order_stops_verification(
    monkeypatch: pytest.MonkeyPatch, raster: RasterConfig, problem: str
) -> None:
    doc = source(monkeypatch, False)
    if problem == "source":
        doc["sha256"] = "0" * 64
    elif problem == "ordinal":
        doc["observations"][0]["reference"]["page_index"] = 1
    else:
        doc["pages"] = 2
    with pytest.raises(ValueError):
        audit.replay((doc, raster))
