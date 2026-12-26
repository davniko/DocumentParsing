"""Lossless joins for the R38 supervision inputs."""

import json

import pytest

from scripts.r38_supervision import native, store
from scripts.r38_supervision.native import bind, catalog, read_lines


def result():
    polygon = [[1, 1], [9, 1], [9, 4], [1, 4]]
    return dict(
        width=10,
        height=6,
        granularity="text_line",
        coordinate_system="pixel_xy_top_left",
        lines=[
            dict(
                bbox=[1, 1, 9, 4],
                index=i,
                detection_index=i,
                polygon=polygon,
                text=t,
                recognition_score=0.75,
            )
            for i, t in enumerate(("", "é" * 121 + "\n"))
        ],
        detections=[polygon, polygon],
        unrecognized_detection_indices=[],
    )


def test_native_exact_offsets_and_owner():
    obs = dict(
        sha256="src",
        page_index=8,
        raster=dict(
            raster_sha256="frame", raster_width_px=10, raster_height_px=6, renderer_name="test"
        ),
        raster_sha256="frame",
        result=result(),
        pipeline_fingerprint="model",
    )
    raw = store.encode(obs)
    p = dict(
        page_sha256=store.sha(raw),
        sha256="src",
        page_index=8,
        archive=None,
        raster_sha256="frame",
        raster_only=True,
        clockwise_degrees=90,
        role="F",
        split="expansion",
        use="local",
        nonblank_lines=1,
    )
    item = bind(p, raw, {}, dict(page_index=0, n_pages=1, pdf_id="src.8"))
    assert item["ocr_lines"][1]["text"] == "é" * 121 + "\n"
    assert item["ocr_lines"][1]["native_idx"] == 1
    assert item["page_index"] == 0 and item["source_page_index"] == 8 and item["raster_only"]
    for k, v in [
        ("nonblank_lines", 2),
        ("sha256", "bad"),
        ("raster_sha256", "other"),
        ("page_index", 0),
        ("page_sha256", "bad"),
    ]:
        with pytest.raises(ValueError):
            bind({**p, k: v}, raw, {}, dict(page_index=0))
    archived = {**obs, "source_sha256": "staged"}
    b = store.encode(archived)
    p.update(archive="pages.zip", page_sha256=store.sha(b))
    with pytest.raises(ValueError, match="Detached"):
        bind(p, b, {"src": "different"}, {})
    assert bind(p, b, {"src": "staged"}, {})["source_sha256"] == "src"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("index", True),
        ("detection_index", 0),
        ("recognition_score", float("nan")),
        ("recognition_score", -0.1),
        ("text", None),
        ("bbox", [2, 1, 9, 4]),
        ("bbox", [1, 0, 9, 9]),
        ("polygon", [[1, 1], [9, 1], [8, 4], [1, 4]]),
    ],
)
def test_bad_native_geometry_or_ownership(key, value):
    raw = result()
    raw["lines"][1][key] = value
    with pytest.raises(ValueError):
        list(read_lines(raw))


def test_catalog(monkeypatch):
    common = dict(owner=["file", 3], use="bill", training_approved=False, split="train")
    face = dict(
        common, sha256="file", page_index=3, role="F", artwork="primary", raster_sha256="image"
    )
    terms = dict(common, sha256="file", page_index=4, role="L", artwork="reserved")
    rider = dict(
        common, sha256="other", page_index=2, role="R", artwork="primary", raster_sha256="image2"
    )
    row = dict(common, sha256="file", page_index=3, occurrences=[face, terms, rider], group_id="g")
    monkeypatch.setattr(native, "selected", lambda name: [row] if name == "decisions" else [])
    docs, pages = catalog([face, rider])
    assert len(pages) == 2 and len(docs[0]["pages"]) == 3
    assert "raster_sha256" not in docs[0]["pages"][1]
    assert pages["other", 2]["page_index"] == 2
    with pytest.raises(ValueError):
        catalog([face])
    row["occurrences"] = [face, {**terms, "role": "R"}, rider]
    with pytest.raises(ValueError):
        catalog([face, rider])
    row["occurrences"] = [face, {**rider, "owner": ["other", 2]}]
    with pytest.raises(ValueError):
        catalog([face, rider])


def test_immutable_data(tmp_path):
    p = tmp_path / "test"
    raw = store.encode(dict(evidence="é"))
    assert store.save("build", p, raw) == store.save("verify", p, raw)
    assert json.loads(store.read_checked(p, store.sha(raw)))["evidence"] == "é"
    with pytest.raises(ValueError):
        store.read_checked(p, store.sha(b""))
    with pytest.raises(ValueError):
        store.save("verify", p, b"changed")
    with pytest.raises(ValueError):
        store.encode({"bad": float("inf")})
