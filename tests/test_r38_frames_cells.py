"""Frame and wired proposal handoff with synthetic rasters and temporary receipts."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="R38 frame processing requires the Paddle OCR environment")

from scripts.r38_supervision import cells, frames, native, store, wired  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_threads():
    before = cv2.getNumThreads()
    yield
    cv2.setNumThreads(before)


def _geometry():
    # A 3-4-5 rotation, shifted so the top right of the page maps to y=0.
    frame = dict(
        sha256="physical",
        page_index=4,
        raster_sha256="upright",
        width_raw=10,
        height_raw=20,
        deskew_M_fwd=[[0.8, 0.6, 0], [-0.6, 0.8, 6]],
        deskew_M_inv=[[0.8, -0.6, 3.6], [0.6, 0.8, -4.8]],
        deskew_wh=[20, 22],
        review_reasons=["bow_curvature"],
        training_approved=False,
    )
    page = dict(
        source_sha256="physical",
        source_page_index=4,
        page_index=0,
        raster_sha256="upright",
        width_raw=10,
        height_raw=20,
        clockwise_degrees=90,
        ocr_lines=[
            dict(native_idx=0, text=" ", box_raw=[0, 0, 1, 1]),
            dict(native_idx=1, text="Δ", box_raw=[2, 3, 7, 9]),
        ],
        training_approved=False,
    )
    frame["inverse_error_px"] = frames.projection(frame, page["ocr_lines"])[0]
    return page, frame


def test_keep_native_indices_physical_address_and_four_corners():
    page, frame = _geometry()
    before = deepcopy(page)
    result = frames.aligned(page, frame)
    assert page == before
    assert (result["source_page_index"], result["page_index"]) == (4, 0)
    assert result["clockwise_degrees"] == 90
    assert result["review_reasons"] == ["bow_curvature"]
    assert result["training_approved"] is False
    blank, line = result["ocr_lines"]
    assert blank["native_idx"] == 0 and blank["text"] == " "
    assert line["native_idx"] == 1 and line["box_raw"] == [2, 3, 7, 9]
    np.testing.assert_allclose(
        line["raw_box_corners_deskewed"], [[3.4, 7.2], [7.4, 4.2], [11, 9], [7, 12]]
    )
    assert line["box_deskewed"] == pytest.approx([3.4, 4.2, 11, 12])
    assert frame["inverse_error_px"] < 1e-10


@pytest.mark.parametrize(
    "change",
    [
        dict(sha256="other"),
        dict(page_index=0),
        dict(raster_sha256="different"),
        dict(width_raw=11),
        dict(height_raw=21),
    ],
)
def test_same_shape_does_not_confer_identity(change):
    page, frame = _geometry()
    with pytest.raises(ValueError, match="Detached native frame"):
        frames.aligned(page, {**frame, **change})


def test_project_page_boundary_even_without_lines_and_check_inverse():
    page, frame = _geometry()
    error, corners, boxes = frames.projection(frame, [])
    assert error < 1e-10 and corners.shape == (0, 4, 2) and boxes.shape == (0, 4)
    for mutation in (
        dict(deskew_wh=[20, 21]),
        dict(deskew_M_inv=[[1, 0, 0], [0, 1, 0]]),
        dict(deskew_M_fwd=[[0.8, 0.6, float("nan")], [-0.6, 0.8, 6]]),
    ):
        with pytest.raises(ValueError, match="Nonreversible or cropped"):
            frames.projection({**frame, **mutation}, [])
    with pytest.raises(ValueError, match="Transform changed"):
        frames.aligned(page, dict(frame, inverse_error_px=0.1))


def _raster(root, index):
    image = np.full((90, 68, 3), (index, 110, 231), dtype=np.uint8)
    ok, raw = cv2.imencode(".png", image)
    assert ok
    path = root / f"{index}.png"
    path.write_bytes(raw.tobytes())
    return dict(
        sha256="source",
        page_index=index,
        raster_path=str(path),
        raster_sha256=store.sha(raw.tobytes()),
    )


def test_frame_analysis_uses_verified_pixels_and_preserves_no_signal(tmp_path):
    p = _raster(tmp_path, 9)
    image = frames.image(p)
    assert image[0, 0].tolist() == [9, 110, 231]
    frame = frames.analyze(p)
    assert frame["review_reasons"] == ["skew_unresolved"]
    assert frame["deskew_applied"] is False and frame["deskew_wh"] == [68, 90]
    assert frame["training_approved"] is False
    np.testing.assert_array_equal(cells.load_batch([(p, frame)])[0], image)
    for field in ("sha256", "page_index", "raster_sha256"):
        with pytest.raises(ValueError, match="Mismatched wired frame"):
            cells.load_batch([(p, {**frame, field: "wrong"})])
    with pytest.raises(ValueError, match="Inconsistent deskew transform"):
        cells.load_batch([(p, dict(frame, deskew_wh=[90, 68]))])
    (tmp_path / "9.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed input"):
        frames.image(p)
    with pytest.raises(ValueError, match="Undecodable verified frame"):
        frames.image(dict(p, raster_sha256=store.sha(b"corrupt")))


def _cell(value):
    return {"box_norm": [0.0, 0.25, 0.75, 1.0], "score": value}


def test_detector_groups_follow_input_order_with_empty_page_and_unpadded_tail(tmp_path):
    indices = [5, 6, 1, 8, 2, 3, 7, 4, 9]
    pages = {("source", i): _raster(tmp_path, i) for i in indices}
    transforms = {k: frames.analyze(p) for k, p in reversed(pages.items())}
    groups = []

    def record(images):
        ids = [int(a[0, 0, 0]) for a in images]
        groups.append(ids)
        return [[_cell(0.5 + n / 100)] if n != 2 else [] for n in ids]

    detector = SimpleNamespace(predict=record)
    results = list(cells.detect(detector, pages, transforms))
    assert groups == [[5, 6, 1, 8], [2, 3, 7, 4], [9]]
    assert [store.address(r) for r in results] == list(pages)
    for i, row in zip(indices, results, strict=True):
        assert row["raster_sha256"] == pages["source", i]["raster_sha256"]
        assert row["candidates"] == ([_cell(0.5 + i / 100)] if i != 2 else [])
        assert row["deskew_wh"] == [68, 90] and row["training_approved"] is False


@pytest.mark.parametrize("outputs", [[], [[], []], [[_cell(0.3)]]])
def test_prediction_length_and_score_must_match_batch(outputs):
    _, frame = _geometry()
    detector = Mock()
    detector.predict.return_value = outputs
    with pytest.raises(ValueError):
        list(cells.predict(detector, [(frame, frame)], [object()]))


@pytest.fixture
def releases(tmp_path, monkeypatch):
    for stage in (native, frames, cells):
        monkeypatch.setattr(stage, "OUT", tmp_path / stage.__name__.split(".")[-1])
    store.save("build", native.OUT / "summary.json", b"native")
    pages = [_raster(tmp_path, i) for i in (5, 1)]
    transforms = [frames.analyze(p) for p in pages]
    return pages, transforms


def _save_frames(rows):
    return store.publish(
        "build",
        frames.OUT,
        {"pages": rows},
        native=store.sha((native.OUT / "summary.json").read_bytes()),
        counts=dict(pages=len(rows)),
        code=store.code(*frames.modules()),
    )


def test_duplicate_frame_rejected_even_with_matching_count(releases):
    _, transforms = releases
    _save_frames([transforms[0], transforms[0]])
    with pytest.raises(ValueError, match="Duplicate or missing page"):
        frames.records()


def test_detector_release_replays_and_rejects_changes_to_evidence(releases, monkeypatch):
    pages, transforms = releases
    _save_frames(transforms)
    db = SimpleNamespace(selected={store.address(p): p for p in pages})
    monkeypatch.setattr(native, "NativeIndex", lambda: db)
    detector = SimpleNamespace(
        provenance=wired.provenance(), predict=lambda images: [[_cell(1.0)], []]
    )
    monkeypatch.setattr(wired, "WiredDetector", lambda: detector)
    cells.run("build")
    cells.run("verify")
    results = cells.records()
    assert list(results) == list(db.selected)
    assert results["source", 1]["candidates"] == []
    db.selected = dict(reversed(db.selected.items()))
    with pytest.raises(ValueError, match="Unexpected frame order"):
        cells.run("verify")
    path = cells.OUT / "pages.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Changed input"):
        cells.records()
    (native.OUT / "summary.json").write_bytes(b"different native")
    with pytest.raises(ValueError, match="Native release changed"):
        frames.records()
    (frames.OUT / "summary.json").write_bytes(b"different frames")
    with pytest.raises(ValueError, match="Changed detector or frames"):
        cells.records()


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("detector", "Changed detector or frames"),
        ("order", "Wrong wired sequence"),
        ("missing", "Wrong wired sequence"),
        ("raster_sha256", "Detached wired proposals"),
        ("deskew_wh", "Detached wired proposals"),
        ("training_approved", "Detached wired proposals"),
        ("candidates", "Invalid wired geometry"),
    ],
)
def test_underlying_identity_and_validity_survive_rehashed_rows(releases, change, error):
    _, transforms = releases
    digest = _save_frames(transforms)
    detector = wired.provenance()
    rows = [
        {
            k: t[k]
            for k in ("sha256", "page_index", "raster_sha256", "deskew_wh", "training_approved")
        }
        | {"candidates": []}
        for t in transforms
    ]
    if change == "detector":
        detector["batch_size"] = 1
    elif change == "order":
        rows.reverse()
    elif change == "missing":
        rows.pop()
    else:
        rows[0][change] = dict(
            raster_sha256="wrong",
            deskew_wh=[90, 68],
            training_approved=True,
            candidates=[_cell(0.3)],
        )[change]
    store.publish(
        "build",
        cells.OUT,
        {"pages": rows},
        frames=digest,
        detector=detector,
        code=store.code(*cells.modules()),
    )
    with pytest.raises(ValueError, match=error):
        cells.records()


def test_frame_decode_does_not_repeat_orientation_correction(tmp_path):
    from PIL import Image

    # Page selection already supplies upright raster coordinates. A stale
    # orientation tag would swap the dimensions on a second automatic pass.
    path = tmp_path / "upright.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (81, 93), (220, 100, 25)).save(path, exif=exif)
    decoded = frames.image(dict(raster_path=str(path), raster_sha256=store.sha(path.read_bytes())))
    assert decoded.shape == (93, 81, 3)
    assert decoded[0, 0].tolist() == pytest.approx((25, 100, 220), abs=3)


def test_nonzero_deskew_is_materialized_before_detector(tmp_path):
    # Generate a tilted frame with a registration mark distinguishable from its paper.
    image = np.full((200, 320, 3), (214, 211, 210), dtype=np.uint8)
    image[18:26, 22:30] = (230, 0, 0)
    path = tmp_path / "tilted.png"
    assert cv2.imwrite(str(path), image)
    page = dict(
        sha256="physical",
        page_index=4,
        raster_path=str(path),
        raster_sha256=store.sha(path.read_bytes()),
    )
    matrix = cv2.getRotationMatrix2D((160, 100), 3.0, 1)
    w, h = 331, 217
    matrix[:, 2] += ((w - 320) / 2, (h - 200) / 2)
    transform = dict(
        page,
        width_raw=320,
        height_raw=200,
        deskew_M_fwd=matrix.tolist(),
        deskew_M_inv=cv2.invertAffineTransform(matrix).tolist(),
        optical_skew_deg=3.0,
        deskew_applied=True,
        deskew_wh=[w, h],
        deskew_fill_bgr=[240, 240, 240],
    )
    detector = Mock()
    detector.predict.return_value = [[_cell(0.91)]]
    key = store.address(page)
    (result,) = cells.detect(detector, {key: page}, {key: transform})
    (received,) = detector.predict.call_args.args[0]
    assert received.shape == (h, w, 3)
    assert result["deskew_wh"] == [w, h]
    assert received[0, 0].tolist() == transform["deskew_fill_bgr"]
    x, y = np.rint(matrix @ [25, 21, 1]).astype(int)
    assert received[y, x].tolist() == [230, 0, 0]
