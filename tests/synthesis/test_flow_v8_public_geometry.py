"""Public widget projection must preserve geometry without assigning business roles."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import flow_v8_public_geometry as public


def _example() -> dict:
    return {
        "file_name": "00001-0.jpeg",
        "width": 200,
        "height": 100,
        "objects": {
            "bbox": [[0, 0, 100, 50], [100, 0, 100, 50], [0, 50, 100, 50], [100, 50, 100, 50]],
            "area": [5000] * 4,
            "iscrowd": [0] * 4,
            "category_id": [0, 1, 1, 2],
        },
    }


def _rows() -> np.ndarray:
    return np.array([[0, 0, 0.5, 0.5], [0.5, 0, 1, 0.5], [0, 0.5, 0.5, 1], [0.5, 0.5, 1, 1]])


def test_limited_get_rejects_full_or_mismatched_response() -> None:
    for code, content_range in [(200, "bytes 5-7/8"), (206, "bytes 4-6/8"), (206, "bytes 5-8/9")]:

        def send(req: httpx.Request, code=code, cr=content_range) -> httpx.Response:
            return httpx.Response(code, content=b"XYZ", headers={"Content-Range": cr})

        with (
            httpx.Client(transport=httpx.MockTransport(send)) as client,
            pytest.raises(ValueError),
        ):
            public._range(client, "https://test/metadata", "5-7")


def test_sparse_parquet_end_to_end_and_stale_cache_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.BytesIO()
    table = pa.Table.from_pylist([{"image": b"*" * 100000, **_example()}])
    pq.write_table(table, buf, compression=None, use_dictionary=False, write_statistics=False)
    payload = buf.getvalue()
    requested = []

    def send(req: httpx.Request) -> httpx.Response:
        spec = req.headers["range"].split("=")[1]
        if spec.startswith("-"):
            lo, hi = len(payload) + int(spec), len(payload) - 1
        else:
            lo, hi = map(int, spec.split("-"))
        requested.append((lo, hi))
        return httpx.Response(
            206,
            content=payload[lo : hi + 1],
            headers={"Content-Range": f"bytes {lo}-{hi}/{len(payload)}"},
        )

    client = httpx.Client(transport=httpx.MockTransport(send))
    monkeypatch.setattr(public.httpx, "Client", lambda **kwargs: client)
    raw = tmp_path / "raw"
    raw.mkdir()
    (tmp_path / "candidates").mkdir()
    src = public._fetch(raw, 0)
    assert src["rows"] == 1 and src["bytes"] < len(payload)
    assert len(requested) == 2
    assert requested[1][0] > 100000
    assert json.loads((raw / "000.jsonl").read_bytes()) == _example()
    assert public._fetch(raw, 0) == src
    report = public._compile((tmp_path, 0))
    assert report["dispositions"] == {"eligible": 1}
    records, pages, _ = public._collect(tmp_path, [src])
    assert len(records) == len(pages) == 1
    assert records[0]["document_id"] == "00001"
    assert records[0]["min_iou"] == records[0]["mean_iou"] == 1
    assert np.array_equal(pages[0][0], _rows())
    assert np.array_equal(pages[0][1], _rows())
    (raw / "000.jsonl").write_text("bad")
    with pytest.raises(ValueError, match="Corrupt shard"):
        public._fetch(raw, 0)
    with pytest.raises(ValueError, match="digest mismatch"):
        public._collect(tmp_path, [src])


def test_normalized_verifies_geometry_and_rejects_incomplete_annotations() -> None:
    row = _example()
    assert np.array_equal(public._normalized(row), _rows())
    row["objects"]["area"][0] = 100
    assert public._normalized(row) == "invalid_area"
    row = _example()
    row["width"] = 199
    assert public._normalized(row) == "out_of_bounds"
    row = _example()
    row["objects"]["bbox"][0][0] = float("nan")
    assert public._normalized(row) == "invalid_box"
    row = _example()
    row["objects"]["iscrowd"][0] = 1
    assert public._normalized(row) == "crowd"
    row["objects"]["iscrowd"].clear()
    with pytest.raises(ValueError, match="incomplete widget"):
        public._normalized(row)


def test_projection_has_no_business_roles_and_ignores_widget_type() -> None:
    row = _example()
    projected = public._project(public._normalized(row))
    row["objects"]["category_id"] = [1, 1, 2, 0]
    assert projected == public._project(public._normalized(row))
    tree = public.GuillotineNode.from_dict(projected["tree"])
    tokens = public.grammar.encode_tree_body_tokens(tree)
    assert tokens.count(public.grammar.LEAF_UNK_ID) == 4
    assert not set(public.grammar.LEAF_KNOWN_IDS).intersection(tokens)


def test_serialized_fidelity_protects_a_single_collapsed_field() -> None:
    boxes = np.repeat(_rows(), 3, axis=0)
    damaged = boxes.copy()
    damaged[0, 2] = 0.249999
    # Mean IoU remains >.95. The disputed rectangle alone is below .5.
    assert public._quality(boxes, damaged) == "min_iou"
    damaged[0, 2] = 0.25
    assert public._quality(boxes, damaged)["min_iou"] == 0.5
    assert public._quality(boxes, boxes * 0.8) == "mean_iou"


def test_overlap_fixed_point_and_jitter_use_same_solver_as_marine() -> None:
    a = _rows()
    assert public._fit_boxes(a) is a
    a[0, 2] += 0.01
    assert np.array_equal(public._fit_boxes(a), public._resolve_tiny_overlaps(a))
    assert public._fit_boxes(a)[0, 2] == 0.505


def test_geometric_dedup_is_bijective_and_links_raw_or_exported_neighbors() -> None:
    a = _rows()
    b = a[::-1].copy()
    b[1, 2] += 0.002
    c = b.copy()
    c[1, 2] += 0.002
    d = a.copy()
    d[1, 2] -= 0.05
    e = d.copy()
    e[1, 2] += 0.01
    assert not public._same_widgets(a, c)
    assert public._same_widgets(a, b)
    pairs = [(a, a), (b, b), (c, c), (d, c), (e, e)]
    assert public._families(pairs).tolist() == [0, 0, 0, 0, 4]
    # Two boxes cannot share one nearest neighbor. The individual marginals
    # can also be equal when their assignments differ.
    x = a[[0, 0, 1, 2]]
    y = a[[0, 1, 1, 2]]
    assert not public._same_widgets(x, y)
    assert not public._same_widgets(a[[0, 3]], a[[1, 2]])


def test_selection_maximizes_coverage_and_excludes_blocked_families() -> None:
    records = [
        {"document_id": doc, "file_name": str(i)} for i, doc in enumerate(["A", "A", "B", "C", "D"])
    ]
    labels = np.array([0, 1, 0, 2, 3])
    assert public._match(records, labels, {2}) == [1, 2, 4]
    assert public._match(records, labels, set(labels)) == []


def test_published_selection_excludes_local_validation_and_counts_disjointly(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (tmp_path / "candidates").mkdir()
    page = _example()
    alt = _example()
    alt["file_name"] = "00002-4.jpeg"
    alt["objects"]["bbox"] = [[0, 0, 50, 50], [50, 0, 150, 50], [0, 50, 50, 50], [50, 50, 150, 50]]
    alt["objects"]["area"] = [2500, 7500, 2500, 7500]
    path = raw / "000.jsonl"
    path.write_bytes(public._json(page) + public._json(alt))
    source = {
        "url": f"{public.BASE_URL}/train-00000-of-{public.N_SHARDS:05d}.parquet",
        "shard": 0,
        "sha256": public._sha(path),
        "rows": 2,
        "bytes": path.stat().st_size,
    }
    path.with_suffix(".json").write_bytes(public._json(source))
    public._compile((tmp_path, 0))
    local = tmp_path / "local"
    local.mkdir()
    files = {}
    for split in ("train", "val"):
        path = local / f"{split}_pages.jsonl"
        example = {
            "tree": public._project(_rows())["tree"],
            "assigned_split": split,
            "leaves": [{"box": b} for b in _rows().tolist()],
        }
        path.write_bytes(public._json(example) if split == "val" else b"")
        files[path.name] = {"sha256": public._sha(path), "rows": int(split == "val")}
    (local / "manifest.json").write_bytes(public._json({"files": files}))
    report = public._write(tmp_path, local, [source])
    assert report["n_trees"] == report["distinct_sources"] == report["matched_local"] == 1
    assert sum(report["dispositions"].values()) == report["rows"] == 2
    assert json.loads((tmp_path / "trees.jsonl").read_bytes())["file_name"] == alt["file_name"]
    assert report["sha256"] == public._sha(tmp_path / "trees.jsonl")
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        public._write(tmp_path, local, [source])
