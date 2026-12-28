"""Reproducible, image-free CommonForms geometry for Flow V8 auxiliary training.

Read only the declared train split of the pinned Parquet release. Cache raw
widget geometry separately. No public page is assigned a shipping role.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from document_ocr.synthesis.flow_v8 import grammar
from document_ocr.synthesis.flow_v8.compiler import (
    CASCADE_MAX_BRANCHING,
    CASCADE_MAX_DEPTH,
    CASCADE_MAX_NODES,
    CASCADE_TIERS,
    DEFAULT_OUTPUT_DIR_STAGE_B,
    STRICT_MAX_COORD_DISP,
    _build_raw_guillotine,
    _resolve_tiny_overlaps,
)
from document_ocr.synthesis.flow_v8.schema import GuillotineNode
from document_ocr.synthesis.flow_v8.tree_codec import (
    canonicalize_tree,
    flatten_tree_unbounded,
    resolve_tree_boxes,
)

# Retain the pilot threshold and require at least half overlap on every field.
MIN_MEAN_IOU = 0.90
MIN_FIELD_IOU = 0.50
UNIT = (0.0, 0.0, 1.0, 1.0)
REVISION = "113eb31af48b24fadb7cfc38a4b87c82eaebadba"
BASE_URL = f"https://huggingface.co/datasets/jbarrow/CommonForms/resolve/{REVISION}/data"
N_SHARDS = 322
N_ROWS = 435_698
COLUMNS = ["file_name", "width", "height", "objects"]
# Reading one metadata range must never turn into a full image-shard download.
MAX_RANGE = 10 * 1024**2
FOOTER_BYTES = 65536


def _save(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
    Path(handle.name).replace(path)


def _json(obj: object) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"


def _range(client: httpx.Client, url: str, spec: str) -> tuple[int, bytes]:
    """Accept only a matching, bounded partial reply, even after CDN redirection."""
    for attempt in range(6):
        delay = 2**attempt
        try:
            with client.stream("GET", url, headers={"Range": f"bytes={spec}"}) as reply:
                code = reply.status_code
                if code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", reply.headers["content-range"])
                    if not match:
                        raise ValueError(f"{url} invalid content range")
                    a, b, total = map(int, match.groups())
                    expected = f"{a}-{b}"
                    if spec.startswith("-") and b + 1 == total:
                        expected = f"-{b + 1 - a}"
                    if not a <= b < total or spec != expected or b + 1 - a > MAX_RANGE:
                        raise ValueError(f"{url} unexpected range {a}-{b} of {total} for {spec}")
                    data = bytearray()
                    for chunk in reply.iter_bytes():
                        data.extend(chunk)
                        if len(data) > b + 1 - a:
                            raise ValueError(f"{url} oversized response")
                    if len(data) == b + 1 - a:
                        return total, bytes(data)
                    error = "truncated"
                elif code in (408, 429) or 500 <= code <= 599:
                    error = str(code)
                    if code == 429:
                        window = re.search(r"t=(\d+)", reply.headers.get("ratelimit", ""))
                        delay = int(window.group(1)) + 1 if window else 301
                else:
                    raise ValueError(f"{url} expected 206 for {spec}, got {code}")
        except httpx.TransportError as exc:
            error = type(exc).__name__
        if attempt < 5:
            print(f"retry {url} {spec} {error}, waiting {delay}s", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"{url} failed reading {spec} after six attempts ({error})")


def _ranges(meta: pq.FileMetaData) -> list[tuple[int, int]]:
    ranges = []
    for idx in range(meta.num_row_groups):
        group = meta.row_group(idx)
        for k in range(group.num_columns):
            c = group.column(k)
            if c.path_in_schema.split(".")[0] not in COLUMNS:
                continue
            start = c.dictionary_page_offset or c.data_page_offset
            end = start + c.total_compressed_size
            if ranges and start == ranges[-1][1]:
                ranges[-1] = ranges[-1][0], end
            else:
                ranges.append((start, end))
    return ranges


def _fetch(root: Path, shard: int) -> dict:
    filename = f"train-{shard:05d}-of-{N_SHARDS:05d}.parquet"
    url = f"{BASE_URL}/{filename}"
    path = root / f"{shard:03d}.jsonl"
    record = path.with_suffix(".json")
    if record.exists():
        info = json.loads(record.read_bytes())
        if info["url"] != url or info["sha256"] != _sha(path):
            raise ValueError(f"Corrupt shard cache {shard}")
        return info
    with (
        httpx.Client(follow_redirects=True, timeout=30) as client,
        tempfile.TemporaryFile(dir=root) as sparse,
    ):
        size, footer = _range(client, url, f"-{FOOTER_BYTES}")
        if footer[-4:] != b"PAR1":
            raise ValueError(f"{url} invalid Parquet trailer")
        nbytes = 8 + int.from_bytes(footer[-8:-4], "little")
        used = len(footer)
        if nbytes > len(footer):
            size2, footer = _range(client, url, f"-{nbytes}")
            if size != size2:
                raise ValueError(f"{url} changing size")
            used += len(footer)
        sparse.write(b"PAR1")
        sparse.seek(size - nbytes)
        sparse.write(footer[-nbytes:])
        meta = pq.read_metadata(sparse)
        ranges = _ranges(meta)
        for a, end in ranges:
            size2, data = _range(client, url, f"{a}-{end - 1}")
            if size != size2:
                raise ValueError(f"{url} changing size")
            sparse.seek(a)
            sparse.write(data)
            used += len(data)
        table = pq.ParquetFile(sparse).read(columns=COLUMNS, use_threads=False)
        if table.num_rows != meta.num_rows or table.column_names != COLUMNS:
            raise ValueError(f"{url} incomplete rows or schema")
        payload = b"".join(_json(row) for row in table.to_pylist())
    info = {
        "url": url,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": used,
        "rows": meta.num_rows,
        "shard": shard,
    }
    _save(path, payload)
    _save(record, _json(info))
    return info


def fetch(output: Path, workers: int) -> None:
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    # Interleave blocks to diagnose any acquisition problems across the release.
    order = [i for j in range(4) for i in range(j, N_SHARDS, 4)]
    with ThreadPoolExecutor(workers) as pool:
        shards = []
        for result in pool.map(lambda i: _fetch(raw, i), order):
            shards.append(result)
            print(f"{len(shards)}/{N_SHARDS} {result['shard']} {result['bytes']}", flush=True)
    if sum(s["rows"] for s in shards) != N_ROWS:
        raise ValueError("CommonForms training split size mismatch")
    _save(output / "sources.json", _json(sorted(shards, key=lambda x: x["shard"])))


def _sha(path: Path) -> str:
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def _normalized(row: dict) -> np.ndarray | str:
    obj = row["objects"]
    n = len(obj["bbox"])
    if any(len(values) != n for values in obj.values()):
        raise ValueError(f"{row['file_name']} incomplete widget data")
    if n == 0:
        return "no_widget"
    if n < 4 or n > 100:
        return "widget_count"
    if any(obj["iscrowd"]):
        return "crowd"
    if row["width"] <= 0 or row["height"] <= 0:
        return "dimensions"
    a = np.asarray(obj["bbox"], dtype=np.float64)
    if a.shape != (n, 4) or not np.isfinite(a).all() or (a[:, 2:] <= 0).any():
        return "invalid_box"
    if not np.allclose(a[:, 2] * a[:, 3], obj["area"]):
        return "invalid_area"
    xyxy = a.copy()
    xyxy[:, 2:] += xyxy[:, :2]
    xyxy /= [row["width"], row["height"]] * 2
    if xyxy.min() < 0 or xyxy.max() > 1:
        return "out_of_bounds"
    return xyxy


def _fit_boxes(a: np.ndarray) -> np.ndarray:
    # Pairwise overlap is quadratic in the widget count. Disjoint fields
    # are an exact fixed point of the sequential overlap solver.
    overlap = (a[:, None, :2] < a[None, :, 2:]).all(axis=-1)
    if (overlap & overlap.T).sum() == len(a):
        return a
    return _resolve_tiny_overlaps(a, max_trim=0.015)


def _project(a: np.ndarray) -> dict | str:
    n = len(a)
    b = _fit_boxes(a)
    if (b[:, 2:] <= b[:, :2]).any():
        return "invalid_trim"
    fr = tuple(map(float, np.concatenate([b[:, :2].min(0), b[:, 2:].max(0)])))
    indices = list(range(n))
    ids = list(map(str, indices))
    roles = [grammar.OCCUPIED_UNKNOWN_ROLE] * n
    for tol, spacer in CASCADE_TIERS:
        raw = _build_raw_guillotine(
            b, indices, fr, ids, roles, tol=tol, min_spacer=spacer, max_depth=12
        )
        if raw is not None:
            break
    if raw is None:
        return "stuck"
    tree = canonicalize_tree(raw)
    flat = flatten_tree_unbounded(tree)
    signature = grammar.encode_tree_body_tokens(tree)
    if (
        flat.max_depth > CASCADE_MAX_DEPTH
        or flat.max_branching > CASCADE_MAX_BRANCHING
        or len(flat.node_kind) > CASCADE_MAX_NODES
        or len(signature) + grammar.HEADER_LEN + 1 > grammar.MAX_SEQ_LEN
    ):
        return "limits"
    resolved = resolve_tree_boxes(tree, fr)
    if len(resolved) != n:
        raise ValueError("Child count changed during canonicalization")
    fitted = np.array([resolved[j] for j in indices])
    quality = _quality(a, fitted)
    if isinstance(quality, str):
        return quality
    return {
        "tree": tree.to_dict(),
        "frame": fr,
        "n_widgets": n,
        **quality,
        "tolerance": tol,
        "n_spacers": signature.count(grammar.SPACER_ID),
        "n_splits": signature.count(grammar.OPEN_V_ID) + signature.count(grammar.OPEN_H_ID),
        "n_children": len(flat.node_kind) - 1,
        "body_hash": hashlib.sha256(bytes(signature)).hexdigest(),
    }


def _compile(item: tuple[Path, int]) -> dict:
    root, shard = item
    path = root / "raw" / f"{shard:03d}.jsonl"
    source = json.loads(path.with_suffix(".json").read_bytes())
    if (
        source["shard"] != shard
        or source["url"] != (f"{BASE_URL}/train-{shard:05d}-of-{N_SHARDS:05d}.parquet")
        or source["sha256"] != _sha(path)
    ):
        raise ValueError(f"Unverified source shard {shard}")
    stats = Counter()
    accepted = []
    with path.open("rb") as reader:
        for index, line in enumerate(reader):
            row = json.loads(line)
            boxes = _normalized(row)
            result = boxes if isinstance(boxes, str) else _project(boxes)
            if isinstance(result, str):
                stats[result] += 1
                continue
            name = row["file_name"]
            match = re.fullmatch(r"(\d+)-(\d+)\.jpeg", name)
            if not match:
                raise ValueError(f"Unknown source document ID {name}")
            result.update(
                shard=shard,
                row=index,
                document_id=match.group(1),
                file_name=name,
            )
            accepted.append(_json(result))
            stats["eligible"] += 1
    if stats.total() != source["rows"]:
        raise ValueError(f"Row count mismatch in shard {shard}")
    out = root / "candidates" / path.name
    _save(out, b"".join(accepted))
    report = {
        "shard": shard,
        "source_sha256": source["sha256"],
        "sha256": _sha(out),
        "dispositions": dict(stats),
    }
    _save(out.with_suffix(".json"), _json(report))
    return report


def _rows(boxes: np.ndarray) -> np.ndarray:
    return boxes[np.lexsort(boxes.T)]


def _frame_relative(boxes: np.ndarray) -> np.ndarray:
    origin = boxes[:, :2].min(0)
    span = boxes[:, 2:].max(0) - origin
    if np.any(span <= 0):
        raise ValueError("Degenerate geometry")
    return (boxes - np.tile(origin, 2)) / np.tile(span, 2)


def _same_widgets(a: np.ndarray, b: np.ndarray) -> bool:
    # Each widget must have its own match within the strict displacement
    # tolerance. Nearest-neighbor tests can assign two boxes to the same widget.
    costs = cdist(a, b, metric="chebyshev") > STRICT_MAX_COORD_DISP
    row, col = linear_sum_assignment(costs)
    return not costs[row, col].any()


def _families(pages: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Connected components under widget and exported-tree geometric matches."""
    parent = list(range(len(pages)))

    def find(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i: int, j: int) -> None:
        x, y = find(i), find(j)
        parent[max(x, y)] = min(x, y)

    for plane in range(2):
        groups = defaultdict(dict)
        for i, pair in enumerate(pages):
            boxes = pair[plane]
            key = _rows(boxes).tobytes()
            link(i, groups[len(boxes)].setdefault(key, i))
        for group in groups.values():
            if len(group) < 2:
                continue
            ids = list(group.values())
            # Sorted coordinate marginals bound distance from below under
            # any bijection. Check the surviving pairs using complete boxes.
            keys = np.stack([np.sort(pages[i][plane], axis=0).ravel() for i in ids])
            neighbors = cKDTree(keys).query_pairs(
                r=STRICT_MAX_COORD_DISP, p=np.inf, output_type="ndarray"
            )
            for a, b in neighbors:
                i, j = ids[a], ids[b]
                if find(i) != find(j) and _same_widgets(pages[i][plane], pages[j][plane]):
                    link(i, j)
    return np.array([find(i) for i in range(len(pages))])


def _match(records: list[dict], labels: np.ndarray, excluded: set[int]) -> list[int]:
    """Maximise independent pages under one page per source ID and geometry family."""
    edges = {}
    docs, groups = {}, {}
    # Start from a stable, file-based permutation to break ties without
    # favoring first pages or the easiest (fewest-field) templates.
    order = sorted(
        range(len(records)), key=lambda i: hashlib.sha256(records[i]["file_name"].encode()).digest()
    )
    for i in order:
        if labels[i] not in excluded:
            doc = docs.setdefault(records[i]["document_id"], len(docs))
            family = groups.setdefault(labels[i], len(groups))
            edges.setdefault((doc, family), i)
    if not edges:
        return []
    x, y = zip(*edges, strict=True)
    matrix = csr_matrix((np.ones(len(edges)), (x, y)), shape=(len(docs), len(groups)))
    partners = maximum_bipartite_matching(matrix, perm_type="column")
    return sorted(edges[i, j] for i, j in enumerate(partners) if j >= 0)


def _local_pages(dataset: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    info = json.loads((dataset / "manifest.json").read_bytes())["files"]
    local = []
    for split in ("train", "val"):
        path = dataset / f"{split}_pages.jsonl"
        spec = info[path.name]
        if _sha(path) != spec["sha256"]:
            raise ValueError(f"{split} digest mismatch")
        start = len(local)
        with path.open("rb") as h:
            for row in map(json.loads, h):
                if row["assigned_split"] != split:
                    raise ValueError(f"Unexpected record in {split}")
                tree = GuillotineNode.from_dict(row["tree"])
                projected = np.asarray(list(resolve_tree_boxes(tree, UNIT).values()))
                original = np.asarray([leaf["box"] for leaf in row["leaves"]])
                local.append((_frame_relative(original), projected))
        if len(local) - start != spec["rows"]:
            raise ValueError(f"{split} count mismatch")
    return local, info


def _quality(a: np.ndarray, fitted: np.ndarray) -> dict | str:
    def area(x: np.ndarray) -> np.ndarray:
        return (x[:, 2:] - x[:, :2]).prod(1)

    overlap = np.minimum(a[:, 2:], fitted[:, 2:]) - np.maximum(a[:, :2], fitted[:, :2])
    inter = overlap.clip(min=0).prod(1)
    iou = inter / (area(a) + area(fitted) - inter)
    if iou.mean() < MIN_MEAN_IOU:
        return "mean_iou"
    if iou.min() < MIN_FIELD_IOU:
        return "min_iou"
    return {
        "max_displacement": float(np.abs(a - fitted).max()),
        "mean_iou": float(iou.mean()),
        "min_iou": float(iou.min()),
    }


def _collect(root: Path, sources: list[dict]) -> tuple[list, list, Counter]:
    # Re-check all retained fields *after* serializing through the repository's
    # rounded ratio codec. A page at the .5 boundary can change sides.
    counts = Counter()
    pages, records = [], []
    names = set()
    for source in sources:
        name = f"{source['shard']:03d}.jsonl"
        path = root / "candidates" / name
        raw = root / "raw" / name
        report = json.loads(path.with_suffix(".json").read_bytes())
        if (
            _sha(path) != report["sha256"]
            or _sha(raw) != source["sha256"]
            or source["sha256"] != report["source_sha256"]
        ):
            raise ValueError(f"Source or projection digest mismatch {name}")
        counts.update(report["dispositions"])
        with raw.open("rb") as reader:
            lines = list(reader)
        with path.open("rb") as reader:
            for item in map(json.loads, reader):
                row = json.loads(lines[item["row"]])
                if row["file_name"] != item["file_name"] or item["file_name"] in names:
                    raise ValueError(f"Invalid or duplicate page ID in {name}")
                names.add(item["file_name"])
                n = item["n_widgets"]
                a = _normalized(row)
                if isinstance(a, str) or len(a) != n:
                    raise ValueError(f"Invalid source geometry in {name}")
                tree = GuillotineNode.from_dict(item["tree"])
                boxes = resolve_tree_boxes(tree, UNIT)
                if len(boxes) != n or set(boxes) != set(range(n)):
                    raise ValueError(f"Invalid serialized widget assignment in {name}")
                fitted = np.array([boxes[j] for j in range(n)])
                frame = item["frame"]
                scale = np.subtract(frame[2:], frame[:2])
                quality = _quality(a, fitted * np.tile(scale, 2) + np.tile(frame[:2], 2))
                if isinstance(quality, str):
                    counts["eligible"] -= 1
                    counts[f"serialized_{quality}"] += 1
                    continue
                item.update(quality)
                records.append(item)
                pages.append((_frame_relative(a), fitted))
    if counts["eligible"] != len(records) or counts.total() != sum(s["rows"] for s in sources):
        raise ValueError("Incomplete source accounting")
    return records, pages, counts


def _write(root: Path, dataset: Path, sources: list[dict]) -> dict:
    records, pages, counts = _collect(root, sources)
    local, info = _local_pages(dataset)
    labels = _families(pages + local)
    excluded = set(labels[len(pages) :])
    ids = labels[: len(pages)]
    selected = _match(records, ids, excluded)
    if not selected:
        raise ValueError("No independent public examples")
    out = root / "trees.jsonl"
    chosen = [records[i] for i in selected]
    chosen_labels = set(ids[selected])
    if (
        len(chosen_labels) != len(chosen)
        or len({r["document_id"] for r in chosen}) != len(chosen)
        or chosen_labels.intersection(excluded)
    ):
        raise ValueError("Independent source or geometric exclusion failed")
    sha = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as handle:
        for record in chosen:
            data = _json(record)
            sha.update(data)
            handle.write(data)
    Path(handle.name).replace(out)
    manifest = {
        "revision": REVISION,
        "split": "train",
        "shards": len(sources),
        "bytes": sum(s["bytes"] for s in sources),
        "rows": sum(s["rows"] for s in sources),
        "dispositions": dict(counts),
        "n_trees": len(chosen),
        "source_sha256": hashlib.sha256(_json(sources)).hexdigest(),
        "sha256": sha.hexdigest(),
        "local_exclusion": info,
        "distinct_sources_before_matching": len({r["document_id"] for r in records}),
        "distinct_families_before_matching": len(set(ids)),
        "matched_local": sum(1 for i in ids if i in excluded),
        "distinct_structures": len({r["body_hash"] for r in chosen}),
        "distinct_sources": len({r["document_id"] for r in chosen}),
        "distinct_families": len(set(ids[selected])),
        "shards_used": len({r["shard"] for r in chosen}),
        "totals": {
            k: sum(r[k] for r in chosen)
            for k in ("n_children", "n_widgets", "n_spacers", "n_splits")
        },
        "percentiles_0_10_50_90_100": {
            k: np.percentile([r[k] for r in chosen], [0, 10, 50, 90, 100]).tolist()
            for k in ("n_widgets", "n_spacers", "mean_iou", "min_iou", "max_displacement")
        },
    }
    _save(root / "manifest.json", _json(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT_DIR_STAGE_B)
    args = parser.parse_args()
    root = args.output
    fetch(root, args.workers)
    sources = json.loads((root / "sources.json").read_bytes())
    (root / "candidates").mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for report in pool.map(_compile, [(root, s["shard"]) for s in sources]):
            print(report["shard"], report["dispositions"], flush=True)
    print(json.dumps(_write(root, args.dataset, sources), indent=2))


if __name__ == "__main__":
    main()
