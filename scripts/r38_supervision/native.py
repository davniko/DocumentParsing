"""Materialize lossless native observations in logical bill order without duplicating artwork."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from contextlib import ExitStack
from zipfile import ZipFile

from .store import (
    PARENT,
    ROOT,
    SELECTION,
    SOURCE,
    address,
    check,
    code,
    encode,
    manifest,
    primary,
    publish,
    read_checked,
    save,
    selected,
    sha,
    table,
)

OUT = ROOT / "native"
# Store in source order in chunks. Keep hot reads off the thousands-of-small-files path on WSL.
CHUNK_PAGES = 64


def catalog(pages):
    """Separate logical sheet position, raw member address and permission."""
    expected = {address(p): p for p in pages}
    documents, bindings = [], {}
    for row in [*selected("decisions"), *selected("references")]:
        if not row["occurrences"]:
            continue
        ref = "decision" in row
        owner = None if ref else list(address(row))
        use = "fixed" if ref else row["use"]
        check(
            use in {"bill", "local", "fixed"} and row["training_approved"] is False,
            "Unexpected scope",
        )
        start = "reference" if ref else row["page_index"]
        doc_id = f"{row['sha256']}.{start}"
        occurrences = []
        for i, member in enumerate(row["occurrences"]):
            key = address(member)
            check(
                member["owner"] == owner
                and member["split"] == row["split"]
                and member["use"] == use
                and member["training_approved"] is False,
                "Changed ownership",
            )
            item = dict(
                source_sha256=key[0],
                source_page_index=key[1],
                page_index=key[1] if ref else i,
                role=member["role"],
                artwork=member["artwork"],
            )
            if member["artwork"] == "primary":
                check(
                    key in expected
                    and key not in bindings
                    and all(expected[key][k] == v for k, v in member.items()),
                    "Unexpected primary",
                )
                bindings[key] = dict(
                    pdf_id=doc_id,
                    page_index=item["page_index"],
                    n_pages=None if ref else len(row["occurrences"]),
                )
                item["raster_sha256"] = member["raster_sha256"]
            else:
                check(
                    member["artwork"] in {"repeat", "reserved"} and member["role"] == "L",
                    "Unexpected missing primary",
                )
            occurrences.append(item)
        documents.append(
            dict(
                pdf_id=doc_id,
                source_sha256=row["sha256"],
                owner=owner,
                use=use,
                split=row["split"],
                group_id=row["group_id"],
                pages=occurrences,
                sequence_observed=not ref,
                training_approved=False,
            )
        )
    check(bindings.keys() == expected.keys(), "Unaccounted page")
    return documents, bindings


def read_lines(result):
    width, height = result["width"], result["height"]
    check(
        result["coordinate_system"] == "pixel_xy_top_left"
        and result["granularity"] == "text_line"
        and width > 0
        and height > 0,
        "Invalid native frame",
    )
    lines = result["lines"]
    check(
        len(result["detections"]) == len(lines) and not result["unrecognized_detection_indices"],
        "Unexpected detection coverage",
    )
    for idx, line in enumerate(lines):
        x1, y1, x2, y2 = line["bbox"]
        score = line["recognition_score"]
        polygon = line["polygon"]
        check(
            type(line["index"]) is int
            and line["index"] == idx == line["detection_index"]
            and isinstance(line["text"], str)
            and 0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
            and math.isfinite(score)
            and 0 <= score <= 1
            and len(polygon) >= 3
            and result["detections"][idx] == polygon
            and [
                min(x for x, _ in polygon),
                min(y for _, y in polygon),
                max(x for x, _ in polygon),
                max(y for _, y in polygon),
            ]
            == line["bbox"]
            and all(0 <= x <= width and 0 <= y <= height for x, y in polygon),
            "Invalid native index, geometry, confidence or text",
        )
        yield dict(
            native_idx=idx,
            text=line["text"],
            box_raw=line["bbox"],
            polygon_raw=polygon,
            detection_index=line["detection_index"],
            conf=score,
        )


def bind(p, raw, staged, binding):
    check(sha(raw) == p["page_sha256"], "Incorrect observation")
    obs = json.loads(raw)
    s, i = address(p)
    raster = obs["raster"]
    if p["archive"] is None:
        check(
            s == obs["sha256"] and obs["raster_sha256"] == p["raster_sha256"],
            "Detached standalone observation",
        )
    else:
        check(obs["source_sha256"] == staged[s], "Detached historical observation")
    result = obs["result"]
    width, height = result["width"], result["height"]
    check(
        obs["page_index"] == i
        and raster["raster_sha256"] == p["raster_sha256"]
        and (width, height) == (raster["raster_width_px"], raster["raster_height_px"]),
        "Incorrect raster binding",
    )
    lines = list(read_lines(result))
    check(
        sum(bool(line["text"].strip()) for line in lines) == p["nonblank_lines"] > 0,
        "Incorrect blank handling",
    )
    return dict(
        **binding,
        source_sha256=s,
        source_page_index=i,
        raster_sha256=p["raster_sha256"],
        page_sha256=p["page_sha256"],
        ocr_pipeline=obs["pipeline_fingerprint"],
        clockwise_degrees=p["clockwise_degrees"],
        raster_only=p["raster_only"],
        width_raw=width,
        height_raw=height,
        effective_dpi=raster.get("effective_dpi"),
        raster_renderer=raster["renderer_name"],
        raster_pdf_rotation=raster.get("page_rotation_degrees"),
        role=p["role"],
        use=p["use"],
        split=p["split"],
        ocr_lines=lines,
        training_approved=False,
    )


def run(mode):
    source = sys.modules[__name__]
    pins = code(source)
    pages = primary()
    docs, bindings = catalog(pages)
    parent = json.loads(read_checked(SELECTION / "summary.json", PARENT))
    staged = {
        r["sha256"]: r["staged_sha256"]
        for r in table(SOURCE, "baseline/manifest.jsonl", parent["inputs"])
    }
    entries, shards = [], {}
    counts = Counter()
    with ExitStack() as stack:
        archives = {
            a: stack.enter_context(ZipFile(a))
            for a in {p["archive"] for p in pages if p["archive"] is not None}
        }
        for start in range(0, len(pages), CHUNK_PAGES):
            name = f"observations/{start:05d}.jsonl"
            buf = bytearray()
            for p in pages[start : start + CHUNK_PAGES]:
                raw = (
                    read_checked(p["path"], p["page_sha256"])
                    if p["archive"] is None
                    else archives[p["archive"]].read(p["path"])
                )
                key = address(p)
                item = bind(p, raw, staged, bindings[key])
                encoded = encode(item)
                counts["lines"] += len(item["ocr_lines"])
                counts["nonblank"] += p["nonblank_lines"]
                counts["blank"] += len(item["ocr_lines"]) - p["nonblank_lines"]
                counts["nonmatching_ordinals"] += item["page_index"] != p["page_index"]
                entries.append(
                    dict(
                        sha256=key[0],
                        page_index=key[1],
                        logical_index=item["page_index"],
                        pdf_id=item["pdf_id"],
                        raster_sha256=p["raster_sha256"],
                        file=name,
                        offset=len(buf),
                        length=len(encoded),
                        record_sha256=sha(encoded),
                    )
                )
                buf.extend(encoded)
            shards[name] = save(mode, OUT / name, bytes(buf))
    check(code(source) == pins, "Native implementation changed")
    counts.update(
        pages=len(entries), documents=len(docs), occurrences=sum(len(d["pages"]) for d in docs)
    )
    digest = publish(
        mode, OUT, dict(pages=entries, documents=docs), code=pins, counts=counts, shards=shards
    )
    print(json.dumps(dict(receipt=digest, counts=counts), sort_keys=True))


class NativeIndex:
    def __init__(self):
        info = manifest(OUT, [sys.modules[__name__]])
        entries = table(OUT, "pages.jsonl", info["files"])
        self.pages = {address(p): p for p in entries}
        self.documents = table(OUT, "documents.jsonl", info["files"])
        self.selected = {address(p): p for p in primary()}
        docs, bindings = catalog(self.selected.values())
        check(
            docs == self.documents
            and len(self.pages) == len(entries)
            and self.pages.keys() == bindings.keys(),
            "Corrupt native index",
        )
        for key, row in self.pages.items():
            check(
                row["raster_sha256"] == self.selected[key]["raster_sha256"]
                and row["file"] in info["shards"]
                and row["logical_index"] == bindings[key]["page_index"]
                and row["pdf_id"] == bindings[key]["pdf_id"],
                "Native index mismatch",
            )

    def get(self, key):
        row = self.pages[key]
        with (OUT / row["file"]).open("rb") as f:
            f.seek(row["offset"])
            data = f.read(row["length"])
        check(sha(data) == row["record_sha256"], "Corrupt native record")
        item = json.loads(data)
        check(
            (item["source_sha256"], item["source_page_index"]) == key
            and item["raster_sha256"] == row["raster_sha256"]
            and item["pdf_id"] == row["pdf_id"]
            and item["page_index"] == row["logical_index"]
            and item["training_approved"] is False,
            "Misaddressed native record",
        )
        return item


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    run(parser.parse_args().mode)
