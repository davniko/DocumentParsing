"""Replay the three visually confirmed quarter turns as separate R37 observations.

From the repository root with PYTHONPATH=.:src run
environments/paddle-ocr/.venv/bin/python -m scripts.r37_upright
Append --verify-only for a read-only replay without GPU inference. Coordinates
and line indices belong to the upright PNG. The original observation remains
the parent, including its original frame and native recognition order.
"""

from __future__ import annotations

import argparse
import io
import json
import resource
import statistics
import time
from dataclasses import replace
from pathlib import Path

from PIL import Image

from document_ocr.atomic import atomic_publish_bytes, read_regular_file_bytes
from document_ocr.hashing import (
    canonical_json_bytes,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)
from scripts.r37_rebuild import observe as obs

OUT = obs.ROOT / "resolution_upright"
PARENT_INDEX = "5d6e8956ac9d19eec32cbe852c56851fc57b3d68d2dc848fcf7bf77d7eeeb76f"
PARENT_PIPELINE = "6637d6fe3182d6646c6d07e3441baae3297b5b6ecae67707c038d386bc2913e4"
# Degrees clockwise from the observed PNG, independent of source EXIF or OCR quality.
CLOCKWISE = {
    "3052311113c9b12a9adf37bd327b0129cf639bd3c6a69a8e22bdaf0fbc4a28dc": 90,
    "05c263b8111701a152944424596acc555b880e0aec9966cba0611d07a4ebeb41": 270,
    "d0feaf959e41e9b33077bf488a0176d02158b233afec64569c4d2a8a363bdf88": 90,
}


def parents():
    data = read_regular_file_bytes(obs.OUT / "manifest.jsonl")
    if sha256_bytes(data) != PARENT_INDEX:
        raise ValueError("unexpected parent observation inventory")
    jobs = {}
    for row in map(json.loads, data.splitlines()):
        digest = row["raster_sha256"]
        if digest not in CLOCKWISE:
            continue
        job = obs.Job(Path(row["source_path"]), row["sha256"], "image", "image", 1, 0, obs.OUT)
        if digest in jobs or obs.verify(job, PARENT_PIPELINE) != row:
            raise ValueError("duplicate or inconsistent parent observation")
        if sha256_file(job.path) != job.sha256:
            raise ValueError("parent source changed")
        jobs[digest] = job
    if jobs.keys() != CLOCKWISE.keys():
        raise ValueError("incomplete set of upright parents")
    return sorted(jobs.values(), key=lambda job: job.sha256)


def turn(data, clockwise):
    # Pillow names its exact, interpolation-free transposes counterclockwise.
    direction = {90: Image.Transpose.ROTATE_270, 270: Image.Transpose.ROTATE_90}
    if clockwise not in direction:
        raise ValueError("expected an explicit quarter turn")
    with Image.open(io.BytesIO(data)) as original:
        if original.format != "PNG" or original.mode != "RGB" or original.n_frames != 1:
            raise ValueError("expected a single RGB observation PNG")
        upright = original.transpose(direction[clockwise])
    out = io.BytesIO()
    upright.save(out, format="PNG")
    png = out.getvalue()
    return png, {
        "renderer_name": "Pillow.transpose",
        "input_raster_sha256": sha256_bytes(data),
        "clockwise_degrees": clockwise,
        "raster_width_px": upright.width,
        "raster_height_px": upright.height,
        "raster_sha256": sha256_bytes(png),
    }


def measurements(result):
    lines = result["lines"]
    nonblank = [line for line in lines if line["text"].strip()]
    if not nonblank:
        raise ValueError("empty OCR result")
    return {
        "width": result["width"],
        "height": result["height"],
        "lines": len(lines),
        "nonblank_lines": len(nonblank),
        "alphanumeric_chars": sum(c.isalnum() for line in lines for c in line["text"]),
        "mean_nonblank_score": statistics.fmean(line["recognition_score"] for line in nonblank),
    }


def publish(path, expected, verify_only):
    if verify_only:
        if read_regular_file_bytes(path) != expected:
            raise ValueError(f"upright replay differs at {path.name}")
    else:
        atomic_publish_bytes(path, expected)


def observe(parent, fingerprint, settings, verify_only):
    parent_data = read_regular_file_bytes(parent.file("pages", "json"))
    prior = json.loads(parent_data)
    digest = prior["raster_sha256"]
    source = read_regular_file_bytes(parent.file("rasters", "png"))
    if sha256_bytes(source) != digest:
        raise ValueError("parent raster changed")
    png, raster = turn(source, CLOCKWISE[digest])
    job = replace(parent, output=OUT)
    publish(job.file("rasters", "png"), png, verify_only)
    path = job.file("pages", "json")
    if not verify_only and not path.exists():
        obs.recognize(job, raster, fingerprint, settings)
    row = obs.verify(job, fingerprint)
    page = json.loads(read_regular_file_bytes(path))
    if page["raster"] != raster or page["native"]["input_path"] != page["raster_path"]:
        raise ValueError("upright coordinate frame mismatch")
    return {
        **row,
        "clockwise_degrees": raster["clockwise_degrees"],
        "input_raster_sha256": digest,
        "parent_page_sha256": sha256_bytes(parent_data),
        "parent_pipeline_fingerprint": prior["pipeline_fingerprint"],
        "raster_path": page["raster_path"],
        "result_sha256": canonical_json_sha256(page["result"]),
        "before": measurements(prior["result"]),
        "after": measurements(page["result"]),
    }


def run(verify_only):
    jobs = parents()
    config = obs.load_config(obs.CONFIG)
    pins = obs.provenance(config)
    if canonical_json_sha256(pins) != PARENT_PIPELINE:
        raise ValueError("installed PP-OCRv6 pipeline differs from the original observations")
    obs.verify_pipeline(obs.OUT, PARENT_PIPELINE, pins)
    pipeline = {
        "parent_pipeline": pins,
        "parent_manifest_sha256": PARENT_INDEX,
        "driver_sha256": sha256_file(Path(__file__)),
        "clockwise_by_input_raster_sha256": CLOCKWISE,
    }
    fingerprint = canonical_json_sha256(pipeline)
    publish(OUT / "pipeline.json", canonical_json_bytes(pipeline) + b"\n", verify_only)
    rows = [observe(job, fingerprint, config.paddle, verify_only) for job in jobs]
    data = b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
    publish(OUT / "manifest.jsonl", data, verify_only)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    rows = run(args.verify_only)
    print(
        json.dumps(
            {
                "verify_only": args.verify_only,
                "measurements": [{k: row[k] for k in ("before", "after")} for row in rows],
                "elapsed_seconds": time.monotonic() - start,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
    )


if __name__ == "__main__":
    main()
