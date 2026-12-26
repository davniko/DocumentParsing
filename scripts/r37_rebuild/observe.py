"""Collect original-order PP-OCRv6 evidence for the R37 rebuild review cohorts.

Run from repository root with the pinned Paddle environment and PYTHONPATH=src:.
A priority file contains one eligible source SHA-256 per line. Selection never
overrides a protected cohort. Existing observations are verified before resume.
"""

from __future__ import annotations

import argparse
import atexit
import fcntl
import io
import json
import multiprocessing
import os
import resource
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageOps, ImageSequence

from document_ocr.atomic import (
    atomic_publish_bytes,
    atomic_write_bytes,
    atomic_write_json,
    read_regular_file_bytes,
)
from document_ocr.hashing import (
    canonical_json_bytes,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)
from document_ocr.paddle_ocr.backend import (
    PaddleBackend,
    model_identity,
    normalize_result,
    runtime_identity,
)
from document_ocr.paddle_ocr.config import load_config
from document_ocr.renderer import render_page

ROOT = Path("data/corpora/r37-generator-rebuild-20261222")
OUT = ROOT / "observations"
CONFIG = Path("configs/paddle_ocr.all_originals.local.yaml")
CACHES = (
    "filtered-bl-swb-max5-1918-ppocr6-v1",
    "untapped-bl-swb-v4-clipped5-ppocr6-v1",
)
ORDER = ("maritime", "dummy", "image", "other")
EXCLUDED = frozenset({"train", "val", "hard", "held", "protected"})
SCRIPT = Path("scripts/r37_rebuild/observe.py")
ENGINE = None


@dataclass(frozen=True)
class Job:
    path: Path
    sha256: str
    cohort: str
    format: str
    pages: int
    page_index: int
    output: Path

    def file(self, folder, ext):
        return self.output / folder / self.sha256 / f"{self.page_index + 1:06}.{ext}"

    def identity(self):
        return {
            "sha256": self.sha256,
            "source_path": str(self.path),
            "cohort": self.cohort,
            "format": self.format,
            "pages": self.pages,
            "page_index": self.page_index,
        }


def select(manifests, cohorts, priority, output):
    seen = set()
    jobs = []
    for path in manifests:
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            digest = row["sha256"]
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"invalid source sha256 in {path}")
            if digest in seen:
                raise ValueError(f"duplicate source across roles or origins: {digest}")
            seen.add(digest)
            if row["cohort"] in EXCLUDED:
                continue
            if row["cohort"] not in ORDER:
                raise ValueError(f"unknown source cohort: {digest}")
            if row["cohort"] not in cohorts and digest not in priority:
                continue
            if row["format"] not in ("pdf", "image"):
                if row["format"] in ("spreadsheet", "unreadable") and row["pages"] == 0:
                    continue
                raise ValueError(f"invalid media type: {digest}")
            n = row["pages"]
            if type(n) is not int or n < 1:
                raise ValueError(f"invalid page count: {digest}")
            source = Path(row["path"])
            if not source.resolve(strict=True).is_relative_to(path.parent.resolve()):
                raise ValueError(f"source outside manifest tree: {source}")
            for i in range(n):
                jobs.append(Job(source, digest, row["cohort"], row["format"], n, i, output))
    missing = priority.difference(j.sha256 for j in jobs)
    if missing:
        raise ValueError(f"ineligible priority IDs: {sorted(missing)}")
    if not jobs:
        raise ValueError("no eligible pages")
    return sorted(
        jobs,
        key=lambda j: (ORDER.index(j.cohort), j.sha256 not in priority, j.sha256, j.page_index),
    )


def provenance(config):
    return {
        "settings": config.paddle.model_dump(),
        "raster": config.raster.model_dump(exclude={"max_pages_per_document", "max_pdf_bytes"}),
        "bounds": "manifest page count and verified original byte length",
        "image_frame": "EXIF display, composite on white, shrink to raster edge cap with Lanczos",
        "runtime": runtime_identity(),
        "models": model_identity(config.paddle),
        "code": {
            str(p): sha256_file(p)
            for p in [
                SCRIPT,
                Path("src/document_ocr/renderer.py"),
                Path("src/document_ocr/paddle_ocr/backend.py"),
                Path("src/document_ocr/paddle_ocr/config.py"),
                Path("src/document_ocr/hashing.py"),
            ]
        },
    }


def archive_pipeline(output, pins):
    fingerprint = canonical_json_sha256(pins)
    root = output / "pipelines" / fingerprint
    source = SCRIPT.read_bytes()
    if sha256_bytes(source) != pins["code"][str(SCRIPT)]:
        raise ValueError("observation driver changed during startup")
    atomic_publish_bytes(root / "source.py.txt", source)
    atomic_publish_bytes(root / "pipeline.json", canonical_json_bytes(pins) + b"\n")
    return fingerprint


def verify_pipeline(output, fingerprint, current):
    """Keep immutable per-page driver versions while requiring the same OCR contract."""
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("invalid pipeline fingerprint")
    root = output / "pipelines" / fingerprint
    archived = json.loads(read_regular_file_bytes(root / "pipeline.json"))
    if canonical_json_sha256(archived) != fingerprint:
        raise ValueError("invalid archived pipeline identity")
    if sha256_file(root / "source.py.txt") != archived["code"][str(SCRIPT)]:
        raise ValueError("driver archive hash mismatch")
    # Driver changes can alter scheduling or supported media. Runtime, models,
    # rendering, normalization and feature settings must still match exactly.
    archived["code"][str(SCRIPT)] = current["code"][str(SCRIPT)]
    if archived != current:
        raise ValueError("different observation contract, cannot append")


def verified_artifact(root, entry):
    path = root / entry["path"]
    if path.resolve(strict=True) != path.absolute() or not path.is_relative_to(root):
        raise ValueError(f"invalid cached path {path}")
    payload = read_regular_file_bytes(path)
    if len(payload) != entry["size_bytes"] or sha256_bytes(payload) != entry["sha256"]:
        raise ValueError(f"cached artifact mismatch at {path}")
    return payload


def index_cache(root, identity):
    manifest = json.loads((root / "manifest.json").read_bytes())
    files = {f["path"]: f for f in manifest["artifacts"]}
    pinned = json.loads(verified_artifact(root, files["provenance.json"]))
    fingerprint = pinned.pop("pipeline_fingerprint")
    if fingerprint != manifest["pipeline_fingerprint"] or fingerprint != canonical_json_sha256(
        pinned
    ):
        raise ValueError(f"invalid pipeline fingerprint at {root}")
    if pinned["inventory_sha256"] != files["inventory.json"]["sha256"]:
        raise ValueError(f"inventory not bound to legacy provenance at {root}")
    inventory = json.loads(verified_artifact(root, files["inventory.json"]))
    for key in ("runtime", "models"):
        if pinned[key] != identity[key]:
            raise ValueError(f"incompatible {key} at {root}")
    if pinned["config"]["paddle"] != identity["settings"]:
        raise ValueError(f"incompatible paddle settings at {root}")
    for path, digest in identity["code"].items():
        if path.startswith("src/") and pinned["code"][path] != digest:
            raise ValueError(f"incompatible {path} at {root}")
    lookup = {}
    for doc in inventory["documents"]:
        digest = doc["source_sha256"]
        for i in range(doc["page_count"] or 0):
            rel = f"pages/pdf_{digest}/{i + 1:06}.json"
            lookup[digest, i] = (root, fingerprint, files[rel], doc["page_count"])
    return lookup


def cached_native(job, cache, raster):
    root, fingerprint, page_file, count = cache
    record = json.loads(verified_artifact(root, page_file))
    if (
        record["pipeline_fingerprint"] != fingerprint
        or record["source_sha256"] != job.sha256
        or record["document_id"] != f"pdf_{job.sha256}"
        or record["page_index"] != job.page_index
        or count != job.pages
    ):
        raise ValueError("legacy page identity mismatch")
    old = record["result"]
    artifacts = {f["path"]: f for f in record["artifacts"]}
    image = artifacts[old["coordinate_image_path"]]
    if (
        old["coordinate_frame"] != "rendered_page"
        or image["sha256"] != raster["raster_sha256"]
        or image["sha256"] != old["coordinate_image_sha256"]
        or image["sha256"] != record["raster"]["raster_sha256"]
        or old["width"] != raster["raster_width_px"]
        or old["height"] != raster["raster_height_px"]
    ):
        raise ValueError("legacy coordinate image differs from new render")
    verified_artifact(root, image)
    original = artifacts[old["native_path"]]
    if original["sha256"] != old["native_sha256"]:
        raise ValueError("legacy native result hash mismatch")
    native = json.loads(verified_artifact(root, original))
    normalized = normalize_result(native, old["width"], old["height"])
    if any(old[key] != val for key, val in normalized.items()):
        raise ValueError("legacy normalized evidence differs from native")
    return native, {
        "mode": "verified_cache",
        "pipeline_fingerprint": fingerprint,
        "page_sha256": page_file["sha256"],
        "native_file_sha256": original["sha256"],
        "root": str(root),
    }


def render(job, config):
    path = job.file("rasters", "png")
    if job.format == "pdf":
        bounds = config.model_copy(
            update={"max_pages_per_document": job.pages, "max_pdf_bytes": job.path.stat().st_size}
        )
        page = render_page(job.path.absolute(), job.page_index, path.absolute(), bounds)
        if page.document.page_count != job.pages:
            raise ValueError("PDF page count mismatch")
        return {
            **page.raster.model_dump(exclude={"render_duration_ms"}),
            "physical_page": asdict(page.page),
        }
    with Image.open(job.path) as original:
        if sum(1 for _ in ImageSequence.Iterator(original)) != job.pages:
            raise ValueError("image frame count mismatch")
        original.seek(job.page_index)
        frame = ImageOps.exif_transpose(original).convert("RGBA")
        rgb = Image.new("RGB", frame.size, "white")
        rgb.paste(frame, mask=frame.getchannel("A"))
        rgb.thumbnail((config.max_side_pixels, config.max_side_pixels), Image.Resampling.LANCZOS)
        if rgb.width * rgb.height > config.max_pixels:
            raise ValueError("image pixel limit exceeded")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        data = buf.getvalue()
        atomic_publish_bytes(path, data)
        return {
            "renderer_name": "Pillow",
            "source_pixels": list(original.size),
            "exif_orientation": original.getexif().get(274),
            "display_pixels": list(frame.size),
            "raster_width_px": rgb.width,
            "raster_height_px": rgb.height,
            "raster_sha256": sha256_bytes(data),
        }


def normalized(native, raster):
    return normalize_result(native, raster["raster_width_px"], raster["raster_height_px"])


def commit(job, fingerprint, raster, native, origin):
    payload = {
        **job.identity(),
        "pipeline_fingerprint": fingerprint,
        "raster": raster,
        "raster_sha256": raster["raster_sha256"],
        "raster_path": str(job.file("rasters", "png")),
        "native": native,
        "native_sha256": canonical_json_sha256(native),
        "origin": origin,
        "result": normalized(native, raster),
    }
    data = (
        canonical_json_bytes({**payload, "payload_sha256": canonical_json_sha256(payload)}) + b"\n"
    )
    atomic_publish_bytes(job.file("pages", "json"), data)
    return index_row(job, data, payload)


def index_row(job, data, payload):
    lines = payload["result"]["lines"]
    return {
        **job.identity(),
        "path": str(job.file("pages", "json")),
        "page_sha256": sha256_bytes(data),
        "raster_sha256": payload["raster_sha256"],
        "native_sha256": payload["native_sha256"],
        "mode": payload["origin"]["mode"],
        "lines": len(lines),
        "nonblank_lines": sum(bool(line["text"].strip()) for line in lines),
        "pipeline_fingerprint": payload["pipeline_fingerprint"],
    }


def verify(job, fingerprint, cache=None):
    data = read_regular_file_bytes(job.file("pages", "json"))
    payload = json.loads(data)
    if payload.pop("payload_sha256") != canonical_json_sha256(payload):
        raise ValueError("observation digest mismatch")
    image = job.file("rasters", "png")
    if (
        payload["pipeline_fingerprint"] != fingerprint
        or any(payload[k] != v for k, v in job.identity().items())
        or payload["raster_path"] != str(image)
        or payload["raster_sha256"] != payload["raster"]["raster_sha256"]
        or sha256_file(image) != payload["raster_sha256"]
        or canonical_json_sha256(payload["native"]) != payload["native_sha256"]
        or normalized(payload["native"], payload["raster"]) != payload["result"]
    ):
        raise ValueError("observation provenance or consistency failure")
    if payload["origin"]["mode"] == "verified_cache":
        if cache is None:
            raise ValueError("missing original cache reference")
        native, origin = cached_native(job, cache, payload["raster"])
        if payload["native"] != native or payload["origin"] != origin:
            raise ValueError("cached observation differs from original")
    elif payload["origin"] != {"mode": "gpu"}:
        raise ValueError("unknown observation origin")
    return index_row(job, data, payload)


def prepare(job, config, fingerprint, cache, verify_only):
    before = job.path.stat()
    if sha256_file(job.path) != job.sha256:
        raise ValueError(f"source digest mismatch: {job.path}")
    if job.file("pages", "json").exists() or verify_only:
        return verify(job, fingerprint, cache), None
    raster = render(job, config)
    after = job.path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("source changed during rendering")
    if cache is not None:
        native, origin = cached_native(job, cache, raster)
        return commit(job, fingerprint, raster, native, origin), None
    return None, raster


def recognize(job, raster, fingerprint, settings):
    global ENGINE
    if ENGINE is None:
        # Keep each persistent Paddle worker within the project's 3-worker VRAM budget.
        os.environ.update(
            FLAGS_allocator_strategy="auto_growth",
            FLAGS_fraction_of_gpu_memory_to_use="0.05",
            FLAGS_eager_delete_tensor_gb="0.0",
            FLAGS_fast_eager_deletion_mode="1",
            FLAGS_gpu_memory_limit_mb="5500",
        )
        ENGINE = PaddleBackend(settings)
        atexit.register(ENGINE.close)
    image = job.file("rasters", "png")
    if sha256_file(image) != raster["raster_sha256"]:
        raise ValueError("raster changed before inference")
    (result,) = ENGINE.engine.predict_iter(str(image))
    if "error" in result:
        raise ValueError(f"Paddle OCR failed: {result['error']}")
    h, w = result["doc_preprocessor_res"]["output_img"].shape[:2]
    if (w, h) != (raster["raster_width_px"], raster["raster_height_px"]):
        raise ValueError("unexpected coordinate frame")
    return commit(job, fingerprint, raster, result.json["res"], {"mode": "gpu"})


def snapshot(output, records, errors):
    data = b"".join(canonical_json_bytes(records[k]) + b"\n" for k in sorted(records))
    atomic_write_bytes(output / "manifest.jsonl", data)
    atomic_write_json(output / "failures.json", errors)
    return sha256_bytes(data)


def process(jobs, config, pins, cache, workers, verify_only):
    output = jobs[0].output
    fingerprint = canonical_json_sha256(pins)
    manifest = output / "manifest.jsonl"
    records = {}
    if manifest.exists():
        for line in manifest.read_bytes().splitlines():
            row = json.loads(line)
            key = row["sha256"], row["page_index"]
            if key in records:
                raise ValueError(f"duplicate observation index: {key}")
            records[key] = row
    for version in {r["pipeline_fingerprint"] for r in records.values()}:
        verify_pipeline(output, version, pins)
    failures = output / "failures.json"
    previous = json.loads(failures.read_bytes()) if failures.exists() else []
    errors = {(r["sha256"], r["page_index"]): r for r in previous}
    started = time.monotonic()
    index = 0
    done = 0
    counts = Counter()
    pending = {}
    ctx = multiprocessing.get_context("spawn")
    with (
        ProcessPoolExecutor(config.concurrency.renderer_processes, mp_context=ctx) as cpu,
        ProcessPoolExecutor(workers, mp_context=ctx) as gpu,
    ):
        while index < len(jobs) or pending:
            # Bound on-disk and executor backlog, keeping enough jobs to feed the GPU.
            while index < len(jobs) and len(pending) < workers * config.concurrency.prefetch_pages:
                job = jobs[index]
                index += 1
                previous = records.get((job.sha256, job.page_index))
                version = fingerprint if previous is None else previous["pipeline_fingerprint"]
                future = cpu.submit(
                    prepare,
                    job,
                    config.raster,
                    version,
                    cache.get((job.sha256, job.page_index)),
                    verify_only,
                )
                pending[future] = (job, "render")
            for future in wait(pending, return_when=FIRST_COMPLETED).done:
                job, stage = pending.pop(future)
                key = (job.sha256, job.page_index)
                try:
                    if stage == "render":
                        row, raster = future.result()
                        if row is None:
                            work = gpu.submit(recognize, job, raster, fingerprint, config.paddle)
                            pending[work] = (job, "gpu")
                            continue
                    else:
                        row = future.result()
                    if verify_only and key not in records:
                        raise ValueError("observation missing from manifest")
                    if key in records and row != records[key]:
                        raise ValueError("existing manifest row differs")
                    records[key] = row
                    errors.pop(key, None)
                    counts[row["mode"]] += 1
                except Exception as exc:
                    records.pop(key, None)
                    errors[key] = {**job.identity(), "stage": stage, "error": repr(exc)}
                    print(errors[key], flush=True)
                done += 1
                if done % 50 == 0 or done == len(jobs):
                    elapsed = time.monotonic() - started
                    print(f"{done}/{len(jobs)} pages {counts} in {elapsed:.1f}s", flush=True)
                    if not verify_only:
                        snapshot(output, records, list(errors.values()))
    if errors:
        raise RuntimeError(f"{len(errors)} pages failed, rerun after resolving errors")
    elapsed = time.monotonic() - started
    return {
        "selected_pages": len(jobs),
        "selected_sources": len({j.sha256 for j in jobs}),
        "elapsed_seconds": elapsed,
        "seconds_per_page": elapsed / len(jobs),
        "largest_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "pages": len(records),
        "by_cohort": dict(Counter(r["cohort"] for r in records.values())),
        "by_mode": dict(Counter(r["mode"] for r in records.values())),
        "by_pipeline": dict(Counter(r["pipeline_fingerprint"] for r in records.values())),
        "manifest_sha256": sha256_file(manifest),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", nargs="+", choices=("local", "upstream"), default=["local", "upstream"]
    )
    parser.add_argument("--cohort", nargs="+", choices=ORDER, default=ORDER[:3])
    parser.add_argument("--priority", type=Path)
    parser.add_argument("--priority-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    priority = set(args.priority.read_text().splitlines()) if args.priority else set()
    if args.priority_only:
        if not priority:
            parser.error("--priority-only requires a nonempty --priority file")
        args.cohort = []
    manifests = [ROOT / s / "manifest.jsonl" for s in args.source]
    inputs = {str(p): sha256_file(p) for p in manifests}
    jobs = select(manifests, args.cohort, priority, OUT)
    config = load_config(CONFIG)
    pins = provenance(config)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = {}
        for folder in CACHES:
            lookup = index_cache(Path("artifacts/paddle-ocr") / folder, pins)
            if set(cache).intersection(lookup):
                raise ValueError("ambiguous legacy cache membership")
            cache.update(lookup)
        fingerprint = archive_pipeline(OUT, pins)
        matches = sum((j.sha256, j.page_index) in cache for j in jobs)
        print(f"{len(jobs)} eligible pages, {matches} matching old source records", flush=True)
        summary = process(jobs, config, pins, cache, args.workers, args.verify_only)
        if inputs != {str(p): sha256_file(p) for p in manifests}:
            raise RuntimeError("manifest changed while observing")
        summary.update(
            inputs=inputs,
            pipeline_fingerprint=fingerprint,
            selected_cohorts=args.cohort,
            priority_sha256=sha256_file(args.priority) if args.priority else None,
            workers=args.workers,
            verify_only=args.verify_only,
        )
        print(summary)
        atomic_publish_bytes(
            OUT / "runs" / f"{canonical_json_sha256(summary)}.json",
            canonical_json_bytes(summary) + b"\n",
        )
        atomic_write_json(
            OUT / ("verification.json" if args.verify_only else "summary.json"), summary
        )


if __name__ == "__main__":
    main()
