"""Reconcile the R37 maritime scope against original PDF page numbers.

Run at the repo root, PYTHONPATH=.:src, with environments/paddle-ocr/.venv/bin/python
-m scripts.r37_quality_ocr. --verify-only checks the full selected observations without
inference or writes. To add reviewed clockwise turns, pass --rotations FILE with JSONL
rows containing sha256, page_index (physical, zero-based) and clockwise_degrees (90,
180 or 270 from the original displayed raster). Additional turns are cumulative.

The manifest indexes one result per selected physical page. Read path directly or
as a ZIP member if archive is non-null. Check page_sha256 before decoding result.lines.
Upright line indices and coordinates apply only to that upright raster. No training
approval, bill membership or replacement of historical records is implied.
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import os
import resource
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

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
from scripts.r37_rebuild import observe as obs

ROOT = obs.ROOT
BASE = ROOT / "baseline"
OUT = ROOT / "quality_ocr"
ACQUIRE = OUT / "observations"
PROFILE = "6637d6fe3182d6646c6d07e3441baae3297b5b6ecae67707c038d386bc2913e4"
OBSERVATIONS = "observations/manifest.jsonl"
REVIEW = "intake/baseline_review.jsonl"
# These are release identities. The scope decisions and archive member digests
# are transitively bound through their receipt and summary, respectively.
PINS = {
    "scope_audit/receipt.json": "07df02880f8b7c774642e296533131f75efd86deb507d8839bd90bba8d80a9d0",
    "baseline/summary.json": "959a4d91d8778d0817fb866e405fee80cb2972b3054ab87b164638326697ec25",
    "local/reference.jsonl": "f04fc81086a7f6a21959a175ddcd981c14a8bd02daf56889b242628fa1fc25c7",
    "parser/manifest.jsonl": "a03a39bac27aa50d84d31ead559811b81df03a87d4168d35df3ebba01882f856",
    "upstream/manifest.jsonl": "6a86e6319fc52f827d13daf98787e8f68be9dc0c138a9e879a05e69903761012",
    OBSERVATIONS: "5d6e8956ac9d19eec32cbe852c56851fc57b3d68d2dc848fcf7bf77d7eeeb76f",
    REVIEW: "6864036762b676ff001dedd52928855e7868df52c77bde247b20d7092ac5d70f",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(records, key):
    out = {}
    for item in records:
        k = key(item)
        require(k not in out, f"duplicate identity {k}")
        out[k] = item
    return out


def address(row):
    return row["sha256"], row["page_index"]


def source(row):
    return row["sha256"]


def records(path):
    return map(json.loads, read_regular_file_bytes(path).splitlines())


def verify_hash(path, digest):
    require(not path.is_symlink() and sha256_file(path) == digest, f"hash mismatch {path}")


def inputs():
    pins = dict(PINS)
    for name in ("scope_audit/receipt.json", "baseline/summary.json"):
        verify_hash(ROOT / name, pins[name])
    audit = json.loads((ROOT / "scope_audit/receipt.json").read_bytes())
    for name in ("decisions.jsonl", "historical_checks.jsonl", "expansion_checks.jsonl"):
        pins[f"scope_audit/{name}"] = audit["outputs"][name]
    for name in ("local/manifest.jsonl", "resolution/refinement.jsonl"):
        pins[name] = audit["inputs"][str(ROOT / name)]
    summary = json.loads((BASE / "summary.json").read_bytes())
    pins.update({f"baseline/{k}": v for k, v in summary["checksums"].items()})
    for name, digest in pins.items():
        verify_hash(ROOT / name, digest)
    return pins


def review_turns(extra, eligible):
    turns = {}

    def add(sha, i, angle):
        k = sha, i
        require(type(i) is int and k in eligible, f"ineligible page {k}")
        require(type(angle) is int and angle in (90, 180, 270), "invalid rotation")
        require(k not in turns, f"duplicate turn {k}")
        turns[k] = angle

    for row in records(ROOT / "scope_audit/historical_checks.jsonl"):
        for i, angle in row["review_clockwise_degrees_by_original_index"].items():
            add(row["sha256"], int(i), angle)
    for row in records(ROOT / "scope_audit/expansion_checks.jsonl"):
        add(row["sha256"], row["page_index"], row["review_clockwise_degrees"])
    for row in extra:
        require(set(row) == {"sha256", "page_index", "clockwise_degrees"}, "rotation fields")
        add(*address(row), row["clockwise_degrees"])
    return turns


def historical_plan(bill, doc, review, parser, refs):
    sha = bill["sha256"]
    require(doc["cohort"] == bill["split"] == review["split"] == parser["cohort"], "split")
    require(doc["format"] == "pdf" and parser["pdfium"]["pages"] == doc["pages"], "pages")
    require(doc["cohort"] in ("train", "val"), "outside historical splits")
    observed = indexed(bill["observations_by_page"], lambda r: r["original_index"])
    links = indexed(bill["page_links"], lambda r: r["original_index"])
    require(set(links) <= observed.keys() <= set(range(doc["pages"])), "unknown original")
    require(
        sorted(i for i, p in links.items() if p["attached_ocr_index"] != i)
        == review["wrong_ocr_joins"]
        and parser["reasons"] == review["parser_holds"],
        "historical review drift",
    )
    for i in range(doc["pages"]):
        k = sha, i
        reference = refs[k]
        prior = observed.get(i)
        reasons = []
        if prior is None:
            reasons.append("missing_receipt")
        else:
            changed = prior["raster_sha256"] != reference["raster_sha256"]
            require(changed == (i in review["changed_png"]), "historical raster disagreement")
            if changed:
                reasons.append("changed_pixels" if i in review["changed_pixels"] else "png_only")
            if "native" not in prior:
                reasons.append("missing_native")
            if not prior["nonblank"]:
                reasons.append("empty_receipt")
        job = obs.Job(Path(doc["path"]), sha, bill["split"], "pdf", doc["pages"], i, ACQUIRE)
        yield k, (job, prior, reasons, links.get(i))


def plan(extra):
    docs = indexed(
        (r for pool in ("local", "upstream") for r in records(ROOT / pool / "manifest.jsonl")),
        source,
    )
    bills = indexed(records(BASE / "manifest.jsonl"), source)
    excluded = indexed(records(ROOT / "scope_audit/decisions.jsonl"), source)
    require(len(excluded) == 50 and excluded.keys() <= bills.keys(), "unexpected exclusion set")
    bills = {k: v for k, v in bills.items() if k not in excluded}
    refs = indexed(
        (r for r in records(ROOT / "local/reference.jsonl") if source(r) in bills), address
    )
    parser = indexed(records(ROOT / "parser/manifest.jsonl"), source)
    review = indexed(records(ROOT / REVIEW), source)
    pages = dict(
        pair
        for s, bill in bills.items()
        for pair in historical_plan(bill, docs[s], review[s], parser[s], refs)
    )
    require(pages.keys() == refs.keys(), "historical coverage mismatch")
    candidates = indexed(records(ROOT / OBSERVATIONS), address)
    extension = {
        (source(r), i) for r in records(ROOT / "resolution/refinement.jsonl") for i in r["indices"]
    }
    require(extension <= candidates.keys(), "missing expansion observations")
    turns = review_turns(extra, set(pages) | extension)
    for s, i in turns.keys() - pages.keys():
        r = candidates[s, i]
        doc = docs[s]
        require(
            s not in excluded
            and r["cohort"] == doc["cohort"] in obs.ORDER
            and doc["pages"] == r["pages"]
            and doc["path"] == r["source_path"]
            and doc["format"] == r["format"]
            and 0 <= i < r["pages"],
            "invalid expansion identity",
        )
        job = obs.Job(Path(doc["path"]), s, r["cohort"], r["format"], r["pages"], i, obs.OUT)
        pages[s, i] = job, None, [], None
        refs[s, i] = r
    return pages, bills, refs, parser, turns


def measures(result):
    lines = result["lines"]
    return {
        "width": result["width"],
        "height": result["height"],
        "lines": len(lines),
        "nonblank_lines": sum(bool(line["text"].strip()) for line in lines),
        "alphanumeric_chars": sum(c.isalnum() for line in lines for c in line["text"]),
        "result_sha256": canonical_json_sha256(result),
    }


def archived(job, bill, prior, ref, z, members):
    # The clipped PDF can have a different file hash. Only reuse its precise
    # original ordinal when rendering the full source gave the identical PNG.
    def member(path):
        item = members[path]
        data = z.read(path)
        require(item["location"] == Path(z.filename).name, "wrong archive")
        require(sha256_bytes(data) == item["sha256"], "archive member mismatch")
        return json.loads(data)

    path = prior["receipt"]
    page = member(path)
    result = page["result"]
    staged = bill["staged_sha256"]
    raster = ref["raster_sha256"]
    require(
        page["source_sha256"] == staged
        and page["document_id"] == f"pdf_{staged}"
        and page["page_index"] == prior["original_index"] == job.page_index
        and result["coordinate_frame"] == "rendered_page"
        and result["coordinate_image_sha256"] == raster == page["raster"]["raster_sha256"]
        and prior["raster_sha256"] == raster,
        "archive source, ordinal or raster mismatch",
    )
    base = Path(path).parents[2]
    native = member(prior["native"])
    require(
        prior["native"] == str(base / result["native_path"])
        and members[prior["native"]]["sha256"] == result["native_sha256"],
        "native binding",
    )
    normalized = obs.normalize_result(native, ref["width"], ref["height"])
    require(all(result[name] == value for name, value in normalized.items()), "native mismatch")
    stats = measures(result)
    require(stats["nonblank_lines"] == prior["nonblank"], "archive count")
    return {
        **job.identity(),
        **stats,
        "path": path,
        "archive": str(z.filename),
        "page_sha256": members[path]["sha256"],
        "raster_path": str(base / result["coordinate_image_path"]),
        "raster_sha256": raster,
        "mode": "archive",
        "pipeline_fingerprint": page["pipeline_fingerprint"],
        "native_sha256": canonical_json_sha256(native),
        "native_member": prior["native"],
        "staged_sha256": staged,
    }


def observation(job, entry):
    path = job.file("pages", "json")
    raw = read_regular_file_bytes(path)
    payload = json.loads(raw)
    require(
        sha256_bytes(raw) == entry["page_sha256"]
        and all(entry[k] == v for k, v in job.identity().items())
        and obs.index_row(job, raw, payload) == entry,
        "observation identity mismatch",
    )
    return {
        **entry,
        **measures(payload["result"]),
        "raster_path": payload["raster_path"],
        "archive": None,
        "archive_sha256": None,
    }


def transpose(png, degrees):
    direction = {
        90: Image.Transpose.ROTATE_270,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_90,
    }
    require(type(degrees) is int and degrees in direction, "invalid rotation")
    with Image.open(io.BytesIO(png)) as im:
        require(im.mode == "RGB" and im.format == "PNG" and im.n_frames == 1, "invalid PNG")
        upright = im.transpose(direction[degrees])
    buf = io.BytesIO()
    upright.save(buf, format="PNG")
    data = buf.getvalue()
    return data, {
        "renderer_name": "Pillow.transpose",
        "input_raster_sha256": sha256_bytes(png),
        "clockwise_degrees": degrees,
        "raster_width_px": upright.width,
        "raster_height_px": upright.height,
        "raster_sha256": sha256_bytes(data),
    }


def upright(job, prior, degrees, fingerprint, settings, verify_only):
    job = replace(job, output=OUT / "upright" / fingerprint / str(degrees))
    png, raster = transpose(read_regular_file_bytes(Path(prior["raster_path"])), degrees)
    require(raster["input_raster_sha256"] == prior["raster_sha256"], "rotation parent mismatch")
    target = job.file("rasters", "png")
    if not verify_only:
        atomic_publish_bytes(target, png)
        if not job.file("pages", "json").exists():
            obs.recognize(job, raster, fingerprint, settings)
    entry = obs.verify(job, fingerprint)
    payload = json.loads(read_regular_file_bytes(job.file("pages", "json")))
    require(
        payload["raster"] == raster and payload["native"]["input_path"] == str(target),
        "upright coordinates",
    )
    return {
        **observation(job, entry),
        "parent": prior,
        "input_raster_sha256": prior["raster_sha256"],
        "parent_page_sha256": prior["page_sha256"],
    }


def acquire(pages, config, pins, workers, verify_only):
    cache = {}
    for name in obs.CACHES:
        extra = obs.index_cache(Path("artifacts/paddle-ocr") / name, pins)
        require(cache.keys().isdisjoint(extra), "ambiguous cache identities")
        cache.update(extra)
    jobs = [job for job, _, reasons, _ in pages.values() if reasons]
    fp = canonical_json_sha256(pins)
    if not verify_only:
        obs.archive_pipeline(ACQUIRE, pins)
    obs.verify_pipeline(ACQUIRE, fp, pins)
    matches = {
        k: cache[k]
        for k, (job, prior, reasons, _) in pages.items()
        if reasons and prior is None and k in cache and cache[k][3] == job.pages
    }
    manifest = ACQUIRE / "manifest.jsonl"
    selected = {(j.sha256, j.page_index) for j in jobs}
    if manifest.exists():
        existing = indexed(records(manifest), address)
        require(existing.keys() <= selected, "unrequested observations")
        # A complete immutable sub-run needs verification only, even when adding turns.
        if existing.keys() == selected:
            verify_only = True
    report = obs.process(jobs, config, pins, matches, workers, verify_only)
    entries = indexed(records(manifest), address)
    require(
        entries.keys() == selected
        and all(r["pipeline_fingerprint"] == fp for r in entries.values()),
        "incomplete or incompatible observation set",
    )
    print("New observations", report, flush=True)
    return entries, cache


def assemble(pages, bills, refs, turns, entries, cache, pins, hashes):
    members = indexed(records(BASE / "index.jsonl"), lambda r: r["source"])
    output = {}
    # Filesystem latency dominates parallel source/raster hash checks. Archive
    # reads stay sequential so the compressed pages never accumulate in memory.
    with ThreadPoolExecutor(4) as pool:
        checks = [
            pool.submit(verify_hash, p, s)
            for s, p in {(j.sha256, j.path) for j, _, _, _ in pages.values()}
        ]
        for split in ("train", "val"):
            with ZipFile(BASE / f"pages-{split}.zip") as z:
                for k, (job, prior, reasons, _) in pages.items():
                    if job.cohort != split:
                        continue
                    bill = bills[job.sha256]
                    if reasons:
                        row = observation(job, entries[k])
                    else:
                        row = archived(job, bill, prior, refs[k], z, members)
                        row["archive_sha256"] = hashes[f"baseline/pages-{split}.zip"]
                        checks.append(
                            pool.submit(verify_hash, Path(row["raster_path"]), row["raster_sha256"])
                        )
                    require(row["raster_sha256"] == refs[k]["raster_sha256"], "wrong PNG")
                    if prior:
                        row["prior_page_sha256"] = members[prior["receipt"]]["sha256"]
                    output[k] = row
        for k in turns.keys() - output.keys():
            job, _, _, _ = pages[k]
            ref = refs[k]
            obs.verify_pipeline(obs.OUT, ref["pipeline_fingerprint"], pins)
            require(
                obs.verify(job, ref["pipeline_fingerprint"], cache.get(k)) == ref, "invalid parent"
            )
            output[k] = observation(job, ref)
        for check in checks:
            check.result()
    require(output.keys() == pages.keys(), "incomplete pages")
    return output


def line_bytes(rows):
    return b"".join(canonical_json_bytes(r) + b"\n" for r in rows)


def merge_rotations(prior, requested):
    turns = indexed(prior, address)
    for k, r in indexed(requested, address).items():
        require(turns.setdefault(k, r) == r, "conflicting review angle")
    return [turns[k] for k in sorted(turns)]


def run(verify_only, rotations, workers):
    hashes = inputs()
    summary_path = OUT / "summary.json"
    previous = json.loads(summary_path.read_bytes()) if summary_path.exists() else None
    extra = previous["extra_rotations"] if previous else []
    if rotations:
        extra = merge_rotations(extra, records(rotations))
    pages, bills, refs, parser, turns = plan(extra)
    config = obs.load_config(obs.CONFIG)
    pins = obs.provenance(config)
    require(canonical_json_sha256(pins) == PROFILE, "different PP-OCRv6 profile")
    entries, cache = acquire(pages, config, pins, workers, verify_only)
    output = assemble(pages, bills, refs, turns, entries, cache, pins, hashes)
    # Bind the transform contract separately from the review list. New turns
    # cannot change a previous page's transform or require re-running its OCR.
    pipeline = {"base_pipeline": pins, "driver_sha256": sha256_file(Path(__file__))}
    fingerprint = canonical_json_sha256(pipeline)
    for k, degrees in sorted(turns.items()):
        output[k] = upright(
            pages[k][0], output[k], degrees, fingerprint, config.paddle, verify_only
        )
    for k, row in output.items():
        _, _, reasons, link = pages[k]
        if link is not None and link["attached_ocr_index"] != k[1]:
            reasons = [*reasons, "wrong_ocr_join"]
        if k in turns:
            reasons = [*reasons, "reviewed_rotation"]
        row.update(
            clockwise_degrees=turns.get(k, 0),
            parser_holds=parser[k[0]]["reasons"] if row["format"] == "pdf" else [],
            reasons=reasons,
            compiled_index=link["compiled_index"] if link else None,
            attached_ocr_index=link["attached_ocr_index"] if link else None,
            training_approved=False,
        )
    payload = line_bytes(output[k] for k in sorted(output))
    summary = {
        "inputs": hashes,
        "extra_rotations": extra,
        "pipeline": pipeline,
        "manifest_sha256": sha256_bytes(payload),
        "observations_sha256": sha256_file(ACQUIRE / "manifest.jsonl"),
        "pages": len(output),
        "historical_sources": len(bills),
        "rotations": len(turns),
        "empty_pages": sum(r["nonblank_lines"] == 0 for r in output.values()),
        "parser_hold_pages": sum(bool(r["parser_holds"]) for r in output.values()),
        "by_mode": dict(Counter(r["mode"] for r in output.values())),
        "by_reason": dict(Counter(t for row in output.values() for t in row["reasons"])),
        "training_approved": False,
    }
    target = OUT / "manifest.jsonl"
    history = OUT / "history" / f"{summary['manifest_sha256']}.jsonl"
    if verify_only or (previous and extra == previous["extra_rotations"]):
        require(
            previous == summary
            and read_regular_file_bytes(target) == payload
            and read_regular_file_bytes(history) == payload,
            "quality release mismatch",
        )
    else:
        if previous:
            verify_hash(target, previous["manifest_sha256"])
        atomic_publish_bytes(history, payload)
        atomic_write_bytes(target, payload)
        atomic_write_json(summary_path, summary)
    return {k: v for k, v in summary.items() if k not in ("inputs", "extra_rotations", "pipeline")}


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true")
    group.add_argument("--rotations", type=Path)
    args = ap.parse_args()
    start = time.monotonic()
    if not args.verify_only:
        OUT.mkdir(exist_ok=True)
    with (OUT / "summary.lock").open("rb" if args.verify_only else "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = run(args.verify_only, args.rotations, args.workers)
    print(
        report,
        "seconds",
        round(time.monotonic() - start, 1),
        "rss KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
