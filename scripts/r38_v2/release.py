"""Publish a separately pinned, replayable conditional learning release."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
from collections import Counter, deque
from contextlib import nullcontext
from pathlib import Path

import cv2

from scripts.r38_supervision.store import ROOT, address, check, encode, read_checked, sha

from . import contract as c
from . import project, readback, reader, refinement, review_evidence
from .coverage import Coverage
from .source import RECEIPTS, Page, Source

DEST = ROOT / "ml-release-12823-v2"
_SOURCE: Source


def _code():
    return {f.name: sha(f.read_bytes()) for f in Path(__file__).parent.glob("*.py")}


def _context(page):
    ctx = page.source.context.get(page.key)
    if ctx is None:
        return None
    ids = ctx["region_ids"]
    check(
        page.ml is not None
        and ctx["target_sha256"] == page.index["target"]["sha256"]
        and ctx["local_proof_sha256"] == page.local_index["trace"]["sha256"]
        and all(ctx[k] == page.manifest[k] for k in c.INDEX_FIELDS)
        and ctx["component_context_approved"] is ctx["source_role_mask"] is True
        and ctx["source_role"] == "cover_bl"
        and ids
        and len(ids) == len(set(ids))
        and set(ids) <= set(page.ml["targets"]["region_order"]),
        "Invalid scoped component context",
    )
    return dict(parent_sha256=sha(encode(ctx)), source_role=ctx["source_role"], region_ids=ids)


def _worker(source):
    global _SOURCE
    _SOURCE = source


def _one(key):
    page = Page(_SOURCE, key)
    payload, trace = project.project(page)
    if payload is None:
        check(page.ml is None, "Lost an issued page")
        return key, None, None
    payload.update({k: page.manifest[k] for k in c.INDEX_FIELDS})
    payload["component_context"] = _context(page)
    return key, encode(payload), encode(trace)


def _jobs(source, workers):
    check(0 < workers <= len(os.sched_getaffinity(0)), "Invalid worker count")
    if workers == 1:
        _worker(source)
        yield from map(_one, source.keys)
        return
    # Inherit read-only indices once. The shared store uses positional reads.
    for attr in ("db", "xf", "vec", "cells", "proposals", "attributes"):
        getattr(source, attr)
    with mp.get_context("fork").Pool(workers, _worker, (source,)) as pool:
        yield from pool.imap(_one, source.keys, chunksize=8)


def _append(stream, raw):
    ref = dict(offset=stream.tell(), length=len(raw), sha256=sha(raw))
    check(stream.write(raw) == len(raw), "Short write")
    return ref


def _write(root, source, workers):
    jobs = iter(_jobs(source, workers))
    eligible = set(source.keys)
    with (
        (root / "index.jsonl").open("xb") as index,
        (root / "fields.jsonl").open("xb") as fields,
        (root / "evidence.jsonl").open("xb") as evidence,
    ):
        for key, parent in source.index.items():
            item = {k: parent[k] for k in c.INDEX_FIELDS}
            item.update(
                role=source.manifests[key]["role"],
                source_scope=parent["scope"],
                training_approved=False,
                target=None,
                trace=None,
            )
            if key in eligible:
                result, raw, proof = next(jobs)
                check(result == key, "Ordering failure")
                if raw:
                    item.update(target=_append(fields, raw), trace=_append(evidence, proof))
            index.write(encode(item))
        check(next(jobs, None) is None, "Excess outputs")


def _take(stream, ref):
    check(stream.tell() == ref["offset"], "Broken shard offsets")
    raw = stream.readline()
    check(len(raw) == ref["length"] and sha(raw) == ref["sha256"], "Incorrect record hash")
    item = json.loads(raw)
    check(encode(item) == raw, "Noncanonical record")
    return item


def _check_row(key, item, proof):
    page = Page(_SOURCE, key)
    check(item["component_context"] == _context(page), "Detached component context")
    readback.validate(page, item, proof)


def _audit(root, source, workers):
    # Keep one sequential, ordered shard reader. Bound outstanding independent
    # source checks to one processing wave and one queued wave. No per-page
    # image, PDF evidence or measurement needs to cross a process boundary.
    pending = deque()
    pool_context = (
        mp.get_context("fork").Pool(workers, _worker, (source,)) if workers > 1 else nullcontext()
    )
    if workers == 1:
        _worker(source)
    stats = Coverage()
    counts = Counter()
    blocked = {
        row["split_group_id"]
        for row in source.manifests.values()
        if row["annotation_lane"] in {"validation", "transfer_reserve", "acceptance_reserve"}
    }
    protected_forms = {
        row["isolation_group_id"]
        for row in source.manifests.values()
        if row["annotation_lane"] in {"validation", "transfer_reserve", "acceptance_reserve"}
    }
    lanes = {}
    allowed = set(source.keys)
    with (
        pool_context as pool,
        (root / "index.jsonl").open("rb", buffering=1 << 20) as index,
        (root / "fields.jsonl").open("rb", buffering=1 << 20) as fields,
        (root / "evidence.jsonl").open("rb", buffering=1 << 20) as evidence,
    ):
        for raw, (key, base) in zip(index, source.index.items(), strict=True):
            row = json.loads(raw)
            check(
                encode(row) == raw
                and address(row) == key
                and row["training_approved"] is False
                and row["role"] == source.manifests[key]["role"]
                and row["source_scope"] == base["scope"]
                and all(row[k] == base[k] for k in c.INDEX_FIELDS),
                "Changed membership or permission",
            )
            if row["target"] is None:
                check(
                    row["trace"] is None and base["target"] is None and key not in source.context,
                    "Lost supervision or orphan trace",
                )
                counts["held" if key in allowed else "excluded"] += 1
                continue
            check(
                key in allowed and row["split_group_id"] not in blocked, "Protected page or group"
            )
            group, lane = row["isolation_group_id"], row["annotation_lane"]
            check(
                lanes.setdefault(group, lane) == lane
                and (lane != "development" or group not in protected_forms),
                "Development overlaps protected or known forms",
            )
            item = _take(fields, row["target"])
            proof = _take(evidence, row["trace"])
            reader._validate(item, row)
            if pool:
                pending.append(pool.apply_async(_check_row, (key, item, proof)))
                if len(pending) == 2 * workers:
                    pending.popleft().get()
            else:
                _check_row(key, item, proof)
            counts[item["scope"]] += 1
            if item["component_context"]:
                counts["component_cells"] += len(item["component_context"]["region_ids"])
            stats.add(row, item["targets"], proof["changes"])
        check(not fields.read(1) and not evidence.read(1), "Orphaned output bytes")
        for result in pending:
            result.get()
    check(
        counts["conditional"] + counts["localized"] == 2494 and counts["excluded"] == 748,
        "Approval drift",
    )
    (root / "coverage.csv").write_bytes(stats.csv())
    return {**stats.summary(), **counts}


def _digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish(root, mode, workers):
    check(mode in ("build", "verify", "check"), "Invalid release action")
    if mode == "build":
        check(not root.exists(), "Existing release must remain unchanged")
    cv2.setNumThreads(1)
    code = _code()
    source = Source()
    reviews = refinement.review_inputs()
    with tempfile.TemporaryDirectory(prefix=".r38-v2-", dir=root.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        _write(stage, source, workers)
        counts = _audit(stage, source, workers)
        for name, digest in reviews.items():
            check(_digest(review_evidence.DIRECTORY / name) == digest, "Changed review input")
        check(_code() == code, "Source changed during build")
        files = {f.name: _digest(f) for f in stage.iterdir()}
        summary = dict(
            protocol=c.PROTOCOL,
            receipts_sha256=RECEIPTS,
            review_inputs=reviews,
            code=code,
            files=files,
            counts=counts,
            use="observed_fields_only",
            field_supervision_approved=True,
            **dict.fromkeys(c.DENIED, False),
        )
        record = encode(summary)
        (stage / "summary.json").write_bytes(record)
        if mode == "build":
            check(not root.exists(), "Concurrent publication")
            stage.rename(root)
        elif mode == "verify":
            check(
                {f.name for f in root.iterdir()} == set(files) | {"summary.json"},
                "Unexpected release contents",
            )
            read_checked(root / "summary.json", sha(record))
            for file, digest in files.items():
                check(_digest(root / file) == digest, "Published shard differs from replay")
        return dict(mode=mode, summary_sha256=sha(record), counts=counts)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "build", "verify"))
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(_publish(DEST, args.mode, args.workers), sort_keys=True))
