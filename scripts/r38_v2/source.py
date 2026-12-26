"""Authenticated, read-only access to the corrected R38 release and its witnesses."""

import hashlib
import json
import os
from functools import cached_property, lru_cache
from pathlib import Path

from scripts.r38_supervision import acquire, frames, native, vectors
from scripts.r38_supervision.store import ROOT, address, check, read_checked, sha

RECEIPTS = "3a7875f7e866ae9147b2fd0e952b6c2a6e62b597b94de6873ff388673cd2c0af"
BASE = "ml-release"
LANES = ("development", "known_form")
IDENTITY = (
    "annotation_lane",
    "logical_index",
    "pdf_id",
    "isolation_group_id",
    "proposal_sha256",
    "split",
    "split_group_id",
)


def _root(stage):
    return ROOT / f"{stage}-12823"


@lru_cache(maxsize=32)
def _stream(stage, name):
    # Reuse the current shard of each stage. pread does not share a seek position.
    return (_root(stage) / name).open("rb", buffering=0)


def _metadata():
    raw = read_checked(ROOT / "checkpoint-12823/independent/RECEIPTS.txt", RECEIPTS)
    pins = dict(line.split() for line in raw.decode().splitlines())
    info = {}
    code = {}
    for name in (
        "ml-postflight",
        BASE,
        "allocation-release",
        "local-release",
        "dataset",
        "extraction",
        "audit",
        "observations",
        "component-context",
    ):
        item = json.loads(read_checked(_root(name) / "summary.json", pins[name]))
        for parent, digest in item["parents"].items():
            if parent.endswith("-12823"):
                check(pins[parent[:-6]] == digest, "Changed release ancestry")
        for path, digest in item["code"].items():
            check(code.setdefault(path, digest) == digest, "Inconsistent source pin")
        info[name] = item
    for path, digest in code.items():
        read_checked(Path(path), digest)
    for stage in ("native", "frames", "vectors"):
        read_checked(ROOT / stage / "summary.json", info["extraction"]["parents"][stage])
    return info


def eligible(record):
    return (
        record["annotation_lane"] in LANES
        and record["use"] == "bill"
        and record["split"] in ("train", "expansion")
        and record["role"] in ("F", "R", "L")
        and not record["annotation_holds"]
        and record["measurement"] is not None
    )


class Source:
    """One reader per process. Pages and their decoded evidence are short-lived."""

    def __init__(self):
        self.info = _metadata()
        self.manifests = self._rows("dataset", "manifest.jsonl")
        self.local = self._rows("local-release")
        self.allocation = self._rows("allocation-release")
        self.index = self._rows(BASE)
        self.context = self._rows("component-context")
        check(self.context.keys() <= self.index.keys(), "Unknown component address")
        for stage in (self.local, self.allocation, self.index):
            check(stage.keys() == self.manifests.keys(), "Inconsistent address population")
        self.keys = []
        for key, row in self.manifests.items():
            parent = self.index[key]
            allowed = eligible(row)
            for record in (parent, self.allocation[key], self.local[key]):
                check(
                    all(record[k] == row[k] for k in IDENTITY)
                    and record["scope"] == parent["scope"]
                    and bool(record["target"]) == bool(parent["target"])
                    and record["training_approved"] is False,
                    "Detached scope or release identity",
                )
            if allowed:
                self.keys.append(key)
            else:
                check(parent["target"] is None, "Disallowed source has release target")
        check(len(self.index) == 4508 and len(self.keys) == 3760, "Wrong release population")

    def _rows(self, stage, file="index.jsonl"):
        result = {}
        payload = read_checked(_root(stage) / file, self.info[stage]["files"][file])
        for raw in payload.splitlines():
            item = json.loads(raw)
            key = address(item)
            check(key not in result, "Duplicate source address")
            result[key] = item
        return result

    def _pointers(self, file, binding):
        # Index bytes, not the hundreds of megabytes of decoded review trees.
        digest = hashlib.sha256()
        entries = {}
        offset = 0
        with (_root("extraction") / file).open("rb", buffering=2**20) as stream:
            for raw in stream:
                digest.update(raw)
                key = address(json.loads(raw)[binding])
                check(key not in entries, "Duplicate reader address")
                entries[key] = dict(file=file, offset=offset, length=len(raw), sha256=sha(raw))
                offset += len(raw)
        check(digest.hexdigest() == self.info["extraction"]["files"][file], "Changed reader file")
        return entries

    @cached_property
    def proposals(self):
        return self._pointers("proposals.jsonl", "native_ref")

    @cached_property
    def cells(self):
        return self._pointers("cell_reviews.jsonl", "binding")

    @cached_property
    def attributes(self):
        return self._pointers("attribute_reviews.jsonl", "binding")

    @cached_property
    def db(self):
        return native.NativeIndex()

    @cached_property
    def xf(self):
        return frames.records()

    @cached_property
    def vec(self):
        return vectors.VectorIndex()

    def pages(self):
        for key in self.keys:
            yield Page(self, key)


class Page:
    def __init__(self, source, key):
        self.source = source
        self.key = key
        self.manifest = source.manifests[key]
        check(eligible(self.manifest), "Source outside refinement scope")
        self.local_index = source.local[key]
        self.index = source.index[key]

    def _read(self, stage, ref, binding=None):
        if ref is None:
            return None
        check(ref["file"] in self.source.info[stage]["files"], "Unlisted evidence shard")
        stream = _stream(stage, ref["file"])
        raw = os.pread(stream.fileno(), ref["length"], ref["offset"])
        check(len(raw) == ref["length"] and sha(raw) == ref["sha256"], "Changed evidence bytes")
        data = json.loads(raw)
        check(
            address(data if binding is None else data[binding]) == self.key,
            "Misdirected page evidence",
        )
        if "proposal_sha256" in data:
            check(data["proposal_sha256"] == self.manifest["proposal_sha256"], "Detached proposal")
        return data

    @cached_property
    def proposal(self):
        return self._read("extraction", self.source.proposals[self.key], "native_ref")

    def _review(self, refs, name):
        record = self._read("extraction", refs.get(self.key), "binding")
        check(
            (None if record is None else record["call_id"]) == self.manifest[name], "Stale review"
        )
        return record

    @cached_property
    def cell(self):
        return self._review(self.source.cells, "review_call_id")

    @cached_property
    def attribute(self):
        return self._review(self.source.attributes, "attribute_call_id")

    @cached_property
    def measurement(self):
        return self._read("audit", self.manifest["measurement"])

    @cached_property
    def observation(self):
        return self._read("observations", self.manifest["observation"])

    @cached_property
    def ml(self):
        return self._read(BASE, self.index["target"])

    @cached_property
    def ml_trace(self):
        return self._read(BASE, self.index["trace"])

    @cached_property
    def local(self):
        if self.local_index["target"] is None:
            return None
        return self._read(
            self.local_index["owner"].removesuffix("-12823"), self.local_index["target"]
        )

    @cached_property
    def local_trace(self):
        return self._read("local-release", self.local_index["trace"])

    @cached_property
    def allocation(self):
        return self._read("allocation-release", self.source.allocation[self.key]["target"])

    @cached_property
    def allocation_trace(self):
        return self._read("allocation-release", self.source.allocation[self.key]["trace"])

    @cached_property
    def native(self):
        check(
            self.source.db.pages[self.key]["record_sha256"]
            == self.manifest["native_record_sha256"],
            "Detached native record",
        )
        return frames.aligned(self.source.db.get(self.key), self.source.xf[self.key])

    @cached_property
    def image(self):
        check(
            self.source.db.pages[self.key]["raster_sha256"] == self.manifest["raster_sha256"],
            "Detached raster",
        )
        return acquire.source_image(self.source.db, self.key, self.source.xf)
