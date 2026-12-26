"""Receipt and byte-range checks for streaming the private refinement audit."""

from __future__ import annotations

import json
from collections import Counter
from itertools import batched
from pathlib import Path

from scripts.r38_supervision import acquire
from scripts.r38_supervision.store import CONTRACT, ROOT, address, check, read_checked, sha, table

from . import audit, evidence, scope

ADDENDUM = Path("docs/r38-flow-v7-supervision-contract-addendum-2026-12-23.md")
BASE_DIGEST = "11a2898a90de27b26ee6a139af7e0ed4f1aab5e67750ff389db13d91164b521b"
ADDENDUM_DIGEST = "f64debe8d27e99b05772486f4967e896182ff2f0208f5a1ca8c859c74ce3064b"
STATIONERY = "aeb6a92108737a8cde4c44c5733c417148972b634607b9da18e880892cf82ac5"


def contracts():
    read_checked(CONTRACT, BASE_DIGEST)
    read_checked(ADDENDUM, ADDENDUM_DIGEST)
    return {str(CONTRACT): BASE_DIGEST, str(ADDENDUM): ADDENDUM_DIGEST}


def block(raw, name, keys, pages):
    """No implicit seeks. Enforce a bijection from the index to the shard."""
    offset = 0
    for key in keys:
        bound = pages[key]
        ref = bound["measurement"]
        check(
            ref["file"] == name
            and type(ref["offset"]) is int
            and ref["offset"] == offset
            and type(ref["length"]) is int
            and 0 < ref["length"] <= len(raw) - offset,
            "Broken measurement range",
        )
        end = offset + ref["length"]
        chunk = raw[offset:end]
        check(sha(chunk) == ref["sha256"], "Measurement digest mismatch")
        row = json.loads(chunk)
        check(
            address(row) == key
            and row["training_approved"] is False
            and all(
                row[x] == bound[x]
                for x in ("pdf_id", "logical_index", "proposal_sha256", "annotation_lane")
            )
            and (row["semantic"] is None) == (bound["decision"] == "bill_reader_failed"),
            "Detached measurement",
        )
        offset = end
        yield key, row
    check(offset == len(raw), "Extra measurement bytes")


class Inputs:
    """Bind the audit to the live immutable ledger prefix and private native pages."""

    def __init__(self, through, digest):
        self.parents = contracts()
        self.name = f"audit-{through:05d}"
        self.directory = ROOT / self.name
        meta = acquire.pinned(self.name, digest)
        source = f"extraction-{through:05d}"
        parent = meta["parents"][source]
        check(
            meta["use"] == "private_measurements_only"
            and meta["parents"]
            == {
                source: parent,
                "membership": scope.MEMBERSHIP,
                "invariance_membership": evidence.PEERS,
            }
            and meta["code"][str(CONTRACT)] == BASE_DIGEST,
            "Unknown audit lineage",
        )
        self.parents.update({self.name: digest, source: parent})
        self.receipts = meta["files"]
        s = self.s = evidence.Evidence(through, parent)
        self.pages = pages = evidence.unique(table(self.directory, "pages.jsonl", self.receipts))
        self.packets = evidence.unique(
            table(self.directory, "packets.jsonl", self.receipts), lambda r: r["pdf_id"]
        )
        self.blocks = list(batched(s.work, audit.SHARD))
        active = {k for k, m in pages.items() if m["measurement"] is not None}
        check(
            pages.keys() == s.members.keys()
            and self.packets.keys() == s.docs.keys()
            and active == set(s.work)
            and all(
                pages[k] == audit.status(m, s.proposals.get(k), pages[k]["measurement"])
                for k, m in s.members.items()
            )
            and all(self.packets[i] == s.sequence(d) for i, d in s.docs.items())
            and set(self.receipts)
            == {"pages.jsonl", "packets.jsonl"}
            | {self.filename(i) for i in range(len(self.blocks))}
            and len(pages) == meta["counts"]["pages"]
            and len(self.packets) == meta["counts"]["packets"]
            and Counter(x["decision"] for x in pages.values()) == meta["counts"]["outcomes"],
            "Audit scope or packet drift",
        )

    @staticmethod
    def filename(i):
        return f"measurements/{i:04d}.jsonl"

    def measurements(self):
        for i, keys in enumerate(self.blocks):
            name = self.filename(i)
            raw = read_checked(self.directory / name, self.receipts[name])
            yield from block(raw, name, keys, self.pages)

    def stationery(self):
        meta = acquire.pinned("stationery", STATIONERY)
        self.parents["stationery"] = STATIONERY
        for name, digest in meta["files"].items():
            read_checked(ROOT / "stationery" / name, digest)
        pages = evidence.unique(table(ROOT / "stationery", "pages.jsonl", meta["files"]))
        check(pages.keys() == self.s.plan.pages.keys(), "Incomplete stationery population")
        for key, row in pages.items():
            m = self.s.members[key]
            check(
                row["caption_cleared"] is row["transfer_approved"] is row["loss_mask"] is False
                and all(row[k] == m[k] for k in ("owner", "role", "split", "annotation_lane"))
                and row["native_record_sha256"] == self.s.pages[key]["native_ref"]["record_sha256"],
                "Detached physical witnesses",
            )
        return pages
