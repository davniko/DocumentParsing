"""Resolve physical addresses and allowed annotation work from the immutable reader run."""

from __future__ import annotations

from collections import Counter

from scripts.r38_supervision import acquire, transport
from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    address,
    check,
    encode,
    read_checked,
    sha,
    table,
)

ORIGINAL = "review-00344"
RECEIPT = "6a9eb816406e297b89584ee34d5a692251b549eae179ee38cb4f33264b163a91"
MEMBERSHIP = "2035ba66e3b0bb7dcbafd787015ceb9add6574fdeb9988882ab335a929f34296"


def membership(corpus):
    """Return all addresses including restricted ones. Permission is per row and task."""
    meta = acquire.pinned("membership", MEMBERSHIP)
    check(
        meta["parents"]
        == {ORIGINAL: RECEIPT, **{n: acquire.PINS[n] for n in ("splits", "native")}},
        "Detached membership parents",
    )
    for path, digest in meta["code"].items():
        read_checked(path, digest)
    rows = table(ROOT / "membership", "pages.jsonl", meta["files"])
    index = {address(r): r for r in rows}
    check(
        len(index) == len(rows) and index.keys() == corpus.groups.keys(),
        "Detached membership inventory",
    )
    for k, row in index.items():
        source = corpus.db.pages[k]
        check(
            all(row[field] == value for field, value in corpus.groups[k].items())
            and all(
                row[name] == source[name] for name in ("pdf_id", "logical_index", "raster_sha256")
            )
            and row["raster_only"] is corpus.db.selected[k]["raster_only"]
            and row["training_approved"] is row["transfer_approved"] is False,
            "Detached membership record",
        )
    return index


def original():
    return acquire.pinned(ORIGINAL, RECEIPT)


def snapshot(through=None):
    """Check all spend, then select a settled prefix for replay when requested."""
    meta = original()
    first = meta["counts"]["calls"]
    rows = list(transport.records())
    check(
        [r[0] for r in rows] == list(range(1, len(rows) + 1))
        and sum(r[3] for r in rows) <= transport.LIMIT
        and sha(encode(rows[:first])) == meta["ledger_sha256"]
        and all(r[1]["selection"] == PARENT for r in rows),
        "Broken payment or selection lineage",
    )
    if through is not None:
        check(first <= through <= len(rows), "Unknown ledger boundary")
        rows = rows[:through]
        check(all(r[2] != "pending" for r in rows), "Unsettled snapshot")
    return rows


def project(documents, sources, development):
    """The original 100-bill and 24-page benchmark isolation groups are already exposed."""
    seen = {s["isolation_group_id"] for s in sources if s["benchmark24"]}
    seen.update(d["isolation_group_id"] for d in development)
    rows = {}
    for d in documents:
        if d["use"] != "bill" or d["disposition"] != "development":
            continue
        check(
            d["development_eligible"] is True
            and d["training_approved"] is False
            and d["split"] in ("train", "expansion"),
            "Invalid development owner",
        )
        isolated = (
            d["stage_status"] == "unrequested"
            and d["n_primary"] == d["n_occurrences"]
            and d["isolation_group_id"] not in seen
        )
        for p in d["pages"]:
            if p["artwork"] != "primary":
                check(p["stage_status"] == "sequence_only", "Unexpected secondary occurrence")
                continue
            key = p["source_sha256"], p["source_page_index"]
            check(key not in rows, "Duplicate owner")
            if p["stage_status"] == "reader_failed":
                lane = "recovery"
            elif p["stage_status"] == "unrequested":
                lane = "comparison" if isolated else "extension"
            else:
                check(p["stage_status"] == "needs_review", "Unexpected baseline status")
                lane = "prior"
            rows[key] = lane
    return rows


class Plan:
    def __init__(self, corpus):
        base = original()
        src = acquire.pinned("splits", acquire.PINS["splits"])
        panel = acquire.pinned("development", acquire.PINS["development"])
        self.original = {
            address(p["native_ref"]): p
            for p in table(ROOT / ORIGINAL, "proposals.jsonl", base["files"])
        }
        docs = table(ROOT / ORIGINAL, "documents.jsonl", base["files"])
        self.pages = project(
            docs,
            table(ROOT / "splits", "sources.jsonl", src["files"]),
            table(ROOT / "development", "bills.jsonl", panel["files"]),
        )
        check(
            Counter(self.pages.values())
            == {"recovery": 5, "prior": 205, "comparison": 341, "extension": 302},
            "Unexpected development scope",
        )
        check(
            self.original.keys()
            == (corpus.development.keys() | corpus.pilot.keys())
            == {k for k, lane in self.pages.items() if lane in {"recovery", "prior"}},
            "Detached prior observations",
        )
        self.corpus = corpus
        for key in self.pages:
            self.guard(key)

    def guard(self, key):
        p = self.corpus.groups[key]
        check(
            key in self.pages
            and address(p) == key
            and p["training_approved"] is False
            and p["development_eligible"] is True
            and p["use"] == "bill"
            and p["disposition"] == "development"
            and p["split"] in ("train", "expansion"),
            "Outside development annotation scope",
        )

    def lane(self, name):
        check(name in set(self.pages.values()), "Unknown processing lane")
        return sorted(
            (k for k, v in self.pages.items() if v == name),
            key=lambda k: sha(encode([self.corpus.db.pages[k]["pdf_id"], k])),
        )


class Inventory(Plan):
    """Additional independent bill annotation only. Remain in the original split."""

    def __init__(self, corpus):
        super().__init__(corpus)
        self.authority = membership(corpus)
        eligible = {k: r for k, r in self.authority.items() if r["annotation_eligible"] is True}
        check(
            {k for k, r in eligible.items() if r["annotation_lane"] == "development"}
            == self.pages.keys()
            and Counter(r["annotation_lane"] for r in eligible.values())
            == {"development": 853, "known_form": 2907, "sparse_review": 11},
            "Changed bill scope",
        )
        for key, row in eligible.items():
            if row["annotation_lane"] != "development":
                self.pages[key] = row["annotation_lane"]
            self.guard(key)

    def guard(self, key):
        lane = self.pages.get(key)
        if lane not in ("known_form", "sparse_review"):
            return super().guard(key)
        g = self.corpus.groups[key]
        row = self.authority[key]
        need = "boundary_review" if lane == "known_form" else "sparse_review"
        check(
            address(g) == address(row) == key
            and all(row[f] == v for f, v in g.items())
            and g["split"] in ("train", "expansion")
            and g["disposition"] == need
            and g["use"] == "bill"
            and g["development_eligible"] is g["training_approved"] is False
            and row["annotation_lane"] == lane
            and row["annotation_eligible"] is True
            and row["limited_review_eligible"] is row["transfer_approved"] is False
            and row["prior_stage_status"] == "unrequested"
            and not row["annotation_holds"]
            and not row["shipment_boundaries"]
            and row["raster_only"] is False
            and row["raster_sha256"] == self.corpus.db.pages[key]["raster_sha256"],
            "Outside independent annotation scope",
        )
