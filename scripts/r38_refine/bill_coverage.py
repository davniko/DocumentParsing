"""Account for distinct observations in a base release plus its local supplement.

Feed every primary manifest row once, in any order. The caller authenticates the
release, proposals and tensors. This report checks their joins and masks, retains
only counts and private membership keys, and grants no permissions.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

from scripts.r38_supervision.store import address, check

from . import cardinality, local_targets, masks

_FIT = {"development", "known_form"}
_LANES = _FIT | {
    "validation",
    "acceptance_reserve",
    "transfer_reserve",
    "sparse_review",
    "local_only",
    "fixed",
}
_CELL = ("typed", "box", "typed_box", "typed_box_print", "complete")
_CELL_TOTALS = ("proposed", "cells", "erased_or_unknown", "known_heads", *_CELL)
_TIERS = (
    "issued",
    "any",
    *_CELL,
    "core_typed",
    "core_typed_box",
    "all_proposed_typed_box",
    "all_proposed_complete",
    "joint_approved",
)
_DOCUMENT = (
    "pdf_id",
    "split",
    "use",
    "split_group_id",
    "isolation_group_id",
)
_ROW = (
    *_DOCUMENT,
    "role",
    "logical_index",
    "annotation_lane",
    "raster_sha256",
    "prior_reader_block",
    "benchmark24_block",
)


def modules():
    return [sys.modules[__name__], *local_targets.modules()]


def _origin(entry):
    return entry["source_sha256"], entry["source_page_index"]


def _tiers(data, role, approved):
    """Intersections are within the same physical cell, then within a single page."""
    counts = local_targets.count(masks.validate(data))
    n = len(data["region_order"])
    counts["proposed"] = n
    counts["erased_or_unknown"] = n - counts["cells"]
    tiers = {"issued"}
    if counts["cells"]:
        tiers.add("any")
    tiers.update(name for name in _CELL if counts[name])
    for field in ("typed_box", "complete"):
        if counts[field] == n:
            tiers.add("all_proposed_" + field)
    if role == "F":
        typed = {
            token["values"]["semantic_role"]
            for token in data["regions"][:n]
            if token["mask"]["region_kind"] and token["mask"]["semantic_role"]
        }
        if typed >= cardinality.CORE:
            tiers.add("core_typed")
        if all(counts["positioned/" + name] for name in cardinality.CORE):
            tiers.add("core_typed_box")
    if approved:
        tiers.add("joint_approved")
    return counts, tiers


class Report:
    """The denominator is the sealed roster, never the number of observed calls."""

    def __init__(self, s):
        self._expected = {}
        self._sizes = {}
        self._aliases = {}
        self._observed = {}
        self._totals = defaultdict(Counter)
        self._eligible = defaultdict(set)
        self._inventory = Counter()
        self._lanes = defaultdict(Counter)
        seen = set()
        for doc_id, doc in s.docs.items():
            pages = doc["pages"]
            check(
                doc_id == doc["pdf_id"]
                and doc["training_approved"] is False
                and len(pages) == doc["n_occurrences"] > 0
                and pages[0]["artwork"] == "primary"
                and doc["split"] in {"train", "expansion", "val"}
                and doc["use"] in {"bill", "fixed", "local"}
                and doc["sequence_observed"] is (doc["owner"] is not None)
                and (
                    doc["owner"] == list(_origin(pages[0]))
                    if doc["sequence_observed"]
                    else doc["use"] == "fixed"
                ),
                "Unbound source document",
            )
            face = s.members[_origin(pages[0])]
            lane = face["annotation_lane"]
            check(lane in _LANES, "Unknown source lane")
            art = Counter(e["artwork"] for e in pages)
            self._sizes[doc_id] = art["primary"]
            self._aliases[doc_id] = (art["repeat"], art["reserved"])
            for c in (self._inventory, self._lanes[lane]):
                c.update(art)
                c["documents"] += 1
                c["occurrences"] += len(pages)
                c["bill_starts"] += doc["use"] == "bill"
                c["page_only_starts"] += doc["use"] == "local"
                c["documents_with_alias"] += len(pages) != art["primary"]
                c["verified_whole_bills"] += (
                    doc["use"] == "bill" and face["complete_document_verified"]
                )
            for pos, entry in enumerate(pages):
                k = _origin(entry)
                check(
                    k not in seen
                    and entry["page_index"] == (pos if doc["sequence_observed"] else k[1])
                    and (
                        entry["role"] in (("R", "L") if pos else ("F",))
                        if doc["sequence_observed"]
                        else entry["role"] == "reference"
                    ),
                    "Duplicate or misordered source page",
                )
                seen.add(k)
                if entry["artwork"] != "primary":
                    check(
                        entry["artwork"] in ("repeat", "reserved")
                        and entry["role"] == "L"
                        and entry["stage_status"] == "sequence_only"
                        and entry["proposal_sha256"] is None
                        and k not in s.members,
                        "Invalid sequence-only sheet",
                    )
                    continue
                member = s.members[k]
                check(
                    address(member) == k
                    and member["logical_index"] == entry["page_index"]
                    and member["role"] == entry["role"]
                    and member["annotation_lane"] == lane
                    and member["owner"] == doc["owner"]
                    and member["raster_sha256"] == entry["raster_sha256"]
                    and all(member[f] == doc[f] for f in _DOCUMENT)
                    and all(
                        member[f] == face[f] for f in ("prior_reader_block", "benchmark24_block")
                    )
                    and member["complete_primary_sequence"]
                    is (doc["sequence_observed"] and len(pages) == art["primary"]),
                    "Detached primary sheet",
                )
                self._expected[k] = dict(
                    {f: member[f] for f in _ROW},
                    native_record_sha256=entry["native_record_sha256"],
                    proposal_sha256=entry["proposal_sha256"],
                )
                if lane in _FIT:
                    check(
                        member["use"] == "bill"
                        and member["split"] in {"train", "expansion"}
                        and member["annotation_eligible"] is True
                        and not member["annotation_holds"],
                        "Restricted fitting cohort",
                    )
                    flagged = member["prior_reader_block"] or member["benchmark24_block"]
                    for cut in (
                        "eligible",
                        "lane/" + lane,
                        "split/" + doc["split"],
                        "exposure/" + ("flagged" if flagged else "unflagged"),
                    ):
                        self._eligible[cut].add(k)
        census = s.meta["counts"]
        check(
            self._expected.keys() == s.members.keys()
            and len(self._expected) == census["pages"]
            and len(seen) == census["occurrences"]
            and len(self._sizes) == census["documents"],
            "Incomplete document roster",
        )

    def observe(self, k, p, row, data, *, scope):
        """Receive an original manifest row and a validated V7 tensor, or None for held."""
        check(k in self._expected and k not in self._observed, "Unknown or duplicate primary")
        expect = self._expected[k]
        check(
            address(row) == k
            and expect.items() <= row.items()
            and (p is None) == (expect["proposal_sha256"] is None)
            and (
                p is None
                or (
                    _origin(p) == k
                    and p["proposal_sha256"] == expect["proposal_sha256"]
                    and p["training_approved"] is False
                )
            ),
            "Detached reporting inputs",
        )
        base = row["route"] in ("measurements", "joint")
        check(
            scope in ("base", "local", "held")
            and base == (row["target"] is not None) == (scope == "base")
            and (data is None) == (scope == "held")
            and (scope != "local" or row["route"] == "review")
            and type(row["training_approved"]) is bool
            and (
                not row["training_approved"]
                or (row["route"] == "joint" and row["joint_gaps"] == [] and row["blocks"] == [])
            ),
            "Invalid observation scope",
        )
        tiers = set()
        if data is not None:
            check(
                k in self._eligible["eligible"]
                and row["source_decision"] == "bill_measured"
                and not row["annotation_holds"]
                and p is not None
                and not p["reader_errors"]
                and p["regions"]
                and Counter(r["id"] for r in p["regions"]) == Counter(data["region_order"]),
                "Unbound or restricted tensor",
            )
            role = row["role"]
            counts, tiers = _tiers(data, role, row["training_approved"])
            for cut, members in self._eligible.items():
                if k in members:
                    for view in (scope, "combined"):
                        self._totals[cut, view, role].update(counts)
        self._observed[k] = scope, tiers

    def _population(self, keys):
        """A qualifying continuation touches a bill but cannot stand in for its face."""
        rows = [self._expected[k] for k in keys]
        docs = Counter(r["pdf_id"] for r in rows)
        faces = [k for k in keys if self._expected[k]["role"] == "F"]
        full = {doc for doc, n in docs.items() if n == self._sizes[doc]}
        return dict(
            pages=len(keys),
            source_pdfs=len({k[0] for k in keys}),
            bill_starts=len(faces),
            face_source_pdfs=len({k[0] for k in faces}),
            riders=sum(r["role"] == "R" for r in rows),
            terms=sum(r["role"] == "L" for r in rows),
            bills_touched=len(docs),
            all_primary=len(full),
            all_primary_no_alias=sum(not any(self._aliases[doc]) for doc in full),
            all_primary_multipage=sum(self._sizes[doc] > 1 for doc in full),
            repeat_occurrences=sum(self._aliases[doc][0] for doc in docs),
            reserved_occurrences=sum(self._aliases[doc][1] for doc in docs),
            shipment_groups=len({r["split_group_id"] for r in rows}),
            face_shipment_groups=len({self._expected[k]["split_group_id"] for k in faces}),
            isolation_groups=len({r["isolation_group_id"] for r in rows}),
            face_isolation_groups=len({self._expected[k]["isolation_group_id"] for k in faces}),
        )

    def export(self):
        """Serialize counts only. All three views share the same primary-page denominator."""
        check(self._observed.keys() == self._expected.keys(), "Incomplete coverage stream")
        breakdown = {}
        for cut, keys in sorted(self._eligible.items()):
            section = breakdown[cut] = {"available": self._population(keys)}
            section["held"] = self._population({k for k in keys if self._observed[k][0] == "held"})
            for view in ("base", "local", "combined"):
                populations = defaultdict(set)
                for k in keys:
                    scope, tiers = self._observed[k]
                    if view in (scope, "combined"):
                        for tier in tiers:
                            populations[tier].add(k)
                counts = {
                    r: {**dict.fromkeys(_CELL_TOTALS, 0), **self._totals[cut, view, r]}
                    for r in ("F", "R", "L")
                }
                total = Counter()
                for c in counts.values():
                    total.update(c)
                section[view] = dict(
                    tiers={name: self._population(populations[name]) for name in _TIERS},
                    cells=dict(total),
                    cells_by_role=counts,
                )
        return dict(
            inventory=dict(self._inventory, by_lane={k: dict(v) for k, v in self._lanes.items()}),
            breakdown=breakdown,
            notes=[
                "Inventory includes every source document. Breakdowns cover development and "
                "known-form bills only. Split, exposure and lane cuts overlap.",
                "Source PDFs count distinct source hashes. A bill start is a primary face. "
                "Group counts use any qualifying primary unless marked face.",
                "Each tier counts pages meeting its condition. all_primary requires every "
                "primary page of the bill in that tier. Sequence-only repeat and reserved "
                "counts concern touched bills. all_primary_no_alias excludes both.",
                "Base and local are disjoint page scopes. Combined deduplicates bills across "
                "both. Neither all-primary coverage nor complete cells verify a whole bill.",
                "Issued counts tensors. Any requires an active cell. Typed requires both role "
                "and kind. Box requires four coordinates. Typed box print adds chrome and "
                "placement. Complete requires all 16 heads on a single cell.",
                "Core tiers require shipper, consignee and cargo canvas on the same face. "
                "All-proposed tiers include erased slots in the denominator, excluding padding. "
                "Only joint_approved counts explicit joint-page approval.",
            ],
            training_approved=False,
            transfer_approved=False,
        )
