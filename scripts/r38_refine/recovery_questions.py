"""Queue blind cell questions from a sealed private preview, without submitting.

--sha256 pins the preview summary. Each fresh_* queue is covers_* followed
by later_* for that lane. These are alternative views of the same questions.
Use revisit with a current extraction for live authorization and deduplication.

A score counts opportunities for corroboration only. It never grants any
component a mask, resolves a role or removes a hold. Historical exposure flags
remain in the authenticated manifest, never in the request or shortlist.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache

from scripts.r38_supervision import acquire
from scripts.r38_supervision.store import (
    ROOT,
    address,
    check,
    code,
    encode,
    publish,
    read_checked,
    sha,
    table,
)

from . import evidence, focused, layout_targets, masks, recheck, scope

# Only these objections admit independent questions about surviving components.
# A new objection requires a scope decision. Never promote it by default.
_LOCAL = {
    "multiple_table_anchors",
    "column_overflow",
    "cargo_structure_unresolved",
    "unresolved_type_cap",
    "unresolved_semantic_repetition",
    "attribute_compound",
    "attribute_fragment",
    "attribute_extra",
    "attribute_missing_regions",
    "missing_or_disputed_cargo_canvas",
    "missing_or_disputed_shipper",
    "missing_or_disputed_consignee",
    "disputed_core",
    *("attribute_" + t + "_overflow" for t in masks.TABLES),
}
_GEOMETRY = {"polygon_center_outside", "substantial_overlap_pairs"}
_ROLE = {"mis_staged_page", "page_scope_unresolved", "page_role_evidence", "entered_cargo_on_terms"}


def _ranges(stage, digest, family, use, parents):
    """Read each referenced shard once in manifest order, retaining only one."""
    info = acquire.pinned(stage, digest)
    check(info["use"] == use and parents.items() <= info["parents"].items(), "Detached evidence")

    @lru_cache(maxsize=1)
    def shard(name):
        check(re.fullmatch(family + r"/[0-9]+\.jsonl", name), "Unsafe shard address")
        return read_checked(ROOT / stage / name, info["files"][name])

    def read(row, name):
        ref = row[name]
        data = shard(ref["file"])
        start, length = ref["offset"], ref["length"]
        check(
            type(start) is type(length) is int and 0 <= start < start + length <= len(data),
            "Invalid evidence range",
        )
        raw = data[start : start + length]
        check(sha(raw) == ref["sha256"], "Changed evidence range")
        item = json.loads(raw)
        check(
            address(item) == address(row)
            and item["training_approved"] is False
            and all(
                item[k] == row[k]
                for k in ("proposal_sha256", "annotation_lane", "logical_index", "pdf_id")
            ),
            "Detached ranking evidence",
        )
        return item

    return read


def _exclusion(r, p, owner, pair):
    if p["stratum"] == "exposed" or r["annotation_holds"]:
        return "exposed_or_held"
    last = p["attempts"][-1]
    if p["reader_errors"] or not p["regions"] or last["status"] != "answered" or last["errors"]:
        return "failed_read"
    k = address(r)
    first = r["role"] == "F"
    check(
        p["role"] == r["role"] in ("F", "R", "L")
        and p["page_index"] == r["logical_index"]
        and first == (p["page_index"] == 0) == (k == owner)
        and r["pair_call_id"] == (pair["call_id"] if pair else None),
        "Detached page role or pair",
    )
    if first:
        check(pair is None, "Cover with pair")
        if (
            p["transport"] != "ocean"
            or p["page_role"] != "cover_bl"
            or _ROLE.intersection(r["blocks"])
        ):
            return "cover_scope"
    else:
        if not pair or not pair["parsed"] or pair["status"] != "answered" or pair["errors"]:
            return "unstable_pair"
        check(
            tuple(pair["binding"]["first_page"][:2]) == owner
            and pair["call_id"] == p["sequence_check"]["call_id"],
            "Wrong comparison owner or call",
        )
        q = pair["parsed"]
        if (
            q["same_shipment"] is False
            or q["relationship"] == "repeat"
            or "different_bill_citation" in r["warnings"]
        ):
            return "later_identity"
        if (
            p["transport"] not in ("ocean", None)
            or q["page_role"] == "other"
            or p["page_role"] == "other"
        ):
            return "later_scope"
    if set(r["blocks"]) - _LOCAL - _ROLE - _GEOMETRY:
        return "other_objections"
    return None


def _affected(p, after, decision):
    skip = {i for pair in after["substantial_overlap_pairs"] for i in pair}
    outside = set(after["polygon_center_outside"])
    for region in p["regions"]:
        owned = {int(i) for i in region["ownership_confidence_mask"]}
        if owned & outside:
            skip.add(region["id"])
            outside.difference_update(owned)
    if decision:
        skip.update(
            a["id"] for a in decision["regions"] if a["basis"] in ("compound", "fragment", "extra")
        )
    check(not outside and skip <= {c["id"] for c in p["regions"]}, "Unbound affected component")
    return skip


def _contribution(p, row, anchor, skip):
    """Count pending semantic fields on intact regions and measured sides.

    Each candidate role/kind contributes once per supported coordinate. A
    separate tier keeps pages with a measured rectangle ahead of partially
    measured pages and those with no supported sides. No table gain assumed.
    """
    boxes = row["screen"]["boxes"]
    local = row["local"]
    check(anchor["proposal_sha256"] == p["proposal_sha256"], "Detached role anchors")
    fields = grounded = complete = 0
    for i, (c, a) in enumerate(zip(p["regions"], anchor["regions"], strict=True)):
        rid = c["id"]
        check(a["id"] == rid and a["supported_role"] in (None, c["semantic_role"]), "Wrong anchor")
        if rid in skip:
            continue
        pending = int(c["semantic_role"] is not None and a["supported_role"] is None)
        pending += c["region_kind"] is not None
        proofs = [local[k]["regions"][i] for k in ("rules", "opens", "more", "ends", "paths")]
        check(all(pr["id"] == rid for pr in proofs), "Detached physical region")
        sides = 0
        for side, x in zip(masks.SIDES, boxes[rid], strict=True):
            obs, _ = layout_targets.side([pr["edges"][side] for pr in proofs], x)
            sides += obs is not None
        fields += pending
        grounded += pending * sides
        if sides == len(masks.SIDES):
            complete += pending
    return grounded, complete, fields


def _tier(score):
    grounded, complete, _ = score
    return 0 if complete else 1 if grounded else 2


def _rank(pages):
    """Prioritize physical support. Rotate splits and roles inside each tier.

    Per stratum visit one candidate per isolation group before taking second
    choices, sorting each round by contribution with a reproducible tie break.
    """
    strata = defaultdict(list)
    for r, score in pages:
        strata[_tier(score), r["role"], r["split"]].append((r, score))
    order = []
    for (tier, role, split), choices in strata.items():
        seen = Counter()
        rows = []
        for r, score in sorted(
            choices, key=lambda x: (x[1], sha(encode(address(x[0])))), reverse=True
        ):
            group = r["isolation_group_id"]
            rows.append((seen[group], len(rows), score, r))
            seen[group] += 1
        for position, (_, _, score, r) in enumerate(sorted(rows)):
            order.append(((tier, position, tuple(-x for x in score), role, split), r))
    return [
        {k: r[k] for k in ("sha256", "page_index", "proposal_sha256")} for _, r in sorted(order)
    ]


def _source(through, digest):
    # Authenticate the historical prefix. A new transport budget does not
    # change old answers or the source proposal for an offline question.
    records = scope.snapshot(through)
    prefix = focused._prefixes(records, {through})[through]
    source = focused._Parent(through, digest, prefix)
    focus = {address(b) for _, b, *_ in records if b.get("task") == focused.TASK}
    check(
        recheck.index(records).keys() == source.checks.keys()
        and focus == {address(row["binding"]) for _, _, row in source.rows("focused_reviews")},
        "Unaccounted cell or focused reviews",
    )
    return source, focus | source.checks.keys()


def prepare(through, digest):
    preview, extraction, audit, obs = (
        f"{s}-{through:05d}" for s in ("preview", "extraction", "audit", "observations")
    )
    meta = acquire.pinned(preview, digest)
    check(
        meta["final"] is False and meta["through"] == through and meta["use"] == "private_preview",
        "Wrong preview",
    )
    parents = meta["parents"]
    source, paid = _source(through, parents[extraction])
    plan = scope.Inventory(acquire.Corpus())
    manifest = evidence.unique(table(ROOT / preview, "manifest.jsonl", meta["files"]))
    check(
        manifest.keys() == plan.authority.keys() and paid <= plan.pages.keys(),
        "Incomplete preview inventory",
    )
    pairs = evidence.unique(
        (r for _, _, r in source.rows("pairs")), lambda r: address(r["binding"])
    )
    attributes = evidence.unique(
        (r for _, _, r in source.rows("attribute_reviews")), lambda r: address(r["binding"])
    )
    lineage = {extraction: parents[extraction]}
    measurement = _ranges(
        audit,
        parents[audit],
        "measurements",
        "private_measurements_only",
        {**lineage, "membership": scope.MEMBERSHIP},
    )
    observation = _ranges(
        obs,
        parents[obs],
        "observations",
        "private_reconciled_observations",
        {**lineage, audit: parents[audit]},
    )
    pools = defaultdict(list)
    counts, flags, support = Counter(), Counter(), defaultdict(Counter)
    for k, r in manifest.items():
        member = plan.authority[k]
        check(
            all(
                r[f] == member[f]
                for f in (
                    "annotation_lane",
                    "annotation_holds",
                    "benchmark24_block",
                    "prior_reader_block",
                    "split",
                    "isolation_group_id",
                    "role",
                    "use",
                )
            )
            and r["transfer_approved"] is False,
            "Changed question scope",
        )
        lane = r["annotation_lane"]
        if lane not in recheck.LANES or k not in source.pages:
            counts["outside"] += 1
            continue
        check(
            r["proposal_sha256"] == source.pages[k][0]
            and r["review_call_id"] == (source.checks[k]["call_id"] if k in source.checks else None)
            and r["attribute_call_id"] == (attributes[k]["call_id"] if k in attributes else None),
            "Detached preview review or proposal",
        )
        if k in paid:
            counts["paid"] += 1
            continue
        p = source.get(k)
        owner = tuple(member["owner"])
        why = _exclusion(r, p, owner, pairs.get(k))
        if why:
            counts[why] += 1
            continue
        check(
            owner in source.pages
            and member["raster_sha256"] == r["raster_sha256"] == p["raster_sha256"],
            "Wrong bill owner or raster",
        )
        plan.guard(k)
        recheck.authorize(plan, k, plan.corpus.page(k), p)
        skip = set()
        decision = attributes[k]["decisions"] if k in attributes else None
        if _GEOMETRY.intersection(r["blocks"]) or decision:
            after = measurement(r, "measurement")["allocation"]["after"]
            skip = _affected(p, after, decision)
        score = _contribution(p, observation(r, "observation"), r["role_anchor"], skip)
        if not score[2]:
            counts["no_remaining_semantics"] += 1
            continue
        section = "covers" if r["role"] == "F" else "later"
        name = f"{section}_{lane}"
        pools[name].append((r, score))
        counts[name] += 1
        support[name][("full_rectangle", "partial_only", "no_sides")[_tier(score)]] += 1
        flags.update(f for f in ("benchmark24_block", "prior_reader_block") if r[f])
        flags.update(set(r["blocks"]) | set(r["warnings"]))
    queues = {}
    for lane in recheck.LANES:
        for section in ("covers", "later"):
            name = f"{section}_{lane}"
            queues[name] = _rank(pools[name])
        queues[f"fresh_{lane}"] = queues[f"covers_{lane}"] + queues[f"later_{lane}"]
    check(sum(counts.values()) == len(manifest), "Incomplete question census")
    return queues, dict(
        counts=counts,
        queued_flags=flags,
        candidate_support=support,
        parents={preview: digest, extraction: parents[extraction]},
    )


def run(mode, through, digest):
    modules = (
        sys.modules[__name__],
        acquire,
        evidence,
        focused,
        layout_targets,
        masks,
        recheck,
        scope,
    )
    pins = code(*modules)
    queues, summary = prepare(through, digest)
    check(code(*modules) == pins, "Changed ranking code")
    root = ROOT / f"recovery-questions-{through:05d}"
    receipt = publish(mode, root, queues, use="review_priority_only", code=pins, **summary)
    files = {
        f"{k}.jsonl": dict(count=len(v), sha256=sha(b"".join(map(encode, v))))
        for k, v in queues.items()
    }
    print(json.dumps(dict(receipt=receipt, root=str(root), files=files, **summary), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    run(**vars(parser.parse_args()))
