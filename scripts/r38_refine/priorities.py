"""Rank questions that can still change a layout decision.

Use an authenticated preview. First take the pages with missing control or
cell decisions. Keep recoverable semantic repetitions in a separate queue.
Within each queue rotate through functions, lanes and source splits, visiting
different isolation groups before repeats within a stratum. Never allow a
new page or superseded proposal to enter a repair list on resume.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict, deque

from scripts.r38_supervision import acquire
from scripts.r38_supervision.store import ROOT, address, check, code, encode, publish, sha, table

from . import (
    audit,
    evidence,
    page_scope,
    role_review,
    scope,
    screen,
    verified_inputs,
    verified_packet,
)


def rank(candidates):
    pools = defaultdict(list)
    for r in candidates:
        pools[r["annotation_lane"], r["role"], r["split"]].append(r)
    strata = []
    for key in sorted(pools):
        rows = sorted(pools[key], key=lambda r: sha(encode(address(r))))
        groups = defaultdict(list)
        for r in rows:
            groups[r["isolation_group_id"]].append(r)
        # Keep the random order of first appearance, taking one row of each
        # family at a time even when one broad family spans most of a lane.
        q = deque(deque(v) for v in groups.values())
        ordered = deque()
        while q:
            g = q.popleft()
            ordered.append(g.popleft())
            if g:
                q.append(g)
        strata.append(ordered)
    while any(strata):
        for rows in strata:
            if rows:
                yield rows.popleft()


def reason(r, p, s):
    key = address(r)
    if r["annotation_lane"] not in ("known_form", "development") or not p or not p["regions"]:
        return "outside"
    if p["stratum"] == "exposed" or r["annotation_holds"]:
        return "diagnostic_or_held"
    check(
        p["use"] == r["use"] == "bill"
        and r["split"] in ("train", "expansion")
        and p["proposal_sha256"] == r["proposal_sha256"]
        and not p["reader_errors"]
        and s.members[key]["annotation_eligible"]
        and not s.members[key]["shipment_boundaries"]
        and r["training_approved"] is False,
        "Invalid bill in question inventory",
    )
    if p["role"] != "F" and (key not in s.pairs or not s.pairs[key]["parsed"]):
        return "no_stable_pair"
    if not r["blocks"]:
        return "missing_attributes"
    if r["blocks"] == ["unresolved_semantic_repetition"]:
        return "semantic_repetition"
    return "other_blocks"


def queues(manifest, s):
    check(manifest.keys() == s.members.keys(), "Incomplete question inventory")
    pools = defaultdict(list)
    totals = Counter()
    for k, r in manifest.items():
        check(address(r) == k, "Rekeyed page")
        stage = reason(r, s.proposals.get(k), s)
        totals[stage] += 1
        if stage not in ("missing_attributes", "semantic_repetition"):
            continue
        if stage == "missing_attributes" and k not in s.attributes:
            pools["attributes"].append(r)
        if k not in s.checks and k not in s.focus:
            pools[stage + "_" + r["annotation_lane"]].append(r)
    result = {}
    for name, pages in pools.items():
        ranked = list(rank(pages))
        check(
            len(pages) == len(ranked)
            and {address(r) for r in pages} == {address(r) for r in ranked},
            "Lost question",
        )
        result[name] = [
            {key: r[key] for key in ("sha256", "page_index", "proposal_sha256")} for r in ranked
        ]
    return result, dict(totals)


def additional(manifest, s, roles, queues):
    """Keep hard role disputes out of the clean sample and their hints out of requests."""
    for k, evidence_row in roles.items():
        r = manifest[k]
        check(
            k == address(evidence_row) == address(r)
            and evidence_row["proposal_sha256"] == r["proposal_sha256"]
            and evidence_row["annotation_lane"] == r["annotation_lane"]
            and evidence_row["cell_reviewed"] is (k in s.checks)
            and evidence_row["training_approved"] is evidence_row["reuse_approved"] is False
            and evidence_row["pair_call_id"] == r["pair_call_id"],
            "Detached role review",
        )
    for lane in ("development", "known_form"):
        fresh = [
            manifest[k]
            for k, proof in roles.items()
            if proof["annotation_lane"] == lane
            and not proof["cell_reviewed"]
            and k not in s.focus
            and not proof["other_blocks"]
            and reason(manifest[k], s.proposals[k], s) == "other_blocks"
            # Projection records a derived absence of role whenever scope
            # blocks that role. The underlying objections must still match.
            and "page_role_evidence" in manifest[k]["blocks"]
            and set(manifest[k]["blocks"]) - {"page_scope_unresolved"} == set(proof["blocks"])
        ]
        questions = [
            {key: r[key] for key in ("sha256", "page_index", "proposal_sha256")}
            for r in rank(fresh)
        ]
        for issue in ("semantic_repetition", "missing_attributes"):
            questions.extend(queues.get(issue + "_" + lane, ()))
        check(len(questions) == len({address(r) for r in questions}), "Repeated review")
        if questions:
            queues["remaining_" + lane] = questions
    if roles:
        queues["role_evidence"] = [roles[k] for k in sorted(roles)]


def _pins():
    return code(
        sys.modules[__name__],
        evidence,
        scope,
        verified_inputs,
        role_review,
        page_scope,
        screen,
        *verified_packet.modules(),
        *audit.modules(),
    )


def run(mode, through, digest):
    pins = _pins()
    parent = f"preview-{through:05d}"
    meta = acquire.pinned(parent, digest)
    check(
        meta["final"] is False and meta["through"] == through and meta["use"] == "private_preview",
        "Expected private preview",
    )
    inputs = verified_inputs.Inputs(through, meta["parents"][f"audit-{through:05d}"])
    check(inputs.parents.items() <= meta["parents"].items(), "Unrelated review parent")
    s = inputs.s
    manifest = evidence.unique(table(ROOT / parent, "manifest.jsonl", meta["files"]))
    jobs, counts = queues(manifest, s)
    additional(manifest, s, role_review.candidates(inputs), jobs)
    check(pins == _pins(), "Changed ranking code")
    receipt = publish(
        mode,
        ROOT / f"priorities-{through:05d}",
        jobs,
        use="review_priority_only",
        parents={parent: digest},
        code=pins,
        counts=counts,
    )
    print(
        json.dumps(
            dict(receipt=receipt, counts=counts, queues={k: len(v) for k, v in jobs.items()})
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    run(**vars(parser.parse_args()))
