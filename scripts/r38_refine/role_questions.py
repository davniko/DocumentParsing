"""Blind full-cell questions for otherwise unresolved staged riders.

Use a sealed local inspection audit or --final local certificate. A first
reading can mistake the repeated face layout for another cover. Restrict
questions to cases where the existing physical structure, fresh citations
and complete linked references already support the paired reader's rider
subtype. A confirming cell review is missing. This selector supplies no vote
or permission, rewrites no observation, and never submits a job.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2

from scripts.r38_supervision.store import (
    ROOT,
    address,
    check,
    code,
    encode,
    publish,
    read_checked,
    sha,
)

from . import conditional_questions as conditional
from . import page_resolution as resolution
from . import page_scope, recheck, recovery_questions

_HOLDS = {"mis_staged_page", "page_role_evidence", "page_scope_unresolved"}
_OTHER = recovery_questions._LOCAL | recovery_questions._GEOMETRY


def _screen(s, k, row, item, proof):
    if (
        item["scope"] != "held"
        or row["role"] != "R"
        or row["source_decision"] != "bill_measured"
        or row["annotation_lane"] not in recheck.LANES
        or not set(item["remaining"]) >= _HOLDS
    ):
        return "outside"
    if k in s.checks or k in s.focus or k in s.attributes:
        return "reviewed"
    p = s.proposals[k]
    member = s.members[k]
    pair = s.pairs.get(k)
    reason = recovery_questions._exclusion(row, p, tuple(member["owner"]), pair)
    if reason:
        return reason
    if (
        set(item["remaining"]) - _HOLDS - _OTHER
        or proof.get("function")
        or proof["cells"]["blockers"]
    ):
        return "other_hold"
    if p["page_role"] != "cover_bl" or p["transport"] != "ocean":
        return "different_dispute"
    check(
        member["annotation_eligible"] is True
        and member["annotation_lane"] == row["annotation_lane"]
        and not member["annotation_holds"]
        and not member["shipment_boundaries"]
        and row["raster_sha256"] == p["raster_sha256"]
        and p["sequence_check"]["evidence_sha256"] == sha(encode(pair)),
        "Detached role question",
    )
    return None


def _linked(p, q):
    return (
        q["identity_support"] == "bill_field_match"
        and q["relationship"] == "continuation"
        and q["pair_role"] in resolution._RIDERS
        and not {"possible_copy", "no_distinct_body_entry", resolution._ALARM}.intersection(
            q["reasons"]
        )
        and q["pair_call_id"] is not None
        and resolution._reference(q)
        and page_scope._cited(p, "page_role")
        and page_scope._cited(p, "transport")
    )


def _structure(p, m, o, q, lines, face, prior):
    # Mirror the affirmative structural prerequisites in _rider. No
    # prospective cell answer is substituted into the real observation.
    fresh = resolution._entered(p, m, o, q, lines, prior)
    if not fresh.intersection(q["later_line_ids"]):
        return "no_fresh_citation"
    subtype, _ = resolution._structure(p, lines, face, prior[0], fresh)
    if subtype != q["pair_role"] or (
        subtype == "continuation_rider" and resolution._EXECUTION.intersection(resolution._boxes(p))
    ):
        return "insufficient_structure"
    if any(
        c["fields"]["semantic_role"] in ("disputed", "unresolved") for c in m["semantic"]["regions"]
    ):
        return "contested_layout"
    if resolution._rider(p, m, o, q, lines, face, prior) is not None:
        return "already_supported"
    return None


def _support(inputs, k, m, o):
    s = inputs.s
    p = resolution._permitted(s, k, "R")
    packet = inputs.packets[p["pdf_id"]]
    q = packet["pages"][p["page_index"]]
    label = m["semantic"]["page_role"]
    if (
        set(packet["restrictions"]) - {"disposition:boundary_review"}
        or set(o["scope"]["blocks"]) - _HOLDS
        or not o["packet"]["earlier_body_observed"]
        or label["first"] != "cover_bl"
        or label["second"] is not None
        or label["status"] != "candidate"
        or not _linked(p, q)
        or not resolution._identity(p, q, o["packet"]["bill"])
    ):
        return "unconfirmed_packet"
    keys = resolution._sequence(s, packet, k)
    if not keys:
        return "interrupted_sequence"
    face = s.proposals[keys[0]]
    if (
        packet["pages"][0]["role_support"] != "cited_face"
        or not page_scope._cited(face, "transport")
        or not page_scope._cited(face, "page_role")
        or len({s.proposals[z]["raster_sha256"] for z in keys}) != len(keys)
    ):
        return "contested_sequence"
    first = resolution._native(s, keys[0])
    prior = [first]
    value = None
    for z, ref in zip(keys[1:], packet["pages"][1 : len(keys)], strict=True):
        if not _linked(s.proposals[z], ref):
            return "intervening_sheet"
        lines = resolution._native(s, z)
        exact = resolution._value(lines, ref["reference"]["later"])
        if (value is not None and value != exact) or exact != resolution._value(
            first, ref["reference"]["first"]
        ):
            return "inconsistent_reference"
        value = exact
        prior.append(lines)
    return _structure(p, m, o, q, prior[-1], face, prior[:-1])


def queues(inputs, pages):
    s = inputs.s
    counts = Counter()
    ranked = defaultdict(list)
    for row, item, m, o, proof, _ in pages:
        k = address(row)
        why = _screen(s, k, row, item, proof)
        if why is None:
            why = _support(inputs, k, m, o)
        if why:
            counts[why] += 1
            continue
        p = s.proposals[k]
        recheck.authorize(s.plan, k, s.ev.corpus.page(k), p)
        skip = recovery_questions._affected(p, m["allocation"]["after"], None)
        skip.update(proof["cells"]["blocked_regions"])
        score = recovery_questions._contribution(p, o, row["role_anchor"], skip)
        if not score[0]:
            counts["no_supported_semantics"] += 1
            continue
        lane = row["annotation_lane"]
        ranked[lane].append((row, score))
        counts["later_" + lane] += 1
    jobs = {"later_" + lane: recovery_questions._rank(ranked[lane]) for lane in recheck.LANES}
    ids = [address(v) for rows in jobs.values() for v in rows]
    check(len(ids) == len(set(ids)), "Duplicate rider question")
    return jobs, dict(counts)


def run(mode, through, digest, final=False):
    audit = conditional.audit
    modules = [
        sys.modules[__name__],
        conditional,
        *audit.modules(),
        recovery_questions,
        recheck,
        conditional.scope,
        conditional.focused,
        conditional.attribute_review,
        *resolution.modules(),
    ]
    pins = code(*modules)
    att, obs, base, meta, local, src = conditional._open(through, digest, final)
    jobs, counts = queues(obs.inputs, conditional._pages(obs, base, meta, local, src, final))
    parent = audit.directory(through, final)
    check(
        sum(counts.values()) == att["counts"]["primary"]
        and code(*modules) == pins
        and read_checked(parent / "summary.json", digest) == encode(att),
        "Changed role-question source",
    )
    root = ROOT / f"role-questions-{through:05d}"
    receipt = publish(
        mode,
        root,
        jobs,
        parents={parent.name: digest},
        code=pins,
        through=through,
        final=final,
        use="review_priority_only",
        counts=counts,
    )
    print(
        json.dumps(
            dict(
                receipt=receipt,
                root=str(root),
                counts=counts,
                files={
                    name + ".jsonl": dict(
                        count=len(group), sha256=sha(b"".join(map(encode, group)))
                    )
                    for name, group in jobs.items()
                },
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
