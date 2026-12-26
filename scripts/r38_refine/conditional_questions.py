"""Plan fresh blind questions against an audited conditional-cell release.

Pin a local-inspection-audit summary, or a local-certificate with --final.
Later queues are original-frame cell questions. The attribute queue is base
followed by local, with disjoint sections also published individually.
Nothing here awards a label, removes a hold, or authorizes a submission.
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

from . import (
    abstention,
    attribute_opportunity,
    attribute_review,
    certify,
    focused,
    local_targets,
    priorities,
    recheck,
    resolution,
    scope,
)
from . import local_certificate_audit as audit
from . import recovery_questions as recovery

_NO_SHAPE = "no_surviving_region_head"


def _history(through):
    """Match even failed calls, before loading the much larger observation set."""
    records = scope.snapshot(through)
    by_task = {
        "checks": recheck.index(records),
        "attributes": attribute_review.index(records),
        "focus": defaultdict(list),
        "pairs": defaultdict(list),
    }
    for entry in records:
        b = entry[1]
        if "first_page" in b:
            by_task["pairs"][address(b)].append(entry)
        elif b.get("task") == focused.TASK:
            by_task["focus"][address(b)].append(entry)
    return {
        name: {k: events[-1][:3] for k, events in group.items()} for name, group in by_task.items()
    }


def _open(through, digest, final):
    cert = audit.directory(through, final)
    att = audit._receipt(
        cert,
        digest,
        {
            "through",
            "final",
            "counts",
            "protocol",
            "use",
            "field_supervision_approved",
            "unrestricted_training",
            "transfer_certified",
        },
    )
    local = audit.local_release.directory(through, final)
    check(
        type(att["through"]) is int
        and att["through"] == through
        and att["final"] is final
        and att["use"] == "local_scope_integrity_only"
        and att["protocol"] == audit._PROTOCOL
        and att["field_supervision_approved"]
        is att["unrestricted_training"]
        is att["transfer_certified"]
        is False
        and not att["files"]
        and att["code"] == code(*audit.modules())
        and local.name in att["parents"],
        "Wrong or stale conditional certificate",
    )
    prior = _history(through)
    obs, base, meta, _, root, src = audit._open(through, att["parents"][local.name], final)
    check(
        root == local
        and att["parents"] == {root.name: att["parents"][root.name], **src["parents"]}
        and att["counts"]["primary"] == len(obs.inputs.pages)
        and att["counts"]["reviewed"] == len(obs.inputs.s.work) - src["routes"].get("base", 0)
        and att["counts"]["issued"]["pages"]
        == sum(src["routes"].get(k, 0) for k in ("local", "base")),
        "Detached local certificate or population",
    )
    audit._equal(att["counts"]["routes"], src["routes"], "Changed local disposition census")
    audit._equal(att["counts"]["local_counts"], src["counts"]["all"], "Changed scope counts")
    for field, claims in prior.items():
        group = getattr(obs.inputs.s, field)
        check(claims.keys() == group.keys(), "Incomplete review or comparison history")
        for key, (serial, binding, status) in claims.items():
            row = group[key]
            audit._equal(
                (row["call_id"], row["binding"], row["status"]),
                (serial, binding, status),
                "Substituted review or comparison",
            )
    return att, obs, base, meta, root, src


def _proof(extra, key, item, row, p, final):
    trace = extra.read("proofs", key, item["trace"])
    proof = trace["proof"]
    audit._equal(
        trace,
        dict(
            sha256=key[0],
            page_index=key[1],
            proposal_sha256=p["proposal_sha256"],
            training_approved=False,
            proof=proof,
            remaining=item["remaining"],
        ),
        "Detached local proof",
    )
    issued = item["scope"] == "local"
    if not issued and item["remaining"] != [_NO_SHAPE]:
        return proof, None
    erased = set(proof["erased"])
    check(
        proof["erased"] == sorted(erased)
        and set(proof["cells"]["blocked_regions"]) <= erased <= {c["id"] for c in p["regions"]}
        and not proof["cells"]["blockers"]
        and set(proof["issues"]).intersection(recovery._ROLE) <= set(proof["retired"])
        and (
            set(proof["retired"]) <= recovery._ROLE
            if "maritime" not in proof
            else (
                set(proof["retired"])
                == set(proof["maritime"]["remove_blocks"])
                == {"scope_or_transport", "page_scope_unresolved"}
                and set(proof["maritime"]["evidence"]["witness_regions"]).isdisjoint(erased)
            )
        ),
        "Unsettled role or missing cell exclusions",
    )
    if not issued:
        check(
            not any(proof["counts"].get(k) for k in ("typed", "box", "cells")),
            "Misclassified held shape",
        )
        return proof, None
    payload = extra.read("cells", key, item["target"])
    data = audit._local(row, payload, proof, final)
    audit._equal(local_targets.count(data), proof["counts"], "Stale conditional counts")
    check(
        all(
            not any(data["regions"][i]["mask"].values())
            for i, rid in enumerate(data["region_order"])
            if rid in erased
        ),
        "Live excluded cell",
    )
    return proof, data


def _pages(obs, base, meta, local, src, final):
    """Read the certified archive once, following its contiguous shard cursors."""
    inputs = obs.inputs
    s = inputs.s
    prior, new = meta["files"].copy(), src["files"].copy()
    manifest = audit._rows(base, "manifest.jsonl", prior)
    index = audit._rows(local, "index.jsonl", new)
    check(
        manifest.keys() == index.keys() == inputs.pages.keys(),
        "Incomplete conditional index",
    )
    certify._measurements(manifest, inputs.pages)
    audit._equal(
        Counter(r["route"] for r in manifest.values()),
        meta["routes"],
        "Changed base routes",
    )
    audit._equal(
        Counter(i["scope"] for i in index.values()),
        src["routes"],
        "Changed local routes",
    )
    unseen = set(manifest)
    stream = iter(obs.rows())
    for i, keys in enumerate(inputs.blocks):
        inherited = audit._Slices(base, i, prior)
        extra = audit._Slices(local, i, new)
        for key in keys:
            record = next(stream, None)
            check(
                record and key == record[0] and key in unseen,
                "Reordered or missing observation",
            )
            unseen.remove(key)
            _, m, o, ref = record
            p, row, item = s.proposals[key], manifest[key], index[key]
            audit._entry(row, item, base.name, local.name, True)
            audit._source(inputs, key, p, m, o, ref, row, final)
            if item["scope"] == "base":
                payload = inherited.read(row["route"], key, item["target"])
                disputed = any(v["placement_status"] == "disputed" for v in m["semantic"]["spans"])
                data = certify.validate_record(row, payload, final, disputed_placement=disputed)
                proof = None
            else:
                proof, data = _proof(extra, key, item, row, p, final)
            yield row, item, m, o, proof, data
        inherited.finish()
        extra.finish()
    check(
        next(stream, None) is None and unseen == manifest.keys() - set(s.work) and not prior,
        "Unaccounted page or base file",
    )
    for k in unseen:
        source = audit.dataset.source_info(inputs, k)
        audit._equal(
            manifest[k],
            dict(source, route=source["source_decision"], target=None),
            "Changed exclusion",
        )
        audit._entry(manifest[k], index[k], base.name, local.name, False)
        yield manifest[k], index[k], None, None, None, None
    for name in ("bills.jsonl", "coverage.jsonl"):
        read_checked(local / name, new.pop(name))
    check(not new, "Unvisited local file")


def _confirm_derivation(s, k, row, m, p, page):
    """Verify the effective comparison while retaining both rejected answers.

    Only the existing measured reconciliation can authorize a question. Replay
    the complete semantic audit so every unresolved placement, ownership and
    cargo restriction remains bound to the exact original native observation.
    """
    cell = s.checks[k]
    check(
        k in s.rejections and cell["call_id"] == row["review_call_id"],
        "Missing rejected comparison or changed review call",
    )
    proofs = s.ev.history.spans(k, page)
    effective, receipt = abstention.reconcile(page, p, proofs, cell, s.rejections[k])
    check(receipt is not None, "Unreconciled cell comparison")
    audit._equal(receipt, m["comparison_derivation"], "Changed abstention receipt")
    audit._equal(
        resolution.analyze(page, p, effective, proofs),
        m["semantic"],
        "Changed effective comparison",
    )


def _choose(s, row, item, m, o, proof, data, later, attributes, stats):
    k = address(row)
    lane = row["annotation_lane"]
    stage = item["scope"]
    held = stage == "held"
    if lane not in recheck.LANES or row["source_decision"] != "bill_measured":
        return "outside_or_failed"
    p = s.proposals[k]
    cell = s.checks.get(k)
    if cell:
        if k in s.attributes:
            return "already_attribute_reviewed"
        if cell["status"] != "answered" or not (cell["decisions"] or cell["errors"]):
            return "failed_cell_review"
        if cell["errors"] and (
            p["stratum"] == "exposed"
            or m["comparison_derivation"] is None
            or not abstention.candidate(cell)
        ):
            return "failed_cell_review"
        if held:
            return "held_after_review"
        if proof and "localized_objections" in proof.get("cells", {}):
            return "restricted_rectangles"
    elif k in s.focus:
        return "prior_focus"
    elif row["role"] == "F":
        return "cover_without_cell_review"

    # A paid cell review can reveal a compound. Only its certified isolation
    # permits an independent attribute question on the remaining cells.
    reviewed = row
    if cell and stage == "local" and "instance_compound" in row["blocks"]:
        check(
            "instance_compound" in proof["cells"]["local_only_reasons"] and proof["erased"],
            "Compound has no certified erasure",
        )
        reviewed = dict(row, blocks=sorted(set(row["blocks"]) - {"instance_compound"}))
    member = s.members[k]
    owner = tuple(member["owner"])
    pair = s.pairs.get(k)
    why = recovery._exclusion(reviewed, p, owner, pair)
    if why:
        return why
    if not cell and held:
        stats["later_remaining"].update(item["remaining"])
        if item["remaining"] != [_NO_SHAPE]:
            return (
                "later_role_not_cleared"
                if recovery._ROLE.intersection(item["remaining"])
                else "later_other_hold"
            )
    check(
        owner in s.proposals
        and member["annotation_eligible"] is True
        and member["annotation_lane"] == lane
        and not member["shipment_boundaries"]
        and not member["annotation_holds"]
        and row["raster_sha256"] == p["raster_sha256"]
        and (not pair or p["sequence_check"]["evidence_sha256"] == sha(encode(pair))),
        "Changed membership or comparison",
    )
    s.plan.guard(k)
    page = s.ev.corpus.page(k)
    recheck.authorize(s.plan, k, page, p)
    if cell:
        check(
            cell["binding"]["proposal_sha256"] == p["proposal_sha256"],
            "Detached cell review",
        )
        counts = local_targets.count(data)
        if not (counts["box"] or counts["typed"]):
            return "no_attribute_support"
        if cell["errors"]:
            _confirm_derivation(s, k, row, m, p, page)
            stats["reconciled_questions"][stage] += 1
        if stage == "base":
            attributes[stage].append(row)
        else:
            check(stage == "local" and proof is not None, "Missing local scope")
            possible = attribute_opportunity.possibilities(p, m, o, data, proof, page)
            attributes[stage].append((row, possible))
        return "attributes_" + stage

    decision = s.attributes[k]["decisions"] if k in s.attributes else None
    skip = recovery._affected(p, m["allocation"]["after"], decision)
    if proof:
        skip.update(proof["erased"])
    score = recovery._contribution(p, o, row["role_anchor"], skip)
    if not score[2]:
        return "no_surviving_semantics"
    if held and not any(
        c["id"] not in skip and c["semantic_role"] is not None and c["region_kind"] is not None
        for c in p["regions"]
    ):
        return "no_potential_type"
    later[lane].append((row, score))
    stats["later_sources"][stage] += 1
    return "later_" + lane


def queues(s, pages):
    later, attributes = defaultdict(list), defaultdict(list)
    stats = defaultdict(Counter)
    for row, item, *rest in pages:
        stats["all_remaining"].update(item["remaining"])
        why = _choose(s, row, item, *rest, later, attributes, stats)
        stats["dispositions"][why] += 1
    out = {"later_" + lane: recovery._rank(later[lane]) for lane in recheck.LANES}
    local, stats["local_opportunities"] = attribute_opportunity.rank(attributes["local"])
    for section, rows in (
        ("base", priorities.rank(attributes["base"])),
        ("local", local),
    ):
        out["attributes_" + section] = [
            {k: r[k] for k in ("sha256", "page_index", "proposal_sha256")} for r in rows
        ]
    keys = [address(r) for rows in out.values() for r in rows]
    check(
        len(keys) == len(set(keys))
        and all(len(rows) == stats["dispositions"][name] for name, rows in out.items()),
        "Repeated or lost question",
    )
    out["attributes"] = out["attributes_base"] + out["attributes_local"]
    return out, dict(stats)


def run(mode, through, digest, final=False):
    modules = (
        sys.modules[__name__],
        *audit.modules(),
        abstention,
        resolution,
        recovery,
        priorities,
        attribute_review,
        attribute_opportunity,
        recheck,
        scope,
        focused,
    )
    pins = code(*modules)
    att, obs, base, meta, local, src = _open(through, digest, final)
    jobs, counts = queues(obs.inputs.s, _pages(obs, base, meta, local, src, final))
    parent = audit.directory(through, final)
    check(
        sum(counts["dispositions"].values()) == att["counts"]["primary"]
        and pins == code(*modules)
        and read_checked(parent / "summary.json", digest) == encode(att),
        "Changed certificate, code or census",
    )
    dest = ROOT / f"conditional-questions-{through:05d}"
    receipt = publish(
        mode,
        dest,
        jobs,
        parents={parent.name: digest},
        code=pins,
        through=through,
        final=final,
        use="review_priority_only",
        counts=counts,
    )
    files = {
        k + ".jsonl": dict(count=len(v), sha256=sha(b"".join(map(encode, v))))
        for k, v in jobs.items()
    }
    print(
        json.dumps(
            dict(receipt=receipt, root=str(dest), files=files, counts=counts),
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
