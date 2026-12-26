"""Join a certified base with non-overlapping, positive cell observations.

The source review disposition and the page veto remain on the parent. Only
the isolated heads on the named cells have supervision permission. A pointer
always identifies one owner and one exact byte range. No copy of an earlier
payload is republished as an extra sample.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import batched

import cv2

from scripts.r38_supervision import acquire
from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    check,
    code,
    encode,
    read_checked,
    save,
    sha,
    table,
)

from . import (
    audit,
    bill_coverage,
    cell_objections,
    certify,
    coverage,
    dataset,
    evidence,
    local_decision,
    observations,
)

PROTOCOL = "r38_conditional_cell_observations_v1"


def modules():
    return [sys.modules[__name__], *local_decision.modules(), *bill_coverage.modules()]


def directory(through, final):
    return ROOT / f"{'local-release' if final else 'local-inspection'}-{through:05d}"


def package(row, data, proof, final):
    check(
        row["route"] == "review"
        and row["target"] is None
        and row["blocks"]
        and row["training_approved"] is False
        and not row["annotation_holds"]
        and row["split"] in ("train", "expansion")
        and row["use"] == "bill"
        and row["annotation_lane"] in {"development", "known_form"}
        and row["source_decision"] == "bill_measured"
        and data is not None
        and proof["target_sha256"] == sha(encode(data)),
        "Ineligible local payload",
    )
    return dict(
        **{x: row[x] for x in certify._ID},
        protocol=PROTOCOL,
        view="conditional_cells",
        targets=data,
        scope_sha256=sha(encode(proof)),
        training_approved=False,
        field_supervision_approved=final,
        loss_weight=1 if final else None,
        missing_state="[UNLABELED]",
        packet_inheritance_approved=False,
        inventory_approved=False,
        **dict.fromkeys(certify._DENY, False),
    )


def _add(shards, number, part, record):
    name = f"{part}/{number:04d}.jsonl"
    raw = encode(record)
    data = shards[name]
    link = dict(file=name, offset=len(data), length=len(raw), sha256=sha(raw))
    data.extend(raw)
    return link


def _index(row, scope, owner, target, trace, pending):
    check(
        (scope == "held") == bool(pending) == (target is None) == (owner is None)
        and (scope == "base") == bool(row["target"])
        and (scope != "local" or trace is not None),
        "Ambiguous cell coverage",
    )
    return dict(
        **{k: row[k] for k in (*certify._ID, "role", "use")},
        scope=scope,
        owner=owner,
        target=target,
        trace=trace,
        parent_route=row["route"],
        parent_row_sha256=sha(encode(row)),
        remaining=pending,
        training_approved=False,
    )


def _parents(through, digest, final):
    label = f"{through:05d}"
    name = ("certificate-" if final else "inspection-") + label
    root = dataset.directory(through, final)
    cert = acquire.pinned(name, digest)
    check(
        cert["final"] is final
        and cert["code"] == code(*certify.modules())
        and cert["unrestricted_training"] is cert["transfer_certified"] is False
        and cert["parents"].keys() == {root.name},
        "Stale certificate",
    )
    for f, h in cert["files"].items():
        read_checked(ROOT / name / f, h)
    meta = acquire.pinned(root.name, cert["parents"][root.name])
    check(
        meta["through"] == through
        and meta["final"] is final
        and meta["code"] == code(*dataset.modules())
        and meta["protocol"] == dataset.PROTOCOL
        and meta["unmasked_training_approved"] is False,
        "Wrong dataset",
    )
    obs = observations.Observations(through, meta["parents"]["observations-" + label])
    check(
        meta["parents"] == obs.parents
        and meta["census"] == dataset.inventory(obs.inputs, through, final),
        "Incomplete local release lineage",
    )
    return root, meta, obs, {name: digest, **cert["parents"]}


def _counts(proof, pending):
    c = Counter()
    for name in pending:
        c["held/" + name] += 1
    if not pending:
        c.update("isolated/" + v for v in proof["issues"])
        c.update("erased_track/" + v for v in proof["erased_tracks"])
        c["erased_cells"] = len(proof["erased"])
        # A later sheet can have no proven subtype even before a dependency
        # veto. Count final nulls once, including any overlap with that veto.
        missing = proof["controls"]["role"] is None
        veto = proof["masked_role"]
        check(type(veto) is bool and (not veto or missing), "Role survives dependency veto")
        c["masked_page_role"] = int(missing)
        c["dependency_vetoed_page_role"] = int(veto)
        c["taken"] = 1
        c["with_exclusions"] = int(bool(proof["erased"]))
        if proof.get("function"):
            c["function/" + str(proof["function"]["function"])] += 1
        if proof.get("wall"):
            c["wall/" + proof["wall"]["reason"]] += 1
    return c


def _process(mode, root, meta, obs, dest, final):
    s = obs.inputs.s
    files = meta["files"]
    manifest = evidence.unique(table(root, "manifest.jsonl", files))
    certify._measurements(manifest, obs.inputs.pages)
    unread = set(files) - {"manifest.jsonl"}
    proc = local_decision.Processor(obs.inputs)
    report = bill_coverage.Report(s)
    measures = coverage.Coverage()
    result = {}
    index = {}
    counts = defaultdict(Counter)
    for i, batch in enumerate(batched(obs.rows(), audit.SHARD)):
        shards = defaultdict(bytearray)
        for k, m, o, row, payload in certify.read_group(root, files, unread, i, batch, manifest):
            check(
                k not in index and row["stage2_screen"] == o["screen"]["blocks"],
                "Changed or repeated source",
            )
            p = s.proposals[k]
            scope = "base"
            target = row["target"]
            owner = root.name
            trace = None
            pending = []
            if payload:
                disputed = any(v["placement_status"] == "disputed" for v in m["semantic"]["spans"])
                data = certify.validate_record(row, payload, final, disputed_placement=disputed)
                measures.add(row, payload)
            else:
                data, pending, proof = proc.evaluate(k, m, o, row)
                check((data is None) == bool(pending), "Unaccounted cell view")
                private = dict(
                    sha256=k[0],
                    page_index=k[1],
                    proposal_sha256=p["proposal_sha256"],
                    proof=proof,
                    remaining=pending,
                    training_approved=False,
                )
                trace = _add(shards, i, "proofs", private)
                if data is not None:
                    scope = "local"
                    owner = dest.name
                    cell_objections.verify(o, data)
                    payload = package(row, data, proof, final)
                    target = _add(shards, i, "cells", payload)
                    measures.add(dict(row, target=target, route="conditional_cells"), payload)
                else:
                    scope = "held"
                    owner = None
                    measures.add(row, None)
                delta = _counts(proof, pending)
                for cut in ("all", row["annotation_lane"], row["role"]):
                    counts[cut].update(delta)
            report.observe(k, p, row, data, scope=scope)
            index[k] = _index(row, scope, owner, target, trace, pending)
        for name, buf in shards.items():
            result[name] = save(mode, dest / name, bytes(buf))
    check(not unread and index.keys() == set(s.work), "Lost observation or shard")
    for k in manifest.keys() - index.keys():
        row = manifest[k]
        check(
            not row["target"]
            and row["route"] == row["source_decision"]
            and row["route"] not in {"bill_measured", "bill_reader_failed"},
            "Unvisited bill",
        )
        index[k] = _index(row, "held", None, None, None, [row["route"]])
        report.observe(k, s.proposals.get(k), row, None, scope="held")
    routes = Counter(v["scope"] for v in index.values())
    stats = report.export()
    issued = stats["breakdown"]["eligible"]["combined"]["tiers"]["issued"]
    check(
        routes["base"] == sum(meta["routes"].get(r, 0) for r in ("measurements", "joint"))
        and routes["local"] == counts["all"]["taken"]
        and routes["base"] + routes["local"] == issued["pages"],
        "Inconsistent coverage report",
    )
    result["index.jsonl"] = save(
        mode, dest / "index.jsonl", b"".join(encode(index[k]) for k in sorted(index))
    )
    for f, v in (("coverage.jsonl", measures.report()), ("bills.jsonl", stats)):
        result[f] = save(mode, dest / f, encode(v))
    return result, routes, dict(counts), issued


def run(mode, through, digest, final):
    pins = code(*modules())
    root, meta, obs, parents = _parents(through, digest, final)
    dest = directory(through, final)
    files, routes, counts, issued = _process(mode, root, meta, obs, dest, final)
    check(
        pins == code(*modules())
        and meta["census"] == dataset.inventory(obs.inputs, through, final)
        and set(files)
        == {
            p.relative_to(dest).as_posix()
            for p in dest.rglob("*")
            if p.is_file() and p != dest / "summary.json"
        },
        "Local release drift or orphan file",
    )
    output = dict(
        protocol=PROTOCOL,
        selection_sha256=PARENT,
        through=through,
        code=pins,
        parents=parents,
        files=files,
        final=final,
        training_approved=False,
        unrestricted_training=False,
        transfer_certified=False,
        use="conditional_cells_only" if final else "private_preview",
        counts=counts,
        routes=dict(routes),
    )
    receipt = save(mode, dest / "summary.json", encode(output))
    print(json.dumps(dict(receipt=receipt, routes=dict(routes), issued=issued)))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
