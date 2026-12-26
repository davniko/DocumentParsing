"""Publish private evidence for isolated rectangles on held original covers.

The input digest pins the local certificate, never the release itself. The
index covers every original review face and separates already-issued local
pages from holds. Replaying all inputs is required to verify these files.
Neither build mode authorizes a label, training, or reuse.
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
    check,
    code,
    encode,
    publish,
    read_checked,
    sha,
)

from . import anchor_roles, attribute_targets, cell_scope, certify, dataset, isolated_rects
from . import local_certificate_audit as audit

_DENY = (
    *isolated_rects._FORBIDDEN,
    "field_supervision_approved",
    "text_reuse_approved",
    "reuse_approved",
    "inventory_approved",
    "loss_mask",
)
_CITATIONS = ("fixed_and_entry", "literal_title", "historical_role")


def directory(through, final):
    return ROOT / f"{'rectangle-review' if final else 'rectangle-inspection'}-{through:05d}"


def modules():
    return list(dict.fromkeys([sys.modules[__name__], *audit.modules(), *isolated_rects.modules()]))


def _parents(through, digest, final):
    check(type(through) is int and through > 0 and type(final) is bool, "Invalid release bound")
    cert = audit.directory(through, final)
    review = audit._receipt(
        cert,
        digest,
        {
            "through",
            "protocol",
            "final",
            "counts",
            "use",
            "field_supervision_approved",
            "unrestricted_training",
            "transfer_certified",
        },
    )
    name = audit.local_release.directory(through, final).name
    check(
        review["protocol"] == audit._PROTOCOL
        and review["use"] == "local_scope_integrity_only"
        and review["code"] == code(*audit.modules())
        and type(review["through"]) is int
        and review["through"] == through
        and review["final"] is final
        and not review["files"]
        and name in review["parents"]
        and review["field_supervision_approved"]
        is review["unrestricted_training"]
        is review["transfer_certified"]
        is False,
        "Stale or overprivileged local certificate",
    )
    pin = review["parents"][name]
    obs, base, meta, att, local, src = audit._open(through, pin, final)
    check(
        review["parents"] == {local.name: pin, **src["parents"]},
        "Detached local certificate ancestry",
    )
    return cert, review, obs, base, meta, att, local, src


def _candidate(result, row, proof, p, o, review):
    audit._equal(
        {k: result[k] for k in certify._ID},
        {k: row[k] for k in certify._ID},
        "Changed rectangle identity",
    )
    check(
        result["protocol"] == isolated_rects.PROTOCOL
        and result["parent_row_sha256"] == sha(encode(row))
        and result["blocks"] == row["blocks"]
        and result["cell_blockers"] == proof["cells"]["blockers"]
        and all(result[name] is False for name in _DENY)
        and result.keys()
        == {
            *certify._ID,
            *_DENY,
            "protocol",
            "native_record_sha256",
            "parent_row_sha256",
            "measurement",
            "observation",
            "attribute_sha256",
            "alternate_sha256",
            "blocks",
            "cell_blockers",
            "isolation",
            "cells",
        }
        and result["native_record_sha256"] == row["native_record_sha256"]
        and result["measurement"] == row["measurement"]
        and result["observation"] == row["observation"]
        and result["attribute_sha256"] == (sha(encode(review)) if review else None)
        and result["cells"]
        and len({c["id"] for c in result["cells"]}) == len(result["cells"])
        and all(
            c.keys()
            == {
                "id",
                "region_index",
                "semantic_role",
                "region_kind",
                "box",
                "edges",
                "native_ids",
                "atom_indices",
                *_CITATIONS,
            }
            and c["id"] not in result["isolation"]["blocked"]
            and all(type(c[k]) is bool for k in _CITATIONS)
            for c in result["cells"]
        ),
        "Unsafe or detached rectangle candidate",
    )
    alt = o["alternate"] if o["alternate"] and o["alternate"]["changes"] else None
    check(
        result["alternate_sha256"] == (alt["observation_sha256"] if alt else None),
        "Changed rectangle frame",
    )
    boxes = alt["geometry"]["alternate_boxes"] if alt else o["screen"]["boxes"]
    atoms = defaultdict(list)
    for j, a in enumerate(o["local"]["owners"]["spans"]):
        atoms[a["region_id"]].append((j, a["native_idx"]))
    last = -1
    for c in result["cells"]:
        i = c["region_index"]
        rid = c["id"]
        check(type(i) is int and last < i < len(p["regions"]), "Invalid rectangle index")
        observed = p["regions"][i]
        check(
            rid == observed["id"]
            and c["semantic_role"] == observed["semantic_role"]
            and c["region_kind"] == observed["region_kind"]
            and encode(c["box"]) == encode(boxes[rid])
            and c["edges"] == isolated_rects._edges(o, i, rid, alt)
            and atoms[rid]
            and c["atom_indices"] == [j for j, _ in atoms[rid]]
            and c["native_ids"] == sorted({n for _, n in atoms[rid]})
            and c["historical_role"]
            is (row["role_anchor"]["regions"][i]["supported_role"] is not None)
            and (not c["literal_title"] or c["fixed_and_entry"]),
            "Changed rectangle claim or proof pointer",
        )
        last = i


def _assess(inputs, anchors, k, p, m, o, row, item, proof):
    if item["scope"] == "local":
        return "already_local", None
    check(
        item["scope"] == "held" and item["target"] is None and item["remaining"],
        "Expected an original review cover",
    )
    if p["reader_errors"]:
        return "reader_failed", None
    if row["annotation_lane"] not in {"development", "known_form"}:
        return "outside_lane", None
    if p["stratum"] == "exposed":
        return "exposed", None
    s = inputs.s
    review = s.attributes.get(k)
    decision, extra, _ = attribute_targets.decide(p, o, review)
    cells = audit.component_scope.isolate(p, m, o, cell_scope.analyze(p, m, o, decision))
    audit._equal(proof["cells"], cells, "Changed local cell veto")
    if not cells["blockers"]:
        return "no_cell_veto", None
    # The local certificate establishes the hold. Bind its exact objections
    # before deciding which holds permit the narrower physical inquiry.
    issues = audit.layout_targets.eligibility(p, m, o)[0] | extra | set(row["blocks"])
    if "maritime" in proof or "function" in proof or o["scope"]["page_role"] != "cover_bl":
        # A maritime scope proof can retire page-level objections while
        # leaving the cell hold intact. Replay that authority before ruling
        # on the old, narrower original-cover-only rectangle diagnostic.
        replayed = {}
        payload, remaining = audit._review(inputs, None, anchors, k, p, m, o, row, replayed)
        check(payload is None and remaining, "Expected held cover after scope replay")
        audit._equal(replayed, proof, "Changed cover scope evidence")
        audit._equal(item["remaining"], remaining, "Changed cover vetoes")
        return "other_veto", None
    audit._equal(item["remaining"], sorted(issues | set(cells["blockers"])), "Changed cover vetoes")
    page = s.ev.corpus.page(k)
    result = isolated_rects.analyze(p, m, o, row, review, page)
    if result is None:
        if (
            set(cells["blockers"]) - isolated_rects._LOCAL_DEFECTS
            or issues - isolated_rects._COVER - audit._CELL - audit._TABLE
            or o["scope"]["page_role"] != "cover_bl"
        ):
            return "other_veto", None
        claims = cell_scope._claims(m["semantic"], m["targeted"])
        _, _, owners = audit.track_scope._links(p, m, decision)
        if (
            isolated_rects._seeds(
                claims, o["screen"]["cardinality"], cells, m["semantic"], decision, owners
            )
            is None
        ):
            return "unlocalized_defect", None
        return "no_support", None
    replay = (anchors, page) if p["split"] == "train" else None
    certify._anchors(replay, p, m, o, row)
    _candidate(result, row, proof, p, o, review)
    return "candidate", result


def _index(row, item, status, result):
    return dict(
        **{k: row[k] for k in certify._ID},
        scope=item["scope"],
        status=status,
        blocks=row["blocks"],
        remaining=item["remaining"],
        parent_row_sha256=item["parent_row_sha256"],
        local_index_sha256=sha(encode(item)),
        trace_sha256=item["trace"]["sha256"],
        candidate_sha256=sha(encode(result)) if result else None,
        **dict.fromkeys(_DENY, False),
    )


def _summary(index, candidates):
    total = Counter()
    status = Counter()
    vetoes = Counter()
    roles = Counter()
    kinds = Counter()
    sources = set()
    shipments = set()
    isolation = set()
    for k, item in index.items():
        status[item["status"]] += 1
        total["original_review"] += 1
        total["held"] += item["scope"] == "held"
        total["evaluated"] += item["status"] in {
            "candidate",
            "no_support",
            "unlocalized_defect",
            "other_veto",
        }
        vetoes.update(item["remaining"])
        if k not in candidates:
            continue
        sources.add(k[0])
        shipments.add(item["split_group_id"])
        isolation.add(item["isolation_group_id"])
        cells = candidates[k]["cells"]
        roles.update(c["semantic_role"] for c in cells)
        kinds.update(c["region_kind"] for c in cells)
        total["rectangles"] += len(cells)
        for field in _CITATIONS:
            n = sum(c[field] for c in cells)
            total[field] += n
            total[field + "_faces"] += n > 0
    return dict(
        original_review=total["original_review"],
        held=total["held"],
        evaluated=total["evaluated"],
        candidate_faces=status["candidate"],
        rectangles=total["rectangles"],
        source_pdfs=len(sources),
        shipment_groups=len(shipments),
        isolation_groups=len(isolation),
        status=dict(status),
        remaining=dict(vetoes),
        roles=dict(roles),
        kinds=dict(kinds),
        citations={key: total[key] for f in _CITATIONS for key in (f, f + "_faces")},
    )


def _assess_all(obs, base, meta, local, src, review, final):
    inputs = obs.inputs
    s = inputs.s
    anchors = anchor_roles.Index(s.plan, s.proposals)
    prior = meta["files"].copy()
    new = src["files"].copy()
    manifest = audit._rows(base, "manifest.jsonl", prior)
    index = audit._rows(local, "index.jsonl", new)
    check(manifest.keys() == index.keys() == inputs.pages.keys(), "Incomplete source roster")
    certify._measurements(manifest, inputs.pages)
    audit._equal(
        Counter(r["route"] for r in manifest.values()), meta["routes"], "Changed base routes"
    )
    routes = Counter(i["scope"] for i in index.values())
    audit._equal(routes, src["routes"], "Changed local routes")
    bills = audit._canonical(read_checked(local / "bills.jsonl", new.pop("bills.jsonl")))
    issued = bills["breakdown"]["eligible"]["combined"]["tiers"]["issued"]
    reviewed = sum(r["route"] == "review" for r in manifest.values())
    audit._equal(
        review["counts"],
        dict(
            routes=dict(routes),
            issued=issued,
            local_counts=src["counts"]["all"],
            reviewed=reviewed,
            primary=len(manifest),
        ),
        "Wrong certified population",
    )
    candidates = {}
    faced = {}
    seen = set()
    stream = iter(obs.rows())
    for i, keys in enumerate(inputs.blocks):
        extra = audit._Slices(local, i, new)
        for k in keys:
            record = next(stream, None)
            check(
                record is not None and record[0] == k and k not in seen,
                "Reordered or missing observation",
            )
            seen.add(k)
            _, m, o, ref = record
            row, item = manifest[k], index[k]
            audit._entry(row, item, base.name, local.name, True)
            if row["route"] != "review":
                continue
            trace = extra.read("proofs", k, item["trace"])
            if row["role"] != "F":
                continue
            p = s.proposals[k]
            audit._source(inputs, k, p, m, o, ref, row, final)
            check(
                trace["proposal_sha256"] == row["proposal_sha256"]
                and trace["training_approved"] is False
                and trace["remaining"] == item["remaining"],
                "Detached local cover trace",
            )
            status, result = _assess(inputs, anchors, k, p, m, o, row, item, trace["proof"])
            if result is not None:
                candidates[k] = result
            faced[k] = _index(row, item, status, result)
        extra.finish()
    check(next(stream, None) is None and seen == set(s.work), "Incomplete observation stream")
    for k in manifest.keys() - seen:
        audit._entry(manifest[k], index[k], base.name, local.name, False)
    check(
        faced.keys()
        == {k for k, r in manifest.items() if r["role"] == "F" and r["route"] == "review"}
        and candidates.keys() == {k for k, r in faced.items() if r["status"] == "candidate"},
        "Detached rectangle population",
    )
    # Other target payloads are covered by the pinned certificates. Check
    # every byte without materializing another release or copying its values.
    for root, files in ((base, prior), (local, new)):
        for name, pin in files.items():
            check(not name.startswith("proofs/"), "Unvisited proof shard")
            read_checked(root / name, pin)
    cuts = defaultdict(dict)
    for k, r in faced.items():
        for cut in ("lane/" + r["annotation_lane"], "split/" + r["split"]):
            cuts[cut][k] = r
    totals = dict(
        all=_summary(faced, candidates),
        by_cut={name: _summary(rows, candidates) for name, rows in cuts.items()},
    )
    return dict(
        index=[faced[k] for k in sorted(faced)],
        candidates=[candidates[k] for k in sorted(candidates)],
    ), totals


def run(mode, through, digest, final):
    check(mode in {"build", "verify"}, "Unknown review mode")
    pins = code(*modules())
    cert, review, obs, base, meta, att, local, src = _parents(through, digest, final)
    tables, counts = _assess_all(obs, base, meta, local, src, review, final)
    audit._equal(meta["census"], dataset.inventory(obs.inputs, through, final), "Census drift")
    parents = {cert.name: digest, **review["parents"]}
    sources = {
        cert.name: review,
        local.name: src,
        base.name: meta,
        f"{'certificate' if final else 'inspection'}-{through:05d}": att,
    }
    check(sources.keys() == parents.keys(), "Changed source graph")
    for name, pin in parents.items():
        expected = sources[name]
        check(
            read_checked(ROOT / name / "summary.json", pin) == encode(expected)
            and audit._files(ROOT / name) == expected["files"].keys(),
            "Changed review source",
        )
    check(pins == code(*modules()), "Changed review code")
    dest = directory(through, final)
    check(not dest.is_symlink(), "Unsafe review destination")
    files = {name + ".jsonl" for name in tables}
    if dest.exists():
        existing = audit._files(dest)
        check(
            existing == files if mode == "verify" else existing <= files,
            "Unexpected rectangle output",
        )
    receipt = publish(
        mode,
        dest,
        tables,
        code=pins,
        parents=parents,
        through=through,
        final=final,
        counts=counts,
        protocol=isolated_rects.PROTOCOL,
        use="private_rectangle_review_only",
        unrestricted_training=False,
        transfer_certified=False,
        **{f: False for f in _DENY if f != "training_approved"},
    )
    print(
        json.dumps(
            dict(
                receipt=receipt,
                faces=counts["all"]["candidate_faces"],
                rectangles=counts["all"]["rectangles"],
            )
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
