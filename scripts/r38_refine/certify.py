"""Independently read back a pinned V7 dataset or private preview.

Validate every issued byte range, every mask, the complete occurrence ledger,
the physical frame and the model-specific permissions. Produce an auditable
account of what can and cannot be trained from the inventory. No thresholds
on class balance or sample size silently promote a dataset to model readiness.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2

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

from . import (
    agreement,
    anchor_roles,
    attribute_agreement,
    corroboration,
    coverage,
    dataset,
    evidence,
    layout_targets,
    local_certificate,
    masks,
    membership,
    observations,
    occurrence,
    screen,
)

# Both endpoints must have their registered JSON types. Agreement alone
# would accept False in place of page zero or 1.0 in place of a true flag.
_ID_TYPES = {
    "sha256": str,
    "page_index": int,
    "logical_index": int,
    "pdf_id": str,
    "split": str,
    "annotation_lane": str,
    "split_group_id": str,
    "isolation_group_id": str,
    "proposal_sha256": str,
    "benchmark24_block": bool,
    "prior_reader_block": bool,
}
_ID = tuple(_ID_TYPES)
_DENY = ("unmasked_training_approved", "transfer_approved", "text_reuse_approved", "clerk_approved")
_ALLOW = {
    "protocol",
    "view",
    "targets",
    "training_approved",
    "field_supervision_approved",
    "loss_weight",
    "missing_state",
    *_ID,
    *_DENY,
}


def modules():
    return [
        sys.modules[__name__],
        *dataset.modules(),
        *agreement.modules(),
        *attribute_agreement.modules(),
        *corroboration.modules(),
        coverage,
        local_certificate,
        membership,
        occurrence,
    ]


def validate_record(r, payload, final, *, disputed_placement=False):
    check(
        payload.keys() == _ALLOW
        and all(
            type(payload[k]) is type(r[k]) is required and payload[k] == r[k]
            for k, required in _ID_TYPES.items()
        )
        and payload["view"] == r["route"] in ("joint", "measurements")
        and payload["protocol"] == dataset.PROTOCOL
        and payload["missing_state"] == "[UNLABELED]"
        and payload["training_approved"]
        is r["training_approved"]
        is (final and r["route"] == "joint")
        and payload["field_supervision_approved"] is final
        and all(payload[f] is False for f in _DENY)
        and (
            type(payload["loss_weight"]) is int and payload["loss_weight"] == 1
            if final
            else payload["loss_weight"] is None
        )
        and not r["blocks"]
        and not r["annotation_holds"]
        and r["split"] in ("train", "expansion")
        and r["use"] == "bill"
        and r["annotation_lane"] in ("development", "known_form"),
        "Unexpected or overprivileged supervision",
    )
    d = masks.validate(payload["targets"])
    expected = layout_targets.gaps(d)
    if disputed_placement:
        expected = sorted({*expected, "disputed_placement"})
    check(
        expected == r["joint_gaps"] and (not r["joint_gaps"]) == (r["route"] == "joint"),
        "Unreported joint gaps",
    )
    check(
        d["conditioning"]["values"]["page_role"]
        in {"F": {"cover_bl"}, "R": {"continuation_rider", "hybrid_rider"}, "L": {"legal_terms"}}[
            r["role"]
        ],
        "Wrong local role",
    )
    return d


def geometry(d, p, m, o, row):
    boxes, blocked = screen.geometry(p, m["allocation"])
    check(
        not blocked
        and boxes == o["screen"]["boxes"]
        and not o["scope"]["blocks"]
        and not o["local"]["controls"]["blocks"]
        and len(boxes) == len(d["region_order"]) <= masks.REGION_COUNT
        and not p["reader_errors"]
        and p["transport"] not in ("other", "air", "road")
        and p["page_role"] == d["conditioning"]["values"]["page_role"]
        and d["page"]["values"]["aspect_ratio"] == p["aspect_ratio"],
        "Ineligible physical proposal",
    )
    if row["alternate_sha256"]:
        alt = o["alternate"]
        check(
            alt["observation_sha256"] == row["alternate_sha256"]
            and alt["proposal_sha256"] == row["proposal_sha256"]
            and alt["geometry"]["original_boxes"] == boxes,
            "Detached alternate frame",
        )
        boxes = alt["geometry"]["alternate_boxes"]
    check(
        d["region_order"]
        == sorted(boxes, key=lambda i: (boxes[i][1], boxes[i][0], boxes[i][3], boxes[i][2], i)),
        "Wrong layout order",
    )
    rows = d["regions"][: len(boxes)]
    for j, key in enumerate(masks.XY):
        coords = []
        for rid, slot in zip(d["region_order"], rows, strict=True):
            v = slot["values"][key]
            if v is not None:
                check(v == boxes[rid][j], "Unbound or displaced coordinate")
                coords.append(v)
        margin = d["page"]["values"][masks.MARGINS[j]]
        expected = (min(coords) if j < 2 else 1 - max(coords)) if len(coords) == len(rows) else None
        check(margin == expected, "Unproven or omitted margin")


def _measurements(manifest, pages):
    """Audit the references themselves, including held and unrequested records."""
    check(manifest.keys() == pages.keys(), "Missing or foreign audit record")
    for k, item in pages.items():
        ref = manifest[k]["measurement"]
        check(
            ref == item["measurement"]
            and (ref is None or type(ref["offset"]) is type(ref["length"]) is int),
            "Detached audit measurement range",
        )


def _stage(p, m, o, row, d, s, packet):
    """An empty list in the export must not override a disqualifying observation."""
    k = address(row)
    check(
        o["screen"] == screen.screen(p, s.members[k], m, packet)
        and row["stage2_screen"] == o["screen"]["blocks"],
        "Changed structural screen",
    )
    issues, warnings = layout_targets.eligibility(p, m, o)
    proof = None
    if "cargo_structure_unresolved" in o["screen"]["blocks"]:
        proof = dataset.internal_rules.analyze(m, p, s.ev.corpus.page(k), originals=s.ev)
        check(
            proof
            and proof["verified"]
            and not any(any(c["mask"].values()) for c in d["tables"]["cargo"]),
            "Unverified cargo veto removal",
        )
        layout_targets.resolve_alarm(p, o, proof, issues, warnings)
    check(
        row["header_alarm"] == proof and not issues and warnings <= set(row["warnings"]),
        "Unresolved or unreported release restriction",
    )


def _anchors(replay, p, m, o, row):
    """Only historical train covers can use an anchor as an independent role proof."""
    anchor = row["role_anchor"]
    check(
        anchor["proposal_sha256"] == p["proposal_sha256"]
        and anchor["training_approved"] is anchor["reuse_approved"] is False,
        "Unbound historical role proof",
    )
    if p["split"] == "train" and p["role"] == "F":
        check(replay is not None, "Missing historical source replay")
        index, page = replay
        check(
            encode(anchor) == encode(index.analyze(m, p, page, o["local"]["owners"])),
            "Changed historical role proof",
        )
    else:
        check(
            replay is None
            and anchor["version"] is None
            and all(
                item["supported_role"] is None
                and item["proof"] is None
                and item["candidate"] is False
                for item in anchor["regions"]
            ),
            "Ineligible historical role claim",
        )


def _validate(inputs, replay, p, m, o, row, payload, final):
    s = inputs.s
    k = address(row)
    check(m["semantic"] and o["local"], "Missing local evidence for issued record")
    disputed = any(v["placement_status"] == "disputed" for v in m["semantic"]["spans"])
    d = validate_record(row, payload, final, disputed_placement=disputed)
    _stage(p, m, o, row, d, s, inputs.packets[p["pdf_id"]])
    geometry(d, p, m, o, row)
    _anchors(replay, p, m, o, row)
    corroboration.validate(p, m, o, row, d, s.attributes.get(k))
    local_certificate.validate(d, p, m, o, row)


def read_group(root, files, unread, number, group, manifest):
    buffers = {}
    cursor = Counter()
    for k, m, o, ref in group:
        row = manifest[k]
        check(
            row["observation"] == ref
            and all(type(row["observation"][name]) is type(v) for name, v in ref.items())
            and row["proposal_sha256"] == o["proposal_sha256"],
            "Detached observation range",
        )
        link = row["target"]
        payload = None
        if link is not None:
            check(row["route"] in ("measurements", "joint"), "Review contains supervision")
            name = f"{row['route']}/{number:04d}.jsonl"
            check(
                set(link) == {"file", "offset", "length", "sha256"}
                and link["file"] == name
                and type(link["offset"]) is type(link["length"]) is int
                and cursor[name] == link["offset"]
                and link["length"] > 0,
                "Noncontiguous or foreign target range",
            )
            if name not in buffers:
                check(name in unread, "Unlisted or repeated shard")
                buffers[name] = read_checked(root / name, files[name])
                unread.remove(name)
            end = cursor[name] + link["length"]
            raw = buffers[name][cursor[name] : end]
            check(len(raw) == link["length"] and sha(raw) == link["sha256"], "Corrupt target slice")
            payload = json.loads(raw)
            check(
                raw == encode(payload) and address(payload) == k,
                "Noncanonical or substituted target",
            )
            cursor[name] = end
        yield k, m, o, row, payload
    check(all(cursor[f] == len(buf) for f, buf in buffers.items()), "Unindexed target bytes")


def _shard(stream, keys):
    """Keep only one decoded observation above the already buffered audit shard."""
    for k in keys:
        item = next(stream, None)
        check(item is not None and item[0] == k, "Reordered audit group")
        yield item


def _checked_rows(root, files, unread, obs, manifest, final):
    """Overlap authenticated native reads with the matching audit shard.

    Only the historical cover proof needs the original OCR. One reader
    bounds both concurrency and memory. No detector or PDF work runs in
    the worker. Every future is joined before accepting its target.
    """
    inputs = obs.inputs
    s = inputs.s
    covers = {
        k: p
        for k, p in s.proposals.items()
        if manifest[k]["target"] and p["split"] == "train" and p["role"] == "F"
    }
    stream = iter(obs.rows())
    with ThreadPoolExecutor(max_workers=1) as worker:
        index = worker.submit(anchor_roles.Index, s.plan, covers) if covers else None
        for number, keys in enumerate(inputs.blocks):
            reads = {k: worker.submit(s.ev.corpus.page, k) for k in keys if k in covers}
            group = _shard(stream, keys)
            for k, m, o, row, payload in read_group(root, files, unread, number, group, manifest):
                check(row["stage2_screen"] == o["screen"]["blocks"], "Detached structural review")
                if payload is not None:
                    replay = (index.result(), reads.pop(k).result()) if k in reads else None
                    _validate(inputs, replay, s.proposals[k], m, o, row, payload, final)
                yield k, m, row, payload
            check(not reads, "Leftover historical cover")
        check(next(stream, None) is None, "Unindexed audit group")


def run(mode, through, digest, final):
    pins = code(*modules())
    root = dataset.directory(through, final)
    meta = acquire.pinned(root.name, digest)
    check(
        meta["final"] is final
        and meta["through"] == through
        and meta["use"] == ("masked_layout_only" if final else "private_preview")
        and meta["protocol"] == dataset.PROTOCOL
        and meta["code"] == code(*dataset.modules())
        and meta["unmasked_training_approved"] is False,
        "Unavailable or mismatched dataset contract",
    )
    obs = observations.Observations(through, meta["parents"][f"observations-{through:05d}"])
    inputs = obs.inputs
    s = inputs.s
    check(
        meta["parents"] == obs.parents
        and meta["census"] == dataset.inventory(inputs, through, final),
        "Unverified census or lineage",
    )
    files = meta["files"]
    check(
        set(files) | {"summary.json"}
        == {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()},
        "Unexpected or missing dataset file",
    )
    manifest = evidence.unique(table(root, "manifest.jsonl", files))
    _measurements(manifest, inputs.pages)
    unread = set(files) - {"manifest.jsonl"}
    occurrences, inventory = occurrence.analyze(s, manifest, final=final)
    stats = {}
    attrs = {}
    activity = coverage.Coverage()
    count = Counter()
    population = Counter()
    for k, m, row, payload in _checked_rows(root, files, unread, obs, manifest, final):
        p = s.proposals[k]
        if payload is not None:
            population["layouts"] += 1
            population["layout/" + row["role"]] += 1
            if row["training_approved"]:
                population["joint/" + row["role"]] += 1
        count.update(dataset.counters(row, payload))
        agreement.update(stats, m, p, row)
        attribute_agreement.update(attrs, m, p, row, s.attributes.get(k))
        activity.add(row, payload)
    check(
        not unread
        and count == meta["counts"]["all"]
        and len(s.work) == count["pages"]
        and Counter(row["route"] for row in manifest.values()) == meta["routes"]
        and pins == code(*modules())
        and meta["census"] == dataset.inventory(inputs, through, final),
        "Unaccounted shard, stale inputs or divergent population",
    )
    results = dict(
        occurrences=occurrences,
        coverage=[activity.report()],
        agreement=[agreement.finalize(stats)],
        attributes=[attribute_agreement.finalize(attrs)],
    )
    target = ROOT / f"{'certificate' if final else 'inspection'}-{through:05d}"
    receipt = publish(
        mode,
        target,
        results,
        parents={root.name: digest},
        code=pins,
        counts=inventory,
        use="scope_integrity_and_coverage_only",
        population=dict(population),
        unrestricted_training=False,
        transfer_certified=False,
        final=final,
    )
    print(
        json.dumps(
            dict(
                receipt=receipt,
                population=dict(population),
                routes=meta["routes"],
                calls=inventory["calls"],
                pairs=inventory["pairs"],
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
