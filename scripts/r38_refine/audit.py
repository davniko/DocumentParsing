"""Publish deterministic page and packet diagnostics for a sealed R38 extraction.

Run build then verify against the exact extraction receipt. Shards only bound
memory. They have no effect on eligibility, model labels or document order.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import cv2

from document_ocr.label_schemas import mpci_bill_of_lading
from scripts.r38_supervision import (
    development,
    fonts,
    frames,
    native,
    release,
    vectors_native,
    wired,
)
from scripts.r38_supervision.store import PARENT, ROOT, address, check, code, encode, save, sha

from . import (
    abstention,
    adjudicate,
    adjudicate_schema,
    cell_history,
    evidence,
    focus_compare,
    focused,
    geometry,
    geometry_checks,
    ink,
    ink_layout,
    invariance_check,
    packet,
    packet_evidence,
    resolution,
    resolution_evidence,
    rule_audit,
    scope,
    style,
    style_pdf,
    typography,
)

# About 16 MiB of encoded observations per block on the first 273 sources.
SHARD = 64


def modules():
    return [
        sys.modules[__name__],
        *release.modules(),
        *cell_history.modules(),
        abstention,
        *focused.modules(),
        focus_compare,
        mpci_bill_of_lading,
        development,
        fonts,
        frames,
        native,
        vectors_native,
        wired,
        adjudicate,
        adjudicate_schema,
        evidence,
        geometry,
        geometry_checks,
        ink,
        ink_layout,
        invariance_check,
        packet,
        packet_evidence,
        resolution,
        resolution_evidence,
        rule_audit,
        scope,
        style,
        style_pdf,
        typography,
    ]


def counts(row):
    c = Counter(attempted=1, parsed=int(row["semantic"] is not None))
    c.update({"peer_" + k: v for k, v in row["variation"]["counts"].items()})
    c["rectangles"] = len(row["rules"]["rectangles"])
    c["rectangles_four_pdf_sides"] = sum(
        r["all_pdf_corroborated"] for r in row["rules"]["rectangles"]
    )
    if row["semantic"] is None:
        check(
            row["stage_status"] == "reader_failed"
            and all(row[k] is None for k in ("ink", "style", "allocation", "typography")),
            "Unbound failure or fabricated observation",
        )
        return c
    check(row["stage_status"] != "reader_failed", "Failure used as evidence")
    if row["comparison_derivation"]:
        c["deduplicated_comparisons"] += 1
        c["preserved_unknowns"] += len(row["comparison_derivation"]["lines"])
    if row["targeted"]:
        c["targeted_pages"] += 1
        c.update({"targeted_" + k: v for k, v in row["targeted"]["counts"].items()})
    c.update({"ink_" + k: v for k, v in row["ink"]["counts"].items()})
    for target, states in row["semantic"]["counts"].items():
        c.update({target + "_" + k: v for k, v in states.items()})
    for r in row["typography"]["regions"]:
        c["caption_height_" + r["caption_h_status"]] += 1
        c["static_bucket_" + r["n_static_lines_status"]] += 1
    for r in row["rules"]["regions"]:
        for edge in r["edges"].values():
            c["edge_" + edge["comparison"]] += 1
            if edge["pdf_status"] == "corroborated":
                c["edge_pdf_" + edge["comparison"]] += 1
    g = row["allocation"]
    c["allocation_edits"] = len(g["changes"])
    expected = {
        "strict_spills",
        "polygon_spills",
        "polygon_center_outside",
        "overlap_pairs",
        "substantial_overlap_pairs",
    }
    for name in ("before", "after"):
        check(g[name].keys() == expected, "Incomplete allocation evidence")
        for problem, items in g[name].items():
            check(len(set(map(encode, items))) == len(items), "Duplicate allocation evidence")
            c[name + "_" + problem] += len(items)
            c[name + "_pages_" + problem] += bool(items)
    for problem, after in g["after"].items():
        check(
            set(map(encode, after)) <= set(map(encode, g["before"][problem])),
            "Allocation introduced a regression",
        )
    return c


def blocks(mode, out, s, workers):
    totals = defaultdict(Counter)
    files = {}
    page_index = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, keys in enumerate(batched(s.work, SHARD)):
            name = f"measurements/{i:04d}.jsonl"
            buf = bytearray()
            for k, row in zip(keys, pool.map(s.measure, keys), strict=True):
                check(
                    k == address(row)
                    and row["training_approved"] is False
                    and k not in page_index
                    and row["proposal_sha256"] == s.proposals[k]["proposal_sha256"],
                    "Detached or duplicate measurement",
                )
                c = counts(row)
                for group in (
                    "all",
                    "lane/" + row["annotation_lane"],
                    "stratum/" + s.proposals[k]["stratum"],
                    "split/" + s.members[k]["split"],
                    "role/" + s.members[k]["role"],
                ):
                    totals[group].update(c)
                data = encode(row)
                page_index[k] = dict(file=name, offset=len(buf), length=len(data), sha256=sha(data))
                buf.extend(data)
            files[name] = save(mode, out / name, bytes(buf))
            print("Measured", len(page_index), "of", len(s.work), flush=True)
    check(page_index.keys() == set(s.work), "Incomplete bill audit")
    return files, page_index, dict(totals)


def status(m, p, measurement):
    if m["annotation_eligible"]:
        if p is None:
            decision = "awaiting_bill_read"
        else:
            decision = "bill_reader_failed" if p["reader_errors"] else "bill_measured"
        check((p is None) == (measurement is None), "Missing or unexpected bill measurement")
    else:
        check(measurement is None, "Restricted page in bill audit")
        if m["limited_review_eligible"]:
            if p is None:
                decision = "awaiting_limited_read"
            else:
                decision = "limited_reader_failed" if p["reader_errors"] else "visible_print_only"
        else:
            check(p is None, "Read on hold")
            decision = "withheld_by_scope"
    return dict(
        **{
            k: m[k]
            for k in (
                "sha256",
                "page_index",
                "pdf_id",
                "logical_index",
                "use",
                "split",
                "annotation_lane",
                "annotation_holds",
                "role",
                "split_group_id",
                "isolation_group_id",
            )
        },
        decision=decision,
        measurement=measurement,
        proposal_sha256=p["proposal_sha256"] if p else None,
        training_approved=False,
    )


def run(mode, through, digest, workers):
    check(workers > 0 and through > 0, "Invalid audit window")
    pins = code(*modules())
    s = evidence.Evidence(through, digest)
    out = ROOT / f"audit-{through:05d}"
    files, index, groups = blocks(mode, out, s, workers)
    pages = [status(s.members[k], s.proposals.get(k), index.get(k)) for k in sorted(s.members)]
    packets = [s.sequence(d) for d in s.docs.values()]
    for name, data in (("pages.jsonl", pages), ("packets.jsonl", packets)):
        files[name] = save(mode, out / name, b"".join(map(encode, data)))
    summary = dict(
        pages=len(pages),
        packets=len(packets),
        outcomes=Counter(p["decision"] for p in pages),
        sequence_supported=sum(d["sequence_supported"] for d in packets),
        strata=groups,
    )
    check(pins == code(*modules()), "Audit code changed during execution")
    receipt = save(
        mode,
        out / "summary.json",
        encode(
            dict(
                selection_sha256=PARENT,
                parents={
                    s.name: digest,
                    "membership": scope.MEMBERSHIP,
                    "invariance_membership": evidence.PEERS,
                },
                code=pins,
                files=files,
                training_approved=False,
                counts=summary,
                opencv=cv2.__version__,
                use="private_measurements_only",
            )
        ),
    )
    print(
        json.dumps(
            dict(
                receipt=receipt,
                outcomes=summary["outcomes"],
                sequences=summary["sequence_supported"],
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
    parser.add_argument("--workers", type=int, required=True)
    run(**vars(parser.parse_args()))
