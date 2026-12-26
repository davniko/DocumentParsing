"""Audit archived physical measurements against the deterministic contrast path.

Full and cropped rereads are tied to the exact original bytes. Preserve those
bindings. Compare by original reader ID, including any effects of reordering.
A changed coordinate, table or class goes to review. A change to a diagnostic
such as a raw contrast peak is distinct from a change in a supervision field.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2

from scripts.r38_supervision import acquire, release
from scripts.r38_supervision.store import ROOT, check, code, encode, publish, sha

from . import scope

_FIELDS = (
    "box_norm_canonical",
    "borders",
    "fill_style",
    "orientation",
    "caption_h_norm",
    "n_static_lines_bucket",
)
_PAGE = (
    "default_border_weight",
    "outer_margins_norm",
    "cargo_columns",
    "container_columns",
    "freight_columns",
    "reader_to_canonical",
    "extent_audit",
)


def compare(k, p, q):
    check(
        p["reader_errors"] == q["reader_errors"]
        and p["attempts"] == q["attempts"]
        and p["training_approved"] is q["training_approved"] is False
        and (p["source_sha256"], p["source_page_index"])
        == k
        == (q["source_sha256"], q["source_page_index"])
        and p["native_ref"] == q["native_ref"]
        and p["raster_sha256"] == q["raster_sha256"]
        and p["primitive_sha256"] == q["primitive_sha256"],
        "Physical replay changed upstream evidence",
    )

    def regions(row):
        return {r["reader_id"]: r for r in row["regions"] or ()}

    before, after = regions(p), regions(q)
    check(
        before.keys() == after.keys()
        and len(before) == len(p["regions"] or ()) == len(q["regions"] or ()),
        "Reader region mismatch",
    )
    pages = {key: q[key] for key in _PAGE if p[key] != q[key]}
    fields = []
    stats = Counter()
    for rid, a in before.items():
        b = after[rid]
        check(a["box_norm_raw_vlm"] == b["box_norm_raw_vlm"], "Changed source coordinates")
        changes = {field: b[field] for field in _FIELDS if a[field] != b[field]}
        if changes:
            fields.append(
                dict(reader_id=rid, original_id=a["id"], next_id=b["id"], changes=changes)
            )
        for side, detail in a["edge_details"].items():
            new = b["edge_details"][side]
            for name in set(detail) | set(new):
                if detail.get(name) != new.get(name):
                    stats[name] += 1
    return dict(
        sha256=k[0],
        page_index=k[1],
        proposal_sha256=p["proposal_sha256"],
        replay_before_pair_sha256=q["proposal_sha256"],
        affected_values=fields,
        affected_page=pages,
        diagnostics=dict(stats),
        target_conflict=bool(fields or pages),
        training_approved=False,
    )


def run(mode, workers):
    check(workers > 0, "Invalid worker count")
    modules = [sys.modules[__name__], scope, *release.modules()]
    pins = code(*modules)
    first = scope.original()["counts"]["calls"]
    ledger = scope.snapshot(first)
    jobs = acquire.index((r for r in ledger if "first_page" not in r[1]), pairs=False)
    ev = release.Evidence()
    plan = scope.Plan(ev.corpus)
    check(jobs.keys() == plan.original.keys(), "Lost physical replay input")

    def inspect(k):
        plan.guard(k)
        key, q = ev.evaluate((k, jobs[k]))
        check(k == key, "Reordered original observation")
        return compare(k, plan.original[k], q)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(inspect, sorted(jobs)))
    counts = dict(
        pages=len(rows),
        changed_diagnostics=sum(bool(r["diagnostics"]) for r in rows),
        target_conflicts=sum(r["target_conflict"] for r in rows),
    )
    check(pins == code(*modules), "Replay code drift")
    receipt = publish(
        mode,
        ROOT / "physical_replay",
        dict(pages=rows),
        code=pins,
        parents={scope.ORIGINAL: scope.RECEIPT},
        ledger_sha256=sha(encode(ledger)),
        counts=counts,
        use="physical_comparison_only",
    )
    print(json.dumps(dict(receipt=receipt, counts=counts)))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--workers", type=int, required=True)
    run(**vars(parser.parse_args()))
