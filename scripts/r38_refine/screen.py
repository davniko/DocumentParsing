"""A5 structural screen and review prioritization.

Run before task-specific targets are formed. Passing is necessary, never
sufficient, for including a layout. Unknown and failed source fields are
kept distinct from representable padding. No Clerk gate affects this screen.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

from scripts.r38_supervision.store import ROOT, address, check, code, encode, publish, sha

from . import cardinality, verified_inputs

# Proposed upper bound in A5.2. These are ambiguities of type, not null positions.
UNKNOWN_SLOT_LIMIT = 2


def geometry(p, allocation):
    check(
        allocation["proposal_sha256"] == p["proposal_sha256"]
        and not allocation["physical_strokes_changed"]
        and not allocation["writable_area_claimed"],
        "Unexpected allocation source",
    )
    w, h = p["deskew_wh"]
    changed = allocation["allocation_px"]
    blocked = set()
    boxes = {}
    for r in p["regions"]:
        key = r["id"]
        b = (
            [v / scale for v, scale in zip(changed[key], (w, h, w, h), strict=True)]
            if key in changed
            else r["box_norm_canonical"]
        )
        x0, y0, x1, y1 = b
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            blocked.add("invalid_box")
        boxes[key] = b
    check(len(boxes) == len(p["regions"]) and changed.keys() <= boxes.keys(), "Unbound allocation")
    for error in ("substantial_overlap_pairs", "polygon_center_outside"):
        if allocation["after"][error]:
            blocked.add(error)
    return boxes, blocked


def screen(p, m, measured, packet):
    check(
        m["annotation_eligible"] is True
        and not m["annotation_holds"]
        and not m["shipment_boundaries"]
        and m["use"] == p["use"] == "bill"
        and m["split"] == p["split"] in ("train", "expansion")
        and p["training_approved"]
        is m["training_approved"]
        is measured["training_approved"]
        is False
        and not p["raster_only"]
        and not m["raster_only"]
        and m["annotation_lane"]
        == measured["annotation_lane"]
        in {"development", "known_form", "sparse_review"}
        and m["pdf_id"] == packet["pdf_id"] == p["pdf_id"]
        and m["role"] == p["role"]
        and m["logical_index"] == p["page_index"]
        and address(m) == address(measured) == address(p["native_ref"])
        and measured["proposal_sha256"] == p["proposal_sha256"],
        "Ineligible layout observation",
    )
    base = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        annotation_lane=m["annotation_lane"],
        split_group_id=m["split_group_id"],
        isolation_group_id=m["isolation_group_id"],
        role=m["role"],
        training_approved=False,
    )
    if p["reader_errors"]:
        check(p["regions"] is None and measured["semantic"] is None, "Fabricated failed page")
        return dict(**base, blocks=["reader_errors"], warnings=[], cardinality=None, boxes=None)
    sem = measured["semantic"]
    flags = set()
    issues = set()
    boxes, blocked = geometry(p, measured["allocation"])
    card = cardinality.analyze(sem, measured["targeted"])
    blocked.update(card["blockers"])
    first = p["page_index"] == 0
    check(first == (p["role"] == "F"), "Unbound staged role")
    page = packet["pages"][p["page_index"]]
    check(page["proposal_sha256"] == p["proposal_sha256"], "Detached packet page")
    if page["identity_support"] == "conflict":
        blocked.add("conflicting_membership")
    if "exposed" in packet["restrictions"]:
        flags.add("exposed_packet")
    for issue in ("competing_bill_values", "non_ocean_review", "repeated_raster"):
        if issue in packet["restrictions"]:
            flags.add("packet_" + issue)
    role = p["page_role"]
    if p["transport"] in {"road", "air", "other"} or role == "other":
        blocked.add("scope_or_transport")
    elif p["transport"] is None and first:
        blocked.add("unresolved_transport")
    if (first and role != "cover_bl") or (not first and role == "cover_bl"):
        blocked.add("mis_staged_page")
    if (
        page["page_role"] != role
        or not role
        or sem["page_role"]["status"] in {"disputed", "unresolved"}
    ):
        blocked.add("page_role_evidence")
    if len(boxes) > 52:
        blocked.add("region_overflow")
    d = p["diagnostics"]
    if (
        d["duplicate_count"]
        or d["covered_count"] != d["nonblank_count"]
        or d["mixed_split_count"] != d["exact_mixed_split_count"]
    ):
        blocked.add("native_partition")
    if not (p["attempts"][-1]["metadata"]["reasoning_tokens"] or 0) > 0:
        blocked.add("unconfirmed_reasoning")
    for name in ("signal_disagree_deg", "post_deskew_signal_disagree_deg", "bow_curvature_norm"):
        v = p[name]
        if v is None:
            flags.add("unmeasured_" + name)
        else:
            check(math.isfinite(v), "Nonfinite source geometry")
            if abs(v) > (0.005 if name == "bow_curvature_norm" else 0.50):
                blocked.add("bow" if name == "bow_curvature_norm" else "angle_disagreement")
    if "form_style:borderless_with_measured_rules" in p["review_reasons"]:
        blocked.add("borderless_conflict")
    if not p["form_style"]:
        blocked.add("unresolved_style")
    if len(card["unknown_slots"]) > UNKNOWN_SLOT_LIMIT:
        blocked.add("unresolved_type_cap")
    if sem["refs"]["review_sha256"] is not None and not any(r["second"] for r in sem["regions"]):
        blocked.add("failed_cell_adjudication")
    if first:
        names = {r["semantic_role"] for r in p["regions"] if r["id"] not in card["unknown_slots"]}
        for role in cardinality.CORE - names:
            blocked.add("missing_or_disputed_" + role)
        if any(
            r["semantic_role"] in cardinality.CORE and r["id"] in card["unknown_slots"]
            for r in p["regions"]
        ):
            blocked.add("disputed_core")
    if any(len(r["table_column_headers"]) > 7 for r in p["regions"]):
        blocked.add("column_overflow")
    for field in ("cargo_columns", "container_columns", "freight_columns"):
        if p[field] is None:
            if field == "cargo_columns":
                blocked.add("cargo_structure_unresolved")
            else:
                flags.add("unknown_" + field)
    if card["counts"].get("former_singletons"):
        flags.add("earlier_cardinality_flag")
    if p["control_issues"]:
        flags.add("control_conflict")
    if p["stratum"] == "exposed":
        flags.add("exposed")
    for issue in (
        "visual:obscured",
        "visual:cropped",
        "pixel_vector_conflict",
        "unresolved_shared_wall",
    ):
        if issue in p["review_reasons"]:
            issues.add(issue)
    return dict(
        **base,
        blocks=sorted(blocked),
        warnings=sorted(flags | issues),
        cardinality=card,
        boxes=boxes,
    )


def shortlist(data):
    """Cover independent groups before repeats. Balance roles and source strata.

    Use a content-free deterministic tie break. Each round visits every non-empty
    role/stratum cell once. Put structural survivors before review challenges.
    """
    strata = defaultdict(list)
    for row, p in data:
        band = bool(row["blocks"])
        strata[band, row["role"], p["stratum"]].append(row)
    seen = set()
    for band in (False, True):
        cells = []
        for key in sorted(strata):
            if key[0] != band:
                continue
            cells.append(sorted(strata[key], key=lambda r: sha(encode(address(r))), reverse=True))
        deferred = []
        while any(cells):
            for cell in cells:
                if cell:
                    row = cell.pop()
                    item = {k: row[k] for k in ("sha256", "page_index", "proposal_sha256")}
                    group = row["isolation_group_id"]
                    if group in seen:
                        deferred.append(item)
                    else:
                        seen.add(group)
                        yield item
        yield from deferred


def run(mode, through, digest):
    modules = [sys.modules[__name__], verified_inputs, cardinality]
    pins = code(*modules)
    inputs = verified_inputs.Inputs(through, digest)
    s = inputs.s
    pool = []
    totals = defaultdict(Counter)
    rows = []
    for k, m in inputs.measurements():
        p = s.proposals[k]
        row = screen(p, s.members[k], m, inputs.packets[p["pdf_id"]])
        rows.append(row)
        fresh = (
            row["annotation_lane"] == "development"
            and p["regions"]
            and k not in s.checks
            and k not in s.focus
            and (p["role"] == "F" or (k in s.pairs and s.pairs[k]["parsed"] is not None))
        )
        if fresh:
            pool.append((row, p))
        for name in ("all", row["annotation_lane"], row["role"], "fresh" if fresh else "other"):
            c = totals[name]
            c["seen"] += 1
            c["passed"] += int(not row["blocks"])
            c.update("block/" + x for x in row["blocks"])
            c.update("warning/" + x for x in row["warnings"])
            if row["cardinality"]:
                c.update(row["cardinality"]["counts"])
    jobs = list(shortlist(pool))
    check(
        len(jobs) == len(pool) == len({address(r) for r in jobs}) and pins == code(*modules),
        "Lost candidate or code change",
    )
    receipt = publish(
        mode,
        ROOT / f"screen-{through:05d}",
        dict(bills=rows, shortlist=jobs),
        code=pins,
        parents=inputs.parents,
        use="layout_review_priority_only",
        counts=dict(totals),
    )
    print(
        json.dumps(
            dict(
                receipt=receipt,
                shortlist_sha256=sha(b"".join(map(encode, jobs))),
                pages=len(rows),
                passed=totals["all"]["passed"],
                shortlist=len(jobs),
                shortlist_passed=totals["fresh"]["passed"],
            )
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    run(**vars(parser.parse_args()))
