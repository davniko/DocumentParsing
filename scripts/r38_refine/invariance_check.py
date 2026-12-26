"""Cross-check sealed readings without changing their scope or assignments.

This module runs only after a blind read. Bare fractions and embedded page
mentions are recorded as ambiguous. A repeated name, route, or other unknown
print is never evidence that its contents may be used on a blank.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts.r38_supervision.store import address, check, encode, sha


def _sealed(row, field):
    return row[field] == sha(encode({k: v for k, v in row.items() if k != field}))


def _bind(p, row):
    ref = p["native_ref"]
    split = p["split_binding"]
    check(
        _sealed(p, "proposal_sha256")
        and _sealed(row, "evidence_sha256")
        and address(row)
        == address(ref)
        == address(split)
        == (p["source_sha256"], p["source_page_index"])
        and row["native_record_sha256"] == ref["record_sha256"]
        and row["raster_sha256"] == ref["raster_sha256"] == p["raster_sha256"]
        and row["logical_index"] == ref["logical_index"] == p["page_index"]
        and all(row[k] == p[k] for k in ("use", "split", "role", "primitive_sha256"))
        and all(
            row[k] == split[k]
            for k in (
                "owner",
                "role",
                "split",
                "use",
                "split_group_id",
                "isolation_group_id",
                "family_group_id",
                "disposition",
            )
        )
        and row["training_approved"]
        is split["training_approved"]
        is p["training_approved"]
        is False
        and row["caption_cleared"] is row["loss_mask"] is False
        and row["development_eligible"] is split["development_eligible"]
        and row["use"] == "bill"
        and row["split"] in ("train", "expansion")
        and (p["regions"] is None) == bool(p["reader_errors"]),
        "Detached invariance evidence or restricted page",
    )


def _assignments(p, row):
    if p["regions"] is None:
        return None
    assigned = {}
    for region in p["regions"]:
        split = {part["line_id"]: part for part in region["mixed_line_splits"]}
        check(
            len(split) == len(region["mixed_line_splits"])
            and set(split) == set(region["mixed_line_ids"]),
            "Invalid mixed evidence",
        )
        for field in ("static", "clerk", "mixed", "unresolved"):
            for i in region[field + "_line_ids"]:
                check(type(i) is int and i not in assigned, "Duplicate or invalid native index")
                assigned[i] = region["id"], field, split.get(i)
    check(sorted(assigned) == row["nonblank_indices"], "Incomplete native partition")
    return assigned


def _counter_status(c, kind, part):
    if kind == "mixed":
        start, end = part["clerk_span"]
        if all(start <= a < b <= end for a, b in c["numeric_spans"]):
            return "inside_clerk_span"
        lo, hi = part["static_span"]
        if any(a < hi and b > lo for a, b in c["numeric_spans"]):
            return "overlaps_static_span"
        return "outside_clerk_span"
    return kind


def analyze(proposal, invariance_row):
    """Original development-only review. Do not mix receipts."""
    check(
        invariance_row["development_eligible"] is True
        and invariance_row["disposition"] == "development"
        and "membership_sha256" not in invariance_row,
        "Require a development-only record",
    )
    return _compare(proposal, invariance_row)


def analyze_membership(proposal, invariance_row):
    """Separate pinned annotation review. A known form keeps its exposure status."""
    from .invariance_membership import MEMBERSHIP
    from .membership import LANES

    r = invariance_row
    check(
        r.get("membership_sha256") == MEMBERSHIP
        and r["annotation_eligible"] is True
        and r["disposition"] in LANES
        and r["annotation_lane"] == LANES[r["disposition"]]
        and r["development_eligible"] is (r["annotation_lane"] == "development")
        and r["limited_review_eligible"] is r["transfer_approved"] is False
        and not r["shipment_boundaries"]
        and not r["annotation_holds"]
        and r["split"] in r["shipment_splits"]
        and set(r["shipment_splits"]) <= {"train", "expansion"},
        "Require an eligible membership evidence record",
    )
    return _compare(proposal, r)


def _compare(proposal, invariance_row):
    """Report line-level review cues, including ambiguous and contradictory evidence."""
    p, row = proposal, invariance_row
    _bind(p, row)
    assignments = _assignments(p, row)
    lines = {r["native_idx"]: r["peer_group_counts"] for r in row["lines"]}
    counters = defaultdict(list)
    for c in row["counters"]:
        counters[c["native_idx"]].append(c)
    keys = sorted(lines.keys() | counters.keys())
    check(
        set(keys) <= set(row["nonblank_indices"]) and len(lines) == len(row["lines"]),
        "Invalid comparison indices",
    )
    evidence = []
    flags = []
    counts = Counter()
    for i in keys:
        region, kind, part = assignments[i] if assignments is not None else (None, None, None)
        groups = lines.get(i, {})
        reasons = set()
        changed = "changed_print" in groups or "changed_overlap" in groups
        caption = "repeated_caption_candidate" in groups
        if changed and kind == "static":
            reasons.add("static_on_changed_print")
        if caption and kind == "clerk":
            reasons.add("clerk_on_repeated_caption_candidate")
        if caption and changed:
            reasons.add("conflicting_caption_evidence")
        if "ocr_disagreement" in groups:
            reasons.add("ocr_disagreement_on_identical_ink")
        observations = []
        for c in counters[i]:
            covered = _counter_status(c, kind, part)
            standalone = c["standalone"] and c["syntax"] == "page_label"
            if standalone and covered in ("static", "overlaps_static_span"):
                reasons.add("counter_digits_in_static")
            observations.append(dict(**c, assignment=covered))
            counts["standalone_page_labels" if standalone else "ambiguous_numeric_mentions"] += 1
        counts["lines_with_observations"] += 1
        evidence.append(
            dict(
                native_idx=i,
                region_id=region,
                assignment=kind,
                peer_group_counts=groups,
                counters=observations,
            )
        )
        for reason in sorted(reasons):
            flags.append(dict(native_idx=i, region_id=region, reason=reason))
            counts[reason] += 1
    return dict(
        status=row["status"] if assignments is not None else "reader_failed",
        peer_group_count=row["peer_group_count"],
        matched_rule_count=len(row["matched_rule_indices"]),
        evidence=evidence,
        flags=flags,
        review_reasons=sorted({f["reason"] for f in flags}),
        counts=dict(counts),
        training_approved=False,
    )
