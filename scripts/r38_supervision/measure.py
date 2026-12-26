"""Aggregate scored observations without exporting source strings or billing identifiers."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from . import release
from .store import ROOT, address, check, encode, manifest, sha, table


def population(rows):
    valid = [r for r in rows if not r["reader_errors"]]
    result = Counter(pages=len(rows), parsed=len(valid))
    repairs = Counter()
    repeated = Counter()
    for r in rows:
        first, *rest = r["attempts"]
        # The sorted grammar was superseded on the exposed panel. Count its
        # failures explicitly and compare the same ordered version across pages.
        if r["stratum"] == "exposed" and len(rest) and first["call_id"] <= 5:
            repairs["probe_failures"] += int(bool(first["errors"]))
            first, *rest = rest
        repairs["ordered_first_valid"] += int(not first["errors"])
        repairs["extra_calls"] += len(rest)
        repairs["recovered_pages"] += int(bool(rest) and not r["reader_errors"])
    for r in valid:
        d = r["diagnostics"]
        for k in (
            "nonblank_count",
            "covered_count",
            "duplicate_count",
            "unknown_count",
            "unresolved_count",
            "mixed_split_count",
            "exact_mixed_split_count",
            "entered_cargo_count",
            "recorded_cargo_count",
            "unresolved_record_count",
        ):
            result[k] += d[k]
        regs = r["regions"]
        check(len(regs) > 0, "Empty measurement")
        owners = [
            i
            for reg in regs
            for cls in ("static", "clerk", "mixed", "unresolved")
            for i in reg[cls + "_line_ids"]
        ]
        check(
            len(owners) == len(set(owners)) == d["nonblank_count"] == d["covered_count"]
            and d["mixed_split_count"] == d["exact_mixed_split_count"]
            and d["entered_cargo_count"]
            == d["recorded_cargo_count"] + d["unresolved_record_count"],
            "Inconsistent coverage",
        )
        result["regions"] += len(regs)
        result["records"] += len(r["cargo_logical_records"])
        result["controls_checked"] += len(r["control_line_ids"])
        result["control_flags"] += bool(r["control_issues"])
        result["control_pages"] += bool(r["control_line_ids"])
        for reg in regs:
            x, y, u, v = reg["box_norm_canonical"]
            result["invalid_boxes"] += int(not (0 <= x < u <= 1 and 0 <= y < v <= 1))
        for key in ("strict_spills", "post_snap_spills"):
            result[key] += len(r["pixel_audit"][key])
        for key in (
            "polygon_spills",
            "polygon_tolerant_spills",
            "polygon_center_outside",
            "new_after_snap",
            "recovered_after_snap",
            "raw_polygon_spills",
        ):
            result[key] += len(r["extent_audit"][key])
        for flag in (
            "duplicate_singleton",
            "post_snap_overlap",
            "strict_containment",
            "post_snap_containment",
            "polygon_center_outside",
            "region_slots_exceeded",
            "selected_role_disagreement",
        ):
            result[flag + "_pages"] += any(x.startswith(flag) for x in r["review_reasons"])
        repeated.update(
            x.split(":")[1] for x in r["review_reasons"] if x.startswith("duplicate_singleton:")
        )
    return dict(observed=dict(result), rechecks=dict(repairs), singleton_flags=dict(repeated))


def paired(proposals, pairs):
    index = {(r["source_sha256"], r["source_page_index"]): r for r in proposals}
    seen = set()
    counts = Counter(pairs=len(pairs))
    for p in pairs:
        k = address(p["binding"])
        check(
            k not in seen and k in index and p["training_approved"] is False,
            "Invalid sequence inventory",
        )
        seen.add(k)
        r = index[k]
        check(
            r["sequence_check"]["evidence_sha256"] == sha(encode(p)), "Detached sequence evidence"
        )
        b = p["parsed"]
        if b is None:
            counts["rejected"] += 1
            continue
        counts["validated"] += 1
        counts["localized_references"] += p["diagnostics"]["exact_reference"]
        if r["role"] == "R":
            counts["staged_riders"] += 1
            counts["continuations"] += b["relationship"] == "continuation"
            if r["page_role"] == "cover_bl":
                counts["rider_called_cover_alone"] += 1
                counts["of_which_paired_continuation"] += b["relationship"] == "continuation"
        elif r["role"] == "L":
            counts["staged_terms"] += 1
            counts["paired_terms"] += b["page_role"] == "legal_terms"
    return dict(counts)


def read(through):
    root = ROOT / f"review-{through:05d}"
    info = manifest(root, release.modules())
    check(
        info["counts"]["calls"] == through and info["parents"] == release.PARENTS,
        "Stale review inventory",
    )
    proposals = table(root, "proposals.jsonl", info["files"])
    pairs = table(root, "pairs.jsonl", info["files"])
    strata = defaultdict(list)
    for p in proposals:
        check(
            p["training_approved"] is False and p["split_binding"]["development_eligible"] is True,
            "Unexpected eligibility",
        )
        strata[p["stratum"]].append(p)
    return dict(
        all=population(proposals),
        development=population([x for x in proposals if x["stratum"] != "exposed"]),
        strata={k: population(v) for k, v in strata.items()},
        paired=paired(proposals, pairs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, required=True)
    print(json.dumps(read(parser.parse_args().through), indent=2, sort_keys=True))
