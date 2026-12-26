"""Private, aggregate evidence audit of a digest-pinned R38 review release.

Run python -m scripts.r38_refine.distribution build (or verify) --review DIR
--sha256 DIGEST --output NEW_DIR. The read-only reference tables are under the
original R38 root. Counts are observations, never training grants. Suppressed
occurrences stay in packet denominators. Limited reads supply physical evidence
only. Private windows preserve sparse native IDs and exclude withheld lines.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
from statistics import median
from typing import get_args

from document_ocr.atomic import read_regular_file_bytes
from scripts.r38_refine import adjudicate_schema, attribute_chain
from scripts.r38_supervision import reader_schema, store
from scripts.r38_supervision.store import address, check, encode, sha

FILES = {"documents.jsonl", "pages.jsonl", "pairs.jsonl", "proposals.jsonl", "queues.jsonl"}
REVIEWS = {"cell_reviews.jsonl", "focused_reviews.jsonl", "attribute_reviews.jsonl"}
KINDS = ("static", "clerk", "mixed", "unresolved")
SPAN_KINDS = get_args(adjudicate_schema.Kind)
TABLES = ("cargo_columns", "container_columns", "freight_columns")
PARSED = {"needs_review", "checks_passed_pending_audit"}
PHYSICAL = {"outer_margins_norm", "default_border_weight"}
READER = {*reader_schema.PageEvidence.model_fields, "visual_defects"}
REGION_FIELDS = (
    "region_kind",
    "semantic_role",
    "orientation",
    "static_chrome_kind",
    "caption_placement",
    "fill_style",
    "caption_h_norm",
    "n_static_lines_bucket",
)


def origin(p):
    return p["source_sha256"], p["source_page_index"]


def unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        check(k not in result, "Duplicate evidence address")
        result[k] = row
    return result


def _attribute_inventory(info, present):
    """The optional table and both counters must describe the same snapshot."""
    counts = info.get("counts", {})
    keys = ("attribute_reviews", "attribute_decisions")
    check(
        all((k in counts) == present for k in keys)
        and (
            not present
            or (
                all(type(counts[k]) is int for k in keys)
                and 0 <= counts["attribute_decisions"] <= counts["attribute_reviews"]
                and "membership" in info.get("parents", {})
            )
        ),
        "Missing or inconsistent attribute review inventory",
    )


def release(root, digest):
    info = json.loads(store.read_checked(root / "summary.json", digest))
    check(
        info["training_approved"] is False
        and info["selection_sha256"] == store.PARENT
        and info["use"] == "private_review_only"
        and info["files"].keys() >= FILES,
        "Not a complete R38 private review release",
    )
    _attribute_inventory(info, "attribute_reviews.jsonl" in info["files"])
    tables, additional = {}, {}
    for name in info["files"]:
        check(Path(name).name == name and name.endswith(".jsonl"), "Unexpected review path")
        # Deep pixel diagnostics dominate the working set. Authenticate the
        # byte stream first and decode one proposal at a time during the join.
        if name == "proposals.jsonl":
            raw = store.read_checked(root / name, info["files"][name])
            tables["proposals"] = map(json.loads, BytesIO(raw))
            continue
        rows = store.table(root, name, info["files"])
        if name in FILES or name in REVIEWS:
            check(all(x["training_approved"] is False for x in rows), "Unexpected approval")
            if name == "attribute_reviews.jsonl":
                check(len(rows) == info["counts"]["attribute_reviews"], "Missing attribute rows")
            tables[name[:-6]] = rows
        else:
            additional[name] = len(rows)
    return info, tables, additional


def visits(pages, proposals, pairs, checks):
    remaining = set(pages)
    check(pairs.keys() | set(checks) <= remaining, "Foreign reread")
    for row in proposals:
        key = origin(row)
        check(key in remaining and row["training_approved"] is False, "Unexpected proposal")
        remaining.remove(key)
        check(
            (key in pairs) == ("sequence_check" in row)
            and (key not in checks or row["regions"])
            and ((key not in pairs and key not in checks) or row["use"] == "bill"),
            "Unmatched or restricted reread",
        )
        yield key, row
    check(remaining.isdisjoint(pairs) and remaining.isdisjoint(checks), "Missing reviewed proposal")
    for key in pages:
        if key in remaining:
            yield key, None


def reference(meta, stage, name, key):
    folder = store.ROOT / stage
    pin = meta["parents"][stage]
    info = json.loads(store.read_checked(folder / "summary.json", pin))
    check(
        info["selection_sha256"] == store.PARENT and info["training_approved"] is False,
        "Reference belongs to a different release",
    )
    return unique(store.table(folder, name + ".jsonl", info["files"]), key)


def native_lines(ref, selected, excluded=()):
    """Read only the indexed bytes for a parsed page. No text leaves the audit."""
    check(re.fullmatch(r"observations/[0-9]+\.jsonl", ref["file"]), "Unsafe native reference")
    with (store.ROOT / "native" / ref["file"]).open("rb") as stream:
        stream.seek(ref["offset"])
        data = stream.read(ref["length"])
    check(len(data) == ref["length"] and sha(data) == ref["record_sha256"], "Bad native record")
    page = json.loads(data)
    lines = page["ocr_lines"]
    check(
        origin(page) == address(selected)
        and page["page_sha256"] == selected["page_sha256"]
        and page["raster_sha256"] == selected["raster_sha256"]
        and page["training_approved"] is False
        and all(type(x["native_idx"]) is int and x["native_idx"] == j for j, x in enumerate(lines)),
        "Detached native evidence",
    )
    skip = set(excluded)
    visible = {
        x["native_idx"]: x["text"] if selected["use"] == "bill" else None
        for x in lines
        if x["native_idx"] not in skip and x["text"].strip()
    }
    check(
        skip <= set(range(len(lines)))
        and len(skip) == len(excluded)
        and len(visible) + len(skip) == selected["nonblank_lines"],
        "Unexpected native denominator",
    )
    return visible


def limited_supply(info, authority):
    """Use only the membership release and window digest bound by the attempts."""
    if not info["counts"].get("limited_pages"):
        return {}, {}, None
    members = {k: m for k, m in authority.items() if m["limited_review_eligible"] is True}
    data = read_regular_file_bytes(store.ROOT / "limited_windows/windows.jsonl")
    windows = unique(map(json.loads, data.splitlines()), address)
    for k, w in windows.items():
        m = members[k]
        ids = w["excluded_line_ids"]
        check(
            m["source_basis"] == "clipped"
            and m["use"] == "local"
            and w["training_approved"] is False
            and w["membership"] == info["parents"]["membership"]
            and w["role"] == m["role"]
            and w["raster"] == m["raster_sha256"]
            and ids
            and all(type(i) is int and i >= 0 for i in ids)
            and sorted(set(ids)) == ids,
            "Detached privacy exclusions",
        )
    return members, windows, sha(data)


def limited_scope(row, membership, window_pin, window):
    limits = row["scope_limits"]
    hidden = (
        "shipment_facts",
        "packet",
        "entered_values",
        "absence",
        "transfer",
        "static_text_reuse",
    )
    check(
        row["stratum"] == "limited_" + row["use"]
        and row["stage_status"] in {"reader_failed", "needs_review"}
        and limits["evidence"] == "visible_fixed_print_only"
        and all(limits[k] is False for k in hidden)
        and limits["window"] == (window["visible_xyxy"] if window else None)
        and limits["excluded_line_ids"] == (window["excluded_line_ids"] if window else [])
        and all(type(i) is int for i in limits["excluded_line_ids"])
        and all(
            b["task"] == "limited_read"
            and b["selection"] == store.PARENT
            and b["membership"] == membership
            and b["windows"] == window_pin
            and b["raster"] == row["native_ref"]["raster_sha256"]
            for b in (a["binding"] for a in row["attempts"])
        ),
        "Limited evidence or privacy boundary mismatch",
    )
    mask = row["masks"]
    check(
        row["cargo_logical_records"]
        is row["unresolved_record_line_ids"]
        is mask["cargo_logical_records"]
        is row["reader_font_family"]
        is None
        and row["control_issues"] == row["control_line_ids"] == []
        and row["control_spans"] == 0
        and row["reader_evidence"]
        == (
            None if row["reader_errors"] else dict.fromkeys(reader_schema.PageEvidence.model_fields)
        )
        and all(row[k] is None and mask["controls"][k] == "unresolved" for k in READER)
        and all(row[k] != [] for k in TABLES)
        and (
            not window
            or (
                window["deskew_wh"] == row["deskew_wh"]
                and all(row[k] is None and mask["controls"][k] == "unresolved" for k in PHYSICAL)
                and set(mask["regions"]) == {"unresolved"}
            )
        ),
        "Unsupported limited control or absence",
    )


def band(n):
    """Power-of-two bins preserve sparse and dense tails without fitted cutoffs."""
    check(type(n) is int and n >= 0, "Invalid complexity")
    if n < 2:
        return str(n)
    low = 1 << (n.bit_length() - 1)
    return f"{low}-{2 * low - 1}"


def groups(values, cross):
    yield ()
    for k, v in values.items():
        yield ((k, v),)
    for axes in cross:
        yield tuple((k, values[k]) for k in axes.split())


class Cube:
    """One counter per group. Distinct unit counts must never be added across groups."""

    def __init__(self):
        self.rows = defaultdict(Counter)
        self.members = defaultdict(lambda: defaultdict(set))

    def add(self, group, counts, **units):
        self.rows[group].update(counts)
        for k, v in units.items():
            if v is not None:
                self.members[group][k].add(v)

    def report(self):
        for group in sorted(self.rows, key=encode):
            yield dict(
                by=dict(group),
                counts=self.rows[group],
                distinct={k: len(v) for k, v in self.members[group].items()},
            )


def mixed(text, split):
    """Independently verify the stored half-open offsets, including non-ASCII input."""
    intervals = []
    for side in ("static", "clerk"):
        lo, hi = split[side + "_span"]
        check(
            type(lo) is int
            and type(hi) is int
            and 0 <= lo < hi <= len(text)
            and text[lo:hi] == split[side + "_text"]
            and text[lo:hi].strip(),
            "Bad mixed offset",
        )
        intervals.append((lo, hi))
    (a, b), (c, d) = sorted(intervals)
    check(b <= c and not (text[:a] + text[b:c] + text[d:]).strip(), "Nonpartitioning split")


def field_counts(region, texts, owners, mask, *, limited=False):
    role = region["semantic_role"]
    check(role is None or role in reader_schema.SEMANTIC_ROLES, "Unknown region role")
    c = Counter(regions=1)
    c["region_" + mask] = 1
    confidence = region["ownership_confidence_mask"]
    if limited:
        check(
            region["clerk_line_ids"]
            == region["mixed_line_ids"]
            == region["mixed_line_splits"]
            == [],
            "Entry claims in limited region",
        )
    for k in ("static", "unresolved") if limited else KINDS:
        ids = region[k + "_line_ids"]
        c[k + "_ids"] = len(ids)
        for i in ids:
            check(type(i) is int and i in texts and i not in owners, "Invalid native assignment")
            state = confidence[str(i)]
            check(
                state in {"proposed", "unresolved"}
                and (k != "unresolved" or state == "unresolved"),
                "Invalid ownership confidence",
            )
            owners[i] = (k, role)
            c["ownership_" + state] += 1
    check(sum(c[k + "_ids"] for k in KINDS) == len(confidence), "Extra ownership mask")
    splits = unique(region["mixed_line_splits"], lambda s: s["line_id"])
    check(splits.keys() == set(region["mixed_line_ids"]), "Missing mixed evidence")
    for idx, s in splits.items():
        mixed(texts[idx], s)
    fixed = region["static_line_ids"]
    entered = region["clerk_line_ids"]
    uncertain = region["unresolved_line_ids"]
    headers = region["table_column_headers"]
    header_ids = [i for group in headers for i in group]
    check(
        all(headers)
        and all(type(i) is int for i in header_ids)
        and len(set(header_ids)) == len(header_ids)
        and set(header_ids) <= set(fixed),
        "Header outside visible fixed assignments",
    )
    if len(headers) > 7:
        c["column_overflow_regions"] += 1
        c["column_excess_groups"] += len(headers) - 7
    c["header_groups"] += len(headers)
    if not region["table_columns_resolved"]:
        c["unresolved_column_groups"] += 1
    for field in REGION_FIELDS:
        if region[field] is None:
            c["missing_" + field] += 1
    c["missing_physical_fields"] += any(region[k] is None for k in REGION_FIELDS) or any(
        v is None for v in region["borders"].values()
    )
    if mask == "proposed":
        check(
            not c["missing_physical_fields"]
            and region["table_columns_resolved"]
            and not c["ownership_unresolved"],
            "Incomplete proposed region",
        )
    if splits and not fixed:
        c["mixed_without_whole_fixed"] += 1
        c["mixed_no_fixed_zero_bucket"] += region["n_static_lines_bucket"] == "0"
        c["mixed_no_fixed_missing_height"] += region["caption_h_norm"] is None
    if not limited and fixed and not (entered or splits or uncertain):
        c["fixed_only_regions"] += 1
        if role == "page_number":
            c["fixed_page_number_with_digit"] += any(re.search("[0-9]", texts[i]) for i in fixed)
    if role == "cargo_canvas" and fixed:
        c["canvas_with_fixed"] += 1
        c["canvas_fixed_ids"] += len(fixed)
    c["regions_without_ids"] += not confidence
    if not limited:
        c["no_whole_clerk_or_mixed"] += not (entered or splits)
    c["height_missing"] += region["caption_h_norm"] is None
    c["rotated_positive_height"] += (
        region["orientation"] == "rotated_ccw_90"
        and region["caption_h_norm"] is not None
        and region["caption_h_norm"] > 0
    )
    c["unresolved_borders"] += sum(x is None for x in region["borders"].values())
    c["unresolved_fill"] += region["fill_style"] is None
    check(region["sanitized_static_texts"] is None, "Unexpected reusable text")
    return c


def slots(masks, capacity, n):
    check(
        len(masks) == capacity and set(masks) <= {"proposed", "unused", "unresolved"},
        "Bad slot mask",
    )
    if n is None or n > capacity:
        check(set(masks) == {"unresolved"}, "Missing or overflowing table marked usable")
    else:
        check(
            all((mask == "unused") == (i >= n) for i, mask in enumerate(masks)),
            "Wrong active slot count",
        )
    return Counter(masks)


def records(p, owners):
    eligible = {
        i
        for i, (k, role) in owners.items()
        if k in ("clerk", "mixed") and role in reader_schema.CARGO_ROLES
    }
    entered = sum(k in ("clerk", "mixed") for k, _ in owners.values())
    assigned = set()
    c = Counter(entered_cargo_ids=len(eligible), entered_outside_cargo=entered - len(eligible))
    by_type = defaultdict(Counter)
    for r, mask in zip(
        p["cargo_logical_records"], p["masks"]["cargo_logical_records"], strict=True
    ):
        check(mask in ("proposed", "unresolved") and r["line_ids"], "Invalid cargo record")
        direction = r["continuation"]
        check(
            direction in (None, "from_previous", "to_next", "both", "none")
            and (direction is not None or mask == "unresolved"),
            "Unmasked continuation gap",
        )
        for i in r["line_ids"]:
            check(
                type(i) is int and i in eligible and i not in assigned, "Invalid record reference"
            )
            assigned.add(i)
        item = Counter(records=1, recorded_ids=len(r["line_ids"]))
        item["records_" + mask] += 1
        item["continuation_" + (direction if direction is not None else "unknown")] += 1
        c.update(item)
        by_type[r["record_type"]].update(item)
    abstain = p["unresolved_record_line_ids"]
    check(
        all(type(i) is int for i in abstain)
        and len(abstain) == len(set(abstain))
        and set(abstain) == eligible - assigned,
        "Inexact cargo partition",
    )
    c["record_abstained_ids"] = len(abstain)
    return c, by_type


def geometry(p, owners):
    """Count overlap by physical pair and spills by native ID, both once per page."""
    a = p["extent_audit"]
    b = p["pixel_audit"]
    check(
        a["nonblank_lines"] == b["nonblank_lines"] == len(owners) > 0
        and a["tolerance_norm"] == b["tolerance_norm"] == 0.012,
        "Detached geometry",
    )
    c = Counter()

    def indices(name, values):
        ids = set(values)
        check(
            all(type(i) is int for i in values)
            and len(ids) == len(values)
            and ids <= owners.keys(),
            "Bad geometry references",
        )
        c[name] = len(ids)
        return ids

    strict = indices("box_spills", b["strict_spills"])
    tolerant = indices("box_tolerant_spills", b["post_snap_spills"])
    for k in (
        "raw_polygon_spills",
        "polygon_spills",
        "polygon_tolerant_spills",
        "polygon_center_outside",
        "new_after_snap",
        "recovered_after_snap",
        "box_only_spills",
    ):
        indices(k, a[k])
    before = set(a["raw_polygon_spills"])
    after = set(a["polygon_spills"])
    check(
        set(a["new_after_snap"]) == after - before
        and set(a["recovered_after_snap"]) == before - after
        and set(a["polygon_tolerant_spills"]) <= after <= strict
        and tolerant <= strict
        and set(a["box_only_spills"]) == strict - after,
        "Inconsistent geometry transitions",
    )
    for i in after:
        c[owners[i][0] + "_polygon_spills"] += 1
    for name in ("box_spills", "box_tolerant_spills", "polygon_spills", "polygon_tolerant_spills"):
        c[name + "_below_92_pages"] = int(100 * c[name] > 8 * len(owners))
    repeated = Counter(
        r["semantic_role"]
        for r in p["regions"]
        if r["semantic_role"] and r["semantic_role"] not in reader_schema.REPEATABLE
    )
    c["singleton_repeats"] = sum(n - 1 for n in repeated.values())
    for slot in ("raw_vlm", "canonical"):
        boxes = [
            r["box_norm_" + slot]
            for r in p["regions"]
            if "margin_sidebar" not in (r["semantic_role"], r["region_kind"])
        ]
        check(
            all(0 <= x < u <= 1 and 0 <= y < v <= 1 for x, y, u, v in boxes), "Unusable rectangle"
        )
        for (x, y, u, v), (left, top, right, bottom) in combinations(boxes, 2):
            area = max(0, min(u, right) - max(x, left)) * max(0, min(v, bottom) - max(y, top))
            if area:
                aa, bb = (u - x) * (v - y), (right - left) * (bottom - top)
                c[slot + "_overlap_pairs"] += area > 0.05 * min(aa, bb)
                c[slot + "_iou_pairs"] += area > 0.01 * (aa + bb - area)
    gates = ("singleton_repeats", "canonical_overlap_pairs", "polygon_center_outside")
    for k in gates:
        c[k + "_pages"] = int(c[k] > 0)
    c["joint_geometry_or_role_pages"] = int(any(c[k] for k in gates))
    return c


def parsed(p, texts, fields, cargo, cohort):
    limited = p["use"] != "bill"
    window = limited and p["scope_limits"]["window"] is not None
    owners = {}
    c = Counter(measured_lines=len(texts))
    masks = p["masks"]
    reg = p["regions"]
    check(
        reg and masks["sanitized_static_texts"] == "withheld_pending_privacy_review",
        "Unexpected print status or missing regions",
    )
    if len(reg) > 52:
        c["region_overflow_pages"] = 1
        c["region_excess"] = len(reg) - 52
    for mask, n in slots(masks["regions"], 52, None if window else len(reg)).items():
        c["region_slots_" + mask] += n
    local = defaultdict(Counter)
    heights = []
    for j, r in enumerate(reg):
        state = masks["regions"][j] if len(reg) <= 52 else "overflow"
        result = field_counts(r, texts, owners, state, limited=limited)
        local[r["semantic_role"]].update(result)
        c.update(result)
        if result["rotated_positive_height"]:
            heights.append(r["caption_h_norm"])
    check(owners.keys() == texts.keys(), "Missing nonblank ownership")
    for role, counts in local.items():
        counts["pages"] = 1
        counts["pages_repeated_role"] = int(counts["regions"] > 1)
        facets = dict(stratum=p["stratum"])
        if limited:
            facets.update(use=p["use"], window=window)
        else:
            facets.update(
                sample=cohort, capture=p["capture_profile"], role=p["role"], form=p["form_style"]
            )
        for axes in groups(facets, ()):
            fields.add((("field", role), *axes), counts, packets=None if limited else p["pdf_id"])
    c["column_overflow_pages"] = int(c["column_overflow_regions"] > 0)
    for key in ("canvas_with_fixed", "rotated_positive_height", "missing_physical_fields"):
        c[key + "_pages"] = int(c[key] > 0)
    for table in TABLES:
        cols = p[table]
        n = len(cols) if cols is not None else None
        check(n is None or (n <= 7 and (n or not limited)), "Unsupported projected column count")
        for state, v in slots(masks[table], 7, n).items():
            c["column_slots_" + state] += v
        c[table + ("_unknown" if n is None else "_absent" if n == 0 else "_present")] += 1
        if cols:
            for column in cols[1:]:
                for field in ("hdr_left_divider", "body_left_divider"):
                    w = column[field]
                    c[
                        field + ("_unknown" if w is None else "_open" if w == "none" else "_drawn")
                    ] += 1
    c.update(geometry(p, owners))
    diag = p["diagnostics"]
    check(
        diag["covered_count"] == diag["nonblank_count"] == len(owners)
        and diag["duplicate_count"] == diag["unknown_count"] == 0
        and diag["unresolved_count"] == c["unresolved_ids"]
        and set(diag["conflicting_native_ids"]) <= owners.keys(),
        "Inconsistent reader totals",
    )
    c["unresolved_ownership_pages"] = int(bool(c["ownership_unresolved"]))
    if limited:
        return c, heights

    c["mixed_without_whole_fixed_pages"] = int(c["mixed_without_whole_fixed"] > 0)
    rec, by_type = records(p, owners)
    c.update(rec)
    for kind, counts in by_type.items():
        counts["pages"] = 1
        for axes in (
            (),
            (("sample", cohort),),
            (("role", p["role"]),),
            (("stratum", p["stratum"]),),
            (("form", p["form_style"]),),
        ):
            cargo.add((("record_type", kind), *axes), counts, packets=p["pdf_id"])
    control = p["control_line_ids"]
    check(
        diag["mixed_split_count"] == diag["exact_mixed_split_count"] == c["mixed_ids"]
        and diag["entered_cargo_count"] == c["entered_cargo_ids"]
        and diag["recorded_cargo_count"] == c["recorded_ids"]
        and diag["unresolved_record_count"] == c["record_abstained_ids"]
        and len(control) == len(set(control)) <= p["control_spans"]
        and set(control) <= owners.keys(),
        "Inconsistent bill evidence",
    )
    c["control_lines"] = len(control)
    c["control_spans"] = p["control_spans"]
    c["control_pages"] = int(bool(control))
    c["control_conflict_pages"] = int(bool(p["control_issues"]))
    c["pages_with_records"] = int(bool(c["records"]))
    c["pages_with_unknown_continuation"] = int(bool(c["continuation_unknown"]))
    return c, heights


def packet_counts(d, pages):
    """Count packet completeness by occurrences, with separate primary coverage."""
    c = Counter(occurrences=len(d["pages"]))
    check(d["n_occurrences"] == len(d["pages"]) > 0, "Invalid occurrence denominator")
    keys = []
    strata = set()
    for j, m in enumerate(d["pages"]):
        if d["sequence_observed"]:
            check(m["page_index"] == j, "Lost packet order")
        if m["artwork"] != "primary":
            check(
                m["artwork"] in ("repeat", "reserved")
                and m["stage_status"] == "sequence_only"
                and m["proposal_sha256"] is None
                and origin(m) not in pages,
                "Suppressed artwork reused",
            )
            c[m["artwork"]] += 1
            continue
        key = origin(m)
        keys.append(key)
        p = pages[key]
        ref = p["native_ref"]
        check(
            ref["pdf_id"] == d["pdf_id"]
            and ref["logical_index"] == m["page_index"]
            and m["native_record_sha256"] == ref["record_sha256"]
            and all(p[k] == m[k] for k in ("stage_status", "proposal_sha256", "role"))
            and all(
                p[k] == d[k] for k in ("owner", "use", "split", "disposition", "isolation_group_id")
            ),
            "Detached occurrence",
        )
        c["primary"] += 1
        c["attempted_pages"] += p["stage_status"] != "unrequested"
        c["failed_pages"] += p["stage_status"] == "reader_failed"
        c["parsed_pages"] += p["stage_status"] in PARSED
        if p["stratum"] is not None:
            strata.add(p["stratum"])
    check(
        d["n_proposals"] == c["attempted_pages"]
        and d["n_reader_failed"] == c["failed_pages"]
        and d["n_primary"] == c["primary"] > 0,
        "Incorrect packet denominator",
    )
    c["any_attempt"] = int(c["attempted_pages"] > 0)
    c["any_failure"] = int(c["failed_pages"] > 0)
    c["has_suppressed"] = int(c["primary"] != c["occurrences"])
    sequence = d["masks"]["page_role_sequence"]
    check(len(sequence) == c["occurrences"], "Missing sequence masks")
    if d["use"] != "bill":
        check(
            d["use"] in ("local", "fixed")
            and d["page_role_sequence"] is None
            and set(sequence) == {"unresolved"}
            and all(
                d[k] is None and m == "unresolved"
                for k, m in d["masks"].items()
                if k != "page_role_sequence"
            )
            and all(not m["controls"] for m in d["pages"]),
            "Restricted document control",
        )
        c["native_units"] = 1
        return c, keys, sorted(strata)
    c["packets"] = 1
    c["all_primaries_attempted"] = int(c["primary"] == c["attempted_pages"])
    c["all_primaries_parsed"] = int(c["primary"] == c["parsed_pages"])
    c["all_occurrences_parsed"] = int(c["occurrences"] == c["parsed_pages"])
    c["fully_proposed_sequence"] = int(all(v == "proposed" for v in sequence))
    for k in (
        "doc_type",
        "capture_profile",
        "carrier_tier",
        "transport",
        "negotiability",
        "gold_r35_target",
        "clerk_style_fingerprint",
    ):
        mask = d["masks"][k]
        check(
            mask in ("proposed", "unresolved") and (mask == "unresolved" or d[k] is not None),
            "Unsupported document control",
        )
        c[k + "_" + mask] += 1
    return c, keys, sorted(strata)


def ledger(calls, entries, key, counter, kind):
    """Count all attempts. No assumption about how many retries a read takes."""
    for e in entries:
        serial = e["call_id"]
        cost = e["cost_or_reservation_nano"]
        check(
            type(serial) is int
            and serial > 0
            and serial not in calls
            and type(cost) is int
            and cost >= 0
            and e["training_approved"] is False
            and (e["binding"].get("task") == "attribute_review") == (kind == "attribute")
            and address(e["binding"]) == key,
            "Duplicate or detached call",
        )
        calls[serial] = cost
        counter[kind + "_calls"] += 1
        counter[kind + "_cost_or_reservation_nano"] += cost


def pair_counts(pair, proposal, pages, calls):
    evidence = proposal["sequence_check"]
    key = origin(proposal)
    first = tuple(pair["binding"]["first_page"][:2])
    ref = pages[first]["native_ref"]
    check(
        evidence["evidence_sha256"] == sha(encode(pair))
        and evidence["call_id"] == pair["call_id"]
        and ref["pdf_id"] == proposal["pdf_id"]
        and ref["logical_index"] == 0 < proposal["page_index"],
        "Mismatched paired evidence",
    )
    c = Counter(pairs=1, pair_issue_pages=int(bool(evidence["issues"])))
    row = pair
    while row is not None:
        ledger(calls, [row], key, c, "pair")
        row = row["previous_attempt"]
    obs = pair["parsed"]
    if obs is None:
        c["pair_failed"] += 1
    else:
        c["pair_parsed"] += 1
        c["pair_exact_references"] += pair["diagnostics"]["exact_reference"]
        if proposal["page_role"] is None or obs["page_role"] is None:
            c["pair_role_uncomparable"] += 1
        else:
            c["pair_role_differences"] += proposal["page_role"] != obs["page_role"]
        c["pair_continuation"] += obs["relationship"] == "continuation"
    return c


def proposal_counts(p, row, calls):
    status = p["stage_status"]
    key = address(p)
    check(
        bool(row) == (status != "unrequested") == bool(p["proposal_sha256"]),
        "Incorrect proposal membership",
    )
    if row is None:
        return Counter()
    check(
        origin(row) == key
        and row["native_ref"] == p["native_ref"]
        and row["pdf_id"] == p["native_ref"]["pdf_id"]
        and row["page_index"] == p["native_ref"]["logical_index"]
        and all(
            p[k] == row[k]
            for k in ("stage_status", "stratum", "proposal_sha256", "role", "use", "split")
        )
        and p["proposal_sha256"]
        == sha(encode({k: v for k, v in row.items() if k != "proposal_sha256"}))
        and status in PARSED | {"reader_failed"}
        and row["attempts"]
        and (status == "reader_failed") == bool(row["reader_errors"]) == (row["regions"] is None),
        "Detached or contradictory proposal",
    )
    c = Counter(retried_pages=int(len(row["attempts"]) > 1))
    ledger(calls, row["attempts"], key, c, "page")
    if row["reader_errors"]:
        check(
            row["cargo_logical_records"] is None and row["pixel_audit"] is None,
            "Rejected page supplied labels",
        )
        c["failed_region_slots"] = slots(row["masks"]["regions"], 52, None)["unresolved"]
        c["failed_column_slots"] = sum(
            slots(row["masks"][k], 7, None)["unresolved"] for k in TABLES
        )
    return c


def profile(values):
    """Nearest-rank upper tails and the exact sample median."""
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return {"n": 0}
    return dict(
        n=n,
        min=ordered[0],
        median=median(ordered),
        p95=ordered[(95 * n - 1) // 100],
        p99=ordered[(99 * n - 1) // 100],
        max=ordered[-1],
    )


def review_history(row, proposal, calls, kind):
    c = Counter()
    attempt = row
    while attempt is not None:
        binding = attempt["binding"]
        check(
            binding["task"] == kind + "_review"
            and binding["proposal_sha256"] == proposal["proposal_sha256"],
            "Review targets a different proposal",
        )
        if kind == "focus":
            check(
                attempt["reuse_approved"] is False
                and binding["job_sha256"] == attempt["job_sha256"] == row["job_sha256"]
                and binding["raster"] == proposal["raster_sha256"]
                and 0 < binding["through"] < attempt["call_id"],
                "Detached focused review",
            )
        ledger(calls, [attempt], origin(proposal), c, kind)
        attempt = attempt["previous_attempt"]
    check((row["decisions"] is None) == bool(row["errors"]), "Invalid review outcome")
    if row["decisions"] is None:
        c["rejected"] = 1
    return c


def attribute_counts(row, proposal, member, membership, calls):
    """Audit the private attribute reread without interpreting or exposing its fields.

    The release digest pins the validated decision object. Independently check
    the bill scope and every repair, then use the common call ledger. Neither
    a cell review nor a focused review is required or displaced by this read.
    """
    group = proposal["split_binding"]
    lane = member["annotation_lane"]
    development = lane == "development"
    stratum = proposal["stratum"]
    check(
        lane in ("development", "known_form")
        and member["annotation_eligible"] is True
        and member["limited_review_eligible"] is member["transfer_approved"] is False
        and not member["annotation_holds"]
        and not member["shipment_boundaries"]
        and member["training_approved"] is proposal["training_approved"] is False
        and member["raster_only"] is proposal["raster_only"] is False
        and member["split"] == proposal["split"] in ("train", "expansion")
        and member["use"] == proposal["use"] == "bill"
        and member["role"] == proposal["role"] in ("F", "R", "L")
        and member["development_eligible"] is development
        and member["disposition"] == ("development" if development else "boundary_review")
        and stratum
        and stratum not in ("exposed", "sparse_review")
        and (stratum == "known_form") is (not development)
        and address(group) == address(member) == origin(proposal)
        and all(member[k] == v for k, v in group.items())
        and member["raster_sha256"] == proposal["raster_sha256"]
        and member["logical_index"] == proposal["page_index"]
        and member["pdf_id"] == proposal["pdf_id"]
        and proposal["stage_status"] in PARSED
        and proposal["regions"]
        and not proposal["reader_errors"],
        "Restricted or detached attribute review",
    )
    latest = max(a["call_id"] for a in proposal["attempts"])
    if "sequence_check" in proposal:
        latest = max(latest, proposal["sequence_check"]["call_id"])
    for item in attribute_chain.attempts(row):
        b = item["binding"]
        errors, decisions = item["errors"], item["decisions"]
        check(
            type(b["page_index"]) is type(b["attempt"]) is type(item["call_id"]) is int
            and b["selection"] == store.PARENT
            and b["membership"] == membership
            and b["raster"] == proposal["raster_sha256"]
            and "first_page" not in b
            and re.fullmatch("[0-9a-f]{64}", b["request_sha256"])
            and re.fullmatch("[0-9a-f]{64}", item["response_sha256"])
            and latest < item["call_id"]
            and isinstance(errors, list)
            and (decisions is None) == bool(errors)
            and (decisions is None or (isinstance(decisions, dict) and decisions))
            and (
                item["status"] == "answered"
                or (
                    item["status"]
                    in {
                        "incomplete",
                        "http_error",
                        "unconfirmed",
                        "wrong_model",
                        "missing_reasoning",
                    }
                    and errors == ["api:" + item["status"]]
                )
            ),
            "Invalid attribute review binding, attempt or decision",
        )
    c = review_history(row, proposal, calls, "attribute")
    if row["binding"]["attempt"] == 3:
        c["attribute_clarifications"] = 1
    c.update(attribute_reviews=1, attribute_decisions=int(row["decisions"] is not None))
    return c


def verify_spans(spans, raw, regions, *, allow_unknown):
    cursor = 0
    for span in spans:
        lo, hi = span["start"], span["end"]
        check(
            type(lo) is type(hi) is int
            and cursor <= lo < hi <= len(raw)
            and not raw[cursor:lo].strip()
            and raw[lo:hi].strip()
            and span["kind"] in SPAN_KINDS
            and (span["region_id"] in regions or (allow_unknown and span["region_id"] is None)),
            "Detached review span",
        )
        cursor = hi
    check(spans and not raw[cursor:].strip(), "Incomplete review ownership")


def focused_counts(row, proposal, texts, calls):
    """Targeted lines and regions may overlap full rechecks. Count each task separately."""
    c = review_history(row, proposal, calls, "focus")
    c["focused_reviews"] = 1
    obs = row["decisions"]
    if obs is None:
        return c
    prior = unique(proposal["regions"], lambda r: r["id"])
    lines = unique(obs["lines"], lambda r: r["native_idx"])
    cells = unique(obs["regions"], lambda r: r["id"])
    control = set(proposal["control_line_ids"]) & lines.keys()
    diag = row["diagnostics"]
    conflicts = diag["conflicting_native_ids"]
    check(
        (lines or cells)
        and lines.keys() <= texts.keys()
        and cells.keys() <= prior.keys()
        and len(lines) == diag["lines"]
        and len(cells) == diag["regions"]
        and len(set(conflicts)) == len(conflicts)
        and set(conflicts) <= control,
        "Detached focus targets or controls",
    )
    c.update(
        focused_decisions=1,
        native_ids=len(lines),
        regions=len(cells),
        control_lines=len(control),
        control_conflicts=len(conflicts),
        pages_with_review_reasons=int(bool(row["review_reasons"])),
    )
    for rid, r in cells.items():
        relation = r["relation"]
        check(
            relation
            in {"alone", "repeat", "distinct", "fragment", "compound", "artifact", "unresolved"},
            "Unexpected focused relation",
        )
        c["relation_" + relation] += 1
        c["changed_roles"] += r["semantic_role"] != prior[rid]["semantic_role"]
        c["unknown_roles"] += r["semantic_role"] is None
    fixed = {i for r in prior.values() for i in r["static_line_ids"]}
    for idx, claim in lines.items():
        spans = claim["spans"]
        verify_spans(spans, texts[idx], prior, allow_unknown=True)
        c["split_ids"] += len(spans) > 1
        c["prior_static_ids"] += idx in fixed
        c["static_to_any_entry_ids"] += idx in fixed and any(s["kind"] == "entry" for s in spans)
        for s in spans:
            c["spans_" + s["kind"]] += 1
            c["unknown_region_spans"] += s["region_id"] is None
            col = s["column"]
            if col is None:
                c["unknown_column_spans"] += 1
            elif col != "none":
                check(type(col) is int and col >= 0, "Invalid focused column")
                c["column_spans"] += 1
                c["overflow_column_spans"] += col >= 7
    return c


def cell_counts(row, proposal, texts, calls, revisions):
    """Keep rereads separate from initial proposals, including rejected rereads."""
    c = review_history(row, proposal, calls, "cell")
    c["cell_reviews"] = 1
    obs = row["decisions"]
    if obs is None:
        return c
    d = row["diagnostics"]
    c.update(
        cell_decisions=1,
        native_ids=len(texts),
        regions=len(obs["regions"]),
        records=len(obs["cargo"]),
        record_abstained_spans=len(obs["unresolved_cargo"]),
        recorded_spans=sum(len(r["spans"]) for r in obs["cargo"]),
        continuation_unknown=sum(r["continuation"] is None for r in obs["cargo"]),
        control_conflicts=len(d["conflicting_native_ids"]),
        prior_records_unmatched=d["prior_records_unmatched"],
        new_records_unmatched=d["new_records_unmatched"],
    )
    prior = unique(proposal["regions"], lambda r: r["id"])
    current = unique(obs["regions"], lambda r: r["id"])
    lines = unique(obs["ownership"], lambda x: x["native_idx"])
    check(
        prior.keys() == current.keys()
        and lines.keys() == texts.keys()
        and d["native_count"] == len(texts),
        "Changed cell or line denominator",
    )
    changed = {
        rid for rid, r in current.items() if r["semantic_role"] != prior[rid]["semantic_role"]
    }
    check(changed == set(d["changed_roles"]), "Inconsistent role changes")
    c["changed_roles"] = len(changed)
    prior_owners = {}
    for rid, r in prior.items():
        revised = current[rid]
        c["instance_" + revised["instance"]] += 1
        for kind in KINDS:
            for idx in r[kind + "_line_ids"]:
                prior_owners[idx] = (kind, rid)
        revisions.add(
            (("old_field", r["semantic_role"]), ("new_field", revised["semantic_role"])),
            dict(regions=1),
            packets=proposal["pdf_id"],
        )
    moved = set()
    span_counts = Counter()
    for idx, claim in lines.items():
        kind, rid = prior_owners[idx]
        spans = claim["spans"]
        verify_spans(spans, texts[idx], current, allow_unknown=False)
        kinds = set()
        for span in spans:
            span_counts[span["kind"]] += 1
            kinds.add(span["kind"])
            if span["region_id"] != rid:
                moved.add(idx)
        c["split_ids"] += len(spans) > 1
        c["static_to_any_entry_ids"] += kind == "static" and "entry" in kinds
        revisions.add(
            (("prior_line", kind), ("review_kinds", "+".join(sorted(kinds)))),
            dict(lines=1),
            packets=proposal["pdf_id"],
        )
    check(
        span_counts == d["span_counts"]
        and moved == set(d["moved_native_ids"])
        and set(d["changed_ownership_ids"]) <= texts.keys(),
        "Inconsistent review changes",
    )
    c.update({"spans_" + k: n for k, n in span_counts.items()})
    c["moved_ids"] = len(moved)
    c["changed_ownership_ids"] = len(d["changed_ownership_ids"])
    return c


def facets(p, src):
    return dict(
        disposition=p["disposition"],
        use=p["use"],
        split=p["split"],
        origin=src["origin"],
        cohort=src["cohort"],
        direct_boundary=bool(src["direct_boundary_hits"]),
        isolation_boundary=bool(src["isolation_boundaries"]),
        status=p["stage_status"],
    )


def units(p):
    return dict(
        source_files=p["sha256"],
        families=p["family_group_id"],
        isolation_groups=p["isolation_group_id"],
        split_groups=p["split_group_id"],
    )


def sample(p):
    """Keep exposed, diagnostic and restricted reads outside development totals."""
    if p["stage_status"] == "unrequested":
        return "unread"
    stratum = p["stratum"]
    check(isinstance(stratum, str) and stratum, "Missing requested stratum")
    if p["use"] != "bill" or p["disposition"] != "development" or stratum == "exposed":
        return stratum
    return "other_reads"


def check_member(p, member, window):
    check(
        p["use"] in ("local", "fixed")
        and p["split"] in ("train", "expansion")
        and member["training_approved"]
        is member["transfer_approved"]
        is member["annotation_eligible"]
        is False
        and not member["shipment_boundaries"]
        and all(member[k] == p[k] for k in ("use", "role", "split", "owner", "disposition"))
        and member["raster_sha256"] == p["native_ref"]["raster_sha256"]
        and (not window or window["record"] == p["native_ref"]["record_sha256"]),
        "Detached limited membership",
    )


def page_controls(row, controls, cohort):
    """Only physical controls are in scope for unwindowed limited pages."""
    limited = row["use"] != "bill"
    values = row["masks"]["controls"]
    check(values.keys() == READER | PHYSICAL, "Missing control masks")
    for field, mask in values.items():
        check(
            mask == "unresolved" or (mask == "proposed" and row[field] is not None),
            "Unknown or unsupported control mask",
        )
        if limited and (field not in PHYSICAL or row["scope_limits"]["window"] is not None):
            continue
        group = (("control", field), ("mask", mask))
        if field not in ("outer_margins_norm", "visual_defects"):
            group += (("value", row[field]),)
        if limited:
            controls.add((*group, ("use", row["use"])), dict(parsed_pages=1))
        else:
            for axes in ((), (("sample", cohort),), (("role", row["role"]),)):
                controls.add((*group, *axes), dict(parsed_pages=1), packets=row["pdf_id"])


def analyze(info, tables):
    _attribute_inventory(info, "attribute_reviews" in tables)
    supply = unique(store.primary(), address)
    pages = unique(tables["pages"], address)
    docs = unique(tables["documents"], lambda x: x["pdf_id"])
    pairs = unique(tables["pairs"], lambda x: address(x["binding"]))
    checks = unique(tables.get("cell_reviews", ()), lambda x: address(x["binding"]))
    targeted = unique(tables.get("focused_reviews", ()), lambda x: address(x["binding"]))
    attributes = unique(tables.get("attribute_reviews", ()), lambda x: address(x["binding"]))
    authority = {}
    if attributes or info["counts"].get("limited_pages"):
        authority = reference(info, "membership", "pages", address)
        check(
            attributes.keys() <= authority.keys() == pages.keys(),
            "Incomplete review membership",
        )
    members, windows, window_pin = limited_supply(info, authority)
    # Keep only the two subsets needed for the streamed proposal join.
    authority = {k: authority[k] for k in attributes}
    sources = reference(info, "splits", "sources", lambda r: r["sha256"])
    vectors = reference(info, "vectors", "pages", address)
    native = reference(info, "native", "pages", address)
    topics = defaultdict(set)
    for r in tables["queues"]:
        k = address(r)
        check(
            r["pdf_id"] == pages[k]["native_ref"]["pdf_id"]
            and r["logical_index"] == pages[k]["native_ref"]["logical_index"]
            and r["queue"] not in topics[k],
            "Duplicate or detached queue membership",
        )
        topics[k].add(r["queue"])
    check(
        pages.keys() == supply.keys() == vectors.keys() == native.keys() == topics.keys()
        and members.keys() <= pages.keys(),
        "Review population mismatch",
    )
    packets, primary, fields, cargo, controls, queues = (Cube() for _ in range(6))
    reviews, revisions, focuses, rereads = Cube(), Cube(), Cube(), Cube()
    restricted, limited, limited_fields = Cube(), Cube(), Cube()
    calls = {}
    seen = set()
    tails = defaultdict(list)
    for d in docs.values():
        c, keys, strata = packet_counts(d, pages)
        check(len(keys) == len(set(keys)) and seen.isdisjoint(keys), "Multiple packet assignments")
        seen.update(keys)
        first = pages[keys[0]]
        values = dict(
            **facets(d, sources[d["source_sha256"]]),
            stratum=" + ".join(strata) if strata else None,
            occurrences=d["n_occurrences"],
            suppressed=bool(c["has_suppressed"]),
        )
        bill = d["use"] == "bill"
        if bill:
            values.update(capture=d["capture_profile"], doc_type=d["doc_type"])
        for g in groups(
            values,
            (
                "use disposition",
                "use disposition occurrences",
                "use disposition suppressed",
                "use disposition origin",
                "use disposition stratum",
                "disposition status",
            ),
        ):
            (packets if bill else restricted).add(g, c, **units(first))
    check(seen == pages.keys(), "Packet inventory omits primaries")
    reviewed = checks.keys() | targeted.keys() | attributes.keys()
    for key, row in visits(pages, tables["proposals"], pairs, reviewed):
        p = pages[key]
        selected = supply[key]
        source = sources[p["sha256"]]
        ref = p["native_ref"]
        check(
            ref == native[key]
            and ref["raster_sha256"] == selected["raster_sha256"]
            and p["primitive_sha256"] == vectors[key]["primitive_sha256"]
            and all(selected[k] == p[k] for k in ("split", "use", "role", "owner")),
            "Mismatched inventory reference",
        )
        doc = docs[ref["pdf_id"]]
        c = proposal_counts(p, row, calls)
        valid = p["stage_status"] in PARSED
        n = selected["nonblank_lines"]
        bill = p["use"] == "bill"
        member = members.get(key)
        window = windows.get(key)
        excluded = window["excluded_line_ids"] if window else []
        if member:
            check_member(p, member, window)
            check(len(excluded) < n, "No visible native IDs")
        if row:
            if bill:
                check(
                    "scope_limits" not in row
                    and all(a["binding"].get("task") != "limited_read" for a in row["attempts"]),
                    "Limited history on bill",
                )
            else:
                check(member, "Unauthorized limited attempt")
                limited_scope(row, info["parents"]["membership"], window_pin, window)
        c.update(
            pages=1,
            supply_nonblank=n,
            attempted=int(row is not None),
            parsed=int(valid),
            failed=int(p["stage_status"] == "reader_failed"),
            unrequested=int(row is None),
            masked_nonblank=len(excluded),
            unmeasured_nonblank=0 if valid else n - len(excluded),
        )
        ids = dict(**units(p), packets=ref["pdf_id"] if bill else None)
        cohort = sample(p)
        if key in pairs:
            c.update(pair_counts(pairs[key], row, pages, calls))
        if valid:
            texts = native_lines(ref, selected, excluded)
            counts, heights = parsed(row, texts, fields if bill else limited_fields, cargo, cohort)
            c.update(counts)
            c["bill_parsed" if bill else "limited_parsed"] = 1
            if key in reviewed:
                dimensions = dict(
                    sample=cohort,
                    role=p["role"],
                    stratum=p["stratum"],
                    form=row["form_style"],
                    capture=row["capture_profile"],
                )
                if key in checks:
                    extra = cell_counts(checks[key], row, texts, calls, revisions)
                    for g in groups(dimensions, ("sample role", "form role")):
                        reviews.add(g, extra, **ids)
                if key in targeted:
                    extra = focused_counts(targeted[key], row, texts, calls)
                    extra["also_cell_reviewed"] = int(key in checks)
                    for g in groups(dimensions, ("sample role", "form role")):
                        focuses.add(g, extra, **ids)
                if key in attributes:
                    check(
                        all(p[k] == v for k, v in row["split_binding"].items())
                        and (
                            p["role"] == "F"
                            or (key in pairs and pairs[key]["parsed"] and not pairs[key]["errors"])
                        ),
                        "Detached attribute inventory or unsettled pair",
                    )
                    extra = attribute_counts(
                        attributes[key], row, authority[key], info["parents"]["membership"], calls
                    )
                    extra["also_cell_reviewed"] = int(key in checks)
                    extra["also_focused_reviewed"] = int(key in targeted)
                    extra["also_both_reviewed"] = int(key in checks and key in targeted)
                    for g in groups(dimensions, ("sample role", "form role")):
                        rereads.add(g, extra, **ids)
            measures = ["regions", "unresolved_ids", "static_ids"]
            if bill:
                measures.extend(("records", "mixed_ids"))
            for name in measures:
                tails[cohort, name].append(c[name])
            tails[cohort, "positive_rotated_height_norm"].extend(heights)
            page_controls(row, controls, cohort)
        if member:
            dimensions = dict(
                use=p["use"],
                disposition=p["disposition"],
                status=p["stage_status"],
                source_basis=member["source_basis"],
                window=bool(window),
            )
            for g in groups(dimensions, ("use disposition", "use status", "source_basis status")):
                limited.add(g, c, **ids)
        for topic in topics[key]:
            for axes in ((), (("sample", cohort),), (("disposition", p["disposition"]),)):
                queues.add(
                    (("topic", topic), *axes), dict(pages=1, rejected=int(c["failed"])), **ids
                )
        for label in (cohort, "supply"):
            tails[label, "nonblank"].append(n)
            tails[label, "wired_cells"].append(p["wired_cells"])
            if member:
                tails[label, "visible_limited_nonblank"].append(n - len(excluded))
        values = dict(
            **facets(p, source),
            sample=cohort,
            role=p["role"],
            stratum=p["stratum"],
            source_kind=vectors[key]["source_kind"],
            ocr_lines=band(n),
            wired=band(p["wired_cells"]),
            deskew=p["deskew_applied"],
        )
        if bill:
            values["packet_length"] = doc["n_occurrences"]
        if valid:
            values.update(
                region_count=band(c["regions"]),
                joint_geometry_or_role=bool(c["joint_geometry_or_role_pages"]),
            )
        if valid and bill:
            values.update(
                form=row["form_style"],
                capture=row["capture_profile"],
                proposed_role=row["page_role"],
                record_count=band(c["records"]),
            )
        axes = [
            "use disposition",
            "use disposition role",
            "use disposition ocr_lines",
            "use disposition source_kind",
            "use disposition wired",
            "use disposition origin",
            "disposition role",
            "role stratum",
            "sample role",
            "sample disposition",
            "role ocr_lines",
            "stratum status",
        ]
        if bill:
            axes.append("use disposition packet_length")
        if valid:
            axes += ["sample joint_geometry_or_role", "role joint_geometry_or_role"]
        if valid and bill:
            axes += [
                "form capture",
                "form role",
                "role proposed_role",
                "form sample",
                "capture sample",
                "role capture",
                "form region_count",
                "role record_count",
                "form joint_geometry_or_role",
            ]
        for g in groups(values, axes):
            primary.add(g, c, **ids)
    totals = primary.rows[()]
    packet = packets.rows[()]
    restricted_units = restricted.rows[()]
    inventory = packet + restricted_units
    partial = limited.rows[()]
    expected = info["counts"]
    expected_counts = dict(
        pages=len(pages),
        documents=len(docs),
        occurrences=inventory["occurrences"],
        attempted=totals["attempted"],
        parsed=totals["parsed"],
        measured_lines=totals["measured_lines"],
        measured_regions=totals["regions"],
        strict_spills=totals["box_spills"],
        tolerance_spills=totals["box_tolerant_spills"],
        control_lines_checked=totals["control_lines"],
        control_issues=totals["control_conflict_pages"],
        pair_pages=len(pairs),
        pair_calls=totals["pair_calls"],
        pairs_parsed=totals["pair_parsed"],
    )
    if "cell_reviews" in tables:
        expected_counts.update(
            cell_reviews=len(checks), cell_decisions=reviews.rows[()]["cell_decisions"]
        )
    if "limited_pages" in expected:
        expected_counts.update(limited_pages=partial["attempted"], limited_parsed=partial["parsed"])
    if "focused_reviews" in tables:
        expected_counts.update(
            focused_reviews=len(targeted), focused_decisions=focuses.rows[()]["focused_decisions"]
        )
    if "attribute_reviews" in tables:
        expected_counts.update(
            attribute_reviews=len(attributes),
            attribute_decisions=rereads.rows[()]["attribute_decisions"],
        )
    check(
        all(expected[k] == v for k, v in expected_counts.items())
        and totals["supply_nonblank"]
        == totals["measured_lines"] + totals["unmeasured_nonblank"] + totals["masked_nonblank"]
        and totals["attempted"] == inventory["attempted_pages"]
        and totals["failed"] == inventory["failed_pages"]
        and totals["parsed"] == inventory["parsed_pages"]
        and totals["bill_parsed"] == packet["parsed_pages"]
        and totals["limited_parsed"] == partial["parsed"] == restricted_units["parsed_pages"]
        and partial["attempted"] == restricted_units["attempted_pages"],
        "Release counts disagree",
    )
    check(
        set(calls) == set(range(1, expected["calls"] + 1))
        and expected["cost_or_reservation_nano"] == sum(calls.values()),
        "Inconsistent ledger",
    )
    result = dict(
        primary=primary.report(),
        packets=packets.report(),
        restricted_units=restricted.report(),
        fields=fields.report(),
        cargo=cargo.report(),
        controls=controls.report(),
        topics=queues.report(),
        tails=[dict(sample=s, measure=m, **profile(v)) for (s, m), v in sorted(tails.items())],
    )
    summary = dict(primary=totals, packets=packet, restricted_units=restricted_units)
    if members:
        result.update(limited=limited.report(), limited_fields=limited_fields.report())
        summary["limited"] = partial
    if "cell_reviews" in tables:
        result.update(cell_reviews=reviews.report(), revisions=revisions.report())
        summary["cell_reviews"] = reviews.rows[()]
    if "focused_reviews" in tables:
        result["focused_reviews"] = focuses.report()
        summary["focused_reviews"] = focuses.rows[()]
    if "attribute_reviews" in tables:
        result["attribute_reviews"] = rereads.report()
        summary["attribute_reviews"] = rereads.rows[()]
    return result, summary


def run(mode, review, output, digest):
    review = review.resolve(strict=True)
    output = output.resolve()
    check(
        review not in output.parents and output not in review.parents and review != output,
        "Write a separate release outside the review",
    )
    pins = store.code(sys.modules[__name__], reader_schema, adjudicate_schema, attribute_chain)
    info, tables, extra = release(review, digest)
    rows, summary = analyze(info, tables)
    check(
        pins
        == store.code(sys.modules[__name__], reader_schema, adjudicate_schema, attribute_chain),
        "Audit changed during execution",
    )
    receipt = store.publish(
        mode,
        output,
        rows,
        code=pins,
        review_sha256=digest,
        additional_tables=extra,
        counts=summary,
        use="aggregate_review_only",
        denominators=dict(
            primary="All primaries. Role is from inventory. Entries and records use bills only.",
            packets="Bill units only. Counted occurrences include suppressed members.",
            restricted_units="Local and fixed inventory only. No completeness claims.",
            sample="Other reads are unexposed development bills. Samples include failures.",
            fields="Physical regions and their native IDs on parsed bill pages.",
            limited="Eligible supply. IDs outside whole fixed print stay unresolved.",
            limited_fields="Physical cells only. No entry, absence or shipment claims.",
            native="Supply equals measured plus unmeasured plus masked nonblank IDs.",
            cargo="Proposed bill records. Continuation directions lack endpoint proof.",
            controls="Only unwindowed physical controls in restricted groups.",
            topics="Overlapping queue memberships.",
            cell_reviews="Separate rechecks. Decisions remain proposals.",
            focused_reviews="Targets only. May overlap full cell rechecks.",
            **(
                dict(
                    attribute_reviews="Per bill page. May overlap cell and focused reviews. "
                    "Decisions count final responses, calls include rejected attempts."
                )
                if "attribute_reviews" in tables
                else {}
            ),
            revisions="One count per native line. Field transitions count regions.",
            tails="Nearest rank upper quantiles. Rotated heights are vertical extents.",
            counts="Sparse counts. Absent keys mean zero counted events in a group.",
            distinct="Within group. Families omit missing identifiers.",
            cohort="Original intake cohort. A historic cohort name is not a current role.",
            slots="Failures separate. Windowed regions and overflow slots unresolved.",
            missing_physical_fields="Regions missing attributes, height or borders.",
            overflow="Excess over 52 regions per page or 7 header groups per table cell.",
            geometry="Non-sidebar intersection over 5% of smaller area. IoU over 1% separately.",
        ),
    )
    print(
        json.dumps(
            dict(
                receipt=receipt,
                pages=summary["primary"]["pages"],
                parsed=summary["primary"]["parsed"],
                calls=info["counts"]["calls"],
            )
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sha256", required=True, dest="digest")
    run(**vars(parser.parse_args()))
