"""Agreement of the initial page read and the cell reread on their shared fields.

Feed update({}, m, p, row) using the same private accumulator for each authenticated
audit measurement, sealed proposal and dataset.disposition row. Call finalize once
for the aggregate report. The accumulator contains private group and source keys.
Neither reader is a reference standard. Focused crops and history never vote.
"""

from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from itertools import groupby

from scripts.r38_supervision.store import address, check

_REGION = ("semantic_role", "region_kind", "orientation")
_FAMILY = {
    "fixed": "fixed",
    "issuer": "fixed",
    "entry": "variable",
    "counter": "variable",
    "notice": "variable",
    "status": "variable",
    "unresolved": None,
}
_UNKNOWN = ("first_unknown", "second_unknown", "both_unknown")
_STATES = (
    "matched",
    "disputed",
    *_UNKNOWN,
    "unanswered",
    "no_counterpart",
)
_HEADS = (
    "page_role",
    *_REGION,
    "region_joint",
    "print_family",
    "owner_region",
    "span_boundaries",
    "line_joint",
    "record_membership",
    "record_type",
    "record_continuation",
)


def modules():
    return [sys.modules[__name__]]


def _check(m, p, row):
    """Cross-bind inputs. The caller verifies the source table and shard digests."""
    key = address(m)
    check(
        address(row)
        == address(p["native_ref"])
        == address(p["split_binding"])
        == key
        == (p["source_sha256"], p["source_page_index"])
        and row["proposal_sha256"] == p["proposal_sha256"] == m["proposal_sha256"]
        and row["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and row["logical_index"] == p["page_index"] == m["logical_index"]
        and row["pdf_id"] == p["pdf_id"] == m["pdf_id"]
        and row["annotation_lane"] == m["annotation_lane"]
        and row["annotation_lane"] in {"development", "known_form", "sparse_review"}
        and row["role"] == p["role"] in {"F", "R", "L"}
        and row["split"] == p["split"] in {"train", "expansion"}
        and row["use"] == p["use"] == "bill"
        and not row["annotation_holds"]
        and row["isolation_group_id"]
        and p["stratum"]
        and all(
            row[k] == p["split_binding"][k]
            for k in ("split", "role", "use", "split_group_id", "isolation_group_id")
        )
        and m["training_approved"] is p["training_approved"] is False
        and (p["regions"] is None) == (m["semantic"] is None) == bool(p["reader_errors"])
        and (row["review_call_id"] is None) == (row["first_screen"] is None),
        "Detached agreement inputs",
    )
    s = m["semantic"]
    q = row["first_screen"]
    if s is None:
        check(q is None and row["source_decision"] == "bill_reader_failed", "Reread on failed page")
        return
    ref = s["refs"]
    check(
        address(ref) == key
        and ref["native_record_sha256"] == row["native_record_sha256"]
        and ref["call_id"] == row["review_call_id"]
        and ref["proposal_sha256"] == p["proposal_sha256"]
        and ref["arm"] == row["annotation_lane"]
        and ref["logical_index"] == row["logical_index"]
        and all(ref[k] == row[k] for k in ("split", "isolation_group_id", "split_group_id"))
        and (ref["review_sha256"] is None) == (q is None)
        and s["training_approved"] is s["reuse_approved"] is False
        and row["source_decision"] == "bill_measured"
        and s["regions"]
        and p["page_role"] == s["page_role"]["first"],
        "Detached semantic comparison",
    )
    if q is not None:
        check(
            q["after"] == row["stage2_screen"]
            and q["has_crop"] is (m["targeted"] is not None)
            and all(isinstance(q[name], list) for name in ("first", "after"))
            and type(q["usable_second"]) is bool
            and type(ref["call_id"]) is int
            and ref["call_id"] > 0,
            "Inconsistent screening history",
        )
    present = bool(q and q["usable_second"])
    check(
        all((r["second"] is not None) == present for r in s["regions"])
        and (present or s["page_role"]["second"] is None),
        "Missing or unexpected reread",
    )


def _status(x, y, answered):
    if not answered:
        return "unanswered"
    if x is None:
        return "both_unknown" if y is None else "first_unknown"
    if y is None:
        return "second_unknown"
    return "matched" if x == y else "disputed"


def _observe_joint(events, left, right):
    """Count one event, returning its original status for additional breakdowns.

    The private suffix never creates a second vote. Summaries fold it back into
    the corresponding unknown event and expose its size as an overlapping subset.
    """
    if right is None:
        events["unanswered"] += 1
        return "unanswered"
    x = None if None in left else left
    y = None if None in right else right
    status = _status(x, y, True)
    if (x is None or y is None) and any(
        u is not None and v is not None and u != v for u, v in zip(left, right, strict=True)
    ):
        events[status + "_with_dispute"] += 1
    else:
        events[status] += 1
    return status


def _signature(parts):
    families = tuple(_FAMILY[a["kind"]] for a in parts)
    cells = tuple(a["region_id"] for a in parts)
    cuts = tuple((a["start"], a["end"]) for a in parts)
    return families, cells, cuts


def _regions(fields, counts, p, s, answered):
    ids = set()
    for r, old in zip(s["regions"], p["regions"], strict=True):
        rid = r["region_id"]
        a, b = r["first"], r["second"]
        check(
            rid == old["id"] and rid not in ids and all(a[k] == old[k] for k in _REGION),
            "Unbound physical cell",
        )
        ids.add(rid)
        counts["masked_region_slots"] += r["canonical_mask"] == "unresolved"
        counts["first_rotated"] += a["orientation"] == "rotated_ccw_90"
        for k in _REGION:
            fields[k][_status(a[k], b[k] if b else None, answered)] += 1
        left = tuple(a[k] for k in _REGION)
        right = tuple(b[k] for k in _REGION) if b else None
        _observe_joint(fields["region_joint"], left, right)
        if b:
            counts["reread_instance/" + b["instance"]] += 1
            counts["second_rotated"] += b["orientation"] == "rotated_ccw_90"
    return ids


def _lines(fields, counts, p, s, answered, ids):
    """Every nonblank line contributes at most once to each metric.

    Original splits, revised splits and historical proofs induce a common
    subdivision. Compare over every occupied atom, never weight by atom length
    or count. Unknown print on any piece abstains for the whole print-family
    field. Placement records the supplied region ID even on unresolved print.
    """
    assigned = {}
    for r in p["regions"]:
        for group in ("static", "clerk", "mixed", "unresolved"):
            for i in r[group + "_line_ids"]:
                check(type(i) is int and i not in assigned, "Ambiguous initial assignment")
                assigned[i] = r["id"]
    seen = set()
    for i, pieces in groupby(s["spans"], key=lambda a: a["native_idx"]):
        check(i in assigned and i not in seen, "Duplicate or foreign native line")
        seen.add(i)
        left, right = [], []
        cursor = 0
        for atom in pieces:
            a, b = atom["first"], atom["second"]
            lo, hi = atom["start"], atom["end"]
            check(
                cursor <= lo < hi
                and a["region_id"] == assigned[i]
                and (b is not None) == answered
                and all(
                    part["start"] <= lo < hi <= part["end"] and part["region_id"] in ids
                    for part in (a, b)
                    if part is not None
                ),
                "Detached or overlapping native intervals",
            )
            cursor = hi
            left.append(a)
            if b:
                right.append(b)
        counts["native_lines"] += 1
        counts["comparison_intervals"] += len(left)
        counts["masked_line_ownership"] += any(a["mask"] == "unresolved" for a in left)
        counts["historical_split_or_multi_piece"] += len(left) > 1

        if not answered:
            for name in ("print_family", "owner_region", "span_boundaries", "line_joint"):
                fields[name]["unanswered"] += 1
            continue
        # Keep each family atom separate until every comparable pair has
        # been checked. Ownership and cuts are always known after binding.
        lf, owners, cuts = _signature(left)
        rf, revised, boundaries = _signature(right)
        _observe_joint(fields["print_family"], lf, rf)
        fields["owner_region"][_status(owners, revised, True)] += 1
        fields["span_boundaries"][_status(cuts, boundaries, True)] += 1
        _observe_joint(fields["line_joint"], (*lf, owners, cuts), (*rf, revised, boundaries))
        # First-pass fixed ink warrants a separate safety check for any variable
        # piece. A partially unknown line must not erase a visible contradiction.
        for src in ("fixed", "entry"):
            kinds = {b["kind"] for a, b in zip(left, right, strict=True) if a["kind"] == src}
            if kinds:
                counts[src + "_lines"] += 1
                counts[src + "_with_opposite_family"] += any(
                    _FAMILY[v] not in (_FAMILY[src], None) for v in kinds
                )
                counts[src + "_with_unknown"] += "unresolved" in kinds
                for v in kinds:
                    counts[src + "_with/" + v] += 1
    check(seen == assigned.keys(), "Incomplete comparison partition")


def _records(fields, counts, s, answered):
    """Use first record extents as the denominator, avoiding duplicate merge/split votes."""
    records = s["records"]
    for row in records:
        a, b = row["first"], row["second"]
        second_record = b is not None and b["source"] == "record"
        counts["second_records"] += second_record
        if not a:
            counts["secondary_only_" + b["source"]] += 1
            continue
        if a["source"] == "abstention":
            counts["first_record_abstentions"] += 1
            counts["second_record_on_first_abstention"] += second_record
            continue
        if not answered:
            status = "unanswered"
        elif second_record:
            status = "matched"
            for name, key in (
                ("record_type", "record_type"),
                ("record_continuation", "continuation"),
            ):
                fields[name][_status(a[key], b[key], True)] += 1
        elif b:
            status = "second_unknown"
        else:
            others = [records[n]["second"] for n in row["overlapping_records"]]
            if any(q and q["source"] == "record" for q in others):
                status = "disputed"
            elif any(q for q in others):
                status = "second_unknown"
            else:
                status = "no_counterpart"
        fields["record_membership"][status] += 1


def update(stats, m, p, manifest_row):
    """Accumulate one authenticated physical page. A duplicate page is an error."""
    row = manifest_row
    _check(m, p, row)
    key = address(m)
    check(key not in stats, "Duplicate agreement page")
    q = row["first_screen"]
    s = m["semantic"]
    groups = [
        "all",
        "lane/" + row["annotation_lane"],
        "split/" + row["split"],
        "source/" + p["stratum"],
        "role/" + row["role"],
        "route/" + row["route"],
    ]
    counts = Counter(pages=1)
    fields = defaultdict(Counter)
    if s is None:
        counts["first_failed"] += 1
    elif q is None:
        counts["not_requested"] += 1
    else:
        answered = q["usable_second"]
        before = "blocked" if q["first"] else "pass"
        after = "blocked" if q["after"] else "pass"
        groups.extend(
            (
                "before/" + before,
                "after/" + after,
                "transition/" + before + "_" + after,
                "before/" + before + "/role/" + row["role"],
                "after/" + after + "/role/" + row["role"],
            )
        )
        counts["reviewed"] += 1
        counts["usable" if answered else "unanswered"] += 1
        counts["derived_abstention"] += m["comparison_derivation"] is not None
        counts["also_focused"] += q["has_crop"]
        counts["screen/" + before + "_" + after] += 1
        for stage, blocked in (("first", q["first"]), ("after", q["after"])):
            counts.update(stage + "_block/" + v for v in set(blocked))
        fields["page_role"][_status(p["page_role"], s["page_role"]["second"], answered)] += 1
        ids = _regions(fields, counts, p, s, answered)
        _lines(fields, counts, p, s, answered, ids)
        _records(fields, counts, s, answered)
    stats[key] = (row["isolation_group_id"], groups, counts, dict(fields))


def _mean(values):
    """Weighted Hoeffding interval for independent bounded group means.

    Each pair is the numerator and denominator for one isolation group. The
    denominator weights are conditioned on, not modeled as independent trials.
    """
    if not values:
        return dict(agreement=None, groups=0, weight=0, effective_groups=0, bounds95=None)
    total = sum(w for _, w in values)
    rate = math.fsum(n for n, _ in values) / total
    effective = total**2 / sum(w * w for _, w in values)
    # P(|mean-E(mean)| >= t) <= 2 exp(-2 t^2 / sum(normalized_weights^2)).
    radius = math.sqrt(math.log(2 / 0.05) / (2 * effective))
    return dict(
        agreement=rate,
        groups=len(values),
        weight=total,
        effective_groups=effective,
        bounds95=[max(0.0, rate - radius), min(1.0, rate + radius)],
    )


def _summarize(samples):
    events = Counter()
    clusters = defaultdict(list)
    full = 0
    for group, c in samples:
        events.update(c)
        known = c["matched"] + c["disputed"]
        if known:
            clusters[group].append((c["matched"], known))
            full += c["matched"] == c.total()
    micro = []
    pages = []
    equal = []
    for group in clusters.values():
        hits, items = zip(*group, strict=True)
        micro.append((sum(hits), sum(items)))
        balanced = math.fsum(n / w for n, w in group)
        pages.append((balanced, len(group)))
        equal.append((balanced / len(group), 1))
    partial = 0
    for key in _UNKNOWN:
        n = events.pop(key + "_with_dispute", 0)
        if n:
            events[key] += n
            partial += n
    return dict(
        events={k: events[k] for k in _STATES},
        unknown_with_dispute=partial,
        opportunities=events.total(),
        pages=len(samples),
        all_matched_pages=full,
        matched_fraction_all=events["matched"] / events.total() if events else None,
        micro=_mean(micro),
        page_balanced=_mean(pages),
        isolation_balanced=_mean(equal),
    )


def finalize(stats):
    """Return only aggregates. Each output breakdown is a separate marginal view."""
    cuts = defaultdict(list)
    for group, groups, c, fields in stats.values():
        for name in groups:
            cuts[name].append((group, c, fields))
    report = {}
    for name, pages in sorted(cuts.items()):
        counts = Counter()
        samples = defaultdict(list)
        retained = defaultdict(Counter)
        for group, c, fields in pages:
            counts.update(c)
            if c["screen/pass_pass"] or c["screen/pass_blocked"]:
                retained[group].update(c)
            for head, units in fields.items():
                samples[head].append((group, units))
        report[name] = dict(
            counts=dict(counts),
            isolation_groups=len({g for g, _, _ in pages}),
            reviewed_isolation_groups=len({g for g, c, _ in pages if c["reviewed"]}),
            screen_retention=_mean(
                [
                    (r["screen/pass_pass"], r["screen/pass_pass"] + r["screen/pass_blocked"])
                    for r in retained.values()
                ]
            ),
            fields={head: _summarize(samples[head]) for head in _HEADS},
        )
    return dict(
        groups=report,
        method=[
            "Agreement is conditional on both answers being known. Unknown, unanswered and "
            "unpaired records remain visible. Missing rereads are counted at page level.",
            "One supplied cell per region field. One native line per line field, comparing "
            "every occupied Unicode interval. A split or proof never adds extra votes.",
            "unknown_with_dispute counts unknown events with a disagreement on at least "
            "one jointly known component. This subset adds no opportunities or known pairs.",
            "Source is the proposal stratum, role is the original page function. These "
            "comparisons use raw claims including masked regions, without granting permission.",
            "Print family maps fixed and issuer to fixed, entry and packet-dependent marks "
            "to variable. Placement compares physical IDs. Line joint includes exact boundaries.",
            "Record membership uses first-pass ordered extents. Type and continuation compare "
            "only exact extents. second_records counts all second-pass records, partitioned "
            "into matched membership, secondary_only_record (no exact initial claim) and "
            "second_record_on_first_abstention (exact initial abstention).",
            "Micro weights comparable items, page-balanced weights comparable pages, and "
            "isolation-balanced gives each isolation group equal weight over its page means.",
            "Bounds are pointwise 95% weighted Hoeffding intervals conditional on observed "
            "weights and independent isolation groups. Selection bias and shared reader "
            "errors are outside these bounds. Breakdowns overlap.",
            "After-screen selection includes the reread and any crop. Agreement is not "
            "precision. No geometry, padding, table completeness or unshared field is scored.",
            "Screen retention is the fraction of initial passes still passing after review. "
            "The same screening information can affect both the sample and reported agreement.",
        ],
        training_approved=False,
        reuse_approved=False,
    )
