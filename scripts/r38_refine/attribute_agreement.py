"""Aggregate blind attribute reviews against their original page proposals.

The caller supplies authenticated audit measurements and extraction records.
Keep stats private. Only finalize produces a serializable report. Neither
the initial read nor the review is a reference standard.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

from pydantic import ValidationError

from scripts.r38_supervision.store import PARENT, address, check

from . import agreement, attribute_chain, attributes, scope

_CONTROLS = ("carrier_tier", "doc_type", "form_style", "has_freight_table")
_CELLS = ("static_chrome_kind", "caption_placement")
_HEADS = (*_CONTROLS, *_CELLS, "cell_joint", *(f"{k}_header" for k in attributes._ANCHOR))


def modules():
    return [sys.modules[__name__], agreement, attribute_chain, attributes, scope]


def _bind(m, p, row, a):
    agreement._check(m, p, row)
    if a is None:
        check(row["attribute_call_id"] is None, "Missing attribute review")
        return
    group = p["split_binding"]
    dev = row["annotation_lane"] == "development"
    check(
        p["regions"]
        and p["raster_only"] is False
        and row["annotation_lane"] in ("development", "known_form")
        and group["disposition"] == ("development" if dev else "boundary_review")
        and group["development_eligible"] is dev
        and p["stratum"] not in ("exposed", "sparse_review")
        and (p["stratum"] == "known_form") is (not dev)
        and type(row["attribute_call_id"]) is int
        and row["attribute_call_id"] == a["call_id"] != row["review_call_id"],
        "Unauthorised attribute comparison",
    )
    for i, record in enumerate(attribute_chain.attempts(a), 1):
        b = record["binding"]
        check(
            address(b) == address(row)
            and b["selection"] == PARENT
            and b["membership"] == scope.MEMBERSHIP
            and b["task"] == "attribute_review"
            and b["proposal_sha256"] == p["proposal_sha256"]
            and b["raster"] == row["raster_sha256"] == p["raster_sha256"]
            and b["attempt"] == i
            and type(record["call_id"]) is int
            and record["call_id"] > 0
            and record["training_approved"] is False
            and record["status"] != "pending"
            and (record["decisions"] is None) == bool(record["errors"])
            and (record["errors"] or record["status"] == "answered"),
            "Detached attribute attempt",
        )
    d = a["decisions"]
    if d is not None:
        # A category will become a public aggregate key. Reject arbitrary
        # strings rather than passing through a detached private value.
        try:
            attributes.Review.model_validate(
                {k: v for k, v in d.items() if k != "has_freight_table"}
            )
        except ValidationError:
            raise ValueError("Invalid attribute categories") from None
        check(
            [r["id"] for r in d["regions"]] == [r["id"] for r in p["regions"]]
            and d["has_freight_table"] is d["tables"]["freight"]["present"]
            and attributes._diagnostics(p, d, set()) == a["diagnostics"],
            "Detached attribute claims",
        )


def _label(v):
    if v is None:
        return "unknown"
    return str(v).lower() if type(v) is bool else v


def _classes(p, a, classes, fields):
    """Keep initial class marginals even on pages with no secondary request."""
    d = a["decisions"] if a else None
    missing = "not_requested" if a is None else "unanswered"

    def observe(old, new, names):
        for name in names:
            x = old[name]
            classes[name, _label(x), missing if new is None else _label(new[name])] += 1
            if new is not None:
                fields[name][agreement._status(x, new[name], True)] += 1

    observe(p, d, _CONTROLS)
    for i, r in enumerate(p["regions"]):
        observe(r, d["regions"][i] if d else None, _CELLS)


def _citation_ids(p, d, citations):
    # Form style uses visual cells in the second review. Its evidence is in a
    # different namespace, so no first-line / second-cell comparison is valid.
    for k, ids in (
        ("carrier_tier", d["carrier_ids"]),
        ("doc_type", d["doc_ids"]),
        ("has_freight_table", d["tables"]["freight"]["line_ids"]),
    ):
        proof = p["reader_evidence"][k]
        check((proof is None) == (p[k] is None), "Detached primary citation")
        first = set(proof["line_ids"]) if proof else set()
        second = set(ids)
        h = citations[k, _label(p[k]), _label(d[k])]
        h["pages"] += 1
        if not first and not second:
            h["both_empty"] += 1
        elif not first or not second:
            h["first_empty" if not first else "second_empty"] += 1
        else:
            h["intersection" if first & second else "no_overlap"] += 1
            h["exact_id_set"] += first == second
            h["shared_ids"] += len(first & second)
        h["first_ids"] += len(first)
        h["second_ids"] += len(second)


def _inventory(p, d, fields, c):
    problems = set()
    for old, new in zip(p["regions"], d["regions"], strict=True):
        x, y = (tuple(r[k] for k in _CELLS) for r in (old, new))
        event = agreement._observe_joint(fields["cell_joint"], x, y)
        basis = _label(new["basis"])
        c["cells"] += 1
        c["basis/" + basis] += 1
        if basis in attributes._PROBLEMS:
            problems.add(basis)
            c["problem_cells"] += 1
            c["problem_cells_with_citations"] += bool(new["line_ids"])
        if basis in ("entry_only", "blank"):
            c["negative_joint/" + event] += 1
    c["pages_with_cell_problems"] += bool(problems)
    for basis in problems:
        c["pages_with/" + basis] += 1
    omitted = d["missing"]
    if omitted is None:
        c["missing_unknown"] += 1
    elif omitted:
        c["missing_reported"] += 1
        c["omitted_boxes"] += len(omitted)
        c["omitted_boxes_with_citations"] += sum(bool(r["line_ids"]) for r in omitted)
    else:
        c["no_omission_reported"] += 1


def _headers(p, d, fields, tables):
    for name, role in attributes._ANCHOR.items():
        c = tables[name]
        anchors = [r for r in p["regions"] if r["semantic_role"] == role]
        first = None
        if len(anchors) != 1:
            c["first_multiple_anchors" if anchors else "first_no_anchor"] += 1
        elif not anchors[0]["table_columns_resolved"]:
            c["first_unresolved"] += 1
        elif not anchors[0]["table_column_headers"]:
            c["first_empty"] += 1
        else:
            first = (anchors[0]["id"], anchors[0]["table_column_headers"])
            c["first_grouped"] += 1
        t = d["tables"][name]
        rid, groups = t["region_id"], t["groups"]
        second = None
        if t["present"] is None:
            c["second_unknown"] += 1
        elif not t["present"] or t["headings"] is False:
            # Explicit counterevidence to a positive first header. An empty
            # first proposal is never treated as an agreed negative.
            second = False
            c["second_body_only" if t["present"] else "second_absent"] += 1
        elif groups is None:
            c["second_grouping_unknown"] += 1
        elif rid is None:
            c["second_unanchored"] += 1
        else:
            second = (rid, groups)
            c["second_grouped"] += 1
        if groups:
            c["second_over_capacity"] += len(groups) > 7
            c["second_single_column"] += len(groups) == 1
        fields[name + "_header"][agreement._status(first, second, True)] += 1
        if first and second:
            native = first[1]
            c["both_grouped"] += 1
            c["same_anchor"] += first[0] == rid
            c["same_column_count"] += len(native) == len(groups)
            c["same_id_set"] += {i for col in native for i in col} == {
                i for col in groups for i in col
            }
            c["same_ordered_groups"] += native == groups
            c["same_anchor_and_ordered_groups"] += first == second


def update(stats, m, p, manifest_row, attribute):
    """Consume one measured page with the final bound attribute attempt or None."""
    row, a = manifest_row, attribute
    _bind(m, p, row, a)
    key = address(row)
    check(key not in stats, "Duplicate attribute comparison page")
    lane, role = row["annotation_lane"], row["role"]
    cuts = [
        "all",
        "lane/" + lane,
        "role/" + role,
        "lane/" + lane + "/role/" + role,
        "source/" + p["stratum"],
        "split/" + row["split"],
        "route/" + row["route"],
        "stage2/" + ("blocked" if row["stage2_screen"] else "pass"),
    ]
    q = row["first_screen"]
    if q is not None:
        before, after = ("blocked" if q[k] else "pass" for k in ("first", "after"))
        cuts.extend(("before/" + before, "after/" + after, "transition/" + before + "_" + after))
    c = Counter(pages=1)
    fields, classes = defaultdict(Counter), Counter()
    tables, citations = defaultdict(Counter), defaultdict(Counter)
    d = a["decisions"] if a else None
    if m["semantic"] is None:
        c["first_failed"] += 1
    else:
        _classes(p, a, classes, fields)
    if a is None:
        c["not_requested"] += m["semantic"] is not None
    else:
        c["reviewed"] += 1
        c["repaired"] += a["previous_attempt"] is not None
        if a["binding"]["attempt"] == 3:
            c["clarified"] = 1
        c["also_cell_reviewed"] += q is not None
        c["also_focused"] += m["targeted"] is not None
        if d is None:
            c["unanswered"] += 1
            c["invalid_answer" if a["status"] == "answered" else "api_failure"] += 1
            for name in _HEADS:
                fields[name]["unanswered"] += (
                    len(p["regions"]) if name in (*_CELLS, "cell_joint") else 1
                )
        else:
            c["usable"] += 1
            _citation_ids(p, d, citations)
            _inventory(p, d, fields, c)
            _headers(p, d, fields, tables)
            for k in ("carrier_basis", "doc_basis"):
                c[k + "/" + _label(d[k])] += 1
    stats[key] = (cuts, row["isolation_group_id"], c, classes, fields, citations, tables)


def finalize(stats):
    """Produce anonymous marginal views. Counts in overlapping groups must not be added."""
    segments = defaultdict(list)
    for cuts, *page in stats.values():
        for cut in cuts:
            segments[cut].append(page)
    out = {}
    for name, pages in sorted(segments.items()):
        counts = Counter()
        samples, classes = defaultdict(list), defaultdict(Counter)
        citations, tables = defaultdict(Counter), defaultdict(Counter)
        for group, c, pairs, fields, refs, headers in pages:
            counts.update(c)
            for (head, x, y), n in pairs.items():
                classes[head, x][y] += n
            for head, unit in fields.items():
                samples[head].append((group, unit))
            for k, v in refs.items():
                citations[k].update(v)
            for k, v in headers.items():
                tables[k].update(v)
        pairs = defaultdict(dict)
        for (head, x), ys in classes.items():
            pairs[head][x] = dict(ys)
        overlap = defaultdict(lambda: defaultdict(dict))
        for (head, x, y), c in citations.items():
            overlap[head][x][y] = dict(c)
        out[name] = dict(
            counts=dict(counts),
            isolation_groups=len({g for g, *_ in pages}),
            reviewed_isolation_groups=len({g for g, c, *_ in pages if c["reviewed"]}),
            usable_isolation_groups=len({g for g, c, *_ in pages if c["usable"]}),
            fields={head: agreement._summarize(samples[head]) for head in _HEADS},
            classes=dict(pairs),
            citations={k: dict(v) for k, v in overlap.items()},
            tables={k: dict(v) for k, v in tables.items()},
        )
    return dict(
        groups=out,
        method=[
            "The same reader sees the original boxes. Agreement is not accuracy. "
            "No supported target, complete inventory or permission follows from this report.",
            "Each class matrix maps the initial value to the review value. Unknown is null. "
            "The literal none and false are explicit claims. Repairs count once, by final outcome.",
            "Each field compares known pairs only. Micro weights items, page-balanced weights "
            "pages, isolation-balanced weights group page means. Missing evidence is reported.",
            "Pointwise 95% weighted Hoeffding bounds assume independent isolation groups, "
            "conditional on observed weights. Selection and correlated errors remain.",
            "Citation tables use native line ID sets per page and class pair. Empty sets are "
            "separate from disjoint sets. Overlap does not establish semantic support. Freight "
            "uses explicit line citations only. Form cells cannot be compared to line IDs.",
            "Header agreement requires one resolved nonempty anchor and identical ordered "
            "native header groups in that cell. Review absence or body only disputes such a "
            "header. No initial anchor or empty groups do not assert absence.",
            "Cell problems and omitted boxes are review flags. No reported omission cannot "
            "establish complete coverage. Joint cell agreement requires both heads known.",
            "unknown_with_dispute is the subset of unknown joint cells with a conflict on "
            "the other head. Those cells add no opportunities or known pairs.",
            "Source is the proposal stratum. Before and after use the structural screen "
            "only on pages with cell review. Stage2 covers all pages. These are overlapping "
            "subsets and do not estimate the effect of attribute review.",
        ],
        training_approved=False,
        reuse_approved=False,
    )
