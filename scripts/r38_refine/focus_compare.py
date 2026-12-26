"""Private, read-only reconciliation of targeted crops with an authenticated page audit.

Inputs are the complete aligned bill page, audit measurement, sealed proposal,
focused.replay result and dispatch job. Transport receipts and audit shards must be
verified by the caller. Indices into spans, records and proof_spans refer to the audit.
A candidate is an option for a reviewer. No output sets a training or reuse permission.
Agreement across correlated readers never outweighs a conflicting observation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, pairwise

from scripts.r38_supervision import projection
from scripts.r38_supervision.reader_schema import REPEATABLE, TABLE_ROLES
from scripts.r38_supervision.store import PARENT, address, check

from . import focus

_COARSE = {"issuer": "fixed", "notice": "entry", "status": "entry", "counter": "entry"}
_RELATIONS = {"distinct", "fragment", "repeat"}
_TABLES = {v: k for k, v in projection._TABLES.items()}


def _bind(page, m, p, result, job):
    visible = focus._bound(page, p, job)
    s = m["semantic"]
    refs = s["refs"]
    check(
        address(m) == address(refs) == address(job) == address(p["split_binding"])
        and m["logical_index"] == refs["logical_index"] == p["page_index"]
        and m["pdf_id"] == p["pdf_id"]
        and m["stage_status"] == p["stage_status"] != "reader_failed"
        and m["annotation_lane"] == refs["arm"] == job["arm"]
        and refs["native_record_sha256"] == job["native"]
        and m["proposal_sha256"] == refs["proposal_sha256"] == p["proposal_sha256"]
        and all(
            refs[k] == p["split_binding"][k]
            for k in ("split", "split_group_id", "isolation_group_id")
        )
        and m["training_approved"]
        is m["variation"]["training_approved"]
        is s["training_approved"]
        is s["reuse_approved"]
        is False,
        "Unbound or restricted audit measurement",
    )
    attempts = []
    current = result
    last = result["binding"]
    while current is not None:
        b = current["binding"]
        check(
            len(attempts) < 2
            and b["task"] == "focus_review"
            and b["selection"] == PARENT
            and all(
                b[k] == job[k]
                for k in (
                    "sha256",
                    "page_index",
                    "raster",
                    "proposal_sha256",
                    "review_sha256",
                    "job_sha256",
                )
            )
            and b["pair_sha256"]
            == (p["sequence_check"]["evidence_sha256"] if "sequence_check" in p else None)
            and all(b[k] == last[k] for k in ("through", "extraction_sha256", "membership"))
            and current["job_sha256"] == job["job_sha256"]
            and current["training_approved"] is current["reuse_approved"] is False
            and bool(current["errors"]) == (current["decisions"] is None)
            and 0 < b["through"] < current["call_id"]
            and current["status"] != "pending"
            and (current["status"] == "answered" or current["errors"])
            and (
                not attempts
                or (
                    current["errors"]
                    and current["status"] == "answered"
                    and current["call_id"] < attempts[0]["call_id"]
                )
            ),
            "Detached focused response",
        )
        attempts.append(
            dict(
                attempt=b["attempt"],
                request_sha256=b["request_sha256"],
                **{
                    k: current[k]
                    for k in ("call_id", "response_sha256", "status", "errors", "review_reasons")
                },
            )
        )
        current = current["previous_attempt"]
    attempts.reverse()
    check(
        [a["attempt"] for a in attempts] == list(range(1, len(attempts) + 1)),
        "Missing focused attempt",
    )
    # Dispatch keys always identify raw receipts. A deduplicated abstention
    # changes the comparison's digest without changing the paid call.
    raw_review = refs["review_sha256"]
    receipt = m.get("comparison_derivation")
    if receipt is not None:
        raw_review = receipt["original_review_sha256"]
        ids = set(receipt["lines"])
        abstained = {
            a["native_idx"]
            for a in s["spans"]
            if a["second"] and a["second"]["kind"] == "unresolved"
        }
        check(
            receipt["reason"] == "same_whole_line_abstained_twice"
            and receipt["training_approved"] is False
            and ids
            and len(ids) == len(receipt["lines"])
            and ids <= abstained
            and refs["call_id"] is not None
            and refs["review_sha256"]
            and raw_review
            and raw_review != refs["review_sha256"],
            "Detached abstention derivation",
        )
    changed = job["review_sha256"] != raw_review
    check(
        not changed or (refs["call_id"] is not None and refs["call_id"] > last["through"]),
        "Detached dispatch review",
    )
    d = result["decisions"]
    if d is not None:
        check(
            [r["id"] for r in d["regions"]] == job["region_ids"]
            and [r["native_idx"] for r in d["lines"]] == job["line_ids"]
            and all(
                q["region_id"] is None or q["region_id"] in visible
                for r in d["lines"]
                for q in r["spans"]
            ),
            "Missing, hidden or unrequested focused answers",
        )
    return dict(
        **refs,
        job_sha256=job["job_sha256"],
        authority_sha256=job["authority_sha256"],
        dispatch_review_sha256=job["review_sha256"],
        original_review_sha256=raw_review,
        comparison_derivation=receipt,
        later_cell_review=changed,
        through=last["through"],
        extraction_sha256=last["extraction_sha256"],
        membership=last["membership"],
    ), attempts


def _field(first, second, third, *, has_second, missing, coarse=False):
    """Report each comparison independently. No majority vote, including on a tie."""

    def compare(value, earlier):
        if missing:
            return missing
        if value in (None, "unresolved") or third in (None, "unresolved"):
            return "abstained"
        if third == value:
            return "same"
        if coarse and earlier and _COARSE.get(third) == value:
            return "finer"
        return "different"

    a = compare(first, True)
    b = compare(second, False) if has_second else "no_second"
    if missing:
        status = missing
    elif "different" in (a, b):
        status = "disputed"
    elif "abstained" in (a, b):
        status = "abstained"
    elif a == "finer":
        status = "refinement"
    else:
        status = "compatible"
    return dict(
        status=status,
        vs_first=a,
        vs_second=b,
        candidate=third if status in {"compatible", "refinement"} else None,
    )


def _atoms(raw, previous, pieces, counters):
    """Split at exact measurement, crop and numeric-token boundaries. Never allocate spaces."""
    bounds = {0, len(raw)}
    for rows in ([r for _, r in previous], pieces):
        cursor = 0
        for r in rows:
            a, b = r["start"], r["end"]
            check(
                type(a) is type(b) is int
                and cursor <= a < b <= len(raw)
                and not raw[cursor:a].strip()
                and raw[a:b].strip(),
                "Overlapping or detached observation",
            )
            cursor = b
            bounds.update((a, b))
        check(not rows or not raw[cursor:].strip(), "Incomplete interval coverage")
    numbers = []
    for j, c in enumerate(counters):
        for a, b in c["numeric_spans"]:
            check(
                0 <= a < b <= len(raw) and raw[a:b].isascii() and raw[a:b].isdigit(),
                "Invalid counter evidence",
            )
            numbers.append((j, a, b))
            bounds.update((a, b))
    check(previous, "Missing measured intervals")
    prior = iter(previous)
    n, r = next(prior)
    focus_pieces = iter(pieces)
    q = next(focus_pieces, None)
    for a, b in pairwise(sorted(bounds)):
        if not raw[a:b].strip():
            continue
        while r["end"] <= a:
            n, r = next(prior)
        while q and q["end"] <= a:
            q = next(focus_pieces)
        yield a, b, n, r, q, [j for j, x, y in numbers if x <= a < b <= y]


def _span(i, a, b, n, r, q, number_ids, counters, records, proofs):
    first, second = r["first"], r["second"]
    check(
        r["proof_indices"] == [j for j, v in proofs if v["start"] <= a < b <= v["end"]]
        and bool(r["proof_indices"]) == (r["status"] == "historical_entry"),
        "Detached historical control",
    )

    def field(key):
        return _field(
            first[key],
            second[key] if second else None,
            q[key] if q else None,
            has_second=second is not None,
            missing=None if q else "focus_failed",
            coarse=key == "kind",
        )

    kind, owner = field("kind"), field("region_id")
    reasons = set(r["reasons"])
    for name, value in (("kind", kind), ("owner", owner)):
        if value["status"] in {"disputed", "abstained", "focus_failed"}:
            reasons.add(name + ":" + value["status"])
    if q is not None:
        for name, old in (("first", first), ("second", second)):
            if old and (old["start"], old["end"]) != (q["start"], q["end"]):
                reasons.add("different_boundaries:" + name)
        if q["kind"] in _COARSE:
            reasons.add("issuer_specific" if q["kind"] == "issuer" else "variable:" + q["kind"])
    if r["proof_indices"]:
        if q and q["kind"] != "entry":
            reasons.add("focus_conflicts_with_positive")
        kind.update(candidate="entry", basis="historical_entry")
    if number_ids:
        standalone = any(
            counters[j]["standalone"] and counters[j]["syntax"] == "page_label" for j in number_ids
        )
        reasons.add("standalone_counter_digits" if standalone else "ambiguous_numeric_mention")
        if standalone and q and q["kind"] in {"issuer", "fixed"}:
            reasons.add("focused_counter_digits_fixed")
    return dict(
        native_idx=i,
        start=a,
        end=b,
        span_index=n,
        record_indices=records,
        first=first,
        second=second,
        focus=q,
        proof_indices=r["proof_indices"],
        prior_status=r["status"],
        counter_indices=number_ids,
        ownership=kind,
        placement=owner,
        reasons=sorted(reasons),
        loss_mask=False,
    )


def _lines(page, m, job, d):
    semantic = m["semantic"]
    by_line = defaultdict(list)
    proofs = defaultdict(list)
    records = defaultdict(list)
    for n, r in enumerate(semantic["spans"]):
        by_line[r["native_idx"]].append((n, r))
    for j, v in enumerate(semantic["refs"]["proof_spans"]):
        proofs[v["native_idx"]].append((j, v))
    for j, r in enumerate(semantic["records"]):
        for n in r["span_indices"]:
            records[n].append(j)
    evidence = {r["native_idx"]: r for r in m["variation"]["evidence"]}
    flags = defaultdict(set)
    for f in m["variation"]["flags"]:
        flags[f["native_idx"]].add(f["reason"])
    lines, spans = [], []
    for k, i in enumerate(job["line_ids"]):
        pieces = d["lines"][k]["spans"] if d else []
        check(not d or pieces, "Empty focused answer")
        ev = evidence.get(i)
        groups, counters = (ev["peer_group_counts"], ev["counters"]) if ev else ({}, [])
        check(
            not ev
            or (
                by_line[i]
                and by_line[i][0][1]["first"]["region_id"] == ev["region_id"]
                and all(c["native_idx"] == i for c in counters)
            ),
            "Detached invariance cue",
        )
        reasons = flags[i]
        # Pixel comparisons cover a line or an overlap only. Never infer which substring changed.
        kinds = {q["kind"] for q in pieces}
        if kinds & {"fixed", "issuer"} and {"changed_print", "changed_overlap"} & groups.keys():
            reasons.add("focused_fixed_on_line_with_change")
        if (
            kinds & {"entry", "counter", "notice", "status"}
            and "repeated_caption_candidate" in groups
        ):
            reasons.add("focused_variable_on_repeated_caption_candidate")
        if len({q["region_id"] for q in pieces if q["region_id"]}) > 1:
            reasons.add("multiple_focused_owners")
        if len({q["column"] for q in pieces if type(q["column"]) is int}) > 1:
            reasons.add("fused_header")
        first = len(spans)
        raw = page["ocr_lines"][i]["text"]
        for a, b, n, r, q, ids in _atoms(raw, by_line[i], pieces, counters):
            spans.append(_span(i, a, b, n, r, q, ids, counters, records[n], proofs[i]))
        lines.append(
            dict(
                native_idx=i,
                span_indices=list(range(first, len(spans))),
                signals=job["line_signals"][str(i)],
                peer_group_counts=groups,
                counters=counters,
                reasons=sorted(reasons),
            )
        )
    return lines, spans


def _pairs(sections, fresh, touched):
    """Compare undirected peer assertions. Primary and cropped 'alone' are not synonyms."""
    pairs = set()
    for rid, s in sections.items():
        for key in ("first_same_role", "second_same_role"):
            pairs.update(tuple(sorted((rid, other))) for other in s[key])
    for a, b in combinations(fresh, 2):
        if fresh[a]["semantic_role"] and fresh[a]["semantic_role"] == fresh[b]["semantic_role"]:
            pairs.add(tuple(sorted((a, b))))
    relations = []
    for a, b in sorted(pairs):
        if not touched.intersection((a, b)):
            continue

        def links(source, key, a, b):
            return sorted(
                {
                    source[i][key]
                    for i, j in ((a, b), (b, a))
                    if source.get(i) and source[i]["peer"] == j
                }
            )

        second = {i: sections[i]["second"] for i in (a, b)}
        old = links(second, "instance", a, b)
        new = links(fresh, "relation", a, b)
        claims = [fresh[i]["relation"] for i in (a, b) if i in fresh]
        duplicates = []
        roles = []
        for name, cells in (
            ("first", [sections[a]["first"], sections[b]["first"]]),
            ("second", list(second.values())),
            ("focus", [fresh.get(a), fresh.get(b)]),
        ):
            x, y = (c["semantic_role"] if c else None for c in cells)
            if x and x == y:
                roles.append(x)
                if x not in REPEATABLE:
                    duplicates.append(name)
        reasons = set()
        if duplicates:
            reasons.add("singleton_collision")
        if len(claims) < 2:
            status = "outside_pair_scope"
        elif len(set(old + new)) > 1 or ((new or old) and "alone" in claims):
            status = "disputed"
        elif "unresolved" in claims or any(fresh[i]["semantic_role"] is None for i in (a, b)):
            status = "abstained"
        elif any(c in ("compound", "artifact") for c in claims):
            status = "physical_scope_review"
        elif fresh[a]["semantic_role"] != fresh[b]["semantic_role"]:
            status = "different_roles"
        elif len(set(roles)) > 1:
            status = "different_role_basis"
        elif new:
            status = "compatible" if old else "focus_only"
        else:
            status = "no_explicit_pair"
        if status != "compatible":
            reasons.add("relation:" + status)
        relations.append(
            dict(
                region_ids=[a, b],
                second=old,
                focus=new,
                singleton_collisions=duplicates,
                status=status,
                candidate=new[0] if status == "compatible" else None,
                reasons=sorted(reasons),
                loss_mask=False,
            )
        )
    return relations


def _regions(semantic, spans, job, d):
    sections = {s["region_id"]: s for s in semantic["regions"]}
    fresh = (
        {r["id"]: {k: r[k] for k in ("semantic_role", "relation", "peer")} for r in d["regions"]}
        if d
        else {}
    )
    incident = defaultdict(list)
    for n, r in enumerate(spans):
        for rid in {
            r[k]["region_id"] for k in ("first", "second", "focus") if r[k] and r[k]["region_id"]
        }:
            incident[rid].append(n)
    touched = incident.keys() | set(job["region_ids"])
    pairs = _pairs(sections, fresh, touched)
    links = defaultdict(list)
    for n, r in enumerate(pairs):
        for rid in r["region_ids"]:
            links[rid].append(n)
    result = []
    for rid in sorted(touched | links.keys()):
        s = sections[rid]
        q = fresh.get(rid)
        b = s["second"]
        field = _field(
            s["first"]["semantic_role"],
            b["semantic_role"] if b else None,
            q["semantic_role"] if q else None,
            has_second=b is not None,
            missing=None
            if q
            else ("focus_failed" if rid in job["region_ids"] else "not_requested"),
        )
        reasons = set(s["reasons"])
        if field["status"] in {"disputed", "focus_failed", "abstained"}:
            reasons.add("focused_role:" + field["status"])
        if q and q["relation"] != "alone":
            reasons.add("focused_instance:" + q["relation"])
        if q and b:
            physical = {"compound", "artifact"}
            if (q["relation"] in physical or b["instance"] in physical) and (
                q["relation"] != b["instance"]
            ):
                reasons.add("physical_scope_disagreement")
            if (
                q["relation"] in _RELATIONS
                and b["instance"] in _RELATIONS
                and (q["peer"] != b["peer"])
            ):
                reasons.add("different_peer")
        result.append(
            dict(
                region_id=rid,
                first=s["first"],
                second=b,
                focus=q,
                semantic_role=field,
                span_indices=incident[rid],
                relation_indices=links[rid],
                canonical_slot=s["canonical_slot"],
                canonical_mask=s["canonical_mask"],
                prior_status=s["status"],
                reasons=sorted(reasons),
                loss_mask=False,
            )
        )
    return result, pairs


def _headers(p, spans):
    """One header observation per compared atom. Do not invent track geometry.

    A change at k also affects the next left divider. Later ordinals need separate
    realignment if a label was inserted/removed. Stacking is preserved as a group.
    """
    cells = {r["id"]: r for r in p["regions"]}
    claims = {
        i: (r["id"], k, group)
        for r in cells.values()
        for k, group in enumerate(r["table_column_headers"])
        for i in group
    }
    result = []
    for n, s in enumerate(spans):
        q = s["focus"]
        i = s["native_idx"]
        first = s["first"]["region_id"]
        old = cells[first]
        new = cells[q["region_id"]] if q and q["region_id"] else None
        column = q["column"] if q else None
        if not (
            i in claims
            or old["semantic_role"] in TABLE_ROLES
            or (new and new["semantic_role"] in TABLE_ROLES)
            or type(column) is int
        ):
            continue
        reasons = set()
        existing = claims.get(i)
        original = None
        if existing:
            rid, k, group = existing
            check(rid == first, "Detached original column")
            table = _TABLES[old["semantic_role"]]
            masks = p["masks"][table]
            check(len(masks) == 7, "Invalid column capacity")
            original = dict(
                region_id=rid,
                column=k,
                stack=group,
                table=table,
                resolved=old["table_columns_resolved"],
                affected_masks=[
                    dict(slot=j, mask=masks[j])
                    for j in (k, k + 1)
                    if j < len(masks) and masks[j] != "unused"
                ],
            )
            if not original["resolved"] or k >= len(masks) or masks[k] != "proposed":
                reasons.add("unresolved_original_track")
        if not q:
            status = "focus_failed"
        elif column is None or new is None:
            status = "abstained"
        elif column == "none":
            status = "removed" if existing else "no_header_claim"
        elif q["kind"] not in ("fixed", "issuer"):
            status = "nonfixed_header"
        elif column >= 7:
            status = "column_capacity"
        elif new["semantic_role"] not in TABLE_ROLES:
            status = "outside_proposed_table"
        elif first != q["region_id"]:
            status = "moved"
        elif not existing:
            status = "added"
        elif column != original["column"]:
            status = "renumbered"
        else:
            status = "compatible"
        if status not in {"compatible", "no_header_claim"}:
            reasons.add("header:" + status)
        result.append(
            dict(
                span_index=n,
                first=original,
                focus=dict(region_id=q["region_id"], column=column) if q else None,
                status=status,
                candidate=column if status == "compatible" else None,
                reasons=sorted(reasons),
                loss_mask=False,
            )
        )
    return result


def analyze(page, measured, proposal, result, job):
    """Compare only requested targets and incident evidence. Preserve failed reads.

    Top-level span_index in each header and span_indices in each line or region
    index the output spans. Each output span's span_index indexes the original
    measurement. counter_indices refer to that line's counters. A field candidate
    does not settle any other field, original mask, role scope or boundary.
    """
    refs, attempts = _bind(page, measured, proposal, result, job)
    d = result["decisions"]
    lines, spans = _lines(page, measured, job, d)
    regions, pairs = _regions(measured["semantic"], spans, job, d)
    headers = _headers(proposal, spans)
    counts = Counter(
        attempts=len(attempts),
        failed_attempts=sum(bool(a["errors"]) for a in attempts),
        failed=int(d is None),
        requested_lines=len(lines),
        requested_regions=len(job["region_ids"]),
        atoms=len(spans),
        positive_atoms=sum(bool(s["proof_indices"]) for s in spans),
    )
    reasons = set(result["review_reasons"])
    if d is None:
        reasons.add("focus_failed")
    if refs["later_cell_review"]:
        reasons.add("cell_review_updated_after_dispatch")
    for group in (lines, spans, regions, pairs, headers):
        for row in group:
            reasons.update(row["reasons"])
    for name in ("ownership", "placement"):
        counts.update(name + "_" + s[name]["status"] for s in spans)
    counts.update(
        "role_" + s["semantic_role"]["status"]
        for s in regions
        if s["region_id"] in job["region_ids"]
    )
    counts.update("pair_" + s["status"] for s in pairs)
    counts.update("header_atom_" + s["status"] for s in headers)
    return dict(
        refs=refs,
        attempts=attempts,
        lines=lines,
        spans=spans,
        regions=regions,
        relations=pairs,
        headers=headers,
        counts=dict(counts),
        review_reasons=sorted(reasons),
        training_approved=False,
        reuse_approved=False,
        loss_mask=False,
    )
