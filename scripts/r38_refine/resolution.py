"""Private source reconciliation. Every result is ineligible for training and text reuse.

First and second readings come from the same model. "matched_proposal" expresses
agreement, never independent verification. "historical_entry" proves a positive entered
occurrence on the cited interval only, never its field, region, row, type or neighbours.
Intervals use untrimmed native Unicode [start,end). Indexes are zero-based throughout.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise

from scripts.r38_supervision.reader_schema import CARGO_ROLES, REPEATABLE
from scripts.r38_supervision.store import check, encode, sha

from . import resolution_evidence as evidence

_DERIVED = {"counter", "status", "notice"}
_STATIONERY = {"fixed", "issuer"}
_FIELDS = ("semantic_role", "region_kind", "orientation")


def _compare(first, second, read):
    if first is None or (read and second is None):
        return "unresolved"
    if not read:
        return "candidate"
    return "matched_proposal" if first == second else "disputed"


def _joint(states):
    for status in ("disputed", "unresolved", "candidate", "matched_proposal"):
        if status in states:
            return status
    raise ValueError("No target state")


def _sections(p, d):
    initial = p["regions"]
    revised = {r["id"]: r for r in d["regions"]} if d else {}
    slots = p["masks"]["regions"]
    overflow = len(initial) > len(slots)
    check(
        len(slots) == 52
        and (not overflow or all(m == "unresolved" for m in slots))
        and all(m in ("proposed", "unresolved") for m in slots[: len(initial)])
        and all(m == "unused" for m in slots[len(initial) :]),
        "Invalid canonical region masks",
    )
    result = {}
    for n, r in enumerate(initial):
        rid = r["id"]
        b = revised.get(rid)
        fields = {k: _compare(r[k], b[k] if b else None, d is not None) for k in _FIELDS}
        reasons = {f"{k}:{v}" for k, v in fields.items() if v in ("unresolved", "disputed")}

        def peers(cell, group):
            return [
                x["id"]
                for x in group
                if x["id"] != cell["id"]
                and cell["semantic_role"]
                and x["semantic_role"] == cell["semantic_role"]
            ]

        before = peers(r, initial)
        after = peers(b, revised.values()) if b else []
        if before and r["semantic_role"] not in REPEATABLE:
            reasons.add("first_duplicate_singleton")
        if after and b["semantic_role"] not in REPEATABLE:
            reasons.add("second_duplicate_singleton")
        if b and b["instance"] != "primary":
            reasons.add("instance:" + b["instance"])
        if overflow:
            reasons.add("region_slots_exceeded")
        elif slots[n] == "unresolved":
            reasons.add("unresolved_canonical_slot")
        result[rid] = dict(
            region_id=rid,
            canonical_slot=None if overflow else n,
            canonical_mask="unresolved" if overflow else slots[n],
            first={k: r[k] for k in _FIELDS},
            second={k: b[k] for k in (*_FIELDS, "instance", "peer")} if b else None,
            fields=fields,
            first_same_role=before,
            second_same_role=after,
            reasons=reasons,
        )
    # A peer's interpretation constrains its proposed primary as well.
    for r in revised.values():
        if r["peer"] is not None:
            result[r["peer"]]["reasons"].add("peer:" + r["instance"])
    return result


def _span_state(a, b, read):
    """Distinguish a finer second taxonomy from an actual fixed/variable conflict."""
    if (
        a is None
        or a["kind"] == "unresolved"
        or (read and (b is None or b["kind"] == "unresolved"))
    ):
        return "unresolved"
    if not read:
        return "candidate" if a["mask"] == "proposed" else "unresolved"
    if a["kind"] == b["kind"]:
        if a["mask"] == "unresolved":
            return "unresolved"
        if (a["start"], a["end"]) != (b["start"], b["end"]):
            return "candidate"
        return "matched_proposal"
    if (a["kind"] == "fixed" and b["kind"] == "issuer") or (
        a["kind"] == "entry" and b["kind"] in _DERIVED
    ):
        return "candidate" if a["mask"] == "proposed" else "unresolved"
    return "disputed"


def _interval(i, lo, hi, text, first, second, read, proof_ids, sections):
    def cover(pieces):
        return next((s for s in pieces if s["start"] <= lo < hi <= s["end"]), None)

    a, b = cover(first), cover(second)
    check(a is not None and (not read or b is not None), "Unclaimed native interval")
    kinds = {a["kind"]}
    rids = {a["region_id"]}
    if b:
        kinds.add(b["kind"])
        rids.add(b["region_id"])
    reasons = set()
    comparison = _span_state(a, b, read)
    position = _compare(a["region_id"], b["region_id"] if b else None, read)
    if a["mask"] == "unresolved":
        reasons.add("initial_ownership_mask")
    if comparison in ("disputed", "unresolved"):
        reasons.add("ownership:" + comparison)
    if position == "disputed":
        reasons.add("moved_region")
    if b and (a["start"], a["end"]) != (b["start"], b["end"]):
        reasons.add("different_boundaries")
    for kind in kinds & _DERIVED:
        reasons.add("variable:" + kind)
    if "issuer" in kinds:
        reasons.add("issuer_specific")
    if kinds & _STATIONERY:
        roles = {
            s["semantic_role"]
            for rid in rids
            for s in (sections[rid]["first"], sections[rid]["second"])
            if s
        }
        if "page_number" in roles and any(c.isdigit() for c in text[lo:hi]):
            reasons.add("fixed_numeric_counter")
        if roles & CARGO_ROLES:
            reasons.add("fixed_cargo")
        if kinds & _DERIVED:
            reasons.add("fixed_vs_variable")
    if proof_ids and kinds - {"entry"}:
        reasons.add(
            "historical_entry_not_confirmed_by_both" if read else "historical_entry_unconfirmed"
        )
    for rid in rids:
        sections[rid]["reasons"].update(reasons)
    return dict(
        native_idx=i,
        start=lo,
        end=hi,
        first=a,
        second=b,
        proof_indices=proof_ids,
        ownership_status=comparison,
        placement_status=position,
        status="historical_entry" if proof_ids else _joint((comparison, position)),
        reasons=sorted(reasons),
    )


def _spans(lines, first, d, proofs, sections):
    second = {r["native_idx"]: r["spans"] for r in d["ownership"]} if d else {}
    anchors = defaultdict(list)
    for n, s in enumerate(proofs):
        anchors[s["native_idx"]].append((n, s))
    result = []
    for i, line in lines.items():
        a, b = first[i], second.get(i, [])
        bounds = {s[k] for s in a + b + [s for _, s in anchors[i]] for k in ("start", "end")}
        for lo, hi in pairwise(sorted(bounds)):
            # An uncovered separator is not content or a negative training example.
            if not line["text"][lo:hi].strip():
                continue
            ids = [j for j, s in anchors[i] if s["start"] <= lo < hi <= s["end"]]
            result.append(_interval(i, lo, hi, line["text"], a, b, d is not None, ids, sections))
    check(
        {n for s in result for n in s["proof_indices"]} == set(range(len(proofs))),
        "Unrepresented positive occurrence",
    )
    return result


def _finalize(sections):
    for s in sections.values():
        reasons = s["reasons"]
        state = _joint(s["fields"].values())
        if state != "disputed" and reasons:
            state = "unresolved"
        s["status"] = state
        s["reasons"] = sorted(reasons)
        s["unresolved"] = state in ("disputed", "unresolved")


def _key(span):
    return span["native_idx"], span["start"], span["end"]


def _record_claims(records, unknown):
    """Preserve each row's ordered extent and the individually abstained references."""
    result = {}
    for label, items in (("record", records), ("abstention", unknown)):
        for i, item in enumerate(items):
            record = label == "record"
            refs = item["spans"] if record else [item]
            key = tuple(map(_key, refs))
            check(key not in result, "Duplicate record extent")
            result[key] = dict(
                source=label,
                index=i,
                record_type=item["record_type"] if record else None,
                continuation=item["continuation"] if record else None,
                mask=item.get("mask") if record else "unresolved",
            )
    return result


def _records(records, unknown, d, spans, sections):
    """Exact ordered matches and every overlapping alternative, without greedy assignment."""
    claims = [
        _record_claims(records, unknown),
        _record_claims(d["cargo"], d["unresolved_cargo"]) if d else {},
    ]
    keys = list(dict.fromkeys([k for group in claims for k in group]))
    by_line = defaultdict(list)
    for j, s in enumerate(spans):
        by_line[s["native_idx"]].append(j)
    members = []
    index = defaultdict(set)
    for n, key in enumerate(keys):
        refs = [
            j
            for i, a, b in key
            for j in by_line[i]
            if a <= spans[j]["start"] < spans[j]["end"] <= b
        ]
        check(
            {spans[j]["native_idx"] for j in refs} == {i for i, _, _ in key}
            and len(refs) >= len(key),
            "Unbound record extent",
        )
        members.append(refs)
        for j in refs:
            index[j].add(n)
    out = []
    for n, key in enumerate(keys):
        a, b = (source.get(key) for source in claims)
        alternatives = sorted({alt for j in members[n] for alt in index[j] if alt != n})
        reasons = set()
        if alternatives:
            reasons.add("overlapping_alternatives")
        if any(c and c["source"] == "abstention" for c in (a, b)):
            reasons.add("record_abstention")
        if a and a["mask"] == "unresolved":
            reasons.add("canonical_record_mask")
        if any(c and c["continuation"] not in (None, "none") for c in (a, b)):
            reasons.add("missing_continuation_endpoint")
        if any(c and c["continuation"] is None for c in (a, b)):
            reasons.add("unknown_direction")
        atoms = [spans[j] for j in members[n]]
        if any(
            s["ownership_status"] in ("disputed", "unresolved")
            or s["placement_status"] == "disputed"
            for s in atoms
        ):
            reasons.add("entry_disagreement")
        if any(
            sections[s[k]["region_id"]]["unresolved"]
            for s in atoms
            for k in ("first", "second")
            if s[k]
        ):
            reasons.add("unresolved_section")
        if "record_abstention" in reasons:
            membership = "unresolved"
        elif a and b:
            membership = "matched_proposal"
        elif alternatives:
            membership = (
                "disputed"
                if any(
                    any(source.get(keys[j], {}).get("source") == "record" for source in claims)
                    for j in alternatives
                )
                else "unresolved"
            )
        else:
            membership = "candidate"

        direction, kind = (
            _compare((a or b)[field], b[field] if b else None, bool(a and b))
            for field in ("continuation", "record_type")
        )
        if direction == "disputed":
            reasons.add("disputed_continuation")
        if kind == "disputed":
            reasons.add("disputed_record_type")
        state = _joint((membership, direction, kind))
        if state != "disputed" and reasons:
            state = "unresolved"
        out.append(
            dict(
                first=a,
                second=b,
                spans=[dict(native_idx=i, start=x, end=y) for i, x, y in key],
                span_indices=members[n],
                overlapping_records=alternatives,
                membership_status=membership,
                continuation_status=direction,
                type_status=kind,
                status=state,
                reasons=sorted(reasons),
            )
        )
    return out


def analyze(page, proposal, review, proofs):
    """Compare a sealed page proposal with an optional recheck.replay result and Controls.spans.

    Source metadata and indices address all evidence. No customer text or response prose
    is copied. The review hash covers all attempts. The output is review-only, including
    for the separately annotated known-form and sparse cohorts.
    """
    p = proposal
    arm, lines = evidence.source(page, p, proofs)
    first, records, unknown = evidence.first_read(p, lines)
    d = evidence.second_read(page, p, review, proofs, arm, lines)
    sections = _sections(p, d)
    spans = _spans(lines, first, d, proofs, sections)
    _finalize(sections)
    groups = _records(records, unknown, d, spans, sections)
    role = dict(
        first=p["page_role"],
        second=d["page_role"] if d else None,
        canonical_mask=p["masks"]["controls"]["page_role"],
        status=_compare(p["page_role"], d["page_role"] if d else None, d is not None),
    )
    check(role["canonical_mask"] in ("proposed", "unresolved"), "Invalid role mask")
    if role["canonical_mask"] == "unresolved" and role["status"] != "disputed":
        role["status"] = "unresolved"
    reasons = set()
    if d is None:
        reasons.add("no_second_read" if review is None else "second_read_failed")
    if role["status"] in ("unresolved", "disputed"):
        reasons.add("page_role:" + role["status"])
    if arm != "development":
        reasons.add("restricted_arm:" + arm)
    refs = dict(
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        logical_index=page["page_index"],
        arm=arm,
        split=page["split"],
        split_group_id=p["split_binding"]["split_group_id"],
        isolation_group_id=p["split_binding"]["isolation_group_id"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        proposal_sha256=p["proposal_sha256"],
        review_sha256=sha(encode(review)) if review else None,
        call_id=review["call_id"] if review else None,
        proof_spans=[{k: s[k] for k in ("native_idx", "start", "end")} for s in proofs],
    )
    targets = dict(regions=list(sections.values()), spans=spans, records=groups)
    counts = {}
    for k, items in targets.items():
        counts[k] = dict(Counter(item["status"] for item in items))
        reasons.update(reason for item in items for reason in item["reasons"])
    return dict(
        refs=refs,
        page_role=role,
        **targets,
        counts=counts,
        review_reasons=sorted(reasons),
        training_approved=False,
        reuse_approved=False,
    )
