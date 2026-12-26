"""A4 span evidence for partial layout targets. Never exports text for reuse.

The first reading only distinguishes entry from fixed, mixed and unresolved.
It cannot by itself separate a changing page counter from fixed words, or
an issuer's details from generic captions. The layout observation can be
supported at lower granularity than an anonymized string or a Clerk label.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise

from scripts.r38_supervision.store import address, check

from . import verified_style

_STATIONERY = {"fixed", "issuer"}
_DERIVED = {"counter", "status", "notice"}


def _state(span, focus, positive, ordinal, flags, numeric):
    first = span["first"]
    proposal = first["kind"]
    other = span["second"]
    previous = other["kind"] if other else None
    local = focus["focus"] if focus else None
    kinds = [a["kind"] for a in (first, other, local) if a is not None]
    placement = all(a["region_id"] == first["region_id"] for a in (first, other, local) if a)
    reasons = set()
    if not placement:
        reasons.add("disputed_cell")
    if focus and not local:
        reasons.add("unusable_cropped_evidence")
    if first["mask"] != "proposed" or "unresolved" in kinds:
        reasons.add("unresolved_reader")
    if previous and local and local["kind"] != previous:
        reasons.add("disagreeing_fine_classes")
    if "ocr_disagreement_on_identical_ink" in flags:
        reasons.add("unreliable_transcription")
    if positive and ordinal:
        return "unresolved", "contradiction", False, ["historical_and_ordinal_collision"]
    # This does not resolve an assignment to an entity or a cell.
    if positive:
        if set(kinds) != {"entry"}:
            reasons.add("entry_contradiction")
        return "entry", "historical_entry", placement and not reasons, sorted(reasons)
    if ordinal:
        if proposal in _STATIONERY or any(k != "counter" for k in kinds[1:]):
            reasons.add("ordinal_in_other_class")
        return (
            "counter",
            "changing_ordinal",
            placement and "unresolved_reader" not in reasons,
            sorted(reasons),
        )
    fine = previous or (local["kind"] if local else None)
    if fine in _STATIONERY:
        if proposal != "fixed":
            reasons.add("fixed_entry_disagreement")
        if "static_on_changed_print" in flags or "conflicting_caption_evidence" in flags:
            reasons.add("stationery_varies")
        if numeric or "fixed_numeric_counter" in span["reasons"]:
            reasons.add("possible_counter")
    elif fine in _DERIVED:
        # A first-pass literal classification of a dynamic notice or number
        # can conflict with its packet semantics. Do not copy it either way.
        if proposal != "entry" and not (other and local and local["kind"] == previous):
            reasons.add("dynamic_unconfirmed")
    elif fine == "entry":
        if proposal != "entry" or "clerk_on_repeated_caption_candidate" in flags:
            reasons.add("entered_stationery_disagreement")
    else:
        reasons.add("no_fine_class")
    if reasons:
        return "unresolved", "review", False, sorted(reasons)
    return fine, "reread" if previous else "crop", True, []


def _index(rows, field="native_idx"):
    index = defaultdict(list)
    for n, r in enumerate(rows):
        index[r[field]].append((n, r))
    return index


def _cover(rows, a, b):
    found = [(j, r) for j, r in rows if r["start"] <= a < b <= r["end"]]
    check(len(found) == 1, "Missing or overlapping span evidence")
    return found[0]


def analyze(row, p, page, stationery, styles, *, history=None):
    check(
        address(row) == address(stationery) == address(p["native_ref"])
        and row["proposal_sha256"] == p["proposal_sha256"] == styles["proposal_sha256"]
        and p["native_ref"]["record_sha256"] == stationery["native_record_sha256"]
        and p["training_approved"]
        is row["training_approved"]
        is stationery["caption_cleared"]
        is False,
        "Detached A4 evidence",
    )
    if row["semantic"] is None:
        return dict(
            spans=None,
            captions=None,
            counts={"reader_failed": 1},
            reuse_approved=False,
            training_approved=False,
        )
    first = _index(row["semantic"]["spans"])
    objections = defaultdict(set)
    if history:
        check(
            history["training_approved"] is False
            and history["proposal_sha256"] == row["proposal_sha256"]
            and history["review_sha256"] == row["semantic"]["refs"]["review_sha256"],
            "Unbound historical span objection",
        )
        for event in history["disputed_spans"]:
            i = event["native_idx"]
            a, b = event["start"], event["end"]
            check(
                i in first and 0 <= a < b <= len(page["ocr_lines"][i]["text"]),
                "Historical interval outside native line",
            )
            objections[i].add((a, b))
    refs = _index(row["semantic"]["refs"]["proof_spans"])
    witnesses = _index(stationery["facts"])
    focus = _index(row["targeted"]["spans"] if row["targeted"] else ())
    cues = _index(row["variation"]["flags"])
    variations = {r["native_idx"]: r for r in row["variation"]["evidence"]}
    all_lines = page["ocr_lines"]
    check(
        first.keys() == {line["native_idx"] for line in all_lines if line["text"].strip()}
        and (focus.keys() | witnesses.keys() | refs.keys()) <= first.keys(),
        "Missing A4 lines",
    )
    atoms = []
    by_region = defaultdict(lambda: defaultdict(list))
    incoming = defaultdict(set)
    counts = Counter()
    for i, intervals in first.items():
        raw = all_lines[i]["text"]
        flags = {v["reason"] for _, v in cues[i]}
        bounds = {0, len(raw)}
        for interval in objections.get(i, ()):
            bounds.update(interval)
        for _, s in intervals + focus[i]:
            bounds.update((s["start"], s["end"]))
        for _, s in witnesses[i]:
            bounds.update(s["span"])
        possible = []
        if i in variations:
            for c in variations[i]["counters"]:
                for a, b in c["numeric_spans"]:
                    bounds.update((a, b))
                    possible.append((a, b))
        for a, b in pairwise(sorted(bounds)):
            check(0 <= a < b <= len(raw), "A4 span outside native text")
            if not raw[a:b].strip():
                continue
            j, r = _cover(intervals, a, b)
            u, c = _cover(focus[i], a, b) if focus[i] else (None, None)
            if c:
                check(c["span_index"] == j, "Unbound focus interval")
            positive = [t for t, s in refs[i] if s["start"] <= a < b <= s["end"]]
            check(positive == r["proof_indices"], "Changed historical entry")
            physical = [v for _, v in witnesses[i] if v["span"][0] <= a < b <= v["span"][1]]
            ordinal = any(v["kind"] == "changing_ordinal" for v in physical)
            possible_number = any(lo <= a < b <= hi for lo, hi in possible)
            kind, basis, usable, reasons = _state(
                r, c, bool(positive), ordinal, flags, possible_number
            )
            if any(lo <= a < b <= hi for lo, hi in objections.get(i, ())):
                usable = False
                kind, basis = "unresolved", "review"
                reasons = sorted({*reasons, "historical_cell_objection"})
            rid = r["first"]["region_id"]
            for other in (r["second"], c["focus"] if c else None):
                if other and other["region_id"] is not None and other["region_id"] != rid:
                    incoming[other["region_id"]].add(i)
            by_region[rid][i].append((a, b, kind if usable else "unresolved"))
            counts["kind_" + kind] += 1
            counts["basis_" + basis] += 1
            counts["layout_spans"] += int(usable)
            counts.update("issue_" + e for e in reasons)
            atoms.append(
                dict(
                    native_idx=i,
                    start=a,
                    end=b,
                    region_id=rid,
                    semantic_index=j,
                    focus_index=u,
                    proof_indices=positive,
                    witnesses=[v["witness"] for v in physical],
                    kind=kind,
                    basis=basis,
                    layout_supported=usable,
                    reasons=reasons,
                )
            )
    captions = []
    for r in p["regions"]:
        key = r["id"]
        result = verified_style.caption(styles, key, by_region[key])
        if key in incoming:
            # A disputed move changes both memberships. A previously valid
            # median/count in the receiver no longer describes the whole cell.
            result.update(
                caption_h_norm=None,
                n_static_lines_bucket=None,
                source=None,
                height_line_ids=[],
                incoming_disputes=sorted(incoming[key]),
            )
            result["masks"].update(n_static_lines_bucket=False, caption_h_norm=False)
            result["reasons"].append("disputed_incoming_assignment")
            counts["destination_masks"] += 1
        counts["caption_count"] += int(result["masks"]["n_static_lines_bucket"])
        counts["caption_height"] += int(result["masks"]["caption_h_norm"])
        if result["source"] is not None:
            counts["caption_" + result["source"]] += 1
        counts["orientation"] += int(result["masks"]["orientation"])
        captions.append(result)
    check(
        incoming.keys() <= by_region.keys() == styles["regions"].keys(),
        "Missing style or assignment",
    )
    return dict(
        spans=atoms,
        captions=captions,
        counts=dict(counts),
        reuse_approved=False,
        training_approved=False,
    )
