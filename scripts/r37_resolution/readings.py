"""Bind separate reader judgments to the immutable original and native OCR line order."""

from __future__ import annotations

from collections import defaultdict

from scripts.r37_rebuild.local import ROOT
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import address, key_index, unique_sources
from scripts.r37_rebuild.verify import require
from scripts.r37_recovery.release import PDF_QUEUES
from scripts.r37_recovery.review import reason_code

INPUT = ROOT / "resolution_readings"
SCOPES = {"unresolved", "blank_form_review", "transport_scope", "linked_rider"}
POSITIVE = {"distinct", "related"}
OUTCOMES = POSITIVE | {"same", "unsuitable", "unclear"}


def panel(source, medium):
    q = source["queue"]
    if q in {"image_review", "observation_hold"} or (q == "identity_hold" and medium == "image"):
        return "image"
    if q == "identity_hold" and source["first_queue"] in {
        "retain_for_refinement",
        "compare_identity",
    }:
        return "overlap"
    if q in {"identity_hold", "reference_or_repeat_hold"}:
        return "repeat"
    if q in {"provenance_hold", "authenticity_hold"}:
        return "origin"
    require(q in PDF_QUEUES | {"test_network_hold"}, "Unrouted proposed face")
    return None


def witness(row, text, fields):
    require(
        set(row) == {"sha256", "page_index", "lines", "reason"} | fields,
        "Unexpected reading schema",
    )
    reason_code(row["reason"])
    key = address(row)
    require(type(key[1]) is int and key in text, "Unknown OCR address")
    ids = row["lines"]
    require(
        isinstance(ids, list)
        and all(type(j) is int and 0 <= j < len(text[key]) and text[key][j].strip() for j in ids)
        and len(ids) == len(set(ids)),
        "Invalid OCR line evidence",
    )


def validate(records, expected, originals, text):
    indexed = key_index(records)
    require(list(indexed) == sorted(expected), "Wrong or unsorted review panel")
    for (s, _), r in indexed.items():
        witness(r, text, {"decision", "peers"})
        d = r["decision"]
        p = r["peers"]
        require(
            d in OUTCOMES
            and isinstance(p, list)
            and all(t in originals and t != s for t in p)
            and len(set(p)) == len(p),
            "Invalid decision or peer",
        )
        require(d not in {"same", "related"} or p, "Missing comparison")
        require(d not in POSITIVE or r["lines"], "Missing positive evidence")
    return indexed


def paired(blocks, sources, originals, text):
    panels = defaultdict(set)
    for k in blocks:
        s = k[0]
        name = panel(sources[s], originals[s]["format"])
        if name:
            panels[name].add(k)
    output = {}
    for name, expected in panels.items():
        a, b = [
            validate(rows(INPUT / f"{name}_{letter}.jsonl"), expected, originals, text)
            for letter in "ab"
        ]
        for k in sorted(expected):
            output[k] = dict(panel=name, readings=[a[k], b[k]])
    return output


def scope(sources, text):
    expected = {
        s
        for s, v in sources.items()
        if v["queue"] in SCOPES
        or (
            v["queue"] == "test_or_specimen"
            and any("specimen" in r["reason"] for r in v["readings"])
        )
    }
    notes = unique_sources(rows(INPUT / "scope.jsonl"))
    require(expected == notes.keys(), "Missing or unexpected scope decision")
    for s, r in notes.items():
        witness(r, text, {"scope"})
        q = sources[s]["queue"]
        action = r["scope"]
        allowed = {
            "unresolved": {
                "mode_hold",
                "test_hold",
                "quality_hold",
                "partial_face",
                "unlinked_rider",
            },
            "test_or_specimen": {"form_only", "test_hold"},
            "transport_scope": {"mode_hold", "non_bill"},
            "blank_form_review": {"form_only"},
            "linked_rider": {"linked_rider"},
        }
        require(action in allowed[q], "Incompatible source disposition")
        if action == "partial_face":
            require(
                sources[s]["codes"] == "?"
                and r["lines"]
                and {z["codes"] for z in sources[s]["readings"]} == {"A", "F"},
                "Unverified partial face",
            )
    return notes


def historical(manifest, review, flags, text):
    notes = unique_sources(rows(INPUT / "historical.jsonl"))
    require(
        manifest.keys() == review.keys() and flags.keys() <= review.keys(),
        "Historical membership drift",
    )
    checks = {s for s, r in flags.items() if r["status"] == "check_page_selection_or_mode"}
    # A standalone TEST in the goods field is manually distinguished from
    # product names, inspection clauses and recognition errors.
    marked = {
        s
        for s, r in review.items()
        if r["test_language"] and not r["sandbox_review_sources"] and "TEST" in text[s, 0]
    }
    require(checks | marked == notes.keys(), "Historical controls do not match review")
    for s, r in sorted(review.items()):
        m = manifest[s]
        require(
            m["split"] == r["split"] and r["split"] in {"train", "val"}, "Changed historical split"
        )
        tasks = [
            name
            for name in (
                "parser_holds",
                "wrong_ocr_joins",
                "changed_pixels",
                "cover_repeat_signals",
                "sandbox_review_sources",
            )
            if r[name]
        ]
        if s in flags:
            tasks.append(flags[s]["status"])
        note = notes.get(s)
        if note:
            witness(note, text, set())
            if s in marked:
                require(
                    note["reason"] == "test_as_goods_and_transfer_log"
                    and note["page_index"] == 0
                    and [text[s, 0][j] for j in note["lines"]] == ["TEST"],
                    "Invalid historical test warning",
                )
            else:
                require(
                    note["reason"]
                    in {
                        "notice_before_face",
                        "schedule_sequence_no_party_face",
                        "rider_sequence_no_party_face",
                        "mode_unresolved",
                    },
                    "Unknown historical scope",
                )
            tasks.append(note["reason"])
        yield dict(
            **r,
            label_source=m["label_source"],
            family_group_id=m["family_group_id"],
            tasks=tasks,
            review_note=note,
            scope_review=flags.get(s),
        )
