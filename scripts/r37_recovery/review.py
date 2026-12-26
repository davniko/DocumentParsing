"""Validate the independently recorded readings against the frozen review panels."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.index_r37_intake import common_spans
from scripts.r37_rebuild.local import ROOT, verified
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import RELEASE, address, digest, key_index, unique_sources
from scripts.r37_rebuild.verify import require
from scripts.r37_recovery import retrieval
from scripts.r37_recovery.retrieval import INTAKE_SHA, READINGS, WORK

FIRST = "retain_for_refinement"
PANELS = {
    "bundle": {"resolve_bundle"},
    "identity": {"compare_identity"},
    "exception": {
        "verify_observation",
        "verify_authenticity",
        "resolve_image_lineage",
        "resolve_history",
    },
    "missed": {
        "resolve_page_type",
        "possible_form_only",
        "check_rider_or_missing_face",
        "known_face_review_remainder",
    },
}
CONTEXT = {
    "prior": {FIRST},
    "identity": PANELS["identity"],
    "bundle": PANELS["bundle"],
    "exception": PANELS["exception"] | {"resolve_page_type"},
}
DECISIONS = {"incidental", "possible_shipment", "unclear"}
EXACT = {"pixels", "ocr", "embedded", "span_set"}
CONTROL_TYPES = {
    "truck_waybill": "road",
    "truck_consignment_note": "road",
    "domestic_road_bill": "road",
    "air_waybill": "air",
    "shipping_instruction": "shipping_instruction",
    "delivery_order": "delivery_order",
    "booking_amendment": "booking",
    "forwarder_certificate_of_receipt": "receipt",
    "customs_document": "customs",
    "notice_before_usable_face": "notice",
    "rider_only": "rider",
    "cargo_schedule_check_if_cover_missing": "cargo_schedule",
    "ambiguous_truck_or_ferry": "uncertain",
}
OFF_TARGET = {
    "air",
    "road",
    "shipping_instruction",
    "delivery_order",
    "booking",
    "receipt",
    "customs",
}


def reason_code(v):
    require(
        isinstance(v, str) and v.isascii() and v.islower() and v.replace("_", "").isalnum(),
        "Invalid reason code",
    )


def validate_records(records, expected, fields):
    indexed = unique_sources(records)
    require(list(indexed) == sorted(expected), "Missing, extra or unordered source reading")
    for record in records:
        require(set(record) == fields | {"sha256", "reason"}, "Invalid review schema")
        reason_code(record["reason"])
    return indexed


def checked_codes(record, count, identity):
    codes = record["codes"]
    require(
        isinstance(codes, str) and len(codes) == count and set(codes) <= set("FCRDLABTU"),
        "Invalid page codes",
    )
    if identity:
        require(record["reason"] in DECISIONS, "Unrecognized identity review")
    return codes


def agreed(a, b):
    return "".join(x if x == y else "?" for x, y in zip(a, b, strict=True))


def screen(sources):
    results = {}
    for panel, queues in PANELS.items():
        expected = {s for s, r in sources.items() if r["disposition"] in queues}
        readers = [
            validate_records(rows(READINGS / f"{panel}_{letter}.jsonl"), expected, {"codes"})
            for letter in "ab"
        ]
        for s in sorted(expected):
            require(s not in results, "Overlapping visual panels")
            a, b = [checked_codes(r[s], sources[s]["pages"], panel == "identity") for r in readers]
            results[s] = dict(
                codes=agreed(a, b),
                panel=panel,
                readings=[dict(codes=r[s]["codes"], reason=r[s]["reason"]) for r in readers],
            )
    for s, r in sources.items():
        if r["disposition"] == FIRST:
            require(
                r["face_pages"] == [0] and set(r["roles"]) <= {"F", "R", "L"}, "Unknown prior role"
            )
            results[s] = dict(codes="".join(r["roles"]), panel="prior", readings=[])
        elif r["disposition"] in retrieval.NEGATIVE_QUEUES:
            results[s] = dict(codes=None, panel="negative", readings=[])
    require(results.keys() == sources.keys(), "Unaccounted source queue")
    return results


def peers(edges):
    return {
        k: sorted(
            {(s, j) for e in vals if e["basis"] in EXACT for s, j in e["matches"] if s != k[0]}
        )
        for k, vals in edges.items()
    }


def load_retrieval(pages):
    meta = json.loads((WORK / "summary.json").read_bytes())
    require(
        meta["intake_sha256"] == INTAKE_SHA
        and meta["code_sha256"] == digest(Path(retrieval.__file__)),
        "Changed comparison code or inputs",
    )
    require(
        set(meta["files"]) == {"neighbors.jsonl", "negative_checks.jsonl", "air_title.jsonl"}
        and all(digest(WORK / name) == h for name, h in meta["files"].items()),
        "Changed retrieval panel",
    )
    comparisons = key_index(rows(WORK / "neighbors.jsonl"))
    require(comparisons.keys() == pages.keys(), "Comparison coverage")
    return comparisons


def pair_keys(sources, pages, exact, comparisons):
    # The panel uses first-pass roles and excludes exact alerts already in the graph.
    return sorted(
        {
            tuple(sorted((k, tuple(hit["other"]))))
            for k, r in pages.items()
            if r["role"] in {"F", "unresolved"}
            and sources[k[0]]["disposition"] != "known_face_review_remainder"
            and not exact.get(k)
            for hit in comparisons[k]["high_overlap"]
        }
    )


def pair_readings(keys):
    output = []
    readers = [rows(READINGS / f"pairs{suffix}.jsonl") for suffix in ("", "_b")]
    for (left, right), a, b in zip(keys, *readers, strict=True):
        labels = []
        for r in (a, b):
            require(
                set(r) == {"left", "right", "relation", "reason"}
                and (tuple(r["left"]), tuple(r["right"])) == (left, right),
                "Pair substitution",
            )
            reason_code(r["reason"])
            require(
                r["relation"] in {"same", "related", "different", "unclear"},
                "Invalid pair decision",
            )
            labels.append(r["relation"])
        relation = labels[0] if labels[0] == labels[1] else "unclear"
        output.append(dict(left=left, right=right, relation=relation, readings=[a, b]))
    return output


def context_panel(sources, screening, pages, exact, signals):
    selected = []
    for s, item in screening.items():
        codes = item["codes"]
        if not codes or "F" not in codes or pages[s, 0].get("sandbox_review_sources"):
            continue
        if any(exact.get((s, i)) for i, ch in enumerate(codes) if ch in "FC"):
            continue
        selected.append(
            dict(sha256=s, face_pages=positions(codes, "F"), rider_pages=positions(codes, "R"))
        )
    return unique_sources(common_spans(sorted(selected, key=lambda r: r["sha256"]), signals))


def positions(codes, ch):
    return [i for i, c in enumerate(codes) if c == ch]


def context_readings(sources, compared):
    review = {}
    for panel, queues in CONTEXT.items():
        expected = {
            s
            for s, r in compared.items()
            if r["collisions"] and sources[s]["disposition"] in queues
        }
        readers = [
            validate_records(
                rows(READINGS / f"overlap_{panel}_{letter}.jsonl"), expected, {"decision", "peer"}
            )
            for letter in "ab"
        ]
        for s in sorted(expected):
            choices = []
            peers = {other for edge in compared[s]["collisions"] for other, i in edge["peers"]}
            for reader in readers:
                rec = reader[s]
                require(
                    rec["decision"] in DECISIONS and (rec["peer"] is None or rec["peer"] in peers),
                    "Unbound span evidence",
                )
                choices.append(rec)
            review[s] = choices
    require(
        review.keys() == {s for s, r in compared.items() if r["collisions"]},
        "Incomplete cross-source context",
    )
    return review


def controls():
    baseline = ROOT / "baseline"
    meta = json.loads((baseline / "summary.json").read_bytes())
    refs = unique_sources(
        map(
            json.loads,
            verified(baseline / "manifest.jsonl", meta["checksums"]["manifest.jsonl"]).splitlines(),
        )
    )
    first = rows(READINGS / "controls_a.jsonl")
    keys = {r["sha256"] for r in first}
    require(keys <= refs.keys(), "Control outside baseline")
    a, b = [
        validate_records(records, keys, set())
        for records in [first, rows(READINGS / "controls_b.jsonl")]
    ]
    flags = []
    for s in sorted(keys):
        x, y = CONTROL_TYPES[a[s]["reason"]], b[s]["reason"]
        require(
            y in set(CONTROL_TYPES.values()) | {"sea_bill", "other"}, "Unknown control decision"
        )
        flags.append(
            dict(
                sha256=s,
                page_index=0,
                split=refs[s]["split"],
                historical_label=refs[s]["label_source"],
                readings=[a[s]["reason"], y],
                status="off_target_cover"
                if x == y and x in OFF_TARGET
                else "check_page_selection_or_mode",
                training_approved=False,
            )
        )
    return flags


def supporting_links():
    edges = {address(r): r["edges"] for r in rows(RELEASE / "page_links.jsonl")}
    return peers(edges)
