"""Publish reversible face candidates and separate structural and review queues."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from scripts.r37_rebuild.local import ROOT, lines
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import digest, unique_sources
from scripts.r37_rebuild.verify import require
from scripts.r37_recovery import review
from scripts.r37_recovery.retrieval import INTAKE_SHA, READINGS, WORK, intake

OUT = ROOT / "recovery"
MAIN = "face_refinement"
PRIOR = "prior_refinement"
PHOTO = "image_review"
FORM = "blank_form_review"
ORDERS = "separate_order_bills"
PDF_QUEUES = frozenset({MAIN, PRIOR, ORDERS})


def split_blocks(codes):
    """Start a new block at every face, including copies. Don't guess past a gap.

    This is a conservative reading view. Unattached originals remain in the
    source ledger. L has sequence value, but never supplies shipment content.
    """
    starts = [i for i, ch in enumerate(codes) if ch == "F"]
    blocks = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(codes)
        members = [start]
        for j in range(start + 1, end):
            if codes[j] not in "RL":
                break
            members.append(j)
        blocks.append(
            dict(
                face=start,
                indices=members,
                roles="".join(codes[j] for j in members),
                copy_faces=[j for j in range(start + 1, end) if codes[j] == "C"],
            )
        )
    return blocks


def order_panel(context):
    group = {
        s
        for s, pair in context.items()
        if {r["reason"] for r in pair} == {"shared_order_reference", "order_reference"}
    }
    decisions = defaultdict(list)
    for letter in "ab":
        rd = review.validate_records(rows(READINGS / f"orders_{letter}.jsonl"), group, {"decision"})
        for s, r in rd.items():
            require(r["decision"] in {"different", "same", "unclear"}, "Unrecognized order check")
            decisions[s].append(r)
    return dict(decisions)


def rejoin(screen, pages):
    """Cross-file links are separate objects. Never change a source's page count."""
    expected = {
        (s, 0)
        for s, v in screen.items()
        if v["panel"] == "missed" and v["codes"] == "U" and pages[s, 0]["role"] == "R"
    }
    items = defaultdict(list)
    for letter in "ab":
        seen = set()
        for row in rows(READINGS / f"orphan_{letter}.jsonl"):
            require(set(row) == {"page", "candidate", "reason"}, "Invalid orphan reading")
            k = tuple(row["page"])
            require(k in expected - seen, "Unknown or repeated orphan")
            seen.add(k)
            review.reason_code(row["reason"])
            other = row["candidate"]
            if other is not None:
                s, i = other
                require(
                    s != k[0]
                    and (s, i) in pages
                    and screen[s]["codes"]
                    and screen[s]["codes"][i] == "F",
                    "Invalid parent",
                )
            items[k].append(row)
        require(seen == expected, "Incomplete orphan panel")
    out = []
    for k, (a, b) in sorted(items.items()):
        parent = a["candidate"] if a["candidate"] == b["candidate"] else None
        out.append(dict(page=k, parent=parent, readings=[a, b], training_approved=False))
    return out


def alerts(pairs, context, orders):
    flags = defaultdict(set)
    for row in pairs:
        if row["relation"] != "different":
            for k in ("left", "right"):
                flags[row[k][0]].add("similarity_review_" + row["relation"])
    for s, reads in context.items():
        distinct = s in orders and all(v["decision"] == "different" for v in orders[s])
        if distinct:
            flags[s].add("distinct_order_siblings")
        for r in reads:
            if r["decision"] == "incidental" or distinct:
                continue
            flags[s].add("span_review_" + r["decision"])
            if r["peer"]:
                flags[r["peer"]].add("linked_from_span_review")
    return flags


def routing(r, reviewed, compared, risks):
    codes = reviewed["codes"]
    if r["disposition"] == "format_hold":
        return "format_hold"
    if "transport_scope" in risks:
        return "transport_scope"
    if codes is None:
        return "other_or_terms"
    if "sandbox_link" in risks:
        return "test_network_hold"
    if "linked_rider" in risks:
        return "linked_rider"
    if "T" in codes:
        return FORM
    if "F" not in codes:
        if "?" in codes or "U" in codes:
            return "unresolved"
        if "B" in codes:
            return "test_or_specimen"
        return "other_or_terms"
    if "B" in codes or "authenticity_alert" in risks:
        return "authenticity_hold"
    if not compared:
        return "reference_or_repeat_hold"
    if any(w.startswith(("similarity_review_", "span_review_")) for w in risks) or risks & {
        "linked_from_span_review",
        "initial_span_concern",
        "direct_rider_overlap",
        "same_source_face_repeat",
    }:
        return "identity_hold"
    if r["cohort"] == "dummy" or r["historical_queue"] == "quarantine":
        return "provenance_hold"
    if risks & {"empty_observation", "unresolved_display", "no_identity_span"}:
        return "observation_hold"
    if r["format"] == "image":
        return PHOTO
    if "distinct_order_siblings" in risks:
        return ORDERS
    return PRIOR if r["disposition"] == review.FIRST else MAIN


def assemble(
    sources, pages, physical, views, exact, pairs, compared, context, orders, notes, paired
):
    flags = alerts(pairs, context, orders)
    ledger = []
    for s, r in sorted(sources.items()):
        v = views[s]
        codes = v["codes"]
        scope = codes or ""
        risks = set(flags[s])
        if s in notes:
            risks.add(notes[s]["reason"])
            if "page_index" in notes[s]:
                risks.add("transport_scope")
        if s in paired:
            risks.add(paired[s])
        if any(
            z["reason"] in {"populated_placeholder_id", "placeholder_tax_id", "draft_default_date"}
            for z in v["readings"]
        ):
            risks.add("authenticity_alert")
        if any(pages[s, i].get("sandbox_review_sources") for i in range(r["pages"])):
            risks.add("sandbox_link")
        if "F" in scope and s not in compared:
            risks.add("whole_source_identity_hold")
        if s in compared and not compared[s]["tested_spans"]:
            risks.add("no_identity_span")
        if "?" in scope or "U" in scope:
            risks.add("scope_conflict")
        if v["panel"] == "identity" and any(z["reason"] != "incidental" for z in v["readings"]):
            risks.add("initial_span_concern")
        if "possible_test_or_masking" in r["risks"]:
            risks.add("authenticity_alert")
        if "ocr_test_language" in r["risks"]:
            cleared = {"legitimate_test_word", "ocr_artifact", "ocr_false_positive"}
            if not v["readings"] or not all(z["reason"] in cleared for z in v["readings"]):
                risks.add("authenticity_alert")
        blocks = split_blocks(scope)
        face_pixels = set()
        for i, role in enumerate(scope):
            page = pages[s, i]
            if role in "FR" and not page["ocr_nonblank"]:
                risks.add("empty_observation")
            if role in "FR" and "different_display_raster" in page["risks"]:
                # These panels examined the actual OCR input separately. Keep
                # any difference visible and disallow mixed-frame projections.
                risks.add(
                    "check_display_frame" if v["panel"] == "exception" else "unresolved_display"
                )
            if role == "F":
                pixel = physical[s, i]["pixel_sha256"]
                if pixel in face_pixels:
                    risks.add("same_source_face_repeat")
                face_pixels.add(pixel)
            if role == "R" and exact.get((s, i)):
                risks.add("direct_rider_overlap")
        queue = routing(r, v, s in compared, risks)
        ledger.append(
            dict(
                sha256=s,
                source=r["source"],
                pool=r["pool"],
                cohort=r["cohort"],
                first_queue=r["disposition"],
                historical_queue=r["historical_queue"],
                scaled=r["scaled"],
                page_count=r["pages"],
                prior_roles=r["roles"],
                prior_risks=r["risks"],
                **v,
                risks=sorted(risks),
                queue=queue,
                context=context.get(s, []),
                order_checks=orders.get(s, []),
                blocks=blocks,
                training_approved=False,
                complete_document_verified=False,
            )
        )
    return ledger


def bindings(s, i, pages, physical):
    page = pages[s, i]
    return dict(
        sha256=s,
        page_index=i,
        ocr_path=page["ocr_page_path"],
        ocr_sha256=page["ocr_page_sha256"],
        raster_sha256=physical[s, i]["raster_sha256"],
        pixel_sha256=page["ocr_pixels"],
        risks=page["risks"],
    )


def evidence(ledger, pages, physical, exact):
    for row in ledger:
        s = row["sha256"]
        for i in range(row["page_count"]):
            yield dict(
                **bindings(s, i, pages, physical),
                role=row["codes"][i] if row["codes"] else None,
                original_role=row["prior_roles"][i],
                external_exact=exact.get((s, i), []),
                queue=row["queue"],
                training_approved=False,
            )


def project(ledger, pages, physical):
    for row in ledger:
        s = row["sha256"]
        for b in row["blocks"]:
            yield dict(
                sha256=s,
                page_index=b["face"],
                source=row["source"],
                pool=row["pool"],
                first_queue=row["first_queue"],
                queue=row["queue"],
                roles=b["roles"],
                indices=b["indices"],
                copy_faces=b["copy_faces"],
                members=[bindings(s, i, pages, physical) for i in b["indices"]],
                risks=row["risks"],
                training_approved=False,
                complete_document_verified=False,
            )


def build(sources, pages, physical, signals):
    views = review.screen(sources)
    exact = review.supporting_links()
    comparisons = review.load_retrieval(pages)
    pairs = review.pair_readings(review.pair_keys(sources, pages, exact, comparisons))
    compared = review.context_panel(sources, views, pages, exact, signals)
    context = review.context_readings(sources, compared)
    orders = order_panel(context)
    links = rejoin(views, pages)
    paired = {}
    for link in links:
        if link["parent"]:
            child = link["page"][0]
            parent = link["parent"][0]
            require(child not in paired and parent not in paired, "Ambiguous cross-file assignment")
            paired[child] = "linked_rider"
            paired[parent] = "parent_of_separate_rider"
    mixed = rows(READINGS / "transport_scope.jsonl")
    require(
        all(
            (r["sha256"], r["page_index"]) in pages
            and sources[r["sha256"]]["disposition"] == "other_document"
            for r in mixed
        ),
        "Unknown transport case",
    )
    notes = unique_sources(rows(READINGS / "limitations.jsonl") + mixed)
    require(notes.keys() <= sources.keys(), "Unrecognized scope warning")
    for item in notes.values():
        review.reason_code(item["reason"])
    ledger = assemble(
        sources, pages, physical, views, exact, pairs, compared, context, orders, notes, paired
    )
    return dict(
        sources=ledger,
        pages=list(evidence(ledger, pages, physical, exact)),
        blocks=list(project(ledger, pages, physical)),
        context=list(compared.values()),
        pairs=pairs,
        orphan_links=links,
        baseline_flags=review.controls(),
    )


def validate(artifacts, sources, pages, physical):
    ledger = unique_sources(artifacts["sources"])
    require(ledger.keys() == sources.keys(), "Incomplete recovery")
    pmap = review.key_index(artifacts["pages"])
    require(pmap.keys() == pages.keys(), "Page coverage drift")
    existing = {v["pixel_sha256"] for k, v in physical.items() if k not in pages}
    used = set()
    ids = set()
    for s, r in ledger.items():
        require(
            r["page_count"] == sources[s]["pages"]
            and r["source"] == sources[s]["source"]
            and r["first_queue"] == sources[s]["disposition"]
            and r["blocks"] == split_blocks(r["codes"] or "")
            and not r["training_approved"]
            and not r["complete_document_verified"],
            "Incorrect source binding",
        )
        for i in range(r["page_count"]):
            member = pmap[s, i]
            require(
                member["role"] == (r["codes"][i] if r["codes"] else None)
                and member["queue"] == r["queue"]
                and not member["training_approved"]
                and all(
                    member[field] == value
                    for field, value in bindings(s, i, pages, physical).items()
                ),
                "Incorrect page binding",
            )
            if member["role"] == "F":
                ids.add((s, i))
    blocks = review.key_index(artifacts["blocks"])
    require(blocks.keys() == ids, "Missing or extra bill starts")
    assignments = set()
    for (s, i), item in blocks.items():
        q = item["queue"]
        seq = item["indices"]
        require(
            q == ledger[s]["queue"]
            and item["source"] == ledger[s]["source"]
            and {
                "face": i,
                "indices": seq,
                "roles": item["roles"],
                "copy_faces": item["copy_faces"],
            }
            in ledger[s]["blocks"]
            and seq
            and seq == list(range(i, i + len(seq)))
            and item["roles"] == "".join(ledger[s]["codes"][j] for j in seq)
            and item["roles"][0] == "F"
            and set(item["roles"][1:]) <= {"L", "R"}
            and item["members"] == [bindings(s, j, pages, physical) for j in seq]
            and not item["training_approved"]
            and not item["complete_document_verified"],
            "Invalid bill boundary or observation",
        )
        for j in seq:
            require((s, j) not in assignments, "Double attachment")
            assignments.add((s, j))
        if q in PDF_QUEUES or q == PHOTO:
            for j in seq:
                if ledger[s]["codes"][j] == "L":
                    continue
                k = (s, j)
                h = physical[k]["pixel_sha256"]
                require(
                    h not in existing
                    and h not in used
                    and not pmap[k]["external_exact"]
                    and pages[k]["ocr_nonblank"] > 0,
                    "Repeated or unobservable candidate material",
                )
                used.add(h)
            require(
                sources[s]["cohort"] != "dummy"
                and not pages[s, 0].get("sandbox_review_sources")
                and not sources[s]["hold_reason"],
                "Ineligible primary source",
            )
    for link in artifacts["orphan_links"]:
        if link["parent"]:
            page, parent = tuple(link["page"]), tuple(link["parent"])
            require(
                page not in assignments
                and parent in ids
                and page[0] != parent[0]
                and ledger[page[0]]["queue"] == "linked_rider"
                and all(tuple(r["candidate"]) == parent for r in link["readings"]),
                "Unverified or double-bound rider",
            )
            assignments.add(page)
    return len(used)


def pins():
    paths = [
        WORK / "summary.json",
        Path("scripts/index_r37_intake.py"),
        *sorted(READINGS.glob("*.jsonl")),
        *[Path("scripts/r37_recovery") / n for n in ("retrieval.py", "review.py", "release.py")],
    ]
    return {str(p): digest(p) for p in paths}


def publish():
    os.umask(0o077)
    before = pins()
    sources, pages, physical, signals = intake()
    artifacts = build(sources, pages, physical, signals)
    unique = validate(artifacts, sources, pages, physical)
    require(before == pins(), "Inputs changed during build")
    files = {}

    def write(name, items):
        path = OUT / (name + ".jsonl")
        atomic_publish_bytes(path, lines(items))
        files[path.relative_to(OUT).as_posix()] = digest(path)

    for name, items in artifacts.items():
        write(name, items)
    counts = Counter(r["queue"] for r in artifacts["sources"])
    write("refinement_blocks", (r for r in artifacts["blocks"] if r["queue"] in PDF_QUEUES))
    write("blank_pages", (r for r in artifacts["pages"] if r["role"] == "T" and r["queue"] == FORM))
    for name in sorted(counts):
        write("queues/" + name, (r for r in artifacts["sources"] if r["queue"] == name))
    metadata = dict(
        status="private_review_only",
        intake_sha256=INTAKE_SHA,
        inputs=before,
        files=files,
        sources=counts,
        blocks=Counter(r["queue"] for r in artifacts["blocks"]),
        distinct_face_and_rider_pixels=unique,
        training_approved=0,
    )
    atomic_publish_json(OUT / "summary.json", metadata)
    print(counts, metadata["blocks"], unique)


if __name__ == "__main__":
    publish()
