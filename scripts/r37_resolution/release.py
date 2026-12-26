"""Reconcile the archived R37 queues. Run without options to dry-run before publication."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from scripts.r37_rebuild.local import REVIEW, ROOT, lines, verified
from scripts.r37_rebuild.pages import rows
from scripts.r37_rebuild.triage import RELEASE, address, digest, key_index, unique_sources
from scripts.r37_rebuild.verify import require
from scripts.r37_recovery.release import OUT as OLD
from scripts.r37_recovery.release import PDF_QUEUES, split_blocks
from scripts.r37_recovery.retrieval import load_text
from scripts.r37_resolution import decisions as d
from scripts.r37_resolution import readings as rd
from scripts.r37_resolution import reference as ref

OUT = ROOT / "resolution"
UPRIGHT = ROOT / "resolution_upright"
REFERENCE = "99b88f976865321a54df7bf6cba12dcc6a5bdb4fb714c08091c154c37c0c7c1e"
ROTATED = "489560091c1a275f6a8d89a537c07556199ac1d9ddcbc997e1b132ead2051f48"
READINGS = "50429f67d4af8b0479ec9096fd5f5b8292c426b6d2adac70b10f695d1402f451"


def supplement(pages, paired):
    data = key_index(map(json.loads, verified(UPRIGHT / "manifest.jsonl", ROTATED).splitlines()))
    notes = key_index(rows(rd.INPUT / "upright.jsonl"))
    require(notes.keys() == data.keys(), "Missing corrected reading")
    for k, r in data.items():
        page = pages[k]
        blob = json.loads(verified(r["path"], r["page_sha256"]))
        require(
            address(blob) == k
            and r["input_raster_sha256"] == page["raster_sha256"]
            and r["parent_page_sha256"] == page["ocr_sha256"]
            and r["raster_sha256"] == digest(Path(r["raster_path"])) == blob["raster_sha256"]
            and r["pipeline_fingerprint"] == blob["pipeline_fingerprint"],
            "Mismatched upright frame",
        )
        lines = blob["result"]["lines"]
        require(
            [v["index"] for v in lines] == list(range(len(lines))), "Unexpected corrected OCR order"
        )
        rd.witness(notes[k], {k: [v["text"] for v in lines]}, set())
        votes = {z["decision"] for z in paired[k]["readings"]}
        require(
            paired[k]["panel"] == "image"
            and notes[k]["lines"]
            and "distinct" in votes
            and votes <= {"distinct", "unsuitable"},
            "Unresolved image identity",
        )
        r["review"] = notes[k]
    return data


def reference_links(physical, signals, pages):
    records = key_index(map(json.loads, verified(ref.FILE, REFERENCE).splitlines()))
    require(
        records.keys() == physical.keys() - signals.keys(), "Secondary reference coverage drift"
    )
    links = defaultdict(set)
    for k, r in records.items():
        for hit in r["matches"]:
            for a in hit["addresses"]:
                require(
                    tuple(a) in pages and hit["token"] in signals[tuple(a)]["fragments"],
                    "Unknown embedded link",
                )
                links[tuple(a)].add(k)
    return links


def baseline(text, flags):
    f = ROOT / "baseline"
    receipt = json.loads((f / "summary.json").read_bytes())
    original = verified(f / "manifest.jsonl", receipt["checksums"]["manifest.jsonl"])
    manifest = unique_sources(map(json.loads, original.splitlines()))
    review = unique_sources(rows(RELEASE / "baseline_review.jsonl"))
    return list(rd.historical(manifest, review, flags, text))


def verify_block(k, row, source, pages):
    s, i = k
    require(
        row["source"] == source["source"]
        and row["queue"] == source["queue"]
        and source["codes"][i] == "F"
        and not row["training_approved"]
        and not row["complete_document_verified"],
        "Face binding mismatch",
    )
    for j, item in zip(row["indices"], row["members"], strict=True):
        page = pages[s, j]
        require(
            all(page[name] == value for name, value in item.items()) and address(item) == (s, j),
            "Changed observation",
        )


def build():
    originals, obs, physical, signals = ref.inventory()
    sources = unique_sources(rows(OLD / "sources.jsonl"))
    pages = key_index(rows(OLD / "pages.jsonl"))
    blocks = key_index(rows(OLD / "blocks.jsonl"))
    require(
        pages.keys() == obs.keys()
        and sources.keys() == {s for s, v in originals.items() if v["cohort"] in REVIEW},
        "Source or observation overlap",
    )
    pairs = rows(OLD / "pairs.jsonl")
    orphans = rows(OLD / "orphan_links.jsonl")
    flags = unique_sources(rows(OLD / "baseline_flags.jsonl"))
    text = load_text(obs, signals)
    history = baseline(text, flags)
    special = rd.scope(sources, text)
    paired = rd.paired(blocks, sources, originals, text)
    extra = supplement(pages, paired)
    rels = rows(rd.INPUT / "relationships.jsonl")
    groups = d.adjudications(rels, sources, paired, flags)
    tails = d.legal_sheets(sources)
    components = list(d.peer_groups(paired, orphans, pairs, originals))
    related = {s: g["group_id"] for g in components for s in g["members"]}
    restricted = {g["group_id"] for g in components if g["restricted_peers"]}
    for r in history:
        r["comparison_group"] = related.get(r["sha256"])
    hidden = reference_links(physical, signals, pages)
    ledger = []
    records = []
    previous = key_index(rows(OLD / "refinement_blocks.jsonl"))
    for s, src in sorted(sources.items()):
        require(src["source"] == originals[s]["path"], "Original path substitution")
        note = special.get(s)
        codes = tails[s]["codes"] if s in tails else src["codes"]
        partial = note is not None and note["scope"] == "partial_face"
        if partial:
            codes = "F"
        decisions = []
        for block in split_blocks(codes or ""):
            k = (s, block["face"])
            pair = paired.get(k)
            if partial:
                scope = "partial_face"
            else:
                verify_block(k, blocks[k], src, pages)
                scope = d.disposition(src, pair, groups.get(s))
            if k in extra:
                require(scope in {"image", "quality_hold"}, "Unexpected upright resolution")
                scope = "image"
            if scope == "previous":
                require(
                    previous[k] == blocks[k] and src["queue"] in PDF_QUEUES,
                    "Changed prior selection",
                )
            if scope in d.CANDIDATES:
                require(
                    "sandbox_link" not in src["risks"] and "B" not in codes, "Prohibited source"
                )
            members = [pages[s, j] for j in block["indices"]]
            links = sorted({p for m in members for p in hidden.get(address(m), ())})
            if scope in d.CANDIDATES:
                require(
                    not links and all(obs[address(m)]["ocr_nonblank"] for m in members),
                    "Unresolved secondary reference or empty OCR",
                )
            records.append(
                dict(
                    sha256=s,
                    page_index=k[1],
                    source=src["source"],
                    pool=src["pool"],
                    medium=originals[s]["format"],
                    cohort=src["cohort"],
                    scaled=src["scaled"],
                    first_queue=src["first_queue"],
                    previous_queue=src["queue"],
                    scope=scope,
                    roles=block["roles"],
                    indices=block["indices"],
                    copy_faces=block["copy_faces"],
                    members=members,
                    prior_risks=src["prior_risks"],
                    risks=src["risks"],
                    review=pair,
                    special=note,
                    legal_review=tails.get(s),
                    comparison_group=related.get(s),
                    restricted_group_alert=related.get(s) in restricted,
                    adjudication=groups.get(s),
                    supplemental_reference_links=links,
                    upright=extra.get(k),
                    complete_document_verified=False,
                    training_approved=False,
                )
            )
            decisions.append(dict(page_index=k[1], scope=scope))
        ledger.append(
            dict(
                sha256=s,
                source=src["source"],
                previous_queue=src["queue"],
                faces=decisions,
                scope_review=note,
                legal_review=tails.get(s),
                comparison_group=related.get(s),
                training_approved=False,
            )
        )
    resolved = key_index(records)
    require(
        resolved.keys()
        == blocks.keys() | {address(r) for r in special.values() if r["scope"] == "partial_face"}
        and {k for k, r in resolved.items() if r["scope"] == "previous"} == previous.keys(),
        "Lost or invented face",
    )
    selected = [r for r in records if r["scope"] in d.CANDIDATES]
    used = d.check_members(selected, pages, physical, groups)
    refs = {r["pixel_sha256"] for k, r in physical.items() if k not in pages}
    for r in orphans:
        if r["parent"]:
            child = tuple(r["page"])
            parent = tuple(r["parent"])
            p = pages[child]
            require(
                special[child[0]]["scope"] == "linked_rider"
                and resolved[parent]["scope"] == "image"
                and not p["external_exact"]
                and p["pixel_sha256"] not in used
                and p["pixel_sha256"] not in refs
                and p["pixel_sha256"] == physical[child]["pixel_sha256"]
                and obs[child]["ocr_nonblank"]
                and not hidden.get(child)
                and all(v["candidate"] == r["parent"] for v in r["readings"]),
                "Rider conflict",
            )
            used.add(p["pixel_sha256"])
    forms = [
        dict(page=pages[address(r)], review=r, training_approved=False)
        for r in special.values()
        if r["scope"] == "form_only"
    ]
    return dict(
        sources=ledger,
        faces=records,
        refinement=selected,
        history=history,
        groups=components,
        forms=forms,
        riders=orphans,
    )


def counts(tables):
    selected = tables["refinement"]
    sources = {r["sha256"] for r in selected}
    restricted = {r["group_id"] for r in tables["groups"] if r["restricted_peers"]}
    return dict(
        recovery_sha256=ref.RECOVERY_SHA,
        training_approved=0,
        source_files=len(tables["sources"]),
        decisions=dict(Counter(r["scope"] for r in tables["faces"])),
        selected_sources=len(sources),
        selected_starts=len(selected),
        selected_pages=dict(Counter(c for r in selected for c in r["roles"])),
        protected_group_alerts=sum(r["comparison_group"] in restricted for r in selected),
        media=dict(Counter(r["medium"] for r in selected)),
        historical=dict(Counter(r["split"] for r in tables["history"])),
        historical_alerts=dict(Counter(r["split"] for r in tables["history"] if r["tasks"])),
        unfilled_forms=len(tables["forms"]),
        linked_riders=sum(bool(r["parent"]) for r in tables["riders"]),
    )


def pins():
    readings = sorted(rd.INPUT.glob("*.jsonl"))
    evidence = lines([(p.name, digest(p)) for p in readings])
    require(
        hashlib.sha256(evidence).hexdigest() == READINGS, "Review panel or adjudications changed"
    )
    paths = [
        *readings,
        Path("scripts/r37_upright.py"),
        ref.FILE,
        UPRIGHT / "manifest.jsonl",
        UPRIGHT / "pipeline.json",
        *sorted(Path("scripts/r37_resolution").glob("*.py")),
    ]
    return {str(p): digest(p) for p in paths}


def run(mode):
    before = pins()
    tables = build()
    require(before == pins(), "Evidence changed during resolution")
    meta = dict(**counts(tables), inputs=before, files={})
    if mode != "dry":
        for name, data in tables.items():
            dest = OUT / f"{name}.jsonl"
            buf = lines(data)
            if mode == "publish":
                atomic_publish_bytes(dest, buf)
            require(dest.read_bytes() == buf, "Release did not replay")
            meta["files"][dest.name] = digest(dest)
        summary = OUT / "summary.json"
        if mode == "publish":
            atomic_publish_json(summary, meta)
        require(json.loads(summary.read_bytes()) == meta, "Changed release receipt")
    print(json.dumps(counts(tables), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry", "publish", "verify"), nargs="?", default="dry")
    run(parser.parse_args().mode)
