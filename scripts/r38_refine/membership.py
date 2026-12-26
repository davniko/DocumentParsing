"""Reconcile the pinned primary observations with split and exposure evidence.

Run python -m scripts.r38_refine.membership build|verify from project root.
The output describes what may be independently annotated. It neither approves
training, transfer evaluation or transmission, nor changes the panel available
for developing readers. Keep all tables private and out of reader prompts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

from scripts.r37_rebuild import signals
from scripts.r38_supervision import native, splits, store
from scripts.r38_supervision.store import check, read_checked

OUT = store.ROOT / "membership"
PINS = {
    "native": "9ffeaeffc4b644e798c6efa1c8eb9165342718e79adc2a0d6ac9766bf4ce5577",
    "splits": "5e315026157f3c83c6cf18afe3a590ed1c29964d2efda3149320072e35189a88",
    "review-00344": "6a9eb816406e297b89584ee34d5a692251b549eae179ee38cb4f33264b163a91",
}
SIGNALS = {
    "signals/reference.jsonl": "8f9ad7b962b120e28a2e01c2f51024a2832560210b9ab860734d77bbdd7c8e2a",
    "signals/candidates.jsonl": "0d3cd72d3e35d23d45b453f19e01d9c76efcd071a4f43f73160ceade9c6e266a",
}
RESERVES = {"acceptance_reserve", "transfer_reserve"}
LANES = {
    "development": "development",
    "boundary_review": "known_form",
    "sparse_review": "sparse_review",
}


def _modules():
    return [sys.modules[__name__], native, signals, splits, splits.faces]


def _parents():
    parents = {}
    for stage, digest in PINS.items():
        meta = json.loads(read_checked(store.ROOT / stage / "summary.json", digest))
        check(
            meta["training_approved"] is False and meta["selection_sha256"] == store.PARENT,
            "Invalid parent selection",
        )
        parents[stage] = meta
    for stage in ("native", "splits"):
        check(parents["review-00344"]["parents"][stage] == PINS[stage], "Detached prior review")
    return parents


def _boundaries(sources, historical, pairs, bills):
    """Rebuild the hard components first, then add each form signal cumulatively.

    Every original participates, even excluded files that carry an indirect
    link. A transitive match is not a direct form match or a shipment claim.
    """
    shipment = splits.shipments(sources, store.selected("groups"), historical)
    check(all(s["split_group_id"] == shipment[k] for k, s in sources.items()), "Shipment split")
    protected = {k for k, s in sources.items() if s["cohort"] in splits.BLOCKED}
    reserved = {k for k, s in sources.items() if s["disposition"] in RESERVES}
    edges = list(shipment.items())
    counts = {}
    first_hit = {}

    def measure(name):
        groups = splits.components(sources, edges)
        reached = {groups[k] for k in protected}
        hits = {k for k, v in groups.items() if v in reached}
        for k in hits:
            first_hit.setdefault(k, name)
        counts[name] = dict(
            groups=len(set(groups.values())),
            largest_group=max(Counter(groups.values()).values()),
            boundary_nonval_bills=sum(b["split"] != "val" and b["sha256"] in hits for b in bills),
        )
        return groups

    measure("shipment")
    for key in ("ledger_proxy_id", "family_group_id"):
        lookup = {s: r[key] for s, r in sources.items() if r[key] is not None}
        for members in splits.by_id(lookup).values():
            edges.extend((members[0], k) for k in members[1:])
    measure("stored_family")
    edges.extend(e["members"] for e in historical)
    measure("historical_edges")
    edges.extend((e["left"][0], e["right"][0]) for e in pairs if e["v4"])
    measure("v4_similarity")
    edges.extend((e["left"][0], e["right"][0]) for e in pairs if e["aligned_headings"])
    isolation = measure("heading_locations")
    check(all(r["isolation_group_id"] == isolation[k] for k, r in sources.items()), "Form split")
    risks = defaultdict(set)
    hard = defaultdict(set)
    for k in protected:
        risks[isolation[k]].add(sources[k]["cohort"])
        hard[shipment[k]].add(sources[k]["cohort"])
    for k in reserved:
        hard[shipment[k]].add(sources[k]["disposition"])
    for k, r in sources.items():
        check(r["isolation_boundaries"] == sorted(risks[isolation[k]]), "Form boundary changed")
    return first_hit, hard, counts


def _signals(db, shards, inventory):
    """Recompute primary signatures from actual native text including recovered tails."""
    data = splits.indexed([r for f in SIGNALS for r in store.table(store.SOURCE, f, SIGNALS)])
    check(data.keys() == {k for k, r in inventory.items() if r["ocr_indexed"]}, "OCR scope")
    seen = set()
    counts = Counter(prior_indexed_pages=len(data))
    for name, digest in sorted(shards.items()):
        raw = read_checked(native.OUT / name, digest)
        offset = 0
        for line in raw.splitlines(keepends=True):
            obs = json.loads(line)
            k = obs["source_sha256"], obs["source_page_index"]
            ref = db.pages[k]
            check(
                k not in seen
                and ref["file"] == name
                and ref["record_sha256"] == store.sha(line)
                and ref["offset"] == offset
                and ref["length"] == len(line)
                and ref["raster_sha256"] == obs["raster_sha256"]
                and obs["training_approved"] is False,
                "Unbound OCR observation",
            )
            seen.add(k)
            offset += len(line)
            sig = signals.signature(
                {
                    "lines": [
                        dict(index=r["native_idx"], text=r["text"], recognition_score=r["conf"])
                        for r in obs["ocr_lines"]
                    ]
                }
            )
            if k not in data:
                counts["additional_primaries"] += 1
            elif data[k]["text_sha256"] != sig["text_sha256"]:
                counts["updated_primary_text"] += 1
            data[k] = sig
    check(db.pages.keys() == seen, "Incomplete native signatures")
    counts.update(indexed_pages=len(data), missing_pages=len(inventory) - len(data))
    return data, counts


def _collisions(inventory, data, locked, primary):
    """Match every candidate to controls, validation and both reserves.

    Same discovery bounds as R37 triage.overlap_evidence. Repeated static
    numbers, tax IDs and carrier terms do not establish shipment identity.
    Preserve the isolated pairs for review, never merge on these warnings.
    """
    exact = defaultdict(set)
    spans = defaultdict(set)
    for k, r in inventory.items():
        exact["pixels", r["pixel_sha256"]].add(k)
    for k, r in data.items():
        if r["characters"] >= 100:
            exact["ocr", r["text_sha256"]].add(k)
        if len(r["fragments"]) >= 2:
            exact["span_set", tuple(sorted(r["fragments"]))].add(k)
        for digest, (n, digits, _) in r["fragments"].items():
            if n >= 8 and digits >= 4:
                spans[digest].add(k)

    warnings = defaultdict(set)
    pairs = Counter()
    candidates = {k for k in primary if k[0] not in locked}
    for (basis, _), group in exact.items():
        if any(s in locked for s, _ in group):
            for k in candidates.intersection(group):
                warnings[k].add(basis)
    for group in spans.values():
        if len({inventory[k]["pixel_sha256"] for k in group}) != 2:
            continue
        for k in candidates.intersection(group):
            for s in {z for z, _ in group if z in locked}:
                pairs[k, s] += 1
                warnings[k].add("isolated_span")
    return warnings, pairs


def _permission(row, hard_hits, conflicts):
    """Apply original-address permission before any optional form handling."""
    split, role, use, prior = (row[k] for k in ("split", "role", "use", "disposition"))
    check(row["training_approved"] is False, "Unapproved parent escalation")
    check(use in {"bill", "local", "fixed"} and split in splits.SPLITS, "Invalid page scope")
    check(role in {"F", "R", "L"} or (use == "fixed" and role == "reference"), "Unexpected role")
    check((prior == "historical_validation") == (split == "val"), "Detached validation")
    check(row["development_eligible"] is (prior == "development"), "Changed development flag")
    holds = []
    if split == "val":
        lane = "validation"
        holds.append("historical_validation")
    elif prior in RESERVES:
        lane = prior
        holds.append(prior)
    elif hard_hits or conflicts:
        lane = "shipment_review"
        if hard_hits:
            holds.append("restricted_shipment_group")
        if conflicts:
            holds.append("possible_repeated_content")
    elif use in {"fixed", "local"}:
        check(prior in {*LANES, "limited_only"}, "Invalid limited use")
        lane = "fixed" if use == "fixed" else "local_only"
        holds.append("fixed_print_only" if use == "fixed" else "visible_evidence_only")
    else:
        check(prior in LANES, "Unexpected annotation scope")
        lane = LANES[prior]
    return dict(
        annotation_lane=lane,
        annotation_eligible=lane in LANES.values(),
        limited_review_eligible=lane in {"fixed", "local_only"},
        annotation_holds=holds,
        transfer_approved=False,
        training_approved=False,
        complete_document_verified=False,
    )


def _exposure(src):
    exposure = src["r34_source_exposure"]
    if src["r34_direct"]:
        return "direct"
    if exposure is None:
        return "unknown"
    return "indirect" if any(exposure.values()) else "none_recorded"


def _page_rows(db, sources, pages, previous, first, hard, warnings, pairs):
    restricted = defaultdict(set)
    for k, matches in warnings.items():
        # A matching set of static numbers on a legal sheet stays a warning.
        # Identical artwork or full OCR text also withholds the whole component.
        if matches & {"pixels", "ocr"} or ("span_set" in matches and pages[k]["role"] != "L"):
            restricted[pages[k]["split_group_id"]].add(k)
    benchmarks = {r["isolation_group_id"] for r in sources.values() if r["benchmark24"]}
    attempted = {
        r["isolation_group_id"] for r in previous.values() if r["stage_status"] != "unrequested"
    }
    complete = {
        d["pdf_id"]: d["sequence_observed"] and all(z["artwork"] == "primary" for z in d["pages"])
        for d in db.documents
    }
    decisions = splits.indexed(store.selected("decisions"))
    hits = defaultdict(list)
    for (key, _), count in pairs.items():
        hits[key].append(count)
    result = []
    for k, r in sorted(pages.items()):
        src, ref, prev = sources[k[0]], db.pages[k], previous[k]
        check(
            r == splits.project(db.selected[k], sources)
            and r.items() <= prev.items()
            and prev["native_ref"] == ref,
            "Detached primary or review receipt",
        )
        stage = prev["stage_status"]
        check(
            stage == "unrequested"
            or (
                stage in {"needs_review", "reader_failed"}
                and r["use"] == "bill"
                and r["disposition"] == "development"
            ),
            "Unexpected prior exposure",
        )
        owner = tuple(r["owner"]) if r["owner"] is not None else None
        decision = decisions[owner] if owner is not None else None
        if decision:
            check(
                decision["complete_document_verified"] is False and decision["use"] == r["use"],
                "Selection decision changed",
            )
        else:
            check(r["use"] == "fixed" and r["role"] == "reference", "Missing owner")
        gid, iso = r["split_group_id"], r["isolation_group_id"]
        policy = _permission(r, hard[gid], restricted[gid])
        result.append(
            {
                **r,
                **policy,
                "prior_stage_status": stage,
                "pdf_id": ref["pdf_id"],
                "logical_index": ref["logical_index"],
                "raster_only": db.selected[k]["raster_only"],
                "raster_sha256": ref["raster_sha256"],
                "complete_primary_sequence": complete[ref["pdf_id"]],
                "source_basis": decision["basis"] if decision else "fixed_reference",
                "source_concerns": decision["concerns"] if decision else [],
                "prior_r34": _exposure(src),
                "benchmark24_block": iso in benchmarks,
                "prior_reader_block": iso in attempted,
                "shipment_boundaries": sorted(hard[gid]),
                "first_boundary_layer": first.get(k[0]),
                "isolation_boundaries": src["isolation_boundaries"],
                "direct_boundary_hits": src["direct_boundary_hits"],
                "family_verified": False,
                "collision_signals": sorted(warnings.get(k, ())),
                "isolated_span_counts_by_peer": sorted(hits[k]),
            }
        )
    return result


def _compile():
    parents = _parents()
    db = native.NativeIndex()
    selection = json.loads(read_checked(store.SELECTION / "summary.json", store.PARENT))
    inventory = splits.indexed(
        store.table(store.SOURCE, "intake/reference_and_candidate_pages.jsonl", selection["inputs"])
    )

    def table(name, stage="splits"):
        return store.table(store.ROOT / stage, name + ".jsonl", parents[stage]["files"])

    sources = splits.indexed(table("sources"), lambda r: r["sha256"])
    pages = splits.indexed(table("pages"))
    bills = table("bills")
    historical, pairs = table("historical_edges"), table("form_pairs")
    previous = splits.indexed(table("pages", "review-00344"))
    check(db.pages.keys() == previous.keys() == pages.keys(), "Missing or unexpected pages")
    check(
        all(
            inventory[k]["pixel_sha256"] == p["original_pixel_sha256"]
            and inventory[k]["raster_sha256"] == p["original_raster_sha256"]
            for k, p in db.selected.items()
        ),
        "Changed original artwork",
    )
    original = splits.indexed(store.selected("sources"), lambda r: r["sha256"])
    check(
        sources.keys() == original.keys()
        and all(
            all(src[f] == original[k][f] for f in ("group_id", "cohort", "origin"))
            and src["family_verified"] is False
            and src["training_approved"] is False
            for k, src in sources.items()
        ),
        "Changed source ledger",
    )
    splits.validate(sources, bills, list(pages.values()), historical, pairs)
    splits.guard_reserve_pixels(sources, inventory.values())
    first, hard, layers = _boundaries(sources, historical, pairs, bills)
    del historical, pairs
    locked = {k for k, r in sources.items() if hard[r["split_group_id"]]}
    data, ocr = _signals(db, parents["native"]["shards"], inventory)
    warnings, spans = _collisions(inventory, data, locked, pages)
    ocr["unindexed_restricted_pages"] = sum(k[0] in locked and k not in data for k in inventory)
    rows = _page_rows(db, sources, pages, previous, first, hard, warnings, spans)
    sources_out = [
        dict(
            sha256=k,
            cohort=s["cohort"],
            disposition=s["disposition"],
            split_group_id=s["split_group_id"],
            isolation_group_id=s["isolation_group_id"],
            shipment_boundaries=sorted(hard[s["split_group_id"]]),
            isolation_boundaries=s["isolation_boundaries"],
            first_boundary_layer=first.get(k),
            prior_r34=_exposure(s),
            primary_count=len(original[k]["primary"]),
            training_approved=False,
            transfer_approved=False,
        )
        for k, s in sorted(sources.items())
    ]
    counts = dict(
        original_files=len(sources),
        original_pages=len(inventory),
        primary_pages=len(rows),
        bill_starts=Counter(
            r["annotation_lane"] for r in rows if r["role"] == "F" and r["use"] == "bill"
        ),
        lane=Counter(r["annotation_lane"] for r in rows),
        annotation=Counter(r["prior_stage_status"] for r in rows if r["annotation_eligible"]),
        limited_review=Counter(r["use"] for r in rows if r["limited_review_eligible"]),
        controls=Counter(
            s["cohort"] for s in sources.values() if s["cohort"] in splits.faces.CONTROLS
        ),
        layers=layers,
        ocr=ocr,
        warning_pages=Counter(x for r in rows for x in r["collision_signals"]),
        isolated_span_pairs=len(spans),
    )
    return dict(pages=rows, sources=sources_out), counts


def build(mode):
    data, counts = _compile()
    digest = store.publish(
        mode,
        OUT,
        data,
        code=store.code(*_modules()),
        parents=PINS,
        signals=SIGNALS,
        counts=counts,
        policy="Independent annotation scope only. known_form denotes possible overlap, "
        "including indirect links. Keep existing development and comparison boundaries. "
        "Local and fixed work requires separate limited review. No training, transfer, "
        "transmission or certification. Complete primary sequences describe artwork only.",
    )
    return dict(receipt_sha256=digest, counts=counts)


def records(receipt_sha256=None):
    """Read primary permissions from a pinned receipt, replaying if no pin is supplied."""
    if receipt_sha256 is None:
        receipt_sha256 = build("verify")["receipt_sha256"]
    meta = json.loads(read_checked(OUT / "summary.json", receipt_sha256))
    check(
        meta["parents"] == PINS
        and meta["signals"] == SIGNALS
        and meta["selection_sha256"] == store.PARENT
        and meta["training_approved"] is False
        and meta["code"] == store.code(*_modules()),
        "Invalid membership receipt",
    )
    return splits.indexed(store.table(OUT, "pages.jsonl", meta["files"]))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    print(json.dumps(build(parser.parse_args().mode), sort_keys=True))
