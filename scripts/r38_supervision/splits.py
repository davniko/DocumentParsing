"""Freeze R38 diagnostic populations before prompt development.

Run python -m scripts.r38_supervision.splits build|verify from project root.
The shipment ID closes original R37 linkage groups and historical hard links.
The separate isolation ID additionally blocks *potential* family overlap.
Neither form retrieval nor a prior membership certifies family identity,
authenticity, blind evaluation, a target label or permission to train.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts.r38_supervision import splits_faces as faces
from scripts.r38_supervision import store
from scripts.r38_supervision.store import address, check, encode, read_checked, selected, sha

OUT = store.ROOT / "splits"
SPLITS = ("train", "val", "expansion")
BLOCKED = faces.CONTROLS | {"val"}
HARD = {"equipment", "same_face_raster"}
LEDGER = Path("artifacts/r37-structure-20261220/ledger/groups.json")
LINEAGE = Path("artifacts/r37-structure-20261220/sources.json")
CLIPPED = Path("data/corpora/paddle-bl-swb-untapped-v4-clipped5/selection-v4.json")
BENCH = Path("artifacts/step1-layout-tools-bench-24/panel_24_manifest.json")
REAL = Path("data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl")
PINS = {
    LINEAGE: "be65217845cf45b8ad56988ebbb2d648cea23e88787c5462a19fa1d4f093b804",
    CLIPPED: "abb9188bb0557cb4cc29d1a5b96e420e86638803cd884639bd47c86b1872e5d8",
    BENCH: "5da74607cb0898c25021853144afb263fc13b9b86009aed8c877a83d8a2f0669",
}


def indexed(rows, key=address):
    result = {key(r): r for r in rows}
    check(len(result) == len(rows), "Duplicate input identity")
    return result


def components(nodes, edges):
    """Minimum original SHA identifies each component, including singletons."""
    roots = {s: s for s in nodes}

    def find(s):
        check(s in roots, "Unresolved component endpoint")
        while roots[s] != s:
            roots[s] = roots[roots[s]]
            s = roots[s]
        return s

    for a, b in edges:
        low, high = sorted((find(a), find(b)))
        roots[high] = low
    return {s: find(s) for s in roots}


def by_id(ids):
    result = defaultdict(list)
    for s, k in sorted(ids.items()):
        result[k].append(s)
    return dict(result)


def shipments(sources, groups, prior_edges):
    """Link packets and riders via the complete selection graph, never by family."""
    edges = []
    members = {}
    for group in groups:
        gid = group["group_id"]
        check(gid == min(group["members"]), "Wrong linkage representative")
        for s in group["members"]:
            check(s not in members, "Repeated linkage endpoint")
            members[s] = gid
            check(
                (s in group["controls"]) == (sources[s]["cohort"] in faces.CONTROLS),
                "Changed control",
            )
            edges.append((s, gid))
    for s, r in sources.items():
        check(r["group_id"] == members.get(s), "Incomplete original group")
    edges.extend(e["members"] for e in prior_edges if HARD.intersection(e["reasons"]))
    return components(sources, edges)


def lineage(sources, baseline, ledger):
    """Resolve staged PDF and real-training document IDs even outside the baseline."""

    def pinned(p):
        return json.loads(read_checked(p, PINS[p]))

    aliases = {"pdf_" + s: s for s in sources}
    for r in pinned(CLIPPED)["documents"]:
        s = r["original_sha256"]
        check(
            s in sources and aliases.setdefault("pdf_" + r["staged_sha256"], s) == s,
            "Ambiguous staging",
        )
    archive = pinned(LINEAGE)
    docs = {}
    for d in archive["documents"]:
        s = aliases[d["staged_pdf_id"]]
        check(d["original_pdf_id"] == "pdf_" + s, "Wrong original identity")
        check(docs.setdefault(d["source_document_id"], s) == s, "Conflicting legacy identity")
    for group in archive["protected_panels"].values():
        for key, pdf in group.items():
            s = aliases[pdf]
            check(
                sources[s]["cohort"] == "protected" and docs.setdefault(key, s) == s,
                "Bad protected lineage",
            )
    direct = Counter(
        docs[json.loads(line)["sourceDocumentId"]]
        for line in read_checked(REAL, ledger["inputs"][str(REAL)]).splitlines()
    )
    check(len(direct) == sum(direct.values()) == 600, "Unreconciled real-training inputs")
    previous = {aliases[k]: v for k, v in ledger["documents"].items()}
    check(len(previous) == len(ledger["documents"]), "Duplicate ledger original")
    for s, d in previous.items():
        check(d["r34"]["real_rows"] == direct[s], "Contradictory R34 direct exposure")
    history = []
    for edge in ledger["edges"]:
        check(
            set(edge["reasons"]) <= HARD | {"face_ink", "face_and_headings"},
            "Unknown historical link",
        )
        history.append(
            dict(members=sorted(aliases[k] for k in edge["sources"]), reasons=edge["reasons"])
        )
    panel = {aliases[r["pdf_id"]] for r in pinned(BENCH)}
    check(len(panel) == 24, "Unresolved panel identity")
    for s, d in baseline.items():
        check(
            sources[s]["cohort"] == d["split"] and aliases["pdf_" + d["staged_sha256"]] == s,
            "Changed historical split or alias",
        )
        if d["cohort"] == "core":
            check(previous[s]["group"] == d["family_group_id"], "Changed historical family")
        else:
            check(d["cohort"] == "new297" and s not in previous, "Unknown prior cohort")
    return aliases, previous, history, panel, set(direct)


def isolation(sources, shipping, history, prior, baseline, matches):
    # Some prior IDs are merely singleton placeholders. Never infer novelty
    # from them. Preserve them as grouping constraints alongside explicit links.
    edges = list(shipping.items())
    edges.extend(e["members"] for e in history)
    linked = defaultdict(set)
    for e in matches:
        a, b = e["left"][0], e["right"][0]
        if a != b:
            edges.append((a, b))
            linked[a].add(b)
            linked[b].add(a)
    for lookup, field in ((prior, "group"), (baseline, "family_group_id")):
        identifiers = {s: r[field] for s, r in lookup.items()}
        for members in by_id(identifiers).values():
            edges.extend((s, members[0]) for s in members[1:])
    return components(sources, edges), linked


def reserve(groups, sources, eligible, seen):
    """Split fresh upstream-only buffers into three comparable-sized pilot arms.

    Protect one arm for a reader check and one for eventual transfer. Equal
    allocation by block, not by page. Never sample across an unresolved join.
    """
    fresh = [
        g
        for g, m in groups.items()
        if any(s in eligible for s in m)
        and all(sources[s]["origin"] == "upstream" and s not in seen for s in m)
    ]
    arms = ("acceptance_reserve", "transfer_reserve", "development")
    ordered = sorted(fresh, key=lambda g: sha(encode(["r38-v7-population", g])))
    return {g: arms[i % len(arms)] for i, g in enumerate(ordered)}


def split_rows(sources, baseline, bills, prior, history, panel, direct, shipping, views, matches):
    isolation_ids, linked = isolation(sources, shipping, history, prior, baseline, matches)
    blocks = by_id(isolation_ids)
    known = set(baseline) | set(prior) | panel | direct | {s for e in history for s in e["members"]}
    blocked = {
        g: sorted({sources[s]["cohort"] for s in members} & BLOCKED)
        for g, members in blocks.items()
    }
    landmarks = {address(v): v["unique_heading_locations"] for v in views}
    # All starts in a packet must be comparable before designating a new
    # development or reserve block. Limited references alone never qualify.
    sparse = {
        isolation_ids[k[0]]
        for k, b in bills.items()
        if b["split"] == "expansion" and landmarks[k] < faces.MIN_LANDMARKS
    }
    eligible = {
        s for s, i in bills if not blocked[isolation_ids[s]] and isolation_ids[s] not in sparse
    }
    arms = reserve(blocks, sources, eligible, known)
    records = {}
    for s, r in sorted(sources.items()):
        g = isolation_ids[s]
        cohort = r["cohort"]
        old = baseline.get(s)
        legacy = prior.get(s)
        historical_id = old["family_group_id"] if old else None
        peers = linked[s]
        candidates = sorted({prior[x]["group"] for x in peers if x in prior})
        if cohort in faces.CONTROLS:
            disposition = "control"
        elif not r["primary"]:
            disposition = "excluded"
        elif cohort == "val":
            disposition = "historical_validation"
        elif blocked[g]:
            disposition = "boundary_review"
        elif g in sparse:
            disposition = "sparse_review"
        elif g in arms:
            disposition = arms[g]
        elif any(t in eligible for t in blocks[g]):
            disposition = "development"
        else:
            disposition = "limited_only"
        if len(candidates) > 1:
            status = "multiple_proxy_candidates"
        elif candidates:
            status = "one_proxy_candidate"
        elif peers:
            status = "other_neighbors"
        else:
            status = "no_detected_match"
        records[s] = dict(
            sha256=s,
            origin=r["origin"],
            cohort=cohort,
            group_id=r["group_id"],
            split_group_id=shipping[s],
            isolation_group_id=g,
            family_group_id=historical_id,
            family_basis=old["cohort"] if old else None,
            ledger_proxy_id=legacy["group"] if legacy else None,
            family_candidates=candidates,
            family_screen=status,
            screened_neighbors=len(peers),
            direct_boundary_hits=sorted({sources[x]["cohort"] for x in peers} & BLOCKED),
            isolation_boundaries=blocked[g],
            family_verified=False,
            r34_source_exposure=legacy["r34"] if legacy else None,
            r34_direct=s in direct,
            prior_study_component=legacy["prior_study_group"] if legacy else None,
            prior_study_pages=legacy["prior_study_pages"] if legacy else None,
            benchmark24=s in panel,
            prior_record=s in known,
            upstream_arm=arms.get(g),
            disposition=disposition,
            development_eligible=disposition == "development",
            training_approved=False,
        )
    return records


def project(r, sources):
    keys = ("sha256", "page_index", "split", "use")
    fields = (
        "split_group_id",
        "isolation_group_id",
        "family_group_id",
        "disposition",
        "development_eligible",
        "training_approved",
    )
    source = sources[r["sha256"]]
    check(
        r["group_id"] == source["group_id"] and r["training_approved"] is False,
        "Source permission mismatch",
    )
    check(source["cohort"] not in faces.CONTROLS, "Control in primary population")
    split = source["cohort"] if source["cohort"] in {"train", "val"} else "expansion"
    check(split == r["split"], "Wrong split")
    if "owner" in r and r["owner"] is not None:
        owner = sources[r["owner"][0]]
        check(
            all(
                source[k] == owner[k]
                for k in ("split_group_id", "isolation_group_id", "disposition")
            ),
            "Detached rider",
        )
    result = {**{k: r[k] for k in keys}, **{k: source[k] for k in fields}}
    if "role" in r:
        result.update(role=r["role"], owner=r["owner"])
    else:
        check(source["family_group_id"] == r["family_group_id"], "Prior family changed")
        if r["split"] != "expansion":
            check(
                source["r34_source_exposure"] == r["r34_source_exposure"], "Prior exposure changed"
            )
    return result


def validate(sources, bills, pages, history, matches):
    """Check all boundaries independently, including paths via excluded originals."""
    active = {"acceptance_reserve", "transfer_reserve", "development"}
    seen = {}
    for d in sources.values():
        key = d["isolation_group_id"]
        check(not d["training_approved"], "Permission escalation")
        if d["disposition"] in active:
            check(
                not d["isolation_boundaries"] and d["cohort"] not in BLOCKED,
                "Boundary in active block",
            )
            check(
                seen.setdefault(key, d["disposition"]) == d["disposition"],
                "Conflicting active block assignment",
            )
        check(
            d["development_eligible"] == (d["disposition"] == "development"),
            "Inconsistent development permission",
        )
    for d in sources.values():
        arm = seen.get(d["isolation_group_id"])
        if arm:
            check(d["cohort"] not in BLOCKED, "Indirect protected link")
            if arm != "development":
                check(
                    d["origin"] == "upstream"
                    and not (d["prior_record"] or d["r34_direct"] or d["benchmark24"]),
                    "Exposed reserve",
                )
    for field in ("group_id", "split_group_id", "family_group_id", "ledger_proxy_id"):
        owners = {}
        for d in sources.values():
            group = d[field]
            if group is not None:
                check(
                    owners.setdefault(group, d["isolation_group_id"]) == d["isolation_group_id"],
                    "Partition split",
                )
    for e in history:
        a, b = (sources[s] for s in e["members"])
        check(a["isolation_group_id"] == b["isolation_group_id"], "Lost historical edge")
        if HARD.intersection(e["reasons"]):
            check(a["split_group_id"] == b["split_group_id"], "Lost historical hard edge")
    for e in matches:
        check(
            sources[e["left"][0]]["isolation_group_id"]
            == sources[e["right"][0]]["isolation_group_id"],
            "Lost form edge",
        )
    check(set(seen.values()) == active, "Empty diagnostic arm")
    by_page = indexed(pages)
    for r in bills:
        check(
            by_page[address(r)]["role"] == "F" and by_page[address(r)]["owner"] == list(address(r)),
            "Unbound bill",
        )
    check(len(bills) == 2102 and len(pages) == 4508, "Invalid scope counts")


def guard_reserve_pixels(records, inventory):
    """Include excluded records and every original page, even suppressed legal text."""
    arms = defaultdict(set)
    reserved = {"acceptance_reserve", "transfer_reserve"}
    for row in inventory:
        arms[row["pixel_sha256"]].add(records[row["sha256"]]["disposition"])
    check(
        all(len(group) == 1 or not reserved.intersection(group) for group in arms.values()),
        "Reserve artwork repeated across a boundary",
    )


def build(mode):
    meta = json.loads(read_checked(store.SELECTION / "summary.json", store.PARENT))
    sources = indexed(selected("sources"), lambda r: r["sha256"])
    baseline = indexed(
        store.table(store.SOURCE, "baseline/manifest.jsonl", meta["inputs"]), lambda r: r["sha256"]
    )
    ledger = json.loads(read_checked(LEDGER, meta["ledger_sha256"]))
    bills = indexed([r for sp in SPLITS for r in selected(sp + "_bills")])
    pages = store.primary()
    aliases, prior, history, panel, direct = lineage(sources, baseline, ledger)
    groups = selected("groups")
    shipping = shipments(sources, groups, history)
    views, matches = faces.compare(
        faces.source_views(sources, baseline, ledger, aliases, pages, meta["inputs"])
    )
    # The historical V4 links are a positive replay control, not family truth.
    replayed = {
        tuple(sorted((e["left"][0], e["right"][0])))
        for e in matches
        if e["v4"] and e["left"][1] == e["right"][1] == 0
    }
    expected = {
        tuple(e["members"])
        for e in history
        if {"face_ink", "face_and_headings"}.intersection(e["reasons"])
    }
    check(expected <= replayed, "Incomplete historical family replay")
    records = split_rows(
        sources, baseline, bills, prior, history, panel, direct, shipping, views, matches
    )
    assigned = [project(r, records) for k, r in sorted(bills.items())]
    scoped = [project(r, records) for r in sorted(pages, key=address)]
    validate(records, assigned, scoped, history, matches)
    guard_reserve_pixels(
        records,
        store.table(store.SOURCE, "intake/reference_and_candidate_pages.jsonl", meta["inputs"]),
    )
    counts = dict(
        direct_review_bills=Counter(
            r["split"]
            for r in assigned
            if r["disposition"] == "boundary_review"
            and records[r["sha256"]]["direct_boundary_hits"]
        ),
        pilot_shipment_blocks=len(
            {r["split_group_id"] for r in assigned if r["development_eligible"]}
        ),
        pilot_isolation_blocks=len(
            {r["isolation_group_id"] for r in assigned if r["development_eligible"]}
        ),
        originals=len(records),
        views=len(views),
        historical_edges=len(history),
        historical_face_recovered=len(expected),
        retrieved_view_pairs=len(matches),
        v4_pairs=sum(bool(e["v4"]) for e in matches),
        selection_links=len(groups),
        shipment_blocks=len(set(shipping.values())),
        isolation_blocks=len({r["isolation_group_id"] for r in records.values()}),
        largest_isolation_block=max(
            Counter(r["isolation_group_id"] for r in records.values()).values()
        ),
        dispositions=Counter(r["disposition"] for r in records.values()),
        bills={
            sp: Counter(r["disposition"] for r in assigned if r["split"] == sp) for sp in SPLITS
        },
        pages={sp: Counter(r["disposition"] for r in scoped if r["split"] == sp) for sp in SPLITS},
        covered_expansion=Counter(
            records[r["sha256"]]["family_screen"] for r in assigned if r["split"] == "expansion"
        ),
        real_training=Counter(records[s]["cohort"] for s in direct),
        benchmark=Counter(records[s]["disposition"] for s in panel),
    )
    store.publish(
        mode,
        OUT,
        {
            "sources": records.values(),
            "bills": assigned,
            "pages": scoped,
            "views": views,
            "historical_edges": history,
            "form_pairs": matches,
        },
        counts=counts,
        code=store.code(sys.modules[__name__], faces, faces.v4),
        pins={str(p): h for p, h in PINS.items()}
        | {str(REAL): ledger["inputs"][str(REAL)], str(LEDGER): meta["ledger_sha256"]},
        policy="R37 blind annotation scope preserved. Pilot only. "
        "Proxy links are conservative review signals. No verified family novelty, "
        "historical independence or training release.",
    )
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    print(json.dumps(build(parser.parse_args().mode), sort_keys=True))
