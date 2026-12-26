"""Private cross-shipment checks on annotation-eligible R38 bill primaries.

Run python -m scripts.r38_refine.invariance_membership build|verify.
The pinned membership index is the authority for access. Form exposure
warnings stay visible. A known form is never compared to a protected page.
The existing development-only release and its comparison policy are separate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2

from document_ocr.label_schemas import mpci_bill_of_lading
from scripts.r38_refine import invariance, invariance_signals, membership
from scripts.r38_supervision import frames, native, store, vectors, vectors_native
from scripts.r38_supervision.store import address, check, encode, sha

OUT = store.ROOT / "invariance_membership"
MEMBERSHIP = "2035ba66e3b0bb7dcbafd787015ceb9add6574fdeb9988882ab335a929f34296"
PINS = {**invariance.PINS, "membership": MEMBERSHIP}
POLICY = {
    **invariance.POLICY,
    "access": "Annotation-eligible primaries only. Other records are metadata for access control.",
    "isolation": "Same split, lane, isolation group and shipment split footprint.",
    "warnings": "Keep form exposure warnings. No transfer or promotion.",
    "counts": "Distinct shipment groups per line and outcome. Outcomes may overlap.",
}


def scope(all_pages, sources):
    """Admit whole-bill artwork before opening native text, pixels or PDF paths."""
    prohibited = {
        s["split_group_id"]
        for s in sources.values()
        if s["cohort"] in {"held", "hard", "protected", "val"}
        or s["disposition"] in membership.RESERVES
        or s["shipment_boundaries"]
    }
    footprint = defaultdict(set)
    for p in all_pages.values():
        footprint[p["split_group_id"]].add(p["split"])
        if p["annotation_lane"] in {"validation", "shipment_review", *membership.RESERVES}:
            prohibited.add(p["split_group_id"])
    chosen = {}
    groups = defaultdict(list)
    for key, p in sorted(all_pages.items()):
        admitted = p["annotation_lane"] in membership.LANES.values()
        check(p["annotation_eligible"] is admitted, "Conflicting annotation scope")
        if not admitted:
            continue
        s = sources[key[0]]
        check(
            key == address(p)
            and s["sha256"] == key[0]
            and p["split"] in ("train", "expansion")
            and p["use"] == "bill"
            and p["role"] in ("F", "R", "L")
            and p["training_approved"]
            is p["transfer_approved"]
            is p["limited_review_eligible"]
            is False
            and s["training_approved"] is s["transfer_approved"] is False
            and not p["annotation_holds"]
            and not p["shipment_boundaries"]
            and p["split_group_id"] not in prohibited
            and s["cohort"] in ("train", "maritime", "image", "other")
            and (p["split"] == "train") == (s["cohort"] == "train")
            and membership.LANES.get(p["disposition"]) == p["annotation_lane"]
            and p["development_eligible"] is (p["annotation_lane"] == "development")
            and all(
                p[k] == s[k]
                for k in (
                    "split_group_id",
                    "isolation_group_id",
                    "disposition",
                    "isolation_boundaries",
                )
            )
            and bool(p["isolation_boundaries"]) == (p["annotation_lane"] == "known_form")
            and not (
                set(p["collision_signals"])
                - ({"isolated_span", "span_set"} if p["role"] == "L" else {"isolated_span"})
            ),
            "Restricted or detached annotation page",
        )
        domain = tuple(sorted(footprint[p["split_group_id"]]))
        check(set(domain) <= {"train", "expansion"}, "Restricted shipment split")
        groups[p["annotation_lane"], p["split"], p["isolation_group_id"], domain].append(key)
        chosen[key] = p
    for p in chosen.values():
        owner = chosen[tuple(p["owner"])]
        check(
            owner["role"] == "F"
            and (p["role"] == "F") == (address(p) == address(owner))
            and all(
                p[k] == owner[k]
                for k in (
                    "owner",
                    "pdf_id",
                    "split",
                    "split_group_id",
                    "isolation_group_id",
                    "annotation_lane",
                )
            ),
            "Detached annotation owner",
        )
    return chosen, groups


def _inputs():
    # A missing receipt must fail. Running membership's full collision scan
    # here would unnecessarily reopen the material on the other side.
    rows = membership.records(MEMBERSHIP)
    parent = json.loads(store.read_checked(membership.OUT / "summary.json", MEMBERSHIP))
    sources = {
        s["sha256"]: s for s in store.table(membership.OUT, "sources.jsonl", parent["files"])
    }
    chosen, groups = scope(rows, sources)
    check(
        Counter(p["annotation_lane"] for p in chosen.values())
        == {k: parent["counts"]["lane"][k] for k in membership.LANES.values()},
        "Incomplete annotation scope",
    )
    for stage in ("native", "vectors", "frames"):
        store.read_checked(store.ROOT / stage / "summary.json", PINS[stage])
    db = native.NativeIndex()
    vi = vectors.VectorIndex()
    frame = frames.records()
    draw = {address(r) for r in invariance._table("development", "pages")}
    check(draw <= chosen.keys(), "Detached development draw")
    for k, p in chosen.items():
        ref, v, f = db.selected[k], vi.pages[k], frame[k]
        check(
            ref["artwork"] == "primary"
            and f["training_approved"] is False
            and all(
                p[a] == ref[a] == v[a]
                for a in ("owner", "role", "use", "split", "training_approved", "raster_only")
            )
            and p["raster_sha256"]
            == ref["raster_sha256"]
            == f["raster_sha256"]
            == v["raster_sha256"]
            and all(p[a] == db.pages[k][a] for a in ("pdf_id", "logical_index", "raster_sha256")),
            "Unbound annotation primary",
        )
    return chosen, groups, db, vi, frame, draw


def _page(k, p, db, vi, draw, domain, ocr, visuals, rejected, evidence, peers, matched):
    if k in peers:
        status = "comparable"
    else:
        status = "no_comparable" if rejected[k] else "no_same_role_peer_in_block"
    lines = [
        dict(
            native_idx=i, peer_group_counts={name: len(groups) for name, groups in outcomes.items()}
        )
        for i, outcomes in sorted(evidence[k].items())
    ]
    row = dict(
        **p,
        status=status,
        shipment_splits=domain,
        membership_sha256=MEMBERSHIP,
        development_draw=k in draw,
        benchmark24_group=p["benchmark24_block"],
        native_record_sha256=db.pages[k]["record_sha256"],
        primitive_sha256=vi.pages[k]["primitive_sha256"],
        nonblank_indices=[r["native_idx"] for r in ocr["ocr_lines"] if r["text"].strip()],
        peer_group_count=len(peers[k]),
        pair_exclusions=rejected[k],
        counters=invariance_signals.counters(ocr),
        lines=lines,
        matched_rule_indices=sorted(matched[k]),
        rule_candidates=list(visuals[k][1].values()) if k in visuals else None,
        caption_cleared=False,
        loss_mask=False,
    )
    row["evidence_sha256"] = sha(encode(row))
    return row


def _block(keys, domain, chosen, db, vi, frame, draw, workers):
    """Use one independent cohort at a time. Never retain text in released rows."""
    pages = {}
    packets = defaultdict(list)
    for k in keys:
        d = db.get(k)
        check(
            all(d[a] == chosen[k][a] for a in ("role", "split", "use", "pdf_id"))
            and all(d[a] == frame[k][a] for a in ("width_raw", "height_raw", "raster_sha256")),
            "Detached native observation",
        )
        # No polygons, caller data or models are used to choose comparable pages.
        lines = [{a: r[a] for a in ("box_raw", "native_idx", "text")} for r in d["ocr_lines"]]
        d = dict(d, ocr_lines=lines)
        packets[tuple(chosen[k]["owner"])].append((k, d))
        pages[k] = d
    witnesses = {o: invariance_signals.witness(pages[o], members) for o, members in packets.items()}
    positions = {k: invariance_signals.positions(d) for k, d in pages.items()}
    candidates, rejected = invariance._candidates(chosen, pages, frame, witnesses, positions)
    intersections = invariance._intersections(candidates, pages, witnesses)
    visuals = invariance._visuals(candidates, positions, db, vi, pages, workers, intersections)
    pairs, evidence, peers, matched = invariance._compare(
        candidates, chosen, pages, positions, visuals, rejected, intersections
    )
    rows = [
        _page(
            k,
            chosen[k],
            db,
            vi,
            draw,
            domain,
            pages[k],
            visuals,
            rejected,
            evidence,
            peers,
            matched,
        )
        for k in keys
    ]
    bills = [
        dict(
            sha256=o[0],
            page_index=o[1],
            **w.citations(),
            training_approved=False,
            transfer_approved=False,
        )
        for o, w in witnesses.items()
    ]
    for pair in pairs:
        left, right = chosen[pair["left"]], chosen[pair["right"]]
        check(
            left["split_group_id"] != right["split_group_id"]
            and all(
                left[a] == right[a]
                for a in ("role", "annotation_lane", "split", "isolation_group_id")
            ),
            "Cross-boundary pair",
        )
        pair["transfer_approved"] = False
    return rows, bills, pairs


def _measure(c, rows, bills, pairs):
    c.update(
        pages=len(rows),
        bills=len(bills),
        pairs=len(pairs),
        pairs_with_common_rules=sum(bool(p["rule_indices"]) for p in pairs),
    )
    for p in rows:
        c[p["status"]] += 1
        c["raster_and_vector_reads"] += p["rule_candidates"] is not None
        c["pages_with_common_rules"] += bool(p["matched_rule_indices"])
        c["cross_listed_shipment_pages"] += len(p["shipment_splits"]) > 1
        c["pages_with_warnings"] += bool(p["collision_signals"])
        c["standalone_page_labels"] += sum(
            x["standalone"] and x["syntax"] == "page_label" for x in p["counters"]
        )
        c.update("counter_" + r["syntax"] for r in p["counters"])
        for line in p["lines"]:
            c.update("line_" + name for name in line["peer_group_counts"])


def run(mode, workers=4):
    check(
        mode in ("build", "verify") and 0 < workers <= len(os.sched_getaffinity(0)),
        "Invalid mode or worker count",
    )
    modules = [
        sys.modules[__name__],
        invariance,
        invariance_signals,
        membership,
        frames,
        native,
        vectors,
        vectors_native,
        mpci_bill_of_lading,
    ]
    code = store.code(*modules)
    chosen, groups, db, vi, frame, draw = _inputs()
    pages, bills, pairs = [], [], []
    counts = Counter()
    strata = defaultdict(Counter)

    # Process heavy vector components before accumulating the release tables.
    def size(group):
        return max(vi.pages[k]["counts"].get("segments", 0) for k in groups[group])

    for group in sorted(groups, key=size, reverse=True):
        lane, split, _, domain = group
        rows, proofs, matches = _block(groups[group], domain, chosen, db, vi, frame, draw, workers)
        for counter in (counts, strata[lane + "/" + split]):
            _measure(counter, rows, proofs, matches)
        pages.extend(rows)
        bills.extend(proofs)
        pairs.extend(matches)
    pages.sort(key=address)
    bills.sort(key=address)
    pairs.sort(key=lambda pair: (pair["left"], pair["right"]))
    check(
        [address(p) for p in pages] == sorted(chosen)
        and [address(b) for b in bills] == [address(p) for p in pages if p["role"] == "F"],
        "Incomplete membership evidence",
    )
    counts["compared_shipment_groups"] = len(
        {p["split_group_id"] for p in pages if p["peer_group_count"]}
    )
    counts["compared_isolation_groups"] = len(
        {p["isolation_group_id"] for p in pages if p["peer_group_count"]}
    )
    check(code == store.code(*modules), "Implementation changed")
    digest = store.publish(
        mode,
        OUT,
        dict(pages=pages, bills=bills, pairs=pairs),
        code=code,
        counts=counts,
        strata=strata,
        parents=PINS,
        policy=POLICY,
        opencv=cv2.__version__,
        transfer_approved=False,
    )
    return dict(receipt=digest, counts=counts)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.mode, args.workers), sort_keys=True))
