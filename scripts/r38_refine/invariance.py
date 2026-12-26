"""Private R38 development evidence from independently anchored filled copies.

Run python -m scripts.r38_refine.invariance build|verify. Use only the original
selected raster pixel frame. No model, review, historical target or held-out
page payload is read. Nondevelopment rows from the pinned metadata indexes
are used only to establish access boundaries. This is diagnostic evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import cv2

from document_ocr.label_schemas import mpci_bill_of_lading
from scripts.r38_refine import invariance_signals as signals
from scripts.r38_supervision import frames, native, store, vectors, vectors_native
from scripts.r38_supervision.store import address, check

OUT = store.ROOT / "invariance"
PINS = {
    "native": "9ffeaeffc4b644e798c6efa1c8eb9165342718e79adc2a0d6ac9766bf4ce5577",
    "vectors": "997d7ed224e1eb1dd28716dcfee0fe4a3ee39570b3ad7320b50e86744969e941",
    "splits": "5e315026157f3c83c6cf18afe3a590ed1c29964d2efda3149320072e35189a88",
    "frames": "3766e749e847c2893b3ff24176b73f48c99d011c775584385d570126e11df0b0",
    "development": "95b45eb57575f14d378dd01321116eb7a4ebf729e8f20ac2ebaf02920a28b2d3",
}
POLICY = {
    "access": "Development primary bill payloads only. Local rows abstain before content access.",
    "comparison": "Separate source, owner and split group. Same isolation group and role.",
    "identity": "Disjoint equipment or differing labeled references. Identity unverified.",
    "registration": "Same raw frame. Two unique matching text and ink landmarks per quadrant.",
    "lines": "Native indices. Equal left, top and bottom. Unequal widths use intersection only.",
    "counter": "Half-open Unicode offsets. Local numbering may differ from selection.",
    "geometry": "Equal PDF declarations plus overlapping measured dark runs in raster pixels.",
    "limits": "Print can repeat or change through coincidence, noise, OCR or revisions.",
    "use": "Independent diagnostic only. No raw captions, clearance, training, or negative labels.",
}


def _table(stage, name):
    root = store.ROOT / stage
    meta = json.loads(store.read_checked(root / "summary.json", PINS[stage]))
    check(
        meta["selection_sha256"] == store.PARENT and meta["training_approved"] is False,
        "Unbound evidence parent",
    )
    return store.table(root, name + ".jsonl", meta["files"])


def scope(pages, sources):
    """Fail closed before opening the first page. Never lift local-only restrictions."""
    chosen = {}
    for p in pages:
        if p["disposition"] != "development":
            check(p["development_eligible"] is False, "Conflicting development scope")
            continue
        key = address(p)
        s = sources[key[0]]
        check(
            key not in chosen
            and p["split"] in ("train", "expansion")
            and p["use"] in ("bill", "local")
            and p["role"] in ("F", "R", "L")
            and p["training_approved"] is s["training_approved"] is False
            and p["development_eligible"] is s["development_eligible"] is True
            and s["sha256"] == key[0]
            and s["disposition"] == "development"
            and not s["isolation_boundaries"]
            and s["cohort"] in ("train", "maritime", "image", "dummy", "other")
            and (p["split"] == "train") == (s["cohort"] == "train")
            and s["upstream_arm"] in (None, "development")
            and all(p[k] and p[k] == s[k] for k in ("split_group_id", "isolation_group_id")),
            "Unsafe development page",
        )
        chosen[key] = p
    for p in chosen.values():
        if p["use"] != "bill":
            continue
        owner = chosen[tuple(p["owner"])]
        check(
            owner["role"] == "F"
            and (p["role"] == "F") == (address(p) == address(owner))
            and all(
                p[k] == owner[k]
                for k in ("owner", "use", "split", "split_group_id", "isolation_group_id")
            ),
            "Detached page owner",
        )
    return dict(sorted(chosen.items()))


def _load():
    sources = {s["sha256"]: s for s in _table("splits", "sources")}
    chosen = scope(_table("splits", "pages"), sources)
    draw = {address(p) for p in _table("development", "pages")}
    exposed = {s["isolation_group_id"] for s in sources.values() if s["benchmark24"]}
    check(draw <= chosen.keys(), "Detached development draw")
    for stage in ("native", "vectors", "frames"):
        store.read_checked(store.ROOT / stage / "summary.json", PINS[stage])
    db = native.NativeIndex()
    vi = vectors.VectorIndex()
    frame = frames.records()
    pages = {}
    packets = defaultdict(list)
    for k, p in chosen.items():
        ref = db.selected[k]
        v = vi.pages[k]
        f = frame[k]
        check(
            ref["artwork"] == "primary"
            and f["training_approved"] is False
            and all(
                p[a] == ref[a] == v[a]
                for a in ("owner", "role", "use", "split", "training_approved")
            )
            and f["raster_sha256"] == ref["raster_sha256"] == v["raster_sha256"],
            "Detached original",
        )
        if p["use"] == "local":
            continue
        d = db.get(k)
        check(
            all(d[a] == p[a] for a in ("role", "use", "split"))
            and all(d[a] == f[a] for a in ("width_raw", "height_raw", "raster_sha256")),
            "Detached observation",
        )
        packets[tuple(p["owner"])].append((k, d))
        pages[k] = d
    return chosen, draw, exposed, db, vi, frame, pages, packets


def _candidates(chosen, pages, frame, witnesses, positions):
    buckets = defaultdict(list)
    for k in pages:
        p = chosen[k]
        buckets[p["isolation_group_id"], p["role"]].append(k)
    rejected = defaultdict(Counter)
    pairs = []
    for group in buckets.values():
        for a, b in combinations(group, 2):
            left, right = chosen[a], chosen[b]
            x, y = tuple(left["owner"]), tuple(right["owner"])
            d, e = pages[a], pages[b]
            if a[0] == b[0] or x[0] == y[0] or left["split_group_id"] == right["split_group_id"]:
                reason = "same_source_or_shipment_group"
            elif d["raster_sha256"] == e["raster_sha256"]:
                reason = "same_raster"
            elif not (basis := signals.contrast(witnesses[x], witnesses[y])):
                reason = "no_independent_contrast_or_conflict"
            elif any(
                frame[k]["deskew_applied"] or frame[k]["review_reasons"] for k in (a, b)
            ) or any(d[name] != e[name] for name in ("width_raw", "height_raw")):
                reason = "different_or_uncertain_frame"
            elif not signals.landmarks(positions[a], positions[b], d["width_raw"], d["height_raw"]):
                reason = "insufficient_exact_ocr_landmarks"
            else:
                pairs.append((a, b, basis))
                continue
            rejected[a][reason] += 1
            rejected[b][reason] += 1
    return pairs, rejected


def _intersections(candidates, pages, witnesses):
    """Require a physical difference at the explicit bill reference.

    A rider may use this signal only if the corresponding faces were also
    independently registered. Never open extra peer images to rescue a miss.
    """
    result = {}
    for a, b, basis in candidates:
        if pages[a]["role"] != "F" or "different_labeled_references" not in basis:
            continue
        x, y, u, v = pages[a]["ocr_lines"][witnesses[a].reference[1]["value"]]["box_raw"]
        j, k, r, s = pages[b]["ocr_lines"][witnesses[b].reference[1]["value"]]["box_raw"]
        box = max(x, j), max(y, k), min(u, r), min(v, s)
        if box[0] < box[2] and box[1] < box[3]:
            result[a, b] = box
    return result


def _visuals(candidates, positions, db, vi, pages, workers, intersections):
    # Decode each required original once, retaining only ephemeral digests.
    crops = defaultdict(set)
    for (a, b), box in intersections.items():
        crops[a].add(box)
        crops[b].add(box)
    for a, b, _ in candidates:
        for _, _, box in signals.shared(positions[a], positions[b]):
            crops[a].add(box)
            crops[b].add(box)

    def capture(k):
        page = pages[k]
        image = frames.image(db.selected[k])
        check(image.shape[:2] == (page["height_raw"], page["width_raw"]), "Wrong image dimensions")
        ink = signals.patches(image, crops[k])
        rules = signals.rules(vi.get(k), page["effective_dpi"], image)
        return ink, rules, store.sha(memoryview(image))

    keys = sorted(crops)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(keys, pool.map(capture, keys), strict=True))


def _compare(candidates, chosen, pages, positions, visuals, rejected, intersections):
    pairs = []
    evidence = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    peers = defaultdict(set)
    matched = defaultdict(set)
    rule_ids = {
        k: {rule: i for i, rule in enumerate(rules)} for k, (_, rules, _) in visuals.items()
    }
    registered = set()
    for a, b, basis in sorted(candidates, key=lambda pair: pages[pair[0]]["role"] != "F"):
        d = pages[a]
        ia, ib = visuals[a][0], visuals[b][0]
        if visuals[a][2] == visuals[b][2]:
            for k in (a, b):
                rejected[k]["same_decoded_pixels"] += 1
            continue
        landmarks = signals.landmarks(
            positions[a], positions[b], d["width_raw"], d["height_raw"], (ia, ib)
        )
        if not landmarks:
            for k in (a, b):
                rejected[k]["insufficient_exact_ink_landmarks"] += 1
            continue
        if "different_labeled_references" in basis:
            owners = tuple(sorted((tuple(chosen[a]["owner"]), tuple(chosen[b]["owner"]))))
            if (
                d["role"] == "F"
                and (box := intersections.get(owners))
                and ia[box]
                and ib[box]
                and ia[box] != ib[box]
            ):
                registered.add(owners)
            if owners not in registered:
                basis = [name for name in basis if name != "different_labeled_references"]
                if not basis:
                    for k in (a, b):
                        rejected[k]["unverified_reference_ink"] += 1
                    continue
        findings = signals.compare(positions[a], positions[b], ia, ib)
        for outcome, matches in findings.items():
            for i, j in matches:
                evidence[a][i][outcome].add(chosen[b]["split_group_id"])
                evidence[b][j][outcome].add(chosen[a]["split_group_id"])
        for k, other in ((a, b), (b, a)):
            peers[k].add(chosen[other]["split_group_id"])
        shared = [
            (i, rule_ids[b][r])
            for r, i in rule_ids[a].items()
            if r in rule_ids[b] and signals.coincident(visuals[a][1][r], visuals[b][1][r])
        ]
        for i, j in shared:
            matched[a].add(i)
            matched[b].add(j)
        pairs.append(
            dict(
                left=a,
                right=b,
                basis=basis,
                landmarks=landmarks,
                lines=findings,
                rule_indices=shared,
                training_approved=False,
            )
        )
    return pairs, evidence, peers, matched


def run(mode, workers=2):
    check(
        mode in ("build", "verify") and 0 < workers <= len(os.sched_getaffinity(0)),
        "Invalid mode or worker count",
    )
    modules = [
        sys.modules[__name__],
        signals,
        native,
        frames,
        vectors,
        vectors_native,
        mpci_bill_of_lading,
    ]
    code = store.code(*modules)
    chosen, draw, exposed, db, vi, frame, pages, packets = _load()
    witnesses = {o: signals.witness(pages[o], members) for o, members in packets.items()}
    positions = {k: signals.positions(d) for k, d in pages.items()}
    candidates, rejected = _candidates(chosen, pages, frame, witnesses, positions)
    intersections = _intersections(candidates, pages, witnesses)
    visuals = _visuals(candidates, positions, db, vi, pages, workers, intersections)
    pairs, evidence, peers, matched = _compare(
        candidates, chosen, pages, positions, visuals, rejected, intersections
    )
    bills = [
        dict(sha256=o[0], page_index=o[1], **w.citations(), training_approved=False)
        for o, w in sorted(witnesses.items())
    ]
    rows = []
    counts = Counter(
        pages=len(chosen),
        bill_pages=len(pages),
        bills=len(bills),
        pairs=len(pairs),
        raster_and_vector_reads=len(visuals),
    )
    counts["pairs_with_common_rules"] = sum(bool(p["rule_indices"]) for p in pairs)
    counts["pages_with_common_rules"] = len(matched)
    counts["distinct_isolation_groups"] = len({chosen[k]["isolation_group_id"] for k in peers})
    counts["distinct_shipment_groups"] = len({chosen[k]["split_group_id"] for k in peers})
    for k, p in chosen.items():
        if k not in pages:
            status = "local_use_abstention"
        elif k in peers:
            status = "comparable"
        else:
            status = "no_comparable" if rejected[k] else "no_same_role_peer_in_block"
        counts[status] += 1
        lines = [
            dict(
                native_idx=i,
                peer_group_counts={name: len(groups) for name, groups in outcomes.items()},
            )
            for i, outcomes in sorted(evidence[k].items())
        ]
        counter = signals.counters(pages[k]) if k in pages else []
        counts.update("counter_" + r["syntax"] for r in counter)
        for line in lines:
            counts.update("line_" + name for name in line["peer_group_counts"])
        rows.append(
            dict(
                **p,
                status=status,
                development_draw=k in draw,
                benchmark24_group=p["isolation_group_id"] in exposed,
                native_record_sha256=db.pages[k]["record_sha256"],
                raster_sha256=frame[k]["raster_sha256"],
                primitive_sha256=vi.pages[k]["primitive_sha256"],
                logical_index=db.pages[k]["logical_index"],
                nonblank_indices=[
                    r["native_idx"] for r in pages[k]["ocr_lines"] if r["text"].strip()
                ]
                if k in pages
                else None,
                peer_group_count=len(peers[k]),
                pair_exclusions=rejected[k],
                counters=counter,
                lines=lines,
                matched_rule_indices=sorted(matched[k]),
                rule_candidates=list(visuals[k][1].values()) if k in visuals else None,
                caption_cleared=False,
                loss_mask=False,
            )
        )
        rows[-1]["evidence_sha256"] = store.sha(store.encode(rows[-1]))
    check(code == store.code(*modules), "Implementation changed")
    digest = store.publish(
        mode,
        OUT,
        dict(pages=rows, bills=bills, pairs=pairs),
        code=code,
        counts=counts,
        parents=PINS,
        policy=POLICY,
        opencv=cv2.__version__,
    )
    return dict(receipt=digest, counts=counts)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args.mode, args.workers), sort_keys=True))
