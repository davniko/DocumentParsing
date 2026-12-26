"""Private, local evidence of recurring print and changing ordinal pixels.

Run python -m scripts.r38_refine.stationery build|verify. No assignment,
caption bank, model target, shipment facts or generated images. The tests
identify observations on these particular originals. A future instance may
differ even if the form recurs. Absence of proof is always an abstention.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np
import pypdfium2 as pdf

from scripts.r38_refine import invariance_membership as inv
from scripts.r38_refine import stationery_pdf as ink
from scripts.r38_refine import typography
from scripts.r38_supervision import frames, native, store, vectors, vectors_native
from scripts.r38_supervision.store import address, check, encode, sha

OUT = store.ROOT / "stationery"
EVIDENCE = "73a9a15797d19e234af56901818f4172a4f5e8a3b5dd0d1ab56282e5f0e0700b"

# Whole generic captions only. No variable suffix, fuzzy matching, copy marks,
# default terms, statuses or issuer strings. Bill references helped select
# comparison pairs, so their own labels cannot be positive controls here.
GENERIC = frozenset(
    {
        "shipper",
        "consignee",
        "notify party",
        "place of receipt",
        "port of loading",
        "port of discharge",
        "place of delivery",
        "gross weight",
        "description of goods",
        "place and date of issue",
        "number of originals",
    }
)


def _inputs():
    m = json.loads(store.read_checked(inv.OUT / "summary.json", EVIDENCE))
    check(
        m["parents"] == inv.PINS
        and m["selection_sha256"] == store.PARENT
        and m["training_approved"] is m["transfer_approved"] is False,
        "Detached peer release",
    )
    for path, digest in m["code"].items():
        store.read_checked(path, digest)
    chosen, _, db, vi, _, _ = inv._inputs()
    pages = store.table(inv.OUT, "pages.jsonl", m["files"])
    for k, r in zip(chosen, pages, strict=True):
        check(
            address(r) == k
            and all(r[a] == v for a, v in chosen[k].items())
            and r["native_record_sha256"] == db.pages[k]["record_sha256"]
            and r["primitive_sha256"] == vi.pages[k]["primitive_sha256"]
            and r["loss_mask"] is r["caption_cleared"] is False
            and r["evidence_sha256"]
            == sha(encode({a: b for a, b in r.items() if a != "evidence_sha256"})),
            "Detached peer evidence",
        )
    raw = store.read_checked(inv.OUT / "pairs.jsonl", m["files"]["pairs.jsonl"])
    return {address(p): p for p in pages}, db, vi, map(json.loads, raw.splitlines())


def _eligible(p, vector):
    return (
        p["annotation_eligible"] is True
        and p["split"] in ("train", "expansion")
        and p["use"] == "bill"
        and not p["annotation_holds"]
        and not p["shipment_boundaries"]
        and not p["collision_signals"]
        and p["shipment_splits"] == [p["split"]]
        and p["training_approved"] is p["transfer_approved"] is False
        and vector["source_kind"] == "pdf"
        and vector["counts"].get("text", 0) > 0
        and not vector["review_reasons"]
        and not p["raster_only"]
    )


def _counter(p):
    hits = [c for c in p["counters"] if c["standalone"] and c["syntax"] == "page_label"]
    if len(hits) != 1:
        return None
    c = hits[0]
    return c if c["ordinal_matches"] and c["total_matches"] is True else None


def _valid_counter(page, c):
    """Check cited spans only, including exact expected ordinal and total."""
    text = page["ocr_lines"][c["native_idx"]]["text"]
    (a, b), (x, y) = c["numeric_spans"]
    # One ordinal character has one measured glyph cell. Do not assign
    # several digits from a change that might affect just one of them.
    if not 0 <= a < b <= x < y <= len(text) or b - a != 1:
        return False
    return (
        text[a:b] == str(page["page_index"] + 1)
        and text[x:y] == str(page["n_pages"])
        and text[:a].strip().lower() in {"page", "page:"}
        and text[b:x].lower() == " of "
        and not text[y:].strip()
    )


def _captions(p):
    return {
        r["native_idx"]
        for r in p["lines"]
        if set(r["peer_group_counts"]) == {"repeated_caption_candidate"}
        and r["peer_group_counts"]["repeated_caption_candidate"] >= 2
    }


def _neighbor(d, i):
    text = d["ocr_lines"][i]["text"].strip().lower()
    if text.removesuffix(":").rstrip() not in GENERIC:
        return None
    # Use the same one-line gap bound as the independent reference test.
    # Require unique topmost ink beneath the printed caption and never infer
    # cell membership or a logical relationship from this proximity.
    x, y, u, v = d["ocr_lines"][i]["box_raw"]
    below = defaultdict(list)
    for r in d["ocr_lines"]:
        a, b, _, _ = r["box_raw"]
        if x <= a <= u and 0 <= b - v <= 3 * (v - y) and r["text"].strip():
            below[b].append(r["native_idx"])
    if not below or len(below[min(below)]) != 1:
        return None
    return below[min(below)][0]


def _triangles(groups, edges):
    """Only complete three-way tests. No transitive copying of evidence."""
    for x in sorted(edges):
        for y, z in combinations(sorted(t for t in edges[x] if t > x), 2):
            if z in edges[y] and len({groups[t[0]] for t in (x, y, z)}) == 3:
                yield x, y, z


def _plan(pages, db, vi, pairs):
    eligible = {k for k, p in pages.items() if _eligible(p, vi.pages[k])}
    groups = {k: p["split_group_id"] for k, p in pages.items()}
    packet = defaultdict(list)
    for k, p in pages.items():
        packet[tuple(p["owner"])].append(k)
    inputs = {}

    def load(k):
        check(k in eligible, "Page outside physical evidence scope")
        if k not in inputs:
            inputs[k] = db.get(k)
        return inputs[k]

    counters = []
    requests = defaultdict(dict)
    for keys in packet.values():
        if len(keys) < 2 or not all(
            k in eligible and pages[k]["complete_primary_sequence"] and _counter(pages[k])
            for k in keys
        ):
            continue
        ordered = sorted(keys, key=lambda k: pages[k]["logical_index"])
        if not all(
            load(k)["page_index"] == i
            and load(k)["n_pages"] == len(keys)
            and _valid_counter(inputs[k], _counter(pages[k]))
            for i, k in enumerate(ordered)
        ):
            continue
        seq = []
        for k in ordered:
            c = _counter(pages[k])
            i = c["native_idx"]
            requests[k][i] = tuple(c["numeric_spans"][0])
            seq.append((k, i))
        counters.append(seq)
    captions = {k: _captions(pages[k]) for k in eligible}
    edges = defaultdict(set)
    for r in pairs:
        a, b = tuple(r["left"]), tuple(r["right"])
        if a not in eligible or b not in eligible:
            continue
        check(
            all(
                pages[a][n] == pages[b][n]
                for n in ("split", "annotation_lane", "isolation_group_id", "role")
            )
            and a[0] != b[0]
            and groups[a] != groups[b]
            and r["training_approved"] is r["transfer_approved"] is False,
            "Unsafe peer pair",
        )
        if not r["rule_indices"] or set(r["basis"]) != {
            "different_labeled_references",
            "disjoint_observed_equipment",
        }:
            continue
        changes = {
            x: y
            for kind in ("changed_print", "changed_overlap")
            for x, y in r["lines"].get(kind, [])
        }
        for i, j in r["lines"].get("repeated_caption_candidate", []):
            if i not in captions[a] or j not in captions[b]:
                continue
            n, m = _neighbor(load(a), i), _neighbor(load(b), j)
            if n is None or m is None or changes.get(n) != m:
                continue
            x, y = (a, i, n), (b, j, m)
            edges[x].add(y)
            edges[y].add(x)
    triangles = list(_triangles(groups, edges))
    for triple in triangles:
        for k, i, j in triple:
            requests[k].setdefault(i, None)
            requests[k].setdefault(j, None)
    return {k: inputs[k] for k in requests}, requests, triangles, counters, len(inputs)


def _windows(inputs, triangles):
    """Request the entire measured width, even when the next line contracts.

    Using only the shorter line's crop would drop part of the changed ink.
    All comparisons still require identical exposed backgrounds throughout.
    """
    windows = defaultdict(dict)
    for triple in triangles:
        boxes = [inputs[k]["ocr_lines"][j]["box_raw"] for k, _, j in triple]
        check(len({(x, y, v) for x, y, _, v in boxes}) == 1, "Detached variable print frame")
        window = ink.hull(boxes)
        for k, _, j in triple:
            windows[k][j] = ink.hull([windows[k].get(j, window), window])
    return windows


def _intersection(records):
    a, b, c, d = zip(*(r.box for r in records), strict=True)
    box = max(a), max(b), min(c), min(d)
    return box if all(ink.inside(r.proof["changed_box_px"], box) for r in records) else None


def _identical(records, box, off):
    first = records[0].patch(box, off=off)
    return all(np.array_equal(first, r.patch(box, off=off)) for r in records[1:])


def repeated(caps, entries):
    """Same original and removed caption. All three next lines change over equal paper."""
    box = _intersection(caps)
    if not box or not _identical(caps, box, False) or not _identical(caps, box, True):
        return None
    line = _intersection(entries)
    if not line or box[3] > line[1] or not _identical(entries, line, True):
        return None
    if any(np.array_equal(a.patch(line), b.patch(line)) for a, b in combinations(entries, 2)):
        return None
    return dict(caption_box_px=box, neighbor_box_px=line)


def ordinal(a, b):
    box = _intersection([a, b])
    if not box or not _identical([a, b], box, True):
        return None
    pixels = ink.difference(a.patch(box), b.patch(box))
    change = ink.bounds(pixels)
    if not change:
        return None
    x, y, u, v = change
    x0, y0, _, _ = box
    delta = (x + x0, y + y0, u + x0, v + y0)
    for left, top, right, bottom in (a.digits, b.digits):
        x1, y1 = max(0, left - x0), max(0, top - y0)
        x2, y2 = min(box[2], right) - x0, min(box[3], bottom) - y0
        if x1 >= x2 or y1 >= y2 or not cv2.countNonZero(pixels[y1:y2, x1:x2]):
            return None
    # Compare against the actual union, not the bounding rectangle of
    # two separated digit cells.
    for left, top, right, bottom in (a.digits, b.digits):
        pixels[max(0, top - y0) : bottom - y0, max(0, left - x0) : right - x0] = 0
    if cv2.countNonZero(pixels):
        return None
    return dict(common_box_px=box, ordinal_change_px=delta)


def _proofs(measured, triangles, packets):
    for triple in triangles:
        if not all(i in measured[k] and j in measured[k] for k, i, j in triple):
            continue
        caps = [measured[k][i] for k, i, _ in triple]
        entries = [measured[k][j] for k, _, j in triple]
        match = repeated(caps, entries)
        if match:
            yield (
                "repeat_under_neighbor_change",
                match,
                [
                    dict(page=k, caption=measured[k][i].proof, neighbor=measured[k][j].proof)
                    for k, i, j in triple
                ],
            )
    for seq in packets:
        if not all(i in measured[k] for k, i in seq):
            continue
        for a, b in combinations(seq, 2):
            left, right = (measured[k][i] for k, i in (a, b))
            match = ordinal(left, right)
            if match:
                yield (
                    "changing_ordinal",
                    match,
                    [
                        dict(
                            page=k, counter=measured[k][i].proof, digit_box_px=measured[k][i].digits
                        )
                        for k, i in (a, b)
                    ],
                )


def run(mode):
    check(mode in ("build", "verify"), "Unknown mode")
    modules = [
        sys.modules[__name__],
        ink,
        typography,
        inv,
        inv.invariance,
        frames,
        native,
        vectors,
        vectors_native,
    ]
    code = store.code(*modules)
    pages, db, vi, pairs = _inputs()
    inputs, requests, triangles, packets, opened = _plan(pages, db, vi, pairs)
    windows = _windows(inputs, triangles)
    held = Counter()
    measured = {}
    interventions = {}
    for k, query in sorted(requests.items()):
        results, reasons = ink.observe(db.selected[k], inputs[k], vi.get(k), query, windows[k])
        check(
            results.keys() | reasons.keys() == query.keys() and not results.keys() & reasons.keys(),
            "Incomplete interventions",
        )
        held.update(reasons.values())
        measured[k] = results
        interventions[k] = [
            dict(native_idx=i, status="visible_and_reversible" if i in results else reasons[i])
            for i in sorted(query)
        ]
    facts = defaultdict(dict)
    witnesses = []
    for kind, proof, members in _proofs(measured, triangles, packets):
        wid = len(witnesses)
        for item in members:
            k = item["page"]
            if kind == "changing_ordinal":
                i = item["counter"]["native_idx"]
                span = requests[k][i]
            else:
                i = item["caption"]["native_idx"]
                text = inputs[k]["ocr_lines"][i]["text"]
                span = (len(text) - len(text.lstrip()), len(text.rstrip()))
            facts[k].setdefault((i, span), dict(native_idx=i, span=span, kind=kind, witness=wid))
        witnesses.append(
            dict(
                index=wid,
                kind=kind,
                members=members,
                **proof,
                training_approved=False,
                transfer_approved=False,
            )
        )
    rows = []
    for k, p in sorted(pages.items()):
        rows.append(
            dict(
                sha256=k[0],
                page_index=k[1],
                owner=p["owner"],
                role=p["role"],
                split=p["split"],
                annotation_lane=p["annotation_lane"],
                native_record_sha256=p["native_record_sha256"],
                peer_evidence_sha256=p["evidence_sha256"],
                interventions=interventions.get(k, []),
                status="observed" if facts[k] else "abstain",
                facts=[facts[k][n] for n in sorted(facts[k])],
                caption_cleared=False,
                loss_mask=False,
                training_approved=False,
                transfer_approved=False,
            )
        )
    counts = dict(
        pages=len(rows),
        native_reads=opened,
        intervention_pages=len(requests),
        attempted_lines=sum(map(len, requests.values())),
        unresolved=held,
        triangles=len(triangles),
        counter_packets=len(packets),
        witnesses=len(witnesses),
        observed_pages=sum(bool(r["facts"]) for r in rows),
        observations=Counter(x["kind"] for r in rows for x in r["facts"]),
    )
    check(code == store.code(*modules), "Implementation changed")
    receipt = store.publish(
        mode,
        OUT,
        dict(pages=rows, witnesses=witnesses),
        code=code,
        counts=counts,
        transfer_approved=False,
        caption_cleared=False,
        parents=dict(invariance_membership=EVIDENCE),
        pdfium=str(pdf.PDFIUM_INFO),
        opencv=cv2.__version__,
        policy="Local recurrence or ordinal change only. Half-open Unicode offsets. "
        "No reuse, ownership, training, transfer, negative labels or document claims.",
    )
    return dict(receipt=receipt, counts=counts)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    print(json.dumps(run(parser.parse_args().mode)))
