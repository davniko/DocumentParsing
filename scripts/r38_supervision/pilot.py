"""Offline diagnostic on the selected intersection of the historical 12-case probe.

Run with the Paddle environment and PYTHONPATH=.:src. No provider, generation,
response conversion or training approvals. All three rectangles for a line use
the same cached ownership and the same verified upright native observation.
The physical measurements cannot improve the historical reader's semantics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from . import history, history_evidence, reader, reader_schema, store
from .store import check, encode, sha

OUT = store.ROOT / "pilot"
PROBE = Path("artifacts/step1-gap-probes")
# H13 was an unassigned rider. The other unselected page in the 24-page
# benchmark was never in the 12-case probe. Do not load either or its panel.
CASES = ("G01", "G03", "G05", "G10", "H01", "H02", "H04", "H05", "H06", "H09", "H10")
# Ordered artifact hashes, R37 addresses and raster digests, see cases().
PANEL_PIN = "abc8ca5aec1b41ede15c2baa2f4158787cb21a941e0b38e8b57d3d16f3a6b56d"
TOLERANCE = 0.012  # The historical scorer's allowance on each normalized axis.
STAGES = ("raw", "historical", "current")


def same_input(page, cached):
    lines = [
        dict(native_idx=x["native_idx"], text=x["text"], box=x["box_deskewed"])
        for x in page["ocr_lines"]
        if x["text"].strip()
    ]
    return (
        page["deskew_wh"] == cached["img_wh"]
        and page["deskew_applied"] == cached["deskewed_input"]
        and page["optical_skew_deg"] == cached["skew_deg"]
        and len(lines) == cached["n_native_lines"]
        and lines == cached["native_lines"]
    )


def cases(db, transforms):
    """Match complete native observations. A shape match alone is ambiguous on G01."""
    from . import frames

    inputs, pins = {}, {}
    for tag in CASES:
        (path,) = (PROBE / "gaps125_canonical_vlm").glob(f"{tag}_*.json")
        before = (PROBE / "gaps23_pixel_verified" / (path.stem + "_verified.json")).read_bytes()
        raw = path.read_bytes()
        cached, old = json.loads(raw), json.loads(before)
        check(path.stem == cached["tag"] == old["tag"], "Wrong historical case")
        matches = []
        for k, p in db.selected.items():
            f = transforms[k]
            if (
                p["split"] == "train"
                and p["use"] == "bill"
                and p["role"] in ("F", "L")
                and p["nonblank_lines"] == cached["n_native_lines"]
                and f["deskew_wh"] == cached["img_wh"]
                and f["optical_skew_deg"] == cached["skew_deg"]
            ):
                candidate = frames.aligned(db.get(k), f)
                if same_input(candidate, cached):
                    matches.append((k, candidate))
        check(len(matches) == 1, f"No unique verified native match for {tag}")
        key, page = matches[0]
        inputs[tag] = key, page, cached["parsed"], old
        pins[tag] = [sha(raw), sha(before), key, page["raster_sha256"]]
    check(
        len({k for k, *_ in inputs.values()}) == len(CASES) and sha(encode(pins)) == PANEL_PIN,
        "Diagnostic population or historical inputs changed",
    )
    return inputs


def line_owners(page, regions):
    """Require a total partition before counting containment or historical hits."""
    check(
        all(
            type(x["native_idx"]) is int and x["native_idx"] == j
            for j, x in enumerate(page["ocr_lines"])
        ),
        "Missing or renumbered native slot",
    )
    nonblank = {x["native_idx"] for x in page["ocr_lines"] if x["text"].strip()}
    owners = {}
    for r in regions:
        for cls in ("static", "clerk", "mixed"):
            for i in r[cls + "_line_ids"]:
                check(type(i) is int and i in nonblank and i not in owners, "Bad line assignment")
                owners[i] = (cls, r)
    check(nonblank and owners.keys() == nonblank, "Incomplete line assignment")
    return owners


def geometry(page, owners, regions, field):
    """Independent pooled-line numerators. Degenerate historical boxes stay in scope."""
    w, h = page["deskew_wh"]
    boxes, invalid, planar = {}, [], []
    for r in regions:
        b = r[field]
        check(
            len(b) == 4 and all(math.isfinite(x) and 0 <= x <= 1 for x in b),
            "Invalid normalized coordinates",
        )
        check(r["id"] not in boxes, "Repeated region")
        boxes[r["id"]] = b
        if b[2] <= b[0] or b[3] <= b[1]:
            invalid.append(r["id"])
        elif "margin_sidebar" not in (r["region_kind"], r["semantic_role"]):
            planar.append((b, (b[2] - b[0]) * (b[3] - b[1])))
    smaller = iou = 0
    for (a, aa), (b, ab) in combinations(planar, 2):
        overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )
        smaller += overlap > 0.05 * min(aa, ab)
        iou += overlap > 0.01 * (aa + ab - overlap)
    strict, tolerant = set(), set()
    for i, (_, r) in owners.items():
        a, b, c, d = boxes[r["id"]]
        x, y, u, v = page["ocr_lines"][i]["box_deskewed"]
        overflow = max(a - x / w, b - y / h, u / w - c, v / h - d)
        if overflow > 0:
            strict.add(i)
        if overflow > TOLERANCE:
            tolerant.add(i)
    counts = dict(
        strict_spills=len(strict),
        tolerant_spills=len(tolerant),
        below_92pct=int(100 * (len(owners) - len(tolerant)) < 92 * len(owners)),
        collapsed=len(invalid),
        lines_in_collapsed=sum(r["id"] in invalid for _, r in owners.values()),
        overlaps_gt5pct_smaller=smaller,
        overlaps_iou_gt1pct=iou,
    )
    return counts, {"strict": strict, "tolerant": tolerant}


def comparison(page, owners, parsed, old, measured):
    raw = parsed["regions"]
    for snapshot in (old, measured):
        check(len(raw) == len(snapshot["regions"]), "Changed region count")
        for r, s in zip(raw, snapshot["regions"], strict=True):
            check(
                all(r[k] == s[k] for k in ("id", "semantic_role", "region_kind", "orientation"))
                and [x / 1000 for x in r["box_1000"]] == s["box_norm_raw_vlm"],
                "Detached historical region",
            )
    counts, ids = {}, {}
    for stage, snapshot in zip(STAGES, (old, old, measured), strict=True):
        field = "box_norm_raw_vlm" if stage == "raw" else "box_norm_canonical"
        counts[stage], ids[stage] = geometry(page, owners, snapshot["regions"], field)
    audit = measured["pixel_audit"]
    check(
        audit["nonblank_lines"] == len(owners)
        and audit["tolerance_norm"] == TOLERANCE
        and sorted(audit["strict_spills"]) == sorted(ids["current"]["strict"])
        and sorted(audit["post_snap_spills"]) == sorted(ids["current"]["tolerant"])
        and old["post_snap_full_in_pct"]
        == round(100 * (len(owners) - len(ids["historical"]["tolerant"])) / len(owners), 2),
        "Independent containment replay disagrees",
    )
    transitions = {}
    for stage in ("raw", "historical"):
        for tolerance, ref in ids[stage].items():
            now = ids["current"][tolerance]
            transitions[f"{stage}_{tolerance}_recovered"] = sorted(ref - now)
            transitions[f"{stage}_{tolerance}_new_spills"] = sorted(now - ref)
    return counts, transitions


def history_index():
    info = store.manifest(history.OUT, [history, history_evidence])
    check(info["use"] == "review_after_blind_read_only", "Unexpected history permission")
    index = {}
    for table in history.TABLES:
        for item in store.table(history.OUT, table + ".jsonl", info["files"]):
            check(
                item["training_approved"] is False and item["loss_mask"] is False,
                "Unexpected history grant",
            )
            key = item["sha256"]
            if table == "sources":
                check(key not in index, "Duplicate history source")
                index[key] = dict(source=item, identifiers=[], edits=[])
            else:
                index[key][table].append(item)
    return index


def history_checks(selected, page, owners, evidence):
    """Separate privacy edit locations, corroborated identifier controls and weak hints."""
    source = evidence["source"]
    index = selected["page_index"]
    (match,) = [p for p in source["pages"] if p["page_index"] == index]
    check(
        source["sha256"] == selected["sha256"] == page["source_sha256"]
        and source["split"] == selected["split"]
        and all(match[k] == selected[k] for k in ("page_sha256", "owner", "role"))
        and index == page["source_page_index"]
        and source["edit_count"] == len(evidence["edits"])
        and source["identifier_count"] == len(evidence["identifiers"]),
        "Historical evidence mismatch",
    )

    def local_spans(occ):
        for span in occ["spans"]:
            if span["page_index"] != index:
                continue
            i, start, end = (span[k] for k in ("native_idx", "start", "end"))
            check(
                occ["owner"] == selected["owner"]
                and i in owners
                and 0 <= start < end <= len(page["ocr_lines"][i]["text"]),
                "Detached historical span",
            )
            yield i, start, end

    counts = Counter()
    conflicts, bill_roles = set(), set()
    for edit in evidence["edits"]:
        for i, start, end in local_spans(edit):
            cls, r = owners[i]
            counts["edit_spans"] += 1
            if cls == "mixed":
                (split,) = [s for s in r["mixed_line_splits"] if s["line_id"] == i]
                text = page["ocr_lines"][i]["text"]
                pair = reader._split_spans(text, split["static_text"], split["clerk_text"])
                check(pair is not None, "Ambiguous split on a historical edit")
                lo, hi = pair[1]
                inside = lo <= start < end <= hi
            else:
                inside = cls == "clerk"
            if not inside:
                conflicts.add(i)
                counts["edit_spans_outside_clerk"] += 1
    for item in evidence["identifiers"]:
        strong = item["version"] == "r34_anonymized" and item["corroborated_control"]
        for occ in item["occurrences"]:
            for i, _, _ in local_spans(occ):
                if strong:
                    counts["corroborated_identifier_spans"] += 1
                    if item["kind"] == "bill":
                        bill_roles.add(owners[i][1]["semantic_role"])
                else:
                    counts["other_identifier_spans"] += 1
    counts["bill_control_without_bl_role"] = int(bool(bill_roles) and "bl_number" not in bill_roles)
    return dict(
        version=source["version"],
        counts=counts,
        edit_conflict_lines=sorted(conflicts),
        bill_control_roles=sorted(bill_roles),
    )


def physical_evidence(measured):
    """Count corroboration, including ambiguous or unmeasurable cases."""
    audit = measured["pixel_audit"]
    check(
        audit["vectors_supplied"] is True and type(audit["wired_cells"]) is int,
        "Missing physical witness",
    )
    counts = Counter(wired_candidates=audit["wired_cells"], shared_groups=audit["shared_groups"])
    for region in measured["regions"]:
        witnesses = region["corroboration"]
        if "wired" in witnesses:
            counts["regions_with_wired_intersection"] += 1
            counts["regions_with_wired_iou_gt_half"] += witnesses["wired"]["iou"] > 0.5
        for edge in region["edge_details"].values():
            counts["border_" + edge["status"]] += 1
            if "corroborated_pt" in edge:
                counts["vector_corroborated_sides"] += 1
                counts["vector_reweighted_sides"] += edge["weight"] != edge["raster_weight"]
    for entries in audit["table_evidence"].values():
        for entry in entries:
            for side in ("header", "body"):
                counts["divider_" + entry[side]["status"]] += 1
    return counts


def evaluate(tag, selected, page, parsed, old, image, vector, wired, evidence):
    from . import pixels

    owners = line_owners(page, parsed["regions"])
    semantic = reader.audit_content(page, parsed)
    d = semantic["diagnostics"]
    check(d["mixed_split_count"] == d["exact_mixed_split_count"], "Inexact historical split")
    record_ids = {i for item in parsed["cargo_logical_records"] for i in item["line_ids"]}
    d["record_ids_outside_entered_cargo"] = len(record_ids) - d["recorded_cargo_count"]
    d["missing_cargo_ids"] = d["entered_cargo_count"] - d["recorded_cargo_count"]
    d["empty_records_with_entered_cargo"] = int(not record_ids and d["entered_cargo_count"] > 0)
    d["native_blank_slots"] = len(page["ocr_lines"]) - len(owners)
    d["over_120_characters"] = sum(len(x["text"]) > 120 for x in page["ocr_lines"])
    measured = pixels.measure_page(
        image, page, parsed["regions"], dpi=page["effective_dpi"], vectors=vector, wired=wired
    )
    geometry_counts, transitions = comparison(page, owners, parsed, old, measured)
    historical = history_checks(selected, page, owners, evidence)
    gates = reader.post_snap_reasons(measured)
    now = geometry_counts["current"]
    check(
        sum(g.startswith("post_snap_overlap:") for g in gates) == now["overlaps_gt5pct_smaller"]
        and ("post_snap_containment_below_92pct" in gates) == bool(now["below_92pct"]),
        "Independent physical gates disagree",
    )
    return dict(
        tag=tag,
        sha256=selected["sha256"],
        page_index=selected["page_index"],
        selected_role=selected["role"],
        proposed_role=parsed["page_role"],
        region_count=len(parsed["regions"]),
        content=semantic,
        geometry=geometry_counts,
        transitions=transitions,
        history=historical,
        physical=physical_evidence(measured),
        post_snap=gates,
        review=dict(
            frame=page["review_reasons"],
            vector=vector["review_reasons"],
            pixel=measured["review_reasons"],
        ),
        measurement_sha256=sha(encode(measured)),
        training_approved=False,
    )


def summary(rows):
    counts = Counter(pages=len(rows))
    total = defaultdict(Counter)
    for r in rows:
        counts["regions"] += r["region_count"]
        counts["content_error_pages"] += bool(r["content"]["errors"])
        counts["content_review_pages"] += bool(r["content"]["review_reasons"])
        counts["post_snap_review_pages"] += bool(r["post_snap"])
        for source, reasons in r["review"].items():
            counts[source + "_review_pages"] += bool(reasons)
        for stage, counters in r["geometry"].items():
            total[stage].update(counters)
            counts[stage + "_collapsed_pages"] += bool(counters["collapsed"])
        total["transitions"].update({k: len(v) for k, v in r["transitions"].items()})
        total["content"].update(r["content"]["diagnostics"])
        total["history"].update(r["history"]["counts"])
        total["physical"].update(r["physical"])
    return dict(counts=counts, **total)


def run(mode):
    import cv2
    import numpy as np

    from . import cells, deskew, frames, native, pixels, pixels_lines, pixels_support, vectors

    cv2.setNumThreads(1)
    modules = (sys.modules[__name__], reader, reader_schema, pixels, pixels_lines, pixels_support)
    sources = (native, frames, vectors, cells, history)

    def dependencies():
        return dict(
            code=store.code(*modules),
            receipts={m.OUT.name: sha((m.OUT / "summary.json").read_bytes()) for m in sources},
            opencv=cv2.__version__,
            numpy=np.__version__,
        )

    pins = dependencies()
    db = native.NativeIndex()
    inputs = cases(db, frames.records())
    artwork = vectors.VectorIndex()
    proposals = cells.records()
    locations = history_index()
    rows = []
    for tag, (key, page, parsed, old) in inputs.items():
        p = db.selected[key]
        rows.append(
            evaluate(
                tag,
                p,
                page,
                parsed,
                old,
                deskew.rectify(frames.image(p), page),
                artwork.get(key),
                proposals[key]["candidates"],
                locations[key[0]],
            )
        )
    check(pins == dependencies(), "Pilot dependencies changed during replay")
    result = summary(rows)
    digest = store.publish(
        mode,
        OUT,
        dict(pages=rows),
        **pins,
        panel_pin=PANEL_PIN,
        use="historical_diagnostic_only",
        excluded=["H13"],
        tolerance_norm=TOLERANCE,
        aggregate=result,
    )
    print(json.dumps(dict(receipt=digest, aggregate=result), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    run(parser.parse_args().mode)
