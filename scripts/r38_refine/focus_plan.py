"""Private ranking of specific questions for a fresh local visual reading.

The bands span a whole visual row, for competing columns and caption continuity.
Budget one page job at most, 12 complete native lines and four section judgments
(two local comparisons), at most three bands exposing at most a third of the page.
This is an inspection budget, never a confidence threshold. On the 205 prior
pages a pilot on suspected fixed, header, mixed and unresolved lines in native
order placed 1,624 / 1,782 / 1,768 checks with 1 / 2 / 3 median line thicknesses
of context per side. The two-line choice covered the most with median 19.2%
area. The production selector prioritizes disagreements and keeps peers together.

Priority tiers, high to low, are observed disagreement or outside center (3),
unresolved assignment, duplicate or dynamic indicator (2), and preventive
screening (1). Break page ties within tier by the larger fraction of all nonblank
lines or all regions at that tier. Absolute document length gets no bonus.
Within each page prioritize overlapping same-tier questions per target, peers
before lines before single sections on exact ties. Reconsider declined windows
after adjacent bands have merged. Retain all unasked targets for follow-up.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median

import numpy as np

from scripts.r38_supervision.reader_schema import CARGO_ROLES, REPEATABLE, TABLE_ROLES
from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import resolution

MAX_LINES = 12
MAX_REGIONS = 4
MAX_BANDS = 3
AREA_DENOMINATOR = 3
KEY = "targeted_visual_v1"


def authorize(page, proposal, authority):
    group = proposal["split_binding"]
    key = page["source_sha256"], page["source_page_index"]
    check(
        address(authority) == address(group) == key
        and all(authority[k] == v for k, v in group.items())
        and authority["annotation_eligible"] is True
        and authority["annotation_lane"] in {"development", "known_form", "sparse_review"}
        and authority["transfer_approved"] is authority["training_approved"] is False
        and authority["limited_review_eligible"]
        is authority["raster_only"]
        is page["raster_only"]
        is False
        and not authority["annotation_holds"]
        and not authority["shipment_boundaries"]
        and authority["use"] == page["use"] == "bill"
        and authority["split"] == page["split"] in ("train", "expansion")
        and authority["pdf_id"] == page["pdf_id"]
        and authority["logical_index"] == page["page_index"]
        and authority["raster_sha256"] == page["raster_sha256"],
        "Ineligible focused bill annotation",
    )


def _signals(page, p, analysis):
    """Use discrepancies in raw proposals. Never target by private historical occurrence."""
    lines = defaultdict(dict)
    sections = defaultdict(dict)
    index = {r["id"]: r for r in p["regions"]}
    pairs = set()
    for part in analysis["spans"]:
        i, a, b = part["native_idx"], part["first"], part["second"]
        if b:
            if a["region_id"] != b["region_id"]:
                lines[i]["moved"] = 3
            if (a["kind"] == "fixed") != (
                b["kind"] in {"fixed", "issuer"}
            ) and "unresolved" not in {a["kind"], b["kind"]}:
                lines[i]["ownership_disagreement"] = 3
            if (a["start"], a["end"]) != (b["start"], b["end"]):
                lines[i]["split_disagreement"] = 3
            if b["kind"] in {"counter", "status", "notice"}:
                lines[i]["packet_dependent"] = 2
            if b["kind"] == "unresolved":
                lines[i]["unresolved"] = 2
    for s in analysis["regions"]:
        rid = s["region_id"]
        old = index[rid]
        role = old["semantic_role"]
        if s["fields"]["semantic_role"] == "disputed":
            sections[rid]["role_disagreement"] = 3
        if s["fields"]["semantic_role"] == "unresolved":
            sections[rid]["unresolved"] = 2
        if role not in REPEATABLE and s["first_same_role"]:
            sections[rid]["duplicate"] = 2
            pairs.add(tuple(sorted((rid, s["first_same_role"][0]))))
        if s["second"]:
            new = s["second"]
            if new["peer"]:
                pairs.add(tuple(sorted((rid, new["peer"]))))
                sections[rid]["peer"] = 2
                sections[new["peer"]]["peer"] = 2
            if new["instance"] in {"compound", "artifact", "unresolved"}:
                sections[rid]["physical_scope"] = 2
        for i in old["unresolved_line_ids"]:
            lines[i]["unresolved"] = 2
        for i in old["mixed_line_ids"]:
            lines[i]["mixed"] = 2
        if role in TABLE_ROLES:
            grouped = {i for group in old["table_column_headers"] for i in group}
            for i in old["static_line_ids"] + old["mixed_line_ids"]:
                lines[i]["header"] = 1 if i in grouped and old["table_columns_resolved"] else 2
        for i in old["static_line_ids"]:
            digits = any(c.isdigit() for c in page["ocr_lines"][i]["text"])
            if role == "page_number":
                lines[i]["page_indicator"] = 2
            if role in CARGO_ROLES or role in {
                "signature",
                "bl_number",
                "booking_ref",
                "other_static_box",
            }:
                lines[i]["fixed_in_fillable_or_other"] = 2 if digits else 1
            if digits and old["region_kind"] != "legal_clause":
                lines[i]["numeric_fixed"] = 1
    for spill in p["extent_audit"]["spill_measurements"]:
        if any(spill["center_spill_px"]):
            lines[spill["native_idx"]]["outside_center"] = 3
    return lines, sections, pairs


def _bands(ys, h):
    merged = []
    for y0, y1 in sorted(ys):
        if merged and y0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], y1))
        else:
            merged.append((y0, y1))
    if len(merged) > MAX_BANDS or AREA_DENOMINATOR * sum(b - a for a, b in merged) > h:
        return None
    return merged


def _choose(lines, regions, signals, size):
    by_line, by_region, pairs = signals
    width, height = size
    padding = 2 * median(min(x2 - x1, y2 - y1) for x1, y1, x2, y2 in lines.values())

    def clip(a, b):
        return max(0, math.floor(a - padding)), min(height, math.ceil(b + padding))

    support = {i: clip(box[1], box[3]) for i, box in lines.items()}
    ordered = []
    for r in regions:
        rid = r["id"]
        top, bottom = r["box_norm_canonical"][1::2]
        native = [
            i for name in ("static", "clerk", "mixed", "unresolved") for i in r[name + "_line_ids"]
        ]
        # Include the sighted upper mark of a section. A cropped box cannot
        # establish a whole-cell boundary, and can never certify an empty cell.
        topmost = min(
            (i for i in native if lines[i][1] < bottom * height and lines[i][3] > top * height),
            key=lambda i: (lines[i][1], lines[i][0], i),
            default=None,
        )
        support[rid] = (
            support[topmost] if topmost is not None else clip(top * height, bottom * height)
        )
    for pair in sorted(pairs):
        tier = max(max(by_region[rid].values()) for rid in pair)
        ordered.append((-tier, 0, tuple(pair)))
    for i, signals_for_id in by_line.items():
        ordered.append((-max(signals_for_id.values()), 1, (i,)))
    for rid, signals_for_id in by_region.items():
        ordered.append((-max(signals_for_id.values()), 2, (rid,)))

    by_tier = defaultdict(list)
    for group in (by_line, by_region):
        for token, reasons in group.items():
            by_tier[max(reasons.values())].append(support[token])

    def rank(row):
        neg_tier, category, targets = row
        intervals = [support[t] for t in targets]
        overlap = sum(any(a < hi and b > lo for lo, hi in intervals) for a, b in by_tier[-neg_tier])
        return neg_tier, -overlap / len(targets), category, targets

    selected = set()
    windows = []
    order = sorted(ordered, key=rank)
    while True:
        prior = len(selected)
        for _, _, targets in order:
            if set(targets) <= selected:
                continue
            union = selected.union(targets)
            n = sum(isinstance(t, int) for t in union)
            if n > MAX_LINES or len(union) - n > MAX_REGIONS:
                continue
            candidate = _bands(windows + [support[t] for t in targets], height)
            if candidate:
                windows = candidate
                selected = union
        if len(selected) == prior:
            break

    ids = sorted(t for t in selected if isinstance(t, int))
    zones = sorted(t for t in selected if isinstance(t, str))
    tier = max(
        (max((by_line if isinstance(t, int) else by_region)[t].values()) for t in selected),
        default=0,
    )
    share = max(
        sum(max(v.values()) == tier for v in group.values()) / n
        for group, n in ((by_line, len(lines)), (by_region, len(regions)))
    )
    return dict(
        line_ids=ids,
        region_ids=zones,
        crops=[[0, a, width, b] for a, b in windows],
        priority=(tier - 1 + share) / 3 if tier else 0,
        tier=tier,
        line_signals={str(k): v for k, v in sorted(by_line.items())},
        region_signals=dict(sorted(by_region.items())),
        unasked_lines=sorted(by_line.keys() - selected),
        unasked_regions=sorted(by_region.keys() - selected),
    )


def plan(page, proposal, review, proofs, authority):
    """One deterministic private job per eligible page. Empty jobs are ineligible to send."""
    authorize(page, proposal, authority)
    analysis = resolution.analyze(page, proposal, review, proofs)
    check(analysis["refs"]["arm"] == authority["annotation_lane"], "Changed annotation lane")
    lines = {r["native_idx"]: r["box_deskewed"] for r in page["ocr_lines"] if r["text"].strip()}
    # The source record hash pins only raw geometry. Check the upright projection too.
    raw = np.array([page["ocr_lines"][i]["box_raw"] for i in lines])
    m = np.asarray(page["deskew_M_fwd"])
    corners = raw[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2) @ m[:, :2].T + m[:, 2]
    boxes = np.concatenate((corners.min(axis=1), corners.max(axis=1)), axis=1)
    check(np.allclose(boxes, list(lines.values()), atol=1e-5, rtol=0), "Detached focus geometry")
    selected = _choose(
        lines, proposal["regions"], _signals(page, proposal, analysis), page["deskew_wh"]
    )
    frames = sha(encode(lines))
    job = dict(
        protocol=KEY,
        selection=PARENT,
        sha256=page["source_sha256"],
        page_index=page["source_page_index"],
        raster=page["raster_sha256"],
        native=proposal["native_ref"]["record_sha256"],
        frames=frames,
        proposal_sha256=proposal["proposal_sha256"],
        arm=authority["annotation_lane"],
        authority_sha256=sha(encode(authority)),
        review_sha256=analysis["refs"]["review_sha256"],
        training_approved=False,
        **selected,
    )
    job["job_sha256"] = sha(encode(job))
    return job
