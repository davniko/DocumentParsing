"""Private formatting and placement observations, conditional on R38 page proposals.

Use the fresh, matching outputs of typography, ink and resolution. A source
address, region ID, native line ID and half-open Unicode interval locate a
piece. No text is retained. All distances refer to the upright deskewed
canvas, in pixels. Insets are signed [left, top, right, bottom] distances
from the proposed region. Positive means inside. Edge quality is separate.

The order of detections is the extractor's input order. Within a cargo record
we also measure the proposed reading order. Neither order nor a spatial line
break establishes intentional wrapping, column membership or a logical row.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise
from unicodedata import category

from scripts.r38_supervision import controls, extents
from scripts.r38_supervision.store import address, check, encode, sha

from . import style_pdf, typography
from .resolution_evidence import _ARMS

_SIDES = ("left", "top", "right", "bottom")
_AXES = ("polygon_axis_only", "pdf_direction")


def _bind(page, p, t, ink, resolution, vector):
    typography._bind(page, p, vector)
    refs = resolution["refs"]
    group = p["split_binding"]
    key = page["source_sha256"], page["source_page_index"]
    check(
        address(group) == address(refs) == address(p["native_ref"]) == key
        and p["native_ref"]["pdf_id"] == page["pdf_id"]
        and p["native_ref"]["raster_sha256"] == page["raster_sha256"]
        and group["owner"] == vector["owner"]
        and group["use"] == page["use"] == "bill"
        and group["role"] == page["role"]
        and group["split"] == refs["split"] == page["split"] in ("train", "expansion")
        and group["disposition"] in _ARMS
        and _ARMS[group["disposition"]] == refs["arm"]
        and group["development_eligible"] is (refs["arm"] == "development")
        and all(group[k] == refs[k] for k in ("split_group_id", "isolation_group_id"))
        and all(row["training_approved"] is False for row in (group, t, ink, resolution))
        and resolution["reuse_approved"] is False
        and refs["logical_index"] == p["native_ref"]["logical_index"] == page["page_index"]
        and refs["native_record_sha256"]
        == p["native_ref"]["record_sha256"]
        == controls._raw_hash(page)
        and ink["proposal_sha256"]
        == refs["proposal_sha256"]
        == p["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"}))
        and p["primitive_sha256"] == sha(encode(vector)),
        "Detached or restricted style observation",
    )
    _, bounds, _ = extents._geometry(page)
    owners = typography._ownership(page["ocr_lines"], p["regions"])
    check([row["native_idx"] for row in t["lines"]] == sorted(owners), "Changed native order")
    for line in t["lines"]:
        i = line["native_idx"]
        region, parts = owners[i]
        check(
            region["id"] == line["id"]
            and region["orientation"] == line["orientation"]
            and bounds[i].tolist() == line["polygon_box_px"]
            and parts == [(part["span"], part["kind"]) for part in line["pieces"]],
            "Changed placement or ownership",
        )
    return refs


def _format(text):
    """Literal script and numeric punctuation, without interpreting a number as a fact."""
    counts = Counter()
    patterns = []
    pos = 0
    while pos < len(text):
        ch = text[pos]
        if ch.isdecimal():
            # A shape retains only decimal widths and intervening punctuation.
            # Dates, fractions, IDs and quantities may have identical shapes.
            j = pos
            shape = []
            while True:
                start = j
                while j < len(text) and text[j].isdecimal():
                    j += 1
                counts["decimal"] += j - start
                shape.append(j - start)
                if j + 1 >= len(text) or text[j] not in ".,:/-" or not text[j + 1].isdecimal():
                    break
                shape.append(text[j])
                counts["punctuation"] += 1
                j += 1
            if len(shape) > 1:
                patterns.append(dict(offset=pos, shape=shape))
            pos = j
            continue
        if ch.isupper():
            counts["uppercase"] += 1
        elif ch.islower():
            counts["lowercase"] += 1
        elif ch.istitle():
            counts["titlecase"] += 1
        elif ch.isspace():
            counts["space"] += 1
        elif category(ch).startswith("P"):
            counts["punctuation"] += 1
        else:
            counts["other"] += 1
        pos += 1
    check(counts.total() == len(text), "Character inventory mismatch")
    return dict(counts=dict(counts), numeric_shapes=patterns)


def _support(intervals, text, part, rid):
    """Attach the full interval evidence, never promoting a partially verified line."""
    a, b = part["span"]
    claims = []
    end = a
    for j, s in intervals:
        if s["start"] >= b or s["end"] <= a:
            continue
        check(
            end <= s["start"] < s["end"] <= b
            and not text[end : s["start"]].strip()
            and s["first"]["region_id"] == rid
            and (
                part["kind"] == "unresolved"
                or (
                    s["first"]["kind"] == ("entry" if part["kind"] == "entered" else "fixed")
                    and (s["first"]["start"], s["first"]["end"]) == (a, b)
                )
            ),
            "Overlapping or detached resolution intervals",
        )
        end = s["end"]
        claims.append((j, s))
    check(claims and not text[end:b].strip(), "Incomplete resolution evidence")
    # Keep disputed and derived material measurable in its original layer,
    # but separate from the distribution of undisputed proposed entries.
    held = part["kind"] == "unresolved" or any(
        s["ownership_status"] in {"disputed", "unresolved"}
        or s["placement_status"] in {"disputed", "unresolved"}
        or s["reasons"]
        for _, s in claims
    )
    return [j for j, _ in claims], held


def _dimensions(box, rect, orientation):
    if box is None:
        return None
    x, y, u, v = box
    x0, y0, u0, v0 = rect
    check(x < u and y < v, "Collapsed text extent")
    size = None
    if orientation in ("horizontal", "rotated_180"):
        size = [u - x, v - y]
    elif orientation in ("rotated_ccw_90", "rotated_cw_90"):
        size = [v - y, u - x]
    return dict(insets_px=[x - x0, y - y0, u0 - u, v0 - v], along_across_px=size)


def _transition(before, after):
    """Project start and perpendicular interval in a common reading frame."""
    a, b = before["native_idx"], after["native_idx"]
    result = dict(source=a, target=b, step_px=None, gap_px=None)
    if before["orientation"] != after["orientation"] or any(
        line["axis_status"] not in _AXES for line in (before, after)
    ):
        return result

    def oriented(line):
        x, y, u, v = line["polygon_box_px"]
        return (x, y, v) if line["orientation"] == "horizontal" else (-v, x, u)

    start, top, bottom = oriented(before)
    next_start, next_top, _ = oriented(after)
    result.update(step_px=[next_start - start, next_top - top], gap_px=next_top - bottom)
    return result


def _region(page, r, space, lines, state):
    edges = [r["edge_details"][side]["status"] for side in _SIDES]
    check(
        space["region_id"] == r["id"] == state["region_id"]
        and all(r[k] == state["first"][k] for k in ("semantic_role", "orientation", "region_kind"))
        and space["observed_edges"] == edges.count("observed"),
        "Detached ink or placement evidence",
    )
    rect = []
    for j, side in enumerate(_SIDES):
        edge = r["edge_details"][side]
        rect.append(
            edge["canonical_px"]
            if edges[j] == "observed"
            else r["box_norm_raw_vlm"][j] * page["deskew_wh"][j % 2]
        )
    ids = sorted(int(i) for i in r["ownership_confidence_mask"])
    tags = {part["kind"] for i in ids for part in lines[i]["pieces"]}
    if "entered" in tags:
        occupancy = "entered_proposed"
    elif "unresolved" in tags:
        occupancy = "unresolved"
    elif tags:
        occupancy = "fixed_only_proposed"
    else:
        occupancy = "no_nonblank_assigned"
    if all(e == "no_supported_rule" for e in edges):
        enclosure = "no_supported_rule"
    elif all(e == "observed" for e in edges):
        enclosure = "four_supported_rules"
    elif all(e in {"no_supported_rule", "observed"} for e in edges):
        enclosure = "partial_rule_support"
    else:
        enclosure = "uncertain"
    return dict(
        region_id=r["id"],
        role=r["semantic_role"],
        resolution_status=state["status"],
        bounds_px=rect,
        edge_status=edges,
        enclosure=enclosure,
        occupancy=occupancy,
        vacancy_status=space["status"],
        vacancy_px=space["vacancy_px"],
        native_ids=ids,
        steps=[_transition(lines[i], lines[j]) for i, j in pairwise(ids)],
    )


def _profile(counts):
    cased = counts["uppercase"] + counts["lowercase"] + counts["titlecase"]
    return dict(
        characters=counts.total(),
        counts=dict(counts),
        uppercase_fraction=counts["uppercase"] / cased if cased else None,
    )


def analyze(page, proposal, type_evidence, ink_evidence, resolution, vector):
    """Measure one successful page from a permitted bill annotation lane.

    Pass Corpus.page, the sealed proposal, typography.analyze, ink.analyze,
    resolution.analyze and the same VectorIndex.get result used for typography.
    The caller keeps failures/unrequested pages in the review inventory.

    Pieces have the same ordering as typography.lines and its pieces. A mixed
    detection has one polygon, never divided pro rata. An uncrossed PDF run
    can separately support each fragment. Object origin and em basis describe
    the PDF operator, not a measured ink baseline. Step is [change in leading
    coordinate, change in row start]. Gap is signed clearance after the first
    detection. An interrupted or reversed sequence is retained as observed.
    Numeric shape offsets are relative to the piece. Uppercase fractions use
    only Unicode upper, lower and titlecase characters. No document fingerprint,
    formatting policy, negative occupancy, reusable text or shipment claim.
    """
    p, t, ink = proposal, type_evidence, ink_evidence
    refs = _bind(page, p, t, ink, resolution, vector)
    lines = {row["native_idx"]: row for row in t["lines"]}
    regions = [
        _region(page, r, space, lines, state)
        for r, space, state in zip(p["regions"], ink["regions"], resolution["regions"], strict=True)
    ]
    rects = {r["region_id"]: r["bounds_px"] for r in regions}
    intervals = defaultdict(list)
    for n, s in enumerate(resolution["spans"]):
        intervals[s["native_idx"]].append((n, s))
    check(intervals.keys() == lines.keys(), "Detached interval inventory")
    transform = style_pdf.display(page, vector)
    used = set()
    pieces = []
    totals = {k: Counter() for k in ("fixed", "entered", "held")}
    for i, line in lines.items():
        text = page["ocr_lines"][i]["text"]
        style_pdf.verify_runs(line, text, vector, used)
        rect = rects[line["id"]]
        orientation = line["orientation"] if line["axis_status"] in _AXES else None
        for part in line["pieces"]:
            chars = text[slice(*part["span"])]
            indices, held = _support(intervals[i], text, part, line["id"])
            fmt = _format(chars)
            totals["held" if held else part["kind"]].update(fmt["counts"])
            pdf = style_pdf.observe(part, line["runs"], text, vector, transform)
            # A detection-level rectangle cannot locate its individual children.
            box = line["polygon_box_px"] if len(line["pieces"]) == 1 else None
            pieces.append(
                dict(
                    native_idx=i,
                    region_id=line["id"],
                    span=list(part["span"]),
                    kind=part["kind"],
                    resolution_intervals=indices,
                    held=held,
                    format=fmt,
                    detection=_dimensions(box, rect, orientation),
                    pdf=_dimensions(part["pdf_box_px"], rect, line["pdf_direction"]),
                    **pdf,
                )
            )
    style_pdf.verify_geometry(page, vector, t["lines"])
    records = []
    for j, r in enumerate(p["cargo_logical_records"]):
        ids = r["line_ids"]
        records.append(
            dict(
                record_index=j,
                native_ids=list(ids),
                steps=[_transition(lines[i], lines[k]) for i, k in pairwise(ids)],
            )
        )
    return dict(
        refs=refs,
        exposed=p["stratum"] == "exposed",
        deskew_wh=page["deskew_wh"],
        deskewed_bgr_sha256=ink["deskewed_bgr_sha256"],
        primitive_sha256=p["primitive_sha256"],
        regions=regions,
        pieces=pieces,
        records=records,
        profiles={k: _profile(v) for k, v in totals.items()},
        clerk_style_fingerprint=None,
        training_approved=False,
        reuse_approved=False,
    )
