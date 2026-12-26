"""Field-level OCR and PDF evidence for R38 bills, without text reuse.

The caller supplies the pinned audit measurement or a fresh Evidence.measure
result. The audit verifies the PDF primitives. Here we rebind their references to
native indices, half-open Unicode intervals and observed boxes. Object indices
refer to the page's primitive payload, font indices to its font table, and
line, piece and proof indices respectively to typography.lines, style.pieces
and semantic.refs.proof_spans. No claim about the field a string denotes, its
owner, underlying PDF bytes, paint visibility, rendering proxy or page font.
"""

from __future__ import annotations

import math
from collections import Counter
from statistics import median
from typing import get_args

from scripts.r38_supervision import controls, extents, projection
from scripts.r38_supervision.store import address, check, encode, sha

from . import style, typography
from .adjudicate_schema import Kind
from .resolution_evidence import _ARMS

_KINDS = set(get_args(Kind))
_STATIONERY = {"fixed", "issuer"}
_SUPPORTED = {"horizontal", "rotated_ccw_90"}


def _bind(row, p, page):
    group = p["split_binding"]
    ref = p["native_ref"]
    arm = _ARMS.get(group["disposition"])
    check(
        address(group)
        == address(ref)
        == address(row)
        == (page["source_sha256"], page["source_page_index"])
        and row["logical_index"] == ref["logical_index"] == page["page_index"]
        and row["pdf_id"] == ref["pdf_id"] == page["pdf_id"]
        and row["stage_status"] == p["stage_status"]
        and group["split"] == page["split"] in ("train", "expansion")
        and group["role"] == page["role"]
        and group["use"] == page["use"] == "bill"
        and group["development_eligible"] is (arm == "development")
        and arm == row["annotation_lane"]
        and arm is not None
        and all(x["training_approved"] is False for x in (p, page, group, row))
        and ref["raster_sha256"] == page["raster_sha256"]
        and ref["record_sha256"] == controls._raw_hash(page)
        and all(page[k] == p[k] for k in page if k not in ("ocr_lines", "review_reasons"))
        and row["proposal_sha256"]
        == p["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"})),
        "Detached or restricted style audit",
    )
    if row["stage_status"] == "reader_failed":
        check(
            p["reader_errors"]
            and p["regions"] is None
            and all(row[k] is None for k in ("ink", "style", "semantic", "typography")),
            "Missing reader failure mask",
        )
        return
    s, t, m = row["semantic"], row["typography"], row["style"]
    refs = s["refs"]
    check(
        p["regions"]
        and not p["reader_errors"]
        and all(x["training_approved"] is False for x in (s, t, m, row["ink"]))
        and s["reuse_approved"] is m["reuse_approved"] is False
        and m["refs"] == refs
        and address(refs) == address(row)
        and refs["native_record_sha256"] == ref["record_sha256"]
        and refs["proposal_sha256"] == row["ink"]["proposal_sha256"] == p["proposal_sha256"]
        and refs["logical_index"] == row["logical_index"]
        and refs["arm"] == arm
        and all(group[k] == refs[k] for k in ("split", "split_group_id", "isolation_group_id"))
        and m["deskew_wh"] == page["deskew_wh"]
        and m["deskewed_bgr_sha256"] == row["ink"]["deskewed_bgr_sha256"]
        and m["primitive_sha256"] == p["primitive_sha256"],
        "Detached style measurement",
    )


def _fragment(runs, start, end):
    selected = [r for r in runs if r["span"][0] < end and start < r["span"][1]]
    box = None
    if not selected:
        status = "unmatched"
    elif any(a < start or b > end for a, b in (r["span"] for r in selected)):
        status = "cross_boundary_run"
    else:
        status = "observed"
        x, y, u, v = zip(*(r["box_px"] for r in selected), strict=True)
        box = [min(x), min(y), max(u), max(v)]
    return dict(status=status, object_indices=[r["object_index"] for r in selected], box_px=box)


def _line(line, text, parts, pieces, first, nfonts, seen, counts):
    runs = line["runs"]
    end = 0
    check(
        bool(runs) == (line["pdf_status"] == "exact_sequence")
        and bool(runs) == (line["pdf_direction"] is not None)
        and len(parts) == len(line["pieces"]),
        "Changed PDF run inventory",
    )
    for run in runs:
        n = run["object_index"]
        a, b = run["span"]
        x, y, u, v = run["box_px"]
        check(
            type(n) is int
            and n >= 0
            and n not in seen
            and type(a) is type(b) is int
            and end <= a < b <= len(text)
            and not text[end:a].strip()
            and text[a:b].strip() == text[a:b]
            and x < u
            and y < v
            and all(math.isfinite(z) for z in (x, y, u, v)),
            "Broken or repeated PDF run",
        )
        seen.add(n)
        end = b
    check(not runs or not text[end:].strip(), "Missing PDF run suffix")
    observed = []
    for j, (part, (span, kind)) in enumerate(zip(line["pieces"], parts, strict=True), start=first):
        item = pieces[j]
        a, b = span
        raw = text[a:b]
        check(
            item["native_idx"] == line["native_idx"]
            and item["region_id"] == line["id"]
            and item["span"] == part["span"] == span
            and item["kind"] == part["kind"] == kind
            and item["format"] == style._format(raw),
            "Changed OCR style piece",
        )
        pdf = _fragment(runs, a, b)
        placement = item["placement"]
        status = pdf["status"]
        available = status == "observed"
        check(
            status == part["pdf_box_status"]
            and pdf["box_px"] == part["pdf_box_px"]
            and available == (placement is not None)
            and (
                item["text_relation"] in ("verbatim", "whitespace_differs")
                if available
                else item["text_relation"] == status
            ),
            "Detached PDF fragment",
        )
        fc = part["font_chars"]
        size = len("".join(raw.split()))
        check(
            size == part["nonspace_chars"]
            and size > 0
            and all(
                type(n) is int and n > 0 and str(int(k)) == k and 0 <= int(k) < nfonts
                for k, n in fc.items()
            )
            and sum(fc.values()) == (size if runs else 0),
            "Detached PDF character attribution",
        )
        font = int(next(iter(fc))) if len(fc) == 1 else None
        em = None
        if placement is not None:
            basis = placement["em_basis_px"]
            check(placement["homogeneous_basis"] is (basis is not None), "Detached PDF basis")
            if basis is not None:
                dx, dy, sx, sy = basis
                advance = math.hypot(dx, dy)
                check(
                    all(math.isfinite(z) for z in basis) and advance > 0 and dx * sy != dy * sx,
                    "Invalid PDF basis",
                )
                # The transverse component of a sheared em excludes its
                # parallel displacement. This is not ink height or point size.
                em = abs(dx * sy - dy * sx) / advance
        observed.append(
            dict(
                piece_index=j,
                span=list(span),
                pdf=pdf,
                font_index=font,
                font_status="single_index"
                if font is not None
                else "multiple"
                if fc
                else "unmatched",
                em_normal_px=em,
            )
        )
        counts["ocr_piece_formats"] += 1
        counts["pdf_whole_run_fragments"] += int(available)
        counts["single_font_index_pieces"] += int(font is not None)
        counts["pdf_em_normals"] += int(em is not None)
    if len(parts) > 1:
        counts["mixed_detections"] += 1
        counts["mixed_uncrossed_fragments"] += sum(
            x["pdf"]["status"] == "observed" for x in observed
        )
    counts["pdf_exact_lines"] += int(bool(runs))
    return dict(
        native_idx=line["native_idx"],
        region_id=line["id"],
        length=len(text),
        spaces=[i for i, c in enumerate(text) if c.isspace()],
        polygon_box_px=list(line["polygon_box_px"]),
        axis_status=line["axis_status"],
        pdf_direction=line["pdf_direction"],
        pdf_status=line["pdf_status"],
        runs=[
            dict(object_index=r["object_index"], span=list(r["span"]), box_px=list(r["box_px"]))
            for r in runs
        ],
        pieces=observed,
    )


def _entries(page, p, proofs, lines, counts):
    check(
        len(proofs) == p["control_spans"]
        and sorted({q["native_idx"] for q in proofs}) == p["control_line_ids"],
        "Detached entry inventory",
    )
    result = []
    for j, q in enumerate(proofs):
        i, a, b = q["native_idx"], q["start"], q["end"]
        check(
            all(type(z) is int for z in (i, a, b))
            and i in lines
            and 0 <= a < b <= lines[i]["length"],
            "Invalid historical span",
        )
        raw = page["ocr_lines"][i]["text"][a:b]
        line = lines[i]
        # Independently measured intervals often occupy only part of a line.
        # A run crossing an endpoint can witness a uniform font but not bounds.
        parts = [x for x in line["pieces"] if x["span"][0] < b and a < x["span"][1]]
        check(raw.strip() and parts, "Blank historical span")
        indices = {x["font_index"] for x in parts}
        font = next(iter(indices)) if len(indices) == 1 else None
        pdf = _fragment(line["runs"], a, b)
        exact = any(x["span"] == [a, b] for x in parts)
        counts["entry_formats"] += 1
        counts["entry_subpiece_formats"] += int(not exact)
        counts["entry_pdf_bounds"] += int(pdf["status"] == "observed")
        counts["entry_font_indices"] += int(font is not None)
        result.append(
            dict(
                proof_index=j,
                native_idx=i,
                span=[a, b],
                format=style._format(raw),
                piece_indices=[x["piece_index"] for x in parts],
                pdf=pdf,
                font_index=font,
                exact_piece=exact,
            )
        )
    return result


def analyze(row, proposal, page):
    """Report source facts only, without using the semantic proposal as a target."""
    p = proposal
    _bind(row, p, page)
    out = dict(
        sha256=row["sha256"],
        page_index=row["page_index"],
        proposal_sha256=p["proposal_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        primitive_sha256=p["primitive_sha256"],
        annotation_lane=row["annotation_lane"],
        deskew_wh=list(page["deskew_wh"]),
        training_approved=False,
        reuse_approved=False,
        counts={},
        lines=[],
        regions={},
        entries=[],
    )
    if row["stage_status"] == "reader_failed":
        return dict(out, status="reader_failed", counts={"reader_failed": 1})
    t = row["typography"]
    _, boxes, _ = extents._geometry(page)
    owners = typography._ownership(page["ocr_lines"], p["regions"])
    pieces = row["style"]["pieces"]
    counts = Counter()
    regions = {r["id"]: dict(orientation=r["orientation"], line_indices=[]) for r in p["regions"]}
    lines = {}
    seen = set()
    for j, (i, typed) in enumerate(zip(sorted(owners), t["lines"], strict=True)):
        r, parts = owners[i]
        text = page["ocr_lines"][i]["text"]
        check(
            type(typed["native_idx"]) is int
            and i == typed["native_idx"]
            and r["id"] == typed["id"]
            and r["orientation"] == typed["orientation"]
            and boxes[i].tolist() == typed["polygon_box_px"],
            "Detached native geometry",
        )
        lines[i] = _line(
            typed, text, parts, pieces, counts["ocr_piece_formats"], len(t["fonts"]), seen, counts
        )
        regions[r["id"]]["line_indices"].append(j)
    check(counts["ocr_piece_formats"] == len(pieces), "Unbound style observations")
    entries = _entries(page, p, row["semantic"]["refs"]["proof_spans"], lines, counts)
    counts.update(native_lines=len(lines), pdf_run_objects=len(seen))
    return dict(
        out,
        status="observed",
        lines=list(lines.values()),
        regions=regions,
        entries=entries,
        counts=dict(counts),
    )


def _orientation(region, lines):
    direction = region["orientation"]
    advances = {item["pdf_direction"] for item in lines if item["pdf_direction"] is not None}
    if advances - _SUPPORTED:
        return None, "unsupported_pdf_advance"
    if any(item["axis_status"] == "inconsistent_advances" for item in lines):
        return None, "inconsistent_advances"
    if direction not in _SUPPORTED:
        return None, "unknown_orientation"
    if advances and advances != {direction}:
        return None, "pdf_direction_conflict"
    if advances:
        return direction, "pdf_advance"
    if direction == "rotated_ccw_90":
        # Vertically elongated detections establish an axis, not the sign.
        return None, "vertical_sign_unverified"
    if any(item["axis_status"] == "polygon_axis_only" for item in lines):
        return direction, "reader_and_polygon_axis"
    return None, "unconfirmed_axis"


def _parts(line, kinds):
    if not kinds:
        return None
    spaces = set(line["spaces"])
    complete = True
    pos = 0
    result = []
    for start, end, kind in kinds:
        check(
            type(start) is type(end) is int
            and pos <= start < end <= line["length"]
            and kind in _KINDS
            and any(i not in spaces for i in range(start, end)),
            "Invalid ownership interval",
        )
        if any(i not in spaces for i in range(pos, start)) or kind == "unresolved":
            complete = False
        if result and result[-1][2] == kind:
            result[-1][1] = end
        else:
            result.append([start, end, kind])
        pos = end
    return result if complete and all(i in spaces for i in range(pos, line["length"])) else None


def _thickness(box, direction):
    return box[3] - box[1] if direction == "horizontal" else box[2] - box[0]


def caption(report, region_id, kinds):
    """Project A3.2/A3.3 after the caller applies the A4 ownership masks.

    kinds maps the region's native integer IDs to ordered (start, end, kind)
    triples on untrimmed text. Any missing nonspace character is unresolved.
    The chosen positions are not authorization to reuse any text.
    """
    r = report["regions"][region_id]
    lines = [report["lines"][j] for j in r["line_indices"]]
    check(
        all(type(i) is int for i in kinds)
        and set(kinds) <= {item["native_idx"] for item in lines}
        and all(item["region_id"] == region_id for item in lines),
        "Foreign caption ownership",
    )
    direction, signal = _orientation(r, lines)
    reasons = [] if direction else [signal]
    whole = []
    fixed = []
    fragments = []
    unresolved = False
    for line in lines:
        i = line["native_idx"]
        parts = _parts(line, kinds.get(i))
        if not parts:
            unresolved = True
            continue
        selected = [(a, b) for a, b, k in parts if k in _STATIONERY]
        if not selected:
            continue
        fixed.append(i)
        if len(selected) == len(parts):
            whole.append(line)
        else:
            for a, b in selected:
                pdf = _fragment(line["runs"], a, b)
                h = _thickness(pdf["box_px"], direction) if direction and pdf["box_px"] else None
                fragments.append(dict(native_idx=i, span=[a, b], height_px=h, **pdf))
    source = bucket = height = None
    used = []
    if unresolved:
        reasons.append("unresolved_ownership")
    elif not fixed:
        reasons.append("no_positive_stationery")
    else:
        bucket = projection._bucket(len(fixed))
        if direction and whole:
            if all(item["axis_status"] in ("polygon_axis_only", "pdf_direction") for item in whole):
                used = [item["native_idx"] for item in whole]
                source = "ocr_whole_line"
                height = median(_thickness(item["polygon_box_px"], direction) for item in whole)
            else:
                reasons.append("unconfirmed_whole_line_axis")
        elif direction and all(f["height_px"] is not None for f in fragments):
            used = list(fixed)
            source = "pdf_run_fragment"
            height = median(f["height_px"] for f in fragments)
        elif direction:
            reasons.append("incomplete_pdf_fragments")
    h = height / report["deskew_wh"][1] if height is not None else None
    return dict(
        region_id=region_id,
        orientation=direction,
        orientation_source=signal,
        n_static_lines_bucket=bucket,
        caption_h_norm=h,
        source=source,
        masks=dict(
            orientation=direction is not None,
            n_static_lines_bucket=bucket is not None,
            caption_h_norm=h is not None,
        ),
        reasons=reasons,
        stationery_line_ids=fixed,
        height_line_ids=used,
        fragments=fragments,
    )
