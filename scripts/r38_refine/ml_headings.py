"""Positive cargo headings above a separately disputed canvas.

This ML view is deliberately downstream of local and allocation adjudication.
Both actors stay erased. No body, occupancy suffix, count, or control is
inferred. A full-span stroke is usable only if the part *inside* the heading
also supports its exact center. The caller authenticates the parent allocation.
"""

from __future__ import annotations

import math
import sys

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    allocation_captions,
    attribute_chrome,
    attribute_tables,
    header_bands,
    local_isolation,
    masks,
    ml_columns,
    recheck,
    rule_audit,
    secondary_cells,
    track_scope,
    typography,
    verified_columns,
    verified_rules,
)


def modules():
    return [
        sys.modules[__name__],
        *header_bands.modules(),
        *ml_columns.modules(),
        *track_scope.modules(),
    ]


def _scope(proof):
    if not proof or proof.keys() & {"maritime", "function"}:
        return False
    cells = proof["cells"]
    issues = set(cells.get("page_objections", ()))
    required = {
        "compound_table_anchor",
        "unlocalized_or_core_compound",
        "unresolved_core/cargo_canvas",
    }
    if not required <= issues <= required | {"multiple_compounds"}:
        return False
    track = proof["tables"]["tracks"]["cargo"]
    return (
        "localized_objections" not in cells
        and not cells["blockers"]
        and not proof["alternate_sha256"]
        and not (proof.get("wall") and proof["wall"]["resolved"])
        and proof["masked_role"]
        and set(proof["erased_tracks"]) == set(masks.TABLES)
        and "cargo" in proof["tables"]["blocked_tracks"]
        and track["blocked"]
        and track["attribute_conflicts"] == ["defective_anchor"]
        and track["observation_status"] == "supported_groups"
        and not any(
            track[f]
            for f in (
                "observation_reasons",
                "diagnostics",
                "repetitions",
                "source_warnings",
                "source_reasons",
            )
        )
        and track["header_geometry"] == "single_header"
    )


def _candidate(p, m, o, proof, d, merged, independent):
    hs, bs = attribute_tables._anchors(p, "cargo")
    if len(hs) != 1 or len(bs) != 1:
        return None
    h, b = hs[0], bs[0]
    rid, bid = h["id"], b["id"]
    both = {rid, bid}
    cells, tables = proof["cells"], proof["tables"]
    track = tables["tracks"]["cargo"]
    t = d["tables"]["cargo"]
    answers = {a["id"]: a for a in d["regions"]}
    cell = answers[rid]
    source = o["local"]["columns"]["tables"]["cargo"]
    if (
        cells["reasons"].get(rid) != ["dependent_role"]
        or cells["reasons"].get(bid) != ["compound", "dependent_role"]
        or rid in cells["disputed_roles"]
        or rid in cells["disputed_kinds"]
        or not both
        <= set(cells["blocked_regions"]) & set(tables["blocked_regions"]) & set(proof["erased"])
        or both.intersection(independent)
        or both.intersection(m["allocation"]["allocation_px"])
        or track["body_ids"] != [bid]
        or set(track["region_ids"]) != both
        or source["header_id"] != rid
        or source["body_id"] != bid
        or source["status"] != "supported_groups"
        or source["reasons"]
        or answers[bid]["basis"] != "compound"
        or cell["basis"] != "fixed"
        or cell["static_chrome_kind"] != "cargo_col_hdrs"
        or t["headings"] is not True
        or t["present"] is not True
        or not attribute_tables._matches(h, t)
        or not 1 < len(t["groups"]) < masks.TRACK_COUNT
        or not header_bands._aligned(p, m, "cargo_header", rid)
        or not header_bands._aligned(p, m, "cargo_canvas", bid)
        or b["region_kind"] != "cargo_canvas"
        or h["clerk_line_ids"]
        or h["mixed_line_ids"]
        or h["unresolved_line_ids"]
        or attribute_tables._conflicts(p, "cargo", hs, bs, d["tables"], answers, source)
        != ["defective_anchor"]
    ):
        return None
    x, _, right, bottom = o["screen"]["boxes"][rid]
    left, top, end, _ = o["screen"]["boxes"][bid]
    static = set(h["static_line_ids"])
    grouped = {i for g in t["groups"] for i in g}
    below = {a["native_idx"] for a in m["semantic"]["spans"] if a["first"]["region_id"] == bid}
    if (
        (x, right, bottom) != (left, end, top)
        or not grouped <= static == set(cell["line_ids"])
        or len(static - grouped) > 1
        or not grouped <= set(t["line_ids"]) <= static | below
        or not set(answers[bid]["line_ids"]) <= below
        or any(static.intersection(a["line_ids"]) for a in d["regions"] if a["id"] != rid)
        # A negative table answer must cite context too, but claims no line.
        or any(
            a["present"] is True and static.intersection(a["line_ids"])
            for name, a in d["tables"].items()
            if name != "cargo"
        )
        or static.intersection(p["diagnostics"]["conflicting_native_ids"])
        or not secondary_cells._observed(m, o, h, static)
    ):
        return None
    check(
        not any(merged["conditioning"]["mask"].values())
        and all(not any(s["mask"].values()) for slots in merged["tables"].values() for s in slots)
        and all(
            not any(merged["regions"][merged["region_order"].index(r)]["mask"].values())
            for r in both
        ),
        "Heading overlay requires erased anchors, tables and controls",
    )
    track_scope._positive("cargo", p, m, source)
    return h, cell, grouped


def _fixed(p, m, o, page, d, h, cell, grouped, atoms, polygons):
    # Check every fixed span including a potential title. Only the column
    # row supplies the native grouping geometry. Title separation is proved
    # separately on the raster, never by dropping an unassigned line.
    static = set(h["static_line_ids"])
    spans = [o["local"]["owners"]["spans"][j] for i in sorted(static) for j in atoms[i]]
    if any(
        a["kind"] != "fixed"
        or a["reasons"]
        or not a["layout_supported"]
        or m["semantic"]["spans"][a["semantic_index"]]["ownership_status"] != "matched_proposal"
        for a in spans
    ):
        return False
    uncertain = {r["native_idx"] for r in m["variation"]["flags"]}
    uncertain.update(r["native_idx"] for r in m["variation"]["evidence"] if r["counters"])
    partition = typography._ownership(page["ocr_lines"], p["regions"])
    parts = attribute_chrome._parts(m, spans, partition, uncertain)
    if not parts or parts.keys() != static:
        return False
    x, y, u, v = verified_columns._bounds(m, page, h)
    if any(
        not (
            x <= polygons[i, 0] < polygons[i, 2] <= u and y <= polygons[i, 1] < polygons[i, 3] <= v
        )
        for i in static
    ):
        return False
    if any(
        x < polygons[i, 2] and polygons[i, 0] < u and y < polygons[i, 3] and polygons[i, 1] < v
        for i in atoms.keys() - static
    ):
        return False
    boxes = {i: polygons[i].tolist() for i in grouped}
    return (
        attribute_chrome._kind(m, p, h, cell, d["tables"], boxes, parts, sorted(grouped))
        == "aligned_heading_groups"
    )


def _stroke(u, raw, gap, bounds, inspect):
    """The *header alone* must sustain the reported x, band and width."""
    s = u["segments"]["header"]
    width = inspect.gray.shape[1]
    if (
        u["x_start"] is None
        or s["status"] not in {"pdf_and_raster", "paired_raster"}
        or u["basis"] != "stroke_center"
        or raw["status"] != "observed"
        or u["x_start"] != raw["measured_px"] / width
    ):
        return None
    x = raw["measured_px"]
    lo, hi = s["band"]["band_px"]
    if not gap[0] < lo <= x <= hi < gap[1]:
        return None
    a, b = raw["span_px"]
    start = max(a, math.ceil(bounds[1]))
    end = min(b, math.floor(bounds[3]))
    if start >= end:
        return None
    # The original directional scan can cross the top or bottom wall. Even
    # if every discarded row contributed support, the interior must pass.
    support = raw["support_px"] - ((b - a) - (end - start))
    inner = dict(raw, span_px=[start, end], support_px=support)
    band = rule_audit._edge(inspect.gray, inspect.rules, 0, x, inner["span_px"])
    result = verified_rules._positive(band, {}, width, x, inner)
    if (
        result["status"] != s["status"]
        or result["weight"] != s["weight"]
        or band["band_px"] != [lo, hi]
        or band["paths"] != s["band"]["paths"]
    ):
        return None
    return dict(
        k=u["k"],
        source=s["status"],
        measured_px=x,
        weight=s["weight"],
        band_px=[lo, hi],
        span_px=[start, end],
        directional_support_lower_px=support,
        peak_samples=band["peak_samples"],
    )


def analyze(p, m, o, row, data, proof, review, page, *, sources, merged, independent, assets):
    """Return a sparse overlay or None. No scan unless all prior gates pass."""
    if (
        row["role"] != "F"
        or not _scope(proof)
        or review is None
        or review["errors"]
        or not review["decisions"]
        or recheck.recorded_units(review["binding"]) != recheck.UNITS
        or review["decisions"]["missing"] != []
        or m["targeted"]
        or m.get("comparison_derivation")
        or (o["alternate"] and o["alternate"]["changes"])
        or o["scope"]["page_role"] != p["page_role"]
        or p["page_role"] != "cover_bl"
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
    ):
        return None
    d = review["decisions"]
    candidate = _candidate(p, m, o, proof, d, merged, independent)
    if not candidate:
        return None
    h, cell, grouped = candidate
    rid = h["id"]
    key = address(row)
    first = sources.checks[key]
    if recheck.recorded_units(first["binding"]) is not None:
        return None
    allocation_captions._issued(p, m, o, row, data, proof, page, review)
    tables = proof["tables"]
    track = tables["tracks"]["cargo"]
    local = o["local"]
    source = local["columns"]["tables"]["cargo"]
    check(
        address(tables) == key
        and tables["proposal_sha256"] == p["proposal_sha256"]
        and tables["annotation_lane"] == row["annotation_lane"]
        and tables["training_approved"]
        is tables["reuse_approved"]
        is tables["joint_approved"]
        is False
        and sources.attributes[key] == review
        and track["measurement_sha256"] == sha(encode(source))
        and track["attribute"]
        == dict(region_id=rid, present=True, groups=h["table_column_headers"])
        and track["header_candidates"]
        == [dict(region_id=rid, groups=h["table_column_headers"], resolved=True)],
        "Detached erased cargo evidence",
    )
    atoms = header_bands._bound(p, m, o, row, page, first, review, tables)
    _, polygons, centers = extents._geometry(page)
    if not _fixed(p, m, o, page, d, h, cell, grouped, atoms, polygons):
        return None
    # Counterfactual is a veto only. Even a clean heading must not restore
    # a cell. In particular leave the canvas and every erased peer erased.
    excluding = set(proof["erased"]) - {rid}
    replay = local_isolation.isolate(p, m, o, page, excluding)
    if set(replay["blocked_regions"]) != excluding:
        return None
    owners = local["owners"]
    scan = verified_columns.Inspection(m, p, page, *assets())
    banner = None
    if len(h["static_line_ids"]) != len(grouped):
        marker = ml_columns._banner(h, cell, d["tables"]["cargo"], owners["spans"], page, scan.gray)
        if marker is None:
            return None
        banner = marker["evidence"]["line_id"]
        # The separator proves isolation of a title, never a closed suffix.
        if not scan.contrast(page["ocr_lines"][banner]["box_deskewed"]):
            return None
    spans, _, reasons, _ = verified_columns._groups(
        m, p, page, owners, atoms, centers, "cargo", h, scan
    )
    if reasons:
        return None
    slots = source["slots"][: len(spans)]
    width = page["deskew_wh"][0]
    check(
        [u["box_px"] for u in slots] == spans
        and slots[0]["basis"] == "first_text_anchor"
        and slots[0]["x_start"] == spans[0][0] / width
        and slots[0]["hdr_left_divider"] == "none",
        "Unbound cargo heading origin",
    )
    strokes = []
    bounds = verified_columns._bounds(m, page, h)
    old = local["rules"]["tables"]["cargo"]["tracks"]
    for u, e in zip(slots[1:], p["pixel_audit"]["table_evidence"]["cargo"], strict=True):
        i = u["k"]
        gap = spans[i - 1][2], spans[i][0]
        raw = e["header"]
        check(
            e["k"] == i
            and (
                "search_px" not in raw
                or raw["search_px"] == [round(gap[0] - 2, 3), round(gap[1] + 2, 3)]
            )
            and scan.segment(raw, old[i]["header"]) == u["segments"]["header"],
            "Changed header gap or support",
        )
        stroke = _stroke(u, raw, gap, bounds, scan)
        if stroke:
            strokes.append(stroke)
    return dict(
        header_id=rid,
        body_id=source["body_id"],
        width_px=width,
        groups=[g.copy() for g in h["table_column_headers"]],
        spans_px=spans,
        banner_id=banner,
        strokes=strokes,
        unit=recheck.UNITS,
        cell_review_sha256=m["semantic"]["refs"]["review_sha256"],
        attribute_sha256=tables["attribute_sha256"],
        source_sha256=track["measurement_sha256"],
        isolation_sha256=sha(encode(replay)),
    )
