"""An isolated fixed cargo heading can prove occupancy without proving a body.

The original cargo type exception deliberately withholds all tracks. Here
both cells must independently have survived that adjudication. Re-establish
ownership, complete physical isolation and internal heading measurements.
No body information, terminal count, region or conditioning field follows.
"""

from __future__ import annotations

import math

from scripts.r38_refine import (
    attribute_tables,
    cargo_components,
    header_bands,
    local_isolation,
    masks,
    ml_columns,
    ml_headings,
    rule_audit,
    secondary_cells,
    track_scope,
    verified_columns,
)
from scripts.r38_supervision import extents
from scripts.r38_supervision.store import check

from . import tables_physical
from .claims import Claim


def _candidate(page, proof, source, d):
    p, m, o = page.proposal, page.measurement, page.observation
    if (
        not proof
        or not proof.get("cargo_components")
        or proof.keys() & {"maritime", "function"}
        or not proof["cells"].get("page_objections")
        or "localized_objections" in proof["cells"]
        or proof["erased_tracks"] != sorted(masks.TABLES)
        or not proof["masked_role"]
        or p["role"] != "F"
        or p["page_index"] != 0
        or p["transport"] != "ocean"
        or p["page_role"] != "cover_bl"
        or o["scope"]["blocks"]
        or o["scope"]["page_role"] != p["page_role"]
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
        or m.get("comparison_derivation")
        or d["missing"] != []
    ):
        return None
    h, b = attribute_tables._anchors(p, "cargo")
    t = d["tables"]["cargo"]
    if not (
        len(h) == len(b) == 1
        and t["headings"] is t["present"] is True
        and attribute_tables._matches(h[0], t)
        and 1 < len(t["groups"]) < masks.TRACK_COUNT
    ):
        return None
    header, body = h[0], b[0]
    rid, bid = header["id"], body["id"]
    pair = {rid, bid}
    tables = proof["tables"]
    track = tables["tracks"]["cargo"]
    if (
        len(pair) != 2
        or track["blocked"]
        or track["attribute_conflicts"]
        or "cargo" in tables["blocked_tracks"]
        or set(track["region_ids"]) != pair
        or track["repetitions"]
        or track["source_reasons"]
        or track["source_warnings"]
        or source["header_id"] != rid
        or source["body_id"] != bid
        or proof["cells"].get("cargo_types") != {rid: "cargo_header", bid: "cargo_canvas"}
        or pair.intersection(proof["erased"])
        or pair.intersection(proof["cells"]["reasons"])
        or any(not header_bands._aligned(p, m, r["semantic_role"], r["id"]) for r in (header, body))
        or any(
            q["second"]["orientation"] != "horizontal"
            for q in m["semantic"]["regions"]
            if q["region_id"] in pair
        )
    ):
        return None
    check(
        set(proof["cargo_components"]["prior"]) == set(proof["erased"]) | pair
        and all(
            not any(s["mask"].values())
            for slots in page.ml["targets"]["tables"].values()
            for s in slots
        )
        and not any(page.ml["targets"]["conditioning"]["mask"].values()),
        "Cargo type exception was expanded before V2",
    )
    track_scope._positive("cargo", p, m, source)
    if not cargo_components._evidence(p, m, o, d, tables, header, body):
        return None
    cell = next(a for a in d["regions"] if a["id"] == rid)
    static = set(header["static_line_ids"])
    grouped = {i for group in t["groups"] for i in group}
    if not (
        grouped <= static == set(cell["line_ids"])
        and len(static - grouped) <= 1
        and grouped <= set(t["line_ids"])
        and not header["unresolved_line_ids"]
        and not header["mixed_line_ids"]
        and not header["clerk_line_ids"]
        and header["static_chrome_kind"] == cell["static_chrome_kind"] == "cargo_col_hdrs"
        and secondary_cells._observed(m, o, header, static)
    ):
        return None
    return header, cell, grouped


def _padded_title(h, cell, grouped, owners, page, scan, bounds):
    """Prove a separator intersecting only the blank top padding of a heading.

    _candidate and _fixed already bound both inventories, the complete
    polygons and the isolated cargo pair. Keep the centered title and
    full-line owner checks from the usual separated-banner proof.
    """
    static = set(h["static_line_ids"])
    extra = static - grouped
    if not (
        len(extra) == 1
        and grouped < static == set(cell["line_ids"])
        and h["orientation"] == "horizontal"
        and cell["basis"] == "fixed"
        and h["caption_placement"] == cell["caption_placement"] == "top_center"
    ):
        return None
    (title,) = extra
    lines = page["ocr_lines"]
    atoms = [a for a in owners if a["region_id"] == h["id"]]
    if not (
        {a["native_idx"] for a in atoms} == static
        and all(a["layout_supported"] and a["kind"] == "fixed" and not a["reasons"] for a in atoms)
        and [(a["start"], a["end"]) for a in atoms if a["native_idx"] == title]
        == [(0, len(lines[title]["text"]))]
    ):
        return None
    width = page["deskew_wh"][0]
    left, _, right, _ = h["box_norm_canonical"]
    a, _, b, bottom = lines[title]["box_deskewed"]
    boxes = [lines[i]["box_deskewed"] for i in sorted(grouped)]
    top = min(box[1] for box in boxes)
    if not (a < (left + right) * width / 2 < b and bottom < top):
        return None
    gray = scan.gray
    band = rule_audit._edge(gray, scan.rules, 1, (bottom + top) / 2, [left * width, right * width])
    if band["pdf_status"] != "corroborated":
        return None
    lo, hi = band["band_px"]
    x, y, u, v = bounds
    if not (y <= bottom and math.ceil(bottom) < lo <= top < band["center_px"] and hi + 1 <= v):
        return None

    # Require a continuous stripe across the cited ink, blank flanks and
    # visible print below the stripe in *each* OCR box. Use the same
    # contrast against white as the PDF/raster rule test.
    start = math.floor(min(a, *(box[0] for box in boxes)))
    stop = math.ceil(max(b, *(box[2] for box in boxes)))
    pale = 255 - rule_audit._DARK
    if not (x <= start < stop <= u and 0 <= start < stop <= width):
        return None
    if gray[lo - 1, start:stop].min() < pale or gray[lo:hi, start:stop].max(axis=1).min() >= pale:
        return None
    for x1, y1, x2, y2 in boxes:
        first = max(hi + 1, math.ceil(y1))
        last = math.floor(y2)
        cols = slice(math.floor(x1), math.ceil(x2))
        if first >= last or gray[hi, cols].min() < pale or gray[first:last, cols].min() >= pale:
            return None
    return dict(
        line_id=title,
        band_px=[lo, hi],
        first_heading_top_px=top,
        blank_row_px=hi,
        pdf_center_px=band["paths"][0]["center_px"],
    )


def prefix(sight, proof, source, d):
    page = sight.page
    item = _candidate(page, proof, source, d)
    if not item:
        return []
    p, m, o, native = page.proposal, page.measurement, page.observation, page.native
    h, cell, grouped = item
    atoms = header_bands._bound(
        p, m, o, page.manifest, native, page.cell, page.attribute, proof["tables"]
    )
    _, polygons, centers = extents._geometry(native)
    if not ml_headings._fixed(p, m, o, native, d, h, cell, grouped, atoms, polygons):
        return []
    excluded = set(proof["erased"])
    replay = local_isolation.isolate(p, m, o, native, excluded)
    check(
        replay == proof["cargo_components"]["physical"]
        and set(replay["blocked_regions"]) == excluded,
        "Detached cargo component isolation",
    )

    scan = verified_columns.Inspection(m, p, native, page.image, page.source.vec.get(page.key))
    owners = o["local"]["owners"]
    bounds = verified_columns._bounds(m, native, h)
    title = separation = None
    if len(h["static_line_ids"]) > len(grouped):
        banner = ml_columns._banner(
            h, cell, d["tables"]["cargo"], owners["spans"], native, scan.gray
        )
        if banner:
            title = banner["evidence"]["line_id"]
        else:
            separation = _padded_title(h, cell, grouped, owners["spans"], native, scan, bounds)
            if not separation:
                return []
            title = separation["line_id"]
    spans, _, reasons, _ = verified_columns._groups(
        m, p, native, owners, atoms, centers, "cargo", h, scan
    )
    if reasons:
        return []
    check(
        spans == [s["box_px"] for s in source["slots"] if s["used"]], "Changed grouped cargo spans"
    )
    observed = dict(
        header_id=h["id"],
        body_id=source["body_id"],
        groups=h["table_column_headers"],
        spans_px=spans,
        banner_line_id=title,
    )
    if separation:
        observed["padded_separation"] = separation
    changes = [
        Claim(("table", "cargo", str(j), "used"), True, "fixed_cargo_heading", observed)
        for j in range(len(spans))
    ]
    first = spans[0][0] / native["deskew_wh"][0]
    check(source["slots"][0]["x_start"] == first, "Detached first cargo heading")
    changes.append(
        Claim(("table", "cargo", "0", "x_start"), first, "first_cargo_text_anchor", observed)
    )
    for slot, raw, gap in tables_physical.gaps(p, m, "cargo", source):
        stroke = ml_headings._stroke(slot, raw["header"], gap, bounds, scan)
        if not stroke or not tables_physical.matches(
            scan.gray, gap, stroke["band_px"], stroke["span_px"], bounds
        ):
            continue
        witness = dict(
            header_id=h["id"],
            gap_px=list(gap),
            bounds_px=bounds,
            span_px=stroke["span_px"],
            band_px=stroke["band_px"],
            source=stroke["source"],
            center_px=stroke["measured_px"],
        )
        for field, value in (("x_start", slot["x_start"]), ("header", True)):
            changes.append(
                Claim(
                    ("table", "cargo", str(slot["k"]), field),
                    value,
                    "fixed_heading_divider",
                    witness,
                )
            )
    return changes
