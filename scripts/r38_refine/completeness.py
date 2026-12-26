"""Private, conditional completeness evidence for an independently closed table header.

Use only measured rows from observations.Observations.rows(). A second read of
an existing cell inventory cannot find omitted regions, so this module never
proposes [EMPTY]. A count of table tracks needs additional positive witnesses.
Here these are a complete chain of independent four-wall detections, every
wall observed in the raster and PDF, and exactly one verified header per cell.
This proves the local printed header inventory conditional on the agreed table
extent. It cannot certify the rest of the page, open layouts or body semantics.
"""

from __future__ import annotations

import math
import sys
from itertools import pairwise

import numpy as np

from scripts.r38_supervision import controls, pixels
from scripts.r38_supervision.store import address, check, encode, sha

from . import masks, verified_columns


def modules():
    return [sys.modules[__name__], masks, verified_columns, controls, pixels]


def _candidate(row, table):
    """Select closed headers before loading images. Require every internal rule."""
    if table["status"] != "supported_groups" or table["reasons"]:
        return False
    used = [s for s in table["slots"] if s["used"] is True]
    if not 1 < len(used) < masks.TRACK_COUNT:
        return False
    header = next(r for r in row["local"]["rules"]["regions"] if r["id"] == table["header_id"])
    return (
        not row["screen"]["blocks"]
        and not row["scope"]["blocks"]
        and not row["local"]["controls"]["blocks"]
        and all(e["coordinate_mask"] for e in header["edges"].values())
        and all(len(s["native_ids"]) == 1 and s["x_start"] is not None for s in used)
        and all(
            s["basis"] == "stroke_center"
            and s["segments"]["header"]["status"] == "pdf_and_raster"
            and s["hdr_left_divider"] not in (None, "none")
            for s in used[1:]
        )
    )


def needs_assets(row):
    """Only these rows can supply a new local count."""
    return row["local"] is not None and any(
        _candidate(row, t) for t in row["local"]["columns"]["tables"].values()
    )


def _bind(m, row, p, page, image, vector):
    local = row["local"]
    w, h = page["deskew_wh"]
    check(
        address(vector)
        == address(p["native_ref"])
        == address(row)
        == (page["source_sha256"], page["source_page_index"])
        and p["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"}))
        and all(page[k] == p[k] for k in page if k not in ("ocr_lines", "review_reasons"))
        and controls._raw_hash(page) == p["native_ref"]["record_sha256"]
        and sha(encode(vector)) == p["primitive_sha256"]
        and vector["raster_sha256"] == p["raster_sha256"]
        and image.shape == (h, w, 3)
        and image.dtype == np.uint8
        and image.flags.c_contiguous
        and sha(memoryview(image))
        == m["rules"]["deskewed_bgr_sha256"]
        == local["fill"]["deskewed_bgr_sha256"]
        and page["training_approved"] is vector["training_approved"] is False
        and local["rules"]["proposal_sha256"]
        == local["columns"]["proposal_sha256"]
        == p["proposal_sha256"],
        "Detached header assets",
    )


def _tiles(m, local, table, page):
    """Enumerate detector rectangles independently, then compare to track starts.

    A measured rule center can land between pixels. Half a pixel is the
    quantization uncertainty of a single pixel address. Require an actual
    solid row/column at the rounded coordinate in addition to this comparison.
    """
    header = next(r for r in local["rules"]["regions"] if r["id"] == table["header_id"])
    x, y, u, v = (round(header["edges"][side]["center_px"]) for side in masks.SIDES)
    w, h = page["deskew_wh"]
    if not 0 <= x < u < w or not 0 <= y < v < h:
        return None
    tracks = [s for s in table["slots"] if s["used"]]
    walls = [x, *(round(s["x_start"] * w) for s in tracks[1:]), u]
    if any(b <= a + 1 for a, b in pairwise(walls)):
        return None
    found = []
    for q in local["rules"]["rectangles"]:
        source = m["rules"]["rectangles"][q["index"]]
        a, b, c, d = source["box_px"]
        if not (x + 0.5 < (a + c) / 2 < u - 0.5 and abs(b - y) <= 0.5):
            continue
        if not (
            source["all_pdf_corroborated"]
            and all(
                q["edges"][side]["status"] == "pdf_and_raster"
                and q["edges"][side]["coordinate_mask"]
                and abs(q["edges"][side]["center_px"] - z) <= 0.5
                for side, z in zip(masks.SIDES, (a, b, c, d), strict=True)
            )
        ):
            return None
        found.append((a, c, d, q["index"]))
    if len(found) != len(tracks):
        return None
    found.sort()
    bottom = round(max(d for _, _, d, _ in found))
    if not y + 1 < bottom <= v or any(
        abs(a - left) > 0.5 or abs(c - right) > 0.5 or abs(d - bottom) > 0.5
        for (a, c, d, _), (left, right) in zip(found, pairwise(walls), strict=True)
    ):
        return None
    ids = [r[3] for r in found]
    for i, rect in enumerate(m["rules"]["rectangles"]):
        a, b, c, d = rect["box_px"]
        if i not in ids and a < u - 0.5 and c > x + 0.5 and b < bottom - 0.5 and d > y + 0.5:
            return None
    return walls, y, bottom, ids


def _bands(black):
    """All full-span ink strips, including unexpected ones. Closed pixel intervals."""
    ids = np.flatnonzero(black)
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    return [(int(g[0]), int(g[-1])) for g in groups if g.size]


def _interiors(image, walls, y, bottom):
    x = walls[0]
    patch = image[y : bottom + 1, x : walls[-1] + 1]
    black = np.all(patch == 0, axis=2)
    rows = _bands(black.all(axis=1))
    cols = _bands(black.all(axis=0))
    if (
        len(rows) != 2
        or rows[0][0] != 0
        or rows[-1][-1] != bottom - y
        or len(cols) != len(walls)
        or any(not x + a <= wall <= x + b for wall, (a, b) in zip(walls, cols, strict=True))
    ):
        return None
    y0, y1 = y + rows[0][1] + 1, y + rows[-1][0]
    return [[x + a[1] + 1, y0, x + b[0], y1] for a, b in pairwise(cols)]


def _runs(vector, interiors):
    """All intersecting PDF content must be uniquely placed horizontal visible print."""
    result = [[] for _ in interiors]
    for obj in vector["objects"]:
        if not obj["active"] or obj["kind"] == "path":
            continue
        quad = obj.get("quad_raster")
        if not quad:
            return None
        x, y = map(min, zip(*quad, strict=True))
        u, v = map(max, zip(*quad, strict=True))
        if (u <= x or v <= y) and obj["kind"] == "text" and not obj["text"]:
            continue
        if (
            u <= interiors[0][0]
            or x >= interiors[-1][2]
            or v <= interiors[0][1]
            or y >= interiors[0][3]
        ):
            continue
        places = [
            k for k, (a, b, c, d) in enumerate(interiors) if a <= x < u <= c and b <= y < v <= d
        ]
        if (
            len(places) != 1
            or obj["kind"] != "text"
            or obj["clipped"]
            or not obj["text"].strip()
            or obj["render_mode"] != 0
            or obj["fill_rgba"] != [0, 0, 0, 255]
            or obj["matrix"][:4] != [1, 0, 0, 1]
        ):
            return None
        result[places[0]].append((x, y, u, v, obj))
    return result


def _caption(image, interior, runs, line):
    """Every nonwhite pixel must be explained by both PDF text and the native detection."""
    if not runs:
        return None
    runs.sort(key=lambda r: r[0])
    x, y, u, v = interior
    a, b, c, d = line["box_deskewed"]
    if not (
        x <= a < c <= u
        and y <= b < d <= v
        and len({(o["font_index"], o["font_size"]) for *_, o in runs}) == 1
        and max(r[1] for r in runs) < min(r[3] for r in runs)
        and all(r[2] <= s[0] for r, s in pairwise(runs))
        and "".join(r[4]["text"] for r in runs).strip(" ") == line["text"]
    ):
        return None
    ink = np.any(image[y:v, x:u] != 255, axis=2)
    if not ink.any():
        return None
    rest = ink.copy()
    rest[math.floor(b) - y : math.ceil(d) - y, math.floor(a) - x : math.ceil(c) - x] = False
    if rest.any():
        return None
    rest = ink.copy()
    for left, top, right, base, _ in runs:
        # One raster pixel at the outline accommodates PDF antialiasing.
        # This does not relax the independent unexpanded OCR rectangle check.
        box = np.s_[
            max(0, math.floor(top) - y - 1) : math.ceil(base) - y + 1,
            max(0, math.floor(left) - x - 1) : math.ceil(right) - x + 1,
        ]
        if not ink[box].any():
            return None
        rest[box] = False
    if rest.any():
        return None
    return dict(
        native_idx=line["native_idx"],
        interior_px=interior,
        object_ids=[r[4]["object_id"] for r in runs],
        ink_pixels=int(ink.sum()),
    )


def _prove(m, row, p, name, table, page, image, vector):
    rid = table["header_id"]
    r = next(v for v in p["regions"] if v["id"] == rid)
    s = next(v for v in m["semantic"]["regions"] if v["region_id"] == rid)
    tracks = [q for q in table["slots"] if q["used"]]
    ids = [q["native_ids"][0] for q in tracks]
    check(
        len(set(ids)) == len(ids)
        and [q["native_ids"] for q in tracks] == r["table_column_headers"]
        and all(
            q["k"] == k and q["used"] is (True if k < len(ids) else None)
            for k, q in enumerate(table["slots"])
        ),
        "Detached header tracks",
    )
    if not (
        vector["source_kind"] == "pdf"
        and not vector["limitations"]
        and page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and page["clockwise_degrees"] == 0
        and p["visual_defects"] == []
        and not m["targeted"]
        and r["semantic_role"] == pixels._TABLES[name][0]
        and r["orientation"] == "horizontal"
        and r["table_columns_resolved"]
        and set(r["static_line_ids"]) == set(ids)
        and not r["mixed_line_ids"]
        and not r["unresolved_line_ids"]
        and s["status"] == "matched_proposal"
        and s["canonical_mask"] == "proposed"
        and s["second"]
        and s["second"]["instance"] == "primary"
        and not s["first_same_role"]
        and not s["second_same_role"]
    ):
        return None
    for q, i in zip(tracks, ids, strict=True):
        if len(q["owner_indices"]) != 1:
            return None
        owner = row["local"]["owners"]["spans"][q["owner_indices"][0]]
        if not (
            owner["native_idx"] == i
            and owner["region_id"] == rid
            and owner["layout_supported"]
            and owner["kind"] == "fixed"
            and owner["basis"] == "reread"
            and not owner["reasons"]
            and owner["start"] == 0
            and owner["end"] == len(page["ocr_lines"][i]["text"])
        ):
            return None
    tiles = _tiles(m, row["local"], table, page)
    if not tiles:
        return None
    walls, top, bottom, indices = tiles
    interiors = _interiors(image, walls, top, bottom)
    if not interiors:
        return None
    objects = _runs(vector, interiors)
    if not objects:
        return None
    cells = [
        _caption(image, b, runs, page["ocr_lines"][i])
        for b, runs, i in zip(interiors, objects, ids, strict=True)
    ]
    if not all(cells):
        return None
    return dict(
        header_id=rid,
        rectangle_indices=indices,
        vertical_px=walls,
        horizontal_px=[top, bottom],
        cells=cells,
    )


def analyze(m, row, proposal, *, page=None, image=None, vector=None):
    """Return conditional, source-addressed count evidence. Never set training masks."""
    key = address(m)
    check(
        key == address(row) == address(proposal["native_ref"])
        and m["proposal_sha256"] == row["proposal_sha256"] == proposal["proposal_sha256"]
        and m["training_approved"]
        is proposal["training_approved"]
        is row["training_approved"]
        is row["reuse_approved"]
        is False
        and proposal["use"] == "bill"
        and proposal["split"] in ("train", "expansion")
        and proposal["raster_only"] is False
        and (row["local"] is None) == (m["semantic"] is None) == (proposal["regions"] is None),
        "Unbound or restricted completeness observation",
    )
    need = needs_assets(row)
    check(
        all((item is not None) == need for item in (page, image, vector)),
        "Wrong completeness inspection assets",
    )
    if need:
        _bind(m, row, proposal, page, image, vector)
    result = {}
    for name in masks.TABLES:
        table = row["local"]["columns"]["tables"][name] if row["local"] else None
        status = table["status"] if table else "reader_failed"
        proof = None
        if table and _candidate(row, table):
            proof = _prove(m, row, proposal, name, table, page, image, vector)
        result[name] = dict(
            source_status=status,
            status="closed_header" if proof else "no_new_count",
            candidate_unused=list(range(len(proof["cells"]), masks.TRACK_COUNT)) if proof else [],
            proof=proof,
        )
    return dict(
        sha256=key[0],
        page_index=key[1],
        proposal_sha256=proposal["proposal_sha256"],
        annotation_lane=row["annotation_lane"],
        native_record_sha256=proposal["native_ref"]["record_sha256"],
        scope="agreed_header_only",
        candidate_empty=[],
        tables=result,
        loss_mask=False,
        training_approved=False,
        reuse_approved=False,
        transfer_approved=False,
    )
