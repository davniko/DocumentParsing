"""Paired negative chrome and placement on issued, visibly entered allocations.

Three readings serve different functions. The first proposes the uncaptioned
cell, a blind line partition independently labels every character as entry,
and a blind attribute reader must explicitly report entry_only and cite every
line for this cell. Two matching partitions alone often include dynamic or
fixed material. No default from missing text, a zero count, or empty space.

The caller supplies replay-authenticated inputs, allocation_support.prepare's
original frame, and the aligned BGR image. Surviving claims describe only
visible chrome and placement in that allocation. No inference about template
blankness, text, count, height, training, or reuse is made.
"""

from __future__ import annotations

import math
import sys

import numpy as np

from scripts.r38_supervision.store import check

from . import (
    allocation_captions,
    allocation_support,
    attribute_targets,
    ink,
    local_controls,
    masks,
    no_caption,
    open_edges,
    verified_columns,
    verified_rules,
)

_CHROME = "static_chrome_kind"
_PLACE = "caption_placement"
_FIELDS = ("region_kind", "semantic_role", "orientation")
# A4 reserves structural headers, issuer material, page counters and legal
# print for layout. Even agreement on entry would contradict these roles.
_STRUCTURAL_ROLES = frozenset(
    {
        "brand_logo",
        "carrier_header_info",
        "document_title",
        "page_number",
        "cargo_header",
        "container_header",
        "legal_prose",
        "legal_col_1",
        "legal_col_2",
        "legal_col_3",
        "other_static_box",
    }
)


def modules():
    return [
        sys.modules[__name__],
        allocation_support,
        masks,
        no_caption,
        verified_columns,
        verified_rules,
        *allocation_captions.modules(),
    ]


def _readings(r, attr, token, sem, caption):
    ids = r["clerk_line_ids"]
    v = token["values"]
    second = sem["second"]
    return bool(
        attr["basis"] == "entry_only"
        and attr[_CHROME] == attr[_PLACE] == r[_CHROME] == r[_PLACE] == "none"
        and ids
        and len(ids) == len(set(ids))
        and sorted(attr["line_ids"]) == sorted(ids)
        and not any(r[k + "_line_ids"] for k in ("static", "mixed", "unresolved"))
        and not r["mixed_line_splits"]
        and r["fill_style"] == "none"
        and v["fill_style"] in (None, "none")
        and all(
            v[name] is None and token["mask"][name] is False
            for name in (_CHROME, _PLACE, "n_static_lines_bucket", "caption_h_norm")
        )
        and second
        and second["instance"] in {"primary", "distinct", "repeat"}
        and r["semantic_role"] not in _STRUCTURAL_ROLES
        and r["region_kind"] not in {"brand_header", "cargo_header", "legal_clause"}
        and r["orientation"] == "horizontal"
        and all(
            token["mask"][f] and v[f] == r[f] == second[f] == sem["first"][f] is not None
            for f in _FIELDS
        )
        and caption["orientation"] == "horizontal"
        and not caption["stationery_line_ids"]
        and not caption.get("incoming_disputes")
        and caption["reasons"] == ["no_positive_stationery"]
        and all(r["ownership_confidence_mask"][str(j)] == "proposed" for j in ids)
    )


def _atoms(r, local, m, indices):
    """verified_columns._atoms has already checked total nonspace coverage."""
    atoms = local["owners"]["spans"]
    rid = r["id"]
    witnesses = []
    for j in sorted(r["clerk_line_ids"]):
        for index in indices[j]:
            atom = atoms[index]
            span = m["semantic"]["spans"][atom["semantic_index"]]
            if not (
                atom["region_id"] == rid
                and atom["layout_supported"]
                and atom["kind"] == "entry"
                and not atom["reasons"]
                and not atom["witnesses"]
                and atom["basis"] in {"reread", "historical_entry"}
                and span["first"]["mask"] == "proposed"
                and all(
                    s and s["region_id"] == rid and s["kind"] == "entry"
                    for s in (span["first"], span["second"])
                )
            ):
                return None
            witnesses.append(index)
    return witnesses


def _window(i, r, values, m, o, page, frame):
    """Trim actual corroborated wall bands only. Keep the entire open side."""
    rid = r["id"]
    box = frame.boxes[rid]
    check(
        all(
            math.isclose(a * n, b * n, abs_tol=1e-8, rel_tol=0)
            for a, b, n in zip(box, r["box_norm_canonical"], page["deskew_wh"] * 2, strict=True)
        ),
        "Detached entry frame",
    )
    coords = [
        rounding(z * n)
        for z, n, rounding in zip(
            box, page["deskew_wh"] * 2, (math.floor, math.floor, math.ceil, math.ceil), strict=True
        )
    ]
    rules = o["local"]["rules"]["regions"][i]
    audit = m["rules"]["regions"][i]
    check(rules["id"] == audit["id"] == rid, "Detached entry wall")
    bands = {}
    isolated = True
    for j, side in enumerate(masks.SIDES):
        e = rules["edges"][side]
        if (
            values[masks.XY[j]] is None
            or not e["coordinate_mask"]
            or e["status"] not in {"pdf_and_raster", "paired_raster"}
        ):
            continue
        band = audit["edges"][side]
        a, b = band["band_px"]
        n, center = page["deskew_wh"][j % 2], e["center_px"]
        check(
            type(a) is type(b) is int
            and 0 <= a < b <= n
            and type(center) in (float, int)
            and 0 <= center <= n
            and values[masks.XY[j]] == e["coordinate_norm"] == box[j]
            and math.isclose(center, n * box[j], rel_tol=0, abs_tol=1e-8),
            "Detached wall band",
        )
        if not a <= center <= b:
            # One pixel of corroborated quantization may put a canonical
            # center outside a hairline band. Replay the independent rule.
            # Neither trim is safe for proving absence in this cell.
            detail = r["edge_details"][side]
            refs = dict(
                source=f"proposal/regions/{i}/edge_details/{side}",
                band=f"row/rules/regions/{i}/edges/{side}",
            )
            check(
                band["query_px"] == n * box[j]
                and detail["canonical_px"] == center
                and verified_rules._positive(band, refs, n, center, detail) == e,
                "Detached wall band",
            )
            isolated = False
        bands[side] = [a, b]
        coords[j] = b if j < 2 else a
    if not isolated or not open_edges._inside(page, *coords):
        return None
    return coords, bands


def _windows(p, m, o, row, data, proof, review, page, frame):
    """Common verified readings. Neither ownership nor a window proves absent chrome."""
    allocation_captions._issued(p, m, o, row, data, proof, page, review)
    d, _, _ = attribute_targets.decide(p, o, review)
    if not d or d["missing"] != [] or not m["semantic"]["refs"]["review_sha256"]:
        return
    local = o["local"]
    tokens = dict(
        zip(data["region_order"], data["regions"][: len(data["region_order"])], strict=True)
    )
    provisional = []
    for i, r in enumerate(p["regions"]):
        rid = r["id"]
        if rid not in frame.eligible or rid not in frame.centers or rid in frame.moved:
            continue
        sem = m["semantic"]["regions"][i]
        cap = local["owners"]["captions"][i]
        a = d["regions"][i]
        check(a["id"] == sem["region_id"] == cap["region_id"] == rid, "Detached entry reading")
        if _readings(r, a, tokens[rid], sem, cap):
            provisional.append((i, r))
    if not provisional:
        return
    erased = set(proof["erased"]) if proof else set()
    unsafe, _, clean = local_controls._dependencies(p, m, o, tokens, erased, None)
    uncertain = {z["native_idx"] for z in m["variation"]["flags"]}
    uncertain.update(z["native_idx"] for z in m["variation"]["evidence"] if z["counters"])
    indices = verified_columns._atoms(m, local["owners"], page)
    disputed = (
        {s["region_id"] for s in m["targeted"]["regions"] if s["reasons"]}
        if m["targeted"]
        else set()
    )
    for i, r in provisional:
        rid = r["id"]
        ids = sorted(r["clerk_line_ids"])
        if rid in unsafe or rid in disputed or not set(ids) <= clean - uncertain:
            continue
        owners = _atoms(r, local, m, indices)
        if not owners:
            continue
        interior = _window(i, r, tokens[rid]["values"], m, o, page, frame)
        if interior:
            yield rid, i, ids, owners, interior


def _candidates(p, m, o, row, data, proof, review, page, frame):
    for candidate in _windows(p, m, o, row, data, proof, review, page, frame):
        _, i, _, _, (coords, _) = candidate
        peers = [dict(id=k, box_norm_canonical=v) for k, v in frame.boxes.items()]
        if no_caption._allocated(
            coords, p["regions"][i], dict(regions=peers), dict(allocation_px={}), page
        ):
            yield candidate


def _fringe(excess, weak, strong, bands, box, origin):
    """Allow only weak deskew residue abutting an observed dark wall.

    Cubic resampling has two samples of support in each direction. Every
    residual needs a directly aligned strong wall core and a gapless weak
    path to it. This never trims an extra row or excuses isolated marks.
    """
    x, y, u, v = box
    a, b = origin
    remainder = excess.copy()
    for side, (lo, hi) in bands.items():
        vertical = side in ("left", "right")
        low = side in ("left", "top")
        along, across = (slice(y - b, v - b), a) if vertical else (slice(x - a, u - a), b)
        q = (weak if vertical else weak.T)[along]
        s = (strong if vertical else strong.T)[along]
        out = remainder if vertical else remainder.T
        start, stop = lo - across, hi - across
        if start < 0 or stop > q.shape[1]:
            continue
        # Walk through the band from the exterior. A dark stroke separated
        # from a pale inner edge by even one white column cannot support it.
        step = 1 if low else -1
        band = s[:, start:stop][:, ::step]
        path = q[:, start:stop][:, ::step]
        core = band[:, 0].copy()
        for j in range(1, band.shape[1]):
            core = band[:, j] | (core & path[:, j])
        for j in range(min(2, out.shape[1])):
            core &= q[:, stop + j if low else start - 1 - j]
            out[:, j if low else -1 - j] &= ~core
    return not remainder.any()


def _measure(p, m, page, image, ids, interior):
    box, bands = interior
    x, y, u, v = box
    height = m["ink"]["probe_height_px"]
    # Preserve the full closing halo on the interior *and* the wall bands.
    pad = max(3, height | 1) - 1
    reach = max((hi - lo for lo, hi in bands.values()), default=0)
    halo = pad + reach
    a, b = max(0, x - halo), max(0, y - halo)
    weak, strong = ink._contrast(
        image[b : v + halo, a : u + halo], p["pixel_audit"]["page_bg_lab"], height
    )
    dark = strong[y - b : v - b, x - a : u - a]
    marks = weak[y - b : v - b, x - a : u - a] | dark
    claimed = np.zeros_like(dark)
    support = []
    for j in ids:
        line = page["ocr_lines"][j]
        check(line["native_idx"] == j, "Detached entered line")
        left, top, right, bottom = line["box_deskewed"]
        area = np.s_[
            math.floor(top) - y : math.ceil(bottom) - y, math.floor(left) - x : math.ceil(right) - x
        ]
        if claimed[area].any():
            return None
        yy, xx = np.nonzero(dark[area])
        # Each cited detection must actually contain contrasting material
        # spanning its midpoint in both axes.
        if not len(xx) or not (
            2 * xx.min() + 1 < left + right - 2 * math.floor(left) < 2 * xx.max() + 1
            and 2 * yy.min() + 1 < top + bottom - 2 * math.floor(top) < 2 * yy.max() + 1
        ):
            return None
        claimed[area] = True
        support.append(len(xx))
    outside = ~claimed
    extra = marks & outside
    if not (outside & ~marks).any() or (dark & outside).any():
        return None
    if extra.any() and not (
        page["deskew_applied"] and _fringe(extra, weak, strong, bands, box, (a, b))
    ):
        return None
    return dict(
        interior_px=box,
        wall_bands_px=bands,
        strong_ink_by_line=support,
        outside_pixels=int(outside.sum()),
        wall_fringe_pixels=int(extra.sum()),
        unexplained_ink_pixels=0,
    )


def needs_image(p, m, o, row, data, proof, review, page, *, frame):
    return next(_candidates(p, m, o, row, data, proof, review, page, frame), None) is not None


def analyze(p, m, o, row, data, proof, review, page, *, frame, image):
    """Add only explicit negatives on this original allocation, keyed by region ID."""
    result = {}
    bound = False
    for rid, i, ids, owners, interior in _candidates(
        p, m, o, row, data, proof, review, page, frame
    ):
        if not bound:
            check(image is not None, "Missing source for entry-only measurement")
            allocation_support.bind_image(image, page, m)
            bound = True
        measured = _measure(p, m, page, image, ids, interior)
        if measured:
            result[rid] = dict(
                static_chrome_kind="none",
                caption_placement="none",
                reason="direct_entry_only_with_paired_ownership_and_visible_ink",
                evidence=dict(
                    region_index=i,
                    attribute_call_id=review["call_id"],
                    native_indices=ids,
                    owner_indices=owners,
                    **measured,
                ),
            )
    return result
