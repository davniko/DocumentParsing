"""Two additional, disjoint observations of visible print on issued cells.

PDFium interventions share the serial ML asset lane. A direct, wholly entered
allocation can be checked by removing the **exact** cited print. An independently
observed CCW axis can support the placement of a stationery line even if its
literal OCR is unreliable. Neither observation grants text, ownership, a
count, a height, or any permission. Peer extents are vetoes only.
"""

from __future__ import annotations

import math
import sys

import cv2
import numpy as np
import pypdfium2 as pdf

from scripts.r38_supervision import frames
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import (
    allocation_captions,
    allocation_entry,
    allocation_support,
    attribute_targets,
    local_controls,
    masks,
    verified_columns,
)
from . import (
    stationery_pdf as st,
)


def modules():
    return [sys.modules[__name__], frames, st, *allocation_entry.modules()]


def _cross(a, b):
    return all(a[j] < b[j + 2] and b[j] < a[j + 2] for j in (0, 1))


def _envelopes(p, page, frame, tokens, boxes, independent):
    """Retain every peer, including erased ones, in all three coordinate views.

    An unobserved endpoint leaves its original envelope in force for vetoes.
    It cannot be used to establish a supervised coordinate.
    """
    check(
        frame.boxes.keys() == tokens.keys() == {r["id"] for r in p["regions"]},
        "Detached print inventory",
    )
    w, h = page["deskew_wh"]
    out = {}
    for r in p["regions"]:
        key = r["id"]
        orig, prior = r["box_norm_canonical"], frame.boxes[key]
        grant = boxes.get(key) or independent.get(key)
        coords = tokens[key]["values"]
        final = [
            grant["coordinates"][f] if grant and f in grant["coordinates"] else coords[f]
            for f in masks.XY
        ]
        bounds = [prev if x is None else x for x, prev in zip(final, prior, strict=True)]
        rects = {
            tuple(x * n for x, n in zip(box, [w, h, w, h], strict=True))
            for box in (orig, prior, bounds)
        }
        if not all(st.inside(box, (0, 0, w, h)) for box in rects):
            return None
        out[key] = rects
    return out


def _entry_plans(args, frame, tokens, entry, rects):
    p, m, _, _, _, _, _, page = args
    lines = page["ocr_lines"]
    typ = {z["native_idx"]: z for z in m["typography"]["lines"]}
    for rid, i, ids, owners, (interior, bands) in allocation_entry._windows(*args, frame):
        v = tokens[rid]["values"]
        if (
            rid in entry
            or len(rects[rid]) != 1
            or not (
                all(
                    v[f] is None
                    for f in (
                        "static_chrome_kind",
                        "caption_placement",
                        "caption_h_norm",
                        "n_static_lines_bucket",
                    )
                )
                and v["fill_style"] in (None, "none")
                and all(v[f] == p["regions"][i][f] for f in allocation_entry._FIELDS)
                and all(
                    typ[j]["pdf_status"] == "exact_sequence"
                    and typ[j]["pdf_direction"] == "horizontal"
                    for j in ids
                )
            )
        ):
            continue
        check(
            all(
                lines[j]["native_idx"] == j
                and typ[j]["id"] == rid
                and typ[j]["polygon_box_px"] == lines[j]["box_raw"]
                for j in ids
            ),
            "Detached entered PDF lines",
        )
        if any(
            line["native_idx"] not in ids and _cross(line["box_raw"], interior) for line in lines
        ):
            continue
        # A neighbor touching the blank part of the window can be tested
        # directly. Do not waive a missing neighbor or overlap of its ink.
        peers = {
            k for k, views in rects.items() if k != rid and any(_cross(interior, b) for b in views)
        }
        if peers <= frame.eligible:
            yield (
                rid,
                dict(
                    region_index=i,
                    native_indices=ids,
                    owner_indices=owners,
                    interior_px=interior,
                    wall_bands_px=bands,
                    peer_ids=sorted(peers),
                ),
            )


def _measure(rid, claim, page, source, image, chars, typed, rects):
    ids = claim["native_indices"]
    if not chars.keys() >= set(ids):
        return None
    refs = [obj for i in ids for obj in chars[i][1]]
    if not refs or len({st._ptr(obj) for obj in refs}) != len(refs):
        return None
    objects = [[r["object_index"] for r in chars[i][0]] for i in ids]
    check(
        objects == [[r["object_index"] for r in typed[i]["runs"]] for i in ids], "Detached PDF run"
    )
    off = st._suppress(source, refs, page["effective_dpi"], image)
    interior = claim["interior_px"]
    if not np.all(st.crop(off, interior) == 255):
        return None
    mask = st.difference(image, off)
    delta = st.bounds(mask)
    if not delta or not all(st.inside(delta, b) for b in (*rects[rid], interior)):
        return None
    canvas = 0, 0, *page["deskew_wh"]

    def hit(b):
        return cv2.countNonZero(st.crop(mask, b)) > 0

    if not all(
        chars[i][2] and all(st.inside(b, canvas) and hit(b) for b in chars[i][2].values())
        for i in ids
    ):
        return None
    if any((line["native_idx"] in ids) != hit(line["box_raw"]) for line in page["ocr_lines"]):
        return None
    for other in claim["peer_ids"]:
        for b in rects[other]:
            if _cross(delta, b) and hit((*map(math.floor, b[:2]), *map(math.ceil, b[2:]))):
                return None
    return dict(
        **claim,
        object_indices=objects,
        changed_pixels=cv2.countNonZero(mask),
        delta_px=list(delta),
        delta_sha256=sha(memoryview(mask)),
        unexplained_ink_pixels=0,
    )


def _entries(args, plans, image, vector, selected, rects):
    p, m, _, row, _, _, review, page = args
    check(
        address(selected) == address(vector) == address(row)
        and vector["source_kind"] == "pdf"
        and selected["artwork"] == "primary"
        and selected["owner"] == p["split_binding"]["owner"]
        and all(
            selected[k] == vector[k] == page[k]
            for k in (
                "training_approved",
                "raster_only",
                "split",
                "role",
                "use",
                "clockwise_degrees",
                "raster_sha256",
                "page_sha256",
            )
        )
        and p["primitive_sha256"] == sha(encode(vector))
        and p["deskew_M_fwd"] == page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and p["deskew_wh"] == page["deskew_wh"] == [page["width_raw"], page["height_raw"]]
        and math.isfinite(page["effective_dpi"])
        and page["effective_dpi"] > 0,
        "Detached entry print assets",
    )
    if image is None:
        image = frames.image(selected)
    allocation_support.bind_image(image, page, m)
    typed = {z["native_idx"]: z for z in m["typography"]["lines"]}
    out = {}
    doc = pdf.PdfDocument(read_checked(selected["source_path"], selected["sha256"]))
    try:
        doc.init_forms()
        source = doc[selected["page_index"]]
        try:
            if not np.array_equal(image, st._bitmap(source, page["effective_dpi"])):
                return {}
            ids = [j for _, cl in plans for j in cl["native_indices"]]
            check(len(set(ids)) == len(ids), "Shared print citation")
            chars = st._characters(source, vector, page["ocr_lines"], ids)
            for rid, cl in plans:
                rec = _measure(rid, cl, page, source, image, chars, typed, rects)
                if rec:
                    out[rid] = dict(
                        static_chrome_kind="none",
                        caption_placement="none",
                        reason="direct_entry_only_with_reversible_pdf_ink",
                        evidence=dict(rec, attribute_call_id=review["call_id"]),
                    )
        finally:
            source.close()
    finally:
        doc.close()
    return out


def _fixed(owner, span, rid, uncertain):
    # The readers must both identify stationery in this exact slot. A
    # disputed transcription alone cannot alter the physical placement.
    first, second = span["first"], span["second"]
    if not (
        first["kind"] == "fixed"
        and first["mask"] == "proposed"
        and second
        and second["region_id"] == first["region_id"] == owner["region_id"] == rid
        and second["kind"] in {"fixed", "issuer"}
        and span["placement_status"] == "matched_proposal"
        and set(span["reasons"]) <= {"issuer_specific"}
        and not span["proof_indices"]
        and not owner["witnesses"]
        and not owner["proof_indices"]
        and owner["focus_index"] is None
    ):
        return False
    if uncertain:
        return (
            not owner["layout_supported"]
            and owner["kind"] == "unresolved"
            and owner["basis"] == "review"
            and owner["reasons"] == ["unreliable_transcription"]
        )
    return (
        owner["layout_supported"]
        and owner["kind"] == second["kind"]
        and owner["basis"] == "reread"
        and not owner["reasons"]
    )


def _placements(args, frame, tokens, rotation, rects):
    p, m, o, _, data, proof, review, page = args
    owners = o["local"]["owners"]
    indices = verified_columns._atoms(m, owners, page)
    prior = dict(
        zip(data["region_order"], data["regions"][: len(data["region_order"])], strict=True)
    )
    unsafe, _, clean = local_controls._dependencies(
        p, m, o, prior, set(proof["erased"]) if proof else set(), None
    )
    out = rotation.copy()
    for r, a in zip(p["regions"], review["decisions"]["regions"], strict=True):
        rid = r["id"]
        if (
            rid not in rotation
            or rid in unsafe
            or rid in frame.moved
            or rid not in frame.eligible
            or rid not in frame.centers
        ):
            continue
        event = rotation[rid]
        ev = event["evidence"]
        v = tokens[rid]["values"]
        if not (
            len(ev["lines"]) == 1
            and a["basis"] == "fixed"
            and ev["source"] == "pdf_advance_visible_ink"
            and event["orientation"] == r["orientation"] == "rotated_ccw_90"
            and ev["deskew_wh"] == page["deskew_wh"]
            and a["caption_placement"] == r["caption_placement"] == "rotated_sidebar"
            and all(z["static_chrome_kind"] not in (None, "none") for z in (a, r))
            and v["caption_placement"] is None
            and v["static_chrome_kind"] != "none"
            and v["region_kind"] == v["semantic_role"] == "margin_sidebar"
            and v["n_static_lines_bucket"] in (None, "1")
            and not any(r[t + "_line_ids"] for t in ("mixed", "unresolved", "clerk"))
            and not r["mixed_line_splits"]
        ):
            continue
        line = ev["lines"][0]
        j = line["native_idx"]
        flags = [f["reason"] for f in m["variation"]["flags"] if f["native_idx"] == j]
        delta = line["delta_px"]
        if (
            not line["object_indices"]
            or line["changed_pixels"] <= 0
            or j not in clean
            or j not in indices
            or a["line_ids"] != [j]
            or r["static_line_ids"] != [j]
            or r["ownership_confidence_mask"] != {str(j): "proposed"}
            or flags not in ([], ["ocr_disagreement_on_identical_ink"])
            or (flags and event["caption_h_norm"] is not None)
            or any(t["counters"] for t in m["variation"]["evidence"] if t["native_idx"] == j)
            or not all(st.inside(delta, b) for b in rects[rid])
            or any(_cross(delta, b) for k, views in rects.items() if k != rid for b in views)
        ):
            continue
        pieces = [owners["spans"][i] for i in indices[j]]
        if all(
            _fixed(s, m["semantic"]["spans"][s["semantic_index"]], rid, bool(flags)) for s in pieces
        ):
            placement = dict(
                source="paired_stationery_and_pdf_ink",
                value="rotated_sidebar",
                native_idx=j,
                attribute_call_id=review["call_id"],
                owner_indices=indices[j],
                transcription_disputed=bool(flags),
            )
            out[rid] = dict(event, evidence=dict(ev, placement=placement))
    return out


def supplement(
    p,
    m,
    o,
    row,
    data,
    proof,
    review,
    page,
    *,
    frame,
    merged,
    boxes,
    independent,
    entry,
    rotation,
    image,
    vector,
    selected,
):
    """Extend authenticated ML grants only. The original targets are read-only."""
    if (
        review is None
        or review["decisions"] is None
        or (proof and "localized_objections" in proof["cells"])
    ):
        return entry, rotation
    d = review["decisions"]
    probe = any(a["basis"] == "entry_only" and a["id"] not in entry for a in d["regions"])
    if (
        d["missing"] != []
        or not (probe or rotation)
        or p["deskew_applied"]
        or p["clockwise_degrees"]
        or p["raster_only"]
        or m["typography"]["pdf_source"] != "pdf"
        or not page["effective_dpi"]
    ):
        return entry, rotation
    args = p, m, o, row, data, proof, review, page
    if rotation:
        allocation_captions._issued(p, m, o, row, data, proof, page, review)
        attribute_targets.decide(p, o, review)
    ids = merged["region_order"]
    tokens = dict(zip(ids, merged["regions"][: len(ids)], strict=True))
    rects = _envelopes(p, page, frame, tokens, boxes, independent)
    if rects is None:
        return entry, rotation
    if rotation:
        rotation = _placements(args, frame, tokens, rotation, rects)
    if probe:
        plans = list(_entry_plans(args, frame, tokens, entry, rects))
        if plans:
            entry = entry | _entries(args, plans, image, vector(), selected, rects)
    return entry, rotation
