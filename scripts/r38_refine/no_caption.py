"""Conditional A3/A4 zeros inside fully witnessed ruled cells.

Inputs are a trusted audit row, aligned native page and BGR array, the exact
ownership.analyze and verified_rules.analyze outputs, and release.Evidence
as originals. The caller verifies the audit and scope before dispatch. Only
cells with two matching full reads and no stationery assignments are tested.
An open cut does not establish that the entire cell is in view.

Inspect every pixel between four straight, continuous walls. Either the
whole interior is already white, or each nonwhite pixel must be removed by
the reversible suppression of independently proved historical entries. This
observes this filled original only. It cannot certify the template, text,
purpose of the cell or eligibility for reuse or training.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from threading import Lock

import numpy as np

from scripts.r38_supervision import extents, frames
from scripts.r38_supervision.store import address, check, encode, sha

from . import stationery_pdf, typography, verified_rules, verified_style

# PDFium is process-global. This is the only PDF rendering in this pass.
_RENDER = Lock()


def _result(rid, reason, proof=None):
    observed = proof is not None
    return dict(
        region_id=rid,
        source=reason if observed else None,
        n_static_lines_bucket="0" if observed else None,
        caption_h_norm=0.0 if observed else None,
        masks=dict(n_static_lines_bucket=observed, caption_h_norm=observed),
        reasons=[] if observed else [reason],
        proof=proof,
    )


def _agreement(region, comparison, caption):
    if (
        region["static_line_ids"]
        or region["mixed_line_ids"]
        or region["unresolved_line_ids"]
        or caption["source"] is not None
        or caption["stationery_line_ids"]
        or caption["masks"]["n_static_lines_bucket"]
        or caption["masks"]["caption_h_norm"]
        or "no_positive_stationery" not in caption["reasons"]
        or caption.get("incoming_disputes")
    ):
        return "stationery_or_unresolved"
    second = comparison["second"]
    if (
        not second
        or second["instance"] != "primary"
        or comparison["canonical_mask"] != "proposed"
        or comparison["status"] != "matched_proposal"
        or comparison["reasons"]
        or comparison["unresolved"]
        or any(
            comparison["first"][k] != region[k] or second[k] != region[k] or region[k] is None
            for k in ("orientation", "semantic_role", "region_kind")
        )
        or region["orientation"] != "horizontal"
        or region["caption_placement"] != "none"
        or region["static_chrome_kind"] != "none"
        or region["fill_style"] != "none"
    ):
        return "no_matching_uncaptioned_cell"
    if region["clerk_line_ids"] and caption["orientation"] != "horizontal":
        return "unconfirmed_axis"
    return None


def _entered(row, page, region, by_cell):
    """Require independent entry support on every non-space character."""
    rid = region["id"]
    atoms = by_cell[rid]
    ids = set(region["clerk_line_ids"])
    if ids != {a["native_idx"] for a in atoms}:
        return None
    sem = row["semantic"]
    refs = sem["refs"]["proof_spans"]
    used = set()
    cursor = defaultdict(int)
    for a in atoms:
        i, lo, hi = a["native_idx"], a["start"], a["end"]
        text = page["ocr_lines"][i]["text"]
        cell = sem["spans"][a["semantic_index"]]
        if (
            not a["layout_supported"]
            or a["kind"] != "entry"
            or a["basis"] != "historical_entry"
            or a["reasons"]
            or a["witnesses"]
            or not a["proof_indices"]
            or not cursor[i] <= lo < hi <= len(text)
            or text[cursor[i] : lo].strip()
            or cell["native_idx"] != i
            or not cell["start"] <= lo < hi <= cell["end"]
            or cell["proof_indices"] != a["proof_indices"]
            or cell["first"]["mask"] != "proposed"
            or any(
                not v or v["kind"] != "entry" or v["region_id"] != rid
                for v in (cell["first"], cell["second"])
            )
        ):
            return None
        for j in a["proof_indices"]:
            check(type(j) is int and 0 <= j < len(refs), "Invalid entry witness")
            s = refs[j]
            check(
                s["native_idx"] == i and s["start"] <= lo < hi <= s["end"],
                "Detached entry interval",
            )
            used.add(j)
        cursor[i] = hi
    if any(page["ocr_lines"][i]["text"][cursor[i] :].strip() for i in ids):
        return None
    return sorted(used)


def _walls(image, region, physical, audit):
    """Use inner edges of the actual measured bands. No extra crop or tolerance."""
    if not all(
        region["vlm_borders"][side] is True
        and e["coordinate_mask"]
        and e["status"] in ("pdf_and_raster", "paired_raster")
        for side, e in physical["edges"].items()
    ):
        return None
    bands = [audit["edges"][s]["band_px"] for s in verified_rules._SIDES]
    h, w = image.shape[:2]
    check(
        all(0 <= a < b <= (w, h)[i % 2] for i, (a, b) in enumerate(bands)), "Invalid wall footprint"
    )
    x, y, u, v = (b[1 if j < 2 else 0] for j, b in enumerate(bands))
    if x >= u or y >= v:
        return None
    for j, (a, b) in enumerate(bands):
        wall = image[a:b, x:u] if j % 2 else image[y:v, a:b].transpose(1, 0, 2)
        # Exact neutral stroke with solid black core, constant along its
        # whole length, including the antialiased flanks. A gap vetoes it.
        profile = wall[:, 0, 0]
        if profile.min() != 0 or profile.max() == 255 or not (wall == profile[:, None, None]).all():
            return None
    return [x, y, u, v]


def _allocated(box, region, proposal, allocation, page):
    """All incident native boxes, including blank detections, and other cells."""
    x, y, u, v = box

    def crosses(rect):
        a, b, c, d = rect
        return a < u and b < v and c > x and d > y

    for r in proposal["regions"]:
        if r["id"] == region["id"]:
            continue
        coords = allocation["allocation_px"].get(r["id"])
        if coords is None:
            coords = [a * page["deskew_wh"][j % 2] for j, a in enumerate(r["box_norm_canonical"])]
        if crosses(coords):
            return False
    ids = set(region["clerk_line_ids"])
    return all(
        stationery_pdf.inside(t["box_deskewed"], box)
        if t["native_idx"] in ids
        else not crosses(t["box_deskewed"])
        for t in page["ocr_lines"]
    )


def _intervene(originals, row, proposal, page, image, ids):
    key = address(row)
    proofs = originals.history.spans(key, page)
    check(
        [{k: v[k] for k in ("native_idx", "start", "end")} for v in proofs]
        == row["semantic"]["refs"]["proof_spans"]
        and all(
            page["ocr_lines"][v["native_idx"]]["text"][v["start"] : v["end"]] == v["text"]
            for v in proofs
        ),
        "Unbound independent entry evidence",
    )
    selected = originals.corpus.db.selected[key]
    vector = originals.vec.get(key)
    check(
        sha(encode(vector)) == proposal["primitive_sha256"]
        and np.array_equal(image, frames.image(selected)),
        "Changed original PDF evidence",
    )
    if vector["source_kind"] != "pdf" or vector["review_reasons"]:
        return None
    with _RENDER:
        observed, failed = stationery_pdf.observe(selected, page, vector, dict.fromkeys(ids), {})
    if failed:
        return None
    check(observed.keys() == set(ids), "Incomplete PDF intervention")
    return [observed[i] for i in ids]


def _residual(image, box, prints):
    """Test disjoint exactly attributable changes over the entire white interior."""
    x, y, u, v = box
    residual = image[y:v, x:u].copy()
    for rec in prints:
        rect = rec.proof["changed_box_px"]
        if not stationery_pdf.inside(rect, box):
            return False
        a, b, c, d = rect
        patch = residual[b - y : d - y, a - x : c - x]
        if not np.array_equal(patch, rec.patch(rect)):
            return False
        off = rec.patch(rect, off=True)
        changed = int(np.any(patch != off, axis=2).sum())
        if not changed or changed != rec.proof["changed_pixels"] or not (off == 255).all():
            return False
        patch[:] = off
    return bool((residual == 255).all())


def _measure(row, p, page, image, originals, rules, i, indices):
    r = p["regions"][i]
    rid = r["id"]
    physical = rules["regions"][i]
    audit = row["rules"]["regions"][i]
    check(physical["id"] == rid == audit["id"], "Detached physical region")
    if rid in row["allocation"]["allocation_px"]:
        return _result(rid, "unruled_allocation")
    check(
        physical == verified_rules._region(i, row, p, page["deskew_wh"], {}),
        "Changed physical evidence",
    )
    box = _walls(image, r, physical, audit)
    if box is None:
        return _result(rid, "incomplete_walls")
    if not _allocated(box, r, p, row["allocation"], page):
        return _result(rid, "allocation_conflict")
    ids = sorted(r["clerk_line_ids"])
    prints = []
    if ids:
        if originals is None:
            return _result(rid, "missing_originals")
        prints = _intervene(originals, row, p, page, image, ids)
        if not prints:
            return _result(rid, "unconfirmed_entry_ink")
    if not _residual(image, box, prints):
        return _result(rid, "unattributed_ink")
    proof = dict(
        interior_px=box,
        wall_index=i,
        entry_proof_indices=indices,
        native_ids=ids,
        interventions=[
            {**a.proof, "changed_box_px": list(a.proof["changed_box_px"])} for a in prints
        ],
        residual_nonwhite_pixels=0,
    )
    return _result(rid, "entry_removed_white" if ids else "blank_white", proof)


def analyze(row, proposal, page, image, owners, *, rules=None, originals=None):
    """Only true masks add observations. Leave all earlier captions unchanged."""
    p = proposal
    check(
        address(row)
        == address(p["native_ref"])
        == (page["source_sha256"], page["source_page_index"])
        and row["proposal_sha256"] == p["proposal_sha256"]
        and row["training_approved"]
        is p["training_approved"]
        is page["training_approved"]
        is owners["reuse_approved"]
        is owners["training_approved"]
        is False
        and page["split"] in ("train", "expansion")
        and page["use"] == "bill"
        and not page["raster_only"],
        "Detached or restricted no-caption input",
    )
    out = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        regions=None,
        counts={},
    )
    sem = row["semantic"]
    if sem is None:
        check(p["regions"] is owners["captions"] is owners["spans"] is None, "Missing ownership")
        return dict(out, counts={"reader_failed": 1})
    by_cell = defaultdict(list)
    for a in owners["spans"]:
        by_cell[a["region_id"]].append(a)
    disputed = {
        r["region_id"]
        for r in (row["targeted"]["regions"] if row["targeted"] else ())
        if r["reasons"]
    }
    results = []
    native_bound = physical_bound = False
    for i, (r, s, c) in enumerate(
        zip(p["regions"], sem["regions"], owners["captions"], strict=True)
    ):
        rid = r["id"]
        check(c["region_id"] == s["region_id"] == rid, "Reordered caption evidence")
        reason = "missing_second_read" if not sem["refs"]["review_sha256"] else _agreement(r, s, c)
        if reason is None and rid in disputed:
            reason = "focused_disagreement"
        if reason is None:
            if not native_bound:
                # Bind the original string before checking its Unicode intervals.
                verified_style._bind(row, p, page)
                typography._ownership(page["ocr_lines"], p["regions"])
                native_bound = True
            indices = _entered(row, page, r, by_cell)
            if indices is None:
                reason = "unproved_entry"
        if reason is not None:
            results.append(_result(rid, reason))
            continue
        if not physical_bound:
            verified_rules._bind(row, p, page)
            extents._geometry(page)
            if rules is None:
                rules = verified_rules.analyze(row, p, page)
            check(
                rules["proposal_sha256"] == p["proposal_sha256"]
                and rules["training_approved"] is rules["reuse_approved"] is False
                and image.dtype == np.uint8
                and image.shape == (*reversed(page["deskew_wh"]), 3)
                and sha(memoryview(np.ascontiguousarray(image)))
                == row["rules"]["deskewed_bgr_sha256"],
                "Detached no-caption physical input",
            )
            physical_bound = True
        if (
            page["deskew_applied"]
            or page["clockwise_degrees"]
            or page["deskew_M_fwd"] != [[1, 0, 0], [0, 1, 0]]
        ):
            results.append(_result(rid, "unsupported_frame"))
        else:
            results.append(_measure(row, p, page, image, originals, rules, i, indices))
    counts = Counter(r["source"] or r["reasons"][0] for r in results)
    return dict(out, regions=results, counts=dict(counts))
