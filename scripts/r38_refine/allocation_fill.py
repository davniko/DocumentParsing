"""Private additional evidence for relative 'none' fill on issued R38 cells.

The consumer authenticates the original targets and associated measurements,
selection and applied alternate before calling. No target is mutated. Evidence
is conditional on the supplied allocation and does not assert blankness,
ownership, permission or a usable text area. Only an opaque text intervention
on the source PDF is allowed. No PDF, raster or native string leaves memory.
"""

from __future__ import annotations

import math
import sys
import threading
from collections import Counter, defaultdict

import numpy as np

from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import masks, stationery_pdf, typography, verified_fill

# PDFium page-object edits are process-global unsafe even on independent
# documents. Keep the entire open/render/edit/restore/close lifetime serial.
_PDF_LOCK = threading.Lock()
_WHITE = [255, 255, 255]
_REASON = "inconsistent_local_paint"


def modules():
    return [
        sys.modules[__name__],
        controls,
        frames,
        masks,
        stationery_pdf,
        typography,
        *verified_fill.modules(),
    ]


def _changed(alt, m, o):
    if alt is None:
        return set()
    check(
        alt["proposal_sha256"] == m["proposal_sha256"]
        and alt["training_approved"] is alt["reuse_approved"] is False
        and alt["geometry"]["original_boxes"] == o["screen"]["boxes"]
        and alt["observation_sha256"]
        == sha(encode({k: v for k, v in alt.items() if k != "observation_sha256"})),
        "Detached fill alternate",
    )
    before = alt["geometry"]["original_boxes"]
    after = alt["geometry"]["alternate_boxes"]
    changed = {z["region_id"] for z in alt["changes"]}
    check(
        before.keys() == after.keys()
        and changed == {rid for rid, box in before.items() if after[rid] != box},
        "Unbound changed region",
    )
    return changed


def _issued_slots(p, issued):
    """Look up targets by ID. Evidence index always addresses the proposal."""
    order = issued["region_order"]
    slots = dict(zip(order, issued["regions"][: len(order)], strict=True))
    check(
        len(slots) == len(order) == len(p["regions"])
        and slots.keys() == {r["id"] for r in p["regions"]},
        "Detached issued regions",
    )
    return slots


def _plan(m, p, o, page, issued, alternate):
    check(
        address(m)
        == address(o)
        == address(p["split_binding"])
        == (page["source_sha256"], page["source_page_index"])
        and m["proposal_sha256"] == o["proposal_sha256"] == p["proposal_sha256"]
        and m["annotation_lane"] == o["annotation_lane"] in {"development", "known_form"}
        and all(row["training_approved"] is False for row in (p, m, o, page, p["split_binding"]))
        and o["reuse_approved"] is False
        and p["split"] == page["split"] in {"train", "expansion"}
        and p["use"] == page["use"] == "bill"
        and p["raster_only"] is page["raster_only"] is False
        and p["stratum"] != "exposed"
        and p["regions"]
        and not p["reader_errors"],
        "Unbound or restricted fill candidate",
    )
    if (
        page["clockwise_degrees"] != 0
        or page["deskew_applied"]
        or not page["effective_dpi"]
        or m["rules"]["source_kind"] != "pdf"
    ):
        return "unsupported_source", {}
    fill = o["local"]["fill"]
    paper = fill["paper"]
    if not paper["supported"] or paper["bgr"] != _WHITE:
        return "no_white_majority", {}
    blocked = _changed(alternate, m, o) | set(m["allocation"]["allocation_px"])
    if o["alternate"] is not None and o["alternate"]["changes"]:
        check(alternate == o["alternate"], "Missing original alternate")
    slots = _issued_slots(p, issued)
    check(
        fill["proposal_sha256"] == p["proposal_sha256"]
        and fill["primitive_sha256"] == p["primitive_sha256"]
        and fill["training_approved"] is fill["reuse_approved"] is False,
        "Detached source region order or fill",
    )
    candidates = {}
    for i, (r, prior) in enumerate(zip(p["regions"], fill["regions"], strict=True)):
        rid = r["id"]
        slot = slots[rid]
        check(prior["id"] == rid, "Detached initial background")
        if (
            rid in blocked
            or prior["reason"] != _REASON
            or r["fill_style"] != "none"
            or not any(slot["mask"].values())
            or slot["mask"]["fill_style"]
        ):
            continue
        box = r["box_norm_canonical"]
        check(
            prior["mask"] is False
            and prior["fill_style"] is None
            and slot["values"]["fill_style"] is None
            and r["fill_de"] < verified_fill._DELTA
            and o["screen"]["boxes"][rid] == box
            and all(slot["values"][name] in (None, box[j]) for j, name in enumerate(masks.XY)),
            "Conflicting allocation or prior fill",
        )
        candidates[rid] = i
    lined = {z["id"] for z in m["typography"]["lines"] if z["runs"]}
    return "no_eligible_cells", {rid: i for rid, i in candidates.items() if rid in lined}


def needs_assets(m, p, o, page, issued, *, alternate):
    """Test the authenticated original payload before loading vector/raster assets."""
    return bool(_plan(m, p, o, page, issued, alternate)[1])


def _bind(m, p, o, page, selected, vector, image, candidates):
    prior = o["local"]["fill"]
    check(
        address(selected) == address(vector) == address(m) == address(p["native_ref"])
        and selected["owner"] == vector["owner"] == p["split_binding"]["owner"]
        and selected["training_approved"]
        is selected["raster_only"]
        is vector["raster_only"]
        is False
        and selected["artwork"] == "primary"
        and vector["source_kind"] == "pdf"
        and all(
            selected[key] == vector[key] == page[key]
            for key in ("use", "split", "role", "raster_sha256", "page_sha256", "clockwise_degrees")
        )
        and p["effective_dpi"] == page["effective_dpi"] > 0
        and p["deskew_applied"] is page["deskew_applied"] is False
        and p["raster_sha256"] == selected["raster_sha256"]
        and page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and p["native_ref"]["record_sha256"] == controls._raw_hash(page)
        and m["rules"]["deskewed_bgr_sha256"] == prior["deskewed_bgr_sha256"],
        "Detached allocation fill assets",
    )
    if image is None:
        image = frames.image(selected)
    verified_fill._bind(m, p, page, image, vector)
    paper = verified_fill._paper(image, p["pixel_audit"]["page_bg_lab"])
    check(paper == prior["paper"], "Changed paper reference")
    panels = list(verified_fill._panels(page, vector))
    for i in candidates.values():
        old = verified_fill._region(
            p["regions"][i],
            m["semantic"]["regions"][i],
            page,
            image,
            paper,
            panels,
            m["allocation"]["allocation_px"],
        )
        check(old == prior["regions"][i], "Changed initial paint evidence")
    return image


def _runs(m, p, page, vector, candidates):
    """Re-establish exact spatial and textual run correspondence independently."""
    lines = page["ocr_lines"]
    groups, blocked, _ = typography._candidates(lines, vector)
    partition = typography._ownership(lines, p["regions"])
    used = set()
    runs = defaultdict(list)
    for t in m["typography"]["lines"]:
        rid = t["id"]
        if rid not in candidates or not t["runs"]:
            continue
        i = t["native_idx"]
        line = lines[i]
        status, _, linked = typography._align(vector, groups[i], line, np.eye(2, 3))
        check(
            partition[i][0]["id"] == rid
            and i not in blocked
            and line["native_idx"] == i
            and line["box_raw"] == t["polygon_box_px"]
            and status == t["pdf_status"] == "exact_sequence"
            and linked == t["runs"],
            "Unbound PDF text run",
        )
        for run in linked:
            j = run["object_index"]
            check(j not in used, "Reused PDF text object")
            used.add(j)
            obj = vector["objects"][j]
            if typography._exclusion(obj) or obj["render_mode"] != 0 or obj["fill_rgba"][3] != 255:
                continue
            # The union with the native line covers lateral bearings that
            # PDFium can place beyond an individual run's ink bounds.
            extent = stationery_pdf.hull([line["box_raw"], run["box_px"]])
            runs[rid].append((i, j, extent))
    return runs


def _render(selected, vector, indices, dpi, original):
    data = read_checked(selected["source_path"], selected["sha256"])
    with _PDF_LOCK:
        doc = stationery_pdf.pdf.PdfDocument(data)
        try:
            doc.init_forms()
            sheet = doc[selected["page_index"]]
            try:
                if not np.array_equal(stationery_pdf._bitmap(sheet, dpi), original):
                    return "render_mismatch", None
                objects = [
                    stationery_pdf._object(sheet, vector["objects"][j]["object_id"])
                    for j in indices
                ]
                if len({stationery_pdf._ptr(obj) for obj in objects}) != len(objects):
                    return "shared_object", None
                # _suppress restores active flags in finally and verifies
                # every BGR pixel against the baseline after restoration.
                return None, stationery_pdf._suppress(sheet, objects, dpi, original)
            finally:
                sheet.close()
        finally:
            doc.close()


def _proof(original, off, interior, runs, rid):
    x, y, u, v = interior
    before = original[y:v, x:u]
    after = off[y:v, x:u]
    if not np.all(after == 255):
        return "residual_ink", None
    changed = np.any(before != after, axis=2)
    if not changed.any():
        return "unchanged", None
    # Rendering one page once is safe only when a second suppressed
    # region cannot contribute within the observed text footprint.
    own = np.zeros(changed.shape, dtype=bool)
    for key, items in runs.items():
        for _, _, (a, b, c, d) in items:
            left, top = max(x, math.floor(a)), max(y, math.floor(b))
            right, bottom = min(u, math.ceil(c)), min(v, math.ceil(d))
            if left >= right or top >= bottom:
                continue
            area = np.s_[top - y : bottom - y, left - x : right - x]
            if key == rid:
                own[area] = True
            elif changed[area].any():
                return "interfering_run", None
    if (changed & ~own).any():
        return "outside_text", None
    return "confirmed", dict(
        interior_px=list(interior),
        pixels=changed.size,
        changed_pixels=int(changed.sum()),
        object_indices=[j for _, j, _ in runs[rid]],
        native_indices=sorted({i for i, _, _ in runs[rid]}),
    )


def analyze(m, p, o, page, issued, *, selected, vector, alternate, image=None):
    """Bind the issued payload and return only additional positive observations."""
    masks.validate(issued)
    reason, candidates = _plan(m, p, o, page, issued, alternate)
    evidence = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        issued_sha256=sha(encode(issued)),
        alternate_sha256=alternate["observation_sha256"] if alternate is not None else None,
        primitive_sha256=p["primitive_sha256"],
        raster_sha256=page["raster_sha256"],
        training_approved=False,
        reuse_approved=False,
        scope="conditional_fill_only",
        regions=[],
        intervention=None,
    )
    counts = Counter(candidates=len(candidates))

    def result(status):
        output = dict(evidence, reason=status, counts=dict(counts))
        return dict(output, observation_sha256=sha(encode(output)))

    if not candidates:
        return result(reason)
    image = _bind(m, p, o, page, selected, vector, image, candidates)
    runs = _runs(m, p, page, vector, candidates)
    counts["no_opaque_runs"] = len(candidates) - len(runs)
    indices = sorted(j for items in runs.values() for _, j, _ in items)
    if not indices:
        return result("no_opaque_runs")
    dpi = page["effective_dpi"]
    problem, off = _render(selected, vector, indices, dpi, image)
    if problem:
        return result(problem)
    fill = o["local"]["fill"]
    evidence["intervention"] = dict(
        dpi=dpi,
        object_indices=indices,
        paper_bgr=_WHITE.copy(),
        before_sha256=fill["deskewed_bgr_sha256"],
        restored_equal=True,
        suppressed_sha256=sha(memoryview(np.ascontiguousarray(off))),
    )
    for rid, i in candidates.items():
        if rid not in runs:
            continue
        prior = fill["regions"][i]
        reason, proof = _proof(image, off, prior["proof"]["interior_px"], runs, rid)
        counts[reason] += 1
        if proof:
            evidence["regions"].append(
                dict(
                    id=rid,
                    index=i,
                    fill_style="none",
                    mask=True,
                    prior_sha256=sha(encode(prior)),
                    proof=proof,
                )
            )
    return result("confirmed" if evidence["regions"] else "no_complete_witness")
