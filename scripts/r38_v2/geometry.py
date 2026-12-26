"""One unissued compartment side, measured at a shared physical wall.

The V1 allocation vetoed a proposal because a four-wall compartment with
exactly its assigned lines lay elsewhere. A tighter search around the old
extent cannot recover a wall outside that search. Use the independent
compartment only when three issued sides already agree and the fourth is
corroborated end to end by unchanged peers. Never adjust an issued point,
resolve disputed content, or use another proposed grant as evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from scripts.r38_refine import (
    allocation_ruled,
    allocation_support,
    masks,
    open_edges,
    verified_rules,
)
from scripts.r38_supervision import extents
from scripts.r38_supervision.store import check, encode, sha

from .claims import Claim

_VETO = "competing_physical_compartment"


@dataclass(frozen=True)
class _Extension:
    rid: str
    side: int
    previous: list
    revised: list
    native: tuple
    rectangle: int
    anchors: dict


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _order(boxes):
    def position(rid):
        x, y, u, v = boxes[rid]
        return y, x, v, u, rid

    return sorted(boxes, key=position)


def _paths(band):
    if band["status"] != "dark_band" or band["pdf_status"] != "corroborated":
        return set()
    return {
        (tuple(w["object_id"]), path["center_px"], tuple(w["span_px"]))
        for path in band["paths"]
        for w in path["witnesses"]
    }


def _anchors(page, frame, slots, det, box, rid, j):
    """Cover the full span with peers independently issued on this PDF path."""
    axis = 1 - j % 2
    k = (j + 2) % 4
    side = masks.SIDES[k]
    # A peer's orthogonal extents need not be issued. Require a *single*
    # common declaration covering both endpoints of the candidate itself.
    n = page.native["deskew_wh"][axis]
    wall = {
        path
        for path in _paths(det["edges"][masks.SIDES[j]])
        if path[2][0] <= box[axis] * n + verified_rules._PIXEL
        and path[2][1] >= box[axis + 2] * n - verified_rules._PIXEL
    }
    bands = {r["id"]: r["edges"] for r in page.measurement["rules"]["regions"]}
    observed = {r["id"]: r["edges"] for r in page.observation["local"]["rules"]["regions"]}
    anchors = {}
    shared = wall.copy()
    for peer, other in frame.boxes.items():
        if peer == rid or peer not in frame.eligible or other[k] != box[j]:
            continue
        lo, hi = max(other[axis], box[axis]), min(other[axis + 2], box[axis + 2])
        if lo >= hi or page.ml["border_present"][peer][side] is not True:
            continue
        proof = observed[peer][side]
        if (
            proof["status"] != "pdf_and_raster"
            or proof["coordinate_mask"] is not True
            or proof["coordinate_norm"] != box[j]
            or slots[peer]["values"][masks.XY[k]] != box[j]
        ):
            continue
        common = wall & _paths(bands[peer][side])
        if common:
            shared.intersection_update(common)
            anchors[peer] = [lo, hi]
    if not shared:
        return None
    cursor = box[axis]
    for lo, hi in sorted(anchors.values()):
        if lo > cursor:
            return None
        cursor = max(cursor, hi)
    if cursor != box[axis + 2]:
        return None
    obj, center, span = min(shared)
    return {
        peer: dict(span=interval, object_id=list(obj), center_px=center, path_span_px=list(span))
        for peer, interval in anchors.items()
    }


def _missing(token):
    if not all(token["mask"][f] for f in ("semantic_role", "region_kind")):
        return None
    missing = [j for j, field in enumerate(masks.XY) if not token["mask"][field]]
    if len(missing) != 1:
        return None
    return missing[0]


def _candidate(page, frame, slots, r, j):
    rid = r["id"]
    if rid not in frame.eligible or rid not in frame.centers:
        return None
    token = slots[rid]
    field, side = masks.XY[j], masks.SIDES[j]
    old = frame.boxes[rid]
    limit = frame.centers[rid][j]
    check(
        all(token["values"][f] == (None if i == j else old[i]) for i, f in enumerate(masks.XY))
        and page.ml["bounds"].get(rid) == {field: limit}
        and page.ml["border_present"][rid][side] is None
        and token["values"]["border_" + side] is None,
        "Detached one-side position or bound",
    )
    e = r["edge_details"][side]
    if (
        r["vlm_borders"][side] is not True
        or e["status"] != "no_supported_rule"
        or e["weight"] != "none"
    ):
        return None
    native = tuple(sorted(map(int, r["ownership_confidence_mask"])))
    rects = page.measurement["rules"]["rectangles"]
    hits = [
        i
        for i, rect in enumerate(rects)
        if rect["all_pdf_corroborated"] and tuple(rect["native_centers"]) == native
    ]
    if not native or len(hits) != 1:
        return None
    (idx,) = hits
    det = rects[idx]
    wh = page.native["deskew_wh"]
    ev = verified_rules._rectangle(idx, det, wh)
    check(ev == page.observation["local"]["rules"]["rectangles"][idx], "Detached compartment")
    for i, s in enumerate(masks.SIDES):
        edge = ev["edges"][s]
        if (
            edge["status"] != "pdf_and_raster"
            or not edge["coordinate_mask"]
            or not edge["weight_mask"]
            or (i != j and abs(old[i] * wh[i % 2] - edge["center_px"]) > verified_rules._PIXEL)
        ):
            return None
    value = ev["edges"][side]["coordinate_norm"]
    direction = -1 if j < 2 else 1
    end = e["search_px"][j // 2]
    # The previously unmeasured side alone must explain the V1 conflict.
    if (
        not 0 <= value <= 1
        or direction * (value - old[j]) <= verified_rules._SHARED
        or direction * (det["box_px"][j] - end) <= 0
    ):
        return None
    check(direction * (value - limit) > 0, "Contradictory point and bound")
    revised = list(old)
    revised[j] = value
    if any(_overlap(other, revised) for peer, other in frame.boxes.items() if peer != rid):
        return None
    if _order(frame.boxes) != _order({**frame.boxes, rid: revised}):
        return None
    anchors = _anchors(page, frame, slots, det, revised, rid, j)
    if not anchors:
        return None
    return _Extension(rid, j, old, revised, native, idx, anchors)


def _native_clear(candidate, box, geometry, lines):
    """Preserve both center inventories. Allow only pixel-level OCR spill."""
    _, bounds, points = geometry
    for xy in (points[:, :2], (bounds[:, :2] + bounds[:, 2:]) / 2):
        inside = ((xy > box[:2]) & (xy < box[2:])).all(axis=1)
        closed = ((xy >= box[:2]) & (xy <= box[2:])).all(axis=1)
        if not np.array_equal(inside, closed) or tuple(np.flatnonzero(inside)) != candidate.native:
            return False
    own = list(candidate.native)
    overlap = np.minimum(bounds[:, 2:], box[2:]) - np.maximum(bounds[:, :2], box[:2])
    involved = set(np.flatnonzero((overlap > 0).all(axis=1)))
    measured = {line["native_idx"] for line in lines if _overlap(line["polygon_box_px"], box)}
    if involved != measured:
        return False
    overlap[own] = 0
    outside = np.maximum(box[:2] - bounds[own, :2], bounds[own, 2:] - box[2:])
    return max(overlap.min(axis=1).max(), outside.max()) <= verified_rules._PIXEL


def _text_boxes(page):
    vector = page.source.vec.get(page.key)
    check(vector and sha(encode(vector)) == page.proposal["primitive_sha256"], "Detached PDF")
    transform = np.asarray(page.native["deskew_M_fwd"])
    boxes = {}
    for i, obj in enumerate(vector["objects"]):
        if obj["kind"] != "text":
            continue
        xy = np.asarray(obj["quad_raster"]) @ transform[:, :2].T + transform[:, 2]
        check(np.isfinite(xy).all(), "Invalid PDF text quad")
        # A foreign object remains an obstacle even when it lacks a text
        # mapping. Only unclipped ordinary filled text can witness ownership.
        visible = (
            obj["active"]
            and not obj["clipped"]
            and obj["render_mode"] == 0
            and bool(obj["text"] and obj["text"].strip())
        )
        boxes[i] = ((*xy.min(0), *xy.max(0)), visible)
    return boxes


def _text_clear(candidate, box, lines, eligible, pdf):
    """All owned runs stay inside. An intersecting foreign quad is a veto."""
    mine = set()
    seen = set()
    foreign = set()
    for line in lines:
        idx = line["native_idx"]
        own = idx in candidate.native
        if not own and not _overlap(line["polygon_box_px"], box):
            continue
        if (
            line["id"] not in eligible
            or ((line["id"] == candidate.rid) != own)
            or line["pdf_status"] != "exact_sequence"
            or line["unaligned_objects"]
            or not line["runs"]
        ):
            return False
        if own:
            seen.add(idx)
        (mine if own else foreign).update(run["object_index"] for run in line["runs"])
    if seen != set(candidate.native) or mine & foreign or not (mine | foreign) <= pdf.keys():
        return False
    for i, (other, visible) in pdf.items():
        if i in mine:
            if not visible or not (
                box[0] < other[0] and box[1] < other[1] and other[2] < box[2] and other[3] < box[3]
            ):
                return False
        elif _overlap(other, box):
            return False
    return True


def _raster(candidate, box, native, image):
    """Require white paper in the extension and a single visible wall."""
    j = candidate.side
    axis = j % 2
    lo, hi = (math.ceil(x - 0.5) for x in box[1 - axis :: 2])
    old = candidate.previous[j] * native["deskew_wh"][axis]
    # Exclude two pixels at the three wall contacts for stroke spread,
    # matching the verified-rules flank width tolerance.
    margin = verified_rules._WIDTH_PX
    if j < 2:
        a, b = math.ceil(box[j]) + margin, math.floor(old)
    else:
        a, b = math.ceil(old), math.floor(box[j]) - margin
    start, stop = lo + margin, hi - margin
    roi = (start, a, stop, b) if axis else (a, start, b, stop)
    if not open_edges._inside(native, *roi):
        return None
    x, y, u, v = roi
    if not np.all(image[y:v, x:u] == 255):
        return None
    signal, proof = allocation_ruled._profile(native, image, axis, box[j], [lo, hi])
    if signal != "continuous" or abs(proof["profile_center_px"] - box[j]) > verified_rules._PIXEL:
        return None
    return dict(paper_px=list(roi), profile=proof)


def _independent(extensions, boxes):
    """Do not chain grants, use a moving witness, or let two extensions collide."""
    revised = {**boxes, **{rid: c.revised for rid, c in extensions.items()}}
    if _order(revised) != _order(boxes):
        return
    for rid, c in extensions.items():
        if c.anchors.keys() & extensions.keys():
            continue
        if any(_overlap(other.revised, c.revised) for k, other in extensions.items() if k != rid):
            continue
        yield c


def claims(page):
    if page.manifest["role"] != "F" or page.ml is None:
        return
    diagnostic = page.ml_trace["diagnostics"]
    if "restricted" in diagnostic:
        return
    veto = diagnostic["box_veto"]
    if _VETO not in veto.values():
        return
    targets = page.ml["targets"]
    order = targets["region_order"]
    slots = dict(zip(order, targets["regions"][: len(order)], strict=True))
    missing = {
        rid: j
        for rid, reason in veto.items()
        if reason == _VETO and (j := _missing(slots[rid])) is not None
    }
    if not missing:
        return
    p, m, o = page.proposal, page.measurement, page.observation
    check(
        p["role"] == "F"
        and page.ml["field_supervision_approved"] is True
        and page.ml["training_approved"] is False
        and page.ml["proposal_sha256"] == p["proposal_sha256"],
        "Wrong geometry scope",
    )
    if p["reader_errors"]:
        return
    frame = allocation_support.prepare(
        p,
        m,
        o,
        page.manifest,
        page.local["targets"],
        page.local_trace["proof"] if page.local_trace is not None else None,
        page.native,
    )
    check(
        len(order) == len(slots)
        and slots.keys() == frame.boxes.keys()
        and all(
            slots[rid]["values"][field] in (None, box[i])
            for rid, box in frame.boxes.items()
            for i, field in enumerate(masks.XY)
        ),
        "Wrong geometry inventory or issued position",
    )
    extensions = {}
    for r in p["regions"]:
        if r["id"] in missing:
            candidate = _candidate(page, frame, slots, r, missing[r["id"]])
            if candidate is not None:
                extensions[r["id"]] = candidate
    if not extensions:
        return
    geometry = extents._geometry(page.native)
    lines = m["typography"]["lines"]
    wh = np.tile(page.native["deskew_wh"], 2)
    pdf = image = None
    for c in _independent(extensions, frame.boxes):
        box = wh * c.revised
        if not _native_clear(c, box, geometry, lines):
            continue
        if pdf is None:
            pdf = _text_boxes(page)
        if not _text_clear(c, box, lines, frame.eligible, pdf):
            continue
        if image is None:
            image = page.image
            allocation_support.bind_image(image, page.native, m)
        evidence = _raster(c, box, page.native, image)
        if evidence is not None:
            yield Claim(
                ("region", c.rid, masks.XY[c.side]),
                c.revised[c.side],
                "shared_compartment_wall",
                dict(
                    rectangle=c.rectangle,
                    native_ids=list(c.native),
                    anchors=c.anchors,
                    allocated=c.previous[c.side],
                    bound=frame.centers[c.rid][c.side],
                    **evidence,
                ),
            )
