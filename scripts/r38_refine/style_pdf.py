"""Replay PDF/OCR run evidence for a Clerk style observation. No text output.

Verbatim means equality of the OCR fragment and concatenated PDFium text
for its complete aligned objects. PDFium can add spaces between positioned
runs. This test does not recover the PDF operator's original string bytes.
"""

from __future__ import annotations

import numpy as np

from scripts.r38_supervision.store import check
from scripts.r38_supervision.vectors_native import compose


def display(page, vector):
    """Map original PDF canvas units to the upright, deskewed working frame."""
    if vector["frame"] is None:
        check(not vector["objects"], "Missing PDF display frame")
        return None
    (a, c, e), (b, d, f) = page["deskew_M_fwd"]
    return compose((a, b, c, d, e, f), vector["frame"]["pdf_to_raster"])


def verify_geometry(page, vector, lines):
    """Reproject the native object quads before relying on the typed piece extents."""
    runs = [r for line in lines for r in line["runs"]]
    if not runs:
        return
    quads = np.asarray([vector["objects"][r["object_index"]]["quad_raster"] for r in runs])
    m = np.asarray(page["deskew_M_fwd"])
    points = quads @ m[:, :2].T + m[:, 2]
    boxes = np.column_stack((points.min(axis=1), points.max(axis=1)))
    check(np.array_equal(boxes, [r["box_px"] for r in runs]), "Changed vector geometry")


def verify_runs(line, text, vector, used):
    """Check that the aligned primitive sequence explains each nonspace character once."""
    runs = line["runs"]
    check(bool(runs) == (line["pdf_status"] == "exact_sequence"), "Missing aligned runs")
    if not runs:
        return
    end = 0
    for r in runs:
        j = r["object_index"]
        check(
            type(j) is int and 0 <= j < len(vector["objects"]) and j not in used,
            "Repeated or invalid PDF object",
        )
        used.add(j)
        obj = vector["objects"][j]
        a, b = r["span"]
        check(
            obj["kind"] == "text"
            and obj["active"]
            and not obj["clipped"]
            and obj["render_mode"] in (0, 1, 2)
            and end <= a < b <= len(text)
            and not text[end:a].strip()
            and text[a:b].strip() == text[a:b]
            and "".join(text[a:b].split()) == "".join(obj["text"].split()),
            "Detached PDF text run",
        )
        end = b
    check(not text[end:].strip(), "Missing run suffix")


def _placement(objects, transform):
    """Express a text object's em basis in pixels without inventing a renderer size."""
    first = objects[0]
    same = all(
        o["font_size"] == first["font_size"] and o["ctm"][:4] == first["ctm"][:4]
        for o in objects[1:]
    )
    a, b, c, d, x, y = compose(transform, first["ctm"])
    size = first["font_size"]
    return dict(
        first_origin_px=[x, y],
        last_origin_px=list(compose(transform, objects[-1]["ctm"])[4:]),
        # A horizontal scale, shear, or embedded form can change the basis.
        # Keep both vectors. The em is neither painted height nor text width.
        em_basis_px=[a * size, b * size, c * size, d * size] if same else None,
        homogeneous_basis=same,
    )


def observe(piece, runs, raw, vector, transform):
    """Only whole, uncrossed object runs can supply a fragment's PDF position."""
    a, b = piece["span"]
    selected = [r for r in runs if r["span"][0] < b and r["span"][1] > a]
    crossed = any(r["span"][0] < a or r["span"][1] > b for r in selected)
    if not selected or crossed:
        reason = "cross_boundary_run" if crossed else "unmatched"
        check(
            piece["pdf_box_status"] == reason and piece["pdf_box_px"] is None,
            "Fabricated PDF fragment geometry",
        )
        return dict(text_relation=reason, placement=None)
    boxes = np.asarray([r["box_px"] for r in selected])
    envelope = [*boxes[:, :2].min(axis=0), *boxes[:, 2:].max(axis=0)]
    check(
        piece["pdf_box_status"] == "observed" and piece["pdf_box_px"] == envelope,
        "Changed PDF fragment envelope",
    )
    objects = [vector["objects"][r["object_index"]] for r in selected]
    joined = "".join(obj["text"] for obj in objects)
    check(
        "".join(joined.split()) == "".join(raw[a:b].split()),
        "Unmatched PDF sequence inside fragment",
    )
    return dict(
        text_relation="verbatim" if joined == raw[a:b] else "whitespace_differs",
        placement=_placement(objects, transform),
    )
