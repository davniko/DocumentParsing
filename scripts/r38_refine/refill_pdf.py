"""A closed development panel for single-object bill-number counterfactuals.

The control identifies an entered occurrence. The field name and destination
remain corroborated reader proposals. No source document is written back.
"""

from __future__ import annotations

import ctypes
import io
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pypdfium2 as pdf
from PIL import Image
from pypdfium2 import raw

from scripts.r38_supervision import native, vectors
from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    address,
    check,
    encode,
    read_checked,
    sha,
    table,
)
from scripts.r38_supervision.vectors_native import _inverse, compose

EXTRACTION = ROOT / "extraction-00822"
AUDIT = ROOT / "audit-00822"
PINS = {
    EXTRACTION.name: "60383ddb614c66c61c30df1fefd2382d271deb9abe171e50e29a5bc938f1525d",
    AUDIT.name: "91d4386021e9e76fe45283e8816ad08a48a97753576dae1d4060e8ec65696960",
}
# The same conspicuously artificial string at both positions, never a target.
MARKER = "TEST918273"


@dataclass(frozen=True)
class Case:
    page: dict
    lines: list
    proof: dict
    obj: dict
    transform: list
    dpi: float
    ink_sha: str


def _scope(row):
    return (
        row["annotation_lane"] == "development"
        and row["decision"] == "bill_measured"
        and row["split"] == "train"
        and row["role"] == "F"
        and row["use"] == "bill"
        and not row["annotation_holds"]
        and row["training_approved"] is False
    )


def _candidates(d):
    controls = d["semantic"]["refs"]["proof_spans"]
    regions = {r["region_id"]: r for r in d["style"]["regions"]}
    for z in d["style"]["pieces"]:
        r = regions[z["region_id"]]
        start, end = z["span"]
        ref = dict(native_idx=z["native_idx"], start=start, end=end)
        if (
            ref in controls
            and z["kind"] == "entered"
            and not z["held"]
            and z["text_relation"] == "verbatim"
            and r["role"] == "bl_number"
            and r["vacancy_px"]
        ):
            yield z, r, ref


def _case(db, vm, p, d, z, region, ref):
    binding = p["split_binding"]
    key = address(binding)
    page = db.selected[key]
    observation = db.get(key)
    vector = vm.get(key)
    lines = observation["ocr_lines"]
    i = z["native_idx"]
    rid = region["region_id"]
    (semantic,) = (s for s in d["semantic"]["spans"] if all(s[k] == v for k, v in ref.items()))
    (ink,) = (r for r in d["ink"]["regions"] if r["region_id"] == rid)
    (line,) = (t for t in d["typography"]["lines"] if t["native_idx"] == i)
    (run,) = line["runs"]
    obj = vector["objects"][run["object_index"]]
    check(
        all(
            r["split"] == "train"
            and r["use"] == "bill"
            and r["role"] == "F"
            and r["training_approved"] is False
            for r in (p, page, binding, observation, vector)
        )
        and page["artwork"] == "primary"
        and page["owner"] == binding["owner"]
        and vector["source_kind"] == "pdf"
        and observation["page_index"] == p["page_index"] == d["logical_index"] == 0
        and p["native_ref"]["record_sha256"] == db.pages[key]["record_sha256"]
        and p["primitive_sha256"] == vm.pages[key]["primitive_sha256"]
        and p["raster_sha256"] == page["raster_sha256"]
        and p["clockwise_degrees"] == p["pdf_rotate_meta"] == 0
        and not p["deskew_applied"]
        and p["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and semantic["status"] == "historical_entry"
        and semantic["placement_status"] == semantic["ownership_status"] == "matched_proposal"
        and not semantic["reasons"]
        and all(
            semantic[k]["kind"] == "entry" and semantic[k]["region_id"] == rid
            for k in ("first", "second")
        )
        and ink["vacancy_px"] == region["vacancy_px"]
        and ink["status"] == region["vacancy_status"] == "clear_run_at_test_height"
        and line["id"] == rid
        and run["span"] == z["span"] == [0, len(lines[i]["text"])]
        and obj["kind"] == "text"
        and obj["active"]
        and not obj["clipped"]
        and obj["text"] == lines[i]["text"]
        and obj["text"]
        and not any(MARKER in t["text"] for t in lines),
        "Unbound or ineligible refill control",
    )
    proof = dict(
        sha256=key[0],
        page_index=key[1],
        raster_sha256=p["raster_sha256"],
        proposal_sha256=p["proposal_sha256"],
        isolation_group_id=binding["isolation_group_id"],
        object_index=run["object_index"],
        region_id=rid,
        citation=ref,
        historical_proof_indices=semantic["proof_indices"],
        interior_px=ink["interior_px"],
        vacancy_px=ink["vacancy_px"],
        observed_edges=ink["observed_edges"],
        n_pages=p["n_pages"],
        training_approved=False,
        reuse_approved=False,
    )
    return Case(
        page,
        lines,
        proof,
        obj,
        vector["frame"]["raster_to_pdf"],
        p["effective_dpi"],
        d["ink"]["deskewed_bgr_sha256"],
    )


def panel():
    a, e = (
        json.loads(read_checked(base / "summary.json", PINS[base.name]))
        for base in (AUDIT, EXTRACTION)
    )
    check(
        a["selection_sha256"] == e["selection_sha256"] == PARENT
        and a["parents"][EXTRACTION.name] == PINS[EXTRACTION.name],
        "Wrong extraction",
    )
    rows = {address(r): r for r in table(AUDIT, "pages.jsonl", a["files"]) if _scope(r)}
    db, vm = native.NativeIndex(), vectors.VectorIndex()
    counts = Counter(measured_train_faces=len(rows))
    cases, candidates = [], set()
    for p in table(EXTRACTION, "proposals.jsonl", e["files"]):
        key = p["source_sha256"], p["source_page_index"]
        if key not in rows or p["stratum"] == "exposed":
            continue
        counts["nonexposed"] += 1
        if not p["control_spans"]:
            continue
        counts["with_controls"] += 1
        binding = p["split_binding"]
        check(
            address(binding) == key
            and binding["development_eligible"] is True
            and binding["disposition"] == "development",
            "Nondevelopment control",
        )
        row = rows[key]
        m = row["measurement"]
        check(m["file"] in a["files"], "Unbound measurement")
        with (AUDIT / m["file"]).open("rb") as stream:
            stream.seek(m["offset"])
            data = stream.read(m["length"])
        check(sha(data) == m["sha256"], "Measurement changed")
        d = json.loads(data)
        check(
            address(d) == key
            and d["annotation_lane"] == "development"
            and d["proposal_sha256"] == p["proposal_sha256"] == row["proposal_sha256"]
            and p["proposal_sha256"]
            == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"})),
            "Detached measurement",
        )
        for z, region, ref in _candidates(d):
            counts["controlled_candidate_pieces"] += 1
            candidates.add(key)
            if region["resolution_status"] == "matched_proposal":
                cases.append(_case(db, vm, p, d, z, region, ref))
    counts["candidate_faces"] = len(candidates)
    counts["matched_faces"] = len(cases)
    counts["isolation_groups"] = len({c.proof["isolation_group_id"] for c in cases})
    check(len(cases) == counts["isolation_groups"] == 4, "Development controls changed")
    return cases, counts


def intersects(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _inside(box, bounds):
    return bounds[0] <= box[0] < box[2] <= bounds[2] and bounds[1] <= box[1] < box[3] <= bounds[3]


def _crop(image, box):
    x, y, u, v = box
    return image[y:v, x:u]


def _ink(image, blank, case):
    yy, xx = np.nonzero(np.any(image != blank, axis=2))
    check(len(xx), "No visible occurrence")
    box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
    check(_inside(box, case.proof["interior_px"]), "Changed pixels outside field")
    crop = _crop(blank, box)
    check(np.all(crop == crop[0, 0]), "Other print under changed occurrence")
    check(
        not any(
            intersects(t["box_raw"], box)
            for t in case.lines
            if t["native_idx"] != case.proof["citation"]["native_idx"]
        ),
        "Neighboring detection at changed occurrence",
    )
    return dict(pixels=len(xx), box_px=box)


def _render(page, dpi):
    bitmap = page.render(
        scale=dpi / 72,
        rotation=0,
        may_draw_forms=True,
        fill_color=(255, 255, 255, 255),
        draw_annots=True,
        limit_image_cache=True,
        rev_byteorder=True,
    )
    try:
        return np.array(bitmap.to_pil().convert("RGB"))
    finally:
        bitmap.close()


def _set(obj, value):
    buf = (value + "\0").encode("utf-16le")
    words = (ctypes.c_ushort * (len(buf) // 2)).from_buffer_copy(buf)
    check(raw.FPDFText_SetText(obj.raw, words), "PDFium text edit failed")


def _displace(obj, case, box):
    x, y, u, v = box
    a, b, c, d = case.proof["vacancy_px"]
    dx, dy = (a + c - x - u) // 2, (b + d - y - v) // 2
    # A nested text object's translation is relative to its immediate form,
    # not the page. Remove all ancestor transforms before translating.
    local = obj.get_matrix().get()
    m = compose(compose(local, _inverse(case.obj["ctm"])), case.transform)
    matrix = raw.FS_MATRIX(*local)
    matrix.e += m[0] * dx + m[2] * dy
    matrix.f += m[1] * dx + m[3] * dy
    check(raw.FPDFPageObj_SetMatrix(obj.raw, ctypes.byref(matrix)), "PDFium translation failed")
    return dx, dy


def original(case):
    data = read_checked(case.page["raster_path"], case.proof["raster_sha256"])
    with Image.open(io.BytesIO(data)) as raster:
        rgb = np.array(raster.convert("RGB"))
    check(
        sha(memoryview(np.ascontiguousarray(rgb[:, :, ::-1]))) == case.ink_sha,
        "Measured image changed",
    )
    return rgb


def challenge(case):
    """Return only in-memory full-page rasters, with bounds checked on *all* changed pixels."""
    source = original(case)
    doc = pdf.PdfDocument(read_checked(case.page["source_path"], case.proof["sha256"]))
    try:
        doc.init_forms()
        page = doc[case.proof["page_index"]]
        try:
            obj = list(page.get_objects())[case.proof["object_index"]]
            check(
                obj.type == raw.FPDF_PAGEOBJ_TEXT
                and list(obj.get_matrix().get()) == case.obj["matrix"]
                and np.array_equal(_render(page, case.dpi), source),
                "Source replay failed",
            )
            check(raw.FPDFPageObj_SetIsActive(obj.raw, False), "Original deactivation failed")
            blank = _render(page, case.dpi)
            check(raw.FPDFPageObj_SetIsActive(obj.raw, True), "Original activation failed")
            check(np.array_equal(_render(page, case.dpi), source), "Original restoration failed")
            _set(obj, MARKER)
            anchor = _render(page, case.dpi)
            _set(obj, case.obj["text"])
            check(np.array_equal(_render(page, case.dpi), source), "Text restoration failed")
            _set(obj, MARKER)
            ink = {"source": _ink(source, blank, case), "anchor": _ink(anchor, blank, case)}
            box = ink["anchor"]["box_px"]
            dx, dy = _displace(obj, case, box)
            shifted = _render(page, case.dpi)
            check(raw.FPDFPageObj_SetIsActive(obj.raw, False), "Replacement deactivation failed")
            check(np.array_equal(_render(page, case.dpi), blank), "Changed fixed background")
        finally:
            page.close()
    finally:
        doc.close()
    ink["shifted"] = _ink(shifted, blank, case)
    new = ink["shifted"]["box_px"]
    i = case.proof["citation"]["native_idx"]
    check(
        _inside(ink["source"]["box_px"], case.lines[i]["box_raw"])
        and _inside(new, case.proof["vacancy_px"])
        and not intersects(new, ink["source"]["box_px"])
        and new == [coord + delta for coord, delta in zip(box, [dx, dy, dx, dy], strict=True)]
        and np.array_equal(_crop(anchor, box), _crop(shifted, new)),
        "Occurrence, placement or translated print changed",
    )
    return dict(ink=ink, displacement_px=[dx, dy]), dict(
        blank=blank, anchor=anchor, shifted=shifted
    )
