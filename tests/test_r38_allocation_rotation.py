"""CCW supervision requires printed ink in the stated orientation."""

from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pypdfium2 as pdf
import pytest
from test_r38_vectors import _document

from scripts.r38_refine import allocation_rotation as rotation
from scripts.r38_refine import masks, stationery_pdf
from scripts.r38_supervision import vectors_native
from scripts.r38_supervision.store import encode, sha

_FORM = b"q 44 0 96 110 re W n BT /F1 9 Tf 0 1 -1 0 50 12 Tm (SIDEBAR) Tj ET Q"
_CCW = "rotated_ccw_90"


def _sample(tmp_path, content=_FORM):
    """Use a nested form and real raster. The OCR literal is intentionally different."""
    raw = _document(content=content)
    src = tmp_path / "control.pdf"
    src.write_bytes(raw)
    doc = pdf.PdfDocument(raw)
    doc.init_forms()
    pg = doc[0]
    try:
        image = stationery_pdf._bitmap(pg, 72)
        vector = vectors_native.observe_pdf(pg, 400, 500, 0)
    finally:
        pg.close()
        doc.close()
    raster = sha(cv2.imencode(".png", image)[1].tobytes())
    point = dict(sha256=sha(raw), page_index=0)
    meta = dict(
        use="bill",
        training_approved=False,
        split="train",
        role="F",
        raster_sha256=raster,
        page_sha256="b" * 64,
        raster_only=False,
        clockwise_degrees=0,
    )
    vector.update(**point, **meta, source_kind="pdf")
    selected = dict(**point, **meta, source_path=src, artwork="primary", owner=1)
    groups = dict(split_group_id=2, isolation_group_id=3)
    hdr = dict(**point, **meta, **groups, annotation_lane="development", proposal_sha256="c" * 64)
    row = dict(
        **hdr,
        blocks=[],
        target=True,
        attribute_call_id=None,
        annotation_holds=[],
        source_decision="bill_measured",
        native_record_sha256="d" * 64,
        route="measurements",
        transfer_approved=False,
    )
    qr = next(q for q in vector["objects"] if q["kind"] == "text")
    xs, ys = zip(*qr["quad_raster"], strict=True)
    a, b, u, v = (int(min(xs)) - 3, int(min(ys)) - 3, int(max(xs)) + 3, int(max(ys)) + 3)
    line = dict(
        native_idx=0,
        text="wrong OCR",
        box_raw=[a, b, u, v],
        polygon_raw=[[a, b], [u, b], [u, v], [a, v]],
    )
    details = dict(
        **meta,
        source_sha256=point["sha256"],
        source_page_index=0,
        deskew_wh=[400, 500],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        deskew_applied=False,
    )
    page = dict(**details, effective_dpi=72, ocr_lines=[line], width_raw=400, height_raw=500)
    first = dict(semantic_role="margin_sidebar", region_kind="margin_sidebar", orientation=_CCW)
    region = dict(
        **first,
        id="R01",
        caption_placement="rotated_sidebar",
        ownership_confidence_mask={"0": "proposed"},
        static_line_ids=[0],
    )
    p = dict(
        **details,
        native_ref=dict(**point, record_sha256=row["native_record_sha256"]),
        split_binding=dict(**point, **meta, **groups, owner=1),
        proposal_sha256=hdr["proposal_sha256"],
        stratum="control",
        reader_errors=[],
        regions=[region],
        primitive_sha256=sha(encode(vector)),
        diagnostics=dict(conflicting_native_ids=[]),
    )
    reading = dict(
        region_id="R01",
        first=first,
        second=dict(**first, instance="primary"),
        fields=dict.fromkeys(first, "matched_proposal"),
        reasons=[],
    )
    typed = dict(
        native_idx=0,
        id="R01",
        orientation=_CCW,
        axis_status="polygon_axis_only",
        polygon_box_px=[a, b, u, v],
    )
    m = dict(
        **hdr,
        typography=dict(pdf_source="pdf", lines=[typed]),
        semantic=dict(refs=dict(review_sha256="e" * 64), regions=[reading]),
        targeted=None,
        rules=dict(deskewed_bgr_sha256=sha(memoryview(image))),
    )
    cap = dict(
        region_id="R01",
        orientation_source="vertical_sign_unverified",
        orientation=None,
        caption_h_norm=None,
        reasons=["vertical_sign_unverified"],
        stationery_line_ids=[0],
        masks=dict(n_static_lines_bucket=True),
        n_static_lines_bucket="1",
    )
    span = dict(region_id="R01", native_idx=0, kind="fixed", layout_supported=True, reasons=[])
    o = dict(**hdr, local=dict(owners=dict(spans=[span], captions=[cap])))
    slot = masks.token(
        dict.fromkeys(masks.REGION) | first | dict(orientation=None, n_static_lines_bucket="1"),
        masks.REGION,
    )
    data = dict(region_order=["R01"], regions=[slot])
    frame = SimpleNamespace(boxes={"R01": []}, eligible={"R01"}, centers={"R01": []})
    return (p, m, o, row, data, None, None, page), dict(
        frame=frame, image=image, vector=vector, selected=selected
    )


def test_prior_direction_veto_prevents_rotation_plan(tmp_path):
    args, kw = _sample(tmp_path)
    args[2]["cell_history"] = dict(withheld_fields={"R02": ["orientation"]})
    assert rotation.needs_assets(*args, frame=kw["frame"])
    args[2]["cell_history"]["withheld_fields"]["R01"] = ["orientation", "caption_h_norm"]
    assert not rotation.needs_assets(*args, frame=kw["frame"])
    assert rotation.analyze(*args, **kw) == {}


def test_real_nested_clipped_ccw_restores_source_and_keeps_transverse_width(tmp_path):
    args, kw = _sample(tmp_path)
    assert rotation in rotation.modules()
    assert rotation.needs_assets(*args, frame=kw["frame"])
    original = deepcopy(args)
    before = kw["image"].copy()
    assert kw["vector"]["objects"][1]["clipped"]
    first = rotation.analyze(*args, **kw)
    assert rotation.analyze(*args, **kw) == first
    assert args == original and np.array_equal(before, kw["image"])
    assert kw["selected"]["sha256"] == sha(kw["selected"]["source_path"].read_bytes())
    rec = first["R01"]
    ev = rec["evidence"]
    (line,) = ev["lines"]
    assert rec["orientation"] == _CCW
    a, b, u, v = line["polygon_box_px"]
    assert u - a < v - b
    assert rec["caption_h_norm"] == (u - a) / 500
    assert ev["height_source"] == "ocr_whole_line" and ev["height_line_ids"] == [0]
    assert ev["source"] == "pdf_advance_visible_ink" and ev["deskew_wh"] == [400, 500]
    assert line["object_indices"] == [1] and line["changed_pixels"] > 0
    assert len(line["delta_sha256"]) == 64
    report = encode(rec)
    assert b"SIDEBAR" not in report and b"wrong OCR" not in report


@pytest.mark.parametrize(
    "stream",
    [
        b"BT /F1 9 Tf 0 -1 1 0 50 91 Tm (SIDEBAR) Tj ET",
        b"BT /F1 9 Tf 0 1 1 0 50 12 Tm (SIDEBAR) Tj ET",
        b"BT /F1 9 Tf 1 0 0 1 50 12 Tm (SIDEBAR) Tj ET",
        b"BT /F1 9 Tf 0.1 1 -1 0 50 12 Tm (SIDEBAR) Tj ET",
        b"BT /F1 9 Tf 3 Tr 0 1 -1 0 50 12 Tm (SIDEBAR) Tj ET",
        _FORM + b" 1 1 1 rg 0 0 170 110 re f",
        _FORM + b" 0 0 0 rg 47 28 1 2 re f",
        _FORM + b" BT /F1 5 Tf 0 -1 1 0 47 39 Tm (BAD) Tj ET",
    ],
)
def test_clockwise_reflected_horizontal_skewed_hidden_overpaint_or_mixed_refused(tmp_path, stream):
    args, kw = _sample(tmp_path, stream)
    assert rotation.analyze(*args, **kw) == {}


@pytest.mark.parametrize("mode", ["unresolved", "mixed_only", "entry", "held", "dispute"])
def test_direction_never_recovers_masked_or_mixed_height(tmp_path, mode):
    args, kw = _sample(tmp_path)
    p, m, o, _, data, *_ = args
    owners = o["local"]["owners"]
    if mode == "unresolved":
        m["semantic"]["regions"][0]["reasons"] = ["ownership:unresolved"]
        owners["captions"][0]["reasons"].append("unresolved_ownership")
        owners["spans"][0]["layout_supported"] = False
    if mode == "mixed_only":
        p["regions"][0]["static_line_ids"] = []
    if mode == "entry":
        owners["spans"][0]["kind"] = "entry"
    if mode == "held":
        data["regions"][0]["values"]["n_static_lines_bucket"] = None
        data["regions"][0]["mask"]["n_static_lines_bucket"] = False
    if mode == "dispute":
        owners["spans"][0]["reasons"] = ["stationery_varies"]
    rec = rotation.analyze(*args, **kw)["R01"]
    assert rec["orientation"] == _CCW and rec["caption_h_norm"] is None
    assert rec["evidence"]["height_line_ids"] == [] and rec["evidence"]["height_source"] is None


def test_a3_median_width_over_page_height_with_mixed_and_whole_lines():
    records = [
        dict(native_idx=i, polygon_box_px=[10, 20, 10 + w, 200]) for i, w in enumerate((5, 30, 9))
    ]
    out = rotation._reading(records, [0, 2], [450, 500])
    assert out["caption_h_norm"] == 0.014


def test_unissued_ineligible_and_colliding_claims_rejected(tmp_path):
    args, kw = _sample(tmp_path)
    frame = kw["frame"]
    p, m, o, row, d, *_ = args
    slot = d["regions"][0]
    sem = m["semantic"]["regions"][0]
    cap = o["local"]["owners"]["captions"][0]

    def holds():
        return not rotation.needs_assets(*args, frame=frame)

    for obj, k, bad in (
        (p, "deskew_applied", True),
        (p, "clockwise_degrees", 90),
        (p, "raster_only", True),
        (m["typography"], "pdf_source", "image"),
        (sem, "second", None),
        (sem["second"], "orientation", "horizontal"),
        (sem["second"], "instance", "compound"),
        (sem["second"], "semantic_role", "other_ref_box"),
        (sem, "reasons", ["different_boundaries"]),
        (slot["values"], "caption_placement", "top_left"),
        (slot["values"], "orientation", "horizontal"),
        (slot["values"], "caption_h_norm", 0.01),
        (slot["values"], "semantic_role", None),
        (cap, "orientation_source", "unsupported_pdf_advance"),
        (m, "targeted", dict(regions=[dict(region_id="R01")])),
        (p["diagnostics"], "conflicting_native_ids", [0]),
        (m["typography"]["lines"][0], "axis_status", "pdf_direction_conflict"),
    ):
        old = obj[k]
        obj[k] = bad
        assert holds()
        obj[k] = old
    frame.centers.clear()
    assert holds()
    frame.centers["R01"] = []
    frame.eligible.clear()
    assert holds()
    frame.eligible.add("R01")
    assert not holds()
    row["annotation_holds"] = ["scope"]
    with pytest.raises(ValueError, match="Unissued"):
        holds()


def test_detached_assets_and_changed_original_rejected(tmp_path):
    args, kw = _sample(tmp_path)
    m = args[1]
    kw["image"][0, 0] = 0
    with pytest.raises(ValueError, match="upright image"):
        rotation.analyze(*args, **kw)
    m["rules"]["deskewed_bgr_sha256"] = sha(memoryview(kw["image"]))
    assert rotation.analyze(*args, **kw) == {}
    kw["selected"]["source_path"].write_bytes(b"other")
    with pytest.raises(ValueError, match="Changed input"):
        rotation.analyze(*args, **kw)
    kw["vector"]["objects"][1]["active"] = False
    with pytest.raises(ValueError, match="assets"):
        rotation.analyze(*args, **kw)


def test_conflicting_blind_attributes_veto_and_no_ink_leak_into_peer(tmp_path):
    args, kw = _sample(tmp_path)
    p, m, o, _, d, *_ = args
    params = (
        p["regions"][0],
        m["semantic"]["regions"][0],
        o["local"]["owners"]["captions"][0],
        d["regions"][0],
    )
    assert rotation._paired(
        *params, dict(id="R01", line_ids=[0], caption_placement="rotated_sidebar", basis="issuer")
    )
    assert not rotation._paired(
        *params, dict(id="R01", line_ids=[0], caption_placement="top_left", basis="fixed")
    )
    assert not rotation._paired(
        *params, dict(id="R01", line_ids=[0], caption_placement="rotated_sidebar", basis="extra")
    )
    kw["frame"].boxes["R02"] = []
    with pytest.raises(ValueError, match="slots"):
        rotation.analyze(*args, **kw)
    del kw["frame"].boxes["R02"]
    args[-1]["ocr_lines"].append(args[-1]["ocr_lines"][0].copy())
    assert rotation.analyze(*args, **kw) == {}
