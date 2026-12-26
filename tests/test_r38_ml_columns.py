"""Native citation, rectangle, gap, and reversible PDF tests for cargo overlays."""

from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

from scripts.r38_refine import ml_columns as mc
from scripts.r38_supervision.store import encode, sha


def _band():
    tick = dict(
        status="observed",
        measured_px=50.0,
        search_px=[23, 75],
        span_px=[15, 65],
        weight="thin",
        peak_continuity=1.0,
        support_px=50,
        width_px=2,
    )
    band = dict(
        status="dark_band",
        band_px=[49, 51],
        center_px=50.0,
        peak_samples=50,
        span_px=[15, 65],
        paths=[],
        pdf_status="no_matching_declaration",
    )
    local = mc.verified_rules._positive(band, {}, 100, 50.0, tick)
    s = dict(status="paired_raster", weight=None, band=band, local=local)
    u = dict(
        k=1,
        x_start=0.5,
        hdr_left_divider=None,
        body_left_divider=None,
        segments=dict(header=s, body=deepcopy(s)),
    )
    return u, dict(k=1, header=tick, body=deepcopy(tick))


def test_presence_requires_live_point_pair_and_unpadded_gap():
    u, e = _band()
    got = list(mc._paired(u, e, (25, 73), 100))
    assert [(s["k"], s["field"]) for s in got] == [
        (1, "hdr_left_divider"),
        (1, "body_left_divider"),
    ]
    assert not list(mc._paired(u, e, (49, 73), 100))
    assert not list(mc._paired(dict(u, x_start=None), e, (25, 73), 100))
    assert not list(mc._paired(dict(u, x_start=0.51), e, (25, 73), 100))
    e["body"]["support_px"] = 2
    with pytest.raises(ValueError, match="Unbound paired"):
        list(mc._paired(u, e, (25, 73), 100))


def _tick():
    u, e = _band()
    u["x_start"] = None
    u["segments"] = dict(
        header=dict(status="unresolved", local=dict(reasons=["weak_or_open"])),
        body=dict(status="uncertain_gap", possible_paths=[]),
    )
    e["header"].update(
        support_px=35,
        peak_continuity=0.7,
        vector_matches=[dict(object_id=[0], offset_px=0, width_pt=2, dashed=False, clipped=False)],
    )
    e["body"] = dict(status="no_supported_rule", peak_continuity=0)
    p = dict(
        cargo_columns=[{}, dict(x_start=0.2)],
        deskew_wh=[250, 100],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        deskew_applied=False,
        effective_dpi=72,
        clockwise_degrees=0,
        raster_pdf_rotation=0,
    )
    return u, e, (25, 73), p


def _rule():
    return (
        20,
        55,
        50,
        dict(
            kind="stroke",
            object_id=[0],
            clipped=False,
            dashed=False,
            rgba=[0, 0, 0, 255],
            p1=[50, 20],
            p2=[50, 55],
        ),
    )


def test_partial_tick_rejects_competing_location_existing_weight_or_body_signal():
    args = _tick()
    u, e, gap, p = args
    item = mc._tick(*args)
    assert item["x_start"] == 0.2
    assert not mc._tick(dict(u, hdr_left_divider="none"), e, gap, p)
    assert not mc._tick(dict(u, x_start=0.2), e, gap, p)
    assert not mc._tick(u, e, (50, 73), p)
    assert not mc._tick(u, e, gap, dict(p, deskew_applied=True))
    assert not mc._tick(u, e, gap, dict(p, cargo_columns=[{}, dict(x_start=0.201)]))
    assert not mc._tick(u, dict(e, body=dict(e["body"], peak_continuity=0.3)), gap, p)
    u["segments"]["body"]["possible_paths"] = [[0]]
    assert not mc._tick(*args)
    u["segments"]["body"]["possible_paths"] = []
    e["header"]["vector_matches"][0]["dashed"] = True
    assert not mc._tick(*args)


def test_partial_tick_separates_overprints_and_out_of_gap_evidence():
    item = mc._tick(*_tick())
    pred = _rule()
    raw = np.full((100, 250), 255, np.uint8)
    raw[20:55, 49:51] = 0
    proof = mc._path_plan(item, [pred], raw)
    assert proof["span_px"] == [20, 55] and proof["band_px"] == [49, 51]
    assert not mc._path_plan(item, [pred, pred], raw)
    assert not mc._path_plan(item, [(20, 45, *pred[2:])], raw)
    assert not mc._path_plan(item, [(*pred[:3], dict(pred[3], clipped=True))], raw)
    assert not mc._path_plan(item, [(*pred[:3], dict(pred[3], p1=[49, 20]))], raw)
    assert not mc._path_plan(dict(item, gap=(49, 73)), [pred], raw)
    assert not mc._change(raw, raw, proof)
    off = np.full_like(raw, 255)
    assert mc._change(raw, off, proof)
    off[42, 49:51] = 0
    assert not mc._change(raw, off, proof)


def _pdf():
    writer = PdfWriter()
    page = writer.add_blank_page(250, 100)
    stream = DecodedStreamObject()
    stream.set_data(b"0 G 2 w 50 45 m 50 80 l S 80 20 m 80 80 l S")
    page[NameObject("/Contents")] = writer._add_object(stream)
    b = BytesIO()
    writer.write(b)
    return b.getvalue()


def test_pdf_intervention_restores_and_rejects_unrelated_object(monkeypatch):
    payload = _pdf()
    doc = mc.pdf.PdfDocument(payload)
    try:
        page = doc[0]
        try:
            img = mc.stationery_pdf._bitmap(page, 72)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            witness = mc._path_plan(mc._tick(*_tick()), [_rule()], gray)
            for i in (0, 1):
                off = mc.stationery_pdf._suppress(page, [mc._path(page, [i])], 72, img)
                assert mc._change(gray, cv2.cvtColor(off, cv2.COLOR_BGR2GRAY), witness) == (i == 0)
            assert np.array_equal(mc.stationery_pdf._bitmap(page, 72), img)
        finally:
            page.close()
    finally:
        doc.close()
    item = mc._tick(*_tick())
    identity = dict(
        page_index=0,
        sha256=sha(payload),
        split="train",
        role="F",
        use="bill",
        owner="local",
        raster_only=False,
        training_approved=False,
        clockwise_degrees=0,
        raster_sha256="r",
        page_sha256="p",
    )
    frame = dict(deskew_M_fwd=[[1, 0, 0], [0, 1, 0]], effective_dpi=72)
    vector = dict(identity, source_kind="pdf")
    p = dict(
        frame, native_ref=identity, split_binding=identity, primitive_sha256=sha(encode(vector))
    )
    selected = dict(identity, artwork="primary", source_path="unused")
    monkeypatch.setattr(mc, "read_checked", lambda path, expected: payload)
    monkeypatch.setattr(
        mc.pixels_support, "Corroboration", lambda *a: SimpleNamespace(rules=[[_rule()]])
    )
    args = (p, dict(identity, **frame), img, gray, vector, selected, [item])
    assert mc._starts(*args)[0]["x_start"] == 0.2
    img[2, 2, :] = 0
    assert not mc._starts(*args)
    vector["role"] = "R"
    with pytest.raises(ValueError, match="Detached cargo"):
        mc._starts(*args)


def _title():
    p = dict(
        id="h",
        static_line_ids=[0, 1, 2],
        mixed_line_ids=[],
        clerk_line_ids=[],
        unresolved_line_ids=[],
        orientation="horizontal",
        box_norm_canonical=[0, 0, 1, 0.65],
        caption_placement="top_center",
        static_chrome_kind="cargo_col_hdrs",
    )
    cell = dict(
        line_ids=[0, 1, 2],
        basis="fixed",
        caption_placement="top_center",
        static_chrome_kind="cargo_col_hdrs",
    )
    t = dict(groups=[[1], [2]], line_ids=[1, 2])
    owners = [
        dict(
            region_id="h",
            native_idx=i,
            start=0,
            end=1,
            kind="fixed",
            layout_supported=True,
            reasons=[],
        )
        for i in range(3)
    ]
    pg = dict(
        deskew_wh=[100, 100],
        ocr_lines=[
            dict(text="X", box_deskewed=b)
            for b in ([38, 20, 62, 29], [12, 36, 32, 55], [52, 37, 81, 48])
        ],
    )
    gray = np.full((100, 100), 255, np.uint8)
    gray[32, :] = 0
    return p, cell, t, owners, pg, gray


def test_caption_and_table_citations_are_distinct():
    p, cell, t, owners, pg, gray = _title()
    answer = mc._banner(p, cell, t, owners, pg, gray)
    assert answer["start"] == 2
    assert answer["evidence"]["line_id"] == 0 and answer["evidence"]["groups"] == [[1], [2]]
    assert mc._banner(p, cell, dict(t, line_ids=[0, 1, 2]), owners, pg, gray) == answer
    assert not mc._banner(p, dict(cell, line_ids=[1, 2]), t, owners, pg, gray)
    assert not mc._banner(p, cell, dict(t, line_ids=[0, 1]), owners, pg, gray)
    assert not mc._banner(p, cell, dict(t, groups=[[2]]), owners, pg, gray)
    assert not mc._banner(p, cell, dict(t, groups=[[1], [1], [2]]), owners, pg, gray)
    assert not mc._banner(p, dict(cell, basis="mixed"), t, owners, pg, gray)
    assert not mc._banner(p, cell, t, owners, pg, np.full_like(gray, 255))
    assert not mc._banner(p, cell, t, [dict(owners[0], kind="counter"), *owners[1:]], pg, gray)
    assert not mc._banner(
        p, cell, t, [dict(owners[0], reasons=["disputed"]), *owners[1:]], pg, gray
    )


@pytest.mark.parametrize("title", [[12, 21, 32, 31], [34, 21, 65, 41], [32, 19, 66, 34]])
def test_column_or_intrusive_line_cannot_be_a_separated_title(title):
    args = _title()
    args[4]["ocr_lines"][0]["box_deskewed"] = title
    assert mc._banner(*args) is None


def _positive_track():
    u, e = _band()
    s = dict(
        k=0,
        x_start=0.1,
        used=True,
        hdr_left_divider="none",
        body_left_divider="none",
        box_px=[10, 20, 25, 40],
    )
    u.update(used=True, box_px=[73, 22, 82, 39])
    issued = []
    for q in (s, u):
        q["masks"] = {f: q[f] is not None for f in mc.masks.COLUMN}
        issued.append(dict(mask=q["masks"].copy(), values={f: q[f] for f in mc.masks.COLUMN}))
    src = dict(header_id="h", body_id="b", reasons=[], status="supported_groups", slots=[s, u])
    p = dict(pixel_audit=dict(table_evidence={"cargo": [e]}))
    frame = SimpleNamespace(eligible={"h", "b"}, centers={"h": True, "b": True})
    data = dict(
        tables=dict(cargo=issued),
        region_order=["h", "b"],
        regions=[
            dict(values=dict(semantic_role=a, region_kind=a))
            for a in ("cargo_header", "cargo_canvas")
        ],
    )
    obs = dict(local=dict(columns=dict(proposal_sha256="q", tables=dict(cargo=src))))
    return p, frame, data, obs


def test_no_reactivation_and_no_wrong_column():
    p, frame, data, o = _positive_track()
    source = mc._source(o, {"role": "F"}, data, None, None, frame)
    assert next(mc._pairs(source, data, p))[2] == (25, 73)
    assert not mc._source(o, {"role": "L"}, data, None, None, frame)
    assert not mc._source(o, {"role": "F"}, data, None, dict(errors=["failed"]), frame)
    assert not mc._source(o, {"role": "F"}, data, dict(erased_tracks=["cargo"]), None, frame)
    assert not mc._source(o, {"role": "F"}, data, dict(erased_tracks=[], erased=["h"]), None, frame)
    assert not mc._source(
        o,
        {"role": "F"},
        data,
        dict(erased_tracks=[], erased=[], cells={"localized_objections": True}),
        None,
        frame,
    )
    frame.eligible.remove("b")
    assert not mc._source(o, {"role": "R"}, data, None, None, frame)
    data["tables"]["cargo"][1]["values"]["x_start"] = 0.7
    with pytest.raises(ValueError, match="Changed positive"):
        list(mc._pairs(source, data, p))


def test_presence_without_pdf_does_not_mutate_support(monkeypatch):
    p, frame, data, o = _positive_track()
    p["role"] = "R"
    p["proposal_sha256"] = "q"
    row = dict(sha256="X", page_index=0, role="R", proposal_sha256="q")
    args = (p, {}, o, row, data, None, None, dict(role="R", deskew_wh=[100, 100]))
    kw = dict(frame=frame, merged=data, trace=row)
    original = deepcopy(args)
    monkeypatch.setattr(mc.allocation_captions, "_issued", lambda *a: None)
    monkeypatch.setattr(mc.track_scope, "_positive", lambda *a: None)
    assert not mc.needs_image(*args, **kw)
    got = mc.analyze(*args, **kw, image=None, vector=None, selected=None)
    assert len(got["drawn"]) == 2 and got["starts"] == [] and got["suffix"] is None
    assert args == original
    kw["trace"] = dict(row, page_index=1)
    with pytest.raises(ValueError, match="Detached cargo"):
        mc.analyze(*args, **kw, image=None, vector=None, selected=None)
