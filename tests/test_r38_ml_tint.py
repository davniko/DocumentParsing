"""Independent, synthetic controls for two additional positive paint witnesses."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from test_r38_fill_evidence import _seal
from test_r38_ml_projection_audit import _example, _set
from test_r38_verified_fill import _sample

from scripts.r38_refine import (
    fill_evidence,
    masks,
    verified_fill,
)
from scripts.r38_refine import (
    ml_postflight_fields as post,
)
from scripts.r38_refine import (
    ml_projection as project,
)
from scripts.r38_refine import (
    ml_projection_audit as audit,
)
from scripts.r38_refine import (
    ml_tint as mt,
)
from scripts.r38_supervision import pixels, vectors_native
from scripts.r38_supervision.store import encode, sha


def _case():
    sample = _sample("shaded_header", raster=True)
    m, p, page, image, v = sample
    r = p["regions"][0]
    groups = dict(split_group_id=2, isolation_group_id=4)
    p["split_binding"].update(groups)
    p.update(stratum="control", native_ref=dict(sha256=m["sha256"], page_index=m["page_index"]))
    r.update(
        orientation="horizontal",
        static_line_ids=[0],
        ownership_confidence_mask={"0": "proposed"},
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
    )
    page.update(n_pages=1, raster_renderer="test", raster_pdf_rotation=0, effective_dpi=72)
    for src in (p, page):
        src["deskew_applied"] = False
    box = [127, 252, 268, 355]
    page["ocr_lines"][0].update(
        box_raw=box,
        box_deskewed=box,
        text="TITLE",
        polygon_raw=[[127, 252], [268, 252], [268, 355], [127, 355]],
        conf=1.0,
    )
    # Dark, textured blue panel with bright strokes. High frequency color
    # variation defeats the existing per-pixel cube and diameter paths.
    blue = np.random.default_rng(seed=0).normal([170, 88, 60], 7, (199, 199, 3))
    image[201:400, 101:300] = np.rint(blue).astype(np.uint8)
    image[260:348, 135:263:7] = 255
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    paper = pixels._paper(lab[::4, ::4], 40)
    r["fill_style"], r["fill_de"] = pixels._fill(lab, [100.5, 200.5, 300.5, 400.5], paper, r)
    for src in (p, page, v):
        src.update(raster_sha256=sha(cv2.imencode(".png", image)[1].tobytes()))
    _seal(sample)
    reading = m["semantic"]["regions"][0]
    reading["fields"] = dict.fromkeys(("semantic_role", "region_kind"), "matched_proposal")
    fill = verified_fill.analyze(m, p, page, image, vector=v)
    assert fill["regions"][0]["reason"] == "no_opaque_panel"
    head = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        annotation_lane=m["annotation_lane"],
    )
    owners = dict(
        captions=[dict(region_id="R01", stationery_line_ids=[0], reasons=[])],
        spans=[
            dict(native_idx=0, region_id="R01", kind="fixed", layout_supported=True, reasons=[])
        ],
    )
    o = dict(**head, local=dict(fill=fill, owners=owners))
    row = dict(
        **head,
        **groups,
        role="F",
        split="train",
        use="bill",
        annotation_holds=[],
        source_decision="bill_measured",
        attribute_call_id=7,
        raster_sha256=page["raster_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        transfer_approved=False,
        route="measurements",
        blocks=[],
        target=True,
    )
    review = dict(
        call_id=7,
        training_approved=False,
        errors=[],
        binding=head,
        decisions=dict(
            regions=[dict(id="R01", basis="fixed", line_ids=[0])],
            tables={t: dict(present=False, groups=[]) for t in masks.TABLES},
            has_freight_table=False,
            missing=[],
        ),
    )
    sel = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        owner=p["split_binding"]["owner"],
        artwork="primary",
        **{
            k: page[k]
            for k in (
                "split",
                "role",
                "use",
                "raster_only",
                "training_approved",
                "clockwise_degrees",
                "page_sha256",
                "raster_sha256",
            )
        },
    )
    data = dict(
        region_order=["R01"],
        regions=[masks.token(dict.fromkeys(masks.REGION) | reading["first"], masks.REGION)],
    )
    frame = SimpleNamespace(
        eligible={"R01"}, centers={"R01"}, moved=set(), boxes={"R01": r["box_norm_canonical"]}
    )
    return (p, m, o, row, data, None, review, page), dict(
        frame=frame,
        merged=data,
        image=image,
        vector=lambda: pytest.fail("Unexpected vector read"),
        selected=sel,
        tint=None,
    )


def test_dark_header_projection_preserves_every_other_label():
    args, kw = _case()
    prev = deepcopy(args)
    out = mt.analyze(*args, **kw)
    assert args == prev and out.keys() == {"R01"}
    assert mt in project.modules()
    rec = out["R01"]
    assert rec["fill_style"] == "shaded_header" and rec["source"] == "reverse_header"
    assert rec["evidence"]["max_distance"] < 7 and b"TITLE" not in encode(out)
    parent, extra, expected, frame = _example()
    rid = "R02"
    frame.centers = frame.eligible = {rid}
    frame.moved = set()
    extra["tint"][rid] = dict(rec, evidence=dict(rec["evidence"], region_index=1))
    for payload in (parent, expected):
        token = payload["targets"]["regions"][0]
        _set(token, "semantic_role", "cargo_header")
        _set(token, "region_kind", "cargo_header")
    _set(expected["targets"]["regions"][0], "fill_style", "shaded_header")
    assert project.project(parent, extra) == expected
    audit.check_projection(parent, extra, expected, frame)
    ev = extra["tint"][rid]["evidence"]
    ev["support"] = dict(ev["support"], square_min=0)
    with pytest.raises(ValueError, match="Unproved panel support"):
        audit.check_projection(parent, extra, expected, frame)
    ev["support"]["square_min"] = rec["evidence"]["support"]["square_min"]
    extra["tint"][rid]["evidence"]["max_distance"] = 7
    with pytest.raises(ValueError, match="Incomplete header"):
        audit.check_projection(parent, extra, expected, frame)
    delta = {("cell", "R01", "fill_style"): "shaded_header"}
    event = dict(
        tint=out,
        entry={},
        rotation={},
        independent={},
        independent_types={},
        boxes={},
        borders=dict(absent={}, drawn={}),
    )
    diag = dict(box_veto={}, type_veto={}, narrow_overlap=[])
    cells = {"R01": args[4]["regions"][0]["values"]}
    post._geometry(args[3], event, diag, cells, delta, Counter())
    assert not delta
    with pytest.raises(ValueError, match="Detached positive"):
        post._geometry(dict(attribute_call_id=2), event, diag, cells, {}, Counter())


@pytest.mark.parametrize(
    "event",
    [
        "moved",
        "lost",
        "typed",
        "painted",
        "mismatch",
        "unknown",
        "split",
        "partial",
        "annotation",
        "erased",
        "unstable",
    ],
)
def test_raster_support_never_overrides_an_objection(event):
    args, kw = _case()
    p, m, o, _, data, _, review, _ = args
    if event == "moved":
        kw["frame"].moved.add("R01")
    if event == "lost":
        kw["frame"].centers.clear()
    if event == "typed":
        _set(data["regions"][0], "semantic_role", None)
    if event == "painted":
        _set(data["regions"][0], "fill_style", "none")
    if event == "mismatch":
        m["semantic"]["regions"][0]["second"]["semantic_role"] = "document_title"
    if event == "unknown":
        review["decisions"]["regions"][0]["basis"] = None
    if event == "split":
        p["regions"][0]["mixed_line_ids"] = [1]
    if event == "partial":
        kw["tint"] = dict(
            proposal_sha256=p["proposal_sha256"],
            issued_sha256=sha(encode(data)),
            partial_panels=[dict(id="R01")],
        )
    if event == "annotation":
        o["local"]["owners"]["spans"][0]["layout_supported"] = False
    if event == "erased":
        kw["frame"].eligible.clear()
    if event == "unstable":
        m["semantic"]["regions"][0]["status"] = "disputed"
    assert not mt.analyze(*args, **kw)


@pytest.mark.parametrize(
    "event",
    [
        "two_tone",
        "multi_color",
        "edge",
        "partial",
        "corner",
        "stamp",
        "foreign",
        "white_patch",
        "blank",
        "weak",
        "outside",
        "misassigned",
    ],
)
def test_darkness_and_a_semantic_read_alone_cannot_validate_paint(event):
    args, kw = _case()
    p, _, _, _, _, _, _, page = args
    r = p["regions"][0]
    rect = fill_evidence._interior(r, page)
    x, y, u, v = rect
    crop = kw["image"][y:v, x:u].copy()
    if event == "multi_color":
        crop[:, ::2] = [120, 42, 10]
        crop[:, 1::2] = [210, 121, 90]
        crop[66:90, 54:94] = 255
    if event == "edge":
        crop[:3] = 255
    if event == "two_tone":
        crop[:, :19] = [20, 55, 49]
    if event == "partial":
        crop[-5:] = 255
    if event == "corner":
        page["ocr_lines"][0]["box_deskewed"][:2] = [x, y]
    if event == "stamp":
        crop[18:23, 30:34] = 255
    if event == "foreign":
        page["ocr_lines"].append(dict(native_idx=1, box_deskewed=[180, 255, 190, 265]))
    if event == "white_patch":
        crop[68:86, 40:92] = 255
    if event == "blank":
        crop[:] = 40
    if event == "weak":
        crop[:] = 241
    if event == "outside":
        page["ocr_lines"][0]["box_deskewed"][0] = x - 1
    if event == "misassigned":
        page["ocr_lines"][0]["box_deskewed"][2] = 230
    assert mt._reverse(crop, rect, page, r, np.array([100.0, 0.0, 0.0])) is None


@pytest.mark.parametrize(
    "alter",
    [
        "normal",
        "partial",
        "clipped",
        "transparent",
        "elsewhere",
        "not_restored",
        "unchanged",
        "uncontained",
    ],
)
def test_revealed_background_must_match_declared_paint(alter):
    _, p, page, image, vec = _sample(
        "shaded_header", clipped=alter == "clipped", alpha=128 if alter == "transparent" else 255
    )
    r = p["regions"][0]
    box = fill_evidence._interior(r, page)
    off = image.copy()
    image[245:330, 122:176] = 0
    items = [(0, 0, (120, 230, 182, 356))]
    if alter == "partial":
        off[210:243, 132:238] = 255
    if alter == "elsewhere":
        image[112:119, 220:240] = 0
    if alter == "not_restored":
        off[250, 140] = [1, 2, 3]
    if alter == "unchanged":
        off = image.copy()
    if alter == "uncontained":
        items = [(0, 0, (120, 230, 181, 244))]
    got = mt._declared(vec, page, image, off, box, (255, 255, 255), items, r)
    if alter == "normal":
        assert got["covered_pixels"] == got["panel"]["interior_pixels"]
        assert got["changed_pixels"] == 85 * 54
    else:
        assert got is None


@pytest.mark.parametrize("swatch", [True, False])
def test_real_pdf_reversible_glyph_intervention(tmp_path, swatch):
    writer = PdfWriter()
    page = writer.add_blank_page(1000, 1000)
    name = NameObject
    font = DictionaryObject(
        {
            name("/Type"): name("/Font"),
            name("/Subtype"): name("/Type1"),
            name("/BaseFont"): name("/Helvetica-Bold"),
        }
    )
    page[name("/Resources")] = DictionaryObject(
        {name("/Font"): DictionaryObject({name("/A"): writer._add_object(font)})}
    )
    body = DecodedStreamObject()
    # Full underprint vs a partial panel ending behind the text.
    body.set_data(
        (b".8 g 100 600 200 200 re f\n" if swatch else b".8 g 100 650 200 150 re f\n")
        + b"0 g BT /A 180 Tf 130 630 Td (H) Tj ET\n"
    )
    page[name("/Contents")] = writer._add_object(body)
    source = tmp_path / "title.pdf"
    with source.open("wb") as stream:
        writer.write(stream)
    data = source.read_bytes()
    selected = dict(sha256=sha(data), source_path=source, page_index=0)
    doc = mt.stationery_pdf.pdf.PdfDocument(data)
    try:
        doc.init_forms()
        sheet = doc[0]
        try:
            image = mt.stationery_pdf._bitmap(sheet, 72)
            vector = vectors_native.observe_pdf(sheet, 1000, 1000, 0)
        finally:
            sheet.close()
    finally:
        doc.close()
    vector.update(source_kind="pdf")
    ident = [[1, 0, 0], [0, 1, 0]]
    frame = dict(
        deskew_wh=[1000, 1000],
        deskew_M_fwd=ident,
        deskew_M_inv=ident,
        width_raw=1000,
        height_raw=1000,
    )
    r = dict(box_norm_canonical=[0.1, 0.2, 0.3, 0.4])
    rect = fill_evidence._interior(r, frame)
    original = image.copy()
    failure, off = mt.allocation_fill._render(selected, vector, [1], 72, image)
    assert not failure and np.array_equal(image, original)
    got = mt._declared(
        vector, frame, image, off, rect, (255, 255, 255), [(0, 1, (120, 225, 290, 380))], r
    )
    if not swatch:
        assert got is None
        return
    assert got["changed_pixels"] > 0 and got["object_indices"] == [1]
    obs = got["panel"]
    assert obs["exact_pixels"] == obs["interior_pixels"] and obs["bgr"] == [204] * 3
    frame = SimpleNamespace(eligible={"R01"}, centers={"R01"}, moved=set())
    event = dict(
        source="underprint",
        reason="interrupted_panel",
        fill_style="light_tint",
        evidence=dict(got, region_index=0, interior_px=list(rect)),
    )
    prior = dict(semantic_role="shipper", region_kind="party_box", fill_style=None)
    changes = {}
    audit._tint("R01", event, prior, frame, changes)
    assert changes == {"fill_style": "light_tint"}
    got["panel"]["exact_pixels"] -= 1
    with pytest.raises(ValueError, match="Incomplete opaque"):
        audit._tint("R01", event, prior, frame, {})
