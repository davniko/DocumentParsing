"""Actual in-memory PDFium interventions on split text objects and hybrid forms."""

from copy import deepcopy
from io import BytesIO

import cv2
import numpy as np
import pypdfium2 as pdf
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from scripts.r38_refine import font_family, ml_font, stationery_pdf
from scripts.r38_supervision import fonts, vectors_native
from scripts.r38_supervision.store import encode, sha


def _document(raster, hide):
    writer = PdfWriter()
    page = writer.add_blank_page(220, 120)
    name = NameObject
    font = DictionaryObject(
        {
            name("/Type"): name("/Font"),
            name("/Subtype"): name("/Type1"),
            name("/BaseFont"): name("/Courier"),
        }
    )
    resources = DictionaryObject(
        {name("/Font"): DictionaryObject({name("/F1"): writer._add_object(font)})}
    )
    content = b"BT /F1 14 Tf 1 0 0 1 10 92 Tm (ALPHA    OMEGA) Tj ET "
    if hide:
        content += b"1 g 0 80 220 40 re f "
    if raster:
        img = DecodedStreamObject()
        img.update(
            {
                name("/Type"): name("/XObject"),
                name("/Subtype"): name("/Image"),
                name("/Width"): NumberObject(128),
                name("/Height"): NumberObject(30),
                name("/BitsPerComponent"): NumberObject(8),
                name("/ColorSpace"): name("/DeviceGray"),
            }
        )
        a = np.full((30, 128), 255, dtype=np.uint8)
        cv2.putText(a, "0123456789", (5, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0)
        img.set_data(a.tobytes())
        resources[name("/XObject")] = DictionaryObject({name("/P"): writer._add_object(img)})
        content += b"q 128 0 0 30 5 10 cm /P Do Q "
    page[name("/Resources")] = resources
    stream = DecodedStreamObject()
    stream.set_data(content)
    page[name("/Contents")] = writer._add_object(stream)
    b = BytesIO()
    writer.write(b)
    return b.getvalue()


def _case(tmp_path, *, prior=False, raster=False, hide=False):
    content = _document(raster, hide)
    source = tmp_path / "proof.pdf"
    source.write_bytes(content)
    doc = pdf.PdfDocument(content)
    doc.init_forms()
    pg = doc[0]
    try:
        image = stationery_pdf._bitmap(pg, 72)
        v = vectors_native.observe_pdf(pg, 220, 120, 0)
    finally:
        pg.close()
        doc.close()
    raster_path = tmp_path / "proof.png"
    raster_path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    key = dict(sha256=sha(content), page_index=0)
    groups = dict(split_group_id=2, isolation_group_id=3)
    hdr = dict(
        split="train",
        use="bill",
        role="F",
        raster_only=False,
        training_approved=False,
        clockwise_degrees=0,
        raster_sha256=sha(raster_path.read_bytes()),
        page_sha256="b" * 64,
    )
    v.update(**key, **hdr, source_kind="pdf", width_raw=220, height_raw=120)
    sel = dict(
        **key, **hdr, source_path=source, raster_path=raster_path, owner=1, artwork="primary"
    )
    receipt = fonts.evidence(v)
    lines = []
    typed = []

    def line(text, box, exact=False):
        i = len(lines)
        x, y, u, w = box
        lines.append(
            dict(native_idx=i, text=text, box_raw=box, polygon_raw=[[x, y], [u, y], [u, w], [x, w]])
        )
        typed.append(
            dict(
                native_idx=i,
                pdf_status="exact_sequence" if exact else "no_candidates",
                runs=[dict(object_index=0)] if exact else [],
                pieces=[
                    dict(
                        nonspace_chars=len("".join(text.split())),
                        font_chars={"0": 10} if exact else {},
                    )
                ],
            )
        )

    if prior:
        line("ALPHA OMEGA", [8, 10, 140, 38], True)
    else:
        line("ALPHA", [8, 10, 59, 38])
        line("OMEGA", [80, 10, 140, 38])
    if raster:
        line("0123456789", [7, 80, 133, 109])
    typ = dict(pdf_source="pdf", fonts=receipt["fonts"], training_approved=False, lines=typed)
    native_ref = dict(**key, record_sha256="d" * 64)
    source_key = dict(source_sha256=key["sha256"], source_page_index=0, effective_dpi=72)
    p = dict(
        **hdr,
        **source_key,
        reader_font_family="Courier",
        reader_errors=[],
        stratum="control",
        font_audit=receipt["projection"],
        primitive_sha256=sha(encode(v)),
        native_ref=native_ref,
        split_binding=dict(**key, **hdr, **groups, owner=1),
    )
    p["proposal_sha256"] = sha(encode(p))
    page = dict(**hdr, **source_key, ocr_lines=lines)
    root = dict(
        **key, **hdr, **groups, proposal_sha256=p["proposal_sha256"], annotation_lane="development"
    )
    row = dict(
        **root,
        blocks=[],
        target=True,
        attribute_call_id=None,
        annotation_holds=[],
        source_decision="bill_measured",
        native_record_sha256=native_ref["record_sha256"],
        route="measurements",
        transfer_approved=False,
    )
    m = dict(**root, typography=typ)
    val = "Courier" if prior else None
    f = dict(
        **key,
        **font_family.votes(receipt, typ),
        training_approved=False,
        proposal_sha256=p["proposal_sha256"],
        raster_sha256=p["raster_sha256"],
        primitive_sha256=p["primitive_sha256"],
        reader_font_family="Courier",
        fonts_receipt=font_family.FONTS,
        addendum_sha256=font_family.ADDENDUM_PIN,
        base_font_family=val,
        reason="verified_visible_majority" if prior else "insufficient_visible_majority",
        family_mask=prior,
        reader_conflict=False,
        capture_tension=False,
    )
    data = dict(page=dict(mask=dict(base_font_family=prior), values=dict(base_font_family=val)))
    return (p, m, dict(**root, font=f), row, data, None, None, page), dict(vector=v, selected=sel)


def test_pdfium_single_text_object_in_two_native_polygons(tmp_path):
    a, k = _case(tmp_path)
    assert ml_font in ml_font.modules()
    assert ml_font.needs_assets(*a)
    original = deepcopy((a, k))
    out = ml_font.analyze(*a, **k)
    assert out == ml_font.analyze(*a, **k)
    assert (a, k) == original
    assert out["value"] == "Courier" and out["source"] == "pdf_glyph_ink"
    ev = out["evidence"]
    assert ev["visible_chars"] == ev["denominator"] == ev["additional_matched_chars"] == 10
    assert ev["prior_matched_chars"] == 0 and ev["original_value"] is None
    assert ev["disabled_objects"] == [0]
    assert len({j for row in ev["lines"] for j in row["glyph_indices"]}) == 10
    assert all(row["object_indices"] == [0] for row in ev["lines"])
    assert b"ALPHA" not in encode(out) and b"OMEGA" not in encode(out)


def test_direct_hybrid_withdrawal_does_not_name_the_raster_family(tmp_path):
    a, k = _case(tmp_path, prior=True, raster=True)
    original = deepcopy((a, k))
    out = ml_font.analyze(*a, **k)
    assert out == ml_font.analyze(*a, **k)
    assert (a, k) == original
    assert out["value"] is None and out["source"] == "pdf_raster_ink"
    ev = out["evidence"]
    assert ev["original_value"] == "Courier"
    assert ev["prior_font_sha256"] == sha(encode(a[2]["font"]))
    assert ev["visible_chars"] == ev["raster_chars"] == ev["in_frame_chars"] == 10
    assert ev["denominator"] == 20
    assert ev["lines"] == [dict(native_idx=1, nonspace_chars=10)]
    assert b"0123456789" not in encode(out)
    # Visible PDF text intersects the disputed detection. Image evidence
    # alone no longer isolates the cause.
    a[-1]["ocr_lines"][1]["box_raw"] = [5, 5, 145, 112]
    assert ml_font.analyze(*a, **k) is None


@pytest.mark.parametrize(
    "reason",
    [
        "hidden",
        "different",
        "ambiguous",
        "missing",
        "raster",
        "competing",
        "restricted",
        "capture",
        "labeled",
        "clockwise",
    ],
)
def test_failed_witness_never_allocates_a_default(tmp_path, reason):
    a, k = _case(
        tmp_path, prior=reason == "labeled", raster=reason == "raster", hide=reason == "hidden"
    )
    if reason == "different":
        a[-1]["ocr_lines"][1]["text"] = "NOISE"
    if reason == "ambiguous":
        a[-1]["ocr_lines"][1]["box_raw"] = [8, 10, 150, 38]
        a[-1]["ocr_lines"][1]["polygon_raw"] = [[8, 10], [150, 10], [150, 38], [8, 38]]
    if reason == "missing":
        a[2]["font"]["reason"] = "no_mapped_majority"
    if reason == "competing":
        a[0]["reader_font_family"] = "Helvetica"
    if reason == "restricted":
        a = (*a[:5], dict(cells=dict(page_objections=True)), *a[6:])
    if reason == "capture":
        a[2]["font"]["capture_tension"] = True
    if reason == "clockwise":
        a[0]["clockwise_degrees"] = 90
    assert ml_font.analyze(*a, **k) is None


@pytest.mark.parametrize(
    "which", ["source", "selection", "vector", "counts", "native", "receipt", "target", "scope"]
)
def test_detached_inputs_are_rejected(tmp_path, which):
    a, k = _case(tmp_path)
    if which == "source":
        k["selected"]["source_path"].write_bytes(b"changed")
    if which == "selection":
        k["selected"]["page_index"] = 3
    if which == "vector":
        k["vector"]["objects"][0]["active"] = False
    if which == "counts":
        a[2]["font"]["counts"]["matched_chars"] = 1
    if which == "native":
        a[-1]["ocr_lines"][0]["text"] = "ALPHABET"
    if which == "receipt":
        a[2]["font"]["fonts_receipt"] = "changed"
    if which == "target":
        a[2]["font"]["primitive_sha256"] = "changed"
    if which == "scope":
        a[3]["split"] = "test"
    with pytest.raises(ValueError):
        ml_font.analyze(*a, **k)


def test_no_aliases_for_opaque_or_opposing_substitute(tmp_path):
    _, k = _case(tmp_path)
    v = k["vector"]
    obj = v["objects"][0]
    assert ml_font._supports(obj, v, "Courier")
    v["fonts"][0]["family"] = "Chrom Sans OTF"
    assert not ml_font._supports(obj, v, "Courier")
    v["fonts"][0]["family"] = "Chrom Fixed OTF"
    v["fonts"][0]["base"] = "ABC"
    assert not ml_font._supports(obj, v, "Courier")
    v["fonts"][0]["base"] = "Courier"
    obj["clipped"] = True
    assert not ml_font._supports(obj, v, "Courier")
