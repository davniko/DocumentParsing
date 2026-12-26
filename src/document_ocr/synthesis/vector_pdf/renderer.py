"""Pure-Python zero-dependency Direct Vector PDF 1.4 Renderer for Bills of Lading.

Replaces Chromium HTML/CSS rendering for exact-coordinate Bill of Lading synthesis:
  - Draws exact vector strokes with per-side border styles (none/hairline/thin/medium/dashed),
  - Draws Standard-14 PDF fonts with Step-2d empirically calibrated PP-OCRv6 heights & `Tz` widths,
  - Supports rotated `90 deg` vertical margin sidebars and optional translucent watermarks,
  - Validates all page bounds & text non-overlap invariants loudly BEFORE emitting bytes.
"""

from __future__ import annotations

from pathlib import Path

from document_ocr.synthesis.vector_pdf.metrics import (
    calibrate_font_size_pt,
    compute_horizontal_scale_tz,
    estimate_text_width_pt,
)
from document_ocr.synthesis.vector_pdf.schema import (
    BorderWeight,
    PdfFontFamily,
    VectorDocumentSpec,
    VectorPageSpec,
    validate_page_geometry,
)

_FONT_RESOURCE_REFS: dict[PdfFontFamily, bytes] = {
    "Helvetica": b"/F1",
    "Helvetica-Bold": b"/F2",
    "Courier": b"/F3",
    "Courier-Bold": b"/F4",
    "Times-Roman": b"/F5",
    "Times-Bold": b"/F6",
}

_FONT_BASE_NAMES: tuple[tuple[bytes, bytes], ...] = (
    (b"/F1", b"/Helvetica"),
    (b"/F2", b"/Helvetica-Bold"),
    (b"/F3", b"/Courier"),
    (b"/F4", b"/Courier-Bold"),
    (b"/F5", b"/Times-Roman"),
    (b"/F6", b"/Times-Bold"),
)

_BORDER_STROKE_SPEC: dict[BorderWeight, tuple[float, bytes]] = {
    "none": (0.0, b"[] 0 d"),
    "hairline": (0.35, b"[] 0 d"),
    "thin": (0.55, b"[] 0 d"),
    "medium": (1.05, b"[] 0 d"),
    "dashed": (0.55, b"[2.5 2.0] 0 d"),
}


def encode_pdf_winansi_literal(text: str) -> bytes:
    """Encode Unicode text into a safe WinAnsi PDF literal string body (without outer parens)."""
    normalized = (
        text.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
    )
    out = bytearray()
    for ch in normalized:
        try:
            raw = ch.encode("cp1252")
        except UnicodeEncodeError:
            raw = b"?"
        for byte in raw:
            if byte in (40, 41, 92):  # '(', ')', '\'
                out.append(92)
            out.append(byte)
    return bytes(out)


def _stroke_segment(
    cmds: list[bytes],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    weight: BorderWeight,
    rgb: tuple[float, float, float],
) -> None:
    if weight == "none":
        return
    width_pt, dash_cmd = _BORDER_STROKE_SPEC[weight]
    r, g, b = rgb
    cmds.append(
        f"{r:.3f} {g:.3f} {b:.3f} RG {width_pt:.2f} w ".encode("ascii")
        + dash_cmd
        + f" {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S\n".encode("ascii")
    )


def build_vector_page_stream(
    page: VectorPageSpec,
    *,
    validate: bool = True,
    check_text_overlaps: bool = True,
    check_horizontal_ink_bounds: bool = False,
) -> bytes:
    """Compile a `VectorPageSpec` into a raw PDF 1.4 content stream."""
    if validate:
        validate_page_geometry(
            page,
            check_text_overlaps=check_text_overlaps,
            check_horizontal_ink_bounds=check_horizontal_ink_bounds,
        )

    w_pt = page.page_width_pt
    h_pt = page.page_height_pt
    cmds: list[bytes] = []

    # 1. Page background fill
    bg_r, bg_g, bg_b = page.background_rgb
    cmds.append(
        f"{bg_r:.3f} {bg_g:.3f} {bg_b:.3f} rg 0 0 {w_pt:.2f} {h_pt:.2f} re f\n".encode("ascii")
    )

    # 2. Optional faint diagonal/horizontal watermark behind form ink
    if page.watermark_text:
        wm_esc = encode_pdf_winansi_literal(page.watermark_text)
        wm_fs = 54.0
        wm_w = estimate_text_width_pt(page.watermark_text, "Helvetica-Bold", wm_fs)
        wx = max(20.0, (w_pt - wm_w) * 0.5)
        wy = h_pt * 0.48
        cmds.append(
            b"0.86 0.86 0.86 rg BT /F2 "
            + f"{wm_fs:.1f} Tf 1 0 0 1 {wx:.2f} {wy:.2f} Tm (".encode("ascii")
            + wm_esc
            + b") Tj ET\n"
        )

    # 3. Region fills first (so borders draw cleanly on top)
    for rect in page.rects:
        if rect.fill_rgb is None:
            continue
        fr, fg, fb = rect.fill_rgb
        px1 = rect.x1 * w_pt
        py_bot = h_pt * (1.0 - rect.y2)
        rw = (rect.x2 - rect.x1) * w_pt
        rh = (rect.y2 - rect.y1) * h_pt
        cmds.append(
            f"{fr:.3f} {fg:.3f} {fb:.3f} rg {px1:.2f} {py_bot:.2f} {rw:.2f} {rh:.2f} re f\n".encode(
                "ascii"
            )
        )

    # 4. Region per-side borders
    for rect in page.rects:
        if not rect.borders.any_drawn():
            continue
        px1, px2 = rect.x1 * w_pt, rect.x2 * w_pt
        py_top, py_bot = h_pt * (1.0 - rect.y1), h_pt * (1.0 - rect.y2)
        _stroke_segment(cmds, px1, py_top, px2, py_top, rect.borders.top, rect.stroke_rgb)
        _stroke_segment(cmds, px1, py_bot, px2, py_bot, rect.borders.bottom, rect.stroke_rgb)
        _stroke_segment(cmds, px1, py_top, px1, py_bot, rect.borders.left, rect.stroke_rgb)
        _stroke_segment(cmds, px2, py_top, px2, py_bot, rect.borders.right, rect.stroke_rgb)

    # 5. Explicit standalone vector rules
    for rule in page.rules:
        _stroke_segment(
            cmds,
            rule.x1 * w_pt,
            h_pt * (1.0 - rule.y1),
            rule.x2 * w_pt,
            h_pt * (1.0 - rule.y2),
            rule.weight,
            rule.color_rgb,
        )

    # Reset dash state before text drawing
    cmds.append(b"[] 0 d\n")

    # 6. Positioned text lines
    for line in page.text_lines:
        txt = line.text.strip()
        if not txt:
            continue
        bw_pt = max(2.0, (line.x2 - line.x1) * w_pt)
        bh_pt = max(2.0, (line.y2 - line.y1) * h_pt)
        fref = _FONT_RESOURCE_REFS[line.font_family]
        tr, tg, tb = line.color_rgb
        esc = encode_pdf_winansi_literal(txt)

        if line.rotated_ccw_90:
            fs = (
                line.font_size_pt
                if line.font_size_pt is not None
                else calibrate_font_size_pt(bw_pt, line.font_family, max_pt=14.0)
            )
            if line.explicit_tz_pct is not None:
                tz = float(line.explicit_tz_pct)
            elif line.match_box_width_tz:
                tz = compute_horizontal_scale_tz(txt, bh_pt, line.font_family, fs)
            else:
                tz = 100.0
            px = line.x1 * w_pt + bw_pt * 0.78
            py = h_pt * (1.0 - line.y2)
            cmds.append(
                f"{tr:.3f} {tg:.3f} {tb:.3f} rg BT ".encode("ascii")
                + fref
                + f" {fs:.2f} Tf {tz:.1f} Tz 0 1 -1 0 {px:.2f} {py:.2f} Tm (".encode("ascii")
                + esc
                + b") Tj ET\n"
            )
            continue

        fs = (
            line.font_size_pt
            if line.font_size_pt is not None
            else calibrate_font_size_pt(bh_pt, line.font_family)
        )
        if line.explicit_tz_pct is not None:
            tz = float(line.explicit_tz_pct)
        elif line.match_box_width_tz:
            tz = compute_horizontal_scale_tz(txt, bw_pt, line.font_family, fs)
        else:
            tz = 100.0
        drawn_w = estimate_text_width_pt(txt, line.font_family, fs) * (tz / 100.0)
        if line.align == "right":
            px = line.x2 * w_pt - drawn_w
        elif line.align == "center":
            px = line.x1 * w_pt + max(0.0, (bw_pt - drawn_w) * 0.5)
        else:
            px = line.x1 * w_pt
        ymid_pt = h_pt * (1.0 - 0.5 * (line.y1 + line.y2))
        py = ymid_pt - 0.34 * fs
        cmds.append(
            f"{tr:.3f} {tg:.3f} {tb:.3f} rg BT ".encode("ascii")
            + fref
            + f" {fs:.2f} Tf {tz:.1f} Tz 1 0 0 1 {px:.2f} {py:.2f} Tm (".encode("ascii")
            + esc
            + b") Tj ET\n"
        )

    return b"".join(cmds)


def render_vector_document_pdf_bytes(
    doc: VectorDocumentSpec,
    *,
    validate: bool = True,
    check_text_overlaps: bool = True,
) -> bytes:
    """Compile a multi-page `VectorDocumentSpec` directly into valid PDF 1.4 bytes."""
    n_pages = len(doc.pages)
    # Object numbering:
    #   1: Catalog
    #   2: Pages
    #   3..8: Standard-14 Type1 Font objects (/F1../F6)
    #   9..: alternating (Page object, Content stream object) per page
    font_obj_ids = list(range(3, 3 + len(_FONT_BASE_NAMES)))
    font_res_entries = b" ".join(
        fref + f" {oid} 0 R".encode("ascii")
        for (fref, _), oid in zip(_FONT_BASE_NAMES, font_obj_ids, strict=True)
    )
    font_res_dict = b"<< /Font << " + font_res_entries + b" >> >>"

    first_page_oid = 3 + len(_FONT_BASE_NAMES)
    page_oids = [first_page_oid + 2 * i for i in range(n_pages)]
    kids_bytes = b" ".join(f"{oid} 0 R".encode("ascii") for oid in page_oids)

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [ ".encode("ascii")
        + kids_bytes
        + f" ] /Count {n_pages} >>".encode("ascii"),
    ]
    for _, base_name in _FONT_BASE_NAMES:
        objects.append(
            b"<< /Type /Font /Subtype /Type1 /BaseFont "
            + base_name
            + b" /Encoding /WinAnsiEncoding >>"
        )

    for idx, page in enumerate(doc.pages):
        stream = build_vector_page_stream(
            page,
            validate=validate,
            check_text_overlaps=check_text_overlaps,
        )
        content_oid = page_oids[idx] + 1
        w_pt = page.page_width_pt
        h_pt = page.page_height_pt
        mbox = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_pt:.2f} {h_pt:.2f}] /Resources "
        page_dict = (
            mbox.encode("ascii")
            + font_res_dict
            + f" /Contents {content_oid} 0 R >>".encode("ascii")
        )
        stream_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream"
        )
        objects.append(page_dict)
        objects.append(stream_obj)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for oid, obj_bytes in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{oid} 0 obj\n".encode("ascii"))
        out.extend(obj_bytes)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    out.extend(trailer.encode("ascii"))
    return bytes(out)


def render_vector_document_pdf(
    doc: VectorDocumentSpec,
    out_path: Path,
    *,
    validate: bool = True,
    check_text_overlaps: bool = True,
) -> Path:
    """Write a compiled multi-page `VectorDocumentSpec` to `out_path` and return it."""
    pdf_bytes = render_vector_document_pdf_bytes(
        doc,
        validate=validate,
        check_text_overlaps=check_text_overlaps,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pdf_bytes)
    return out_path
