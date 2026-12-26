"""Reversible PDF interventions on synthetic legal sheets and negative controls."""

import io
import json
from copy import deepcopy

import numpy as np
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from scripts.r38_refine import legal_inventory as li
from scripts.r38_supervision import controls, vectors_native
from scripts.r38_supervision.store import encode, sha


def _pdf(lines):
    writer = PdfWriter()
    writer.add_blank_page(400, 500)
    sheet = writer.add_blank_page(400, 500)
    name = NameObject
    font = DictionaryObject(
        {
            name("/Type"): name("/Font"),
            name("/Subtype"): name("/Type1"),
            name("/BaseFont"): name("/Helvetica"),
        }
    )
    sheet[name("/Resources")] = DictionaryObject(
        {name("/Font"): DictionaryObject({name("/Test"): writer._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(
        b"\n".join(
            f"BT /Test 10 Tf 1 0 0 1 {x} {500 - y} Tm (Private sample {j}) Tj ET".encode()
            for j, (x, y) in enumerate(lines)
        )
    )
    sheet[name("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture
def scene(monkeypatch):
    positions = [(160, 50), (20, 110), (20, 130), (230, 105), (230, 125), (230, 300), (230, 340)]
    data = _pdf(positions)
    digest = sha(data)

    def checked(source, expected):
        assert source == "memory" and expected == sha(data)
        return data

    monkeypatch.setattr(li, "read_checked", checked)
    doc = li.pdf.pdf.PdfDocument(data)
    try:
        doc.init_forms()
        sheet = doc[1]
        try:
            image = li.pdf._bitmap(sheet, 72)
            raw = json.loads(encode(vectors_native.observe_pdf(sheet, 400, 500, 0)))
        finally:
            sheet.close()
    finally:
        doc.close()
    addr = dict(sha256=digest, page_index=1)
    source = dict(
        **addr,
        role="L",
        use="bill",
        owner=[digest, 0],
        split="train",
        training_approved=False,
        clockwise_degrees=0,
        raster_only=False,
        page_sha256="page",
        raster_sha256="raster",
        original_raster_sha256="raw",
    )
    selected = dict(**source, source_path="memory", artwork="primary")
    vector = dict(**source, source_kind="pdf", **raw)
    lines = []
    for i, ((x, y), o) in enumerate(zip(positions, raw["objects"], strict=True)):
        box = [x - 3, y - 12, x + 100, y + 3]
        lines.append(
            dict(
                native_idx=i,
                detection_index=i,
                conf=1.0,
                text=o["text"],
                box_raw=box,
                polygon_raw=[[x - 3, y - 12], [x + 100, y - 12], [x + 100, y + 3], [x - 3, y + 3]],
            )
        )
    page = dict(
        pdf_id="synthetic",
        page_index=1,
        n_pages=2,
        source_sha256=digest,
        source_page_index=1,
        width_raw=400,
        height_raw=500,
        deskew_wh=[400, 500],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        effective_dpi=72,
        raster_renderer="test",
        raster_pdf_rotation=0,
        ocr_pipeline="test",
        ocr_lines=lines,
        **{k: v for k, v in source.items() if k not in addr},
    )
    p = {k: v for k, v in page.items() if k != "ocr_lines"}
    columns = {name + "_columns": [] for name in li.masks.TABLES}
    p.update(
        **columns,
        native_ref=dict(**addr, record_sha256=controls._raw_hash(page)),
        page_role="legal_terms",
        form_style="borderless_overlay",
        visual_defects=[],
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
        reader_evidence=dict(page_role=dict(line_ids=[0, 1])),
        stratum="comparison",
        has_freight_table=False,
        primitive_sha256=sha(encode(vector)),
        vector_limitations=["no_native_paths"],
        pdf_rotate_meta=0,
        pixel_audit=dict(
            nonblank_lines=len(lines),
            internal_header_rules={},
            table_evidence={k: [] for k in li.masks.TABLES},
        ),
        split_binding=dict(**addr, disposition="development"),
        regions=[],
    )
    semantic = dict(
        page_role=dict(first="legal_terms", second="legal_terms"),
        regions=[],
        spans=[],
        refs=dict(review_sha256="review", proof_spans=[]),
        records=[],
    )
    typography = dict(pdf_source="pdf", text_objects={"candidate": len(lines)}, lines=[])
    m = dict(
        **addr,
        annotation_lane="development",
        training_approved=False,
        semantic=semantic,
        typography=typography,
        targeted=None,
        rules=dict(
            rectangles=[],
            eligible_paths=0,
            excluded_paths={},
            deskewed_bgr_sha256=sha(memoryview(image)),
        ),
    )
    control = dict(blocks=[], evidence=dict(page_role=dict(source="cited_terms", local_ids=[0, 1])))
    row = dict(
        **addr,
        annotation_lane="development",
        training_approved=False,
        reuse_approved=False,
        scope=dict(blocks=[], page_role="legal_terms"),
        screen=dict(blocks=[], boxes={}),
        local=dict(controls=control, chrome=dict(regions=[])),
    )
    decision = dict(
        missing=[],
        has_freight_table=False,
        form_style="borderless_overlay",
        tables={name: dict(present=False) for name in li.masks.TABLES},
        regions=[],
    )
    groups = [
        ("document_title", [0], [145, 20, 260, 70], "caption_only"),
        ("legal_col_1", [1, 2], [5, 80, 170, 210], "legal_prose"),
        ("legal_col_2", [3, 4], [210, 80, 370, 210], "legal_prose"),
        ("carrier_header_info", [5], [215, 270, 340, 315], "brand_chrome"),
        ("other_static_box", [6], [215, 325, 340, 380], "form_code_stamp"),
    ]
    for j, (role, ids, xy, chrome) in enumerate(groups, 1):
        is_col = role.startswith("legal_col")
        rid = f"R{j:02d}"
        attr = dict(
            static_chrome_kind=chrome, caption_placement="full_cell_prose" if is_col else "none"
        )
        core = dict(
            semantic_role=role,
            region_kind="legal_clause" if is_col else "brand_header",
            orientation="horizontal",
        )
        box = [x / n for x, n in zip(xy, page["deskew_wh"] * 2, strict=True)]
        row["screen"]["boxes"][rid] = box
        p["regions"].append(
            dict(
                id=rid,
                **core,
                **attr,
                static_line_ids=ids,
                clerk_line_ids=[],
                mixed_line_ids=[],
                unresolved_line_ids=[],
                box_norm_canonical=box,
                borders=dict.fromkeys(li.masks.SIDES, "none"),
                table_columns_resolved=True,
                table_column_headers=[],
            )
        )
        semantic["regions"].append(
            dict(region_id=rid, first=core, second=dict(**core, instance="primary", peer=None))
        )
        decision["regions"].append(
            dict(id=rid, line_ids=ids.copy(), **attr, basis="issuer" if j == 4 else "fixed")
        )
        row["local"]["chrome"]["regions"].append(dict(id=rid, **attr))
        for i in ids:
            end = len(lines[i]["text"])
            span = dict(start=0, end=end, region_id=rid)
            semantic["spans"].append(
                dict(
                    native_idx=i,
                    start=0,
                    end=end,
                    proof_indices=[],
                    first=dict(**span, kind="fixed", mask="proposed"),
                    second=dict(**span, kind="issuer" if j >= 4 else "fixed"),
                )
            )
            typography["lines"].append(
                dict(
                    native_idx=i,
                    id=rid,
                    pdf_status="exact_sequence",
                    unaligned_objects=[],
                    runs=[dict(object_index=i)],
                )
            )
    p["proposal_sha256"] = row["proposal_sha256"] = m["proposal_sha256"] = sha(encode(p))
    return (p, m, row, decision, page), dict(image=image, vector=vector, selected=selected)


def test_real_pdf_reversible_intervention_with_local_style_dispute(scene):
    args, kw = scene
    args[1]["semantic"]["regions"][-1]["second"]["region_kind"] = "margin_sidebar"
    args[1]["typography"]["lines"][2].update(
        pdf_status="text_disagrees", runs=[], unaligned_objects=[2]
    )
    before = deepcopy(args)
    pixels = kw["image"].copy()
    assert li.needs_assets(*args[:4])
    out = li.analyze(*args, **kw)
    assert out == li.analyze(*args, **kw)
    assert args == before and np.array_equal(kw["image"], pixels)
    assert out["closed"] is True and out["count"] == 5
    assert out["status"] == "closed_visible_legal"
    proof = out["proof"]
    assert proof["changed_pixels"] == sum(g["changed_pixels"] for g in proof["groups"])
    assert proof["residual_pixels"] == 0 and proof["text_disagreement_native_ids"] == [2]
    assert proof["all_suppressed_white"] is True and len(proof["groups"]) == 5
    assert out["training_approved"] is out["reuse_approved"] is out["transfer_approved"] is False
    assert b"Private" not in encode(out) and b"memory" not in encode(out)


@pytest.mark.parametrize(
    "reason",
    [
        "unpaired",
        "extra",
        "mixed",
        "unknown",
        "omitted",
        "title",
        "compound",
        "role",
        "rotated",
        "overlay",
        "terms",
        "review",
        "table",
        "detector",
        "nonlegal",
        "no_attribute",
        "noncolumn",
        "barrier",
    ],
)
def test_unconfirmed_sheets_never_open_pdf(scene, reason):
    (p, m, row, d, page), kw = scene
    prior = p["regions"][1]
    if reason == "unpaired":
        m["semantic"]["page_role"]["second"] = None
    if reason == "extra":
        d["regions"][1]["basis"] = "extra"
    if reason == "mixed":
        prior["mixed_line_ids"] = [20]
    if reason == "unknown":
        d["missing"] = None
    if reason == "omitted":
        d["missing"] = [{}]
    if reason == "title":
        p["regions"][0]["static_line_ids"].append(42)
    if reason == "compound":
        m["semantic"]["regions"][2]["second"]["instance"] = "compound"
    if reason == "role":
        m["semantic"]["regions"][2]["second"]["semantic_role"] = "legal_col_3"
    if reason == "rotated":
        p["clockwise_degrees"] = 90
    if reason == "overlay":
        m["targeted"] = {"unexpected": True}
    if reason == "terms":
        row["scope"]["blocks"].append("different_role")
    if reason == "review":
        row["screen"]["blocks"].append("unsupported")
    if reason == "table":
        d["tables"]["freight"]["present"] = True
    if reason == "detector":
        m["rules"]["rectangles"].append({})
    if reason == "nonlegal":
        p["role"] = "R"
    if reason == "no_attribute":
        d = None
    if reason == "noncolumn":
        prior["semantic_role"] = m["semantic"]["regions"][1]["first"]["semantic_role"] = (
            "legal_prose"
        )
    if reason == "barrier":
        prior["borders"]["left"] = "hairline"
    assert not li.needs_assets(p, m, row, d)
    out = li.analyze(p, m, row, d)
    assert not out["closed"] and out["count"] is out["proof"] is None
    with pytest.raises(ValueError, match="assets"):
        li.analyze(p, m, row, d, page, **kw)


@pytest.mark.parametrize(
    "cause",
    [
        "source",
        "page",
        "vector",
        "selection",
        "approved",
        "drawing",
        "wrong_hash",
        "asset",
        "exposed",
    ],
)
def test_fail_closed_on_detached_or_excluded_input(scene, cause):
    args, kw = scene
    p, m, row, _d, page = args
    if cause == "source":
        p["split"] = "val"
    if cause == "page":
        page["ocr_lines"][0]["text"] = "wrong"
    if cause == "vector":
        kw["vector"]["objects"][0]["text"] = "wrong"
    if cause == "selection":
        kw["selected"]["artwork"] = "repeat"
    if cause == "approved":
        row["training_approved"] = True
    if cause == "drawing":
        kw["image"][0, 0] = 0
    if cause == "wrong_hash":
        m["proposal_sha256"] = "wrong"
    if cause == "asset":
        del kw["selected"]
    if cause == "exposed":
        p["stratum"] = "exposed"
    with pytest.raises(ValueError):
        li.analyze(*args, **kw)


@pytest.mark.parametrize(
    "cause",
    [
        "hidden",
        "form",
        "neighbor",
        "ocr",
        "objects",
        "unaligned",
        "duplicate",
        "placement",
        "issuer",
        "conflict",
        "split",
        "footer",
        "fusion",
        "unpainted",
        "merged",
        "gap",
    ],
)
def test_negative_controls(scene, cause):
    args, kw = scene
    p, m, row, _d, page = args
    v = kw["vector"]
    if cause == "hidden":
        v["objects"][0]["active"] = False
    if cause == "form":
        v["counts"]["form"] = 1
    if cause == "neighbor":
        v["objects"][0]["quad_raster"] = v["objects"][1]["quad_raster"]
    if cause == "ocr":
        page["ocr_lines"][1]["box_raw"] = [2, 2, 380, 360]
    if cause == "objects":
        v["objects"].pop()
    if cause == "unaligned":
        m["typography"]["lines"][0]["pdf_status"] = "ambiguous"
    if cause == "duplicate":
        m["typography"]["lines"][0]["runs"][0]["object_index"] = 4
    if cause == "placement":
        m["semantic"]["spans"][1]["second"]["region_id"] = "R01"
    if cause == "issuer":
        m["semantic"]["spans"][-1]["second"]["kind"] = "entry"
    if cause == "conflict":
        m["semantic"]["spans"][2]["proof_indices"] = [0]
    if cause == "split":
        m["semantic"]["spans"][3]["end"] -= 1
    if cause == "footer":
        p["regions"][-1]["box_norm_canonical"][2] = 0.5
    if cause == "fusion":
        p["regions"][1]["box_norm_canonical"][2] = 0.8
    if cause == "unpainted":
        kw["image"][0, 0] = 0
    if cause == "merged":
        p["regions"][2]["box_norm_canonical"][1] = 0.45
    if cause == "gap":
        m["semantic"]["spans"].pop()
    m["rules"]["deskewed_bgr_sha256"] = sha(memoryview(kw["image"]))
    p["primitive_sha256"] = sha(encode(v))
    p["native_ref"]["record_sha256"] = controls._raw_hash(page)
    p.pop("proposal_sha256")
    p["proposal_sha256"] = m["proposal_sha256"] = row["proposal_sha256"] = sha(encode(p))
    result = li.analyze(*args, **kw)
    assert result["count"] is result["proof"] is None and not result["closed"]


@pytest.mark.parametrize(
    "cause", ["residual", "unpainted", "uncounted", "spill", "contamination", "annotation"]
)
def test_paint_proof_requires_white_removal_exact_union_and_isolation(scene, monkeypatch, cause):
    args, kw = scene
    original = li.pdf._suppress
    if cause == "annotation":
        monkeypatch.setattr(li.pdf.raw, "FPDFPage_GetAnnotCount", lambda page: 1)

    def interfere(page, objects, dpi, image):
        off = original(page, objects, dpi, image)
        if len(objects) == 7:
            if cause == "residual":
                off[3, 3, 1] = 254
            return off
        if cause == "unpainted":
            return image.copy()
        if cause == "spill":
            off[0, 0] = 0
        if cause in ("uncounted", "contamination"):
            y, x = np.argwhere(np.any(image != off, axis=2))[0]
            if cause == "uncounted":
                off[y, x] = image[y, x]
            else:
                # The changed pixel must be white after removal. Disabling
                # one layer cannot reveal another under the same glyph.
                off[y, x] = [77, 78, 79]
        return off

    monkeypatch.setattr(li.pdf, "_suppress", interfere)
    out = li.analyze(*args, **kw)
    assert not out["closed"] and out["status"] == "unconfirmed_paint"
