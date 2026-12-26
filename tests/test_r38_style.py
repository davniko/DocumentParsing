"""Reproduce the observed Clerk geometry using a synthetic in-memory PDF."""

import io
import json
from copy import deepcopy

import pypdfium2 as pdf
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from scripts.r38_refine import resolution, style, typography
from scripts.r38_supervision import controls, frames, vectors_native
from scripts.r38_supervision.store import encode, sha


def _pdf(one_run):
    writer = PdfWriter()
    page = writer.add_blank_page(200, 100)
    name = NameObject
    font = DictionaryObject(
        {
            name("/Type"): name("/Font"),
            name("/Subtype"): name("/Type1"),
            name("/BaseFont"): name("/Helvetica"),
        }
    )
    page[name("/Resources")] = DictionaryObject(
        {name("/Font"): DictionaryObject({name("/F1"): writer._add_object(font)})}
    )
    draw = DecodedStreamObject()
    first = (
        b"BT /F1 10 Tf 10 80 Td (TYPE: Box) Tj ET "
        if one_run
        else (b"BT /F1 10 Tf 10 80 Td (TYPE:) Tj ET BT /F1 12 Tf 0.75 0 0 1 50 80 Tm (Box) Tj ET ")
    )
    draw.set_data(first + b"BT /F1 10 Tf 15 50 Td (10000) Tj ET")
    page[name("/Contents")] = writer._add_object(draw)
    out = io.BytesIO()
    writer.write(out)
    doc = pdf.PdfDocument(out.getvalue())
    view = doc[0]
    try:
        return vectors_native.observe_pdf(view, 200, 100, 0)
    finally:
        view.close()
        doc.close()


def _case(*, one_run=False, disposition="development", raster=False):
    source = dict(
        role="F",
        split="train",
        use="bill",
        training_approved=False,
        clockwise_degrees=0,
        raster_only=False,
        raster_sha256="raster",
        page_sha256="page",
        width_raw=200,
        height_raw=100,
    )
    coords = dict(sha256="file", page_index=7)
    owner = ["file", 7]
    native = dict(frame=None, fonts=[], objects=[], counts={}) if raster else _pdf(one_run)
    vector = dict(
        **source, **coords, owner=owner, source_kind="image" if raster else "pdf", **native
    )
    matrix = [[1, 0, 0], [0, 1, 0]]
    page = dict(
        **source,
        source_sha256="file",
        source_page_index=7,
        pdf_id="file.7",
        page_index=0,
        n_pages=1,
        ocr_pipeline="reader",
        effective_dpi=72,
        raster_renderer="synthetic",
        raster_pdf_rotation=0,
        deskew_wh=[200, 100],
        deskew_M_fwd=matrix,
        deskew_M_inv=matrix,
    )
    lines = []
    for i, (text, x, y, u, v) in enumerate(
        [("TYPE: Box", 8, 8, 66, 23), (" ", 12, 25, 28, 30), ("10 000", 14, 40, 44, 52)]
    ):
        lines.append(
            dict(
                native_idx=i,
                detection_index=i,
                text=text,
                conf=0.98,
                box_raw=[x, y, u, v],
                polygon_raw=[[x, y], [u, y], [u, v], [x, v]],
            )
        )
    page["inverse_error_px"], corners, boxes = frames.projection(page, lines)
    for line, q, box in zip(lines, corners.tolist(), boxes.tolist(), strict=True):
        line.update(raw_box_corners_deskewed=q, box_deskewed=box)
    p = deepcopy(page)
    page["ocr_lines"] = lines
    regions = []
    for j in (0, 1):
        kind, role = ("ref_box", "bl_number") if j else ("cargo_canvas", "cargo_canvas")
        regions.append(
            dict(
                id=f"R0{j + 1}",
                orientation="horizontal",
                semantic_role=role,
                region_kind=kind,
                static_chrome_kind="none" if j else "caption_only",
                caption_placement="none" if j else "inline_left",
                static_line_ids=[],
                clerk_line_ids=[] if j else [2],
                mixed_line_ids=[] if j else [0],
                unresolved_line_ids=[],
                mixed_line_splits=[]
                if j
                else [
                    dict(
                        line_id=0,
                        static_text="TYPE:",
                        clerk_text="Box",
                        static_span=[0, 5],
                        clerk_span=[6, 9],
                    )
                ],
                ownership_confidence_mask={} if j else {"0": "proposed", "2": "proposed"},
                box_norm_raw_vlm=[j / 2, 0, (j + 1) / 2, 1],
                edge_details={
                    k: dict(status="no_supported_rule") for k in ("left", "top", "right", "bottom")
                },
            )
        )
    p.update(
        page_role="cover_bl",
        reader_errors=[],
        control_line_ids=[],
        control_spans=0,
        regions=regions,
        stratum="comparison",
        primitive_sha256=sha(encode(vector)),
        native_ref=dict(
            **coords,
            record_sha256=controls._raw_hash(page),
            pdf_id="file.7",
            logical_index=0,
            raster_sha256="raster",
        ),
        split_binding=dict(
            **coords,
            owner=owner,
            split="train",
            use="bill",
            role="F",
            split_group_id="g",
            isolation_group_id="i",
            disposition=disposition,
            development_eligible=disposition == "development",
            training_approved=False,
        ),
        masks=dict(
            controls=dict(page_role="proposed"),
            regions=["proposed"] * 2 + ["unused"] * 50,
            cargo_logical_records=["unresolved"],
        ),
        cargo_logical_records=[dict(record_type="goods_item", continuation=None, line_ids=[2, 0])],
        unresolved_record_line_ids=[],
    )
    p["proposal_sha256"] = sha(encode(p))
    tp = typography.analyze(page, p, vector)
    observed = resolution.analyze(page, p, None, [])
    ink = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        deskewed_bgr_sha256="pixels",
        regions=[
            dict(
                region_id=r["id"],
                observed_edges=0,
                status="no_clear_run_at_test_height",
                vacancy_px=None,
            )
            for r in p["regions"]
        ],
    )
    return page, p, tp, ink, observed, vector


def test_real_pdf_operator_and_entry_geometry_are_distinct():
    args = _case()
    before = deepcopy(args)
    row = style.analyze(*args)
    assert args == before and row == style.analyze(*args)
    assert json.loads(encode(row)) == row
    assert all(word not in encode(row) for word in (b"TYPE:", b"Box", b"10 000", b'"10000"'))
    assert not row["training_approved"] and not row["reuse_approved"]
    assert row["clerk_style_fingerprint"] is None
    caption, entry, amount = row["pieces"]
    # PDFium can include a space between the separate positioned runs even
    # though the first Tj instruction contains no trailing space.
    reported = args[-1]["objects"][0]["text"]
    assert caption["text_relation"] == ("verbatim" if reported == "TYPE:" else "whitespace_differs")
    assert entry["text_relation"] == "verbatim"
    assert caption["detection"] is entry["detection"] is None
    assert caption["placement"]["first_origin_px"] == pytest.approx((10, 20))
    assert caption["placement"]["em_basis_px"] == pytest.approx((10, 0, 0, -10))
    assert entry["placement"]["first_origin_px"] == pytest.approx((50, 20))
    assert entry["placement"]["em_basis_px"] == pytest.approx((9, 0, 0, -12))
    assert entry["pdf"]["along_across_px"][1] != 12
    assert amount["text_relation"] == "whitespace_differs"
    assert amount["detection"]["along_across_px"] == [30, 12]
    assert amount["detection"]["insets_px"] == [14, 40, 56, 48]
    assert row["profiles"]["entered"]["uppercase_fraction"] == pytest.approx(1 / 3)
    assert row["profiles"]["fixed"]["uppercase_fraction"] is None
    assert caption["held"] and row["profiles"]["held"]["uppercase_fraction"] == 1
    first, blank = row["regions"]
    assert first["enclosure"] == "no_supported_rule"
    assert blank["occupancy"] == "no_nonblank_assigned" and blank["vacancy_px"] is None
    assert first["native_ids"] == [0, 2]
    assert first["steps"][0]["step_px"] == [6, 32]
    assert first["steps"][0]["gap_px"] == 17
    assert row["records"][0]["native_ids"] == [2, 0]
    assert row["records"][0]["steps"][0]["step_px"] == [-6, -32]


@pytest.mark.parametrize(
    ("raster", "expected"), [(True, "unmatched"), (False, "cross_boundary_run")]
)
def test_mixed_spans_never_divide_a_detection_or_run(raster, expected):
    row = style.analyze(*_case(one_run=True, raster=raster))
    for part in row["pieces"][:2]:
        assert part["text_relation"] == expected
        assert part["placement"] is part["pdf"] is part["detection"] is None


@pytest.mark.parametrize(
    ("scope", "arm"),
    [
        ("boundary_review", "known_form"),
        ("sparse_review", "sparse_review"),
        ("development", "development"),
    ],
)
def test_non_development_kept_separate(scope, arm):
    row = style.analyze(*_case(disposition=scope))
    assert row["refs"]["arm"] == arm
    assert row["refs"]["isolation_group_id"] == "i" and row["refs"]["split"] == "train"
    assert not row["training_approved"]


def test_disputed_entries_are_held_separately():
    args = _case()
    args[4]["spans"][1]["ownership_status"] = "disputed"
    row = style.analyze(*args)
    assert row["pieces"][1]["held"]
    assert row["profiles"]["entered"]["uppercase_fraction"] is None
    assert row["profiles"]["held"]["characters"] == len("TYPE:") + len("Box")


def test_script_and_separator_observations_do_not_guess_a_date_or_quantity():
    sample = "ǅaZ ٢٠٢٦/١٢/٢٢, \uff11\uff12.\uff13\uff14 佰"
    output = style._format(sample)
    assert output["counts"] == dict(
        titlecase=1, lowercase=1, uppercase=1, space=3, other=1, decimal=12, punctuation=4
    )
    assert output["numeric_shapes"] == [
        dict(offset=4, shape=[4, "/", 2, "/", 2]),
        dict(offset=16, shape=[2, ".", 2]),
    ]


def test_rotated_step_projects_up_the_page_then_right():
    a = dict(
        native_idx=1,
        orientation="rotated_ccw_90",
        axis_status="polygon_axis_only",
        polygon_box_px=[10, 20, 20, 70],
    )
    b = dict(a, native_idx=3, polygon_box_px=[25, 30, 35, 64])
    assert style._transition(a, b) == dict(source=1, target=3, step_px=[6, 15], gap_px=5)
    b["axis_status"] = "pdf_direction_conflict"
    assert style._transition(a, b)["step_px"] is None


@pytest.mark.parametrize(
    "damage",
    [
        "split",
        "native",
        "primitive",
        "ordered",
        "span",
        "run",
        "pdf_box",
        "region",
        "review",
        "ink",
        "digest",
    ],
)
def test_changed_inputs_block_processing(damage):
    args = _case()
    page, p, t, ink, s, v = args
    if damage == "split":
        s["refs"]["arm"] = "historical_validation"
    elif damage == "native":
        page["ocr_lines"][2]["text"] = "wrong"
    elif damage == "primitive":
        v["objects"][0]["ctm"] = [1, 0, 0, 1, 0, 0]
    elif damage == "ordered":
        t["lines"].reverse()
    elif damage == "span":
        t["lines"][0]["pieces"][0]["span"] = [0, 6]
    elif damage == "run":
        t["lines"][0]["runs"][0]["object_index"] = 1
    elif damage == "pdf_box":
        t["lines"][0]["pieces"][0]["pdf_box_px"][1] += 1
    elif damage == "region":
        ink["regions"][0]["observed_edges"] = 1
    elif damage == "review":
        s["spans"][1]["end"] -= 1
    elif damage == "ink":
        ink["proposal_sha256"] = "wrong"
    elif damage == "digest":
        p["stratum"] = "changed"
    with pytest.raises(ValueError):
        style.analyze(*args)
