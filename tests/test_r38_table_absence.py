"""Private-data-free all-text legal stack and falsification controls."""

import json
from copy import deepcopy

import pytest

from scripts.r38_refine import masks, table_absence
from scripts.r38_supervision.store import encode, sha


def _scene():
    key = dict(sha256="a" * 64, page_index=5)
    stamp = "b" * 64
    bound = dict(
        **key, role="L", split="train", use="bill", training_approved=False, owner=["a" * 64, 2]
    )
    ref = dict(
        **key, pdf_id="imaginary", logical_index=2, record_sha256=stamp, raster_sha256="c" * 64
    )
    v = dict(
        raster_only=False,
        **bound,
        raster_sha256=ref["raster_sha256"],
        primitive_sha256="d" * 64,
        source_kind="pdf",
        limitations=["no_native_paths"],
        counts={"text": 3, "fonts": 1},
        review_reasons=[],
    )
    b = dict(
        **bound, disposition="development", split_group_id="family", isolation_group_id="group"
    )
    audit = dict(
        nonblank_lines=3,
        wired_cells=0,
        internal_header_rules={},
        table_evidence={k: [] for k in masks.TABLES},
    )
    p = dict(
        source_sha256=key["sha256"],
        source_page_index=key["page_index"],
        role="L",
        page_index=2,
        pdf_id=ref["pdf_id"],
        split="train",
        use="bill",
        native_ref=ref,
        split_binding=b,
        training_approved=False,
        primitive_sha256=v["primitive_sha256"],
        raster_sha256=v["raster_sha256"],
        vector_limitations=["no_native_paths"],
        page_role="legal_terms",
        raster_only=False,
        has_freight_table=False,
        visual_defects=[],
        pixel_audit=audit,
        reader_evidence={"page_role": dict(line_ids=[0, 7])},
        reader_errors=[],
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
        regions=[],
        deskew_wh=[500, 800],
        **{k + "_columns": [] for k in masks.TABLES},
    )
    sections = []
    chrome = []
    opened = []
    for i, (role, kind, ids, box) in enumerate(
        (
            ("document_title", "brand_header", [0], [0.1, 0.1, 0.9, 0.20]),
            ("legal_prose", "legal_clause", [3, 7], [0.1, 0.25, 0.9, 0.70]),
        )
    ):
        rid = f"R{i + 1:02d}"
        cell = dict(semantic_role=role, region_kind=kind, orientation="horizontal")
        p["regions"].append(
            dict(
                **cell,
                id=rid,
                box_norm_canonical=box,
                table_columns_resolved=True,
                table_column_headers=[],
                static_line_ids=ids,
                static_chrome_kind="legal_prose" if i else "brand_chrome",
                clerk_line_ids=[],
                mixed_line_ids=[],
                unresolved_line_ids=[],
            )
        )
        sections.append(
            dict(region_id=rid, first=cell, second=dict(**cell, instance="primary", peer=None))
        )
        chrome.append(
            dict(
                id=rid,
                proof=dict(
                    region_index=i,
                    kind_basis="fixed_legal_lines",
                    placement_basis="legal_rows_both_halves",
                    stationery_line_ids=ids.copy(),
                )
                if i
                else None,
            )
        )
        opened.append(
            dict(
                id=rid,
                edges={
                    s: dict(status="uniform_paper", proof=dict(uniform_bgr=True))
                    for s in masks.SIDES
                },
            )
        )
    p["proposal_sha256"] = sha(encode(p))
    digest = p["proposal_sha256"]
    lines = []
    typed = []
    spans = []
    for i, (native, box) in enumerate(
        [(0, [180, 102, 320, 134]), (3, [90, 235, 410, 266]), (7, [92, 429, 240, 462])]
    ):
        rid = "R02" if i else "R01"
        side = dict(region_id=rid, start=0, end=8)
        spans.append(
            dict(
                native_idx=native,
                start=0,
                end=8,
                first=dict(side, kind="fixed", mask="proposed"),
                second=dict(side, kind="fixed" if i else "notice"),
                proof_indices=[],
            )
        )
        run = dict(object_index=(i + 1) % 3, span=[0, 8], box_px=box.copy())
        obs = dict(
            native_idx=native,
            polygon_box_px=box,
            pdf_status="exact_sequence",
            pdf_direction="horizontal",
            runs=[run],
        )
        lines.append(dict(**obs, region_id=rid, length=8))
        typed.append(dict(deepcopy(obs), id=rid))
    flags = dict(training_approved=False, reuse_approved=False)
    refs = dict(
        **key,
        proposal_sha256=digest,
        native_record_sha256=stamp,
        review_sha256="e" * 64,
        arm="development",
        proof_spans=[],
        split="train",
        split_group_id="family",
        isolation_group_id="group",
    )
    semantic = dict(
        **flags,
        refs=refs,
        page_role=dict(first="legal_terms", second="legal_terms"),
        regions=sections,
        records=[],
        spans=spans,
    )
    typ = dict(
        pdf_source="pdf",
        fonts=[{}],
        text_objects={"candidate": 3},
        lines=typed,
        training_approved=False,
    )
    rules = dict(
        training_approved=False,
        proposal_sha256=digest,
        deskewed_bgr_sha256="f" * 64,
        rectangles=[],
        eligible_paths=0,
        excluded_paths={},
        detector_counts={},
    )
    m = dict(
        **key,
        annotation_lane="development",
        logical_index=2,
        pdf_id=p["pdf_id"],
        proposal_sha256=digest,
        training_approved=False,
        targeted=None,
        semantic=semantic,
        typography=typ,
        rules=rules,
    )
    partial = dict(**flags, proposal_sha256=digest)
    evidence = dict(
        form_style=dict(source="uniform_open_boundaries", strokes=[], confirmed_dividers=[]),
        page_role=dict(source="cited_terms", local_ids=[0, 7]),
    )
    local = dict(
        style=dict(
            **key,
            **partial,
            native_record_sha256=stamp,
            annotation_lane="development",
            primitive_sha256=p["primitive_sha256"],
            lines=lines,
            deskew_wh=p["deskew_wh"],
        ),
        opens=dict(**partial, regions=opened, deskewed_bgr_sha256="f" * 64),
        chrome=dict(**partial, regions=chrome),
        controls=dict(**partial, blocks=[], evidence=evidence),
    )
    return m, p, local, v


def _run(m, p, local, v):
    return table_absence.analyze(m, p, local, vector_summary=v)


def test_disputed_notice_has_no_bearing_on_proven_prose_stack():
    args = _scene()
    before = encode(args)
    out = _run(*args)
    assert before == encode(args) and json.loads(encode(out)) == out
    assert out["absence_confirmed"] is True
    assert out["counts"] == {"all_text_legal_stack": 1}
    proof = out["evidence"]
    assert proof["object_indices"] == [1, 2, 0]
    assert proof["native_ids"] == [0, 3, 7] and proof["title_notice_disputes"] == [0]
    assert proof["tables"] == list(masks.TABLES)
    assert (
        out["loss_mask"]
        is out["training_approved"]
        is out["reuse_approved"]
        is out["transfer_approved"]
        is False
    )
    args[0]["semantic"]["spans"][0]["second"]["kind"] = "fixed"
    result = _run(*args)
    assert result["absence_confirmed"] and result["evidence"]["title_notice_disputes"] == []


@pytest.mark.parametrize(
    "change",
    ["identity", "physical", "scope", "lane", "proposal", "primitive", "raw", "permission"],
)
def test_detachment_fails_loudly(change):
    m, p, local, v = _scene()
    if change == "identity":
        v["page_index"] = 2
    if change == "physical":
        m["rules"]["deskewed_bgr_sha256"] = "changed"
    if change == "scope":
        p["split_binding"]["disposition"] = "protected"
    if change == "lane":
        m["annotation_lane"] = "known_form"
    if change == "proposal":
        p["regions"][1]["box_norm_canonical"][1] = 0.123
    if change == "primitive":
        v["primitive_sha256"] = "changed"
    if change == "raw":
        local["style"]["native_record_sha256"] = "changed"
    if change == "permission":
        local["opens"]["training_approved"] = True
    with pytest.raises(ValueError):
        _run(m, p, local, v)


@pytest.mark.parametrize(
    "change",
    [
        "image",
        "path",
        "nonpainting",
        "omitted",
        "title_entry",
        "entry_proof",
        "body_notice",
        "role",
        "region",
        "review",
        "crop",
        "chrome",
        "no_prose",
        "open",
        "rectangle",
        "status",
        "hidden",
        "side_by_side",
        "pdf_overlap",
        "ocr_overlap",
        "reordered",
        "out_of_box",
        "object_repeat",
        "run_cut",
        "owner",
    ],
)
def test_abstention_on_competition_unknown_extra_or_inconsistent_content(change):
    m, p, local, v = _scene()
    s = m["semantic"]
    lines = local["style"]["lines"]
    native = lines[2]["polygon_box_px"]
    pdf = lines[2]["runs"][0]
    if change == "image":
        v["counts"]["image"] = 1
    if change == "path":
        v["counts"]["path"] = 1
    if change == "nonpainting":
        v["counts"]["invisible_text"] = 1
    if change == "omitted":
        v["counts"]["text"] = 4
    if change == "title_entry":
        s["spans"][0]["second"]["kind"] = "entry"
    if change == "entry_proof":
        s["refs"]["proof_spans"] = [{}]
    if change == "body_notice":
        s["spans"][2]["second"]["kind"] = "notice"
    if change == "role":
        s["page_role"]["second"] = "hybrid_rider"
    if change == "region":
        s["regions"][1]["second"]["semantic_role"] = "cargo_canvas"
    if change == "review":
        s["refs"]["review_sha256"] = None
    if change == "crop":
        m["targeted"] = {"headers": [{}]}
    if change == "chrome":
        local["chrome"]["regions"][1]["proof"]["placement_basis"] = None
    if change == "no_prose":
        local["chrome"]["regions"][1]["proof"] = None
    if change == "open":
        local["opens"]["regions"][0]["edges"]["left"]["status"] = "unknown"
    if change == "rectangle":
        m["rules"]["rectangles"].append({})
    if change == "status":
        lines[0]["pdf_status"] = "unresolved"
    if change == "hidden":
        lines.pop()
    if change == "side_by_side":
        native[:] = [340, 429, 430, 462]
    if change == "pdf_overlap":
        pdf["box_px"][1] = 260
    if change == "ocr_overlap":
        native[1] = 260
    if change == "reordered":
        pdf["box_px"] = [92, 204, 205, 225]
    if change == "out_of_box":
        native[3] = 568
    if change == "object_repeat":
        pdf["object_index"] = 1
    if change == "run_cut":
        pdf["span"] = [0, 6]
    if change == "owner":
        s["spans"][1]["second"]["region_id"] = "R01"
    m["typography"]["lines"][2].update(polygon_box_px=native, runs=[pdf])
    result = _run(m, p, local, v)
    assert result["absence_confirmed"] is False and result["evidence"] is None


def test_controls_and_results_do_not_synthesize_new_claims():
    m, p, local, v = _scene()
    local["controls"]["controls"] = {"page_role": None, "has_freight_table": None}
    local["columns"] = {"tables": {}}
    assert _run(m, p, local, v)["absence_confirmed"]
    p.update(reader_errors=["read failed"], regions=None)
    m["semantic"] = None
    out = _run(m, p, None, v)
    assert not out["absence_confirmed"] and out["reason"] == "reader_failed"
