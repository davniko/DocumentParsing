"""Fresh targeted visual review. Synthetic input only, no ledger or transmission."""

import base64
import io
import json
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from scripts.r38_refine import focus, focus_plan
from scripts.r38_supervision import controls, store


def seal(proposal):
    proposal.pop("proposal_sha256", None)
    proposal["proposal_sha256"] = store.sha(store.encode(proposal))


@pytest.fixture
def case():
    w, h = 180, 600
    texts = [
        "Page 1 of 2",
        " ",
        "  Seal: β二X",
        "Header A | Header B",
        "STAMP",
        "STAMP copy",
        "OFF_CROP_PRIVATE",
    ]
    ys = [5, 14, 24, 44, 264, 292, 510]
    lines = []
    for i, raw in enumerate(texts):
        box = [2, ys[i], 130, ys[i] + 10]
        lines.append(
            dict(
                native_idx=i,
                text=raw,
                conf=0.99,
                box_raw=box,
                box_deskewed=box[:],
                polygon_raw=[],
                detection_index=i,
            )
        )
    page = dict(
        pdf_id="synthetic",
        page_index=0,
        n_pages=2,
        source_sha256="doc",
        source_page_index=3,
        raster_sha256="raster",
        page_sha256="page",
        ocr_pipeline="engine",
        clockwise_degrees=0,
        raster_only=False,
        width_raw=w,
        height_raw=h,
        effective_dpi=200,
        raster_renderer="test",
        raster_pdf_rotation=0,
        role="F",
        use="bill",
        split="train",
        training_approved=False,
        ocr_lines=lines,
        deskew_wh=[w, h],
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
    )
    defs = [
        ("brand_header", "page_number", [0], [], 0),
        ("ref_box", "bl_number", [], [], 2),
        ("cargo_header", "cargo_header", [3], [], 3),
        ("execution_box", "signature", [], [4], 4),
        ("execution_box", "signature", [], [5], 5),
        ("party_box", "shipper", [], [6], 6),
    ]
    regions = []
    for n, (kind, role, fixed, entered, line) in enumerate(defs, 1):
        ids = [2] if n == 2 else []
        regions.append(
            dict(
                id=f"R{n:02d}",
                semantic_role=role,
                region_kind=kind,
                orientation="horizontal",
                box_norm_canonical=[0, ys[line] / h, 1, (ys[line] + 14) / h],
                static_line_ids=fixed,
                clerk_line_ids=entered,
                mixed_line_ids=ids,
                mixed_line_splits=[],
                unresolved_line_ids=[],
                table_column_headers=[],
                table_columns_resolved=False,
                ownership_confidence_mask={str(i): "proposed" for i in fixed + entered + ids},
            )
        )
    regions[1]["mixed_line_splits"] = [
        dict(
            line_id=2,
            static_text="Seal:",
            clerk_text="β二X",
            static_span=[2, 7],
            clerk_span=[8, 11],
        )
    ]
    address = dict(sha256=page["source_sha256"], page_index=page["source_page_index"])
    masks = dict(
        controls=dict(page_role="proposed"),
        regions=["proposed"] * 6 + ["unused"] * 46,
        cargo_logical_records=[],
    )
    proposal = dict(
        **{k: v for k, v in page.items() if k != "ocr_lines"},
        regions=regions,
        reader_errors=[],
        native_ref=dict(
            address,
            record_sha256=controls._raw_hash(page),
            logical_index=0,
            pdf_id=page["pdf_id"],
            raster_sha256=page["raster_sha256"],
        ),
        split_binding=dict(
            address,
            split="train",
            use="bill",
            role="F",
            development_eligible=True,
            training_approved=False,
            disposition="development",
            split_group_id="s",
            isolation_group_id="g",
        ),
        control_line_ids=[2],
        control_spans=1,
        page_role="cover_bl",
        masks=masks,
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
        extent_audit=dict(spill_measurements=[]),
    )
    seal(proposal)
    authority = dict(
        proposal["split_binding"],
        annotation_eligible=True,
        annotation_lane="development",
        limited_review_eligible=False,
        raster_only=False,
        annotation_holds=[],
        shipment_boundaries=[],
        pdf_id="synthetic",
        logical_index=0,
        raster_sha256="raster",
        transfer_approved=False,
    )
    proofs = [dict(native_idx=2, start=8, end=11, text="β二X")]
    job = focus.plan(page, proposal, None, proofs, authority)
    return page, proposal, proofs, job, authority


def piece(region, kind, text=None, column="none"):
    return dict(region_id=region, kind=kind, column=column, text=text)


@pytest.fixture
def response():
    pieces = {
        0: [piece("R01", "counter")],
        2: [piece("R02", "fixed", "Seal:"), piece("R02", "entry", "β二X")],
        3: [piece("R03", "fixed", "Header A |", 0), piece("R03", "fixed", "Header B", 1)],
    }
    return dict(
        lines=[
            dict(native_idx=i, pieces=s, evidence="Printed caption on left")
            for i, s in pieces.items()
        ],
        regions=[
            dict(
                id=r, peer=p, relation="repeat", semantic_role="signature", evidence="Same position"
            )
            for r, p in [("R04", "R05"), ("R05", "R04")]
        ],
    )


def run(case, obj):
    page, p, proofs, job, _ = case
    return focus.validate(page, p, job, json.dumps(obj), verified_spans=proofs)


def test_blind_request_and_budget(case):
    page, p, proofs, job, auth = case
    assert job["line_ids"] == [0, 2, 3] and job["region_ids"] == ["R04", "R05"]
    assert job["tier"] == 2
    assert job == focus.plan(page, p, None, proofs, auth)
    assert sum(v - y for x, y, u, v in job["crops"]) <= 200
    assert 0 < len(job["crops"]) <= 3
    fake = np.zeros((600, 180, 3), np.uint8)
    fake[:, :, 2] = 255
    msgs = focus.messages(page, p, fake, job, auth)
    blocks = msgs[1]["content"]
    assert len(blocks) == 1 + 2 * len(job["crops"])
    prompt = blocks[0]["text"]
    assert "  Seal: β二X" in prompt
    assert not any(
        term in prompt
        for term in [
            "OFF_CROP_PRIVATE",
            "R06",
            "signature",
            "cover_bl",
            "bl_number",
            "initial",
            "role",
            "control",
            "split",
            "header",
            "synthetic",
            "job_sha256",
            "numeric_fixed",
            "authority",
        ]
    )
    for (_, top, w, bottom), view in zip(job["crops"], blocks[2::2], strict=True):
        im = Image.open(io.BytesIO(base64.b64decode(view["image_url"]["url"].split(",")[1])))
        assert im.size == (w, bottom - top) and im.getpixel((1, 1))[0] > 250
    schema = focus.JSON_SCHEMA_SPEC
    assert schema["strict"] and "$ref" not in json.dumps(schema)


def test_cutpoints_and_semantics(case, response):
    before = deepcopy(case)
    out = run(case, response)
    assert not out["errors"] and not out["review_reasons"]
    assert out["training_approved"] is out["reuse_approved"] is False
    assert out["job_sha256"] == case[3]["job_sha256"]
    assert before == case
    a, b, c = out["decisions"]["lines"]
    assert a["spans"][0]["kind"] == "counter"
    assert [(s["start"], s["end"]) for s in b["spans"]] == [(2, 7), (8, 11)]
    assert [s["column"] for s in c["spans"]] == [0, 1]
    assert "β二" not in json.dumps(out, ensure_ascii=False)


@pytest.mark.parametrize(
    "change",
    [
        "empty",
        "blank",
        "twice",
        "region",
        "role",
        "schema",
        "partial",
        "reverse",
        "hidden",
        "peer",
        "kind",
        "negative",
        "boolean",
        "null_split",
        "empty_piece",
        "evidence",
    ],
)
def test_invalid(case, response, change):
    a, b, c = response["lines"]
    x, y = response["regions"]
    if change == "blank":
        a["native_idx"] = 1
    if change == "empty":
        response["lines"] = []
    if change == "twice":
        response["lines"].append(a)
    if change == "region":
        response["regions"].append(x)
    if change == "role":
        x["semantic_role"] = "unknown_category"
    if change == "schema":
        x["SECRET_VALUE"] = 0
    if change == "partial":
        a["pieces"][0]["text"] = "Page 1"
    if change == "reverse":
        b["pieces"].reverse()
    if change == "hidden":
        a["pieces"][0]["region_id"] = "R06"
    if change == "peer":
        x["peer"] = "R04"
    if change == "kind":
        b["pieces"][0]["kind"] = "unknown"
    if change == "negative":
        c["pieces"][1]["column"] = -1
    if change == "boolean":
        c["pieces"][1]["column"] = True
    if change == "null_split":
        b["pieces"][1]["text"] = None
    if change == "empty_piece":
        c["pieces"][1]["text"] = " "
    if change == "evidence":
        y["evidence"] = " "
    out = run(case, response)
    assert out["decisions"] is None and out["errors"]
    assert "SECRET_VALUE" not in json.dumps(out)


def test_unknowns_cross_cell_and_proof(case, response):
    a, b, c = response["lines"]
    a["pieces"][0].update(kind="fixed", region_id="R04")
    b["pieces"][1].update(kind="unresolved", region_id=None, column=None)
    c["pieces"][0]["column"] = 7
    response["regions"][1].update(relation="alone", peer=None)
    result = run(case, response)
    assert not result["errors"]
    assert {
        "unknown_region=2",
        "unknown_kind=2",
        "unknown_column=2",
        "column_capacity=3",
        "nonintersecting_region=0",
        "numeric_counter_still_fixed=0",
        "positive_entry_conflict=2",
        "R04:conflicting_peer",
    } <= set(result["review_reasons"])
    assert result["diagnostics"]["conflicting_native_ids"] == [2]
    case[2][0]["text"] = "altered"
    with pytest.raises(ValueError):
        run(case, response)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("annotation_lane", "local"),
        ("split", "val"),
        ("pdf_id", "bad"),
        ("transfer_approved", True),
        ("training_approved", True),
        ("limited_review_eligible", True),
        ("raster_only", True),
        ("annotation_eligible", False),
        ("shipment_boundaries", ["hold"]),
        ("logical_index", 9),
        ("annotation_holds", ["unsupported"]),
    ],
)
def test_membership_guard(case, field, bad):
    page, p, proofs, job, auth = case
    auth[field] = bad
    with pytest.raises(ValueError):
        focus.plan(page, p, None, proofs, auth)
    with pytest.raises(ValueError):
        focus.messages(page, p, None, job, auth)


@pytest.mark.parametrize(
    "change", ["raster", "hidden", "job", "bands", "source", "stale", "deskew"]
)
def test_stale_job(case, change):
    page, p, proofs, job, auth = case
    if change == "raster":
        auth["raster_sha256"] = "wrong"
    if change == "hidden":
        job["region_ids"] = ["R06"]
    if change == "job":
        job["priority"] = 100
    if change == "bands":
        job["crops"] = [[0, 0, 180, 600]]
    if change == "source":
        page["ocr_lines"][0]["text"] = "wrong"
    if change == "stale":
        p["regions"][0]["semantic_role"] = "other_ref_box"
    if change == "deskew":
        page["ocr_lines"][0]["box_deskewed"][0] = 9
        with pytest.raises(ValueError):
            focus.plan(page, p, None, proofs, auth)
    if change in {"bands", "hidden"}:
        job.pop("job_sha256")
        job["job_sha256"] = store.sha(store.encode(job))
    with pytest.raises(ValueError):
        focus.messages(page, p, None, job, auth)


def test_normalized_priority_and_coverage():
    def choose(n):
        boxes = {i: [10, 5, 100, 15] for i in range(n)}
        reg = dict(
            id="R01",
            box_norm_canonical=[0, 0, 1, 0.1],
            static_line_ids=list(boxes),
            clerk_line_ids=[],
            mixed_line_ids=[],
            unresolved_line_ids=[],
        )
        return focus_plan._choose(boxes, [reg], ({0: {"dispute": 3}}, {}, set()), [180, 600])

    assert choose(10)["priority"] > choose(100)["priority"] > 0
    data = {i: [0, 0, 50, 5] for i in range(25)}
    data[8] = [0, 0, 50, 500]
    tagged = {i: {"question": 2} for i in data}
    reg = dict(
        id="R01",
        box_norm_canonical=[0, 0, 1, 0.1],
        static_line_ids=list(data),
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
    )
    job = focus_plan._choose(data, [reg], (tagged, {}, set()), [180, 600])
    assert len(job["line_ids"]) == 12 and 8 in job["unasked_lines"]
    assert set(job["line_ids"] + job["unasked_lines"]) == set(data)


@pytest.mark.parametrize("raw", ["{}", '{"lines":[],"lines":[]}', None])
def test_no_blanket_approval(case, raw):
    page, p, proofs, job, _ = case
    assert focus.validate(page, p, job, raw, verified_spans=proofs)["errors"]
