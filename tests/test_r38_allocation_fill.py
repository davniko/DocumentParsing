"""Real in-memory PDF controls, with no corpus or model calls."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import cv2
import numpy as np
import pytest
from test_r38_fill_evidence import _seal
from test_r38_verified_fill import _sample

from scripts.r38_refine import allocation_fill as af
from scripts.r38_refine import masks, stationery_pdf, verified_fill
from scripts.r38_supervision import vectors_native
from scripts.r38_supervision.store import encode, sha


def _pdf(residual):
    # A large opaque glyph defeats the minimum paper-strip test while
    # leaving a completely blank background on the control.
    commands = b"BT /A 180 Tf 130 630 Td (H) Tj ET\n"
    if residual:
        commands += b"0 g 112 612 5 5 re f\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1000 1000] "
        b"/Resources << /Font << /A 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Length %d >>\nstream\n" % len(commands) + commands + b"endstream",
    ]
    content = b"%PDF-1.4\n"
    xref = b"0000000000 65535 f \n"
    for i, body in enumerate(objects, 1):
        xref += b"%010d 00000 n \n" % len(content)
        content += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    return (
        content
        + b"xref\n0 6\n"
        + xref
        + b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % len(content)
    )


def _token(schema, **items):
    return masks.token(dict(dict.fromkeys(schema), **items), schema)


def _fixture(tmp_path, *, residual=False, reordered=False):
    m, p, page, _, vector = _sample()
    data = _pdf(residual)
    pdf = stationery_pdf.pdf.PdfDocument(data)
    try:
        pdf.init_forms()
        sheet = pdf[0]
        try:
            image = stationery_pdf._bitmap(sheet, 72)
            vector.update(vectors_native.observe_pdf(sheet, 1000, 1000, 0))
        finally:
            sheet.close()
    finally:
        pdf.close()
    source = tmp_path / "control.pdf"
    raster = tmp_path / "control.png"
    source.write_bytes(data)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    raster.write_bytes(encoded.tobytes())
    for item in (p, page):
        item.update(
            raster_sha256=sha(encoded.tobytes()),
            source_sha256=sha(data),
            source_page_index=0,
            n_pages=1,
            raster_renderer="test",
            raster_pdf_rotation=0,
            effective_dpi=72,
            deskew_applied=False,
        )
    m.update(sha256=sha(data), page_index=0)
    owner = [sha(data), 0]
    vector.update(
        sha256=sha(data),
        page_index=0,
        owner=owner,
        raster_sha256=page["raster_sha256"],
        raster_only=False,
    )
    selected = dict(
        sha256=sha(data),
        page_index=0,
        role="F",
        raster_only=False,
        artwork="primary",
        split="train",
        use="bill",
        training_approved=False,
        source_path=source,
        raster_path=raster,
        raster_sha256=page["raster_sha256"],
        clockwise_degrees=0,
        page_sha256=page["page_sha256"],
        owner=owner,
    )
    p["split_binding"].update(sha256=sha(data), page_index=0, owner=owner)
    p.update(stratum="recent_silver", native_ref=dict(sha256=sha(data), page_index=0))
    line = page["ocr_lines"][0]
    box = [120, 225, 290, 380]
    line.update(
        box_raw=box,
        polygon_raw=[[120, 225], [290, 225], [290, 380], [120, 380]],
        text="H",
        conf=1.0,
    )
    r = p["regions"][0]
    r.update(
        orientation="horizontal",
        static_line_ids=[0],
        clerk_line_ids=[],
        mixed_line_ids=[],
        mixed_line_splits=[],
        unresolved_line_ids=[],
        ownership_confidence_mask={"0": "proposed"},
    )
    if reordered:
        p["regions"].append(
            dict(
                deepcopy(r),
                id="R02",
                static_line_ids=[],
                ownership_confidence_mask={},
                box_norm_canonical=[0.6, 0.2, 0.9, 0.4],
            )
        )
        m["rules"]["regions"].append(dict(m["rules"]["regions"][0], id="R02"))
        m["semantic"]["regions"].append(dict(m["semantic"]["regions"][0], region_id="R02"))
    _seal((m, p, page, image, vector))
    _, _, runs = af.typography._align(vector, [0], line, np.eye(2, 3))
    assert runs
    m["typography"] = dict(
        lines=[
            dict(id="R01", native_idx=0, polygon_box_px=box, runs=runs, pdf_status="exact_sequence")
        ]
    )
    fill = verified_fill.analyze(m, p, page, image, vector=vector)
    assert fill["regions"][0]["reason"] == "inconsistent_local_paint"
    o = dict(
        sha256=sha(data),
        page_index=0,
        annotation_lane=m["annotation_lane"],
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        local=dict(fill=fill),
        screen=dict(boxes={x["id"]: x["box_norm_canonical"] for x in p["regions"]}),
        alternate=None,
    )
    issued = dict(
        conditioning=_token(masks.CONDITION),
        page=_token(masks.PAGE),
        region_order=["R01"],
        regions=[_token(masks.REGION, orientation="horizontal")]
        + [_token(masks.REGION) for _ in range(masks.REGION_COUNT - 1)],
        tables={
            name: [_token(masks.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in masks.TABLES
        },
    )
    if reordered:
        issued["region_order"] = ["R02", "R01"]
        issued["regions"][:2] = reversed(issued["regions"][:2])
    return (m, p, o, page, issued), dict(selected=selected, vector=vector, alternate=None), image


def test_issued_permutation_preserves_proposal_index_and_permissions(tmp_path):
    args, kwargs, image = _fixture(tmp_path, reordered=True)
    issued = args[-1]
    assert af.needs_assets(*args, alternate=None)
    (hit,) = af.analyze(*args, image=image, **kwargs)["regions"]
    assert hit["id"] == "R01" and hit["index"] == 0 and issued["region_order"][1] == "R01"
    issued["regions"][:2] = reversed(issued["regions"][:2])
    assert not af.needs_assets(*args, alternate=None)
    assert not af.analyze(*args, image=image, **kwargs)["regions"]
    issued["region_order"] = ["R01", "R01"]
    with pytest.raises(ValueError, match="Detached issued"):
        af.needs_assets(*args, alternate=None)


@pytest.mark.parametrize("residual", [True, False])
def test_genuine_pdf_no_residual_and_provenance(tmp_path, residual):
    args, kwargs, image = _fixture(tmp_path, residual=residual)
    before = encode(args)
    assert af.needs_assets(*args, alternate=None)
    result = af.analyze(*args, **kwargs)
    assert result == af.analyze(*args, image=image, **kwargs) == json.loads(encode(result))
    assert result["issued_sha256"] == sha(encode(args[-1]))
    assert encode(args) == before and result["intervention"]["restored_equal"]
    assert result["training_approved"] is result["reuse_approved"] is False
    assert result["observation_sha256"] == sha(
        encode({k: v for k, v in result.items() if k != "observation_sha256"})
    )
    assert b"control.pdf" not in encode(result) and b'"text"' not in encode(result)
    if residual:
        assert result["regions"] == [] and result["counts"]["residual_ink"] == 1
    else:
        (hit,) = result["regions"]
        assert hit["id"] == "R01" and hit["fill_style"] == "none" and hit["mask"]
        assert hit["proof"]["native_indices"] == [0] and hit["proof"]["changed_pixels"] > 0
        assert np.all(image == af.frames.image(kwargs["selected"]))
        hit["proof"]["interior_px"][0] += 1
        assert encode(args) == before


def test_detached_selected_rejected_before_loading_raster(tmp_path):
    args, kwargs, image = _fixture(tmp_path)
    kwargs["selected"]["raster_path"].unlink()
    assert af.analyze(*args, image=image, **kwargs)["regions"]
    kwargs["selected"]["owner"] = ["0" * 64, 0]
    with pytest.raises(ValueError, match="Detached allocation fill assets"):
        af.analyze(*args, **kwargs)


@pytest.mark.parametrize(
    "event",
    [
        "all_erased",
        "already_supported",
        "unmeasured",
        "rotation",
        "deskew",
        "no_dpi",
        "image",
        "no_text",
        "prior_conflict",
        "no_majority",
        "changed",
    ],
)
def test_negative_screen_skips_asset_access(tmp_path, event):
    args, kwargs, _image = _fixture(tmp_path)
    m, p, o, page, issued = args
    slot = issued["regions"][0]
    if event == "all_erased":
        issued["regions"][0] = _token(masks.REGION)
    elif event == "already_supported":
        slot["values"]["fill_style"] = "light_tint"
        slot["mask"]["fill_style"] = True
    elif event == "unmeasured":
        p["regions"][0]["fill_style"] = None
    elif event == "rotation":
        page["clockwise_degrees"] = 90
    elif event == "deskew":
        page["deskew_applied"] = True
    elif event == "no_dpi":
        page["effective_dpi"] = None
    elif event == "image":
        m["rules"]["source_kind"] = "image"
    elif event == "no_text":
        m["typography"]["lines"][0]["runs"] = []
    elif event == "prior_conflict":
        o["local"]["fill"]["regions"][0]["reason"] = "ambiguous_pdf_paint"
    elif event == "no_majority":
        o["local"]["fill"]["paper"]["supported"] = False
    else:
        m["allocation"]["allocation_px"]["R01"] = [100, 200, 300, 400]
    assert not af.needs_assets(*args, alternate=None)
    kwargs["selected"]["source_path"].unlink()
    kwargs["selected"]["raster_path"].unlink()
    result = af.analyze(*args, **kwargs)
    assert not result["regions"] and result["intervention"] is None


def test_applied_alternate_never_reuses_old_fill(tmp_path):
    args, _kwargs, _image = _fixture(tmp_path)
    _m, p, o, _page, _issued = args
    alt = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        changes=[dict(region_id="R01")],
        geometry=dict(
            original_boxes=o["screen"]["boxes"], alternate_boxes=dict(R01=[0.1, 0.2, 0.3, 0.4])
        ),
    )
    alt["observation_sha256"] = sha(encode(alt))
    o["alternate"] = deepcopy(alt)
    assert not af.needs_assets(*args, alternate=alt)
    with pytest.raises(ValueError, match="Missing original"):
        af.needs_assets(*args, alternate=None)
    alt["changes"].clear()
    with pytest.raises(ValueError, match="Detached fill"):
        af.needs_assets(*args, alternate=alt)


@pytest.mark.parametrize(
    "event",
    [
        "image",
        "object",
        "paper",
        "line",
        "run",
        "order",
        "approved",
        "source",
        "split",
        "mode",
        "prior",
        "uid",
        "position",
    ],
)
def test_detached_or_corrupt_evidence_fails_loudly(tmp_path, event):
    args, kwargs, image = _fixture(tmp_path)
    m, _p, o, page, issued = args
    if event == "image":
        image[0, 0] = 0
    elif event == "object":
        kwargs["vector"]["objects"][0]["text"] = "Replacement"
    elif event == "paper":
        o["local"]["fill"]["paper"]["pixels"] -= 1
    elif event == "line":
        page["ocr_lines"][0]["text"] = "Other"
    elif event == "run":
        m["typography"]["lines"][0]["runs"][0]["box_px"][0] += 1
    elif event == "order":
        issued["region_order"] = ["R02"]
    elif event == "approved":
        page["training_approved"] = True
    elif event == "source":
        kwargs["selected"]["source_path"].write_bytes(b"corrupted")
    elif event == "split":
        kwargs["selected"]["split"] = "val"
    elif event == "mode":
        o["reuse_approved"] = True
    elif event == "prior":
        o["local"]["fill"]["regions"][0]["proof"]["exact_pixels"] -= 1
    elif event == "uid":
        kwargs["selected"]["page_index"] = 8
    else:
        issued["regions"][0] = _token(masks.REGION, x1=0.75)
    with pytest.raises(ValueError):
        af.analyze(*args, image=image, **kwargs)


def test_disjoint_text_intervention_must_be_contained():
    off = np.full((30, 30, 3), 255, np.uint8)
    img = off.copy()
    img[3:7, 5:8] = 0
    area = (0, 0, 20, 20)
    a = dict(R01=[(0, 0, (0, 0, 10, 10))])
    assert af._proof(img, off, area, a, "R01")[0] == "confirmed"
    off[0, 0, 1] = 254
    assert af._proof(img, off, area, a, "R01")[0] == "residual_ink"
    off[0, 0, 1] = 255
    assert af._proof(off, off, area, a, "R01")[0] == "unchanged"
    assert (
        af._proof(img, off, area, dict(a, R02=[(1, 1, (4, 4, 8, 7))]), "R01")[0]
        == "interfering_run"
    )
    img[18, 18] = 0
    assert af._proof(img, off, area, a, "R01")[0] == "outside_text"


def test_repeated_calls_in_workers_are_reversible(tmp_path):
    args, kwargs, image = _fixture(tmp_path)

    def run(_):
        return af.analyze(*args, image=image, **kwargs)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run, range(2))
    assert a == b and a["regions"] and af in af.modules()


def test_render_drift_withholds_background(tmp_path, monkeypatch):
    args, kwargs, image = _fixture(tmp_path)
    monkeypatch.setattr(stationery_pdf, "_bitmap", lambda page, dpi: np.zeros_like(image))
    result = af.analyze(*args, **kwargs)
    assert result["reason"] == "render_mismatch" and not result["regions"]
