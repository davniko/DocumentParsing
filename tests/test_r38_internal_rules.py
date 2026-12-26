"""Reproduce a color flank crossing title ink with a private-data-free PDF."""

import json
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pypdfium2 as pdf
import pytest
from test_r38_rule_audit import _case, _sign
from test_r38_vectors import _document

from scripts.r38_refine import internal_rules as ir
from scripts.r38_supervision import controls, pixels, vectors_native
from scripts.r38_supervision.store import encode, sha


def _sample(tmp_path, *, extra="", label="Item", lane="boundary_review"):
    # A thin green wall at x=80..81 in a nested PDF form. Its contrast flank
    # x=87..88 lands inside the first printed character at the displayed DPI.
    data = _document(
        content=(
            "0 .5 0 rg 35 78 1 11 re f " + extra + " BT /F1 7 Tf 38 81 Td (Item) Tj ET"
        ).encode()
    )
    doc = pdf.PdfDocument(data)
    try:
        page = doc[0]
        try:
            image = ir.paint._bitmap(page, 72)
            primitives = vectors_native.observe_pdf(page, 400, 500, 0)
        finally:
            page.close()
    finally:
        doc.close()
    raster = tmp_path / "source.png"
    source = tmp_path / "source.pdf"
    source.write_bytes(data)
    assert cv2.imwrite(str(raster), image)
    page, p, _, vec, _ = _case(disposition=lane)
    key = sha(data), 0
    common = dict(
        source_sha256=key[0],
        source_page_index=key[1],
        width_raw=400,
        height_raw=500,
        raster_sha256=sha(raster.read_bytes()),
        deskew_wh=[400, 500],
        deskew_applied=False,
        n_pages=1,
        effective_dpi=72,
        raster_renderer="test",
        raster_pdf_rotation=0,
    )
    page.update(common)
    p.update(common)
    binding = p["split_binding"]
    binding.update(sha256=key[0], page_index=key[1], owner=list(key))
    vec.update(common)
    vec.update(sha256=key[0], page_index=key[1], owner=list(key), **primitives)
    selected = dict(vec, artwork="primary", source_path=source, raster_path=raster)
    originals = SimpleNamespace(
        corpus=SimpleNamespace(db=SimpleNamespace(selected={key: selected})), vec={key: vec}
    )
    box = [80, 140, 140, 173]
    rect = [[80, 140], [80, 173], [140, 173], [140, 140]]
    page["ocr_lines"][0].update(
        text=label,
        conf=1.0,
        polygon_raw=rect,
        box_raw=box,
        box_deskewed=box,
        raw_box_corners_deskewed=rect,
    )
    reg = dict(
        id="R01",
        box_1000=[50, 250, 950, 410],
        region_kind="cargo_header",
        semantic_role="cargo_header",
        orientation="horizontal",
        static_line_ids=[0],
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        table_column_headers=[[0]],
        table_columns_resolved=True,
        borders=dict.fromkeys(("left", "top", "right", "bottom"), False),
    )
    p.update(pixels.measure_page(image, page, [reg], vectors=vec))
    p.update(
        native_ref=dict(record_sha256=controls._raw_hash(page)),
        primitive_sha256=sha(encode(vec)),
    )
    _sign(p)
    digest = p["proposal_sha256"]
    paired = dict(training_approved=False, proposal_sha256=digest)
    ink = dict(paired, deskewed_bgr_sha256=sha(memoryview(image)))
    regions = [dict(id="R01")]
    m = dict(
        paired,
        sha256=key[0],
        page_index=key[1],
        logical_index=0,
        pdf_id=page["pdf_id"],
        stage_status=p["stage_status"],
        annotation_lane=ir.verified_rules._LANES[lane],
        rules=dict(ink, disposition=lane, regions=regions),
        ink=ink,
        allocation=dict(
            paired,
            scope="conditional_allocation_only",
            ink_sha256=sha(encode(ink)),
            physical_strokes_changed=False,
            writable_area_claimed=False,
        ),
        semantic=dict(
            regions=[dict(region_id="R01")],
            refs=dict(proposal_sha256=digest),
            training_approved=False,
            reuse_approved=False,
        ),
    )
    return m, p, page, originals


def _read(sample):
    return ir.analyze(*sample[:3], originals=sample[3])


@pytest.mark.parametrize("lane", ["development", "boundary_review", "sparse_review"])
def test_real_pdf_repeated_disabling_only_flank_retires_alarm_not_mask(tmp_path, lane):
    sample = _sample(tmp_path, lane=lane)
    m, p, page, _ = sample
    before = encode([m, p, page])
    source = (tmp_path / "source.pdf").read_bytes()
    assert p["cargo_columns"] is None
    result = _read(sample)
    assert result == json.loads(encode(result)) == _read(sample)
    assert result["verified"] and not result["reasons"]
    assert result["training_approved"] is result["reuse_approved"] is False
    proof = result["proof"]
    assert [a["x_px"] for a in proof["original_alarms"]] == [87, 88]
    assert proof["wall_box_px"] == [80, 139, 82, 183]
    assert proof["offset_px"] == -7 and not proof["without_wall"]
    assert proof["glyphs"]["residual_peak_px"] == 0
    assert (tmp_path / "source.pdf").read_bytes() == source
    assert before == encode([m, p, page])


def test_refuse_misaligned_text_other_sources_and_real_candidate_wall(tmp_path):
    sample = _sample(tmp_path, label="Unrelated")
    assert _read(sample)["reasons"] == ["unresolved_text_or_residual_stroke"]
    # A second path at the alarm itself is a veto even when thin and green.
    sample = _sample(tmp_path, extra="38.5 78 1 11 re f")
    assert _read(sample)["reasons"] == ["multiple_alarm_bands"]
    sample = _sample(tmp_path, extra="0 0 0 rg 38.5 78 1 11 re f")
    assert _read(sample)["reasons"] == ["no_isolated_flanking_wall"]
    sample = _sample(tmp_path, extra="0 0 0 rg 38.5 78 1 3 re f")
    assert _read(sample)["reasons"] == ["alarm_persists"]
    sample = _sample(tmp_path)
    (tmp_path / "source.pdf").write_bytes(b"detached")
    with pytest.raises(ValueError, match="Changed input"):
        _read(sample)


def test_refuse_detached_interventions(tmp_path):
    sample = _sample(tmp_path)
    m, p, page, originals = sample
    broken = deepcopy(page)
    broken["ocr_lines"][0]["text"] = "Edited"
    with pytest.raises(ValueError, match="Detached"):
        _read((m, p, broken, originals))
    restricted = deepcopy(originals)
    next(iter(restricted.corpus.db.selected.values()))["raster_only"] = True
    with pytest.raises(ValueError, match="Detached"):
        _read((m, p, page, restricted))
    p["pixel_audit"]["internal_header_rules"]["cargo"][0]["x_px"] += 1
    with pytest.raises(ValueError, match="Detached"):
        _read(sample)


def test_unaffected_pages_do_not_load_originals():
    assert ir.analyze(None, {"reader_errors": ["failed"]}, None, originals=None) is None
    proposal = dict(reader_errors=[], pixel_audit=dict(internal_header_rules={}))
    assert ir.analyze(None, proposal, None, originals=None) is None


def test_short_tick_sparse_dash_and_crossings_survive_even_if_color_is_faint():
    image = np.full((100, 30, 3), 255, np.uint8)
    args = ([15], (8, 10, 9, 50), 10, 50)
    assert ir._support(image, *args) == 0
    image[10:18, 14, 0] = 254
    assert ir._support(image, *args) is None
    image.fill(255)
    image[10:50:4, 16, 1] = 254
    assert ir._support(image, *args) is None
    image.fill(255)
    image[58, 15, 2] = 254
    assert ir._support(image, *args) is None
    assert ir._support(image[:55], *args) is None


def test_wall_intervention_must_be_contiguous_and_exclusive():
    on = np.full((80, 30, 3), 255, np.uint8)
    off = on.copy()
    on[10:50, 8] = 0
    assert ir._footprint(on, off, [15], -7, 10, 50) == (8, 10, 9, 50)
    for pos in [(30, 8), (31, 15), (50, 20)]:
        changed = off.copy()
        changed[pos] = 0
        assert ir._footprint(on, changed, [15], -7, 10, 50) is None
