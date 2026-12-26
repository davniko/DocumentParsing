"""Synthetic, independently bound controls for additional region background evidence."""

import json
import math
from copy import deepcopy
from itertools import product

import numpy as np
import pytest
from test_r38_rule_audit import _sign
from test_r38_verified_fill import _read, _sample

from scripts.r38_refine import fill_evidence as fill
from scripts.r38_supervision import controls
from scripts.r38_supervision.store import encode, sha


def _seal(sample):
    m, p, page, image, vector = sample
    if "native_ref" in p:
        p["native_ref"]["record_sha256"] = controls._raw_hash(page)
    p["primitive_sha256"] = sha(encode(vector))
    _sign(p)
    digest = p["proposal_sha256"]
    m["rules"]["deskewed_bgr_sha256"] = m["ink"]["deskewed_bgr_sha256"] = sha(memoryview(image))
    m["rules"]["proposal_sha256"] = m["ink"]["proposal_sha256"] = digest
    m["allocation"].update(proposal_sha256=digest, ink_sha256=sha(encode(m["ink"])))
    m["proposal_sha256"] = m["semantic"]["refs"]["proposal_sha256"] = digest
    return sample


def _measure(sample, prior=None):
    m, p, page, image, vector = sample
    return fill.analyze(
        m, p, page, image, vector=vector, prior=_read(sample) if prior is None else prior
    )


def _painted(
    *, header=False, caption="EXPORT REFERENCES", kind="ref_box", role="export_refs", clipped=True
):
    style = "shaded_header" if header else "light_tint"
    m, p, page, image, vector = sample = _sample(style, clipped=clipped, rgb=(235, 235, 235))
    page.update(n_pages=1, effective_dpi=200, raster_renderer="test", raster_pdf_rotation=0)
    page["ocr_lines"] = []
    p["native_ref"] = {}
    titles = ("GROSS WEIGHT", "MEASUREMENT") if header else (caption,)
    vector["counts"] = {"text": len(titles)}
    for j, title in enumerate(titles):
        x = 120 + 90 * j
        pts = [[x, 240], [x + 65, 240], [x + 65, 263], [x, 263]]
        page["ocr_lines"].append(
            dict(
                text=title,
                native_idx=j,
                conf=1.0,
                detection_index=j,
                polygon_raw=pts,
                box_raw=[x, 240, x + 65, 263],
            )
        )
        vector["objects"].append(
            dict(
                object_id=[10 + j],
                kind="text",
                text=title,
                ctm=[1, 0, 0, 1, 0, 0],
                font_size=12,
                clipped=False,
                active=True,
                render_mode=0,
                fill_rgba=[0, 0, 0, 255],
                quad_raster=pts,
            )
        )
        image[243:260, x + 5 : x + 60 : 5] = 0
    r = p["regions"][0]
    if header:
        kind = role = "cargo_header"
    r.update(
        region_kind=kind,
        semantic_role=role,
        orientation="horizontal",
        static_line_ids=list(range(len(titles))),
        clerk_line_ids=[],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        table_columns_resolved=True,
        table_column_headers=[[0], [1]] if header else [],
        static_chrome_kind="cargo_col_hdrs" if header else "caption_only",
    )
    reading = m["semantic"]["regions"][0]
    reading.update(
        first=dict(region_kind=kind, semantic_role=role, orientation="horizontal"),
        second=None,
        status="candidate",
        unresolved=False,
        reasons=[],
    )
    return _seal(sample)


@pytest.mark.parametrize("header", [True, False])
@pytest.mark.parametrize("clipped", [True, False])
def test_new_independent_class_and_panel_witnesses(header, clipped):
    sample = _painted(header=header, clipped=clipped)
    prior = _read(sample)
    assert not prior["regions"][0]["mask"]
    before = encode([prior, *sample[:3], sample[-1]])
    pixels = sample[3].copy()
    result = _measure(sample, prior)
    assert np.array_equal(sample[3], pixels)
    assert before == encode([prior, *sample[:3], sample[-1]])
    assert result == json.loads(encode(result)) == _measure(sample)
    assert not result["training_approved"] and not result["reuse_approved"]
    (row,) = result["regions"]
    assert row["mask"] and row["fill_style"] == ("shaded_header" if header else "light_tint")
    assert result["counts"] == {row["reason"]: 1}
    proof = row["proof"]
    assert proof["clipped_objects"] == ([[6]] if clipped else [])
    assert proof["delta_e"] >= 7 and proof["square_min"] > 0
    assert len(proof["caption_runs"]) == 1 + int(header)
    assert all(t["text"].encode() not in encode(result) for t in sample[2]["ocr_lines"])


@pytest.mark.parametrize(
    "caption,kind,role",
    [
        ("ADDITIONAL CLAUSES", "legal_clause", "legal_prose"),
        ("ADDITIONAL CLAUSES", "legal_clause", "other_static_box"),
        ("TOTAL CHARGES", "freight_table", "freight_totals"),
        ("PLACE AND DATE OF ISSUE", "execution_box", "issue_place_date"),
    ],
)
def test_complete_single_field(caption, kind, role):
    (row,) = _measure(_painted(caption=caption, kind=kind, role=role))["regions"]
    assert row["fill_style"] == "light_tint"


@pytest.mark.parametrize("legal", [False, True])
def test_legal_prose_chrome_needs_exact_legal_caption_and_context(legal):
    sample = (
        _painted(caption="ADDITIONAL CLAUSES", kind="legal_clause", role="legal_prose")
        if legal
        else _painted()
    )
    sample[1]["regions"][0]["static_chrome_kind"] = "legal_prose"
    (row,) = _measure(_seal(sample))["regions"]
    assert row["mask"] is legal


@pytest.mark.parametrize(
    "damage",
    [
        "sentence",
        "incompatible_role",
        "second_disagrees",
        "unresolved",
        "mixed",
        "unassigned",
        "no_print",
        "detached_pdf",
        "hidden_text",
        "no_glyph_pixels",
        "same_ink",
        "rotated",
        "wrong_mask",
    ],
)
def test_uncorroborated_physical_paint_stays_unlabeled(damage):
    m, p, page, image, vector = sample = _painted()
    r = p["regions"][0]
    s = m["semantic"]["regions"][0]
    obj = vector["objects"][1]
    if damage == "sentence":
        page["ocr_lines"][0]["text"] = obj["text"] = "PLEASE COMPLETE EXPORT REFERENCES"
    elif damage == "incompatible_role":
        r["semantic_role"] = s["first"]["semantic_role"] = "party"
    elif damage == "second_disagrees":
        s.update(
            second=dict(region_kind="brand_header", semantic_role="brand_logo", instance="primary"),
            status="disputed",
        )
    elif damage == "unresolved":
        s.update(unresolved=True, reasons=["duplicate"])
    elif damage == "mixed":
        r["mixed_line_ids"] = [0]
    elif damage == "unassigned":
        page["ocr_lines"].append(dict(page["ocr_lines"][0], native_idx=1))
    elif damage == "no_print":
        vector["objects"].pop()
        vector["counts"]["text"] = 0
    elif damage == "detached_pdf":
        obj["text"] = "DIFFERENT"
    elif damage == "hidden_text":
        obj["render_mode"] = 3
    elif damage == "no_glyph_pixels":
        image[240:263, 120:185] = 235
    elif damage == "same_ink":
        obj["fill_rgba"] = [235, 235, 235, 255]
    elif damage == "rotated":
        obj["ctm"] = [0, 1, -1, 0, 0, 0]
    else:
        r["orientation"] = "rotated_ccw_90"
    (row,) = _measure(_seal(sample))["regions"]
    assert not row["mask"] and row["fill_style"] is None
    assert row["reason"] == "paint_confirmed_class_unresolved"


@pytest.mark.parametrize(
    "damage", ["missing", "order", "duplicate", "unresolved", "overlap", "second_row"]
)
def test_header_demands_ordered_column_row(damage):
    _, p, page, _, _ = sample = _painted(header=True)
    r = p["regions"][0]
    if damage == "missing":
        r["table_column_headers"] = [[0]]
    elif damage == "order":
        r["table_column_headers"].reverse()
    elif damage == "duplicate":
        r["table_column_headers"] = [[0], [1, 0]]
    elif damage == "unresolved":
        r["table_columns_resolved"] = False
    elif damage == "overlap":
        page["ocr_lines"][1]["box_raw"][0] = 180
    else:
        page["ocr_lines"][1]["box_raw"][1::2] = [280, 303]
    (row,) = _measure(_seal(sample))["regions"]
    assert row["reason"] == "paint_confirmed_class_unresolved" and not row["mask"]


@pytest.mark.parametrize(
    "damage", ["transparent", "multicolor", "no_panel", "weak", "stripe", "hole", "hidden", "alpha"]
)
def test_clip_flag_cannot_substitute_for_observed_paint(damage):
    _, _, _, image, vector = sample = _painted()
    obj = vector["objects"][0]
    if damage == "transparent":
        obj["fill_rgba"] = None
    elif damage == "multicolor":
        vector["objects"].append(dict(obj, object_id=[89], fill_rgba=[235, 200, 40, 255]))
    elif damage == "no_panel":
        obj["ctm"][4] = 350
    elif damage == "weak":
        obj["fill_rgba"] = [250, 250, 250, 255]
        image[201:400, 101:300] = 250
    elif damage == "stripe":
        image[270:282, 100:301] = 255
    elif damage == "hole":
        image[270:282, 120:132] = 255
    elif damage == "hidden":
        image[201:400, 101:300] = 255
    else:
        obj["fill_rgba"][3] = 200
    (row,) = _measure(_seal(sample))["regions"]
    assert not row["mask"] and row["reason"] != "paint_confirmed_class_unresolved"


def test_supported_clipped_paint_with_independent_second():
    sample = _painted()
    s = sample[0]["semantic"]["regions"][0]
    s.update(status="matched_proposal", second=dict(s["first"], instance="primary"))
    (row,) = _measure(sample)["regions"]
    assert row["reason"] == "panel_and_two_readings" and row["mask"]


def _noisy(*, paper=False, contrary=False):
    sample = _sample("none", broad=contrary, tint=False)
    img = sample[3]
    part = img if paper else img[206:394, 106:294]
    part[:, ::2] = 253
    part[:, 1::2] = 254
    return _seal(sample)


@pytest.mark.parametrize("paper", [False, True])
def test_strict_spatial_support_survives_small_paper_variation(paper):
    sample = _noisy(paper=paper)
    prior = _read(sample)
    assert not prior["regions"][0]["mask"]
    out = _measure(sample)
    (row,) = out["regions"]
    assert row["reason"] == "near_paper_dominates" and row["fill_style"] == "none"
    assert out["near_paper"]["supported"]
    assert row["proof"]["near_pixels"] == row["proof"]["interior_pixels"]


@pytest.mark.parametrize(
    "damage", ["page", "square", "band", "pdf", "allocation", "too_small", "off_page"]
)
def test_near_paper_vetoes(damage):
    m, p, page, image, _ = sample = _noisy(paper=True, contrary=damage == "pdf")
    if damage == "page":
        image[425:] = 200
    elif damage == "square":
        image[250:262, 200:212] = 235
    elif damage == "band":
        image[250:262, 100:300] = 230
    elif damage == "allocation":
        m["allocation"]["allocation_px"]["R01"] = [100, 200, 300, 400]
    elif damage == "too_small":
        p["regions"][0]["box_norm_canonical"][2] = 0.12
    elif damage == "off_page":
        p["deskew_M_inv"][0][2] = page["deskew_M_inv"][0][2] = -500
    (row,) = _measure(_seal(sample))["regions"]
    assert not row["mask"]


@pytest.mark.parametrize("ref", [[100, 0, 0], [78.5, -1.5, 2.5], [1, 120, -80]])
def test_closed_byte_cube_is_strictly_inside_half_contrast(ref):
    _, low, high = fill._limits(ref)
    ends = zip(low, high, strict=True)
    for light, a, b in product(*ends):
        assert math.dist(ref, [light * 100 / 255, a - 128, b - 128]) < 3.5


@pytest.mark.parametrize("paper", [True, False])
def test_evaluate_once_and_match_direct_lab_crop(paper, monkeypatch):
    m, p, page, image, vector = sample = _noisy(paper=paper)
    prior = _read(sample)
    expected = _measure(sample, prior)
    calls = []
    original = fill.base.analyze

    def measure(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(fill.base, "analyze", measure)
    before, after = fill.evaluate(m, p, page, image, vector=vector)
    assert calls == [True]
    assert before == prior and after == expected
    assert ("near_pixels" in after["near_paper"]) is paper
    assert ("minimum_near_pixels" in after["near_paper"]) is not paper
    _, low, high = fill._limits(p["pixel_audit"]["page_bg_lab"])
    full = fill._within(image, low, high)
    (region,) = after["regions"]
    x, y, u, v = region["proof"]["interior_px"]
    assert np.array_equal(full[y:v, x:u], fill._within(image[y:v, x:u], low, high))


@pytest.mark.parametrize(
    "failed,style", [(True, None), (False, None), (False, "none"), (False, "shaded_header")]
)
def test_prior_outcomes_never_regress(failed, style):
    sample = _sample(style, failed=failed)
    prior = _read(sample)
    assert _measure(sample) == dict(prior, near_paper=None)


@pytest.mark.parametrize("bad", ["prior", "ocr", "vector", "image"])
def test_reject_detached_inputs(bad):
    sample = _painted()
    prior = deepcopy(_read(sample))
    if bad == "prior":
        prior["regions"][0]["mask"] = True
    elif bad == "ocr":
        sample[2]["ocr_lines"][0]["text"] = "SOMETHING ELSE"
    elif bad == "vector":
        sample[-1]["objects"][1]["text"] = "SOMETHING ELSE"
    else:
        sample[3][0, 0] = 0
    with pytest.raises(ValueError, match="Detached"):
        _measure(sample, prior)
