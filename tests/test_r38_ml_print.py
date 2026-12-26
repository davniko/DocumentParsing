"""Private ML overlays on exact horizontal entry and paired margin observations."""

from collections import Counter
from copy import deepcopy

import pytest
from test_r38_allocation_entry import _scene
from test_r38_allocation_rotation import _sample
from test_r38_ml_font import _case
from test_r38_ml_projection_audit import _set, _sidebar

from scripts.r38_refine import (
    allocation_entry,
    allocation_rotation,
    cardinality,
    masks,
    ml_print,
    verified_rules,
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
from scripts.r38_supervision import frames
from scripts.r38_supervision.store import encode, sha


def _entry(tmp_path, *, raster=False, hide=False):
    args, frame, _ = _scene()
    p, m, o, row, data, _, review, page = args
    (base, measurement, _, meta, _, _, _, native), kw = _case(
        tmp_path, prior=True, raster=raster, hide=hide
    )
    # The first OCR polygon starts just outside the nominated window.
    # Only the actual PDF print decides if this cell can be isolated.
    p.update(base)
    page.update(native)
    row.update(meta, attribute_call_id=15)
    for x in (m, o):
        x.update({f: row[f] for f in ("sha256", "page_index", "proposal_sha256")})
    review["binding"] = dict(p["native_ref"], proposal_sha256=p["proposal_sha256"])
    for q in (p, page):
        q.update(
            width_raw=220,
            height_raw=120,
            deskew_wh=[220, 120],
            deskew_applied=False,
            deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        )
    line = page["ocr_lines"][0]
    page["ocr_lines"] = [line]
    line["box_deskewed"] = line["box_raw"]
    for s in (m["semantic"]["spans"][0], o["local"]["owners"]["spans"][0]):
        s["end"] = len(line["text"])
    observed = measurement["typography"]["lines"][0]
    observed.update(id="R01", pdf_direction="horizontal", polygon_box_px=line["box_raw"])
    m["typography"] = dict(pdf_source="pdf", lines=[observed])
    sel = kw["selected"]
    m["rules"]["deskewed_bgr_sha256"] = sha(memoryview(frames.image(sel)))
    box = [9 / 220, 8 / 120, 0.95, 0.9]
    p["regions"][0]["box_norm_canonical"] = frame.boxes["R01"] = box
    return args, dict(
        frame=frame,
        merged=data,
        boxes={},
        independent={},
        entry={},
        rotation={},
        image=None,
        vector=lambda: kw["vector"],
        selected=sel,
    )


def test_padded_entry_pdf_suppression_isolated(tmp_path):
    args, kw = _entry(tmp_path)
    assert ml_print in project.modules()
    assert not allocation_entry.needs_image(*args, frame=kw["frame"])
    before = deepcopy(args)
    out, rot = ml_print.supplement(*args, **kw)
    assert out.keys() == {"R01"} and not rot
    ev = out["R01"]["evidence"]
    assert ev["object_indices"] == [[0]] and ev["changed_pixels"] > 0
    assert ev["unexplained_ink_pixels"] == 0 and b"ALPHA" not in encode(out)
    assert args == before and not kw["entry"]
    kw.update(entry=out, vector=lambda: pytest.fail("unnecessary vector"))
    assert ml_print.supplement(*args, **kw) == (out, {})


@pytest.mark.parametrize(
    "event",
    [
        "unknown",
        "caveat",
        "paint",
        "hidden",
        "inactive",
        "counter",
        "caption",
        "edits",
        "foreign",
        "peer",
        "masked",
        "compound",
    ],
)
def test_clear_ink_alone_is_insufficient(tmp_path, event):
    args, kw = _entry(tmp_path, raster=event == "paint", hide=event == "hidden")
    p, m, _o, _row, data, _, review, page = args
    if event == "unknown":
        m["typography"]["lines"][0]["pdf_status"] = "no_candidates"
    if event == "caveat":
        m["variation"]["flags"] = [dict(native_idx=0)]
    if event == "inactive":
        kw["frame"].boxes["R01"][:] = [9 / 220, 8 / 120, 0.40, 0.90]
    if event == "counter":
        m["variation"]["evidence"] = [dict(native_idx=0, counters=[1])]
    if event == "caption":
        _set(data["regions"][0], "static_chrome_kind", "caption_only")
    if event == "edits":
        p["deskew_applied"] = True
    if event == "foreign":
        page["ocr_lines"].append(dict(text="", native_idx=1, box_raw=[18, 9, 21, 12]))
    if event == "peer":
        kw["frame"].boxes["R02"] = [0.1, 0.1, 0.2, 0.2]
        rects = {"R02": {(22, 12, 44, 24)}, "R01": {(9, 8, 209, 108)}}
        assert not list(
            ml_print._entry_plans(args, kw["frame"], {"R01": data["regions"][0]}, {}, rects)
        )
        return
    if event == "masked":
        kw["merged"] = deepcopy(data)
        _set(kw["merged"]["regions"][0], "semantic_role", None)
    if event == "compound":
        review["decisions"]["regions"][0]["basis"] = "compound"
    assert ml_print.supplement(*args, **kw) == ({}, {})


@pytest.mark.parametrize("event", ["vector", "run", "bitmap", "attribute"])
def test_bound_entry_rejects_detachment(tmp_path, event):
    args, kw = _entry(tmp_path)
    p, m, _, row, _, _, _, _ = args
    if event == "vector":
        p["primitive_sha256"] = "f" * 64
    if event == "run":
        m["typography"]["lines"][0]["runs"][0]["object_index"] = 1
    if event == "bitmap":
        m["rules"]["deskewed_bgr_sha256"] = "0" * 64
    if event == "attribute":
        row["attribute_call_id"] += 1
    with pytest.raises(ValueError):
        ml_print.supplement(*args, **kw)


def _wall():
    args, frame, _ = _scene()
    p, m, o, _, data, _, _, page = args
    page["deskew_wh"] = [500, 1000]
    n = page["deskew_wh"][1]
    center = 900.5
    p["regions"][0]["box_norm_canonical"][3] = frame.boxes["R01"][3] = center / n
    _set(data["regions"][0], masks.XY[3], center / n)
    band = dict(
        band_px=[899, 900],
        center_px=899.5,
        query_px=center,
        status="dark_band",
        pdf_status="corroborated",
        span_px=[40, 400],
        peak_samples=360,
        paths=[
            dict(
                center_px=900,
                weight="hairline",
                width_pt=0.0,
                width_px=None,
                witnesses=[dict(object_id=[1], span_px=[40, 400])],
            )
        ],
    )
    detail = dict(
        canonical_px=center,
        measured_px=center,
        weight="hairline",
        support_px=360,
        span_px=[40, 400],
        width_px=1,
        status="observed",
        corroborated_pt=0.0,
        vector_matches=[
            dict(clipped=False, dashed=False, object_id=[1], width_pt=0.0, offset_px=-0.5)
        ],
    )
    proof = dict(
        source="proposal/regions/0/edge_details/bottom", band="row/rules/regions/0/edges/bottom"
    )
    evidence = verified_rules._positive(band, proof, n, center, detail)
    assert evidence["status"] == "pdf_and_raster"
    p["regions"][0]["edge_details"] = dict(bottom=detail)
    o["local"]["rules"]["regions"][0]["edges"]["bottom"] = evidence
    m["rules"]["regions"][0]["edges"]["bottom"] = band
    return args, frame, band, evidence


def test_corroborated_one_pixel_abstains_only_for_its_window():
    args, f, _, _ = _wall()
    assert not list(allocation_entry._windows(*args, f))
    assert not allocation_entry.needs_image(*args, frame=f)
    assert not allocation_entry.analyze(*args, frame=f, image=None)


@pytest.mark.parametrize(
    "event",
    ["bad_band", "spread", "centroid", "coordinate", "invalid_index", "detached", "too_far"],
)
def test_outside_band_is_not_an_escape_from_data_validation(event):
    args, f, band, e = _wall()
    if event == "bad_band":
        band["band_px"] = [900, 899]
    if event == "spread":
        e["proof"]["spread_px"] = 0.5
    if event == "centroid":
        band["center_px"] = 899
    if event == "coordinate":
        e["coordinate_norm"] = 0.9
    if event == "invalid_index":
        e["proof"]["vector_match_index"] = 4
    if event == "detached":
        band["query_px"] += 1
    if event == "too_far":
        band.update(center_px=898.5, band_px=[898, 899])
        e["proof"]["spread_px"] = 2
    with pytest.raises(ValueError):
        allocation_entry.needs_image(*args, frame=f)


def _margin(tmp_path, *, uncertain):
    args, kw = _sample(tmp_path)
    p, m, o, row, data, _, _, page = args
    rev = deepcopy(_scene()[0][6])
    rev["binding"] = dict(p["native_ref"], proposal_sha256=p["proposal_sha256"])
    rev["decisions"]["regions"][0].update(
        basis="fixed", static_chrome_kind="rotated_legal", caption_placement="rotated_sidebar"
    )
    row["attribute_call_id"] = rev["call_id"]
    frame = kw["frame"]
    frame.moved = set()
    box = [0.2, 0.5, 0.3, 0.95]
    frame.boxes["R01"] = box
    r = p["regions"][0]
    r.update(
        static_chrome_kind="caption_only",
        box_norm_canonical=box,
        mixed_line_ids=[],
        clerk_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_splits=[],
    )
    length = len(page["ocr_lines"][0]["text"])
    token = dict(region_id="R01", kind="fixed")
    span = dict(
        native_idx=0,
        start=0,
        end=length,
        ownership_status="matched_proposal",
        placement_status="matched_proposal",
        first=dict(token, mask="proposed"),
        second=token,
        proof_indices=[],
        reasons=[],
    )
    m["semantic"]["spans"] = [span]
    m["semantic"]["regions"][0]["second"]["peer"] = None
    m["typography"]["lines"][0]["pdf_status"] = "no_candidates"
    m.update(variation=dict(flags=[], evidence=[]), allocation=dict(allocation_px={}))
    o.update(screen=dict(cardinality=cardinality.analyze(m["semantic"])))
    owners = o["local"]["owners"]
    owner = owners["spans"][0]
    owner.update(
        start=0,
        end=length,
        semantic_index=0,
        basis="reread",
        focus_index=None,
        witnesses=[],
        proof_indices=[],
    )
    if uncertain:
        cap = owners["captions"][0]
        cap.update(
            stationery_line_ids=[],
            n_static_lines_bucket=None,
            masks=dict(n_static_lines_bucket=False),
        )
        cap["reasons"].append("unresolved_ownership")
        owner.update(
            kind="unresolved",
            layout_supported=False,
            reasons=["unreliable_transcription"],
            basis="review",
        )
        m["variation"]["flags"].append(
            dict(native_idx=0, reason="ocr_disagreement_on_identical_ink")
        )
        _set(data["regions"][0], "n_static_lines_bucket", None)
    args = p, m, o, row, data, None, rev, page
    rot = allocation_rotation.analyze(*args, **kw)
    assert rot.keys() == {"R01"}
    return args, dict(
        kw,
        vector=lambda: kw["vector"],
        rotation=rot,
        entry={},
        merged=data,
        boxes={},
        independent={},
    )


@pytest.mark.parametrize("uncertain", [True, False])
def test_actual_ccw_gain_changes_only_placement(tmp_path, uncertain):
    args, kw = _margin(tmp_path, uncertain=uncertain)
    before = deepcopy(kw["rotation"])
    e, r = ml_print.supplement(*args, **kw)
    claim = r["R01"]["evidence"].pop("placement")
    assert claim["value"] == "rotated_sidebar" and claim["transcription_disputed"] is uncertain
    assert (r["R01"]["caption_h_norm"] is None) == uncertain
    assert not e and kw["rotation"] == before == r


@pytest.mark.parametrize(
    "event",
    [
        "unknown",
        "missing",
        "contrary",
        "counter",
        "dynamic",
        "caveat",
        "outside",
        "moved",
        "mixed",
        "proof",
        "erased",
        "unstable",
    ],
)
def test_ccw_axis_does_not_transfer_a_placement(tmp_path, event):
    args, kw = _margin(tmp_path, uncertain=True)
    p, m, o, _row, data, _, rev, _page = args
    r = p["regions"][0]
    if event == "unknown":
        m["semantic"]["spans"][0]["second"]["kind"] = "unresolved"
    if event == "missing":
        rev["decisions"]["missing"] = None
    if event == "contrary":
        r["static_chrome_kind"] = "none"
    if event == "counter":
        m["variation"]["evidence"] = [dict(native_idx=0, counters=[1])]
    if event == "dynamic":
        rev["decisions"]["regions"][0]["basis"] = "dynamic"
    if event == "caveat":
        m["variation"]["flags"][0]["reason"] = "changing_ink"
    if event == "outside":
        kw["boxes"] = {"R01": {"coordinates": {"x1": 0.26}}}
    if event == "moved":
        kw["frame"].moved.add("R01")
    if event == "mixed":
        r["mixed_line_ids"] = [0]
    if event == "proof":
        o["local"]["owners"]["spans"][0]["proof_indices"] = [4]
    if event == "erased":
        kw["merged"] = deepcopy(data)
        _set(kw["merged"]["regions"][0], "region_kind", None)
    if event == "unstable":
        o["local"]["owners"]["spans"][0]["reasons"].append("no_fine_class")
    assert ml_print.supplement(*args, **kw) == ({}, kw["rotation"])


def test_ccw_placement_projection_and_postflight_are_bound():
    parent, extra, expected, frame = _sidebar(None)
    q = dict(
        source="paired_stationery_and_pdf_ink",
        value="rotated_sidebar",
        native_idx=0,
        attribute_call_id=8,
        owner_indices=[1],
        transcription_disputed=True,
    )
    extra["rotation"]["R04"]["evidence"]["placement"] = q
    _set(expected["targets"]["regions"][3], "caption_placement", "rotated_sidebar")
    assert project.project(parent, extra) == expected
    audit.check_projection(parent, extra, expected, frame)
    q["native_idx"] = 1
    with pytest.raises(ValueError, match="sidebar placement"):
        audit.check_projection(parent, extra, expected, frame)
    q["native_idx"] = 0
    delta = {
        ("cell", "R04", "orientation"): "rotated_ccw_90",
        ("cell", "R04", "caption_placement"): "rotated_sidebar",
    }
    diag = dict(box_veto={}, type_veto={}, narrow_overlap=[])
    slots = dict(R04=parent["targets"]["regions"][3]["values"])
    only = dict(extra, entry={}, boxes={})
    count = Counter()
    with pytest.raises(ValueError, match="placement support"):
        post._geometry(dict(attribute_call_id=9), only, diag, slots, delta.copy(), Counter())
    post._geometry(dict(attribute_call_id=8), only, diag, slots, delta, count)
    assert not delta and count["ccw_placement"] == 1


def test_pdf_entry_projection_and_postflight_reject_residual_mask(tmp_path):
    args, kw = _entry(tmp_path)
    entry, _ = ml_print.supplement(*args, **kw)
    rec = entry["R01"]
    row, prior = args[3], args[4]["regions"][0]["values"]
    event = dict(
        entry=entry,
        rotation={},
        independent={},
        independent_types={},
        tint={},
        boxes={},
        borders=dict(absent={}, drawn={}),
    )
    diag = dict(box_veto={}, type_veto={}, narrow_overlap=[])
    changes = {}
    audit._entry(rec, prior, changes)
    assert changes == {"caption_placement": "none", "static_chrome_kind": "none"}
    delta = {("cell", "R01", k): v for k, v in changes.items()}
    cnt = Counter()
    post._geometry(row, event, diag, {"R01": prior}, delta.copy(), cnt)
    assert cnt["entry_only"] == cnt["entry_pdf"] == 1
    rec["evidence"]["unexplained_ink_pixels"] = 1
    with pytest.raises(ValueError, match="PDF intervention"):
        audit._entry(rec, prior, {})
    with pytest.raises(ValueError, match="PDF entry witness"):
        post._geometry(row, event, diag, {"R01": prior}, delta, Counter())
