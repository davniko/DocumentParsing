"""Private-data-free A3/A5 tests using the actual directional and dark-band pipelines."""

import json
from copy import deepcopy

import numpy as np
import pytest
from test_r38_pixels import paper, region
from test_r38_rule_audit import _case, _sign

from scripts.r38_refine import rule_audit, verified_columns, verified_rules
from scripts.r38_refine.verified_columns_physical import _paper
from scripts.r38_supervision import controls, pixels
from scripts.r38_supervision.store import encode, sha


def _scene(name="cargo", *, mode="open", lane="development"):
    page, p, _, vector, _ = _case(disposition=lane)
    image = paper()
    page.update(n_pages=2, raster_renderer="test", raster_pdf_rotation=0, effective_dpi=None)
    page["ocr_lines"] = []
    for i, (left, t, r, b) in enumerate(
        [(140, 110, 220, 130), (510, 110, 610, 130), (155, 132, 215, 146)]
    ):
        rect = [left, t, r, b]
        xy = [[left, t], [r, t], [r, b], [left, b]]
        page["ocr_lines"].append(
            dict(
                native_idx=i,
                detection_index=i,
                text="Label",
                conf=1.0,
                box_raw=rect,
                box_deskewed=rect,
                polygon_raw=xy,
                raw_box_corners_deskewed=xy,
            )
        )
        if mode != "blank":
            image[t + 3 : b - 3, left + 4 : r - 4 : 5] = 0
    legal = mode == "legal"
    if legal:
        page["page_index"] = p["page_index"] = 1
    head, body = pixels._TABLES[name]
    top = region(
        "R01",
        [100, 100, 900, 170 if body else 650],
        [0, 1, 2],
        role="legal_col_1" if legal else head,
    )
    top.update(
        orientation="horizontal",
        region_kind="cargo_header" if body else "freight_table",
        table_column_headers=[] if legal else [[0, 2], [1]],
        static_chrome_kind="cargo_col_hdrs" if body else "freight_col_hdrs",
    )
    if legal:
        top.update(region_kind="legal_clause", static_chrome_kind="legal_prose")
    regs = [top]
    if body and not legal:
        band = region("R02", [490 if mode == "narrow" else 100, 170, 900, 650], role=body)
        band.update(orientation="horizontal", region_kind="cargo_canvas")
        regs.append(band)
    path = vector["objects"][0]
    vector["objects"] = []
    if mode in ("tick", "rule", "raster", "path_only", "internal", "short_inside"):
        x = 185 if mode in {"internal", "short_inside"} else 360
        y = 168 if mode == "tick" else 650
        if mode == "short_inside":
            y = 146
            image[100:147, 175:195] = 255
        if mode != "path_only":
            image[100:y, x] = 0
        if mode != "raster":
            path["segments"] = [["M", x + 0.5, 100, False], ["L", x + 0.5, y, False]]
            vector["objects"] = [path]
    if mode == "specks":
        image[[240, 340, 500], 303] = 0
    if mode == "internal":
        top["table_column_headers"] = [[0], [1]]
    data = pixels.measure_page(image, page, regs, vectors=vector, wired=[])
    bindings = dict(sha256=page["source_sha256"], page_index=page["source_page_index"])
    p.update(
        data,
        primitive_sha256=sha(encode(vector)),
        has_freight_table=name == "freight",
        page_role="legal_terms" if legal else "cover_bl",
        masks={},
        native_ref=dict(bindings, record_sha256=controls._raw_hash(page)),
    )
    for table in pixels._TABLES:
        label = table + "_columns"
        groups = p[label]
        p["masks"][label] = (
            ["unresolved"] * 7
            if groups is None
            else ["proposed"] * len(groups) + ["unused"] * (7 - len(groups))
        )
    _sign(p)
    digest = p["proposal_sha256"]
    audit = rule_audit.analyze(page, p, image, vector, [])
    ink = dict(
        proposal_sha256=digest,
        training_approved=False,
        deskewed_bgr_sha256=audit["deskewed_bgr_sha256"],
    )
    alloc = dict(
        proposal_sha256=digest,
        training_approved=False,
        ink_sha256=sha(encode(ink)),
        changes=[],
        allocation_px={},
        physical_strokes_changed=False,
        writable_area_claimed=False,
        scope="conditional_allocation_only",
        after=dict(substantial_overlap_pairs=[], polygon_center_outside=[]),
    )
    owner = dict(region_id="R01", kind="fixed")
    sem = dict(
        training_approved=False,
        reuse_approved=False,
        refs=dict(
            bindings, native_record_sha256=p["native_ref"]["record_sha256"], proposal_sha256=digest
        ),
        page_role=dict(first=p["page_role"], second=p["page_role"]),
        regions=[],
        spans=[dict(native_idx=i, start=0, end=5, first=owner, second=owner) for i in range(3)],
    )
    owners = dict(
        training_approved=False,
        reuse_approved=False,
        captions=[],
        spans=[
            dict(owner, native_idx=i, start=0, end=5, semantic_index=i, layout_supported=True)
            for i in range(3)
        ],
    )
    for r in regs:
        first = {k: r[k] for k in ("orientation", "region_kind", "semantic_role")}
        sem["regions"].append(
            dict(region_id=r["id"], first=first, second=dict(first, instance="primary", peer=None))
        )
        owners["captions"].append(
            dict(
                region_id=r["id"],
                orientation="horizontal",
                stationery_line_ids=r["static_line_ids"],
            )
        )
    row = dict(
        bindings,
        proposal_sha256=digest,
        training_approved=False,
        rules=audit,
        allocation=alloc,
        ink=ink,
        semantic=sem,
        targeted=None,
        annotation_lane=verified_rules._LANES[lane],
        stage_status=p["stage_status"],
        logical_index=page["page_index"],
        pdf_id=p["pdf_id"],
    )
    old = verified_rules.analyze(row, p, page)
    return (row, p, page, old, owners), dict(image=image, vector=vector)


@pytest.mark.parametrize(
    "name,lane",
    [("cargo", "development"), ("container", "boundary_review"), ("freight", "sparse_review")],
)
def test_open_and_structural_starts_keep_tail_masked(name, lane):
    args, extra = _scene(name, lane=lane)
    assert verified_columns.needs_assets(*args[:2])
    original = encode([*args, extra["vector"]])
    image = extra["image"].copy()
    out = verified_columns.analyze(*args, **extra)
    assert json.loads(encode(out)) == out
    assert encode([*args, extra["vector"]]) == original and np.array_equal(image, extra["image"])
    assert out["training_approved"] is out["reuse_approved"] is False
    assert all(type(x) is int for x in out["counts"].values())
    t = out["tables"][name]
    assert t["status"] == "supported_groups"
    a, b, *tail = t["slots"]
    assert a["native_ids"] == [0, 2] and a["x_start"] == 0.14 and not a["crop_confirmed"]
    assert a["basis"] == "first_text_anchor" and b["basis"] == "open_text_anchor"
    assert b["hdr_left_divider"] == b["body_left_divider"] == "none"
    assert b["x_start"] == 0.51 and all(b["masks"].values())
    assert len(tail) == 5 and all(not any(s["masks"].values()) for s in tail)
    assert all(u["status"] == "proposed_empty" for k, u in out["tables"].items() if k != name)


@pytest.mark.parametrize(
    "mode,hdr,body", [("tick", "thin", "none"), ("rule", "thin", "thin"), ("raster", None, None)]
)
def test_local_profile_recovers_true_divider_with_or_without_declared_width(mode, hdr, body):
    args, extra = _scene(mode=mode)
    slot = verified_columns.analyze(*args, **extra)["tables"]["cargo"]["slots"][1]
    assert not args[3]["tables"]["cargo"]["tracks"][1]["x_start_mask"]
    assert slot["basis"] == "stroke_center" and slot["x_start"] == 0.3605
    assert slot["hdr_left_divider"] == hdr and slot["body_left_divider"] == body
    assert slot["segments"]["header"]["band"]["center_px"] == 360.5


@pytest.mark.parametrize("mode", ["specks", "path_only"])
def test_scattered_marks_and_possible_hidden_paths_veto_negative(mode):
    args, extra = _scene(mode=mode)
    b = verified_columns.analyze(*args, **extra)["tables"]["cargo"]["slots"][1]
    assert b["x_start"] is b["body_left_divider"] is None
    assert b["segments"]["body"]["status"] == "uncertain_gap"
    assert bool(b["segments"]["body"]["possible_paths"]) == (mode == "path_only")


def test_a_three_pixel_window_bounds_disconnected_nonwhite_support():
    a = paper()[:100, :200].copy()
    a[5, 3] = 254
    assert _paper(a)["clear"]
    a[12, 5] = 254
    assert not _paper(a)["clear"] and _paper(a)["nonwhite_extent_px"] == 8


def test_internal_and_blank_groups_are_not_open():
    for mode, reason in (("internal", "internal_header_rules"), ("blank", "uniform_header_patch")):
        args, extra = _scene(mode=mode)
        result = verified_columns.analyze(*args, **extra)["tables"]["cargo"]
        assert reason in result["reasons"]
        assert all(not any(s["masks"].values()) for s in result["slots"])


def test_absence_only_if_supported_by_legal_page_print_and_readings():
    args, _ = _scene(mode="legal")
    assert not verified_columns.needs_assets(*args[:2])
    out = verified_columns.analyze(*args)
    assert out["counts"]["unused"] == 21
    for t in out["tables"].values():
        assert t["status"] == "supported_empty"
        assert all(
            s["used"] is False and s["masks"]["used"] and not s["masks"]["x_start"]
            for s in t["slots"]
        )
    args[0]["semantic"]["page_role"]["second"] = "hybrid_rider"
    assert verified_columns.analyze(*args)["counts"]["masked"] == 21


@pytest.mark.parametrize(
    "alter",
    [
        "native",
        "proposal",
        "raster",
        "vector",
        "permitted",
        "column",
        "owners",
        "assets",
        "missing",
        "suffix",
    ],
)
def test_detachment(alter):
    args, extra = _scene()
    _, p, page, rules, owners = args
    if alter == "native":
        page["ocr_lines"][0]["text"] = "Entry"
    if alter == "proposal":
        p["cargo_columns"][0]["x_start"] = 0.4
    if alter == "raster":
        extra["image"][0, 0] = 0
    if alter == "vector":
        extra["vector"]["objects"] = [{}]
    if alter == "permitted":
        p["split_binding"]["training_approved"] = True
    if alter == "column":
        rules["tables"]["cargo"]["tracks"][1]["x_start_mask"] = True
    if alter == "owners":
        owners["spans"][0]["semantic_index"] = 1
    if alter == "assets":
        extra.pop("image")
    if alter == "missing":
        extra.clear()
    if alter == "suffix":
        owners["spans"][0]["end"] = 4
    with pytest.raises(ValueError):
        verified_columns.analyze(*args, **extra)


def test_role_owner_and_disputed_ordinal_each_block_the_track():
    args, extra = _scene()
    for change in ("role", "owner", "focus", "absent"):
        case = deepcopy(args)
        row = case[0]
        if change == "role":
            row["semantic"]["regions"][0]["second"]["instance"] = "compound"
        if change == "owner":
            case[4]["spans"][1]["layout_supported"] = False
        if change == "absent":
            for r in row["semantic"]["regions"]:
                r["second"] = None
        if change == "focus":
            row["targeted"] = dict(
                regions=[],
                headers=[dict(first=dict(region_id="R01"), focus=None, status="renumbered")],
            )
        t = verified_columns.analyze(*case, **extra)["tables"]["cargo"]
        assert t["status"] == "disputed_groups" and all(s["used"] is None for s in t["slots"])


def test_clipped_body_scope_does_not_inherit_the_header():
    args, extra = _scene(mode="narrow")
    t = verified_columns.analyze(*args, **extra)["tables"]["cargo"]
    b = t["slots"][1]
    assert b["hdr_left_divider"] == "none"
    assert b["body_left_divider"] is b["x_start"] is None
    assert b["segments"]["body"]["status"] == "outside_body"


def test_short_declared_dark_stroke_in_group_vetoes_apparent_columns():
    args, extra = _scene(mode="short_inside")
    assert not args[1]["pixel_audit"]["internal_header_rules"]
    t = verified_columns.analyze(*args, **extra)["tables"]["cargo"]
    assert t["status"] == "disputed_groups" and "internal_pdf_band" in t["reasons"]
    assert t["internal_bands"][0]["k"] == 0


def test_explicit_crop_confirmation_is_group_local():
    args, extra = _scene()
    row = args[0]
    row["targeted"] = dict(
        regions=[],
        spans=[dict(native_idx=1)],
        headers=[
            dict(
                span_index=0,
                first=dict(region_id="R01", column=1),
                focus=dict(region_id="R01", column=1),
                candidate=1,
                status="compatible",
            )
        ],
    )
    t = verified_columns.analyze(*args, **extra)["tables"]["cargo"]
    assert not t["slots"][0]["crop_confirmed"] and t["slots"][1]["crop_confirmed"]


def test_reader_failure_masks_all_three_tracks():
    args, _ = _scene()
    row, p, page, _, owners = args
    p.update(stage_status="reader_failed", reader_errors=["failed"], regions=None, pixel_audit=None)
    for name in pixels._TABLES:
        p[name + "_columns"] = None
        p["masks"][name + "_columns"] = ["unresolved"] * 7
    _sign(p)
    row.update(
        stage_status="reader_failed",
        proposal_sha256=p["proposal_sha256"],
        allocation=None,
        ink=None,
        semantic=None,
    )
    row["rules"].update(proposal_sha256=p["proposal_sha256"], regions=None)
    owners.update(spans=None, captions=None)
    rules = verified_rules.analyze(row, p, page)
    out = verified_columns.analyze(row, p, page, rules, owners)
    assert out["counts"]["masked"] == 21
    assert all(t["status"] == "reader_failed" for t in out["tables"].values())
