"""Erased canvases can supply no labels, even on a separately visible heading row."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_r38_ml_postflight import _case, _set

from scripts.r38_refine import (
    masks,
    ml_headings,
    ml_postflight_fields,
    ml_projection,
    ml_projection_audit,
    ml_release,
)
from scripts.r38_supervision.store import encode, sha


def _example():
    c = _case()
    c.row.update(route="review", review_call_id=2, annotation_lane="development")
    actors = ["R02", "R03"]
    for d in (c.before, c.data):
        d["region_order"].extend(actors)
        _set(d["conditioning"], "page_role", None)
    c.support["parent_target_sha256"] = sha(encode(c.data))
    groups = [[0], [1, 2], [3], [4]]
    spans = [[10, 20, 25, 30], [35, 15, 44, 31], [60, 19, 66, 33], [85, 20, 94, 29]]
    strokes = [
        dict(
            k=i,
            measured_px=x,
            source=s,
            weight=w,
            band_px=[x - 0.5, x + 0.5],
            span_px=[16, 32],
            directional_support_lower_px=16,
            peak_samples=15,
        )
        for i, x, s, w in ((1, 30.5, "pdf_and_raster", "thin"), (3, 78.5, "paired_raster", None))
    ]
    grant = dict(
        header_id=actors[0],
        body_id=actors[1],
        width_px=100,
        groups=groups,
        spans_px=spans,
        strokes=strokes,
        unit="table_bands_v1",
        banner_id=5,
        cell_review_sha256="b" * 64,
        attribute_sha256="c" * 64,
        source_sha256="d" * 64,
        isolation_sha256="e" * 64,
    )
    c.extra["columns"] = dict(heading=grant)
    c.frame = SimpleNamespace(boxes=dict.fromkeys(c.before["region_order"]))
    track = dict(
        blocked=True,
        measurement_sha256=grant["source_sha256"],
        attribute=dict(groups=deepcopy(groups), region_id="R02", present=True),
        header_candidates=[dict(groups=deepcopy(groups), region_id="R02", resolved=True)],
        body_ids=["R03"],
        region_ids=actors,
        observation_status="supported_groups",
        attribute_conflicts=["defective_anchor"],
        observation_reasons=[],
        diagnostics=[],
        repetitions=[],
        source_warnings=[],
        source_reasons=[],
        header_geometry="single_header",
    )
    c.proof = dict(
        erased=actors,
        erased_tracks=list(masks.TABLES),
        masked_role=True,
        alternate_sha256=None,
        cells=dict(
            reasons=dict(R02=["dependent_role"], R03=["compound", "dependent_role"]),
            disputed_roles=[],
            disputed_kinds=[],
            blockers=[],
            blocked_regions=actors,
            page_objections=[
                "compound_table_anchor",
                "unresolved_core/cargo_canvas",
                "unlocalized_or_core_compound",
            ],
        ),
        tables=dict(
            tracks=dict(cargo=track),
            attribute_sha256="c" * 64,
            blocked_tracks=["cargo"],
            blocked_regions=actors,
        ),
    )
    return c


def _post(c, result):
    return ml_postflight_fields.validate(
        c.row, c.data, c.proof, c.parent, c.support, result, c.trace
    )


def test_positive_prefix_has_no_negative_or_body_transfer():
    c = _example()
    old = encode([c.parent, c.proof, c.trace])
    new = ml_projection.project(c.parent, c.extra)
    ml_projection_audit.check_projection(c.parent, c.extra, new, c.frame)
    count, _ = _post(c, new)
    assert count == ml_release._delta(c.extra, c.diag)
    assert count["isolated_heading_slots"] == 4 and count["new_cargo_starts"] == 3
    a = [s["values"] for s in new["targets"]["tables"]["cargo"]]
    assert [s["used"] for s in a] == [True] * 4 + [None] * 3
    assert [s["x_start"] for s in a] == [0.1, 0.305, None, 0.785, None, None, None]
    assert [s["hdr_left_divider"] for s in a] == ["none", "thin", None, None, None, None, None]
    assert [s["body_left_divider"] for s in a] == [None] * 7
    f = new["divider_present"]["cargo"]
    assert [s["body_left_divider"] for s in f] == [None] * 7
    assert [s["hdr_left_divider"] for s in f] == [False, True, None, True, None, None, None]
    new["targets"]["tables"]["cargo"] = c.before["tables"]["cargo"]
    assert encode(new["targets"]) == encode(c.before)
    assert encode([c.parent, c.proof, c.trace]) == old


@pytest.mark.parametrize(
    "event", ["actor", "body", "weight", "binary", "tail", "used", "control", "x", "supplement"]
)
def test_auditors_reject_broadened_scope(event):
    c = _example()
    new = ml_projection.project(c.parent, c.extra)
    t = new["targets"]
    g = t["tables"]["cargo"]
    bits = new["divider_present"]["cargo"]
    if event == "actor":
        _set(t["regions"][1], "semantic_role", "cargo_header")
    if event == "body":
        _set(g[0], "body_left_divider", "none")
        bits[0]["body_left_divider"] = False
    if event == "weight":
        _set(g[3], "hdr_left_divider", "hairline")
    if event == "binary":
        bits[3]["hdr_left_divider"] = None
    if event == "tail":
        g[4:] = [ml_projection._unused() for _ in range(3)]
    if event == "used":
        _set(g[4], "used", True)
    if event == "control":
        _set(t["conditioning"], "page_role", "cover_bl")
    if event == "x":
        _set(g[2], "x_start", 0.6)
    if event == "supplement":
        c.extra["columns"]["suffix"] = None
    masks.validate(t)
    with pytest.raises(ValueError):
        ml_projection_audit.check_projection(c.parent, c.extra, new, c.frame)
    with pytest.raises(ValueError):
        _post(c, new)


@pytest.mark.parametrize(
    "reason",
    [
        "reassigned",
        "missing",
        "localized",
        "maritime",
        "alternate",
        "wall",
        "unmasked",
        "header",
        "function",
    ],
)
def test_objection_scope(reason):
    c = _example()
    p = c.proof
    assert ml_headings._scope(p)
    if reason == "reassigned":
        p["tables"]["tracks"]["cargo"]["attribute_conflicts"].append("reassigned_table_anchor")
    if reason == "missing":
        p["cells"]["page_objections"].append("attribute_missing_regions")
    if reason == "localized":
        p["cells"]["localized_objections"] = ["instance_fragment"]
    if reason in ("maritime", "function"):
        p[reason] = {}
    if reason == "alternate":
        p["alternate_sha256"] = "f" * 64
    if reason == "wall":
        p["wall"] = dict(resolved=True)
    if reason == "unmasked":
        p["masked_role"] = False
    if reason == "header":
        p["tables"]["tracks"]["cargo"]["header_geometry"] = "multiple_headers"
    assert not ml_headings._scope(p)


def test_interior_independent_of_body_and_clipped_support():
    gray = np.full((100, 1000), 255, np.uint8)
    gray[:, 500] = 0
    scan = SimpleNamespace(gray=gray, rules=([], []))
    u = dict(
        k=2,
        x_start=0.5005,
        basis="stroke_center",
        segments=dict(
            header=dict(
                status="paired_raster", weight=None, band=dict(band_px=[500, 501], paths=[])
            )
        ),
    )
    raw = dict(
        measured_px=500.5,
        status="observed",
        width_px=1,
        span_px=[10, 70],
        support_px=60,
        weight="thin",
    )

    def run():
        return ml_headings._stroke(u, raw, (450, 550), [10, 12.5, 990, 52.7], scan)

    s = run()
    assert s["span_px"] == [13, 52] and s["directional_support_lower_px"] == 39
    gray[52:] = 255
    assert run() == s
    gray[13:52, 500] = 255
    assert run() is None
    gray[:, 500] = 0
    raw["support_px"] = 25
    assert run() is None
    raw["support_px"] = 60
    u["x_start"] = 0.5004
    assert run() is None
    u["x_start"] = 0.5005
    u["basis"] = "open_text_anchor"
    assert run() is None


def _proposal(c):
    w = c.extra["columns"]["heading"]
    groups = w["groups"]
    h = dict(
        id="R02",
        semantic_role="cargo_header",
        region_kind="cargo_header",
        table_columns_resolved=True,
        table_column_headers=deepcopy(groups),
        static_line_ids=list(range(6)),
        ownership_confidence_mask={str(i): "proposed" for i in range(6)},
        mixed_line_ids=[],
        clerk_line_ids=[],
        unresolved_line_ids=[],
    )
    b = dict(id="R03", semantic_role="cargo_canvas", region_kind="cargo_canvas")
    readings = []
    for r in (h, b):
        base = dict(semantic_role=r["semantic_role"], region_kind=r["region_kind"])
        readings.append(
            dict(
                region_id=r["id"],
                first=base,
                second=dict(base, instance="primary", peer=None),
                fields=dict.fromkeys(base, "matched_proposal"),
            )
        )
    owners = [
        dict(native_idx=i, region_id="R02" if i < 6 else "R03", layout_supported=True)
        for i in range(7)
    ]
    m = dict(
        targeted=None,
        allocation=dict(allocation_px={}),
        semantic=dict(
            regions=readings,
            spans=[
                dict(native_idx=i, first=a, second=a.copy(), placement_status="matched_proposal")
                for i, a in enumerate(owners)
            ],
        ),
    )
    slots = [
        dict(
            k=i,
            x_start=None,
            native_ids=deepcopy(g),
            used=True,
            hdr_left_divider=None,
            body_left_divider=None,
        )
        for i, g in enumerate(groups)
    ]
    source = dict(
        header_id="R02", body_id="R03", status="supported_groups", reasons=[], slots=slots
    )
    o = dict(
        screen=dict(boxes=dict(R02=[0, 0.1, 1, 0.2], R03=[0, 0.2, 1, 0.9])),
        local=dict(columns=dict(tables=dict(cargo=source)), owners=dict(spans=owners)),
    )
    p = dict(
        regions=[h, b],
        cargo_columns=deepcopy(slots),
        pixel_audit=dict(internal_header_rules={}),
        diagnostics=dict(conflicting_native_ids=[]),
    )
    d = dict(
        regions=[
            dict(
                id="R02",
                basis="fixed",
                static_chrome_kind="cargo_col_hdrs",
                line_ids=list(range(6)),
            ),
            dict(id="R03", basis="compound", line_ids=[6]),
        ],
        tables=dict(
            cargo=dict(
                present=True,
                headings=True,
                groups=deepcopy(groups),
                region_id="R02",
                line_ids=[0, 1, 2, 3, 4, 6],
            ),
            container=dict(present=False, groups=[], region_id=None, line_ids=[0]),
        ),
    )
    return p, m, o, d


@pytest.mark.parametrize(
    "event",
    [
        "unsure",
        "group",
        "uncited",
        "line",
        "heading",
        "foreign",
        "injured",
        "seam",
        "other",
        "erased",
        "mixed",
        "peer",
        "moved",
        "kind",
        "absent",
    ],
)
def test_claim_requires_isolated_matched_native_group(event):
    c = _example()
    p, m, o, d = _proposal(c)
    ind = {}

    def test():
        return ml_headings._candidate(p, m, o, c.proof, d, c.before, ind)

    # Negative table citations provide context. A positive claim to that
    # same native print is a veto, as is any change to the grouped order.
    assert test()[2] == set(range(5))
    if event == "group":
        d["tables"]["cargo"]["groups"].reverse()
    if event == "uncited":
        d["regions"][0]["line_ids"].pop()
    if event == "line":
        d["regions"][1]["line_ids"].append(0)
    if event == "heading":
        d["regions"][0]["basis"] = "compound"
    if event == "foreign":
        d["tables"]["container"]["present"] = True
    if event == "injured":
        m["semantic"]["spans"][0]["second"]["region_id"] = "R03"
    if event == "seam":
        o["screen"]["boxes"]["R03"][1] += 0.00001
    if event == "other":
        ind["R03"] = {}
    if event == "erased":
        c.proof["cells"]["reasons"]["R02"].append("compound")
    if event == "mixed":
        p["regions"][0]["mixed_line_ids"] = [1]
    if event == "peer":
        m["semantic"]["regions"][1]["second"]["peer"] = "R02"
    if event == "moved":
        m["allocation"]["allocation_px"]["R02"] = [0, 1, 10, 2]
    if event == "kind":
        c.proof["cells"]["disputed_kinds"].append("R02")
    if event == "absent":
        d["tables"]["cargo"]["present"] = False
    if event == "unsure":
        d["tables"]["cargo"]["headings"] = None
    assert test() is None


@pytest.mark.parametrize(
    "event", ["live", "headers", "changed", "lost", "witness", "frag", "alt", "lane"]
)
def test_postflight_requires_exact_local_bindings(event):
    c = _example()
    result = ml_projection.project(c.parent, c.extra)
    track = c.proof["tables"]["tracks"]["cargo"]
    if event == "live":
        c.proof["erased"].remove("R02")
    if event == "headers":
        track["header_candidates"][0]["groups"][1].reverse()
    if event == "changed":
        track["measurement_sha256"] = "f" * 64
    if event == "lost":
        c.proof["masked_role"] = False
    if event == "witness":
        c.proof["tables"]["attribute_sha256"] = "f" * 64
    if event == "frag":
        c.proof["cells"]["reasons"]["R02"].append("fragment")
    if event == "alt":
        c.proof["maritime"] = {}
    if event == "lane":
        c.row["annotation_lane"] = "sparse_review"
    with pytest.raises(ValueError):
        _post(c, result)
