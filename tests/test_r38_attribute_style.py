"""Private-data-free A5 form checks including actual inverse and PDF detectors."""

import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
from test_r38_page_controls import _case
from test_r38_rule_audit import _case as raw_case
from test_r38_rule_audit import _sign

from scripts.r38_refine import attribute_style as style
from scripts.r38_refine import page_controls, rule_audit, verified_rules
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import encode, sha


def _scene(kind="semi_ruled_horiz", *, length=1000, four_sides=False, paper=True):
    m, p, page, _, _, _, columns = _case("legal", name="cargo")
    for field in ("effective_dpi", "raster_pdf_rotation", "raster_renderer"):
        p[field] = page[field]
    p["native_ref"].update(
        raster_sha256=page["raster_sha256"], logical_index=page["page_index"], pdf_id=page["pdf_id"]
    )
    p.update(stratum="comparison", form_style=kind)
    p["reader_evidence"]["form_style"] = dict(line_ids=[], observation="visual")
    p["review_reasons"] = []
    vector = raw_case()[3]
    vector["role"] = p["role"]
    obj = vector["objects"][0]
    vector["objects"] = []
    boxes = [
        [25, 100, 475, 300.5],
        [525, 100, 975, 300.5],
        [25, 300.5, 975, 500],
        [25, 520, 975, 900],
    ]
    edges = [{"bottom"}, {"bottom"}, {"top"}, set()]
    if kind == "full_ruled":
        boxes = [
            [100.5, 100.5, 500.5, 500.5],
            [500.5, 100.5, 900.5, 500.5],
            [100.5, 500.5, 500.5, 900.5],
            [500.5, 500.5, 900.5, 900.5],
        ]
        edges = [set(style._SIDES) for _ in boxes]
        if not four_sides:
            # Outer third and fourth cells form a single full-width row pair
            # with no mutual divider beneath the first horizontal wall.
            edges[2].remove("right")
            edges[3].remove("left")
    if kind == "borderless_overlay":
        edges = [set() for _ in boxes]
    gray = np.full((1000, 1000), 255, np.uint8)
    if kind == "semi_ruled_horiz":
        gray[300, :length] = 0
        obj["segments"] = [["M", 0, 300.5, False], ["L", length, 300.5, False]]
        vector["objects"].append(obj)
    if kind == "full_ruled":
        gray[[100, 500, 900], :] = 0
        gray[:, [100, 900]] = 0
        gray[: 1000 if four_sides else 500, 500] = 0
    index = Corroboration(page, vector, None)
    regions = []
    openings = []
    empty = []
    tally = Counter()
    for i, box in enumerate(boxes):
        rid = f"R{i + 1:02d}"
        r = dict(
            id=rid,
            box_norm_canonical=[q / 1000 for q in box],
            borders={},
            vlm_borders={},
            edge_details={},
        )
        o = dict(id=rid, edges={})
        for j, s in enumerate(style._SIDES):
            x = box[j]
            a = 1 - j % 2
            span = [int(box[a]) + 5, int(box[a + 2]) - 5]
            seen = s in edges[i]
            if seen:
                e = dict(
                    status="observed",
                    weight="thin",
                    span_px=span,
                    measured_px=x,
                    canonical_px=x,
                    width_px=1,
                    support_px=span[1] - span[0],
                )
                index.compare_rule(j % 2, e)
            else:
                e = dict(status="no_supported_rule", weight="none", span_px=span)
            r["edge_details"][s] = e
            r["borders"][s] = e["weight"]
            r["vlm_borders"][s] = seen
            tally[e["weight"]] += 1
            q = not seen and paper
            o["edges"][s] = dict(
                status="uniform_paper" if q else "unresolved",
                weight="none" if q else None,
                coordinate_mask=q,
                weight_mask=q,
                proof=dict(source=f"proposal/regions/{i}/edge_details/{s}", uniform_bgr=q),
            )
        regions.append(r)
        openings.append(o)
        empty.append(
            dict(
                id=rid,
                edges={s: dict(coordinate_mask=False, weight_mask=False) for s in style._SIDES},
            )
        )
    p["pixel_audit"]["border_weights"] = dict(tally)
    p.update(regions=regions, primitive_sha256=sha(encode(vector)))
    _sign(p)
    digest = p["proposal_sha256"]
    audit = m["rules"]
    audit.update(
        regions=[rule_audit._region(r, gray, rule_audit._declarations(index)[0]) for r in regions],
        proposal_sha256=digest,
        deskewed_bgr_sha256=sha(memoryview(np.repeat(gray[..., None], 3, axis=2))),
        eligible_paths=len(vector["objects"]),
        excluded_paths={},
        detector_counts={},
    )
    m["proposal_sha256"] = columns["proposal_sha256"] = m["ink"]["proposal_sha256"] = m[
        "allocation"
    ]["proposal_sha256"] = digest
    m["ink"]["deskewed_bgr_sha256"] = audit["deskewed_bgr_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    rules = verified_rules.analyze(m, p, page)
    receipt = dict(proposal_sha256=digest, training_approved=False, reuse_approved=False)
    raster = dict(**receipt, deskewed_bgr_sha256=audit["deskewed_bgr_sha256"])
    local = dict(
        rules=rules,
        columns=columns,
        opens=dict(**raster, regions=openings),
        **{k: dict(**raster, regions=deepcopy(empty)) for k in ("ends", "more", "paths")},
    )
    row = dict(
        **receipt,
        sha256=m["sha256"],
        page_index=m["page_index"],
        annotation_lane=m["annotation_lane"],
        local=local,
        alternate=None,
    )
    d = dict(
        form_style=kind,
        form_cells=["R03", "R04"],
        regions=[dict(id=r["id"], basis="fixed") for r in regions],
        missing=[],
        doc_type=None,
        carrier_tier=None,
        carrier_basis=None,
        doc_basis=None,
        doc_ids=[],
        carrier_ids=[],
    )
    args = (p, m, row, d, page)
    _refresh(args)
    return args


def _refresh(args):
    p, m, row, _d, _page = args
    local = row["local"]
    votes, facts = page_controls._physical(m, p, local["rules"], local["opens"])
    source, _ = page_controls._style(
        p, local["rules"], local["columns"], facts, page_controls._mode(votes)
    )
    local["controls"] = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        evidence=dict(form_style=dict(source=source, **facts)),
        controls=dict(form_style=p["form_style"] if source else None),
        masks=dict(form_style=bool(source)),
    )


def test_pdf_and_three_shared_intervals_with_all_vertical_cuts_prove_horizontal_profile():
    args = _scene()
    before = encode(args)
    result = style.analyze(*args)
    assert style in style.modules()
    assert result == json.loads(encode(result)) == style.analyze(*args)
    assert before == encode(args)
    assert result["form_style"] == "semi_ruled_horiz"
    assert result["proof"]["separator"]["opposed"] == ["R01", "R02"]
    assert result["proof"]["uniform_by_axis"][0] == 8
    assert not result["conflicts"] and not result["blocks"]


@pytest.mark.parametrize(
    "event",
    [
        "short",
        "off_topic",
        "unknown",
        "alternate",
        "divider",
        "weak",
        "internal",
        "clip",
        "missing",
        "disputed",
    ],
)
def test_horiz_requires_actual_spanning_separator_and_positive_paper(event):
    args = _scene(length=885 if event == "short" else 1000)
    _p, _m, row, d, _page = args
    local = row["local"]
    if event == "off_topic":
        d["form_cells"] = ["R04"]
    elif event == "unknown":
        d.update(form_style=None, form_cells=[])
    elif event == "alternate":
        row["alternate"] = dict(changes=[{}])
    elif event == "divider":
        local["columns"]["tables"]["cargo"]["slots"][1]["segments"] = dict(
            header=dict(status="paired_raster", weight=None)
        )
    elif event == "weak":
        e = local["opens"]["regions"][2]["edges"]["right"]
        e.update(status="clear_cut", weight=None, weight_mask=False)
        e["proof"]["uniform_bgr"] = False
        _refresh(args)
    elif event == "internal":
        local["columns"]["tables"]["cargo"]["internal_bands"] = [{}]
    elif event == "clip":
        local["columns"]["tables"]["cargo"]["slots"][1]["segments"] = dict(
            header=dict(status="uncertain_gap", weight=None, possible_paths=[[1]])
        )
    elif event == "missing":
        d["missing"] = [dict(box_1000=[20, 200, 40, 400])]
    elif event == "disputed":
        d["regions"][1]["basis"] = "compound"
    out = style.analyze(*args)
    assert out["form_style"] is None and not out["conflicts"] and not out["blocks"]


@pytest.mark.parametrize(
    ("four_sides", "source"),
    [(True, "cited_majority_shared_grid"), (False, "cited_majority_three_sides_and_shared_grid")],
)
def test_full_grid_and_visible_three_sided_cells(four_sides, source):
    out = style.analyze(*_scene("full_ruled", four_sides=four_sides))
    assert out["form_style"] == "full_ruled" and out["proof"]["source"] == source


def test_conflicting_second_read_and_borderless_hard_block():
    args = _scene()
    args[3]["form_style"] = "full_ruled"
    result = style.analyze(*args)
    assert (
        result["form_style"] is None
        and result["conflicts"] == ["form_style"]
        and not result["blocks"]
    )
    args[3]["form_style"] = "borderless_overlay"
    result = style.analyze(*args)
    assert result["blocks"] == ["borderless_conflict"] and result["form_style"] is None


@pytest.mark.parametrize("event", ["alternate", "divider", "internal"])
def test_no_borderless_with_independent_contrary_evidence(event):
    args = _scene("borderless_overlay")
    row = args[2]
    table = row["local"]["columns"]["tables"]["cargo"]
    if event == "alternate":
        row["alternate"] = dict(changes=[{}])
    if event == "divider":
        table["slots"][1]["segments"] = dict(header=dict(status="pdf_and_raster", weight="thin"))
    if event == "internal":
        table["internal_bands"] = [{}]
    result = style.analyze(*args)
    assert result["form_style"] is None and result["blocks"] == ["borderless_conflict"]


@pytest.mark.parametrize(("n", "expected"), [(0, True), (3, True), (4, False)])
def test_all_paper_cuts_need_a_strict_uniform_majority_on_each_axis(n, expected):
    args = _scene("borderless_overlay")
    for r in args[2]["local"]["opens"]["regions"][:n]:
        e = r["edges"]["left"]
        e.update(status="clear_cut", weight_mask=False, weight=None)
        e["proof"]["uniform_bgr"] = False
    _refresh(args)
    assert (style.analyze(*args)["form_style"] == "borderless_overlay") is expected
    assert style.analyze(*_scene("borderless_overlay", paper=False))["form_style"] is None


@pytest.mark.parametrize(
    "cause",
    [
        "scope",
        "raster",
        "native",
        "reordered",
        "citation",
        "stale_rules",
        "stale_controls",
        "white",
    ],
)
def test_detached_inputs_are_rejected(cause):
    args = _scene()
    _p, _m, row, d, page = args
    local = row["local"]
    if cause == "scope":
        page["split"] = "validation"
    elif cause == "raster":
        local["ends"]["deskewed_bgr_sha256"] = "x"
    elif cause == "native":
        page["ocr_lines"][0]["text"] = "Y"
    elif cause == "reordered":
        d["regions"].reverse()
    elif cause == "citation":
        d["form_cells"] = ["R01", "R01"]
    elif cause == "stale_rules":
        local["rules"]["regions"][0]["edges"]["bottom"]["center_px"] = 0
    elif cause == "stale_controls":
        local["controls"]["evidence"]["form_style"]["horizontal"] = []
    elif cause == "white":
        local["opens"]["regions"][0]["edges"]["left"]["proof"]["uniform_bgr"] = False
    with pytest.raises(ValueError):
        style.analyze(*args)
