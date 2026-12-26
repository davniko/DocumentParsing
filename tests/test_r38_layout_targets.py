from copy import deepcopy
from math import inf, nan

import pytest

from scripts.r38_refine import layout_targets as layout
from scripts.r38_refine import masks as mm
from scripts.r38_refine import observations as obs


def empty(spec):
    return mm.token(dict.fromkeys(spec), spec)


def payload():
    conditions = empty(mm.CONDITION)
    conditions["values"]["has_freight_table"] = False
    conditions["mask"]["has_freight_table"] = True
    return dict(
        conditioning=conditions,
        regions=[empty(mm.REGION) for _ in range(52)],
        region_order=["R01"],
        page=empty(mm.PAGE),
        tables={k: [empty(mm.COLUMN) for _ in range(7)] for k in mm.TABLES},
    )


def put(row, **vals):
    row["values"].update(vals)
    row["mask"].update({k: v is not None for k, v in vals.items()})


def test_empty_masks_no_false_negative():
    data = mm.validate(payload())
    assert data["conditioning"]["mask"]["has_freight_table"] is True
    assert len(data["regions"]) == 52 and sum(len(r["values"]) for r in data["regions"]) == 52 * 16
    assert all(not any(r["mask"].values()) for r in data["regions"])
    for col in data["tables"]["cargo"]:
        put(col, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")
    mm.validate(data)
    assert "unresolved_cargo_track" not in layout.gaps(data)
    assert "unsupported_coordinates" in layout.gaps(data)
    assert "open_region_inventory" in layout.gaps(data)


@pytest.mark.parametrize("count", [mm.REGION_COUNT - 1, mm.REGION_COUNT])
def test_filling_the_last_slot_does_not_prove_a_closed_inventory(count):
    data = payload()
    put(data["conditioning"], page_role="legal_terms", form_style="borderless_overlay")
    data["region_order"] = [f"R{i + 1:02d}" for i in range(count)]
    for i, slot in enumerate(data["regions"][:count]):
        put(
            slot,
            semantic_role="legal_col_1",
            region_kind="legal_clause",
            x1=0,
            x2=1,
            y1=i / count,
            y2=(i + 1) / count,
            **{"border_" + side: "none" for side in mm.SIDES},
        )
    for col in data["tables"]["cargo"]:
        put(col, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")
    assert layout.gaps(mm.validate(data)) == ["open_region_inventory"]


@pytest.mark.parametrize(
    "change", ["none", "alarm", "binding", "columns", "permission", "residual", "rejected"]
)
def test_header_counterfactual_cannot_clear_other_blockers(change):
    p = dict(
        proposal_sha256="q",
        primitive_sha256="v",
        cargo_columns=None,
        pixel_audit=dict(internal_header_rules={"cargo": [1, 2]}),
    )
    row = dict(
        sha256="s",
        page_index=1,
        proposal_sha256="q",
        local=dict(columns=dict(tables=dict(cargo=dict(reasons=["internal_header_rules"])))),
    )
    proof = dict(original_alarms=[1, 2], without_wall=[])
    w = dict(
        sha256="s",
        page_index=1,
        proposal_sha256="q",
        primitive_sha256="v",
        verified=True,
        training_approved=False,
        reuse_approved=False,
        proof=proof,
        reasons=[],
    )
    issues = {"cargo_structure_unresolved", "mis_staged_page"}
    warnings = set()
    if change == "alarm":
        proof["original_alarms"] = [1]
    if change == "binding":
        w["page_index"] = 2
    if change == "columns":
        p["cargo_columns"] = []
    if change == "permission":
        w["reuse_approved"] = True
    if change == "residual":
        proof["without_wall"] = [1]
    if change == "rejected":
        w.update(verified=False, proof=None, reasons=["missing_native_paint"])
    if change not in ("none", "rejected"):
        with pytest.raises(ValueError):
            layout.resolve_alarm(p, row, w, issues, warnings)
    else:
        layout.resolve_alarm(p, row, w, issues, warnings)
    assert ("cargo_structure_unresolved" in issues) is (change != "none")
    assert bool(warnings) is (change == "none")
    assert "mis_staged_page" in issues


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(corridor="EG"),
        lambda d: d["regions"].pop(),
        lambda d: d["region_order"].append("R01"),
        lambda d: d["tables"]["cargo"].pop(),
        lambda d: d["tables"].pop("cargo"),
        lambda d: d["regions"][1]["mask"].update(x1=True),
        lambda d: d["regions"][0]["mask"].update(y1=0),
        lambda d: put(d["regions"][1], x1=0.0),
        lambda d: put(d["regions"][0], semantic_role="[EMPTY]"),
        lambda d: put(d["regions"][0], orientation="rotated_cw_90"),
        lambda d: put(d["regions"][0], border_top="none"),
        lambda d: put(d["regions"][0], caption_h_norm=0),
        lambda d: put(d["regions"][0], n_static_lines_bucket="0"),
        lambda d: put(d["regions"][0], caption_h_norm=0.2, n_static_lines_bucket="3_5"),
        lambda d: put(
            d["regions"][0], caption_h_norm=0.2, n_static_lines_bucket="0", orientation="horizontal"
        ),
        lambda d: put(d["regions"][0], x1=0.3, x2=0.3),
        lambda d: put(d["regions"][0], x2=-0.001),
        lambda d: put(d["conditioning"], has_freight_table=1),
        lambda d: put(d["page"], aspect_ratio=nan),
        lambda d: put(d["page"], aspect_ratio=inf),
        lambda d: put(d["page"], aspect_ratio=0),
        lambda d: put(d["page"], base_font_family="Verdana"),
        lambda d: put(d["page"], margin_top=0.8, margin_bottom=0.3),
        lambda d: put(d["tables"]["freight"][0], used=True, hdr_left_divider="thin"),
        lambda d: put(d["tables"]["cargo"][0], body_left_divider="[UNUSED]"),
        lambda d: put(
            d["tables"]["cargo"][6],
            body_left_divider="[UNUSED]",
            hdr_left_divider="[UNUSED]",
            x_start=0,
        ),
        lambda d: put(
            d["tables"]["cargo"][1], body_left_divider="[UNUSED]", hdr_left_divider="[UNUSED]"
        ),
        lambda d: [put(q, used=True, x_start=0.3) for q in d["tables"]["cargo"][:2]],
    ],
)
def test_bad_structure_or_masks(change):
    d = payload()
    change(d)
    with pytest.raises(ValueError):
        mm.validate(d)


def test_table_partial_unknown_and_empty():
    slots = [
        dict(
            k=i,
            used=None,
            x_start=None,
            hdr_left_divider=None,
            body_left_divider=None,
            masks=dict.fromkeys(mm.COLUMN, False),
        )
        for i in range(7)
    ]
    assert not any(mm.table(dict(slots=slots, status="proposed_empty"))[0]["mask"].values())
    for slot in slots:
        slot["used"] = False
        slot["masks"]["used"] = True
    with pytest.raises(ValueError):
        mm.table(dict(slots=slots, status="proposed_empty"))
    cells = mm.table(dict(slots=slots, status="supported_empty"))
    assert all(
        r["values"]["used"] is False
        and r["mask"]["used"] is True
        and not r["mask"]["x_start"]
        and r["values"]["body_left_divider"] == "[UNUSED]"
        for r in cells
    )
    slots[0]["masks"]["used"] = False
    with pytest.raises(ValueError):
        mm.table(dict(slots=slots, status="supported_empty"))


def evidence(x=None, w=None):
    return dict(
        coordinate_norm=x,
        coordinate_mask=x is not None,
        weight=w,
        weight_mask=w is not None,
        status="observed",
    )


def test_local_coordinates_and_disagreement():
    assert layout.side([evidence(), evidence(0.2)], 0.2) == (0.2, None)
    assert layout.side([evidence(), evidence(0.2, "none")], 0.2) == (0.2, "none")
    assert layout.side([evidence(), evidence()], 0.2) == (None, None)
    assert layout.side([evidence(0.2), evidence(0.2, "thin")], 0.2) == (0.2, "thin")
    for sides in (
        [evidence(0.2, "thin"), evidence(0.2, "none")],
        [evidence(None, "thin")],
        [evidence(0.21)],
    ):
        with pytest.raises(ValueError):
            layout.side(sides, 0.2)


def test_only_measured_margin_extrema():
    v = payload()["regions"][0]
    put(v, x1=0.1, y2=0.9, border_left="thin")
    controls = dict(default_border_weight=None, aspect_ratio=0.7)
    font = dict(family_mask=False, base_font_family=None)
    page = layout.page_heads({"R01": v}, {"R01": [0.1, 0.1, 0.4, 0.9]}, controls, font)
    assert page["mask"]["margin_left"] and page["mask"]["margin_bottom"]
    assert not any(
        page["mask"][k]
        for k in ("margin_top", "margin_right", "default_border_weight", "base_font_family")
    )
    u = empty(mm.REGION)
    put(u, y2=0.8)
    page = layout.page_heads(
        {"R01": v, "R02": u},
        {"R01": [0.1, 0.1, 0.4, 0.9], "R02": [0.5, 0.5, 0.9, 0.8]},
        controls,
        font,
    )
    assert not page["mask"]["margin_left"] and page["mask"]["margin_bottom"]


def test_joint_primary_track_requires_start_and_divider_evidence():
    d = payload()
    cols = d["tables"]["cargo"]
    for r in cols:
        put(r, used=True, hdr_left_divider="none", body_left_divider="none")
    assert "unresolved_cargo_track" in layout.gaps(mm.validate(d))
    for i, r in enumerate(cols):
        put(r, x_start=(i + 1) / 10)
    put(cols[2], hdr_left_divider=None)
    assert "unresolved_cargo_track" not in layout.gaps(mm.validate(d))
    put(cols[4], body_left_divider=None)
    assert "unresolved_cargo_track" in layout.gaps(mm.validate(d))
    for r in cols:
        put(r, hdr_left_divider=None, body_left_divider=None)
    assert "unresolved_cargo_track" in layout.gaps(mm.validate(d))


def test_scope_conflicts_cannot_be_cleared_on_dispute():
    p = dict(
        page_role="legal_terms", reader_errors=[], proposal_sha256="q", form_style="full_ruled"
    )
    m = dict(semantic=dict(page_role=dict(status="candidate")))
    r = dict(
        screen=dict(blocks=["page_role_evidence", "conflicting_membership"], warnings=[]),
        scope=dict(
            blocks=[],
            warnings=["conflicting_membership", "page_local_role_only"],
            page_role="legal_terms",
        ),
        local=dict(
            controls=dict(blocks=[]), rules=dict(review_reasons=[]), more=dict(review_reasons=[])
        ),
        physical_replay=None,
        recovery=None,
        annotation_lane="development",
        alternate=None,
    )
    assert not layout.eligibility(p, m, r)[0]
    assert (
        "sparse_review_only"
        in layout.eligibility(p, m, dict(r, annotation_lane="sparse_review"))[0]
    )
    r["local"]["more"]["regions"] = [dict(edges=dict(left=evidence(0.1)))]
    assert (
        "borderless_conflict"
        in layout.eligibility(dict(p, form_style="borderless_overlay"), m, r)[0]
    )
    m["semantic"]["page_role"]["status"] = "disputed"
    assert "page_role_evidence" in layout.eligibility(p, m, r)[0]
    r["scope"]["blocks"].append("different_shipment_claim")
    r["physical_replay"] = dict(target_conflict=True, proposal_sha256="q")
    r["recovery"] = dict(focus=dict(failed=True))
    assert {
        "different_shipment_claim",
        "archived_physical_conflict",
        "failed_focused_review",
    } <= layout.eligibility(p, m, r)[0]


def test_witness_binding():
    m = dict(
        sha256="h",
        page_index=1,
        pdf_id="d",
        logical_index=2,
        proposal_sha256="q",
        annotation_lane="development",
        semantic={},
    )
    part = dict(m, training_approved=False)
    r = dict(
        part,
        local={},
        screen=dict(part),
        scope=dict(part),
        packet=dict(part),
        font=dict(part),
        reuse_approved=False,
    )
    assert obs.join(r, ("h", 1), m) == r
    for where, key, val in (
        ("scope", "training_approved", True),
        ("screen", "annotation_lane", "known_form"),
        ("font", "page_index", 5),
        ("packet", "proposal_sha256", "x"),
    ):
        bad = deepcopy(r)
        bad[where][key] = val
        with pytest.raises(ValueError):
            obs.join(bad, ("h", 1), m)


def _column(k, used=None, **partial):
    values = dict.fromkeys(mm.COLUMN) | dict(used=used, **partial)
    return dict(k=k, **values, masks={k: v is not None for k, v in values.items()})


def test_group_without_observed_coordinates_or_dividers_keeps_positive_mask():
    # A supported header group need not have an observable physical start.
    slots = [
        _column(0, True, x_start=0.0, hdr_left_divider="none", body_left_divider="none"),
        _column(1, True),
        _column(2, True, body_left_divider="thin"),
        *(_column(k) for k in range(3, mm.TRACK_COUNT)),
    ]
    data = payload()
    cols = data["tables"]["cargo"] = mm.table(dict(status="supported_groups", slots=slots))
    assert "unresolved_cargo_track" in layout.gaps(mm.validate(data))
    assert cols[0]["values"]["x_start"] == 0.0 and all(cols[0]["mask"].values())
    assert cols[1]["values"]["used"] is True
    assert {k for k, v in cols[1]["mask"].items() if v} == {"used"}
    assert cols[2]["values"]["body_left_divider"] == "thin"
    assert not any(cols[3]["mask"].values())
    assert cols[3]["values"]["used"] is None
    cols[3]["mask"]["used"] = True
    assert not slots[3]["masks"]["used"]
    with pytest.raises(ValueError):
        mm.validate(data)


def test_closed_suffix_requires_present_prefix_and_preserves_partial_fields():
    data = payload()
    cols = data["tables"]["freight"]
    put(cols[0], used=True)
    put(cols[1], used=True, x_start=0.5)
    for col in cols[2:]:
        put(col, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")
    mm.validate(data)
    # A third unknown state halfway through the proven tail corrupts closure.
    cols[4] = empty(mm.COLUMN)
    with pytest.raises(ValueError):
        mm.validate(data)


@pytest.mark.parametrize(
    "change",
    [
        lambda cols: put(cols[0], used=1),
        lambda cols: put(cols[0], used=False),
        lambda cols: put(cols[0], used=True, body_left_divider="[UNUSED]"),
        lambda cols: put(cols[0], used=True, hdr_left_divider="[UNUSED]"),
        lambda cols: put(cols[0], used=None, x_start=0.0),
        lambda cols: put(cols[0], used=None, body_left_divider="none"),
        lambda cols: put(cols[1], used=True),
        lambda cols: cols[0]["values"].pop("used"),
        lambda cols: cols[0]["mask"].pop("used"),
        lambda cols: cols[0]["mask"].update(used=0),
        lambda cols: [
            put(c, used=False, hdr_left_divider="[UNUSED]", body_left_divider="[UNUSED]")
            for c in cols[1:]
        ],
        lambda cols: [
            put(c, used=True, x_start=x) for c, x in zip(cols[:3], [0.2, None, 0.1], strict=True)
        ],
    ],
)
def test_presence_value_mask_and_suffix_must_agree(change):
    d = payload()
    change(d["tables"]["freight"])
    with pytest.raises(ValueError):
        mm.validate(d)


@pytest.mark.parametrize(
    "status,first,second",
    [
        ("foreign", _column(0), _column(1)),
        ("supported_empty", _column(0, False), _column(1)),
        ("supported_empty", _column(0, False, x_start=0.0), _column(1, False)),
        ("proposed_empty", _column(0, True), _column(1)),
        ("supported_groups", _column(0), _column(1, True)),
        ("supported_groups", _column(0, True), _column(1, True, body_left_divider="[UNUSED]")),
        ("supported_groups", _column(0, True), _column(1, False)),
        ("supported_groups", _column(0, True), _column(1, 1)),
        ("supported_groups", _column(0, True), _column(1, None, x_start=0.0)),
        ("supported_groups", _column(False, True), _column(1)),
        ("supported_groups", _column(0, True), dict(_column(1), masks={})),
    ],
)
def test_inconsistent_column_proofs_rejected_before_projection(status, first, second):
    slots = [first, second, *(_column(i) for i in range(2, mm.TRACK_COUNT))]
    with pytest.raises(ValueError):
        mm.table(dict(status=status, slots=slots))
