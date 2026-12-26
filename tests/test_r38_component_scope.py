"""An objection local to a grid cannot earn a permission on that grid."""

from copy import deepcopy

import pytest
from test_r38_cell_scope import BASE, case

from scripts.r38_refine import cell_scope, component_scope, masks


def _case():
    p, m, o = case([*BASE, "cargo_header"], instances={"R03": "compound", "R06": "compound"})
    o["scope"] = dict(page_role="cover_bl")
    p["page_role"] = "cover_bl"
    s = m["semantic"]
    s["page_role"] = dict(status="matched_proposal")
    for j, r in enumerate(s["regions"]):
        r["fields"] = dict.fromkeys(r["first"], "matched_proposal")
        cell = dict(region_id=r["region_id"])
        s["spans"].append(
            dict(native_idx=j, first=cell, second=cell.copy(), placement_status="matched_proposal")
        )
    return p, m, o, cell_scope.analyze(p, m, o, None)


def test_separated_primaries_only():
    p, m, o, raw = _case()
    original = deepcopy(raw)
    c = component_scope.isolate(p, m, o, raw)
    assert raw == original and c["page_objections"] == raw["blockers"]
    assert c["blocked_regions"] == ["R03", "R06"]
    assert c["independent_primaries"] == ["R01", "R02", "R04", "R05"]
    assert not c["blockers"] and not c["training_approved"] and not c["reuse_approved"]


@pytest.mark.parametrize(
    "block",
    [
        "instance_fragment",
        "instance_artifact",
        "attribute_missing_regions",
        "attribute_extra",
        "conflicting_relation",
        "new_unknown",
    ],
)
def test_foreign_page_issue_never_retires(block):
    p, m, o, raw = _case()
    raw["blockers"].append(block)
    assert component_scope.isolate(p, m, o, raw) is raw


@pytest.mark.parametrize(
    "event",
    [
        "unknown",
        "missing",
        "pair",
        "no_scope",
        "no_answers",
        "no_ownership",
        "focused",
        "no_defects",
    ],
)
def test_unsupported_exception(event):
    p, m, o, raw = _case()
    sem = m["semantic"]
    if event == "unknown":
        sem["page_role"]["status"] = "unknown"
    if event == "missing":
        sem["regions"][0]["second"] = None
    if event == "pair":
        o["scope"]["page_role"] = "continuation_rider"
    if event == "no_scope":
        o["scope"]["page_role"] = None
    if event == "no_answers":
        for r in sem["regions"]:
            r["second"]["peer"] = "R03"
    if event == "no_ownership":
        sem["spans"] = []
    if event == "focused":
        m["targeted"] = dict(proposed=True)
    if event == "no_defects":
        raw["blockers"] = []
    assert component_scope.isolate(p, m, o, raw) is raw


@pytest.mark.parametrize(
    "event",
    ["core", "disagree", "abstain", "other_cell", "no_label", "foreign_peer", "non_primary"],
)
def test_secondary_veto(event):
    p, m, o, raw = _case()
    sem = m["semantic"]
    a = sem["spans"][0]
    r = sem["regions"][0]
    if event == "core":
        raw["blockers"].append("unresolved_core/shipper")
    if event == "disagree":
        r["second"]["semantic_role"] = "document_title"
    if event == "abstain":
        a["second"] = None
    if event == "other_cell":
        a["second"]["region_id"] = "R04"
    if event == "no_label":
        r["first"]["region_kind"] = r["second"]["region_kind"] = None
    if event == "foreign_peer":
        r["second"]["peer"] = "R02"
    if event == "non_primary":
        r["second"]["instance"] = "repeat"
    result = component_scope.isolate(p, m, o, raw)
    assert "R01" in result["blocked_regions"] and "R02" in result["independent_primaries"]


def _data():
    def blank(schema):
        return masks.token(dict.fromkeys(schema), schema)

    d = dict(
        conditioning=blank(masks.CONDITION),
        page=blank(masks.PAGE),
        tables={k: [blank(masks.COLUMN) for _ in range(7)] for k in masks.TABLES},
        regions=[blank(masks.REGION) for _ in range(52)],
        region_order=["R01", "R02", "R03", "R04", "R05", "R06"],
    )
    d["regions"][0] = masks.token(
        dict(d["regions"][0]["values"], semantic_role="shipper", region_kind="party_box"),
        masks.REGION,
    )
    return masks.validate(d)


@pytest.mark.parametrize("event", ["leak", "table", "weight", "role", "kind", "anchor"])
def test_assertions_fail_on_mutation(event):
    c = component_scope.isolate(*_case())
    d = _data()
    component_scope.validate(c, d)
    if event == "leak":
        d["regions"][2] = d["regions"][0]
    if event == "table":
        d["tables"]["cargo"][0]["mask"]["used"] = True
    if event == "weight":
        d["page"]["mask"]["default_border_weight"] = True
    if event == "role":
        d["conditioning"]["mask"]["page_role"] = True
    if event == "kind":
        d["regions"][0]["mask"]["region_kind"] = False
    if event == "anchor":
        d["regions"][0]["values"]["semantic_role"] = "cargo_canvas"
    with pytest.raises(ValueError):
        component_scope.validate(c, d)
