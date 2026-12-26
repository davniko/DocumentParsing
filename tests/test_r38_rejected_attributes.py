"""Reproduce the difference between a malformed page and a disputed local claim."""

import json
from copy import deepcopy

import pytest
from test_r38_attributes import _scene, _seal
from test_r38_cell_scope import BASE, case
from test_r38_track_scope import _case

from scripts.r38_refine import cell_scope, layout_targets, track_scope
from scripts.r38_refine import rejected_attributes as history
from scripts.r38_supervision.store import encode, sha


def _sample():
    page, p, q = _scene()
    p.update(freight_columns=[], container_columns=[], cargo_columns=[1])
    cells = []
    spans = []
    for r, indices in zip(p["regions"], ([2], range(3, 12), [12]), strict=True):
        r.update(
            ownership_confidence_mask={str(i): "proposed" for i in indices},
            region_kind="cargo_header",
        )
        role = dict(semantic_role=r["semantic_role"], region_kind=r["region_kind"])
        cells.append(
            dict(
                region_id=r["id"],
                status="matched_proposal",
                unresolved=False,
                second=dict(**role, instance="primary", peer=None),
            )
        )
        for i in indices:
            a = dict(kind="fixed", region_id=r["id"])
            spans.append(
                dict(native_idx=i, first=a, second=a.copy(), placement_status="matched_proposal")
            )
    _seal(p)
    m = dict(
        p["native_ref"],
        proposal_sha256=p["proposal_sha256"],
        semantic=dict(regions=cells, spans=spans),
    )
    old = deepcopy(q)
    old["carrier_ids"] = []
    old["regions"][1].update(basis="compound", static_chrome_kind=None, caption_placement=None)
    return p, m, page, old, q


def _bind(p, m, page, old, q):
    a = {"content": json.dumps(old)}
    b = dict(p["native_ref"], proposal_sha256=p["proposal_sha256"])
    prev = dict(
        **history.attributes.validate(page, p, a["content"]),
        call_id=2,
        previous_attempt=None,
        status="answered",
        binding=dict(b, attempt=1),
        response_sha256=sha(encode(a)),
    )
    assert prev["errors"] and not prev["decisions"]
    if q is None:
        return p, m, page, prev, {2: a}
    curr = dict(
        **history.attributes.validate(page, p, json.dumps(q)),
        call_id=4,
        previous_attempt=prev,
        status="answered",
        binding=dict(b, attempt=2),
    )
    assert not curr["errors"]
    return p, m, page, curr, {2: a}


def test_three_way_alignment_and_no_positive_or_text_leak():
    args = _bind(*_sample())
    before = deepcopy(args)
    d = history.analyze(*args)
    assert args == before
    assert d["training_approved"] is False
    assert d["attempts"][0]["verified_bands"] == ["R02"]
    assert not d["blocked_tracks"] and not d["blocked_regions"]
    assert b"content" not in encode(d) and b"PRIOR_ANSWER" not in encode(d)


@pytest.mark.parametrize(
    "event",
    [
        "entry",
        "lost_header",
        "extra",
        "cites",
        "dispute",
        "peer",
        "incoming",
        "bad_row",
        "abstain",
        "no_correction",
        "missing",
        "old_table",
    ],
)
def test_old_objection_survives_unless_specifically_resolved(event):
    p, m, page, old, q = _sample()
    a = m["semantic"]["spans"]
    r = m["semantic"]["regions"][1]
    if event == "entry":
        a[1]["second"]["kind"] = "entry"
    if event == "lost_header":
        q["tables"]["cargo"]["groups"] = None
    if event == "old_table":
        old["tables"]["cargo"]["groups"] = None
    if event == "extra":
        old["regions"][1]["basis"] = "extra"
    if event == "cites":
        q["regions"][1]["line_ids"] = [3]
    if event == "dispute":
        r["status"] = "disputed"
    if event == "peer":
        r["second"]["peer"] = "R01"
    if event == "incoming":
        a[0]["second"]["region_id"] = "R02"
    if event == "bad_row":
        old["regions"][1]["line_ids"] = [12]
    if event == "abstain":
        q["regions"][1].update(
            basis=None, static_chrome_kind=None, caption_placement=None, line_ids=[]
        )
    if event == "no_correction":
        q = None
    if event == "missing":
        q["missing"] = None
    out = history.analyze(*_bind(p, m, page, old, q))
    assert out["blocked_regions"] == ["R02"] and not out["attempts"][0]["verified_bands"]


@pytest.mark.parametrize(
    "event",
    ["unrelated", "foreign", "bad_id", "partial", "shared", "missing", "own_error"],
)
def test_unrelated_bad_table_does_not_invalidate_independently_verified_band(event):
    p, m, page, old, q = _sample()
    for answer in (old, q):
        answer["tables"]["cargo"]["line_ids"] = list(range(3, 12))
    # A header outside the freight box. Its IDs are disjoint from the cargo box.
    old["tables"]["freight"].update(
        present=True, headings=True, region_id="R03", groups=[[2]], line_ids=[12]
    )
    if event == "foreign":
        old["regions"][2]["line_ids"] = [5]
    if event == "bad_id":
        old["tables"]["freight"]["groups"] = [[999]]
    if event == "partial":
        q["tables"]["cargo"]["line_ids"] = [3]
    if event == "shared":
        old["tables"]["freight"]["groups"] = [[3]]
    if event == "missing":
        old["missing"] = None
    if event == "own_error":
        old["tables"]["cargo"]["line_ids"].append(3)
    out = history.analyze(*_bind(p, m, page, old, q))
    assert "header_citations" in out["attempts"][0]["errors"]
    expected = event == "unrelated"
    assert ("R02" in out["blocked_regions"]) is not expected
    assert ("R02" in out["attempts"][0]["verified_bands"]) is expected


def test_malformed_inventory_cannot_attribute_any_specific_veto():
    p, m, page, old, q = _sample()
    old["regions"].reverse()
    out = history.analyze(*_bind(p, m, page, old, q))
    assert out["attempts"][0]["errors"] == ["region_set"]
    assert out["blocked_regions"] == out["blocked_tracks"] == []


def test_prior_missing_cited_native_lines_and_table_presence():
    p, m, page, old, q = _sample()
    old["missing"] = [dict(box_1000=[0, 0, 1000, 1000], line_ids=[12])]
    old["tables"]["freight"].update(present=True, region_id="R03")
    d = history.analyze(*_bind(p, m, page, old, q))
    assert d["blocked_regions"] == ["R03"]
    assert d["blocked_tracks"] == ["freight"]
    old["missing"][0]["line_ids"] = []
    d = history.analyze(*_bind(p, m, page, old, q))
    assert d["blocked_regions"] == [] and d["attempts"][0]["missing_reports"] == 1


def test_final_defect_stays_under_existing_review():
    p, m, page, old, q = _sample()
    q["regions"] = deepcopy(old["regions"])
    assert not history.analyze(*_bind(p, m, page, old, q))["blocked_regions"]


@pytest.mark.parametrize(
    "event", ["omitted", "digest", "codes", "wrong_page", "different_proposal", "wrong_order"]
)
def test_tampering_fails(event):
    args = _bind(*_sample())
    _, m, _, curr, rejected = args
    if event == "omitted":
        rejected.clear()
    if event == "digest":
        rejected[2]["content"] = "{}"
    if event == "codes":
        curr["previous_attempt"]["errors"] = ["region_set"]
    if event == "wrong_page":
        m["page_index"] += 1
    if event == "different_proposal":
        curr["binding"]["proposal_sha256"] = "bad"
    if event == "wrong_order":
        curr["call_id"] = 1
    with pytest.raises(ValueError):
        history.analyze(*args)


def test_constraints_enter_existing_closure_with_explicit_reason():
    p, m, o = case(BASE)
    q = dict(blocked_regions=["R04"], blocked_tracks=[])
    h = dict(q, proposal_sha256="hash", attempts=[deepcopy(q)], training_approved=False)
    o.update(attribute_history=h, proposal_sha256="hash")
    c = cell_scope.analyze(p, m, o, None)
    assert c["reasons"] == {"R04": [history.BLOCK]}
    assert c["local_only_reasons"] == [history.BLOCK]
    h["blocked_regions"].clear()
    with pytest.raises(ValueError):
        cell_scope.analyze(p, m, o, None)
    p, m, o = _case()
    q = dict(blocked_regions=[], blocked_tracks=["container"])
    o["attribute_history"] = dict(
        q, proposal_sha256=p["proposal_sha256"], attempts=[deepcopy(q)], training_approved=False
    )
    assert history.BLOCK in layout_targets.eligibility(p, m, o)[0]
    t = track_scope.analyze(p, m, o)
    assert "container" in t["blocked_tracks"]
    assert history.BLOCK in t["tracks"]["container"]["attribute_conflicts"]


@pytest.mark.parametrize(
    "event", ["cell", "bounds", "drawn", "binary", "track", "divider", "condition"]
)
def test_no_projection_can_revive_objections(event):
    q = dict(blocked_regions=["R01"], blocked_tracks=["freight"])
    row = dict(
        proposal_sha256="hash",
        attribute_history=dict(q, proposal_sha256="hash", attempts=[q], training_approved=False),
    )
    data = dict(
        region_order=["R01"],
        regions=[dict(mask={"x1": False})],
        tables={"freight": [dict(mask={"used": False})]},
        conditioning=dict(mask={"has_freight_table": False}),
    )
    result = dict(
        targets=data,
        bounds={},
        drawn={},
        border_present={"R01": {"top": None}},
        divider_present={"freight": [{"hdr_left_divider": None}]},
    )
    history.verify_masks(row, result)
    if event == "cell":
        data["regions"][0]["mask"]["x1"] = True
    if event in {"bounds", "drawn"}:
        result[event]["R01"] = {"top": True}
    if event == "binary":
        result["border_present"]["R01"]["top"] = False
    if event == "track":
        data["tables"]["freight"][0]["mask"]["used"] = True
    if event == "divider":
        result["divider_present"]["freight"][0]["hdr_left_divider"] = True
    if event == "condition":
        data["conditioning"]["mask"]["has_freight_table"] = True
    with pytest.raises(ValueError):
        history.verify_masks(row, result)
