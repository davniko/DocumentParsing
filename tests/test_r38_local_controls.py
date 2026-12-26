"""Source-only controls on synthetic audit, ownership and rule records."""

import json
from copy import deepcopy
from functools import cache

import pytest
from test_r38_attribute_identity import _fixture as _identity
from test_r38_attribute_style import _scene as _style
from test_r38_page_controls import _case
from test_r38_rule_audit import _sign
from test_r38_verified_columns import _scene

from scripts.r38_refine import cardinality, local_targets, masks, page_controls
from scripts.r38_refine import local_controls as lc
from scripts.r38_supervision.store import encode, sha


@cache
def _readings(lane):
    return _case(lane=lane), _scene("freight", lane=lane)[0][-1]


def _freight(lane="development", *, cited=(0, 1), transport=(2,), conflicts=()):
    """Two headings on a single freight box, with one two-line heading."""
    (m, p, page, rules, opens, packet, columns), owners = deepcopy(_readings(lane))
    p.update(stratum="comparison", diagnostics={"conflicting_native_ids": list(conflicts)})
    p["reader_evidence"].update(
        transport=dict(line_ids=list(transport), observation="Sea"),
        page_role=dict(line_ids=[0], observation="Cover"),
        has_freight_table=dict(line_ids=list(cited), observation="Freight"),
        carrier_tier=None,
        form_style=None,
    )
    p["masks"]["controls"]["transport"] = "proposed"
    _sign(p)
    for record in (
        m,
        m["rules"],
        m["ink"],
        m["allocation"],
        m["semantic"]["refs"],
        rules,
        opens,
        columns,
        packet["pages"][0],
    ):
        record["proposal_sha256"] = p["proposal_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    q = m["semantic"]["regions"][0]
    m["typography"] = dict(lines=[dict(native_idx=i, pdf_status="no_candidates") for i in range(3)])
    q["fields"] = dict.fromkeys(q["first"], "matched_proposal")
    for s in m["semantic"]["spans"]:
        s.update(
            placement_status="matched_proposal", ownership_status="matched_proposal", reasons=[]
        )
    controls = page_controls.analyze(m, p, page, rules, opens, packet, columns)
    o = dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        proposal_sha256=p["proposal_sha256"],
        annotation_lane=m["annotation_lane"],
        training_approved=False,
        reuse_approved=False,
        scope=dict(page_role=p["page_role"], blocks=[]),
        screen=dict(cardinality=cardinality.analyze(m["semantic"])),
        local=dict(
            owners=owners,
            columns=columns,
            controls=controls,
            rules=rules,
            opens=opens,
            principal=dict(doc_type=None, carrier_tier=None),
        ),
    )
    value = dict(dict.fromkeys(masks.REGION), **q["first"])
    data = dict(
        region_order=["R01"],
        regions=[masks.token(value, masks.REGION)]
        + [local_targets.blank(masks.REGION) for _ in range(masks.REGION_COUNT - 1)],
        tables={name: masks.table(table) for name, table in columns["tables"].items()},
        conditioning=masks.token(
            dict(dict.fromkeys(masks.CONDITION), page_role=p["page_role"]), masks.CONDITION
        ),
        page=local_targets.blank(masks.PAGE),
    )
    return p, m, o, page, packet, masks.validate(data), None


def _read(args, *, excluded=(), tracks=(), alternate=None):
    return lc.analyze(*args, excluded=excluded, tracks=tracks, alternate=alternate)


def _alternate(p, rid):
    value = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        changes=[dict(region_id=rid)],
        invalidations=dict(tables=[], conditioning=["form_style"]),
    )
    return dict(value, observation_sha256=sha(encode(value)))


def _validate(args, w):
    p, data = args[0], args[5]
    boxes = {"R01": p["regions"][0]["box_norm_canonical"]}
    cells = dict(
        blockers=[],
        training_approved=False,
        reuse_approved=False,
        blocked_regions=[],
        disputed_roles=[],
        disputed_kinds=[],
        unknown_slots=[],
    )
    return local_targets.validate(
        data, boxes, cells, excluded=(), tracks=(), role="cover_bl", controls=w
    )


@pytest.mark.parametrize("lane", ["development", "boundary_review"])
def test_held_page_adds_only_verified_positive(lane):
    args = _freight(lane)
    before = deepcopy(args)
    w = _read(args)
    assert args == before
    assert lc in local_targets.modules()
    assert w == json.loads(encode(w)) == _read(args)
    assert w["proof"] == dict(
        has_freight_table=dict(
            source="verified_freight_headers", region_id="R01", line_ids=[0, 1, 2], slots=[0, 1]
        )
    )
    assert w["training_approved"] is w["reuse_approved"] is False
    data = args[5]
    assert lc.apply(data, w) is data
    assert data["conditioning"]["values"] == dict(
        page_role="cover_bl",
        has_freight_table=True,
        doc_type=None,
        carrier_tier=None,
        form_style=None,
    )
    assert _validate(args, w)["freight/active"] == 2
    with pytest.raises(ValueError, match="Unsupported page summary"):
        _validate(args, None)
    with pytest.raises(ValueError, match="already populated"):
        lc.apply(data, w)


@pytest.mark.parametrize(
    "reason",
    [
        "role",
        "scope",
        "detached_scope",
        "role_disagreement",
        "carrier_mode",
        "targeted",
        "blank_header",
        "semantic",
        "placement",
        "ownership",
        "boundary",
        "unresolved_owner",
        "pdf_disagreement",
        "alternate",
        "track",
        "missing_head",
        "changed_header",
        "changed_kind",
        "lost_slot",
        "unknown_slot",
    ],
)
def test_missing_or_contested_support_stays_masked(reason):
    args = _freight()
    p, m, o, _, _, data, _ = args
    tracks, excluded, alternate = set(), set(), None
    q = m["semantic"]["regions"][0]
    span = m["semantic"]["spans"][0]
    if reason == "role":
        data["conditioning"] = local_targets.blank(masks.CONDITION)
    elif reason == "scope":
        o["scope"]["blocks"].append("page_scope_unresolved")
    elif reason == "detached_scope":
        o["scope"]["page_role"] = "legal_terms"
    elif reason == "role_disagreement":
        o["local"]["controls"]["controls"]["page_role"] = None
    elif reason == "carrier_mode":
        p["transport"] = "air"
    elif reason == "targeted":
        m["targeted"] = {"regions": []}
    elif reason == "blank_header":
        data["regions"][0] = local_targets.blank(masks.REGION)
        excluded.add("R01")
    elif reason == "semantic":
        q["fields"]["region_kind"] = "disputed"
    elif reason == "placement":
        span["placement_status"] = "disputed"
    elif reason == "ownership":
        span["ownership_status"] = "disputed"
    elif reason == "unresolved_owner":
        span["ownership_status"] = "unresolved"
    elif reason == "pdf_disagreement":
        m["typography"]["lines"][1]["pdf_status"] = "text_disagrees"
    elif reason == "boundary":
        span["reasons"].append("different_boundaries")
    elif reason == "alternate":
        alternate = _alternate(p, "R01")
    elif reason == "track":
        tracks.add("freight")
        local_targets.restrict(data, excluded=excluded, tracks=tracks, mask_role=False)
    elif reason == "missing_head":
        data["regions"][0]["values"]["semantic_role"] = None
        data["regions"][0]["mask"]["semantic_role"] = False
    elif reason == "changed_header":
        data["regions"][0]["values"]["static_chrome_kind"] = "caption_only"
        data["regions"][0]["mask"]["static_chrome_kind"] = True
    elif reason == "changed_kind":
        data["regions"][0]["values"]["region_kind"] = "cargo_header"
    elif reason == "lost_slot":
        data["tables"]["freight"][1] = local_targets.blank(masks.COLUMN)
    elif reason == "unknown_slot":
        q["second"]["semantic_role"] = None
        o["screen"]["cardinality"] = cardinality.analyze(m["semantic"])
        q["fields"]["semantic_role"] = "disputed"
    w = _read(args, tracks=tracks, excluded=excluded, alternate=alternate)
    assert w["proof"] == {}
    assert all(v is None for v in w["values"].values())
    assert lc.apply(data, w)["conditioning"]["values"]["page_role"] == w["role"]
    if reason == "role":
        assert not any(data["conditioning"]["mask"].values())


@pytest.mark.parametrize(
    "absence",
    ["no_freight_citation", "unknown_freight_citation", "unknown_transport", "missing_transport"],
)
def test_claim_requires_actual_direct_print_and_scope_citations(absence):
    kwargs = {
        "no_freight_citation": dict(cited=[]),
        "unknown_freight_citation": dict(cited=[0, 5]),
        "unknown_transport": dict(transport=[8]),
        "missing_transport": dict(transport=[]),
    }
    assert not _read(_freight(**kwargs[absence]))["proof"]


def test_native_conflict_overrides_both_citations_and_claimed_header():
    assert not _read(_freight(conflicts=[0]))["proof"]
    assert not _read(_freight(conflicts=[1]))["proof"]


def test_relocalized_table_requires_full_mask():
    args = _freight()
    alt = _alternate(args[0], "R01")
    alt["invalidations"]["tables"].append("freight")
    alt["observation_sha256"] = sha(
        encode({k: v for k, v in alt.items() if k != "observation_sha256"})
    )
    with pytest.raises(ValueError, match="Detached local control source"):
        _read(args, alternate=alt)


def test_table_presence_does_not_impute_missing_column_start():
    args = _freight()
    table = args[2]["local"]["columns"]["tables"]["freight"]
    table["slots"][1]["x_start"] = None
    table["slots"][1]["masks"]["x_start"] = False
    data = args[5]
    data["tables"]["freight"] = masks.table(table)
    w = _read(args)
    assert w["values"]["has_freight_table"] is True
    column = lc.apply(data, w)["tables"]["freight"][1]
    assert column["values"]["x_start"] is None and not column["mask"]["x_start"]


@pytest.mark.parametrize(
    "defect",
    [
        "heading",
        "presence",
        "conflicting_groups",
        "wrong_chrome",
        "missing_line",
        "unrelated_anchor",
        "agree",
    ],
)
def test_independent_read_can_veto_headers(defect):
    args = _freight()
    cell = dict(id="R01", basis="fixed", static_chrome_kind="freight_col_hdrs")
    table = dict(
        present=True, headings=True, groups=[[0, 2], [1]], region_id="R01", line_ids=[0, 1, 2]
    )
    d = dict(regions=[cell], tables=dict(freight=table))
    if defect == "heading":
        table["headings"] = False
    elif defect == "presence":
        table["present"] = False
    elif defect == "conflicting_groups":
        table["groups"] = [[0], [1]]
    elif defect == "wrong_chrome":
        cell["static_chrome_kind"] = "caption_only"
    elif defect == "missing_line":
        table["line_ids"] = [9]
    elif defect == "unrelated_anchor":
        d["tables"]["container"] = dict(table)
    w = _read((*args[:-1], d))
    assert w["values"]["has_freight_table"] is (True if defect == "agree" else None)


@pytest.mark.parametrize(
    "corrupt",
    [
        "lane",
        "split",
        "exposed",
        "permission",
        "lost",
        "tracks",
        "rebound",
        "packet",
        "slot",
        "owners",
        "page",
        "native",
        "alt",
        "unknown_card",
        "role_cell",
    ],
)
def test_invalid_sources_raise(corrupt):
    p, m, o, page, packet, data, _ = args = _freight()
    kwargs = {}
    if corrupt == "lane":
        m["annotation_lane"] = o["annotation_lane"] = "sparse_review"
    elif corrupt == "split":
        p["split"] = "val"
    elif corrupt == "exposed":
        p["stratum"] = "exposed"
    elif corrupt == "permission":
        o["reuse_approved"] = True
    elif corrupt == "lost":
        kwargs["excluded"] = {"R01"}
    elif corrupt == "tracks":
        kwargs["tracks"] = {"freight"}
    elif corrupt == "rebound":
        o["proposal_sha256"] = "wrong"
    elif corrupt == "packet":
        packet["training_approved"] = True
    elif corrupt == "slot":
        data["tables"]["freight"][0]["values"]["x_start"] = 0.15
    elif corrupt == "owners":
        o["local"]["owners"]["spans"][0]["layout_supported"] = False
    elif corrupt == "page":
        o["local"]["controls"]["evidence"]["page_role"]["source"] = "uncited"
    elif corrupt == "native":
        page["ocr_lines"][0]["text"] = "Wrong"
    elif corrupt == "alt":
        kwargs["alternate"] = dict(_alternate(p, "R01"), training_approved=True)
    elif corrupt == "unknown_card":
        o["screen"]["cardinality"]["unknown_slots"].append("R01")
    elif corrupt == "role_cell":
        m["semantic"]["spans"][0]["first"]["region_id"] = "R02"
    with pytest.raises(ValueError):
        _read(args, **kwargs)


@pytest.mark.parametrize(
    "tamper", ["proof", "grant", "source", "visible", "frame", "excluded", "role", "mutated_track"]
)
def test_detached_positive_never_reenters_through_validate(tamper):
    args = _freight()
    data = args[5]
    w = _read(args)
    lc.apply(data, w)
    if tamper == "proof":
        w["proof"].clear()
    elif tamper == "grant":
        w["training_approved"] = True
    elif tamper == "source":
        w["proposal_sha256"] = "other"
    elif tamper == "visible":
        data["conditioning"]["values"]["has_freight_table"] = False
    elif tamper == "frame":
        data["regions"][0]["values"]["semantic_role"] = "shipper"
    elif tamper == "excluded":
        w["excluded"] = ["R01"]
    elif tamper == "role":
        data["conditioning"]["values"]["page_role"] = "legal_terms"
    elif tamper == "mutated_track":
        data["tables"]["freight"][0]["values"]["x_start"] = 0.12
    with pytest.raises(ValueError):
        _validate(args, w)


@pytest.mark.parametrize(
    "role,field,value",
    [
        ("legal_terms", "doc_type", "SWB"),
        ("hybrid_rider", "carrier_tier", "large_carrier"),
        ("cover_bl", "has_freight_table", False),
        ("cover_bl", "form_style", "borderless_overlay"),
        (None, "has_freight_table", True),
    ],
)
def test_local_fields_are_not_general_conditions_even_with_changed_receipt(role, field, value):
    args = _freight()
    w = _read(args)
    w["role"] = role
    w["values"][field] = value
    w["proof"][field] = dict(source="unbound")
    w["proof_sha256"] = sha(encode({k: v for k, v in w.items() if k != "proof_sha256"}))
    with pytest.raises(ValueError, match="Unbound local control proof"):
        lc.expected(args[5], w, (), (), role)


def test_control_grid_uses_both_axes_and_original_denominator():
    p, m, o, _, page = _style("full_ruled", four_sides=True)
    rows = {
        r["id"]: dict(values=dict(zip(masks.XY, r["box_norm_canonical"], strict=True)))
        for r in p["regions"]
    }
    assert lc._grid(p, m, o, page, rows, set()) == dict(
        source="majority_shared_grid", both=sorted(rows), denominator=4
    )
    assert lc._grid(p, m, o, page, rows, {"R01"}) is None
    rows["R01"]["values"]["x2"] = 0.5
    with pytest.raises(ValueError, match="Misplaced physical edge"):
        lc._grid(p, m, o, page, rows, set())
    rows["R01"]["values"]["x2"] = None
    assert lc._grid(p, m, o, page, rows, set()) is None


def test_unrelated_print_cannot_supply_a_grid_vote():
    p, m, o, _, page = _style("full_ruled", four_sides=False)
    rows = {
        r["id"]: dict(values=dict(zip(masks.XY, r["box_norm_canonical"], strict=True)))
        for r in p["regions"]
    }
    assert lc._grid(p, m, o, page, rows, set()) is None
    o["local"]["rules"]["regions"][0]["id"] = "bad"
    with pytest.raises(ValueError, match="Changed grid observation"):
        lc._grid(p, m, o, page, rows, set())


@pytest.mark.parametrize("decision", [True, False])
def test_issuer_and_title_use_separate_observed_lines(decision):
    p, m, o, d, page = _identity()
    if not decision:
        d = None
    w = lc._identity(p, m, o, page, d, {0, 1})
    assert w == dict(
        carrier_tier=dict(source="single_read_corroborated", line_ids=[0]),
        doc_type=dict(source="single_read_corroborated", line_ids=[1]),
    )
    assert set(lc._identity(p, m, o, page, d, {1})) == {"doc_type"}
    assert set(lc._identity(p, m, o, page, d, {0})) == {"carrier_tier"}
    assert lc._identity(p, m, o, page, d, set()) == {}
    assert "MAERSK" not in json.dumps(w).upper()


def test_explicit_issuer_conflict_and_rebound_title():
    p, m, o, d, page = _identity()
    d.update(doc_type="HBL", doc_basis="house_title")
    assert set(lc._identity(p, m, o, page, d, {0, 1})) == {"carrier_tier"}
    o["local"]["principal"]["proof"]["doc_type"]["line_ids"] = [0]
    with pytest.raises(ValueError, match="Detached local principal"):
        lc._identity(p, m, o, page, None, {0, 1})
