"""A clean cargo pair can be typed without reviving any table or print rights."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_header_bands import _case
from test_r38_secondary_cells import _physical

from scripts.r38_refine import (
    allocation_support,
    cargo_components,
    component_scope,
    header_bands,
    local_certificate_audit,
    local_isolation,
    local_targets,
    masks,
    track_scope,
)
from scripts.r38_supervision.store import address, encode


def _cargo(p, m, o, d):
    p["transport"] = "ocean"
    p["diagnostics"]["nonblank_count"] = 4
    m["semantic"]["regions"][0]["second"]["instance"] = "primary"
    d["tables"]["cargo"]["line_ids"].append(3)


def test_real_header_grouping_and_native_ledger_binding():
    p, m, o, row, page, proof, _, review, sources = _case(change=_cargo)
    cell = sources.checks[address(row)]
    header_bands._bound(p, m, o, row, page, cell, review, proof["tables"])
    src = o["local"]["columns"]["tables"]["cargo"]
    assert src["status"] == "supported_groups"
    track_scope._positive("cargo", p, m, src)
    o["local"]["owners"]["spans"][0]["kind"] = "entry"
    with pytest.raises(ValueError, match="Unbound heading reviews"):
        header_bands._bound(p, m, o, row, page, cell, review, proof["tables"])


@pytest.fixture
def packet(monkeypatch):
    # The header and canvas have real synthetic raster measurements. Model
    # two other regions and an already authenticated grant for the first.
    # Test the original resource binding separately above.
    p, m, o, row, page, proof, lost, review, sources = _case(change=_cargo)
    o["scope"]["blocks"] = []
    d = review["decisions"]
    aliases = ("R03", "R04")
    for j, rid in enumerate(aliases, 4):
        primary = rid == "R03"
        r = deepcopy(p["regions"][1])
        r.update(
            id=rid,
            semantic_role="shipper" if primary else "freight_charges",
            region_kind="party_box" if primary else "freight_table",
            clerk_line_ids=[j],
        )
        p["regions"].append(r)
        observation = dict(semantic_role=r["semantic_role"], region_kind=r["region_kind"])
        m["semantic"]["regions"].append(
            dict(
                region_id=rid,
                first=observation,
                second=dict(observation, peer=None, instance="primary"),
            )
        )
        atom = dict(region_id=rid, kind="entry")
        m["semantic"]["spans"].append(dict(native_idx=j, first=atom, second=atom.copy()))
        d["regions"].append(
            dict(id=rid, line_ids=[j], basis="entry_only" if primary else "compound")
        )
    p["diagnostics"]["nonblank_count"] += len(aliases)
    d["tables"]["freight"].update(
        region_id="R04", present=True, headings=False, groups=[], line_ids=[5]
    )
    lost.add("R04")
    proof["cells"].update(
        blocked_regions=sorted(lost),
        reasons={
            "R01": ["dependent_role"],
            "R02": ["dependent_role"],
            "R04": ["compound", "dependent_role"],
        },
        independent_primaries=["R03"],
        unknown_slots=[],
        disputed_roles=[],
        disputed_kinds=[],
    )
    t = proof["tables"]
    t.update(blocked_regions=["R04"], blocked_tracks=["freight"])
    for name, row_ in t["tracks"].items():
        src = o["local"]["columns"]["tables"][name]
        row_.update(
            observation_status=src["status"], source_reasons=[], source_warnings=[], region_ids=[]
        )
    t["tracks"]["cargo"]["region_ids"] = ["R01", "R02"]
    t["tracks"]["freight"].update(
        region_ids=["R04"], blocked=True, attribute_conflicts=["defective_anchor"]
    )
    monkeypatch.setattr(header_bands, "_bound", lambda *args: None)
    monkeypatch.setattr(local_isolation, "isolate", _physical)
    inputs = SimpleNamespace(attributes=sources.attributes, checks=sources.checks)
    return p, m, o, row, page, proof, lost, review, inputs


def _both(args):
    p, m, o, row, page, proof, lost, review, sources = args
    before = encode((p, m, o, row, page, review))
    other = deepcopy(proof)
    observed = cargo_components.after(*args)
    audited = local_certificate_audit._cargo_types(p, m, o, row, page, other, lost, review, sources)
    assert observed == audited
    assert encode(other) == encode(proof)
    assert before == encode((p, m, o, row, page, review))
    return observed


def _payload():
    regions = []
    for label in ("cargo_header", "cargo_canvas", "shipper"):
        v = dict.fromkeys(masks.REGION)
        v.update(
            semantic_role=label,
            region_kind=label if label != "shipper" else "party_box",
            orientation="horizontal",
            fill_style="none",
            x1=0.1,
        )
        regions.append(masks.token(v, masks.REGION))
    return masks.validate(
        dict(
            region_order=["R01", "R02", "R03", "R04"],
            regions=regions
            + [local_targets.blank(masks.REGION) for _ in range(masks.REGION_COUNT - len(regions))],
            tables={
                n: [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
                for n in masks.TABLES
            },
            page=local_targets.blank(masks.PAGE),
            conditioning=local_targets.blank(masks.CONDITION),
        )
    )


def test_pair_uses_two_sources_and_preserves_every_other_field(packet):
    proof = packet[5]
    prior = deepcopy(proof)
    assert _both(packet) == {"R04"}
    assert cargo_components in local_certificate_audit.modules()
    w = proof["cargo_components"]
    assert w["prior"] == ["R01", "R02", "R04"]
    assert w["native_ids"] == {"R01": [0, 1, 2], "R02": [3]}
    assert w["entry_ids"] == [3]
    assert proof["tables"] == prior["tables"]
    cells = proof["cells"]
    assert cells["page_objections"] == prior["cells"]["page_objections"]
    assert cells["blocked_regions"] == ["R04"]
    assert cells["cargo_types"] == dict(R01="cargo_header", R02="cargo_canvas")
    data = _payload()
    old = deepcopy(data)
    cargo_components.restrict(cells, data)
    component_scope.validate(cells, masks.validate(data))
    assert data["regions"][2:] == old["regions"][2:]
    for q in data["regions"][:2]:
        assert {k for k, v in q["mask"].items() if v} == {"semantic_role", "region_kind"}
    before = encode(data)
    paint = allocation_support.paint_source(data, proof)
    assert before == encode(data)
    assert all(not any(q["mask"].values()) for q in paint["regions"][:2])
    assert paint["regions"][2:] == old["regions"][2:]
    assert allocation_support.paint_source(old, prior) is old
    assert allocation_support.paint_source(old, None) is old


@pytest.mark.parametrize(
    "change",
    [
        "stage",
        "page",
        "mode",
        "exposed",
        "sparse",
        "role",
        "alternate",
        "wall",
        "targeted",
        "function",
        "maritime",
        "held",
        "local_block",
        "core",
        "missing",
        "failed",
        "attribute_failure",
        "foreign",
        "region",
        "reassigned",
        "kind",
        "peer",
        "duplicate",
        "placement",
        "assignment",
        "instance",
        "incomplete",
        "disputed",
        "moved",
        "mixed_header",
        "header_chrome",
        "body",
        "stolen",
        "no_entry",
        "ownership",
        "disputed_ownership",
        "header",
        "group",
        "group_only",
        "no_heading",
        "different_groups",
        "swapped",
        "column",
        "conflict",
        "body_only",
        "unconfirmed",
        "unsafe_id",
        "masked",
        "empty_claim",
        "measured_empty",
        "active_empty",
        "empty_anchor",
        "cross_table",
        "external_citation",
        "sibling_claim",
        "track",
        "assignment_peer",
        "no_prior",
        "held_primary",
        "header_below",
        "beside",
        "negative",
        "ordinal",
        "heading_absence",
    ],
)
def test_vetoes_return_original_closure_without_grant(packet, change):
    p, m, o, row, _, proof, lost, review, sources = packet
    head, body, _, other = m["semantic"]["regions"]
    d = review["decisions"]
    cargo = d["tables"]["cargo"]
    peer = d["tables"]["container"]
    t = proof["tables"]["tracks"]
    c = proof["cells"]
    if change == "stage":
        p["role"] = "R"
    elif change == "ordinal":
        p["page_index"] = 1
    elif change == "page":
        p["page_role"] = "legal_terms"
    elif change == "mode":
        p["transport"] = "air"
    elif change == "exposed":
        p["stratum"] = "exposed"
    elif change == "sparse":
        p["stratum"] = "sparse_review"
    elif change == "role":
        m["semantic"]["page_role"]["status"] = "disputed"
    elif change == "alternate":
        o["alternate"] = dict(changes=[{}])
    elif change == "wall":
        proof["wall"] = dict(resolved=True)
    elif change == "targeted":
        m["targeted"] = dict(focus=True)
    elif change == "function":
        proof["function"] = dict(first=True)
    elif change == "maritime":
        proof["maritime"] = {}
    elif change == "held":
        o["scope"]["blocks"] = ["page_role_evidence"]
    elif change == "local_block":
        c["blockers"] = ["compound_table_anchor"]
    elif change == "core":
        c["page_objections"].append("unresolved_core/cargo_canvas")
    elif change == "missing":
        d["missing"] = [{}]
    elif change == "failed":
        sources.checks[address(row)]["errors"] = ["error"]
    elif change == "attribute_failure":
        review["errors"] = ["error"]
    elif change == "foreign":
        d["regions"][1]["line_ids"].append(4)
    elif change == "region":
        cargo["region_id"] = "R02"
    elif change == "reassigned":
        body["second"]["semantic_role"] = "container_schedule_band"
    elif change == "kind":
        head["second"]["region_kind"] = "freight_table"
    elif change == "peer":
        other["second"]["peer"] = "R01"
    elif change == "duplicate":
        other["second"]["semantic_role"] = "cargo_canvas"
    elif change == "placement":
        m["semantic"]["spans"][3]["placement_status"] = "disputed"
    elif change == "assignment":
        m["semantic"]["spans"][3]["second"] = None
    elif change == "instance":
        body["second"]["instance"] = "compound"
    elif change == "incomplete":
        c["unknown_slots"] = ["R01"]
    elif change == "disputed":
        c["disputed_roles"] = ["R02"]
    elif change == "moved":
        m["allocation"]["allocation_px"]["R01"] = []
    elif change == "mixed_header":
        d["regions"][0]["basis"] = "mixed"
    elif change == "header_chrome":
        d["regions"][0]["static_chrome_kind"] = None
    elif change == "body":
        d["regions"][1]["basis"] = "compound"
    elif change == "stolen":
        d["regions"][3]["line_ids"].append(3)
    elif change == "no_entry":
        cargo["line_ids"] = [0, 1, 2]
    elif change == "ownership":
        o["local"]["owners"]["spans"][3]["layout_supported"] = False
    elif change == "disputed_ownership":
        m["semantic"]["spans"][3]["ownership_status"] = "disputed"
    elif change == "header":
        o["local"]["owners"]["spans"][1]["kind"] = "notice"
    elif change == "group":
        cargo["groups"] = None
    elif change == "group_only":
        cargo["groups"] = [[0]]
    elif change == "no_heading":
        cargo["line_ids"] = [3]
    elif change == "different_groups":
        cargo["groups"] = [[0], [1, 2]]
    elif change == "swapped":
        p["regions"][0]["region_kind"] = "cargo_canvas"
    elif change == "column":
        t["cargo"]["observation_status"] = "disputed_groups"
    elif change == "conflict":
        t["cargo"]["attribute_conflicts"] = ["different_groups"]
    elif change == "body_only":
        cargo["headings"] = False
    elif change == "unconfirmed":
        cargo["present"] = None
    elif change == "unsafe_id":
        p["diagnostics"]["conflicting_native_ids"] = [1]
    elif change == "masked":
        c["reasons"]["R02"].append("compound")
    elif change == "empty_claim":
        peer["present"] = True
    elif change == "measured_empty":
        t["container"]["measured_fields"] = 1
    elif change == "active_empty":
        p["container_columns"] = [{}]
    elif change == "empty_anchor":
        t["container"]["region_ids"] = ["R01"]
    elif change == "cross_table":
        d["tables"]["freight"]["line_ids"].append(3)
    elif change == "external_citation":
        cargo["line_ids"].append(4)
    elif change == "sibling_claim":
        d["tables"]["freight"]["region_id"] = "R01"
    elif change == "track":
        proof["tables"]["blocked_tracks"].append("cargo")
    elif change == "assignment_peer":
        m["semantic"]["spans"][-1]["second"]["region_id"] = "R01"
    elif change == "no_prior":
        lost.remove("R02")
    elif change == "held_primary":
        lost.add("R03")
    elif change == "header_below":
        o["screen"]["boxes"]["R01"][3] = 0.5
    elif change == "beside":
        o["screen"]["boxes"]["R02"][0] = 0.95
    elif change == "negative":
        t["container"]["source_warnings"] = ["unresolved"]
    elif change == "heading_absence":
        t["container"]["attribute_conflicts"] = ["heading_disagreement"]
    else:
        raise AssertionError(change)
    before = encode(proof)
    assert _both(packet) == lost
    assert before == encode(proof)


def test_replayed_ink_veto_keeps_both_cells_erased(monkeypatch, packet):
    def blocked(p, m, o, page, excluded):
        return _physical(p, m, o, page, excluded | {"R01"})

    monkeypatch.setattr(local_isolation, "isolate", blocked)
    assert _both(packet) == packet[6]
    assert "cargo_components" not in packet[5]


def test_detached_measurements_rejected(packet):
    packet[2]["local"]["columns"]["tables"]["cargo"]["body_id"] = None
    with pytest.raises(ValueError, match="Detached cargo anchors"):
        cargo_components.after(*packet)


@pytest.mark.parametrize("field", sorted(set(masks.REGION) - set(local_targets.TYPES)))
def test_no_extra_attribute_allowed_on_pair(packet, field):
    _both(packet)
    proof = packet[5]
    cells = proof["cells"]
    data = _payload()
    cargo_components.restrict(cells, data)
    token = data["regions"][0]
    token["mask"][field] = True
    token["values"][field] = 1
    with pytest.raises(ValueError, match="Unverified cargo field"):
        component_scope.validate(cells, data)
    with pytest.raises(ValueError, match="Expanded cargo grant"):
        allocation_support.paint_source(data, proof)
