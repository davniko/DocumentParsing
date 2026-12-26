"""Private-data-free checks of the local re-certification boundaries."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_independent_types import _review
from test_r38_independent_types import case as case
from test_r38_v2_held import cover as cover
from test_r38_v2_held import sample as sample

from scripts.r38_refine import masks
from scripts.r38_supervision.store import address, encode, sha
from scripts.r38_v2 import contract as c
from scripts.r38_v2 import local_recovery as lr
from scripts.r38_v2.claims import Claim


def _targets(regions):
    def blank(schema):
        return masks.token(dict.fromkeys(schema), schema)

    slots = []
    for supplied in regions.values():
        values = dict.fromkeys(c.REGION) | supplied
        for child, parent, lookup in c.FAMILIES:
            values[parent] = lookup.get(values[child])
        slots.append(masks.token(values, c.REGION))
    return dict(
        region_order=list(regions),
        regions=slots,
        page=blank(c.PAGE),
        conditioning=blank(c.CONTROL),
        bounds={},
        tables={name: [blank(c.COLUMN) for _ in range(masks.TRACK_COUNT)] for name in c.TABLES},
    )


def _held(cover, monkeypatch):
    cover.ml = None
    cover.proposal["diagnostics"].setdefault("conflicting_native_ids", [])
    cover.measurement["allocation"].setdefault("allocation_px", {})
    monkeypatch.setattr(lr.independent_boxes, "_snaps", lambda *a: [])
    return _targets({"R07": dict(semantic_role="port_loading", region_kind="route_box")})


def test_held_replay_changes_only_complete_position(cover, monkeypatch):
    targets = _held(cover, monkeypatch)
    before = deepcopy(targets)
    scope, changes = lr.recover(cover, targets, "types_only")
    assert scope == "allocations" and [v["path"][-1] for v in changes] == list(masks.XY)
    c.validate(targets, scope)
    assert len({encode(v["witness"]) for v in changes}) == 1
    assert b"PRIVATE ENTRY" not in encode(changes)
    assert b"PORT OF LOADING" not in encode(changes)
    for event in changes:
        _, rid, field = event["path"]
        assert rid == "R07" and event["rule"] == "isolated_named_allocation"
        assert event["before"] is None and event["after"] == event["witness"]["coordinates"][field]
        assert event["witness"]["native_ids"] == [120, 121]
        assert "retired_bound" not in event
        targets["regions"][0]["values"][field] = None
        targets["regions"][0]["mask"][field] = False
    assert targets == before


@pytest.mark.parametrize("defect", ["wrong_type", "wrong_grant", "missing_position", "preexisting"])
def test_changed_held_proof_or_input_fails_without_partial_update(cover, monkeypatch, defect):
    targets = _held(cover, monkeypatch)
    if defect == "wrong_type":
        targets["regions"][0]["values"]["semantic_role"] = "port_discharge"
        targets["regions"][0]["values"]["role_family"] = "destination"
    elif defect == "wrong_grant":
        targets["region_order"] = ["R06"]
    elif defect == "preexisting":
        targets["regions"][0]["values"]["x1"] = 0
        targets["regions"][0]["mask"]["x1"] = True
    before = deepcopy(targets)
    with pytest.raises(ValueError):
        if defect == "missing_position":
            lr._apply(
                targets, "types_only", [Claim(("region", "R07", "x1"), 0.1, lr._BOX_RULE, {})]
            )
        else:
            lr.recover(cover, targets, "types_only")
    assert targets == before


@pytest.mark.parametrize("failed_step", [1, 2])
def test_both_alignment_replays_required(cover, monkeypatch, failed_step):
    targets = _held(cover, monkeypatch)
    calls = []

    def snaps(*args):
        calls.append(args[-1])
        return None if len(calls) == failed_step else []

    monkeypatch.setattr(lr.independent_boxes, "_snaps", snaps)
    before = deepcopy(targets)
    assert lr.recover(cover, targets, "types_only") == ("types_only", [])
    assert len(calls) == 2 and all("R07" not in removed for removed in calls)
    assert targets == before


def test_allocation_keeps_untouched_type_peer():
    targets = _targets(
        {
            "R07": dict(semantic_role="port_loading", region_kind="route_box"),
            "R02": dict(semantic_role="consignee", region_kind="party_box"),
        }
    )
    prior = deepcopy(targets["regions"][1])
    claims = [
        Claim(("region", "R07", f), v, lr._BOX_RULE, {"title_id": 0})
        for f, v in zip(masks.XY, [0.1, 0.2, 0.4, 0.5], strict=True)
    ]
    scope, events = lr._apply(targets, "types_only", claims)
    assert scope == "allocations" and len(events) == 4
    assert targets["regions"][1] == prior
    assert not targets["bounds"]
    c.validate(targets, scope)


@pytest.fixture
def compound(case, monkeypatch):
    p, m, o = case.p, case.m, case.o
    attr = _review(case)
    attr.update(previous_attempt=None)
    attr["binding"]["attempt"] = 1
    for region in attr["decisions"]["regions"]:
        region["line_ids"] = [80, 81] if region["id"] == "R05" else []
    attr["decisions"]["regions"][0]["basis"] = "compound"
    p["reader_errors"] = []
    p["page_role"] = "cover_bl"
    o["scope"].update(page_role="cover_bl", blocks=[])
    cell = dict(
        call_id="pair",
        errors=[],
        training_approved=False,
        previous_attempt=None,
        decisions=dict(page_role="cover_bl"),
        binding=dict(attr["binding"]),
    )
    m["semantic"]["refs"]["review_sha256"] = sha(encode(cell))
    case.q["unresolved"] = False
    case.row.update(measurement={}, use="bill", split="train", warnings=[])
    event = case.independent["R05"]
    event["reason"] = "independent_enclosure_after_physical_veto"
    event["evidence"].update(
        prior_veto="alignment_changed",
        enclosure=dict(
            method="separate_compound", compounds=["R01"], excluded=["R01", "R02"], cited=[80, 81]
        ),
    )
    cells = dict(
        page_objections=["compound_table_anchor"],
        blockers=[],
        independent_primaries=["R05"],
        reasons={},
        blocked_regions=["R01", "R02"],
    )
    case.proof["cells"] = cells
    targets = _targets({"R05": event["coordinates"]})
    parent = masks.token(dict.fromkeys(masks.REGION) | event["coordinates"], masks.REGION)
    pg = SimpleNamespace(
        key=address(case.row),
        manifest=case.row,
        proposal=p,
        measurement=m,
        observation=o,
        native=case.page,
        index=dict(scope="local", trace=dict(sha256="trace")),
        local_index=dict(scope="local"),
        ml=dict(
            field_supervision_approved=True,
            **dict.fromkeys(c.DENIED, False),
            scope_sha256="trace",
            proposal_sha256=p["proposal_sha256"],
            targets=dict(region_order=["R05"], regions=[parent]),
        ),
        ml_trace=dict(
            diagnostics={"type_veto": {"R05": ["attribute_inventory"]}},
            observations=dict(independent=deepcopy(case.independent)),
        ),
        local_trace=dict(proof=case.proof),
        local=dict(targets=case.data),
        cell=cell,
        attribute=attr,
    )
    hulls = {"R01": [0, 0, 100, 100], "R05": [0, 100, 200, 200]}
    monkeypatch.setattr(lr.cell_scope, "analyze", lambda *args: cells)
    monkeypatch.setattr(lr.component_scope, "isolate", lambda *args: cells)
    monkeypatch.setattr(lr.track_scope, "_links", lambda *args: (None, None, {}))
    monkeypatch.setattr(lr.defect_scope, "_envelopes", lambda *args: hulls)
    monkeypatch.setattr(lr.printing, "_assignments", lambda *args: ({}, set()))
    monkeypatch.setattr(lr.allocation_support, "prepare", lambda *args: None)
    monkeypatch.setattr(lr.independent_enclosures, "analyze", lambda *args, **kw: case.independent)
    return pg, targets, hulls


def test_compound_replay_keeps_position_and_type_pairs_together(compound):
    pg, targets, _ = compound
    before = encode((pg.measurement, pg.observation, pg.attribute, pg.local_trace, pg.ml_trace))
    scope, changes = lr.recover(pg, targets, "conditional")
    assert scope == "conditional" and len(changes) == 2
    assert {e["path"][-1]: e["after"] for e in changes} == dict(
        semantic_role="shipper", region_kind="party_box"
    )
    assert all(
        e["before"] is None
        and e["rule"] == "independent_compound_types"
        and e["provider"] == "local_recovery"
        for e in changes
    )
    w = changes[0]["witness"]
    assert w == changes[1]["witness"]
    assert w["enclosure_sha256"] == sha(encode(pg.ml_trace["observations"]["independent"]["R05"]))
    assert w["native_ids"] == [80, 81] and w["compounds"] == ["R01"]
    assert targets["regions"][0]["values"]["kind_family"] == "field_box"
    assert b"Shipper:" not in encode(changes)
    assert (
        encode((pg.measurement, pg.observation, pg.attribute, pg.local_trace, pg.ml_trace))
        == before
    )


@pytest.mark.parametrize(
    "defect",
    [
        "localized",
        "not_cover",
        "cell_retry",
        "attribute_retry",
        "invalid",
        "errata",
        "missing",
        "unsafe",
        "same_role",
        "overlap",
        "cited_elsewhere",
        "no_entry",
        "partial",
        "history",
        "disputed",
        "unresolved",
        "different_veto",
    ],
)
def test_unrelated_compound_is_a_narrow_exception(compound, defect):
    pg, targets, hulls = compound
    scope = "conditional"
    if defect == "localized":
        scope = "localized"
    elif defect == "not_cover":
        pg.manifest["role"] = "R"
    elif defect == "cell_retry":
        pg.cell["binding"]["attempt"] = 2
    elif defect == "attribute_retry":
        pg.attribute["binding"]["attempt"] = 2
    elif defect == "invalid":
        pg.attribute["errors"] = ["cell_basis"]
    elif defect == "errata":
        pg.attribute["decisions"]["regions"][2]["basis"] = "fragment"
    elif defect == "missing":
        pg.attribute["decisions"]["missing"] = [{}]
    elif defect == "unsafe":
        pg.manifest["warnings"].append("visual:cropped")
    elif defect == "same_role":
        pg.measurement["semantic"]["regions"][0]["second"]["semantic_role"] = "shipper"
    elif defect == "overlap":
        hulls["R01"][3] += 1
    elif defect == "cited_elsewhere":
        pg.attribute["decisions"]["regions"][0]["line_ids"] = [81]
    elif defect == "no_entry":
        pg.proposal["regions"][4]["clerk_line_ids"] = []
    elif defect == "partial":
        pg.attribute["decisions"]["regions"][4]["line_ids"] = [80]
    elif defect == "history":
        pg.local_trace["proof"]["cells"]["reasons"]["R05"] = ["prior"]
    elif defect == "disputed":
        pg.local_trace["proof"]["cells"]["blocked_regions"].append("R05")
    elif defect == "unresolved":
        pg.measurement["semantic"]["regions"][4]["unresolved"] = True
    else:
        pg.ml_trace["diagnostics"]["type_veto"]["R05"].append("contrary_attribute")
    before = encode(targets)
    assert lr.recover(pg, targets, scope) == (scope, [])
    assert encode(targets) == before


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_title",
        "parent",
        "binding",
        "event",
        "overlay",
        "earlier_position",
        "ineligible",
        "source_position",
        "source_permission",
    ],
)
def test_disconnected_compound_claim_errors_are_atomic(compound, defect):
    pg, targets, _ = compound
    if defect == "wrong_title":
        pg.native["ocr_lines"][80]["text"] = "Importer"
    elif defect == "parent":
        pg.ml["scope_sha256"] = "other"
    elif defect == "binding":
        pg.cell["call_id"] = "other"
    elif defect == "event":
        pg.ml_trace["observations"]["independent"]["R05"]["evidence"]["prior_veto"] = "other"
    elif defect == "overlay":
        slot = targets["regions"][0]
        slot["values"]["semantic_role"] = "shipper"
        slot["mask"]["semantic_role"] = True
    elif defect == "earlier_position":
        targets["regions"][0]["values"]["x1"] = 0.08
    elif defect == "source_position":
        pg.ml["targets"]["regions"][0]["values"]["x1"] = 0.09
    elif defect == "source_permission":
        pg.ml["transfer_approved"] = True
    else:
        pg.manifest["split"] = "val"
    before = encode(targets)
    with pytest.raises(ValueError):
        lr.recover(pg, targets, "conditional")
    assert encode(targets) == before
