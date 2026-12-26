"""Conservation and source challenges for the targeted V2 reprocessing."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_supervision.store import encode, sha
from scripts.r38_v2 import coverage, freight_review, project, readback, refinement, review_evidence
from scripts.r38_v2.claims import Claim


def target(role="port_loading", kind=None):
    raw = project.base(None, ["R01"])
    raw["region"]["R01"].update(
        semantic_role=role, region_kind=kind, x1=0.1, x2=0.4, y1=0.2, y2=0.6
    )
    project.apply(raw, [], "conditional")
    return project.pack(raw, "conditional")


def test_review_integrity(monkeypatch, tmp_path):
    t = target()
    page = SimpleNamespace(key=("a" * 64, 0), manifest=dict(raster_sha256="b", proposal_sha256="c"))
    row = dict(
        sha256=page.key[0],
        page_index=0,
        rid="R01",
        case="L1",
        **page.manifest,
        slot_sha256=sha(encode(t["regions"][0]["values"])),
        visual=[1, 1],
    )
    raw = encode(row)
    path = tmp_path / "local.jsonl"
    path.write_bytes(raw)
    monkeypatch.setattr(review_evidence, "DIRECTORY", tmp_path)
    review_evidence._load.cache_clear()
    assert next(iter(review_evidence.observations(page, t, "local", sha(raw))))[0] == row
    w = review_evidence.receipt(row)
    assert review_evidence.bound(page, "R01", w, "local", sha(raw)) == row
    with pytest.raises(ValueError, match="Changed visual"):
        review_evidence.bound(page, "R01", dict(w, case="L2"), "local", sha(raw))
    with pytest.raises(ValueError, match="Unbound"):
        list(review_evidence.observations(page, target("port_discharge"), "local", sha(raw)))
    path.write_bytes(raw * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        review_evidence._load("local", sha(raw * 2))
    review_evidence._load.cache_clear()
    with pytest.raises(ValueError):
        review_evidence._load("local", sha(raw))


@pytest.mark.parametrize(
    "role,old,design,heads,new",
    [
        ("freight_charges", "freight_table", "grid", 2, "freight_table"),
        ("freight_charges", "freight_table", "grid", 1, "freight_unspecified"),
        ("freight_payable", "freight_table", "grid", 3, "freight_unspecified"),
        ("declared_value", "freight_table", "panel", 0, "freight_unspecified"),
        ("freight_payable", "freight_table", "list", 0, "freight_list"),
        ("freight_payable", "freight_table", None, 0, "freight_unspecified"),
        ("freight_totals", None, "panel", 0, "freight_panel"),
        ("freight_charges", None, "panel", 2, None),
        ("freight_charges", None, None, 0, None),
    ],
)
def test_local_structure_never_supplies_a_page_control(role, old, design, heads, new):
    t = target(role, old)
    v = t["regions"][0]["values"]
    assert freight_review._decision(v, design, heads, True) == new
    if old is None:
        assert freight_review._decision(v, design, heads, False) is None
        v["kind_family"] = "field_box"
        assert freight_review._decision(v, design, heads, True) is None
    assert t["conditioning"]["values"]["has_freight_table"] is None


def test_freight_disagreement_and_conflicting_grid():
    r = dict(visual=["list", "panel"], answers=dict(freight=dict(status="answered", answer="list")))
    assert freight_review._design(r) is None
    r["visual"][1] = "list"
    assert freight_review._design(r) == "list"
    r["answers"]["freight"]["status"] = "incomplete"
    assert freight_review._design(r) is None
    grid = target("freight_charges", "freight_table")
    refinement._consistency(grid)
    grid["conditioning"]["values"]["has_freight_table"] = False
    with pytest.raises(ValueError, match="Verified grid"):
        refinement._consistency(grid)
    grid["tables"]["freight"][0]["values"]["used"] = True
    with pytest.raises(ValueError, match="Opposed"):
        refinement._consistency(grid)


def test_allocation_and_review_cannot_edit_known_labels():
    t = target()
    before = deepcopy(t)
    change = (
        "field_review",
        Claim(("region", "R01", "region_kind"), "route_box", "focused_field", {"audit": True}),
    )
    with pytest.raises(ValueError, match="Repeated"):
        refinement._combine(t, "conditional", [change, change])
    assert t == before
    with pytest.raises(ValueError, match="exceed"):
        refinement._combine(t, "localized", [change])
    changes = refinement._combine(t, "conditional", [change])
    assert readback._verify_claim(changes[0], "conditional") == change[1].path
    assert t["regions"][0]["values"]["kind_family"] == "field_box"
    assert coverage.metrics(t)["positioned_specific"] == 1
    assert coverage.metrics(before)["positioned_one_type"] == 1
    with pytest.raises(ValueError, match="exceed"):
        refinement._combine(t, "conditional", [change])


def test_table_evidence_does_not_authorize_absence_or_body():
    for field, v, rule in (("used", False, "positive_header_band"), ("body", True, "band_stroke")):
        with pytest.raises(ValueError):
            refinement.authorize(
                "band_review", rule, ("table", "cargo", "0", field), "conditional", None, v
            )


def test_cargo_edge_retirement_requires_a_consistent_bound():
    t = target("cargo_canvas", "cargo_canvas")
    t["regions"][0]["values"]["y1"] = None
    t["regions"][0]["mask"]["y1"] = False
    t["bounds"] = {"R01": {"y1": 0.3}}

    def claims(value):
        return [
            (
                "cargo_review",
                Claim(("region", "R01", "y1"), value, "cargo_pair_review", {"proof": 1}),
            )
        ]

    with pytest.raises(ValueError, match="contradicts"):
        refinement._combine(t, "conditional", claims(0.35))
    assert t["bounds"]["R01"]["y1"] == 0.3
    assert refinement._combine(t, "conditional", claims(0.29))[0]["retired_bound"] == 0.3
    assert not t["bounds"] and t["regions"][0]["values"]["border_top"] is None


def test_repeat_and_previous_objections_veto_promotions():
    r = dict(second=dict(instance="primary"), canonical_mask="proposed")
    o = dict(screen=dict(cardinality=dict(unresolved_instances=[])))
    assert review_evidence.isolated(o, r, "R01")
    r["second"]["instance"] = "repeat"
    assert not review_evidence.isolated(o, r, "R01")
    r["second"]["instance"] = "primary"
    o["cell_history"] = dict(blocked_regions=[], attempts=[dict(center_objections={"R01": 1})])
    assert not review_evidence.isolated(o, r, "R01")
    span = dict(
        first=dict(region_id="R01"),
        second=dict(region_id="R02"),
        placement_status="matched_proposal",
    )
    assert not review_evidence.assigned([span], "R01")
