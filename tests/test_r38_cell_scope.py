from copy import deepcopy

import pytest

from scripts.r38_refine import cardinality, cell_scope


def case(roles, *, page="F", instances=None, change=None, moved=False):
    regions = []
    types = {"region_kind": "ref_box", "orientation": "horizontal"}
    for i, role in enumerate(roles):
        rid = f"R{i + 1:02d}"
        fields = {**types, "semantic_role": role}
        second = {
            **fields,
            "instance": (instances or {}).get(rid, "primary"),
            "peer": None,
            **(change or {}).get(rid, {}),
        }
        regions.append(dict(first=fields, region_id=rid, second=second))
    sem = {"regions": regions, "spans": []}
    if moved:
        sem["spans"].append(
            dict(
                placement_status="disputed",
                first=dict(region_id="R04"),
                second=dict(region_id="R05"),
            )
        )
    p = dict(regions=[dict(id=r["region_id"]) for r in regions], role=page)
    return (
        p,
        dict(semantic=sem, targeted=None),
        dict(screen=dict(cardinality=cardinality.analyze(sem))),
    )


BASE = ["shipper", "consignee", "cargo_canvas", "booking_ref", "other_static_box"]


def test_no_kind_inference_and_explicit_nulls():
    p, m, o = case(
        BASE, change={"R04": {"region_kind": None}, "R05": {"semantic_role": "margin_sidebar"}}
    )
    cells = cell_scope.analyze(p, m, o, None)
    assert not cells["blockers"] and not cells["blocked_regions"]
    assert cells["disputed_roles"] == ["R05"]
    assert cells["disputed_kinds"] == ["R04"]
    data = dict(
        region_order=[r["id"] for r in p["regions"]],
        regions=[dict(mask=dict(semantic_role=False, region_kind=False)) for _ in BASE],
    )
    cell_scope.validate(cells, data)
    for i, name in ((3, "region_kind"), (4, "semantic_role")):
        wrong = deepcopy(data)
        wrong["regions"][i]["mask"][name] = True
        with pytest.raises(ValueError, match="Disputed"):
            cell_scope.validate(cells, wrong)


@pytest.mark.parametrize("role", sorted(cardinality.CORE))
@pytest.mark.parametrize("defect", ["role", "kind", "compound", "missing", "extra"])
def test_any_core_conflict_holds(role, defect):
    roles = BASE.copy()
    i = roles.index(role)
    rid = f"R{i + 1:02d}"
    if defect == "missing":
        roles[i] = "margin_sidebar"
    if defect == "extra":
        roles.append(role)
    change = {
        "role": dict(semantic_role="other_static_box"),
        "kind": dict(region_kind="party_box"),
        "compound": dict(instance="compound"),
    }
    p, m, o = case(roles, change={rid: change.get(defect, {})})
    cap = cell_scope.analyze(p, m, o, None)
    assert "unresolved_core/" + role in cap["blockers"]
    with pytest.raises(ValueError, match="page defect"):
        cell_scope.validate(cap, {})


@pytest.mark.parametrize("issue", ["fragment", "artifact", "compound", "unresolved"])
def test_individual_cell_boundaries(issue):
    c = cell_scope.analyze(*case(BASE, instances={"R04": issue}), None)
    if issue in {"fragment", "artifact"}:
        assert "instance_" + issue in c["blockers"]
    else:
        assert c["blocked_regions"] == ["R04"] and not c["blockers"]


def test_competing_compound_and_table_and_repetition():
    assert (
        "multiple_compounds"
        in cell_scope.analyze(*case(BASE, instances={"R04": "compound", "R05": "compound"}), None)[
            "blockers"
        ]
    )
    assert (
        "compound_table_anchor"
        in cell_scope.analyze(*case([*BASE, "cargo_header"], instances={"R06": "compound"}), None)[
            "blockers"
        ]
    )
    assert (
        "unlocalized_or_core_compound"
        in cell_scope.analyze(*case([*BASE, None], instances={"R06": "compound"}), None)["blockers"]
    )
    z = cell_scope.analyze(*case([*BASE, "booking_ref"]), None)
    assert set(z["blocked_regions"]) == {"R04", "R06"}
    assert "unresolved_semantic_repetition" in z["local_only_reasons"]
    assert "unresolved_type_cap" not in z["local_only_reasons"]


def test_moved_lines_and_corrupted_census():
    p, m, o = case(BASE, moved=True)
    z = cell_scope.analyze(p, m, o, None)
    assert set(z["blocked_regions"]) == {"R04", "R05"}
    data = dict(
        region_order=[r["id"] for r in p["regions"]],
        regions=[dict(mask={"x1": True}) for _ in BASE],
    )
    with pytest.raises(ValueError, match="Contaminated"):
        cell_scope.validate(z, data)
    o["screen"]["cardinality"]["unknown_slots"].append("R05")
    with pytest.raises(ValueError, match="census"):
        cell_scope.analyze(p, m, o, None)


@pytest.mark.parametrize("defect", ["compound", "extra", "fragment", "missing"])
def test_late_attribute_defect(defect):
    d = dict(regions=[dict(id="R04", basis=defect)], missing=defect == "missing")
    z = cell_scope.analyze(*case(BASE), d)
    if defect == "compound":
        assert "attribute_compound" in z["local_only_reasons"] and z["blocked_regions"] == ["R04"]
    else:
        assert z["blockers"]
