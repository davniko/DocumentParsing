"""Synthetic primary rosters and masked observations. No private inputs."""

from copy import deepcopy

import pytest
from test_r38_layout_targets import payload, put
from test_r38_occurrence import BACK, FACE, REF, VAL
from test_r38_occurrence import inventory as inventory

from scripts.r38_refine import bill_coverage as bc
from scripts.r38_refine import masks
from scripts.r38_supervision.store import encode

_DEV = ("k", 0)
_CORE = ("shipper", "consignee", "cargo_canvas")
_BOX = dict(x1=0.1, y1=0.2, x2=0.4, y2=0.6)


def _data(roles, *, boxes=(), complete=False):
    d = payload()
    d["region_order"] = [f"R{i + 1:02d}" for i in range(len(roles))]
    for i, role in enumerate(roles):
        tok = d["regions"][i]
        if role:
            put(tok, semantic_role=role, region_kind="party_box")
        if i in boxes:
            put(tok, **_BOX)
        if complete:
            put(
                tok,
                orientation="horizontal",
                fill_style="none",
                caption_h_norm=0,
                n_static_lines_bucket="0",
                static_chrome_kind="none",
                caption_placement="none",
                **{"border_" + side: "none" for side in masks.SIDES},
            )
    return masks.validate(d)


@pytest.fixture
def sample(inventory):
    s, manifest, _ = inventory
    for k, member in s.members.items():
        doc = s.docs[member["pdf_id"]]
        member["complete_primary_sequence"] = doc["sequence_observed"] and all(
            q["artwork"] == "primary" for q in doc["pages"]
        )
        manifest[k]["annotation_holds"] = member["annotation_holds"]
    inputs = {
        FACE: ("base", _data(_CORE, boxes=(0, 1, 2), complete=True)),
        BACK: ("local", _data(("legal_col_1", None), boxes=(1,))),
        _DEV: ("local", _data((*_CORE, None), boxes=(0, 1))),
    }
    for k, (_, d) in inputs.items():
        s.proposals[k]["regions"] = [{"id": name} for name in d["region_order"]]
    return s, manifest, inputs


def _run(sample):
    s, manifest, inputs = sample
    before = deepcopy((manifest, inputs))
    report = bc.Report(s)
    for k in reversed(manifest):
        scope, data = inputs.get(k, ("held", None))
        report.observe(k, s.proposals.get(k), manifest[k], data, scope=scope)
    out = report.export()
    assert out == report.export() and before == (manifest, inputs)
    assert out["training_approved"] is out["transfer_approved"] is False
    assert not any(v in encode(out) for v in (b"proposal-", b"record-", b"private-"))
    return out


def test_merged_bill_scope_and_sequence_only_positions(sample):
    result = _run(sample)
    raw = result["inventory"]
    assert (raw["documents"], raw["primary"], raw["occurrences"]) == (8, 10, 12)
    assert raw["repeat"] == raw["reserved"] == raw["documents_with_alias"] == 1
    assert raw["verified_whole_bills"] == 0
    c = result["breakdown"]["eligible"]
    base, local, joint = (c[k]["tiers"]["issued"] for k in ("base", "local", "combined"))
    assert c["available"] == joint
    assert base["bill_starts"] == 1 and base["all_primary"] == 0
    assert local["bills_touched"] == 2 and local["bill_starts"] == 1
    assert joint["pages"] == 3 and joint["bill_starts"] == joint["all_primary"] == 2
    assert joint["all_primary_no_alias"] == joint["all_primary_multipage"] == 1
    assert joint["repeat_occurrences"] == joint["reserved_occurrences"] == joint["terms"] == 1
    assert joint["face_source_pdfs"] == joint["shipment_groups"] == 2
    assert c["held"]["pages"] == 0
    assert result["breakdown"]["lane/known_form"]["local"]["tiers"]["issued"]["bill_starts"] == 0
    assert result["breakdown"]["split/train"] == c


def test_same_cell_intersection_and_distinct_core_roles(sample):
    section = _run(sample)["breakdown"]["eligible"]["combined"]
    f = section["tiers"]
    assert f["typed"]["pages"] == f["box"]["pages"] == 3
    assert f["typed_box"]["pages"] == 2
    assert f["typed_box"]["terms"] == 0
    assert f["core_typed"]["pages"] == 2 and f["core_typed_box"]["pages"] == 1
    assert f["complete"]["pages"] == f["typed_box_print"]["pages"] == 1
    assert f["all_proposed_typed_box"]["pages"] == f["all_proposed_complete"]["pages"] == 1
    assert f["joint_approved"]["pages"] == 0
    assert section["cells"]["erased_or_unknown"] == 1
    assert section["cells_by_role"]["F"]["typed_box"] == 5
    sample[2][FACE] = "base", _data(("shipper", "shipper", "cargo_canvas"), boxes=(0, 1, 2))
    assert (
        _run(sample)["breakdown"]["eligible"]["combined"]["tiers"]["core_typed_box"]["pages"] == 0
    )


def test_all_proposed_needs_erased_cell_and_any_excludes_control_only(sample):
    sample[2][_DEV] = "local", _data((*_CORE, None), boxes=(0, 1, 2))
    sample[2][BACK] = "local", _data((None, None))
    f = _run(sample)["breakdown"]["eligible"]["local"]["tiers"]
    assert f["issued"]["pages"] == 2 and f["any"]["pages"] == 1
    assert f["core_typed_box"]["pages"] == 1 and f["all_proposed_typed_box"]["pages"] == 0


def test_held_sibling_counted_against_document_denominator(sample):
    sample[2].pop(BACK)
    c = _run(sample)["breakdown"]["eligible"]
    assert c["held"]["pages"] == 1 and c["held"]["terms"] == 1
    assert c["combined"]["tiers"]["issued"]["all_primary"] == 1
    assert c["combined"]["tiers"]["issued"]["bill_starts"] == 2
    assert c["combined"]["cells_by_role"]["L"]["typed"] == 0


def test_joint_requires_explicit_approval_with_verified_gaps(sample):
    row = sample[1][FACE]
    row.update(route="joint", joint_gaps=[])
    assert _run(sample)["breakdown"]["eligible"]["base"]["tiers"]["joint_approved"]["pages"] == 0
    row.update(training_approved=True)
    assert _run(sample)["breakdown"]["eligible"]["base"]["tiers"]["joint_approved"]["pages"] == 1
    row.update(joint_gaps=None)
    with pytest.raises(ValueError, match="observation scope"):
        _run(sample)
    row.update(joint_gaps=[], blocks=["unresolved"])
    with pytest.raises(ValueError, match="observation scope"):
        _run(sample)


def test_multiple_bill_starts_in_one_source(sample):
    s, rows, inputs = sample
    extra = (FACE[0], 24)
    name = "private-second-bill"
    doc = s.docs[name] = deepcopy(s.docs[FACE[0]])
    item = doc["pages"][0]
    item.update(source_page_index=extra[1])
    doc.update(pdf_id=name, owner=list(extra), pages=[item], n_occurrences=1)
    m = s.members[extra] = deepcopy(s.members[FACE])
    m.update(pdf_id=name, owner=list(extra), page_index=extra[1], complete_primary_sequence=True)
    s.proposals[extra] = dict(s.proposals[FACE], source_page_index=extra[1])
    rows[extra] = dict(rows[FACE], pdf_id=name, page_index=extra[1])
    inputs[extra] = inputs[FACE]
    for key in ("pages", "documents", "occurrences"):
        s.meta["counts"][key] += 1
    f = _run(sample)["breakdown"]["lane/known_form"]["base"]["tiers"]["issued"]
    assert f["bills_touched"] == f["bill_starts"] == 2
    assert f["face_source_pdfs"] == f["face_shipment_groups"] == 1
    assert f["all_primary"] == 1


@pytest.mark.parametrize("key", [REF, VAL, ("l", 0), ("j", 0), ("d", 0), ("e", 0)])
def test_no_held_or_limited_scope_can_supply_data(sample, key):
    s, rows, _ = sample
    rows[key].update(route="review", source_decision="bill_measured", annotation_holds=[])
    with pytest.raises(ValueError):
        bc.Report(s).observe(key, s.proposals.get(key), rows[key], _data(_CORE), scope="local")


@pytest.mark.parametrize(
    "issue",
    ["scope", "missing", "duplicate", "identity", "proposal", "mask", "cell", "approval", "extra"],
)
def test_reject_detached_input_or_duplicate(sample, issue):
    s, rows, inputs = sample
    report = bc.Report(s)
    scope, data = inputs[FACE]
    row, p = rows[FACE], s.proposals[FACE]
    if issue == "scope":
        scope = "local"
    if issue == "missing":
        data = None
    if issue == "duplicate":
        report.observe(FACE, p, row, data, scope=scope)
    if issue == "identity":
        row["pdf_id"] = "private-other"
    if issue == "proposal":
        p["proposal_sha256"] = "private-wrong"
    if issue == "mask":
        data["regions"][0]["mask"]["x1"] = False
    if issue == "cell":
        p["regions"].pop()
    if issue == "approval":
        row["training_approved"] = True
    if issue == "extra":
        scope = "other"
    with pytest.raises(ValueError):
        report.observe(FACE, p, row, data, scope=scope)
    with pytest.raises(ValueError):
        report.export()


@pytest.mark.parametrize("issue", ["alias", "address", "inventory", "split", "unknown_lane"])
def test_roster_consistency(sample, issue):
    s, _, _ = sample
    if issue == "alias":
        s.docs[FACE[0]]["pages"][-1]["role"] = "R"
    if issue == "address":
        s.docs[FACE[0]]["pages"][-1]["source_page_index"] = FACE[1]
    if issue == "inventory":
        s.meta["counts"]["occurrences"] -= 1
    if issue == "split":
        s.members[BACK]["split"] = "val"
    if issue == "unknown_lane":
        s.members[FACE]["annotation_lane"] = "private-unknown"
    with pytest.raises(ValueError):
        bc.Report(s)
