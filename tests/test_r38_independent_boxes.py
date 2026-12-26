"""Private ML geometry controls on actual pixel-derived synthetic fixture cells."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_local_isolation import _pair

from scripts.r38_refine import independent_boxes as ib
from scripts.r38_refine import masks
from scripts.r38_supervision.store import encode, sha


def _claim(r):
    labels = {field: r[field] for field in ("semantic_role", "region_kind")}
    return dict(
        region_id=r["id"],
        canonical_mask="proposed",
        first_same_role=[],
        second_same_role=[],
        first=labels,
        second=dict(labels, peer=None, instance="primary"),
        fields=dict.fromkeys(labels, "matched_proposal"),
    )


@pytest.fixture(scope="module")
def observed():
    return _pair(white=False)


@pytest.fixture
def case(observed):
    p, m, o, page = deepcopy(observed)
    p["diagnostics"] = dict(nonblank_count=2, conflicting_native_ids=[])
    p["regions"][0]["semantic_role"] = "consignee"
    ids = ["R01", "R02"]
    spans = [
        dict(
            first=dict(region_id=rid),
            second=dict(region_id=rid),
            native_idx=i,
            placement_status="matched_proposal",
        )
        for i, rid in enumerate(ids)
    ]
    m["semantic"] = dict(
        refs={"call_id": "pair"}, regions=[_claim(r) for r in p["regions"]], spans=spans
    )
    m["targeted"] = None
    o["screen"]["cardinality"] = dict(unresolved_instances=[])
    o["local"]["owners"] = dict(captions=[{}, {}])
    row = dict(
        m,
        role=p["role"],
        use=p["use"],
        split=p["split"],
        annotation_holds=[],
        route="review",
        transfer_approved=False,
        source_decision="bill_measured",
        raster_sha256=p["raster_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        review_call_id="pair",
        attribute_call_id=None,
    )
    slot = masks.token(dict.fromkeys(masks.REGION), masks.REGION)
    data = dict(region_order=ids, regions=[deepcopy(slot), deepcopy(slot)])
    veto = dict(reason="interacting_geometry", peer="R01")
    proof = dict(
        erased=ids,
        target_sha256=sha(encode(data)),
        cells=dict(
            blockers=[],
            reasons={"R01": ["compound"]},
            blocked_regions=["R01"],
            disputed_roles=[],
            disputed_kinds=[],
            unknown_slots=[],
        ),
        tables=dict(
            blocked_regions=[], tracks={name: dict(region_ids=[]) for name in masks.TABLES}
        ),
        physical=[
            dict(
                proposal_sha256=p["proposal_sha256"],
                reasons={"R01": [dict(reason="requested")], "R02": [veto]},
            )
        ],
    )
    frame = SimpleNamespace(moved=set(), eligible=set(), boxes=deepcopy(o["screen"]["boxes"]))
    args = (p, m, o, row, data, proof)
    return SimpleNamespace(
        p=p,
        m=m,
        o=o,
        page=page,
        row=row,
        data=data,
        proof=proof,
        frame=frame,
        cell=p["regions"][1],
        q=m["semantic"]["regions"][1],
        veto=veto,
        edge=p["regions"][1]["edge_details"]["left"],
        witness=o["local"]["rules"]["regions"][1]["edges"]["left"],
        call=lambda review=None: ib.analyze(*args, review, page, frame=frame),
    )


def test_xy_only_pure_and_deterministic(case):
    prior = deepcopy(case.proof)
    data = deepcopy(case.data)
    result = case.call()
    assert (
        result
        == case.call()
        == {
            "R02": dict(
                source="independent_geometry",
                reason="isolated_assignment_after_physical_veto",
                coordinates=dict(zip(masks.XY, case.frame.boxes["R02"], strict=True)),
                evidence=dict(native_ids=[1], prior_veto="interacting_geometry", snapped_sides=[]),
            )
        }
    )
    assert case.proof == prior and case.data == data
    assert b"Label" not in encode(result)
    case.proof["cells"].update(
        page_objections=["multiple_compounds"], independent_primaries=["R02"]
    )
    assert case.call() == result
    case.proof["cells"]["independent_primaries"] = []
    assert not case.call()


def _snap(case, shift):
    # A half pixel of independent directional quantization on a declared stroke.
    case.edge["measured_px"] += shift
    case.edge["vector_matches"][0]["offset_px"] = -shift
    case.veto.update(
        reason="alignment_changed",
        side="left",
        original_px=100.5,
        without_blocked_px=case.edge["measured_px"],
    )


@pytest.mark.parametrize("shift", [-1.0, -0.5, 0.5, 1.0])
def test_local_stroke_can_verify_small_alignment_only_for_xy(case, shift):
    _snap(case, shift)
    entry = case.call()["R02"]
    assert entry["coordinates"]["x1"] == 0.1005
    assert entry["evidence"]["snapped_sides"] == ["left"]
    assert entry["evidence"]["prior_veto"] == "alignment_changed"


@pytest.mark.parametrize("shift", [-4.0, -1.5, 1.5, 4.0])
def test_displaced_snaps_remain_masked(case, shift):
    _snap(case, shift)
    assert not case.call()


def test_no_borrowed_or_missing_witness_for_snap(case):
    _snap(case, 0.5)
    case.witness["proof"]["shared_wall"] = {}
    assert not case.call()
    del case.witness["proof"]["shared_wall"]
    case.witness["status"] = "unresolved"
    assert not case.call()
    case.witness["status"] = "pdf_and_raster"
    case.m["rules"]["regions"][1]["edges"]["left"]["status"] = "multiple_bands"
    assert not case.call()


def test_no_scan_needs_to_support_an_open_cell(case):
    case.cell["edge_details"]["left"] = dict(status="no_supported_rule")
    case.cell["box_norm_raw_vlm"][0] = case.cell["box_norm_canonical"][0]
    case.m["rules"]["regions"][1]["edges"]["left"] = dict(status="weak_or_open", paths=[])
    case.witness.update(status="unresolved", center_px=None, proof={})
    assert case.call()["R02"]["evidence"]["snapped_sides"] == []
    case.veto.update(
        reason="alignment_changed", side="left", original_px=100.5, without_blocked_px=100.0
    )
    assert not case.call()


@pytest.mark.parametrize(
    "field",
    [
        "localized_objections",
        "function",
        "maritime",
        "targeted",
        "extra_reason",
        "only_requested",
        "no_proof",
        "no_issue",
        "unknown",
        "table",
        "ambiguous",
        "page_block",
        "disputed",
        "hidden_role",
        "competing_actor",
        "new_surface",
    ],
)
def test_scope_restrictions(case, field):
    proof, m = case.proof, case.m
    cells = proof["cells"]
    if field == "localized_objections":
        cells[field] = ["instance_artifact"]
    if field in {"function", "maritime"}:
        proof[field] = {}
    if field == "targeted":
        m["targeted"] = {"regions": []}
    if field == "extra_reason":
        proof["physical"][0]["reasons"]["R02"].append({"reason": "substantial_overlap"})
    if field == "only_requested":
        case.veto["reason"] = "requested"
    if field == "no_proof":
        proof.clear()
    if field == "no_issue":
        proof["erased"] = ["R01"]
    if field == "unknown":
        cells["unknown_slots"].append("R02")
    if field == "table":
        proof["tables"]["tracks"]["cargo"]["region_ids"].append("R02")
    if field == "ambiguous":
        cells["blocked_regions"].append("R02")
    if field == "page_block":
        cells["blockers"].append("competing_scope")
    if field == "disputed":
        cells["disputed_roles"].append("R02")
    if field == "hidden_role":
        case.q["canonical_mask"] = "unresolved"
    if field == "competing_actor":
        case.q["second"]["peer"] = "R01"
    if field == "new_surface":
        case.frame.moved.add("R02")
    assert not case.call()


@pytest.mark.parametrize(
    "field",
    [
        "no_assignment",
        "wrong_placement",
        "hidden_entry",
        "wrong_owner",
        "role",
        "kind",
        "multi",
        "secondary",
        "unknown_owner",
        "conflict",
        "incoming",
        "linked",
        "tied",
        "table_anchor",
        "altered",
        "cut",
        "dark",
        "movement",
        "different_pdf",
        "overlap",
        "conflict_edge",
        "vector_conflict",
    ],
)
def test_candidate_rejections(case, field):
    m, q, cell = case.m, case.q, case.cell
    own = m["semantic"]["spans"][1]
    if field == "no_assignment":
        own["second"] = None
    if field == "wrong_placement":
        own["placement_status"] = "disputed"
    if field == "hidden_entry":
        own["second"]["region_id"] = "R01"
    if field == "wrong_owner":
        m["semantic"]["spans"][0]["second"]["region_id"] = "R02"
    if field == "role":
        q["second"]["semantic_role"] = "consignee"
    if field == "kind":
        q["fields"]["region_kind"] = "disputed"
    if field == "multi":
        q["second_same_role"].append("R01")
    if field == "secondary":
        q["second"]["instance"] = "repeat"
    if field == "unknown_owner":
        cell["ownership_confidence_mask"]["1"] = "unresolved"
    if field == "conflict":
        case.p["diagnostics"]["conflicting_native_ids"] = [1]
    if field == "incoming":
        case.o["local"]["owners"]["captions"][1]["incoming_disputes"] = [0]
    if field == "linked":
        m["semantic"]["regions"][0]["second"]["peer"] = "R02"
    if field == "tied":
        case.o["local"]["fill"]["regions"][1]["proof"] = {"distinct_group": {}}
    if field == "table_anchor":
        cell["semantic_role"] = q["second"]["semantic_role"] = "cargo_canvas"
    if field == "altered":
        case.frame.boxes["R02"][2] += 0.01
    if field == "cut":
        m["allocation"]["allocation_px"]["R02"] = [1, 2, 3, 4]
    if field == "dark":
        m["rules"]["regions"][1]["edges"]["top"]["status"] = "dark_band"
    if field == "movement":
        case.cell["box_norm_canonical"][1] += 0.01
    if field == "different_pdf":
        m["rules"]["rectangles"].append(
            dict(native_centers=[1], all_pdf_corroborated=True, box_px=[105, 200, 300, 401])
        )
    if field == "overlap":
        case.frame.boxes["R01"][2] = 0.100501
    if field == "conflict_edge":
        cell["edge_details"]["top"]["status"] = "centre_conflict"
    if field == "vector_conflict":
        case.edge["vector_conflict"] = True
    assert not case.call()


def test_distinct_ocr_envelope_and_center_guards(case):
    base = ib.geometry_checks.Baseline(case.page, case.p)
    rects = ib.np.asarray(list(case.frame.boxes.values()))
    refs = ib.ml_boxes._compartments(case.m, base.extent)
    assert ib._isolated(base, 1, rects, refs)
    for arr, idx, edge, value in (
        (base.boxes, 0, 2, 101),
        (base.poly, 1, 0, 99),
        (base.centers, 0, 0, 101),
    ):
        old = arr[idx, edge]
        arr[idx, edge] = value
        assert not ib._isolated(base, 1, rects, refs)
        arr[idx, edge] = old


@pytest.mark.parametrize(
    "field",
    [
        "hash",
        "held",
        "trainable",
        "slot",
        "live",
        "missing_slot",
        "raster",
        "native",
        "attribute",
        "review",
        "physical",
        "origin",
        "crosswire",
        "empty",
        "peer",
    ],
)
def test_malformed_binding_refused(case, field):
    if field == "hash":
        case.row["proposal_sha256"] = "wrong"
    if field == "held":
        case.row["annotation_holds"].append("scope")
    if field == "trainable":
        case.row["training_approved"] = True
    if field == "slot":
        case.data["regions"][1]["mask"]["orientation"] = True
        case.proof["target_sha256"] = sha(encode(case.data))
    if field == "raster":
        case.row["raster_sha256"] = "other"
    if field == "native":
        case.row["native_record_sha256"] = "other"
    if field == "attribute":
        case.row["attribute_call_id"] = "other"
    if field == "review":
        case.row["review_call_id"] = "other"
    if field == "physical":
        case.proof["physical"][0]["proposal_sha256"] = "other"
    if field == "origin":
        _snap(case, 0.5)
        case.veto["original_px"] += 1
    if field == "crosswire":
        case.proof["target_sha256"] = "other"
    if field == "empty":
        case.frame.boxes["R01"][0] = case.frame.boxes["R01"][2]
    if field == "peer":
        case.veto["peer"] = "R02"
    if field == "live":
        case.frame.eligible.add("R02")
    if field == "missing_slot":
        case.frame.boxes.pop("R02")
    with pytest.raises(ValueError):
        case.call()


@pytest.mark.parametrize("role,accepted", [("R", True), ("L", False)])
def test_roles_checked_against_available_evidence(case, role, accepted):
    for obj in (case.row, case.p, case.page):
        obj["role"] = role
    assert bool(case.call()) is accepted


def test_repeated_physical_round_is_never_an_original_veto(case):
    step = deepcopy(case.proof["physical"][0])
    step["reasons"]["R02"] = [dict(reason="requested")]
    case.proof["physical"].append(step)
    assert case.call()
    case.proof["physical"].reverse()
    assert not case.call()


def _decision(case):
    decision = dict(
        missing=[],
        has_freight_table=False,
        tables={
            name: dict(present=False, groups=[], region_id=None, line_ids=[])
            for name in masks.TABLES
        },
        regions=[
            dict(id=r["id"], line_ids=[i], basis="entry") for i, r in enumerate(case.p["regions"])
        ],
    )
    case.row["attribute_call_id"] = "third"
    return dict(
        binding=case.row, training_approved=False, decisions=decision, errors=[], call_id="third"
    )


@pytest.mark.parametrize(
    "evidence",
    ["claim", "header", "table", "foreign_owner", "foreign_reference", "fragment", "missing"],
)
def test_supplemental_disputes_and_table_actors_remain_blocked(case, evidence):
    review = _decision(case)
    assert case.call(review)
    decision = review["decisions"]
    if evidence == "claim":
        decision["tables"]["cargo"]["region_id"] = "R02"
    if evidence == "header":
        decision["tables"]["container"]["groups"] = [[1]]
    if evidence == "table":
        decision["tables"]["freight"]["line_ids"] = [1]
    if evidence == "foreign_owner":
        decision["regions"][0]["line_ids"] = [1]
    if evidence == "foreign_reference":
        decision["regions"][1]["line_ids"] = [0]
    if evidence == "fragment":
        decision["regions"][1]["basis"] = "fragment"
    if evidence == "missing":
        decision["missing"] = ["missing"]
    assert not case.call(review)
