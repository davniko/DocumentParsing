"""Flow layout scope, receipt continuity and addendum interpretation."""

from itertools import product

import pytest

from scripts.r38_refine import cardinality, screen, verified_inputs
from scripts.r38_supervision.store import encode, sha


def section(i, role, instance="primary", peer=None, revised=None):
    item = dict(semantic_role=role, region_kind="ref_box")
    return dict(
        region_id=f"R{i}",
        first=item,
        second=(
            dict(item, semantic_role=revised or role, instance=instance, peer=peer)
            if instance
            else None
        ),
    )


@pytest.mark.parametrize("role,review", list(product(sorted(cardinality.ADDED), [True, False])))
def test_repeated_new_roles_do_not_automatically_reject_or_certify(role, review):
    result = cardinality.analyze(
        dict(
            regions=[
                section(1, role, "primary" if review else None),
                section(2, role, "distinct" if review else None, "R1"),
            ]
        )
    )
    assert not result["blockers"]
    assert result["groups"][0]["review"] == ("supported_occurrences" if review else "unreviewed")


@pytest.mark.parametrize("instance", ["artifact", "compound", "fragment"])
def test_any_flagged_defect_is_preserved(instance):
    rows = [section(1, "bl_number"), section(2, "bl_number", instance)]
    result = cardinality.analyze(dict(regions=rows))
    assert result["blockers"] == ["instance_" + instance]
    assert len(result["groups"][0]["first"]) == 2


def test_new_reviewer_assignment_must_be_accounted_for():
    rows = [
        section(1, "signature"),
        section(2, "signature", "repeat", "R1"),
        section(3, "bl_number", "distinct", "R1", "signature"),
    ]
    result = cardinality.analyze(dict(regions=rows))
    assert result["groups"][0]["review"] == "regrouped"
    assert result["disputed_roles"] == ["R3"]


@pytest.mark.parametrize("role", sorted(cardinality.ANCHORS))
def test_table_duplicates_stay_out_even_if_confirmed(role):
    result = cardinality.analyze(
        dict(regions=[section(1, role), section(2, role, "distinct", "R1")])
    )
    assert result["blockers"] == ["multiple_table_anchors"]


@pytest.mark.parametrize("peer", ["R1", "R2", None])
def test_semantic_pair_must_link_to_primary(peer):
    result = cardinality.analyze(
        dict(regions=[section(1, "shipper"), section(2, "shipper", "distinct", peer)])
    )
    assert bool(result["blockers"]) == (peer != "R1")


def test_groups_ambiguous_across_reads():
    result = cardinality.analyze(
        dict(regions=[section(1, "shipper"), section(2, "shipper", "primary", revised="consignee")])
    )
    assert "unresolved_semantic_repetition" in result["blockers"]
    assert result["disputed_roles"] == ["R2"]


@pytest.mark.parametrize(
    "role,block",
    [("cargo_canvas", "multiple_table_anchors"), ("shipper", "unresolved_semantic_repetition")],
)
def test_incoming_crop_group_cannot_silently_duplicate_untouched_role(role, block):
    rows = [section(1, role), section(2, "other_static_box")]
    crop = dict(
        regions=[
            dict(
                region_id="R2",
                semantic_role={"status": "disputed"},
                focus=dict(semantic_role=role, relation="alone"),
            )
        ],
        relations=[],
    )
    result = cardinality.analyze(dict(regions=rows), crop)
    assert block in result["blockers"]
    assert result["groups"][0]["review"] == "crop_regrouped"


@pytest.fixture
def case():
    loc = dict(sha256="key", page_index=7)
    m = dict(
        **loc,
        annotation_lane="development",
        annotation_eligible=True,
        annotation_holds=[],
        shipment_boundaries=[],
        use="bill",
        training_approved=False,
        pdf_id="d",
        split="train",
        raster_only=False,
        logical_index=0,
        role="F",
        split_group_id="g",
        isolation_group_id="h",
    )
    rows = [section(1, "shipper"), section(2, "consignee"), section(3, "cargo_canvas")]
    regions = [
        dict(
            id=r["region_id"],
            **r["first"],
            box_norm_canonical=[0, i / 4, 0.5, (i + 1) / 4],
            table_column_headers=[],
        )
        for i, r in enumerate(rows)
    ]
    p = dict(
        regions=regions,
        review_reasons=["strict_containment_below_92pct", "unresolved_record_continuation"],
        role="F",
        page_role="cover_bl",
        reader_errors=[],
        native_ref=loc,
        page_index=0,
        raster_only=False,
        training_approved=False,
        stratum="extension",
        use="bill",
        pdf_id="d",
        split="train",
        deskew_wh=[500, 800],
        proposal_sha256="q",
        diagnostics=dict(
            duplicate_count=0,
            covered_count=4,
            nonblank_count=4,
            mixed_split_count=1,
            exact_mixed_split_count=1,
        ),
        attempts=[dict(metadata=dict(reasoning_tokens=10))],
        transport="ocean",
        form_style="full_ruled",
        bow_curvature_norm=0.005,
        signal_disagree_deg=0.5,
        post_deskew_signal_disagree_deg=None,
        control_issues=[],
        cargo_columns=[],
        container_columns=None,
        freight_columns=None,
    )
    measured = dict(
        **loc,
        annotation_lane="development",
        training_approved=False,
        proposal_sha256="q",
        allocation=dict(
            physical_strokes_changed=False,
            writable_area_claimed=False,
            proposal_sha256="q",
            allocation_px={},
            after=dict(polygon_center_outside=[], substantial_overlap_pairs=[]),
        ),
        semantic=dict(
            regions=rows, page_role=dict(status="matched_proposal"), refs=dict(review_sha256="w")
        ),
        targeted=None,
    )
    packet = dict(
        pdf_id="d",
        restrictions=[],
        pages=[dict(proposal_sha256="q", page_role="cover_bl", identity_support="cover")],
    )
    return p, m, measured, packet


def test_harmless_unknowns_and_old_spill_gate_do_not_veto(case):
    result = screen.screen(*case)
    assert not result["blocks"]
    assert not result["training_approved"]
    assert "unknown_freight_columns" in result["warnings"]


def test_packet_alert_and_failed_cell_review(case):
    case[3]["restrictions"] = ["exposed", "competing_bill_values"]
    case[3]["pages"][0]["identity_support"] = "conflict"
    for r in case[2]["semantic"]["regions"]:
        r["second"] = None
    result = screen.screen(*case)
    assert {"failed_cell_adjudication", "conflicting_membership"} <= set(result["blocks"])
    assert {"exposed_packet", "packet_competing_bill_values"} <= set(result["warnings"])


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("transport", "road", "scope_or_transport"),
        ("transport", None, "unresolved_transport"),
        ("page_role", "legal_terms", "mis_staged_page"),
        ("page_role", "other", "scope_or_transport"),
        ("signal_disagree_deg", 0.501, "angle_disagreement"),
        ("post_deskew_signal_disagree_deg", 0.6, "angle_disagreement"),
        ("bow_curvature_norm", 0.0051, "bow"),
        ("review_reasons", ["form_style:borderless_with_measured_rules"], "borderless_conflict"),
        ("cargo_columns", None, "cargo_structure_unresolved"),
        ("form_style", None, "unresolved_style"),
        ("attempts", [dict(metadata=dict(reasoning_tokens=0))], "unconfirmed_reasoning"),
    ],
)
def test_blockers(case, field, value, reason):
    case[0][field] = value
    assert reason in screen.screen(*case)["blocks"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "val"),
        ("raster_only", True),
        ("training_approved", True),
        ("annotation_eligible", False),
        ("shipment_boundaries", ["held"]),
        ("use", "local"),
        ("annotation_lane", "fixed"),
    ],
)
def test_permission_rejected(case, field, value):
    case[1][field] = value
    with pytest.raises(ValueError):
        screen.screen(*case)


def test_empty_or_overflow_is_not_padding(case):
    case[0]["regions"][0]["table_column_headers"] = [[i] for i in range(8)]
    case[2]["semantic"]["regions"][0]["second"]["semantic_role"] = "notify"
    result = screen.screen(*case)
    assert {"disputed_core", "column_overflow"} <= set(result["blocks"])


@pytest.mark.parametrize(
    "box", [[0, 10, 0, 20], [-1, 10, 10, 20], [0, 10, 10, 801], [0, 10, 501, 20], [0, 10, 10, 10]]
)
def test_allocation_must_have_exact_positive_in_frame_extents(case, box):
    case[2]["allocation"]["allocation_px"]["R1"] = box
    assert "invalid_box" in screen.screen(*case)["blocks"]


def test_ocr_and_new_overlap_gate(case):
    case[2]["allocation"]["after"].update(
        polygon_center_outside=[1], substantial_overlap_pairs=[["R1", "R2"]]
    )
    case[0]["diagnostics"]["nonblank_count"] += 1
    assert {"native_partition", "polygon_center_outside", "substantial_overlap_pairs"} <= set(
        screen.screen(*case)["blocks"]
    )


def test_review_priorities_reproducible(case):
    first = screen.screen(*case)
    rows = [
        (
            dict(first, sha256=str(i), blocks=["bad"] if i % 2 else [], isolation_group_id=i % 3),
            case[0],
        )
        for i in range(12)
    ]
    ranked = list(screen.shortlist(rows))
    assert ranked == list(screen.shortlist(reversed(rows)))
    # All structural survivors precede other challenges, unique groups first.
    assert {int(r["sha256"]) for r in ranked[:6]} == set(range(0, 12, 2))
    assert len({int(r["sha256"]) % 3 for r in ranked[:3]}) == 3


@pytest.mark.parametrize(
    "error", [None, "extra", "hash", "address", "offset", "length", "path", "semantic", "permitted"]
)
def test_shard_roundtrip_and_detachment(error):
    base = dict(
        sha256="k",
        page_index=1,
        pdf_id="p",
        logical_index=0,
        proposal_sha256="q",
        annotation_lane="development",
    )
    raw = encode(dict(base, semantic={}, training_approved=error == "permitted"))
    ref = dict(file="f", offset=0, length=len(raw), sha256=sha(raw))
    changes = dict(
        extra={},
        hash={"sha256": "x"},
        offset={"offset": 1},
        length={"length": True},
        path={"file": "g"},
    )
    ref.update(changes.get(error, {}))
    row = dict(
        base,
        measurement=ref,
        decision="bill_reader_failed" if error == "semantic" else "bill_measured",
    )
    key = "k", 2 if error == "address" else 1

    def read():
        return list(
            verified_inputs.block(raw if error != "extra" else raw + b"\n", "f", [key], {key: row})
        )

    if error is None:
        assert encode(read()[0][1]) == raw
    else:
        with pytest.raises(ValueError):
            read()
