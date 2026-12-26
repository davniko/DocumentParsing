"""Only synthetic local answers. No reader traffic or document artifacts."""

from copy import deepcopy

import pytest
from test_r38_rejected_attributes import _bind
from test_r38_verified_chrome import _mixed

from scripts.r38_refine import attribute_chrome as ac
from scripts.r38_refine import attributes, local_targets, rejected_attributes
from scripts.r38_supervision import controls, frames
from scripts.r38_supervision.store import encode, sha


def _case(*, fine=False, lane="development", separate=True):
    m, p, page, owners, _ = _mixed(separate=separate)
    if lane == "known_form":
        p["split_binding"].update(disposition="boundary_review", development_eligible=False)
        m["annotation_lane"] = m["semantic"]["refs"]["arm"] = m["style"]["refs"]["arm"] = lane
    r = p["regions"][0]
    r.update(table_columns_resolved=False, table_column_headers=[])
    p.update(
        stratum="known_form" if lane == "known_form" else "comparison",
        form_style=None,
        doc_type=None,
        carrier_tier=None,
        has_freight_table=None,
    )
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    for obj in (m, m["ink"], m["semantic"]["refs"], m["style"]["refs"]):
        obj["proposal_sha256"] = p["proposal_sha256"]
    if not fine:
        m["semantic"]["regions"][0]["second"] = None
        m["semantic"]["refs"]["review_sha256"] = None
        m["style"]["refs"]["review_sha256"] = None
        for atom, span in zip(owners["spans"], m["semantic"]["spans"], strict=True):
            span["second"] = None
            atom.update(
                kind="unresolved", layout_supported=False, reasons=["no_fine_class"], basis="review"
            )
    m["allocation"].update(
        proposal_sha256=p["proposal_sha256"],
        physical_strokes_changed=False,
        writable_area_claimed=False,
        after=dict(substantial_overlap_pairs=[], polygon_center_outside=[]),
    )
    bound = {
        k: m[k]
        for k in ("sha256", "page_index", "proposal_sha256", "annotation_lane", "training_approved")
    }
    gate = dict(**bound, cardinality={"unknown_slots": []}, boxes={"R01": r["box_norm_canonical"]})
    row = dict(**bound, screen=gate, local=dict(owners=owners), reuse_approved=False)
    decision = dict(
        doc_type=None,
        doc_basis=None,
        doc_ids=[],
        carrier_tier=None,
        carrier_basis=None,
        carrier_ids=[],
        form_style=None,
        form_cells=[],
        missing=[],
        regions=[
            dict(
                id="R01",
                line_ids=[0],
                basis="mixed",
                static_chrome_kind="caption_only",
                caption_placement="inline_left",
            )
        ],
        tables={
            k: dict(present=None, headings=None, region_id=None, groups=None, line_ids=[])
            for k in ("cargo", "freight", "container")
        },
    )
    v = attributes.validate(page, p, encode(decision).decode())
    assert not v["errors"]
    return p, m, row, v["decisions"], page


@pytest.mark.parametrize("lane", ["development", "known_form"])
@pytest.mark.parametrize("fine", [False, True])
@pytest.mark.parametrize("separate", [False, True])
def test_direct_cell_witness_never_projects_fine_ownership_or_literal_text(lane, fine, separate):
    args = _case(fine=fine, lane=lane, separate=separate)
    before = deepcopy(args)
    out = ac.analyze(*args)
    assert args == before and list(out) == ["R01"]
    assert b"EXAMPLE" not in encode(out) and b"10,05" not in encode(out)
    assert out["R01"] == dict(
        static_chrome_kind="caption_only",
        caption_placement="inline_left",
        conflicts=[],
        proof=dict(
            region_index=0,
            cited_ids=[0],
            label_ids=[0],
            kind_basis="field_stationery",
            placement_basis="separate_pdf_runs" if separate else "mixed_ltr_native_order",
        ),
    )


@pytest.mark.parametrize(
    "change",
    [
        "entry",
        "focus",
        "disputed",
        "slot",
        "counter",
        "varies",
        "incoming",
        "axis",
        "unresolved",
        "outside",
    ],
)
def test_contrary_prior_or_physical_evidence_blocks_a_matched_pair(change):
    p, m, row, d, page = _case()
    owner = row["local"]["owners"]
    if change == "entry":
        m["semantic"]["spans"][0]["proof_indices"] = [0]
        owner["spans"][0]["proof_indices"] = [0]
    elif change == "focus":
        m["targeted"] = dict(regions=[dict(region_id="R01", semantic_role={"status": "disputed"})])
    elif change == "disputed":
        m["semantic"]["regions"][0]["reasons"] = ["different_boundaries"]
    elif change == "slot":
        row["screen"]["cardinality"]["unknown_slots"] = ["R01"]
    elif change == "counter":
        m["variation"]["evidence"] = [
            dict(native_idx=0, counters=[dict(assignment="overlaps_static_span")])
        ]
    elif change == "varies":
        m["variation"]["flags"] = [dict(native_idx=0, reason="conflicting_caption_evidence")]
    elif change == "incoming":
        owner["captions"][0]["incoming_disputes"] = [1]
    elif change == "axis":
        owner["captions"][0]["orientation"] = None
    elif change == "unresolved":
        owner["spans"][0]["reasons"].append("unresolved_reader")
    else:
        m["allocation"]["allocation_px"] = {"R01": [0, 0, 20, 200]}
        row["screen"]["boxes"] = {"R01": [0, 0, 0.2, 1.0]}
    item = ac.analyze(p, m, row, d, page)["R01"]
    assert item["static_chrome_kind"] is item["caption_placement"] is None


@pytest.mark.parametrize(
    ("basis", "kind", "location", "expected"),
    [
        ("mixed", "caption_only", "top_left", ["caption_placement"]),
        ("mixed", "legal_prose", "inline_left", ["static_chrome_kind"]),
        ("mixed", None, None, []),
        ("compound", None, None, ["caption_placement", "static_chrome_kind"]),
        ("dynamic", None, "inline_left", ["static_chrome_kind"]),
        ("entry_only", "none", "none", ["caption_placement", "static_chrome_kind"]),
        ("fixed", "caption_only", "inline_left", []),
    ],
)
def test_abstention_is_not_a_conflict_and_negative_claims_never_prove_absence(
    basis, kind, location, expected
):
    args = _case()
    args[3]["regions"][0].update(static_chrome_kind=kind, caption_placement=location, basis=basis)
    item = ac.analyze(*args)["R01"]
    assert item["conflicts"] == expected
    assert item["caption_placement"] is None
    assert item["static_chrome_kind"] == (
        "caption_only" if expected == ["caption_placement"] else None
    )


@pytest.mark.parametrize(
    "change", ["stale", "approved", "other_page", "citation", "extra", "box", "line", "atom"]
)
def test_detached_or_unauthorized_inputs_raise(change):
    args = _case()
    p, m, row, d, _ = args
    if change == "stale":
        p["regions"][0]["id"] = "R05"
    elif change == "approved":
        row["training_approved"] = True
    elif change == "other_page":
        row["page_index"] += 1
    elif change == "citation":
        d["regions"][0]["line_ids"] = [1]
    elif change == "extra":
        d["transcription"] = "forbidden"
    elif change == "box":
        row["screen"]["boxes"] = {"R01": [0, 0, 0.9, 1]}
    elif change == "line":
        m["typography"]["lines"][0]["polygon_box_px"] = [0, 0, 25, 30]
    else:
        row["local"]["owners"]["spans"].pop()
    with pytest.raises(ValueError):
        ac.analyze(*args)


def test_pair_cannot_replace_geometry_or_an_exact_table_group():
    region = dict(
        id="R01",
        orientation="horizontal",
        semantic_role="cargo_header",
        region_kind="cargo_header",
        static_chrome_kind="cargo_col_hdrs",
        table_columns_resolved=True,
        table_column_headers=[[0], [1]],
        mixed_line_ids=[],
        clerk_line_ids=[],
    )
    table = dict(cargo=dict(region_id="R01", headings=True, groups=[[0], [1]]))
    answer = dict(basis="fixed", line_ids=[0])
    parts = {i: [dict(kind="fixed")] for i in [0, 1]}
    boxes = {0: [5, 5, 45, 20], 1: [55, 5, 95, 20]}

    def label():
        return ac._kind(dict(targeted=None), {}, region, answer, table, boxes, parts, [0, 1])

    assert label() == "aligned_heading_groups"
    boxes[1][0] = 42
    assert label() is None
    boxes[1][0] = 55
    table["cargo"]["groups"] = [[0, 1]]
    assert label() is None
    table["cargo"]["groups"] = [[0], [1]]
    answer["line_ids"] = [2]
    assert label() is None


def test_long_heading_across_midpoint_requires_upper_left_bias_and_a_separate_occupied_row():
    region = dict(orientation="horizontal", caption_placement="top_left", mixed_line_ids=[])
    boxes = {0: [5, 5, 70, 20], 1: [8, 19, 90, 35]}

    def location():
        return ac._location(
            region, [0, 0, 100, 100], boxes, [0], boxes, None, None, "field_stationery"
        )

    assert location() == "paired_upper_left_centers"
    boxes[1][1] = 11
    assert location() is None
    boxes[1][1] = 21
    boxes[0][2] = 95
    assert location() is None
    boxes[0][2] = 100
    assert location() is None


def _marginal(x1=18, x2=78):
    p, m, row, direct, page = _case()
    line = page["ocr_lines"][0]
    line.update(
        box_raw=[x1, 20, x2, 35],
        polygon_raw=[[x1, 20], [x2, 20], [x2, 35], [x1, 35]],
    )
    error, corners, boxes = frames.projection(page, [line])
    assert error == page["inverse_error_px"]
    line.update(box_deskewed=boxes[0].tolist(), raw_box_corners_deskewed=corners[0].tolist())
    m["typography"]["lines"][0]["polygon_box_px"] = boxes[0].tolist()
    p["regions"][0].update(
        static_line_ids=[0], mixed_line_ids=[], mixed_line_splits=[], caption_placement="top_left"
    )
    p["native_ref"]["record_sha256"] = controls._raw_hash(page)
    m["semantic"]["spans"][1]["first"]["kind"] = "fixed"
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    for refs in (m["style"]["refs"], m["semantic"]["refs"]):
        refs["native_record_sha256"] = p["native_ref"]["record_sha256"]
        refs["proposal_sha256"] = p["proposal_sha256"]
    for r in (row, row["screen"], m, m["allocation"], m["ink"]):
        r["proposal_sha256"] = p["proposal_sha256"]
    direct["regions"][0].update(basis="fixed", caption_placement="top_left")
    del direct["has_freight_table"]
    old = deepcopy(direct)
    old["regions"][0]["caption_placement"] = "top_center"
    old["carrier_ids"] = [0]  # Unrelated validation error.
    return p, m, row, page, old, direct


def test_prior_center_masks_only_marginal_location_before_projection_and_cannot_reopen():
    p, m, row, page, old, direct = _marginal()
    args = _bind(p, m, page, old, direct)
    q = args[3]["decisions"]
    first = ac.analyze(p, m, row, q, page)["R01"]
    assert first["proof"]["placement_basis"] == "paired_upper_left_centers"
    row["attribute_history"] = rejected_attributes.analyze(*args)
    assert rejected_attributes.centered(row) == {"R01"}
    assert rejected_attributes.conflicts(row) == ([], [])
    amended = ac.analyze(p, m, row, q, page)["R01"]
    assert amended["proof"]["placement_basis"] is amended["caption_placement"] is None
    assert amended["proof"]["placement_abstention"] == "prior_center_objection"
    assert amended["static_chrome_kind"] == "caption_only" and not amended["conflicts"]
    token = dict(
        values=dict.fromkeys(local_targets.PRINT), mask=dict.fromkeys(local_targets.PRINT, False)
    )
    local_targets._chrome({"R01": token}, p, m, row, q, page)
    assert token["mask"] == dict(static_chrome_kind=True, caption_placement=False)
    result = dict(targets=dict(region_order=["R02", "R01"], regions=[{}, token]))
    rejected_attributes.verify_masks(row, result)
    for value in ("top_left", "top_center"):
        token["values"]["caption_placement"] = value
        with pytest.raises(ValueError, match="prior caption objection"):
            rejected_attributes.verify_masks(row, result)
    token["values"]["caption_placement"] = None
    token["mask"]["caption_placement"] = True
    with pytest.raises(ValueError, match="prior caption objection"):
        rejected_attributes.verify_masks(row, result)


@pytest.mark.parametrize(
    "event",
    [
        "left",
        "small_gap",
        "quantized",
        "invalid_id",
        "duplicate",
        "different_basis",
        "inline",
        "no_final",
    ],
)
def test_no_hold_without_exact_center_dissent_and_clear_margin_evidence(event):
    bounds = {"left": (4, 69), "small_gap": (16, 80), "quantized": (19, 79)}
    p, m, row, page, old, direct = _marginal(*bounds.get(event, (18, 78)))
    prior = old["regions"][0]
    if event == "invalid_id":
        prior["line_ids"] = [99]
    if event == "duplicate":
        prior["line_ids"].append(0)
    if event == "different_basis":
        prior["basis"] = "mixed"
    if event == "inline":
        prior["caption_placement"] = "inline_left"
    if event == "no_final":
        direct = None
    args = _bind(p, m, page, old, direct)
    row["attribute_history"] = rejected_attributes.analyze(*args)
    assert not rejected_attributes.centered(row)
    if direct:
        witness = ac.analyze(p, m, row, args[3]["decisions"], page)["R01"]
        assert witness["caption_placement"] == (None if event == "quantized" else "top_left")
